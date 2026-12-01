/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from
 *    this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * The single_fs FUSE backend: mount lifecycle (CLIO_FS_BACKEND, pool
 * binding, mount options) and the namespace callbacks, which run against the
 * node's shared-memory segment with no task. File handle callbacks are in
 * fuse_sfs_file.cc.
 */

#include "fuse_sfs.h"

#if defined(__linux__)
#include "fuse_sfs_state.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::fuse::sfs {

namespace {

namespace sfs_ns = clio::cte::single_fs::ns;
using clio::cte::single_fs::Client;
using clio::cte::single_fs::SingleFsConfig;

/** Pool name the mount binds when CLIO_SFS_POOL is unset. */
constexpr char kDefaultPoolName[] = "single_fs";

/** How long init waits for the runtime to publish the namespace segment. */
constexpr double kAttachWaitMs = 60000.0;

/** Linux renameat2 flags (not all libc headers expose them). */
constexpr unsigned int kRenameNoReplace = 1u << 0;
constexpr unsigned int kRenameExchange = 1u << 1;

/** Largest transfer per FUSE request (matches the filesystem adapter). */
constexpr unsigned int kMaxWrite = 1u << 20;

/** Set when the single_fs init callback could not start the mount. */
std::atomic<bool> g_init_failed{false};

/** The process-wide single_fs client; bound by SfsInit. */
Client g_client;

/**
 * Read a non-negative seconds value from the environment.
 * @param name the variable
 * @param fallback value when unset or empty
 * @return the parsed value, clamped to 0
 */
double EnvSeconds(const char *name, double fallback) {
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0') return fallback;
  const double v = std::atof(e);
  return v > 0.0 ? v : 0.0;
}

/**
 * The FUSE type bits of a namespace entry type.
 * @param type a sfs_ns kSfsType* value
 * @return S_IFREG, S_IFDIR or S_IFLNK (0 for an unknown type)
 */
mode_t TypeBits(clio::cte::single_fs::ns::u32 type) {
  switch (type) {
    case sfs_ns::kSfsTypeFile:
      return S_IFREG;
    case sfs_ns::kSfsTypeDir:
      return S_IFDIR;
    case sfs_ns::kSfsTypeSymlink:
      return S_IFLNK;
    default:
      return 0;
  }
}

/**
 * Convert a namespace time (ns) to a timespec.
 * @param ns nanoseconds since the epoch
 * @param ts receives the timespec
 */
void NsToTimespec(std::uint64_t ns, struct timespec *ts) {
  ts->tv_sec = static_cast<time_t>(ns / 1000000000ull);
  ts->tv_nsec = static_cast<long>(ns % 1000000000ull);
}

/**
 * Whether a file handle names an inode (init and open set it; a null fi or
 * a zero handle does not).
 * @param fi the open handle, or null
 * @return true when fi carries a usable handle
 */
bool HasHandle(const struct fuse_file_info *fi) {
  return fi != nullptr && (fi->fh & kFhIdMask) != 0;
}

/**
 * Attributes of an operation's target: its open handle when it has one,
 * otherwise the path.
 * @param path the path, or null when fi names the file
 * @param fi the open handle, or null
 * @param a receives the attributes
 * @return 0, or a positive errno
 */
int AttrOf(const char *path, const struct fuse_file_info *fi, sfs_ns::Attr *a) {
  auto view = detail::MappedView();
  if (view == nullptr) return EIO;
  if (HasHandle(fi)) {
    return view->StatId(fi->fh & kFhIdMask, a) ? 0 : ENOENT;
  }
  if (path == nullptr) return ENOENT;
  return view->Lookup(path, a);
}

/**
 * Bind the single_fs pool: its name (CLIO_SFS_POOL, default "single_fs") or
 * a major.minor id. A name is resolved as a get-or-create lookup, as the
 * filesystem adapter resolves its pool.
 * @return true when the client holds a pool id
 */
bool ResolvePool() {
  std::string target = kDefaultPoolName;
  if (const char *env = std::getenv("CLIO_SFS_POOL")) {
    if (*env != '\0') target = env;
  }
  unsigned major = 0;
  unsigned minor = 0;
  char tail = 0;
  if (std::sscanf(target.c_str(), "%u.%u%c", &major, &minor, &tail) == 2) {
    g_client.Init(clio::run::PoolId(major, minor));
    return true;
  }
  auto lookup = g_client.AsyncCreate(clio::run::PoolQuery::Dynamic(), target,
                                     clio::run::PoolId::GetNull(),
                                     SingleFsConfig());
  lookup.Wait();
  if (lookup->GetReturnCode() != 0 || lookup->new_pool_id_.IsNull()) {
    std::fprintf(stderr,
                 "clio_cte_fuse: no single_fs pool named '%s' (rc=%u); "
                 "compose a single_fs pool with that pool_name, or set "
                 "CLIO_SFS_POOL\n",
                 target.c_str(), lookup->GetReturnCode());
    return false;
  }
  g_client.Init(lookup->new_pool_id_);
  return true;
}

/**
 * Wait until the runtime has published the namespace segment of the bound
 * pool, polling every 50 ms, and report how long it took.
 * @return the mapped view, or null after kAttachWaitMs
 */
std::shared_ptr<sfs_ns::View> WaitForNamespace() {
  const auto start = std::chrono::steady_clock::now();
  for (;;) {
    if (auto view = g_client.Attach()) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
      std::fprintf(stderr, "clio_cte_fuse: single_fs namespace attached in "
                   "%.1f ms\n", ms);
      return view;
    }
    const double waited_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
    if (waited_ms >= kAttachWaitMs) return nullptr;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

/**
 * Start the runtime client, bind the single_fs pool and wait for its
 * namespace segment.
 * @return true when the mount can serve requests
 */
bool BindSingleFs() {
  const auto start = std::chrono::steady_clock::now();
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true)) {
    std::fprintf(stderr, "clio_cte_fuse: CLIO_INIT failed\n");
    return false;
  }
  if (!ResolvePool()) return false;
  if (WaitForNamespace() == nullptr) {
    std::fprintf(stderr, "clio_cte_fuse: single_fs namespace not formatted "
                 "after %.0f ms\n", kAttachWaitMs);
    return false;
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  std::fprintf(stderr, "clio_cte_fuse: single_fs backend bound in %.1f ms\n",
               ms);
  return true;
}

/**
 * Give up the mount after the single_fs backend failed to start: the init
 * callback cannot refuse a mount, so the session is ended and the process
 * exits non-zero.
 */
void FailMount() {
  g_init_failed.store(true, std::memory_order_release);
  struct fuse_context *cx = fuse_get_context();
  if (cx != nullptr && cx->fuse != nullptr) fuse_exit(cx->fuse);
}

/**
 * Mount options of the single_fs backend. The namespace is authoritative in
 * the node's shared memory, so an entry or a negative entry never goes
 * stale on this node; the kernel caches for attr_timeout seconds only
 * because cross-mount changes on the same node are not signalled to it.
 * hard_remove is off: libfuse renames an open file that is unlinked to
 * .fuse_hiddenNNN and removes that name at its last close. The namespace
 * keeps the inode meanwhile (open counts). With hard_remove on, libfuse
 * drops the path of such a file, so fstat on its descriptor failed with
 * ESTALE.
 * @param conn the FUSE connection being initialized
 * @param cfg the FUSE configuration being initialized
 */
void ConfigureMount(struct fuse_conn_info *conn, struct fuse_config *cfg) {
  cfg->use_ino = 1;       // st_ino is the inode id (stable, unique)
  cfg->direct_io = 0;     // keep the page cache, so mmap works
  cfg->hard_remove = 0;   // unlink while open: libfuse renames it, keeping its path
  const double attr_ttl = EnvSeconds("CLIO_FUSE_ATTR_CACHE_S", 1.0);
  const double entry_ttl = EnvSeconds("CLIO_FUSE_ENTRY_CACHE_S", attr_ttl);
  cfg->attr_timeout = attr_ttl;
  cfg->entry_timeout = entry_ttl;
  cfg->negative_timeout = 0.0;  // a name created here is seen at once
  if (conn->max_write < kMaxWrite) conn->max_write = kMaxWrite;
}

/**
 * FUSE init callback of the single_fs backend: mount options, then the
 * runtime client and the single_fs pool.
 * @param conn the FUSE connection being initialized
 * @param cfg the FUSE configuration being initialized
 * @return null (no private data)
 */
void *SfsInit(struct fuse_conn_info *conn, struct fuse_config *cfg) {
  ConfigureMount(conn, cfg);
  if (!BindSingleFs()) FailMount();
  return nullptr;
}

/**
 * FUSE destroy callback: the runtime client outlives the mount process's
 * FUSE session, so nothing is released here.
 * @param private_data the value init returned (unused)
 */
void SfsDestroy(void *private_data) { (void)private_data; }

// ---- namespace callbacks (no handle: they take paths) ----

/**
 * getattr: stat of a path, or of an open handle's inode when fi carries one.
 * @param path the path (may be null when fi names the file)
 * @param st receives the stat
 * @param fi the open handle, or null
 * @return 0 or -errno
 */
int SfsGetattr(const char *path, struct stat *st, struct fuse_file_info *fi) {
  sfs_ns::Attr a;
  const int rc = AttrOf(path, fi, &a);
  if (rc != 0) return -rc;
  detail::FillStat(a, st);
  return 0;
}

/**
 * readlink: copy a symlink's target, NUL-terminated and truncated to size.
 * @param path the link
 * @param buf receives the target
 * @param size the buffer size
 * @return 0 or -errno
 */
int SfsReadlink(const char *path, char *buf, size_t size) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  std::string target;
  const int rc = view->Readlink(path, &target);
  if (rc != 0) return -rc;
  if (size == 0) return -EINVAL;
  const size_t n = std::min(target.size(), size - 1);
  std::memcpy(buf, target.data(), n);
  buf[n] = '\0';
  return 0;
}

/**
 * mkdir: a new directory owned by the caller.
 * @param path the new directory
 * @param mode the permission bits
 * @return 0 or -errno
 */
int SfsMkdir(const char *path, mode_t mode) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  const struct fuse_context *cx = fuse_get_context();
  const int rc = view->Mkdir(path, mode & 07777u, cx->uid, cx->gid,
                             detail::NowNs());
  return -rc;
}

/**
 * unlink: remove a name. An inode with open handles stays until the last
 * close (the namespace decides; see sfs_ns.h).
 * @param path the name
 * @return 0 or -errno
 */
int SfsUnlink(const char *path) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Unlink(path, detail::NowNs());
}

/**
 * rmdir: remove an empty directory.
 * @param path the directory
 * @return 0 or -errno
 */
int SfsRmdir(const char *path) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Rmdir(path, detail::NowNs());
}

/**
 * symlink: a new link named linkpath to target, owned by the caller.
 * @param target the link's text
 * @param linkpath the new link
 * @return 0 or -errno
 */
int SfsSymlink(const char *target, const char *linkpath) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  const struct fuse_context *cx = fuse_get_context();
  return -view->Symlink(target, linkpath, cx->uid, cx->gid, detail::NowNs());
}

/**
 * rename. RENAME_NOREPLACE is honored; RENAME_EXCHANGE and unknown flags are
 * refused with EINVAL (the namespace has no atomic swap).
 * @param src the existing name
 * @param dst the new name
 * @param flags renameat2 flags
 * @return 0 or -errno
 */
int SfsRename(const char *src, const char *dst, unsigned int flags) {
  if ((flags & ~kRenameNoReplace) != 0 || (flags & kRenameExchange) != 0) {
    return -EINVAL;
  }
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  const bool noreplace = (flags & kRenameNoReplace) != 0;
  return -view->Rename(src, dst, noreplace, detail::NowNs());
}

/**
 * link: another name for an existing file.
 * @param src the existing file
 * @param dst the new name
 * @return 0 or -errno
 */
int SfsLink(const char *src, const char *dst) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Link(src, dst, detail::NowNs());
}

/**
 * chmod by path. An unlinked open file has no path, so its attributes
 * cannot be changed through a handle (EBADF).
 * @param path the file
 * @param mode the permission bits
 * @param fi the open handle (unused: the path names the file)
 * @return 0 or -errno
 */
int SfsChmod(const char *path, mode_t mode, struct fuse_file_info *fi) {
  (void)fi;
  if (path == nullptr) return -EBADF;
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Chmod(path, mode & 07777u, detail::NowNs());
}

/**
 * chown by path (-1 leaves an id unchanged, as the namespace's kNoChange).
 * @param path the file
 * @param uid the new owner, or (uid_t)-1
 * @param gid the new group, or (gid_t)-1
 * @param fi the open handle (unused: the path names the file)
 * @return 0 or -errno
 */
int SfsChown(const char *path, uid_t uid, gid_t gid,
             struct fuse_file_info *fi) {
  (void)fi;
  if (path == nullptr) return -EBADF;
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Chown(path, static_cast<sfs_ns::u32>(uid),
                      static_cast<sfs_ns::u32>(gid), detail::NowNs());
}

/**
 * Convert one utimens timespec to the namespace's time (0 leaves it).
 * @param ts the timespec (UTIME_OMIT / UTIME_NOW allowed)
 * @param now the current time (ns), for UTIME_NOW
 * @return the time in ns, or 0 for UTIME_OMIT
 */
std::uint64_t TimespecToNs(const struct timespec &ts, std::uint64_t now) {
  if (ts.tv_nsec == UTIME_OMIT) return 0;
  if (ts.tv_nsec == UTIME_NOW) return now;
  return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

/**
 * utimens by path.
 * @param path the file
 * @param tv the access and modification times
 * @param fi the open handle (unused: the path names the file)
 * @return 0 or -errno
 */
int SfsUtimens(const char *path, const struct timespec tv[2],
               struct fuse_file_info *fi) {
  (void)fi;
  if (path == nullptr) return -EBADF;
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  const std::uint64_t now = detail::NowNs();
  return -view->Utimens(path, TimespecToNs(tv[0], now),
                        TimespecToNs(tv[1], now), now);
}

/**
 * statfs. The namespace has no capacity of its own: the figures are the
 * segment's limits in 4 KiB blocks (file data is bounded by the core pool,
 * which this call does not query).
 * @param path unused
 * @param st receives the figures
 * @return 0
 */
int SfsStatfs(const char *path, struct statvfs *st) {
  (void)path;
  std::memset(st, 0, sizeof(*st));
  st->f_bsize = 4096;
  st->f_frsize = 4096;
  st->f_blocks = 1ull << 30;
  st->f_bfree = 1ull << 30;
  st->f_bavail = 1ull << 30;
  st->f_files = 1ull << 24;
  st->f_ffree = 1ull << 24;
  st->f_favail = 1ull << 24;
  st->f_namemax = sfs_ns::kMaxName;
  return 0;
}

/**
 * setxattr. The namespace holds values up to sfs_ns's kMaxXattrValue
 * (64 KiB, Linux's XATTR_SIZE_MAX).
 * @param path the file
 * @param name the attribute name
 * @param value the value
 * @param size the value's length
 * @param flags XATTR_CREATE / XATTR_REPLACE
 * @return 0 or -errno
 */
int SfsSetxattr(const char *path, const char *name, const char *value,
                size_t size, int flags) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  const std::string v(value, size);
  return -view->Setxattr(path, name, v, static_cast<sfs_ns::u32>(flags),
                         detail::NowNs());
}

/**
 * getxattr, with the usual size protocol: size 0 returns the length;
 * a short buffer is ERANGE.
 * @param path the file
 * @param name the attribute name
 * @param buf receives the value
 * @param size the buffer size
 * @return the value's length, or -errno
 */
int SfsGetxattr(const char *path, const char *name, char *buf, size_t size) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  std::string v;
  const int rc = view->Getxattr(path, name, &v);
  if (rc != 0) return -rc;
  if (size == 0) return static_cast<int>(v.size());
  if (size < v.size()) return -ERANGE;
  std::memcpy(buf, v.data(), v.size());
  return static_cast<int>(v.size());
}

/**
 * listxattr, with the same size protocol as getxattr.
 * @param path the file
 * @param buf receives the NUL-separated names
 * @param size the buffer size
 * @return the list's length, or -errno
 */
int SfsListxattr(const char *path, char *buf, size_t size) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  std::string names;
  const int rc = view->Listxattr(path, &names);
  if (rc != 0) return -rc;
  if (size == 0) return static_cast<int>(names.size());
  if (size < names.size()) return -ERANGE;
  std::memcpy(buf, names.data(), names.size());
  return static_cast<int>(names.size());
}

/**
 * removexattr.
 * @param path the file
 * @param name the attribute name
 * @return 0 or -errno
 */
int SfsRemovexattr(const char *path, const char *name) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Removexattr(path, name, detail::NowNs());
}

/**
 * access: existence of the path. Permission bits are enforced by the
 * kernel (default_permissions), so the mask is not re-checked here.
 * @param path the path
 * @param mask the R/W/X mask (unused)
 * @return 0 or -errno
 */
int SfsAccess(const char *path, int mask) {
  (void)mask;
  sfs_ns::Attr a;
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  return -view->Lookup(path, &a);
}

/**
 * opendir: the directory must exist; its inode id becomes the handle.
 * @param path the directory
 * @param fi receives the handle
 * @return 0 or -errno
 */
int SfsOpendir(const char *path, struct fuse_file_info *fi) {
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  sfs_ns::Attr a;
  const int rc = view->Lookup(path, &a);
  if (rc != 0) return -rc;
  if (a.type != sfs_ns::kSfsTypeDir) return -ENOTDIR;
  fi->fh = a.id;
  return 0;
}

/**
 * Pass one directory entry to the FUSE filler.
 * @param buf the filler's buffer
 * @param filler the filler
 * @param name the entry's name
 * @param id the entry's inode id
 * @param type the entry's namespace type
 * @param next the offset to resume after this entry
 * @return true when the filler wants more
 */
bool FillOne(void *buf, fuse_fill_dir_t filler, const char *name,
             std::uint64_t id, sfs_ns::u32 type, off_t next) {
  struct stat st;
  std::memset(&st, 0, sizeof(st));
  st.st_ino = id;
  st.st_mode = TypeBits(type);
  return filler(buf, name, &st, next,
                static_cast<enum fuse_fill_dir_flags>(0)) == 0;
}

/**
 * readdir: "." and ".." then the directory's entries. Offsets count entries,
 * so a call resumes after the offset it was given.
 * @param path the directory
 * @param buf the filler's buffer
 * @param filler the filler
 * @param off the entry to resume at
 * @param fi unused (the path names the directory)
 * @param flags unused
 * @return 0 or -errno
 */
int SfsReaddir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
               struct fuse_file_info *fi, enum fuse_readdir_flags flags) {
  (void)fi;
  (void)flags;
  auto view = detail::MappedView();
  if (view == nullptr) return -EIO;
  std::vector<sfs_ns::DirEnt> ents;
  const int rc = view->Readdir(path, &ents);
  if (rc != 0) return -rc;
  sfs_ns::Attr self;
  if (view->Lookup(path, &self) != 0) return -ENOENT;
  std::vector<sfs_ns::DirEnt> all;
  all.push_back({".", self.id, sfs_ns::kSfsTypeDir});
  all.push_back({"..", self.id, sfs_ns::kSfsTypeDir});
  all.insert(all.end(), ents.begin(), ents.end());
  for (size_t i = static_cast<size_t>(off); i < all.size(); ++i) {
    const sfs_ns::DirEnt &e = all[i];
    if (!FillOne(buf, filler, e.name.c_str(), e.id, e.type,
                 static_cast<off_t>(i + 1))) {
      break;
    }
  }
  return 0;
}

/**
 * releasedir: directories hold no handle state beyond their id.
 * @param path the directory (unused)
 * @param fi the handle (unused)
 * @return 0
 */
int SfsReleasedir(const char *path, struct fuse_file_info *fi) {
  (void)path;
  (void)fi;
  return 0;
}

/**
 * fsyncdir: the journal is durable through the directory's last change.
 * @param path the directory
 * @param datasync unused (namespace changes are one journal)
 * @param fi the handle, or null
 * @return 0 or -errno
 */
int SfsFsyncdir(const char *path, int datasync, struct fuse_file_info *fi) {
  (void)datasync;
  std::uint64_t id = 0;
  const int rc = detail::IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  return -detail::SfsClient().FsyncDir(id);
}

}  // namespace

// ---- shared helpers (declared in fuse_sfs_state.h) ----

clio::cte::single_fs::Client &detail::SfsClient() { return g_client; }

std::shared_ptr<sfs_ns::View> detail::MappedView() {
  return g_client.Attach();
}

std::uint64_t detail::NowNs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

std::uint32_t detail::OwnPid() {
  return static_cast<std::uint32_t>(::getpid());
}

int detail::IdOf(const char *path, const struct fuse_file_info *fi,
                 std::uint64_t *id) {
  if (HasHandle(fi)) {
    *id = fi->fh & kFhIdMask;
    return 0;
  }
  sfs_ns::Attr a;
  const int rc = AttrOf(path, nullptr, &a);
  if (rc != 0) return rc;
  *id = a.id;
  return 0;
}

void detail::FillStat(const sfs_ns::Attr &a, struct stat *st) {
  std::memset(st, 0, sizeof(*st));
  st->st_ino = a.id;
  st->st_mode = TypeBits(a.type) | (a.mode & 07777u);
  st->st_nlink = a.nlink;
  st->st_uid = a.uid;
  st->st_gid = a.gid;
  st->st_size = static_cast<off_t>(a.size);
  st->st_blksize = 4096;
  st->st_blocks = static_cast<blkcnt_t>((a.size + 511) / 512);
  NsToTimespec(a.atime, &st->st_atim);
  NsToTimespec(a.mtime, &st->st_mtim);
  NsToTimespec(a.ctime, &st->st_ctim);
}

Backend RequestedBackend() {
  const char *e = std::getenv("CLIO_FS_BACKEND");
  if (e == nullptr || *e == '\0' || std::strcmp(e, "filesystem") == 0) {
    return Backend::kFilesystem;
  }
  if (std::strcmp(e, "single_fs") == 0) return Backend::kSingleFs;
  return Backend::kInvalid;
}

bool InitFailed() { return g_init_failed.load(std::memory_order_acquire); }

const struct fuse_operations kSingleFsOps = {
    .getattr = SfsGetattr,
    .readlink = SfsReadlink,
    .mkdir = SfsMkdir,
    .unlink = SfsUnlink,
    .rmdir = SfsRmdir,
    .symlink = SfsSymlink,
    .rename = SfsRename,
    .link = SfsLink,
    .chmod = SfsChmod,
    .chown = SfsChown,
    .truncate = detail::SfsTruncate,
    .open = detail::SfsOpen,
    .read = detail::SfsRead,
    .write = detail::SfsWrite,
    .statfs = SfsStatfs,
    .flush = detail::SfsFlush,
    .release = detail::SfsRelease,
    .fsync = detail::SfsFsync,
    .setxattr = SfsSetxattr,
    .getxattr = SfsGetxattr,
    .listxattr = SfsListxattr,
    .removexattr = SfsRemovexattr,
    .opendir = SfsOpendir,
    .readdir = SfsReaddir,
    .releasedir = SfsReleasedir,
    .fsyncdir = SfsFsyncdir,
    .init = SfsInit,
    .destroy = SfsDestroy,
    .access = SfsAccess,
    .create = detail::SfsCreate,
    .utimens = SfsUtimens,
    .fallocate = detail::SfsFallocate,
};

}  // namespace clio::cte::fuse::sfs

#endif  // defined(__linux__)
