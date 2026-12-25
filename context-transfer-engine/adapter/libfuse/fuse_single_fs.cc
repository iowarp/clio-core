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
 * @file fuse_single_fs.cc
 * CLIO_FS_BACKEND=single_fs: single_fs behind FUSE's low-level API. The
 * namespace lives in this process (clio::cte::single_fs::Fs, a memory-bounded
 * cache of CTE blobs); the kernel is the cache layer in front of it:
 *   - entries, negative entries and attributes are cached for a long
 *     timeout: every change on a single node goes through this mount, so
 *     the kernel's copies never go stale behind its back;
 *   - file pages stay cached across opens (keep_cache), and with the
 *     writeback cache the kernel coalesces small writes into large ones;
 *   - directory listings are cached (cache_readdir) and ride with
 *     attributes (readdirplus);
 *   - lookup counts are the kernel's references: an unlinked file is freed
 *     at its last forget or release.
 * Environment:
 *   CLIO_SINGLE_FS_CORE_POOL   the CTE core (chain top) pool id, "major.minor"
 *   CLIO_SINGLE_FS_NAME        the filesystem's tag prefix (default "sfs")
 *   CLIO_SINGLE_FS_CACHE_MB    the namespace cache budget (default 256)
 *   CLIO_SINGLE_FS_TIMEOUT_S   kernel entry/attr cache timeout (default 3600)
 *   CLIO_SINGLE_FS_WRITEBACK_CACHE=0  turn off the kernel writeback cache
 *   CLIO_SINGLE_FS_STATS_S     log a cache/free-pipeline stats line this often
 */

// Linux only: macFUSE's low-level API differs (see CMakeLists.txt).
#if defined(__linux__)

#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 35
#endif

#include <fuse3/fuse_lowlevel.h>

#include <fcntl.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <clio_cte/single_fs/fs.h>
#include <clio_runtime/clio_runtime.h>

#include "fuse_single_fs.h"

namespace clio::cte::fuse::single_fs {

namespace {

namespace sfs = clio::cte::single_fs;
using sfs::u32;
using sfs::u64;

std::unique_ptr<sfs::Fs> g_fs;
double g_timeout = 3600.0;
bool g_writeback = true;
struct fuse_session *g_se = nullptr;  ///< for page drops (DioDropper)

/**
 * Drops the kernel's pages of a range written with O_DIRECT, on its own
 * thread (#1548, the #1028 fix of fuse_hash/fuse_cte). The kernel drops
 * them after a synchronous direct write but not after an asynchronous one
 * (io_submit: generic_file_direct_write skips the second invalidation), so
 * pages a buffered reader brought in during the write would keep the old
 * bytes (xfstests generic/451). Its own thread: a drop can wait on a page
 * lock the kernel holds until this write's reply, so the write waits only
 * a bounded time for it.
 */
class DioDropper {
 public:
  /** Start the thread. */
  void Start() {
    run_ = true;
    thread_ = std::thread([this] { Loop(); });
  }
  /** Stop the thread (pending drops are skipped). */
  void Stop() {
    {
      std::lock_guard<std::mutex> g(mu_);
      run_ = false;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  /**
   * Drop the pages of [off, off + len) and wait for it, at most kWaitMs.
   * @param ino the inode
   * @param off first byte
   * @param len bytes (0: to the end of the file)
   */
  void DropAndWait(fuse_ino_t ino, off_t off, off_t len) {
    std::unique_lock<std::mutex> l(mu_);
    if (!run_) return;
    q_.push_back(Drop{ino, off, len});
    const u64 seq = ++queued_;
    cv_.notify_all();
    done_cv_.wait_for(l, std::chrono::milliseconds(kWaitMs),
                      [&] { return done_ >= seq || !run_; });
  }

 private:
  /** One range to drop. */
  struct Drop {
    fuse_ino_t ino;
    off_t off;
    off_t len;
  };
  /** Longest a write waits for its drop (ms). */
  static constexpr int kWaitMs = 50;

  /** Apply queued drops until Stop. */
  void Loop() {
    std::unique_lock<std::mutex> l(mu_);
    while (run_) {
      if (q_.empty()) {
        cv_.wait(l);
        continue;
      }
      const Drop d = q_.front();
      q_.pop_front();
      l.unlock();
      if (g_se != nullptr) {
        fuse_lowlevel_notify_inval_inode(g_se, d.ino, d.off, d.len);
      }
      l.lock();
      ++done_;
      done_cv_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::deque<Drop> q_;
  u64 queued_ = 0;
  u64 done_ = 0;
  bool run_ = false;
  std::thread thread_;
};

DioDropper g_dio;

/** An unsigned environment value, or `def`. */
unsigned long EnvUl(const char *name, unsigned long def) {
  const char *e = std::getenv(name);
  if (e == nullptr || *e == '\0') return def;
  return std::strtoul(e, nullptr, 10);
}

/** FUSE's mode bits for one of our types. */
mode_t TypeBits(u32 type) {
  switch (type) {
    case sfs::kTypeDir:
      return S_IFDIR;
    case sfs::kTypeSymlink:
      return S_IFLNK;
    default:
      return S_IFREG;
  }
}

/** Fill a struct stat from our attributes. */
void ToStat(const sfs::Attr &a, struct stat *st) {
  std::memset(st, 0, sizeof(*st));
  st->st_ino = a.ino;
  st->st_mode = TypeBits(a.type) | (a.mode & 07777);
  st->st_nlink = a.nlink;
  st->st_uid = a.uid;
  st->st_gid = a.gid;
  st->st_size = static_cast<off_t>(a.size);
  st->st_blksize = 4096;
  st->st_blocks = static_cast<blkcnt_t>((a.size + 511) / 512);
  auto ts = [](u64 ns) {
    struct timespec t;
    t.tv_sec = static_cast<time_t>(ns / 1000000000ull);
    t.tv_nsec = static_cast<long>(ns % 1000000000ull);
    return t;
  };
  st->st_atim = ts(a.atime);
  st->st_mtim = ts(a.mtime);
  st->st_ctim = ts(a.ctime);
}

/** An entry reply (one lookup reference was counted for it). */
void ReplyEntry(fuse_req_t req, const sfs::Attr &a) {
  struct fuse_entry_param e;
  std::memset(&e, 0, sizeof(e));
  e.ino = a.ino;
  e.generation = 1;
  ToStat(a, &e.attr);
  e.attr_timeout = g_timeout;
  e.entry_timeout = g_timeout;
  if (fuse_reply_entry(req, &e) != 0) g_fs->Forget(a.ino, 1);
}

/** Create a node and reply with its entry. */
void MakeNode(fuse_req_t req, fuse_ino_t parent, const char *name, u32 type,
              mode_t mode, const std::string &target) {
  const struct fuse_ctx *ctx = fuse_req_ctx(req);
  sfs::Attr a;
  bool created = false;
  const int rc = g_fs->Create(parent, name, type, mode & ~ctx->umask, ctx->uid,
                              ctx->gid, target, /*excl=*/true, &a, &created);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  ReplyEntry(req, a);
}

void Init(void *, struct fuse_conn_info *conn) {
  // The kernel caches what it can; this process only answers misses.
  if (conn->capable & FUSE_CAP_READDIRPLUS) {
    conn->want |= FUSE_CAP_READDIRPLUS;
  }
  if (conn->capable & FUSE_CAP_READDIRPLUS_AUTO) {
    conn->want &= ~FUSE_CAP_READDIRPLUS_AUTO;  // always plus: attrs ride free
  }
  if (g_writeback && (conn->capable & FUSE_CAP_WRITEBACK_CACHE)) {
    conn->want |= FUSE_CAP_WRITEBACK_CACHE;
  }
  if (conn->capable & FUSE_CAP_PARALLEL_DIROPS) {
    conn->want |= FUSE_CAP_PARALLEL_DIROPS;
  }
  if (conn->capable & FUSE_CAP_CACHE_SYMLINKS) {
    conn->want |= FUSE_CAP_CACHE_SYMLINKS;
  }
  if (conn->capable & FUSE_CAP_ASYNC_READ) conn->want |= FUSE_CAP_ASYNC_READ;
  // Nothing changes behind the kernel's back on one node: do not drop the
  // page cache on every attribute refresh.
  conn->want &= ~FUSE_CAP_AUTO_INVAL_DATA;
  conn->max_write = 1u << 20;
  conn->max_readahead = 1u << 20;
}

void Destroy(void *) {
  if (g_fs) g_fs->Unmount();
}

void Lookup(fuse_req_t req, fuse_ino_t parent, const char *name) {
  sfs::Attr a;
  const int rc = g_fs->Lookup(parent, name, &a);
  if (rc == ENOENT) {
    // A negative entry: the kernel remembers the name is absent.
    struct fuse_entry_param e;
    std::memset(&e, 0, sizeof(e));
    e.entry_timeout = g_timeout;
    fuse_reply_entry(req, &e);
    return;
  }
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  ReplyEntry(req, a);
}

void Forget(fuse_req_t req, fuse_ino_t ino, uint64_t n) {
  g_fs->Forget(ino, n);
  fuse_reply_none(req);
}

void ForgetMulti(fuse_req_t req, size_t count,
                 struct fuse_forget_data *forgets) {
  for (size_t i = 0; i < count; ++i) {
    g_fs->Forget(forgets[i].ino, forgets[i].nlookup);
  }
  fuse_reply_none(req);
}

void GetAttr(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *) {
  sfs::Attr a;
  const int rc = g_fs->GetAttr(ino, &a);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  struct stat st;
  ToStat(a, &st);
  fuse_reply_attr(req, &st, g_timeout);
}

/** Nanoseconds of a timespec (UTIME_NOW: now). */
u64 Ns(const struct timespec &t, bool now) {
  if (now) {
    struct timespec n;
    clock_gettime(CLOCK_REALTIME, &n);
    return static_cast<u64>(n.tv_sec) * 1000000000ull +
           static_cast<u64>(n.tv_nsec);
  }
  return static_cast<u64>(t.tv_sec) * 1000000000ull +
         static_cast<u64>(t.tv_nsec);
}

void SetAttr(fuse_req_t req, fuse_ino_t ino, struct stat *attr, int to_set,
             struct fuse_file_info *) {
  u32 mask = 0;
  sfs::Attr in;
  if (to_set & FUSE_SET_ATTR_MODE) {
    mask |= sfs::kSetMode;
    in.mode = attr->st_mode & 07777;
  }
  if (to_set & FUSE_SET_ATTR_UID) {
    mask |= sfs::kSetUid;
    in.uid = attr->st_uid;
  }
  if (to_set & FUSE_SET_ATTR_GID) {
    mask |= sfs::kSetGid;
    in.gid = attr->st_gid;
  }
  if (to_set & FUSE_SET_ATTR_SIZE) {
    mask |= sfs::kSetSize;
    in.size = static_cast<u64>(attr->st_size);
  }
  if (to_set & (FUSE_SET_ATTR_ATIME | FUSE_SET_ATTR_ATIME_NOW)) {
    mask |= sfs::kSetAtime;
    in.atime = Ns(attr->st_atim, to_set & FUSE_SET_ATTR_ATIME_NOW);
  }
  if (to_set & (FUSE_SET_ATTR_MTIME | FUSE_SET_ATTR_MTIME_NOW)) {
    mask |= sfs::kSetMtime;
    in.mtime = Ns(attr->st_mtim, to_set & FUSE_SET_ATTR_MTIME_NOW);
  }
  sfs::Attr out;
  const int rc = g_fs->SetAttr(ino, mask, in, &out);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  struct stat st;
  ToStat(out, &st);
  fuse_reply_attr(req, &st, g_timeout);
}

void Mkdir(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode) {
  MakeNode(req, parent, name, sfs::kTypeDir, mode, "");
}

void Mknod(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
           dev_t) {
  if (!S_ISREG(mode)) {
    fuse_reply_err(req, EPERM);  // devices, fifos and sockets: not stored
    return;
  }
  MakeNode(req, parent, name, sfs::kTypeFile, mode, "");
}

void Symlink(fuse_req_t req, const char *link, fuse_ino_t parent,
             const char *name) {
  MakeNode(req, parent, name, sfs::kTypeSymlink, 0777, link);
}

void Link(fuse_req_t req, fuse_ino_t ino, fuse_ino_t parent,
          const char *name) {
  sfs::Attr a;
  const int rc = g_fs->Link(ino, parent, name, &a);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  ReplyEntry(req, a);
}

void Unlink(fuse_req_t req, fuse_ino_t parent, const char *name) {
  fuse_reply_err(req, g_fs->Unlink(parent, name));
}

void Rmdir(fuse_req_t req, fuse_ino_t parent, const char *name) {
  fuse_reply_err(req, g_fs->Rmdir(parent, name));
}

void Rename(fuse_req_t req, fuse_ino_t parent, const char *name,
            fuse_ino_t newparent, const char *newname, unsigned int flags) {
  fuse_reply_err(req, g_fs->Rename(parent, name, newparent, newname, flags));
}

void Readlink(fuse_req_t req, fuse_ino_t ino) {
  std::string t;
  const int rc = g_fs->Readlink(ino, &t);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  fuse_reply_readlink(req, t.c_str());
}

/** What fh points to: flush and fsync requests carry no open flags. */
struct Handle {
  bool writer = false;  ///< opened with write access: its close lands the data
  u64 lost_seen = 0;    ///< data losses it has reported (Fs::SampleLost)
};

/** @return the handle of a request, or nullptr */
Handle *HandleOf(struct fuse_file_info *fi) {
  return fi == nullptr ? nullptr : reinterpret_cast<Handle *>(fi->fh);
}

/** Handle state common to open and create. */
void SetOpenFlags(struct fuse_file_info *fi, fuse_ino_t ino) {
  fi->keep_cache = 1;  // pages stay valid across opens
  auto *h = new Handle;
  h->writer = (fi->flags & O_ACCMODE) != O_RDONLY;
  h->lost_seen = g_fs->SampleLost(ino);
  fi->fh = reinterpret_cast<uint64_t>(h);
}

void Open(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  // With the writeback cache the kernel may read pages of a file opened
  // write-only; it asks for O_RDWR semantics.
  const int rc = g_fs->Open(ino, fi->flags);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  SetOpenFlags(fi, ino);
  if (fuse_reply_open(req, fi) != 0) {
    delete HandleOf(fi);
    g_fs->Release(ino);
  }
}

void Create(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
            struct fuse_file_info *fi) {
  const struct fuse_ctx *ctx = fuse_req_ctx(req);
  sfs::Attr a;
  bool created = false;
  int rc = g_fs->Create(parent, name, sfs::kTypeFile, mode & ~ctx->umask,
                        ctx->uid, ctx->gid, "", (fi->flags & O_EXCL) != 0, &a,
                        &created);
  if (rc == 0) {
    // A new file is empty: no truncate to do.
    rc = g_fs->Open(a.ino, created ? (fi->flags & ~O_TRUNC) : fi->flags);
    if (rc != 0) g_fs->Forget(a.ino, 1);
  }
  if (rc == 0 && !created) rc = g_fs->GetAttr(a.ino, &a);  // after O_TRUNC
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  SetOpenFlags(fi, a.ino);
  struct fuse_entry_param e;
  std::memset(&e, 0, sizeof(e));
  e.ino = a.ino;
  e.generation = 1;
  ToStat(a, &e.attr);
  e.attr_timeout = g_timeout;
  e.entry_timeout = g_timeout;
  if (fuse_reply_create(req, &e, fi) != 0) {
    delete HandleOf(fi);
    g_fs->Release(a.ino);
    g_fs->Forget(a.ino, 1);
  }
}

void Read(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
          struct fuse_file_info *) {
  std::vector<char> buf(size);
  const auto n = g_fs->Read(ino, static_cast<u64>(off), size, buf.data());
  if (n < 0) {
    fuse_reply_err(req, static_cast<int>(-n));
    return;
  }
  fuse_reply_buf(req, buf.data(), static_cast<size_t>(n));
}

void Write(fuse_req_t req, fuse_ino_t ino, const char *buf, size_t size,
           off_t off, struct fuse_file_info *fi) {
  // Without the writeback cache the kernel passes O_APPEND writes at its
  // cached size; the size lock makes the append exact here instead.
  const bool append = !g_writeback && (fi->flags & O_APPEND) != 0;
  const auto n = append ? g_fs->Append(ino, buf, size)
                        : g_fs->Write(ino, static_cast<u64>(off), buf, size);
  if (n < 0) {
    fuse_reply_err(req, static_cast<int>(-n));
    return;
  }
  // An O_DIRECT write (not the kernel's writeback of its own pages): drop
  // the range's pages after the bytes are stored, before the reply, so a
  // read that raced the write goes back to the store (#1548).
  if (n > 0 && !fi->writepage && (fi->flags & O_DIRECT) != 0) {
    g_dio.DropAndWait(ino, append ? 0 : off, append ? 0 : n);
  }
  fuse_reply_write(req, static_cast<size_t>(n));
}

void Flush(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  // close of a handle that may have written reports a write the store could
  // not hold (ENOSPC) once it is known; it does not wait for the bytes to
  // land, so a later failure surfaces at fsync or a later close.
  Handle *h = HandleOf(fi);
  if (h == nullptr || !h->writer) {
    fuse_reply_err(req, 0);
    return;
  }
  fuse_reply_err(req, g_fs->Flush(ino, &h->lost_seen));
}

void Release(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  delete HandleOf(fi);
  g_fs->Release(ino);
  fuse_reply_err(req, 0);
}

void Fsync(fuse_req_t req, fuse_ino_t ino, int, struct fuse_file_info *fi) {
  Handle *h = HandleOf(fi);
  fuse_reply_err(req, g_fs->Fsync(ino, h == nullptr ? nullptr : &h->lost_seen));
}

void OpenDir(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  sfs::Attr a;
  const int rc = g_fs->GetAttr(ino, &a);
  if (rc != 0 || a.type != sfs::kTypeDir) {
    fuse_reply_err(req, rc != 0 ? rc : ENOTDIR);
    return;
  }
  fi->cache_readdir = 1;  // the kernel keeps the listing until it changes
  fi->keep_cache = 1;
  fuse_reply_open(req, fi);
}

/** The cookies of "." and ".." (entry cookies are >= 3). */
constexpr off_t kDotCookie = 1;
constexpr off_t kDotDotCookie = 2;

/** readdir / readdirplus into one reply buffer. */
void EmitDir(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
             bool plus) {
  std::vector<char> buf(size);
  size_t used = 0;
  auto add = [&](const char *name, const sfs::Attr &a, off_t next) {
    struct stat st;
    ToStat(a, &st);
    size_t need = 0;
    if (plus) {
      struct fuse_entry_param e;
      std::memset(&e, 0, sizeof(e));
      e.ino = a.ino;
      e.generation = 1;
      e.attr = st;
      e.attr_timeout = g_timeout;
      e.entry_timeout = g_timeout;
      need = fuse_add_direntry_plus(req, buf.data() + used, size - used, name,
                                    &e, next);
    } else {
      need = fuse_add_direntry(req, buf.data() + used, size - used, name, &st,
                               next);
    }
    if (need > size - used) return false;
    used += need;
    return true;
  };
  sfs::Attr self;
  int rc = g_fs->GetAttr(ino, &self);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  // "." and ".." are not looked up by the kernel (no reference to count).
  if (off < kDotCookie) {
    if (!add(".", self, kDotCookie)) goto done;
    off = kDotCookie;
  }
  if (off < kDotDotCookie) {
    sfs::Attr dd = self;  // the parent's attributes are not needed here
    if (!add("..", dd, kDotDotCookie)) goto done;
    off = kDotDotCookie;
  }
  {
    std::vector<sfs::DirItem> items;
    rc = g_fs->Readdir(ino, static_cast<u64>(off), 256, &items);
    if (rc != 0) {
      fuse_reply_err(req, rc);
      return;
    }
    for (const auto &it : items) {
      sfs::Attr a;
      if (plus) {
        // A plus entry counts a lookup, like a lookup reply.
        if (g_fs->Lookup(ino, it.name, &a) != 0) continue;  // gone since
      } else {
        a.ino = it.ino;
        a.type = it.type;
      }
      if (!add(it.name.c_str(), a, static_cast<off_t>(it.cookie))) {
        if (plus) g_fs->Forget(a.ino, 1);
        break;
      }
    }
  }
done:
  fuse_reply_buf(req, buf.data(), used);
}

void ReadDir(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
             struct fuse_file_info *) {
  EmitDir(req, ino, size, off, false);
}

void ReadDirPlus(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
                 struct fuse_file_info *) {
  EmitDir(req, ino, size, off, true);
}

void ReleaseDir(fuse_req_t req, fuse_ino_t, struct fuse_file_info *) {
  fuse_reply_err(req, 0);
}

void FsyncDir(fuse_req_t req, fuse_ino_t ino, int, struct fuse_file_info *) {
  fuse_reply_err(req, g_fs->Fsync(ino));
}

void StatFs(fuse_req_t req, fuse_ino_t) {
  struct statvfs sv;
  std::memset(&sv, 0, sizeof(sv));
  sv.f_bsize = 4096;
  sv.f_frsize = 4096;
  // Capacity is the CTE's, shared with every other user of the core; the
  // values here only have to let df and space checks proceed.
  sv.f_blocks = sv.f_bfree = sv.f_bavail = u64(1) << 38;
  sv.f_files = sv.f_ffree = sv.f_favail = u64(1) << 40;
  sv.f_namemax = sfs::kMaxName;
  fuse_reply_statfs(req, &sv);
}

void SetXattr(fuse_req_t req, fuse_ino_t ino, const char *name,
              const char *value, size_t size, int flags) {
  fuse_reply_err(req, g_fs->SetXattr(ino, name, std::string(value, size),
                                     flags));
}

/** Reply to a get/list xattr with its size-probe convention. */
void ReplyXattr(fuse_req_t req, int rc, const std::string &v, size_t size) {
  if (rc != 0) {
    fuse_reply_err(req, rc);
  } else if (size == 0) {
    fuse_reply_xattr(req, v.size());
  } else if (v.size() > size) {
    fuse_reply_err(req, ERANGE);
  } else {
    fuse_reply_buf(req, v.data(), v.size());
  }
}

void GetXattr(fuse_req_t req, fuse_ino_t ino, const char *name, size_t size) {
  std::string v;
  ReplyXattr(req, g_fs->GetXattr(ino, name, &v), v, size);
}

void ListXattr(fuse_req_t req, fuse_ino_t ino, size_t size) {
  std::string v;
  ReplyXattr(req, g_fs->ListXattr(ino, &v), v, size);
}

void RemoveXattr(fuse_req_t req, fuse_ino_t ino, const char *name) {
  fuse_reply_err(req, g_fs->RemoveXattr(ino, name));
}

void Fallocate(fuse_req_t req, fuse_ino_t ino, int mode, off_t off,
               off_t len, struct fuse_file_info *) {
  if (mode != 0) {
    fuse_reply_err(req, EOPNOTSUPP);  // only plain allocation (size growth)
    return;
  }
  fuse_reply_err(req, g_fs->Allocate(ino, static_cast<u64>(off + len)));
}

const struct fuse_lowlevel_ops kOps = [] {
  struct fuse_lowlevel_ops ops = {};
  ops.init = Init;
  ops.destroy = Destroy;
  ops.lookup = Lookup;
  ops.forget = Forget;
  ops.forget_multi = ForgetMulti;
  ops.getattr = GetAttr;
  ops.setattr = SetAttr;
  ops.readlink = Readlink;
  ops.mknod = Mknod;
  ops.mkdir = Mkdir;
  ops.unlink = Unlink;
  ops.rmdir = Rmdir;
  ops.symlink = Symlink;
  ops.rename = Rename;
  ops.link = Link;
  ops.open = Open;
  ops.read = Read;
  ops.write = Write;
  ops.flush = Flush;
  ops.release = Release;
  ops.fsync = Fsync;
  ops.opendir = OpenDir;
  ops.readdir = ReadDir;
  ops.readdirplus = ReadDirPlus;
  ops.releasedir = ReleaseDir;
  ops.fsyncdir = FsyncDir;
  ops.statfs = StatFs;
  ops.setxattr = SetXattr;
  ops.getxattr = GetXattr;
  ops.listxattr = ListXattr;
  ops.removexattr = RemoveXattr;
  ops.create = Create;
  ops.fallocate = Fallocate;
  return ops;
}();

/**
 * Mount the namespace (before the kernel mount: fail early).
 * @param pre_mount called with the constructed Fs before it mounts (may be
 *        empty)
 * @return true on success
 */
bool MountFs(const PreMount &pre_mount) {
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true)) {
    std::fprintf(stderr, "clio_cte_fuse: CLIO_INIT failed\n");
    return false;
  }
  sfs::Options opt;
  const char *pool = std::getenv("CLIO_SINGLE_FS_CORE_POOL");
  unsigned major = 512;
  unsigned minor = 0;
  if (pool != nullptr && *pool != '\0' &&
      std::sscanf(pool, "%u.%u", &major, &minor) != 2) {
    std::fprintf(stderr, "clio_cte_fuse: CLIO_SINGLE_FS_CORE_POOL=%s is not "
                 "major.minor\n", pool);
    return false;
  }
  opt.core = clio::run::PoolId(major, minor);
  if (const char *n = std::getenv("CLIO_SINGLE_FS_NAME")) {
    if (*n != '\0') opt.name = n;
  }
  opt.cache_bytes = EnvUl("CLIO_SINGLE_FS_CACHE_MB", 256) << 20;
  opt.stats_s = static_cast<u32>(EnvUl("CLIO_SINGLE_FS_STATS_S", 0));
  opt.convert_old = EnvUl("CLIO_SINGLE_FS_CONVERT", 0) != 0;
  g_timeout = static_cast<double>(EnvUl("CLIO_SINGLE_FS_TIMEOUT_S", 3600));
  g_writeback = EnvUl("CLIO_SINGLE_FS_WRITEBACK_CACHE", 1) != 0;
  g_fs = std::make_unique<sfs::Fs>(opt);
  if (pre_mount) pre_mount(g_fs.get());
  const int rc = g_fs->Mount();
  if (rc != 0) {
    std::fprintf(stderr, "clio_cte_fuse: single_fs mount of '%s' on pool %u.%u "
                 "failed: %s\n", opt.name.c_str(), major, minor,
                 std::strerror(rc));
    return false;
  }
  return true;
}

}  // namespace

bool Requested() {
  const char *e = std::getenv("CLIO_FS_BACKEND");
  return e != nullptr && std::strcmp(e, "single_fs") == 0;
}

int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions) {
  return MainWithHook(argc, argv, max_threads, default_permissions, PreMount(),
                      "single_fs");
}

int MainWithHook(int argc, char *argv[], unsigned max_threads,
                 bool default_permissions, const PreMount &pre_mount,
                 const char *backend) {
  // An allocated copy: fuse_opt_add_arg only appends to one.
  struct fuse_args args = FUSE_ARGS_INIT(0, nullptr);
  for (int i = 0; i < argc; ++i) fuse_opt_add_arg(&args, argv[i]);
  if (default_permissions) fuse_opt_add_arg(&args, "-odefault_permissions");
  struct fuse_cmdline_opts opts;
  if (fuse_parse_cmdline(&args, &opts) != 0) return 1;
  if (opts.show_help || opts.mountpoint == nullptr) {
    std::printf("usage: %s [options] <mountpoint>\n", argv[0]);
    fuse_cmdline_help();
    fuse_lowlevel_help();
    free(opts.mountpoint);
    fuse_opt_free_args(&args);
    return opts.show_help ? 0 : 1;
  }
  if (!MountFs(pre_mount)) {
    free(opts.mountpoint);
    fuse_opt_free_args(&args);
    return 1;
  }
  std::fprintf(stderr, "clio_cte_fuse: backend %s (CLIO_FS_BACKEND)\n",
               backend);
  int rc = 1;
  struct fuse_session *se =
      fuse_session_new(&args, &kOps, sizeof(kOps), nullptr);
  if (se != nullptr && fuse_set_signal_handlers(se) == 0) {
    if (fuse_session_mount(se, opts.mountpoint) == 0) {
      fuse_daemonize(opts.foreground);
      g_se = se;
      g_dio.Start();
      if (opts.singlethread) {
        rc = fuse_session_loop(se);
      } else {
        struct fuse_loop_config config;
        std::memset(&config, 0, sizeof(config));
        config.clone_fd = opts.clone_fd;
        config.max_idle_threads = max_threads > 0 ? max_threads : 10;
        rc = fuse_session_loop_mt(se, &config);
      }
      g_dio.Stop();
      g_se = nullptr;
      fuse_session_unmount(se);
    }
    fuse_remove_signal_handlers(se);
  }
  if (se != nullptr) fuse_session_destroy(se);
  if (g_fs) g_fs->Unmount();  // destroy already ran when the session did
  g_fs.reset();
  free(opts.mountpoint);
  fuse_opt_free_args(&args);
  return rc != 0 ? 1 : 0;
}

}  // namespace clio::cte::fuse::single_fs

#endif  // defined(__linux__)
