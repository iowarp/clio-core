/**
 * clio_cte_fuse: mount whichever CLIO filesystem is composed (#1518).
 *
 * The mount names no filesystem. GenericFs connects to the pool named by
 * CLIO_FS_POOL (or its default): it asks the runtime for the client library
 * of the chimod that runs that pool, loads it and casts it to
 * clio::cte::fs::Filesystem. Every FUSE operation below is a call on that
 * interface, so hash_fs, single_fs, shm_hashfs, shm_singlefs, or any future
 * filesystem chimod, is mounted by the same code.
 *
 * This front end keeps no policy of its own: no data or metadata cache, no
 * chunking, no layout. The kernel's attribute and name caches are off
 * (timeouts of 0) and its page cache is dropped on every open, so each call
 * reaches the filesystem, which owns coherence and caching. A file written
 * through the mount is the same file the POSIX/STDIO/MPI-IO adapters see.
 */

#define FUSE_USE_VERSION 35

#include <fuse3/fuse.h>

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "clio_cte/generic_fs/generic_fs.h"

namespace {

using clio::cte::fs::Filesystem;
using clio::cte::fs::FsStat;
using clio::cte::fs::kFsTimeOmit;

/** The connected filesystem; set once in Init. */
Filesystem *g_fs = nullptr;

/** -errno of the last failed call (the interface returns -1 + errno). */
int Err() { return errno != 0 ? -errno : -EIO; }

/** Per-open state kept in fuse_file_info::fh. */
struct Handle {
  int fd = -1;
  bool append = false;
  std::atomic<bool> dirty{false};
};

Handle *H(const fuse_file_info *fi) {
  return reinterpret_cast<Handle *>(static_cast<uintptr_t>(fi->fh));
}

void ToStat(const FsStat &in, struct stat *st) {
  std::memset(st, 0, sizeof(*st));
  st->st_dev = static_cast<dev_t>(in.st_dev);
  st->st_ino = static_cast<ino_t>(in.st_ino);
  st->st_mode = static_cast<mode_t>(in.st_mode);
  st->st_nlink = static_cast<nlink_t>(in.st_nlink);
  st->st_uid = static_cast<uid_t>(in.st_uid);
  st->st_gid = static_cast<gid_t>(in.st_gid);
  st->st_size = static_cast<off_t>(in.st_size);
  st->st_blksize = static_cast<blksize_t>(in.st_blksize);
  st->st_blocks = static_cast<blkcnt_t>(in.st_blocks);
  st->st_atim.tv_sec = in.st_atime_ns / 1000000000;
  st->st_atim.tv_nsec = in.st_atime_ns % 1000000000;
  st->st_mtim.tv_sec = in.st_mtime_ns / 1000000000;
  st->st_mtim.tv_nsec = in.st_mtime_ns % 1000000000;
  st->st_ctim.tv_sec = in.st_ctime_ns / 1000000000;
  st->st_ctim.tv_nsec = in.st_ctime_ns % 1000000000;
}

int64_t TsNs(const timespec &ts) {
  if (ts.tv_nsec == UTIME_OMIT) return kFsTimeOmit;
  if (ts.tv_nsec == UTIME_NOW) {
    timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    return static_cast<int64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
  }
  return static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

// ---- operations ----------------------------------------------------------

void *Init(fuse_conn_info *conn, fuse_config *cfg) {
  (void)conn;
  // No caching policy here: the filesystem decides what is current.
  cfg->use_ino = 1;
  cfg->entry_timeout = 0;
  cfg->attr_timeout = 0;
  cfg->negative_timeout = 0;
  cfg->kernel_cache = 0;
  cfg->auto_cache = 0;
  // Connect after daemonizing: the runtime client's threads must live in
  // the process that serves the mount.
  // The pool may not exist yet when the mount starts with the runtime (its
  // compose still running): retry for CLIO_FUSE_CONNECT_TIMEOUT seconds.
  const char *tv = std::getenv("CLIO_FUSE_CONNECT_TIMEOUT");
  const int timeout_s = (tv != nullptr && *tv != '\0') ? std::atoi(tv) : 60;
  for (int waited = 0;; ++waited) {
    g_fs = CLIO_GENERIC_FS->Connected();
    if (g_fs != nullptr || waited >= timeout_s) break;
    sleep(1);
  }
  if (g_fs == nullptr) {
    std::fprintf(stderr,
                 "clio_cte_fuse: cannot connect to filesystem pool '%s'\n",
                 clio::cte::fs::GenericFs::PoolName().c_str());
    fuse_exit(fuse_get_context()->fuse);
  }
  return nullptr;
}

int GetAttr(const char *path, struct stat *st, fuse_file_info *fi) {
  FsStat s;
  errno = 0;
  int rc = (fi != nullptr && fi->fh != 0)
               ? g_fs->StatFdInfo(H(fi)->fd, &s)
               : g_fs->StatPathInfo(path, &s);
  if (rc != 0) return Err();
  ToStat(s, st);
  return 0;
}

int ReadDir(const char *path, void *buf, fuse_fill_dir_t filler, off_t off,
            fuse_file_info *fi, fuse_readdir_flags flags) {
  (void)off;
  (void)fi;
  (void)flags;
  std::vector<std::string> names;
  errno = 0;
  if (g_fs->ReaddirPath(path, &names) != 0) return Err();
  filler(buf, ".", nullptr, 0, static_cast<fuse_fill_dir_flags>(0));
  filler(buf, "..", nullptr, 0, static_cast<fuse_fill_dir_flags>(0));
  for (const auto &n : names) {
    if (filler(buf, n.c_str(), nullptr, 0,
               static_cast<fuse_fill_dir_flags>(0)) != 0) {
      break;
    }
  }
  return 0;
}

int Mkdir(const char *path, mode_t mode) {
  errno = 0;
  return g_fs->MkdirPath(path, mode) == 0 ? 0 : Err();
}

int Rmdir(const char *path) {
  errno = 0;
  return g_fs->RmdirPath(path) == 0 ? 0 : Err();
}

int Unlink(const char *path) {
  errno = 0;
  return g_fs->RemovePath(path) == 0 ? 0 : Err();
}

int Rename(const char *from, const char *to, unsigned int flags) {
  if (flags & RENAME_EXCHANGE) return -EINVAL;
  if (flags & RENAME_NOREPLACE) {
    FsStat s;
    if (g_fs->StatPathInfo(to, &s) == 0) return -EEXIST;
  }
  errno = 0;
  return g_fs->RenamePath(from, to) == 0 ? 0 : Err();
}

int Symlink(const char *target, const char *path) {
  errno = 0;
  return g_fs->SymlinkPath(target, path) == 0 ? 0 : Err();
}

int Readlink(const char *path, char *buf, size_t size) {
  if (size == 0) return -EINVAL;
  std::string target;
  errno = 0;
  if (g_fs->ReadlinkPath(path, &target) != 0) return Err();
  const size_t n = std::min(target.size(), size - 1);
  std::memcpy(buf, target.data(), n);
  buf[n] = '\0';
  return 0;
}

int Chmod(const char *path, mode_t mode, fuse_file_info *fi) {
  (void)fi;
  errno = 0;
  return g_fs->ChmodPath(path, mode) == 0 ? 0 : Err();
}

int Chown(const char *path, uid_t uid, gid_t gid, fuse_file_info *fi) {
  (void)fi;
  // The interface has no chown: allow a no-op to the current owner (cp -p,
  // tar), refuse a real change.
  FsStat s;
  errno = 0;
  if (g_fs->StatPathInfo(path, &s) != 0) return Err();
  if ((uid != static_cast<uid_t>(-1) && uid != s.st_uid) ||
      (gid != static_cast<gid_t>(-1) && gid != s.st_gid)) {
    return -EPERM;
  }
  return 0;
}

int Truncate(const char *path, off_t size, fuse_file_info *fi) {
  errno = 0;
  const int rc = (fi != nullptr && fi->fh != 0)
                     ? g_fs->FtruncateFd(H(fi)->fd, size)
                     : g_fs->TruncatePath(path, size);
  return rc == 0 ? 0 : Err();
}

int Utimens(const char *path, const timespec tv[2], fuse_file_info *fi) {
  (void)fi;
  timespec now[2];
  if (tv == nullptr) {
    now[0].tv_nsec = UTIME_NOW;
    now[1].tv_nsec = UTIME_NOW;
    tv = now;
  }
  errno = 0;
  return g_fs->UtimensPath(path, TsNs(tv[0]), TsNs(tv[1])) == 0 ? 0 : Err();
}

int OpenWith(const char *path, int flags, mode_t mode, fuse_file_info *fi) {
  errno = 0;
  const int fd = g_fs->OpenFd(path, flags, static_cast<int>(mode));
  if (fd < 0) return Err();
  auto *h = new Handle();
  h->fd = fd;
  h->append = (flags & O_APPEND) != 0;
  fi->fh = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
  fi->keep_cache = 0;  // the next open sees what others wrote
  return 0;
}

int Open(const char *path, fuse_file_info *fi) {
  return OpenWith(path, fi->flags, 0, fi);
}

int CreateFile(const char *path, mode_t mode, fuse_file_info *fi) {
  return OpenWith(path, fi->flags | O_CREAT, mode, fi);
}

int Read(const char *path, char *buf, size_t size, off_t off,
         fuse_file_info *fi) {
  (void)path;
  errno = 0;
  const auto n = g_fs->PreadFd(H(fi)->fd, buf, size, off);
  return n < 0 ? Err() : static_cast<int>(n);
}

int Write(const char *path, const char *buf, size_t size, off_t off,
          fuse_file_info *fi) {
  (void)path;
  Handle *h = H(fi);
  errno = 0;
  // O_APPEND: the filesystem places the bytes at its own end of file.
  const auto n = h->append ? g_fs->WriteFd(h->fd, buf, size)
                           : g_fs->PwriteFd(h->fd, buf, size, off);
  if (n < 0) return Err();
  h->dirty.store(true, std::memory_order_relaxed);
  return static_cast<int>(n);
}

int Flush(const char *path, fuse_file_info *fi) {
  (void)path;
  // close(2): what this open wrote becomes visible to the next open
  // anywhere (close-to-open), and a write error is reported here.
  Handle *h = H(fi);
  if (!h->dirty.exchange(false)) return 0;
  errno = 0;
  return g_fs->SyncFd(h->fd) == 0 ? 0 : Err();
}

int Fsync(const char *path, int datasync, fuse_file_info *fi) {
  (void)path;
  (void)datasync;
  errno = 0;
  return g_fs->SyncFd(H(fi)->fd) == 0 ? 0 : Err();
}

int Release(const char *path, fuse_file_info *fi) {
  (void)path;
  Handle *h = H(fi);
  g_fs->CloseFd(h->fd);
  delete h;
  fi->fh = 0;
  return 0;
}

int Statfs(const char *path, struct statvfs *sv) {
  (void)path;
  std::memset(sv, 0, sizeof(*sv));
  sv->f_bsize = 1 << 20;
  sv->f_frsize = 1 << 20;
  sv->f_blocks = 1ull << 30;
  sv->f_bfree = 1ull << 30;
  sv->f_bavail = 1ull << 30;
  sv->f_files = 1ull << 32;
  sv->f_ffree = 1ull << 32;
  sv->f_namemax = 255;
  return 0;
}

fuse_operations MakeOps() {
  fuse_operations ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.init = Init;
  ops.getattr = GetAttr;
  ops.readdir = ReadDir;
  ops.mkdir = Mkdir;
  ops.rmdir = Rmdir;
  ops.unlink = Unlink;
  ops.rename = Rename;
  ops.symlink = Symlink;
  ops.readlink = Readlink;
  ops.chmod = Chmod;
  ops.chown = Chown;
  ops.truncate = Truncate;
  ops.utimens = Utimens;
  ops.open = Open;
  ops.create = CreateFile;
  ops.read = Read;
  ops.write = Write;
  ops.flush = Flush;
  ops.fsync = Fsync;
  ops.release = Release;
  ops.statfs = Statfs;
  return ops;
}

}  // namespace

int main(int argc, char *argv[]) {
  const fuse_operations ops = MakeOps();
  return fuse_main(argc, argv, &ops, nullptr);
}
