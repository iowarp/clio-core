/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file generic_fs.h
 * GenericFs: the one filesystem client the I/O interceptors link (#1509).
 *
 * GenericFs serves whichever filesystem the deployment composes: on the
 * first clio:: call it asks the runtime for the one pool that is CLIO_FS --
 * by default "filesystem", the interface every filesystem module declares
 * (CLIO_MOD_INTERFACES, #1518), so any composed filesystem matches; a module
 * or pool name picks one when several are composed -- loads that pool's
 * client (PoolManager::GetPoolClient<Filesystem>) and forwards every call
 * to it. Nothing here names a filesystem module, and nothing here touches pages
 * or blobs: data written through it is exactly what that module writes for
 * any other client of the pool.
 */

#ifndef CLIO_CTE_GENERIC_FS_GENERIC_FS_H_
#define CLIO_CTE_GENERIC_FS_GENERIC_FS_H_

#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "clio_cte/generic_fs/api.h"
#include "clio_cte/generic_fs/filesystem.h"

namespace clio::cte::fs {

// ---- clio:: path marker (opt-in interception) -----------------------------
// A path is the filesystem's iff one of its components starts with "clio::";
// the marker is stripped before the path reaches the filesystem.

static constexpr char kClioPrefix[] = "clio::";
static constexpr size_t kClioPrefixLen = sizeof(kClioPrefix) - 1;

/** Byte offset where "clio::" starts a path component, or npos. */
inline size_t FindClioPrefix(const std::string &path) {
  if (path.compare(0, kClioPrefixLen, kClioPrefix) == 0) return 0;
  for (size_t cur = path.find('/'); cur != std::string::npos;
       cur = path.find('/', cur + 1)) {
    if (path.compare(cur + 1, kClioPrefixLen, kClioPrefix) == 0) {
      return cur + 1;
    }
  }
  return std::string::npos;
}

/** Whether a path carries the clio:: marker. */
inline bool HasClioPrefix(const std::string &path) {
  return FindClioPrefix(path) != std::string::npos;
}

/** The path without its clio:: marker. */
inline std::string StripClioPrefix(const std::string &path) {
  const size_t pos = FindClioPrefix(path);
  if (pos == std::string::npos) return path;
  return path.substr(0, pos) + path.substr(pos + kClioPrefixLen);
}

class CLIO_CTE_GFS_API GenericFs {
 public:
  /** A path is intercepted iff it carries the clio:: marker. */
  static bool IsPathTracked(const std::string &path) {
    return HasClioPrefix(path);
  }

  /**
   * Whether fd is one of the filesystem's. Never brings the client up: an
   * interceptor asks this of every descriptor the program uses.
   */
  bool IsFdTracked(int fd) {
    Filesystem *f = fs_.load(std::memory_order_acquire);
    return f != nullptr && f->IsFdTracked(fd);
  }

  int OpenFd(const std::string &raw_path, int flags, int mode);
  FsSsize ReadFd(int fd, void *buf, size_t count);
  FsSsize WriteFd(int fd, const void *buf, size_t count);
  FsSsize PreadFd(int fd, void *buf, size_t count, FsOff offset);
  FsSsize PwriteFd(int fd, const void *buf, size_t count, FsOff offset);
  FsOff SeekFd(int fd, FsOff offset, int whence);
  FsOff TellFd(int fd);
  FsOff SizeFd(int fd);
  int CloseFd(int fd);
  int SyncFd(int fd);
  int FtruncateFd(int fd, FsOff length);
  int TruncatePath(const std::string &raw_path, FsOff length);
  int RemovePath(const std::string &raw_path);
  int RenamePath(const std::string &raw_src, const std::string &raw_dst);
  int ReaddirPath(const std::string &raw_path, std::vector<std::string> *out);

  /** fstat(2) into the caller's own stat struct. */
  template <typename StatT>
  int StatFd(int fd, StatT *buf) {
    FsStat st;
    Filesystem *f = Opened();
    if (f == nullptr) return -1;
    if (f->StatFdInfo(fd, &st) != 0) return -1;
    CopyStat(st, buf);
    return 0;
  }

  /** stat(2) of a clio:: path into the caller's own stat struct. */
  template <typename StatT>
  int StatPath(const std::string &raw_path, StatT *buf) {
    FsStat st;
    Filesystem *f = Connected();
    if (f == nullptr || f->StatPathInfo(StripClioPrefix(raw_path), &st) != 0) {
      std::memset(buf, 0, sizeof(StatT));
      return -1;
    }
    CopyStat(st, buf);
    return 0;
  }

  /**
   * The filesystem, connected on first use.
   * @return null (errno EIO) if the pool or its module cannot be reached
   */
  Filesystem *Connected();

  /** The interface a filesystem module declares (CLIO_MOD_INTERFACES) */
  static constexpr const char *kInterface = "filesystem";

  /**
   * What to serve: CLIO_FS (an interface, module or pool name), else
   * kInterface -- whichever filesystem is composed.
   */
  static std::string Wanted();

 private:
  /** The filesystem for a call on an already-open fd (errno EBADF if none). */
  Filesystem *Opened() {
    Filesystem *f = fs_.load(std::memory_order_acquire);
    if (f == nullptr) errno = EBADF;
    return f;
  }

  /** Copy an FsStat into whatever stat struct the caller has. */
  template <typename StatT>
  static void CopyStat(const FsStat &st, StatT *buf) {
    std::memset(buf, 0, sizeof(StatT));
    buf->st_dev = static_cast<decltype(buf->st_dev)>(st.st_dev);
    buf->st_ino = static_cast<decltype(buf->st_ino)>(st.st_ino);
    buf->st_mode = static_cast<decltype(buf->st_mode)>(st.st_mode);
    buf->st_nlink = static_cast<decltype(buf->st_nlink)>(st.st_nlink);
    buf->st_uid = static_cast<decltype(buf->st_uid)>(st.st_uid);
    buf->st_gid = static_cast<decltype(buf->st_gid)>(st.st_gid);
    buf->st_size = static_cast<decltype(buf->st_size)>(st.st_size);
    // POSIX extensions MSVC's struct stat lacks: filled where they exist.
    if constexpr (requires { buf->st_blksize; }) {
      buf->st_blksize = static_cast<decltype(buf->st_blksize)>(st.st_blksize);
    }
    if constexpr (requires { buf->st_blocks; }) {
      buf->st_blocks = static_cast<decltype(buf->st_blocks)>(st.st_blocks);
    }
  }

  std::atomic<Filesystem *> fs_{nullptr};
  std::mutex connect_mu_;
};

/** The process-wide GenericFs. */
CLIO_CTE_GFS_API GenericFs *GetGenericFs();

}  // namespace clio::cte::fs

#define CLIO_GENERIC_FS (::clio::cte::fs::GetGenericFs())

#endif  // CLIO_CTE_GENERIC_FS_GENERIC_FS_H_
