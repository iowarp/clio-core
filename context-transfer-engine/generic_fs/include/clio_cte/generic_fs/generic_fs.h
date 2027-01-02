/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file generic_fs.h
 * GenericFs: the one filesystem client the I/O interceptors link (#1509).
 *
 * GenericFs::Create(pool) connects to an arbitrary filesystem chimod by
 * pool name: PoolManager::GetPoolClient<Filesystem>(pool) asks the runtime
 * for the client library of the module that runs the pool, loads it,
 * instantiates its client and casts it to Filesystem; GenericFs then calls
 * that client's Create(pool) and forwards every call to it. The pool is
 * CLIO_FS_POOL (a name or "major.minor"), else kDefaultPool; the first
 * clio:: call creates it lazily. Nothing here names a filesystem module, and nothing here touches pages
 * or blobs: data written through it is exactly what that module writes for
 * any other client of the pool.
 */

#ifndef CLIO_CTE_GENERIC_FS_GENERIC_FS_H_
#define CLIO_CTE_GENERIC_FS_GENERIC_FS_H_

#include <atomic>
#include <cerrno>
#include <chrono>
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
  int MkdirPath(const std::string &raw_path, uint32_t mode);
  int RmdirPath(const std::string &raw_path);
  int SymlinkPath(const std::string &target, const std::string &raw_path);
  int ReadlinkPath(const std::string &raw_path, std::string *target);
  int LinkPath(const std::string &raw_target, const std::string &raw_link);
  int ReaddirPlusPath(const std::string &raw_path,
                      std::vector<FsDirEntry> *out);
  int FallocateFd(int fd, int mode, FsOff offset, FsOff length);
  int ChmodPath(const std::string &raw_path, uint32_t mode);
  int UtimensPath(const std::string &raw_path, int64_t atime_ns,
                  int64_t mtime_ns);
  int GetxattrPath(const std::string &raw_path, const std::string &name,
                   std::string *value);
  int SetxattrPath(const std::string &raw_path, const std::string &name,
                   const std::string &value, int flags);
  int ListxattrPath(const std::string &raw_path,
                    std::vector<std::string> *names);
  int RemovexattrPath(const std::string &raw_path, const std::string &name);
  FsSsize ReadResidentFd(int fd, void *buf, size_t count, FsOff offset);
  /**
   * The filesystem's space (Filesystem::SpaceInfo), at most a second old:
   * programs ask once per file they write, and each answer asks every node.
   * While the nodes cannot answer, the last answer stands.
   * @param out receives it
   * @return 0, or -1 with errno if there has been no answer yet
   */
  int SpaceInfo(FsSpace *out);
  /** stat(2) of a clio:: path as an FsStat. */
  int StatPathInfo(const std::string &raw_path, FsStat *out);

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
   * Connect to the filesystem pool @p pool: load the client of whichever
   * chimod runs it, cast it to Filesystem and call its Create(pool).
   * @return false if the pool, its client or its Create fails: errno EIO, or
   *         EPROTO if the runtime is another build (trying again won't help)
   */
  bool Create(const std::string &pool);

  /**
   * The filesystem, created on first use from PoolName().
   * @return null (errno as Create sets it) if the pool or its module cannot
   *         be reached
   */
  Filesystem *Connected();

  /** The pool used when CLIO_FS_POOL is unset. */
  static constexpr const char *kDefaultPool = "clio_cte_hash_fs";

  /** The pool GenericFs serves: CLIO_FS_POOL, else kDefaultPool. */
  static std::string PoolName();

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
    if constexpr (requires { buf->st_mtim.tv_nsec; }) {
      SetTs(&buf->st_atim, st.st_atime_ns);
      SetTs(&buf->st_mtim, st.st_mtime_ns);
      SetTs(&buf->st_ctim, st.st_ctime_ns);
    } else if constexpr (requires { buf->st_mtime; }) {
      buf->st_atime = static_cast<decltype(buf->st_atime)>(st.st_atime_ns / 1000000000);
      buf->st_mtime = static_cast<decltype(buf->st_mtime)>(st.st_mtime_ns / 1000000000);
      buf->st_ctime = static_cast<decltype(buf->st_ctime)>(st.st_ctime_ns / 1000000000);
    }
  }

  template <typename TsT>
  static void SetTs(TsT *ts, int64_t ns) {
    ts->tv_sec = static_cast<decltype(ts->tv_sec)>(ns / 1000000000);
    ts->tv_nsec = static_cast<decltype(ts->tv_nsec)>(ns % 1000000000);
  }

  std::atomic<Filesystem *> fs_{nullptr};
  std::mutex connect_mu_;

  std::mutex space_mu_;  ///< guards the members below
  FsSpace space_;        ///< the last answer of SpaceInfo
  bool space_valid_ = false;   ///< there is one
  bool space_asking_ = false;  ///< a caller is getting a new one
  std::chrono::steady_clock::time_point space_at_;  ///< when it was asked
};

/** The process-wide GenericFs. */
CLIO_CTE_GFS_API GenericFs *GetGenericFs();

}  // namespace clio::cte::fs

#define CLIO_GENERIC_FS (::clio::cte::fs::GetGenericFs())

#endif  // CLIO_CTE_GENERIC_FS_GENERIC_FS_H_
