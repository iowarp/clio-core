/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file filesystem.h
 * The client interface every clio filesystem module implements (#1509).
 *
 * A filesystem module's client derives from Filesystem and exports itself
 * with CLIO_CLIENT_CC. GenericFs then reaches it through the pool it serves
 * (PoolManager::GetPoolClient<Filesystem>) without naming the module, so no
 * caller -- POSIX, STDIO, MPI-IO -- links or chooses a filesystem. How a
 * module lays files out in the CTE is its own business; nothing above this
 * interface splits I/O into pages or blobs.
 *
 * Paths passed in are filesystem paths: GenericFs strips the clio:: marker
 * before calling. Descriptors are the module's own (they are only ever handed
 * back to the module that issued them). Errors follow POSIX: -1 and errno.
 */

#ifndef CLIO_CTE_GENERIC_FS_FILESYSTEM_H_
#define CLIO_CTE_GENERIC_FS_FILESYSTEM_H_


#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "clio_cte/generic_fs/api.h"

namespace clio::cte::fs {

/** 64-bit file offset (MSVC's off_t is 32 bits). */
using FsOff = int64_t;

/** Byte count / error return, mirroring ssize_t. */
using FsSsize = int64_t;

/**
 * A file's attributes, named like struct stat's members so a module can fill
 * it with the same code that fills a struct stat.
 */
struct FsStat {
  uint64_t st_dev = 0;
  uint64_t st_ino = 0;
  uint32_t st_mode = 0;
  uint64_t st_nlink = 0;
  uint32_t st_uid = 0;
  uint32_t st_gid = 0;
  int64_t st_size = 0;
  int64_t st_blksize = 0;
  int64_t st_blocks = 0;
  int64_t st_atime_ns = 0;  ///< 0 if the filesystem does not keep it
  int64_t st_mtime_ns = 0;
  int64_t st_ctime_ns = 0;
};

/** FsStat::st_mode file types, the Linux S_IF* values (Windows lacks some). */
inline constexpr uint32_t kFsModeTypeMask = 0170000;
inline constexpr uint32_t kFsModeReg = 0100000;
inline constexpr uint32_t kFsModeDir = 0040000;
inline constexpr uint32_t kFsModeLnk = 0120000;

/** FallocateFd modes, the Linux FALLOC_FL_* values. */
inline constexpr int kFsFallocKeepSize = 0x01;
inline constexpr int kFsFallocPunchHole = 0x02;
inline constexpr int kFsFallocZeroRange = 0x10;

/** One directory entry with what readdir(3) reports beside its name. */
struct FsDirEntry {
  std::string name;
  uint64_t ino = 0;   ///< the st_ino a stat of the entry reports
  uint32_t mode = 0;  ///< kFsMode* type of the entry (0 if unknown)
};

/** How much a filesystem stores in all, and how much still fits. */
struct FsSpace {
  uint64_t total_bytes = 0;
  uint64_t free_bytes = 0;
};

/** UtimensPath: leave this timestamp as it is. */
inline constexpr int64_t kFsTimeOmit = -1;

/**
 * How much a kernel mount (clio_cte_fuse) may cache in front of this
 * filesystem. The filesystem knows who else can change its files, so it
 * decides; the mount only applies the answer. The defaults cache nothing,
 * which is always correct.
 */
struct FsCacheHints {
  /** Seconds the kernel may reuse a file's attributes (stat). */
  double attr_timeout_s = 0.0;
  /** Seconds the kernel may reuse a name lookup (positive dentry). */
  double entry_timeout_s = 0.0;
  /** Seconds the kernel may remember that a name does not exist. */
  double negative_timeout_s = 0.0;
  /**
   * Keep a file's pages across opens while its size and mtime are
   * unchanged (checked at open: close-to-open, as on NFS).
   */
  bool keep_pages = false;
  /**
   * Let the kernel buffer writes and send them down in large batches. Only
   * safe when nobody else changes a file's size behind this mount: the
   * kernel then stops asking the filesystem for it.
   */
  bool writeback = false;
};

/** Has the kernel drop the pages of a file (see Filesystem::MountStarted). */
using DropPagesFn = std::function<void(uint64_t file_id)>;

/** How a kernel mount should treat one open file. */
struct FsOpenHints {
  /** Send reads and writes past the page cache, one request per call. */
  bool direct_io = false;
  /** The file, whatever name it was opened by; 0: not known, and the mount
   *  then keeps none of its pages from one open to the next. */
  uint64_t file_id = 0;
  /** DataMark::ForeignTo this mount when the file was opened. */
  uint64_t foreign = 0;
};

/**
 * Whether a process belongs to a job running on several nodes (MPI, or a
 * multi-node Slurm step), by its environment. For OpenHints: such a job's
 * ranks on other nodes are about to use the files it shares.
 * @param pid the process; 0 or one that cannot be read: false
 */
CLIO_CTE_GFS_API bool ProcessSpansNodes(int pid);

/**
 * Whether a process is one of several of a parallel job (MPI or a Slurm step),
 * on one node or more, by its environment. For OpenHints, as above.
 * @param pid the process; 0 or one that cannot be read: false
 */
CLIO_CTE_GFS_API bool ProcessInParallelJob(int pid);

/** The client interface of a filesystem module. */
class CLIO_CTE_GFS_API Filesystem {
 public:
  virtual ~Filesystem();

  /**
   * Attach this client to the filesystem pool @p pool_name (or "major.minor"
   * for its id) through the module's own Create, bind the pools it is
   * configured with, and become this process's client of the module.
   * GenericFs calls this on the client the runtime loaded for that pool.
   * @return false if the pool does not exist or cannot be served
   */
  virtual bool Create(const std::string &pool_name) = 0;

  /** Whether fd was issued by this filesystem and is still open. */
  virtual bool IsFdTracked(int fd) = 0;

  virtual int OpenFd(const std::string &path, int flags, int mode) = 0;
  virtual FsSsize ReadFd(int fd, void *buf, size_t count) = 0;
  virtual FsSsize WriteFd(int fd, const void *buf, size_t count) = 0;
  virtual FsSsize PreadFd(int fd, void *buf, size_t count, FsOff offset) = 0;
  virtual FsSsize PwriteFd(int fd, const void *buf, size_t count,
                           FsOff offset) = 0;
  virtual FsOff SeekFd(int fd, FsOff offset, int whence) = 0;
  virtual FsOff TellFd(int fd) = 0;
  virtual FsOff SizeFd(int fd) = 0;
  virtual int CloseFd(int fd) = 0;
  virtual int SyncFd(int fd) = 0;
  /**
   * close(2) of one descriptor of an open file (a mount's flush): what it
   * wrote becomes visible to the next open anywhere, and writes known to be
   * lost are reported. Not a sync: durability is SyncFd's. The default syncs,
   * which is always correct and slow.
   * @return 0, or -1 with errno
   */
  virtual int FlushFd(int fd) { return SyncFd(fd); }
  virtual int FtruncateFd(int fd, FsOff length) = 0;
  virtual int StatFdInfo(int fd, FsStat *out) = 0;

  virtual int TruncatePath(const std::string &path, FsOff length) = 0;
  virtual int RemovePath(const std::string &path) = 0;
  virtual int RenamePath(const std::string &src, const std::string &dst) = 0;
  /** The bare names in a directory ("." and ".." left out). */
  virtual int ReaddirPath(const std::string &path,
                          std::vector<std::string> *out) = 0;
  /** ENOENT (and -1) if the path does not exist. */
  virtual int StatPathInfo(const std::string &path, FsStat *out) = 0;

  // Namespace operations a mount needs beyond the adapters' set. Each
  // returns 0, or -1 with errno set, like the system call it is named after.
  virtual int MkdirPath(const std::string &path, uint32_t mode) = 0;
  virtual int RmdirPath(const std::string &path) = 0;
  virtual int SymlinkPath(const std::string &target,
                          const std::string &path) = 0;
  virtual int ReadlinkPath(const std::string &path, std::string *target) = 0;
  virtual int ChmodPath(const std::string &path, uint32_t mode) = 0;
  /** Times in ns since the epoch; kFsTimeOmit leaves one unchanged. */
  virtual int UtimensPath(const std::string &path, int64_t atime_ns,
                          int64_t mtime_ns) = 0;

  // Extended attributes: 0, or -1 with errno (ENODATA: no such attribute).
  virtual int GetxattrPath(const std::string &path, const std::string &name,
                           std::string *value) = 0;
  /** flags: XATTR_CREATE / XATTR_REPLACE, or 0 for create-or-replace. */
  virtual int SetxattrPath(const std::string &path, const std::string &name,
                           const std::string &value, int flags) = 0;
  virtual int ListxattrPath(const std::string &path,
                            std::vector<std::string> *names) = 0;
  virtual int RemovexattrPath(const std::string &path,
                              const std::string &name) = 0;

  /**
   * A hard link: `link` names the file `target` names. 0, or -1 with errno;
   * EPERM where the filesystem has no hard links.
   */
  virtual int LinkPath(const std::string &target, const std::string &link) {
    (void)target;
    (void)link;
    errno = EPERM;
    return -1;
  }

  /**
   * The entries of a directory ("." and ".." left out) with their inode
   * numbers and types. The default stats each entry; a filesystem whose
   * listing already carries them overrides it.
   */
  virtual int ReaddirPlusPath(const std::string &path,
                              std::vector<FsDirEntry> *out);

  /**
   * fallocate(2) on an open file. mode: 0 (allocate, growing the size),
   * kFsFallocKeepSize, kFsFallocZeroRange (optionally with KeepSize).
   * Hole punching is EOPNOTSUPP. The default does it with SizeFd, PwriteFd
   * and FtruncateFd; a filesystem that reserves space overrides it.
   */
  virtual int FallocateFd(int fd, int mode, FsOff offset, FsOff length);

  /**
   * The space of the whole filesystem, on all its nodes, in bytes of its
   * storage: with replication a file takes its size once per copy.
   * @param out receives it
   * @return 0, or -1 with errno; the default is ENOSYS
   */
  virtual int SpaceInfo(FsSpace *out) {
    (void)out;
    errno = ENOSYS;
    return -1;
  }

  /** What a kernel mount may cache in front of this filesystem. */
  virtual FsCacheHints CacheHints() { return FsCacheHints(); }

  /**
   * This process serves a kernel mount from now on: it lives long and sees
   * every path walk. A filesystem may start keeping state for it (names and
   * attributes under leases). Called once, before CacheHints.
   * @param drop_pages tells the mount that somebody else changed a file
   *        (FsOpenHints::file_id) or, with 0, may have changed any: the
   *        kernel drops the pages it cached of it, normally before the call
   *        returns (the wait is bounded). Never called for a change this
   *        mount made (#1814).
   */
  virtual void MountStarted(DropPagesFn drop_pages) {
    (void)drop_pages;
  }
  /** The mount ended: give up what MountStarted took. */
  virtual void MountStopped() {}

  /**
   * How a kernel mount should treat a file it has just opened.
   * @param fd the descriptor OpenFd returned
   * @param pid the process that opened it (0 if unknown)
   */
  virtual FsOpenHints OpenHints(int fd, int pid) {
    (void)fd;
    (void)pid;
    return FsOpenHints();
  }

  /**
   * Read [offset, offset + count) of an open file only if this process can
   * serve it from memory it already holds (a cache), never from storage and
   * never zero-filling what it does not hold: a cache tier over another file
   * (the HDF5 VFD) must tell "not cached" from "a hole".
   * @return count when served whole; -1 when not (not an error)
   */
  virtual FsSsize ReadResidentFd(int fd, void *buf, size_t count,
                                 FsOff offset) {
    (void)fd;
    (void)buf;
    (void)count;
    (void)offset;
    return -1;
  }
};

}  // namespace clio::cte::fs

#endif  // CLIO_CTE_GENERIC_FS_FILESYSTEM_H_
