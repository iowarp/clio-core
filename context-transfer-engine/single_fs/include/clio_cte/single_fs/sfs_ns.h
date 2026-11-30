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
 * The single_fs shared-memory namespace (see single_fs/DESIGN.md, 2.1).
 *
 * One segment per node and pool, formatted by the single_fs runtime and
 * mapped by every client process on the node. It is the whole namespace of
 * that node: inodes, directory entries, symlink targets, xattrs and the
 * append locks. Clients perform every namespace operation directly against
 * it -- lookup, stat, readdir, create, mkdir, unlink, rmdir, rename, link,
 * symlink, readlink, chmod, chown, utimens, truncate, xattrs -- and append
 * each change to the segment's op log. No operation submits a task; the
 * runtime drains the log (PeekOp / PopOp / MarkApplied).
 *
 * Rules that keep it correct:
 *  - Every mutation and its log record happen under the segment's writer
 *    lock, so the log order is the mutation order.
 *  - The segment is authoritative: a name it does not hold is ENOENT and an
 *    xattr it does not hold is ENODATA. There is no fill from elsewhere.
 *  - Inode ids are minted locally: (instance << 48) | counter, where the
 *    counter lives in the segment root. On one node the instance is 0.
 *  - A removed name stays as a NEGATIVE entry until the runtime has applied
 *    the removal (Root::applied_seq_), so a removal is never reused before
 *    the runtime has seen it.
 */
#ifndef CLIO_CTE_SINGLE_FS_SFS_NS_H_
#define CLIO_CTE_SINGLE_FS_SFS_NS_H_

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <mutex>
#include <set>

#include <clio_runtime/types.h>
#include <clio_ctp/data_structures/ipc/ring_buffer.h>
#include <clio_ctp/thread/lock/timed_mutex.h>
#include <clio_ctp/memory/backend/posix_shm_mmap.h>

namespace clio::cte::single_fs::ns {

using u16 = std::uint16_t;
using clio::run::u32;
using clio::run::u64;

/** Inode types (the values match the filesystem module's kFsType*). */
inline constexpr u32 kSfsTypeFile = 1;
inline constexpr u32 kSfsTypeDir = 2;
inline constexpr u32 kSfsTypeSymlink = 3;

/** Longest name component held in the table (POSIX NAME_MAX). */
static constexpr u32 kMaxName = 255;
/** Longest symlink target held in the table. */
static constexpr u32 kMaxTarget = 1023;
/** Longest path an op log record carries. */
static constexpr u32 kMaxPath = 4095;
/** "No slot" in an index field. */
static constexpr u32 kNoSlot = 0xFFFFFFFFu;
/** Largest xattr value held in the segment (larger: E2BIG). */
static constexpr u32 kMaxXattrValue = 2048;
/** chown(2) field value that leaves the field unchanged. */
static constexpr u32 kNoChange = 0xFFFFFFFFu;

/** Bit position of an instance in an inode id. */
inline constexpr u32 kInstanceShift = 48;
/** Mask of the local counter in an inode id. */
inline constexpr u64 kCounterMask = (1ull << kInstanceShift) - 1;

/**
 * Pack an inode id from its instance and local counter.
 * @param instance the instance that minted it (0 on one node)
 * @param counter the local counter (48 bits)
 * @return the packed id
 */
inline u64 MakeInodeId(u32 instance, u64 counter) {
  return (static_cast<u64>(instance) << kInstanceShift) |
         (counter & kCounterMask);
}

/** The root directory's id: counter 1 of the instance. */
inline u64 RootInodeId(u32 instance) { return MakeInodeId(instance, 1); }

/** Directory entry states. */
enum : u32 {
  kDentEmpty = 0,
  kDentLive = 1,
  kDentNeg = 2,   ///< removed here; kept until the removal is applied
  kDentTomb = 3,  ///< freed slot (keeps probe sequences intact)
};

/** Op log record types. */
enum : u32 {
  kOpCreate = 1,    ///< path, id, mode, uid, gid, t1 = ctime
  kOpMkdir = 2,     ///< path, id, mode, uid, gid
  kOpUnlink = 3,    ///< path
  kOpRmdir = 4,     ///< path
  kOpRename = 5,    ///< path -> path2, flags
  kOpLink = 6,      ///< existing path -> new path2
  kOpSymlink = 7,   ///< new path, path2 = target
  kOpChmod = 8,     ///< path, mode
  kOpChown = 9,     ///< path, uid, gid
  kOpUtimens = 10,  ///< path, t1 = atime, t2 = mtime
  kOpTruncate = 11, ///< path (or none: by id), id, size
  kOpSetxattr = 13, ///< path, path2 = name NUL value, flags
  kOpRemovexattr = 14,  ///< path, path2 = name
  kOpWrap = 0xFFFFFFFFu,  ///< filler at the end of the ring
};

/**
 * One client or runtime thread registered with the namespace lock: its
 * identity and its read-lock nesting.
 */
struct NsThread {
  std::atomic<u32> pid_;     ///< owner process; 0 = free
  u32 nest_;                 ///< read-lock nesting (owner only)
  u64 start_;                ///< owner process start time (pid reuse)
};

/**
 * Writer-preferring reader/writer lock in shared memory whose holders are
 * all identifiable, so the runtime can recover from a holder that died:
 *  - the writer word holds the writer's pid in its high half;
 *  - each reader holds one bit, its registered thread's, so a dead reader's
 *    hold is exactly its own bit (a reader COUNT could not be attributed).
 * Clients never break the lock; the runtime repairs it (View::RepairDead).
 */
struct NsLock {
  static constexpr u32 kThreads = 1024;
  static constexpr u32 kWords = kThreads / 64;
  /** Writer word flag: the runtime holds the lock to repair a dead writer's
   *  half-done change (clients wait until the repair is done). */
  static constexpr u64 kFrozen = 1ull << 31;

  std::atomic<u64> writer_;   ///< 0, or (pid << 32) | count [| kFrozen]
  std::atomic<u64> wcount_;   ///< source of the writer word's low half
  u64 format_id_;             ///< unique per Format (thread caches)
  std::atomic<u32> hw_;       ///< threads ever registered (scan bound)
  u32 pad_;
  std::atomic<u64> readers_[kWords];  ///< bit i: thread i holds a read lock
  NsThread threads_[kThreads];

  /**
   * Initialize (Format).
   * @param format_id unique per Format
   */
  void Init(u64 format_id);
  /** Take the lock shared; nests within one thread. */
  void ReadLock();
  /** Release one level of ReadLock. */
  void ReadUnlock();
  /** Take the lock exclusively (not while holding it shared). */
  void WriteLock();
  /** Release WriteLock. */
  void WriteUnlock();
  /** A fresh writer word for the calling process. */
  u64 NewWriterId();
  /**
   * Wait until no thread holds a read lock.
   * @param stalled called every kStallSpins waits (the runtime clears dead
   *        readers' holds from it); may be empty
   */
  void WaitReaders(const std::function<void()> &stalled = nullptr);
  /** Waits between stall checks (~10 ms of backoff). */
  static constexpr u32 kStallSpins = 1200;
  /** @return true while the runtime repairs a dead writer's change */
  bool Frozen() const {
    return (writer_.load(std::memory_order_acquire) & kFrozen) != 0;
  }
  /**
   * The calling thread's registration (claimed on first use).
   * @return the registration, or null when all kThreads are taken
   */
  NsThread *Me();

 private:
  /** Claim a free NsThread for the calling thread. */
  NsThread *Claim();
};

/** One inode. id 0 = empty slot, ~0 = freed slot. */
struct Inode {
  u64 id_;
  u32 type_;  ///< kSfsType*
  u32 mode_;  ///< permission bits
  u32 uid_;
  u32 gid_;
  u32 nlink_;
  u32 pad_;
  u64 size_;  ///< logical size (files), target length (symlinks)
  u64 atime_;
  u64 mtime_;
  u64 ctime_;
  u32 first_child_;  ///< directory: head of its entry list (dentry slot)
  u32 target_;       ///< symlink: target slot
  u32 nxattr_;       ///< xattr slots it holds
  u32 pad2_;
};

/** One directory entry, keyed by (parent id, name). */
struct Dentry {
  u64 parent_;
  u64 hash_;
  u64 child_;
  u64 seq_;  ///< op seq of its last change (NEG: removable once applied)
  u32 type_;
  u32 state_;
  u32 next_;  ///< sibling list
  u32 prev_;
  u16 len_;
  char name_[kMaxName + 1];  ///< as spelled
};

/** One symlink target. */
struct Target {
  u64 id_;  ///< owning inode, 0 = free
  u16 len_;
  char s_[kMaxTarget + 1];
};

/** One extended attribute. id 0 = empty, ~0 = freed. */
struct XattrSlot {
  u64 id_;
  u64 hash_;
  u16 name_len_;
  u16 pad_;
  u32 val_len_;
  char name_[kMaxName + 1];
  char val_[kMaxXattrValue];
};

/**
 * Per-file append lock. id 0 = empty, ~0 = freed. Held by one process at a
 * time (O_APPEND: lock, read the size, write, raise the size, unlock).
 */
struct AppendSlot {
  u64 id_;
  u32 locked_;  ///< the holder's pid (0 = free)
  u32 pad_;
};

/** Header of one op log record; path bytes follow. */
struct OpRec {
  u32 len_;   ///< whole record, 8-byte aligned
  u32 type_;
  u64 seq_;
  u64 id_;
  u64 size_;
  u64 t1_;
  u64 t2_;
  u32 mode_;
  u32 uid_;
  u32 gid_;
  u32 flags_;
  u16 plen_;
  u16 p2len_;
  u32 pad_;
};

/** Attributes of one name, as lookups report them. */
struct Attr {
  u64 id = 0;
  u32 type = 0;
  u32 mode = 0;
  u32 uid = 0;
  u32 gid = 0;
  u32 nlink = 0;
  u64 size = 0;
  u64 atime = 0;
  u64 mtime = 0;
  u64 ctime = 0;
};

/** One readdir entry. */
struct DirEnt {
  std::string name;
  u64 id = 0;
  u32 type = 0;
};

/** Segment sizing (from the single_fs module's config). */
struct Limits {
  u32 max_inodes_ = 256 * 1024;
  u32 max_dentries_ = 256 * 1024;
  u32 max_targets_ = 4096;
  u32 max_append_files_ = 4096;
  u32 max_xattrs_ = 4096;
  u64 log_bytes_ = 16ull * 1024 * 1024;
};

/** Segment root. */
struct Root {
  static constexpr u64 kMagic = 0x31534E5346534C43ull;  // "CLSFSNS1"
  static constexpr u32 kVersion = 1;
  u64 magic_;
  u32 version_;
  std::atomic<u32> ready_;
  u32 instance_;  ///< the id space this segment mints from
  u32 pad1_;
  NsLock lock_;
  u64 root_id_;
  /** Next local id counter (the root directory holds counter 1). */
  std::atomic<u64> id_next_;
  // Tables.
  u32 n_inodes_;     ///< power of two
  u32 n_dentries_;   ///< power of two
  u32 n_targets_;
  u32 n_appends_;    ///< power of two
  u64 inodes_off_;
  u64 dentries_off_;
  u64 targets_off_;
  u64 appends_off_;
  u64 xattrs_off_;
  u32 n_xattrs_;  ///< power of two
  u32 pad5_;
  u64 log_off_;
  u64 log_bytes_;
  // Op log: byte offsets, monotonically increasing.
  std::atomic<u64> log_head_;  ///< consumer (runtime)
  std::atomic<u64> log_tail_;  ///< producers (under lock_)
  std::atomic<u64> pushed_seq_;
  std::atomic<u64> applied_seq_;
  std::atomic<u64> used_inodes_;
  std::atomic<u64> used_dentries_;
  /** Clients waiting on the drain (WaitApplied): the runtime drains on its
   *  fast period while nonzero. */
  std::atomic<u32> urgent_;
};

/**
 * Published in the runtime's metadata segment and registered in its
 * MetadataDirectory under LocatorKey(pool): how a client finds the segment.
 */
struct Locator {
  static constexpr u64 kMagic = 0x31434F4C53465343ull;  // "CSFSLOC1"
  u64 magic_;
  std::atomic<u32> ready_;
  u32 pid_;
};

/**
 * MetadataDirectory key of a single_fs pool's Locator.
 * @param pool_u64 the pool id as a u64
 * @return the directory key
 */
inline u64 LocatorKey(u64 pool_u64) { return pool_u64 ^ (1ull << 63); }

/**
 * Segment name for a single_fs pool of a given runtime. Per node (the
 * runtime's pid is node-local) and per pool, so two pools never collide.
 * @param runtime_pid pid of the runtime that owns the segment
 * @param pool_u64 the pool id as a u64
 * @return the segment name
 */
inline std::string SegmentName(u32 runtime_pid, u64 pool_u64) {
  return "clio_sfsns_" + std::to_string(runtime_pid) + "_" +
         std::to_string(pool_u64);
}

/**
 * Bytes one op record takes (8-aligned).
 * @param plen first path length
 * @param p2len second path length
 * @return the record's size in the log
 */
inline u32 OpRecBytes(size_t plen, size_t p2len) {
  const size_t raw = sizeof(OpRec) + plen + p2len;
  return static_cast<u32>((raw + 7) & ~size_t(7));
}

/**
 * Split a normalized absolute path into its components.
 * @param path the path ("/" separated)
 * @return its non-empty components, in order
 */
inline std::vector<std::string> SplitPath(const std::string &path) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < path.size()) {
    while (i < path.size() && path[i] == '/') ++i;
    size_t j = i;
    while (j < path.size() && path[j] != '/') ++j;
    if (j > i) out.emplace_back(path.substr(i, j - i));
    i = j;
  }
  return out;
}

/**
 * A process's view of the namespace segment. The runtime formats it; clients
 * attach. Every operation below is complete in this process.
 */
class View {
 public:
  View() = default;
  ~View() { Detach(); }
  View(const View &) = delete;
  View &operator=(const View &) = delete;

  /**
   * Create and format the segment (the runtime, once).
   * @param name segment name
   * @param lim table sizes
   * @param instance the id space this segment mints inode ids from (0 on
   *        one node); the root directory is RootInodeId(instance)
   * @return true when formatted
   */
  bool Format(const std::string &name, const Limits &lim, u32 instance = 0);

  /**
   * Map an existing segment (a client).
   * @param name segment name
   * @return true when mapped and ready
   */
  bool Attach(const std::string &name);

  /** Unmap (the runtime also destroys it). */
  void Detach();

  /** @return true when mapped and ready */
  bool Ready() const {
    return root_ != nullptr &&
           root_->ready_.load(std::memory_order_acquire) == 1;
  }

  /** @return the segment root (null when not mapped) */
  Root *GetRoot() { return root_; }

  // ---- client operations: 0 or an errno ----

  /**
   * Look a path up.
   * @param path normalized absolute path
   * @param out receives its attributes
   * @return 0, ENOENT, or ENOTDIR
   */
  int Lookup(const std::string &path, Attr *out);

  /**
   * Open-or-create a regular file.
   * @param path file path
   * @param mode permission bits for a new file
   * @param uid owner of a new file
   * @param gid group of a new file
   * @param excl O_EXCL
   * @param now wall ns
   * @param out the file's attributes
   * @param created set true when this call created it
   * @return 0, EEXIST, EISDIR, ENOENT (parent), ENOTDIR, EAGAIN (no ids
   *         left), ENOSPC (table full), or ENAMETOOLONG
   */
  int Create(const std::string &path, u32 mode, u32 uid, u32 gid, bool excl,
             u64 now, Attr *out, bool *created);

  /**
   * mkdir(2).
   * @param path the new directory
   * @param mode permission bits
   * @param uid owner
   * @param gid group
   * @param now wall ns
   * @return 0 or an errno, as Create
   */
  int Mkdir(const std::string &path, u32 mode, u32 uid, u32 gid, u64 now);

  /**
   * symlink(2): `path` names a new link to `target`.
   * @param target the link's target text
   * @param path the new link
   * @param uid owner
   * @param gid group
   * @param now wall ns
   * @return 0 or an errno
   */
  int Symlink(const std::string &target, const std::string &path, u32 uid,
              u32 gid, u64 now);

  /**
   * readlink(2).
   * @param path the link
   * @param target receives its target text
   * @return 0, ENOENT, or EINVAL (not a symlink)
   */
  int Readlink(const std::string &path, std::string *target);

  /**
   * unlink(2).
   * @param path the name to remove
   * @param now wall ns
   * @return 0, ENOENT, or EISDIR
   */
  int Unlink(const std::string &path, u64 now);

  /**
   * rmdir(2).
   * @param path the directory to remove
   * @param now wall ns
   * @return 0, ENOENT, ENOTDIR, or ENOTEMPTY
   */
  int Rmdir(const std::string &path, u64 now);

  /**
   * rename(2).
   * @param src the existing name
   * @param dst the new name
   * @param noreplace RENAME_NOREPLACE
   * @param now wall ns
   * @return 0 or an errno (EINVAL: a directory moved under itself)
   */
  int Rename(const std::string &src, const std::string &dst, bool noreplace,
             u64 now);

  /**
   * link(2): `dst` becomes another name of `src`.
   * @param src the existing file
   * @param dst the new name
   * @param now wall ns
   * @return 0 or an errno
   */
  int Link(const std::string &src, const std::string &dst, u64 now);

  /**
   * chmod(2).
   * @param path the file
   * @param mode permission bits
   * @param now wall ns
   * @return 0 or an errno
   */
  int Chmod(const std::string &path, u32 mode, u64 now);

  /**
   * chown(2).
   * @param path the file
   * @param uid new owner, or kNoChange (~0) to leave it
   * @param gid new group, or kNoChange (~0) to leave it
   * @param now wall ns
   * @return 0 or an errno
   */
  int Chown(const std::string &path, u32 uid, u32 gid, u64 now);

  /**
   * utimens(2).
   * @param path the file
   * @param atime new access time (ns), 0 leaves it
   * @param mtime new modification time (ns), 0 leaves it
   * @param now wall ns (the new change time)
   * @return 0 or an errno
   */
  int Utimens(const std::string &path, u64 atime, u64 mtime, u64 now);

  /**
   * truncate(2).
   * @param path the file
   * @param size new size
   * @param now wall ns
   * @param id receives the file's id
   * @param old_size receives its size before the call
   * @param seq receives the op's log seq
   * @return 0 or an errno (EISDIR, EINVAL: not a regular file)
   */
  int Truncate(const std::string &path, u64 size, u64 now, u64 *id,
               u64 *old_size, u64 *seq);

  /**
   * ftruncate(2) through an open descriptor: by inode, never by name. The
   * name may be gone (unlinked while open) and must not be resolved.
   * @param id the open file's id
   * @param size new size
   * @param now change time (ns)
   * @param old_size receives its size before the call
   * @param seq receives the op's log seq
   * @return 0, ENOENT (the inode is gone), EISDIR, or EINVAL (not a file)
   */
  int TruncateId(u64 id, u64 size, u64 now, u64 *old_size, u64 *seq);

  /**
   * Wait until the runtime has applied the log through `seq` (a wait on the
   * background drain).
   * @param seq a seq a mutation returned, or PushedSeq()
   * @param timeout_ms give up after this long
   * @return true when applied
   */
  bool WaitApplied(u64 seq, double timeout_ms);

  /** A client starts / stops waiting on the drain (see Root::urgent_). */
  void Urge() { root_->urgent_.fetch_add(1, std::memory_order_acq_rel); }
  void Unurge() { root_->urgent_.fetch_sub(1, std::memory_order_acq_rel); }

  /** @return true while any client waits on the drain */
  bool Urgent() const {
    return root_->urgent_.load(std::memory_order_acquire) != 0;
  }

  /** @return true when every pushed record has been consumed */
  bool LogEmpty() const {
    return root_->log_head_.load(std::memory_order_acquire) ==
           root_->log_tail_.load(std::memory_order_acquire);
  }

  /**
   * Repair after client processes died (the runtime, periodically): free
   * dead threads' registrations and read holds, release dead holders'
   * append locks, and freeze out a dead writer. A frozen writer's half-done
   * change is then swept (SweepAfterWriterDeath) before the lock is
   * released. Clients never repair.
   * @return thread registrations freed
   */
  u32 RepairDead();

  /** @return true while a dead writer's change is being repaired */
  bool Frozen() const { return root_->lock_.Frozen(); }

  /** @return the seq of the last op pushed */
  u64 PushedSeq() const {
    return root_->pushed_seq_.load(std::memory_order_acquire);
  }

  /**
   * Mark the log applied through the last pushed seq when the log is empty
   * and no writer is in flight. Never waits for the lock: a busy or frozen
   * lock makes it a no-op, retried on the next drain.
   */
  void SettleApplied();

  /** @return the seq through which the runtime has applied the log */
  u64 AppliedSeq() const {
    return root_->applied_seq_.load(std::memory_order_acquire);
  }

  /**
   * List a directory.
   * @param path directory path
   * @param out receives its entries
   * @return 0, ENOENT, or ENOTDIR
   */
  int Readdir(const std::string &path, std::vector<DirEnt> *out);

  /**
   * Raise a file's size and mtime after a page write (no log record: the
   * size travels through the size table).
   * @param id the file's id
   * @param end the new end of the file (kept only if larger)
   * @param mtime modification time (ns), kept only if later
   */
  void RaiseSize(u64 id, u64 end, u64 mtime);

  /**
   * Attributes of an inode by id.
   * @param id the inode id
   * @param out receives the attributes
   * @return false when not held
   */
  bool StatId(u64 id, Attr *out);

  // ---- extended attributes ----

  /**
   * setxattr(2).
   * @param path the file
   * @param name attribute name
   * @param value attribute value (at most kMaxXattrValue bytes)
   * @param flags XATTR_CREATE (1) / XATTR_REPLACE (2)
   * @param now wall ns (the file's new ctime)
   * @return 0, EEXIST, ENODATA, ENOENT, ERANGE (bad name), E2BIG (value too
   *         large), or ENOSPC
   */
  int Setxattr(const std::string &path, const std::string &name,
               const std::string &value, u32 flags, u64 now);

  /**
   * getxattr(2).
   * @param path the file
   * @param name attribute name
   * @param value receives the value
   * @return 0, ENODATA, or ENOENT
   */
  int Getxattr(const std::string &path, const std::string &name,
               std::string *value);

  /**
   * listxattr(2).
   * @param path the file
   * @param names receives every name, each NUL-terminated
   * @return 0 or ENOENT
   */
  int Listxattr(const std::string &path, std::string *names);

  /**
   * removexattr(2).
   * @param path the file
   * @param name attribute name
   * @param now wall ns
   * @return 0, ENODATA, or ENOENT
   */
  int Removexattr(const std::string &path, const std::string &name, u64 now);

  // ---- append locks (O_APPEND on one node) ----

  /**
   * Take the file's append lock (spins while another process holds it). The
   * caller reads the inode's size, writes there, raises the size and calls
   * AppendUnlock.
   * @param id the file's id
   * @return 0, or ENOSPC (append table full)
   */
  int AppendLock(u64 id);

  /**
   * Release AppendLock.
   * @param id the file's id
   */
  void AppendUnlock(u64 id);

  // ---- runtime side ----

  /**
   * Next op record to apply, without consuming it.
   * @param rec receives the header
   * @param path receives the path
   * @param path2 receives the second path (rename/link/symlink target)
   * @return false when the log is empty
   */
  bool PeekOp(OpRec *rec, std::string *path, std::string *path2);

  /**
   * Consume the record PeekOp returned (frees its log space). It is not
   * applied yet: MarkApplied once its effect has landed.
   */
  void PopOp();

  /**
   * Every record through `seq` has been handled: waiters (WaitApplied) may
   * proceed, and negative entries they covered may be reclaimed.
   * @param seq the last handled record's seq
   */
  void MarkApplied(u64 seq);

 private:
  // All *Locked helpers require lock_ (writer for mutations).
  char *Ptr(u64 off) { return base_ + off; }
  Inode *Inodes() { return reinterpret_cast<Inode *>(Ptr(root_->inodes_off_)); }
  Dentry *Dentries() {
    return reinterpret_cast<Dentry *>(Ptr(root_->dentries_off_));
  }
  Target *Targets() {
    return reinterpret_cast<Target *>(Ptr(root_->targets_off_));
  }
  char *Log() { return Ptr(root_->log_off_); }
  AppendSlot *Appends() {
    return reinterpret_cast<AppendSlot *>(Ptr(root_->appends_off_));
  }
  XattrSlot *Xattrs() {
    return reinterpret_cast<XattrSlot *>(Ptr(root_->xattrs_off_));
  }

  static u64 NameHash(u64 parent, const std::string &name);

  Inode *FindInodeLocked(u64 id);
  Inode *InsertInodeLocked(u64 id);
  void FreeInodeLocked(Inode *ino);
  Dentry *FindDentLocked(u64 parent, const std::string &name, u64 *hash);
  Dentry *InsertDentLocked(u64 parent, u64 hash, const std::string &name);
  void LinkDentLocked(Inode *dir, Dentry *d);
  void UnlinkDentLocked(Inode *dir, Dentry *d);
  /** Free negative entries whose removal has been applied. */
  void ReapNegLocked();
  u32 SlotOf(const Dentry *d) { return static_cast<u32>(d - Dentries()); }
  /** Find (or insert) an xattr slot; lock held. */
  XattrSlot *XattrSlotLocked(u64 id, const std::string &name, bool insert);
  /** Free every xattr slot of an inode; lock held. */
  void FreeXattrsLocked(Inode *ino);
  /** Find (or insert) an append-lock slot; lock held. */
  AppendSlot *AppendSlotLocked(u64 id, bool insert);

  /**
   * The runtime's exclusive access to the segment while it repairs: its own
   * write lock or, while frozen (a dead writer being repaired), the repair
   * mutex. Used for append locks, which stay usable while frozen.
   */
  class RepairGuard {
   public:
    explicit RepairGuard(View *v);
    ~RepairGuard();
    RepairGuard(const RepairGuard &) = delete;
    RepairGuard &operator=(const RepairGuard &) = delete;

   private:
    View *v_;
    bool write_ = false;
    std::unique_lock<std::mutex> frozen_;
  };

  /** Clear dead threads' read holds and freeze out a dead writer (takes no
   *  mutex: it runs while a lock wait spins). */
  void ReapAndFreeze();
  /**
   * Freeze the lock out of a dead writer's hands (clients then wait until
   * the repair finishes).
   * @param dead pids already known dead
   * @param frozen_pid receives the frozen writer's pid when this returns true
   * @return true when frozen now
   */
  bool FreezeDeadWriter(const std::set<u32> &dead, u32 *frozen_pid);
  /** Free the registrations of dead threads, clearing their read holds.
   *  @param dead receives their pids
   *  @return registrations freed */
  u32 ReapDeadThreads(std::set<u32> *dead);
  /** Release append locks whose holder pid died. */
  void FreeDeadAppendLocks(const std::set<u32> &dead);
  /**
   * Repair the tables after a dead writer, while the lock is frozen by this
   * process: wait for live readers, drop entries whose parent or child is
   * missing, free unreferenced inodes and recount hard links, then unfreeze.
   */
  void SweepAfterWriterDeath();
  /** Drop target and xattr slots whose inode is gone; recount xattrs. */
  void SweepSidecarsLocked();
  /** Drop live or negative entries whose parent or (live) child is gone. */
  void SweepDentriesLocked();
  /** Free inodes no live entry names and recount each file's nlink. */
  void SweepInodesLocked();
  /** Insert the root inode (Format). */
  void InitRootInodeLocked();
  /** Record this mapping for the threads' exit cleanup. */
  void NoteMapped();

  /**
   * Resolve a directory path to its inode.
   * @param comps the path's components
   * @param n how many leading components to resolve
   * @param dir receives the directory
   * @return 0, ENOENT, ENOTDIR, or EIO (a held entry whose inode is missing)
   */
  int ResolveDirLocked(const std::vector<std::string> &comps, size_t n,
                       Inode **dir);

  /**
   * Resolve the last component under its parent.
   * @param path the path (not the root)
   * @param parent receives the parent directory
   * @param d receives the entry (null when absent)
   * @param hash receives the entry's name hash (may be null)
   * @param leaf receives the last component
   * @return 0 (d may be null or NEG), EINVAL (the root), ENOENT/ENOTDIR
   *         (parent)
   */
  int ResolveLeafLocked(const std::string &path, Inode **parent, Dentry **d,
                        u64 *hash, std::string *leaf);

  /**
   * Resolve any path (the root included) to its inode.
   * @param path normalized absolute path
   * @param ino receives the inode
   * @return 0, ENOENT, ENOTDIR, or EIO
   */
  int ResolveAnyLocked(const std::string &path, Inode **ino);

  /** Fill attributes from an inode. */
  void FillAttr(const Inode &ino, Attr *out);
  bool HasLogRoomLocked(size_t plen, size_t p2len);
  u64 PushOpLocked(u32 type, const std::string &path,
                   const std::string &path2, u64 id, u64 size, u64 t1,
                   u64 t2, u32 mode, u32 uid, u32 gid, u32 flags);
  bool MintIdLocked(u64 *id);
  int RemoveLocked(const std::string &path, bool dir, u64 now);

  /**
   * Run a mutation under the writer lock, retrying while the log has no
   * room (the runtime drains it).
   * @param plen first path length (for the log-room check)
   * @param p2len second path length
   * @param fn the mutation, run under the writer lock; returns an errno or 0
   * @return the mutation's result, or ENAMETOOLONG
   */
  int Mutate(size_t plen, size_t p2len, const std::function<int()> &fn);

  ctp::ipc::PosixShmMmap backend_;
  bool mapped_ = false;
  bool owner_ = false;
  std::mutex repair_mu_;  ///< one repair at a time (runtime)
  std::mutex frozen_mu_;  ///< runtime threads while frozen (RepairGuard)
  char *base_ = nullptr;
  Root *root_ = nullptr;
};

}  // namespace clio::cte::single_fs::ns

#include <clio_cte/single_fs/sfs_ns_impl.h>

#endif  // CLIO_CTE_SINGLE_FS_SFS_NS_H_
