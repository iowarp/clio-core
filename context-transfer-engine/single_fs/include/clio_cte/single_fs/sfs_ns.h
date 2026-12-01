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
 * it and append each change to the segment's op log ring. No operation
 * submits a task; the runtime drains the ring into a durable journal.
 *
 * Rules that keep it correct:
 *  - Every mutation runs under the segment's writer lock. It validates and
 *    reserves its slots, then PUSHES its complete redo record, then APPLIES
 *    it (ApplyLocked). A crash before the push leaves no record and the
 *    change never happened; after the push the record is the change.
 *  - ApplyLocked is idempotent and names everything by id and leaf name
 *    (never by a path lookup), so replaying a record on a table that already
 *    has its effect changes nothing, and replaying it on one that does not
 *    reproduces it exactly.
 *  - The table state is a pure function of (checkpoint, journal, ring): a
 *    dead writer's half-done change is discarded by rebuilding the tables
 *    from those (RepairDead, sfs_ns_repair_impl.h).
 *  - The segment is authoritative: a name it does not hold is ENOENT and an
 *    xattr it does not hold is ENODATA. There is no fill from elsewhere.
 *  - Inode ids are minted locally: (instance << 48) | counter, where the
 *    counter lives in the segment root. On one node the instance is 0.
 *  - A removed name stays as a NEGATIVE entry until the runtime has applied
 *    the removal (Root::applied_seq_), so its slot is not reused early.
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
#include <tuple>
#include <utility>
#include <vector>

#include <mutex>
#include <set>
#include <unordered_map>

#include <clio_runtime/types.h>
#include <clio_ctp/util/logging.h>
#include <clio_cte/single_fs/sfs_crash.h>
#include <clio_cte/single_fs/sfs_format.h>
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
/**
 * A fragment anchor (hash_fs): a local stand-in for a directory held by
 * another instance, carrying the list of the entries under it that live on
 * this instance. Never logged or checkpointed (an entry insert creates it,
 * the reaping of its last entry frees it) and never returned by a lookup.
 */
inline constexpr u32 kSfsTypeFrag = 4;

/** Longest name component held in the table (POSIX NAME_MAX). */
static constexpr u32 kMaxName = 255;
/** Longest path an op log record carries. */
static constexpr u32 kMaxPath = 4095;
/** Longest symlink target held in the table (Linux's limit, PATH_MAX - 1;
 *  a symlink record carries it as its second path). */
static constexpr u32 kMaxTarget = kMaxPath;
/** "No slot" in an index field. */
static constexpr u32 kNoSlot = 0xFFFFFFFFu;
/** Largest xattr value (Linux's XATTR_SIZE_MAX; larger: E2BIG). */
static constexpr u32 kMaxXattrValue = 65536;
/** Xattr value bytes held in the slot itself; a longer value spills into
 *  the record table (XattrRecId). */
static constexpr u32 kXattrInline = 2048;
/** Longest second path an op record carries (a setxattr's name, NUL and
 *  value; every other op's second path is at most kMaxPath). */
static constexpr u32 kMaxOpPath2 = kMaxName + 1 + kMaxXattrValue;
/** Record ids at and above this are the namespace's own (spilled xattr
 *  values); RecPut refuses them. */
static constexpr u64 kInternalRecBase = 0xFFFF000000000000ull;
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

/** Op log record types. Each record is a complete redo record (see OpRec). */
enum : u32 {
  kOpCreate = 1,        ///< id = new file, pid = parent, path = entry
  kOpMkdir = 2,         ///< id = new directory, pid = parent, path = entry
  kOpUnlink = 3,        ///< id = unlinked inode, pid = parent, path = entry
  kOpRmdir = 4,         ///< id = removed directory, pid = parent
  kOpRename = 5,        ///< id = moved inode, pid/pid2 = parents, id2 = displaced
  kOpLink = 6,          ///< id = linked inode, pid = new name's parent
  kOpSymlink = 7,       ///< id = new link, pid = parent, path2 = target text
  kOpChmod = 8,         ///< id, mode
  kOpChown = 9,         ///< id, uid, gid (resulting values)
  kOpUtimens = 10,      ///< id, t2 = atime, t3 = mtime (resulting values)
  kOpTruncate = 11,     ///< id, size
  kOpSize = 12,         ///< id, size, t3 = mtime: a file's size was raised
  kOpSetxattr = 13,     ///< id, path2 = name NUL value, flags
  kOpRemovexattr = 14,  ///< id, path2 = name
  kOpRelease = 15,      ///< id: its last open handle closed on an unlinked
                        ///<   inode (always with kOpFlagFreed)
  kOpTrim = 16,         ///< id, size: no stored byte of the file lies at or
                        ///<   past size (its stale extent was cleaned and
                        ///<   synced): hw_ = size
  kOpRecPut = 17,       ///< id: replace the id's record with path + path2
                        ///<   (the record's bytes, split at kMaxPath)
  kOpRecDel = 18,       ///< id: remove the id's record
  kOpWrap = 0xFFFFFFFFu,  ///< filler at the end of the ring
};

/** OpRec flags. */
enum : u32 {
  kOpFlagNoReplace = 1,  ///< rename: RENAME_NOREPLACE
  kOpFlagFreed = 2,      ///< id's inode was freed by this record
  kOpFlagFreed2 = 4,     ///< id2's inode was freed by this record
  kOpFlagXattrCreate = 1,   ///< setxattr: XATTR_CREATE (same bit, own op)
  kOpFlagXattrReplace = 2,  ///< setxattr: XATTR_REPLACE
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
  /**
   * Take the lock shared, giving up after a while (the runtime uses this
   * where it must never wait on a writer that may be dead).
   * @param timeout_ms how long to wait for a writer to finish
   * @return true when the read lock is held (release it with ReadUnlock)
   */
  bool TryReadLock(double timeout_ms);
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
  u32 opens_;  ///< open handles on this inode (OpenSlot rows naming it)
  u64 size_;  ///< logical size (files), target length (symlinks)
  u64 atime_;
  u64 mtime_;
  u64 ctime_;
  u32 first_child_;  ///< directory: head of its entry list (dentry slot)
  u32 target_;       ///< symlink: target slot
  u32 nxattr_;       ///< xattr slots it holds
  /**
   * Files: bumped by every applied size decrease (not logged; a rebuild
   * starts it over). A write that takes no size lock compares it before and
   * after its puts: a change means a shrink's cleanup may have run before a
   * put landed, leaving bytes past the size that hw_ must cover.
   */
  u32 shrinks_;
  u64 seq_;          ///< seq of the last record that changed this inode
  /**
   * Files: the stale-extent bound. Every stored data byte at or past size_
   * lies below hw_ (so hw_ >= size_). hw_ > size_ is a pending trim: a
   * shrink (or a failed write) left bytes past the size that a growth must
   * clean, durably, before it exposes them. kHwUnknown: not known (after a
   * restart, unlogged puts may lie anywhere past the size).
   */
  u64 hw_;
};

/** Inode::hw_ value: the stale extent of the file is not known. */
inline constexpr u64 kHwUnknown = ~0ull;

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

/** Bytes of a record one RecSlot holds. */
static constexpr u32 kRecChunk = 496;
/** Largest record (it travels in one op record's two paths). */
static constexpr u32 kMaxRecord = 2 * kMaxPath;

/**
 * One chunk of an opaque record (RecPut): a byte string keyed by a 64-bit
 * id this instance did not necessarily mint, e.g. hash_fs's inode records.
 * A record of n bytes is chunks 0 .. ceil(n / kRecChunk) - 1, each keyed by
 * (id, chunk) in an open-addressed table. id 0 = empty, ~0 = freed.
 */
struct RecSlot {
  u64 id_;
  u32 chunk_;   ///< index of this chunk in the record
  u16 len_;     ///< bytes in data_
  u16 chunks_;  ///< chunks of the whole record (same on every chunk)
  char data_[kRecChunk];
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
  char val_[kXattrInline];  ///< the value when val_len_ <= kXattrInline
};

/**
 * Per-file size lock. id 0 = empty, ~0 = freed. Held by one thread at a time
 * (named by its pid, so the runtime frees it when the holder dies). Every
 * size change and stale-extent cleanup of the file runs under it.
 */
struct AppendSlot {
  u64 id_;
  u32 locked_;  ///< the holder's pid (0 = free)
  u32 pad_;
};

/**
 * One open handle: the inode it names and the pid that holds it. Repair
 * releases the handles of dead pids, as AppendSlot releases a dead holder.
 * id 0 = empty, ~0 = freed.
 */
struct OpenSlot {
  u64 id_;
  u32 pid_;
  u32 pad_;
};

/**
 * Header of one op log record; path bytes follow (path, then path2).
 * A record is a COMPLETE redo record: it names the minted ids, the parents,
 * the resulting attributes and the link counts, so ApplyLocked can redo it
 * on a table that does not have it yet.
 *   t1_ = the change time (ctime); t2_ = atime; t3_ = mtime (resulting).
 *   nlink_/nlink2_ = resulting link counts of id_ / id2_.
 *   etype_/etype2_ = kSfsType* of id_ / id2_ (the entry's type).
 */
struct OpRec {
  u32 len_;   ///< whole record, 8-byte aligned
  u32 type_;  ///< kOp*
  u64 seq_;
  u64 id_;    ///< subject inode
  u64 pid_;   ///< parent of the entry (rename source; link destination)
  u64 pid2_;  ///< rename destination parent
  u64 id2_;   ///< rename: the inode it displaced (0: none)
  u64 size_;  ///< resulting size (files; target length for symlinks)
  u64 t1_;    ///< ctime
  u64 t2_;    ///< atime
  u64 t3_;    ///< mtime
  u32 mode_;
  u32 uid_;
  u32 gid_;
  u32 flags_;  ///< kOpFlag*
  u32 nlink_;
  u32 nlink2_;
  u32 etype_;
  u32 etype2_;
  u16 plen_;   ///< path length
  u16 p2len_;  ///< path2 length, low 16 bits (OpPath2Len)
  u32 p2hi_;   ///< path2 length, the bits above 16 (0 in older journals)
};

/**
 * The second path's length of an op record.
 * @param r the record
 * @return its length in bytes
 */
inline u32 OpPath2Len(const OpRec &r) {
  return static_cast<u32>(r.p2len_) | (r.p2hi_ << 16);
}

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
  u32 shrinks = 0;  ///< Inode::shrinks_ (files)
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
  u32 max_open_files_ = 16 * 1024;
  u32 max_records_ = 64 * 1024;  ///< RecSlot chunks (power of two)
  u64 log_bytes_ = 16ull * 1024 * 1024;
};

/** Segment root. */
struct Root {
  static constexpr u64 kMagic = 0x31534E5346534C43ull;  // "CLSFSNS1"
  static constexpr u32 kVersion = 5;  // 4: record table; 5: 4095-byte targets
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
  u64 opens_off_;  ///< OpenSlot table
  u32 n_opens_;    ///< power of two
  u32 pad6_;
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
  u32 n_records_;  ///< RecSlot table, power of two
  u32 pad7_;
  u64 records_off_;
  std::atomic<u64> used_records_;
};

/**
 * Published in the runtime's metadata segment and registered in its
 * MetadataDirectory under LocatorKey(pool): how a client finds the segment
 * and the core pool its file data lives in.
 */
struct Locator {
  static constexpr u64 kMagic = 0x31434F4C53465343ull;  // "CSFSLOC1"
  u64 magic_;
  std::atomic<u32> ready_;
  u32 pid_;
  u32 core_major_;  ///< the core pool holding file data and the journal
  u32 core_minor_;
};

/**
 * What the runtime read back from the core for a recovery or a dead-writer
 * repair: the durable image the tables are rebuilt from. valid_ is false
 * when the image was not fetched (the repair must not run then).
 */
struct DurableImage {
  bool valid_ = false;               ///< fetched; an empty image is valid
  std::string checkpoint_;           ///< whole encoded checkpoint, or empty
  std::vector<std::string> chunks_;  ///< journal payloads (OpRecs), in order
};

/** What View::Fsck found wrong with a namespace (empty lists: consistent). */
struct FsckReport {
  std::vector<std::string> dangling_;     ///< live entries naming no inode
  std::vector<std::string> bad_nlink_;    ///< files whose nlink != entries
  std::vector<std::string> unreachable_;  ///< inodes no entry reaches
  std::vector<std::string> bad_hw_;       ///< files with hw_ < size_
  std::vector<std::string> other_;        ///< type mismatches, list breaks
  u64 inodes_ = 0;                        ///< inodes checked
  u64 entries_ = 0;                       ///< live entries checked
  /** @return true when nothing is wrong */
  bool Ok() const {
    return dangling_.empty() && bad_nlink_.empty() && unreachable_.empty() &&
           bad_hw_.empty() && other_.empty();
  }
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
 * The last component of a path (the name an entry is spelled with).
 * @param path a normalized absolute path
 * @return its last component, or empty for the root
 */
inline std::string LeafOf(const std::string &path) {
  const std::vector<std::string> comps = SplitPath(path);
  return comps.empty() ? std::string() : comps.back();
}

/**
 * Walk the op records packed in a buffer (a journal chunk payload or a
 * copy of ring bytes). Every record is a whole OpRec image.
 * @param p the buffer
 * @param n its length
 * @param fn called per record with (record, path, path2); return false to
 *        stop
 * @return false when the buffer is malformed (a record overruns it)
 */
inline bool ForEachOpRecord(
    const char *p, size_t n,
    const std::function<bool(const OpRec &, const std::string &,
                             const std::string &)> &fn) {
  size_t off = 0;
  while (off < n) {
    if (n - off < sizeof(OpRec)) return false;
    OpRec r;
    std::memcpy(&r, p + off, sizeof(OpRec));
    if (r.len_ < sizeof(OpRec) || r.len_ % 8 != 0 || r.len_ > n - off) {
      return false;
    }
    const size_t body = sizeof(OpRec);
    const u32 p2len = OpPath2Len(r);
    if (body + r.plen_ + p2len > r.len_) return false;
    const std::string path(p + off + body, r.plen_);
    const std::string path2(p + off + body + r.plen_, p2len);
    if (!fn(r, path, path2)) return true;
    off += r.len_;
  }
  return true;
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
   * The seq of the last record that changed an inode (the seq an fsync of
   * that inode must make durable).
   * @param id the inode id
   * @param seq receives the seq (0 when the inode has no record)
   * @return false when the inode is not held
   */
  bool InodeSeq(u64 id, u64 *seq);

  /**
   * Repair after client processes died (the runtime, periodically). Frees
   * dead threads' registrations and read holds, and releases dead holders'
   * append locks. When `img` is given and a dead writer holds the lock, it
   * is frozen out and the tables are rebuilt from `img` plus the ring
   * (RebuildAfterWriterDeath). With no image nothing is rebuilt: the caller
   * has not fetched the durable state the rebuild needs.
   * @param img the durable image, or null
   * @return thread registrations freed
   */
  u32 RepairDead(const DurableImage *img);

  /**
   * @return true when the writer word names a dead process (or a frozen
   * writer): a repair is due. Reads the word only; takes no lock.
   */
  bool DeadWriterPending() const;

  /** @return true while a dead writer's change is being repaired */
  bool Frozen() const { return root_->lock_.Frozen(); }

  /** @return the seq of the last op pushed */
  u64 PushedSeq() const {
    return root_->pushed_seq_.load(std::memory_order_acquire);
  }

  /** @return the seq through which the runtime has applied the log */
  u64 AppliedSeq() const {
    return root_->applied_seq_.load(std::memory_order_acquire);
  }

  /**
   * Set the applied seq (the runtime, once its records are durable).
   * @param seq the last record handled
   */
  void MarkApplied(u64 seq);

  /**
   * List a directory.
   * @param path directory path
   * @param out receives its entries
   * @return 0, ENOENT, or ENOTDIR
   */
  int Readdir(const std::string &path, std::vector<DirEnt> *out);

  /**
   * Raise a file's size and mtime after a page write. The change is logged
   * (kOpSize), so it is durable with the journal like any other change.
   * @param id the file's id
   * @param end the new end of the file (kept only if larger)
   * @param mtime modification time (ns), kept only if later
   */
  void RaiseSize(u64 id, u64 end, u64 mtime);

  /**
   * Reserve a file's size for an extending write, under its size lock:
   * size = max(size, end), mtime = max(mtime, now). Logged (kOpSize) before
   * any byte of the write is put, so a concurrent extending writer sees the
   * reservation and never cleans the bytes this write is putting.
   * @param id the file's id
   * @param end the end of the write
   * @param now wall ns
   * @return 0, or ENOENT
   */
  int ReserveSize(u64 id, u64 end, u64 now);

  /**
   * Lower the size a failed extending write reserved, only if nobody changed
   * it since (size == expect). Logged as a shrink (kOpTruncate) that leaves
   * hw_ above the size, so the write's stray bytes are a pending trim.
   * @param id the file's id
   * @param expect the size the write reserved
   * @param to the size to lower it to
   * @param now wall ns
   * @return true when lowered
   */
  bool LowerSize(u64 id, u64 expect, u64 to, u64 now);

  /**
   * Log that the file's stale extent is cleaned and durable (kOpTrim):
   * hw_ = size. The caller holds the size lock and has synced the data tag.
   * @param id the file's id
   * @param size the file's size (unchanged under the size lock)
   * @return 0, or ENOENT
   */
  int MarkTrimmed(u64 id, u64 size);

  /**
   * A file's size and stale-extent bound.
   * @param id the file's id
   * @param size receives the size
   * @param hw receives hw_ (kHwUnknown, or >= size)
   * @param type receives the inode type (may be null)
   * @return false when the inode is not held
   */
  bool SizeAndHw(u64 id, u64 *size, u64 *hw, u32 *type = nullptr);

  /**
   * Whether a repair released a dead holder's size lock since the last
   * call (the runtime then finishes pending trims).
   * @return true once per release batch
   */
  bool TakeReleasedSizeLocks() {
    return released_size_locks_.exchange(false, std::memory_order_acq_rel);
  }

  /**
   * Files with a pending trim (hw_ > size_, hw_ known): (id, size, hw).
   * @return the list
   */
  std::vector<std::tuple<u64, u64, u64>> PendingTrims();

  /**
   * Keep the id counter past an id (recovery: an id whose data tag exists
   * is never minted again, even if no record of it survived).
   * @param id an inode id of this instance
   */
  void RaiseIdNext(u64 id) {
    root_->lock_.WriteLock();
    NoteIdLocked(id);
    root_->lock_.WriteUnlock();
  }

  /**
   * Mark every file's stale extent unknown (startup recovery: puts whose
   * size reservation never reached the journal may lie past any size). Not
   * logged: every restart sets it again.
   */
  void MarkAllHwUnknown();

  /**
   * Cover a write's bytes with the stale-extent bound: hw_ = max(hw_, end).
   * A write that ran concurrently with a shrink calls it (under the size
   * lock) so the next growth cleans whatever of the write landed past the
   * size. Not logged: a restart marks every bound unknown, and a live
   * rebuild marks the bound of every open file unknown.
   * @param id the file's id
   * @param end the end of the write
   */
  void CoverWrite(u64 id, u64 end);

  /**
   * Mark one file's stale extent unknown (its writer died: puts of it may
   * have landed anywhere past the size).
   * @param id the file's id
   */
  void MarkHwUnknown(u64 id);

  // ---- size locks (one per file: growth, truncation, append) ----

  /**
   * Take a file's size lock (waits while another holder has it). Every
   * change of a file's size and every cleanup of its stale extent runs
   * under it. A holder that dies is released by the runtime's repair.
   * @param id the file's id
   * @return 0, or ENOSPC (lock table full)
   */
  int SizeLock(u64 id);

  /**
   * Take a file's size lock if it is free.
   * @param id the file's id
   * @return true when taken
   */
  bool TrySizeLock(u64 id);

  /**
   * Release SizeLock.
   * @param id the file's id
   */
  void SizeUnlock(u64 id);

  /**
   * Attributes of an inode by id.
   * @param id the inode id
   * @param out receives the attributes
   * @return false when not held
   */
  bool StatId(u64 id, Attr *out);

  // ---- instance primitives (sfs_ns_prim_impl.h) ----
  // Keyed by inode id and (parent id, name) instead of a path, for hash_fs:
  // the parent may be a directory another instance holds (its entries here
  // hang off a fragment anchor). Each is atomic and logged like any change.

  /** @return the instance this segment mints ids for */
  u32 Instance() const;

  /**
   * This thread's no-wait mode: a mutation that finds the op log full
   * returns EAGAIN at once (running nothing) and sets NoRoom(), instead of
   * sleeping until the runtime drains the log. The runtime sets it: its own
   * Drain frees the room, so it must never wait for it on a worker.
   * @return the thread's flag
   */
  static bool &NoWait() {
    static thread_local bool no_wait = false;
    return no_wait;
  }
  /** @return set when a no-wait mutation found no log room (cleared by the
   *          caller) */
  static bool &NoRoom() {
    static thread_local bool no_room = false;
    return no_room;
  }

  /**
   * Whether an inode id was minted by this instance.
   * @param id the inode id
   * @return true when its instance bits name this segment
   */
  bool IsLocalId(u64 id) const;

  /**
   * One entry by (parent, name).
   * @param parent the parent directory's id (any instance)
   * @param name one path component
   * @param child receives the child's id
   * @param type receives the child's kSfsType*
   * @return 0, ENOENT, EINVAL or ENAMETOOLONG
   */
  int EntryGet(u64 parent, const std::string &name, u64 *child, u32 *type);

  /**
   * Create a file or directory and its entry, atomically, on this instance.
   * A local parent must exist and be a directory; a foreign parent is the
   * caller's to have checked.
   * @param parent the parent directory's id (any instance)
   * @param name one path component
   * @param type kSfsTypeFile or kSfsTypeDir
   * @param mode permission bits
   * @param uid owner
   * @param gid group
   * @param excl fail with EEXIST when the name exists (always for a dir)
   * @param now wall ns
   * @param out receives the attributes (of the existing file when it was
   *        not created; only id and type when that file's inode is foreign)
   * @param created set when a new inode was made
   * @return 0 or an errno
   */
  int CreateAt(u64 parent, const std::string &name, u32 type, u32 mode,
               u32 uid, u32 gid, bool excl, u64 now, Attr *out, bool *created);

  /**
   * Remove a non-directory's entry and drop its link (freed at nlink 0 with
   * no open handle, as unlink(2)).
   * @param parent the parent directory's id (any instance)
   * @param name one path component
   * @param now wall ns
   * @param child receives the removed entry's inode id
   * @return 0, ENOENT, EISDIR, EREMOTE (the inode is on another instance),
   *         or another errno
   */
  int UnlinkAt(u64 parent, const std::string &name, u64 now, u64 *child);

  /**
   * This instance's entries under a directory (all of them on one node; a
   * fragment under hash_fs).
   * @param parent the directory's id (any instance)
   * @param out receives the live entries
   * @return 0, ENOENT (a local parent that is not held) or ENOTDIR
   */
  int EntryList(u64 parent, std::vector<DirEnt> *out);

  /**
   * chmod(2) by inode id.
   * @param id the inode id
   * @param mode permission bits
   * @param now wall ns
   * @return 0 or ENOENT
   */
  int ChmodId(u64 id, u32 mode, u64 now);

  /**
   * chown(2) by inode id (kNoChange keeps a field).
   * @param id the inode id
   * @param uid new owner
   * @param gid new group
   * @param now wall ns
   * @return 0 or ENOENT
   */
  int ChownId(u64 id, u32 uid, u32 gid, u64 now);

  /**
   * utimensat(2) by inode id (0 keeps a time).
   * @param id the inode id
   * @param atime new atime (ns)
   * @param mtime new mtime (ns)
   * @param now wall ns
   * @return 0 or ENOENT
   */
  int UtimensId(u64 id, u64 atime, u64 mtime, u64 now);

  // ---- opaque records (sfs_ns_prim_impl.h) ----
  // A byte string per 64-bit id, journaled and checkpointed with the
  // namespace: hash_fs keeps its inode records here.

  /**
   * Replace an id's record.
   * @param id any nonzero id other than ~0
   * @param bytes the record (at most kMaxRecord bytes)
   * @return 0, EINVAL, E2BIG or ENOSPC
   */
  int RecPut(u64 id, const std::string &bytes);

  /**
   * Read an id's record.
   * @param id the id
   * @param out receives the record
   * @return 0 or ENOENT
   */
  int RecGet(u64 id, std::string *out);

  /**
   * Remove an id's record (absent is not an error).
   * @param id the id
   * @return 0 or EINVAL
   */
  int RecDel(u64 id);

  /** @return the number of records held */
  u64 RecCount();

  // ---- extended attributes ----

  /**
   * setxattr(2).
   * @param path the file
   * @param name attribute name
   * @param value attribute value (at most kMaxXattrValue bytes; longer than
   *        kXattrInline is kept in the record table)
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

  // ---- open handles (POSIX: an unlinked file stays until its last close) ----

  /**
   * Record an open handle on a held inode (open(2), or create(2) on a file
   * that exists). The handle is an OpenSlot naming (id, pid); the inode's
   * open count is its number of slots.
   * @param id the inode id
   * @param pid the holder's pid
   * @return 0, ENOENT (the inode is not held), or ENOSPC (slot table full)
   */
  int OpenId(u64 id, u32 pid);

  /**
   * Release one open handle (close(2)). When the inode is unlinked and this
   * was its last handle, the inode is freed by a logged kOpRelease record,
   * so the runtime deletes its data once the record drains.
   * @param id the inode id
   * @param pid the holder's pid
   * @param now wall ns (the release's change time)
   * @return 0, or ENOENT when no such handle is recorded
   */
  int CloseId(u64 id, u32 pid, u64 now);

  /**
   * Take the inode ids the last rebuild freed as orphans (unlinked files
   * with no open handle left at a restart or a repair). The caller deletes
   * their data. Process-local: only the runtime that rebuilt the tables
   * holds the list.
   * @return the ids, cleared from the list
   */
  std::vector<u64> TakeOrphans();

  // ---- runtime side: the op log ring ----

  /**
   * Copy whole op records from the ring head without consuming them (the
   * runtime's drain: copy, make the copy durable, then ConsumeRingTo).
   * @param max_bytes most record bytes to copy (at least one record is
   *        copied when any is present)
   * @param bytes receives the record images, back to back
   * @param first_seq receives the seq of the first record copied
   * @param last_seq receives the seq of the last record copied
   * @param next_head receives the ring head after these records
   * @return records copied
   */
  u32 PeekRing(u64 max_bytes, std::string *bytes, u64 *first_seq,
               u64 *last_seq, u64 *next_head);

  /**
   * Consume the ring up to a head PeekRing returned (its records are
   * durable, so their space may be reused).
   * @param next_head the head PeekRing returned
   */
  void ConsumeRingTo(u64 next_head);

  /**
   * Rebuild the tables from a durable image (the runtime, at startup, before
   * the segment is published). Takes the writer lock itself.
   * @param img the durable image
   * @param cursor receives the last seq replayed (the segment's new seq)
   * @return false when the image's checkpoint is malformed
   */
  bool RecoverFrom(const DurableImage &img, u64 *cursor);

  /**
   * Redo op records on the tables: each goes through the same ApplyLocked a
   * live op uses, whether or not its effect is already present.
   * @param payload whole op records, back to back
   * @return records that could not be applied
   */
  u32 RedoRecords(const std::string &payload);

  /**
   * Check the namespace's internal consistency (fsck): every live entry
   * names a held inode of its type, every file's nlink equals the live
   * entries naming it (unlinked files must be held open), every inode is
   * reachable from the root or held open, directory lists are well formed,
   * and hw_ >= size_. Runs under the read lock.
   * @param rep receives the findings
   * @return true when consistent
   */
  bool Fsck(FsckReport *rep);

  /**
   * Every held file with its size and stale-extent bound (fsck's data
   * checks): (id, size, hw).
   * @return the list
   */
  std::vector<std::tuple<u64, u64, u64>> Files();

  /**
   * Encode the segment's live state as a checkpoint. The copy is taken under
   * the read lock, so writers pause for its length only.
   * @param out receives the encoded checkpoint (header, then body)
   * @param seq receives the checkpoint's seq (every record through it)
   * @param pause_ms receives how long the read lock was held, in ms
   * @param timeout_ms how long to wait for a writer before giving up
   * @return false when no read lock was obtained in time
   */
  bool SerializeCheckpoint(std::string *out, u64 *seq, double *pause_ms,
                           double timeout_ms);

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
  RecSlot *Records() {
    return reinterpret_cast<RecSlot *>(Ptr(root_->records_off_));
  }
  /**
   * Find (or, with insert, claim) the slot of one record chunk (lock held).
   * @param id the record's id
   * @param chunk the chunk index
   * @param insert claim a free slot when absent
   * @return the slot, or null (absent, or no room to insert)
   */
  RecSlot *RecSlotLocked(u64 id, u32 chunk, bool insert);
  /**
   * Free every chunk of a record (lock held).
   * @param id the record's id
   */
  void RecDropLocked(u64 id);
  /**
   * Read a record's bytes from its chunks (lock held, read or write).
   * @param id the record's id
   * @param out receives the bytes
   * @return false when absent or a chunk is missing
   */
  bool RecReadLocked(u64 id, std::string *out);
  /**
   * Chunks a record of n bytes takes.
   * @param n the record's length
   * @return the chunk count (at least 1)
   */
  static u32 RecChunks(size_t n) {
    return n == 0 ? 1u : static_cast<u32>((n + kRecChunk - 1) / kRecChunk);
  }
  /**
   * Store a record's bytes in its chunks (lock held; room checked).
   * @param id the record's id
   * @param bytes the record
   * @return false when a chunk found no slot
   */
  bool RecStoreLocked(u64 id, const std::string &bytes);
  /** Apply kOpRecPut / kOpRecDel. */
  bool ApplyRecLocked(const OpRec &r, const std::string &path,
                      const std::string &path2);
  OpenSlot *OpenSlots() {
    return reinterpret_cast<OpenSlot *>(Ptr(root_->opens_off_));
  }

  /** Hash of an entry key (parent, name); never zero. */
  static u64 NameHash(u64 parent, const std::string &name);

  // ---- tables ----
  /** Find an inode by id (lock held); null when absent or an anchor. */
  Inode *FindInodeLocked(u64 id);
  /** Find an inode slot by id, fragment anchors included (lock held). */
  Inode *FindAnyInodeLocked(u64 id);
  /**
   * The inode an entry list hangs off: a local directory, or the fragment
   * anchor of a foreign one (lock held).
   * @param id the directory's id
   * @param create make the anchor of a foreign id when it has none
   * @return the inode, or null (a local id that is not held, no room)
   */
  Inode *FindDirOrAnchorLocked(u64 id, bool create);
  /**
   * Free a fragment anchor whose entry list is empty (lock held).
   * @param ino the anchor (anything else is left alone)
   */
  void MaybeFreeAnchorLocked(Inode *ino);
  /**
   * Check one path component of an *At primitive.
   * @param name the component
   * @return 0, EINVAL or ENAMETOOLONG
   */
  static int CheckName(const std::string &name);
  /** Insert an inode slot for id (lock held): the existing one, or null when full. */
  Inode *InsertInodeLocked(u64 id);
  /** Free an inode and its target and xattr slots (lock held). */
  void FreeInodeLocked(Inode *ino);
  /** Free a removed inode: a directory's negative entries go with it. */
  void FreeRemovedLocked(Inode *ino);
  /** Find the entry (parent, name) in any live or negative state; sets *hash. */
  Dentry *FindDentLocked(u64 parent, const std::string &name, u64 *hash);
  /** Insert a negative entry slot for (parent, name); null when the table is full. */
  Dentry *InsertDentLocked(u64 parent, u64 hash, const std::string &name);
  /** Link an entry at the head of its directory's sibling list. */
  void LinkDentLocked(Inode *dir, Dentry *d);
  /** Unlink an entry from its directory's sibling list. */
  void UnlinkDentLocked(Inode *dir, Dentry *d);
  /** Free negative entries whose removal has been applied. */
  void ReapNegLocked();
  u32 SlotOf(const Dentry *d) { return static_cast<u32>(d - Dentries()); }
  /** Find (or insert) an xattr slot; lock held. */
  XattrSlot *XattrSlotLocked(u64 id, const std::string &name, bool insert);
  /** @return the record id a spilled value of this slot is kept under */
  u64 XattrRecId(const XattrSlot *x) {
    return kInternalRecBase + static_cast<u64>(x - Xattrs());
  }
  /**
   * Set a slot's value: inline, or spilled into the record table (lock
   * held; room checked).
   * @param x the slot
   * @param value the value
   * @return false when the record table had no room
   */
  bool XattrStoreLocked(XattrSlot *x, const std::string &value);
  /**
   * A slot's value (lock held).
   * @param x the slot
   * @param out receives the value
   */
  void XattrValueLocked(XattrSlot *x, std::string *out);
  /**
   * Drop a slot's spilled value, if any (lock held).
   * @param x the slot
   */
  void XattrDropValueLocked(XattrSlot *x);
  /** Free every xattr slot of an inode; lock held. */
  void FreeXattrsLocked(Inode *ino);
  /** Find (or insert) an append-lock slot; lock held. */
  AppendSlot *AppendSlotLocked(u64 id, bool insert);
  /** Room checks: an insert in Apply must not fail after its push. */
  bool HasInodeRoomLocked() const;
  /** Whether an entry can be set: it reuses a slot, or the table has room (reaps negatives first). */
  bool HasEntryRoomLocked(const Dentry *existing);
  /** Whether xattr (id, name) can be set: it exists, or a slot is free. */
  bool HasXattrRoomLocked(u64 id, const std::string &name);
  /** @return a free target slot, or kNoSlot */
  u32 FreeTargetLocked();
  /**
   * The entry (parent, name) set live under `child`, creating it if absent.
   * @param parent the directory
   * @param name the entry's name
   * @param child the inode it names
   * @param type the child's kSfsType*
   * @param seq the record's seq
   * @return the entry, or null when the table is full
   */
  Dentry *EnsureEntryLocked(u64 parent, const std::string &name, u64 child,
                            u32 type, u64 seq);
  /**
   * Mark the entry (parent, name) removed when it still names `child`.
   * @param parent the directory
   * @param name the entry's name
   * @param child the inode the removal is for
   * @param seq the record's seq
   */
  void RemoveEntryLocked(u64 parent, const std::string &name, u64 child,
                         u64 seq);
  /** Keep the id counter past an id that appears in a record. */
  void NoteIdLocked(u64 id);

  // ---- redo (single_fs/DESIGN.md, 2.2) ----
  /**
   * Apply one op record to the tables. Idempotent: applying a record whose
   * effect is present changes nothing, and applying it to a table that
   * lacks the effect produces it. Live ops and replay both call this.
   * @param r the record
   * @param path its path (the entry name is its leaf)
   * @param path2 its second path, target or xattr payload
   * @return false when a table is full or a named inode is missing
   */
  bool ApplyLocked(const OpRec &r, const std::string &path,
                   const std::string &path2);
  /** Apply a create or mkdir record: the new inode and its entry. */
  bool ApplyEntryNewLocked(const OpRec &r, const std::string &path);
  bool ApplySymlinkLocked(const OpRec &r, const std::string &path,
                          const std::string &target);
  /** Apply an unlink or rmdir record: the entry goes, the inode is freed or re-counted. */
  bool ApplyRemoveLocked(const OpRec &r, const std::string &path);
  /** Apply a link record: the new name and the new link count. */
  bool ApplyLinkLocked(const OpRec &r, const std::string &dst);
  bool ApplyRenameLocked(const OpRec &r, const std::string &src,
                         const std::string &dst);
  /** Apply a chmod, chown or utimens record (resulting values). */
  bool ApplyAttrLocked(const OpRec &r);
  /** Apply a truncate or size record (resulting size and times). */
  bool ApplySizeLocked(const OpRec &r);
  /** Apply a setxattr record: path2 is name NUL value. */
  bool ApplyXattrLocked(const OpRec &r, const std::string &path2);
  /** Apply a removexattr record: the named slot is freed. */
  bool ApplyRemoveXattrLocked(const OpRec &r, const std::string &name);
  /** Set the parent directory's times and seq after a change in it. */
  void TouchDirLocked(u64 dir_id, const OpRec &r);

  // ---- resolution (lock held) ----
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

  // ---- op log ----
  /** Whether the ring has room for a record with these path lengths. */
  bool HasLogRoomLocked(size_t plen, size_t p2len);
  /**
   * Make a fresh record of one type.
   * @param type kOp*
   * @param id the subject inode
   * @param now the change time (ns); also the default atime and mtime
   * @return the record, seq unset
   */
  static OpRec NewRecLocked(u32 type, u64 id, u64 now);
  /**
   * Append a record to the ring (under the lock; room checked first).
   * @param r the record; its seq_ is set here
   * @param path the record's path
   * @param path2 the record's second path or payload
   * @return the record's seq
   */
  u64 PushOpLocked(OpRec *r, const std::string &path,
                   const std::string &path2);
  /**
   * Push a record and apply it, passing the crash points before the push,
   * after it, and after the apply.
   * @param r the record; its seq_ is set here
   * @param path the record's path
   * @param path2 the record's second path or payload
   * @return ApplyLocked's result
   */
  bool PushApplyLocked(OpRec *r, const std::string &path,
                       const std::string &path2);
  /** Apply a trim record: hw_ = size. */
  bool ApplyTrimLocked(const OpRec &r);
  /**
   * Mint a new inode id.
   * @param id receives it
   * @return false when the 48-bit counter is exhausted
   */
  bool MintIdLocked(u64 *id);
  /**
   * rmdir(2) / unlink(2) under the lock.
   * @param path the name to remove
   * @param dir true for rmdir
   * @param now wall ns
   * @return 0 or an errno
   */
  int RemoveLocked(const std::string &path, bool dir, u64 now);

  /**
   * Run a mutation under the writer lock, retrying while the log has no
   * room (the runtime drains it).
   * @param plen first path length (for the log-room check)
   * @param p2len second path length
   * @param fn the mutation, run under the writer lock; returns an errno or 0
   * @return the mutation's result, or ENAMETOOLONG
   */
  int Mutate(size_t plen, size_t p2len, const std::function<int()> &fn,
             size_t p2max = kMaxPath);

  // ---- repair and rebuild (sfs_ns_repair_impl.h) ----

  /** Clear the tables (not the append locks) and restore the root. */
  void WipeTablesLocked();
  /**
   * Replay a durable image into the (wiped) tables.
   * @param img the image
   * @param cursor the last seq applied so far; updated
   * @return false when the checkpoint is malformed
   */
  bool ReplayImageLocked(const DurableImage &img, u64 *cursor);
  /**
   * Restore the checkpoint into the wiped tables.
   * @param blob the encoded checkpoint
   * @param seq receives its seq
   * @return false when it is malformed
   */
  bool LoadCheckpointLocked(const std::string &blob, u64 *seq);
  /**
   * Encode the live tables (the checkpoint body). Lock held (read or write).
   * @param out receives the body
   */
  void EncodeBodyLocked(std::string *out);
  /**
   * Redo one record if it is past the cursor.
   * @param r the record
   * @param path its path
   * @param path2 its second path or payload
   * @param cursor the last seq applied; advanced when the record is applied
   * @return false when the record could not be applied
   */
  bool ReplayRecordLocked(const OpRec &r, const std::string &path,
                          const std::string &path2, u64 *cursor);
  /**
   * Rebuild the tables from the image and the ring, under a writer lock this
   * process holds (frozen, or taken by RecoverFrom).
   * @param img the durable image
   * @param ckpt_ok receives false when the image's checkpoint is malformed
   * @return the last seq the tables now reflect
   */
  u64 RebuildLocked(const DurableImage &img, bool *ckpt_ok);
  /**
   * Rebuild after a dead writer, while the lock is frozen by this process:
   * wait for live readers, rebuild, then unfreeze.
   * @param img the durable image
   */
  void RebuildAfterWriterDeath(const DurableImage &img);
  /**
   * Fsck's per-entry pass: count each file's live entries, check entry
   * targets, and walk the directory lists.
   * @param rep the report
   * @param links receives the live-entry count per inode id
   * @param reached receives the ids some live entry names
   */
  void FsckEntriesLocked(FsckReport *rep, std::unordered_map<u64, u32> *links,
                         std::set<u64> *reached);
  /** Insert the root inode (Format and rebuild). */
  void InitRootInodeLocked();
  /** Record this mapping for the threads' exit cleanup. */
  void NoteMapped();

  /**
   * Freeze the lock out of a dead writer's hands (clients then wait until
   * the repair finishes).
   * @param dead pids already known dead
   * @param frozen_pid receives the frozen writer's pid when this returns true
   * @return true when frozen now
   */
  bool FreezeDeadWriter(const std::set<u32> &dead, u32 *frozen_pid);
  /** Clear dead threads' read holds and freeze out a dead writer (takes no
   *  mutex: it runs while a lock wait spins). */
  void ReapAndFreeze();
  /** Free the registrations of dead threads, clearing their read holds.
   *  @param dead receives their pids
   *  @return registrations freed */
  u32 ReapDeadThreads(std::set<u32> *dead);
  /** Find (or insert) the open slot of (id, pid); lock held. */
  OpenSlot *OpenSlotLocked(u64 id, u32 pid, bool insert);
  /** Close one handle and log the release if it frees an orphan; lock held. */
  int ReleaseOpenLocked(u64 id, u32 pid, u64 now);
  /** Recount every inode's open count from the open slots; lock held. */
  void RecountOpensLocked();
  /** Free the unlinked inodes with no open handle, and list the files
   *  among them for data deletion; lock held. */
  void ReapOrphansLocked();
  /** Apply a kOpRelease record: the inode is freed when it says so. */
  bool ApplyReleaseLocked(const OpRec &r);
  /** Release append locks whose holder pid died. */
  void FreeDeadAppendLocks(const std::set<u32> &dead);
  /** Close the open handles of pids that died (their last close may free
   *  an unlinked inode, which is logged like any other change). */
  void ReleaseDeadOpens();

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

  ctp::ipc::PosixShmMmap backend_;
  bool mapped_ = false;
  bool owner_ = false;
  std::mutex repair_mu_;  ///< one repair at a time (runtime)
  std::mutex orphan_mu_;  ///< guards orphans_
  std::vector<u64> orphans_;  ///< files freed by the last rebuild (TakeOrphans)
  std::mutex frozen_mu_;  ///< runtime threads while frozen (RepairGuard)
  std::atomic<bool> released_size_locks_{false};  ///< see TakeReleasedSizeLocks
  char *base_ = nullptr;
  Root *root_ = nullptr;
};

}  // namespace clio::cte::single_fs::ns

#include <clio_cte/single_fs/sfs_ns_impl.h>
#include <clio_cte/single_fs/sfs_ns_repair_impl.h>
#include <clio_cte/single_fs/sfs_ns_prim_impl.h>

#endif  // CLIO_CTE_SINGLE_FS_SFS_NS_H_
