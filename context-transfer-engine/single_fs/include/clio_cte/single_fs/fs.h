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
 * @file fs.h
 * single_fs: the namespace the FUSE daemon runs in-process. Operations
 * take inode numbers (FUSE's low-level API): the kernel walks paths and
 * caches dentries, attributes and pages. This class holds a memory-bounded
 * cache of the filesystem's items, applies every change as a redo record
 * (logged before it takes effect), and keeps the CTE current:
 *   - journal flush: buffered records -> a journal chunk, synced;
 *   - write-back: changed items -> their blobs, then the superblock's
 *     write-back mark W advances and covered chunks are deleted;
 *   - eviction: over the budget, items with no record past W, no kernel
 *     reference and no open handle leave memory (rule E, single.md 9.4);
 *   - recovery at Mount: superblock, then replay of the journal after W.
 * See filesystem/single.md section 9 for the protocol and its invariants.
 */

#ifndef CLIO_CTE_SINGLE_FS_FS_H_
#define CLIO_CTE_SINGLE_FS_FS_H_

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <set>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clio_cte/core/read_runs.h>
#include <clio_cte/single_fs/mount_lock.h>
#include <clio_cte/single_fs/ns_mutex.h>
#include <clio_cte/single_fs/store.h>
#include <clio_cte/single_fs/types.h>
#include <clio_cte/single_fs/written_map.h>

namespace clio::cte::single_fs {

/** Where Options::on_step is called. */
enum class Step {
  kJournalTaken,     ///< records taken for a chunk that is not yet stored
  kWriteBackTaken,   ///< a write-back captured its items, stored none yet
  kWriteBackStored,  ///< its items are durable, the superblock is not yet
};

/** Mount options. */
struct Options {
  clio::run::PoolId core;            ///< the CTE core pool
  std::string name = "single_fs";          ///< the filesystem's tag prefix
  size_t cache_bytes = 256u << 20;   ///< memory budget of cached items
  u32 flush_ms = 100;                ///< least time between journal syncs
  /** Least time between journal syncs while the only records are writes that
   *  made files longer: what a kill may take of a stream not yet fsynced. */
  u32 growth_ms = 1000;
  u32 writeback_ms = 1000;           ///< least time between write-backs
  /** Longest rest after a write-back that took long (RestAfter): as long as
   *  Linux keeps dirty data. A power loss may take what was not fsynced since,
   *  and a mount replays it. */
  u32 writeback_rest_ms = 30000;
  u32 stats_s = 0;                   ///< log a stats line this often (0: off)
  /** Pages to load ahead of many small reads that move through one file
   *  together (0: off). They go into the shm write-through cache. */
  u32 read_ahead_pages = 32;
  /** Convert a store with one data tag per file (kLayoutTagPerFile) at
   *  mount, or finish a conversion. No way back; off, the mount refuses. */
  bool convert_old = false;
  /** A conversion moves about this many bytes between two syncs, and needs
   *  that much free space. */
  u64 convert_batch = 32u << 20;
  /** Called at each Step without mu_ held (tests order threads with it). */
  std::function<void(Step)> on_step;
};

/**
 * Whether a write-back nobody asked for has to wait: its flush of the drives
 * costs a drive that takes a stream of data up to a second of writes. It
 * waits for a quiet moment, at most Options::writeback_rest_ms.
 * @param streamed bytes of file data written since the last look, at least
 *                 Options::flush_ms ago
 * @param since_ms time since the last write-back began
 * @param opt the mount options
 */
inline bool WriteBackWaits(u64 streamed, u64 since_ms, const Options &opt) {
  constexpr u64 kStream = 8u << 20;  // 80 MB/s with the default flush_ms
  return streamed >= kStream && since_ms < opt.writeback_rest_ms;
}

/** One readdir result. */
struct DirItem {
  std::string name;
  u64 ino = 0;
  u32 type = 0;
  u64 cookie = 0;  ///< resume after this entry with this cookie
};

/** setattr mask bits. */
inline constexpr u32 kSetMode = 1;
inline constexpr u32 kSetUid = 2;
inline constexpr u32 kSetGid = 4;
inline constexpr u32 kSetSize = 8;
inline constexpr u32 kSetAtime = 16;
inline constexpr u32 kSetMtime = 32;

class Fs {
 public:
  explicit Fs(Options opt);
  ~Fs();
  Fs(const Fs &) = delete;
  Fs &operator=(const Fs &) = delete;

  /**
   * Recover the filesystem from the CTE (formatting it when empty) and
   * start the background flush/write-back thread.
   * @return 0 or an errno (EBUSY: another pool or runtime on this node
   *         has this name mounted)
   */
  int Mount();

  /** Flush, write everything back, stop the thread. Idempotent. */
  void Unmount();

  /**
   * The store under this namespace, for a layer that adjusts how it reaches
   * the CTE before Mount (see Store::Core).
   * @return the store (owned by this Fs)
   */
  Store *GetStore() { return &store_; }

  // ---- namespace (all return 0 or an errno) ----

  /** What a read called with `cached` returns when it would have to wait: for
   *  the namespace lock, or for a record that is not in memory. Nothing was
   *  done then. Such a call never blocks, so a runtime worker may make it. */
  static constexpr int kNotCached = -1;

  /** lookup: the child's attributes; counts a kernel reference. */
  int Lookup(u64 parent, const std::string &name, Attr *out,
             bool cached = false);
  /**
   * Walk a path from the root under one lock, counting no kernel reference.
   * @param path components separated by '/', without "." and ".."
   * @param out receives the attributes of what the path names
   * @param cached see kNotCached
   * @return 0, an errno, or kNotCached
   */
  int Resolve(const std::string &path, Attr *out, bool cached = false);
  /** forget: drop `n` kernel references. */
  void Forget(u64 ino, u64 n);
  /** getattr. */
  int GetAttr(u64 ino, Attr *out, bool cached = false);
  /**
   * Create a file, directory or symlink and its entry; counts a kernel
   * reference. @param created set when made (vs found, without excl)
   */
  int Create(u64 parent, const std::string &name, u32 type, u32 mode, u32 uid,
             u32 gid, const std::string &target, bool excl, Attr *out,
             bool *created) {
    return WithRoom([&] {
      return TryCreate(parent, name, type, mode, uid, gid, target, excl, out,
                       created);
    });
  }
  /** link: a new name for `ino`; counts a kernel reference. */
  int Link(u64 ino, u64 parent, const std::string &name, Attr *out) {
    return WithRoom([&] { return TryLink(ino, parent, name, out); });
  }
  /** unlink a non-directory. */
  int Unlink(u64 parent, const std::string &name);
  /** rmdir an empty directory. */
  int Rmdir(u64 parent, const std::string &name);
  /** rename (flags: RENAME_NOREPLACE = 1, RENAME_EXCHANGE = 2). */
  int Rename(u64 parent, const std::string &name, u64 parent2,
             const std::string &name2, u32 flags);
  /** setattr of the fields in `mask` (kSet*); returns the new attributes. */
  int SetAttr(u64 ino, u32 mask, const Attr &in, Attr *out);
  /** readlink. */
  int Readlink(u64 ino, std::string *target);
  /**
   * readdir: entries with cookie > `after`, in cookie order, at most `max`.
   */
  int Readdir(u64 dir, u64 after, size_t max, std::vector<DirItem> *out);
  /** Extended attributes. */
  int SetXattr(u64 ino, const std::string &name, const std::string &value,
               int flags) {
    return WithRoom([&] { return TrySetXattr(ino, name, value, flags); });
  }
  int GetXattr(u64 ino, const std::string &name, std::string *value,
               bool cached = false);
  /** GetXattr of what a path names (see Resolve), in one call. */
  int GetXattrAt(const std::string &path, const std::string &name,
                 std::string *value, bool cached = false);
  int ListXattr(u64 ino, std::string *names);
  int RemoveXattr(u64 ino, const std::string &name);

  // ---- files ----

  /** open: counts a handle; O_TRUNC truncates. */
  int Open(u64 ino, int flags);
  /**
   * open(2) by path: finds the parent, creates or looks up the file, and
   * counts a handle, but no lookup.
   * @param path from the root, without "." and ".."
   * @param flags open flags (O_CREAT, O_EXCL and O_TRUNC matter)
   * @param mode permissions of a created file
   * @param uid owner of a created file
   * @param gid group of a created file
   * @param out the file's attributes before any truncation
   * @return 0 or an errno; on an error no handle is held
   */
  int OpenPath(const std::string &path, int flags, u32 mode, u32 uid, u32 gid,
               Attr *out);
  /** release: drops a handle (frees an unlinked, unreferenced file). */
  void Release(u64 ino);
  /** read: bytes read (short at EOF), or -errno. */
  std::int64_t Read(u64 ino, u64 off, size_t n, char *buf);
  /** write at an offset: bytes written, or -errno. */
  std::int64_t Write(u64 ino, u64 off, const char *buf, size_t n);
  /** write at the end (O_APPEND): bytes written, or -errno. */
  std::int64_t Append(u64 ino, const char *buf, size_t n);
  /** fallocate without KEEP_SIZE: raise the size to `end`. */
  int Allocate(u64 ino, u64 end);
  /**
   * The losses (InodeEnt::lost_seq) a handle opened now need not hear of:
   * all of them, except a latest one no handle has reported yet.
   * @param ino the inode
   * @return the value to start the handle's `seen` counter with
   */
  u64 SampleLost(u64 ino);
  /**
   * fsync / fsyncdir: the inode's data and every record changing it.
   * @param ino the inode
   * @param seen the calling handle's loss counter (SampleLost), updated here;
   *        nullptr: no handle, a loss is reported unless one already was
   * @return 0 or an errno; EIO when a replaced runtime may have lost data
   *         this handle had not synced
   */
  int Fsync(u64 ino, u64 *seen = nullptr);
  /**
   * close of a handle that may have written: report a write that could not
   * be stored, as far as known now. It neither syncs (fsync does) nor waits
   * for buffered pages to land below the shm cache: a flush failing later
   * is reported by fsync, or by a later close of a file with unsynced data.
   * Unsynced data that went down with its runtime is reported here too.
   * @param ino the inode
   * @param seen the handle's loss counter, as in Fsync
   * @return 0, or the errno of a failed flush (ENOSPC for a full store), or
   *         EIO for data lost with the runtime
   */
  int Flush(u64 ino, u64 *seen = nullptr);

  /** Approximate bytes the cache holds (tests, statistics). */
  size_t CachedBytes() const { return cached_bytes_.load(); }
  /** Reads answered with zeros without asking the store, because no byte of
   *  their range was ever written. */
  u64 UnwrittenReads() const { return unwritten_reads_.load(); }
  /** Items in memory (tests). */
  size_t CachedItems();
  /** Write back everything now and evict down to the budget (tests). */
  int Checkpoint();

 private:
  struct PendingFree;
  struct InodeEnt;
  struct BlockEnt;
  /** (dir ino, block number) */
  struct BlockKey {
    u64 dir;
    u64 block;
    bool operator==(const BlockKey &o) const {
      return dir == o.dir && block == o.block;
    }
  };
  struct BlockKeyHash {
    size_t operator()(const BlockKey &k) const {
      return std::hash<u64>()(k.dir * 0x9E3779B97F4A7C15ull ^ k.block);
    }
  };
  /** An LRU list position: an inode or a block. */
  struct LruKey {
    bool is_block;
    BlockKey key;  ///< inode: {ino, 0}
  };

  /**
   * Claim the pages a write of [off, off + n) puts first: pages of a file
   * this mount created that no put has touched. Marks the bytes written, so
   * from here on every read of them goes to the store.
   * Waits (on fresh_cv_) while another write's first put of one of these
   * pages is in flight, so a claimed page's put is the first of that page
   * anywhere -- the guarantee kCtePutNewBlob asks for (#1550).
   * @param g the caller's hold of mu_ (released while waiting)
   * @param ino the file
   * @param off byte offset of the write
   * @param n bytes written (> 0)
   * @param fresh out: the claimed pages, ascending; each is in
   *        fresh_inflight_ until ReleaseFreshPages
   */
  void ClaimFreshPages(std::unique_lock<NsMutex> *g, u64 ino, u64 off,
                       size_t n, std::vector<u64> *fresh);

  /**
   * End the first puts claimed by ClaimFreshPages and wake their waiters.
   * @param ino the file
   * @param fresh the claimed pages (cleared)
   */
  void ReleaseFreshPages(u64 ino, std::vector<u64> *fresh);

  /**
   * Make file data durable, group-committed: one data tag holds every
   * file's pages, so one sync covers every put and delete that completed
   * before it started. A caller whose operations a later-started sync
   * already covered returns at once.
   * @param need data_ops_ value the caller's operations reached
   * @param force sync even when covered (to take a pending flush error)
   * @return 0 or the sync's errno (also left on every file with unsynced
   *         data: a failed sync cannot say whose bytes it lost)
   */
  int SyncAllData(u64 need, bool force);

  /**
   * A data sync failed: every cached file with data written since the last
   * successful sync keeps the error for its next fsync and close.
   * @param rc the errno
   */
  void AttributeDataErrorLocked(int rc);

  /**
   * One past the highest page of `ino` the data tag holds, from a scan of
   * the tag made once per mount on first need (files whose stale extent a
   * crash left unknown).
   * @param ino the file
   * @param end receives the page bound (0: no page)
   * @return 0 or EIO
   */
  int StoredPagesEnd(u64 ino, u64 *end);

  // ---- cache (fs_cache.cc); every *Locked runs under mu_ ----
  InodeEnt *InodeLocked(u64 ino, int *rc);
  /**
   * The child a directory's entry names.
   * @param parent inode of the directory
   * @param name the entry
   * @param rc receives 0 or an errno
   * @return the child, or null with *rc set
   */
  InodeEnt *FindLocked(u64 parent, const std::string &name, int *rc);
  /** Resolve, under mu_; @return the inode, or null with *rc set. */
  InodeEnt *ResolveLocked(const std::string &path, int *rc);
  /**
   * Run a read under mu_.
   * @param cached only if that needs no waiting (kNotCached)
   * @param fn the read; returns 0 or an errno
   * @return what fn returned, or kNotCached
   */
  template <typename Fn>
  int ReadLocked(bool cached, Fn &&fn) {
    std::unique_lock<NsMutex> g(mu_, std::defer_lock);
    if (!cached) {
      g.lock();
    } else if (!g.try_lock()) {
      return kNotCached;
    }
    cached_only_ = cached;
    const int rc = fn();
    cached_only_ = false;
    return rc;
  }
  BlockEnt *BlockLocked(u64 dir, u64 block, int *rc);
  BlockEnt *BlockForLocked(u64 dir, const std::string &name, int *rc);
  void TouchLocked(InodeEnt *e);
  void TouchLocked(BlockEnt *b, const BlockKey &k);
  /** Set or erase one entry of a block, keeping its charge current. */
  void SetEntryLocked(BlockEnt *b, const std::string &name, const Dirent &e);
  void EraseEntryLocked(BlockEnt *b, const std::string &name);
  void EvictLocked();
  void MarkDirtyLocked(InodeEnt *e);
  void MarkDirtyLocked(BlockEnt *b);
  /** Insert a new inode entry (created, or loaded). */
  InodeEnt *AddInodeLocked(InodeRec rec, u64 stored_seq, u32 slot);
  /** Insert a new block entry. */
  BlockEnt *AddBlockLocked(const BlockKey &k, DirBlockRec rec, u64 stored_seq,
                           u32 slot);
  /** Remove an inode (and, for a directory, its cached blocks) from memory
   *  after a record freed it; queue its data and blobs for deletion. */
  void DropFreedLocked(u64 ino, u64 seq);
  /** Mint a new inode id (raising the durable reservation when needed). */
  int MintInoLocked(u64 *ino);
  /**
   * Raise the durable inode-id reservation by kIdBlock when less than half
   * a block is left, committing the superblock outside mu_ (the durability
   * loop calls it each round). Without it every kIdBlock-th create synced
   * the superblock while holding mu_, stalling every operation ~0.1-1 s.
   */
  void ReserveInosAhead();
  bool EvictableLocked(const InodeEnt &e) const;

  // ---- records (fs_apply.cc) ----
  /**
   * Assign a seq, apply, buffer for the journal.
   * @param r the record; its seq is set
   * @param growth a write made a file longer: the journal thread may leave
   *        this one longer than other records
   * @return 0 or an errno
   */
  int LogApplyLocked(Rec *r, bool growth = false);
  /** Apply a record to the cached items (live ops and replay alike). */
  int ApplyLocked(const Rec &r);
  /** In replay, ENOENT means "freed later in the log": skip that part. */
  bool GoneLocked(int rc) const;
  /** A directory's entries changed: stamp it and move its entry count. */
  void DirChangedLocked(u64 dir, const Rec &r, int delta);
  int ApplyCreate(const Rec &r);
  int ApplyEntryChange(const Rec &r);
  int ApplyRename(const Rec &r);
  int ApplyInodeOnly(const Rec &r);
  int ApplySplit(const Rec &r);
  /** Split the block holding `name` when it is too full (logs kRecSplit). */
  int MaybeSplitLocked(u64 dir, const std::string &name);

  // ---- data (fs_data.cc) ----
  /**
   * Write at an offset; the caller may already hold the file's size lock.
   * @return bytes written, or -errno
   */
  std::int64_t WriteImpl(u64 ino, u64 off, const char *buf, size_t n,
                         bool have_lock);
  /**
   * Under the file's size lock: clean the stale extent past the size if
   * any (durably, then logged), then log the size raised to `end`.
   * @param ino the file
   * @param end the new size (no-op when not past the size)
   * @param old_size receives the size before
   * @param reserved set when the size was raised
   * @return 0 or an errno
   */
  int ReserveHeld(u64 ino, u64 end, u64 *old_size, bool *reserved);
  /**
   * Under the size lock: give back a reservation whose bytes were not all
   * stored (only if no one changed the size since).
   */
  void LowerHeld(u64 ino, u64 expect, u64 to);
  /**
   * Delete/zero stored bytes in [from, hw).
   * @param ino the file
   * @param from first byte to clean
   * @param hw the stale-extent bound, or kHwUnknown (then every stored page
   *        at or past `from`, by the data tag scan and `known_end`)
   * @param known_end bytes this mount may have stored (the size before a
   *        shrink); bounds the cleanup when hw is unknown
   * @return 0 or an errno
   */
  int CleanStale(u64 ino, u64 from, u64 hw, u64 known_end);
  /**
   * Remove a file's stored bytes past its logged size, and log that they are
   * gone. The caller holds the file's size lock.
   *
   * The record that set the size must be device-synced (WaitDurable) first. If
   * it is lost after the bytes are removed, the file comes back at its old size
   * with zeros where fsynced data was (#1586). Having put the record is enough
   * for a process kill but not for power loss: the core frees the pages' blocks
   * at once and may give them to another file, so the old size would return
   * over that file's data.
   * @param size the file's size
   * @param hw the stale-extent bound, as for CleanStale
   * @param known_end end of the bytes this mount may have put
   * @return 0 or an errno; after an error the trim is still pending (hw stays
   *         above the size) and the next growth or shrink does it
   */
  int TrimHeld(u64 ino, u64 size, u64 hw, u64 known_end);
  /** Truncate to `size` (grow or shrink), under the size lock. */
  int TruncateFile(u64 ino, u64 size);
  /** Log that no stored byte lies at or past `size` (kRecTrim). */
  int MarkTrimmed(u64 ino, u64 size);
  /** The size lock of an open (so pinned) file. */
  std::mutex *SizeMutex(u64 ino, int *rc);
  /**
   * Notice a replaced runtime: every file with data put and not yet synced
   * may have lost it, also when the next sync finds nothing to complain of.
   */
  void NoteRuntime();
  /**
   * Hand a handle the loss it has not heard of. Caller holds mu_.
   * @param e the file
   * @param seen the handle's counter, or nullptr (see Fsync)
   * @return EIO, or 0 when there is nothing new
   */
  static int TakeLostLocked(InodeEnt *e, u64 *seen);

  /**
   * The error an fsync or close of a file reports: a latched failed write,
   * reported once and then cleared, as Linux reports a writeback error; else
   * `rc`; else a data loss this handle has not heard of.
   * @param e the inode, or nullptr
   * @param rc the sync's own errno, 0 if none
   * @param seen the handle's counter, or nullptr (see Fsync)
   * @return 0 or an errno
   */
  static int TakeErrorLocked(InodeEnt *e, int rc, u64 *seen);

  // ---- one try of an operation that may need room (see WithRoom) ----
  int TryCreate(u64 parent, const std::string &name, u32 type, u32 mode,
                u32 uid, u32 gid, const std::string &target, bool excl,
                Attr *out, bool *created);
  int TryLink(u64 ino, u64 parent, const std::string &name, Attr *out);
  int TrySetXattr(u64 ino, const std::string &name, const std::string &value,
                  int flags);

  // ---- durability (fs_durable.cc) ----
  /**
   * Keep every other pool and runtime off this filesystem until Unmount.
   * @return 0 (also where the platform has no such lock) or an errno
   */
  int TakeMountLock();
  /** Mount, once the lock is held. @return 0 or an errno */
  int MountHeld();
  /** The journal thread: hands the buffered records over every flush_ms. */
  void JournalLoop();
  /** The write-back thread: stores changed items, evicts over the budget. */
  void WriteBackLoop();
  /**
   * Sleep one flush period, or until the threads must stop.
   * @param asked ends the sleep early once it is true, or nullptr
   * @return false when the caller must exit
   */
  bool WaitPeriod(const std::atomic<bool> *asked = nullptr);
  /** Call Options::on_step, when set. */
  void AtStep(Step step) {
    if (opt_.on_step) opt_.on_step(step);
  }
  /**
   * Free what deletes and truncates left behind on a full store: commit their
   * records, write back, and wait for the reaper. Takes dmu_ and mu_; the
   * caller holds neither.
   * @param need bytes the caller wants to admit
   * @return true if new files and data fit again
   */
  bool MakeRoom(u64 need = kCreateRoom);
  /**
   * Take room for data that needs new space, making some if there is none:
   * names admitted but not written yet have a claim to what is free, and
   * without their items on the device nothing deleted is freed (#1686). The
   * caller holds no size lock, dmu_ or mu_.
   * @param bytes what the data will occupy
   * @return 0 or ENOSPC
   */
  int AdmitData(u64 bytes);
  /** What an operation returns instead of growing a full namespace. */
  static constexpr int kNoRoom = -1;
  /** Space a new name may take on the device: its inode's two slots of 4 KiB,
   *  and 1 KiB for its share of a directory block and of the journal. Longer
   *  names are added by NameRoom. */
  static constexpr u64 kCreateRoom = 9 * 1024;
  /**
   * Count the free space again without writing anything back: the core holds
   * all that was admitted but data being put and names not stored yet, which
   * are taken off. Only while there is plenty; caller holds dmu_.
   * @return false if a write-back has to come first: little space is left, or
   *         much of what was admitted is names not stored yet
   */
  bool CountRoom();
  /** The two slots of a new directory's first block. */
  static constexpr u64 kDirRoom = 8 * 1024;
  /** @return bytes a name takes in both slots of a half-full block */
  static u64 NameRoom(const std::string &name) { return 4 * name.size(); }
  /**
   * Take room for a change that makes the namespace larger, and start a
   * write-back in the background when little is left. Caller holds mu_.
   * @param bytes an upper bound of what its items will occupy
   * @return false if there is none left: return kNoRoom
   */
  bool AdmitLocked(u64 bytes) {
    names_admitted_.fetch_add(bytes);  // first: see CountRoom
    if (!store_.Admit(bytes)) {
      names_admitted_.fetch_sub(bytes);
      return false;
    }
    if (store_.RoomLow()) {
      sync_asked_ = true;
      stop_cv_.notify_all();
    }
    return true;
  }
  /**
   * Run an operation that makes the namespace larger; if the store is full,
   * make room and run it once more. A full store must not take new names:
   * they would use up the reserve its deletes need (#1686).
   * @param op returns 0, an errno, or kNoRoom having changed nothing
   * @return 0 or an errno (ENOSPC if there is no room)
   */
  template <typename F>
  int WithRoom(F op) {
    int rc = op();
    if (rc != kNoRoom) return rc;
    if (!MakeRoom()) return ENOSPC;
    rc = op();
    return rc == kNoRoom ? ENOSPC : rc;
  }
  /**
   * Store the buffered records as one chunk. Caller holds jmu_.
   * @param flush also flush the drives, with every chunk handed over so far
   * @return 0 or an errno
   */
  int FlushJournal(bool flush);
  /** Flush the drives if a chunk was only handed over. Caller holds jmu_.
   *  @return 0 or an errno */
  int FlushHandedOver();
  /**
   * The journal is on the drives up to `seq`: queue the data of the files
   * freed by then for deletion. Not before: a power loss would bring such a
   * file back without its data. It can go even while write-back is stuck (a
   * full tier is exactly when it is).
   */
  void NoteFlushed(u64 seq);
  /**
   * Take the buffered records for the next chunk. Caller holds jmu_ (until
   * CommitChunk returned) and mu_.
   * @param c receives the chunk
   * @return false when nothing is buffered
   */
  bool TakeJournalLocked(Chunk *c);
  /**
   * Put and sync a taken chunk; on failure its records go back in front of
   * the buffer. On a full store it goes in small pieces, each its own chunk:
   * the space of the files the first ones delete makes room for the next, and
   * a long run of deletes never needs more than one piece of the core's
   * reserve at a time (#1686). Caller holds jmu_.
   * @param c the chunk TakeJournalLocked filled
   * @param flush also flush the drives
   * @return 0 or an errno
   */
  int CommitChunk(const Chunk &c, bool flush);
  /**
   * Put and sync one chunk.
   * @param c the chunk
   * @param frees whether a record in it frees something
   * @param flush also flush the drives
   * @return 0 or an errno, having changed nothing in memory
   */
  int CommitPiece(const Chunk &c, bool frees, bool flush);
  /**
   * Store every changed item, advance W and delete the chunks it covers.
   * Caller holds dmu_ and not jmu_, which is taken only while the items are
   * captured and the records up to them become durable.
   *
   * Three things must reach the drives in this order: the records, the items,
   * the superblock. With `finish`, each gets its own flush. Without, only the
   * records do; that flush covers the items the call before stored, so their
   * superblock is written now, and the items of this call wait in stored_.
   * @param finish end with W covering the items captured now
   * @return 0 or an errno (the items stay dirty, W does not move)
   */
  int WriteBack(bool finish);
  int WriteBackHeld(bool finish);  ///< WriteBack's work
  struct Round;  ///< what one write-back stores
  /**
   * Fill a round. Caller holds dmu_, jmu_ and mu_, and stored_ is still set.
   * @param r the round
   * @param have_chunk whether records were taken along with it
   * @param chunk those records
   */
  void CaptureLocked(Round *r, bool have_chunk, const Chunk &chunk);
  /** Put a round's items into their slots. @return 0 or an errno */
  int StoreItems(Round *r);
  /**
   * Move W past a round whose items are on the drives.
   * @param r the round
   * @param flush whether the superblock must be on the drives on return
   * @return 0 or an errno, having changed nothing in memory
   */
  int FinishRound(const Round &r, bool flush);
  /**
   * Make a superblock durable: committed_ with `change` applied, the next
   * generation, in the other slot. Takes smu_.
   * @param change edits the superblock
   * @param flush false: it need not survive a power loss yet; the one before
   *        it then stays usable until it does
   * @return 0 or an errno
   */
  template <typename F>
  int CommitSuper(F change, bool flush = true);
  /**
   * CommitSuper with another layout and nothing else changed.
   * @param layout kLayout*
   * @return 0 or an errno
   */
  int CommitLayout(u32 layout);
  /**
   * Load the current superblock into committed_. A blank store is formatted;
   * a store that holds anything but has no superblock this version can use is
   * refused and left as it is.
   * @return 0, EIO (no usable superblock) or EPROTO (another version's store)
   */
  int LoadSuper();
  /**
   * Whether committed_'s layout can be mounted: a store in an old layout, or
   * half converted, only with Options::convert_old. Logs why not.
   * @return 0 or EPROTO
   */
  int CheckLayout();

  /**
   * Move all file data of an old store (kLayoutTagPerFile, or a conversion
   * cut short) into the shared data tag. Called before the journal is
   * replayed, which then finds the data where it expects it. The superblock
   * says kLayoutConverting while it runs; the mount sets the new layout after
   * it. A crash at any point leaves a store that this function finishes.
   * @return 0 or an errno (ENOSPC before the first change: nothing changed)
   */
  int ConvertOldData();
  /**
   * Whether a conversion may begin or go on; logs why not. Finds room for a
   * batch: a conversion that goes on first drops the copies its last batch
   * left, which hold the space it needs.
   * @param files the files with a data tag of their own
   * @param resumed whether it goes on with one begun before
   * @return 0 or an errno, with no file's data changed
   */
  int PrepareConvert(const std::vector<Store::OldFile> &files, bool resumed);
  /**
   * Move the pages of `files` to the shared tag and delete the old ones.
   * @param files the files with a data tag of their own
   * @return 0 or an errno, having logged it
   */
  int MoveOldPages(const std::vector<Store::OldFile> &files);

  /**
   * Wait until the store has room for one conversion batch. Space freed by
   * the batch before may take a moment.
   * @return 0, ENOSPC or EIO
   */
  int WaitConvertRoom();

  /**
   * Test hook: CLIO_TEST_OLD_FORMAT=1 makes this build format and mount like
   * the builds before layout 2 (no layout bump, no core snapshot at mount).
   * @return true if the hook is set
   */
  static bool OldFormatForced();

  /**
   * Test hook: CLIO_TEST_KILL_AT=<point> ends the process at `point`
   * without any cleanup, as a SIGKILL there would. "<point>:<n>" does so
   * the n-th time the point is reached.
   * @param point name of this point
   */
  static void KillPoint(const char *point);

  /** Format an empty filesystem: the root directory and a superblock. */
  int Format();
  /**
   * Hand the frees at or before `s_seq` to the reaper: the write-back that
   * covered them was the last that could hold their items (a later snapshot
   * no longer has them). Caller holds mu_.
   * @param s_seq the last record that write-back covered
   */
  void ReleaseFreesLocked(u64 s_seq);
  /** Log the cache and free-pipeline counters (Options::stats_s). */
  void LogStats();
  std::atomic<u64> reaped_{0};       ///< inodes the reaper deleted
  std::atomic<u64> reap_errors_{0};  ///< data deletions the core refused
  /** The reaper thread: deletes queued frees, outside every lock. */
  void ReapLoop();
  /**
   * Delete freed inodes' data and blobs, then forget them. Many at once: the
   * pages and item slots of the whole batch go in few core tasks.
   * @param batch the frees (data-only jobs delete only the data)
   */
  void ReapBatch(std::vector<PendingFree> *batch);
  /**
   * The data pages a reap job deletes.
   * @param pf the job
   * @param out receives (ino, 0, end); nothing when it holds no data
   */
  void ReapPages(const PendingFree &pf, std::vector<PageRange> *out);
  /**
   * The directory blocks a recovered free left (read from the store).
   * @param ino the inode
   * @param blocks receives its block numbers (none for a file)
   */
  void WalkFreedBlocks(u64 ino, std::vector<u64> *blocks);
  /** Free every orphan (recovery and unmount: no kernel reference left). */
  void FreeOrphans();
  int WaitDurable(u64 seq);
  int Recover();
  /**
   * Decide about a journal with durable records missing before chunk `no`:
   * fail, or, when the filesystem is recorded as written with deferred syncs,
   * go on without the rest, which is moved aside.
   * @param nos every chunk in the journal, ascending
   * @param no the chunk that does not continue it
   * @param expect the first record that is missing
   * @param what what is wrong with the chunk
   * @return 0 to end the replay here, EIO to refuse the mount
   */
  int JournalGap(const std::vector<u64> &nos, u64 no, u64 expect,
                 const std::string &what);
  /**
   * Record in the superblock whether the journal's syncs are deferred from
   * now on. Runs at the end of recovery, so the replay used what was recorded
   * when the chunks were put, not today's setting.
   * @return 0 or an errno
   */
  int RecordSyncMode();
  /**
   * Apply the journal's records after the superblock's written-back point.
   * @param from_chunk the superblock's first chunk
   * @param after_seq the last record the items already hold
   * @return 0, or an errno; EIO when durable records are missing (nothing is
   *         deleted then, and the namespace must not be mounted)
   */
  int ReplayJournal(u64 from_chunk, u64 after_seq);

  Options opt_;
  Store store_;
  NsMutex mu_;  ///< the namespace: maps, records, LRU
  std::unordered_map<u64, std::unique_ptr<InodeEnt>> inodes_;
  std::unordered_map<BlockKey, std::unique_ptr<BlockEnt>, BlockKeyHash> blocks_;
  std::list<LruKey> lru_;  ///< front = most recently used
  std::atomic<size_t> cached_bytes_{0};

  // records
  u64 next_seq_ = 1;
  u64 next_ino_ = 2;
  std::string jbuf_;          ///< records not yet in a chunk
  u64 jbuf_first_ = 0;        ///< seq of jbuf_'s first record (0: empty)
  u64 jbuf_last_ = 0;
  /** jbuf_ holds more than writes that made files longer (JournalLoop). */
  bool jbuf_other_ = false;
  u64 next_chunk_ = 0;
  std::vector<std::pair<u64, u64>> chunks_;  ///< (chunk no, last seq) on core
  u64 written_back_ = 0;      ///< W
  u64 crash_gen_ = 0;         ///< this mount's crash count (InodeRec)
  /** An inode freed by a record: its data and blobs go once that record
   *  is durable (single.md I5). */
  struct PendingFree {
    u64 seq;
    u64 ino;
    std::vector<u64> blocks;  ///< a directory's block numbers
    bool walk = false;  ///< recovered: find the blocks from the store
    /** Its data deletion is queued (it needs only the free record to be
     *  durable: no write-back ever puts a freed file's pages). */
    bool data_queued = false;
    bool data_only = false;  ///< a reaper job for the data alone
    /** Its data: pages [0, pages) of the shared data tag (0 for a
     *  directory or symlink). */
    u64 pages = 0;
    /** The extent is not known (written before a crash, or never
     *  loaded): the data tag scan finds it. */
    bool pages_unknown = false;
  };
  /** Frees whose record write-back has passed (seq <= W): no write-back in
   *  flight can still hold their items, so the reaper deletes them. */
  std::deque<PendingFree> reap_queue_;
  std::condition_variable_any rcv_;  ///< with mu_: the reaper's wakeup
  bool reaping_ = false;             ///< a batch is being deleted (mu_)
  std::condition_variable_any reap_idle_cv_;  ///< with mu_: nothing to reap
  std::mutex room_mu_;               ///< one MakeRoom at a time; before dmu_
  std::atomic<bool> writing_back_{false};  ///< WriteBack runs
  std::atomic<u64> frees_seen_{0};   ///< deletes and shrinks so far
  std::atomic<u64> data_putting_{0};    ///< admitted data not in the core yet
  std::atomic<u64> names_admitted_{0};  ///< admitted for namespace changes
  std::atomic<u64> names_written_{0};   ///< names_admitted_ the core holds
  std::atomic<u64> admitted_written_{0};  ///< Store::Admitted() whose items
                                          ///< the core holds (WriteBack)
  u64 room_frees_ = 0;               ///< frees_seen_ at the last try (room_mu_)
  std::chrono::steady_clock::time_point room_time_;  ///< of the last try
  /** (ino, page) whose first put is in flight with kCtePutNewBlob: no other
   *  put of that page may start until it returns (mu_). */
  std::set<std::pair<u64, u64>> fresh_inflight_;
  /** What this mount put, for the files it created (mu_): ids are never
   *  reused, not even after a crash, so no page of such a file exists
   *  anywhere but where this mount put it (#1550). Kept apart from InodeEnt,
   *  which the cache may evict mid-write. */
  WrittenMap written_;
  clio::cte::core::ReadRuns read_runs_;  ///< by inode
  /**
   * Have the cache below load the next pages of a file that many small reads
   * move through together.
   * @param ino the file
   * @param off offset of the read about to run
   * @param want its bytes
   * @param size the file's size (not 0)
   */
  void ReadAhead(u64 ino, u64 off, size_t want, u64 size);
  /** Nobody else has this filesystem: written_ sees every put. */
  MountLock mount_lock_;
  std::atomic<u64> unwritten_reads_{0};
  std::condition_variable_any fresh_cv_;  ///< with mu_: a first put returned
  std::thread reaper_;
  bool reaper_stop_ = false;
  std::vector<PendingFree> pending_frees_;
  /** Unlinked inodes still referenced (kernel or handle): freed when the
   *  last reference goes, or at the next mount. Written back as a blob. */
  std::set<u64> orphans_;
  /** Inode ids below this are reserved durably (in the superblock); minting
   *  past it first raises it by kIdBlock (single.md I6). */
  u64 ino_ceiling_ = 2;
  static constexpr u64 kIdBlock = 65536;
  /** How long Mount waits for a dying runtime to let go of the name. */
  static constexpr int kMountLockWaitMs = 10000;

  // durability threads. Lock order: dmu_ -> jmu_ -> mu_ -> smu_.
  std::mutex dmu_;  ///< one write-back at a time
  /** The items the last write-back stored but did not flush (dmu_), or null. */
  std::shared_ptr<Round> stored_;
  /** One journal flush at a time, so chunks become durable in order. Not held
   *  while items are stored: an fsync needs only this one. */
  std::mutex jmu_;
  std::mutex stop_mu_;  ///< stop_cv_'s mutex
  std::condition_variable stop_cv_;  ///< end of a period, stop_, sync_asked_
  std::atomic<bool> sync_asked_{false};  ///< wants a write-back now
  /** Records up to here survive the death of every process, */
  std::atomic<u64> durable_seq_{0};
  /** and up to here a power loss too. What an fsync waits for. */
  std::atomic<u64> flushed_seq_{0};
  std::atomic<bool> stop_{false};
  std::thread journal_thread_;
  std::thread writeback_thread_;
  std::atomic<u64> wb_items_{0};  ///< items the last write-back stored
  std::atomic<u64> wb_ms_{0};     ///< how long it took
  bool mounted_ = false;
  /** Items whose memory version is newer than their blob. */
  std::unordered_set<u64> dirty_inodes_;
  std::unordered_set<BlockKey, BlockKeyHash> dirty_blocks_;
  /** Freed inodes whose blobs are not deleted yet (never reload them). */
  std::unordered_set<u64> freeing_;
  /** The last durable superblock (under smu_). */
  std::mutex smu_;
  Super committed_;
  /** This mount followed an unclean stop (stray puts may exist). */
  bool unclean_ = false;
  /** Set while Mount replays the journal: applies probe the store for
   *  items a record creates (live creates mint fresh ids, so never do). */
  bool replaying_ = false;
  /** Under mu_: a record not in memory is reported (kNotCached), not read. */
  bool cached_only_ = false;

  // file data durability (one shared data tag)
  std::atomic<u64> data_written_{0};  ///< bytes of file data written
  /** Data puts/deletes completed (bumped after each returns). */
  std::atomic<u64> data_ops_{0};
  /** data_ops_ when the last successful data sync started. */
  std::atomic<u64> data_synced_{0};
  /** The runtime NoteRuntime last saw (Store::Generation). */
  std::atomic<u64> data_generation_{0};
  std::mutex sync_mu_;  ///< one data sync at a time (group commit)
  /** Per-page cleanup: ino -> one past its highest stored page, scanned
   *  once per mount on first need (px_mu_). */
  std::mutex px_mu_;
  bool px_built_ = false;
  std::unordered_map<u64, u64> px_ends_;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_FS_H_
