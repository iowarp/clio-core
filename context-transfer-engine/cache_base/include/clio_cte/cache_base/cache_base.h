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

#ifndef CLIO_CTE_CACHE_BASE_CACHE_BASE_H_
#define CLIO_CTE_CACHE_BASE_CACHE_BASE_H_

#include <map>
#include <set>
#include <mutex>
#include <string>
#include <unordered_map>
#include <atomic>
#include <deque>
#include <unordered_set>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_cte/core/big_sync.h>
#include <clio_cte/core/blob_batch.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_interposer.h>
#include <clio_cte/cache_base/cache_config.h>

namespace clio::cte::cache_base {

using TagId = clio::cte::core::TagId;
using Context = clio::cte::core::Context;

/**
 * Module verb: drop every cached copy of one tag on THIS container (sent as
 * a broadcast by DelTag). Carries a core::DelTagTask.
 */
GLOBAL_CROSS_CONST clio::run::u32 kDropTagCopies = 100;
/** kDropTagCopies modes, carried in DelTagTask::posix_unlink_. */
GLOBAL_CROSS_CONST clio::run::u32 kCopiesDiscard = 0;    ///< drop, dirty lost (delete)
GLOBAL_CROSS_CONST clio::run::u32 kCopiesFlushDrop = 1;  ///< flush, then drop
GLOBAL_CROSS_CONST clio::run::u32 kCopiesFlush = 2;      ///< flush, keep
/** Highest method id + 1 across the policy cache modules. */
GLOBAL_CROSS_CONST clio::run::u32 kCacheMaxMethodId = 101;

/** FlushDataTask::target_persistence_level_ of a flush this cache starts by
 *  itself (periodic, or enough dirty data): it may leave blobs with holes for
 *  a later one. Any other caller gets every dirty byte flushed. */
GLOBAL_CROSS_CONST int kBackgroundFlush = -1;

/** A byte range [first, second) of a blob. */
using Extent = std::pair<clio::run::u64, clio::run::u64>;

/**
 * Add [begin, end) to a sorted list of disjoint ranges, merging any it
 * overlaps or touches.
 */
inline void AddExtent(std::vector<Extent> &ext, clio::run::u64 begin,
                      clio::run::u64 end) {
  if (begin >= end) return;
  std::vector<Extent> out;
  out.reserve(ext.size() + 1);
  bool placed = false;
  for (const Extent &e : ext) {
    if (e.second < begin) {
      out.push_back(e);
    } else if (end < e.first) {
      if (!placed) out.emplace_back(begin, end);
      placed = true;
      out.push_back(e);
    } else {
      begin = std::min(begin, e.first);
      end = std::max(end, e.second);
    }
  }
  if (!placed) out.emplace_back(begin, end);
  ext.swap(out);
}

/** Return codes the core uses when a tier cannot hold a put (11..13). */
inline bool IsNoSpaceRc(clio::run::u32 rc) { return rc >= 11 && rc <= 13; }

/**
 * Persistent-tier caches (core_persist_write_thru / core_persist_write_back).
 *
 * The volatile core and the persistent chain place a blob on the SAME owner
 * container (same hash), and every blob verb routes to that owner, so each
 * blob has exactly one volatile copy in the cluster, kept by its owner's
 * container. All state here is owner-local and every operation on a blob
 * is serialized by a per-blob lock: no cross-node coherence is needed.
 *
 *  - write-through: a put goes to persistent, then the volatile copy (if
 *    any) is updated; reads try volatile, then persistent (and fill).
 *  - write-back: a put goes to volatile and its range is logged dirty; the
 *    dirty log is flushed to persistent periodically, on SyncTag, before
 *    eviction, and before any verb that must see persistent state.
 */
class CacheBase : public clio::cte::core::DualTargetInterposer {
 public:
  explicit CacheBase(CachePolicy policy) : policy_(policy) {}
  ~CacheBase() override;

  /**
   * Per-task cost estimate for every method a policy cache serves.
   *
   * Core verbs take the core's estimate (CoreInterposer::GetTaskStats). A
   * write-through put writes the persistent chain AND refreshes the volatile
   * copy, so it adds one memory-tier copy of the payload on top; a
   * write-back put writes the volatile copy only (the flusher pays the
   * persistent write later, under FlushData / SyncTag / DropTagCopies).
   * kDropTagCopies flushes a tag's dirty copies (kCopiesFlush*) or just
   * forgets them (kCopiesDiscard); its volume is unknown up front.
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(
      const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    namespace core = clio::cte::core;
    if (task == nullptr) {
      return clio::run::TaskStat();
    }
    clio::run::TaskStat stat = core::CoreInterposer::GetTaskStats(task);
    clio::run::u64 bytes = 0;
    switch (task->method_) {
      case kDropTagCopies: {
        const auto *t = static_cast<const core::DelTagTask *>(task);
        return t->posix_unlink_ == kCopiesDiscard ? cost::Fixed(20, 50.0f)
                                                  : cost::Fixed(50, 500.0f);
      }
      case core::Method::kPutBlob:
        bytes = core::CoreBlobBytes(static_cast<const core::PutBlobTask *>(task));
        break;
      case core::Method::kMultiPutBlob:
        bytes = static_cast<const core::MultiPutBlobTask *>(task)->data_len_;
        break;
      default:
        return stat;
    }
    if (!IsWriteBack()) {
      const clio::run::TaskStat copy =
          cost::Data(bytes, cost::kCopyBytesPerCpuUs,
                     cost::kMemoryBytesPerWallUs, 0);
      stat.compute_ += copy.compute_;
      stat.wall_time_ += copy.wall_time_;
    }
    return stat;
  }

  /** Owner routing for blob verbs; FlushData and DropTagCopies stay put. */
  clio::run::PoolQuery ScheduleTask(
      const clio::run::shared_ptr<clio::run::Task> &task) override;

  /**
   * Module Destroy (kDestroy), honoring the admin destroy flags:
   * write-back: stop buffering (draining_), wait for buffered puts, flush
   * every dirty copy to persistent (unless NoFlush, which discards them),
   * then on a final destroy drop the stop hook and, with DeleteData, every
   * volatile copy. QuiesceOnly keeps the pool and its hook. Idempotent: a
   * second call finds nothing dirty. A nonzero return keeps the pool running.
   * @param task the destroy task (flags in, flush counts and error out)
   * @return the coroutine resume handle
   */
  clio::run::TaskResume Destroy(
      clio::run::shared_ptr<clio::run::admin::DestroyTask> &task);
  /**
   * Where tasks addressed to this pool go once it is removed: the persistent
   * chain (the write-back or write-through cache's data lives there).
   * @return the persistent chain's pool, or a null id without one
   */
  clio::run::PoolId GetUnplugSuccessor() const override {
    return HasPersistent() ? CorePoolId() : clio::run::PoolId::GetNull();
  }
  /**
   * Monitor queries: "stats" answers a msgpack map of the policy, draining
   * state, dirty and cached totals and every counter (see PackStats);
   * "dirty_count" answers the number of dirty blobs as msgpack.
   */
  clio::run::TaskResume Monitor(
      clio::run::shared_ptr<clio::run::admin::MonitorTask> &task);
  clio::run::TaskResume PutBlob(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task);
  clio::run::TaskResume GetBlob(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task);
  clio::run::TaskResume GetBlobSize(
      clio::run::shared_ptr<clio::cte::core::GetBlobSizeTask> &task);
  clio::run::TaskResume DelBlob(
      clio::run::shared_ptr<clio::cte::core::DelBlobTask> &task);
  clio::run::TaskResume DelTag(
      clio::run::shared_ptr<clio::cte::core::DelTagTask> &task);
  /**
   * MultiDelTag (a filesystem's purge of deleted files, sent to each
   * container): this container's copies of every listed tag are discarded
   * first (dirty bytes die with the file, no later flush lands them), then
   * the tags' shares are deleted on the persistent chain.
   * @param task the task; tags_ lists the tags
   * @return the coroutine resume handle
   */
  clio::run::TaskResume MultiDelTag(
      clio::run::shared_ptr<clio::cte::core::MultiDelTagTask> &task);
  clio::run::TaskResume TruncateBlob(
      clio::run::shared_ptr<clio::cte::core::TruncateBlobTask> &task);
  clio::run::TaskResume MultiPutBlob(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task);
  clio::run::TaskResume SyncTag(
      clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task);
  clio::run::TaskResume FlushData(
      clio::run::shared_ptr<clio::cte::core::FlushDataTask> &task);
  /** kDropTagCopies: flush and/or drop this container's copies of a tag
   *  (null tag: every copy), per the mode in posix_unlink_. */
  clio::run::TaskResume DropTagCopies(
      clio::run::shared_ptr<clio::cte::core::DelTagTask> &task);
  /**
   * Flush and/or drop this container's copies of one tag (null tag: every
   * copy).
   * @param tag the tag
   * @param flush true: flush dirty copies before dropping them; false:
   *        discard them
   * @param first set to the first nonzero drop result (left 0 otherwise)
   * @return the coroutine resume handle
   */
  clio::run::TaskResume DropCopiesOf(TagId tag, bool flush,
                                     clio::run::u32 *first);
  /**
   * Every other core verb: flush the dirty data it must observe (the blob,
   * or the tag), drop copies a device-side write would make stale, then
   * forward to the persistent chain.
   */
  clio::run::TaskResume ForwardCoherent(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> task);

 protected:
  /** Bind both targets, start the periodic flusher (write-back). */
  void InitCache(const PolicyCacheParams &params,
                 const clio::run::PoolId &self_pool);
  bool IsWriteBack() const { return policy_ == CachePolicy::kWriteBack; }

 private:
  /** The outputs of a SyncTag, as the sharers of its round receive them. */
  struct SyncOut {
    clio::run::u32 deferred_ = 0;
    clio::run::u64 blobs_moved_ = 0;
    clio::run::u64 bdevs_synced_ = 0;
    clio::run::u32 containers_ = 0;
    clio::run::u64 liveness_change_ns_ = 0;
    clio::run::u64 liveness_age_ns_ = ~0ull;
    clio::run::u32 verdict_open_ = 0;
    std::vector<clio::run::u64> dropped_ids_;
    clio::run::u32 data_rc_ = 0;
    std::vector<clio::run::u64> failures_;
  };
  /** One volatile copy this owner keeps (always the whole blob). */
  struct Entry {
    TagId tag_;
    std::string name_;
    clio::run::u64 size_ = 0;      ///< logical size of the copy
    std::vector<Extent> dirty_;    ///< ranges newer than persistent
    clio::run::u64 last_ns_ = 0;   ///< LRU
    clio::run::u64 written_ns_ = 0;  ///< last write to dirty_ (steady clock)
    clio::run::u64 stored_end_ = 0;  ///< end of what this copy flushed so far
    /**
     * @return whether flushing dirty_ leaves a gap nobody wrote yet, as far
     *         as this copy knows. The persistent core fills such a gap with
     *         zeros, and the bytes that belong there are written over them.
     */
    bool HasHole() const {
      clio::run::u64 end = stored_end_;
      for (const Extent &x : dirty_) {
        if (x.first > end) return true;
        end = std::max(end, x.second);
      }
      return false;
    }
    /** @return how many bytes dirty_ covers */
    clio::run::u64 DirtyBytes() const {
      clio::run::u64 sum = 0;
      for (const Extent &x : dirty_) sum += x.second - x.first;
      return sum;
    }
    /** @return the context to write dirty_ to persistent with */
    core::Context FlushCtx() const {
      core::Context ctx;
      ctx.written_at_ns_ = written_ns_;
      return ctx;
    }
  };

  /**
   * One write-back put's claim on buffering (buffering_), taken before the
   * put decides where its bytes go. Constructing it counts the put as
   * buffering and then reads draining_ (both seq_cst, a Dekker pair with
   * BeginDrain). A put that finds the cache draining gives its count back
   * at once and takes the ordered path; a put that keeps the claim releases
   * it when it is destroyed, so every CLIO_CO_RETURN gives it back.
   */
  class BufferSlot {
   public:
    /**
     * @param buffering the cache's count of buffering puts
     * @param draining the cache's draining flag
     * @param write_back false for write-through: never admitted
     */
    BufferSlot(std::atomic<clio::run::u64> *buffering,
               const std::atomic<bool> *draining, bool write_back)
        : buffering_(buffering) {
      if (!write_back) return;
      buffering_->fetch_add(1, std::memory_order_seq_cst);
      if (draining->load(std::memory_order_seq_cst)) {
        buffering_->fetch_sub(1, std::memory_order_seq_cst);
        return;
      }
      held_ = true;
    }
    ~BufferSlot() {
      if (held_) buffering_->fetch_sub(1, std::memory_order_seq_cst);
    }
    BufferSlot(const BufferSlot &) = delete;
    BufferSlot &operator=(const BufferSlot &) = delete;
    /** @return true when the put may buffer its bytes in volatile */
    bool Admitted() const { return held_; }

   private:
    std::atomic<clio::run::u64> *buffering_;
    bool held_ = false;
  };

  /** Totals of one flush: the blobs and bytes it made durable. */
  struct FlushStats {
    clio::run::u64 blobs_ = 0;
    clio::run::u64 bytes_ = 0;
  };

  static std::string Key(const TagId &tag, const std::string &name);
  /** Serialize operations on one blob (yields while another holds it, or
   *  while readers hold it shared). A waiting writer keeps new readers out. */
  clio::run::TaskResume Lock(std::string key);
  void Unlock(const std::string &key);
  /**
   * Take a blob for reading: any number of readers hold it together, never
   * with a writer (Lock). Yields while a writer holds or waits for it.
   * @param key the blob's key
   */
  clio::run::TaskResume LockShared(std::string key);
  /** Release a LockShared. @param key the blob's key */
  void UnlockShared(const std::string &key);
  /**
   * Claim the fill of a blob, so concurrent readers do not fill it twice.
   * @param key the blob's key
   * @return true when this caller is the one to fill it
   */
  bool ClaimFill(const std::string &key);
  /** Release a ClaimFill. @param key the blob's key */
  void ReleaseFill(const std::string &key);
  /**
   * @param key the blob's key
   * @return true when the blob has a volatile copy readers may use (not one
   *         a fill is still installing)
   */
  bool CachedForRead(const std::string &key);
  /**
   * Read a GetBlob's regions from the volatile copy.
   * @param task the GetBlob
   * @param name the blob's name
   * @param rc out: the first failing return code, or 0
   */
  clio::run::TaskResume ReadVolatile(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task, std::string name,
      clio::run::u32 *rc);
  /**
   * After a read through to persistent, copy the whole blob into volatile
   * when the fill mode admits it (and volatile is not full of dirty copies).
   * @param task the GetBlob that missed
   * @param name the blob's name
   * @param key the blob's key
   */
  clio::run::TaskResume FillAfterMiss(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task, std::string name,
      std::string key);
  /**
   * Answer a filesystem's read-ahead hint (a GetBlob of one byte flagged
   * kCtePrefetchHint): copy the whole blob into volatile now, whatever its
   * size and however often it was missed. Many small reads of it are about to
   * come; one read of storage then serves them all. Does nothing for a cached
   * blob, with `fill: none`, or while volatile is full of dirty copies.
   * @param tag the blob's tag
   * @param name the blob's name
   * @param key the blob's key
   */
  clio::run::TaskResume LoadAhead(clio::cte::core::TagId tag, std::string name,
                                  std::string key);
  /**
   * Serve a GetBlob holding the blob shared: from its copy, or through to
   * persistent (one reader then fills). Readers of one blob run together.
   * @param task the GetBlob
   * @param name the blob's name
   * @param key the blob's key
   * @param served out: false when the copy failed to serve, so the caller
   *        retries under GetBlobLocked (which drops it)
   */
  clio::run::TaskResume GetBlobShared(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task, std::string name,
      std::string key, bool *served);
  /**
   * Serve a GetBlob holding the blob exclusively (the path before shared
   * reads; still taken when a copy fails to serve).
   * @param task the GetBlob
   * @param name the blob's name
   * @param key the blob's key
   */
  clio::run::TaskResume GetBlobLocked(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task, std::string name,
      std::string key);
  bool Cached(const std::string &key, clio::run::u64 *size = nullptr);
  void Touch(const std::string &key);
  bool ShouldFill(const std::string &key);
  /**
   * Mark a blob larger than fill_max_size: ShouldFill says no to it until
   * the miss counts are reset (they are bounded at kMaxMissCounts).
   * @param key the blob's key
   */
  void NoteTooBigToFill(const std::string &key);
  /**
   * Make room for a write by dropping clean copies only: with write-around
   * on, a put that still finds no room is written through itself rather
   * than flushing other blobs' dirty bytes inline (a full cache would
   * otherwise pay a synchronous flush per put).
   */
  bool EvictCleanOnly() const {
    return IsWriteBack() && params_.fallback_to_persistent_;
  }

  /** Write the blob's dirty ranges to persistent (lock held). */
  clio::run::TaskResume Flush(std::string key, clio::run::u32 *rc);
  /** Flush (unless discarding) and drop the volatile copy (lock held). */
  clio::run::TaskResume Drop(std::string key, bool flush, clio::run::u32 *rc);
  /** Delete a blob from volatile whether or not it is recorded here. */
  clio::run::TaskResume DropVolatile(TagId tag, std::string name);
  /**
   * After a rejoin notice (a peer held this node dead) or a hand-back, drop
   * the volatile copies kept here: while this node was cut off, failover
   * routed writes for the blobs it owns to a stand-in, so its own copies may
   * be older than the stored blob. They refill from persistent on use. Copies
   * with unflushed writes are flushed first. Returns once everything that was
   * here at the last notice is gone, whoever drops it, so a caller reads
   * nothing from before the notice. A copy that cannot be flushed holds the
   * only bytes: it stays, and is tried again a second later (#1804).
   */
  clio::run::TaskResume DropCleanIfHeldDead();
  /** One pass of it. all: every copy, else those a pass could not flush. */
  clio::run::TaskResume DropOutdated(bool all);
  /** @return the keys DropOutdated has to look at */
  std::vector<std::string> OutdatedKeys(bool all);
  /** @return whether copies that could not be flushed are to be tried again */
  bool DropRetryDue() const;
  /**
   * Drop the clean copies this container keeps of blobs it no longer owns
   * (#1435): a failover stand-in's copies once the owner is back. Dirty
   * ones flush to the owner first (the flush round) and go on a later
   * pass. Left in place, a later outage of the same owner would serve
   * these old copies again. Called from the periodic flush.
   */
  clio::run::TaskResume DropOrphans();
  /**
   * Flush and drop least-recently-used unlocked copies.
   * @param keep key never dropped (the blob being written)
   * @param n copies to drop at most
   * @param clean_only drop only copies with no dirty range
   * @param done set to the number of copies dropped
   * @param need_bytes when not 0: stop once the dropped copies held this
   *        many bytes (at least one copy is dropped)
   */
  clio::run::TaskResume Evict(std::string keep, clio::run::u32 n,
                              bool clean_only, clio::run::u32 *done,
                              clio::run::u64 need_bytes = 0);
  /**
   * Rebuild the eviction list: the least-recently-used unlocked copies
   * (clean ones only when clean_only), at most kVictimQueue of them, so
   * that most evictions take a victim without scanning every copy.
   */
  void RefillVictims(const std::string &keep, bool clean_only);
  /**
   * Take and lock the next copy of the eviction list that can still be
   * dropped.
   * @param key set to its key (its lock is held on return)
   * @param size set to the bytes it holds
   * @return false when the list is empty
   */
  bool TakeVictim(const std::string &keep, bool clean_only, std::string *key,
                  clio::run::u64 *size);
  /** Record that volatile refused a put of `size` bytes for lack of room. */
  void NoteNoSpace(clio::run::u64 size);
  /** Record that a volatile copy was dropped (its space is free again). */
  void NoteSpaceFreed() { full_size_.store(0, std::memory_order_relaxed); }
  /** Record that a copy became clean (a clean-only eviction can take it). */
  void NoteClean() { no_clean_.store(false, std::memory_order_relaxed); }
  /**
   * True while volatile is known to refuse a put of `size` bytes. The
   * knowledge expires (kFullProbeNs), after which one put probes again.
   */
  bool KnownFull(clio::run::u64 size);
  /**
   * Before absorbing a write-back put to a blob with no volatile copy:
   * when volatile is known full, make room by dropping clean copies, or
   * report that the put should go straight to persistent because every
   * copy is dirty (no failed volatile put, no eviction scan).
   * @param key the blob's key (lock held)
   * @param size bytes the put writes
   * @param bypass set true when the put should skip volatile
   */
  clio::run::TaskResume MakeRoom(std::string key, clio::run::u64 size,
                                 bool *bypass);
  /**
   * Test hook: once a peer has held this node dead, hold a fill for
   * CLIO_TEST_CACHE_FILL_DELAY_MS (unset: no delay) between its read from
   * persistent and its insert, so a hand-back can land in between (#1564).
   * @param tag blob's tag
   * @param name blob name
   */
  clio::run::TaskResume TestDelayFill(TagId tag, std::string name);
  /** Copy the whole persistent blob into volatile (lock held). */
  clio::run::TaskResume FillFromPersistent(TagId tag, std::string name,
                                           clio::run::u64 size,
                                           clio::run::u32 *rc);
  /** Put a task's regions into volatile, evicting once on no-space. */
  clio::run::TaskResume PutVolatile(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task,
      clio::run::u32 *rc);
  /** Put one record (batch) into volatile, evicting once on no-space. */
  clio::run::TaskResume PutVolatileRaw(TagId tag, std::string name,
                                       clio::run::u64 off, clio::run::u64 size,
                                       const char *src, clio::run::u32 *rc);
  /**
   * Write-back absorb of one write to (tag, name) covering [off, end):
   * fills a partial write to a persistent-only blob first, then `put`
   * writes the volatile copy; falls back to persistent when volatile is
   * full (lock held).
   */
  clio::run::TaskResume PrepareAbsorb(TagId tag, std::string name,
                                      clio::run::u64 off, clio::run::u64 end,
                                      clio::run::u32 *rc);
  void NoteWrite(const std::string &key, const TagId &tag,
                 const std::string &name, clio::run::u64 off,
                 clio::run::u64 end, bool dirty);
  /** Keys of this container's copies (of one tag, or all). */
  std::vector<std::string> KeysOf(const TagId *tag);
  /**
   * Continuous flush trigger (flush_dirty_mb): once that much new dirty
   * data arrived since the last triggered flush started, start another.
   * Fill-level flush trigger (flush_fill_pct): when there is unflushed
   * data and the volatile core is at least that full, start one flush of
   * every dirty copy on this container. Called after writes; it asks the
   * volatile core for its fill level at most once per kFillCheckNs.
   */
  clio::run::TaskResume CheckFill();
  /** Keys and dirty byte counts of this container's dirty copies (of one
   *  tag, or all), sorted by key. */
  std::vector<std::pair<std::string, clio::run::u64>> DirtyKeysOf(
      const TagId *tag);
  /**
   * The blobs a background flush leaves for a later one: those with a hole
   * (Entry::HasHole) and a recent write, the last written first.
   * @param max_bytes dirty bytes they may hold together (0: leave none)
   * @return their keys
   */
  std::set<std::string> BlobsToLeave(clio::run::u64 max_bytes);
  /** One dirty range of a flush in flight (FlushAll). */
  struct FlushOp {
    size_t key_ = 0;  ///< index into the flush's FlushKey list
    TagId tag_;
    std::string name_;
    Extent ext_;
    core::Context ctx_;  ///< when it was written (Entry::FlushCtx)
    ctp::ipc::FullPtr<char> buf_;
    clio::run::u32 owner_ = 0;  ///< the blob's owner (where it lands)
    clio::run::Future<core::GetBlobTask> get_;
    clio::run::Future<core::PutBlobTask> put_;            ///< owned here
    clio::run::Future<core::MultiPutBlobTask> land_;      ///< owned elsewhere
  };
  /** A blob of a flush in flight: its lock is held until left_ reaches 0. */
  struct FlushKey {
    std::string key_;
    size_t left_ = 0;         ///< its ranges not yet landed
    clio::run::u32 rc_ = 0;   ///< first failure among its ranges
    bool foreign_ = false;    ///< another node owns it: drop once landed
    clio::run::u32 owner_ = 0;  ///< its owner
    clio::run::u64 bytes_ = 0;  ///< bytes of the dirty ranges it queued
    bool flushed_ = false;      ///< every range landed: the blob is durable
    bool locked_ = false;       ///< its lock was taken when it was added
  };
  /** One range on its way out of volatile into a LandBatch's buffer. */
  struct LandGet {
    size_t key_ = 0;           ///< the FlushKey it belongs to
    core::MultiPutDesc desc_;  ///< its record in the batch
    clio::run::Future<core::GetBlobTask> get_;
  };
  /** Ranges of several blobs landing together on one owner (FlushAway). */
  struct LandBatch {
    ctp::ipc::FullPtr<char> buf_;              ///< the ranges' bytes
    clio::run::u64 cap_ = 0;                   ///< buf_'s size
    clio::run::u64 used_ = 0;                  ///< bytes placed in buf_
    std::vector<core::MultiPutDesc> descs_;    ///< one per range
    std::vector<size_t> keys_;                 ///< FlushKeys it carries
    std::vector<LandGet> gets_;                ///< still being read
    clio::run::Future<core::MultiPutBlobTask> fut_;
  };
  /**
   * Flush blobs other containers own: their ranges land on each owner in
   * batches of up to kLandBatchBytes (see FlushAll).
   * @param keys the blobs, in key order; their rc_ receive the results
   */
  clio::run::TaskResume FlushAway(std::vector<FlushKey> *keys);
  /**
   * Send a batch of ranges to their owner, which writes them through.
   * @param b the batch (its buffer and descriptors filled)
   * @param owner the owner
   */
  void LandSend(LandBatch *b, clio::run::u32 owner);
  /**
   * Wait for the reads that fill a batch, then send it. A range that could
   * not be read fails its blob and is left out. A batch left with no range
   * is accounted here and not sent.
   * @param keys the flush's blobs
   * @param b the batch
   * @param owner the owner
   * @param sent true when it is in flight: its fut_ must be awaited
   */
  clio::run::TaskResume LandFillAndSend(std::vector<FlushKey> *keys,
                                        LandBatch *b, clio::run::u32 owner,
                                        bool *sent);
  /**
   * A batch landed (or failed): free its buffer and account it to each of
   * its blobs (FlushRangeDone).
   * @param keys the flush's blobs
   * @param b the batch
   * @param rc its result
   */
  void LandBatchDone(std::vector<FlushKey> *keys, LandBatch *b,
                     clio::run::u32 rc);
  /**
   * Write-back batch put, common case: lock every record's blob, ask for
   * all sizes at once, put every record into volatile at once, and log
   * them dirty. Anything else (a special put, a full volatile tier, a
   * partial write that needs persistent's other bytes, a failed put)
   * leaves *done false and the caller takes the per-record path.
   * @param task the batch
   * @param done set true when the whole batch was absorbed here
   */
  /** Count batch puts awaited past a failure (issue #1462). */
  void NoteAbandonedPuts(size_t n);
  clio::run::TaskResume AbsorbBatchFast(
      clio::run::shared_ptr<core::MultiPutBlobTask> task, bool *done);
  /**
   * Lock a dirty blob of a flush (unless FlushKey::locked_) and queue its
   * dirty ranges. A blob with
   * nothing dirty by then is unlocked again at once.
   * @param keys the flush's blobs
   * @param i the blob to open
   * @param queued receives its ranges
   */
  clio::run::TaskResume FlushOpenKey(std::vector<FlushKey> *keys, size_t i,
                                     std::deque<FlushOp> *queued);
  /**
   * Account one landed (or failed) range of a flush. When it was the blob's
   * last, a blob whose ranges all landed is marked clean, and its lock is
   * released either way (a failed blob stays dirty for the next flush).
   * @param keys the flush's blobs
   * @param i the range's blob
   * @param rc the range's result
   */
  void FlushRangeDone(std::vector<FlushKey> *keys, size_t i, clio::run::u32 rc);
  /**
   * Flush every dirty copy of a tag (or all) on this container through a
   * window of ranges in flight: as one range lands the next starts, so
   * the persistent tier always has up to kFlushInflightOps writes.
   * @param tag the tag (ignored with all_tags)
   * @param all_tags flush every tag
   * @param rc set to the first failure, else 0
   * @param stats when not null: the blobs and bytes this call made durable
   *        (added to, not reset)
   * @param may_leave dirty bytes of blobs with holes it may leave for a later
   *        flush (BlobsToLeave); 0: everything is flushed
   * @param left when not null: set when it left any
   */
  clio::run::TaskResume FlushAll(TagId tag, bool all_tags, clio::run::u32 *rc,
                                 FlushStats *stats = nullptr,
                                 clio::run::u64 may_leave = 0,
                                 bool *left = nullptr);
  /**
   * Add the blobs of a flush that landed (FlushKey::flushed_) to the stats
   * and to the cache's counters.
   * @param keys the flush's blobs
   * @param stats the flush's totals, or null
   */
  void TallyFlush(const std::vector<FlushKey> &keys, FlushStats *stats);
  /**
   * CLIO_CACHE_FLUSH_TRACE: log what one flush of everything moved and how
   * long it took.
   * @param away its blobs other containers own
   * @param here its blobs owned here
   * @param start_ns when it began (NowNs)
   */
  void TraceRound(const std::vector<FlushKey> &away,
                  const std::vector<FlushKey> &here, clio::run::u64 start_ns);
  /**
   * Join the shared round that flushes every dirty copy of this container:
   * fill-level flushes, stop flushes and Destroy share it. The flushes this
   * cache starts by itself (kBackgroundFlush) share another one, which may
   * leave blobs with holes for later (BlobsToLeave).
   * @param rc set to the round's result
   * @param stats set to the round's flushed blobs and bytes
   * @param background join the round that may leave blobs
   */
  clio::run::TaskResume FlushEverythingShared(clio::run::u32 *rc,
                                              FlushStats *stats,
                                              bool background = false);
  /**
   * Flush everything dirty here until nothing is left, bounded in rounds, for
   * a write-back Destroy (BeginDrain must have run). With no_flush only the
   * dirty copies are counted as discarded.
   * @param no_flush skip the flush and discard the dirty copies
   * @param rc set to the failure (kSyncIoRc when dirty data remains), else 0
   * @param stats the blobs and bytes this destroy made durable (added to)
   * @param error set to a description when the flush failed
   */
  clio::run::TaskResume UnplugFlush(bool no_flush, clio::run::u32 *rc,
                                    FlushStats *stats, std::string *error);
  /**
   * Stop buffering new write-back puts and wait until none is in flight: the
   * first step of a write-back Destroy (draining_ and buffering_, seq_cst).
   */
  clio::run::TaskResume BeginDrain();
  /**
   * Drop every volatile copy this container holds (kDestroyPoolDeleteData),
   * each under its blob's lock, then clear the bookkeeping.
   */
  clio::run::TaskResume DropEveryCopy();
  /** Remove this cache's stop hook (the pool is going away). */
  void RemoveStopFlush();
  /**
   * Sum the dirty copies held here.
   * @param blobs set to the number of copies with dirty ranges
   * @param bytes set to the dirty bytes they hold
   */
  void DirtyTotals(clio::run::u64 *blobs, clio::run::u64 *bytes);
  /**
   * Sum the dirty bytes held here, reading only the dirty index (not every
   * copy), so it is cheap while little is dirty.
   * @return the dirty bytes of every copy with dirty ranges
   */
  clio::run::u64 DirtyBytes();
  /**
   * @return the "stats" Monitor answer: a msgpack map of the policy, the
   *         draining state, dirty and cached totals and every counter
   */
  std::string PackStats();
  /**
   * Test hook: while the file CLIO_TEST_CACHE_SIZE_FAIL_FILE names exists,
   * one question for a persistent blob's size fails; the file is removed.
   * @param rc the real return code
   * @return rc, or kGetBlobIoErrorRc for the one that fails
   */
  static clio::run::u32 TestSizeRc(clio::run::u32 rc);
  /**
   * Test hook: while the file CLIO_TEST_CACHE_FLUSH_FAIL_FILE names exists,
   * no dirty range reaches persistent and every flush of one fails.
   * @return true if flushes are to fail now
   */
  static bool TestFailFlush();
  /** Test hook: wait while the file CLIO_TEST_HOLD_FLUSH_FILE names exists,
   *  so a flush comes later than changes made elsewhere. */
  clio::run::TaskResume TestHoldFlush();
  /** The ranges a FlushWindow has on their way. */
  struct FlushPipe {
    std::vector<FlushKey> *keys_ = nullptr;  ///< the blobs being flushed
    std::deque<FlushOp> queued_;   ///< ranges of locked blobs, not started
    std::deque<FlushOp> getting_;  ///< being read out of volatile
    std::deque<FlushOp> putting_;  ///< being written to persistent
    size_t next_key_ = 0;          ///< the next blob to lock
    clio::run::u64 held_ = 0;      ///< I/O buffer bytes in flight
    clio::run::u64 join_until_ns_ = 0;  ///< newly written blobs join until then
    clio::run::u64 joined_ns_ = 0;      ///< when FlushJoinNew last looked
    /** Time spent filling (locks), waiting for reads and for writes. */
    clio::run::u64 fill_ns_ = 0, read_ns_ = 0, write_ns_ = 0;
  };
  /**
   * Whether a flush may start another write. The limit is shared by every
   * flush of this container: when many files are synced at once, one limit
   * each queued thousands of writes on the drive and halved its speed.
   * @param p the flush
   * @return true if the shared limit has room, or \a p has nothing in flight
   */
  bool FlushHasRoom(const FlushPipe &p) const;
  /** Start reads out of volatile until the window is full. */
  clio::run::TaskResume FlushFill(FlushPipe *p);
  /** Send the ranges read out of volatile on to persistent; waits for the
   *  oldest read only. */
  clio::run::TaskResume FlushForward(FlushPipe *p);
  /**
   * Account every write that has landed and free its place in the window.
   * @param p the window
   * @param wait whether to wait for the oldest write
   */
  clio::run::TaskResume FlushRetire(FlushPipe *p, bool wait);
  /** One range landed or failed (rc): free its buffer, account it to its
   *  blob (FlushRangeDone). */
  void FlushDropOp(FlushPipe *p, FlushOp *op, clio::run::u32 rc);
  /**
   * Flush blobs through a window of ranges in flight (see FlushAll). Blobs
   * another container owns (FlushKey::foreign_) land on their owner; the
   * others are written to persistent here.
   * @param keys the blobs, in key order; their rc_ receive the results
   * @param join_new also flush blobs written meanwhile, for up to kFlushJoinNs
   *        (they are added to keys), so that the drive does not run dry
   *        between two flushes
   */
  clio::run::TaskResume FlushWindow(std::vector<FlushKey> *keys,
                                    bool join_new = false);
  /**
   * Add blobs that became dirty since a flush started to it, as many as its
   * window has room for. Only blobs at home here whose lock is free are taken,
   * locked: the flush holds other locks out of key order by then, and must
   * not wait for one. Ones written just now are left: more may follow.
   * @param p the window; every blob it started with was opened
   */
  void FlushJoinNew(FlushPipe *p);
  /**
   * @param key a cached blob
   * @return the container that owns it (this one when it is not cached)
   */
  clio::run::u32 KeyOwner(const std::string &key);
  /**
   * Flush this container's dirty copies of one tag; concurrent callers
   * share one flush (see JoinRound).
   */
  clio::run::TaskResume FlushTagShared(TagId tag, clio::run::u32 *rc);
  /**
   * A big file's sync has written its data: before it commits, wait for the
   * other big ones that are still writing (core::BigSyncs::ShouldWait).
   * @param limit_ns how long at most (core::SyncWaitLimitNs)
   */
  clio::run::TaskResume AwaitBigSyncs(clio::run::u64 limit_ns);
  /**
   * Join the shared work named `id`: at most one round of it runs at a
   * time, and every caller that arrives while a round runs shares the NEXT
   * round (which starts after the caller arrived, so it covers everything
   * the caller needs covered).
   * @param id name of the work (e.g. sync of one tag)
   * @param leader set true when the caller must do the work and then call
   *        LeaveRound; false when a round that covers it has completed
   * @param rc when not leader: the result of the round that covered it
   * @param out when not leader and not null: that round's SyncTag outputs
   * @param flushed when not leader and not null: that round's flush totals
   */
  clio::run::TaskResume JoinRound(std::string id, bool *leader,
                                  clio::run::u32 *rc, SyncOut *out = nullptr,
                                  FlushStats *flushed = nullptr);
  /** End the round the caller led, publishing its result (and, for a sync,
   *  its SyncTag outputs; for a flush, its totals) to the sharers. */
  void LeaveRound(const std::string &id, clio::run::u32 rc,
                  const SyncOut *out = nullptr,
                  const FlushStats *flushed = nullptr);
  void RegisterStopFlush(const clio::run::PoolId &self_pool);

  /**
   * Whether this node must refuse a request for a blob it owns, because it
   * can't reach most of the other nodes.
   * @param sent the request was sent to it as the owner: by another node, or
   *        by a program here through the owner's address
   */
  bool RefusesAsOwner(bool sent);
  core::MinorityFlag cut_off_;  ///< RefusesAsOwner's
  /**
   * The container that applies this cache's policy to a blob: its owner
   * (BlobHash, with the core's failover). Tasks reach this pool on other
   * containers too -- an interposer above forwards to its LOCAL container
   * -- and are sent on to the owner, which holds the blob's only copy.
   */
  clio::run::u32 OwnerOf(const TagId &tag, const std::string &name);
  /**
   * Whether this container has a blob only while its owner is down. Writes
   * to it are never buffered here: buffered, they would land on the owner
   * after its return as if made then, over what it took in since (#1592).
   * Written through, they are handed back as changes of their own time.
   * @param tag the blob's tag
   * @param name the blob's name
   */
  bool StandsIn(const TagId &tag, const std::string &name);
  /**
   * Write a put through: into persistent here when this container owns the
   * blob, else to its owner.
   * @param task the put
   * @param owner the blob's owner
   */
  clio::run::TaskResume PutThrough(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task,
      clio::run::u32 owner);
  /**
   * A put that persistent takes first, with the blob's lock held: a special
   * put (persistent decides) or, on write-back, a put that may not buffer
   * (draining). The buffered copy is flushed and dropped first so an older
   * dirty range cannot overwrite these bytes later; a write-through put
   * then refreshes the volatile copy.
   * @param task the put
   * @param key its blob's key
   * @param special true for a special put (persistent decides)
   * @param off first byte the put writes
   * @param end one past the last byte the put writes
   */
  clio::run::TaskResume PutPersistentFirst(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task,
      std::string key, bool special, clio::run::u64 off, clio::run::u64 end);
  /**
   * Write-back absorb of a put this container owns or may buffer, with the
   * blob's lock held: makes the copy whole, puts the range into volatile and
   * logs it dirty, or writes the put through when volatile cannot hold it.
   * @param task the put (its return code set)
   * @param key its blob's key
   * @param owner the blob's owner
   * @param off first byte the put writes
   * @param end one past the last byte the put writes
   */
  clio::run::TaskResume AbsorbLocked(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task,
      std::string key, clio::run::u32 owner, clio::run::u64 off,
      clio::run::u64 end);
  /**
   * A batch whose records are not all owned here: each record is sent to its
   * owner at once (fan-out), and the batch's counts are set.
   * @param task the batch
   * @param batch its attached view
   */
  clio::run::TaskResume MultiPutFanOut(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> task,
      clio::cte::core::MultiPutBatchView &batch);
  /**
   * Write-back absorb of a batch's records one by one (the path after
   * AbsorbBatchFast declined): each blob is locked, made whole, put into
   * volatile and logged dirty, or written through when volatile cannot hold
   * it. Sets the batch's num_ok_ and first_rc_.
   * @param task the batch
   * @param batch its attached view
   */
  clio::run::TaskResume MultiPutAbsorbRecords(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> task,
      clio::cte::core::MultiPutBatchView &batch);
  /**
   * Whether a write skips the write-back cache (write_around_kb).
   * @param key the blob's cache key
   * @param owner the blob's owner container
   * @param size bytes written
   * @return true when this node owns the blob, has no copy of it, and the
   *         write is large enough
   */
  bool WritesAround(const std::string &key, clio::run::u32 owner,
                    clio::run::u64 size);
  /**
   * Whether a whole batch skips the write-back cache.
   * @param task the batch
   * @param batch its attached view
   * @return true when WritesAround holds for every record, and persistent
   *         treats none of them specially
   */
  bool BatchWritesAround(const clio::cte::core::MultiPutBlobTask &task,
                         clio::cte::core::MultiPutBatchView &batch);
  /**
   * A batch the cache does not absorb (write-through, draining, or a range
   * another node flushed here): every record's lock is held across the
   * forward and the drop of its copies (see MultiPutBlob), and persistent
   * takes the batch.
   * @param task the batch
   * @param batch its attached view (when attached)
   * @param attached false when the batch could not be attached
   */
  clio::run::TaskResume MultiPutThrough(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> task,
      clio::cte::core::MultiPutBatchView &batch, bool attached);
  /**
   * Write-back: land this container's buffered copy of a blob another
   * container owns (flush it to the owner) and drop it, so the owner serves
   * what this node wrote. Takes the blob's lock.
   * @param key the blob
   * @param rc set to the flush's failure, else 0
   */
  clio::run::TaskResume PublishBuffered(std::string key, clio::run::u32 *rc);
  /**
   * Send one dirty range of a blob another container owns to that owner,
   * which writes it through (see MultiPutBlob's land path).
   * @param tag the blob's tag
   * @param name the blob's name
   * @param x the range
   * @param buf the range's bytes
   * @param owner the blob's owner
   * @return the landing's future
   */
  clio::run::Future<clio::cte::core::MultiPutBlobTask> SendLand(
      const TagId &tag, const std::string &name, const Extent &x,
      const ctp::ipc::FullPtr<char> &buf, clio::run::u32 owner);
  /**
   * The result of a landing: its return code, else its first record's.
   * @param f the landing's (completed) future
   * @return 0 when the range landed
   */
  static clio::run::u32 LandRc(
      clio::run::Future<clio::cte::core::MultiPutBlobTask> &f);
  /**
   * @param key a blob
   * @return true when this container holds a copy of it with nothing dirty
   */
  bool CopyClean(const std::string &key);
  /** Send a put (regions one by one when vectored) to the blob's owner. */
  clio::run::TaskResume PutAtOwner(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task,
      clio::run::u32 owner);
  /** Send a get (regions one by one when vectored) to the blob's owner. */
  clio::run::TaskResume GetAtOwner(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> task,
      clio::run::u32 owner);
  /**
   * Apply a kDropTagCopies mode to a tag's copies (null: all) everywhere.
   * @param rc set to the first container's flush failure, else 0
   */
  clio::run::TaskResume TagCopiesEverywhere(TagId tag, clio::run::u32 mode,
                                            clio::run::u32 *rc);

  CachePolicy policy_;
  PolicyCacheParams params_;
  clio::cte::core::Client self_client_;  ///< this cache's pool (to owners)
  clio::cte::core::Client vol_client_;   ///< volatile core (owner-local)
  clio::cte::core::Client pers_client_;  ///< persistent chain (owner-local)
  clio::cte::core::Client flush_client_;  ///< where flushed ranges land
  std::mutex mu_;                         ///< guards entries_ / busy_
  std::unordered_map<std::string, Entry> entries_;
  /** CLIO_IPC->CacheDropSeq() up to which outdated copies are gone. */
  std::atomic<clio::run::u64> dropped_seq_{0};
  /** When to look at drop_failed_ again (NowNs; 0: it is empty). */
  std::atomic<clio::run::u64> drop_retry_ns_{0};
  /** Outdated copies whose flush failed. Guarded by mu_. */
  std::vector<std::string> drop_failed_;
  /** A DropCleanIfHeldDead pass is running. */
  std::atomic<bool> rejoin_dropping_{false};
  /** A DropOrphans pass is running. */
  std::atomic<bool> orphan_scan_{false};
  std::unordered_set<std::string> busy_;
  /** Readers holding a blob shared (LockShared), by key. Guarded by mu_. */
  std::unordered_map<std::string, clio::run::u32> shared_;
  /** Blobs a writer waits for: new readers stay out. Guarded by mu_. */
  std::unordered_map<std::string, clio::run::u32> want_x_;
  /** Blobs being filled by a reader (ClaimFill). Guarded by mu_. */
  std::unordered_set<std::string> filling_;
  /** (tag major, tag minor): the key the dirty index groups copies by. */
  using TagKey = std::pair<clio::run::u32, clio::run::u32>;
  /**
   * Keys of the copies with dirty ranges, by tag, in key order. A sync of
   * one tag reads its set instead of scanning every entry under mu_ (512
   * ranks' fsyncs each asked every node, and every ask scanned the whole
   * cache). Guarded by mu_; kept by IndexDirty / UnindexDirty.
   */
  std::map<TagKey, std::set<std::string>> dirty_tags_;
  /**
   * Record in the dirty index whether a copy has dirty ranges. Call with
   * mu_ held after any change to the entry's dirty_.
   * @param key the copy's key
   * @param e its entry
   */
  void IndexDirty(const std::string &key, const Entry &e);
  /**
   * Take a copy out of the dirty index. Call with mu_ held before the
   * entry is erased.
   * @param key the copy's key
   */
  void UnindexDirty(const std::string &key);
  /**
   * @param tag a tag
   * @return true when this container holds a dirty copy of one of its blobs
   */
  bool TagDirty(const TagId &tag);
  /**
   * @param tag a tag
   * @return bytes of it buffered here that are not in the persistent tier
   */
  clio::run::u64 TagDirtyBytes(const TagId &tag);
  /** Copies kept on the eviction list between scans. */
  static constexpr size_t kVictimQueue = 256;
  /** Eviction list (RefillVictims / TakeVictim). Guarded by mu_. */
  std::deque<std::string> victims_;
  /** on_hit_count fill: misses per uncached key. */
  std::unordered_map<std::string, clio::run::u32> miss_counts_;
  clio::run::u64 stop_hook_id_ = 0;
  /**
   * Set by a write-back Destroy: no put buffers any more, every put takes the
   * ordered write-through path. Stays set once the cache is removed (or after
   * a quiesce, until the removal that follows it).
   */
  std::atomic<bool> draining_{false};
  /** Write-back puts holding a BufferSlot (Destroy waits for zero). */
  std::atomic<clio::run::u64> buffering_{0};
  /** Counters for Monitor "stats" (see PackStats). */
  std::atomic<clio::run::u64> flush_rounds_{0};       ///< FlushAll calls
  std::atomic<clio::run::u64> blobs_flushed_{0};      ///< blobs made durable
  std::atomic<clio::run::u64> bytes_flushed_{0};      ///< bytes made durable
  std::atomic<clio::run::u64> flush_failures_{0};     ///< FlushAll failures
  std::atomic<clio::run::u64> unplug_flushes_{0};     ///< Destroys that flushed
  std::atomic<clio::run::u64> unplug_blobs_flushed_{0};  ///< by Destroy
  std::atomic<clio::run::u64> unplug_bytes_flushed_{0};  ///< by Destroy
  std::atomic<clio::run::u64> discarded_blobs_{0};    ///< dirty, NoFlush
  /** Smallest put volatile refused for lack of room (0: not known full). */
  std::atomic<clio::run::u64> full_size_{0};
  /** When full_size_ was last set (ns). */
  std::atomic<clio::run::u64> full_ns_{0};
  /** The last clean-only eviction found no clean copy to drop. */
  std::atomic<bool> no_clean_{false};
  /** Counts writes that left a dirty range; flushed_gen_ is its value when
   *  the last complete flush of everything began (equal: nothing dirty). */
  std::atomic<clio::run::u64> dirty_gen_{0};
  std::atomic<clio::run::u64> flushed_gen_{0};
  /** When the fill level was last asked for (ns). */
  std::atomic<clio::run::u64> fill_check_ns_{0};
  /** A fill-level or continuous flush has been sent and has not finished. */
  std::atomic<bool> fill_flush_pending_{false};
  /** Dirty bytes written since the last triggered flush started
   *  (flush_dirty_mb). */
  std::atomic<clio::run::u64> dirty_since_flush_{0};
  /** Ranges all flushes together have in flight (FlushHasRoom). */
  std::atomic<size_t> flush_out_{0};
  /** Files of core::kMediumSyncBytes or more being written for a sync. */
  core::BigSyncs big_syncs_;
  /** Guards rounds_ only: waiters poll it, and must not hold up the
   *  entry map (mu_) while they do. */
  std::mutex round_mu_;
  /** One kind of shared work (JoinRound). Guarded by round_mu_. */
  struct Round {
    clio::run::u64 started_ = 0;  ///< rounds started
    clio::run::u64 done_ = 0;     ///< rounds completed
    bool running_ = false;
    clio::run::u32 rc_ = 0;       ///< result of the last completed round
    clio::run::u32 users_ = 0;    ///< callers inside JoinRound..LeaveRound
    SyncOut out_;                 ///< SyncTag outputs of that round
    FlushStats flushed_;          ///< flush totals of that round
  };
  std::unordered_map<std::string, Round> rounds_;
};

}  // namespace clio::cte::cache_base

#endif  // CLIO_CTE_CACHE_BASE_CACHE_BASE_H_
