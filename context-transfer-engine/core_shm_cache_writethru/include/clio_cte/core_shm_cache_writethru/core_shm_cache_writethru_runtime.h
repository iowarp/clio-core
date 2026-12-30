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

#ifndef CLIO_CTE_CORE_SHM_CACHE_WRITETHRU_RUNTIME_H_
#define CLIO_CTE_CORE_SHM_CACHE_WRITETHRU_RUNTIME_H_

#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clio_runtime/bdev/bdev_client.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/shared_client.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_interposer.h>
#include <clio_cte/core/record_log.h>
#include <clio_cte/core/shm_wtc.h>
#include <clio_cte/core_shm_cache_writethru/core_shm_cache_writethru_client.h>
#include <clio_cte/core_shm_cache_writethru/core_shm_cache_writethru_tasks.h>

namespace clio::cte::shm_wtc {

using clio::cte::core::TagId;

/** A logged range on the stage, with the file it belongs to. */
struct StagedRange {
  clio::cte::core::wtc::DirtyRange r_;
  clio::run::u64 tag_ = 0;  ///< TagKey of its tag; kNoTag if unreadable
  clio::run::u64 seq_ = 0;  ///< its number, in staging order, from 1
};
/** How far one tag's ranges got. They land in the order they were staged. */
struct TagProgress {
  clio::run::u64 staged_ = 0;  ///< number of the last range staged
  clio::run::u64 landed_ = 0;  ///< every range up to this number landed
};
/** What a barrier waits for: per tag, the last range that must land. */
using LandTargets = std::vector<std::pair<clio::run::u64, clio::run::u64>>;
/** StagedRange::tag_ of a slot whose tag could not be read. */
constexpr clio::run::u64 kNoTag = ~0ull;

/** One coalesced, flush-ready range. */
struct FlushRecord {
  clio::run::u32 slot_ = 0;    ///< blob table slot
  clio::run::u64 off_ = 0;     ///< offset inside the blob
  clio::run::u64 size_ = 0;    ///< bytes (clamped by ReadRange)
  clio::run::u32 ranges_ = 0;  ///< raw log ranges merged into this record
  BlobKey key_;                ///< blob identity
  clio::run::u32 home_ = 0;    ///< container of the blob's home cache
  clio::run::u64 payload_off_ = 0;  ///< offset in its home group's staging
  clio::run::u32 put_flags_ = 0;    ///< put flags of the blob
  /** Zero-copy flush: the record's bytes in the cache segment, pinned
   *  until the batch lands (nullptr when staged instead). */
  const char *ptr_ = nullptr;
};

/** One flush batch in flight: popped, staged and sent, not yet landed. */
struct InflightBatch {
  std::vector<FlushRecord> recs_;  ///< coalesced records it carries
  clio::run::u64 popped_ = 0;      ///< raw log ranges popped for it
  clio::run::u64 bytes_ = 0;       ///< payload bytes sent
  std::map<clio::run::u32, ctp::ipc::FullPtr<char>> staging_;  ///< per home
  std::vector<clio::run::u32> homes_;  ///< home of each future below
  std::vector<clio::run::Future<clio::cte::core::MultiPutBlobTask>> futs_;
  /** Ranges popped for this batch but not resent (an earlier flush already
   *  carried their bytes): slot -> count, retired when this batch lands. */
  std::unordered_map<clio::run::u32, clio::run::u32> skipped_;
  /** TagKey -> number of the tag's last range popped for this batch. */
  std::unordered_map<clio::run::u64, clio::run::u64> tags_;
  /** Records sent by pointer into the cache (pinned until landed). */
  bool pinned_ = false;
};

/** What the flusher last copied of a blob with no write in progress. */
struct FlushMark {
  clio::run::u64 gen_ = 0;  ///< every write up to this generation included
  clio::run::u64 off_ = 0;  ///< copied range
  clio::run::u64 end_ = 0;
};

/** Nodes holding a blob, as tracked by the blob's home. */
struct SharerSet {
  std::set<clio::run::u32> nodes_;    ///< containers that may cache it
  std::set<clio::run::u32> writers_;  ///< containers whose writes landed
};

/**
 * core_shm_cache_writethru runtime: owns the segment, drains its log, answers
 * every core verb for task callers, and keeps cached copies coherent across
 * nodes (blob homes track sharers and invalidate them when a write lands).
 */
class Runtime : public clio::cte::core::CoreInterposer {
 public:
  using CreateParams = WtcConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override;

  // ---- Method handlers ----
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  /**
   * Warm restart on the same node: Create then replays the sharer WAL
   * instead of discarding it.
   * @param pool_id the pool
   * @param pool_name its name
   * @param container_id this container
   */
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id) override;
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  clio::run::TaskResume GetOrCreateTag(
      clio::run::shared_ptr<clio::cte::core::GetOrCreateTagTask<
          clio::cte::core::CreateParams>> &task);
  clio::run::TaskResume PutBlob(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task);
  clio::run::TaskResume GetBlob(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task);
  clio::run::TaskResume DelBlob(
      clio::run::shared_ptr<clio::cte::core::DelBlobTask> &task);
  clio::run::TaskResume DelTag(
      clio::run::shared_ptr<clio::cte::core::DelTagTask> &task);
  clio::run::TaskResume GetBlobSize(
      clio::run::shared_ptr<clio::cte::core::GetBlobSizeTask> &task);
  clio::run::TaskResume MultiPutBlob(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task);
  clio::run::TaskResume SyncTag(
      clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task);
  /**
   * SyncTag with core::kSyncLandOnly: wait until every write buffered on
   * this node before the task arrived has landed at its owner, for at most
   * kLandBarrierMaxMs (a write to a dead owner must not hang the truncate
   * that sent it). Nothing is synced or forwarded.
   * @param task the sync; return code 0, or ETIMEDOUT past the bound
   */
  clio::run::TaskResume LandOnly(
      clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task);
  /**
   * core::kSyncTogether: a big file has landed; wait until no other one of
   * this node is landing, for at most as long as this one took.
   * @param took_ms how long the file took to land
   */
  clio::run::TaskResume AwaitBigLandings(double took_ms);
  clio::run::TaskResume FlushLog(clio::run::shared_ptr<FlushLogTask> &task);
  /**
   * Periodic, and never waits: publish which homes are down, drop every copy
   * if a peer held this node dead, and tell nodes what they still owe. Apart
   * from the flusher, which can wait long for a batch to land: until these
   * ran, this node could serve old copies others count as dropped.
   */
  clio::run::TaskResume WatchPeers(
      clio::run::shared_ptr<WatchPeersTask> &task);
  static constexpr double kWatchPeriodUs = 1000.0;  ///< of WatchPeers
  /**
   * Publish which homes are down to the segment on every liveness change
   * (View::SetDeadHomes): their blobs bypass the cache while down, and the
   * copies cached before are dropped, since no invalidation can reach this
   * node through a down home. Runs in WatchPeers.
   */
  void SyncDeadHomes();
  /**
   * Whether this node must refuse a request for a blob it owns, because it
   * can't reach most of the other nodes, which may have a stand-in for it (the
   * rule of the inode table). Its own dirty ranges still land.
   * @param tag the blob's tag
   * @param name the blob's name
   * @param sent the request was sent to it as the owner: by another node, or
   *        by a program here through the owner's address
   */
  bool RefusesAsOwner(const TagId &tag, const std::string &name, bool sent);
  clio::cte::core::MinorityFlag cut_off_;  ///< RefusesAsOwner's
  /** @return the homes that a pool below says may refuse a write after it was
   *          acknowledged (Container::UnsureContainers) */
  clio::run::u64 UnsureHomes();
  /** LastLivenessChangeNs() when SyncDeadHomes last published. */
  clio::run::u64 seen_liveness_ns_ = 0;
  /** SyncDeadHomes published at least once (the first tick always does). */
  bool homes_published_ = false;
  /** Steady-clock ns of SyncDeadHomes' last full re-read of node states. */
  clio::run::u64 homes_checked_ns_ = 0;
  /**
   * Wake the worker that runs the flusher when it is parked and the dirty
   * log holds ranges. Cache-path writes push to the log without waking
   * anyone, and a parked worker polls its periodic tasks only every 1 to
   * max_sleep (50) ms (its idle backoff), so a task that waits on the
   * flusher (for room, a pin, or a barrier) calls this on each poll. No
   * syscall when the worker is running.
   */
  void KickFlusher();
  /**
   * Whether a put refused for room should keep waiting for the flusher:
   * ranges buffered before its first refusal are still unflushed (once
   * landed they are clean and evictable) and the wait is under
   * WtcConfig::nospace_wait_ms_.
   * @param target pushed-range count at the put's first refusal
   * @param t0 time of the put's first refusal
   * @return true to keep waiting without spending a no-space retry
   */
  bool RoomMayFollowFlush(clio::run::u64 target,
                          std::chrono::steady_clock::time_point t0) const;
  clio::run::TaskResume Invalidate(clio::run::shared_ptr<InvalidateTask> &task);
  clio::run::TaskResume HomeFlush(clio::run::shared_ptr<HomeFlushTask> &task);
  /**
   * What a forwarded verb waits for: its own tag's writes if it reads or
   * changes one tag only, else everything buffered (#1821).
   * @param method core method
   * @param task the task
   * @return the barrier's targets
   */
  LandTargets BarrierFor(clio::run::u32 method,
                         const clio::run::shared_ptr<clio::run::Task> &task);
  /** Any other core method: drain the local log, then forward verbatim. */
  clio::run::TaskResume BarrierForward(clio::run::u32 method,
                                       clio::run::shared_ptr<clio::run::Task> task);
  /**
   * Ordering barrier before deleting tags. Metadata-only: drain the log, as
   * before. Data mode: mark the tags dead (the flusher drops their logged
   * ranges instead of writing them) and wait only for the ranges already
   * popped, which may be landing now -- not for the node's whole backlog.
   * A delete during a checkout waited for gigabytes of write-through.
   * @param tags the tags about to be deleted
   */
  clio::run::TaskResume DeleteBarrier(const std::vector<TagId> &tags);
  /** True if `tag` was deleted while ranges of it were logged. */
  bool TagDead(clio::run::u32 major, clio::run::u32 minor) const;

  /** Route data verbs submitter-local (the segment is per node). */
  clio::run::PoolQuery ScheduleTask(
      const clio::run::shared_ptr<clio::run::Task> &task) override;

  /** Segment view (tests). */
  clio::cte::core::wtc::View &GetView() { return view_; }

  // ---- Container virtuals (autogen/core_shm_cache_writethru_lib_exec.cc) ----
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                            clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void AggregateOut(clio::run::u32 method,
                    clio::run::shared_ptr<clio::run::Task> &orig_task,
                    const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(clio::run::u32 method,
                   clio::run::shared_ptr<clio::run::Task> &agg_task,
                   const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(
      clio::run::u32 method, clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig,
      bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;

 private:
  /** Create the segment (the locator is published by PublishLocator and
   *  completed by FinishLocator). */
  bool OpenSegment();

  /**
   * Register this cache's locator in the runtime's metadata directory at the
   * start of Create, marked as being set up (wtc::Locator::kSettingUp), so a
   * client that looks while the segment is still being leased and formatted
   * knows to wait for it instead of concluding there is no cache (#1463).
   */
  void PublishLocator();

  /**
   * Complete the locator once OpenSegment returned: fill in the segment and
   * mark it ready, or mark it failed so waiting clients stop waiting.
   * @param ok whether OpenSegment formatted the segment
   */
  void FinishLocator(bool ok);
  /**
   * Log the segment's counters (puts and refusals by reason, flushes,
   * fills, read hits and misses) at warning level, so a run's log shows
   * where the cache's time went. Called from a runtime stop hook.
   */
  void LogStats();
  /**
   * Zero-copy flush: pin every record's bytes in the cache segment and
   * keep their addresses (FlushRecord::ptr_). All or nothing: when a
   * record cannot be pinned (extent mode), the ones pinned are released
   * and the batch is staged instead.
   * @param recs the batch's resolved records
   * @return true when every record with bytes is pinned
   */
  bool PinRecords(std::vector<FlushRecord> &recs);
  /** Release the pins PinRecords took. */
  void UnpinRecords(std::vector<FlushRecord> &recs);
  /**
   * Send a pinned batch: one task per record, its payload the record's
   * bytes in the cache (no staging copy). A record of another home lands
   * there through HomeFlush; one homed here goes into the core below.
   * @param recs the pinned records
   * @param homes receives the home of each future
   * @param futs receives one future per record sent
   * @return payload bytes sent
   */
  clio::run::u64 SendPinned(
      const std::vector<FlushRecord> &recs, std::vector<clio::run::u32> *homes,
      std::vector<clio::run::Future<clio::cte::core::MultiPutBlobTask>> *futs);
  /**
   * The flusher landed writes of these tags: invalidate their cached tag
   * metadata on every node, in the background. At most one invalidation
   * per tag is in flight; a landing while one is in flight marks the tag
   * so exactly one more goes out after it (so the last landing is always
   * covered). The flusher does not wait; SyncTag waits for all of them.
   * @param tags the tags of the landed batch (duplicates are fine)
   */
  void NoteTagsLanded(const std::vector<TagId> &tags);
  /**
   * Retire the finished tag-metadata invalidations, sending the follow-up
   * for each tag that landed again while one was in flight.
   * @return true when none is in flight
   */
  bool ReapTagNotes();
  /** Send one tag-metadata invalidation to the tag's home (no wait). */
  clio::run::Future<InvalidateTask> SendTagNote(const TagId &tag);
  /** A tag's background metadata invalidation (NoteTagsLanded). */
  struct TagNote {
    clio::run::Future<InvalidateTask> fut_;  ///< the one in flight
    bool again_ = false;  ///< landed again since it was sent
    /** When the home failed to pass it on, and every node was told directly
     *  (ns); 0 = it is with the home. */
    clio::run::u64 direct_ns_ = 0;
  };
  /**
   * A tag note was answered (or is being told directly): see that every node
   * learns of it.
   * @param tag the tag
   * @param n its note
   * @return whether it is finished; if a node missed it, the tag has an error
   */
  bool PassOnTagNote(const TagId &tag, TagNote *n);
  std::mutex notes_mtx_;  ///< guards tag_notes_
  std::unordered_map<clio::run::u64, TagNote> tag_notes_;  ///< by tag
  clio::run::u64 stats_hook_id_ = 0;  ///< stop hook that runs LogStats
  /** Lease data_capacity bytes from the data_pool RAM bdev (extent mode). */
  clio::run::TaskResume LeaseExtents();
  /** Core client bound to the next pool in the chain. */
  clio::cte::core::Client *Next();
  /** This node's id. */
  clio::run::u32 SelfNode() const;
  /** Container (of this pool) that is a blob's home. */
  clio::run::u32 HomeOf(const TagId &tag, const std::string &name) const;
  /**
   * Whether a task's put/get context can be served by the segment: no codec,
   * replica, emulation, generation, versioning, persistence target or fault
   * handler -- the segment stores raw bytes and none of those properties.
   * Task-path requests only; a client's shm path takes no context at all.
   * @param ctx operation context
   * @return true for a plain context
   */
  /**
   * Cost of this cache's tasks for the scheduler: the data size of each
   * (io_size_ selects the bulk network lane; wall_time_ drives worker
   * placement), on the core's model (~10 KB per CPU us, ~500 MB/s wall).
   * Core methods this cache does not handle specially use the interposer's.
   * @param task the task
   * @return its estimated size and cost
   */
  clio::run::TaskStat GetTaskStats(
      const clio::run::Task *task) const override {
    clio::run::TaskStat stat;
    if (task == nullptr) return stat;
    constexpr float kBytesPerComputeUs = 10000.0f;
    constexpr float kBytesPerWallUs = 500.0f;
    switch (task->method_) {
      case Method::kHomeFlush:
      case Method::kMultiPutBlob: {
        const auto *t =
            static_cast<const clio::cte::core::MultiPutBlobTask *>(task);
        stat.io_size_ = t->data_len_;
        stat.compute_ =
            static_cast<size_t>(t->data_len_ / kBytesPerComputeUs) + 2;
        stat.wall_time_ = static_cast<float>(t->data_len_) / kBytesPerWallUs;
        return stat;
      }
      case Method::kInvalidate: {
        const auto *t = static_cast<const InvalidateTask *>(task);
        stat.io_size_ = t->keys_.size();
        stat.compute_ = 2;
        stat.wall_time_ = 5.0f;
        return stat;
      }
      case Method::kFlushLog:
      case Method::kWatchPeers:
      case Method::kTagAttrs:
        stat.compute_ = 2;
        stat.wall_time_ = 5.0f;
        return stat;
      default:
        return clio::cte::core::CoreInterposer::GetTaskStats(task);
    }
  }

  /**
   * Whether a put/get context can be served by the segment: nothing in it
   * changes what bytes are stored or where they must go.
   *
   * `preallocate_` is ignored: it only sizes the core's block allocation and
   * never changes the stored bytes. clio-fs passes it on every page write, so
   * refusing it sent all file data around the segment and no read could hit.
   * The flush lands the coalesced ranges without the hint.
   * @param ctx the task's operation context
   * @return true when the segment may absorb (or serve) the operation
   */
  static bool PlainContext(const clio::cte::core::Context &ctx) {
    static const clio::cte::core::Context kDef;
    return ctx.persistence_target_ == kDef.persistence_target_ &&
           ctx.min_persistence_level_ == kDef.min_persistence_level_ &&
           !ctx.emulate_ &&
           ctx.transform_flags_ == 0 && ctx.replica_ == 0 &&
           ctx.replica_flags_ == 0 && ctx.version_ == kDef.version_ &&
           !ctx.create_on_get_ && ctx.op_flags_ == 0 &&
           ctx.fault_params_[0] == '\0' &&
           ctx.generation_ == kDef.generation_ &&
           ctx.dynamic_compress_ == kDef.dynamic_compress_ &&
           ctx.compress_lib_ == kDef.compress_lib_;
  }
  /** Pop up to one batch of log ranges and coalesce them. */
  std::vector<FlushRecord> PopAndCoalesce(
      clio::run::u64 *popped,
      std::unordered_map<clio::run::u32, clio::run::u32> *skipped,
      std::unordered_map<clio::run::u64, clio::run::u64> *tags);
  /** True if an earlier flush copy already carried this logged range. */
  bool Superseded(const clio::cte::core::wtc::DirtyRange &r) const;
  /** Ranges popped from the stage since Format (in flushed_ units): the
   *  flusher counts each pop before checking TagDead. */
  std::atomic<clio::run::u64> popped_total_{0};
  /**
   * Move every range published so far from the thread queues to the stage,
   * the single FIFO the flusher pops in order. Any task may call it.
   * @param force scan every queue even if the published count shows
   *        nothing new (the flusher's periodic tick)
   */
  void DrainToStage(bool force = false);
  /**
   * Barrier for everything: drain, then note the last range staged of every
   * tag that has ranges not landed yet.
   * @return what to wait for with Landed
   */
  LandTargets FullBarrier();
  /**
   * Barrier for one tag (#1821): its staged ranges, and those staged while
   * they wait, take turns with the other tags somebody waits for, ahead of
   * the rest. A tag's ranges are never split, so each blob keeps its order.
   * @param tag the tag
   * @return what to wait for with Landed
   */
  LandTargets TagBarrier(const TagId &tag);
  /**
   * @param tag a tag TagBarrier was called for
   * @return bytes of it that are staged and not yet being written
   */
  clio::run::u64 WaitedBytes(const TagId &tag) const;
  /**
   * @param t a barrier's targets; those met are removed
   * @return whether every range the barrier covers has landed
   */
  bool Landed(LandTargets *t);
  /** @return a tag's key in open_tags_ and dead_tags_ */
  static clio::run::u64 TagKey(clio::run::u32 major, clio::run::u32 minor) {
    return (static_cast<clio::run::u64>(major) << 32) | minor;
  }
  /**
   * Take the next range to flush (stage_mu_ held). While tags are waited
   * for, each gets kTurnBytes in turn, and every kOldestTurn-th turn goes to
   * the oldest ranges, so that neither a big file nor a stream of syncs
   * keeps the others waiting.
   * @param r out: the range
   * @return false when nothing is staged
   */
  bool PopStagedLocked(StagedRange *r);
  /**
   * Mark deleted tags: their staged ranges are dropped, not landed. Also
   * forgets the oldest marks that no staged range needs any more.
   * @param tags the deleted tags
   */
  void MarkTagsDead(const std::vector<TagId> &tags);
  /** True when neither the thread queues nor the stage hold a range. */
  bool NothingToFlush() const;
  /** Guards stage_ and the thread-queue consumer side. */
  mutable std::mutex stage_mu_;
  /** Drained ranges in drain order, not yet popped by the flusher, of the
   *  tags not in waited_. */
  std::deque<StagedRange> stage_;
  /** Tags a barrier waits for -> all of their staged ranges. */
  std::unordered_map<clio::run::u64, std::deque<StagedRange>> waited_;
  std::deque<clio::run::u64> turns_;  ///< the tags of waited_, next one first
  bool oldest_turn_ = false;          ///< this turn is stage_'s
  clio::run::u64 turn_left_ = 0;      ///< bytes left in this turn
  clio::run::u64 turn_no_ = 0;        ///< turns taken
  /** Bytes a waited-for tag flushes before the next one's turn. */
  static constexpr clio::run::u64 kTurnBytes = 1ull << 20;
  /** Files of kBigLandBytes or more that a kSyncTogether sync waits for. */
  std::atomic<clio::run::u32> big_landings_{0};
  /** Least staged bytes for a file to count in big_landings_. */
  static constexpr clio::run::u64 kBigLandBytes = 64ull << 20;
  /** Every so many turns, one is stage_'s. */
  static constexpr clio::run::u64 kOldestTurn = 4;
  /** TagKey -> progress of each tag with ranges not landed (stage_mu_). */
  std::unordered_map<clio::run::u64, TagProgress> open_tags_;
  /** Ranges ever staged (stage_mu_ writes; read lock-free). */
  std::atomic<clio::run::u64> staged_total_{0};
  /** No HeldDeadSeq seen yet (the first tick only records it). */
  static constexpr clio::run::u64 kNoHeldDeadSeq = ~0ull;
  /** CLIO_IPC->CacheDropSeq() when WatchPeers last looked (rejoin notices). */
  clio::run::u64 seen_held_dead_ = kNoHeldDeadSeq;
  /** Steady-clock ns of the last dead-thread-slot sweep. */
  clio::run::u64 slots_reaped_ns_ = 0;
  /** Deleted tags whose logged ranges are dropped, with the number of the
   *  deletion; pruned once all of the tag's ranges landed. */
  mutable std::mutex dead_mu_;
  std::unordered_map<clio::run::u64, clio::run::u64> dead_tags_;
  clio::run::u64 deletions_ = 0;  ///< numbers the marks (dead_mu_)
  /** (deletion number, tag key) in deletion order (dead_mu_): the
   *  expired front is pruned in O(1) per delete. Rescanning the whole map
   *  on every delete was quadratic: during rm -rf behind a write-through
   *  backlog the map held ~all deleted files (Linux tree rm 98 s -> 570 s). */
  std::deque<std::pair<clio::run::u64, clio::run::u64>> dead_order_;
  /**
   * Resolve each record's key and home container.
   * @param recs   coalesced records (a record whose entry cannot be read is
   *               zeroed and reported: it should never happen while pending)
   * @param totals out: payload bytes per home
   */
  void ResolveRecords(std::vector<FlushRecord> &recs,
                      std::map<clio::run::u32, clio::run::u64> *totals);
  /**
   * Allocate one staging buffer per home, waiting (never dropping) when the
   * runtime data segment is momentarily full: the ranges are already popped
   * from the log, so a dropped batch would be a lost acknowledged write.
   * @param totals  payload bytes per home
   * @param staging out: staging buffer per home
   */
  clio::run::TaskResume AllocStaging(
      const std::map<clio::run::u32, clio::run::u64> &totals,
      std::map<clio::run::u32, ctp::ipc::FullPtr<char>> *staging);
  /** Copy every resolved record's current bytes into its home's buffer. */
  void CopyRecords(std::vector<FlushRecord> &recs,
                   std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
                   std::map<clio::run::u32, clio::run::u64> *staged);
  /**
   * Split one home's descriptors into at most flush_shards shards by blob,
   * so a home's batch lands on several workers at once; one blob never
   * spans two shards, which keeps its ranges in log order.
   */
  void ShardDescs(const std::vector<clio::cte::core::MultiPutDesc> &descs,
                  std::vector<std::vector<clio::cte::core::MultiPutDesc>> *shards);
  /**
   * Send every home's staged records as sharded MultiPutBlob (local home)
   * or HomeFlush (remote home) tasks.
   * @return payload bytes sent
   */
  clio::run::u64 SendGroups(
      const std::vector<FlushRecord> &recs,
      std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
      std::map<clio::run::u32, clio::run::u64> &staged,
      std::vector<clio::run::u32> *homes,
      std::vector<clio::run::Future<clio::cte::core::MultiPutBlobTask>> *futs);
  /**
   * Await every sent group; replay a home whose shards reported a failure,
   * and invalidate other sharers of the local home's blobs once.
   * @param failed receives the homes whose flush failed (replayed down this
   *        node's chain instead), which SyncTag must not sync directly
   */
  clio::run::TaskResume LandGroups(
      const std::vector<FlushRecord> &recs,
      std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
      const std::vector<clio::run::u32> &homes,
      std::vector<clio::run::Future<clio::cte::core::MultiPutBlobTask>> &futs,
      std::set<clio::run::u32> *failed);
  /**
   * Pop, coalesce, stage and send one batch, appending it to inflight_. If
   * any of its blobs is still landing in an older batch, those batches land
   * first (oldest-first), so a blob's bytes reach the chain in staging order.
   * @param launched out: false when nothing was popped
   */
  clio::run::TaskResume LaunchBatch(bool *launched);
  /**
   * Whether every write of a batch has been answered, so that LandOldest
   * would not wait for them.
   * @param b a batch in flight
   * @return true once all answers are in
   */
  static bool Written(const InflightBatch &b);
  /**
   * Whether another batch may start: fewer than flush_depth are still being
   * written, and not too many finished ones wait for an older one to land.
   * @return true if so
   */
  bool MayLaunch() const;
  /**
   * Await the oldest in-flight batch, retry or invalidate as needed, and
   * retire it: complete its ranges and advance the flushed_ watermark.
   * Batches retire strictly oldest-first, so flushed_ still means "the
   * first N popped ranges have landed" (the SyncTag barrier depends on it).
   */
  clio::run::TaskResume LandOldest();
  /** Test hook: wait while the file CLIO_TEST_HOLD_SHM_LAND_FILE names exists,
   *  as if the drive had stopped answering with batches in flight. */
  clio::run::TaskResume TestHoldLand();
  /** Test hook: @return whether this node refuses to drop copies it is told
   *  to: while the file CLIO_TEST_REFUSE_SHM_DROP_FILE names exists. */
  static bool TestRefusesDrop();
  /** True when a record of `recs` names a slot an in-flight batch carries. */
  bool ConflictsInflight(const std::vector<FlushRecord> &recs) const;
  /** Descriptors of one home group. */
  static std::vector<clio::cte::core::MultiPutDesc> GroupDescs(
      const std::vector<FlushRecord> &recs, clio::run::u32 home);
  /** Re-send a failed group record by record; record sticky errors. */
  clio::run::TaskResume RetryGroup(const std::vector<FlushRecord> &recs,
                                   clio::run::u32 home,
                                   ctp::ipc::FullPtr<char> staging);
  /** Home side: record the writer, collect who to invalidate. */
  std::map<clio::run::u32, std::vector<BlobKey>> HomeApply(
      const std::vector<BlobKey> &keys, clio::run::u32 writer);
  /**
   * Where to send a drop: the node itself or, while this node holds it dead
   * though it may still serve its copies (a broken link), another live node
   * that passes it on -- a different one each time.
   * @param node the container that is to drop
   * @return the container to send to
   */
  clio::run::u32 DropRoute(clio::run::u32 node);
  /**
   * Send a drop to a node, through a third one if need be (DropRoute). No
   * network timeout: a send to a node held dead fails at once.
   * @param node the container that is to drop
   * @param mode what to drop (InvalidateMode)
   * @param keys the blobs or tags
   * @return the message; rc 0 once the node dropped its copies
   */
  clio::run::Future<InvalidateTask> SendDrop(clio::run::u32 node,
                                             clio::run::u32 mode,
                                             const std::vector<BlobKey> &keys);
  /**
   * Pass on a drop for a sender that cannot reach its target (RelayMode).
   * @param task the sender's message; its return code is the target's answer
   */
  clio::run::TaskResume RelayDrop(clio::run::shared_ptr<InvalidateTask> &task);
  /**
   * Tell nodes to drop their copies of changed blobs and wait until each has.
   * One that most nodes hold dead counts as told: it drops everything when it
   * is back. One that hasn't confirmed after drop_wait_ms is told again in the
   * background (ResendOwed); until it confirms, later calls don't wait for it.
   * @param by_node the blobs (or tags), by node
   * @param ok OUT set to false if a node may go on serving old copies; not
   *        touched otherwise
   * @param mode InvalidateMode of the messages
   */
  clio::run::TaskResume SendInvalidations(
      std::map<clio::run::u32, std::vector<BlobKey>> by_node, bool *ok,
      clio::run::u32 mode = kInvalidateDrop);
  /** @return whether `node`'s copies count for nothing: most nodes hold it
   *  dead, so it drops them before it serves again. */
  bool CopiesVoid(clio::run::u32 node) const;
  /**
   * Tell every other node to drop these blobs or tags.
   * @param keys the changed blobs (or tags, with an empty name)
   * @param ok OUT as for SendInvalidations
   * @param mode InvalidateMode of the messages
   */
  clio::run::TaskResume DropEverywhere(const std::vector<BlobKey> &keys,
                                       bool *ok,
                                       clio::run::u32 mode = kInvalidateDrop);
  /** Something a node must still drop: mode, tag major, tag minor, name. */
  using OwedKey = std::tuple<clio::run::u32, clio::run::u32, clio::run::u32,
                             std::string>;
  /** What one node has not confirmed to have dropped. */
  struct OwedDrops {
    std::set<OwedKey> keys_;      ///< to be sent
    std::set<OwedKey> sent_;      ///< in the message in flight
    bool all_ = false;            ///< too many: it must drop everything
    bool sent_all_ = false;       ///< the message in flight says so
    bool late_ = false;           ///< missed the limit: nobody waits for it
    bool busy_ = false;           ///< a message is in flight
    clio::run::u64 next_ns_ = 0;  ///< not to be asked again before
    clio::run::Future<InvalidateTask> fut_;
  };
  /**
   * Remember what a node must still drop. For blobs homed here it stays (or
   * is put back) on the list of nodes that cache them.
   * @param node the node
   * @param keys the blobs or tags
   * @param mode InvalidateMode
   * @param late whether changes stop waiting for this node
   */
  void OweDrops(clio::run::u32 node, const std::vector<BlobKey> &keys,
                clio::run::u32 mode, bool late);
  /** Move the nodes nobody waits for from `by_node` to the owed drops.
   *  @return whether there were any */
  bool OweLate(std::map<clio::run::u32, std::vector<BlobKey>> *by_node,
               clio::run::u32 mode);
  /** Take one node's answer, or send it what it owes. Doesn't wait.
   *  @param node the node @param o its entry (owed_mtx_ held)
   *  @return whether nothing is left */
  bool ResendTo(clio::run::u32 node, OwedDrops *o);
  /** ResendTo for every node that owes something. Doesn't wait. */
  void ResendOwed();
  /**
   * Whether some node still owes this drop.
   * @param key the drop
   * @param late OUT whether one of them has missed the limit
   */
  bool DropOwed(const OwedKey &key, bool *late);
  /**
   * The wait for a drop is over: later changes don't wait for the nodes that
   * still owe it, until they have confirmed.
   * @param key the drop
   */
  void StopWaitingFor(const OwedKey &key);
  /** Pause before a node that didn't confirm is asked again (us). */
  static constexpr double kDropRetryUs = 100000.0;
  std::atomic<clio::run::u32> relay_next_{0};  ///< DropRoute: where to look first
  /** Most single drops remembered per node; beyond, it drops everything. */
  static constexpr size_t kMaxOwedDrops = 4096;
  /** @return kMaxOwedDrops, or what CLIO_TEST_SHM_OWED_DROPS says. */
  static size_t MaxOwedDrops();
  /**
   * Home side: drops sent (or about to be) and not confirmed yet, by
   * SharerKey and node, with how often. Such a node is off the sharer list
   * already but may still serve the old copy: another change must ask it too.
   * Guarded by sharers_mtx_.
   */
  std::map<std::string, std::map<clio::run::u32, clio::run::u32>> unconfirmed_;
  /** Count these drops as unconfirmed (sharers_mtx_ held). */
  void NoteUnconfirmedLocked(
      const std::map<clio::run::u32, std::vector<BlobKey>> &by_node);
  /** Add the nodes with an unconfirmed drop of `key` (SharerKey `sk`), except
   *  the writer, to `by_node` (sharers_mtx_ held). */
  void AddUnconfirmedLocked(
      const std::string &sk, const BlobKey &key, clio::run::u32 writer,
      std::map<clio::run::u32, std::vector<BlobKey>> *by_node) const;
  /**
   * SendInvalidations for drops counted by NoteUnconfirmedLocked, which are
   * uncounted once it is done.
   * @param by_node the blobs, by node
   * @param ok OUT as for SendInvalidations
   */
  clio::run::TaskResume SendHomeDrops(
      std::map<clio::run::u32, std::vector<BlobKey>> by_node, bool *ok);
  std::mutex owed_mtx_;  ///< guards owed_
  std::map<clio::run::u32, OwedDrops> owed_;  ///< by node
  /** Reader side: register as a sharer with the blob's home. */
  clio::run::TaskResume RegisterSharer(const TagId &tag,
                                       const std::string &name);
  /** Ask the blobs' homes to drop every other container's copy. */
  /**
   * After a forwarded verb that changes cached state behind the cache
   * (truncate, Pod writes, multi deletes, renames, name updates), drop what
   * it changed here and at the homes, so no node serves the old bytes,
   * size or name.
   * @param method core method id
   * @param task   the forwarded task (already landed)
   */
  clio::run::TaskResume InvalidateAfterForward(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> task);
  /**
   * TagAttrs (module verb, a core::GetTagSizeTask sent Local by a client):
   * the tag's cluster-wide size and times from the segment, or fetched once
   * (Broadcast down the chain) and cached, registered with the tag's home.
   */
  clio::run::TaskResume TagAttrs(
      clio::run::shared_ptr<clio::cte::core::GetTagSizeTask> &task);
  /**
   * Fetch a tag's cluster-wide size/times (draining this node's log first,
   * registered with the tag's home) and cache them unless a drop or a local
   * write raced the fetch.
   */
  clio::run::TaskResume FetchTagAttrs(const TagId &tag,
                                      clio::cte::core::wtc::TagAttrs *a,
                                      clio::run::u32 *rc);
  /** A write changed these tags: drop their cached attributes on every
   *  node (here: a local write counter; elsewhere: through each home). */
  clio::run::TaskResume NoteTagsWritten(const std::vector<TagId> &tags,
                                        bool *ok);
  /**
   * Another node's write, sent here as the home of its blobs, was absorbed
   * into this segment and is about to be acknowledged: have the nodes that
   * cache those blobs drop them first. The flush that lands the bytes would
   * only do so later, and until then the writer's own node, too, would go on
   * serving the old ones. Nothing is sent for a blob nobody else holds.
   * @param keys the blobs written; those with another home are skipped
   * @param rc set to kSyncIoRc if it was 0 and a node did not confirm
   */
  clio::run::TaskResume DropOthersCopies(std::vector<BlobKey> keys,
                                         clio::run::u32 *rc);
  /**
   * After a write to one blob landed in the chain: tell the blob's home and
   * the tag's home (its cached tag metadata) at the same time, and count
   * the write locally. Equivalent to FanoutInvalidate(tag, name) followed
   * by NoteTagsWritten({tag}), with the two sends in flight together.
   * @param tag the written blob's tag
   * @param name the written blob's name
   * @param rc IN/OUT the write's code; kSyncIoRc if it was 0 and a node may
   *        go on serving the old contents
   */
  clio::run::TaskResume FanoutInvalidateWrite(const TagId &tag,
                                              const std::string &name,
                                              clio::run::u32 *rc);
  /**
   * Send write invalidations to the keys' homes and return once every key
   * has been delivered. Keys bound for the same home that are waiting at
   * the same time travel in one message: a home has at most one such
   * message in flight, and the keys that arrive meanwhile form the next.
   * A key is always sent after this call queued it, so the caller's write
   * is ordered before its invalidation exactly as with one message per key.
   * If a home can't be reached, every node is told directly.
   * @param keys the written keys (duplicates bound for one home are merged)
   * @param ok OUT set to false if a node may go on serving old copies
   */
  clio::run::TaskResume FanoutBatched(std::vector<BlobKey> keys, bool *ok);
  /**
   * After a batch of writes landed below this cache: drop its blobs here and
   * everywhere else, with their tags' cached metadata.
   * @param descs the batch's records
   * @param ok OUT set to false if a node may go on serving old copies
   */
  clio::run::TaskResume InvalidateBatch(
      const std::vector<clio::cte::core::MultiPutDesc> &descs, bool *ok);
  /**
   * Send a batch of writes around this cache and drop what it supersedes.
   * @param task the batch; fails if a node may go on serving old copies
   */
  clio::run::TaskResume ForwardBatch(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task);
  /**
   * Drop the cached blobs of `tags` here: ONE walk of the blob table for
   * all of them, yielding every kDropStripesPerYield stripes.
   * @param tags the tags (null ids skipped)
   */
  clio::run::TaskResume DropTagsBlobs(const std::vector<TagId> &tags);
  /** Stripes DropTagsBlobs walks between yields. */
  static constexpr clio::run::u32 kDropStripesPerYield = 4;
  /** DropTagsBlobs' yield between stripes (us): a plain yield, not a park. */
  static constexpr double kDropYieldUs = 1.0;
  /** Drop every node's cached blobs and metadata of these tags. */
  clio::run::TaskResume DropTagDataEverywhere(const std::vector<TagId> &tags,
                                              bool *ok);
  clio::run::TaskResume FanoutInvalidate(const TagId &tag,
                                         const std::string &name, bool *ok);
  /** Wait until a blob has no unflushed ranges. */
  clio::run::TaskResume WaitBlobFlushed(const TagId &tag,
                                        const std::string &name);
  /**
   * Enter a chain read of a blob this container may be flushing: waits until
   * the blob has no unflushed ranges and no flush batch is landing, and keeps
   * FlushLog from starting one until EndChainRead. Without it a miss could
   * read the chain while this node's own flusher is mid-way through writing
   * newer bytes of the same blob (a torn read).
   * @param tag  blob's tag
   * @param name blob name
   */
  clio::run::TaskResume BeginChainRead(const TagId &tag,
                                       const std::string &name);
  /** Leave a chain read entered with BeginChainRead (same blob). */
  void EndChainRead(const TagId &tag, const std::string &name);
  /**
   * Enter a task-path write of ONE blob down the chain (explicit-score or
   * flagged put, write-around, DelBlob): waits for in-flight chain reads of
   * that blob and keeps new ones out until EndChainWrite. Without it a miss
   * could snapshot the entry after this write's invalidation, fetch the
   * chain BEFORE the write lands, and install the older bytes as complete.
   * Per blob, so streaming write-arounds never starve misses of other blobs.
   */
  clio::run::TaskResume BeginChainWrite(const TagId &tag,
                                        const std::string &name);
  /** Leave a per-blob chain write (same blob). */
  void EndChainWrite(const TagId &tag, const std::string &name);
  /** Tag-wide variant (DelTag): fences chain reads of EVERY blob. */
  clio::run::TaskResume BeginChainWriteAll();
  /** Leave a BeginChainWriteAll. */
  void EndChainWriteAll() { chain_writes_.fetch_sub(1); }
  /**
   * Copy one put into the segment, retrying the refusals that clear on
   * their own: kNoSpace (wait for the flusher to free room) and kBusy (the
   * entry is pinned by an in-flight flush and must grow). Retries yield
   * the coroutine and hold no lock, so the flush holding the pin (and the
   * home's invalidation of this node it waits on) can finish. Bounded:
   * after the budget the caller takes the non-cache path.
   * @param tag    tag of the blob
   * @param name   blob name
   * @param off    offset within the blob
   * @param size   bytes to write
   * @param src    source bytes (stay valid until this completes)
   * @param flags  put flags
   * @param st     out: the last TryPut status (kOk when absorbed)
   */
  clio::run::TaskResume TryPutRetrying(const TagId &tag,
                                       const std::string &name,
                                       clio::run::u64 off,
                                       clio::run::u64 size, const char *src,
                                       clio::run::u32 flags,
                                       clio::cte::core::wtc::Status *st);
  /**
   * Track the tier-full latch from a put written through the chain: a
   * no-space code sets it, a success clears it (see wtc::Root::tier_full_).
   * @param rc the chain's return code for the put
   */
  void NoteThroughRc(clio::run::u32 rc);

  /**
   * Write one record around the cache (segment full): drain the blob's
   * logged ranges, fence chain reads, drop the local copy, put down the
   * chain, then invalidate other nodes' copies.
   * @param rc out: the chain put's return code
   */
  clio::run::TaskResume WriteAroundRecord(const TagId &tag,
                                          const std::string &name,
                                          clio::run::u64 off,
                                          clio::run::u64 size, const char *src,
                                          clio::run::u32 flags,
                                          clio::run::u32 *rc);

  /** Fetch the whole blob from the chain into the segment. */
  clio::run::TaskResume FillFromChain(const TagId &tag, const std::string &name,
                                      bool *filled);
  /**
   * Fill a missed blob into the segment, one fill per blob at a time. The
   * first miss fetches the blob (FillFromChain); a miss of the same blob
   * while that fill is in flight waits for it instead of fetching the whole
   * blob again. Many readers of one page (an N-to-1 strided read) otherwise
   * each copy the full blob down the chain and into the segment, and each
   * fill voids the entry the others are filling.
   * @param tag    blob's tag
   * @param name   blob name
   * @param filled out: true when the blob may now be in the segment (this
   *               call filled it, or it waited for a fill that finished);
   *               the caller re-checks with TryGet and reads the chain on a
   *               miss
   */
  clio::run::TaskResume FillOnce(const TagId &tag, const std::string &name,
                                 bool *filled);
  /**
   * Answer a GetBlob flagged kCtePrefetchHint: start filling the blob into
   * the segment in the background (a local fire-and-forget one-byte GetBlob,
   * which takes the ordinary FillOnce path) unless it is already held or a
   * fill of it is in flight, and complete the hint at once. The caller's
   * buffer is not written. A reader sweeping a file warms the pages ahead
   * of it on their owners, so the reads that follow hit the segment instead
   * of waiting for a page-sized fill.
   * @param tag  blob's tag
   * @param name blob name
   */
  void StartPrefetch(const TagId &tag, const std::string &name);

  WtcConfig config_;
  clio::cte::core::wtc::View view_;
  /** This cache's Locator in the metadata segment (null when none was
   *  published); Destroy clears its ready flag so the core stops handing
   *  out keys for a cache that is gone. */
  clio::cte::core::wtc::Locator *locator_ = nullptr;
  /** Blocks leased from the data_pool RAM bdev (returned at Destroy). */
  std::vector<clio::run::bdev::Block> leased_;
  clio::cte::core::SharedClient next_client_;
  /** Batches staged or in flight (the chain-read fence reads it as "a
   *  flush is landing"); incremented before a batch checks for readers. */
  std::atomic<int> flush_active_{0};
  /** One FlushLog coroutine drains the log at a time. */
  std::atomic<bool> flush_running_{false};
  /** Lane of the worker that last ran FlushLog (KickFlusher wakes it). */
  std::atomic<clio::run::TaskLane *> flusher_lane_{nullptr};
  /** Chain reads backed off by an active flush: no new batch starts while
   *  one waits, so in-flight batches drain and the read gets in. */
  std::atomic<int> reads_waiting_{0};
  std::deque<InflightBatch> inflight_;  ///< oldest first (flusher only)
  double flush_poll_us_ = 0;  ///< FlushLog's next wait (flusher only)
  std::unordered_map<clio::run::u32, clio::run::u32> inflight_slots_;
  /** Per slot with ranges pending: the last quiescent flush copy. */
  std::unordered_map<clio::run::u32, FlushMark> flush_marks_;
  /** Chain reads in flight (BeginChainRead); FlushLog waits for zero. */
  std::atomic<int> chain_reads_{0};
  /** Tag-wide chain writes in flight (BeginChainWriteAll). */
  std::atomic<int> chain_writes_{0};
  std::mutex fence_mu_;  ///< guards blob_reads_ / blob_writes_
  /** Remote homes each tag's flushed ranges landed on since the tag's last
   *  SyncTag here: a SyncTag must make them durable there too (the home
   *  wrote them into its own next pool). Key: (major << 32) | minor. */
  std::unordered_map<clio::run::u64, std::set<clio::run::u32>> sync_homes_;
  std::mutex sync_homes_mu_;  ///< guards sync_homes_
  /** Note that a batch's records landed on their homes (before flushed_). */
  void NoteLandedHomes(const std::vector<FlushRecord> &recs,
                       const std::set<clio::run::u32> &failed);
  /** Take (and clear) the remote homes of a tag. */
  std::set<clio::run::u32> TakeSyncHomes(const TagId &tag);
  /** Put remote homes of a tag back, for the next SyncTag. */
  void NoteSyncHomes(const TagId &tag, const std::set<clio::run::u32> &homes);
  /** @param rc the failure; kDropOwedRc sets kFailureNoLoss in the id
   *  @return an id for a failed flush: no other failure of any node has it,
   *  nor one of this node before a restart */
  clio::run::u64 NextFailureId(clio::run::u32 rc);
  /**
   * The failed flush of a tag that a sync has to report. A caller that keeps
   * track itself (kSyncKnowsFailures) gets one it doesn't know, which stays
   * recorded; for any other the record is taken.
   * @param task the sync; failures_ receives the id
   * @return the flush's rc, or 0
   */
  clio::run::u32 TagErrorFor(clio::cte::core::SyncTagTask *task);
  std::atomic<clio::run::u64> last_failure_us_{0};  ///< NextFailureId()
  std::unordered_map<std::string, int> blob_reads_;   ///< chain reads per blob
  /** Blobs with a FillOnce fetch in flight (guarded by fence_mu_). */
  std::unordered_set<std::string> fills_inflight_;
  std::unordered_map<std::string, int> blob_writes_;  ///< chain writes per blob
  std::mutex sharers_mtx_;
  /** Write invalidations waiting for, or on their way to, one home. */
  struct InvLane {
    std::vector<BlobKey> pending_;  ///< keys of the batch numbered open_seq_
    clio::run::u64 open_seq_ = 1;   ///< batch that pending_ will leave in
    clio::run::u64 done_seq_ = 0;   ///< last batch the home acknowledged
    bool busy_ = false;             ///< a batch is in flight
    std::set<clio::run::u64> bad_;  ///< batches some node was not told of
    clio::run::u64 bad_upto_ = 0;   ///< all up to here count as such
  };
  std::mutex inv_mtx_;  ///< guards inv_lanes_
  std::unordered_map<clio::run::u32, InvLane> inv_lanes_;  ///< by home node
  std::map<std::string, SharerSet> sharers_;

  // ---- sharer-directory WAL (sharers_ survives a restart of this home) ----
  /** Record types: a container that may cache the blob / whose write
   *  landed. Only additions are logged; replay yields a superset of the
   *  directory (extra invalidations, never a missed one), and compaction
   *  rewrites the exact in-memory directory. */
  static constexpr clio::run::u32 kSharerRecNode = 1;
  static constexpr clio::run::u32 kSharerRecWriter = 2;
  /** Compact once this many bytes were appended since the last rewrite. */
  static constexpr clio::run::u64 kSharerLogCompactBytes = 8ull << 20;
  clio::cte::core::RecordLog sharer_log_;
  bool is_restart_ = false;  ///< Restart (not a fresh start) built us
  /** Open the WAL; a restart replays it into sharers_, a fresh start
   *  empties it. */
  void OpenSharerLog();
  /**
   * Log that `node` joined a blob's sharer set (sharers_mtx_ held). Written
   * (not fsynced) before the registration is acknowledged: it survives this
   * process crashing.
   * @param key the blob's SharerKey
   * @param node the container
   * @param type kSharerRecNode or kSharerRecWriter
   */
  void LogSharerLocked(const std::string &key, clio::run::u32 node,
                       clio::run::u32 type);
  /** Rewrite the WAL from sharers_ when it grew past the threshold
   *  (sharers_mtx_ held). */
  void CompactSharerLogLocked();
};

/** Sharer-map key of a blob. */
inline std::string SharerKey(clio::run::u32 major, clio::run::u32 minor,
                             const std::string &name) {
  return std::to_string(major) + "." + std::to_string(minor) + "/" + name;
}

}  // namespace clio::cte::shm_wtc

#endif  // CLIO_CTE_CORE_SHM_CACHE_WRITETHRU_RUNTIME_H_
