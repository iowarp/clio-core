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

#ifndef WRPCTE_CORE_RUNTIME_H_
#define WRPCTE_CORE_RUNTIME_H_

#include <algorithm>
#include <array>
#include <memory>
#include <atomic>
#include <functional>
#include <fstream>
#include <map>
#include <clio_cte/core/blob_placement.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/comutex.h>
#include <clio_runtime/corwlock.h>
#include <clio_ctp/data_structures/priv/unordered_map_ll.h>
#include <clio_ctp/data_structures/ipc/ring_buffer.h>
#include <clio_ctp/memory/allocator/malloc_allocator.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_config.h>
#include <clio_cte/core/dpe/dpe.h>
#include <clio_cte/core/extent_hold.h>
#include <clio_cte/core/commit_log.h>
#include <clio_cte/core/group_commit.h>
#include <clio_cte/core/sync_pool.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_cte/core/shm_metadata_cache.h>
#include <clio_cte/core/transaction_log.h>
#include <clio_ctp/search/regex_search_engine.h>

// Forward declarations to avoid circular dependency
namespace clio::cte::core {
class Config;
}

namespace clio::cte::core {


/**
 * Determine whether a target is eligible for blob placement under TTL rules.
 *
 * @param target Target metadata, including persistence and predicted TTL.
 * @param min_persistence_level Minimum persistence level required by the blob.
 * @return True when the target may receive the blob.
 */
bool IsTargetEligibleForBlob(const TargetInfo &target,
                             int min_persistence_level);

/**
 * One lazy copy registered on a source tag (copy-on-write, see
 * Runtime::CowAddLink). Held per container, keyed by the source tag.
 */
struct CowCopyLink {
  TagId copy_tag_;                        // the lazy copy
  clio::run::PoolId fault_pool_id_;       // pool that materialises the copy
  std::string fault_pool_name_;           // its name (kCowFaultPoolName)
  std::string fault_params_;              // the source tag NAME
};

/**
 * A block's identity as the WAL records it (#1488): its target, offset and
 * size. Two layouts agree on a block when these match.
 */
struct WalBlockKey {
  clio::run::u32 bdev_major_ = 0;
  clio::run::u32 bdev_minor_ = 0;
  clio::run::u64 target_offset_ = 0;
  clio::run::u64 size_ = 0;
};

/**
 * A blob's identity in the WAL, for helpers that only see its BlobInfo
 * (which does not carry its tag) but must log a record for it.
 */
struct BlobWalKey {
  TagId tag_id_;                          // the blob's tag
  const std::string *blob_name_;          // its name (caller-owned)
};

/**
 * CTE Core Runtime Container
 * Implements target management and tag/blob operations
 */
class Runtime : public clio::run::Container {
public:
  using CreateParams = clio::cte::core::CreateParams; // Required for CLIO_TASK_CC

  Runtime() = default;
  // Virtual destructor performs the same metadata/WAL cleanup as the Destroy()
  // method, so deleting the container on graceful shutdown (PoolManager::
  // DestroyAllContainers) frees this module's runtime-heap state — closing the
  // WAL files and clearing the tag/blob/target maps — instead of leaking it
  // until process exit.
  ~Runtime() override;

  /**
   * Create the container (Method::kCreate)
   * This method both creates and initializes the container
   * Returns TaskResume for coroutine-based async operations
   */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);

  /**
   * Monitor container state (Method::kMonitor)
   */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Register the CTE dashboard page's endpoints (issue #990): the pool index,
   * the target roster, register/unregister-target actions, and the create
   * form. The page ships in this module's viz/ directory. Defined in
   * core_viz.cc.
   */
  void RegisterViz(clio::run::viz::VizServer &viz,
                   const std::string &mod_name) override;

  /**
   * Destroy the container (Method::kDestroy)
   */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);

  /**
   * Register a target (Method::kRegisterTarget)
   * Returns TaskResume for coroutine-based async operations
   */
  clio::run::TaskResume RegisterTarget(clio::run::shared_ptr<RegisterTargetTask> &task);

  /**
   * Unregister a target (Method::kUnregisterTarget)
   */
  clio::run::TaskResume UnregisterTarget(clio::run::shared_ptr<UnregisterTargetTask> &task);

  /**
   * List registered targets (Method::kListTargets)
   */
  clio::run::TaskResume ListTargets(clio::run::shared_ptr<ListTargetsTask> &task);

  /**
   * Update target statistics (Method::kStatTargets)
   */
  clio::run::TaskResume StatTargets(clio::run::shared_ptr<StatTargetsTask> &task);

  /**
   * Get target information (Method::kGetTargetInfo)
   * Returns target score, remaining space, and performance metrics
   */
  clio::run::TaskResume GetTargetInfo(clio::run::shared_ptr<GetTargetInfoTask> &task);

  /**
   * Get or create a tag (Method::kGetOrCreateTag)
   */
  template <typename CreateParamsT = CreateParams>
  clio::run::TaskResume GetOrCreateTag(clio::run::shared_ptr<GetOrCreateTagTask<CreateParamsT>> &task);

  /**
   * Put/Get/Reorganize blob handlers. The real logic lives once in the
   * *Impl<TaskT> member templates; the public handlers (and the POD variants
   * Pod*Blob, Method::kPod*) are thin wrappers. Both the priv::string and
   * fixed_string blob-name types expose .str(), so the impls are agnostic to
   * which task carries them — that is the code-dedup for issue #556.
   */
  template <typename TaskT>
  clio::run::TaskResume PutBlobImpl(clio::run::shared_ptr<TaskT> &task);
  template <typename TaskT>
  clio::run::TaskResume GetBlobImpl(clio::run::shared_ptr<TaskT> &task);
  template <typename TaskT>
  clio::run::TaskResume ReorganizeBlobImpl(clio::run::shared_ptr<TaskT> &task);

  /**
   * Write one replica's bytes for a Put task (issue #886). Called from
   * PutBlobImpl UNDER the blob's write token, for Context::replica_ > 0
   * (replica-targeted put) and for each replica of a kAllReplicas
   * write-through. Lends the replica's block layout to the primary
   * extend/write machinery via a staging BlobInfo (the ReorganizeBlob
   * pattern), then publishes the layout back and logs a kExtendReplica WAL
   * record. error_code uses PutBlob's return-code space (10+x alloc,
   * 20+x write).
   *
   * Score resolution: requested_score >= 0 sets the REPLICA's score (the
   * primary's is untouched); -1 keeps the replica's own score, falling back
   * to fallback_score for a replica this write creates. The write-through
   * loop always passes -1 — an explicit put score is for the primary, not a
   * blanket rescore of every copy. Context::replica_flags_ is OR'd in first,
   * and REPLICA_PERSISTENT tightens the placement's min persistence level.
   */
  template <typename TaskT>
  clio::run::TaskResume WriteReplicaData(clio::run::shared_ptr<TaskT> &task,
                                         BlobInfo &blob_info,
                                         const std::string &blob_name,
                                         TagId tag_id, int replica_idx,
                                         clio::run::u64 offset,
                                         clio::run::u64 size,
                                         float requested_score,
                                         float fallback_score,
                                         clio::run::u32 &error_code);

  /**
   * Migrate one REPLICA's blocks to the tier its new score selects (issue
   * #886) — the replica half of ReorganizeBlobInternal, sharing its
   * read→free→re-place→publish shape and rc space. REPLICA_FIXED makes this
   * a no-op (rc 0); REPLICA_PERSISTENT keeps the re-place off volatile
   * tiers. The primary's blocks, score and mirror are untouched.
   */
  clio::run::TaskResume ReorganizeReplicaInternal(const TagId &tag_id,
                                                  const std::string &blob_name,
                                                  int replica_idx,
                                                  float new_score,
                                                  clio::run::u32 &rc);

  /** True when any of the replica's blocks sit on a target the health
   *  predictor marks failing (the REPLICA_FIXED evacuation override). */
  bool ReplicaBlocksOnFailingTarget(const Replica &rep);

  /**
   * Free a REPLICA_CACHE replica's blocks under capacity pressure (issue
   * #886 cache chimod): write token + reader drain, blocks freed via the
   * staging/FreeAllBlobBlocks path, empty layout published + WAL'd. The
   * slot's metadata (flags, min_score) survives so the next cache write
   * refills it. freed_bytes reports the physical footprint returned.
   */
  /** Blobs FlushMetadata serializes between yields to its worker. */
  static constexpr size_t kSnapshotYieldEvery = 256;
  /**
   * Tag, tag-xattr and name-binding entries FlushMetadata writes between
   * yields (each is a few hundred bytes of copying, no token to take).
   */
  static constexpr size_t kSnapshotCheapYieldEvery = 4096;

  /** A PutBlob slower than this (ms) logs its per-phase times. */
  static constexpr double kSlowPutMs = 2000.0;

  /**
   * Count a blob whose bytes a restore could not bring back (#1163); the
   * total is logged once per restore by LogRestoreLoss.
   * @param bytes the blob's lost bytes
   */
  void NoteRestoreLoss(clio::run::u64 bytes) {
    ++restore_lost_blobs_;
    restore_lost_bytes_ += bytes;
  }

  /**
   * Log the loss counted since the restore began, once, and reset it.
   * @param what the restore path, for the message
   */
  void LogRestoreLoss(const char *what);

  /**
   * Test hook: CLIO_TEST_RESTORE_LOSES=<prefix> makes this restore lose the
   * bytes of every blob whose name starts with it, as when they were in
   * memory or their log records are missing.
   */
  void LoseBlobsForTest();

  clio::run::u64 restore_lost_blobs_ = 0; /**< blobs short after a restore */
  /** A restart could not read all of its metadata, this one or an earlier one
   *  (DamagedFilePath): what is not found here may have been stored. */
  bool store_incomplete_ = false;
  clio::run::u64 restore_lost_bytes_ = 0; /**< their lost bytes */

  /** Score bands a reorganize no-room backoff is tracked per. */
  static constexpr size_t kReorgBands = 10;
  /** How long moves into a band that just found no room fail fast (ms). */
  static constexpr clio::run::u64 kReorgBackoffMs = 1000;
  /** NoteReorgNoRoom: this failure is not the one to log. */
  static constexpr clio::run::u64 kReorgNoLog = ~0ull;
  /** Per-band reorganize no-room state. */
  struct ReorgBandState {
    std::atomic<clio::run::u64> until_ns_{0};   ///< fail fast until then
    std::atomic<clio::run::u64> logged_ns_{0};  ///< last warning
    std::atomic<clio::run::u64> skipped_{0};    ///< fast-failed since then
  };
  ReorgBandState reorg_bands_[kReorgBands];
  /**
   * The backoff band of a target score.
   * @param score reorganize target score (clamped to [0, 1])
   * @return band index in [0, kReorgBands)
   */
  static size_t ReorgBand(float score);
  /**
   * Whether a move to this score should fail without trying: one into the
   * same band found no room under kReorgBackoffMs ago. Counts the skip.
   * @param score the move's target score
   * @return true to leave the blob in place now
   */
  bool ReorgBandBackingOff(float score);
  /**
   * Record that a move to this score found no room: moves into its band fail
   * fast for kReorgBackoffMs.
   * @param score the move's target score
   * @return moves skipped since the last warning when this failure should be
   *         logged, else kReorgNoLog
   */
  clio::run::u64 NoteReorgNoRoom(float score);

  /**
   * Append a full-replacement kExtendBlob WAL record of the blob's layout.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param blob_info the blob (its blocks_ are recorded)
   */
  void LogBlobLayout(const TagId &tag_id, const std::string &blob_name,
                     const BlobInfo &blob_info);

  /**
   * Where a put's block layout starts to differ from the layout before it
   * (#1488): the length of the longest common prefix of the two layouts,
   * comparing each block's target, offset and size.
   * @param before the layout before the put (WalLayoutKeys of it)
   * @param after the blob's blocks now
   * @return index of the first block that changed (after.size() when none)
   */
  static size_t FirstChangedBlock(const std::vector<WalBlockKey> &before,
                                  const clio::run::priv::vector<BlobBlock> &after);

  /**
   * The identity of each block of a layout, for FirstChangedBlock.
   * @param blocks a blob's blocks
   * @return one key per block
   */
  static std::vector<WalBlockKey> WalLayoutKeys(
      const clio::run::priv::vector<BlobBlock> &blocks);

  /**
   * Log the layout a put left (#1488): the blocks from the first one the put
   * changed (kExtendBlobTail), or the whole layout (kExtendBlob) when the
   * first block changed. A small append to a long blob then logs one or two
   * blocks, not all of them.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param blob_info the blob, under its write token
   * @param first index of the first changed block (FirstChangedBlock)
   * @param wall_ns wall-clock ns of the content change (#796)
   */
  void LogPutLayout(const TagId &tag_id, const std::string &blob_name,
                    const BlobInfo &blob_info, size_t first,
                    clio::run::u64 wall_ns);

  /**
   * fsync(2) for one tag on this container (Method::kSyncTag): sync the
   * devices holding the tag's blocks, then the WAL. A core is uniform in
   * durability, so there is nothing to move first; dirty volatile copies
   * are the write-back cache's to flush before it forwards this verb.
   * @param task sync task (see SyncTagTask)
   */
  clio::run::TaskResume SyncTag(clio::run::shared_ptr<SyncTagTask> &task);

  /**
   * List this container's blobs whose names match a pattern, by tag id
   * (Method::kListLocalBlobs). Shadow copies count only while they stand in
   * for a dead owner (ServesBlob).
   * @param task list task
   */
  clio::run::TaskResume ListLocalBlobs(
      clio::run::shared_ptr<ListLocalBlobsTask> &task);

  /**
   * Sync every non-volatile device of this core.
   * @param synced receives how many devices were synced
   * @param rc receives 0, or 1 if any sync failed
   */
  clio::run::TaskResume SyncAllDevices(clio::run::u64 &synced,
                                       clio::run::u32 &rc);

  /**
   * The seq every record below which is already written: read with every
   * WAL shard's appends held.
   * @param shards if not null, receives each WAL4 shard whose newest record
   *        is not yet known durable, with that record's seq
   * @return the cut
   */
  clio::run::u64 TakeCommitCut(std::vector<CommitShardSeq> *shards = nullptr);

  /**
   * End the pause before the next commit round if the devices have stopped
   * taking data: then nothing is gained by making fsyncs wait. Called by
   * every fsync that waits for a round.
   */
  void EndCommitPauseIfQuiet();

  /**
   * A commit round (#1615): take the cut, sync every device, flush the
   * allocation logs, then fsync the WAL shards and write and fsync a commit
   * record naming the cut, all in parallel and off the worker. After a power loss replay keeps exactly the records such a
   * round covered. Group commit: concurrent callers share rounds. A caller is
   * covered by the first round that starts after it arrives (a round
   * already running may have taken its cut before the caller's records),
   * so at most one round runs at a time and one round serves every caller
   * that arrived while the previous one ran.
   * @param synced receives how many devices were synced
   * @param rc receives 0 or kSyncIoRc
   */
  clio::run::TaskResume CommitRound(clio::run::u64 &synced,
                                    clio::run::u32 &rc);

  /**
   * Run one commit round as described at CommitRound, for every caller the
   * group commit gathered (called by the round's leader only).
   * @param synced receives how many devices were synced
   * @param rc receives 0 or kSyncIoRc
   */
  clio::run::TaskResume RunCommitRound(clio::run::u64 &synced,
                                       clio::run::u32 &rc);

  /** The WAL shard fsyncs of one commit round, running on sync_pool_. Shared
   *  with those calls, which can outlive the round's coroutine. */
  struct LogSyncs {
    std::atomic<size_t> left{0};
    std::atomic<bool> ok{true};
  };

  /**
   * Start an fsync of every WAL shard on sync_pool_ (one with nothing new
   * returns once an fsync already running on it has finished).
   * @return their state; done when `left` is 0
   */
  std::shared_ptr<LogSyncs> StartLogSyncs();

  /**
   * A commit round's last step, while the task yields: wait for the WAL shard
   * fsyncs, then write and fsync the commit record.
   * @param cut every WAL record below it gets committed
   * @param tails the shards whose newest record was not known durable
   * @param logs the running fsyncs, started after the cut was taken
   * @param ok OUT true when the shards and the commit record are durable
   */
  clio::run::TaskResume CommitLogs(clio::run::u64 cut,
                                   const std::vector<CommitShardSeq> &tails,
                                   std::shared_ptr<LogSyncs> logs, bool &ok);

  /**
   * Have a step done by every commit round before its commit record is
   * written (#1776). A round whose step fails writes no record.
   * @param step the step (see Container::AddCommitStep)
   */
  void AddCommitStep(
      const std::shared_ptr<clio::run::CommitStep> &step) override;

  /**
   * Do the steps of AddCommitStep(), forgetting closed ones. Blocks.
   * @return whether all of them succeeded
   */
  bool RunCommitSteps();

  /**
   * Make the allocator log of every non-volatile plain-bdev target durable
   * (#1466). Called before every WAL sync: a WAL record names blocks the
   * bdev allocated, so the allocation must be durable no later than the
   * record, or a power-loss restart could hand those blocks out again. With
   * this ordering the bdev's own periodic allocator-log sync is only a
   * safety net and runs rarely (it stalled the tier's data writes).
   * Targets of other modules (safe_bdev: different method ids) keep their
   * own sync loops and are skipped.
   * @param rc OUT 0, or kSyncIoRc if a flush did not complete
   */
  clio::run::TaskResume FlushTargetAllocLogs(clio::run::u32 &rc);

  /**
   * Run a blocking call (fsync, a WAL rewrite) on a helper thread while the
   * task yields its worker, so the worker's other tasks keep running. For
   * rare, long calls only (one thread per call).
   * @param fn the call; its result is returned in ok
   * @param ok OUT what fn returned
   */
  clio::run::TaskResume RunOffWorker(std::function<bool()> fn, bool &ok);

  clio::run::TaskResume ReclaimCacheReplica(const TagId &tag_id,
                                            const std::string &blob_name,
                                            clio::run::u64 &freed_bytes,
                                            clio::run::u32 &rc);

  /** Put blob (Method::kPutBlob) - allocates and writes data to blob. */
  clio::run::TaskResume PutBlob(clio::run::shared_ptr<PutBlobTask> &task);
  /** Get blob (Method::kGetBlob) - reads data from existing blob. */
  clio::run::TaskResume GetBlob(clio::run::shared_ptr<GetBlobTask> &task);
  /** Reorganize single blob (Method::kReorganizeBlob) - update score. */
  clio::run::TaskResume ReorganizeBlob(clio::run::shared_ptr<ReorganizeBlobTask> &task);
  /** List blobs with their placement and access metadata (Method::kListBlobStats).
   *  Read-only; the task's shard_id_/num_shards_ select a hash-partitioned slice. */
  clio::run::TaskResume ListBlobStats(clio::run::shared_ptr<ListBlobStatsTask> &task);
  /** Evict lowest-score blobs off a tier until a byte budget is reclaimed
   *  (Method::kEvict). Dynamic resolves Local; each container reports its own share.
   *  A cluster-wide sweep passes Broadcast explicitly. */
  clio::run::TaskResume Evict(clio::run::shared_ptr<EvictTask> &task);
  clio::run::TaskResume MultiPutBlob(
      clio::run::shared_ptr<MultiPutBlobTask> &task);
  /** Record that a node holds a cached/replicated copy of a blob
   *  (Method::kRegisterReplicaContainer, issue #886 coherence). */
  clio::run::TaskResume RegisterReplicaContainer(
      clio::run::shared_ptr<RegisterReplicaContainerTask> &task);

  /**
   * Rescore-and-move one blob without spawning a ReorganizeBlobTask (issue
   * #738). This is the body the ReorganizeBlob task handler runs for each
   * blob, so every score path shares one movement mechanism. Applies the configured
   * score_difference_threshold (small deltas are a successful no-op).
   * @param tag_id Owning tag
   * @param blob_name Blob to rescore
   * @param new_score Target score in [0, 1]
   * @param rc Output: 0 on success/skip, non-zero error code otherwise
   */
  clio::run::TaskResume ReorganizeBlobInternal(const TagId &tag_id,
                                               const std::string &blob_name,
                                               float new_score,
                                               clio::run::u32 &rc);

  /** Fully-POD, GPU-compatible blob handlers (issue #556). Thin wrappers over
   *  the *Impl<TaskT> templates above. */
  clio::run::TaskResume PodPutBlob(clio::run::shared_ptr<PodPutBlobTask> &task);
  clio::run::TaskResume PodGetBlob(clio::run::shared_ptr<PodGetBlobTask> &task);

  /**
   * Copy between device and host memory from a coroutine: a synchronous
   * copy on the calling thread's own GPU queue (see the definition for why
   * the yielding form lost). A host-to-host pair is a plain memcpy. Used by
   * the bounce copies on the remote-owner put and get paths.
   * @param dst Destination (device or host)
   * @param src Source (device or host)
   * @param n Bytes to copy
   */
  clio::run::TaskResume CoDeviceCopy(void *dst, const void *src, size_t n);

  /** In-process blob lookup for the zero-copy device-tier mapping. */
  std::shared_ptr<BlobInfo> LocateBlobShared(const std::string &key);
  clio::run::TaskResume PodReorganizeBlob(
      clio::run::shared_ptr<PodReorganizeBlobTask> &task);

  /** Batched POD paging (one scheduled task carries up to kPodMultiMax page
   *  requests). Each record runs as a nested scalar call on this fiber, so the
   *  batch amortizes task machinery without changing per-page semantics. */
  clio::run::TaskResume PodMultiPutBlob(
      clio::run::shared_ptr<PodMultiPutBlobTask> &task);
  clio::run::TaskResume PodMultiGetBlob(
      clio::run::shared_ptr<PodMultiGetBlobTask> &task);
  clio::run::TaskResume PodMultiScore(
      clio::run::shared_ptr<PodMultiScoreTask> &task);

  /**
   * Delete blob operation - removes blob and decrements tag size
   * Returns TaskResume for coroutine-based async operations
   */
  clio::run::TaskResume DelBlob(clio::run::shared_ptr<DelBlobTask> &task);

  /**
   * Truncate blob (Method::kTruncateBlob) - resize a blob to an exact logical
   * size (grow/shrink) via the shared ResizeBlob helper.
   */
  clio::run::TaskResume TruncateBlob(clio::run::shared_ptr<TruncateBlobTask> &task);

  /**
   * Rename tag (Method::kRenameTag) - change one of a tag's names, keeping
   * its TagId (and all blobs). Runs on the old name's owner; the batched
   * form is UpdateTagNames kRename.
   */
  clio::run::TaskResume RenameTag(clio::run::shared_ptr<RenameTagTask> &task);

  /**
   * GetOrCreateTagAlias (Method::kGetOrCreateTagAlias) - bind an extra name to
   * an existing tag's id (hard link at the tag level). If the alias is
   * already bound, returns the tag it names. Batched form: UpdateTagNames
   * kAddName.
   */
  clio::run::TaskResume GetOrCreateTagAlias(
      clio::run::shared_ptr<GetOrCreateTagAliasTask> &task);

  /**
   * Delete a tag, by name (on the name's owner) or by id (on its home). A
   * name that is not the tag's last (an alias, or with posix_unlink_ any
   * name while another is left) is only unbound. Otherwise every name is
   * unbound and every container drops its share (MultiDelTag broadcast).
   */
  clio::run::TaskResume DelTag(clio::run::shared_ptr<DelTagTask> &task);

  /**
   * WAL-log the FULL current name identity (canonical name + every alias)
   * of `info` (issue: renames/hard links lost on crash). Call after ANY
   * mutation of TagInfo::tag_name_/aliases_ -- RenameTag, a new
   * GetOrCreateTagAlias bind, DelTag's alias-unlink, and DelTag's
   * promote-alias-to-canonical. No-op when the WAL is not configured.
   * @param tag_id the tag whose identity changed
   * @param info the tag's CURRENT (post-mutation) TagInfo
   */
  void LogTagIdentity(const TagId &tag_id, const TagInfo &info);

  // ---- flat tag names (UpdateTagNames; see TagNameOp) ----
  /** Serializes this container's name steps (no suspension inside). */
  std::mutex tag_names_mu_;
  /**
   * Apply one per-container name step (kBind ... kHomeNames) to this
   * container's binding table / tag name lists. Caller holds tag_names_mu_.
   * A versioned step older than the newest change of its name applied here
   * is dropped (answered kTnOk, nothing changed); see kNameVerNone.
   * @param r the step
   * @return its result record (op_ = TagNameResult)
   */
  TagNameOpRec ApplyNameStep(const TagNameOpRec &r);
  /**
   * ApplyNameStep for a name owner's steps (kBind, kUnbind, kLookup).
   * @param r the step
   * @return its result record
   */
  TagNameOpRec ApplyBindStep(const TagNameOpRec &r);
  /**
   * ApplyNameStep for a tag home's steps (kHomeAdd ... kHomeNames).
   * @param r the step
   * @return its result record
   */
  TagNameOpRec ApplyHomeStep(const TagNameOpRec &r);

  /** The newest versioned change of one name applied here (#1519). */
  struct NameVersion {
    clio::run::u64 ver_ = 0;    ///< its version (see kNameVerNone)
    clio::run::u64 at_ms_ = 0;  ///< steady ms it was applied (or restored)
  };
  /**
   * Per-name versions this container applied, a removed name's included
   * (its tombstone), under tag_names_mu_. An entry is dropped once it is
   * kNameVersionTtlMs old, so the map holds at most the versioned changes
   * of the last TTL: a change delayed longer than that (a holder down for
   * longer) is no longer ordered against the ones before it.
   */
  std::unordered_map<std::string, NameVersion> name_vers_;
  /** Steady ms of the last SweepNameVersions pass. */
  clio::run::u64 name_vers_swept_ms_ = 0;
  /** How long a name's version is kept after its last change (ms). */
  static constexpr clio::run::u64 kNameVersionTtlMs = 600000;
  /** How often SweepNameVersions drops expired versions (ms). */
  static constexpr clio::run::u64 kNameVersionSweepMs = 10000;
  /**
   * Whether a step on `name` carrying version `ver` is older than the
   * newest change of the name applied here. When it is not and `ver` is a
   * real version (>= 2), records it (and WAL-logs it) as the newest.
   * Caller holds tag_names_mu_.
   * @param name the name the step changes
   * @param ver the step's version (kNameVerNone: never stale)
   * @return true to drop the step
   */
  bool NameStepStale(const std::string &name, clio::run::u64 ver);
  /**
   * Drop the versions older than kNameVersionTtlMs, at most once every
   * kNameVersionSweepMs. Caller holds tag_names_mu_.
   * @param now_ms the steady clock (ms)
   */
  void SweepNameVersions(clio::run::u64 now_ms);
  /**
   * WAL-log a name's newest applied version (TxnType::kNameVersion).
   * @param name the name
   * @param ver its version
   */
  void LogNameVersion(const std::string &name, clio::run::u64 ver);
  /**
   * Restore a name's version from the WAL or a snapshot (keeps the newer
   * of it and what is held; restarts its TTL). Takes tag_names_mu_.
   * @param name the name
   * @param ver its version
   */
  void RestoreNameVersion(const std::string &name, clio::run::u64 ver);
  /**
   * Send per-container steps to the containers that hold their state: the
   * local group is applied inline, each remote group goes as one task.
   * @param steps steps, in the order each container must apply its own
   * @param results receives one result per step, in input order
   */
  clio::run::TaskResume SendNameSteps(std::vector<TagNameOpRec> steps,
                                      std::vector<TagNameOpRec> *results);
  /**
   * Run a batch of name ops: caller ops (kAddName/kRemoveName/kRename) are
   * expanded into their steps, steps are sent as they are. One round trip to
   * each container, plus a second only to undo a step that lost a race.
   * @param ops the batch
   * @param results receives one result per op, in input order
   */
  clio::run::TaskResume RunNameOps(std::vector<TagNameOpRec> ops,
                                   std::vector<TagNameOpRec> *results);
  /** Restored name lists not yet checked against owners/homes. */
  bool names_migration_pending_ = false;
  /**
   * After a restore: bind every flat name of the restored name lists that
   * no binding names yet (a metadata log from before names had their own
   * records binds nothing), so existing tags keep their ids from the first
   * request on. Names this container does not own are dropped later by
   * MigrateRestoredNames. No WAL records; sets names_migration_pending_.
   */
  void BindRestoredNames();
  /**
   * Once every container is up (first StatTargets tick, retried until it
   * succeeds): make each restored name list agree with the flat layout --
   * drop old hierarchical "$tagid{..}" and "/" names, bind every name on
   * its owner, keep local bindings only for names owned here, and move a
   * list whose home is another container to that home.
   */
  clio::run::TaskResume MigrateRestoredNames();
  /** True when DirectHash(h) lands on this container. */
  bool OwnsHash(clio::run::u32 h);
  /** Bind name -> id here (owner side): table, search index, WAL. */
  void BindNameLocal(const std::string &name, const TagId &id);
  /** Drop name's binding here if it names id (owner side). */
  bool UnbindNameLocal(const std::string &name, const TagId &id);
  /**
   * Delete this container's share of a tag: its blobs, TagInfo and xattrs
   * (MultiDelTag; DelTag broadcasts it). Names are not touched.
   * @param tag_id the tag
   * @param found set true when this container held anything of it
   */
  clio::run::TaskResume DelTagShare(TagId tag_id, bool *found);

  /**
   * True when any copy-on-write link exists on this container. One relaxed
   * atomic load: the only cost a write pays when no lazy copy exists.
   * @return true if at least one source->copy link is registered here
   */
  bool CowActive() const {
    return cow_link_count_.load(std::memory_order_acquire) != 0;
  }
  /**
   * Snapshot of the lazy copies registered on `source` here.
   * @param source the source tag
   * @return the copies (empty when none); a copy, so no lock is held after
   */
  std::vector<CowCopyLink> CowCopiesOf(const TagId &source);
  /**
   * Record a lazy copy on `source`, or replace the entry for the same copy
   * tag (a re-registered copy is one link, not two).
   * @param source the source tag
   * @param link   the copy and how to materialise it
   */
  void CowAddLink(const TagId &source, const CowCopyLink &link);
  /**
   * Forget every link involving `tag`: links FROM it (it is a source being
   * deleted) and links TO it (it is a copy being deleted). Local only.
   * @param tag the tag being deleted here
   */
  void CowForgetTag(const TagId &tag);
  /**
   * Before a write or delete mutates `blob_name` of `source`, make every
   * registered copy that lacks the blob hold its PRE-WRITE bytes. Must run
   * under the blob's write token; a copy that holds the blob is untouched.
   * @param source    the source tag whose blob is about to change
   * @param blob_name the blob
   * @param rc        set to 0, or the first materialisation error (the
   *                  mutation must then not proceed)
   */
  clio::run::TaskResume CowMaterializeBlob(const TagId &source,
                                           const std::string &blob_name,
                                           clio::run::u32 *rc);
  /**
   * Materialise one blob into one lazy copy if the copy lacks it: probe the
   * copy, then dispatch a materialise-only fault to the copy's fault pool.
   * @param link      the copy and its fault handler
   * @param blob_name the blob
   * @param rc        set to 0 on success, else the failing code
   */
  clio::run::TaskResume CowMaterializeCopy(const CowCopyLink &link,
                                           const std::string &blob_name,
                                           clio::run::u32 *rc);
  /**
   * Name owner side of a copy registration: resolve the source tag and
   * broadcast the link (CowLinkTask) to every container of this pool.
   * @param copy_tag       the lazy copy's id
   * @param fault_pool_id  the copy's fault pool
   * @param fault_pool_name its name
   * @param fault_params   the source tag NAME
   * @param rc             set to 0 once every container has the link
   */
  clio::run::TaskResume CowRegisterCopy(const TagId &copy_tag,
                                        const clio::run::PoolId &fault_pool_id,
                                        const std::string &fault_pool_name,
                                        const std::string &fault_params,
                                        clio::run::u32 *rc);
  /**
   * kCowLink handler: apply one link locally (copy-on-write entry and the
   * copy's fault registration). Never re-broadcasts.
   * @param task the broadcast link task
   */
  clio::run::TaskResume CowLink(clio::run::shared_ptr<CowLinkTask> &task);
  /** Replace `id`'s TagInfo with a copy edited by `edit` (readers stay safe). */
  void EditTagInfo(const TagId &id, const std::function<void(TagInfo &)> &edit);

  /**
   * GetTagName (Method::kGetTagName) - a tag's canonical name, answered by
   * the tag's home (which holds its name list).
   */
  clio::run::TaskResume GetTagName(clio::run::shared_ptr<GetTagNameTask> &task);

  /**
   * TagXattr (Method::kTagXattr) - one set / get / delete / list on a tag's
   * xattr section, held by the container the task reached (core_tag_xattr.cc).
   * @param task the TagXattrTask; return_code_ 0 or a kTagXattr*Rc
   */
  clio::run::TaskResume TagXattr(clio::run::shared_ptr<TagXattrTask> &task);

  /**
   * SetDurability (Method::kSetDurability) - switch this core between
   * volatile and persistent. To persistent: refused with
   * kCteVolatileTargetRc while a volatile target is registered; else the
   * WAL shards open and a full metadata snapshot is written so the state
   * built while volatile is durable. To volatile: the WAL shards close.
   * @param task the SetDurabilityTask; previous_ receives the old class
   */
  clio::run::TaskResume SetDurability(
      clio::run::shared_ptr<SetDurabilityTask> &task);

  /**
   * Get tag size operation - returns total size of all blobs in tag
   */
  clio::run::TaskResume GetTagSize(clio::run::shared_ptr<GetTagSizeTask> &task);

  /**
   * Get max (total) capacity — sum of max_capacity_ over targets registered on
   * this node. Broadcast to sum across the cluster (AggregateOut adds replicas).
   */
  clio::run::TaskResume GetCapacity(clio::run::shared_ptr<GetCapacityTask> &task);

  /**
   * GetNumAliases (Method::kGetNumAliases) - number of extra names (tag-level
   * hard links) bound to a tag, by name or id. Excludes the canonical name, so
   * the POSIX link count is num_aliases_ + 1. Answered from the tag's home.
   */
  clio::run::TaskResume GetNumAliases(clio::run::shared_ptr<GetNumAliasesTask> &task);

  /**
   * UpdateTagNames (Method::kUpdateTagNames) - the batched name verb: runs
   * caller ops across the containers that hold their state (RunNameOps) and
   * applies per-container steps sent here by another container.
   */
  clio::run::TaskResume UpdateTagNames(
      clio::run::shared_ptr<UpdateTagNamesTask> &task);

  /**
   * Schedule a task by resolving Dynamic pool queries.
   *
   * A Dynamic query is resolved by HASHING the task key to its owner container,
   * or LOCALLY for per-container scans and answers. It is never resolved to
   * Broadcast. A caller that wants the cluster-wide view passes Broadcast()
   * explicitly.
   */
  clio::run::PoolQuery ScheduleTask(const clio::run::shared_ptr<clio::run::Task> &task) override;

  // Pure virtual methods - implementations are in autogen/core_lib_exec.cc
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;

  /**
   * Override GetTaskStats so PutBlob / GetBlob report their actual byte
   * payload size (size_) for routing. Otherwise the scheduler buckets
   * every blob op as "metadata" and lands them on the scheduler worker,
   * making large blob transfers compete with latency-sensitive admin
   * traffic instead of going to dedicated I/O workers. Every other core
   * method returns an explicit estimate too (core_task_stats.h).
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(const clio::run::Task *task) const override;

  /**
   * Worker-local batching policy (issue #820).
   *
   * PutBlob/GetBlob tasks aimed at the SAME blob are parked together and then
   * collapsed into one vectored task per blob. This is the whole point of the
   * feature: the filesystem stores each 1 MiB page as one blob, so a sequential
   * 4 KiB workload sends 256 tasks at one page-blob and every one of them has to
   * take that blob's #680 write token across its entire body. Merged, they cost
   * one token acquire and one bdev pass.
   */
  bool BuildBatch(clio::run::u32 method,
                  const clio::run::shared_ptr<clio::run::Task> &task,
                  clio::run::BatchGroups &groups) override;
  void SmashBatch(clio::run::BatchGroups &groups,
                  clio::run::BatchSink &sink) override;

  // Container virtual method implementations (defined in autogen/core_lib_exec.cc)
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task_ptr,
                                        bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                 const clio::run::shared_ptr<clio::run::Task>& replica_task) override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(clio::run::u32 method,
                                               clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

private:
  // Queue ID constants (REQUIRED: Use semantic names, not raw integers)
  static const clio::run::QueueId kTargetManagementQueue = 0;
  static const clio::run::QueueId kTagManagementQueue = 1;
  static const clio::run::QueueId kBlobOperationsQueue = 2;
  static const clio::run::QueueId kStatsQueue = 3;

  // Client for this ChiMod
  Client client_;

  // Target management data structures.
  //
  // Two parallel structures, kept in sync under target_lock_:
  //   - registered_targets_: hash map for O(1) lookup by PoolId
  //   - target_list_:        contiguous vector for O(N_live) iteration
  //                          (avoids scanning the map's empty slots; size()
  //                          returns exact live count)
  // The DPE consumes std::vector<TargetInfo>, so ExtendBlob hands it
  // target_list_ directly with no materialization step.
  ctp::priv::unordered_map_ll<clio::run::PoolId, TargetInfo> registered_targets_;
  std::vector<TargetInfo> target_list_;
  ctp::priv::unordered_map_ll<std::string, clio::run::PoolId>
      target_name_to_id_; // reverse lookup: target_name -> target_id
  /**
   * Set once Create has finished registering this container's storage
   * targets, whether or not every registration succeeded. The container is
   * reachable before Create runs (PoolManager registers it first), so a
   * remote put can arrive while target_list_ is still empty; ExtendBlob waits
   * on this flag, bounded, instead of refusing that put (rc 11 to the
   * client, fatal on the GPU flush path).
   */
  std::atomic<bool> targets_ready_{false};

  // Tag management data structures (using ctp::priv::unordered_map_ll for thread-safe
  // concurrent access)
  ctp::priv::unordered_map_ll<std::string, TagId>
      tag_name_to_id_;                                   // tag_name -> tag_id
  ctp::priv::unordered_map_ll<TagId, std::shared_ptr<TagInfo>> tag_id_to_info_; // tag_id -> TagInfo

  // Copy-on-write links (lazy checkpoints): source tag -> an IMMUTABLE snapshot
  // of the copies that must hold a blob's pre-write bytes before a write or
  // delete lands on it here. Readers take a handle; writers serialise on
  // cow_mutex_ (never held across a co_await) and replace the snapshot.
  // cow_link_count_ is the total number of links: a write checks it with one
  // atomic load, so a container with no links takes no lock at all.
  std::mutex cow_mutex_;
  ctp::priv::unordered_map_ll<TagId, std::shared_ptr<const std::vector<CowCopyLink>>>
      cow_links_;
  std::atomic<clio::run::u32> cow_link_count_{0};

  // MAKE-ROOM GATE (#1459). A put that cannot be placed asks Evict to free
  // droppable bytes, and Evict scans every blob in tag_blob_name_to_info_.
  // When this container holds no droppable blobs that scan frees nothing,
  // and a full tier then paid it on EVERY failed put -- several at once --
  // holding the map lock across the scan. These let a failed put skip the
  // scan while nothing has become droppable since the last empty one.
  /** Bumped whenever a blob becomes droppable (put flag, restore, replay). */
  std::atomic<clio::run::u64> droppable_gen_{1};
  /** droppable_gen_ when a make-room evict last freed nothing (0: never). */
  std::atomic<clio::run::u64> no_droppable_gen_{0};
  /** Steady-clock ns of that empty evict, to re-check now and then. */
  std::atomic<clio::run::u64> no_droppable_ns_{0};
  /** One make-room evict per container at a time; others skip theirs. */
  std::atomic<bool> make_room_busy_{false};
  ctp::priv::unordered_map_ll<std::string, std::shared_ptr<BlobInfo>>
      tag_blob_name_to_info_; // "tag_id.blob_name" -> BlobInfo

  // Per-tag index over tag_blob_name_to_info_: which blob names this
  // container holds for each tag. DelTag used to find a tag's blobs by
  // scanning EVERY blob here (and every tag, for descendants), so deleting
  // N files cost O(N x total blobs) -- 10k unlinks stalled the node for
  // tens of seconds. Striped by tag to keep the blob create path uncontended.
  // Every insert/erase of tag_blob_name_to_info_ goes through
  // BlobIndexAdd / BlobIndexErase.
  struct BlobIndexStripe {
    std::mutex mu_;
    std::unordered_map<TagId, std::unordered_set<std::string>> tags_;
  };
  static constexpr size_t kBlobIndexStripes = 64;
  std::array<BlobIndexStripe, kBlobIndexStripes> blob_index_;

  /**
   * Record that this container holds blob `composite_key`.
   * @param composite_key "major.minor.blob_name"
   */
  void BlobIndexAdd(const std::string &composite_key);
  /**
   * Forget blob `composite_key`.
   * @param composite_key "major.minor.blob_name"
   */
  void BlobIndexErase(const std::string &composite_key);
  /**
   * Blob names this container holds for `tag`.
   * @param tag tag id
   * @return names (possibly empty)
   */
  std::vector<std::string> BlobIndexNames(const TagId &tag);
  /**
   * @param tag the tag
   * @return true when this container holds a blob of the tag
   */
  bool BlobIndexHas(const TagId &tag);
  /**
   * Tags whose absolute name matches `tag_regex` (#1336): the matcher shared
   * by TagQuery and BlobQuery. Anchored literals resolve by hash; other
   * patterns go through tag_search_.
   * @param tag_regex ECMAScript regex over absolute tag names
   * @return (absolute name, tag id) pairs, unbounded
   */
  std::vector<std::pair<std::string, TagId>> MatchTags(
      const std::string &tag_regex);
  /** Drop the whole index (container reset). */
  void BlobIndexClear();

  // Secondary search index: absolute resolved tag name -> tag id. Lets TagQuery
  // answer regex queries via a trigram prefilter instead of scanning every tag
  // (#598). Maintained in lockstep with tag_name_to_id_/tag_id_to_info_ under
  // tag_map_lock_ (created in GetOrAssignTagId, removed in DelTag, moved in
  // RenameTag, rebuilt after WAL/metadata restore).
  ctp::search::RegexSearchEngine<TagId> tag_search_;

  /**
   * Project a BlobInfo into a ShmBlobRecord (GetResidency's direct-readable
   * test).
   * @param info the blob
   * @param out receives the record
   * @return false when the blob cannot be represented
   */
  bool BuildShmBlobRecord(const BlobInfo &info, ShmBlobRecord *out);

  /**
   * Log a read served from a non-primary copy (CLIO_TRACE_COPY_READS=1):
   * the copy index and the extents it read (#1131 diagnosis).
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param replica_sel the copy served (> 0: a replica slot)
   * @param blocks that copy's block list
   * @param offset read offset
   * @param size read length
   * @param declared_size the copy's declared size
   */
  void TraceCopyRead(const TagId &tag_id, const std::string &blob_name,
                     int replica_sel,
                     const clio::run::priv::vector<BlobBlock> &blocks,
                     clio::run::u64 offset, clio::run::u64 size,
                     size_t declared_size);

  // Atomic counters for thread-safe ID generation
  std::atomic<clio::run::u32>
      next_tag_id_minor_; // Minor counter for TagId UniqueId generation

  // Map sizes for data structures (must be large enough for expected entries)
  // Initial bucket count only; the maps grow (rehash) as entries are added.
  // Kept small so for_each() (which scans every bucket) stays O(entries) rather
  // than O(1M): the old 1M/100K pre-size made every full-map scan visit a
  // million empty buckets, which is what made metadata-heavy workloads (e.g.
  // generic/089) crawl to a timeout (issue #680).
  static const size_t kBlobMapSize = 100;
  static const size_t kTagMapSize = 100;

  // Synchronization primitives for thread-safe access to data structures
  // Single lock per data structure ensures all operations synchronize correctly
  clio::run::CoRwLock target_lock_;  // For registered_targets_ + target_name_to_id_
  // tag_map_lock_ and blob_map_lock_ removed: the tag/blob maps are self-locking
  // unordered_map_ll and tag_search_ is now internally synchronized, so the outer
  // coroutine locks were redundant and deadlock-prone (issue #680). Values are
  // std::shared_ptr, so a concurrent erase just drops the map's reference while
  // any in-flight handle keeps the object alive -- no use-after-free.
  // Use a set of locks based on maximum number of lanes for better concurrency
  static const size_t kMaxLocks =
      64; // Maximum number of locks (matches max lanes)
  std::vector<std::unique_ptr<clio::run::CoRwLock>>
      target_locks_; // For registered_targets_ (DEPRECATED - use target_lock_)
  std::vector<std::unique_ptr<clio::run::CoRwLock>>
      tag_locks_; // For tag management structures (DEPRECATED - use tag_map_lock_ / blob_map_lock_)

  // Storage configuration (parsed from config file)
  std::vector<StorageDeviceConfig> storage_devices_;

  // CTE configuration (replaces ConfigManager singleton)
  Config config_;

  // Durability class: resolved from config_ in Create (ApplyDurability),
  // changed at runtime by SetDurability. Atomic: every worker reads it.
  std::atomic<CoreDurability> durability_class_{CoreDurability::kVolatile};

 public:
  /** Whether this core is volatile (no WAL, empty after every start). */
  bool IsVolatileCore() const {
    return durability_class_.load(std::memory_order_acquire) ==
           CoreDurability::kVolatile;
  }

 private:
  /**
   * Resolve the durability class from config_ (Config::ResolveDurability)
   * and apply what it implies. A volatile core keeps its WAL shards closed
   * (records are dropped) and treats a restart as a fresh start.
   * @return true on success; false (logged) for an unknown durability value
   */
  bool ApplyDurability();

 public:
  /**
   * Fill the OUT params of a get-or-create that found this pool already
   * existing (Container::FillExistingCreate): the shm cache keys, so every
   * client of an existing pool can connect, not only the one that created it.
   * @param create_task the CTE CreateTask
   */
  void FillExistingCreate(clio::run::Task *create_task) override;

 private:
  /**
   * Serialize this pool's OUT CreateParams (config and shm cache keys) into
   * a create task's chimod_params_, where the client's Wait() reads them.
   * @param create_task the create task
   */
  void WriteCreateOut(clio::run::admin::CreatePoolFields *create_task);

  /**
   * Keys of the shm cache module that fronts this pool on this node: the
   * cache whose chain of next pools (Container::GetNextPool) ends at this
   * pool. Found through the metadata directory where every cache publishes
   * its wtc::Locator; a destroyed cache clears its Locator's ready flag. When
   * several live caches front this pool, the newest registration wins.
   * @return the keys, all zero when no cache fronts this pool
   */
  ShmCacheKeys FindFrontCache() const;

  /**
   * Durability label of a target being registered: the task's
   * persistence_level_ when given (>= 0), else the core's storage config
   * entry for the target, else volatile.
   * @param task the RegisterTargetTask
   * @return the bdev's persistence level
   */
  clio::run::bdev::PersistenceLevel RegisteringTargetLevel(
      RegisterTargetTask &task);

  /**
   * Apply the durability rule to one bdev registration: a volatile bdev in
   * a persistent core is refused; a persistent bdev in a volatile core is
   * accepted with a warning.
   * @param target_name the target being registered
   * @param level its durability label
   * @return 0 to proceed, or kCteVolatileTargetRc
   */
  clio::run::u32 CheckTargetDurability(const std::string &target_name,
                                       clio::run::bdev::PersistenceLevel level);

  /**
   * @return true when any registered target is volatile. The caller holds
   *         target_lock_ (SetDurability holds it for writing).
   */
  bool HasVolatileTarget();

  /** Open every WAL shard (the core is becoming persistent). */
  void ActivateWal();

  /** Close every WAL shard; later records are dropped (now volatile). */
  void DeactivateWal();

  // Cached Data Placement Engine — built once from config_ in Create() so
  // ExtendBlob does not allocate a fresh DPE on every PutBlob.
  std::unique_ptr<DataPlacementEngine> dpe_;

  // Restart flag: set by Restart() before calling Init()/Create()
  bool is_restart_ = false;

  // After a restart: blobs whose cached copies have been dropped on every
  // node since (InvalidateCachedCopies). A restarted owner lost its copy
  // registrations, but the copies on other nodes survived it.
  std::mutex regs_reset_mu_;
  std::unordered_set<std::string> regs_reset_;

  // Cache invalidations that could not be delivered (the node was
  // unreachable): node -> (tag, blob). A partitioned node is alive and keeps
  // its cache, so dropping them left it serving stale copies after the
  // split healed. StatTargets resends them once the node answers again.
  std::mutex pending_inval_mu_;
  std::unordered_map<clio::run::u64,
                     std::unordered_map<std::string,
                                        std::pair<TagId, std::string>>>
      pending_inval_;
  void NotePendingInval(clio::run::u64 node, const TagId &tag_id,
                        const std::string &blob_name);
  clio::run::TaskResume RetryPendingInvals();

  // Write-Ahead Transaction Logs (per-worker)
  std::vector<std::unique_ptr<TransactionLog>> blob_txn_logs_;
  std::vector<std::unique_ptr<TransactionLog>> tag_txn_logs_;

  // ---- tag xattr sections (core_tag_xattr.cc) ----
  /** Every tag's xattr section held here: packed tag id -> key -> value. */
  std::unordered_map<clio::run::u64, std::map<std::string, std::string>>
      tag_xattrs_;
  /** Guards tag_xattrs_; a change is applied and WAL-logged under it. */
  std::mutex tag_xattr_mu_;
  /** FlushMetadata snapshot entry type of one tag's xattr section. */
  static constexpr uint8_t kSnapTagXattrEntry = 7;
  /** Snapshot entry: one name binding this container holds, [name][TagId]. */
  static constexpr uint8_t kSnapNameBindEntry = 8;
  /** Snapshot entry: one name version (#1519), [name][u64 version]. */
  static constexpr uint8_t kSnapNameVersionEntry = 9;
  /** Snapshot entry, the last one (#1646): [u64 seq]. Every WAL record
   *  below the seq is in the snapshot, so replay skips it on any shard.
   *  Written only when the snapshot holds every such record (no blob was
   *  skipped mid-write). An older build stops reading at it, having read
   *  everything before it. */
  static constexpr uint8_t kSnapCoveredSeqEntry = 10;
  /** Snapshot entry that states the format's version, [u32 version][u32
   *  ~version]. A build that changes the snapshot (a new entry type too) must
   *  write it first, with a version above kSnapVersion. This build reads it
   *  and does not write it: older builds stop at an entry they do not know,
   *  and could then read nothing of a snapshot that begins with it. */
  static constexpr uint8_t kSnapVersionEntry = 11;
  /** Snapshot version this build reads and writes. */
  static constexpr clio::run::u32 kSnapVersion = 1;
  /**
   * The container a Dynamic TagXattrTask goes to: the hash of its tag id.
   * @param tag_id the tag
   * @return a DirectHash query
   */
  static clio::run::PoolQuery TagXattrOwner(const TagId &tag_id);
  /**
   * Apply one TagXattrTask to tag_xattrs_ and log the change.
   * @param t the task (keys_, value_ and found_ receive the results)
   * @return 0 or a kTagXattr*Rc
   */
  clio::run::u32 RunTagXattr(TagXattrTask &t);
  /**
   * Whether this container changed a key in place of its owner
   * (kTagXattrStandIn) and the owner has not replaced it since. Caller holds
   * tag_xattr_mu_, as for the *Locked functions below.
   * @param tag_id the tag
   * @param key the key (empty = any key of the tag)
   */
  bool StandInMarkedLocked(const TagId &tag_id, const std::string &key) const;
  /**
   * Store one key in memory and in the WAL.
   * @param tag_id the tag
   * @param key the key
   * @param value the value
   */
  void PutTagXattrLocked(const TagId &tag_id, const std::string &key,
                         const std::string &value);
  /**
   * Remove one key from memory and log that.
   * @param tag_id the tag
   * @param key the key (empty = every key, marks included)
   * @return whether there was anything to remove
   */
  bool DropTagXattrLocked(const TagId &tag_id, const std::string &key);
  /**
   * kTagXattrSet.
   * @param tag_id the tag
   * @param key the key
   * @param value the value
   * @param flags kTagXattrCreate / Replace / StandIn / Copy
   * @return 0 or a kTagXattr*Rc
   */
  clio::run::u32 SetTagXattrLocked(const TagId &tag_id, const std::string &key,
                                   const std::string &value,
                                   clio::run::u32 flags);
  /**
   * kTagXattrDel.
   * @param tag_id the tag
   * @param key the key (empty = every key)
   * @param flags kTagXattrMustExist / StandIn / Copy
   * @return 0 or a kTagXattr*Rc
   */
  clio::run::u32 DelTagXattrLocked(const TagId &tag_id, const std::string &key,
                                   clio::run::u32 flags);
  /**
   * kTagXattrCatchUp.
   * @param t the task
   * @param key its key (empty, with kTagXattrAbsent = every key)
   * @return 0, or kTagXattrChangedHereRc with nothing changed
   */
  clio::run::u32 CatchUpTagXattrLocked(TagXattrTask &t, const std::string &key);
  /**
   * Append one xattr change to this worker's tag WAL shard (no-op without a
   * WAL).
   * @param type kSetTagXattr or kDelTagXattr
   * @param tag_id the tag
   * @param key the key (empty with kDelTagXattr = every key)
   * @param value the value (kSetTagXattr only)
   */
  void LogTagXattr(TxnType type, const TagId &tag_id, const std::string &key,
                   const std::string &value);
  /**
   * Drop a tag's whole xattr section from memory (DelTag; the kDelTag
   * record does the same on replay). Only kTagGoneKey stays.
   * @param tag_id the deleted tag
   */
  void EraseTagXattrs(const TagId &tag_id);
  /**
   * Whether a tag has a non-empty xattr section.
   * @param tag_id the tag
   * @return true if at least one key is set
   */
  bool HasTagXattrs(const TagId &tag_id);
  /**
   * Whether a tag's blobs were marked as deleted (kTagGoneKey).
   * @param tag_id the tag
   * @return true if the mark is set on this container
   */
  bool IsTagGone(const TagId &tag_id);
  /**
   * Write every xattr section to a FlushMetadata snapshot, one
   * kSnapTagXattrEntry record per tag. Sections are copied a batch at a time
   * under tag_xattr_mu_ and written outside it, yielding to the worker
   * between batches: one copy of every section held the mutex -- and so
   * every TagXattr (a filesystem's inode stores) -- for the whole copy.
   * Every record logged before the caller read snapshot_seq is in its
   * section when that section is copied; later records stay in the WAL.
   * @param ofs the snapshot being written
   * @param count OUT number of sections written
   */
  clio::run::TaskResume WriteTagXattrSnapshot(std::ofstream &ofs,
                                              size_t &count);
  /**
   * Write the tag (kind 5), tag-xattr (kind 7, WriteTagXattrSnapshot) and
   * name-binding (kind 8) entries of a FlushMetadata snapshot, in that order. Entries are copied under a shared scan of each
   * map and written outside it, yielding to the worker every
   * kSnapshotCheapYieldEvery entries: writing them inside an exclusive
   * for_each held each map's write lock -- every tag lookup of the
   * container -- for the whole pass (over a second with ~10^5 tags).
   * @param ofs the snapshot being written
   * @param count OUT number of entries written
   */
  clio::run::TaskResume WriteTagSnapshot(std::ofstream &ofs, size_t &count);
  /**
   * Write every blob's entries of a FlushMetadata snapshot, each blob under
   * its write token.
   * @param ofs the snapshot being written
   * @param count number of entries written is added to it
   * @param complete OUT false if some blob stayed busy: what was written
   *        must not be published (#1673)
   */
  clio::run::TaskResume WriteBlobSnapshot(std::ofstream &ofs,
                                          clio::run::u64 &count,
                                          bool &complete);
  /**
   * Log which blobs kept a snapshot from completing, and who holds them.
   * @param busy the blobs, by composite key
   */
  void ReportBusyBlobs(
      const std::vector<std::pair<std::string, std::shared_ptr<BlobInfo>>>
          &busy);
  /** @return bytes in all of this container's WAL shards */
  clio::run::u64 WalBytes() const;
  /**
   * Install one tag's section read back from a snapshot, replacing any
   * section already held for it.
   * @param tag_id the tag
   * @param kvs its keys and values
   */
  void RestoreTagXattrSection(
      const TagId &tag_id, std::vector<std::pair<std::string, std::string>> kvs);

  /**
   * Global monotonic sequence source for every WAL record this container's
   * shards (blob_txn_logs_ and tag_txn_logs_) write -- ONE counter shared by
   * every shard, so replay can merge them back into true write order (see
   * TransactionLog::SetSeqCounter). Starts at 1 for a fresh container;
   * ReplayTransactionLogs seeds it past the highest seq it saw in the WAL so
   * new records keep increasing across a restart instead of colliding with
   * (or racing behind) old ones still on disk before the next compaction.
   */
  std::atomic<clio::run::u64> next_wal_seq_{1};

  /**
   * Set when metadata the WAL does not record changes (a blob's score after
   * its creation). FlushMetadata only rebuilds the full snapshot when it has
   * to: to compact an oversized WAL, or -- at most every
   * kSnapshotMaxAgeMs -- to persist such unlogged changes. Everything else
   * is durable through the WAL, which every flush syncs.
   */
  std::atomic<bool> snapshot_dirty_{false};
  /** A FlushMetadata holds this while it builds, publishes and compacts
   *  against a snapshot: only one may at a time (#1666). */
  std::atomic<bool> snapshot_busy_{false};

  /**
   * On a fresh start, delete this container's metadata snapshot and WAL
   * shards (metadata_log_path and its .blob.N / .tag.N / .tmp siblings), so
   * nothing from the previous run can be replayed by a later start.
   */
  void DiscardPersistentMetadata();
  /** Steady-clock time of the last full snapshot (ms since epoch of the
   *  steady clock; 0 = none yet). */
  std::atomic<clio::run::u64> last_snapshot_ms_{0};
  /** SteadyNowMs() of the last snapshot that was swapped in (#1312). */
  std::atomic<clio::run::u64> last_snapshot_done_ms_{0};
  /** Snapshots published, and given up because a blob stayed busy (#1673). */
  std::atomic<clio::run::u64> snapshots_done_{0};
  std::atomic<clio::run::u64> snapshots_abandoned_{0};
  /** Rate limit for the WAL-over-capacity error (FlushMetadata only). */
  clio::run::u64 last_wal_overflow_log_ms_ = 0;

  /**
   * Get access to configuration manager
   */
  const Config &GetConfig() const;

  /**
   * Helper function to get manual score for a target from storage device config
   * @param target_name Name of the target to look up
   * @return Manual score (0.0-1.0) if configured, -1.0f if not set (use
   * automatic)
   */
  float GetManualScoreForTarget(const std::string &target_name);

  /**
   * Get the persistence level for a target from its storage device config
   */
  /** Explicitly configured persistence of a storage target as an int
   *  (PersistenceLevel), or -1 when the target has no configured level. */
  int ConfiguredPersistenceLevel(const std::string &target_name);

  /**
   * The bdev-type settings block (StorageDeviceConfig::bdev_ext_yaml_) of the
   * configured storage device a target name belongs to, matched the same way
   * as ConfiguredPersistenceLevel.
   * @param target_name the target being registered
   * @return the block's YAML text, or empty for an unconfigured target
   */
  std::string ConfiguredBdevExt(const std::string &target_name);

  clio::run::bdev::PersistenceLevel GetPersistenceLevelForTarget(
      const std::string &target_name);

  /**
   * Helper function to get or assign a tag ID
   */
  TagId GetOrAssignTagId(const std::string &tag_name,
                         const TagId &preferred_id = TagId::GetNull(),
                         bool *created = nullptr);

  /**
   * Rebuild tag_search_ from scratch out of the name bindings this container
   * holds (after WAL/metadata restore).
   */
  void RebuildTagSearchIndexLocked();

  /**
   * Helper function to generate a new TagId using node_id as major and atomic
   * counter as minor
   */
  TagId GenerateNewTagId();

  /**
   * Get target lock index based on TargetId hash
   */
  size_t GetTargetLockIndex(const clio::run::PoolId &target_id) const;

  /**
   * Get tag lock index based on tag name hash
   */
  size_t GetTagLockIndex(const std::string &tag_name) const;

  /**
   * Get tag lock index based on tag ID hash
   */
  size_t GetTagLockIndex(const TagId &tag_id) const;

  /**
   * Allocate space from a target for new blob data
   * @param target_info Target to allocate from
   * @param size Size to allocate
   * @param leave_free Bytes that must stay free on the target (ReserveOf, or
   *        0 for a put that may use the reserve)
   * @param out_blocks Output parameter: the allocated blocks
   * @param success Output parameter: true if allocation succeeded, false otherwise
   * Returns TaskResume for coroutine-based async operations
   */
  clio::run::TaskResume AllocateFromTarget(
      TargetInfo &target_info, clio::run::u64 size, clio::run::u64 leave_free,
      std::vector<clio::run::bdev::Block> &out_blocks, bool &success);

  /** AllocateFromTarget without its retry after ReclaimHeld. */
  clio::run::TaskResume TryAllocateFromTarget(
      TargetInfo &target_info, clio::run::u64 size, clio::run::u64 leave_free,
      std::vector<clio::run::bdev::Block> &out_blocks, bool &success);

  /** The reserve of a target: this part of its capacity, up to a limit. */
  static constexpr clio::run::u64 kReserveFraction = 64;
  static constexpr clio::run::u64 kReserveMax = 64ull << 20;
  /**
   * Bytes of a target kept for writes that free space (core_reserve.cc).
   * @param target the target
   * @return its reserve; 0 on a volatile target or core
   */
  clio::run::u64 ReserveOf(const TargetInfo &target);
  /**
   * The reserve of a target of this size (ReserveOf).
   * @param capacity the target's bytes
   * @param level its persistence level
   * @return bytes; 0 for a volatile one
   */
  clio::run::u64 ReserveBytes(clio::run::u64 capacity,
                              clio::run::bdev::PersistenceLevel level);
  /**
   * What ordinary puts may still take from a target.
   * @param target the target
   * @return its free bytes without the reserve
   */
  clio::run::u64 UsableSpace(const TargetInfo &target);
  /** How much of the reserve a put may use. */
  enum class ReserveShare { kNone, kMost, kAll };
  /**
   * Whether a put that found no space may use the reserve. All of it: a
   * replace that gives back what it takes, and kCtePutReserveLast. All but
   * the last quarter: kCtePutReserve.
   * @param blob_info the blob, write token held; a copy-on-write replace has
   *        its old layout in cow_old_blocks_
   * @param flags the put's flags
   * @param size bytes the put writes
   */
  ReserveShare MayUseReserve(const BlobInfo &blob_info, clio::run::u32 flags,
                             clio::run::u64 size);
  /**
   * Grow a blob from the reserve, after ExtendBlob found no space. Waits for
   * commit rounds while others hold it.
   * @param blob_info the blob, write token held
   * @param new_size its size afterwards
   * @param min_persistence_level lowest level the blob may be placed on
   * @param share how much of the reserve it may use (not kNone)
   * @param error_code out: 0, or 3 (no space) with the blob unchanged
   */
  clio::run::TaskResume ExtendFromReserve(BlobInfo &blob_info,
                                          clio::run::u64 new_size,
                                          int min_persistence_level,
                                          ReserveShare share,
                                          clio::run::u32 &error_code);
  /** extent_hold_.settled_ when a put last waited for the reserve in vain. */
  std::atomic<clio::run::u64> reserve_dry_{~0ull};
  std::atomic<clio::run::u64> reserve_waits_{0};     ///< puts that waited for it
  std::atomic<clio::run::u64> reserve_refusals_{0};  ///< of these, in vain
  std::atomic<clio::run::u64> reserve_logged_s_{0};  ///< second of the last log
  /**
   * Count a put that found the reserve empty; logs at most once a second.
   * @param got_space whether it got its space in the end
   * @param waited_ms how long it waited
   */
  void NoteReserveWait(bool got_space, double waited_ms);
  /**
   * A change of a target's free space, from before the bdev is asked until
   * the target's count includes it. Every AsyncAllocateBlocks and
   * AsyncFreeBlocks of a running core belongs inside one: the stats refresh
   * leaves the count alone meanwhile, as it cannot tell whether the bdev's
   * answer already includes the change (#1741). Closed by its destructor, so
   * on every way out. Before opening one, wait while SpaceHeld().
   */
  class SpaceOp {
   public:
    /**
     * @param rt the core
     * @param target_id the target about to change
     */
    SpaceOp(Runtime *rt, const clio::run::PoolId &target_id)
        : rt_(rt), target_id_(target_id) {
      rt_->OpenSpaceOp(target_id_);
    }
    ~SpaceOp() { rt_->CloseSpaceOp(target_id_, changed_); }
    SpaceOp(const SpaceOp &) = delete;
    SpaceOp &operator=(const SpaceOp &) = delete;
    /** Book allocated blocks. */
    void Debit(const std::vector<clio::run::bdev::Block> &blocks) {
      rt_->DebitTarget(target_id_, blocks);
      changed_ = true;
    }
    /** Book freed blocks. */
    void Credit(const std::vector<clio::run::bdev::Block> &blocks) {
      rt_->CreditTarget(target_id_, blocks);
      changed_ = true;
    }
    /** The bdev's figures moved, the count here stays (a release). */
    void Changed() { changed_ = true; }

   private:
    Runtime *rt_;
    clio::run::PoolId target_id_;
    bool changed_ = false;
  };
  /** @return whether new SpaceOps must wait (at most kSpaceHoldMs). */
  bool SpaceHeld() const;
  /**
   * Store the bdev's figure as a target's free space, unless a SpaceOp is
   * open or one ended since the bdev was asked. Caller holds target_lock_
   * for writing.
   * @param target the target
   * @param epoch_before its space_epoch_ before the bdev was asked
   * @param remaining the bdev's figure
   * @return whether it was stored
   */
  static bool StoreSpace(TargetInfo &target, clio::run::u64 epoch_before,
                         clio::run::u64 remaining);
  /**
   * Under constant load some SpaceOp is always open, and the periodic refresh
   * would never correct the count. If that has gone on for kSpaceSyncMaxAgeMs,
   * hold new SpaceOps back for a moment, and refresh once none is open.
   * @param target_id the target
   */
  clio::run::TaskResume SyncOverdueSpace(const clio::run::PoolId &target_id);
  /** Steady time (ms) until which new SpaceOps wait; 0: they don't. */
  std::atomic<clio::run::u64> space_hold_until_ms_{0};
  /** Count an open SpaceOp on a target. */
  void OpenSpaceOp(const clio::run::PoolId &target_id);
  /** End one; `changed`: a refresh that asked before now is out of date. */
  void CloseSpaceOp(const clio::run::PoolId &target_id, bool changed);
  /** Put the blocks' space back into a target's count of free bytes. Only
   *  through SpaceOp. */
  void CreditTarget(const clio::run::PoolId &target_id,
                    const std::vector<clio::run::bdev::Block> &blocks);
  /** Take the blocks' space off a target's count of free bytes. Only through
   *  SpaceOp. */
  void DebitTarget(const clio::run::PoolId &target_id,
                   const std::vector<clio::run::bdev::Block> &blocks);
  /**
   * Bytes of the device that blocks occupy. A file-backed bdev gives out whole
   * 4 KiB units: counting the 112 bytes of a small blob instead showed free
   * space on a full store.
   * @param target the target the blocks are on
   * @param blocks the blocks
   * @return their size on the device
   */
  static clio::run::u64 Footprint(
      const TargetInfo &target,
      const std::vector<clio::run::bdev::Block> &blocks);

  /**
   * Free all blocks from a blob back to their respective targets
   * @param blob_info BlobInfo containing blocks to free
   * @param error_code Output: 0 on success, non-zero on error
   * Returns TaskResume for coroutine-based async operations
   */
  /**
   * The first WAL shard under metadata_log_path written by a newer build
   * (a format this build cannot read), if any.
   * @return its path, or empty
   */
  std::string WalShardOfNewerBuild() const;

  /**
   * Whether a newer build wrote the metadata snapshot (kSnapVersionEntry
   * with a higher version). A damaged entry does not count.
   * @return its path, or empty
   */
  std::string SnapshotOfNewerBuild() const;

  /**
   * Whether any WAL shard under metadata_log_path was written by an older
   * build (WAL2 or WAL3) and not yet rewritten by a snapshot of this one.
   * @return true if one is
   */
  bool WalStoreHasWal3Shard() const;

  /** @return true if an open WAL shard still uses WAL3 framing */
  bool HasOpenWal3Shard();

  /**
   * The log sync a FlushMetadata starts with. A periodic flush of a WAL4
   * store syncs nothing: a process kill loses no logged record (each one is
   * handed to the kernel as it is logged), and a reboot drops every record no
   * commit record covers, synced or not (CutUncommittedAfterReboot). Commit
   * rounds sync what they cover. WAL3 records are never cut, so while a shard
   * still has them the periodic sync is what makes them durable.
   * Held extents over their limit always get a commit round.
   * @param periodic the flush is the periodic one, not an explicit call
   * @param rc set to kSyncIoRc when a sync failed, else left alone
   */
  clio::run::TaskResume SyncWalForFlush(bool periodic, clio::run::u32 &rc);

  /** @return this boot's id (CLIO_TEST_BOOT_ID overrides it in tests) */
  static std::string CurrentBootId();

  /** @return the file holding the boot id of the run that last wrote the WAL */
  std::string BootFilePath() const;

  /** @return the WAL's commit file (CommitLog) */
  std::string CommitFilePath() const;
  /** @return the file noting that metadata was lost at a restart */
  std::string DamagedFilePath() const;
  /**
   * Note, in memory and on disk, that a restart could not read all metadata.
   * The next snapshot no longer shows it, so it has to be kept.
   * @param why what could not be read
   */
  void NoteStoreIncomplete(const std::string &why);
  /** Set store_incomplete_ if an earlier restart noted a loss. */
  void LoadStoreIncomplete();
  /**
   * Answer kAnyNodeCopy for this node's own store.
   * @param task the size probe
   */
  void AnswerOwnCopy(clio::run::shared_ptr<GetBlobSizeTask> &task);

  /** Durably record this boot's id, before this run logs anything. */
  void RecordBootId();

  /**
   * After a reboot, drop every WAL4 record at or past the commit point,
   * from the replay and from the shard files (#1615). On the same boot
   * nothing is dropped.
   * @param all every shard's records, to be replayed
   * @param shard_wal4 per shard index (WalRecord::shard_): is it WAL4
   * @param shard_paths every shard file
   * @param committed the cut of the last valid commit record (0: none)
   */
  void CutUncommittedAfterReboot(std::vector<WalRecord> &all,
                                 const std::vector<bool> &shard_wal4,
                                 const std::vector<std::string> &shard_paths,
                                 clio::run::u64 committed);

  /**
   * The first WAL shard under metadata_log_path whose format magic matches.
   * @param match predicate on a shard's magic
   * @return its path, or empty
   */
  std::string FindWalShard(const std::function<bool(uint32_t)> &match) const;

  clio::run::TaskResume FreeAllBlobBlocks(BlobInfo &blob_info, clio::run::u32 &error_code);

  /** Blocks to free, grouped by bdev pool (with the pool's target query). */
  using PoolBlocks = ExtentHold::Plan;

  /**
   * Add every block of a blob to a per-pool free plan.
   * @param blob_info blob whose blocks_ are collected
   * @param plan      out: blocks grouped by pool
   */
  void CollectBlobBlocks(const BlobInfo &blob_info, PoolBlocks *plan);

  /**
   * Free a per-pool plan: ONE FreeBlocks task per pool, crediting each
   * target's remaining space.
   * @param plan blocks grouped by pool
   */
  clio::run::TaskResume FreeBlocksByPool(const PoolBlocks &plan);

  /**
   * Whether freed blocks of a target must be held until the WAL is durable
   * (#1605): the WAL is written and the target outlives a restart.
   * @param target_id bdev pool the blocks belong to
   * @return true to hold them
   */
  bool HoldsFrees(const clio::run::PoolId &target_id);

  /**
   * Whether a replace put of this blob must write fresh extents (#1619): the
   * core keeps a WAL and some block is on a target whose bytes survive a
   * restart, so a durable record may still name the old bytes.
   * @param blob_info the blob, write token held
   * @return true if any block is on a non-volatile (or unknown) target
   */
  bool CowReplaceApplies(const BlobInfo &blob_info);

  /**
   * Start a copy-on-write replace: drain readers, then move the blob's
   * layout aside into cow_old_blocks_, leaving it empty for fresh extents.
   * @param blob_info the blob, write token held
   */
  clio::run::TaskResume BeginCowReplace(BlobInfo &blob_info);

  /**
   * Finish a copy-on-write replace once the new layout is logged: free the
   * old extents (held until the WAL that names their successor is synced).
   * @param blob_info the blob, write token held
   */
  clio::run::TaskResume ReleaseCowOld(BlobInfo &blob_info);

  /**
   * Give dropped blocks of one target back: held (HoldsFrees), else freed at
   * once. The WAL record that drops them must be logged already. Passing
   * held_free_limit starts a WAL sync, which is not awaited.
   * @param target_id bdev pool the blocks belong to
   * @param target_query how to reach it
   * @param blocks the dropped blocks
   * @param rc set to the bdev's return code
   */
  clio::run::TaskResume DropBlocks(
      const clio::run::PoolId &target_id, const clio::run::PoolQuery &target_query,
      const std::vector<clio::run::bdev::Block> &blocks, clio::run::u32 &rc);

  /**
   * Free held blocks for reuse. Called by CommitRound only, once a commit
   * record covers the records that drop them (#1605, #1615).
   * @param plan the held blocks CommitRound took before its cut
   */
  clio::run::TaskResume ReleaseHeldPlan(const ExtentHold::Plan &plan);

  /**
   * Make held blocks allocatable now, for an allocation that found no space.
   * Callers that arrive while one sync runs share the next one.
   */
  clio::run::TaskResume ReclaimHeld();

  /**
   * Restart, before this core allocates anything: tell every persistent
   * target which of its blocks recovered blobs use, so that they count as
   * allocated whatever its allocator log kept (a lost allocation record, or a
   * pending free whose WAL record was lost). The blocks this container still
   * holds after that are freed by the next WAL sync.
   */
  clio::run::TaskResume AdoptExtentsAfterRestart();

  /**
   * The blocks of one target that blobs and replicas use.
   * @param target_id bdev pool
   * @return the blocks, at their physical size
   */
  std::vector<clio::run::bdev::Block> BlocksInUse(
      const clio::run::PoolId &target_id);

  /**
   * Unpublish a deleted blob: tag size, maps, mirror and the WAL record --
   * the step DelBlob and planned tag deletion share. Call it BEFORE freeing
   * the blob's blocks (the caller keeps the BlobInfo alive and holds its
   * write token): a free is durable at once in the bdev's allocator log, so
   * a delete record logged after it could be lost to a kill and the blob
   * replayed onto reused extents (#1513).
   * @param tag_id    the blob's tag
   * @param blob_name the blob's name
   * @param blob_info the blob (still alive through the caller's shared_ptr)
   * @param blob_size its logical size, captured before its blocks moved
   */
  void FinishBlobDelete(const TagId &tag_id, const std::string &blob_name,
                        const BlobInfo &blob_info, clio::run::u64 blob_size);

  /**
   * Delete many blobs of this container as one plan (DelTag): lock and
   * invalidate every blob, collect all their blocks, free them with one
   * FreeBlocks per pool, then finish each blob. Replaces one DelBlob task
   * per blob.
   * @param blobs (tag, blob name) pairs held by this container
   */
  /**
   * Delete a set of blobs as one plan. A blob whose copy-on-write
   * materialisation fails is KEPT (not freed, index untouched) and reported.
   * @param blobs   (tag, name) pairs; resolved and locked per owner
   * @param deleted set to the number actually deleted (may be null)
   * @param kept    receives the (tag, name) pairs kept because a lazy copy
   *                could not take its snapshot first (may be null)
   */
  clio::run::TaskResume DeleteBlobsPlanned(
      std::vector<std::pair<TagId, std::string>> blobs,
      clio::run::u32 *deleted = nullptr,
      std::vector<std::pair<TagId, std::string>> *kept = nullptr);

  /**
   * Delete a set of blobs in one task: this container's blobs as one plan,
   * every other owner's subset as one MultiDelBlob, all concurrently.
   */
  clio::run::TaskResume MultiDelBlob(
      clio::run::shared_ptr<MultiDelBlobTask> &task);

  /**
   * Delete a set of tags (by id) in one task: this container's share of
   * each, through DelTag's own logic on this fiber (no task per tag).
   */
  clio::run::TaskResume MultiDelTag(
      clio::run::shared_ptr<MultiDelTagTask> &task);

  /**
   * Check if blob exists and return pointer to BlobInfo if found
   * @param blob_name Blob name to search for (required)
   * @param tag_id Tag ID to search within
   * @return Pointer to BlobInfo if found, nullptr if not found
   */
  std::shared_ptr<BlobInfo> CheckBlobExists(const std::string &blob_name, const TagId &tag_id);

  /**
   * Create new blob with given parameters
   * @param blob_name Name for the new blob (required)
   * @param tag_id Tag ID to associate blob with
   * @param blob_score Score/priority for the blob
   * @return Pointer to created BlobInfo, nullptr on failure
   */
  std::shared_ptr<BlobInfo> CreateNewBlob(const std::string &blob_name, const TagId &tag_id,
                          float blob_score);

  /**
   * Clear all blocks from a blob if this is a full replacement.
   * Conditions: score in [0,1], offset == 0, size >= current blob size.
   * @param blob_info Blob to potentially clear
   * @param blob_score Score of the incoming put
   * @param offset Write offset
   * @param size Write size
   * @param cleared Output: true if blocks were cleared
   */
  clio::run::TaskResume ClearBlob(BlobInfo &blob_info, float blob_score,
                            clio::run::u64 offset, clio::run::u64 size, bool &cleared);

  /**
   * Extend blob by allocating new data blocks if offset + size > current size.
   * If offset + size <= current size, returns immediately (no-op).
   * Runs DPE to select targets, then allocates from bdev.
   * @param blob_info Blob to extend
   * @param offset Offset where data starts
   * @param size Size of data to write
   * @param blob_score Score for target selection
   * @param error_code Output: 0 for success, non-zero for failure
   * @param min_persistence_level Minimum persistence level for target filtering
   * @param shortfall Optional output: on a placement failure (error_code 1-3),
   *                  the bytes that could not be placed; 0 on success.
   * @param max_persistence_level Highest persistence level a target may have
   *                  (-1: no cap). Cache copies pass the temporary level so
   *                  they never take durable capacity (#1140).
   */
  clio::run::TaskResume ExtendBlob(BlobInfo &blob_info, clio::run::u64 offset, clio::run::u64 size,
                             float blob_score, clio::run::u32 &error_code,
                             int min_persistence_level = 0,
                             clio::run::u64 preallocate = 0,
                             clio::run::u64 *shortfall = nullptr,
                             int max_persistence_level = -1);

  /**
   * One placement attempt for a put: grow-to-cover (ExtendBlob) or
   * wholesale-replace (ResizeBlob), chosen by kCtePutReplace in put_flags.
   * Shared by the initial attempt and the retry, which must issue an identical
   * call.
   * @param error_code Output: 0 on success, allocator code otherwise
   * @param shortfall Output: bytes that could not be placed (see ExtendBlob)
   * @param wal_key Optional WAL identity, forwarded to ResizeBlob (#1513)
   */
  clio::run::TaskResume PlaceBlobBytesOnce(BlobInfo &blob_info,
                                     clio::run::u32 put_flags,
                                     clio::run::u64 offset, clio::run::u64 size,
                                     float blob_score,
                                     int min_persistence_level,
                                     clio::run::u64 preallocate,
                                     clio::run::u32 &error_code,
                                     clio::run::u64 &shortfall,
                                     const BlobWalKey *wal_key = nullptr);

  /**
   * Place a put's bytes, making room once if the tier is full.
   *
   * On a capacity failure for an expendable put (kCtePutDroppable), reclaims
   * the shortfall from other expendable blobs and retries once. Any other
   * failure is returned as-is.
   * @param error_code Output: 0 on success, allocator code otherwise
   * @param wal_key Optional WAL identity, forwarded to ResizeBlob (#1513)
   */
  /** Make-room gate for a failed put (#1459): whether a droppable-only
   *  evict could free anything, and if so claim the container's one scan.
   *  @param gen droppable_gen_ read before the decision
   *  @return true if the caller should run the evict (and must then call
   *          NoteMakeRoomResult) */
  bool MakeRoomWorthScanning(clio::run::u64 gen);

  /** Record a make-room evict's result and release the scan claim.
   *  @param gen droppable_gen_ read before the evict
   *  @param reclaimed bytes it freed */
  void NoteMakeRoomResult(clio::run::u64 gen, clio::run::u64 reclaimed);

  clio::run::TaskResume PlaceBlobBytes(BlobInfo &blob_info,
                                 clio::run::u32 put_flags,
                                 clio::run::u64 offset, clio::run::u64 size,
                                 float blob_score, int min_persistence_level,
                                 clio::run::u64 preallocate,
                                 clio::run::u32 &error_code,
                                 const BlobWalKey *wal_key = nullptr);

  /**
   * Undo the size growth of a PutBlob whose data write failed (issue #1059).
   *
   * PutBlob sizes the blob (and logs the new layout) before writing the
   * bytes. If the write then fails, the blob would otherwise keep pointing at
   * blocks that were never written, so every later GetBlob of the full size
   * fails or returns garbage. This shrinks the blob back to its committed
   * size, frees the unwritten blocks, re-logs the layout, and re-mirrors the
   * SHM cache entry. A no-op when the put did not grow the blob.
   * @param blob_info Blob whose put failed (caller holds its write token)
   * @param old_size Committed size before the put
   * @param blob_score Score passed through to ResizeBlob
   * @param tag_id Tag owning the blob (for the WAL record and SHM key)
   * @param blob_name Blob name (for the WAL record and SHM key)
   */
  clio::run::TaskResume RollbackFailedPut(BlobInfo &blob_info,
                                    clio::run::u64 old_size,
                                    float blob_score, const TagId &tag_id,
                                    const std::string &blob_name);

  /**
   * Resize a blob to exactly new_size: grow (allocate appended blocks via
   * ExtendBlob) or shrink (free trailing blocks, trim the boundary block).
   * new_size == 0 frees all blocks. Shared by PutBlob's replace path
   * (kCtePutReplace) and the explicit TruncateBlob op.
   * @param blob_info Blob to resize
   * @param new_size Target logical size in bytes
   * @param blob_score Score for target selection on grow
   * @param error_code Output: 0 for success, non-zero for failure
   * @param min_persistence_level Minimum persistence level for target filtering
   * @param shortfall Optional output: see ExtendBlob.
   * @param wal_key Optional: the blob's WAL identity. When set, a shrink logs
   *        the kept layout (LogPutLayout) BEFORE freeing the dropped blocks, so
   *        a kill between the free and the caller's own record cannot replay
   *        the old layout onto extents reallocated meanwhile (#1513). Leave
   *        it null for scratch BlobInfos that are not in the WAL.
   */
  clio::run::TaskResume ResizeBlob(BlobInfo &blob_info, clio::run::u64 new_size,
                             float blob_score, clio::run::u32 &error_code,
                             int min_persistence_level = 0,
                             clio::run::u64 *shortfall = nullptr,
                             const BlobWalKey *wal_key = nullptr);

  /**
   * Whether a bdev target keeps its bytes across a restart (registered and
   * not volatile).
   * @param pool_id the target's pool
   * @return true for a durable target
   */
  bool IsDurablePool(const clio::run::PoolId &pool_id);

  /**
   * Whether any of `blocks` lies on a durable target (IsDurablePool).
   * @param blocks a block list (BlobBlock elements)
   * @return true if one does
   */
  template <typename BlockList>
  bool HasDurableBlock(const BlockList &blocks) {
    for (const auto &b : blocks) {
      if (IsDurablePool(b.bdev_client_.pool_id_)) return true;
    }
    return false;
  }

  /**
   * Invalidate every registered remote cached copy of a blob (issue #886
   * coherence) and clear the registrations. Called by every operation that
   * changes or removes a blob's bytes (put, delete, truncate) at its owner,
   * under the blob's write token, before the operation completes.
   * @param tag_id blob's tag
   * @param blob_name blob name
   * @param blob_info the blob (owner copy)
   * @param keep_node a node whose copy stays valid (the writer of a put that
   *        registered with it), or ~0 for none
   */
  /**
   * Drop the cached copy of a blob on every live node but `keep_node`
   * (kDelCacheCopyOnly: primaries and durable copies stay). For when the
   * registrations are unknown -- a restarted owner lost them.
   * @param tag_id blob's tag
   * @param blob_name blob name
   * @param keep_node a node whose copy stays, or ~0 for none
   */
  clio::run::TaskResume InvalidateEveryCachedCopy(const TagId &tag_id,
                                                  const std::string &blob_name,
                                                  clio::run::u64 keep_node);

  clio::run::TaskResume InvalidateCachedCopies(const TagId &tag_id,
                                               const std::string &blob_name,
                                               BlobInfo &blob_info,
                                               clio::run::u64 keep_node);

  /**
   * Shrink replica `idx` (0-based slot) of a blob to at most `new_size`
   * bytes, freeing the dropped extents and logging the new layout, so a
   * truncated or replaced blob never re-serves (or refills its primary with)
   * bytes past its new end from a longer replica. The caller holds the write
   * token and has drained the blob's readers (BeginDrainReaders).
   * @param tag_id blob's tag
   * @param blob_name blob name
   * @param blob_info the blob
   * @param idx replica slot (replicas_ index)
   * @param new_size new size
   */
  clio::run::TaskResume ShrinkReplica(const TagId &tag_id,
                                      const std::string &blob_name,
                                      BlobInfo &blob_info, size_t idx,
                                      clio::run::u64 new_size);

  /**
   * WAL: full-replacement record of one replica's layout.
   * @param tag_id blob's tag
   * @param blob_name blob name
   * @param replica_idx 1-based replica index
   * @param rep the replica
   */
  void LogReplicaLayout(const TagId &tag_id, const std::string &blob_name,
                        clio::run::u32 replica_idx, const Replica &rep);

  /**
   * Write data to existing blob blocks
   * @param blocks Vector of blob blocks to write to
   * @param data Pointer to data to write
   * @param data_size Size of data to write
   * @param data_offset_in_blob Offset within blob where data starts
   * @param error_code Output: 0 for success, 1 for failure
   * Returns TaskResume for coroutine-based async operations
   */
  // start_block_idx / start_block_offset_in_blob: an optional fast-path hint for
  // writes known to target the blob tail (e.g. an append). The scan then begins
  // at block `start_block_idx`, whose first byte sits at `start_block_offset_in_blob`
  // in the blob, instead of re-walking from block 0. Callers MUST pass a
  // consistent pair (start_block_offset_in_blob == sum of blocks[0..start_block_idx)
  // sizes) and only for writes whose region lies entirely at/after that offset;
  // the default (0,0) reproduces the exact full-scan behavior. This turns an
  // O(blocks) rescan per append into O(1), fixing the O(N^2) blowup on files
  // built by millions of tiny O_APPEND writes (generic/069).
  /** A run of consecutive blocks of one put on the same bdev target, sent
   *  as one write (#1160). */
  struct WriteRun {
    bool open = false;
    clio::run::PoolId pool;
    clio::run::PoolQuery query;
    clio::run::bdev::Client client;
    clio::run::priv::vector<clio::run::bdev::Block> blocks{CTP_MALLOC};
    size_t data_off = 0;   /**< the run's first byte in the put's buffer */
    size_t size = 0;       /**< bytes in the run */
    clio::run::u64 first_off = 0;  /**< its first block's target offset */
  };
  /**
   * Send an open run as one bdev write and record it with the put's other
   * writes (the completion loop checks each against its expected size).
   * @param run the run; closed on return
   * @param data the put's buffer
   * @param write_tasks receives the write's future
   * @param expected_write_sizes receives the run's size
   * @param write_targets receives (pool, first block offset) for diagnostics
   */
  void FlushWriteRun(
      WriteRun &run, ctp::ipc::ShmPtr<> data,
      std::vector<clio::run::Future<clio::run::bdev::WriteTask>> &write_tasks,
      std::vector<size_t> &expected_write_sizes,
      std::vector<std::pair<clio::run::u64, clio::run::u64>> &write_targets);
  clio::run::TaskResume ModifyExistingData(const clio::run::priv::vector<BlobBlock> &blocks,
                                     ctp::ipc::ShmPtr<> data, size_t data_size,
                                     size_t data_offset_in_blob, clio::run::u32 &error_code,
                                     size_t start_block_idx = 0,
                                     size_t start_block_offset_in_blob = 0);

  /**
   * Read existing blob data from blocks
   * @param blocks Vector of blob blocks to read from
   * @param data Output buffer to read data into
   * @param data_size Size of data to read
   * @param data_offset_in_blob Offset within blob where reading starts
   * @param error_code Output: 0 for success, 1 for failure
   * Returns TaskResume for coroutine-based async operations
   */

  clio::run::TaskResume ReadData(const clio::run::priv::vector<BlobBlock> &blocks, ctp::ipc::ShmPtr<> data,
                           size_t data_size, size_t data_offset_in_blob, clio::run::u32 &error_code,
                           size_t *bytes_covered = nullptr);

  /**
   * Model the wall time of a data transfer over the blocks overlapping
   * [offset, offset+size) WITHOUT performing it (I/O emulation, issue #747).
   * Bytes are aggregated per target; each target contributes
   * latency + bytes/bandwidth from its measured PerfMetrics (fallback
   * constants when a target is unknown or reports zero), and the result is
   * the max across targets — blocks on different targets transfer
   * concurrently, blocks on the same target serialize on the device.
   * @param blocks Block layout of the blob (snapshot or live under the
   *        write token)
   * @param offset Transfer start offset within the blob
   * @param size Transfer size in bytes
   * @param is_write true = use write latency/bandwidth, false = read
   * @return Modeled duration in nanoseconds (0 if no blocks overlap)
   */
  clio::run::u64 EstimateIoTimeNs(const clio::run::priv::vector<BlobBlock> &blocks,
                                  clio::run::u64 offset, clio::run::u64 size,
                                  bool is_write);

  /**
   * Parse capacity string to bytes
   * @param capacity_str Capacity string (e.g., "1TB", "500GB", "100MB")
   * @return Capacity in bytes
   */
  clio::run::u64 ParseCapacityToBytes(const std::string &capacity_str);

  /**
   * Restore metadata from persistent log during restart
   */
  void RestoreMetadataFromLog();

  /**
   * Replay transaction logs on top of restored snapshot during restart.
   *
   * Loads every shard of the tag and blob WALs, merges them into one list
   * ordered by each record's global seq (see TransactionLog::SetSeqCounter),
   * and applies them in that true write order via the ApplyWal* helpers
   * below -- shards are per-WORKER, not per-blob/tag, so replaying shard
   * files strictly in file-index order could apply an older, shorter
   * full-replacement record (kExtendBlob/kExtendReplica) after a newer,
   * complete one.
   */
  void ReplayTransactionLogs();

  /**
   * Apply one WAL record during replay (dispatch on its type).
   * @param rec the record
   * @param max_minor highest tag minor seen so far
   * @param tags_replayed count of tag records applied
   * @param blobs_replayed count of blob records applied
   */
  void ApplyWalRecord(const WalRecord &rec, clio::run::u32 &max_minor,
                      clio::run::u32 &tags_replayed,
                      clio::run::u32 &blobs_replayed);

  /** Apply one replayed kCreateTag record; bumps max_minor/tags_replayed. */
  void ApplyWalCreateTag(const std::vector<char> &payload,
                         clio::run::u32 &max_minor,
                         clio::run::u32 &tags_replayed);
  /** Apply one replayed kDelTag record: erase the tag, its blobs, and every
   *  alias name binding it carried at delete time. */
  void ApplyWalDelTag(const std::vector<char> &payload,
                      clio::run::u32 &tags_replayed);
  /** Apply one replayed kSetTagIdentity record: full replacement of a tag's
   *  canonical name + alias list (rename / hard link / unlink survival). */
  void ApplyWalSetTagIdentity(const std::vector<char> &payload,
                             clio::run::u32 &tags_replayed);
  /**
   * Apply one replayed kNameVersion record.
   * @param payload the record's payload
   */
  void ApplyWalNameVersion(const std::vector<char> &payload);
  /** Apply one replayed kBindName (bind) or kUnbindName (unbind) record. */
  void ApplyWalBindName(const std::vector<char> &payload, bool unbind);
  /**
   * Apply one replayed kSetTagXattr (upsert) or kDelTagXattr record.
   * @param payload the record payload
   * @param del true for kDelTagXattr
   */
  void ApplyWalTagXattr(const std::vector<char> &payload, bool del);
  /** Apply one replayed kCreateNewBlob record, carrying forward any
   *  transform/droppable/replica/block state already seen for this key. */
  void ApplyWalCreateNewBlob(const std::vector<char> &payload,
                             clio::run::u32 &blobs_replayed);
  /**
   * Apply one replayed kExtendBlobTail record (#1488): keep the blob's
   * first first_ blocks, replace the rest with the record's. A blob that
   * came back with fewer than first_ blocks (a volatile block was dropped
   * before them) keeps what it has; the rest is counted as lost.
   * @param payload the record
   * @param blobs_replayed incremented
   */
  void ApplyWalExtendBlobTail(const std::vector<char> &payload,
                              clio::run::u32 &blobs_replayed);

  /** Apply one replayed kExtendBlob record (full primary-block replacement,
   *  volatile targets filtered out). */
  void ApplyWalExtendBlob(const std::vector<char> &payload,
                          clio::run::u32 &blobs_replayed);
  /** Apply one replayed kExtendReplica record (full one-replica-block
   *  replacement, volatile targets filtered out). */
  void ApplyWalExtendReplica(const std::vector<char> &payload,
                             clio::run::u32 &blobs_replayed);
  /** Apply one replayed kClearBlob record. */
  void ApplyWalClearBlob(const std::vector<char> &payload,
                         clio::run::u32 &blobs_replayed);
  /** Apply one replayed kSetBlobTransform record. */
  void ApplyWalSetBlobTransform(const std::vector<char> &payload,
                                clio::run::u32 &blobs_replayed);
  /** Apply one replayed kSetBlobDroppable record. */
  void ApplyWalSetBlobDroppable(const std::vector<char> &payload,
                                clio::run::u32 &blobs_replayed);
  /** Apply one replayed kDelBlob record. */
  void ApplyWalDelBlob(const std::vector<char> &payload,
                       clio::run::u32 &blobs_replayed);

  /**
   * Reserve, on every bdev target a surviving restored block references, the
   * byte range that block occupies -- called once during Create() on a
   * restart, after RestoreMetadataFromLog/ReplayTransactionLogs, and before
   * this container accepts new PutBlob traffic.
   *
   * The bdev block allocators (Heap::heap_ in block_allocator.h) are pure
   * in-memory bump allocators with no persistence of their own: a fresh
   * Create() resets the cursor to 0, with no idea that restored blob/replica
   * layouts already occupy bytes further out. Without this, the first new
   * write after a restart can be handed offset 0 -- already owned by a
   * restored blob -- and silently overwrite its still-live bytes.
   */
  void ReserveRestoredBlockSpace();

  /**
   * Register the graceful-stop hook that marks this core as stopping
   * (stopping_), so no new tier moves start while the stop
   * drain finishes the ones in flight. Removed again by Destroy. The core
   * moves no data at stop: flushing dirty volatile data is the write-back
   * cache's stop hook.
   */
  void RegisterStopHook();

  /** fsync, close and drop every WAL shard (teardown). */
  void SyncAndCloseLogs();

  /**
   * fsync every WAL shard, leaving them open (a per-pool destroy, the
   * periodic flush, fsync verbs). Every shard is synced even after one
   * fails.
   * @return true when every shard is durable; false when any sync failed
   *         now or earlier (TransactionLog::Sync is sticky, #1443)
   */
  bool SyncLogs();

  /** Freed blocks that wait for a WAL sync (#1605). */
  ExtentHold extent_hold_;

  /** Concurrent fsyncs share commit rounds (CommitRound). */
  GroupCommit group_commit_;
  /** Bytes written to devices since the last commit round started. */
  std::atomic<clio::run::u64> bytes_since_commit_{0};
  /** When the last commit round started (steady ms; for CommitPause). */
  std::atomic<clio::run::u64> commit_started_ms_{0};
  /** bytes_since_commit_ when a waiting fsync last looked, and when it last
   *  changed or a round last ended (steady ms; EndCommitPauseIfQuiet). */
  std::atomic<clio::run::u64> commit_seen_bytes_{0};
  std::atomic<clio::run::u64> commit_moved_ms_{0};

  /** The WAL's commit points (#1615); open while the WAL is. */
  CommitLog commit_log_;
  /** The highest cut whose device sync and allocation flush completed: a
   *  commit record is written only for a cut at or below it. */
  std::atomic<clio::run::u64> devices_synced_cut_{0};
  /** The commit point the restart's replay settled on (CommitLog::Open). */
  clio::run::u64 open_commit_cut_ = 0;
  /** The seq the restored snapshot covers (kSnapCoveredSeqEntry), or 0. */
  clio::run::u64 snapshot_covered_seq_ = 0;

  /** What other containers want done before a commit (AddCommitStep). */
  std::mutex commit_steps_mu_;
  std::vector<std::shared_ptr<clio::run::CommitStep>> commit_steps_;

  /** Threads for a commit round's WAL and commit-file fsyncs. */
  SyncPool sync_pool_{kSyncPoolThreads};
  static constexpr size_t kSyncPoolThreads = 8;

  /** RuntimeManager stop-hook id (0 = none registered). */
  clio::run::u64 stop_hook_id_ = 0;
  /** Set first thing by the stop hook (#1137): no new
   *  tier moves once the runtime is stopping, so the stop drain can finish
   *  the ones already in flight instead of tearing them off mid-write. */
  /** Physical bytes held by node-local cache copies (REPLICA_CACHE), as of
   *  the last StatTargets sweep. They are evicted before a put fails, so
   *  GetCapacity reports them as free, as Linux does the page cache (#1140). */
  std::atomic<clio::run::u64> cache_copy_bytes_{0};
  /** Recount cache_copy_bytes_ (one pass over the blob map; called from the
   *  periodic StatTargets sweep, not per statfs). */
  void RefreshCacheCopyBytes();
  std::atomic<bool> stopping_{false};
  /** Tier moves in flight (ReorganizeBlob / ReorganizeReplica), reported by
   *  GetWorkRemaining so the stop drain waits for them (#1137). */
  std::atomic<clio::run::u64> moves_in_flight_{0};
  /** Counts one tier move in moves_in_flight_ for its whole lifetime. */
  struct MoveInFlight {
    std::atomic<clio::run::u64> *n;
    explicit MoveInFlight(std::atomic<clio::run::u64> *c) : n(c) {
      n->fetch_add(1, std::memory_order_acq_rel);
    }
    ~MoveInFlight() { n->fetch_sub(1, std::memory_order_acq_rel); }
    MoveInFlight(const MoveInFlight &) = delete;
    MoveInFlight &operator=(const MoveInFlight &) = delete;
  };

  /**
   * Forget every restored REPLICA_CACHE layout -- called once during Create()
   * on a restart, after the metadata log and WALs are replayed and BEFORE
   * ReserveRestoredBlockSpace, so the bytes those copies occupied are simply
   * never re-reserved (reclaimed without a free round trip).
   *
   * A cache copy is correct only while this node takes part in the
   * register/invalidate protocol (see the cache interposer): a foreign write
   * that lands while the node is down invalidates nothing here, so a copy
   * restored from the log may be stale, or may reference blocks the replay
   * could not vouch for. The authoritative chain refills it on demand.
   *
   * @return number of cache copies dropped
   */
  size_t DropRestoredCacheReplicas();

  /**
   * Get blob score operation - returns the score of a blob
   * @param task GetBlobScore task containing blob lookup parameters and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume GetBlobScore(clio::run::shared_ptr<GetBlobScoreTask> &task);

  /**
   * Get blob size operation - returns the size of a blob in bytes
   * @param task GetBlobSize task containing blob lookup parameters and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume GetBlobSize(clio::run::shared_ptr<GetBlobSizeTask> &task);

  /** Residency: is this byte range physically present in the tier?
   *  See GetResidencyTask for why only the tier can answer this. */
  clio::run::TaskResume GetResidency(
      clio::run::shared_ptr<GetResidencyTask> &task);

  /**
   * Get contained blobs operation - returns all blob names in a tag
   * @param task GetContainedBlobs task containing tag ID and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume GetContainedBlobs(clio::run::shared_ptr<GetContainedBlobsTask> &task);

  /**
   * Query tags by regex pattern (Method::kTagQuery)
   * @param task TagQuery task containing regex pattern and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume TagQuery(clio::run::shared_ptr<TagQueryTask> &task);

  /**
   * Query blobs by tag and blob regex patterns (Method::kBlobQuery)
   * @param task BlobQuery task containing regex patterns and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume BlobQuery(clio::run::shared_ptr<BlobQueryTask> &task);

  // SemanticSearch (Method::kSemanticSearch) moved to the indexer chimod
  // (issue #905) — the task struct and client API stay here (interposers
  // speak the core's vocabulary), but the core no longer executes it.

  /**
   * Timestamp-window search over blob metadata (Method::kTemporalSearch).
   * Pure metadata scan — no blob bytes are read. Filters by tag+blob
   * regex then returns blobs whose last_modified_ falls within
   * [time_begin_, time_end_], sorted by ascending last_modified_.
   */
  clio::run::TaskResume TemporalSearch(clio::run::shared_ptr<TemporalSearchTask> &task);

  /**
   * Get comprehensive blob metadata (Method::kGetBlobInfo)
   * Returns score, total size, and block placement information
   * @param task GetBlobInfo task containing blob lookup parameters and results
   * @param rctx Runtime context for task execution
   */
  clio::run::TaskResume GetBlobInfo(clio::run::shared_ptr<GetBlobInfoTask> &task);

  /**
   * Flush metadata to durable storage (Method::kFlushMetadata)
   */
  clio::run::TaskResume FlushMetadata(clio::run::shared_ptr<FlushMetadataTask> &task);

  /**
   * Make everything this core accepted durable (Method::kFlushData): sync
   * every non-volatile device and the WAL. A no-op on a volatile core. The
   * core never moves data between durability classes; the write-back cache
   * interposes this verb to flush its dirty copies first.
   */
  clio::run::TaskResume FlushData(clio::run::shared_ptr<FlushDataTask> &task);

private:
  /**
   * Helper function to compute hash-based pool query for blob operations
   * @param tag_id Tag ID for the blob
   * @param blob_name Blob name
   * @return PoolQuery with DirectHash based on tag_id and blob_name
   */
  /** True for a CAE ingest-on-fault tag: blob ops on it stay on this node. */
  bool IsNodeLocalRefTag(const TagId &tag_id);
  clio::run::PoolQuery HashBlobToContainer(const TagId &tag_id,
                                     const std::string &blob_name);

  /**
   * The code for a blob this container does not have (#1166): 1 ("no such
   * blob") when that is authoritative -- the blob's owner is this container,
   * or alive to be asked -- and kBlobOwnerDownRc when the owner's node is
   * down and this container only stands in for it: it holds no copy (the
   * successor that holds the copies is down too), so the blob may well
   * exist, and a reader must not treat the miss as an absence. For a tag marked
   * with kTagGoneKey, kBlobGoneRc takes the place of 1 (#1766).
   * @param tag_id the blob's tag
   * @param blob_name its name
   * @param stand_in_read the router sent the read here as the owner's
   *        stand-in (Context::kStandInRead)
   * @return 1, kBlobOwnerDownRc or kBlobGoneRc
   */
  clio::run::u32 NotFoundRc(const TagId &tag_id, const std::string &blob_name,
                            bool stand_in_read = false);
  /**
   * Whether this container lists / counts a blob: always its own; a shadow
   * copy only while it stands in for the copy's dead owner.
   * @param blob_info the blob
   * @param tag_id its tag
   * @param blob_name its name
   * @return true if it belongs in this container's answers
   */
  bool ServesBlob(const BlobInfo &blob_info, const TagId &tag_id,
                  const std::string &blob_name);

};

} // namespace clio::cte::core

#endif // WRPCTE_CORE_RUNTIME_H_
