/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#ifndef CLIO_CTE_REPLICATION_REPLICATION_RUNTIME_H_
#define CLIO_CTE_REPLICATION_REPLICATION_RUNTIME_H_

#include <memory>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/shared_client.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_interposer.h>
#include <clio_cte/core/record_log.h>
#include <clio_cte/replication/compare_states.h>
#include <clio_cte/replication/missed_list.h>
#include <clio_cte/replication/owed_blobs.h>
#include <clio_cte/replication/replication_client.h>
#include <clio_cte/replication/replication_tasks.h>

namespace clio::cte::replication {

/** The core's answer for a blob it does not have. */
inline constexpr clio::run::u32 kBlobNotFoundRc = 1;

/**
 * Replication chimod runtime (issue #886). The CTE core stores replicas and
 * addresses them (Context::replica_); this module owns ALL replica policy —
 * and it INTERPOSES on the core's own task interface so callers need no new
 * client: point a clio::cte::core::Client at this pool (or set
 * CLIO_CTE_POOL=561.0) and every op keeps working. PutBlob/GetBlob carry
 * the CORE's task structs and method ids: the interposed PutBlob forwards
 * the primary write to the core pool and writes through to num_replicas
 * FIXED|PERSISTENT replicas; the interposed GetBlob serves a dropped
 * primary from a covering replica and re-caches it. Every other core
 * method is forwarded to the next pool untouched. ReplicateBlob/FlushTag
 * remain the explicit verbs, numbered above the core's method space.
 */
class Runtime : public clio::cte::core::CoreInterposer {
 public:
  using CreateParams = ReplicationConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override = default;


  /**
   * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
   *
   * Every method this pool serves gets an explicit estimate. The interposed
   * PutBlob / MultiPutBlob add the copies a put writes before it returns
   * (WriteCopiesStat); the module's own verbs are constants because their
   * byte volume is only known once they run. Every other core verb falls
   * back to CoreInterposer::GetTaskStats (the core's own estimate).
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    namespace core = clio::cte::core;
    if (task == nullptr) {
      return clio::run::TaskStat();
    }
    switch (task->method_) {
      case Method::kReplicateBlob:
        // Re-reads the source blob and writes it to a peer: the local CPU cost
        // is one copy, but the wall time is a network round trip, so the two
        // estimates deliberately diverge here.
        return cost::Fixed(30, 2000.0f);
      case Method::kFlushTag:
        return cost::Fixed(50, 5000.0f);  // ReplicateBlob over a whole tag
      case Method::kReplicateSweep:
        // Periodic scan over pending replicas; cheap when there is nothing to
        // do, which is the common case.
        return cost::Fixed(10, 20.0f);
      case Method::kHandoffPull:
        // Hands a returning owner every change made on its behalf.
        return cost::Fixed(50, 1000.0f);
      case Method::kHandoffSweep:
        return cost::IdlePeriodic();  // periodic owner-liveness check
      case Method::kRefill:
        return cost::IdlePeriodic();  // almost always nothing to do
      case Method::kHandoffPush:
      case core::Method::kPutBlob: {
        const auto *t = static_cast<const core::PutBlobTask *>(task);
        return WriteCopiesStat(CoreInterposer::GetTaskStats(task),
                               core::CoreBlobBytes(t));
      }
      case core::Method::kMultiPutBlob:
        return WriteCopiesStat(
            CoreInterposer::GetTaskStats(task),
            static_cast<const core::MultiPutBlobTask *>(task)->data_len_);
      default:
        return CoreInterposer::GetTaskStats(task);
    }
  }

 private:
  /**
   * Add to a put's primary-write estimate the copies it writes before
   * returning: remote_copies_ peer copies always (bytes over the network +
   * one round trip each), and num_replicas_ local persistent copies when
   * write-through is synchronous (replicate_period_ms_ == 0; otherwise the
   * periodic sweep writes them later). Each copy is also one more CPU copy.
   * @param stat the primary write's estimate
   * @param bytes payload bytes of the put
   * @return the estimate including the synchronous copies
   */
  clio::run::TaskStat WriteCopiesStat(clio::run::TaskStat stat,
                                      clio::run::u64 bytes) const {
    namespace cost = clio::run::cost;
    const float fbytes = static_cast<float>(bytes);
    const int remote = config_.remote_copies_ > 0 ? config_.remote_copies_ : 0;
    const int local = (config_.replicate_period_ms_ == 0 &&
                       config_.num_replicas_ > 0)
                          ? config_.num_replicas_
                          : 0;
    stat.wall_time_ += static_cast<float>(remote) *
                       (fbytes / cost::kNetworkBytesPerWallUs +
                        cost::kNetworkRttUs);
    stat.wall_time_ +=
        static_cast<float>(local) * (fbytes / cost::kStorageBytesPerWallUs);
    stat.compute_ += static_cast<size_t>(remote + local) *
                     static_cast<size_t>(fbytes / cost::kCopyBytesPerCpuUs);
    return stat;
  }

 public:

  // ---- Method handlers ----
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  clio::run::TaskResume ReplicateBlob(
      clio::run::shared_ptr<ReplicateBlobTask> &task);
  clio::run::TaskResume FlushTag(clio::run::shared_ptr<FlushTagTask> &task);
  /** Interposed core put (Method::kPutBlob, core task struct): primary
   *  forwarded to the core pool, then written through to the module's fixed
   *  persistent replica set. Explicit Context::replica_ != 0 passes through
   *  untouched. */
  clio::run::TaskResume PutBlob(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task);
  /** Interposed core get (Method::kGetBlob, core task struct): local/primary
   *  probe, replica fallback for a dropped primary, then best-effort
   *  primary re-cache and node-local cache population. */
  clio::run::TaskResume GetBlob(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task);
  /** Interposed size probe (Method::kGetBlobSize): reports the blob's
   *  LOGICAL size — a dropped primary answers with its best replica's size,
   *  so size-then-read callers still reach the replica-serving GetBlob. */
  clio::run::TaskResume GetBlobSize(
      clio::run::shared_ptr<clio::cte::core::GetBlobSizeTask> &task);
  /** Periodic async write-through driver (Method::kReplicateSweep): drains
   *  the pending-replication set by re-copying each dirty blob's CURRENT
   *  primary into the persistent replica set (ReplicateOne per blob). */
  clio::run::TaskResume ReplicateSweep(
      clio::run::shared_ptr<ReplicateSweepTask> &task);
  /** Interposed batched put (Method::kMultiPutBlob): the batch runs on the
   *  core verbatim (primaries), then each record is written through to the
   *  persistent replica set — the deferred-put pipeline (#862/#878) ships
   *  small records this way, and letting it bypass the write-through would
   *  silently strip durability from every async caller. */
  clio::run::TaskResume MultiPutBlob(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task);
  /** Interposed fsync (Method::kSyncTag, broadcast): bring this container's
   *  pending replicas of the tag up to date, then run the core's sync. When
   *  every one is current the core is told so (kSyncReplicasCurrent) and
   *  does not also move primaries that have a durable replica (#1143). */
  clio::run::TaskResume SyncTag(
      clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task);
  /** Interposed tag xattr op (Method::kTagXattr): runs on the core here;
   *  a set or delete that succeeds is then applied to the copies on the
   *  next remote_copies_ live containers, so a stand-in for a dead owner
   *  holds the owner's tag xattrs (hash_fs inode records). Gets and lists
   *  are read from this container only. */
  clio::run::TaskResume TagXattr(
      clio::run::shared_ptr<clio::cte::core::TagXattrTask> &task);

  // ---- Container virtuals (defined in autogen/replication_lib_exec.cc) ----
  /** Recovering start (a plain `clio_run start`): Create pulls the handoff. */
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id = 0) override;
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                    const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
                   const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method,
                                             clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method,
                                           clio::run::shared_ptr<clio::run::Task> &orig,
                                           bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;

 private:
  /**
   * Copy one blob's primary bytes into replica `replica_idx`, chunked so a
   * large blob never needs a blob-sized bounce buffer. rc uses ReplicateBlob's
   * return-code space: 2 alloc failure, 10+x GetBlobSize, 20+x GetBlob,
   * 30+x PutBlob.
   */
  clio::run::TaskResume ReplicateOne(const TagId &tag_id,
                                     const std::string &blob_name,
                                     int replica_idx,
                                     const Context &context,
                                     clio::run::u64 &bytes_copied,
                                     clio::run::u32 &rc,
                                     float put_score = -1.0f);

  /**
   * Copy replica `replica_idx`'s FULL contents back into the primary,
   * sequentially from offset 0 in bounded chunks, so an interruption leaves
   * a valid prefix (future CachedGets treat uncovered ranges as misses).
   * Best-effort: a failed chunk stops the copy without failing the read that
   * triggered it. recached reports bytes restored.
   */
  // ---- remote copies and failover (replication_remote.cc) ----
  /** Delete a blob; at its owner, also its remote copies. */
  clio::run::TaskResume DelBlob(
      clio::run::shared_ptr<clio::cte::core::DelBlobTask> &task);
  /** Truncate a blob; at its owner, also its remote copies. */
  clio::run::TaskResume TruncateBlob(
      clio::run::shared_ptr<clio::cte::core::TruncateBlobTask> &task);
  /** Hand back to `owner_` every blob this container changed for it. */
  clio::run::TaskResume HandoffPull(clio::run::shared_ptr<HandoffPullTask> &task);
  /** Periodic: hand changes back to owners that are alive again. */
  clio::run::TaskResume HandoffSweep(
      clio::run::shared_ptr<HandoffSweepTask> &task);
  /** Periodic: refill stores that came back empty (#1606). */
  clio::run::TaskResume Refill(clio::run::shared_ptr<RefillTask> &task);
  /** A stand-in hands one change of a blob owned here back (#1592). */
  clio::run::TaskResume HandoffPush(
      clio::run::shared_ptr<HandoffPushTask> &task);
  /** The original PutBlob: primary plus this node's replicas. */
  clio::run::TaskResume PutBlobLocal(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task);
  /** The original MultiPutBlob: primary batch plus this node's replicas. */
  clio::run::TaskResume MultiPutBlobLocal(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task);

  /**
   * Copy a replica back into the primary, sequentially from offset 0, so
   * the DRAM fast path is restored after the primary was dropped or lost.
   * Best-effort: stops at the first failed chunk, leaving a valid prefix.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param replica_idx replica index to read (0 = that container's primary)
   * @param rep_size stored size of the copy being read
   * @param recached bytes copied so far (output)
   * @param from where the copy lives: this container (Local, a local
   *        replica) or a successor's primary (DirectId, the remote copy)
   */
  clio::run::TaskResume RecachePrimary(
      const TagId &tag_id, const std::string &blob_name, int replica_idx,
      clio::run::u64 rep_size, clio::run::u64 &recached,
      const clio::run::PoolQuery &from = clio::run::PoolQuery::Local());

  /**
   * Restore a primary that lost its bytes (a restart dropped its RAM-tier
   * blocks, #1161) from the remote copy that just served a read of it, so
   * later reads are local again. Under the blob's write token, and only if
   * the primary still does not cover the range: a writer that refilled it
   * meanwhile keeps its newer bytes. Best-effort.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param remote_c the container whose copy served the read
   * @param end the end of the range the read needed covered
   * @param round the comparison this is part of (CompareStates::Begin): not
   *        done if the blob was changed here since. 0: none
   */
  clio::run::TaskResume HealPrimaryFromRemote(const TagId &tag_id,
                                              const std::string &blob_name,
                                              clio::run::u32 remote_c,
                                              clio::run::u64 end,
                                              clio::run::u64 round = 0);

  /**
   * After a recovering start, the first time a blob this container owns is
   * sized or read: compare the primary's stored bytes with the remote copy's
   * and heal the primary if the copy holds more (#1164). The owner's
   * persisted layout can lag its remote copy after a SIGKILL -- the copy is
   * written through before a put is acked, the WAL may not have reached the
   * disk -- so until reconciled the primary looks complete at an old size
   * and anyone sizing a copy from it builds a short one. Once per blob, and
   * again as long as a node that may hold a copy has not answered (#1602),
   * unless the blob was changed here in between (CompareStates).
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param healed set true when the primary was re-cached from a copy
   */
  clio::run::TaskResume ReconcilePrimaryWithRemote(const TagId &tag_id,
                                                   const std::string &blob_name,
                                                   bool &healed);

  /**
   * A blob this container owns is about to change: a comparison with its
   * copies that is running must not fetch one any more.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   * @param hold armed if given: the change removes bytes, and no comparison
   *        starts until the hold ends, after the copies were dealt with
   * @return whether the copy may be being fetched right now. A change that
   *         does not take the blob's write token must AwaitFetch() then
   */
  bool NoteCompareChange(const TagId &tag_id, const std::string &blob_name,
                         CompareStates::Hold *hold);

  /** NoteCompareChange() for every record of a batch.
   *  @param batch the records, all owned here
   *  @return one hold per record */
  std::unique_ptr<CompareStates::Hold[]> NoteBatchChange(
      const clio::cte::core::MultiPutBatchView &batch);

  /**
   * Wait until nobody holds a blob's write token, so a fetch of its copy that
   * was running when a change was noted cannot land after that change.
   * @param tag_id the blob's tag
   * @param blob_name the blob's name
   */
  clio::run::TaskResume AwaitFetch(const TagId &tag_id,
                                   const std::string &blob_name);

  /** @return whether a copy of a blob owned here missed a change and may
   *  still lack it: nothing may be fetched from it.
   *  @param tag the blob's tag
   *  @param name the blob's name */
  bool CopyMissedChange(const TagId &tag, const std::string &name);

  /** A blob owned here whose bytes this node lost with its store while the
   *  copy is known to be older (MissedList::Unknown): fetch it from a copy
   *  that missed nothing, if there is one.
   *  @param tag the blob's tag
   *  @param name the blob's name
   *  @param unknown set to whether nobody has the current bytes: reading or
   *         changing a part of the blob must fail */
  clio::run::TaskResume CheckUnknown(const TagId &tag, const std::string &name,
                                     bool *unknown);

  /** List the copies of a blob owned here as having missed a change.
   *  @param tag the blob's tag
   *  @param name the blob's name
   *  @param except a container whose copy is current
   *  @param down only copies whose node is down: a change that is about to be
   *         made, so that a crash right after it does not lose the note */
  void NoteCopiesMissed(const TagId &tag, const std::string &name,
                        clio::run::u32 except, bool down = false);

  /** @return the sizes of the lists about copies, as JSON */
  std::string CopyLists();

  /** Delete `holder`'s copy of a blob this owner no longer has.
   *  @param tag the blob's tag
   *  @param name the blob's name
   *  @param holder the container that holds the copy
   *  @param ok set to whether the copy is gone (or never was there) */
  clio::run::TaskResume DeleteCopy(TagId tag, std::string name,
                                   clio::run::u32 holder, bool &ok);

  /**
   * Before a primary write that starts at `write_off`: if the primary holds
   * fewer than `write_off` bytes but a replica holds more (the primary's
   * volatile blocks were dropped by a restart), copy that replica back into
   * the primary first. Otherwise the write would re-grow the primary over
   * [0, write_off) with unfilled blocks, which then shadow the intact
   * replica: every read of that range returns zeros.
   * @param tag_id blob's tag
   * @param blob_name blob name
   * @param write_off lowest offset the pending write touches
   * @param ok out: false when a replica holds bytes below write_off that
   *        could not be copied back (no room in any tier): the write must
   *        not go ahead, or reads of those bytes would return zeros
   */
  clio::run::TaskResume RefillPrimaryBeforeWrite(const TagId &tag_id,
                                                 const std::string &blob_name,
                                                 clio::run::u64 write_off,
                                                 bool &ok);

  /**
   * Take the replication write token of every blob in `keys` (BlobKey),
   * waiting while any is held. Taken all at once, so two batches with
   * overlapping blobs cannot deadlock. Serializes the refill of a dropped
   * primary from its replica, the primary put and the replica puts (and a
   * read's re-cache of the primary): a refill or re-cache copies the
   * replica's bytes into the primary and must not land over a write
   * acknowledged meanwhile.
   * @param keys blob keys (deduplicated by the callee)
   */
  clio::run::TaskResume LockBlobs(std::vector<std::string> keys);
  /**
   * Release tokens taken by LockBlobs.
   * @param keys the same keys
   */
  void UnlockBlobs(const std::vector<std::string> &keys);
  /** @return the write-token key of a blob */
  static std::string BlobKey(const TagId &tag, const std::string &name) {
    return std::to_string(tag.major_) + "." + std::to_string(tag.minor_) +
           "." + name;
  }

  /**
   * Populate THIS node's local cache copy of a remote blob (issue #886
   * distributed coherence): chunked copy of the owner's primary into the
   * LOCAL container (PoolQuery::Local puts), then register this node with
   * the owner (RegisterReplicaContainer) so the next primary write
   * invalidates the copy. Best-effort — a failed chunk abandons the local
   * copy without failing the read that triggered it, and registration only
   * happens after a COMPLETE copy (a partial local copy is never served
   * because CachedGet requires coverage, but registering it would earn a
   * pointless invalidation).
   * @param version out: the blob version every chunk was read at (0 if the
   *        core reported none); registration passes it so the owner can
   *        reject a copy a concurrent write already superseded
   */
  clio::run::TaskResume CacheLocalCopy(const TagId &tag_id,
                                       const std::string &blob_name,
                                       clio::run::u64 total,
                                       bool &cached,
                                       clio::run::u64 *version);

  /** Lazily bind the core client (compose next_pool_id, default kCtePoolId) */
  clio::cte::core::Client *GetCoreClient();

  // CorePoolId/CoreContainer/ForwardToCore + the lib_exec dispatch
  // defaults come from clio::cte::core::CoreInterposer (shared base).

  /** Mark a blob dirty for the async write-through (deduped by key). */
  void EnqueueReplication(const TagId &tag_id, const std::string &blob_name);

  ReplicationConfig config_;
  clio::cte::core::SharedClient core_client_;

  /** Async write-through state (issue #886): blobs whose primary is newer
   *  than their replicas, keyed "major.minor.blob" so rapid overwrites of
   *  one blob coalesce into a single pending entry. The sweep swaps the map
   *  out under the lock and replicates outside it; a put racing the sweep
   *  simply re-inserts and is caught next period. */
  std::mutex pending_mtx_;
  std::unordered_map<std::string, std::pair<TagId, std::string>> pending_;
  /** Sweeps started / finished (ReplicateSweep numbers each run): a barrier
   *  waits for the sweep that may hold entries it swapped out. */
  std::atomic<clio::run::u64> sweeps_started_{0};
  std::atomic<clio::run::u64> sweeps_done_{0};

  /**
   * Write one blob's current primary to each of its num_replicas durable
   * replicas.
   * @param tag_id the blob's tag
   * @param blob_name the blob
   * @param ok OUT false if a replica could not be written (a deleted blob
   *        counts as done)
   */
  clio::run::TaskResume ReplicateAllCopies(const TagId &tag_id,
                                           const std::string &blob_name,
                                           bool &ok);
  /**
   * The SyncTag barrier: replicate every pending blob of one tag on this
   * container, after any sweep that took entries out of the pending set has
   * finished with them.
   * @param tag_id the tag being synced
   * @param current OUT true when every pending replica of the tag was written
   */
  clio::run::TaskResume FlushTagReplicas(const TagId &tag_id, bool &current);

  // ---- remote copies and failover (replication_remote.cc) ----
  /** A blob changed here while its owner was down. */
  struct HandoffEntry {
    TagId tag_;
    std::string name_;
    bool deleted_ = false;
    /** Which change this is: a push clears the entry only if no newer
     *  change replaced it meanwhile, and the owner can refuse it by name. */
    ChangeId id_;
    /** When it was made. Sent as an age, so the owner can tell it from a
     *  newer change of its own. */
    SteadyNs at_ = 0;
    /** at_ is known. Not so for records from before #1579. */
    bool timed_ = true;
    /** The filesystem's own metadata (Context::kMetaBlob). */
    bool meta_ = false;
    /** End of the furthest byte written here; ~0 when unknown. */
    clio::run::u64 cover_ = ~0ull;
  };
  /** Hand-back pushes applied / refused here (LogHandback). */
  std::atomic<clio::run::u64> handbacks_applied_{0};
  std::atomic<clio::run::u64> handbacks_refused_{0};
  /** Names the changes made here for other owners (handoff_mu_). */
  ChangeIds change_ids_;
  /** Owners a PushHandoff is running for (handoff_mu_): the sweep and an
   *  owner's pull must not push the same blobs at once. */
  std::unordered_set<clio::run::u32> pushing_;
  /** Blobs whose copy on a holder container missed a change (the holder was
   *  down or the operation failed). HandoffSweep brings the holder up to date
   *  once it is alive; until then nothing is fetched from its copy. */
  MissedList missed_;
  /** Equal items of one kind: how many, their bytes, a checksum of all. */
  struct KindSum {
    clio::run::u64 count_ = 0, bytes_ = 0, sum_ = 0;
  };
  /** What a comparison with a holder found. */
  struct PassResult {
    std::map<std::string, KindSum> kinds_;  ///< equal ones
    clio::run::u64 differ_ = 0;     ///< repaired, to be compared again
    clio::run::u64 changing_ = 0;   ///< written all the time; sent once more
    clio::run::u64 left_over_ = 0;  ///< copies of what was deleted (#1725)
    clio::run::u64 lost_ = 0;       ///< lost here, and the copy is older
    std::string example_;           ///< one that is not equal, for the log
    /** Look again at what one side has not: it may be on its way. */
    bool patient_ = false;
  };
  /**
   * Refilling stores that came back empty (replication_refill.cc, #1606).
   * Every store has a random id, made once. What its originals and copies
   * are complete for is kept with it, by that id: a replaced disk has
   * another one, and so nothing that is complete.
   */
  struct RefillState {
    std::mutex mu_;
    std::string store_;  ///< this store's id; empty: not known yet
    /** Every blob and record owned here is here. */
    std::atomic<bool> originals_{false};
    /** Every copy was complete once, on some store of this container. */
    bool whole_once_ = false;
    /** It was, and no holder can confirm that it had everything when this
     *  store was replaced: something may be gone. */
    bool lost_ = false;
    /** Copies: per holder, the store that got all of this owner's. */
    std::unordered_map<clio::run::u32, std::string> complete_;
    /** Per holder: the store found equal to this one, in this run. */
    std::unordered_map<clio::run::u32, std::string> equal_;
    /** This store began empty and not everything is known to be back: what
     *  is not here may still exist. */
    std::atomic<bool> new_{false};
    /** Per holder: what the last comparison found. */
    std::unordered_map<clio::run::u32, PassResult> last_;
    /** No holder answers an operation that needs one, since when. */
    bool no_answer_ = false;
    std::chrono::steady_clock::time_point no_answer_since_, next_refusal_log_;
    /** A pass that is running: which holder, listed and done so far. */
    clio::run::u32 with_ = 0;
    std::atomic<bool> pulling_{false}, pushing_{false};
    /** A pass that likely finds nothing to send: the first one after an
     *  update. Slower, and only on some nodes at once. */
    std::atomic<bool> checking_{false};
    clio::run::u64 total_ = 0, done_ = 0, sent_ = 0;
    /** Pace(): when the next bytes may be read. */
    std::chrono::steady_clock::time_point next_read_;
    std::chrono::steady_clock::time_point next_ask_, next_tell_;
  };
  RefillState refill_;
  /** How often holders are asked which store they have (ms). */
  static constexpr clio::run::u64 kAskStoreMs = 3000;
  /** How often all other containers are told that this one was whole (ms). */
  static constexpr clio::run::u64 kTellWholeMs = 30000;
  /** What another container says of its store and of this owner. */
  struct StoreInfo {
    std::string id_;         ///< its store's id; empty: no answer (yet)
    bool has_ = false;       ///< it has every copy of this owner
    bool whole_ = false;     ///< this owner was whole once
    bool checking_ = false;  ///< it runs a checking pass
  };
  /** Ask a container about its store (AnswerStore).
   *  @param c the container
   *  @param out OUT the answer; id_ is empty when there was none */
  clio::run::TaskResume AskStore(clio::run::u32 c, StoreInfo &out);
  /** Answer AskStore. @param owner the container that asks */
  clio::run::TaskResume AnswerStore(const std::string &owner,
                                    std::string &answer);
  /** Read or make this store's id, and read what is complete for it.
   *  @param ok false when the core cannot answer yet */
  clio::run::TaskResume LoadRefillState(bool &ok);
  /** Read a note of this store.
   *  @param key which one
   *  @param value OUT the note, empty when there is none
   *  @param ok OUT false when it could not be read */
  clio::run::TaskResume GetNote(const std::string &key, std::string &value,
                                bool &ok);
  /** Write a note to a store and commit that store: what it took before the
   *  note is durable with it.
   *  @param key which one
   *  @param value the note; empty removes it
   *  @param c the container
   *  @param ok OUT whether it is durable */
  clio::run::TaskResume PutNote(const std::string &key,
                                const std::string &value,
                                clio::run::u32 c, bool &ok);
  /** Before anything is served: is this store a new one (refill_.new_)? */
  clio::run::TaskResume LookAtStore();
  /** Parts that lists of keys are split into. */
  static constexpr clio::run::u32 kListKeyParts = 16;
  /** Parts of all lists: the core's, then the keys'. */
  static constexpr clio::run::u32 kOwnedParts =
      clio::cte::core::kTagListBlobParts + kListKeyParts;
  /** List what this store holds of an owner.
   *  @param owner the owner's container
   *  @param part which part of the list, below kOwnedParts
   *  @param out OUT the blobs and tag xattrs
   *  @param ok OUT false when the part is not whole */
  clio::run::TaskResume ListHere(clio::run::u32 owner, clio::run::u32 part,
                                 std::vector<MissedList::Blob> &out, bool &ok);
  /** ListHere of a holder, for this owner; its own count must fit. */
  clio::run::TaskResume ListThere(clio::run::u32 holder, clio::run::u32 part,
                                  std::vector<MissedList::Blob> &out,
                                  bool &ok);
  /** Answer ListThere. @param query "<owner> <part>" */
  clio::run::TaskResume AnswerList(const std::string &query,
                                   std::string &answer);
  /** What either side has of this owner's part, each item once. */
  clio::run::TaskResume ListBoth(clio::run::u32 holder, clio::run::u32 part,
                                 std::vector<MissedList::Blob> &out, bool &ok);
  /** Start a pass (refill_): count what it has to go through.
   *  @param pull bring originals back, else complete the copies
   *  @param holder the other container
   *  @param ok OUT false when the list is not whole */
  clio::run::TaskResume BeginPass(bool pull, clio::run::u32 holder, bool &ok);
  /** End the pass, and log it. @param ok how it went */
  void EndPass(bool ok);
  /** Keep a pass below refill_mb_per_s (a quarter of it while checking).
   *  @param bytes read since the last call; an item counts at least 16 KiB */
  clio::run::TaskResume Pace(clio::run::u64 bytes);
  static constexpr clio::run::u64 kNoSum = ~0ULL;
  /** Instead of the hash, with length kNoSum: it is here but not readable. */
  static constexpr clio::run::u64 kSumDamaged = 1;
  /** Length and hash of an item in one store. */
  struct Sum {
    clio::run::u64 size_ = kNoSum, hash_ = kNoSum;
    bool Readable() const { return size_ != kNoSum; }
    bool Absent() const { return size_ == kNoSum && hash_ != kSumDamaged; }
    bool operator==(const Sum &o) const {
      return size_ == o.size_ && hash_ == o.hash_;
    }
  };
  /** An item of a comparison. */
  struct Compared {
    MissedList::Blob item_;
    Sum here_, there_;
    bool changing_ = false;  ///< it changed here between two looks
  };
  /** Sums of blobs and tag xattrs in this store.
   *  @param list what is asked for
   *  @param out OUT two u64 each: Sum's */
  clio::run::TaskResume SumHere(const std::vector<MissedList::Blob> &list,
                                std::vector<clio::run::u64> &out);
  /** SumHere of one blob. @param out INOUT two u64, kNoSum before */
  clio::run::TaskResume SumBlob(const MissedList::Blob &b,
                                clio::run::u64 *out);
  /** SumHere of a holder. @param ok OUT false when it did not answer */
  clio::run::TaskResume SumThere(clio::run::u32 holder,
                                 const std::vector<MissedList::Blob> &list,
                                 std::vector<clio::run::u64> &out, bool &ok);
  /** Leave in a list what differs, also when looked at again.
   *  @param holder the container compared with
   *  @param list INOUT the items
   *  @param res INOUT the equal ones are added
   *  @param ok OUT false when the holder did not answer */
  clio::run::TaskResume FindDifferent(clio::run::u32 holder,
                                      std::vector<Compared> &list,
                                      PassResult &res, bool &ok);
  /** Compare some items with a holder's copies and repair what differs.
   *  @param pull what is missing here was lost, not deleted */
  clio::run::TaskResume CompareBatch(clio::run::u32 holder, bool pull,
                                     const std::vector<MissedList::Blob> &batch,
                                     PassResult &res, bool &ok);
  /** Compare everything this owner has, or a holder has of it. */
  clio::run::TaskResume ComparePass(clio::run::u32 holder, bool pull,
                                    PassResult &res, bool &ok);
  /** ComparePass until one finds no difference.
   *  @param ok OUT whether one did: both sides are the same */
  clio::run::TaskResume CompareUntilEqual(clio::run::u32 holder, bool pull,
                                          bool &ok);
  /** Part of "copies" of Monitor: a comparison's result. */
  static std::string ComparedJson(const PassResult &res);
  /** Wait for this container's turn to check: a quarter of all at once.
   *  @param go OUT false: not now */
  clio::run::TaskResume TurnToCheck(bool &go);
  /** Bring back what this owner lost with its store, from all holders, and
   *  decide whether everything is here (refill_.originals_, lost_). */
  clio::run::TaskResume RestoreOriginals();
  /** Bring back what one holder has.
   *  @param holder the container with the copies
   *  @param ok OUT whether everything it has is here now */
  clio::run::TaskResume PullOriginals(clio::run::u32 holder, bool &ok);
  /** Bring back one blob, unless it is here (see PullOriginals). */
  clio::run::TaskResume PullBlob(TagId tag, std::string name,
                                 clio::run::u32 holder, bool &ok,
                                 clio::run::u64 *copied = nullptr);
  /** PullBlob or, with the tag's token taken, PullXattr. */
  clio::run::TaskResume PullItem(MissedList::Blob item, clio::run::u32 holder,
                                 bool &ok);
  /** Bring one holder's copies up to date, and note it when they are. */
  clio::run::TaskResume RestoreCopies(clio::run::u32 holder);
  /** Tell all containers that this owner was whole: should its store and a
   *  holder's be lost later, they know that something is gone. */
  clio::run::TaskResume TellWhole();
  /** Answer a Monitor query of this file.
   *  @param query the query
   *  @param answer OUT the answer; empty when it is another query */
  clio::run::TaskResume MonitorRefill(std::string query, std::string &answer);
  /** "copies" of Monitor: whether every copy is complete, as JSON. Asks the
   *  holders which store they have now. */
  clio::run::TaskResume CopiesStatus(std::string &out);
  /** @return whether RestoreOriginals is not through: it must not bring back
   *  what is being deleted */
  bool Restoring() const {
    return is_restart_ && config_.remote_copies_ > 0 &&
           !refill_.originals_.load(std::memory_order_acquire);
  }
  /** @return whether this store may lack something this owner had */
  bool OriginalsMissing() const { return refill_.new_ && Restoring(); }
  /** Tokens of LockBlobs, given back at the end of the scope. */
  struct HeldTokens {
    Runtime *rt_ = nullptr;
    std::vector<std::string> keys_;
    ~HeldTokens() {
      if (rt_ != nullptr) rt_->UnlockBlobs(keys_);
    }
  };
  /** Before an operation on a blob this owner's store may have lost: bring
   *  it back. "Not here" would be taken for "there is none".
   *  @param ok OUT false when no holder answered: the operation must fail */
  clio::run::TaskResume BeforeOwnerChange(TagId tag, std::string name,
                                          bool &ok);
  /** The same for a tag's xattrs; also keeps PullXattr off the tag until
   *  `held` ends.
   *  @param key the key, empty for all
   *  @param ok OUT false when no holder answered: the operation must fail */
  clio::run::TaskResume BeforeOwnerXattr(TagId tag, std::string key,
                                         HeldTokens &held, bool &ok);
  /** Bring back one key of a tag, or all if it is empty. */
  clio::run::TaskResume FetchXattrs(TagId tag, std::string key,
                                    clio::run::u32 holder, bool &ok);
  /** No holder answered an operation. @return whether it has to fail */
  bool GiveUpFetch();
  /** A holder answered. */
  void FetchAnswered() {
    std::lock_guard<std::mutex> g(refill_.mu_);
    refill_.no_answer_ = false;
  }
  /** The token that guards a tag's xattrs (LockBlobs). */
  static std::string XattrToken(const TagId &tag) {
    return "xattr/" + BlobKey(tag, std::string());
  }
  /** Bring back one tag xattr, unless the tag has it here. The caller holds
   *  the tag's XattrToken. */
  clio::run::TaskResume PullXattr(TagId tag, std::string key,
                                  clio::run::u32 holder, bool &ok);
  /** NoteRemirror() calls, to look at the list's size now and then. */
  std::atomic<clio::run::u64> missed_notes_{0};
  /** Missed blobs brought up to date per commit at the holder. */
  static constexpr size_t kCatchUpBatch = 1024;
  std::mutex remirror_mu_;
  /** Per holder: when its re-copies may next be tried, and the current
   *  backoff (ms). A holder that copied nothing in a whole pass (e.g. its
   *  disk tier is full) is retried with exponential backoff instead of every
   *  sweep: retrying each failed blob every 500 ms re-sent the same MiB
   *  thousands of times and loaded a full node further (#1459).
   *  Guarded by remirror_mu_. */
  std::unordered_map<clio::run::u32,
                     std::pair<std::chrono::steady_clock::time_point,
                               clio::run::u64>>
      remirror_backoff_;
  /**
   * @param owner the blob's owner container
   * @param tag   the blob's tag
   * @param name  the blob's name
   * @return whether this node changed the blob as `owner`'s stand-in and
   *         has not handed that change back yet (takes handoff_mu_)
   */
  bool HoldsChangeFor(clio::run::u32 owner, const TagId &tag,
                      const std::string &name);
  /** Remember that `holder`'s copy of (tag, name) is stale. */
  void NoteRemirror(clio::run::u32 holder, const TagId &tag,
                    const std::string &name);
  /** @param holder a container that missed changes
   *  @return whether it is alive and its backoff has passed */
  bool CatchUpDue(clio::run::u32 holder);
  /** Bring one holder up to date with the blobs it missed, and commit them
   *  there: only then may the entries go.
   *  @param work the holder and its blobs (MissedList::Take) */
  clio::run::TaskResume CatchUpHolder(const MissedList::Work &work);
  /** Record a holder's re-copy pass: reset its backoff after any success,
   *  double it (1 s .. 60 s) after a pass that copied nothing.
   *  @param holder the container re-copied to
   *  @param done blobs copied
   *  @param total blobs tried */
  void NoteRemirrorPass(clio::run::u32 holder, clio::run::u32 done,
                        size_t total);
  /** What came of sending a holder one tag xattr it missed. */
  enum class XattrSent { kDone, kFailed, kKept };
  /**
   * Send `holder` this owner's value of one tag xattr, or its absence.
   * @param tag the tag
   * @param key the xattr's key
   * @param holder the container
   * @param out kDone: the holder has it. kKept: the holder changed it itself
   *        while it stood in for this node and keeps that; nothing was
   *        overwritten
   */
  clio::run::TaskResume SendXattr(TagId tag, std::string key,
                                  clio::run::u32 holder, XattrSent &out);
  /**
   * Send `holder` a tag xattr it missed; an empty key means that every xattr
   * of the tag was removed.
   * @param tag the tag
   * @param key the xattr's key, or empty
   * @param holder the container
   * @param out see SendXattr
   */
  clio::run::TaskResume ReMirrorXattr(TagId tag, std::string key,
                                      clio::run::u32 holder, XattrSent &out);
  /** TagXattr of a new tag's first record (kTagXattrNewTag, #1727). The
   *  copies are asked before this owner stores it: one that lost its disk
   *  has nothing of a tag in use, and must not hold the new record under it,
   *  not even until the copy says no.
   *  @param task the request; its return code is kTagXattrExistsRc, with
   *         nothing changed, when the tag is in use here or on a copy
   *  @param tag its tag
   *  @param key its key
   *  @param value its value */
  clio::run::TaskResume TagXattrNewTag(
      clio::run::shared_ptr<clio::cte::core::TagXattrTask> &task, TagId tag,
      std::string key, std::string value);
  /** How much ReMirror() has to copy. A primary that was dropped or lost
   *  bytes in a restart is refilled from this node's replicas first.
   *  @param tag the blob's tag
   *  @param name the blob's name
   *  @param size its bytes; 0 when it is deleted or cut to nothing
   *  @param ok false when that can't be told, or bytes of it are lost */
  clio::run::TaskResume SizeToMirror(const TagId &tag, const std::string &name,
                                     clio::run::u64 *size, bool *ok);
  /** Re-copy (tag, name) from this owner's primary to `holder`.
   *  @param ok true when copied (or the blob is gone). False also when this
   *         owner lost bytes of it: the copy then stays listed as older */
  clio::run::TaskResume ReMirror(TagId tag, std::string name,
                                 clio::run::u32 holder, bool &ok);
  /** False on a restarted container until its hand-back pull finished:
   *  until then client writes of the blobs it owns wait (#1154). */
  std::atomic<bool> handed_back_{true};
  /** Longest a client task waits for the hand-back (ms). */
  static constexpr clio::run::u64 kHandbackWaitMs = 120000;
  /** How long a restarting owner's Create waits for its peers' hand-back
   *  pulls (s) before handing the stragglers to the sweep: Create (and so
   *  compose and every mount on the node) must not hang on one peer (#1285).
   *  Short on purpose: a peer whose own push into this pool is queued behind
   *  this Create cannot answer until Create returns. */
  static constexpr int kHandoffPullWaitS = 5;
  /** Pulls Create sent that had not answered when it returned (pull_mu_).
   *  handed_back_ stays false -- owned-blob client tasks keep waiting in
   *  AwaitHandback -- until they all answer or kHandbackWaitMs passes, so a
   *  slow peer delays only those tasks, never serves them stale data early. */
  std::vector<std::pair<clio::run::u32,
                        clio::run::Future<HandoffPullTask>>> pending_pulls_;
  std::chrono::steady_clock::time_point pull_deadline_;
  std::mutex pull_mu_;
  /** Settle pending_pulls_ (from the sweep): log the answered ones and set
   *  handed_back_ once none remain or the deadline passed. */
  void SettlePendingPulls();
  /**
   * Hold a client write of a blob this container owns until it has pulled
   * back what its
   * stand-ins changed while it was down. A write accepted before that was
   * overwritten by the older stand-in copy, and a truncate in the hand-back
   * cut a newer full page short (#1154). Hand-backs (HandoffPush) do not
   * come this way.
   */
  clio::run::TaskResume AwaitHandback();
  /** @return containers in this pool. */
  clio::run::u32 NumContainers() const;
  /** @return the container that owns a blob by hash. */
  clio::run::u32 OwnerOf(const TagId &tag, const std::string &name) const;
  /** @return true if `container`'s node is alive. */
  bool ContainerAlive(clio::run::u32 container) const;
  /**
   * Warn (rate-limited) about a read no copy could serve, unless the blob is
   * simply absent: no primary bytes, no replica, a live owner (a hole or a
   * deleted blob answers "no such blob" natively).
   * @param task the failed read
   * @param blob_name its blob name
   * @param lo first requested byte
   * @param end end of the requested range
   * @param primary_size the local primary's logical size
   * @param primary_unreadable the primary's device could not serve it
   * @param any_replica some local replica holds bytes of the blob
   */
  void LogUnservedRead(const clio::cte::core::GetBlobTask &task,
                       const std::string &blob_name, clio::run::u64 lo,
                       clio::run::u64 end, clio::run::u64 primary_size,
                       bool primary_unreadable, bool any_replica);
  /**
   * Record a change made here on behalf of a dead owner.
   * @param owner the owner container
   * @param tag blob's tag
   * @param name blob name
   * @param deleted true for a delete, false for a write/truncate
   * @param meta the blob is the filesystem's own metadata
   * @param end end of the range written; ~0 when unknown
   */
  void NoteHandoff(clio::run::u32 owner, const TagId &tag,
                   const std::string &name, bool deleted, bool meta = false,
                   clio::run::u64 end = ~0ull);
  /**
   * Record a change applied here as the blob's owner. Older changes a
   * stand-in still holds are void from now on. While there may be some, the
   * record is logged before the operation is answered.
   * @param tag blob's tag
   * @param name blob name
   * @param began SteadyNow() when the operation started, or when a cache
   *        above took the write it now flushes
   * @param hold the operation's hold, ended here; may be null
   * @return false if it could not be logged: the operation must fail, since
   *         a restart could bring the older copy back
   */
  bool OwnerChanged(const TagId &tag, const std::string &name, SteadyNs began,
                    OwedHold *hold);
  /**
   * Whether a write a cache above took at `written` came too late: a stand-in
   * changed the blob after that. Waits for the peers' lists first.
   * @param key blob key
   * @param written when the cache took the write
   * @param newer OUT true: the write must not be applied
   */
  clio::run::TaskResume PutSuperseded(std::string key, SteadyNs written,
                                      bool *newer);
  /** An acknowledged write of this tag was dropped: its fsyncs must say so.
   * @param tag the blob's tag */
  void NoteDropped(const TagId &tag);
  /** @param tag a tag
   *  @return the id of the latest drop of one of its writes here, or 0 */
  clio::run::u64 DroppedId(const TagId &tag);
  /**
   * An operation is about to change a blob: while a stand-in may hand it
   * back, pushes of it wait until the operation ended. Does nothing if the
   * hold is armed already or the blob is not owned here.
   * @param tag blob's tag
   * @param name blob name
   * @param hold the operation's hold
   */
  void HoldChange(const TagId &tag, const std::string &name, OwedHold *hold);
  /** Log one change of this owner (owed_->mu_ held).
   * @param key blob key
   * @param at when it was made
   * @param voided stand-ins' changes it makes void
   * @return false if the record could not be written */
  bool LogOwnerChange(const std::string &key, SteadyNs at,
                      const std::vector<ChangeId> &voided);
  /** Log changes a peer's answer made void (owed_->mu_ held). */
  void LogVoided(
      const std::vector<std::pair<std::string, ChangeId>> &voided);
  /** @return the generation an owner's change is logged in now
   *  (owed_->mu_ held); see OwedBlobs::Changed */
  clio::run::u64 OwnerLogGen() const {
    return owner_log_clears_ + 1;
  }
  /** @return whether a stand-in may still hold a change of a blob owned
   *  here, or take one now. Costs a few loads and a look at the clock. */
  bool Exposed() const {
    return OwedRound() || unsettled_.load(std::memory_order_acquire) ||
           !CLIO_IPC->PeersHoldUsAlive(
               lapses_seen_.load(std::memory_order_acquire));
  }
  /** Open the owner log; on a restart, replay it. */
  void OpenOwnerLog();
  /** Open the list of changes copy holders missed (missed_). A restarted
   *  container takes it over, a fresh one discards it.
   *  @param rc 0, or why this node must not start: its core can't tell which
   *         store it has */
  clio::run::TaskResume OpenMissedLog(clio::run::u32 *rc);
  /** Read the id of this node's core store; a store without one gets one.
   *  @param id the id
   *  @param rc 0 or the return code of what failed */
  clio::run::TaskResume ReadStoreId(clio::run::u64 *id, clio::run::u32 *rc);
  /** Peers that may hold this owner dead, or did, can have taken changes:
   *  keep logging until each has said it owes nothing (owed_->mu_ held). */
  void NoteUnreachableLocked(const std::vector<clio::run::u32> &peers);
  /** Hold the hand-backs of every record of a batch while it is written.
   *  @param batch the records, all owned here
   *  @param holds receives one hold per record */
  void HoldBatch(const clio::cte::core::MultiPutBatchView &batch,
                 std::unique_ptr<OwedHold[]> *holds);
  /** After a batch was written here: log, hand back or mirror its records.
   *  @param began when the write started
   *  @param holds from HoldBatch() */
  clio::run::TaskResume FinishBatch(
      clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task,
      clio::cte::core::MultiPutBatchView &batch, SteadyNs began,
      OwedHold *holds);
  /** Empty the owner log when nothing in it is needed, or rewrite it once it
   *  has grown (owed_->mu_ held). */
  void TrimOwnerLogLocked();
  /** Make both logs survive power loss (fsync). @return false on failure */
  bool SyncChangeLogs();
  /**
   * Ask a container for a fresh list of what it owes, and take it in.
   * @param peer the container
   * @param ok set true if it answered
   */
  clio::run::TaskResume AskPeer(clio::run::u32 peer, bool *ok);
  /**
   * Log a hand-back push this owner applied or refused as stale. The
   * stand-in counts both as handed back, so only this tells them apart.
   * @param tag blob's tag
   * @param name blob name
   * @param off the pushed range's offset
   * @param age_plus_one the change's age at the stand-in, +1 (0 = unknown)
   * @param refused true: dropped, this owner's copy is newer
   * @param newer_by_ns how much newer (refused only)
   */
  void LogHandback(const TagId &tag, const std::string &name,
                   clio::run::u64 off, clio::run::u64 age_plus_one,
                   bool refused, clio::run::u64 newer_by_ns);
  // ---- what stand-ins owe this node after a rejoin (replication_owed.cc)
  /** An operation that may have to wait for an owed blob. */
  struct OwedOp {
    bool replace_ = false;      ///< a write that may replace the blob whole
    bool whole_ = false;        ///< replaces it whatever it holds
    bool delete_ = false;       ///< a delete (whole_ too)
    clio::run::u64 off_ = 0;
    clio::run::u64 size_ = 0;
    clio::run::u64 have_ = 0;   ///< bytes of the blob here
  };
  /** The outstanding question to one peer. */
  struct OwedAsk {
    bool sent_ = false;
    clio::run::Future<HandoffPullTask> fut_;
    SteadyNs sent_at_ = 0;
    OwedBlobs::Clock::time_point next_{};
  };
  std::shared_ptr<OwedState> owed_ = std::make_shared<OwedState>();
  std::unordered_map<clio::run::u32, OwedAsk> owed_asks_;  ///< owed_->mu_
  bool owed_lists_in_ = true;                           ///< owed_->mu_
  /** RejoinNoticeSeq() everything has been handed back for. */
  std::atomic<clio::run::u64> owed_done_seq_{0};
  /** Owners seen dead by the last sweep, and who stood in for each during
   *  its last absence (handoff_mu_). */
  std::unordered_set<clio::run::u32> absent_;
  std::unordered_map<clio::run::u32, std::set<clio::run::u32>> stood_in_;
  /** @return whether a rejoin is being settled. All an operation pays when
   *  none is: two loads and a compare. */
  bool OwedRound() const {
    return CLIO_IPC->RejoinNoticeSeq() !=
           owed_done_seq_.load(std::memory_order_acquire);
  }
  /** Record who stands in for each dead owner (every sweep). */
  void NoteStandIns();
  /** @return OwedList::Encode of what this container owes `owner` */
  std::string ListOwedTo(clio::run::u32 owner);
  /** Ask peers and take in answers, without waiting (owed_->mu_ held). */
  void StepOwedLocked();
  /** StepOwedLocked's questions. @param round a rejoin is being settled */
  void AskPeersLocked(const std::vector<clio::run::u32> &peers, bool round);
  /** StepOwedLocked's end of a round: time limit, and whether it is over. */
  void SettleRoundLocked(clio::run::u64 seq, OwedBlobs::Clock::time_point now);
  /**
   * Read a peer's answer.
   * @param peer the peer
   * @param task its completed HandoffPull
   * @param list receives its list
   * @return false if it failed, or the peer runs another version
   */
  bool TakeAnswer(clio::run::u32 peer, const HandoffPullTask &task,
                  OwedList *list);
  /**
   * Hold an operation on a blob this container owns until its hand-back
   * landed. Bounded; call only when OwedRound().
   * @param tag blob's tag
   * @param name blob name
   * @param op the operation
   * @param hold armed if the operation goes ahead because it replaces the
   *        blob: call Succeed() on it once it has. May be null if
   *        !op.replace_ && !op.whole_.
   * @param lost set true when the newer copy cannot be had now: fail with
   *        EIO. Not remembered, so the next operation tries again.
   */
  clio::run::TaskResume AwaitOwed(TagId tag, std::string name, OwedOp op,
                                  OwedHold *hold, bool *lost);
  /**
   * AwaitOwed for a write, which need not wait if it replaces the blob.
   * @param task the write
   * @param hold as AwaitOwed
   * @param lost as AwaitOwed
   */
  clio::run::TaskResume AwaitOwedPut(
      clio::run::shared_ptr<clio::cte::core::PutBlobTask> task, OwedHold *hold,
      bool *lost);
  /**
   * Test hook CLIO_TEST_REPLACE_FILE, "<ms> <ops to fail>": hold the first
   * operation that replaces an owed blob for ms, so a push can arrive
   * meanwhile, then fail it if it is listed. Call only for such operations.
   * @param op "put", "truncate" or "delete"
   * @param fail set true when the operation must fail
   */
  clio::run::TaskResume TestReplace(std::string op, bool *fail);
  /** A hand-back push the owner dropped: its own copy is newer. */
  static constexpr clio::run::u32 kHandoffStaleRc = 7741;
  /** A hand-back push the owner cannot take now: an operation replacing the
   *  blob is running. Not applied; stays in the stand-in's log. */
  static constexpr clio::run::u32 kHandoffBusyRc = 7742;
  /**
   * Test hook CLIO_TEST_LATE_PUSH_FILE: while that file names `op`, hold a
   * hand-back as if it were still on its way here.
   * @param op "write", "delete" or "truncate"
   */
  clio::run::TaskResume TestLatePush(std::string op);
  /** What the owner does with a hand-back push. */
  enum class Handback {
    kApply,
    kStale,  ///< this owner has replaced the blob since: drop it
    kBusy,   ///< an operation replacing it is running: send it again later
  };
  /**
   * Decide whether a hand-back may land. If its time cannot be told from
   * that of this owner's own change, its maker is asked, a few times; what
   * stays unclear is refused and logged with both times.
   * @param key blob key
   * @param id the change
   * @param age_plus_one its age, as in OwedList::Blob
   * @param received when it arrived
   * @param hold armed on kApply, for as long as the push is being applied
   * @param out the decision
   */
  clio::run::TaskResume AdmitHandback(std::string key, ChangeId id,
                                      clio::run::u64 age_plus_one,
                                      SteadyNs received, OwedHold *hold,
                                      Handback *out);
  /**
   * Delete this owner's remote copies of a blob.
   * @param tag blob's tag
   * @param name blob name
   * @param except a container that has deleted it already, or this one
   */
  clio::run::TaskResume MirrorDelete(TagId tag, std::string name,
                                     clio::run::u32 except);
  /**
   * Drop every node's cached copy of a blob this container just changed on
   * behalf of its dead owner: the owner tracks who holds copies, and this
   * stand-in does not know them, so it tells every live node.
   * @param tag blob's tag
   * @param name blob name
   */
  clio::run::TaskResume InvalidateCachedEverywhere(TagId tag,
                                                   std::string name);
  /**
   * Serve a read from this blob's remote copies (#1114): the owner is alive
   * but neither its primary nor its local replicas could be read (their
   * device is down -- with neighborhood > 1 they can share a dead
   * neighbor's disk). Reads the first live successor's shadow straight into
   * the task's buffers (every segment of a vectored read).
   * Also the path for a primary that came back SHORT after a restart (its
   * RAM-tier blocks died with the node, #1161): the device is fine but the
   * bytes are gone, and only a remote copy still holds them.
   * @param task the read (its pool query is left untouched)
   * @param served set true when a remote copy served every byte
   * @param served_by when non-null, receives the container that served
   */
  clio::run::TaskResume ReadRemoteCopy(
      clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task,
      bool &served, clio::run::u32 *served_by = nullptr);
  /**
   * Mirror one written range to this blob's remote copies (owner side).
   * @param tag blob's tag
   * @param name blob name
   * @param off offset of the range
   * @param size size of the range
   * @param data the bytes
   * @param score blob score
   * @param flags kCtePutReplace: the range is the whole blob, and a longer
   *        copy loses its tail; else 0
   */
  clio::run::TaskResume MirrorRange(TagId tag, std::string name,
                                    clio::run::u64 off, clio::run::u64 size,
                                    ctp::ipc::ShmPtr<> data, float score,
                                    clio::run::u32 flags = 0);
  /**
   * Test hook: hold a hand-back for CLIO_TEST_HANDOFF_PUSH_DELAY_MS (unset:
   * no delay), so a test can read at the owner after it rejoined and before
   * the stand-in's copy lands (#1564).
   * @param owner the owner the hand-back goes to
   */
  clio::run::TaskResume TestDelayPush(clio::run::u32 owner);
  /**
   * Hand back every change recorded for `owner` to it.
   * @param owner the returned owner
   * @param pushed receives the number of blobs handed back
   */
  clio::run::TaskResume PushHandoff(clio::run::u32 owner, clio::run::u32 *pushed);
  /**
   * Copy this container's shadow of one blob to its owner.
   * @param e the blob
   * @param owner owner container
   * @param ok receives true on success
   */
  clio::run::TaskResume PushOne(HandoffEntry e, clio::run::u32 owner, bool *ok);
  /**
   * Send the owner one piece of a hand-back.
   * @param e the change
   * @param owner owner container
   * @param op what the piece does
   * @param off offset of the bytes (kWrite)
   * @param size number of bytes, or the blob's length (kTruncate)
   * @param data the bytes (kWrite)
   * @return the sent task
   */
  clio::run::Future<HandoffPushTask> SendPush(
      const HandoffEntry &e, clio::run::u32 owner, HandoffPushTask::Op op,
      clio::run::u64 off = 0, clio::run::u64 size = 0,
      ctp::ipc::ShmPtr<> data = ctp::ipc::ShmPtr<>::GetNull());
  /** Client bound to THIS (replication) pool: mirrored ops run through the
   *  target node's replication container, so its local replicas apply. */
  clio::cte::core::Client *Self();
  clio::cte::core::SharedClient self_client_;
  /** Open the handoff log; on a restart, replay it into handoff_. */
  void OpenHandoffLog();
  /** Take in one record of it (handoff_mu_ held). */
  void ReplayHandoffLocked(clio::run::u32 type, const std::string &p);
  /**
   * Log one handoff change (a note or its completion).
   * @param type kHandoffNote or kHandoffDone
   * @param owner owner container
   * @param e the entry
   */
  void LogHandoff(clio::run::u32 type, clio::run::u32 owner,
                  const HandoffEntry &e);
  /** Rewrite the log as a snapshot of handoff_ once it has grown. Caller
   *  holds handoff_mu_. */
  void CompactHandoffLogLocked();
  static constexpr clio::run::u32 kHandoffNote = 1;
  static constexpr clio::run::u32 kHandoffDone = 2;
  /** The last ChangeId::boot_ used here: the next one is above it. */
  static constexpr clio::run::u32 kHandoffBoot = 3;
  /** Log bytes after which the handoff log is rewritten as a snapshot. */
  static constexpr clio::run::u64 kHandoffCompactBytes = 4ull << 20;
  std::mutex handoff_mu_;
  /** Blobs whose replication write token is held (LockBlobs). */
  std::mutex blob_busy_mu_;
  // Held blob keys -> when their holder took them (steady ns), so a waiter
  // stuck behind one can say how long it has been held (#1147).
  std::unordered_map<std::string, std::chrono::steady_clock::time_point>
      blob_busy_;
  std::unordered_map<clio::run::u32,
                     std::unordered_map<std::string, HandoffEntry>> handoff_;
  clio::cte::core::RecordLog handoff_log_;
  /** This container's own changes while a stand-in may still hold older ones
   *  (kOwnerChange records), so a restart does not let those land over them
   *  (#1592). owed_->mu_ orders the records. */
  clio::cte::core::RecordLog owner_log_;
  static constexpr clio::run::u32 kOwnerChange = 1;
  /** Times the log was emptied (owed_->mu_). */
  clio::run::u64 owner_log_clears_ = 0;
  /** Bytes appended that trigger the next rewrite of the log. */
  clio::run::u64 owner_log_compact_at_ = kHandoffCompactBytes;
  /** OwedBlobs::Unsettled(), read without the lock. */
  std::atomic<bool> unsettled_{false};
  /** IpcManager::LeaseLapses() that NoteUnreachableLocked has dealt with. */
  std::atomic<clio::run::u64> lapses_seen_{0};
  bool is_restart_ = false;
  /** Comparisons of blobs with their remote copies since this restart
   *  (ReconcilePrimaryWithRemote); keys from BlobKey. */
  CompareStates compare_;
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_REPLICATION_RUNTIME_H_
