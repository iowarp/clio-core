/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#ifndef CLIO_CTE_REPLICATION_REPLICATION_TASKS_H_
#define CLIO_CTE_REPLICATION_REPLICATION_TASKS_H_

#include <algorithm>
#include <clio_runtime/clio_runtime.h>
#include <clio_ctp/util/msan.h>
#include <clio_runtime/task.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_cte/replication/autogen/replication_methods.h>
#include <clio_cte/replication/change_id.h>

#include <string>

namespace clio::cte::replication {

/** The replication chimod speaks the CTE core's vocabulary. */
using Context = clio::cte::core::Context;
using TagId = clio::cte::core::TagId;

/**
 * Default pool id/name used by the stock compose (deployments may choose
 * any id; nothing in clio-fs assumes this one).
 */
static constexpr clio::run::PoolId kReplicationPoolId(561, 0);
static constexpr const char *kReplicationPoolName = "clio_cte_replication";

/**
 * Container creation params. next_pool_id_ is the CTE core pool whose blobs
 * this module replicates (where the tags/blobs actually live).
 */
struct ReplicationConfig {
  static constexpr const char* chimod_lib_name = "clio_cte_replication";

  clio::run::PoolId next_pool_id_;  ///< CTE core pool id (e.g. 512.0)
  /// Total durable copies of every blob (YAML replication_factor). 1 (the
  /// default): the blob's own copy only, made durable by fsync and the
  /// periodic data flush -- the ext4 contract, and the single-copy disk
  /// footprint. N > 1: plus N-1 copies on other nodes (remote_copies_),
  /// written before a put returns, so a blob stays available while its
  /// owner's node is down. Sets num_replicas_ = 0 and remote_copies_ =
  /// N - 1 unless those are given explicitly.
  int replication_factor_ = 1;
  /// ADVANCED (YAML num_replicas): extra persistent copies on the owner's
  /// own node, written through by every default put (REPLICA_FIXED |
  /// REPLICA_PERSISTENT: the organizer neither migrates nor volatilizes
  /// them). They protect against losing a device, not a node, and each
  /// doubles the disk footprint, so the default is none.
  int num_replicas_ = 0;
  /// Score for the primary (the DRAM cache copy) on a replica → primary
  /// re-cache. High by default so the DPE pins the fast copy to the fast
  /// tier.
  float cache_score_ = 1.0f;
  /// Score the write-through stamps on the persistent replicas. This is
  /// also the organizer's DROP threshold for the cache copy: when the
  /// primary's score sinks below the best persistent replica's, the primary
  /// is dropped rather than migrated. Modest by default — it should mirror
  /// the slow tier the durable copies live on, not the cache's.
  float replica_score_ = 0.2f;
  /// Asynchronous write-through (issue #886): a put acks after the PRIMARY
  /// write; the replicas are brought up to date by a periodic sweep that
  /// re-copies each dirty blob's CURRENT primary bytes (rapid overwrites
  /// coalesce into one replica write). 0 = synchronous write-through (the
  /// put blocks until every replica is written).
  int replicate_period_ms_ = 50;
  /** Copies of every blob kept on the next containers by hash (on other
   *  nodes). With the core's failover_to_successor, a blob stays readable
   *  and writable while its owner's node is down; the changes are handed
   *  back when the owner returns. 0 = none. */
  int remote_copies_ = 0;
  /** Base path of the handoff log (one file per container, suffixed
   *  ".<container>"): the changes this container made for a dead owner,
   *  so a restart here still hands them back. Empty = in memory only. */
  std::string handoff_log_path_;
  /** With three or more nodes: a stand-in changes a dead owner's blobs only
   *  once another node has noted that it does (#1801). A cluster can then
   *  start with one node missing. false: it goes on without such a note, and
   *  a returning owner refuses its blobs until every node has answered. */
  bool stand_in_needs_mark_ = true;

  ReplicationConfig() : next_pool_id_(clio::run::PoolId::GetNull()) {}
  ReplicationConfig(const clio::run::PoolId &pool_id,
                    const ReplicationConfig &other)
      : next_pool_id_(other.next_pool_id_),
        replication_factor_(other.replication_factor_),
        num_replicas_(other.num_replicas_),
        cache_score_(other.cache_score_),
        replica_score_(other.replica_score_),
        replicate_period_ms_(other.replicate_period_ms_),
        remote_copies_(other.remote_copies_),
        handoff_log_path_(other.handoff_log_path_),
        stand_in_needs_mark_(other.stand_in_needs_mark_) {
    (void)pool_id;
  }

  template <class Archive>
  void serialize(Archive &ar) {
    ar(next_pool_id_, replication_factor_, num_replicas_, cache_score_,
       replica_score_, replicate_period_ms_, remote_copies_,
       handoff_log_path_, stand_in_needs_mark_);
  }

  /** Load configuration from compose YAML (next_pool_id: "major.minor",
   *  replication_factor: int; advanced: num_replicas, remote_copies,
   *  cache_score, replica_score, replicate_period_ms, handoff_log_path,
   *  stand_in_needs_mark). */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    if (!pool_config.config_.empty()) {
      try {
        YAML::Node node = YAML::Load(pool_config.config_);
        // yaml-cpp is a prebuilt .so: the scalars its scanner just
        // produced carry no MSan shadow, so every key lookup and
        // .as<>() below reads memory it has no record of. One walk
        // here covers the whole tree.
        ctp::MsanUnpoisonYaml(node);
        if (node["next_pool_id"]) {
          std::string next_str = node["next_pool_id"].as<std::string>();
          auto dot = next_str.find('.');
          if (dot != std::string::npos) {
            clio::run::u32 major = std::stoul(next_str.substr(0, dot));
            clio::run::u32 minor = std::stoul(next_str.substr(dot + 1));
            next_pool_id_ = clio::run::PoolId(major, minor);
          }
        }
        if (node["replication_factor"]) {
          replication_factor_ = std::max(1, node["replication_factor"].as<int>());
        }
        // The factor sets the copies; explicit counts override it.
        remote_copies_ = replication_factor_ - 1;
        num_replicas_ = 0;
        if (node["num_replicas"]) {
          num_replicas_ = node["num_replicas"].as<int>();
        }
        if (node["cache_score"]) {
          cache_score_ = node["cache_score"].as<float>();
        }
        if (node["replica_score"]) {
          replica_score_ = node["replica_score"].as<float>();
        }
        if (node["replicate_period_ms"]) {
          replicate_period_ms_ = node["replicate_period_ms"].as<int>();
        }
        if (node["remote_copies"]) {
          remote_copies_ = node["remote_copies"].as<int>();
        }
        if (node["handoff_log_path"]) {
          handoff_log_path_ = node["handoff_log_path"].as<std::string>();
        }
        if (node["stand_in_needs_mark"]) {
          stand_in_needs_mark_ = node["stand_in_needs_mark"].as<bool>();
        }
      } catch (...) {
        // Config parsing is best-effort
      }
    }
  }
};

/** Standard pool creation. */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<ReplicationConfig>;

/** Cleanup the replication container. */
struct DestroyTask : public clio::run::Task {
  DestroyTask() : clio::run::Task() {}

  explicit DestroyTask(const clio::run::TaskId &task_id,
                       const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDestroy) {}

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }

  void Copy(const ctp::ipc::FullPtr<DestroyTask>& other) {
    Task::Copy(other.template Cast<clio::run::Task>());
  }

  // SerializeIn/SerializeOut, NOT the compressor's SerializeStart/End: the
  // client-mode transport drives In/Out, and a chimod meant to be called
  // from a separate client process must speak it (the filesystem chimod
  // convention). Same for every task below.
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * ReplicateSweepTask (Method::kReplicateSweep) — the periodic driver of the
 * ASYNC write-through: drains the runtime's pending-replication set by
 * copying each dirty blob's current primary into the persistent replica
 * set. Spawned by Create with SetPeriod(replicate_period_ms_); runtime-
 * internal (never sent by user clients).
 */
struct ReplicateSweepTask : public clio::run::Task {
  OUT clio::run::u64 blobs_swept_;

  ReplicateSweepTask() : clio::run::Task(), blobs_swept_(0) {}

  explicit ReplicateSweepTask(const clio::run::TaskId &task_id,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReplicateSweep),
        blobs_swept_(0) {}

  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
  }

  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(blobs_swept_);
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ReplicateSweepTask>();
    // Each replica sweeps its own shard, so the collective count is the SUM.
    blobs_swept_ += replica->blobs_swept_;
  }

  void Copy(const ctp::ipc::FullPtr<ReplicateSweepTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    blobs_swept_ = other->blobs_swept_;
  }
};

using MonitorTask = clio::run::admin::MonitorTask;

/** A restarted owner asks a successor to hand back what it changed. */
struct HandoffPullTask : public clio::run::Task {
  IN clio::run::u32 owner_;   ///< the returning owner container
  IN clio::run::u32 list_only_;  ///< 1: only say what is owed, push nothing
  OUT clio::run::u32 pushed_; ///< blobs handed back
  OUT clio::run::priv::string owed_;  ///< OwedList::Encode, still to push

  HandoffPullTask()
      : clio::run::Task(), owner_(0), list_only_(0), pushed_(0),
        owed_(CTP_MALLOC) {}
  explicit HandoffPullTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           clio::run::u32 owner, bool list_only = false)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kHandoffPull),
        owner_(owner), list_only_(list_only ? 1 : 0), pushed_(0),
        owed_(CTP_MALLOC) {}
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(owner_, list_only_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(pushed_, owed_);
  }
  /** OUT fields only. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &o) {
    Task::AggregateOut(o);
    auto t = o.template Cast<HandoffPullTask>();
    pushed_ = t->pushed_; owed_ = t->owed_;
  }
  void Copy(const ctp::ipc::FullPtr<HandoffPullTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
    owner_ = o->owner_; list_only_ = o->list_only_; pushed_ = o->pushed_;
    owed_ = o->owed_;
  }
};

/**
 * Notes on other nodes' disks about who holds changes that an absent owner
 * lacks (#1801). The owner asks for them when it returns (OwedList::marks_).
 */
struct StandInMarkTask : public clio::run::Task {
  enum Op : clio::run::u32 {
    kSet = 0,   ///< holder_ is about to change blobs of owners_
    kKeep = 1,  ///< of holder_'s marks older than this, only owners_ count
    kForget = 2,  ///< owners_ no longer wait for what holder_ had in store_
  };
  IN clio::run::u32 op_;
  IN clio::run::u32 holder_;  ///< container with the changes
  IN clio::run::u64 store_;   ///< the store it keeps them in
  IN clio::run::u64 boot_;    ///< the mark's ChangeId
  IN clio::run::u64 seq_;
  IN clio::run::priv::string owners_;  ///< owner containers, 4 bytes each

  StandInMarkTask()
      : clio::run::Task(), op_(0), holder_(0), store_(0), boot_(0), seq_(0),
        owners_(CTP_MALLOC) {}
  explicit StandInMarkTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query, Op op,
                           clio::run::u32 holder, clio::run::u64 store = 0,
                           clio::run::u64 boot = 0, clio::run::u64 seq = 0,
                           const std::string &owners = std::string())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kStandInMark),
        op_(op), holder_(holder), store_(store), boot_(boot), seq_(seq),
        owners_(CTP_MALLOC, owners) {}
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(op_, holder_, store_, boot_, seq_, owners_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
  /** The return code is all there is. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &o) {
    Task::AggregateOut(o);
  }
  void Copy(const ctp::ipc::FullPtr<StandInMarkTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
    op_ = o->op_; holder_ = o->holder_; store_ = o->store_; boot_ = o->boot_;
    seq_ = o->seq_; owners_ = o->owners_;
  }
};

/**
 * A stand-in hands one change back to the blob's owner (#1592). It is a put
 * task with the change's id and age, so the owner applies it through its own
 * write path. A node from before change ids does not know this method: the
 * change then stays in the stand-in's log.
 */
struct HandoffPushTask : public clio::cte::core::PutBlobTask {
  enum Op : clio::run::u32 {
    kWrite = 0,     ///< offset_, size_ and blob_data_
    kDelete = 1,    ///< the blob is gone
    kTruncate = 2,  ///< ends a hand-back: the blob is new_size_ long
  };
  /** Version of this message. Read first: of a message of another version
   *  nothing more is read, and it is refused. */
  static constexpr clio::run::u32 kFormat = 1;
  IN clio::run::u32 format_;
  /** The byte ranges written on the stand-in and when (PutRanges, see
   *  change_id.h); empty: unknown, the push counts for the whole blob. */
  IN clio::run::priv::string ranges_;
  IN clio::run::u32 op_;
  IN clio::run::u64 new_size_;      ///< kTruncate
  IN clio::run::u64 change_boot_;   ///< ChangeId::boot_
  IN clio::run::u64 change_seq_;    ///< ChangeId::seq_
  IN clio::run::u64 age_plus_one_;  ///< as OwedList::Blob::age_plus_one_

  HandoffPushTask()
      : PutBlobTask(), format_(kFormat), ranges_(CTP_MALLOC), op_(kWrite), new_size_(0), change_boot_(0),
        change_seq_(0), age_plus_one_(0) {}
  explicit HandoffPushTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           const TagId &tag, const std::string &name, Op op,
                           clio::run::u64 offset, clio::run::u64 size,
                           ctp::ipc::ShmPtr<> data, float score,
                           const ChangeId &id, clio::run::u64 age_plus_one)
      : PutBlobTask(task_id, pool_id, pool_query, tag, name,
                    op == kTruncate ? 0 : offset, op == kTruncate ? 0 : size,
                    data, score, Context(), 0u),
        format_(kFormat), ranges_(CTP_MALLOC), op_(op), new_size_(size),
        change_boot_(id.boot_),
        change_seq_(id.seq_), age_plus_one_(age_plus_one) {
    method_ = Method::kHandoffPush;
  }
  ChangeId Id() const { return ChangeId{change_boot_, change_seq_}; }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(format_);
    if (format_ != kFormat) return;
    ar(tag_id_, blob_name_, offset_, size_, blob_data_, score_, op_,
       new_size_, change_boot_, change_seq_, age_plus_one_, ranges_);
    if (size_ != 0) ar.bulk(blob_data_, size_, BULK_XFER);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
  /** No OUT fields beyond the base. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &o) {
    Task::AggregateOut(o);
  }
  void Copy(const ctp::ipc::FullPtr<HandoffPushTask> &o) {
    PutBlobTask::Copy(o.template Cast<clio::cte::core::PutBlobTask>());
    format_ = o->format_; ranges_ = o->ranges_;
    op_ = o->op_; new_size_ = o->new_size_; change_boot_ = o->change_boot_;
    change_seq_ = o->change_seq_; age_plus_one_ = o->age_plus_one_;
  }
};

/** Periodic: hand changes back to owners that are alive again. */
struct HandoffSweepTask : public clio::run::Task {
  HandoffSweepTask() : clio::run::Task() {}
  explicit HandoffSweepTask(const clio::run::TaskId &task_id,
                            const clio::run::PoolId &pool_id,
                            const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kHandoffSweep) {}
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
  /** No OUT fields beyond the base. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &o) {
    Task::AggregateOut(o);
  }
  void Copy(const ctp::ipc::FullPtr<HandoffSweepTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
  }
};

/**
 * ReplicateBlobTask — bring replica `replica_` of one blob up to date with
 * the primary (full-blob copy through GetBlob → PutBlob with
 * Context::replica_ set). The context carries the placement constraints for
 * the replica's blocks — min_persistence_level_ is the whole point: a
 * RAM-cached primary gets a persistent copy without being demoted.
 */
struct ReplicateBlobTask : public clio::run::Task {
  IN TagId tag_id_;                        // Tag the blob lives under
  IN clio::run::priv::string blob_name_;   // Blob to replicate
  IN int replica_;              // Target replica index (>= 1)
  IN Context context_;                     // Placement for the replica blocks
  OUT clio::run::u64 bytes_copied_;        // Bytes copied primary -> replica

  ReplicateBlobTask()
      : clio::run::Task(), tag_id_(TagId::GetNull()), blob_name_(CTP_MALLOC),
        replica_(0), context_(), bytes_copied_(0) {}

  explicit ReplicateBlobTask(const clio::run::TaskId &task_id,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query,
                             const TagId &tag_id, const std::string &blob_name,
                             int replica, const Context &context)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReplicateBlob),
        tag_id_(tag_id), blob_name_(CTP_MALLOC, blob_name), replica_(replica),
        context_(context), bytes_copied_(0) {}

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ReplicateBlobTask>();
    // Each replica copies its own share of the bytes, so the collective figure
    // is the SUM.
    bytes_copied_ += replica->bytes_copied_;
  }

  void Copy(const ctp::ipc::FullPtr<ReplicateBlobTask>& other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    replica_ = other->replica_;
    context_ = other->context_;
    bytes_copied_ = other->bytes_copied_;
  }

  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, replica_, context_);
  }

  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(bytes_copied_);
  }
};

/**
 * FlushTagTask — ReplicateBlob for every blob in a tag whose score is at
 * least min_score_ (0 = all of them). This is the "make this dataset's RAM
 * cache durable" verb: pair it with a context whose min_persistence_level_
 * pins the replica blocks to persistent tiers.
 */
struct FlushTagTask : public clio::run::Task {
  IN TagId tag_id_;                     // Tag to flush
  IN int replica_;           // Target replica index (>= 1)
  IN float min_score_;                  // Only blobs with score_ >= this
  IN Context context_;                  // Placement for the replica blocks
  OUT clio::run::u64 blobs_replicated_;  // Blobs actually copied
  OUT clio::run::u64 bytes_copied_;      // Total bytes copied

  FlushTagTask()
      : clio::run::Task(), tag_id_(TagId::GetNull()), replica_(0),
        min_score_(0.0f), context_(), blobs_replicated_(0), bytes_copied_(0) {}

  explicit FlushTagTask(const clio::run::TaskId &task_id,
                        const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query,
                        const TagId &tag_id, int replica,
                        float min_score, const Context &context)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kFlushTag),
        tag_id_(tag_id), replica_(replica), min_score_(min_score),
        context_(context), blobs_replicated_(0), bytes_copied_(0) {}

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<FlushTagTask>();
    // Each replica flushes its own share of the tag, so both totals are SUMS.
    blobs_replicated_ += replica->blobs_replicated_;
    bytes_copied_ += replica->bytes_copied_;
  }

  void Copy(const ctp::ipc::FullPtr<FlushTagTask>& other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    tag_id_ = other->tag_id_;
    replica_ = other->replica_;
    min_score_ = other->min_score_;
    context_ = other->context_;
    blobs_replicated_ = other->blobs_replicated_;
    bytes_copied_ = other->bytes_copied_;
  }

  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, replica_, min_score_, context_);
  }

  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(blobs_replicated_, bytes_copied_);
  }
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_REPLICATION_TASKS_H_
