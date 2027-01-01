/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#include <algorithm>
#include <string>
#include <vector>

#include <clio_cte/replication/replication_runtime.h>

namespace clio::cte::replication {

/**
 * Chunk size for primary → replica copies. Bounds the bounce buffer for
 * arbitrarily large blobs; each chunk is one GetBlob + one replica-targeted
 * PutBlob, and the CTE serializes each op under the blob's write token.
 */
static constexpr clio::run::u64 kReplicateChunkBytes = 4ULL * 1024 * 1024;
/** Poll period while a SyncTag barrier waits for a running sweep. */
static constexpr double kSweepWaitUs = 200.0;

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // The task is NOT a CreateTask, whatever the parameter says. The generated
  // dispatch reinterprets whatever create task the runtime is holding into
  // this ChiMod's instantiation, and what it is actually holding depends on
  // who asked for the pool -- compose builds ComposeTask<PoolConfig>, a direct
  // caller builds its own. All of them ARE a CreatePoolFields, so reads go
  // through that; the config type is named at the call instead of being baked
  // into the object's type. Touching the task through `task` itself would be
  // undefined behaviour, which is what UBSan reports here.
  auto &fields = task.template Cast<clio::run::admin::CreatePoolFields>();
  config_ = fields->GetParamsAs<ReplicationConfig>();
  interposer_next_pool_ = config_.next_pool_id_;  // base forwarding target
  // Tasks may already be running here (see SharedClient).
  core_client_.Set(CorePoolId());
  self_client_.Set(pool_id_);
  // Async write-through (issue #886): spawn the periodic sweep that brings
  // replicas up to date with acked primaries. Fire-and-forget like the
  // core's periodic StatTargets/FlushMetadata drivers.
  if (config_.num_replicas_ > 0 && config_.replicate_period_ms_ > 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto sweep = ipc->NewTask<ReplicateSweepTask>(
        clio::run::CreateTaskId(), pool_id_, clio::run::PoolQuery::Local());
    sweep->SetPeriod(static_cast<double>(config_.replicate_period_ms_),
                     clio::run::kMilli);
    sweep->SetFlags(TASK_PERIODIC);  // SetPeriod alone does not mark it
    ipc->Send(sweep);
    HLOG(kInfo, "replication: async write-through sweep every {} ms",
         config_.replicate_period_ms_);
  }
  // Failover hand-back runs whenever there is another container to stand
  // in (#1130), not only with remote copies: with replication_factor 1 the
  // stand-in holds the only copy of what was written during an outage.
  if (NumContainers() > 1) {
    CLIO_CO_AWAIT(DefaultLogPath());
    OpenHandoffLog();
    OpenOwnerLog();
    clio::run::u32 store_rc = 0;
    CLIO_CO_AWAIT(OpenMissedLog(&store_rc));
    if (store_rc != 0) {
      fields->return_code_ = store_rc;
      CLIO_CO_RETURN;
    }
    if (handoff_log_.Newer() || owner_log_.Newer() || missed_.Newer()) {
      fields->return_code_ = clio::cte::core::kCteNewerFormatRc;
      CLIO_CO_RETURN;
    }
    CLIO_CO_AWAIT(OpenMarks(&store_rc));
    if (store_rc != 0) {
      fields->return_code_ = store_rc;
      CLIO_CO_RETURN;
    }
    SyncListsWithCommits();
    auto *ipc = CLIO_CPU_IPC;
    auto sweep = ipc->NewTask<HandoffSweepTask>(
        clio::run::CreateTaskId(), pool_id_, clio::run::PoolQuery::Local());
    sweep->SetPeriod(500.0, clio::run::kMilli);
    sweep->SetFlags(TASK_PERIODIC);
    ipc->Send(sweep);
    if (is_restart_) {
      // Pull what the successors changed while this node was down before
      // serving: otherwise it would answer with its stale copies.
      // Ask every other container: whichever stood in (the first live
      // successor at the time, which the remote-copy count does not bound).
      // All asked at once, and waited for with a bound: a peer that never
      // answers (flapping liveness, or its own push to this restarting node
      // stuck behind this very Create) held compose -- and every mount on
      // this node -- forever (#1285). Pulls still out when the bound passes
      // go to the sweep, and handed_back_ stays false until they answer (or
      // kHandbackWaitMs passes): returning lets a push queued behind this
      // Create land, and owned-blob client tasks keep waiting rather than
      // read the copies this node had before it went down.
      const clio::run::u32 n = NumContainers();
      std::vector<clio::run::u32> asked;
      std::vector<clio::run::Future<HandoffPullTask>> pulls;
      for (clio::run::u32 i = 1; i < n; ++i) {
        const clio::run::u32 c = (container_id_ + i) % n;
        if (!ContainerAlive(c)) continue;  // a dead one cannot answer
        auto pull = ipc->NewTask<HandoffPullTask>(
            clio::run::CreateTaskId(), fields->new_pool_id_,
            clio::run::PoolQuery::DirectId(c), container_id_);
        pulls.push_back(ipc->Send(pull));
        asked.push_back(c);
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        bool all = true;
        for (auto &f : pulls) all = all && f.IsComplete();
        if (all || std::chrono::steady_clock::now() - t0 >=
                       std::chrono::seconds(kHandoffPullWaitS)) {
          break;
        }
        CLIO_CO_AWAIT(clio::run::yield(1000.0));
      }
      bool pending = false;
      {
        std::lock_guard<std::mutex> g(pull_mu_);
        for (size_t i = 0; i < pulls.size(); ++i) {
          pending_pulls_.emplace_back(asked[i], std::move(pulls[i]));
        }
        pull_deadline_ = t0 + std::chrono::milliseconds(kHandbackWaitMs);
      }
      SettlePendingPulls();
      {
        std::lock_guard<std::mutex> g(pull_mu_);
        pending = !pending_pulls_.empty();
      }
      if (pending) {
        // The sweep settles the rest; handed_back_ stays false meanwhile.
        fields->return_code_ = 0;
        CLIO_CO_RETURN;
      }
    }
  }
  handed_back_.store(true, std::memory_order_release);
  fields->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // "replicate_period_ms": lets a data-path client (the FUSE adapter) learn,
  // once at mount time, whether this pool's write-through is synchronous (0
  // -- PutBlob already blocks on the replica write, so fsync needs no extra
  // barrier) or asynchronous (>0 -- fsync must force a FlushTag sweep of the
  // file's tag before the durability contract holds). See fuse_cte.cc's
  // NeedsReplicationFlushBarrier().
  if (task->query_ == "replicate_period_ms") {
    task->results_[container_id_] = std::to_string(config_.replicate_period_ms_);
  } else if (task->query_ == "copy_lists") {
    task->results_[container_id_] = CopyLists();
  } else if (task->query_.rfind(kGiveUpQuery, 0) == 0) {
    std::string answer;
    CLIO_CO_AWAIT(AcceptMissing(
        task->query_.substr(std::string(kGiveUpQuery).size()), &answer));
    task->results_[container_id_] = answer;
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::cte::core::Client *Runtime::GetCoreClient() {
  return core_client_.Ensure(CorePoolId());
}

void Runtime::EnqueueReplication(const TagId &tag_id,
                                 const std::string &blob_name) {
  std::string key = std::to_string(tag_id.major_) + "." +
                    std::to_string(tag_id.minor_) + "." + blob_name;
  std::lock_guard<std::mutex> lk(pending_mtx_);
  pending_[std::move(key)] = std::make_pair(tag_id, blob_name);
}

clio::run::TaskResume Runtime::ReplicateSweep(
    clio::run::shared_ptr<ReplicateSweepTask> &task) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  task->blobs_swept_ = 0;
  const clio::run::u64 sweep_id = sweeps_started_.fetch_add(1) + 1;
  {
    // Swap the dirty set out under the lock; replicate outside it. A put
    // racing the sweep re-inserts its key and is caught next period —
    // removal-before-replication is what makes that safe.
    std::unordered_map<std::string, std::pair<TagId, std::string>> batch;
    {
      std::lock_guard<std::mutex> lk(pending_mtx_);
      batch.swap(pending_);
    }
    for (auto it = batch.begin(); it != batch.end(); ++it) {
      bool ok = false;
      CLIO_CO_AWAIT(ReplicateAllCopies(it->second.first, it->second.second,
                                       ok));
      if (!ok) {
        // Leave it dirty for the next period; sweeping is best-effort and
        // periodic, so there is no retry loop to spin here.
        std::lock_guard<std::mutex> lk(pending_mtx_);
        pending_[it->first] = it->second;
      } else {
        task->blobs_swept_++;
      }
    }
  }
  sweeps_done_.store(sweep_id);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReplicateAllCopies(const TagId &tag_id,
                                                  const std::string &blob_name,
                                                  bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  ok = true;
  Context rep_ctx;
  rep_ctx.replica_flags_ = clio::cte::core::REPLICA_FIXED |
                           clio::cte::core::REPLICA_PERSISTENT;
  rep_ctx.min_persistence_level_ = 1;
  for (int r = 1; r <= config_.num_replicas_; ++r) {
    clio::run::u64 bytes = 0;
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(ReplicateOne(tag_id, blob_name, r, rep_ctx, bytes, rc,
                               config_.replica_score_));
    // 11: the blob was deleted after the put; nothing to keep durable.
    if (rc != 0 && rc != 11) {
      ok = false;
      break;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushTagReplicas(const TagId &tag_id,
                                                bool &current) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  current = true;
  {
    // A running sweep swapped its batch out of pending_ and may still be
    // copying this tag's blobs: wait for it, not for later sweeps.
    const clio::run::u64 running = sweeps_started_.load();
    while (sweeps_done_.load() < running) {
      CLIO_CO_AWAIT(clio::run::yield(kSweepWaitUs));
    }
  }
  std::vector<std::pair<std::string, std::pair<TagId, std::string>>> mine;
  {
    std::lock_guard<std::mutex> lk(pending_mtx_);
    for (auto it = pending_.begin(); it != pending_.end();) {
      if (it->second.first == tag_id) {
        mine.emplace_back(it->first, it->second);
        it = pending_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (size_t i = 0; i < mine.size(); ++i) {
    bool ok = false;
    CLIO_CO_AWAIT(ReplicateAllCopies(mine[i].second.first,
                                     mine[i].second.second, ok));
    if (!ok) {
      current = false;
      std::lock_guard<std::mutex> lk(pending_mtx_);
      pending_[mine[i].first] = mine[i].second;  // the sweep retries it
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncTag(
    clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (config_.num_replicas_ > 0) {
    bool current = false;
    CLIO_CO_AWAIT(FlushTagReplicas(task->tag_id_, current));
    if (current) task->sync_flags_ |= clio::cte::core::kSyncReplicasCurrent;
  }
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kSyncTag,
                              task.template Cast<clio::run::Task>()));
  // What a restart must not undo is as durable as the bytes (#1592).
  if (!SyncChangeLogs()) {
    task->SetReturnCode(clio::cte::core::kSyncIoRc);
  }
  // The caches above flushed before this ran, so their drops are in.
  const clio::run::u64 dropped = DroppedId(task->tag_id_);
  if (dropped != 0) task->dropped_ids_.push_back(dropped);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReplicateOne(
    const TagId &tag_id, const std::string &blob_name,
    int replica_idx, const Context &context,
    clio::run::u64 &bytes_copied, clio::run::u32 &rc, float put_score) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  auto *cte = GetCoreClient();

  clio::run::u64 total = 0;
  {
    auto size_task = cte->AsyncGetBlobSize(tag_id, blob_name,
                                          clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(size_task);
    if (size_task->GetReturnCode() != 0) {
      rc = 10 + size_task->GetReturnCode();
      CLIO_CO_RETURN;
    }
    total = size_task->size_;
  }
  if (total == 0) {
    // Empty primary: nothing to copy. Not an error — a FlushTag sweep may
    // legitimately see just-created blobs.
    CLIO_CO_RETURN;
  }

  for (clio::run::u64 off = 0; off < total; off += kReplicateChunkBytes) {
    clio::run::u64 len = std::min(kReplicateChunkBytes, total - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    if (buf.IsNull()) {
      rc = 2;
      CLIO_CO_RETURN;
    }
    ctp::ipc::ShmPtr<> buf_ptr = buf.shm_.template Cast<void>();

    auto get_task = cte->AsyncGetBlob(tag_id, blob_name, off, len,
                                      /*flags=*/0, buf_ptr,
                                      clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(get_task);
    if (get_task->GetReturnCode() != 0) {
      CLIO_IPC->FreeBuffer(buf);
      rc = 20 + get_task->GetReturnCode();
      CLIO_CO_RETURN;
    }

    // Aim the put at the replica, and stamp it with the STORED form's
    // transform flags (the get's OUT context reports them, replica-aware):
    // the copy is byte-for-byte of whatever the primary stores, so a
    // compressed primary yields a compressed — and therefore never
    // fast-pathable — replica (issue #886 per-replica transform flags).
    // Everything else in the caller's context (persistence level, target,
    // preallocation) passes through to place the replica's blocks.
    Context put_ctx = context;
    put_ctx.replica_ = replica_idx;
    put_ctx.transform_flags_ = get_task->context_.transform_flags_;
    // The last piece ends the copy: a longer one loses its old end (#1736).
    const clio::run::u32 flags =
        off + len == total ? clio::cte::core::kCtePutReplace : 0u;
    auto put_task = cte->AsyncPutBlob(tag_id, blob_name, off, len, buf_ptr,
                                      put_score, put_ctx, flags,
                                      clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(put_task);
    CLIO_IPC->FreeBuffer(buf);
    if (put_task->GetReturnCode() != 0) {
      rc = 30 + put_task->GetReturnCode();
      CLIO_CO_RETURN;
    }
    bytes_copied += len;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReplicateBlob(
    clio::run::shared_ptr<ReplicateBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->bytes_copied_ = 0;
  if (task->replica_ <= 0 || task->blob_name_.size() == 0) {
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }
  {
    std::string blob_name = task->blob_name_.str();
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(ReplicateOne(task->tag_id_, blob_name, task->replica_,
                          task->context_, task->bytes_copied_, rc));
    task->return_code_ = rc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushTag(clio::run::shared_ptr<FlushTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->blobs_replicated_ = 0;
  task->bytes_copied_ = 0;
  if (task->replica_ <= 0) {
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }
  {
    auto *cte = GetCoreClient();

    // Blob names are sharded across containers by HashBlobToContainer, so
    // the listing must be a Broadcast (GetContainedBlobsTask AggregateOut
    // merges the per-container name lists).
    std::vector<std::string> blob_names;
    {
      auto list_task = cte->AsyncGetContainedBlobs(
          task->tag_id_, clio::run::PoolQuery::Broadcast());
      CLIO_CO_AWAIT(list_task);
      if (list_task->GetReturnCode() != 0) {
        task->return_code_ = 40 + list_task->GetReturnCode();
        CLIO_CO_RETURN;
      }
      blob_names = list_task->blob_names_;
    }

    clio::run::u32 first_rc = 0;
    for (size_t i = 0; i < blob_names.size(); ++i) {
      if (task->min_score_ > 0.0f) {
        auto score_task = cte->AsyncGetBlobScore(task->tag_id_, blob_names[i]);
        CLIO_CO_AWAIT(score_task);
        if (score_task->GetReturnCode() != 0 ||
            score_task->score_ < task->min_score_) {
          continue;
        }
      }
      clio::run::u32 rc = 0;
      CLIO_CO_AWAIT(ReplicateOne(task->tag_id_, blob_names[i], task->replica_,
                            task->context_, task->bytes_copied_, rc));
      if (rc != 0) {
        // Keep sweeping — a durability flush should save what it can — but
        // report the first failure so the caller knows the sweep is partial.
        if (first_rc == 0) {
          first_rc = rc;
        }
        HLOG(kWarning, "FlushTag: failed to replicate blob '{}' (rc={})",
             blob_names[i], rc);
        continue;
      }
      task->blobs_replicated_++;
    }
    task->return_code_ = first_rc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PutBlobLocal(
    clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Explicit replica addressing (replica-targeted put or kAllReplicas
  // write-through) passes through untouched — the caller is driving the
  // core mechanism directly and this module must not second-guess it.
  if (task->context_.replica_ != 0) {
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kPutBlob,
                           task.template Cast<clio::run::Task>()));
    CLIO_CO_RETURN;
  }
  // One writer per blob through refill, primary and replicas (LockBlobs).
  struct Unlocker {
    Runtime *rt;
    std::vector<std::string> keys;
    ~Unlocker() { rt->UnlockBlobs(keys); }
  };
  std::vector<std::string> put_keys{
      BlobKey(task->tag_id_, task->blob_name_.str())};
  CLIO_CO_AWAIT(LockBlobs(put_keys));
  Unlocker put_unlock{this, put_keys};
  {
    // A write past the primary's end must not re-grow a primary that lost
    // its bytes (see RefillPrimaryBeforeWrite).
    clio::run::u64 lowest = ~0ULL;
    clio::cte::core::ForEachBlobRegion(*task,
        [&lowest](const clio::cte::core::BlobRegion &r) {
          lowest = std::min(lowest, r.blob_off_);
          return true;
        });
    // An append has no write offset of its own: the primary places it at
    // its current end, so the refill (which restores bytes BELOW the write)
    // has nothing to do for it.
    if (lowest != ~0ULL && lowest > 0 &&
        !(task->flags_ & clio::cte::core::kCtePutAppend)) {
      bool refilled = true;
      CLIO_CO_AWAIT(RefillPrimaryBeforeWrite(
          task->tag_id_, task->blob_name_.str(), lowest, refilled));
      if (!refilled) {
        // The replica's bytes below the write could not be put back in the
        // primary: writing now would shadow them with zeros. Out of space.
        task->return_code_ = 10 + clio::cte::core::kPutNoSpaceRc;
        CLIO_CO_RETURN;
      }
    }
  }
  // Primary FIRST, forwarded VERBATIM (score, context, vectored segments,
  // flags all intact): the DRAM cache copy must never serve stale bytes, so
  // it is updated before the durable copies. If a later replica write fails
  // the caller sees the error while reads already see new data — durability
  // lagging is reported; a stale cache never is.
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kPutBlob,
                         task.template Cast<clio::run::Task>()));
  if (task->GetReturnCode() != 0) {
    CLIO_CO_RETURN;
  }
  {
    auto *cte = GetCoreClient();
    std::string blob_name = task->blob_name_.str();

    // ASYNC write-through (replicate_period_ms_ > 0, the default): the put
    // acks NOW, after the primary; the blob is marked dirty and the
    // periodic sweep copies its then-current primary bytes into the
    // replica set. Rapid overwrites coalesce into one replica write.
    if (config_.replicate_period_ms_ > 0) {
      EnqueueReplication(task->tag_id_, blob_name);
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }

    // Synchronous write-through (replicate_period_ms_ == 0). Each copy is
    // pinned (REPLICA_FIXED) and volatile-banned (REPLICA_PERSISTENT); the
    // configured replica_score_ keeps the durable copies scored for the
    // slow tier they live on. Vectored puts replay their segments in list
    // order (same last-writer-wins rule as the core's primary path).
    for (int i = 1; i <= config_.num_replicas_; ++i) {
      Context rep_ctx = task->context_;
      rep_ctx.replica_ = i;
      rep_ctx.replica_flags_ =
          task->context_.replica_flags_ | clio::cte::core::REPLICA_FIXED |
          clio::cte::core::REPLICA_PERSISTENT;
      if (rep_ctx.min_persistence_level_ < 1) {
        rep_ctx.min_persistence_level_ = 1;
      }
      // Shared scalar-vs-vectored iteration (blob_batch.h): collect the
      // regions once, then one replica-targeted put per region in list
      // order (the core's last-writer-wins rule).
      std::vector<clio::cte::core::BlobRegion> regions;
      clio::cte::core::ForEachBlobRegion(*task,
          [&regions](const clio::cte::core::BlobRegion &r) {
            regions.push_back(r);
            return true;
          });
      // An append's replica copies go where the primary put LANDED, which
      // the primary wrote back into task->offset_ (ForwardToCore runs the
      // core on this same task object).
      const bool is_append =
          (task->flags_ & clio::cte::core::kCtePutAppend) != 0;
      const clio::run::u32 replace =
          task->flags_ & clio::cte::core::kCtePutReplace;
      for (size_t ri = 0; ri < regions.size(); ++ri) {
        const clio::run::u64 rep_off =
            is_append ? task->offset_ : regions[ri].blob_off_;
        // Local: this container holds the blob (its owner, or the shadow
        // copy it keeps for a successor role).
        auto put = cte->AsyncPutBlob(task->tag_id_, blob_name,
                                     rep_off, regions[ri].size_,
                                     regions[ri].data_,
                                     config_.replica_score_, rep_ctx,
                                     ri == 0 ? replace : 0u,
                                     clio::run::PoolQuery::Local());
        CLIO_CO_AWAIT(put);
        if (put->GetReturnCode() != 0) {
          task->return_code_ = 30 + put->GetReturnCode();
          CLIO_CO_RETURN;
        }
      }
    }
    task->return_code_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RefillPrimaryBeforeWrite(
    const TagId &tag_id, const std::string &blob_name,
    clio::run::u64 write_off, bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  ok = true;
  auto *cte = GetCoreClient();
  auto prim = cte->AsyncGetBlobSize(tag_id, blob_name,
                                    clio::run::PoolQuery::Local(), 0);
  CLIO_CO_AWAIT(prim);
  const clio::run::u64 prim_size =
      prim->GetReturnCode() == 0 ? prim->size_ : 0;
  if (prim_size >= write_off) {
    CLIO_CO_RETURN;  // the common case: the write extends a whole primary
  }
  for (int r = 1; r <= config_.num_replicas_; ++r) {
    auto rs = cte->AsyncGetBlobSize(tag_id, blob_name,
                                    clio::run::PoolQuery::Local(), r);
    CLIO_CO_AWAIT(rs);
    if (rs->GetReturnCode() != 0 || rs->size_ <= prim_size) continue;
    clio::run::u64 recached = 0;
    CLIO_CO_AWAIT(RecachePrimary(tag_id, blob_name, r, rs->size_, recached));
    if (recached < std::min(rs->size_, write_off)) {
      HLOG(kWarning, "replication: refilling primary {}.{}/{} from replica "
           "{} stopped at {} of {} bytes; the write below offset {} is "
           "refused (ENOSPC)", tag_id.major_, tag_id.minor_, blob_name, r,
           recached, rs->size_, write_off);
      ok = false;
    }
    break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LockBlobs(std::vector<std::string> keys) {
  CLIO_TASK_BODY_BEGIN
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  {
    const auto t0 = std::chrono::steady_clock::now();
    double next_report_s = 10.0;
    for (;;) {
      std::string busy_key;
      double held_s = 0;
      {
        std::lock_guard<std::mutex> g(blob_busy_mu_);
        const auto now = std::chrono::steady_clock::now();
        for (const auto &k : keys) {
          auto it = blob_busy_.find(k);
          if (it != blob_busy_.end()) {
            busy_key = k;
            held_s = std::chrono::duration<double>(now - it->second).count();
            break;
          }
        }
        if (busy_key.empty()) {
          for (const auto &k : keys) blob_busy_[k] = now;
          CLIO_CO_RETURN;
        }
      }
      const double waited = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - t0).count();
      if (waited >= next_report_s) {
        // Held this long is a stuck holder (e.g. a put awaiting a remote
        // copy that never answers), not contention.
        HLOG(kError, "replication [HANGWATCH-BLOB] waited {} ms for blob {} "
             "(held for {} ms)", waited * 1000.0, busy_key, held_s * 1000.0);
        next_report_s *= 2;
      }
      CLIO_CO_AWAIT(clio::run::yield(20.0));
    }
  }
  CLIO_TASK_BODY_END
}

void Runtime::UnlockBlobs(const std::vector<std::string> &keys) {
  std::lock_guard<std::mutex> g(blob_busy_mu_);
  for (const auto &k : keys) blob_busy_.erase(k);
}

clio::run::TaskResume Runtime::RecachePrimary(
    const TagId &tag_id, const std::string &blob_name, int replica_idx,
    clio::run::u64 rep_size, clio::run::u64 &recached,
    const clio::run::PoolQuery &from) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  auto *cte = GetCoreClient();
  for (clio::run::u64 off = 0; off < rep_size; off += kReplicateChunkBytes) {
    clio::run::u64 len = std::min(kReplicateChunkBytes, rep_size - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    if (buf.IsNull()) {
      CLIO_CO_RETURN;  // best-effort: keep the valid prefix
    }
    ctp::ipc::ShmPtr<> buf_ptr = buf.shm_.template Cast<void>();

    Context get_ctx;
    get_ctx.replica_ = replica_idx;
    auto get_task = cte->AsyncGetBlob(tag_id, blob_name, off, len,
                                      /*flags=*/0, buf_ptr, from, get_ctx);
    CLIO_CO_AWAIT(get_task);
    if (get_task->GetReturnCode() != 0) {
      CLIO_IPC->FreeBuffer(buf);
      CLIO_CO_RETURN;
    }

    Context put_ctx;
    put_ctx.replica_ = 0;
    put_ctx.min_persistence_level_ = 0;
    auto put_task = cte->AsyncPutBlob(tag_id, blob_name, off, len, buf_ptr,
                                      config_.cache_score_, put_ctx, 0u,
                                      clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(put_task);
    CLIO_IPC->FreeBuffer(buf);
    if (put_task->GetReturnCode() != 0) {
      // No room in the fast tiers (or any tier): stop. The sequential-from-0
      // order means everything already copied is a valid prefix.
      CLIO_CO_RETURN;
    }
    recached += len;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HealPrimaryFromRemote(
    const TagId &tag_id, const std::string &blob_name,
    clio::run::u32 remote_c, clio::run::u64 end, clio::run::u64 round) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  auto *cte = GetCoreClient();
  const clio::run::PoolQuery at = clio::run::PoolQuery::DirectId(remote_c);
  clio::run::u64 remote_size = 0;
  {
    auto st = cte->AsyncGetBlobSize(tag_id, blob_name, at, 0);
    CLIO_CO_AWAIT(st);
    // The copy's STORED bytes: a remote copy that itself lost a tail in a
    // restart cannot heal anyone past what it holds.
    if (st->GetReturnCode() != 0 || st->size_ - st->lost_bytes_ < end) {
      CLIO_CO_RETURN;
    }
    remote_size = st->size_ - st->lost_bytes_;
  }
  // Under the blob's write token: the re-cache re-reads the remote copy and
  // must not land over a write that refills the primary meanwhile.
  std::vector<std::string> keys{BlobKey(tag_id, blob_name)};
  CLIO_CO_AWAIT(LockBlobs(keys));
  {
    auto ps = cte->AsyncGetBlobSize(tag_id, blob_name,
                                    clio::run::PoolQuery::Local(), 0);
    CLIO_CO_AWAIT(ps);
    const bool covered =
        ps->GetReturnCode() == 0 && ps->size_ - ps->lost_bytes_ >= end;
    // Asked under the token: a change that comes after this waits for it.
    const bool changed = round != 0 && !compare_.Running(keys[0], round);
    if (!covered && !changed) {
      clio::run::u64 recached = 0;
      CLIO_CO_AWAIT(RecachePrimary(tag_id, blob_name, 0, remote_size,
                                   recached, at));
      HLOG(kWarning, "replication: {}.{}/{} primary re-cached from the remote "
           "copy on container {}: {} of {} byte(s)",
           tag_id.major_, tag_id.minor_, blob_name, remote_c, recached,
           remote_size);
    }
  }
  UnlockBlobs(keys);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::LogUnservedRead(const clio::cte::core::GetBlobTask &task,
                              const std::string &blob_name, clio::run::u64 lo,
                              clio::run::u64 end, clio::run::u64 primary_size,
                              bool primary_unreadable, bool any_replica) {
  if (task.GetReturnCode() == 0) return;
  const clio::run::u32 owner = OwnerOf(task.tag_id_, blob_name);
  // A blob no copy holds at a live owner is simply absent (a file hole, a
  // deleted blob): the native "no such blob", not a failure (#1451).
  if (primary_size == 0 && !primary_unreadable && !any_replica &&
      ContainerAlive(owner)) {
    return;
  }
  // Which answer a read nobody could serve ends with, and where it was asked
  // (#1169: a double node loss took ~80 s per read to fail). Rate-limited:
  // every page of a dead pair lands here.
  static std::atomic<clio::run::u64> logged{0};
  const clio::run::u64 k = logged.fetch_add(1, std::memory_order_relaxed);
  if (k >= 8 && k % 256 != 0) return;
  // Which core answer and why (#1290): the stand-in flag the router set, and
  // the local entry's size (0 = absent or emptied), so a "no blob" answered
  // for a dead owner's page names its path.
  HLOG(kWarning, "replication: {}.{}/{} [{}, {}) served by no copy; core rc "
       "{} at container {} (owner {}, owner alive {}, stand-in flag {}, local "
       "size {}, unreadable {}; {} such reads so far)", task.tag_id_.major_,
       task.tag_id_.minor_, blob_name, lo, end, task.GetReturnCode(),
       container_id_, owner, ContainerAlive(owner),
       (task.context_.op_flags_ & clio::cte::core::Context::kStandInRead) != 0,
       primary_size, primary_unreadable, k + 1);
}

clio::run::TaskResume Runtime::GetBlob(
    clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Explicit replica addressing passes through untouched.
  if (task->context_.replica_ != 0) {
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlob,
                           task.template Cast<clio::run::Task>()));
    CLIO_CO_RETURN;
  }
  if (OwedRound() && OwnerOf(task->tag_id_, task->blob_name_.str()) ==
                         container_id_) {
    clio::run::u32 lost = 0;
    CLIO_CO_AWAIT(AwaitOwed(task->tag_id_, task->blob_name_.str(), OwedOp(),
                            nullptr, &lost));
    if (lost != 0) {
      task->SetReturnCode(lost);
      CLIO_CO_RETURN;
    }
  }
  if (OwedRound() || old_copies_.load(std::memory_order_acquire) != 0) {
    bool ok = true;
    CLIO_CO_AWAIT(AwaitMayServe(task->tag_id_, task->blob_name_.str(), &ok));
    if (!ok) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  if (missed_.NumUnknown() != 0) {
    const TagId tag = task->tag_id_;
    const std::string name = task->blob_name_.str();
    bool unknown = false;
    CLIO_CO_AWAIT(CheckUnknown(tag, name, &unknown));
    if (unknown) {
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
  }
  {
    auto *cte = GetCoreClient();
    std::string blob_name = task->blob_name_.str();
    // The range a copy must COVER to serve this read: the scalar range, or
    // the union of a vectored read's segments (the same union the core's
    // torn-layout guard uses).
    clio::run::u64 req_lo = 0, end = 0;
    clio::cte::core::BlobRequestRange(*task, &req_lo, &end);
    (void)req_lo;
    clio::run::u64 served_total = 0;  // full size of whatever copy served

    // 1. Primary (the LOCAL core container — the task was routed here by
    //    the same hash the core pool uses, so this is the blob's owner):
    //    cache hit iff it COVERS the requested range. A dropped primary
    //    reads as size 0; an interrupted re-cache leaves a prefix that
    //    still hits for ranges inside it. Forwarding the ORIGINAL task
    //    keeps vectored segments, flags and OUT-context reporting intact.
    clio::run::u64 primary_size = 0;
    clio::run::u64 primary_lost = 0;  // bytes a restart took (#1163)
    {
      // After a restart the primary may be behind its remote copy (#1164).
      bool here = true;
      CLIO_CO_AWAIT(BeforeOwnerChange(task->tag_id_, blob_name, here));
      if (!here) {
        task->SetReturnCode(clio::cte::core::kDataAwayRc);
        CLIO_CO_RETURN;
      }
    }
    {
      auto size_task = cte->AsyncGetBlobSize(task->tag_id_, blob_name,
                                             clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(size_task);
      if (size_task->GetReturnCode() == 0) {
        primary_size = size_task->size_;  // logical: stored + lost
        primary_lost = size_task->lost_bytes_;
      }
    }
    bool primary_unreadable = false;
    if (primary_size >= end) {
      CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlob,
                             task.template Cast<clio::run::Task>()));
      if (task->GetReturnCode() != clio::cte::core::kGetBlobIoErrorRc ||
          (config_.num_replicas_ <= 0 && config_.remote_copies_ <= 0)) {
        CLIO_CO_RETURN;
      }
      // The primary's blocks did not come back (their device or node is
      // down): serve the read from a replica instead, and do not re-cache
      // into a primary whose blocks are unreachable.
      primary_unreadable = true;
      task->SetReturnCode(0);
    }

    // 2. Miss: serve from the first persistent replica that covers the
    //    range (the post-drop state), then restore the DRAM fast path by
    //    copying the WHOLE replica back into the primary (best-effort).
    bool served = false;
    bool any_replica = false;  // some replica holds bytes of this blob
    static const bool heal_trace = getenv("CLIO_HEAL_TRACE") != nullptr;
    if (heal_trace) {
      fprintf(stderr, "[heal] blob=%s primary_size=%llu end=%llu replicas=%d\n",
              blob_name.c_str(), (unsigned long long)primary_size,
              (unsigned long long)end, config_.num_replicas_);
    }
    for (int r = 1; r <= config_.num_replicas_ && !served; ++r) {
      clio::run::u64 rep_size = 0;
      {
        auto size_task = cte->AsyncGetBlobSize(
            task->tag_id_, blob_name, clio::run::PoolQuery::Local(), r);
        CLIO_CO_AWAIT(size_task);
        if (heal_trace) {
          fprintf(stderr, "[heal]   replica %d rc=%d size=%llu\n", r,
                  (int)size_task->GetReturnCode(),
                  (unsigned long long)size_task->size_);
        }
        if (size_task->GetReturnCode() != 0) {
          continue;
        }
        rep_size = size_task->size_;
        any_replica = any_replica || rep_size > 0;
      }
      // COVERAGE IS A STORED-BYTES QUESTION, AND `end` IS LOGICAL.
      //
      // `rep_size` is the replica's STORED size; `end` is the end of the
      // range the CALLER asked for, in the blob's logical bytes. For an
      // untransformed copy those are the same currency and comparing them
      // is right: a replica holding a prefix must not serve past it.
      //
      // For a TRANSFORMED copy they are not. A 64KB blob stored compressed
      // in 177 bytes made every replica look "too small" (177 < 65536), so
      // no replica could ever heal a compressed blob -- the read fell
      // through to a core whose primary had just been dropped and returned
      // an error. That is the #886 stack case: drop the primary, and the
      // durable replica that exists to survive exactly that could not be
      // used.
      //
      // A transformed replica holds the blob's WHOLE stored image, so it
      // can serve any logical range -- the codec above expands it. We only
      // learn the transform state from the get itself (context_ reports it
      // OUT), so a short replica is ATTEMPTED and then accepted only if it
      // really was transformed. Untransformed short replicas are rejected
      // exactly as before, without an extra round trip.
      const bool covers_logical = rep_size >= end;
      task->context_.replica_ = r;
      task->context_.transform_flags_ = 0;
      CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlob,
                             task.template Cast<clio::run::Task>()));
      const clio::run::u32 rep_transform = task->context_.transform_flags_;
      task->context_.replica_ = 0;
      if (task->GetReturnCode() != 0) {
        continue;
      }
      if (!covers_logical && rep_transform == 0) {
        if (heal_trace) {
          fprintf(stderr,
                  "[heal]   replica %d TOO SMALL and untransformed "
                  "(%llu < %llu)\n",
                  r, (unsigned long long)rep_size, (unsigned long long)end);
        }
        continue;
      }
      if (heal_trace) {
        fprintf(stderr, "[heal]   replica %d SERVED (stored %llu, transform "
                "0x%x)\n", r, (unsigned long long)rep_size, rep_transform);
      }
      clio::run::u64 recached = 0;
      if (!primary_unreadable) {
        // Under the blob's write token: the re-cache re-reads the replica
        // and must not copy it over a write that lands meanwhile.
        std::vector<std::string> heal_keys{BlobKey(task->tag_id_, blob_name)};
        CLIO_CO_AWAIT(LockBlobs(heal_keys));
        auto ps = cte->AsyncGetBlobSize(task->tag_id_, blob_name,
                                        clio::run::PoolQuery::Local(), 0);
        CLIO_CO_AWAIT(ps);
        // A writer refilled (or rewrote) the primary meanwhile: keep it.
        if (!(ps->GetReturnCode() == 0 && ps->size_ - ps->lost_bytes_ >= end)) {
          CLIO_CO_AWAIT(RecachePrimary(task->tag_id_, blob_name, r, rep_size,
                                       recached));
        }
        UnlockBlobs(heal_keys);
      }
      served = true;
      served_total = rep_size;
    }
    if (!served && config_.remote_copies_ > 0 &&
        (primary_unreadable || primary_size < end)) {
      // Another node holds a copy, in two cases. Every local copy sits on a
      // dead device (#1114): serve from the remote, no re-cache -- the
      // primary's blocks are unreachable. Or the primary is SHORT of the
      // range on a healthy device (#1161): after a restart the WAL replay
      // drops the blocks that lived in the RAM tier and keeps the blob at
      // what is left, so a fsynced range whose primary died with the node
      // read back as a HOLE through the native short-range semantics below,
      // while the remote copy -- written through before the fsync was acked
      // -- still held it. A legitimately short blob is short on the remote
      // too, and the read then falls through to those semantics as before.
      bool remote = false;
      clio::run::u32 remote_c = 0;
      CLIO_CO_AWAIT(ReadRemoteCopy(task, remote, &remote_c));
      if (remote) {
        // Heal unless the primary's DEVICE is gone: a primary that merely
        // lost bytes in a restart (reported as unreadable for the lost
        // range) sits on a healthy device and takes the copy back.
        if (!primary_unreadable || primary_lost != 0) {
          CLIO_CO_AWAIT(HealPrimaryFromRemote(task->tag_id_, blob_name,
                                              remote_c, end));
        }
        task->SetReturnCode(0);
        CLIO_CO_RETURN;
      }
    }
    if (!served) {
      // Nothing covers the range: forward to the core so the caller gets
      // the pool's NATIVE semantics for absent blobs and short ranges —
      // interposition must not invent its own error space.
      CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlob,
                             task.template Cast<clio::run::Task>()));
      LogUnservedRead(*task, blob_name, req_lo, end, primary_size,
                      primary_unreadable, any_replica);
      CLIO_CO_RETURN;
    }

    // 3. Populate this node's local cache (issue #886 distributed
    //    coherence). Re-probe first: after the re-cache above the local
    //    primary usually covers, and copying onto ourselves would be a
    //    pointless duplicate write. Only a genuinely remote reader falls
    //    through to CacheLocalCopy + registration.
    {
      auto lsize = cte->AsyncGetBlobSize(task->tag_id_, blob_name,
                                         clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(lsize);
      if (!(lsize->GetReturnCode() == 0 && lsize->size_ >= served_total)) {
        bool cached = false;
        clio::run::u64 version = 0;
        CLIO_CO_AWAIT(CacheLocalCopy(task->tag_id_, blob_name, served_total,
                                cached, &version));
        if (cached) {
          // VERSION-CHECKED registration (the #894 race, here): a write that
          // landed between the copy's fetch and this registration ran its
          // invalidation before we were registered, so the copy would stay
          // stale -- served to later reads as older bytes. The owner rejects
          // the registration when the blob moved past `version`; drop the
          // copy then, and the next read refetches.
          auto reg = cte->AsyncRegisterReplicaContainer(
              task->tag_id_, blob_name, CLIO_IPC->GetNodeId(),
              clio::run::PoolQuery::Dynamic(), version);
          CLIO_CO_AWAIT(reg);
          if (reg->GetReturnCode() != 0) {
            auto del = cte->AsyncDelBlob(task->tag_id_, blob_name,
                                         clio::run::PoolQuery::Local(),
                                         clio::cte::core::kDelCacheCopyOnly);
            CLIO_CO_AWAIT(del);
          }
        }
      }
    }
    task->return_code_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MultiPutBlobLocal(
    clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Explicit replica addressing passes through untouched (same gate as the
  // scalar PutBlob): e.g. the cache layer's kCacheReplica-aimed batches are
  // internal replica writes, not primary puts to replicate.
  if (task->context_.replica_ != 0) {
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kMultiPutBlob,
                           task.template Cast<clio::run::Task>()));
    CLIO_CO_RETURN;
  }
  // One writer per blob (LockBlobs): every blob of the batch, at once.
  struct Unlocker {
    Runtime *rt;
    std::vector<std::string> keys;
    ~Unlocker() { rt->UnlockBlobs(keys); }
  };
  std::vector<std::string> batch_keys;
  {
    clio::cte::core::MultiPutBatchView pre;
    if (clio::cte::core::MultiPutBatchView::Attach(*task, &pre)) {
      for (size_t d = 0; d < pre.size(); ++d) {
        if (!pre.RecordValid(d)) continue;
        batch_keys.push_back(
            BlobKey(pre.descs_[d].tag_id_, pre.descs_[d].blob_name_));
      }
    }
  }
  CLIO_CO_AWAIT(LockBlobs(batch_keys));
  Unlocker batch_unlock{this, batch_keys};
  {
    // Same guard as the scalar put: no record may re-grow a primary that
    // lost its bytes (see RefillPrimaryBeforeWrite).
    clio::cte::core::MultiPutBatchView pre;
    if (clio::cte::core::MultiPutBatchView::Attach(*task, &pre)) {
      for (size_t d = 0; d < pre.size(); ++d) {
        if (!pre.RecordValid(d) || pre.descs_[d].offset_ == 0) continue;
        bool refilled = true;
        CLIO_CO_AWAIT(RefillPrimaryBeforeWrite(pre.descs_[d].tag_id_,
                                               pre.descs_[d].blob_name_,
                                               pre.descs_[d].offset_,
                                               refilled));
        if (!refilled) {
          task->first_rc_ = 10 + clio::cte::core::kPutNoSpaceRc;
          task->SetReturnCode(task->first_rc_);
          CLIO_CO_RETURN;
        }
      }
    }
  }
  // Primary batch on the core, verbatim (zero-copy slices, one completion).
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kMultiPutBlob,
                         task.template Cast<clio::run::Task>()));
  if (task->GetReturnCode() != 0) {
    CLIO_CO_RETURN;
  }
  {
    auto *cte = GetCoreClient();
    // Shared batch decode (blob_batch.h — the same view the core executes);
    // the slices stay zero-copy: the batch buffer outlives this task, and
    // each replica put completes before the next is issued.
    clio::cte::core::MultiPutBatchView batch;
    if (clio::cte::core::MultiPutBatchView::Attach(*task, &batch) &&
        config_.replicate_period_ms_ > 0) {
      // ASYNC write-through: mark every record dirty for the periodic sweep
      // and ack the batch now (see PutBlob).
      for (size_t d = 0; d < batch.size(); ++d) {
        EnqueueReplication(batch.descs_[d].tag_id_, batch.descs_[d].blob_name_);
      }
    } else if (batch.base_ != nullptr) {
      for (size_t d = 0; d < batch.size(); ++d) {
        const auto &desc = batch.descs_[d];
        if (!batch.RecordValid(d)) {
          continue;  // malformed entry — already counted by the core batch
        }
        ctp::ipc::ShmPtr<> slice = batch.RecordSlice(d);
        for (int r = 1; r <= config_.num_replicas_; ++r) {
          // Same context derivation as the scalar sync path: the batch
          // context passes through (persistence, preallocation, transform)
          // with only the replica addressing overridden.
          Context rep_ctx = task->context_;
          rep_ctx.replica_ = r;
          rep_ctx.replica_flags_ = task->context_.replica_flags_ |
                                   clio::cte::core::REPLICA_FIXED |
                                   clio::cte::core::REPLICA_PERSISTENT;
          if (rep_ctx.min_persistence_level_ < 1) {
            rep_ctx.min_persistence_level_ = 1;
          }
          auto put = cte->AsyncPutBlob(desc.tag_id_, desc.blob_name_,
                                       desc.offset_, desc.size_, slice,
                                       config_.replica_score_, rep_ctx, 0u,
                                       clio::run::PoolQuery::Local());
          CLIO_CO_AWAIT(put);
          if (put->GetReturnCode() != 0 && task->first_rc_ == 0) {
            task->first_rc_ = 30 + put->GetReturnCode();
            task->SetReturnCode(task->first_rc_);
          }
        }
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReconcilePrimaryWithRemote(
    const TagId &tag_id, const std::string &blob_name, bool &healed) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  healed = false;
  if (!is_restart_ || config_.remote_copies_ <= 0 ||
      OwnerOf(tag_id, blob_name) != container_id_) {
    CLIO_CO_RETURN;
  }
  const std::string key = BlobKey(tag_id, blob_name);
  const clio::run::u64 round = compare_.Begin(key);
  if (round == 0) CLIO_CO_RETURN;  // compared since the restart
  // Asked after Begin(): a change that ended before is on the list by now.
  // Then this owner is the current one, unless it lost its store.
  const bool unknown = missed_.Unknown(tag_id, blob_name);
  if (!unknown && CopyMissedChange(tag_id, blob_name)) {
    compare_.End(key, round, false);
    CLIO_CO_RETURN;
  }
  bool answered = true;
  auto *cte = GetCoreClient();
  clio::run::u64 have = 0;
  {
    auto ps = cte->AsyncGetBlobSize(tag_id, blob_name,
                                    clio::run::PoolQuery::Local(), 0);
    CLIO_CO_AWAIT(ps);
    if (ps->GetReturnCode() == 0) have = ps->size_ - ps->lost_bytes_;
  }
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n) &&
                  !healed; ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (unknown && missed_.Has(c, tag_id, blob_name)) continue;
    if (!ContainerAlive(c)) {
      answered = false;
      continue;
    }
    auto rs = cte->AsyncGetBlobSize(tag_id, blob_name,
                                    clio::run::PoolQuery::DirectId(c), 0);
    CLIO_CO_AWAIT(rs);
    if (rs->GetReturnCode() != 0) {
      if (!clio::cte::core::IsBlobAbsentRc(rs->GetReturnCode())) {
        answered = false;
      }
      continue;
    }
    const clio::run::u64 theirs = rs->size_ - rs->lost_bytes_;
    if (theirs <= have) continue;
    HLOG(kWarning, "replication: {}.{}/{} holds {} byte(s) after the restart "
         "but its remote copy on container {} holds {}; healing the primary "
         "from the copy", tag_id.major_, tag_id.minor_, blob_name, have, c,
         theirs);
    CLIO_CO_AWAIT(HealPrimaryFromRemote(tag_id, blob_name, c, theirs,
                                        round));
    healed = true;
  }
  if (healed) {
    // The copy may not have fitted. What is missing then is not a hole.
    bool missing = false;
    CLIO_CO_AWAIT(MissingHere(tag_id, blob_name, &missing));
    answered = !missing;
  }
  compare_.End(key, round, answered);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::NoteCompareChange(const TagId &tag_id,
                                const std::string &blob_name,
                                CompareStates::Hold *hold) {
  if (!is_restart_ || config_.remote_copies_ <= 0 ||
      OwnerOf(tag_id, blob_name) != container_id_) {
    return false;
  }
  return compare_.Changed(BlobKey(tag_id, blob_name), hold);
}

std::unique_ptr<CompareStates::Hold[]> Runtime::NoteBatchChange(
    const clio::cte::core::MultiPutBatchView &batch) {
  auto holds = std::make_unique<CompareStates::Hold[]>(batch.size());
  for (size_t d = 0; d < batch.size(); ++d) {
    if (!batch.RecordValid(d)) continue;
    const auto &desc = batch.descs_[d];
    const bool drops = (desc.flags_ & clio::cte::core::kCtePutReplace) != 0;
    // Before it happens, as PutBlob() does.
    if (drops && OwnerOf(desc.tag_id_, desc.blob_name_) == container_id_) {
      NoteCopiesMissed(desc.tag_id_, desc.blob_name_, container_id_, true);
    }
    NoteCompareChange(desc.tag_id_, desc.blob_name_,
                      drops ? &holds[d] : nullptr);
  }
  return holds;
}

clio::run::TaskResume Runtime::AwaitFetch(const TagId &tag_id,
                                          const std::string &blob_name) {
  CLIO_TASK_BODY_BEGIN
  std::vector<std::string> keys{BlobKey(tag_id, blob_name)};
  CLIO_CO_AWAIT(LockBlobs(keys));
  UnlockBlobs(keys);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetBlobSize(
    clio::run::shared_ptr<clio::cte::core::GetBlobSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->replica_ == clio::cte::core::kAnyNodeCopy) {
    CLIO_CO_AWAIT(FindAnyNodeCopy(task));
    CLIO_CO_RETURN;
  }
  // Explicit replica probes pass through untouched.
  if (task->replica_ != 0) {
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlobSize,
                           task.template Cast<clio::run::Task>()));
    CLIO_CO_RETURN;
  }
  if (OwedRound() && OwnerOf(task->tag_id_, task->blob_name_.str()) ==
                         container_id_) {
    clio::run::u32 lost = 0;
    CLIO_CO_AWAIT(AwaitOwed(task->tag_id_, task->blob_name_.str(), OwedOp(),
                            nullptr, &lost));
    if (lost != 0) {
      task->SetReturnCode(lost);
      CLIO_CO_RETURN;
    }
  }
  if (OwedRound() || old_copies_.load(std::memory_order_acquire) != 0) {
    bool ok = true;
    CLIO_CO_AWAIT(AwaitMayServe(task->tag_id_, task->blob_name_.str(), &ok));
    if (!ok) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  if (missed_.NumUnknown() != 0) {
    const TagId tag = task->tag_id_;
    const std::string name = task->blob_name_.str();
    bool unknown = false;
    CLIO_CO_AWAIT(CheckUnknown(tag, name, &unknown));
    if (unknown) {
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
  }
  {
    // A size is what a copy of the blob is built from (#1164): after a
    // restart make sure the primary is not behind its remote copy first.
    const std::string name = task->blob_name_.str();
    bool here = true;
    CLIO_CO_AWAIT(BeforeOwnerChange(task->tag_id_, name, here));
    if (!here) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kGetBlobSize,
                         task.template Cast<clio::run::Task>()));
  // A dropped primary reads as size 0 while its replicas still hold the
  // bytes. Size-then-read callers key "absent" off this, so report the
  // LOGICAL size: the best replica's. (A blob that never existed fails the
  // forward above with the core's native rc and never reaches here.)
  if (task->GetReturnCode() == 0 && task->size_ == 0) {
    auto *cte = GetCoreClient();
    std::string blob_name = task->blob_name_.str();
    for (int r = 1; r <= config_.num_replicas_; ++r) {
      auto size_task = cte->AsyncGetBlobSize(
          task->tag_id_, blob_name, clio::run::PoolQuery::Local(), r);
      CLIO_CO_AWAIT(size_task);
      if (size_task->GetReturnCode() == 0 && size_task->size_ > task->size_) {
        task->size_ = size_task->size_;
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CacheLocalCopy(const TagId &tag_id,
                                              const std::string &blob_name,
                                              clio::run::u64 total,
                                              bool &cached,
                                              clio::run::u64 *version) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  cached = false;
  *version = 0;
  auto *cte = GetCoreClient();
  for (clio::run::u64 off = 0; off < total; off += kReplicateChunkBytes) {
    clio::run::u64 len = std::min(kReplicateChunkBytes, total - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    if (buf.IsNull()) {
      CLIO_CO_RETURN;
    }
    ctp::ipc::ShmPtr<> buf_ptr = buf.shm_.template Cast<void>();

    auto get_task = cte->AsyncGetBlob(tag_id, blob_name, off, len,
                                      /*flags=*/0, buf_ptr);
    CLIO_CO_AWAIT(get_task);
    if (get_task->GetReturnCode() != 0) {
      CLIO_IPC->FreeBuffer(buf);
      CLIO_CO_RETURN;
    }
    // Every chunk must come from ONE version of the blob: a write landing
    // between chunk fetches would otherwise splice two versions together.
    const clio::run::u64 v = get_task->context_.version_;
    if (off == 0) {
      *version = v;
    } else if (v != *version) {
      CLIO_IPC->FreeBuffer(buf);
      auto del = cte->AsyncDelBlob(tag_id, blob_name,
                                   clio::run::PoolQuery::Local(),
                                   clio::cte::core::kDelCacheCopyOnly);
      CLIO_CO_AWAIT(del);
      CLIO_CO_RETURN;
    }

    Context put_ctx;
    put_ctx.replica_ = 0;
    put_ctx.min_persistence_level_ = 0;
    auto put_task = cte->AsyncPutBlob(tag_id, blob_name, off, len, buf_ptr,
                                      config_.cache_score_, put_ctx,
                                      /*flags=*/0,
                                      clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(put_task);
    CLIO_IPC->FreeBuffer(buf);
    if (put_task->GetReturnCode() != 0) {
      CLIO_CO_RETURN;  // abandon; partial local copies are never served
    }
  }
  cached = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication

// Define ChiMod entry points (alloc/new/name/destroy) so the runtime's module
// manager can dlopen and instantiate this chimod.
CLIO_TASK_CC(clio::cte::replication::Runtime)
