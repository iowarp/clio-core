/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * BSD 3-Clause License. See LICENSE file.
 */

/**
 * BatchManager implementation — see batch_manager.h for the design.
 */

#include "clio_runtime/batch_manager.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <utility>

#include "clio_runtime/container.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/pool_manager.h"
#include "clio_runtime/pool_query.h"
#include "clio_runtime/singletons.h"
#include "clio_runtime/worker.h"

namespace clio::run {

// CLIO_COLL_PROF=1: stage profiling for the collective path. A collective that
// takes ~1ms end to end is not attributable without knowing WHICH stage ate it,
// and the stages have very different fixes: waiting for the last member is the
// network and the callers' skew, waiting for the flusher to notice is a wakeup
// problem, and the rest is aggregate build + execute + broadcast. Accumulates
// per stage and dumps every 64 collectives.
namespace collprof {
static std::atomic<uint64_t> skew_ns{0};      // first member -> last member
static std::atomic<uint64_t> notice_ns{0};    // last member -> flusher noticed
static std::atomic<uint64_t> build_ns{0};     // noticed -> aggregate submitted
static std::atomic<uint64_t> exec_ns{0};      // submitted -> aggregate done
static std::atomic<uint64_t> bcast_ns{0};     // aggregate done -> members done
static std::atomic<uint64_t> n{0};
static std::atomic<uint64_t> notice_max_ns{0};
inline bool On() {
  // Must test for a non-EMPTY value, not just a non-null pointer: the harness
  // passes CLIO_COLL_PROF through docker-compose as "${CLIO_COLL_PROF:-}",
  // which sets it to the empty string when unset. getenv then returns a valid
  // pointer to "" and a null check would leave profiling permanently on.
  static bool on = [] {
    const char *e = std::getenv("CLIO_COLL_PROF");
    return e != nullptr && *e != '\0' && *e != '0';
  }();
  return on;
}
inline void Bump(std::atomic<uint64_t> &m, uint64_t v) {
  uint64_t cur = m.load(std::memory_order_relaxed);
  while (v > cur && !m.compare_exchange_weak(cur, v)) {}
}
inline void Dump() {
  uint64_t c = n.load();
  if (c == 0 || c % 64 != 0) return;
  HLOG(kInfo,
       "[COLLPROF] n={} mean us: skew={} notice={} build={} exec={} bcast={} "
       "| notice_max={}us",
       c, skew_ns.load() / 1000 / c, notice_ns.load() / 1000 / c,
       build_ns.load() / 1000 / c, exec_ns.load() / 1000 / c,
       bcast_ns.load() / 1000 / c, notice_max_ns.load() / 1000);
}
}  // namespace collprof

u64 BatchManager::NowNs() {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void BatchManager::Add(const clio::run::shared_ptr<Task> &task) {
  const PoolQuery &q = task->pool_query_;
  GroupKey key{task->pool_id_, task->method_, q.GetContainerHash(),
               q.GetBatchKey()};
  const bool count_based = q.IsAllToOneMode();
  std::lock_guard<std::mutex> lk(mu_);
  Group &group = groups_[key];
  if (group.members.empty()) {
    // AllToOne: a count-based barrier — flush only once tasks from every
    // container have arrived (FlushDue checks the count against the pool's
    // container count); no time window. ManyToOne: the first arrival starts the
    // batch window.
    group.count_based = count_based;
    if (!count_based) {
      group.deadline_ns = NowNs() + q.GetBatchForNs();
    }
  }
  group.members.push_back(task);
  if (collprof::On()) {
    u64 now = NowNs();
    if (group.members.size() == 1) group.first_add_ns = now;
    group.last_add_ns = now;
  }
}

bool BatchManager::FlushDue(Worker *worker) {
  std::vector<std::pair<GroupKey, Group>> due;
  bool pending_remains = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (groups_.empty()) {
      return false;
    }
    u64 now = NowNs();
    auto *pool_manager = CLIO_POOL_MANAGER;
    for (auto it = groups_.begin(); it != groups_.end();) {
      bool ready;
      if (it->second.count_based) {
        // AllToOne barrier: ready once a task from every container in the pool
        // has been aggregated. Each member is one container's contribution
        // (the collective contract — one task per container), so the
        // accumulated member count IS the number of aggregations performed;
        // when it reaches the pool's container count, the aggregate runs.
        // num_containers is read live (not at Add) so a transiently-unregistered
        // pool just keeps the group pending until it resolves.
        const PoolInfo *pool_info =
            pool_manager ? pool_manager->GetPoolInfo(it->first.pool_id)
                         : nullptr;
        u32 num_containers =
            (pool_info != nullptr) ? pool_info->num_containers_ : 0;
        ready = (num_containers > 0) &&
                (it->second.members.size() >= num_containers);
      } else {
        // ManyToOne: ready once the time window has elapsed.
        ready = now >= it->second.deadline_ns;
      }
      if (ready) {
        if (in_flight_.count(it->first) != 0) {
          // An aggregate for this key is still running. Leave the group in
          // place so members keep accumulating; it flushes once the in-flight
          // aggregate completes (OnAggregateComplete clears in_flight_).
          ++it;
          continue;
        }
        in_flight_.insert(it->first);  // claim: this group's aggregate is ours
        if (collprof::On()) it->second.deadline_ns = NowNs();  // reuse: ready_ns
        due.emplace_back(it->first, std::move(it->second));
        it = groups_.erase(it);
      } else {
        ++it;
      }
    }
    // groups_ still holds not-yet-due groups AND in-flight-blocked groups; keep
    // the leader polling so a blocked group flushes promptly once released.
    pending_remains = !groups_.empty();
  }
  for (auto &[key, group] : due) {
    BuildAndSubmit(worker, key, group);
  }
  // Report busy if we flushed anything or still have groups awaiting their
  // window, so the leader worker keeps polling rather than deep-sleeping.
  return !due.empty() || pending_remains;
}

void BatchManager::ReleaseClaim(const GroupKey &key) {
  std::lock_guard<std::mutex> lk(mu_);
  in_flight_.erase(key);
}

void BatchManager::FailMembers(
    Worker *worker, std::vector<clio::run::shared_ptr<Task>> &members) {
  for (auto &member : members) {
    member->SetReturnCode(static_cast<u32>(kUnknownPoolRc));
    // Owning for the hand-off to the net queue (see OnAggregateComplete).
    if (member->IsRemote()) {
      member->RunFuture().GetTaskPtr() = member;
    }
    worker->EndTaskWithoutContainer(member);
  }
  members.clear();
}

void BatchManager::BuildAndSubmit(Worker *worker, const GroupKey &key,
                                  Group &group) {
  if (group.members.empty()) {
    return;
  }
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto container = pool_manager->GetStaticContainer(key.pool_id).get();
  if (container == nullptr) {
    HLOG(kError, "BatchManager: no container for pool {} (failing {} tasks)",
         key.pool_id, group.members.size());
    ReleaseClaim(key);
    FailMembers(worker, group.members);
    return;
  }

  // Aggregate task = a copy of the first member; combine the rest in as inputs.
  clio::run::shared_ptr<Task> agg =
      container->NewCopyTask(key.method, group.members[0], /*deep=*/true);
  if (agg.IsNull()) {
    HLOG(kError, "BatchManager: NewCopyTask failed for pool {} method {}",
         key.pool_id, key.method);
    ReleaseClaim(key);
    FailMembers(worker, group.members);
    return;
  }
  // Combine each remaining member's INPUTS into the aggregate (AggregateIn).
  // Default is a no-op, so without a chimod override the aggregate is simply a
  // copy of the first member (barrier/dedup collective).
  for (size_t i = 1; i < group.members.size(); ++i) {
    container->AggregateIn(key.method, agg, group.members[i]);
  }

  // Run the aggregate locally on the leader as a fresh, self-owned task.
  // NewCopyTask copied the member's task_flags_ but NOT its run_ctx_
  // (Task::Copy leaves run ctx per-task). Clear the execution-lifecycle flags
  // the member had accumulated so the submit path (ipc_->Send -> IpcCpu2Self::
  // SendIn -> BeginTask) gives this aggregate its OWN RunContext + future.
  agg->task_id_ = CreateTaskId();
  agg->pool_query_ = PoolQuery::Local();
  agg->SetFlags(TASK_BATCH_AGGREGATE);
  // routed_/started_ now live on the aggregate's own (fresh) RunContext, which
  // ipc_->Send -> IpcCpu2Self::SendIn -> BeginTask allocates below.

  // Remember the originals to broadcast to when the aggregate completes, and
  // map the aggregate back to its group key so OnAggregateComplete can release
  // the in-flight claim (allowing the next batch for this key to flush).
  {
    std::lock_guard<std::mutex> lk(pending_mu_);
    pending_[agg->task_id_.unique_] = std::move(group.members);
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    agg_group_[agg->task_id_.unique_] = key;
  }
  if (collprof::On()) {
    AggTiming t;
    t.first_add_ns = group.first_add_ns;
    t.last_add_ns = group.last_add_ns;
    t.ready_ns = group.deadline_ns;  // FlushDue stamped the notice time here
    t.submitted_ns = NowNs();
    std::lock_guard<std::mutex> lk(prof_mu_);
    prof_[agg->task_id_.unique_] = t;
  }

  ipc_->Send(agg);
}

bool BatchManager::IsAggregate(const clio::run::shared_ptr<Task> &task) const {
  return !task.IsNull() && task->task_flags_.Any(TASK_BATCH_AGGREGATE);
}

void BatchManager::OnAggregateComplete(Worker *worker,
                                       clio::run::shared_ptr<Task> &agg) {
  // Release the in-flight claim for this group key first, so a fresh batch can
  // start now that this aggregate's effects are fully settled. Done before the
  // broadcast below (which only signals the original submitters) so the leader
  // can begin the next batch promptly.
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto git = agg_group_.find(agg->task_id_.unique_);
    if (git != agg_group_.end()) {
      in_flight_.erase(git->second);
      agg_group_.erase(git);
    }
  }

  std::vector<clio::run::shared_ptr<Task>> members;
  {
    std::lock_guard<std::mutex> lk(pending_mu_);
    auto it = pending_.find(agg->task_id_.unique_);
    if (it == pending_.end()) {
      return;
    }
    members = std::move(it->second);
    pending_.erase(it);
  }

  auto *pool_manager = CLIO_POOL_MANAGER;
  DynamicContainer container =
      (agg->ExecContainer().IsValid())
          ? agg->ExecContainer()
          : pool_manager->GetStaticContainer(agg->pool_id_);
  ContainerHold cont = container.get();
  if (cont == nullptr) {
    HLOG(kError, "BatchManager: no container to broadcast aggregate for pool {}",
         agg->pool_id_);
    FailMembers(worker, members);
    return;
  }

  AggTiming timing;
  bool have_timing = false;
  if (collprof::On()) {
    std::lock_guard<std::mutex> lk(prof_mu_);
    auto pit = prof_.find(agg->task_id_.unique_);
    if (pit != prof_.end()) {
      timing = pit->second;
      have_timing = true;
      prof_.erase(pit);
    }
  }
  const u64 agg_done_ns = collprof::On() ? NowNs() : 0;

  u32 rc = agg->GetReturnCode();
  ContainerId completer = agg->GetCompleter();
  u32 method = agg->method_;

  // Serialize the aggregate's OUT fields once. ManyToOne distributes the single
  // collective result to every member via SerializeOut copy-back (the original
  // spec's `member->SerializeOut(aggregate)`), NOT AggregateOut — that is the
  // replica-gather (N->1) merge. Here it is one result broadcast 1->N.
  clio::run::priv::vector<char> out_buf(CLIO_PRIV_ALLOC);
  clio::run::DefaultSaveArchive save_ar(clio::run::LocalMsgType::kSerializeOut, out_buf);
  cont->LocalSaveTask(method, save_ar, agg);

  for (auto &member : members) {
    // Copy the aggregate's OUT into this member (broadcast).
    clio::run::DefaultLoadArchive load_ar(save_ar.GetMutableData());
    load_ar.Reset(clio::run::LocalMsgType::kSerializeOut);
    cont->LocalLoadTask(member->method_, load_ar, member);
    member->SetReturnCode(rc);
    member->SetCompleter(completer);
    // Complete the original: local future signal or remote SendOut.
    member->ExecContainer() = container;  // DynamicContainer copy (handle)
    // A member forwarded from another node completes by SendOut, which EndTask
    // performs ASYNCHRONOUSLY: it copies the member's RunFuture onto the net
    // queue and relies on that copy being OWNING to keep the task alive until
    // the net worker actually transmits. RouteManyToOne deliberately left the
    // RunFuture's task pointer NON-owning (to break the task->RunContext->
    // future->task cycle), and the last owning reference is the `members`
    // element being iterated here, which drops as soon as this loop finishes.
    // Restore ownership for the duration of the handoff; EndTask re-breaks the
    // cycle itself right after EnqueueNetTask has taken its copy.
    if (member->IsRemote()) {
      member->RunFuture().GetTaskPtr() = member;
    }
    worker->EndTask(member, false);
  }

  if (have_timing) {
    const u64 bcast_done_ns = NowNs();
    collprof::skew_ns += timing.last_add_ns - timing.first_add_ns;
    const u64 notice = timing.ready_ns - timing.last_add_ns;
    collprof::notice_ns += notice;
    collprof::Bump(collprof::notice_max_ns, notice);
    collprof::build_ns += timing.submitted_ns - timing.ready_ns;
    collprof::exec_ns += agg_done_ns - timing.submitted_ns;
    collprof::bcast_ns += bcast_done_ns - agg_done_ns;
    ++collprof::n;
    collprof::Dump();
  }
}

}  // namespace clio::run
