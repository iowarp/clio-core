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

#include <cstring>

#include <clio_runtime/ipc/ipc_run2run.h>
#include <clio_runtime/cycle_counter.h>
#include <clio_runtime/ipc_manager.h>

/** Latency-report channel hook (defined in ipc_gpu2cpu.cc). */
extern "C" void clio_evlat_add(int which, unsigned long long cycles);
#include "clio_runtime/evlat.h"
#include <clio_runtime/pool_manager.h>
#include <clio_runtime/config_manager.h>
#include <clio_runtime/worker.h>
#include <clio_runtime/singletons.h>
#include <clio_runtime/admin/autogen/admin_methods.h>
#include <clio_ctp/lightbeam/transport_factory_impl.h>
#include <clio_runtime/ipc/ipc_cpu2cpu_zmq.h>
#include <clio_runtime/ipc/ipc_cpu2cpu.h>
#include <clio_ctp/introspect/system_info.h>
#include <clio_ctp/thread/thread_model_manager.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <unordered_set>
#include <mutex>
#include <random>
#include <cstdlib>
#include <fstream>
#include <cerrno>
#include <chrono>
#include <thread>
#include <unordered_map>

namespace clio::run {

/** CLIO_TRACE_PROBES=1: log every liveness-probe hop at warning (send,
 *  receive, answer, answer received) to follow one probe across nodes. */
static bool TraceProbes() {
  static const bool on = [] {
    const char *e = std::getenv("CLIO_TRACE_PROBES");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

static bool IsProbeTask(const clio::run::Task &t) {
  return t.pool_id_ == clio::run::kAdminPoolId &&
         t.method_ == clio::run::admin::Method::kQueryTaskProgress;
}

bool Run2RunTestPartitioned(u32 node_id, bool incoming) {
  static const char *path = std::getenv("CLIO_TEST_PARTITION_FILE");
  if (path == nullptr || *path == '\0') return false;
  // Never destroyed: workers use them until the runtime stops, at exit.
  static auto &mu = *new std::mutex;
  static auto &blocked = *new std::unordered_set<u32>;
  static auto &blocked_out = *new std::unordered_set<u32>;
  static std::chrono::steady_clock::time_point read_at{};
  std::lock_guard<std::mutex> g(mu);
  const auto now = std::chrono::steady_clock::now();
  if (now - read_at > std::chrono::milliseconds(500)) {
    read_at = now;
    blocked.clear();
    blocked_out.clear();
    std::ifstream in(path);
    std::string word;
    while (in >> word) {
      const bool out_only = word[0] == 'o';
      const u32 id = static_cast<u32>(
          std::strtoul(word.c_str() + (out_only ? 1 : 0), nullptr, 10));
      (out_only ? blocked_out : blocked).insert(id);
    }
  }
  return blocked.count(node_id) != 0 ||
         (!incoming && blocked_out.count(node_id) != 0);
}


// TEMP NET TRACE (issue #892 diagnosis): per-stage nanosecond totals for the
// cross-node task path, dumped every 32 ops when CLIO_NET_TRACE=1.
namespace nettrace {
static std::atomic<uint64_t> sendin_ser_ns{0}, sendin_tx_ns{0},
    sendin_bytes{0}, sendin_n{0};
static std::atomic<uint64_t> sendout_ser_ns{0}, sendout_tx_ns{0},
    sendout_n{0};
static std::atomic<uint64_t> recv_ns{0}, recvin_ns{0}, recvout_ns{0},
    recv_n{0};
inline bool On() {
  // Non-EMPTY, not merely non-null: a harness that forwards the knob as
  // "${CLIO_NET_TRACE:-}" (docker-compose environment:, and any `VAR=${VAR:-}`
  // prefix) sets it to the empty string when unset, and a null check then
  // leaves tracing permanently on -- silently adding clock reads and log
  // volume to every measurement that was supposed to be clean.
  static bool on = [] {
    const char *e = std::getenv("CLIO_NET_TRACE");
    return e != nullptr && *e != '\0' && *e != '0';
  }();
  return on;
}
inline uint64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
inline void Dump(const char *tag, uint64_t n) {
  if (n % 32 != 0) return;
  HLOG(kInfo,
       "[NETTRACE {}] n={} sendin(ser={}us tx={}us bytes={}MB) "
       "sendout(ser={}us tx={}us n={}) recv(recv={}us in={}us out={}us n={})",
       tag, n, sendin_ser_ns.load() / 1000, sendin_tx_ns.load() / 1000,
       sendin_bytes.load() >> 20, sendout_ser_ns.load() / 1000,
       sendout_tx_ns.load() / 1000, sendout_n.load(), recv_ns.load() / 1000,
       recvin_ns.load() / 1000, recvout_ns.load() / 1000, recv_n.load());
}
}  // namespace nettrace

// =============================================================================
// Constructor
// =============================================================================

IpcManagerRun2Run::IpcManagerRun2Run()
    : send_map_(kNumMapBuckets), recv_map_(kNumMapBuckets) {}

// =============================================================================
// SendIn helpers
// =============================================================================

clio::run::u64 IpcManagerRun2Run::SendInResolveTargetNode(
    clio::run::IpcManager *ipc_manager,
    clio::run::PoolManager *pool_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task,
    const clio::run::PoolQuery &query) {
  if (query.IsLocalMode()) {
    return ipc_manager->GetNodeId();
  }
  if (query.IsDynamicMode()) {
    // A Dynamic query that reaches SendIn was never resolved to a concrete
    // remote target (ScheduleTask/ResolvePoolQuery passed it through), so it
    // belongs on the local node.  Under CLIO_FORCE_NET=1 this is the common
    // case: a local Dynamic task is forced through the loopback network path.
    return ipc_manager->GetNodeId();
  }
  if (query.IsPhysicalMode()) {
    return query.GetNodeId();
  }
  if (query.IsDirectIdMode()) {
    clio::run::ContainerId container_id = query.GetContainerId();
    return pool_manager->GetContainerNodeId(origin_task->pool_id_, container_id);
  }
  if (query.IsRangeMode()) {
    clio::run::u32 offset = query.GetRangeOffset();
    clio::run::ContainerId container_id(offset);
    return pool_manager->GetContainerNodeId(origin_task->pool_id_, container_id);
  }
  if (query.IsBroadcastMode()) {
    HLOG(kError,
         "Admin: Broadcast mode should be handled by TaskDispatcher, not SendIn");
    return kInvalidNodeId;
  }
  if (query.IsDirectHashMode()) {
    HLOG(kError,
         "Admin: DirectHash mode should be handled by TaskDispatcher, not SendIn");
    return kInvalidNodeId;
  }
  HLOG(kError, "Admin: Unsupported query type for SendIn");
  return kInvalidNodeId;
}

/**
 * Rate limiter for the per-task "no client for peer yet" warnings.
 * @return The process-wide limiter (one report per peer per 5000 ms).
 */
static ctp::lbm::LogRateLimiter &NoClientLogLimiter() {
  // Never destroyed: made at the first failed dial, so exit would destroy it
  // before the runtime stops its workers, and one may still be dialing.
  static auto *limiter =
      new ctp::lbm::LogRateLimiter(std::chrono::milliseconds(5000));
  return *limiter;
}

void IpcManagerRun2Run::SendInTransmitReplica(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> task_copy,
    clio::run::u64 target_node_id,
    clio::run::shared_ptr<clio::run::Task> origin_task) {
  clio::run::ContainerHold container =
      CLIO_POOL_MANAGER->GetStaticContainer(task_copy->pool_id_).get();
  auto *config_manager = CLIO_CONFIG_MANAGER;
  const clio::run::Host *target_host = ipc_manager->GetHost(target_node_id);

  int port =
      static_cast<int>(target_host->PortOr(config_manager->GetPort()));
  ctp::lbm::Transport *lbm_transport =
      ipc_manager->GetOrCreateClient(target_host->ip_address, port);

  if (!lbm_transport) {
    // A failed DIAL is not a death: at startup a peer's address is not
    // published until its runtime is up, and at 256 nodes runtimes come up
    // seconds apart. Marking it dead rerouted this replica (for a pool-create
    // broadcast: to a node that already had the pool, so the intended node
    // never got it) and left the peer dead for the run. Retry the same node
    // until the task's network timeout; a failed SEND still marks it dead.
    // Rate-limited per peer: during an outage every task to the peer lands
    // here, and the dial table already reports the failures themselves.
    uint64_t suppressed = 0;
    if (NoClientLogLimiter().Allow(
            target_host->ip_address + ":" + std::to_string(port),
            &suppressed)) {
      HLOG(kWarning,
           "[SendIn] Task {}: no client for {}:{} yet; retrying ({} similar "
           "unlogged)",
           origin_task->task_id_, target_host->ip_address, port, suppressed);
    }
    std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
    send_in_retry_.push_back(
        {task_copy, target_node_id, std::chrono::steady_clock::now()});
    return;
  }

  clio::run::SaveTaskArchive archive(clio::run::MsgType::kSerializeIn, lbm_transport);
  StampSender(archive);
  // Advertise this node's server port as the response port. The receiver pairs
  // it with our return-node address to open a dedicated dial-back connection
  // for SendOut (see RecvInHandleOne), keyed in the connection cache by
  // return-host + this port.
  archive.client_port_ = static_cast<int>(config_manager->GetPort());
  const uint64_t nt0 = nettrace::On() ? nettrace::NowNs() : 0;
  container->SaveTask(task_copy->method_, archive, task_copy);
  const uint64_t nt1 = nettrace::On() ? nettrace::NowNs() : 0;
  // Size-tiered peer ports: send on the tier listener for this message's
  // payload size (archive.send is complete once SaveTask returns; ZMQ Expose
  // is a pass-through, so the archive built against the base DEALER is valid
  // on any ZMQ DEALER).
  if (clio::run::IpcManager::NetTierSlots() > 0) {
    size_t bytes = 0;
    for (const auto &b : archive.send) bytes += b.size;
    int tport = port +
                static_cast<int>(clio::run::IpcManager::kNetTierPortOffset) +
                clio::run::IpcManager::NetTierSlot(bytes);
    if (ctp::lbm::Transport *t =
            ipc_manager->GetOrCreateClient(target_host->ip_address, tport)) {
      lbm_transport = t;
    }
  }

  ctp::lbm::LbmContext ctx(ctp::lbm::LBM_SYNC);
  int rc = lbm_transport->Send(archive, ctx);
  if (TraceProbes() && IsProbeTask(*task_copy)) {
    HLOG(kWarning, "[PROBE] send net_key {} -> node {} ({}:{}) alive={} rc={}",
         task_copy->task_id_.net_key_, target_node_id,
         target_host->ip_address, port, ipc_manager->IsAlive(target_node_id),
         rc);
  }
  if (nettrace::On()) {
    const uint64_t nt2 = nettrace::NowNs();
    nettrace::sendin_ser_ns += nt1 - nt0;
    nettrace::sendin_tx_ns += nt2 - nt1;
    for (const auto &b : archive.send) nettrace::sendin_bytes += b.size;
    nettrace::Dump("sendin", ++nettrace::sendin_n);
  }

  if (rc != 0) {
    HLOG(kWarning, "[SendIn] Task {} Lightbeam Send rc={} — re-queueing",
         origin_task->task_id_, rc);
    // Only SWIM decides that a peer is dead. With SWIM off (the default) a
    // failed send is retried against the same node until the task's network
    // timeout; marking the peer dead here rerouted its work for the rest of
    // the run.
    if (rc != EAGAIN && CLIO_CONFIG_MANAGER->GetSwimEnabled()) {
      ipc_manager->SetDead(target_node_id);
    }
    std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
    send_in_retry_.push_back(
        {task_copy, target_node_id, std::chrono::steady_clock::now()});
    return;
  }
}

// =============================================================================
// SendIn
// =============================================================================

size_t IpcManagerRun2Run::NewSendKey() {
  // Below 2^63: the admin module's reserved probe keys are at the very top.
  static std::atomic<size_t> next = [] {
    std::random_device rd;
    const size_t seed = (static_cast<size_t>(rd()) << 32) | rd();
    return seed >> 2;
  }();
  return next.fetch_add(1, std::memory_order_relaxed) + 1;
}

void IpcManagerRun2Run::FailUnsendable(
    const clio::run::shared_ptr<clio::run::Task> &origin_task,
    const char *why) {
  HLOG(kError, "SendIn: failing task {} (pool {}, method {}): {}",
       origin_task->task_id_, origin_task->pool_id_, origin_task->method_,
       why);
  origin_task->SetReturnCode(kUnknownPoolRc);
  const size_t key = NewSendKey();
  {
    // RecvOutCompleteOriginTask completes only a registered origin.
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    send_map_[key] = origin_task;
  }
  RecvOutCompleteOriginTask(key, origin_task);
}

void IpcManagerRun2Run::SendIn(clio::run::shared_ptr<clio::run::Task> origin_task) {
  clio::run::evlat::ScopedSpan ev_span(clio::run::evlat::kOriginSend,
                                       clio::run::evlat::kBusyNetSend);
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;

  if (origin_task.IsNull()) {
    HLOG(kError, "SendIn: origin_task is null");
    return;
  }

  auto container =
      pool_manager->GetStaticContainer(origin_task->pool_id_).get();
  if (container == nullptr) {
    // A pool this node does not have yet is retried by RouteTask when the
    // task runs here; one bound for the network has only this check.
    FailUnsendable(origin_task,
                   pool_manager->WasDestroyed(origin_task->pool_id_)
                       ? "its pool was destroyed on this node"
                       : "its pool is not on this node");
    return;
  }

  // Register the origin in send_map_ so that responses can be matched back
  // to it.
  const size_t send_map_key = NewSendKey();
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    send_map_[send_map_key] = origin_task;
  }

  // Issue #270: a federated task goes to another runtime's name node, which
  // is in no hostfile here; it skips replica planning entirely.
  if (origin_task->pool_query_.IsFederated()) {
    SendInFederated(ipc_manager, origin_task, send_map_key);
    return;
  }

  const std::vector<clio::run::PoolQuery> &pool_queries =
      origin_task->PoolQueries();
  size_t num_replicas = pool_queries.size();
  origin_task->Subtasks().resize(num_replicas);

  HLOG(kDebug, "[SendIn] Task {} to {} replicas", origin_task->task_id_,
       num_replicas);

  // Pass 1 (#1185): decide what to do with every replica WITHOUT sending
  // anything or completing the origin, so progress can be registered first.
  std::vector<SendInPlan> plan(num_replicas);
  std::vector<clio::run::u64> replica_targets(num_replicas, kInvalidNodeId);
  for (size_t i = 0; i < num_replicas; ++i) {
    plan[i] = SendInPlanReplica(ipc_manager, pool_manager, origin_task,
                                pool_queries[i], i, send_map_key);
    if (plan[i].action == SendInAction::kRetry ||
        plan[i].action == SendInAction::kTransmit) {
      replica_targets[i] = plan[i].target_node_id;
    }
  }

  // Register progress BEFORE the first transmit or fail-fast completion
  // (#1185). A reply that lands before registration used to complete the
  // origin and erase its maps, after which the late registration re-created
  // an orphan progress_map_ entry that nothing ever erased, and whose
  // unaccounted replica the progress scan then probed. Fire-and-forget
  // origins complete right after transmit and are never tracked.
  const bool fire_and_forget =
      origin_task->task_flags_.Any(TASK_FIRE_AND_FORGET);
  if (!fire_and_forget) {
    RegisterOriginProgress(send_map_key, replica_targets,
                           /*probe_eligible=*/
                           !(origin_task->pool_id_ == clio::run::kAdminPoolId));
  }

  // Pass 2: act on the plan (skip, fail fast, retry, or transmit).
  SendInExecutePlan(ipc_manager, origin_task, send_map_key, plan);

  if (fire_and_forget) {
    RecvOutCompleteOriginTask(send_map_key, origin_task);
    return;
  }
  // #1197: the origin may now be completed by probes and dead-node sweeps;
  // apply any verdict that was parked while we were transmitting.
  FinishOriginSend(send_map_key);
}

void IpcManagerRun2Run::SendInFederated(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task, size_t send_map_key) {
  const clio::run::FederationId fed_id =
      origin_task->pool_query_.GetFederationId();
  auto fail = [&](const char *why, int rc = kFederationSendFailedRc) {
    HLOG(kError, "[SendIn] Task {} to federation {}: {}",
         origin_task->task_id_, fed_id, why);
    origin_task->SetReturnCode(rc);
    RecvOutCompleteOriginTask(send_map_key, origin_task);
  };

  clio::run::FederationInfo fed;
  if (!ipc_manager->GetFederation(fed_id, &fed)) {
    fail("federation is not registered", kFederationUnknownRc);
    return;
  }
  // A federation held dead fails new work at once; only its liveness probe
  // (admin Heartbeat) still goes out, so it can come back.
  const bool is_probe =
      origin_task->pool_id_ == clio::run::kAdminPoolId &&
      origin_task->method_ == clio::run::admin::Method::kHeartbeat;
  if (!is_probe && IsFederationDead(fed_id)) {
    fail("federation is held dead", kFederationDeadRc);
    return;
  }
  clio::run::ContainerHold container =
      CLIO_POOL_MANAGER->GetStaticContainer(origin_task->pool_id_).get();
  if (!container) {
    // The task's module must be loaded here to serialize the request and
    // load the reply, which means the pool must exist on this runtime too.
    fail("pool does not exist on this runtime (compose it here as well)");
    return;
  }

  // One replica. Its net_key/replica id let RecvOut match the reply to the
  // origin, exactly as for an in-cluster send.
  origin_task->Subtasks().resize(1);
  clio::run::shared_ptr<clio::run::Task> task_copy =
      container->NewCopyTask(origin_task->method_, origin_task, true);
  task_copy->task_id_.net_key_ = send_map_key;
  task_copy->task_id_.replica_id_ = 0;
  task_copy->pool_query_ = origin_task->pool_query_;
  task_copy->pool_query_.SetReturnNode(ipc_manager->GetNodeId());
  origin_task->Subtasks()[0] = task_copy;

  ctp::lbm::Transport *lbm_transport =
      ipc_manager->GetOrCreateClient(fed.addr, static_cast<int>(fed.port),
                                     "fed");
  if (lbm_transport == nullptr) {
    fail("could not connect to the federation's name node");
    return;
  }

  clio::run::SaveTaskArchive archive(clio::run::MsgType::kSerializeIn,
                                     lbm_transport);
  StampSender(archive);
  archive.federated_ = 1;
  archive.fed_ret_addr_ = ipc_manager->GetFederationReturnAddr();
  archive.client_port_ = static_cast<int>(CLIO_CONFIG_MANAGER->GetPort());
  container->SaveTask(task_copy->method_, archive, task_copy);

  const bool fire_and_forget =
      origin_task->task_flags_.Any(TASK_FIRE_AND_FORGET);
  HLOG(kDebug, "[SendIn] Task {} -> federation {} ({}:{}), reply to {}:{}",
       origin_task->task_id_, fed.name, fed.addr, fed.port,
       archive.fed_ret_addr_, archive.client_port_);
  ctp::lbm::LbmContext ctx(ctp::lbm::LBM_SYNC);
  int rc = lbm_transport->Send(archive, ctx);
  if (rc != 0) {
    // The reply cannot arrive for a request that never left, so the origin
    // is still ours to complete.
    fail("send to the federation's name node failed");
    return;
  }
  if (fire_and_forget) {
    RecvOutCompleteOriginTask(send_map_key, origin_task);
  }
  // Otherwise the reply completes the origin through RecvOut. Do not touch
  // origin_task past this point: the reply may already have completed it.
}

bool IpcManagerRun2Run::IsFederationDead(
    clio::run::FederationId fed_id) const {
  std::lock_guard<std::mutex> lk(fed_links_mutex_);
  auto it = fed_links_.find(fed_id);
  return it != fed_links_.end() && it->second.dead;
}

size_t IpcManagerRun2Run::SetFederationDead(clio::run::FederationId fed_id,
                                            bool dead) {
  {
    std::lock_guard<std::mutex> lk(fed_links_mutex_);
    FederationLink &link = fed_links_[fed_id];
    if (link.dead == dead) {
      return 0;
    }
    link.dead = dead;
  }
  if (!dead) {
    HLOG(kWarning, "[Federation] federation {} answered: alive again", fed_id);
    return 0;
  }
  size_t failed = FailFederationInFlight(fed_id, kFederationDeadRc);
  HLOG(kError,
       "[Federation] federation {} is dead; failed {} task(s) in flight to it",
       fed_id, failed);
  return failed;
}

clio::run::u64 IpcManagerRun2Run::NsSinceFederationHeard(
    clio::run::FederationId fed_id) const {
  std::lock_guard<std::mutex> lk(fed_links_mutex_);
  auto it = fed_links_.find(fed_id);
  if (it == fed_links_.end() ||
      it->second.last_heard.time_since_epoch().count() == 0) {
    return ~clio::run::u64(0);
  }
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - it->second.last_heard)
          .count());
}

void IpcManagerRun2Run::ResetFederationLink(clio::run::FederationId fed_id) {
  std::lock_guard<std::mutex> lk(fed_links_mutex_);
  fed_links_.erase(fed_id);
}

size_t IpcManagerRun2Run::FailFederationInFlight(
    clio::run::FederationId fed_id, int rc,
    const std::unordered_set<size_t> &keep) {
  std::vector<std::pair<size_t, clio::run::shared_ptr<clio::run::Task>>> victims;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    send_map_.for_each([&](size_t key,
                           clio::run::shared_ptr<clio::run::Task> &origin) {
      if (!origin.IsNull() && origin->pool_query_.IsFederated() &&
          origin->pool_query_.GetFederationId() == fed_id &&
          keep.count(key) == 0) {
        victims.emplace_back(key, origin);
      }
    }, ctp::priv::ForEachLock::kShared);
  }
  // Completed outside the lock. ClaimOrigin inside settles a race with a
  // reply that lands meanwhile: exactly one of them completes the origin.
  for (auto &v : victims) {
    v.second->SetReturnCode(rc);
    RecvOutCompleteOriginTask(v.first, v.second);
  }
  return victims.size();
}

void IpcManagerRun2Run::NoteFederatedReply(
    const clio::run::LoadTaskArchive &archive) {
  // Which federation sent it: the origin of any task it answers.
  clio::run::FederationId fed_id = clio::run::kNullFederationId;
  std::unordered_set<size_t> answered;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    for (const auto &ti : archive.GetTaskInfos()) {
      const size_t key = ti.task_id_.net_key_;
      answered.insert(key);
      if (fed_id != clio::run::kNullFederationId) continue;
      auto *origin = send_map_.find(key);
      if (origin != nullptr && !origin->IsNull() &&
          (*origin)->pool_query_.IsFederated()) {
        fed_id = (*origin)->pool_query_.GetFederationId();
      }
    }
  }
  if (fed_id == clio::run::kNullFederationId) {
    return;  // a late reply whose origin already completed
  }
  bool restarted = false;
  {
    std::lock_guard<std::mutex> lk(fed_links_mutex_);
    FederationLink &link = fed_links_[fed_id];
    link.last_heard = std::chrono::steady_clock::now();
    if (archive.sender_inc_ != 0) {
      restarted = link.incarnation != 0 &&
                  link.incarnation != archive.sender_inc_;
      link.incarnation = archive.sender_inc_;
    }
  }
  if (restarted) {
    // Everything sent to the old process is lost; this reply's own tasks
    // were answered by the new one and complete normally.
    size_t failed =
        FailFederationInFlight(fed_id, kFederationDeadRc, answered);
    HLOG(kError,
         "[Federation] federation {} restarted; failed {} task(s) sent to "
         "its previous incarnation",
         fed_id, failed);
  }
}

void IpcManagerRun2Run::SendOutFederated(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task) {
  std::pair<std::string, int> ret;
  {
    std::lock_guard<std::mutex> lk(fed_reply_mutex_);
    auto it = fed_reply_map_.find(origin_task.get());
    if (it == fed_reply_map_.end()) {
      HLOG(kError,
           "[SendOut] Task {} came from a federation but has no reply "
           "address; dropping its reply",
           origin_task->task_id_);
      return;
    }
    ret = std::move(it->second);
    fed_reply_map_.erase(it);
  }
  clio::run::ContainerHold container =
      CLIO_POOL_MANAGER->GetStaticContainer(origin_task->pool_id_).get();
  ctp::lbm::Transport *lbm_transport =
      ipc_manager->GetOrCreateClient(ret.first, ret.second, "fedresp");
  if (!container || lbm_transport == nullptr) {
    HLOG(kError,
         "[SendOut] Task {}: cannot reach federated origin {}:{}; dropping "
         "its reply",
         origin_task->task_id_, ret.first, ret.second);
    return;
  }
  clio::run::SaveTaskArchive archive(clio::run::MsgType::kSerializeOut,
                                     lbm_transport);
  StampSender(archive);
  archive.federated_ = 1;
  container->SaveTask(origin_task->method_, archive, origin_task);
  ctp::lbm::LbmContext ctx(ctp::lbm::LBM_SYNC);
  int rc = lbm_transport->Send(archive, ctx);
  if (rc != 0) {
    HLOG(kError,
         "[SendOut] Task {}: reply to federated origin {}:{} failed rc={}",
         origin_task->task_id_, ret.first, ret.second, rc);
  }
}

IpcManagerRun2Run::SendInPlan IpcManagerRun2Run::SendInPlanReplica(
    clio::run::IpcManager *ipc_manager, clio::run::PoolManager *pool_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task,
    const clio::run::PoolQuery &query, size_t replica_idx,
    size_t send_map_key) {
  SendInPlan out;
  out.target_node_id =
      SendInResolveTargetNode(ipc_manager, pool_manager, origin_task, query);
  if (out.target_node_id == kInvalidNodeId) {
    return out;  // kSkip
  }
  const clio::run::Host *target_host = ipc_manager->GetHost(out.target_node_id);
  if (!target_host) {
    HLOG(kError, "[SendIn] Task {} FAILED: Host not found for node_id {}",
         origin_task->task_id_, out.target_node_id);
    out.target_node_id = kInvalidNodeId;
    return out;  // kSkip
  }

  auto container =
      pool_manager->GetStaticContainer(origin_task->pool_id_).get();
  clio::run::shared_ptr<clio::run::Task> task_copy =
      container->NewCopyTask(origin_task->method_, origin_task, true);
  origin_task->Subtasks()[replica_idx] = task_copy;

  clio::run::evlat::RemoteOp(origin_task->pool_id_.major_,
                             origin_task->method_);
  // Stamp the copy so the response can find the origin and its replica slot.
  task_copy->task_id_.net_key_ = send_map_key;
  task_copy->task_id_.replica_id_ = replica_idx;
  if (origin_task->pool_query_.IsCollectiveMode()) {
    task_copy->pool_query_ = origin_task->pool_query_;
  } else {
    task_copy->pool_query_ = query;
  }
  task_copy->pool_query_.SetReturnNode(ipc_manager->GetNodeId());
  out.task_copy = task_copy;

  // A node that serves with another build drops what we send: fail at once.
  if (ipc_manager->ServesForeignProtocol(out.target_node_id)) {
    out.action = SendInAction::kFailFast;
    return out;
  }

  // A dead (or test-partitioned) target either fails fast or waits in the
  // retry queue for the node to come back / the mapping to move (#856/#896).
  const bool partitioned = Run2RunTestPartitioned(out.target_node_id);
  if (!partitioned && !ipc_manager->IsAlive(out.target_node_id) &&
      origin_task->task_flags_.Any(TASK_LIVENESS_PROBE)) {
    // #1222: a SWIM probe must reach a node we hold dead, or a node that
    // only lost connectivity can never answer and REJOIN (the retry queue
    // sends to live nodes only, and the dead node holds us dead too, so it
    // never sends us the proof of life RecvIn would accept). The wire call
    // itself still fails cleanly if the node really is gone.
    out.action = SendInAction::kTransmit;
    return out;
  }
  if (!ipc_manager->IsAlive(out.target_node_id) || partitioned) {
    float net_timeout = origin_task->pool_query_.GetNetTimeout();
    const bool fail_fast = (net_timeout >= 0 && net_timeout < 0.001f) ||
                           Run2RunFailFastDead() || partitioned;
    out.action = fail_fast ? SendInAction::kFailFast : SendInAction::kRetry;
    return out;
  }
  out.action = SendInAction::kTransmit;
  return out;
}

void IpcManagerRun2Run::SendInExecutePlan(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task, size_t send_map_key,
    std::vector<SendInPlan> &plan) {
  for (SendInPlan &rp : plan) {
    switch (rp.action) {
      case SendInAction::kSkip:
        break;
      case SendInAction::kFailFast: {
        // Evidence for the liveness prober (a node we cannot reach may still
        // be heard from: one-way loss).
        ipc_manager->NoteSendFailure(rp.target_node_id);
        static std::atomic<clio::run::u64> skip_logged{0};
        if (skip_logged.fetch_add(1, std::memory_order_relaxed) % 1000 == 0) {
          HLOG(kWarning,
               "[SendIn] Task {} target node {} is dead -> skip (fail fast); "
               "{} such skips so far",
               origin_task->task_id_, rp.target_node_id, skip_logged.load());
        }
        // Broadcast origins keep the RC of the replicas that did run; every
        // other mode reports the shortfall as a network timeout.
        if (!origin_task->pool_query_.IsBroadcastMode()) {
          origin_task->SetReturnCode(kRun2RunNetworkTimeoutRC);
        }
        clio::run::u32 completed =
            origin_task->CompletedReplicas().fetch_add(1) + 1;
        if (completed == origin_task->Subtasks().size()) {
          RecvOutCompleteOriginTask(send_map_key, origin_task);
        }
        break;
      }
      case SendInAction::kRetry: {
        HLOG(kWarning,
             "[SendIn] Task {} target node {} is dead, queuing for retry",
             origin_task->task_id_, rp.target_node_id);
        std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
        send_in_retry_.push_back(
            {rp.task_copy, rp.target_node_id, std::chrono::steady_clock::now()});
        break;
      }
      case SendInAction::kTransmit: {
        if (RunContext *rc = origin_task->RunCtxPtr()) {
          if (rc->notify_ns_ == 0) rc->notify_ns_ = clio::run::CycleNow();
        }
        SendInTransmitReplica(ipc_manager, rp.task_copy, rp.target_node_id,
                              origin_task);
        break;
      }
    }
  }
}

// =============================================================================
// SendOut helpers
// =============================================================================

int IpcManagerRun2Run::SendOutTransmit(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> origin_task,
    clio::run::u64 target_node_id,
    const clio::run::Host *target_host) {
  clio::run::ContainerHold container =
      CLIO_POOL_MANAGER->GetStaticContainer(origin_task->pool_id_).get();
  auto *config_manager = CLIO_CONFIG_MANAGER;
  int port =
      static_cast<int>(target_host->PortOr(config_manager->GetPort()));

  // Prefer the dedicated dial-back connection resolved at RecvIn (stored on the
  // task's FutureShm). Fall back to resolving the peer connection by address if
  // it is absent (e.g. a legacy sender that advertised no client_port_, or a
  // retry whose FutureShm was already freed).
  ctp::lbm::Transport *lbm_transport = nullptr;
  {
    ctp::ipc::FullPtr<clio::run::RunContext> fshm =
        origin_task->RunFuture().GetFutureShm();
    if (!fshm.IsNull() && fshm->response_transport_ != nullptr) {
      lbm_transport = fshm->response_transport_;
    }
  }
  const bool used_fshm_transport = lbm_transport != nullptr;
  if (lbm_transport == nullptr) {
    // Responses ride a DEDICATED connection (lane "resp"), never the bulk
    // SendIn DEALER: a metadata-only ack queuing behind a 1 MiB task frame
    // on the shared socket mutex was measured at ~1.2 ms per response —
    // the dominant term in cross-node round-trip latency (issue #892).
    lbm_transport =
        ipc_manager->GetOrCreateClient(target_host->ip_address, port, "resp");
  }

  if (lbm_transport == nullptr) {
    // Not a death; see SendInTransmitReplica. Retry the same node.
    uint64_t suppressed = 0;
    if (NoClientLogLimiter().Allow(
            target_host->ip_address + ":" + std::to_string(port),
            &suppressed)) {
      HLOG(kWarning,
           "[SendOut] Task {}: no client for {}:{} yet; retrying ({} similar "
           "unlogged)",
           origin_task->task_id_, target_host->ip_address, port, suppressed);
    }
    std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
    send_out_retry_.push_back(
        {origin_task, target_node_id, std::chrono::steady_clock::now()});
    return -1;
  }

  clio::run::SaveTaskArchive archive(clio::run::MsgType::kSerializeOut, lbm_transport);
  StampSender(archive);
  const uint64_t nt0 = nettrace::On() ? nettrace::NowNs() : 0;
  container->SaveTask(origin_task->method_, archive, origin_task);
  const uint64_t nt1 = nettrace::On() ? nettrace::NowNs() : 0;
  if (clio::run::IpcManager::NetTierSlots() > 0 && !used_fshm_transport) {
    size_t bytes = 0;
    for (const auto &b : archive.send) bytes += b.size;
    int tport = port +
                static_cast<int>(clio::run::IpcManager::kNetTierPortOffset) +
                clio::run::IpcManager::NetTierSlot(bytes);
    if (ctp::lbm::Transport *t = ipc_manager->GetOrCreateClient(
            target_host->ip_address, tport, "resp")) {
      lbm_transport = t;
    }
  }

  ctp::lbm::LbmContext ctx(ctp::lbm::LBM_SYNC);
  int rc = lbm_transport->Send(archive, ctx);
  if (nettrace::On()) {
    nettrace::sendout_ser_ns += nt1 - nt0;
    nettrace::sendout_tx_ns += nettrace::NowNs() - nt1;
    ++nettrace::sendout_n;
  }

  if (rc != 0) {
    HLOG(kWarning, "[SendOut] Task {} Lightbeam Send rc={} — re-queueing",
         origin_task->task_id_, rc);
    // Only SWIM decides that a peer is dead. With SWIM off (the default) a
    // failed send is retried against the same node until the task's network
    // timeout; marking the peer dead here rerouted its work for the rest of
    // the run.
    if (rc != EAGAIN && CLIO_CONFIG_MANAGER->GetSwimEnabled()) {
      ipc_manager->SetDead(target_node_id);
    }
    std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
    send_out_retry_.push_back(
        {origin_task, target_node_id, std::chrono::steady_clock::now()});
    return rc;
  }

  return 0;
}

// =============================================================================
// SendOut
// =============================================================================

void IpcManagerRun2Run::SendOut(clio::run::shared_ptr<clio::run::Task> origin_task) {
  clio::run::evlat::ScopedSpan ev_span(clio::run::evlat::kRemoteSend,
                                       clio::run::evlat::kBusyNetSend);
  auto *ipc_manager = CLIO_IPC;

  if (origin_task.IsNull()) {
    HLOG(kError, "SendOut: origin_task is null");
    return;
  }

  // The recv-side FutureShm is owned by the Future's shared_ptr (created in
  // RecvInHandleOne and stored in this task's RunContext). It is freed
  // automatically when the RunContext (and its Future copy) is destroyed by
  // DelTask below — no manual capture/FreeBuffer needed.
  // Issue #270: the origin is another runtime, not a node of our hostfile.
  if (origin_task->task_flags_.Any(TASK_FEDERATED)) {
    SendOutFederated(ipc_manager, origin_task);
    return;
  }

  clio::run::u64 target_node_id = origin_task->pool_query_.GetReturnNode();
  if (ipc_manager->ForeignProtocol(target_node_id)) {
    EraseRecvEntry(origin_task);  // that node would drop the answer
    return;
  }

  // The answer to a liveness probe goes out even to a node we hold dead:
  // the prober marks us alive only when it gets this answer (a round trip,
  // decision dead-node-rejoin), and we in turn rejoin it only when OUR
  // probe is answered. Parking it deadlocked two nodes that each held the
  // other dead -- neither could ever rejoin once a partition healed.
  const bool probe_answer =
      origin_task->pool_id_ == clio::run::kAdminPoolId &&
      origin_task->method_ ==
          clio::run::admin::Method::kQueryTaskProgress;
  if (TraceProbes() && probe_answer) {
    HLOG(kWarning, "[PROBE] answer net_key {} -> node {} alive={}",
         origin_task->task_id_.net_key_, target_node_id,
         ipc_manager->IsAlive(target_node_id));
  }
  // Nor is an answer parked if only this node misses the origin: with a link
  // that broke one way the origin still reaches us, holds us alive, and would
  // wait for the answer for as long as the link is broken.
  if (!ipc_manager->IsAlive(target_node_id) && !probe_answer &&
      ipc_manager->MayStandInFor(target_node_id)) {
    HLOG(kWarning,
         "[SendOut] Task {} return node {} is dead, queuing for retry",
         origin_task->task_id_, target_node_id);
    std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);
    send_out_retry_.push_back(
        {origin_task, target_node_id, std::chrono::steady_clock::now()});
    return;
  }

  const clio::run::Host *target_host = ipc_manager->GetHost(target_node_id);
  if (target_host == nullptr) {
    HLOG(kError, "[SendOut] Task {} FAILED: Host not found for node_id {}",
         origin_task->task_id_, target_node_id);
    return;
  }

  int rc = SendOutTransmit(ipc_manager, origin_task,
                           target_node_id, target_host);
  // The replica stays visible to QueryTaskProgress until its response has
  // actually left. Erasing before the send made a response parked in
  // send_out_retry_ look Gone to the origin, which then failed the task.
  if (rc == 0) {
    // Not per attempt: an unreachable peer's responses are tried every tick.
    NoteResponseAge(origin_task, "send");
    if (clio::run::RunContext *ev_rc = origin_task->RunCtxPtr()) {
      clio::run::evlat::Span(clio::run::evlat::kRemoteResid,
                             ev_rc->remote_arrive_cyc_, clio::run::evlat::Now());
      ev_rc->remote_arrive_cyc_ = 0;
    }
    EraseRecvEntry(origin_task);
  }
  // Task frees via RAII when its shared_ptr owners drop (the by-value
  // origin_task handle here, plus the RunContext/send_map_ entry) — no
  // explicit DelTask.
}

// =============================================================================
// RecvIn helpers
// =============================================================================

bool IpcManagerRun2Run::RecvInHandleOne(
    clio::run::IpcManager *ipc_manager,
    clio::run::PoolManager *pool_manager,
    const clio::run::TaskInfo &task_info,
    clio::run::LoadTaskArchive &archive,
    ctp::lbm::Transport *lbm_transport) {
  const unsigned long long ev_arrive = clio::run::evlat::Now();
  // Receipt is proof of life (issue #774): a task arriving from a node we had
  // SWIM-marked dead proves it is alive NOW. Without this, a one-sided death
  // verdict is TERMINAL: our revival probes to the "dead" node are themselves
  // gated on IsAlive (SendIn queues them for retry, never sends), and nothing
  // else clears the flag — meanwhile every response we owe that node (data,
  // probe ACKs, heartbeat replies) parks in send_out_retry_ until the 30s
  // drop. Observed live: node 2 held node 1 "dead" indefinitely while
  // ingesting node 1's healthy probe traffic the whole time, wedging the
  // entire remote half of the workload.
  //
  // The sender is the RUNTIME that put this message on the wire
  // (archive.sender_node_, #1148), not the task id's node: a client task
  // forwarded by a peer carries the CLIENT's node id there, which is 0 for
  // every FUSE daemon -- so all forwarded client traffic in the cluster
  // counted as node 0 being heard from, and node 0 could never be declared
  // dead while any client was active (#1162). A message without a stamp (a
  // client's own, or an older peer) identifies no runtime: no proof of life.
  // A federated sender's node id names a node of ANOTHER cluster: keep it out
  // of our liveness bookkeeping (issue #270).
  const bool federated = archive.federated_ != 0;
  if (archive.sender_inc_ != 0 && !federated) {
    clio::run::u64 sender = archive.sender_node_;
    auto *im = CLIO_IPC;
    if (im != nullptr) im->NoteHeardFrom(sender);
    // A message from a node held dead is NOT enough to revive it: it proves
    // the node can reach us, not that we can reach it. Under a one-way
    // partition (its peers cannot send to it) reviving on receipt made
    // membership flap on every message, and the cut-off node kept answering
    // as the home of directory blocks a stand-in was changing (split brain,
    // partitioned_cache_not_stale). It rejoins when a liveness probe to it
    // is answered -- a round trip -- through the dead-node re-probe
    // (admin ReapProgressProbes, REJOINED).
    if (im != nullptr && sender != im->GetNodeId() && !im->IsAlive(sender)) {
      HLOG(kDebug,
           "[RecvIn] node {} is held dead but sent us a task; it rejoins "
           "when a probe to it is answered",
           sender);
    }
  }
  auto container =
      pool_manager->GetStaticContainer(task_info.pool_id_).get();
  if (!container) {
    HLOG(kError, "Admin: Container not found for pool_id {}", task_info.pool_id_);
    return false;
  }

  clio::run::shared_ptr<clio::run::Task> task_ptr =
      container->AllocLoadTask(task_info.method_id_, archive);

  if (task_ptr.IsNull()) {
    HLOG(kError, "Admin: Failed to load task");
    return false;
  }
  if (TraceProbes() && IsProbeTask(*task_ptr)) {
    HLOG(kWarning, "[PROBE] recv net_key {} from node {}",
         task_ptr->task_id_.net_key_, task_ptr->pool_query_.GetReturnNode());
  }

  if (federated) {
    // Issue #270: this runtime is the federation's name node. Run the task
    // here, as an ordinary task of this runtime (its federation id meant
    // something only to the sender, so clear it), and remember where the
    // reply goes. Nothing about the sender enters recv_map_ or the liveness
    // tables: it is not one of our nodes.
    task_ptr->pool_query_.SetFederationId(clio::run::kNullFederationId);
    task_ptr->SetFlags(TASK_REMOTE | TASK_FEDERATED);
    if (archive.daemon_allocated_bulk_count_ > 0) {
      task_ptr->SetFlags(TASK_DATA_OWNER);
    }
    task_ptr->ClearFlags(TASK_PERIODIC);
    if (!task_ptr->task_flags_.Any(TASK_FIRE_AND_FORGET)) {
      std::lock_guard<std::mutex> lk(fed_reply_mutex_);
      fed_reply_map_[task_ptr.get()] = {archive.fed_ret_addr_,
                                        archive.client_port_};
    }
    HLOG(kDebug,
         "[RecvIn] federated task {} method={} pool_id={} (reply to {}:{})",
         task_ptr->task_id_, task_ptr->method_, task_ptr->pool_id_,
         archive.fed_ret_addr_, archive.client_port_);
    if (!DispatchReceivedTask(ipc_manager, task_ptr, ev_arrive)) {
      std::lock_guard<std::mutex> lk(fed_reply_mutex_);
      fed_reply_map_.erase(task_ptr.get());
      return false;
    }
    return true;
  }

  clio::run::u64 sender_node = task_ptr->pool_query_.GetReturnNode();
  // Bytes from a peer are proof it is alive (issue #856). SWIM's probes ride
  // ordinary admin tasks, so a merely STARVED node can miss its probe window
  // and get declared dead — destructively, since recovery then redistributes a
  // live node's containers. Record the evidence; the suspicion-timeout check
  // consults it before promoting kSuspected -> kDead.
  if (sender_node != ipc_manager->GetNodeId()) {
    ipc_manager->NoteInbound(sender_node);
  }
  // A task from a node held dead does not revive it either (see the stamp
  // check above): one-way reachability is not membership. The probe-based
  // rejoin flushes its stale state when it marks it alive.

  clio::run::u32 set_flags = TASK_REMOTE;
  if (archive.daemon_allocated_bulk_count_ > 0) {
    set_flags |= TASK_DATA_OWNER;
  }
  task_ptr->SetFlags(set_flags);
  // routed_/started_ are fresh per-RunContext (BeginTask below); only the
  // serialized TASK_PERIODIC flag needs resetting on receive.
  task_ptr->ClearFlags(TASK_PERIODIC);

  // A fire-and-forget task is never answered (EndTask skips SendOut), so it
  // must not be recorded as awaiting a response: the record would never be
  // erased, and the hang watch reported every such task at 60 s (#1149).
  if (!task_ptr->task_flags_.Any(TASK_FIRE_AND_FORGET)) {
    size_t recv_key =
        task_ptr->task_id_.net_key_ ^
        (static_cast<size_t>(task_ptr->task_id_.replica_id_) *
         0x9e3779b97f4a7c15ULL);
    std::lock_guard<std::mutex> lk(recv_map_mutex_);
    recv_map_[recv_key] = task_ptr;
    recv_since_[recv_key] = std::chrono::steady_clock::now();
  }

  return DispatchReceivedTask(ipc_manager, task_ptr, ev_arrive);
}

bool IpcManagerRun2Run::DispatchReceivedTask(
    clio::run::IpcManager *ipc_manager,
    clio::run::shared_ptr<clio::run::Task> task_ptr,
    unsigned long long ev_arrive) {
  HLOG(kDebug, "[RecvIn] Task {} method={} pool_id={} dispatching to workers",
       task_ptr->task_id_, task_ptr->method_, task_ptr->pool_id_);

  clio::run::Future<clio::run::Task> future(task_ptr->pool_id_,
                                            task_ptr->method_, task_ptr);
  if (future.GetFutureShm().IsNull()) {
    HLOG(kError, "[RecvIn] Future construction failed for task {}",
         task_ptr->task_id_);
    return false;
  }

  // NOTE: the response connection is intentionally NOT opened here. A ZMQ socket
  // must be created and used by the same thread; this RecvIn runs on the recv
  // thread, but the response is sent by net_send_worker_ in SendOutTransmit.
  // Opening the dial-back DEALER here and sending on it there is exactly the
  // cross-thread socket sharing that forced sock_mtx_ and wedged force_net.
  // SendOut re-resolves the return node (pool_query_.GetReturnNode()) and
  // GetOrCreateClient's the connection on the send worker — same cache, same
  // endpoint (return-host:cluster-port), but single-threaded socket ownership.

  // Allocate the task's RunContext (and resolve its container) now that it is
  // deserialized, so RouteTask / the worker have an active RunContext.
  future.GetTaskPtr()->BeginRunContext();
  if (ev_arrive != 0) {
    if (clio::run::RunContext *ev_rc = task_ptr->RunCtxPtr()) {
      ev_rc->remote_arrive_cyc_ = ev_arrive;
    }
  }
  ipc_manager->NetProfMarkRecvIn(task_ptr);
  task_ptr->SetRouted();

  if (ipc_manager->GetScheduler() != nullptr) {
    // issue #781: ClientMapTask removed. Deposit on the shared ingress lane (0);
    // the runtime maps to a worker via RuntimeMapTask.
    clio::run::u32 lane_id = 0;
    // CLIO_NET_DIRECT (default on in this branch; =0 restores lane 0): place
    // the task on its worker HERE, on the recv thread, instead of pushing it
    // to the shared ingress lane 0. Lane 0 is drained only by worker 0, which
    // also owns client SHM shard 0 and drains up to 256 client requests
    // inline per pass, so with the hand-off done there (CLIO_NET_SPREAD) a
    // remote task still waited ~2 ms (r_lane) under a 4-node 16x16 4 KB load
    // once the send queues were emptied by dedicated send threads. Same
    // least-loaded choice (RuntimeMapTask with no submitting worker); marked
    // net-placed so the destination's RouteTask runs it without re-placing.
    static const bool kNetDirect = [] {
      const char *e = std::getenv("CLIO_NET_DIRECT");
      return !(e != nullptr && e[0] == '0');
    }();
    if (kNetDirect && task_ptr->IsRemote()) {
      clio::run::ContainerHold exec = task_ptr->ExecContainer().get();
      if (exec) {
        task_ptr->SetNetPlaced();
        lane_id = ipc_manager->GetScheduler()->RuntimeMapTask(nullptr, future,
                                                              exec);
      }
    }
    auto *worker_queues = ipc_manager->GetTaskQueue();
    if (worker_queues) {
      auto &dest_lane = worker_queues->GetLane(lane_id, 0);
      dest_lane.Push(future);
      // Always signal — see ipc_cpu2cpu_impl.h for the lost-wakeup race the
      // unconditional AwakenWorker closes (the RING_BUFFER_SIGNAL_ON_0
      // was_empty gate dropped wakes under concurrent FUSE-adapter pushes).
      ipc_manager->AwakenWorker(&dest_lane);
    }
  }

  return true;
}

// =============================================================================
// RecvIn
// =============================================================================

int IpcManagerRun2Run::RecvIn(clio::run::LoadTaskArchive &archive,
                               ctp::lbm::Transport *lbm_transport) {
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;

  const auto &task_infos = archive.GetTaskInfos();
  if (task_infos.empty()) {
    return 0;
  }

  // A task for a pool this node has not composed yet is held, not dropped:
  // the sender is simply ahead of us in startup. Whole-archive, so no task
  // is consumed twice; ReplayDeferredRecv retries it from the net tick.
  if (!AllContainersPresent(pool_manager, archive)) {
    std::lock_guard<std::mutex> lk(deferred_recv_mutex_);
    deferred_recv_.push_back(DeferredRecv{std::move(archive), lbm_transport,
                                          std::chrono::steady_clock::now()});
    return 0;
  }

  for (const auto &task_info : task_infos) {
    RecvInHandleOne(ipc_manager, pool_manager, task_info, archive, lbm_transport);
  }

  return 0;
}

bool IpcManagerRun2Run::AllContainersPresent(
    clio::run::PoolManager *pool_manager,
    const clio::run::LoadTaskArchive &archive) {
  // The REAL local container, not the static one. A task that reaches this
  // node over the network was routed here because the address map says this
  // node hosts its container, so that is what it must run on. The static
  // container exists from the moment the pool's metadata does -- before the
  // real one is registered and long before its Create runs -- and a task
  // admitted on that evidence executed on the static instance: two puts
  // waited 120 s for targets that instance would never register while the
  // real container was ready 180 ms later (late-peer reproducer, trial 3).
  //
  // Registered is not enough either: the real container is registered before
  // its Create body has run, and a peer that finished startup first can send
  // it work in that window. CTE's GetOrCreateTag then ran against a container
  // whose Create had not yet allocated its per-container state and
  // dereferenced null there (SIGSEGV on one rank of a 4-node clio-ml run). Hold
  // the archive until the pool's Create has finished, like IsClientAdmissible
  // does for local clients.
  for (const auto &task_info : archive.GetTaskInfos()) {
    if (!pool_manager->GetContainer(task_info.pool_id_, kInvalidContainerId)
             .get()) {
      return false;
    }
    if (pool_manager->IsPoolCreating(task_info.pool_id_)) {
      return false;
    }
  }
  return true;
}

bool IpcManagerRun2Run::MayStillAppear(
    clio::run::PoolManager *pool_manager,
    const clio::run::LoadTaskArchive &archive) {
  auto *runtime = CLIO_RUNTIME_MANAGER;
  if (!runtime->compose_done_.load(std::memory_order_acquire)) return true;
  for (const auto &info : archive.GetTaskInfos()) {
    if (pool_manager->IsPoolCreating(info.pool_id_)) return true;
  }
  return false;
}

void IpcManagerRun2Run::ReplayDeferredRecv() {
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;
  const std::chrono::milliseconds wait(
      CLIO_CONFIG_MANAGER->GetHeldRequestWaitMs());
  std::list<DeferredRecv> ready;
  std::list<DeferredRecv> expired;
  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lk(deferred_recv_mutex_);
    if (deferred_recv_.empty()) return;
    for (auto it = deferred_recv_.begin(); it != deferred_recv_.end();) {
      if (AllContainersPresent(pool_manager, it->archive)) {
        ready.splice(ready.end(), deferred_recv_, it++);
      } else if (MayStillAppear(pool_manager, it->archive)) {
        (it++)->since = now;
      } else if (now - it->since >= wait) {
        expired.splice(expired.end(), deferred_recv_, it++);
      } else {
        ++it;
      }
    }
  }
  for (auto it = expired.begin(); it != expired.end();) {
    if (!RefuseHeld(*it)) {
      if (now - it->since < wait + kRefusalRetry) {
        ++it;  // tried again in the next tick
        continue;
      }
      const auto &info = it->archive.GetTaskInfos().front();
      HLOG(kError, "[RecvIn] a request from node {} for missing pool {} could "
           "not be answered; dropping it", it->archive.sender_node_,
           info.pool_id_);
    }
    it->transport->ClearRecvHandles(it->archive);
    it = expired.erase(it);
  }
  if (!expired.empty()) {
    std::lock_guard<std::mutex> lk(deferred_recv_mutex_);
    deferred_recv_.splice(deferred_recv_.end(), expired);
  }
  for (auto &d : ready) {
    HLOG(kInfo, "[RecvIn] replaying {} deferred task(s) now that their pool exists",
         d.archive.GetTaskInfos().size());
    for (const auto &task_info : d.archive.GetTaskInfos()) {
      RecvInHandleOne(ipc_manager, pool_manager, task_info, d.archive, d.transport);
    }
    d.transport->ClearRecvHandles(d.archive);
  }
}

bool IpcManagerRun2Run::RefuseHeld(const DeferredRecv &held) {
  auto *ipc_manager = CLIO_IPC;
  const clio::run::LoadTaskArchive &request = held.archive;
  const auto &infos = request.GetTaskInfos();
  std::string addr = request.fed_ret_addr_;
  int port = request.client_port_;
  const bool federated = request.federated_ != 0;
  if (!federated) {
    const clio::run::Host *host = ipc_manager->GetHost(request.sender_node_);
    if (host == nullptr) {
      HLOG(kError, "[RecvIn] can't answer a request for pool {}: its sender, "
           "node {}, is not in the host table", infos.front().pool_id_,
           request.sender_node_);
      return true;  // trying again would not help
    }
    addr = host->ip_address;
    port = static_cast<int>(host->PortOr(CLIO_CONFIG_MANAGER->GetPort()));
  }
  ctp::lbm::Transport *conn = ipc_manager->GetOrCreateClient(
      addr, port, federated ? "fedresp" : "resp");
  if (conn == nullptr) return false;
  clio::run::SaveTaskArchive answer(clio::run::MsgType::kSerializeOut, conn);
  StampSender(answer);
  answer.federated_ = request.federated_;
  answer.refused_rc_ = static_cast<clio::run::u32>(kPeerLacksPoolRc);
  answer.task_infos_ = infos;
  ctp::lbm::LbmContext ctx(ctp::lbm::LBM_SYNC);
  if (conn->Send(answer, ctx) != 0) return false;
  HLOG(kError,
       "[RecvIn] refused {} request(s) from {}:{} (first: pool {} method {}): "
       "the pool did not appear here within {} ms "
       "(runtime.held_request_wait_ms)",
       infos.size(), addr, port, infos.front().pool_id_,
       infos.front().method_id_, CLIO_CONFIG_MANAGER->GetHeldRequestWaitMs());
  return true;
}

void IpcManagerRun2Run::FailRefused(const clio::run::LoadTaskArchive &archive) {
  for (const auto &info : archive.GetTaskInfos()) {
    const size_t net_key = info.task_id_.net_key_;
    const clio::run::u32 replica_id = info.task_id_.replica_id_;
    bool ours = false;
    {
      // The origin may have given up long ago.
      std::lock_guard<std::mutex> lk(send_map_mutex_);
      auto *origin = send_map_.find(net_key);
      if (origin != nullptr && replica_id < (*origin)->Subtasks().size()) {
        const auto &replica = (*origin)->Subtasks()[replica_id];
        ours = !replica.IsNull() &&
               replica->task_id_.unique_ == info.task_id_.unique_;
      }
    }
    HLOG(kError, "[RecvOut] pool {} is not on the node that was asked to run "
         "method {} (rc {}){}", info.pool_id_, info.method_id_,
         static_cast<int>(archive.refused_rc_),
         ours ? "" : "; its task had already ended");
    if (ours) {
      HandleTaskProgressResult(net_key, replica_id, /*gone=*/true, /*gen=*/0,
                               static_cast<int>(archive.refused_rc_));
    }
  }
}

// =============================================================================
// Deferred CLIENT requests (issue #1039)
// =============================================================================

void IpcManagerRun2Run::DeferClientRecv(clio::run::LoadTaskArchive &&archive,
                                        clio::run::IpcMode mode,
                                        const ctp::lbm::ClientInfo &recv_info,
                                        ctp::lbm::Transport *transport) {
  const auto &infos = archive.GetTaskInfos();
  HLOG(kInfo,
       "[ClientRecv] holding a client request for pool {} method {} (client "
       "pid {}): the pool is not (fully) created on this node yet",
       infos.front().pool_id_, infos.front().method_id_,
       infos.front().task_id_.pid_);
  std::lock_guard<std::mutex> lk(deferred_client_mutex_);
  deferred_client_recv_.push_back(
      DeferredClientRecv{std::move(archive), mode, recv_info, transport,
                         std::chrono::steady_clock::now()});
  deferred_client_count_.store(deferred_client_recv_.size(),
                               std::memory_order_release);
}

void IpcManagerRun2Run::ReleaseDeferredClientRecv(DeferredClientRecv &d) {
  // A TCP/IPC archive still holds its transport-owned bulk frames (nothing
  // deserialized it); SHM archives own their bytes outright.
  if (d.transport != nullptr) {
    d.transport->ClearRecvHandles(d.archive);
  }
}

void IpcManagerRun2Run::ReplayDeferredClientRecv() {
  if (deferred_client_count_.load(std::memory_order_acquire) == 0) {
    return;
  }
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;
  std::list<DeferredClientRecv> ready;
  std::list<DeferredClientRecv> expired;
  const clio::run::u32 wait_ms = CLIO_CONFIG_MANAGER->GetHeldRequestWaitMs();
  {
    std::lock_guard<std::mutex> lk(deferred_client_mutex_);
    const auto now = std::chrono::steady_clock::now();
    for (auto it = deferred_client_recv_.begin();
         it != deferred_client_recv_.end();) {
      const auto &info = it->archive.GetTaskInfos().front();
      if (pool_manager->IsClientAdmissible(info.pool_id_)) {
        ready.splice(ready.end(), deferred_client_recv_, it++);
      } else if (MayStillAppear(pool_manager, it->archive)) {
        (it++)->since = now;
      } else if (now - it->since >= std::chrono::milliseconds(wait_ms)) {
        expired.splice(expired.end(), deferred_client_recv_, it++);
      } else {
        ++it;
      }
    }
    deferred_client_count_.store(deferred_client_recv_.size(),
                                 std::memory_order_release);
  }
  for (auto &d : expired) {
    const auto &info = d.archive.GetTaskInfos().front();
    HLOG(kError,
         "[ClientRecv] refusing a client request for pool {} method {} "
         "(client pid {}): the pool did not appear here within {} ms "
         "(runtime.held_request_wait_ms)",
         info.pool_id_, info.method_id_, info.task_id_.pid_, wait_ms);
    if (d.mode == clio::run::IpcMode::kShm) {
      clio::run::IpcCpu2Cpu::Refuse(ipc_manager, d.archive, kUnknownPoolRc);
    } else {
      clio::run::IpcCpu2CpuZmq::Refuse(ipc_manager, d.mode, d.transport,
                                       d.archive, d.recv_info, kUnknownPoolRc);
    }
    ReleaseDeferredClientRecv(d);
  }
  for (auto &d : ready) {
    const auto &info = d.archive.GetTaskInfos().front();
    HLOG(kInfo,
         "[ClientRecv] admitting a held client request for pool {} method {} "
         "now that the pool exists",
         info.pool_id_, info.method_id_);
    if (d.mode != clio::run::IpcMode::kShm) {
      clio::run::IpcCpu2CpuZmq::AdmitZmq(ipc_manager, d.mode, d.transport,
                                         d.archive, d.recv_info);
      continue;
    }
    // SHM requests normally execute inline on the worker that drains their
    // shard; a held one goes through the shared ingress lane instead, like a
    // TCP/IPC request, since no worker is draining on its behalf now.
    clio::run::Future<clio::run::Task> f =
        clio::run::IpcCpu2Cpu::AdmitShm(d.archive);
    auto *worker_queues = ipc_manager->GetTaskQueue();
    if (f.get() == nullptr || worker_queues == nullptr) {
      continue;
    }
    auto &lane = worker_queues->GetLane(0, 0);
    lane.Push(f);
    ipc_manager->AwakenWorker(&lane);
  }
}

// =============================================================================
// RecvOut helpers
// =============================================================================

int IpcManagerRun2Run::RecvOutDeserialize(
    clio::run::PoolManager *pool_manager,
    const std::vector<clio::run::TaskInfo> &task_infos,
    clio::run::LoadTaskArchive &archive) {
  for (const auto &task_info : task_infos) {
    size_t net_key = task_info.task_id_.net_key_;
    clio::run::shared_ptr<clio::run::Task> origin_task;
    clio::run::shared_ptr<clio::run::Task> replica;
    const clio::run::u32 replica_id = task_info.task_id_.replica_id_;
    {
      // Take the replica while send_map_mutex_ is held. A concurrent
      // completer (dead-node scan, probe verdict, FailInFlightToNode on a
      // restart) claims the origin under this lock and then clears its
      // subtasks; reading Subtasks() after unlocking raced that clear and
      // wrote the response into a freed/null replica (SIGSEGV at 0x80 in
      // LoadTask, baseline2 safe_rebuild_interrupted_then_crash).
      std::lock_guard<std::mutex> lk(send_map_mutex_);
      auto send_it = send_map_.find(net_key);
      if (send_it == nullptr) {
        if (archive.federated_ != 0) {
          // Expected: a federation held dead had its tasks (and liveness
          // probes) failed, and the ones queued to it are answered late
          // once it is back.
          HLOG(kDebug,
               "[RecvOut] late federated reply for task {} (already "
               "completed)",
               task_info.task_id_);
          return 5;
        }
        HLOG(kError,
             "[RecvOut] Task {} FAILED: Origin task not found in send_map "
             "(size: {}) with net_key {}",
             task_info.task_id_, send_map_.size(), net_key);
        return 5;
      }
      origin_task = *send_it;
      if (replica_id >= origin_task->Subtasks().size()) {
        HLOG(kError, "Admin: Invalid replica_id {} (subtasks size: {})",
             replica_id, origin_task->Subtasks().size());
        return 7;
      }
      replica = origin_task->Subtasks()[replica_id];
    }
    if (replica.IsNull()) {
      // A replica that was never dispatched (skipped) has no slot to fill.
      HLOG(kError, "[RecvOut] Task {}: replica {} has no subtask; dropping "
           "the response", task_info.task_id_, replica_id);
      return 7;
    }

    auto container =
        pool_manager->GetStaticContainer(origin_task->pool_id_).get();
    if (!container) {
      HLOG(kError, "Admin: Container not found for pool_id {}",
           origin_task->pool_id_);
      return 8;
    }

    container->LoadTask(origin_task->method_, archive, replica);
    // Proof of life for the node that answered: the one this replica was
    // dispatched to. Not completer_: its "unset" value is 0, which is also
    // node 0's id, so every response that never set it kept node 0 alive
    // (#1162).
    {
      const clio::run::u64 answered_by = ReplicaTargetNode(net_key, replica_id);
      if (answered_by != kInvalidNodeId) {
        if (auto *im = CLIO_IPC) im->NoteHeardFrom(answered_by);
      }
    }
  }

  return 0;
}

namespace {
/**
 * Lock that serializes reply aggregation into one origin task.
 * @param net_key the origin's key in the send map
 * @return one of a fixed set of mutexes, the same for equal keys
 */
std::mutex &AggregateLock(size_t net_key) {
  // Never destroyed: workers use them until the runtime stops, at exit.
  static auto &locks = *new std::array<std::mutex, 256>;
  return locks[(net_key * 0x9E3779B97F4A7C15ull >> 32) % locks.size()];
}
}  // namespace

int IpcManagerRun2Run::RecvOutAggregate(
    const std::vector<clio::run::TaskInfo> &task_infos) {
  auto *ipc_manager = CLIO_IPC;

  for (const auto &task_info : task_infos) {
    size_t net_key = task_info.task_id_.net_key_;
    clio::run::shared_ptr<clio::run::Task> origin_task;
    clio::run::shared_ptr<clio::run::Task> replica;
    const clio::run::u32 replica_id = task_info.task_id_.replica_id_;
    {
      // Under the lock, as in RecvOutDeserialize: a concurrent completer
      // clears the subtasks right after claiming the origin.
      std::lock_guard<std::mutex> lk(send_map_mutex_);
      auto send_it = send_map_.find(net_key);
      if (send_it == nullptr) {
        HLOG(kError, "Admin: Origin task not found in send_map with net_key {}",
             net_key);
        continue;
      }
      origin_task = *send_it;
      if (replica_id >= origin_task->Subtasks().size()) {
        HLOG(kError, "Admin: Invalid replica_id {} (subtasks size: {})",
             replica_id, origin_task->Subtasks().size());
        continue;
      }
      replica = origin_task->Subtasks()[replica_id];
    }
    if (replica.IsNull()) {
      continue;
    }

    // AggregateOut via the Container so the concrete task type's AggregateOut()
    // runs (which merges OUT fields like bdev's blocks_). Task::AggregateOut is
    // intentionally non-virtual to keep Task vtable-free, so calling
    // origin_task->AggregateOut(replica) here would slice to the base and drop
    // every derived OUT field — leaving callers with empty results.
    auto container =
        CLIO_POOL_MANAGER->GetStaticContainer(origin_task->pool_id_).get();
    if (!container) {
      HLOG(kError, "[RecvOut] Container not found for pool_id {}",
           origin_task->pool_id_);
      continue;
    }
    // Contract guard (issue #915). AggregateOut merges a REPLICA's OUT fields
    // into the origin; it must never touch the origin's IDENTITY. Tasks that
    // implement it by delegating to Copy() — a whole-task assignment — run
    // Task::Copy and overwrite task_id_/pool_query_/method_/completer_ with
    // the replica's while send_map_ and the completion path still reference
    // the origin, and re-assign IN shm strings across segments. That corrupted
    // the runtime in production (#856). Every in-tree AggregateOut now merges
    // OUT fields only, and this guard keeps it that way: an out-of-tree chimod
    // (or a new one that copy-pastes the old shape) is caught here, named by
    // method, instead of corrupting memory silently.
    //
    // pool_query_ has no operator== and is deliberately trivially copyable and
    // raw-byte compared elsewhere in the tree, so memcmp is the right test.
    //
    // One reply at a time per origin: with several peer receive threads
    // (CLIO_NET_TIER_LANES) the replies of a broadcast arrive on different
    // threads, and AggregateOut implementations that copy the replica and
    // then restore the origin's identity are not safe to run concurrently on
    // one origin (a second thread saw, and completed on, the half-copied
    // task). A lock striped by net_key serializes them.
    std::unique_lock<std::mutex> agg_lk(AggregateLock(net_key));
    const clio::run::TaskId id_before = origin_task->task_id_;
    const clio::run::PoolQuery query_before = origin_task->pool_query_;
    const clio::run::u32 method_before = origin_task->method_;
    container->AggregateOut(origin_task->method_, origin_task, replica);
    const bool id_changed = !(origin_task->task_id_ == id_before);
    const bool query_changed = memcmp(&origin_task->pool_query_, &query_before,
                                      sizeof(clio::run::PoolQuery)) != 0;
    const bool method_changed = origin_task->method_ != method_before;
    if (id_changed || query_changed || method_changed) {
      HLOG(kError,
           "[AggregateOut CONTRACT VIOLATION] pool={} method={}: the origin's "
           "identity changed during aggregation (task_id {} -> {}; "
           "pool_query changed={}; method changed={}). This task's "
           "AggregateOut is copying the whole replica (almost certainly "
           "`Copy(other_base...)`) instead of merging OUT fields only. See "
           "issue #915. Restoring the origin's identity to avoid corruption.",
           origin_task->pool_id_, method_before, id_before,
           origin_task->task_id_, query_changed, method_changed);
      origin_task->task_id_ = id_before;
      origin_task->pool_query_ = query_before;
      origin_task->method_ = method_before;
    }
    agg_lk.unlock();

    HLOG(kDebug, "[RecvOut] Task {}", origin_task->task_id_);

    // Count toward completion only if this replica was not already accounted
    // for by the #628 progress scan (a Gone verdict that raced this response);
    // untracked (admin) origins always count, preserving prior behaviour.
    if (!MarkReplicaAccounted(net_key, replica_id)) {
      continue;
    }

    clio::run::u32 completed =
        origin_task->CompletedReplicas().fetch_add(1) + 1;
    if (completed == origin_task->Subtasks().size()) {
      RecvOutCompleteOriginTask(net_key, origin_task);
    }
  }

  return 0;
}

bool IpcManagerRun2Run::ClaimOrigin(size_t net_key) {
  std::lock_guard<std::mutex> lk(send_map_mutex_);
  bool present = (send_map_.find(net_key) != nullptr);
  if (present) {
    send_map_.erase(net_key);
  }
  progress_map_.erase(net_key);  // #628: drop task-progress tracking
  return present;
}

void IpcManagerRun2Run::RecvOutCompleteOriginTask(
    size_t net_key,
    clio::run::shared_ptr<clio::run::Task> origin_task) {
  auto *ipc_manager = CLIO_IPC;

  // Exactly-once (issue #856): completion is legal only for the path that
  // erases the origin from send_map_. If the dead-node timeout scan (or any
  // other completer) got here first, this origin is already finalized —
  // touching it again would EndTask a task whose first completion freed its
  // RunContext.
  if (!ClaimOrigin(net_key)) {
    return;
  }
  if (RunContext *rc = origin_task->RunCtxPtr()) {
    if (rc->notify_ns_ != 0) {
      clio_evlat_add(10, clio::run::CycleNow() - rc->notify_ns_);
      rc->notify_ns_ = 0;
    }
  }

  // The origin task is about to be completed through EndTask, which calls the
  // module's UpdateWork on its ExecContainer — so this must resolve to the real
  // local container, not the pool's model-only static container (issue #956).
  clio::run::DynamicContainer container =
      CLIO_POOL_MANAGER->GetRealOrStaticContainer(origin_task->pool_id_);
  if (container) {
    origin_task->ExecContainer() = container;
  }

  for (const auto &subtask_ptr : origin_task->Subtasks()) {
    subtask_ptr->ClearFlags(TASK_DATA_OWNER);
  }
  // Clearing the vector drops the last shared_ptr owner of each replica subtask,
  // freeing them via RAII (replaces the former per-subtask DelTask).
  origin_task->Subtasks().clear();

  auto *worker = CLIO_CUR_WORKER;
  if (worker == nullptr) {
    auto *scheduler = ipc_manager->GetScheduler();
    worker = scheduler ? scheduler->GetNetRecvWorker() : nullptr;
  }
  if (worker && origin_task->ExecContainer().get() == nullptr) {
    // Its pool never appeared here, or was destroyed meanwhile.
    worker->EndTaskWithoutContainer(origin_task);
  } else if (worker) {
    worker->EndTask(origin_task, true);
  } else {
    HLOG(kError,
         "[RecvOut] No worker available to call EndTask for task {}",
         origin_task->task_id_);
  }
}

// =============================================================================
// Cross-node task-progress tracking (issue #628)
// =============================================================================

void IpcManagerRun2Run::RegisterOriginProgress(
    size_t net_key, const std::vector<clio::run::u64> &replica_targets,
    bool probe_eligible) {
  OriginProgress prog;
  prog.enqueue_time = std::chrono::steady_clock::now();
  prog.probe_eligible = probe_eligible;
  prog.replicas.resize(replica_targets.size());
  for (size_t i = 0; i < replica_targets.size(); ++i) {
    prog.replicas[i].target_node_id = replica_targets[i];
    prog.replicas[i].sent_at = prog.enqueue_time;
    // A replica never dispatched to a node has nothing to wait on -> accounted,
    // so the scan skips it and it never blocks completion.
    prog.replicas[i].accounted = (replica_targets[i] == kInvalidNodeId);
  }
  prog.sending = true;  // #1197: cleared by FinishOriginSend
  std::lock_guard<std::mutex> lk(send_map_mutex_);
  if (send_map_.find(net_key) == nullptr) {
    // #1185: the origin already completed (ClaimOrigin erased it). Inserting
    // now would create an entry nothing ever erases.
    return;
  }
  prog.gen = ++progress_gen_;
  progress_map_[net_key] = std::move(prog);
}

void IpcManagerRun2Run::FinishOriginSend(size_t net_key) {
  std::vector<std::pair<clio::run::u32, int>> deferred;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    auto it = progress_map_.find(net_key);
    if (it == progress_map_.end()) {
      return;  // already completed (fail-fast or a reply) and erased
    }
    it->second.sending = false;
    deferred.swap(it->second.deferred_gone);
  }
  for (const auto &[rid, rc] : deferred) {
    HandleTaskProgressResult(static_cast<clio::run::u64>(net_key), rid,
                             /*gone=*/true, /*gen=*/0, rc);
  }
}

clio::run::u64 IpcManagerRun2Run::ReplicaTargetNode(
    size_t net_key, clio::run::u32 replica_id) const {
  std::lock_guard<std::mutex> lk(send_map_mutex_);
  auto it = progress_map_.find(net_key);
  if (it == progress_map_.end() ||
      replica_id >= it->second.replicas.size()) {
    return kInvalidNodeId;
  }
  return it->second.replicas[replica_id].target_node_id;
}

bool IpcManagerRun2Run::MarkReplicaAccounted(size_t net_key,
                                             clio::run::u32 replica_id) {
  std::lock_guard<std::mutex> lk(send_map_mutex_);
  auto it = progress_map_.find(net_key);
  if (it == progress_map_.end()) {
    return true;  // untracked (admin) origin -> caller counts unconditionally
  }
  if (replica_id >= it->second.replicas.size()) {
    return true;  // defensive: out-of-range, don't suppress the count
  }
  if (it->second.replicas[replica_id].accounted) {
    return false;  // already accounted -> caller must not double-count
  }
  it->second.replicas[replica_id].accounted = true;
  return true;
}

std::vector<StuckReplica> IpcManagerRun2Run::CollectStuckReplicas(
    clio::run::u32 interval_ms) {
  std::vector<StuckReplica> stuck;
  if (interval_ms == 0) {
    return stuck;  // periodic validity check disabled
  }
  auto *ipc_manager = CLIO_IPC;
  auto now = std::chrono::steady_clock::now();
  auto interval = std::chrono::milliseconds(interval_ms);

  std::lock_guard<std::mutex> lk(send_map_mutex_);
  // Throttle: run a scan pass at most once per interval.
  if (last_progress_scan_.time_since_epoch().count() != 0 &&
      now - last_progress_scan_ < interval) {
    return stuck;
  }
  last_progress_scan_ = now;

  for (auto &kv : progress_map_) {
    OriginProgress &prog = kv.second;
    {
      // [HANGWATCH-REPLICA] (#1147): an origin outstanding a minute or more
      // is stuck, not slow -- say where each replica stands.
      const double age_s =
          std::chrono::duration<double>(now - prog.enqueue_time).count();
      if (age_s >= 60.0 && age_s < 60.0 + interval_ms / 1000.0) {
        auto sit = send_map_.find(kv.first);
        const bool live = sit != nullptr && !(*sit).IsNull();
        const clio::run::TaskId tid =
            live ? (*sit)->task_id_ : clio::run::TaskId();
        for (clio::run::u32 rid = 0; rid < prog.replicas.size(); ++rid) {
          const ReplicaProgress &rp = prog.replicas[rid];
          HLOG(kError, "[HANGWATCH-REPLICA] task {} (origin live={}) replica "
               "{} -> node {} outstanding {} s: accounted={} alive={} "
               "gone_strikes={} redispatched={} probe_eligible={}", tid, live,
               rid,
               rp.target_node_id, age_s, rp.accounted,
               rp.target_node_id != kInvalidNodeId &&
                   ipc_manager->IsAlive(rp.target_node_id),
               rp.gone_strikes, rp.redispatched, prog.probe_eligible);
        }
      }
    }
    if (!prog.probe_eligible) {
      continue;  // admin origin: probing it would recurse (issue #896)
    }
    if (now - prog.enqueue_time < interval) {
      continue;  // give the task at least one interval before probing
    }
    for (clio::run::u32 rid = 0; rid < prog.replicas.size(); ++rid) {
      ReplicaProgress &rp = prog.replicas[rid];
      if (rp.accounted || rp.target_node_id == kInvalidNodeId) {
        continue;
      }
      // A dead target is handled by the dead-node timeout path; only probe
      // nodes that are (still / again) alive.
      if (!ipc_manager->IsAlive(rp.target_node_id)) {
        continue;
      }
      stuck.push_back({static_cast<clio::run::u64>(kv.first), rid,
                       rp.target_node_id, prog.gen});
    }
  }
  return stuck;
}

void IpcManagerRun2Run::EraseRecvEntry(
    const clio::run::shared_ptr<clio::run::Task> &task) {
  const size_t recv_key =
      task->task_id_.net_key_ ^
      (static_cast<size_t>(task->task_id_.replica_id_) * 0x9e3779b97f4a7c15ULL);
  bool missed = false;
  {
    std::lock_guard<std::mutex> lk(recv_map_mutex_);
    missed = recv_map_.find(recv_key) == nullptr;
    recv_map_.erase(recv_key);
    recv_since_.erase(recv_key);
  }
  if (missed) {
    // A response whose receive record is gone (or was never keyed this way)
    // leaves the record behind: the hang watch then reports a task that
    // was in fact answered (#1149). Say so, once per 64.
    const clio::run::u64 n = recv_erase_misses_.fetch_add(1) + 1;
    if (n % 64 == 1) {
      HLOG(kWarning, "[RecvMap] response for task {} (pool {}, method {}, "
           "flags {}) had no receive record ({} such so far)",
           task->task_id_, task->pool_id_, task->method_,
           static_cast<clio::run::u32>(task->task_flags_.bits_), n);
    }
  }
}

void IpcManagerRun2Run::NoteResponseAge(
    const clio::run::shared_ptr<clio::run::Task> &task, const char *step) {
  if (task.IsNull()) return;
  const size_t recv_key =
      task->task_id_.net_key_ ^
      (static_cast<size_t>(task->task_id_.replica_id_) * 0x9e3779b97f4a7c15ULL);
  double age_ms = 0;
  {
    std::lock_guard<std::mutex> lk(recv_map_mutex_);
    auto it = recv_since_.find(recv_key);
    if (it == recv_since_.end()) return;
    const auto now = std::chrono::steady_clock::now();
    if (it->second > now) return;  // already reported by the hang watch
    age_ms = std::chrono::duration<double, std::milli>(now - it->second).count();
  }
  if (age_ms >= kSlowResponseMs) {
    HLOG(kWarning, "[SLOW-RESPONSE] task {} (pool {}, method {}) at {}: {} ms "
         "since it was received", task->task_id_, task->pool_id_,
         task->method_, step, age_ms);
  }
}

void IpcManagerRun2Run::ReportOldRecvTasks() {
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(recv_map_mutex_);
  for (auto it = recv_since_.begin(); it != recv_since_.end(); ++it) {
    const double age_s =
        std::chrono::duration<double>(now - it->second).count();
    if (age_s < 60.0) continue;
    auto *t = recv_map_.find(it->first);
    if (t != nullptr && !(*t).IsNull()) {
      // Where it is held: never started (queued for a worker), running
      // (suspended in its handler), or finished with its response not yet
      // sent (the send path is the bottleneck) -- #1149.
      const auto &rc = (*t)->run_ctx_;
      const char *where = rc.get() == nullptr   ? "no run context"
                          : !rc->IsStarted()     ? "not started"
                          : (*t)->IsCoroCompleted() ? "finished, response unsent"
                                                    : "running";
      HLOG(kError, "[HANGWATCH-RECV] holding received task {} (pool {}, "
           "method {}, flags {}, return node {}) for {} s without a "
           "response ({})", (*t)->task_id_, (*t)->pool_id_, (*t)->method_,
           static_cast<clio::run::u32>((*t)->task_flags_.bits_),
           (*t)->pool_query_.GetReturnNode(), age_s,
           where);
    }
    // Once per task: push its stamp far into the future.
    it->second = now + std::chrono::hours(24 * 365);
  }
}

void IpcManagerRun2Run::StampSender(clio::run::NetTaskArchive &archive) {
  auto *ipc = CLIO_IPC;
  archive.sender_node_ = ipc->GetNodeId();
  archive.sender_inc_ = ipc->GetServerGeneration();
}

void IpcManagerRun2Run::CheckPeerIncarnation(
    const clio::run::NetTaskArchive &archive) {
  if (archive.sender_inc_ == 0) return;  // a client, or an older peer
  // A federated runtime's node id belongs to another cluster (issue #270).
  if (archive.federated_ != 0) return;
  auto *ipc = CLIO_IPC;
  if (ipc->NotePeerIncarnation(archive.sender_node_, archive.sender_inc_)) {
    FailInFlightToNode(archive.sender_node_);
  }
}

void IpcManagerRun2Run::FailInFlightToNode(clio::run::u64 node_id) {
  // Everything dispatched to node_id before we saw its new incarnation went
  // to the old process (or was lost in transit when it died): no answer will
  // come, and its probes may be lost the same way while the node keeps
  // talking to us -- the waiters hung forever (#1148). Fail them like the
  // dead-node path does; callers retry (puts are idempotent).
  std::vector<std::pair<size_t, clio::run::u32>> to_fail;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    for (auto &kv : progress_map_) {
      OriginProgress &prog = kv.second;
      for (clio::run::u32 rid = 0; rid < prog.replicas.size(); ++rid) {
        const ReplicaProgress &rp = prog.replicas[rid];
        if (!rp.accounted && rp.target_node_id == node_id) {
          to_fail.emplace_back(kv.first, rid);
        }
      }
    }
  }
  HLOG(kWarning, "[RecvIn] node {} restarted (new incarnation); failing {} "
       "task replica(s) sent to its previous process", node_id,
       to_fail.size());
  for (const auto &f : to_fail) {
    HandleTaskProgressResult(static_cast<clio::run::u64>(f.first), f.second,
                             /*gone=*/true, /*gen=*/0);
  }
}

void IpcManagerRun2Run::HandleTaskProgressResult(clio::run::u64 net_key,
                                                 clio::run::u32 replica_id,
                                                 bool gone,
                                                 clio::run::u64 gen, int rc) {
  if (!gone) {
    return;  // still running on its node -> keep waiting
  }
  // A probe's answer applies only to the origin it was fired for. gen == 0
  // is the dead-node and send-failure paths, which act on live state.
  if (gen != 0) {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    auto pit = progress_map_.find(static_cast<size_t>(net_key));
    if (pit == progress_map_.end() || pit->second.gen != gen) {
      HLOG(kDebug,
           "[TaskProgress] stale Gone for net_key {} gen {} ignored: the key "
           "now names a newer origin",
           net_key, gen);
      return;
    }
    if (replica_id < pit->second.replicas.size()) {
      ReplicaProgress &rp = pit->second.replicas[replica_id];
      if (rp.accounted) {
        return;
      }
      if (++rp.gone_strikes < kGoneStrikesToFail) {
        HLOG(kWarning,
             "[TaskProgress] replica {} of net_key {} answered Gone ({}/{}); "
             "re-probing before declaring it lost",
             replica_id, net_key, rp.gone_strikes, kGoneStrikesToFail);
        return;
      }
    }
  }
  // #1197: never complete an origin whose SendIn is still transmitting it --
  // RecvOutCompleteOriginTask would clear its subtasks and EndTask it under
  // the sender's feet. Park the verdict; FinishOriginSend applies it.
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    auto pit = progress_map_.find(static_cast<size_t>(net_key));
    if (pit != progress_map_.end() && pit->second.sending) {
      auto &dg = pit->second.deferred_gone;
      if (std::none_of(dg.begin(), dg.end(), [replica_id](const auto &d) {
            return d.first == replica_id;
          })) {
        dg.emplace_back(replica_id, rc);
      }
      return;
    }
  }
  // Claim the accounting transition; bail if a real response already took it.
  if (!MarkReplicaAccounted(static_cast<size_t>(net_key), replica_id)) {
    return;
  }
  clio::run::shared_ptr<clio::run::Task> origin_task;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    auto sit = send_map_.find(static_cast<size_t>(net_key));
    if (sit == nullptr) {
      return;  // origin already completed/erased
    }
    origin_task = *sit;
  }
  HLOG(kWarning,
       "[TaskProgress] replica {} of task {} will not be answered; completing "
       "origin with rc {} (#628)",
       replica_id, origin_task->task_id_, rc);
  // Preserve partial results already aggregated from replicas that answered;
  // signal the shortfall with the given RC.
  origin_task->SetReturnCode(rc);
  clio::run::u32 completed =
      origin_task->CompletedReplicas().fetch_add(1) + 1;
  if (completed == origin_task->Subtasks().size()) {
    RecvOutCompleteOriginTask(static_cast<size_t>(net_key), origin_task);
  }
}

// =============================================================================
// RecvOut
// =============================================================================

int IpcManagerRun2Run::RecvOut(clio::run::LoadTaskArchive &archive,
                                ctp::lbm::Transport *lbm_transport) {
  auto *pool_manager = CLIO_POOL_MANAGER;

  const auto &task_infos = archive.GetTaskInfos();
  if (task_infos.empty()) {
    return 0;
  }

  archive.SetTransport(lbm_transport);

  if (archive.federated_ != 0) {
    NoteFederatedReply(archive);
  }

  if (archive.refused_rc_ != 0) {
    FailRefused(archive);
    return 0;
  }

  int rc = RecvOutDeserialize(pool_manager, task_infos, archive);
  if (rc != 0) {
    return rc;
  }

  return RecvOutAggregate(task_infos);
}

// =============================================================================
// Retry helpers
// =============================================================================

bool IpcManagerRun2Run::RetrySendToNode(RetryEntry &entry, clio::run::u64 node_id) {
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *config_manager = CLIO_CONFIG_MANAGER;

  const clio::run::Host *target_host = ipc_manager->GetHost(node_id);
  if (!target_host) {
    return false;
  }

  int port =
      static_cast<int>(target_host->PortOr(config_manager->GetPort()));
  ctp::lbm::Transport *lbm_transport =
      ipc_manager->GetOrCreateClient(target_host->ip_address, port);
  if (!lbm_transport) {
    return false;
  }

  auto container =
      pool_manager->GetStaticContainer(entry.task->pool_id_).get();
  if (!container) {
    return false;
  }

  clio::run::SaveTaskArchive archive(clio::run::MsgType::kSerializeIn, lbm_transport);
  StampSender(archive);
  container->SaveTask(entry.task->method_, archive, entry.task);
  ctp::lbm::LbmContext ctx(0);
  int rc = lbm_transport->Send(archive, ctx);
  return rc == 0;
}

clio::run::u64 IpcManagerRun2Run::RerouteRetryEntry(RetryEntry &entry) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  const clio::run::PoolQuery &query = entry.task->pool_query_;

  if (query.IsDirectIdMode()) {
    clio::run::ContainerId container_id = query.GetContainerId();
    clio::run::u32 new_node =
        pool_manager->GetContainerNodeId(entry.task->pool_id_, container_id);
    if (new_node != 0 && new_node != entry.target_node_id) {
      return new_node;
    }
  } else if (query.IsRangeMode()) {
    clio::run::u32 offset = query.GetRangeOffset();
    clio::run::ContainerId container_id(offset);
    clio::run::u32 new_node =
        pool_manager->GetContainerNodeId(entry.task->pool_id_, container_id);
    if (new_node != 0 && new_node != entry.target_node_id) {
      return new_node;
    }
  }
  return 0;
}

// =============================================================================
// ProcessRetryQueues
// =============================================================================

void IpcManagerRun2Run::RetryResponses(
    std::unique_lock<std::mutex> &lock,
    std::chrono::steady_clock::time_point now) {
  auto *ipc_manager = CLIO_IPC;
  // Only what is parked now. A send that fails parks its entry again, and
  // walking the live queue met that entry over and over: with a peer that
  // could not be dialed the walk never ended, and this thread does all of the
  // node's sending.
  std::deque<RetryEntry> parked;
  parked.swap(send_out_retry_);
  for (RetryEntry &entry : parked) {
    const float elapsed =
        std::chrono::duration<float>(now - entry.enqueued_at).count();
    float timeout = Run2RunRetryTimeoutSec();
    const float task_timeout = entry.task->pool_query_.GetNetTimeout();
    if (task_timeout >= 0) timeout = task_timeout;

    if (elapsed >= timeout) {
      HLOG(kError, "[RetryQueue] SendOut task timed out after {}s for node {}",
           elapsed, entry.target_node_id);
      EraseRecvEntry(entry.task);  // the response is dropped; now it is Gone
    } else if (ipc_manager->IsAlive(entry.target_node_id)) {
      lock.unlock();
      SendOut(entry.task);
      lock.lock();
      // Parked again: it keeps its age, or it would never time out.
      for (auto it = send_out_retry_.rbegin(); it != send_out_retry_.rend();
           ++it) {
        if (it->task.get() == entry.task.get()) {
          it->enqueued_at = entry.enqueued_at;
          break;
        }
      }
    } else {
      send_out_retry_.push_back(std::move(entry));
    }
  }
}

void IpcManagerRun2Run::ProcessRetryQueues() {
  ReplayDeferredRecv();
  auto *ipc_manager = CLIO_IPC;
  auto now = std::chrono::steady_clock::now();

  std::unique_lock<std::mutex> _rqlk(retry_queues_mutex_);

  // Replicas whose delivery timed out; their ORIGIN tasks must be failed after
  // the lock is dropped (HandleTaskProgressResult takes send_map_mutex_ and can
  // complete the origin via EndTask — neither belongs under retry_queues_mutex_).
  std::vector<std::pair<clio::run::u64, clio::run::u32>> send_in_failures;

  for (auto it = send_in_retry_.begin(); it != send_in_retry_.end();) {
    float elapsed = std::chrono::duration<float>(now - it->enqueued_at).count();
    float task_timeout = Run2RunRetryTimeoutSec();
    float task_net_timeout = it->task->pool_query_.GetNetTimeout();
    if (task_net_timeout >= 0) {
      task_timeout = task_net_timeout;
    }

    if (elapsed >= task_timeout) {
      HLOG(kError, "[RetryQueue] SendIn task timed out after {}s for node {}",
           elapsed, it->target_node_id);
      ipc_manager->NoteSendFailure(it->target_node_id);
      // Do NOT just drop the entry: the replica copy's return code is invisible
      // to anyone, the origin task stays in send_map_ with this replica
      // unaccounted, and the client's Future::Wait() hangs FOREVER (issue #774
      // — the gray-scott L=512 writers parked at output 1: a receiver that
      // grinds >30s under large-payload load looks exactly like an
      // undeliverable peer). Account the replica as gone via the #628 path so
      // the origin completes with kRun2RunNetworkTimeoutRC — the client gets a
      // retryable ERROR instead of an infinite hang. (The task_id_ of the
      // retry entry's copy carries net_key = send_map key and its replica_id.)
      send_in_failures.emplace_back(
          static_cast<clio::run::u64>(it->task->task_id_.net_key_),
          it->task->task_id_.replica_id_);
      it = send_in_retry_.erase(it);
    } else if (ipc_manager->IsAlive(it->target_node_id)) {
      if (RetrySendToNode(*it, it->target_node_id)) {
        HLOG(kInfo, "[RetryQueue] SendIn retry succeeded for node {}",
             it->target_node_id);
        it = send_in_retry_.erase(it);
      } else {
        ++it;
      }
    } else {
      clio::run::u64 new_node = RerouteRetryEntry(*it);
      if (new_node != 0 && ipc_manager->IsAlive(new_node)) {
        HLOG(kInfo,
             "[RetryQueue] Re-routing task from dead node {} to node {}",
             it->target_node_id, new_node);
        it->target_node_id = new_node;  // re-dispatch: its own timeout
        if (RetrySendToNode(*it, new_node)) {
          HLOG(kInfo,
               "[RetryQueue] SendIn re-routed retry succeeded for node {}",
               new_node);
          it = send_in_retry_.erase(it);
          continue;
        }
      }
      ++it;
    }
  }

  // Fail the origins of timed-out SendIn replicas outside the retry lock
  // (mirrors the unlock dance the SendOut retry below already uses).
  if (!send_in_failures.empty()) {
    _rqlk.unlock();
    for (const auto &f : send_in_failures) {
      HandleTaskProgressResult(f.first, f.second, /*gone=*/true);
    }
    _rqlk.lock();
  }

  RetryResponses(_rqlk, now);
}

// =============================================================================
// ScanSendMapTimeouts
// =============================================================================

void IpcManagerRun2Run::ScanSendMapTimeouts() {
  auto *ipc_manager = CLIO_IPC;
  auto now = std::chrono::steady_clock::now();

  const auto &dead_nodes = ipc_manager->GetDeadNodes();
  if (dead_nodes.empty()) {
    return;
  }

  std::unordered_map<clio::run::u64, std::chrono::steady_clock::time_point> dead_map;
  for (const auto &entry : dead_nodes) {
    dead_map[entry.node_id] = entry.detected_at;
  }

  // Drive off progress_map_, NOT the origin's pool queries (issue #896). The
  // queries record ROUTING INTENT, and only Physical mode names a node — a
  // Dynamic or Broadcast task is resolved to DirectId/Range queries whose
  // node is looked up from the container map at dispatch time. Scanning only
  // Physical queries therefore missed every replica of the common routing
  // modes: CollectStuckReplicas skips dead targets ("handled by the dead-node
  // timeout path") and this scan skipped non-Physical replicas, so NOBODY
  // completed the origin and its client parked forever (the 15-minute
  // leader-election step timeout: a post-failover Dynamic CreatePool whose
  // DirectId replica pointed at the killed leader). progress_map_ holds the
  // node each replica was ACTUALLY dispatched to, for every mode.
  struct DeadReplica {
    size_t net_key;
    clio::run::u32 replica_id;
    clio::run::u64 node_id;
  };
  std::vector<DeadReplica> to_fail;
  {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    for (auto &kv : progress_map_) {
      auto sit = send_map_.find(kv.first);
      if (sit == nullptr || (*sit).IsNull()) {
        continue;  // origin already completed/erased
      }
      clio::run::shared_ptr<clio::run::Task> &origin_task = *sit;

      float task_timeout = Run2RunRetryTimeoutSec();
      float task_net_timeout = origin_task->pool_query_.GetNetTimeout();
      if (task_net_timeout >= 0) {
        task_timeout = task_net_timeout;
      }
      // Fail-fast: a task sent to a peer that is now declared dead went to
      // a process that is gone; no answer will come. Waiting the retry
      // window on top of the detection doubled a dead owner's stall (#1467:
      // ~22 s, then EIO, for a read the stand-in could have served). The
      // caller resends to the stand-in, as for a send that fails fast.
      if (Run2RunFailFastDead()) task_timeout = 0.0f;

      OriginProgress &prog = kv.second;
      for (clio::run::u32 rid = 0; rid < prog.replicas.size(); ++rid) {
        ReplicaProgress &rp = prog.replicas[rid];
        if (rp.accounted || rp.target_node_id == kInvalidNodeId) {
          continue;
        }
        auto dit = dead_map.find(rp.target_node_id);
        if (dit == dead_map.end()) {
          continue;  // target still alive: the probe path owns it
        }
        const auto since = rp.sent_at > dit->second ? rp.sent_at : dit->second;
        float dead_elapsed =
            std::chrono::duration<float>(now - since).count();
        if (dead_elapsed >= task_timeout) {
          to_fail.push_back({kv.first, rid, rp.target_node_id});
        }
      }
    }
  }

  if (!to_fail.empty()) {
    HLOG(kError,
         "[ScanSendMapTimeouts] {} replicas timed out waiting for dead nodes "
         "(e.g. node {}); completing them with network-timeout RC",
         to_fail.size(), to_fail.front().node_id);
  }
  for (const auto &dr : to_fail) {
    // Exactly-once (issue #856): HandleTaskProgressResult claims the
    // accounting transition (MarkReplicaAccounted) before counting, and the
    // final count funnels through RecvOutCompleteOriginTask, whose
    // ClaimOrigin() erases the send_map_ entry BEFORE completing. A late
    // replica response therefore cannot aggregate into an already-completed
    // task and complete it a second time (the double-EndTask heap corruption
    // behind the earlier leader-election crashes).
    HandleTaskProgressResult(static_cast<clio::run::u64>(dr.net_key),
                             dr.replica_id, /*gone=*/true);
  }
}

// =============================================================================
// FlushStaleStateForNode
// =============================================================================

void IpcManagerRun2Run::FlushStaleStateForNode(clio::run::u64 node_id) {
  // Origins whose flushed retry was the last unaccounted replica; completed
  // OUTSIDE retry_queues_mutex_ (EndTask is heavyweight and must not run
  // under the retry lock).
  std::vector<std::pair<size_t, clio::run::shared_ptr<clio::run::Task>>>
      to_complete;
  {
  std::lock_guard<std::mutex> _rqlk(retry_queues_mutex_);

  for (auto it = send_in_retry_.begin(); it != send_in_retry_.end();) {
    if (it->target_node_id != node_id) {
      ++it;
      continue;
    }
    size_t net_key = it->task->task_id_.net_key_;
    clio::run::shared_ptr<clio::run::Task> origin;
    {
      std::lock_guard<std::mutex> lk(send_map_mutex_);
      auto send_it = send_map_.find(net_key);
      if (send_it != nullptr) {
        origin = *send_it;
      }
    }
    if (!origin.IsNull()) {
      // Issue #856: same last-replica rule as the SendIn dead-skip — if this
      // flush accounts the final replica, the origin must complete here or it
      // never will.
      clio::run::u32 completed = origin->CompletedReplicas().fetch_add(1) + 1;
      if (completed == origin->Subtasks().size()) {
        to_complete.emplace_back(net_key, origin);
      }
    }
    HLOG(kInfo,
         "[FlushStale] Discarding SendIn retry for restarted node {}",
         node_id);
    it = send_in_retry_.erase(it);
  }

  for (auto it = send_out_retry_.begin(); it != send_out_retry_.end();) {
    if (it->target_node_id != node_id) {
      ++it;
      continue;
    }
    HLOG(kInfo,
         "[FlushStale] Discarding SendOut retry for restarted node {}",
         node_id);
    EraseRecvEntry(it->task);
    it = send_out_retry_.erase(it);
  }
  }  // release retry_queues_mutex_ before completing origins

  for (auto &entry : to_complete) {
    RecvOutCompleteOriginTask(entry.first, entry.second);
  }
}

// =============================================================================
// StartRecvThreads / StopRecvThreads
// =============================================================================

// How long a recv thread blocks in EventManager::Wait() before re-checking
// recv_shutdown_ and re-draining. The fd-readability signal (epoll /
// WSAEventSelect) wakes Wait() immediately when data arrives, so this only
// bounds idle re-poll and shutdown-join latency; it is NOT added to
// message-delivery latency. Mirrors the established RecvZmqClientThread wait.
static constexpr int kRecvWaitTimeoutUs = 100;

// Client recv thread's wait once it has been idle for ~100ms. Bounds the
// added first-request latency of a TCP client after an idle period (IPC
// clients wake the EventManager directly) while keeping an idle daemon at
// ~100 wakes/s on this thread instead of ~1000.
static constexpr int kRecvIdleWaitUs = 10000;

// Milliseconds a blocking zmq_poll (Transport::PollRecv) waits before returning
// to re-check recv_shutdown_. zmq_poll wakes immediately on data, so this only
// bounds idle re-poll + shutdown latency. ZMQ transports use this instead of an
// EventManager because ZMQ_FD cannot be watched with WSAEventSelect on Windows.
static constexpr int kZmqPollTimeoutMs = 1;

void IpcManagerRun2Run::StartRecvThreads() {
  // Dedicated single peer recv thread: polls the main p2p transport
  // (port 9413 by default) and dispatches inbound task forwards/responses.
  // The drain/dispatch loop for one peer listener. Runs on the main
  // listener's thread and, with size-tiered ports (CLIO_NET_TIERS), on one
  // thread per tier listener.
  auto peer_loop = [this](ctp::lbm::Transport *lbm_transport) {
    HLOG(kInfo, "[PeerRecvThread] started");
    while (!recv_shutdown_.load(std::memory_order_acquire)) {
      bool drained_any = false;
      while (!recv_shutdown_.load(std::memory_order_acquire)) {
        clio::run::LoadTaskArchive archive;
        const uint64_t nt0 = nettrace::On() ? nettrace::NowNs() : 0;
        const unsigned long long ev_r0 = clio::run::evlat::Now();
        auto info = lbm_transport->Recv(archive);
        int rc = info.rc;
        if (rc == EPROTO) {
          // The transport dropped a malformed message whole (a bulk frame
          // that did not match its declared size). Keep draining the rest.
          HLOG(kError, "[PeerRecvThread] dropped a malformed peer message");
          continue;
        }
        if (rc != 0) {
          // EAGAIN (nothing left) or a peer-closed/transient error ends the
          // drain. rc == -1 is the routine peer-closed case (SocketTransport
          // already cleaned up the fd inside Recv()).
          if (rc != EAGAIN && rc != -1) {
            HLOG(kError, "[PeerRecvThread] Recv failed rc={}", rc);
          }
          break;
        }
        const uint64_t nt1 = nettrace::On() ? nettrace::NowNs() : 0;
        if (nettrace::On()) nettrace::recv_ns += nt1 - nt0;
        drained_any = true;
        const unsigned long long ev_r1 = clio::run::evlat::Now();
        if (archive.ForeignProtocol()) {
          LogForeignMessage(archive, "another node");
          lbm_transport->ClearRecvHandles(archive);
          continue;
        }
        CheckPeerIncarnation(archive);
        clio::run::MsgType msg_type = archive.GetMsgType();
        switch (msg_type) {
          case clio::run::MsgType::kSerializeIn:
            RecvIn(archive, lbm_transport);
            if (nettrace::On()) {
              nettrace::recvin_ns += nettrace::NowNs() - nt1;
              nettrace::Dump("recv", ++nettrace::recv_n);
            }
            break;
          case clio::run::MsgType::kSerializeOut:
            RecvOut(archive, lbm_transport);
            if (nettrace::On()) {
              nettrace::recvout_ns += nettrace::NowNs() - nt1;
              nettrace::Dump("recv", ++nettrace::recv_n);
            }
            break;
          case clio::run::MsgType::kHeartbeat:
            break;
          default:
            HLOG(kError, "[PeerRecvThread] unknown msg_type={}",
                 static_cast<int>(msg_type));
            break;
        }
        if (ev_r0 != 0) {
          namespace ev = clio::run::evlat;
          const unsigned long long ev_r2 = clio::run::CycleNow();
          if (msg_type == clio::run::MsgType::kSerializeIn) {
            ev::Span(ev::kRemoteRead, ev_r0, ev_r1);
            ev::Span(ev::kRemoteRecvIn, ev_r1, ev_r2);
          } else if (msg_type == clio::run::MsgType::kSerializeOut) {
            ev::Span(ev::kOriginRead, ev_r0, ev_r1);
            ev::Span(ev::kOriginRecvOut, ev_r1, ev_r2);
          }
          clio_evlat_busy(ev::kBusyPeerRecv, ev_r0, ev_r2);
        }
        lbm_transport->ClearRecvHandles(archive);
      }
      if (!drained_any && !recv_shutdown_.load(std::memory_order_acquire)) {
        const unsigned long long ev_p0 = clio::run::evlat::Now();
        lbm_transport->PollRecv(kZmqPollTimeoutMs);
        clio::run::evlat::Span(clio::run::evlat::kPeerRecvPoll, ev_p0,
                               clio::run::evlat::Now());
      }
    }
  };
  peer_recv_thread_ = std::thread([this, peer_loop]() {
    ctp::SystemInfo::SetCurrentThreadName("chi-peer-recv");
    auto *ipc_manager = CLIO_IPC;
    ctp::lbm::Transport *lbm_transport = nullptr;
    for (int spin = 0; spin < 1000 && !recv_shutdown_.load(); ++spin) {
      lbm_transport = ipc_manager->GetMainTransport();
      if (lbm_transport) break;
      CTP_THREAD_MODEL->SleepForUs(1000);
    }
    if (!lbm_transport) {
      HLOG(kError, "[PeerRecvThread] main transport never appeared");
      return;
    }
    // Block on transport readability instead of spin-polling. main_transport_
    // is a ZMQ transport, so we use its native zmq_poll (Transport::PollRecv)
    // rather than an EventManager: ZMQ_FD can't be registered with
    // WSAEventSelect on Windows. Each wake drains every pending message before
    // blocking again.
    for (const auto &t : ipc_manager->GetTierTransports()) {
      ctp::lbm::Transport *tt = t.get();
      tier_recv_threads_.emplace_back([peer_loop, tt]() {
        ctp::SystemInfo::SetCurrentThreadName("chi-peer-tier");
        peer_loop(tt);
      });
    }
    peer_loop(lbm_transport);
    HLOG(kInfo, "[PeerRecvThread] shutting down");
  });

  // Dedicated network send threads (CLIO_NET_SEND_THREADS, see
  // IpcManager::NetSendThreads). Replies first: they are small and complete
  // a waiting origin; then requests. Bounded batches per priority so neither
  // starves. Idle: spin ~200 us, then 20 us naps (the admin Send periodic
  // still drains the same queues, so a napping thread delays nothing).
  for (int slot = 0; slot < clio::run::IpcManager::NetSendThreads(); ++slot) {
    send_threads_.emplace_back([this, slot]() {
      ctp::SystemInfo::SetCurrentThreadName("chi-net-send");
      clio::run::IpcManager::SetSendSlot(slot);
      auto *ipc = CLIO_IPC;
      using P = clio::run::NetQueuePriority;
      const P order[] = {P::kSendOutLatency, P::kSendOutIO, P::kSendInLatency,
                         P::kSendInIO};
      auto idle_since = std::chrono::steady_clock::now();
      while (!recv_shutdown_.load(std::memory_order_acquire)) {
        bool did = false;
        for (P p : order) {
          for (int k = 0; k < 32; ++k) {
            clio::run::Future<clio::run::Task> fut;
            if (!ipc->TryPopNetTask(p, fut)) break;
            auto t = fut.GetTaskPtr();
            if (t.IsNull()) continue;
            if (p == P::kSendOutLatency || p == P::kSendOutIO) {
              SendOut(t);
            } else {
              SendIn(t);
            }
            did = true;
          }
        }
        if (did) {
          idle_since = std::chrono::steady_clock::now();
        } else if (std::chrono::steady_clock::now() - idle_since <
                   std::chrono::microseconds(200)) {
          std::this_thread::yield();
        } else {
          CTP_THREAD_MODEL->SleepForUs(20);
        }
      }
    });
  }

  // Dedicated single client recv thread: drains TCP (port 9416) and IPC
  // (unix socket) client transports via IpcCpu2CpuZmq::RecvIn.
  client_recv_thread_ = std::thread([this]() {
    ctp::SystemInfo::SetCurrentThreadName("chi-client-recv");
    auto *ipc_manager = CLIO_IPC;
    // Block instead of spin-polling. The two client transports use different
    // readiness primitives: the IPC (unix-socket) transport registers with our
    // EventManager (epoll / WSAEventSelect both work); the TCP transport is ZMQ,
    // whose ZMQ_FD can't be watched with WSAEventSelect on Windows, so it blocks
    // via its native zmq_poll (Transport::PollRecv). The transports are created
    // during IpcManager init, which may race this thread's start.
    ctp::lbm::Transport *tcp_transport = nullptr;
    ctp::lbm::Transport *ipc_transport = nullptr;
    for (int spin = 0; spin < 1000 && !recv_shutdown_.load(); ++spin) {
      tcp_transport = ipc_manager->GetClientTransport(clio::run::IpcMode::kTcp);
      ipc_transport = ipc_manager->GetClientTransport(clio::run::IpcMode::kIpc);
      if (tcp_transport || ipc_transport) break;
      CTP_THREAD_MODEL->SleepForUs(1000);
    }
    if (ipc_transport) ipc_transport->RegisterEventManager(client_recv_em_);
    HLOG(kInfo, "[ClientRecvThread] started");
    int idle_waits = 0;
    while (!recv_shutdown_.load(std::memory_order_acquire)) {
      // issue #1039: admit client requests that arrived before their pool.
      ReplayDeferredClientRecv();
      clio::run::u32 tasks_received = 0;
      bool did_work = clio::run::IpcCpu2CpuZmq::RecvIn(ipc_manager,
                                                       tasks_received);
      if (did_work) idle_waits = 0;
      if (!did_work && !recv_shutdown_.load(std::memory_order_acquire)) {
        // Nothing drained: block on the IPC socket via the EventManager (its
        // bounded timeout also re-polls the TCP transport). If only TCP exists,
        // block on its native zmq_poll instead so we don't hit the EventManager's
        // tick-floored empty-handle Sleep fallback on Windows.
        if (ipc_transport) {
          // issue #1339: back off to 1ms after ~100 empty waits (~10ms idle);
          // reset on work. Bounds idle CPU while keeping the TCP re-poll fast
          // under load. After ~100 more (~100ms idle) settle at
          // kRecvIdleWaitUs: IPC traffic still wakes the EventManager at once,
          // and only the TCP re-poll (remote / CLIO_IPC_MODE=tcp clients) waits
          // for the timeout, so a fixed 1ms here cost ~1000 wakes/s, each with a
          // zmq recv + poll syscall, on every idle daemon.
          int wait_us = (idle_waits < 100)   ? kRecvWaitTimeoutUs
                        : (idle_waits < 200) ? 1000
                                             : kRecvIdleWaitUs;
          if (idle_waits < 200) ++idle_waits;
          client_recv_em_.Wait(wait_us);
        } else if (tcp_transport) {
          tcp_transport->PollRecv(kZmqPollTimeoutMs);
        }
      }
    }
    if (ipc_transport) ipc_transport->UnregisterEventManager();
    HLOG(kInfo, "[ClientRecvThread] shutting down");
  });
}

void IpcManagerRun2Run::StopRecvThreads() {
  recv_shutdown_.store(true, std::memory_order_release);
  for (auto &t : send_threads_) {
    if (t.joinable()) t.join();
  }
  send_threads_.clear();
  if (peer_recv_thread_.joinable()) peer_recv_thread_.join();
  for (auto &t : tier_recv_threads_) {
    if (t.joinable()) t.join();
  }
  tier_recv_threads_.clear();
  if (client_recv_thread_.joinable()) client_recv_thread_.join();
  // Requests still held for a pool that never appeared: release their
  // transport-owned frames before the transports go away.
  std::lock_guard<std::mutex> lk(deferred_client_mutex_);
  for (auto &d : deferred_client_recv_) {
    ReleaseDeferredClientRecv(d);
  }
  deferred_client_recv_.clear();
  deferred_client_count_.store(0, std::memory_order_release);
}

}  // namespace clio::run
