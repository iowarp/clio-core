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

#ifndef CLIO_RUNTIME_IPC_RUN2RUN_H_
#define CLIO_RUNTIME_IPC_RUN2RUN_H_

#include <cstdlib>
#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <mutex>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clio_runtime/task.h>
#include <clio_runtime/task_archives.h>
#include <clio_ctp/data_structures/priv/unordered_map_ll.h>
#include <clio_ctp/lightbeam/event_manager.h>

namespace ctp::lbm { class Transport; }

namespace clio::run {

/** Return code set on tasks that fail due to network timeout */
static constexpr int kRun2RunNetworkTimeoutRC = -1000;

/** Return code set on a task sent to the null pool, which can never be
 *  routed: it is completed with this instead of being left pending. */
static constexpr int kRouteNullPoolRc = -1001;

/** Return code set on a task whose PoolQuery names a federation id this
 *  runtime has not registered (issue #270). */
static constexpr int kFederationUnknownRc = -1002;

/** Return code set on a federated task that could not be sent to its
 *  federation's name node (no connection, or the send failed). */
static constexpr int kFederationSendFailedRc = -1003;

/** Return code set on a federated task whose federation was declared dead
 *  (its liveness probes went unanswered) or restarted while the task was in
 *  flight, and on new federated tasks while it is held dead. */
static constexpr int kFederationDeadRc = -1004;

/** Return code set on a task bound for another node whose pool is not on the
 *  node that was to send it. */
static constexpr int kUnknownPoolRc = -1005;

/** Return code set on a task that another node refused because the task's pool
 *  did not appear there in time (#1760). The task did not run there. Not
 *  kUnknownPoolRc: for the caller that node is as good as lost, and it may
 *  send the task again. */
static constexpr int kPeerLacksPoolRc = -1006;

/**
 * Whether a task has this return code because a node did not run it: the node
 * is down, or it is up without the task's pool.
 * @param rc a task's return code
 * @return true for those codes
 */
inline constexpr bool IsPeerLostRc(clio::run::u32 rc) {
  return rc == static_cast<clio::run::u32>(kRun2RunNetworkTimeoutRC) ||
         rc == static_cast<clio::run::u32>(kPeerLacksPoolRc);
}

/**
 * Sentinel for "no target node resolved".  Node id 0 is a valid node (the
 * first host in the hostfile is node 0), so 0 cannot double as an error
 * marker — doing so silently drops every task targeting node 0, which under
 * CLIO_FORCE_NET=1 on a single-node deployment is *every* task.
 */
static constexpr clio::run::u64 kInvalidNodeId = ~clio::run::u64(0);

/** How long (seconds) to keep a task in the retry queue before failing it */
static constexpr float kRun2RunRetryTimeoutSec = 30.0f;

/**
 * How long a send to an unreachable node is retried before its task fails
 * with kRun2RunNetworkTimeoutRC. Default kRun2RunRetryTimeoutSec (rides out a
 * peer restart); CLIO_NET_RETRY_TIMEOUT_S overrides it -- a filesystem
 * deployment that prefers a prompt EIO over a 30 s stall per operation while
 * a node is down lowers it.
 * @return the retry window in seconds
 */
/**
 * CLIO_NET_DEAD_FAIL_FAST=1: a task addressed to a peer already DECLARED
 * dead fails at once (network-timeout RC; a broadcast answers from the
 * reachable peers) instead of waiting out the retry window. For clients
 * such as a filesystem, where one user operation is a chain of RPCs (a path
 * lookup is one per component), the retry window otherwise multiplies into
 * minutes per syscall while a node is down. Off by default: the retry
 * window is what lets tasks ride out a peer's restart.
 * @return true when fail-fast is enabled
 */
inline bool Run2RunFailFastDead() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_NET_DEAD_FAIL_FAST");
    return e != nullptr && *e == '1';
  }();
  return v;
}

/**
 * TEST ONLY -- simulate a network partition. When CLIO_TEST_PARTITION_FILE
 * names a file, every node id listed in it (whitespace separated) is
 * unreachable for this node's sends: they fail at once with the network
 * timeout code, while every other view of the peer (liveness probes, what
 * other nodes see) is unchanged -- the "partitioned but not declared dead"
 * case. The file is re-read at most every 500 ms, so a test starts and heals
 * the partition by rewriting it. Without the variable: always false. An id
 * written as "o3" blocks one direction only: this node opens nothing to node
 * 3, but answers its pings.
 * @param node_id the peer a task is about to be sent to
 * @param incoming asked for something node_id sent
 * @return true if this node must behave as if it cannot reach node_id
 */
bool Run2RunTestPartitioned(u32 node_id, bool incoming = false);

inline float Run2RunRetryTimeoutSec() {
  static const float v = [] {
    const char *e = std::getenv("CLIO_NET_RETRY_TIMEOUT_S");
    if (e != nullptr && *e != '\0') {
      const float f = std::strtof(e, nullptr);
      if (f > 0.0f) return f;
    }
    return kRun2RunRetryTimeoutSec;
  }();
  return v;
}

/** Entry in a retry queue for tasks that could not be sent */
struct RetryEntry {
  clio::run::shared_ptr<clio::run::Task> task;
  clio::run::u64 target_node_id;
  std::chrono::steady_clock::time_point enqueued_at;
};

/** Per-replica progress state for an in-flight cross-node origin (issue #628). */
struct ReplicaProgress {
  clio::run::u64 target_node_id = kInvalidNodeId;
  bool accounted = false;  // response received, or the replica was declared lost
  // issue #856/#896: a replica transmitted to a node that was later confirmed
  // dead is re-dispatched ONCE through send_in_retry_ (which re-routes to the
  // post-recovery container mapping, or fails the replica after its bounded
  // timeout). This flag stops the dead-node scan from enqueuing duplicates.
  bool redispatched = false;
  // Consecutive QueryTaskProgress answers of Gone. A single Gone is not
  // proof: a probe queued behind a backlog answers after the replica has
  // finished. The replica is declared lost only after kGoneStrikesToFail
  // answers, an interval apart.
  clio::run::u32 gone_strikes = 0;
  // When this replica was dispatched. The dead-node scan times a replica out
  // from the later of this and its node's death: measured from the death
  // alone, every liveness re-probe sent to a long-dead node was failed on
  // the next scan, before its answer could arrive -- a node held dead could
  // never rejoin once revival needed an answered probe (dead-node-rejoin).
  std::chrono::steady_clock::time_point sent_at{};
};

/** Gone answers, one probe interval apart, before a replica is declared lost. */
constexpr clio::run::u32 kGoneStrikesToFail = 2;

/** Per-origin progress state, keyed by net_key in progress_map_ (issue #628). */
struct OriginProgress {
  std::chrono::steady_clock::time_point enqueue_time;
  std::vector<ReplicaProgress> replicas;  // indexed by replica_id
  // Every registration gets a fresh generation, probes carry it, and an
  // answer whose generation no longer matches is dropped.
  clio::run::u64 gen = 0;
  // Admin-pool origins are tracked for the dead-node scan but must never be
  // PROBED: QueryTaskProgress is itself an admin cross-node task, so probing
  // admin origins would recurse (issue #896).
  bool probe_eligible = true;
  // #1197: true from registration until SendIn has transmitted the last
  // replica. A Gone verdict (dead node, probe) that lands meanwhile must not
  // complete and release the origin under the sender's feet; it is parked in
  // deferred_gone and applied by FinishOriginSend.
  bool sending = false;
  /** Each parked replica with the return code its origin gets. */
  std::vector<std::pair<clio::run::u32, int>> deferred_gone;
};

/** A replica the origin is still waiting on, to be probed via QueryTaskProgress. */
struct StuckReplica {
  clio::run::u64 net_key;
  clio::run::u32 replica_id;
  clio::run::u64 target_node_id;
  clio::run::u64 gen;  // OriginProgress::gen at collection time
};

/**
 * Encapsulates all run-to-run IPC state and logic: the send/recv maps,
 * retry queues, per-peer network statistics, and the SendIn / SendOut /
 * RecvIn / RecvOut path.
 *
 * Admin::Runtime owns one instance of this class and delegates every
 * cross-node task-transfer operation through it.
 */
class IpcManagerRun2Run {
 public:
  IpcManagerRun2Run();

  /**
   * Send task inputs to remote nodes.
   * Looks up the target node(s) from the task's pool queries, creates a copy
   * per replica, serializes, and sends via Lightbeam.  Dead/unreachable nodes
   * are queued in send_in_retry_ for later retry.
   */
  void SendIn(clio::run::shared_ptr<clio::run::Task> origin_task);

  /**
   * Send task outputs back to the originating node.
   * Reads the return-node from pool_query_, serializes via Lightbeam, then
   * drops the task (RAII) on success.  Failures are queued in send_out_retry_.
   */
  void SendOut(clio::run::shared_ptr<clio::run::Task> origin_task);

  /**
   * Receive task inputs from a remote node (inbound kSerializeIn messages).
   * Deserializes the task, registers it in recv_map_, then dispatches it
   * onto a worker lane.
   * @return 0 on success, non-zero on error.
   */
  int RecvIn(clio::run::LoadTaskArchive &archive, ctp::lbm::Transport *lbm_transport);

  /**
   * Receive task outputs from a remote node (inbound kSerializeOut messages).
   * Two-pass: first deserializes outputs into replica tasks (exposes bulk
   * buffers), then aggregates each replica into the origin task and completes
   * the origin when all replicas are done.
   * @return 0 on success, non-zero on error.
   */
  int RecvOut(clio::run::LoadTaskArchive &archive, ctp::lbm::Transport *lbm_transport);

  /**
   * Process the send_in_retry_ and send_out_retry_ queues.
   * Retries sends to nodes that have come back alive, re-routes to recovered
   * nodes via the address map, and times out entries that have exceeded the
   * per-task (or default) timeout.
   */
  void ProcessRetryQueues();

  /**
   * Replay inbound archives that were deferred because a task in them
   * addressed a pool this node had not composed yet (see RecvIn), and answer
   * the ones older than runtime.held_request_wait_ms with kPeerLacksPoolRc
   * (#1760). Called from the same net tick as ProcessRetryQueues.
   */
  void ReplayDeferredRecv();

  /**
   * Hold a CLIENT request whose pool this node has not finished creating (issue
   * #1039). A client may connect while the runtime is still composing its
   * pools; its request used to be consumed off the transport and dropped, so
   * the client waited forever. The archive is kept whole (no task consumed,
   * any transport-owned bulk frames still attached) and admitted by
   * ReplayDeferredClientRecv once PoolManager::IsClientAdmissible holds.
   * @param archive The received request, moved into the deferral list.
   * @param mode Client transport it arrived on (kShm, kTcp or kIpc).
   * @param recv_info The transport's receive info (fd / identity) for TCP/IPC.
   * @param transport The receiving transport (TCP/IPC); nullptr for SHM.
   */
  void DeferClientRecv(clio::run::LoadTaskArchive &&archive,
                       clio::run::IpcMode mode,
                       const ctp::lbm::ClientInfo &recv_info,
                       ctp::lbm::Transport *transport);

  /**
   * Admit every deferred client request whose pool is now admissible (created
   * and its Create finished), and answer the ones older than
   * runtime.held_request_wait_ms with kUnknownPoolRc (#1760). Runs on the
   * client-recv thread, which ticks every few hundred microseconds, so a held
   * request is admitted promptly after its pool is created. SHM requests are
   * pushed onto the ingress lane; TCP/IPC ones go through the same admission
   * as a freshly received request.
   */
  void ReplayDeferredClientRecv();

  /**
   * Scan send_map_ for tasks waiting on nodes that have been marked dead and
   * have exceeded their timeout.  Completes those tasks with a network-timeout
   * return code.
   */
  void ScanSendMapTimeouts();

  /**
   * Discard all retry-queue entries targeting node_id before it is marked
   * alive again (restarted node).  Prevents stale tasks from the previous
   * incarnation being re-sent to a fresh runtime.
   */
  void FlushStaleStateForNode(clio::run::u64 node_id);

  /**
   * Spawn the dedicated peer-recv and client-recv threads.
   * Must be called once the IpcManager main transport is (or will be) available.
   */
  void StartRecvThreads();

  /**
   * Signal recv threads to stop and join them.
   * Must be called before the main transport is freed.  Idempotent.
   */
  void StopRecvThreads();

  /** Number of tasks waiting for remote responses (send_map_ size). */
  size_t GetSendMapSize() const {
    std::lock_guard<std::mutex> lk(send_map_mutex_);
    return send_map_.size();
  }

  /** Number of remotely-received tasks not yet responded to (recv_map_ size). */
  size_t GetRecvMapSize() const {
    std::lock_guard<std::mutex> lk(recv_map_mutex_);
    return recv_map_.size();
  }

  /**
   * Whether this node currently holds the replica task identified by an
   * origin's (net_key, replica_id) -- i.e. it was received in RecvIn and has
   * not yet been responded to in SendOut (issue #628). Backs the
   * QueryTaskProgress admin method's kRunning/kGone answer.
   */
  /**
   * [HANGWATCH-RECV] (#1147): log every received task this node has held
   * for a minute or more without responding -- the target side of a sender's
   * [HANGWATCH-REPLICA]. Each entry is reported once.
   */
  void ReportOldRecvTasks();

  // ---------------------------------------------------------------------
  // Federation liveness (issue #270). A federation is outside this
  // cluster, so SWIM and the task-progress probes never cover it. Its
  // link state is kept here: any reply from it is proof of life, a new
  // incarnation in a reply means it restarted (what the old process held
  // is lost), and the admin container's federation probe declares it dead
  // after a silence. Dead = its in-flight tasks fail with
  // kFederationDeadRc, and new ones fail fast until a probe is answered.
  // ---------------------------------------------------------------------

  /** @return true if the federation is currently held dead */
  bool IsFederationDead(clio::run::FederationId fed_id) const;

  /**
   * Hold a federation dead (failing every task in flight to it) or alive.
   * @param fed_id federation
   * @param dead new state
   * @return number of in-flight tasks failed (0 when marking alive)
   */
  size_t SetFederationDead(clio::run::FederationId fed_id, bool dead);

  /** @return ns since anything was last received from the federation
   *  (~0 if never) */
  clio::run::u64 NsSinceFederationHeard(clio::run::FederationId fed_id) const;

  /**
   * Fail every task in flight to a federation, except the ones in @p keep.
   * @param fed_id federation
   * @param rc return code to complete them with
   * @param keep send_map keys to leave alone
   * @return number failed
   */
  size_t FailFederationInFlight(clio::run::FederationId fed_id, int rc,
                                const std::unordered_set<size_t> &keep = {});

  /** Forget a federation's link state (its address changed). */
  void ResetFederationLink(clio::run::FederationId fed_id);
  /**
   * Log a remote task whose response is late at a given step (#1149): how
   * long since this node received it, when that exceeds kSlowResponseMs.
   * @param task the received task
   * @param step where the caller is ("end-task" or "send")
   */
  void NoteResponseAge(const clio::run::shared_ptr<clio::run::Task> &task,
                       const char *step);
  /** Response age that NoteResponseAge reports (ms). */
  static constexpr double kSlowResponseMs = 10000.0;

  /**
   * Stamp this runtime's node id and incarnation on an outgoing archive.
   * @param archive the message
   */
  void StampSender(clio::run::NetTaskArchive &archive);

  /**
   * Note the incarnation a received message carries; when its sender
   * restarted since we last heard from it, fail what we had sent it.
   * @param archive the received message
   */
  void CheckPeerIncarnation(const clio::run::NetTaskArchive &archive);

  /**
   * A key for one send of a task to other nodes (TaskId::net_key_), by which
   * its answers find it. Never used twice, and a process starts at a random
   * one: an answer that comes after its task gave up, or that was meant for
   * an earlier process of this node, matches nothing. The task's address, the
   * key before, belongs to another task as soon as the memory is reused, and
   * the late answer then completed that one with foreign results.
   * @return the key; never 0, nor one of the admin module's probe keys
   */
  static size_t NewSendKey();

  /**
   * Fail every replica in flight to node_id (#1148: it restarted).
   * @param node_id the restarted node
   */
  void FailInFlightToNode(clio::run::u64 node_id);

  bool HasRecvTask(clio::run::u64 net_key, clio::run::u32 replica_id) const {
    size_t recv_key = static_cast<size_t>(net_key) ^
                      (static_cast<size_t>(replica_id) * 0x9e3779b97f4a7c15ULL);
    {
      std::lock_guard<std::mutex> lk(recv_map_mutex_);
      if (recv_map_.find(recv_key) != nullptr) return true;
    }
    // A task held in deferred_recv_ (its pool is not composed / still in
    // Create here) is alive too: it has not entered recv_map_ yet. Answering
    // Gone for it let the origin fail a healthy put after two probes when
    // pool creation outlasted the probe interval (12-node startup).
    std::lock_guard<std::mutex> lk(deferred_recv_mutex_);
    for (const auto &d : deferred_recv_) {
      for (const auto &ti : d.archive.GetTaskInfos()) {
        if (static_cast<clio::run::u64>(ti.task_id_.net_key_) == net_key &&
            ti.task_id_.replica_id_ == replica_id) {
          return true;
        }
      }
    }
    return false;
  }

  // ---------------------------------------------------------------------------
  // Cross-node task-progress tracking (issue #628). The origin periodically
  // asks each still-outstanding replica's node whether it is still alive; a
  // Gone answer means the response will never come (lost / node restarted),
  // so the origin completes the collective instead of hanging forever.
  // ---------------------------------------------------------------------------

  /**
   * Collect replicas the origin has been waiting on beyond interval_ms, to be
   * probed via QueryTaskProgress. Only replicas whose target node is currently
   * alive are returned (a dead target is handled by the dead-node timeout
   * path). Throttled internally to at most once per interval_ms.
   */
  std::vector<StuckReplica> CollectStuckReplicas(clio::run::u32 interval_ms);

  /**
   * Record the result of a QueryTaskProgress probe. When gone is true and the
   * replica is still outstanding, mark it lost and, once every replica is
   * accounted for, complete the origin with a network-timeout RC (partial
   * results from the replicas that did answer are preserved).
   */
  /**
   * Forget a received replica once its response has left this node (or was
   * dropped), so QueryTaskProgress stops answering Running for it.
   * @param task the replica task as received (its task_id_ carries net_key
   *        and replica_id, which key recv_map_)
   */
  void EraseRecvEntry(const clio::run::shared_ptr<clio::run::Task> &task);

  /**
   * Account for a replica that will never answer, and complete its origin once
   * every replica is accounted for.
   * @param net_key the origin's key in the send map
   * @param replica_id the replica
   * @param gone false: it still runs, nothing happens
   * @param gen the origin a probe was fired for; 0 = not from a probe
   * @param rc the return code the origin gets
   */
  void HandleTaskProgressResult(clio::run::u64 net_key,
                                clio::run::u32 replica_id, bool gone,
                                clio::run::u64 gen = 0,
                                int rc = kRun2RunNetworkTimeoutRC);

 private:
  // ---------------------------------------------------------------------------
  // SendIn sub-functions
  // ---------------------------------------------------------------------------

  /** Resolve the target node_id for one pool query. Returns 0 to skip. */
  clio::run::u64 SendInResolveTargetNode(clio::run::IpcManager *ipc_manager,
                                    clio::run::PoolManager *pool_manager,
                                    clio::run::shared_ptr<clio::run::Task> origin_task,
                                    const clio::run::PoolQuery &query);

  /**
   * Serialize task_copy and transmit it to target_node_id.
   * On failure marks the node dead (if appropriate) and queues in
   * send_in_retry_.
   */
  void SendInTransmitReplica(clio::run::IpcManager *ipc_manager,
                              clio::run::shared_ptr<clio::run::Task> task_copy,
                              clio::run::u64 target_node_id,
                              clio::run::shared_ptr<clio::run::Task> origin_task);

  /**
   * Send a federated origin (issue #270) to its federation's name node.
   *
   * One replica, no hostfile, no liveness checks, no progress probes: the
   * federation is a runtime outside this cluster. The request carries this
   * runtime's return address, so the reply comes back over the ordinary
   * RecvOut path and is matched by net_key like any other. A send that
   * cannot go out completes the origin with kFederationSendFailedRc.
   */
  void SendInFederated(clio::run::IpcManager *ipc_manager,
                       clio::run::shared_ptr<clio::run::Task> origin_task,
                       size_t send_map_key);

  /**
   * Send the reply of a task received from a federation (TASK_FEDERATED) to
   * the address its request carried. Erases the reply address.
   */
  void SendOutFederated(clio::run::IpcManager *ipc_manager,
                        clio::run::shared_ptr<clio::run::Task> origin_task);

  /**
   * Hand a deserialized, registered inbound task to a worker: build its
   * Future, begin its RunContext, mark it routed and push it to a lane.
   * @return false if the Future could not be built
   */
  bool DispatchReceivedTask(clio::run::IpcManager *ipc_manager,
                            clio::run::shared_ptr<clio::run::Task> task_ptr,
                            unsigned long long ev_arrive);

  /** What SendIn decided for one replica once its target was resolved. */
  enum class SendInAction : clio::run::u32 {
    kSkip,      /**< no target (unresolvable query / unknown host) */
    kFailFast,  /**< target dead and the origin wants no retry */
    kRetry,     /**< target dead; wait in send_in_retry_ */
    kTransmit   /**< target alive; serialize and send */
  };

  /** One replica's plan: the copy to send, where, and how (#1185). */
  struct SendInPlan {
    clio::run::shared_ptr<clio::run::Task> task_copy;
    clio::run::u64 target_node_id = kInvalidNodeId;
    SendInAction action = SendInAction::kSkip;
  };

  /**
   * Plan one replica of an origin: resolve its target node, create and stamp
   * the task copy (also stored in origin_task->Subtasks()[replica_idx]) and
   * decide skip / fail-fast / retry / transmit. Sends nothing and never
   * completes the origin, so SendIn can register progress before acting.
   * @param ipc_manager the runtime IPC manager
   * @param pool_manager the pool manager (container + node lookups)
   * @param origin_task the origin task being fanned out
   * @param query the pool query of this replica
   * @param replica_idx the replica's index in the origin's query list
   * @param send_map_key the origin's send_map_ key (its address)
   * @return the plan for this replica
   */
  SendInPlan SendInPlanReplica(clio::run::IpcManager *ipc_manager,
                               clio::run::PoolManager *pool_manager,
                               clio::run::shared_ptr<clio::run::Task> origin_task,
                               const clio::run::PoolQuery &query,
                               size_t replica_idx, size_t send_map_key);

  /**
   * Act on a SendIn plan: count fail-fast replicas (completing the origin
   * when every replica is accounted for), queue retries, transmit the rest.
   * @param ipc_manager the runtime IPC manager
   * @param origin_task the origin task being fanned out
   * @param send_map_key the origin's send_map_ key
   * @param plan per-replica plans from SendInPlanReplica
   */
  void SendInExecutePlan(clio::run::IpcManager *ipc_manager,
                         clio::run::shared_ptr<clio::run::Task> origin_task,
                         size_t send_map_key, std::vector<SendInPlan> &plan);

  // ---------------------------------------------------------------------------
  // SendOut sub-functions
  // ---------------------------------------------------------------------------

  /**
   * Serialize origin_task (out-direction) and send to target_node_id.
   * Queues in send_out_retry_ on failure.  Returns the Lightbeam rc.
   */
  int SendOutTransmit(clio::run::IpcManager *ipc_manager,
                      clio::run::shared_ptr<clio::run::Task> origin_task,
                      clio::run::u64 target_node_id,
                      const clio::run::Host *target_host);

  // ---------------------------------------------------------------------------
  // RecvIn sub-functions
  // ---------------------------------------------------------------------------

  /**
   * Deserialize, register, and dispatch one inbound task.
   * Returns false if the task could not be loaded or dispatched.
   */
  bool RecvInHandleOne(clio::run::IpcManager *ipc_manager,
                       clio::run::PoolManager *pool_manager,
                       const clio::run::TaskInfo &task_info,
                       clio::run::LoadTaskArchive &archive,
                       ctp::lbm::Transport *lbm_transport);

  // ---------------------------------------------------------------------------
  // RecvOut sub-functions
  // ---------------------------------------------------------------------------

  /**
   * First pass: load output data from archive into each replica task.
   * Returns non-zero on hard error.
   */
  int RecvOutDeserialize(clio::run::PoolManager *pool_manager,
                         const std::vector<clio::run::TaskInfo> &task_infos,
                         clio::run::LoadTaskArchive &archive);

  /**
   * Second pass: aggregate each replica into its origin task; complete the
   * origin when all replicas have been received.
   * Returns non-zero on hard error.
   */
  int RecvOutAggregate(const std::vector<clio::run::TaskInfo> &task_infos);

  /**
   * Finalize an origin task once all its replicas have been aggregated:
   * delete replica tasks, remove from send_map_, and call EndTask.
   * Exactly-once: internally claims the origin via ClaimOrigin() and returns
   * without side effects if another completion path already claimed it.
   */
  void RecvOutCompleteOriginTask(size_t net_key,
                                  clio::run::shared_ptr<clio::run::Task> origin_task);

  /**
   * Atomically claim the right to complete an origin (issue #856). Erases the
   * origin from send_map_ (and progress_map_) under send_map_mutex_ and
   * returns true iff this caller performed the erase. Every path that can
   * complete an origin — replica-count completion, the #628 Gone verdict, the
   * dead-node timeout scan — must claim first, so an origin is EndTask'd
   * exactly once. A double EndTask writes completion state into a task whose
   * RunContext the first completion already freed (heap corruption that
   * crashed the leader-election recovery leader).
   */
  bool ClaimOrigin(size_t net_key);

  // ---------------------------------------------------------------------------
  // Retry helpers
  // ---------------------------------------------------------------------------

  /** Attempt to (re-)send a retry entry's task to node_id via Lightbeam. */
  bool RetrySendToNode(RetryEntry &entry, clio::run::u64 node_id);

  /**
   * Re-resolve the target node for a retry entry whose original target is dead.
   * Consults the current address_map_ via pool_manager.
   * @return New node ID, or 0 if resolution fails.
   */
  clio::run::u64 RerouteRetryEntry(RetryEntry &entry);

  // -------------------------------------------------------------------------
  // Dedicated recv threads
  // -------------------------------------------------------------------------
  std::atomic<bool> recv_shutdown_{false};
  std::thread peer_recv_thread_;
  std::vector<std::thread> send_threads_;  // CLIO_NET_SEND_THREADS
  std::vector<std::thread> tier_recv_threads_;  // size-tier listeners
  std::thread client_recv_thread_;

  // EventManager for the client recv thread's IPC (unix-socket) transport,
  // letting it block on socket readability (epoll on Linux, WSAEventSelect on
  // Windows) instead of spin-polling. ZMQ transports (peer + client TCP) can't
  // use this -- ZMQ_FD isn't WSAEventSelect-able on Windows -- so they block via
  // Transport::PollRecv (native zmq_poll) instead. The thread calls
  // UnregisterEventManager() on exit -- before this member destructs and while
  // StopRecvThreads() (run from the transport-shutdown hook) still holds the
  // transport alive -- so the transport never retains a stale EventManager*.
  ctp::lbm::EventManager client_recv_em_;

  // -------------------------------------------------------------------------
  // Maps for in-flight tasks
  //
  // send_map_: origin task -> send_map_key; written by SendIn on
  //            net_send_worker, read/erased by RecvOut on net_recv_worker.
  //            Guard with send_map_mutex_.
  // recv_map_: received task -> recv_key; written by RecvIn on
  //            net_recv_worker, read/erased by SendOut on net_send_worker.
  //            Guard with recv_map_mutex_.
  // -------------------------------------------------------------------------
  static constexpr size_t kNumMapBuckets = 1024;
  mutable std::mutex send_map_mutex_;
  mutable std::mutex recv_map_mutex_;
  /** Where to reply for tasks received from a federation (TASK_FEDERATED),
   *  keyed by the received Task pointer: {address, port}. Written by
   *  RecvInHandleOne, consumed by SendOutFederated. */
  /** Link state of one federation (see IsFederationDead). */
  struct FederationLink {
    clio::run::u64 incarnation = 0;  /**< sender_inc_ of its replies */
    bool dead = false;
    std::chrono::steady_clock::time_point last_heard{};
  };
  mutable std::mutex fed_links_mutex_;
  std::unordered_map<clio::run::FederationId, FederationLink> fed_links_;

  /**
   * A federated reply archive arrived: credit its federation with life and
   * check its incarnation (a change fails what the old process held).
   */
  void NoteFederatedReply(const clio::run::LoadTaskArchive &archive);

  std::mutex fed_reply_mutex_;
  std::unordered_map<const clio::run::Task *, std::pair<std::string, int>>
      fed_reply_map_;
  /** Responses sent whose receive record was already gone (#1149). */
  std::atomic<clio::run::u64> recv_erase_misses_{0};
  ctp::priv::unordered_map_ll<size_t, clio::run::shared_ptr<clio::run::Task>> send_map_;
  ctp::priv::unordered_map_ll<size_t, clio::run::shared_ptr<clio::run::Task>> recv_map_;
  // When each recv_map_ entry arrived (guarded by recv_map_mutex_), for
  // ReportOldRecvTasks (#1147).
  std::unordered_map<size_t, std::chrono::steady_clock::time_point>
      recv_since_;

  // Per-origin cross-node progress state, keyed by net_key (issue #628).
  // Guarded by send_map_mutex_ (updated in lock-step with send_map_).
  std::unordered_map<size_t, OriginProgress> progress_map_;
  clio::run::u64 progress_gen_ = 0;  // last OriginProgress::gen issued; under send_map_mutex_
  // Throttle: last time CollectStuckReplicas actually ran a scan pass.
  std::chrono::steady_clock::time_point last_progress_scan_{};

  /**
   * Register an origin's replicas for progress tracking (called from SendIn
   * BEFORE any replica is transmitted, #1185). A no-op when the origin is no
   * longer in send_map_, so a completed origin can never leave an orphan.
   * probe_eligible=false registers the origin for dead-node completion but
   * excludes it from QueryTaskProgress probing (admin-pool origins: the probe
   * is itself an admin cross-node task and would recurse).
   */
  /**
   * Mark the origin's send as finished (#1197): clears OriginProgress::sending
   * and applies every Gone verdict parked while the replicas were being
   * transmitted. Called by SendIn after its last transmit, on the sending
   * worker. A no-op when the origin already completed.
   * @param net_key the origin's send_map_ key
   */
  void FinishOriginSend(size_t net_key);

  void RegisterOriginProgress(size_t net_key,
                              const std::vector<clio::run::u64> &replica_targets,
                              bool probe_eligible = true);
  /**
   * The node a tracked origin's replica was dispatched to.
   * @param net_key the origin's send-map key
   * @param replica_id the replica index
   * @return its target node, or kInvalidNodeId when untracked
   */
  clio::run::u64 ReplicaTargetNode(size_t net_key,
                                   clio::run::u32 replica_id) const;
  /**
   * Mark a replica as accounted for (a response arrived, or it was declared
   * lost). Returns whether the caller should count it toward completion:
   * true if this call transitioned the replica to accounted, or the origin is
   * untracked (admin tasks -- preserve the pre-#628 unconditional count);
   * false if the replica was already accounted (avoids double-counting when a
   * real response races a Gone verdict).
   */
  bool MarkReplicaAccounted(size_t net_key, clio::run::u32 replica_id);

  /**
   * Try each response parked in send_out_retry_ once. One that still cannot be
   * sent stays parked with its age, until it times out and is dropped.
   * @param lock held on retry_queues_mutex_; released around each send
   * @param now the time to judge ages by
   */
  void RetryResponses(std::unique_lock<std::mutex> &lock,
                      std::chrono::steady_clock::time_point now);

  // Retry queues for tasks that could not be sent due to dead / unreachable
  // nodes.  Guarded by retry_queues_mutex_.
  mutable std::mutex retry_queues_mutex_;
  std::deque<RetryEntry> send_in_retry_;
  std::deque<RetryEntry> send_out_retry_;

  /**
   * An inbound archive that arrived before this node composed the pool one
   * of its tasks addresses. Startup skew, not an error: at 64 nodes the
   * first broadcast GetOrCreateTag reached four nodes whose CTE container
   * did not exist yet; RecvInHandleOne dropped the replicas, the origin's
   * progress probes answered Gone twice, and the origins failed with
   * kRun2RunNetworkTimeoutRC before the run had seeded. The archive is
   * pristine (no task consumed, bulk frames still attached), so it is held
   * whole and replayed once every container it needs exists.
   */
  struct DeferredRecv {
    clio::run::LoadTaskArchive archive;
    ctp::lbm::Transport *transport;
    /** Start of the wait: when it arrived, or later (see MayStillAppear). */
    std::chrono::steady_clock::time_point since;
  };
  /**
   * Whether a held request has to go on waiting, however long it has: this
   * node has not finished its compose, or is creating the request's pool. The
   * wait for a pool that never comes starts after that.
   * @param pool_manager the pool manager
   * @param archive the request
   * @return true while a refusal could be wrong a moment later
   */
  static bool MayStillAppear(clio::run::PoolManager *pool_manager,
                             const clio::run::LoadTaskArchive &archive);
  /** How long an answer to a held request is tried again if it can't be sent. */
  static constexpr std::chrono::seconds kRefusalRetry{30};
  /**
   * Tell the sender of a held request that it will not run here (#1760).
   * Runs on the net-send tick, which owns the peer connections.
   * @param held the request
   * @return false if the answer could not be sent now
   */
  bool RefuseHeld(const DeferredRecv &held);
  /**
   * Fail the replicas of an answer that says they were not run (refused_rc_).
   * @param archive the answer
   */
  void FailRefused(const clio::run::LoadTaskArchive &archive);
  /** True when every task in the archive has its container on this node. */
  static bool AllContainersPresent(clio::run::PoolManager *pool_manager,
                                   const clio::run::LoadTaskArchive &archive);
  mutable std::mutex deferred_recv_mutex_;  // mutable: HasRecvTask is const
  std::list<DeferredRecv> deferred_recv_;  // list: erase never moves an archive

  /**
   * Complete a task this node cannot send with kUnknownPoolRc. It is not held
   * for the pool to appear: a sender may stop waiting and free the bytes a
   * held put still points at.
   * @param origin_task the task
   * @param why the reason, for the log
   */
  void FailUnsendable(const clio::run::shared_ptr<clio::run::Task> &origin_task,
                      const char *why);

  /** A client request held until its pool exists (see DeferClientRecv). */
  struct DeferredClientRecv {
    clio::run::LoadTaskArchive archive;
    clio::run::IpcMode mode;
    ctp::lbm::ClientInfo recv_info;
    ctp::lbm::Transport *transport;
    /** Start of the wait: when it arrived, or later (see MayStillAppear). */
    std::chrono::steady_clock::time_point since;
  };
  /** Release a dropped deferred client request's transport-owned frames. */
  static void ReleaseDeferredClientRecv(DeferredClientRecv &d);
  std::mutex deferred_client_mutex_;
  std::list<DeferredClientRecv> deferred_client_recv_;
  /** Mirrors deferred_client_recv_.size() so the recv loop skips the lock. */
  std::atomic<size_t> deferred_client_count_{0};
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_IPC_RUN2RUN_H_
