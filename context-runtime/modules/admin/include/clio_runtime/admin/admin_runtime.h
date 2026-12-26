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

#ifndef ADMIN_RUNTIME_H_
#define ADMIN_RUNTIME_H_

#include "admin_client.h"
#include "admin_tasks.h"
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/container.h>
#include <clio_runtime/pool_manager.h>
#include <clio_runtime/ipc/ipc_run2run.h>
#include <clio_ctp/data_structures/ipc/ring_buffer.h>
#include <clio_ctp/memory/allocator/malloc_allocator.h>
#include <clio_ctp/introspect/system_info.h>

#include <atomic>
#include <mutex>
#include <random>
#include <unordered_set>

namespace clio::run::admin {

// Admin local queue indices
enum AdminQueueIndex {
  kMetadataQueue = 0,          // Queue for metadata operations
  kClientSendTaskInQueue = 1,  // Queue for client task input processing
  kServerRecvTaskInQueue = 2,  // Queue for server task input reception
  kServerSendTaskOutQueue = 3, // Queue for server task output sending
  kClientRecvTaskOutQueue = 4  // Queue for client task output reception
};

// Forward declarations
// Note: CreateTask and GetOrCreatePoolTask are using aliases defined in
// admin_tasks.h We cannot forward declare using aliases, so we rely on the
// include

/**
 * Runtime implementation for Admin container
 *
 * Critical ChiMod responsible for managing ChiPools and runtime lifecycle.
 * Must always be found by the runtime or a fatal error occurs.
 */
class Runtime : public clio::run::Container {
public:
  /** A Send tick slower than this logs its per-phase timing (ms). */
  static constexpr double kSlowSendTickMs = 500.0;
  // CreateParams type used by CLIO_TASK_CC macro for lib_name access
  using CreateParams = clio::run::admin::CreateParams;

private:
  // Container-specific state
  clio::run::u32 create_count_ = 0;
  clio::run::u32 pools_created_ = 0;
  clio::run::u32 pools_destroyed_ = 0;
  // Unplug counters, reported by Monitor query "stats". Atomic: the module
  // Destroy path and the Monitor path may run on different workers.
  std::atomic<clio::run::u64> unplugs_{0};              /**< module Destroys that removed a pool */
  std::atomic<clio::run::u64> unplug_blobs_flushed_{0}; /**< blobs made durable by module Destroy */
  std::atomic<clio::run::u64> unplug_bytes_flushed_{0}; /**< bytes made durable by module Destroy */
  std::atomic<clio::run::u64> unplug_flush_failures_{0};/**< module Destroy calls that returned nonzero */
  std::atomic<clio::run::u64> redirects_installed_{0};  /**< unplugs that left a redirect to a successor */

  // Runtime state
  bool is_shutdown_requested_ = false;

  // Client for making calls to this ChiMod
  Client client_;

  // System monitor ring buffer and CPU state
  static inline constexpr size_t kSystemStatsRingSize = 1024;
  std::unique_ptr<ctp::ipc::circular_mpsc_ring_buffer<SystemStats, ctp::ipc::MallocAllocator>>
      system_stats_ring_;
  ctp::CpuTimes prev_cpu_times_;

public:
  /**
   * Constructor
   */
  Runtime() = default;

  /**
   * Destructor.
   */
  virtual ~Runtime();

  /**
   * Initialize container with pool information
   */
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;

  /**
   * Schedule a task by resolving Dynamic pool queries.
   */
  clio::run::PoolQuery ScheduleTask(const clio::run::shared_ptr<clio::run::Task> &task) override;

  /**
   * Execute a method on a task
   */
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;

  //===========================================================================
  // Method implementations
  //===========================================================================

  /**
   * Handle Create task - Initialize the Admin container (IS_ADMIN=true)
   * Returns TaskResume for consistency with other methods called from Run
   */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);

  /**
   * True when the server config's compose section defines pool `pool_id`.
   * @param pool_id requested pool id
   * @return whether compose will create it
   */
  static bool IsComposedPool(const clio::run::PoolId &pool_id);

  /**
   * Whether the server's compose config defines a pool with this name.
   * @param pool_name pool name to look for
   * @return true when a compose entry has that pool_name
   */
  static bool IsComposedPoolName(const std::string &pool_name);

  /**
   * Handle GetOrCreatePool task - Pool get-or-create operation (IS_ADMIN=false)
   * This is a coroutine that can co_await nested Create methods
   */
  clio::run::TaskResume GetOrCreatePool(
      clio::run::shared_ptr<
          clio::run::admin::GetOrCreatePoolTask<clio::run::admin::CreateParams>>
          &task);

  /**
   * Handle Destroy task - Alias for DestroyPool (DestroyTask = DestroyPoolTask)
   * This is a coroutine for consistency with GetOrCreatePool
   */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);

  /**
   * Handle DestroyPool task - Destroy an existing ChiPool
   * This is a coroutine that can co_await pool destruction
   */
  clio::run::TaskResume DestroyPool(clio::run::shared_ptr<DestroyPoolTask> &task);

  /**
   * Run the target pool's module Destroy (kDestroy) on this node and fold its
   * result into the admin task. A nonzero rc aborts the unplug (task rc set,
   * pool left running) unless kDestroyPoolNoFlush is set.
   * @param task Admin DestroyPool task; OUT counters are accumulated into it
   * @return TaskResume coroutine handle
   */
  clio::run::TaskResume RunModuleDestroy(clio::run::shared_ptr<DestroyPoolTask> &task);

  /** Monitor "stats": pack the admin unplug counters as a msgpack map. */
  void MonitorStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor "pool_id_of://<name>": msgpack string of the pool id, "" if none. */
  void MonitorPoolIdOf(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Handle StopRuntime task - Stop the entire runtime
   * Returns TaskResume for consistency with other methods called from Run
   */
  clio::run::TaskResume StopRuntime(clio::run::shared_ptr<StopRuntimeTask> &task);

  /**
   * Handle Flush task - Flush administrative operations
   */
  clio::run::TaskResume Flush(clio::run::shared_ptr<FlushTask> &task);

  //===========================================================================
  // Distributed Task Scheduling Methods
  //===========================================================================

  /**
   * Handle Send - Send task inputs or outputs over network
   * Returns TaskResume for consistency with other methods called from Run
   */
  clio::run::TaskResume Send(clio::run::shared_ptr<SendTask> &task);

  /**
   * Handle Recv - Receive task inputs or outputs from network
   * Returns TaskResume for consistency with other methods called from Run
   */
  clio::run::TaskResume Recv(clio::run::shared_ptr<RecvTask> &task);

  /**
   * Handle ClientConnect - Respond to client connection request
   * Sets response to 0 to indicate runtime is healthy
   */
  clio::run::TaskResume ClientConnect(clio::run::shared_ptr<ClientConnectTask> &task);

  /**
   * Handle ClientRecv - Receive tasks from ZMQ clients (TCP/IPC)
   * Polls ZMQ ROUTER sockets for incoming task submissions
   */
  clio::run::TaskResume ClientRecv(clio::run::shared_ptr<ClientRecvTask> &task);

  /**
   * Handle ClientSend - Send completed task outputs to ZMQ clients
   * Polls net_queue_ kClientSendTcp/kClientSendIpc priorities
   */
  clio::run::TaskResume ClientSend(clio::run::shared_ptr<ClientSendTask> &task);

  /**
   * Handle WreapDeadIpcs - Periodic task to reap shared memory from dead processes
   * Calls IpcManager::WreapDeadIpcs() to clean up orphaned shared memory segments
   * Returns TaskResume for consistency with other methods called from Run
   */
  clio::run::TaskResume WreapDeadIpcs(clio::run::shared_ptr<WreapDeadIpcsTask> &task);

  /**
   * Handle Monitor - Unified monitor query for admin chimod
   * Supported queries:
   *   "worker_stats" - collect worker statistics (msgpack-encoded)
   *   "pool_stats://<pool_id>:<routing>:<selector>" - delegate to a pool
   *   "system_stats[:<min_event_id>]" - system resource utilization
   *   "bdev_stats" - block device statistics
   */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: collect per-worker statistics. */
  void MonitorWorkerStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: return per-container model statistics. */
  void MonitorContainerStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: delegate query to a specific pool. */
  clio::run::TaskResume MonitorPoolStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: return system_stats ring buffer entries. */
  void MonitorSystemStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: collect bdev pool statistics. */
  clio::run::TaskResume MonitorBdevStats(clio::run::shared_ptr<MonitorTask> &task);

  /** Monitor sub-handler: return host info (hostname, IP, node_id). */
  void MonitorGetHostInfo(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Monitor queries that drive this node's web dashboard, used by
   * `clio-run viz <start|stop|status>`:
   *   viz_status                          report only
   *   viz_start[?bind=<addr>&port=<n>]    start unless already running
   *   viz_stop                            stop if running
   * Every form replies with a msgpack map {running, bind, port, error}
   * describing the state AFTER the action. `bind` must be a loopback address
   * or the dashboard address the runtime's configuration names.
   */
  void MonitorViz(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Register the web dashboard's endpoints and claim its home page
   * (issue #990). Called on a prototype instance at module-load time (see
   * Container::RegisterViz), so every handler is stateless -- Monitor
   * forwarding constructs a local admin Client per request. Defined in
   * admin_viz.cc.
   */
  void RegisterViz(clio::run::viz::VizServer &viz,
                   const std::string &mod_name) override;

  /**
   * Handle AnnounceShutdown - Mark a departing node as dead immediately
   * and trigger recovery if this node is the new leader.
   */
  clio::run::TaskResume AnnounceShutdown(clio::run::shared_ptr<AnnounceShutdownTask> &task);

  /**
   * Handle RegisterMemory - Register client shared memory with runtime
   * Called by SHM-mode clients after IncreaseMemory() to tell the runtime
   * to attach to the new shared memory segment
   */
  clio::run::TaskResume RegisterMemory(clio::run::shared_ptr<RegisterMemoryTask> &task);

  /**
   * Handle RestartContainers - Re-create pools from the restart registry:
   * this node's pool log (PoolManager::LoadPoolLog), the same registry the
   * runtime replays on a restart -- durable compose and API pools alike.
   */
  clio::run::TaskResume RestartContainers(clio::run::shared_ptr<RestartContainersTask> &task);

  /**
   * Handle ListContainers - Enumerate active pools/containers in this daemon.
   * Fills the task's pool_names_ / pool_ids_ output vectors.
   */
  clio::run::TaskResume ListContainers(clio::run::shared_ptr<ListContainersTask> &task);

  /** Handle RegisterFederation (issue #270): store a federation in the
   *  IpcManager. */
  clio::run::TaskResume RegisterFederation(
      clio::run::shared_ptr<RegisterFederationTask> &task);

  /** Handle EditFederation (issue #270): change a federation's address. */
  clio::run::TaskResume EditFederation(
      clio::run::shared_ptr<EditFederationTask> &task);

  /** Handle ListFederations (issue #270). */
  clio::run::TaskResume ListFederations(
      clio::run::shared_ptr<ListFederationsTask> &task);

  /**
   * Handle AddNode - Register a new node with this runtime
   * Updates IpcManager's hostfile and calls Expand on all containers
   */
  clio::run::TaskResume AddNode(clio::run::shared_ptr<AddNodeTask> &task);

  /**
   * Handle SubmitBatch - Submit a batch of tasks in a single RPC
   * Deserializes tasks from the batch and executes them in parallel
   * up to 32 tasks at a time, then co_awaits their completion
   * @param task The SubmitBatchTask containing serialized tasks
   * @param rctx Runtime context for the current worker
   */
  clio::run::TaskResume SubmitBatch(clio::run::shared_ptr<SubmitBatchTask> &task);

  /**
   * Handle ChangeAddressTable - Update ContainerId->NodeId mapping
   * Writes WAL entry and updates pool manager's address table
   */
  clio::run::TaskResume ChangeAddressTable(clio::run::shared_ptr<ChangeAddressTableTask> &task);

  /**
   * Handle MigrateContainers - Orchestrate container migration
   * Processes each MigrateInfo entry and broadcasts address table changes
   */
  clio::run::TaskResume MigrateContainers(clio::run::shared_ptr<MigrateContainersTask> &task);

  /**
   * Handle Heartbeat - Liveness probe, just returns success
   */
  clio::run::TaskResume Heartbeat(clio::run::shared_ptr<HeartbeatTask> &task);

  /**
   * Handle QueryTaskProgress - report whether a specific replica task is still
   * alive on this node (issue #628), answered from the run2run recv_map_.
   */
  clio::run::TaskResume QueryTaskProgress(
      clio::run::shared_ptr<QueryTaskProgressTask> &task);

  /**
   * Handle GetPoolModule - resolve a pool to its module's client library.
   * @param task names the pool; receives its id, module and client library
   */
  clio::run::TaskResume GetPoolModule(
      clio::run::shared_ptr<GetPoolModuleTask> &task);

  /**
   * Handle HeartbeatProbe - Periodic SWIM failure detector
   * Sends direct probes, escalates to indirect probes, manages suspicion
   */
  clio::run::TaskResume HeartbeatProbe(clio::run::shared_ptr<HeartbeatProbeTask> &task);

  /**
   * Handle ProbeRequest - Indirect probe on behalf of another node
   * Probes target node and returns result to requester
   */
  clio::run::TaskResume ProbeRequest(clio::run::shared_ptr<ProbeRequestTask> &task);

  /**
   * Handle RecoverContainers - Recreate containers from dead nodes
   * All nodes update address_map_, only dest node creates the container
   */
  clio::run::TaskResume RecoverContainers(clio::run::shared_ptr<RecoverContainersTask> &task);

  /**
   * Handle SystemMonitor - Periodic system resource utilization sampling
   * Samples DRAM, CPU, and (optionally) GPU/HBM utilization into ring buffer
   */
  clio::run::TaskResume SystemMonitor(clio::run::shared_ptr<SystemMonitorTask> &task);

  /**
   * Handle RegisterGpuContainer - Register a GPU container with the GPU orchestrator
   * The GPU orchestrator's gpu::PoolManager will be updated with the new container
   */
  clio::run::TaskResume RegisterGpuContainer(clio::run::shared_ptr<RegisterGpuContainerTask> &task);

  /**
   * Get live task statistics for this task instance (every admin method).
   * For network periodics, compute_ = total queue depth across priorities;
   * io_size_ is a static stand-in (admin periodics don't have a payload).
   * SubmitBatch scales with its serialized bytes and task count; every
   * control verb returns an explicit constant (clio_runtime/task_cost.h).
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(const clio::run::Task *task) const override;

  /**
   * Get remaining work count for this admin container
   * Admin container typically has no pending work, returns 0
   */
  clio::run::u64 GetWorkRemaining() const override;

  //===========================================================================
  // Task Serialization Methods
  //===========================================================================

  /**
   * Serialize task parameters (IN or OUT based on archive mode)
   */
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

  /**
   * Deserialize task parameters into an existing task (IN or OUT based on archive mode)
   */
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

  /**
   * Allocate and deserialize task parameters from network transfer
   */
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive) override;

  /**
   * Deserialize task input parameters into an existing task using LocalSerialize
   */
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

  /**
   * Allocate and deserialize task input parameters using LocalSerialize
   */
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;

  /**
   * Serialize task output parameters using LocalSerialize (for local transfers)
   */
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

  /**
   * Create a new copy of a task (deep copy for distributed execution)
   */
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task_ptr,
                                        bool deep) override;

  /**
   * Create a new task of the specified method type
   */
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                 const clio::run::shared_ptr<clio::run::Task>& replica_task) override;

private:
  // SWIM failure detection state
  struct PendingProbe {
    clio::run::Future<HeartbeatTask> future;
    clio::run::u64 target_node_id;
    std::chrono::steady_clock::time_point sent_at;
  };
  struct PendingIndirectProbe {
    clio::run::Future<ProbeRequestTask> future;
    clio::run::u64 target_node_id;   // suspected node
    clio::run::u64 helper_node_id;   // node doing the probe
    std::chrono::steady_clock::time_point sent_at;
  };

  size_t probe_round_robin_idx_ = 0;
  std::vector<PendingProbe> pending_direct_probes_;
  std::vector<PendingIndirectProbe> pending_indirect_probes_;

  /**
   * A direct probe of @p target_node_id failed (timed out, or completed with
   * an error): mark it probe-failed unless it is already dead, and ask up to
   * kIndirectProbeHelpers live peers to probe it on our behalf.
   *
   * @param target_node_id the node whose direct probe failed
   * @param self_node_id this node's id (never chosen as a helper)
   * @param reason short description for the log ("timed out", "rc=...")
   */
  void StartIndirectProbes(clio::run::u64 target_node_id,
                           clio::run::u64 self_node_id,
                           const std::string &reason);

  // #628: in-flight QueryTaskProgress probes for the cross-node task-progress
  // validity check. Fired (fire-and-poll) by ScanTaskProgress and reaped on a
  // later tick via Future::IsComplete() -- never awaited, so the net-processing
  // tick that drives their transmission is never blocked on itself.
  struct PendingProgressQuery {
    clio::run::Future<QueryTaskProgressTask> future;
    size_t net_key;
    clio::run::u32 replica_id;
    clio::run::u64 gen;  // the origin's OriginProgress::gen when fired
    clio::run::u64 target_node_id;  // the node probed
    std::chrono::steady_clock::time_point fired_at;
    bool silence_reported = false;  // the silence bound was already acted on
  };
  /**
   * Silence (no liveness-probe answer, no inbound bytes) after which a peer
   * is declared dead so the tasks waiting on it fail. A probe to a node that
   * is gone never completes: no origin-side timer fails a sent task whose
   * target never answers, so counting failed completions is not enough.
   * Test hook CLIO_TEST_DEATH_VERDICT_DELAY_MS makes this node slower to
   * notice than its peers.
   * @return the silence window in seconds
   */
  static double ProbeSilenceSec() {
    static const double late = [] {
      const char *e = std::getenv("CLIO_TEST_DEATH_VERDICT_DELAY_MS");
      return e != nullptr ? std::strtod(e, nullptr) / 1e3 : 0.0;
    }();
    return IpcManager::ProbeSilenceSec() + late;
  }
  /**
   * Idle liveness. A peer this node has heard from before, then nothing for
   * kIdleProbeSec, gets a probe even with no task in flight to it, so a
   * node waiting on data that peer will never publish (a barrier or reduce
   * blob it happens to own itself) learns of the death through the silence
   * bound above instead of its own collective timeout. Peers never heard
   * from are left alone: a late starter is not a dead one.
   */
  static constexpr double kIdleProbeSec = 10.0;
  /** net_key of an idle probe: no replica behind it, liveness only. */
  static constexpr size_t kIdleProbeKey = ~size_t(0);
  /** Net key of a re-probe to a node this one holds DEAD. It doubles as the
   *  rejoin notice (decision stale_home_dir): the target learns a peer
   *  failed it over, so its directory homes reload what a stand-in may have
   *  changed meanwhile. */
  static constexpr size_t kDeadReprobeKey = ~size_t(0) - 1;
  /** Peers that recently sent this node a rejoin notice, and when. */
  std::mutex held_dead_mu_;
  std::unordered_map<clio::run::u64, std::chrono::steady_clock::time_point>
      held_dead_by_;
  /**
   * #1222: a node held DEAD is re-probed every kDeadReprobeSec (slower than
   * the idle cadence) with a TASK_LIVENESS_PROBE-flagged query that SendIn
   * transmits despite the dead mark. An answer REJOINS it (SetAlive); with
   * SWIM disabled -- the default -- this is the only way a node that merely
   * lost connectivity ever comes back without a restart.
   */
  static constexpr float kDeadReprobeSec = 2.0f;
  std::unordered_map<clio::run::u64, std::chrono::steady_clock::time_point>
      last_dead_reprobe_;
  std::vector<PendingProgressQuery> pending_progress_queries_;
  /**
   * Consecutive liveness probes to a node that came back with an error (no
   * answer within the probe's own bound). With SWIM off nothing else ever
   * marks a node dead, so a rank whose peer died sat in GetOrCreateTag
   * forever. After kProbeFailuresToDeclareDead in a row the node is marked
   * dead and the dead-node scan fails its outstanding tasks.
   */
  std::unordered_map<clio::run::u64, clio::run::u32> probe_failures_;
  static constexpr clio::run::u32 kProbeFailuresToDeclareDead = 3;
  /** Nodes past every limit whose death the others have not confirmed yet
   *  (IpcManager::TakeoverSettled). */
  std::unordered_set<clio::run::u64> awaiting_votes_;
  /** Declare the nodes in awaiting_votes_ dead once the votes are in, or
   *  have had their time; forget those that answer again. */
  void JudgeAwaitingVotes();

  /**
   * Periodic cross-node task-progress validity check (issue #628). Reaps
   * completed probes (Gone -> complete the origin) and fires new probes for
   * replicas the origin has waited on beyond task_progress_interval_ms.
   */
  void NoteProbeFailure(clio::run::u64 node_id);
  /**
   * Whether a live-held node has been silent for a whole probe window:
   * nothing received from it and no control-channel pong for
   * ProbeSilenceSec(). A probe that then fails (rather than staying
   * unanswered) declares it dead, as an unanswered one does.
   * @param node_id the probed node
   * @return true if it should be declared dead on a failed probe
   */
  bool SilentPastProbeWindow(clio::run::u64 node_id);
  void ScanTaskProgress();
  /** @return whether this node holds more than half the cluster dead: it
   *  is then (probably) the side of a partition others failed over. */
  bool InNodeMinority() const;
  /**
   * Step 1 of ScanTaskProgress: reap answered probes and act on silent ones,
   * in ONE compaction pass (the per-item vector::erase this replaced was
   * O(n^2): thousands of probes under load held the network worker for 25 s).
   * @param now scan time
   * @param judge false when this node's own scan was delayed, so a probe's
   *        silence says nothing about its target (re-arm instead of kill)
   */
  void ReapProgressProbes(std::chrono::steady_clock::time_point now,
                          bool judge);
  /** Step 2: probe replicas outstanding beyond the interval (bounded). */
  void FireStuckProbes(clio::run::u32 interval_ms);
  /** Step 3: probe silent idle peers, one probe per peer at a time. */
  void FireIdleProbes();

  /**
   * Step 4 (issue #270): federation liveness. Federations are outside the
   * cluster, so SWIM and the progress probes never cover them. Each
   * registered federation gets an admin Heartbeat (routed
   * PoolQuery::Federated) every FederationProbeMs(), up to 16 in flight.
   * One unanswered for FederationSilenceSec(), with
   * nothing else heard from that federation meanwhile, declares it dead:
   * its in-flight tasks fail with kFederationDeadRc and new ones fail fast
   * until a probe is answered again.
   * @param now scan time
   * @param judge false when this node's own scan was delayed (re-arm)
   */
  void ScanFederations(std::chrono::steady_clock::time_point now, bool judge);

  /** One in-flight federation liveness probe. */
  struct PendingFederationProbe {
    clio::run::FederationId fed_id;
    clio::run::Future<HeartbeatTask> future;
    std::chrono::steady_clock::time_point fired_at;
  };
  std::vector<PendingFederationProbe> pending_fed_probes_;
  std::chrono::steady_clock::time_point last_fed_probe_round_{};

  /** Period of federation probes (CLIO_FEDERATION_PROBE_MS, default 1000). */
  static double FederationProbeMs() {
    static const double v = [] {
      const char *e = std::getenv("CLIO_FEDERATION_PROBE_MS");
      const double d = (e != nullptr && *e != '\0') ? std::strtod(e, nullptr)
                                                     : 0.0;
      return d > 0.0 ? d : 1000.0;
    }();
    return v;
  }

  /** Silence that declares a federation dead (CLIO_FEDERATION_SILENCE_S,
   *  default 10). */
  static double FederationSilenceSec() {
    static const double v = [] {
      const char *e = std::getenv("CLIO_FEDERATION_SILENCE_S");
      const double d = (e != nullptr && *e != '\0') ? std::strtod(e, nullptr)
                                                     : 0.0;
      return d > 0.0 ? d : 10.0;
    }();
    return v;
  }
  /** When ScanTaskProgress last ran (detects this node's own stalls). */
  std::chrono::steady_clock::time_point last_progress_scan_{};
  std::mt19937 probe_rng_{std::random_device{}()};

  // SWIM probe / suspicion timeouts. The prior 5 s direct + 3 s
  // indirect window was tight enough that any brief Send-side
  // congestion (e.g. 24 ranks * 256 cross-node PutBlobs ramping up
  // on the dedicated net worker) drove the round-trip past the
  // threshold and the peer was wrongly declared kDead, after which
  // every subsequent SendIn skipped zmq_send entirely. 30 s direct
  // probe matches what the rest of the codebase already assumes,
  // and gives the workload's burst phase room to drain.
  // SWIM probe / suspicion timeouts moved to ConfigManager so they can
  // be tuned from the deployment yaml (see clio::run::ConfigManager::
  // GetSwimDirectProbeTimeoutSec, GetSwimIndirectProbeTimeoutSec,
  // GetSwimSuspicionTimeoutSec, GetSwimEnabled). Defaults there match
  // the prior values (30s / 15s / 60s).
  static constexpr size_t kIndirectProbeHelpers = 3;

  // Recovery state
  std::vector<clio::run::RecoveryAssignment> ComputeRecoveryPlan(clio::run::u64 dead_node_id);
  clio::run::TaskResume TriggerRecovery(clio::run::u64 dead_node_id);
  /**
   * Claim a dead node's recovery for this PROCESS, exactly once.
   *
   * Deliberately NOT per-container state (issue #856). Two reasons:
   *
   *  1. Correctness: a node can host more than one admin container — after a
   *     prior recovery the survivor owns its own plus the dead node's ("
   *     container N for pool admin already present locally"). Per-instance
   *     dedup then lets each instance trigger recovery for the same dead
   *     node, duplicating the redistribution.
   *  2. Lifetime: recovery re-creates and re-registers admin containers while
   *     HeartbeatProbe fibers are running on them, so per-instance members
   *     are exactly the memory that gets pulled out from under the probe.
   *
   * Process-wide storage with its own mutex sidesteps both. HeartbeatProbe is
   * periodic and runs on DIFFERENT worker threads across periods, each on its
   * own fiber, so the claim must be synchronized: an unsynchronized
   * std::unordered_set rehash frees the old bucket array underneath the other
   * thread (`free(): invalid pointer`).
   *
   * @return true if THIS call claimed the node (caller proceeds with
   *         recovery); false if some earlier call already did.
   */
  static bool ClaimRecovery(clio::run::u64 dead_node_id);
};

} // namespace clio::run::admin

#endif // ADMIN_RUNTIME_H_