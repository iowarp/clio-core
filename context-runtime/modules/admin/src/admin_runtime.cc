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

/**
 * Runtime implementation for Admin ChiMod
 *
 * Critical ChiMod for managing ChiPools and runtime lifecycle.
 * Contains the server-side task processing logic with PoolManager integration.
 */

#include <cstdlib>
#include "clio_runtime/admin/admin_runtime.h"

#include <clio_runtime/manager.h>
#include <clio_runtime/module_manager.h>
#include <clio_runtime/pool_manager.h>
#include <clio_runtime/task_archives.h>
#include <clio_runtime/worker.h>
#include <clio_ctp/lightbeam/transport_factory_impl.h>
#include <clio_ctp/serialize/msgpack_wrapper.h>

#include "clio_ctp/data_structures/serialization/global_serialize.h"
#include <cerrno>
#include <cstdio>
#include <chrono>
#include <climits>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <set>
#include <unordered_set>
#include <vector>

namespace clio::run::admin {

// Method implementations for Runtime class

// Virtual method implementations (Init, Run, Del, SaveTask, LoadTask, NewCopy,
// AggregateOut) now in autogen/admin_lib_exec.cc

//===========================================================================
// Method implementations
//===========================================================================

// NOTE: no dashboard teardown here. Every viz handler is stateless (no
// container capture -- see Container::RegisterViz), so an admin container can
// be destroyed and re-created under a running server; requests in the gap get
// error responses from a dead pool, not use-after-free. This destructor must
// also stay trivial because ModuleManager destroys a throwaway prototype
// instance right after load-time route registration.
Runtime::~Runtime() {}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Admin container creation logic (IS_ADMIN=true)
  HLOG(kDebug, "Admin: Initializing admin container");

  // Initialize the Admin container with pool information from the task
  // Note: Admin container is already initialized by the framework before Create
  // is called

  // send_map_/recv_map_ access is now guarded by send_map_mutex_ /
  // recv_map_mutex_ since DefaultScheduler splits the net worker into a
  // send worker (SendIn / SendOut / ProcessRetryQueues) and a recv worker
  // (RecvIn / RecvOut).

  create_count_++;

  // ===========================================================================
  // Cross-node inbound network path: dedicated std::thread instead of
  // worker-periodic Recv. The worker scheduler's yield/wake/epoll cycle
  // added too much latency between socket-readable and dispatch (see
  // [PutLat] / [NetStats] dumps showing ~97% of per-blob latency
  // unaccounted in the network timers). These threads call
  // lbm_transport->Recv() directly and dispatch via RecvIn / RecvOut.
  //
  // Inbound dispatch only pushes Futures to worker lanes:
  //   - RecvIn  -> IpcManager::Send -> IpcCpu2Self::SendIn (non-worker
  //                branch: RouteTask(force_enqueue=true), which is safe
  //                from a non-worker thread)
  //   - RecvOut -> direct worker_queues_->GetLane(...).Push(future)
  //   - RecvIn (client TCP/IPC) -> direct lane push
  //
  // None of these go through CLIO_CUR_WORKER (TLS) for anything that matters.
  // The outbound Send path is unchanged: still served by the net_send_worker
  // via the AsyncSendPoll / AsyncClientSend periodics below.
  // ===========================================================================

  // Spawn periodic Send task — outbound side still runs on the worker
  // because the per-task send path is bounded by transport capacity, and
  // EnqueueNetTask is invoked from many worker threads anyway.
  //
  // The period is NOT just a delay: Worker::AddToBlockedQueue buckets periodic
  // tasks BY period, and ContinueBlockedTasks services the buckets at very
  // different rates -- <=50us every 4 loop iterations, <=200us every 8, <=50ms
  // every 64. This poll drives every cross-node send, so the bucket it lands in
  // is the cadence of the entire outbound network path. At the previous 500us
  // it fell in the <=50ms bucket and was serviced every 64 iterations: tasks
  // sat ~300us on the send queue, which made a plain cross-node round trip
  // ~650us and a 4-node collective ~1ms. Keeping it in the <=50us bucket cuts
  // that to ~45us and the round trip to ~310us. Any future value MUST stay
  // <= 50us or the outbound path silently drops back to the slow bucket.
  constexpr double kSendPollPeriodUs = 25.0;
  static_assert(kSendPollPeriodUs <= 50.0,
                "SendPoll must stay in the fastest periodic bucket (<=50us); "
                "above it the cross-node send drain is serviced 16x less often");
  client_.AsyncSendPoll(clio::run::PoolQuery::Local(), 0, kSendPollPeriodUs);

  // Spawn periodic ClientSend task for client response sending via lightbeam
  client_.AsyncClientSend(clio::run::PoolQuery::Local(), 100);

  // Start dedicated recv threads in IpcManagerRun2Run.
  CLIO_IPC->GetRun2Run()->StartRecvThreads();
  // Start the dedicated inbound-SHM-ring recv thread (SHM mode only; a no-op
  // otherwise). Same rationale and same lifetime as the threads above: by this
  // point the pool manager, task queue and scheduler it pushes into all exist.
  CLIO_IPC->StartShmServerRecvThread();
  // issue #807: dedicated background thread that owns SHM response send, so no
  // worker ever serializes or blocks on a full client ring. Same lifetime.
  CLIO_IPC->StartShmServerSendThread();
  // Stop recv threads before the main transport is freed.
  CLIO_IPC->RegisterTransportShutdownHook([]() {
    CLIO_IPC->GetRun2Run()->StopRecvThreads();
    CLIO_IPC->StopShmServerRecvThread();
    CLIO_IPC->StopShmServerSendThread();
  });

  // Spawn periodic WreapDeadIpcs task with 1 second period
  // This task reaps shared memory segments from dead processes
  client_.AsyncWreapDeadIpcs(clio::run::PoolQuery::Local(), 1000000);

  // Spawn periodic HeartbeatProbe task (SWIM failure detector, 2s period)
  client_.AsyncHeartbeatProbe(clio::run::PoolQuery::Local(), 2000000);

  // Initialize system stats ring buffer and spawn periodic monitor task
  system_stats_ring_ = std::make_unique<
      ctp::ipc::circular_mpsc_ring_buffer<SystemStats, ctp::ipc::MallocAllocator>>(
      CTP_MALLOC, kSystemStatsRingSize);
  prev_cpu_times_ = ctp::SystemInfo::GetCpuTimes();
  client_.AsyncSystemMonitor(clio::run::PoolQuery::Local(), 1000000);  // 1s

  // Spawn the web dashboard (issue #990). One server per node -- the routes it
  // serves are all node-local reads or explicitly-addressed Monitor queries, so
  // there is no collective here and every node can serve the same UI. Our
  // routes were already registered by PoolManager::RegisterContainer (which
  // runs before this Create), and any ChiMod composed later adds its own as it
  // comes up. Start() is a no-op unless the dashboard is enabled, and never
  // fatal: a taken port disables the dashboard, it does not fail the runtime.
  if (auto *viz = CLIO_VIZ) {
    viz->Start();
  }

  HLOG(kDebug,
       "Admin: Container created and initialized for pool: {} (ID: {}, count: "
       "{})",
       pool_name_, task->new_pool_id_, create_count_);
  HLOG(kDebug,
       "Admin: Spawned periodic Recv, Send, ClientConnect, ClientRecv, "
       "ClientSend tasks");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::PoolQuery Runtime::ScheduleTask(const clio::run::shared_ptr<clio::run::Task> &task) {
  using namespace clio::run::admin;
  switch (task->method_) {
    case Method::kGetOrCreatePool: {
      auto typed = task.template Cast<GetOrCreatePoolTask<CreateParams>>();
      auto *pool_manager = CLIO_POOL_MANAGER;
      std::string pool_name = typed->pool_name_.str();
      clio::run::PoolId existing_pool_id = pool_manager->FindPoolByName(pool_name);
      if (!existing_pool_id.IsNull()) {
        return clio::run::PoolQuery::Local();
      }
      // A create that names a FIXED pool id is satisfied by that id existing
      // here whatever the pool was called when it was composed: the CTE
      // client asks for "clio_cte_core" at 512.0 while compose named the
      // same pool "cte_core", so the name check missed and every client
      // init broadcast a no-op create to every node -- N per node, N^2
      // cluster-wide, on top of the real work (16 per rank at 16 nodes).
      if (!typed->new_pool_id_.IsNull() &&
          pool_manager->GetPoolInfo(typed->new_pool_id_) != nullptr) {
        return clio::run::PoolQuery::Local();
      }
      return clio::run::PoolQuery::Broadcast();
    }
    default:
      return task->pool_query_;
  }
}

bool Runtime::IsComposedPoolName(const std::string &pool_name) {
  if (pool_name.empty()) return false;
  auto *config = CLIO_CONFIG_MANAGER;
  if (config == nullptr) return false;
  for (const auto &pc : config->GetComposeConfig().pools_) {
    if (pc.pool_name_ == pool_name) return true;
  }
  return false;
}

bool Runtime::IsComposedPool(const clio::run::PoolId &pool_id) {
  if (pool_id.IsNull()) return false;
  auto *config = CLIO_CONFIG_MANAGER;
  if (config == nullptr) return false;
  for (const auto &pc : config->GetComposeConfig().pools_) {
    if (pc.pool_id_ == pool_id) return true;
  }
  return false;
}

clio::run::TaskResume Runtime::GetOrCreatePool(
    clio::run::shared_ptr<
        clio::run::admin::GetOrCreatePoolTask<clio::run::admin::CreateParams>>
        &task) {
  CLIO_TASK_BODY_BEGIN
  // Debug: Log do_compose_ value
  HLOG(kDebug,
       "Admin::GetOrCreatePool ENTRY: task->do_compose_={}, task->is_admin_={}",
       task->do_compose_, task->is_admin_);

  // Get pool manager and pool name
  auto *pool_manager = CLIO_POOL_MANAGER;
  std::string pool_name = task->pool_name_.str();

  // Pool get-or-create operation logic (IS_ADMIN=false)
  HLOG(kDebug, "Admin: Executing GetOrCreatePool task - ChiMod: {}, Pool: {}",
       task->chimod_name_.str(), pool_name);

  // Initialize output values
  task->return_code_ = 0;
  task->error_message_ = "";

  // A client's create-or-bind can arrive before the server's own compose has
  // created the pools its config defines (the port accepts clients first).
  // Creating it here with the client's default parameters would silently
  // replace the configured ones -- e.g. a filesystem pool without its
  // metadata log, or over the bare core instead of the replication chain.
  // Wait (cooperatively) for compose to create such a pool, then bind to it.
  // A create with NO pool id is a lookup by name (clients that assume no
  // fixed id find composed pools that way); it waits the same way.
  // A program outside the runtime waits for the whole compose: what a pool
  // answers can depend on the pools composed after it. The CTE core names the
  // shm cache in front of it, and a client told "none" because the cache was
  // still to come stayed on the bare core for good (#1828). Compose itself
  // never sends such a task, so it cannot wait for itself here.
  const bool by_name = task->new_pool_id_.IsNull();
  const bool whole_compose = task->task_flags_.Any(TASK_EXTERNAL_CLIENT);
  if (!task->do_compose_ &&
      (by_name ? IsComposedPoolName(pool_name)
               : IsComposedPool(task->new_pool_id_))) {
    auto *rm = CLIO_RUNTIME_MANAGER;
    const auto t0 = std::chrono::steady_clock::now();
    while (rm != nullptr && !rm->compose_done_.load(std::memory_order_acquire) &&
           (whole_compose ||
            (by_name ? pool_manager->FindPoolByName(pool_name).IsNull()
                     : !pool_manager->HasPool(task->new_pool_id_))) &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(300)) {
      CLIO_CO_AWAIT(clio::run::yield(2000));
    }
  }

  try {
    // Use the simplified PoolManager API that extracts all parameters from the
    // task. CreatePool is now a coroutine that co_awaits nested Create methods.
    CLIO_CO_AWAIT(pool_manager->CreatePool(
        task.Cast<clio::run::Task>()));

    // Check if CreatePool set an error (return code is set on the task)
    if (task->return_code_ != 0) {
      // Error already set by CreatePool
      CLIO_CO_RETURN;
    }

    // Set success results (task->new_pool_id_ is already updated by CreatePool)
    task->return_code_ = 0;
    pools_created_++;

    HLOG(kDebug,
         "Admin: Pool operation completed successfully - ID: {}, Name: {} "
         "(Total pools created: {})",
         task->new_pool_id_, pool_name, pools_created_);

  } catch (const std::exception &e) {
    task->return_code_ = 99;
    std::string error_msg =
        std::string("Exception during pool creation: ") + e.what();
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, error_msg);
    HLOG(kError, "Admin: Pool creation failed with exception: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // DestroyTask is aliased to DestroyPoolTask, so delegate to DestroyPool
  CLIO_CO_AWAIT(DestroyPool(task));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Successor a pool leaves behind when it is unplugged on this node: the local
 * container's GetUnplugSuccessor, or the static container's when this node
 * hosts no real container. Null means no redirect.
 * @param pool_manager Pool manager (already checked non-null by the caller)
 * @param target_pool Pool being unplugged
 * @return the successor pool id, or a null PoolId
 */
static clio::run::PoolId UnplugSuccessorOf(clio::run::PoolManager *pool_manager,
                                           clio::run::PoolId target_pool) {
  auto local = pool_manager->GetLocalContainer(target_pool).get();
  if (local) {
    return local->GetUnplugSuccessor();
  }
  auto static_container = pool_manager->GetStaticContainer(target_pool).get();
  return static_container ? static_container->GetUnplugSuccessor()
                          : clio::run::PoolId::GetNull();
}

clio::run::TaskResume Runtime::DestroyPool(clio::run::shared_ptr<DestroyPoolTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "Admin: Executing DestroyPool task - Pool ID: {}",
       task->target_pool_id_);

  // Initialize output values
  task->return_code_ = 0;
  task->error_message_ = "";

  try {
    clio::run::PoolId target_pool = task->target_pool_id_;

    // Get pool manager to handle pool destruction
    auto *pool_manager = CLIO_POOL_MANAGER;
    if (!pool_manager || !pool_manager->IsInitialized()) {
      task->return_code_ = 1;
      task->error_message_ = "Pool manager not available";
      CLIO_CO_RETURN;
    }

    const clio::run::u32 flags = task->destruction_flags_;
    const bool keep_restartable = (flags & kDestroyPoolKeepRestartable) != 0;
    const bool quiesce_only = (flags & kDestroyPoolQuiesceOnly) != 0;
    // Phase one of a two-phase destroy also runs the module Destroy; the pool
    // itself stays. Only this node's real container has state to flush.
    const bool hosts_real = target_pool != clio::run::kAdminPoolId &&
                            pool_manager->GetLocalContainer(target_pool).IsValid();
    if (hosts_real) {
      CLIO_CO_AWAIT(RunModuleDestroy(task));
      if (task->return_code_ != 0) {
        CLIO_CO_RETURN;  // module Destroy failed: the pool stays running
      }
    }
    if (quiesce_only) {
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }

    // Read the successor before the container is dropped by DestroyPool.
    clio::run::PoolId successor = UnplugSuccessorOf(pool_manager, target_pool);
    CLIO_CO_AWAIT(pool_manager->DestroyPool(target_pool, keep_restartable, successor));

    if (hosts_real) {
      unplugs_++;
    }
    if (!successor.IsNull() && !pool_manager->HasPool(target_pool)) {
      redirects_installed_++;
    }

    // Set success results
    task->return_code_ = 0;
    pools_destroyed_++;

    HLOG(kDebug,
         "Admin: Pool destroyed successfully - ID: {} (Total pools destroyed: "
         "{})",
         target_pool, pools_destroyed_);

  } catch (const std::exception &e) {
    task->return_code_ = 99;
    std::string error_msg =
        std::string("Exception during pool destruction: ") + e.what();
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, error_msg);
    HLOG(kError, "Admin: Pool destruction failed with exception: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RunModuleDestroy(
    clio::run::shared_ptr<DestroyPoolTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::PoolId target_pool = task->target_pool_id_;
  const clio::run::u32 flags = task->destruction_flags_;

  // Sub-task to the pool's own kDestroy method, routed Local so it runs on
  // this node's container. The same flags reach the module unchanged.
  auto *ipc_manager = CLIO_IPC;
  auto sub_task = ipc_manager->NewTask<DestroyPoolTask>(
      clio::run::CreateTaskId(), target_pool, clio::run::PoolQuery::Local(),
      target_pool, flags);
  sub_task->method_ = Method::kDestroy;
  clio::run::Future<DestroyPoolTask> sub_future = ipc_manager->Send(sub_task);
  CLIO_CO_AWAIT(sub_future);

  const clio::run::u32 rc = sub_future->GetReturnCode();
  const clio::run::u64 blobs = sub_future->blobs_flushed_;
  const clio::run::u64 bytes = sub_future->bytes_flushed_;
  task->blobs_flushed_ += blobs;
  task->bytes_flushed_ += bytes;
  unplug_blobs_flushed_ += blobs;
  unplug_bytes_flushed_ += bytes;
  HLOG(kInfo, "Admin: pool {} module Destroy flushed {} blobs, {} bytes (rc={})",
       target_pool, blobs, bytes, rc);

  if (rc != 0) {
    unplug_flush_failures_++;
    if ((flags & kDestroyPoolNoFlush) != 0) {
      // --force: the caller asked to discard unflushed data, so go on.
      HLOG(kWarning, "Admin: pool {} module Destroy failed rc={}; forced past",
           target_pool, rc);
      CLIO_CO_RETURN;
    }
    task->SetReturnCode(rc);
    std::string msg = "pool " + target_pool.ToString() +
                      ": module Destroy failed rc=" + std::to_string(rc) +
                      "; pool left running";
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, msg);
    HLOG(kError, "Admin: {}", msg);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StopRuntime(clio::run::shared_ptr<StopRuntimeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "Admin: Executing StopRuntime task - Grace period: {}ms",
       task->grace_period_ms_);

  // Initialize output values
  task->return_code_ = 0;
  task->error_message_ = "";

  is_shutdown_requested_ = true;
  const bool force =
      (task->shutdown_flags_ & StopRuntimeTask::kForceShutdown) != 0;
  HLOG(kInfo, "Admin: Runtime shutdown initiated ({})",
       force ? "forced" : "graceful");

  // This handler runs on a worker thread, so it must not tear down the
  // runtime inline (ServerFinalize joins this very worker). RequestStop only
  // sets flags / spawns detached threads; shutdown proceeds asynchronously
  // after this task's ack is delivered to the client.
  auto *runtime_manager = CLIO_RUNTIME_MANAGER;
  runtime_manager->RequestStop(force
                                   ? clio::run::RuntimeManager::StopMode::kForce
                                   : clio::run::RuntimeManager::StopMode::kGraceful,
                               task->grace_period_ms_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Flush(clio::run::shared_ptr<FlushTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "Admin: Executing Flush task");

  // Initialize output values
  task->return_code_ = 0;
  task->total_work_done_ = 0;

  try {
    // Get WorkOrchestrator to check work remaining across all containers
    auto *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
    if (!work_orchestrator || !work_orchestrator->IsInitialized()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    // Loop until all work is complete
    clio::run::u64 total_work_remaining = 0;
    while (work_orchestrator->HasWorkRemaining(total_work_remaining)) {
      HLOG(kDebug,
           "Admin: Flush found {} work units still remaining, waiting...",
           total_work_remaining);

      // Brief yield to avoid busy waiting
      CLIO_CO_AWAIT(clio::run::yield(25));
    }

    // Store the final work count (should be 0)
    task->total_work_done_ = total_work_remaining;
    task->return_code_ = 0;  // Success - all work completed

    HLOG(kDebug,
         "Admin: Flush completed - no work remaining across all containers");

  } catch (const std::exception &e) {
    task->return_code_ = 99;
    HLOG(kError, "Admin: Flush failed with exception: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

//===========================================================================
// Distributed Task Scheduling Method Implementations
//===========================================================================

/**
 * Main Send periodic — drains cross-node send queues on net_send_worker.
 *
 * Strategy (see NetQueuePriority for the lane definitions):
 *   1. Drain all kSendInLatency and kSendOutLatency tasks unbounded.
 *   2. Drain bulk lanes (kSendInIO + kSendOutIO) up to a byte budget
 *      (kNetQueueIoByteBudget, default 8 MiB) per tick, alternating
 *      SendIn / SendOut so neither direction starves.
 *   3. Yield. The next periodic tick re-checks latency first.
 *
 * Retry-queue + dead-node scans still run unconditionally each tick.
 *
 * Strategy (see NetQueuePriority for the lane definitions):
 *   1. Drain all kSendInLatency and kSendOutLatency tasks unbounded.
 *      These are small (<4 KiB) — SWIM heartbeats, ACKs, small metadata
 *      — so emptying them per tick is cheap and lets control-plane
 *      round-trips meet their SLA even under bulk-data pressure.
 *   2. Drain bulk lanes (kSendInIO + kSendOutIO) up to a byte budget
 *      (kNetQueueIoByteBudget, default 8 MiB) per tick, alternating
 *      SendIn / SendOut so neither direction starves.
 *   3. Yield. The next periodic tick re-checks latency first, so any
 *      probe enqueued during the I/O burst gets prompt attention.
 *
 * Retry-queue + dead-node scans still run unconditionally each tick.
 */
clio::run::TaskResume Runtime::Send(clio::run::shared_ptr<SendTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  auto *ipc_manager = CLIO_IPC;
  clio::run::Future<clio::run::Task> queued_future;
  bool did_send = false;

  // TEMP NET TRACE (issue #892): measure the ACTUAL tick rate of this
  // periodic — the drain's byte budget × tick rate caps cross-node BW.
  {
    static bool trace_on = std::getenv("CLIO_NET_TRACE") != nullptr;
    if (trace_on) {
      static std::atomic<uint64_t> ticks{0};
      static std::atomic<int64_t> window_start_ns{0};
      uint64_t t = ++ticks;
      if (t % 512 == 1) {
        int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
        int64_t prev = window_start_ns.exchange(now);
        if (prev != 0) {
          double secs = (now - prev) / 1e9;
          HLOG(kInfo, "[NETTRACE sendpoll] 512 ticks in {}s = {}/s",
               secs, 512.0 / secs);
        }
      }
    }
  }

  // Per-phase timing of slow ticks (#1149: small responses sat unsent for
  // 60+ s on one node while its handlers had long finished).
  const auto tick_t0 = std::chrono::steady_clock::now();
  auto tick_t_maint = tick_t0;
  auto tick_t_lat = tick_t0;
  size_t tick_lat_sent = 0;
  size_t tick_io_sent = 0;

  // Maintenance: retries, dead-node fanout, cross-node task-progress (#628).
  //
  // These are LIVENESS scans on millisecond-to-second timescales (retry
  // backoffs, send-map timeouts, task TTLs) -- nothing about them needs to run
  // at the drain's cadence. They used to run on EVERY tick, which was cheap
  // when this periodic ticked every 500us and invisible because the drain was
  // slow anyway. Once the period drops to make the drain responsive, their
  // fixed per-tick cost becomes the tick rate's ceiling: the tick cannot repeat
  // faster than the scans take, and a task's wait on the send queue is exactly
  // one tick. Giving them their own millisecond cadence lets the drain below
  // tick as fast as the worker loop allows, which is the whole point of the
  // short period.
  {
    constexpr clio::run::u64 kMaintIntervalNs = 1000000;  // 1ms
    static thread_local clio::run::u64 last_maint_ns = 0;
    clio::run::u64 now_ns = static_cast<clio::run::u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
    if (now_ns - last_maint_ns >= kMaintIntervalNs) {
      last_maint_ns = now_ns;
      CLIO_IPC->GetRun2Run()->ProcessRetryQueues();
      CLIO_IPC->GetRun2Run()->ScanSendMapTimeouts();
      ScanTaskProgress();  // #628: cross-node task-progress validity check
    }
  }
  tick_t_maint = std::chrono::steady_clock::now();

  // Snapshot the depth of each priority at function entry so a hot
  // producer can't monopolise this tick.
  const size_t n_in_lat =
      ipc_manager->GetNetQueueSize(clio::run::NetQueuePriority::kSendInLatency);
  const size_t n_out_lat =
      ipc_manager->GetNetQueueSize(clio::run::NetQueuePriority::kSendOutLatency);
  const size_t n_in_io =
      ipc_manager->GetNetQueueSize(clio::run::NetQueuePriority::kSendInIO);
  const size_t n_out_io =
      ipc_manager->GetNetQueueSize(clio::run::NetQueuePriority::kSendOutIO);

  // --- Phase 1: drain latency-lane sends, bounded by entry depth ------
  for (size_t i = 0; i < n_in_lat; ++i) {
    if (!ipc_manager->TryPopNetTask(clio::run::NetQueuePriority::kSendInLatency,
                                    queued_future)) {
      break;
    }
    auto origin_task = queued_future.GetTaskPtr();
    if (!origin_task.IsNull()) {
      ipc_manager->GetRun2Run()->SendIn(origin_task);
      did_send = true;
    }
  }
  for (size_t i = 0; i < n_out_lat; ++i) {
    if (!ipc_manager->TryPopNetTask(clio::run::NetQueuePriority::kSendOutLatency,
                                    queued_future)) {
      break;
    }
    auto origin_task = queued_future.GetTaskPtr();
    if (!origin_task.IsNull()) {
      ipc_manager->GetRun2Run()->SendOut(origin_task);
      did_send = true;
      ++tick_lat_sent;
    }
  }
  tick_t_lat = std::chrono::steady_clock::now();

  // --- Phase 2: drain bulk I/O up to byte budget AND entry depth ------
  size_t io_budget = clio::run::kNetQueueIoByteBudget;
  const size_t io_bound = n_in_io + n_out_io;
  size_t io_in_remaining = n_in_io;
  size_t io_out_remaining = n_out_io;
  for (size_t i = 0; i < io_bound && io_budget > 0; ++i) {
    bool did_any = false;
    if (io_in_remaining > 0 &&
        ipc_manager->TryPopNetTask(clio::run::NetQueuePriority::kSendInIO,
                                   queued_future)) {
      auto origin_task = queued_future.GetTaskPtr();
      if (!origin_task.IsNull()) {
        size_t sz = origin_task->PredictedStat().io_size_;
        ipc_manager->GetRun2Run()->SendIn(origin_task);
        did_send = true;
        io_budget = (sz >= io_budget) ? 0 : (io_budget - sz);
        --io_in_remaining;
        did_any = true;
      }
    }
    if (io_budget == 0) break;
    if (io_out_remaining > 0 &&
        ipc_manager->TryPopNetTask(clio::run::NetQueuePriority::kSendOutIO,
                                   queued_future)) {
      auto origin_task = queued_future.GetTaskPtr();
      if (!origin_task.IsNull()) {
        size_t sz = origin_task->PredictedStat().io_size_;
        ipc_manager->GetRun2Run()->SendOut(origin_task);
        did_send = true;
        io_budget = (sz >= io_budget) ? 0 : (io_budget - sz);
        --io_out_remaining;
        did_any = true;
        ++tick_io_sent;
      }
    }
    if (!did_any) break;
  }
  {
    const auto tick_t_end = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (ms(tick_t0, tick_t_end) >= kSlowSendTickMs) {
      HLOG(kWarning, "[SLOW-SEND-TICK] {} ms: maintenance {} ms, latency "
           "lane {} ms ({} sent of {} queued), bulk {} ms ({} sent of {} "
           "queued)", ms(tick_t0, tick_t_end), ms(tick_t0, tick_t_maint),
           ms(tick_t_maint, tick_t_lat), tick_lat_sent, n_out_lat,
           ms(tick_t_lat, tick_t_end), tick_io_sent, n_in_io + n_out_io);
    }
  }

  cur_task->SetDidWork(did_send);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Main Recv function - receives metadata and dispatches based on mode
 * Note: This is a periodic task - only logs when actual work is done
 */
clio::run::TaskResume Runtime::Recv(clio::run::shared_ptr<RecvTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  // Get the main server from CLIO_IPC (already bound during initialization)
  auto *ipc_manager = CLIO_IPC;

  ctp::lbm::Transport *lbm_transport = ipc_manager->GetMainTransport();
  if (lbm_transport == nullptr) {
    CLIO_CO_RETURN;
  }

  // Note: No socket lock needed - single net worker processes all Recv tasks

  // Receive metadata + bulks (non-blocking)
  clio::run::LoadTaskArchive archive;
  auto info = lbm_transport->Recv(archive);
  int rc = info.rc;
  if (rc == EAGAIN) {
    // No message available - this is normal for polling, mark as no work done
    task->SetReturnCode(0);
    cur_task->SetDidWork(false);
    CLIO_CO_RETURN;
  }

  if (rc != 0) {
    if (rc != -1) {
      HLOG(kError, "Admin: Lightbeam Recv failed with error code {}", rc);
    }
    task->SetReturnCode(2);
    cur_task->SetDidWork(false);
    CLIO_CO_RETURN;
  }

  // Mark that we received data (did work)
  cur_task->SetDidWork(true);

  clio::run::MsgType msg_type = archive.GetMsgType();
  HLOG(kDebug, "[Recv] Received message with msg_type={}",
       static_cast<int>(msg_type));

  {
    static std::atomic<size_t> ctr_in{0};
    static std::atomic<size_t> ctr_out{0};
    if (msg_type == clio::run::MsgType::kSerializeIn) {
      size_t t = ctr_in.fetch_add(1, std::memory_order_relaxed) + 1;
      if ((t & 0xff) == 0)
        HLOG(kDebug, "[CountRecvIn] received {} cross-node task inputs", t);
    } else if (msg_type == clio::run::MsgType::kSerializeOut) {
      size_t t = ctr_out.fetch_add(1, std::memory_order_relaxed) + 1;
      if ((t & 0xff) == 0)
        HLOG(kDebug, "[CountRecvOut] received {} cross-node task outputs", t);
    }
  }

  // Dispatch based on message type
  switch (msg_type) {
    case clio::run::MsgType::kSerializeIn:
      HLOG(kDebug, "[Recv] Dispatching to RecvIn");
      ipc_manager->GetRun2Run()->RecvIn(archive, lbm_transport);
      task->SetReturnCode(0);
      break;
    case clio::run::MsgType::kSerializeOut:
      HLOG(kDebug, "[Recv] Dispatching to RecvOut");
      ipc_manager->GetRun2Run()->RecvOut(archive, lbm_transport);
      task->SetReturnCode(0);
      break;
    case clio::run::MsgType::kHeartbeat:
      task->SetReturnCode(0);
      break;
    default:
      HLOG(kError, "Admin: Unknown message type in Recv");
      task->SetReturnCode(3);
      break;
  }

  // The dedicated PeerRecvThread (admin_runtime.cc:249) is the real recv
  // loop for inbound peer/loopback messages; this Recv periodic task path
  // is reserved for legacy / non-peer flows that don't allocate zmq_msg_t
  // frames. No ClearRecvHandles needed here.

  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Handle ClientConnect - Respond to client connection request
 * Polls connect server for ZMQ REQ/REP requests and responds
 * @param task The connect task
 */
clio::run::TaskResume Runtime::ClientConnect(clio::run::shared_ptr<ClientConnectTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  task->response_ = 0;
  task->server_generation_ = CLIO_IPC->GetServerGeneration();
  if (task->shm_ring_id_ != 0) {
    clio::run::IpcManager *ipc = CLIO_IPC;
    ipc->ForgetStaleClientRing(task->client_pid_, task->shm_ring_id_);
  }
  task->server_pid_ = static_cast<int32_t>(getpid());
  task->worker_queues_off_ = CLIO_IPC->GetWorkerQueuesOffset();
  // issue #807: tell the client how many inbound SHM rings to shard across.
  // The IPC manager's count, not the config's: the config holds 0 for "auto",
  // which a client ignores, so every SHM client sent every request to shard
  // 0 and worker 0 ran them all (#1489).
  {
    clio::run::IpcManager *ipc = CLIO_IPC;
    task->shm_in_shards_ = ipc->GetShmInShards();
  }
  // Report this runtime's pid-based allocator ids so the client attaches the
  // correct allocators (segments are no longer the hardcoded (1,0)/(2,0)).
  task->main_alloc_id_ = CLIO_IPC->GetMainAllocatorId();
  task->queue_alloc_id_ = CLIO_IPC->GetQueueAllocatorId();
  // issue #783: tell the client where the metadata-segment directory lives.
  task->metadata_dir_off_ = CLIO_IPC->GetMetadataDirOffset();

  // #642: publish worker OS thread ids so SHM clients can address each worker's
  // "clio-<server_pid>-<worker_tid>" MPSC receive server.
  {
    auto *wo = CLIO_WORK_ORCHESTRATOR;
    clio::run::u32 n = 0;
    if (wo != nullptr) {
      size_t cnt = wo->GetWorkerCount();
      for (size_t i = 0;
           i < cnt && n < ClientConnectTask::kMaxWorkerTids; ++i) {
        clio::run::Worker *w = wo->GetWorker(static_cast<clio::run::u32>(i));
        if (w != nullptr && w->GetTid() != 0) {
          task->worker_tids_[n++] = w->GetTid();
        }
      }
    }
    task->num_worker_tids_ = n;
  }

  // GPU queue info for client attachment.
  //
  // Producer-only redesign: clients no longer attach to host-managed
  // cpu2gpu / gpu2gpu backends. They allocate their own device-memory
  // backends and register them via admin RegisterMemory. The fields
  // below are zeroed so legacy clients see "no GPU queues to attach".
  task->num_gpus_ = 0;
  task->gpu_queue_depth_ = 0;

  task->SetReturnCode(0);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Handle ClientRecv - Receive tasks from lightbeam client servers
 * Delegates to IpcCpu2CpuZmq::RecvIn for the actual transport logic.
 */
clio::run::TaskResume Runtime::ClientRecv(clio::run::shared_ptr<ClientRecvTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  clio::run::u32 tasks_received = 0;
  bool did_work = clio::run::IpcCpu2CpuZmq::RecvIn(CLIO_IPC, tasks_received);
  task->tasks_received_ = tasks_received;

  cur_task->SetDidWork(did_work);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Handle ClientSend - Send completed task outputs to clients via lightbeam
 * Delegates to IpcCpu2CpuZmq::SendOut for the actual transport logic.
 */
clio::run::TaskResume Runtime::ClientSend(clio::run::shared_ptr<ClientSendTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  static std::vector<clio::run::shared_ptr<clio::run::Task>> deferred_deletes;
  clio::run::u32 tasks_sent = 0;
  bool did_work = clio::run::IpcCpu2CpuZmq::SendOut(
      CLIO_IPC, tasks_sent, deferred_deletes);
  task->tasks_sent_ = tasks_sent;

  cur_task->SetDidWork(did_work);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->query_ == "worker_stats") {
    MonitorWorkerStats(task);
  } else if (task->query_.rfind("pool_stats://", 0) == 0) {
    CLIO_CO_AWAIT(MonitorPoolStats(task));
  } else if (task->query_.rfind("system_stats", 0) == 0) {
    MonitorSystemStats(task);
  } else if (task->query_ == "bdev_stats") {
    CLIO_CO_AWAIT(MonitorBdevStats(task));
  } else if (task->query_ == "container_stats") {
    MonitorContainerStats(task);
  } else if (task->query_ == "get_host_info") {
    MonitorGetHostInfo(task);
  } else if (task->query_ == "stats") {
    MonitorStats(task);
  } else if (task->query_.rfind("pool_id_of://", 0) == 0) {
    MonitorPoolIdOf(task);
  } else if (task->query_.rfind("viz_", 0) == 0) {
    MonitorViz(task);
  } else {
    // Unknown queries get empty results (forward-compatible)
    task->SetReturnCode(0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::MonitorWorkerStats(clio::run::shared_ptr<MonitorTask> &task) {
  auto *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
  if (!work_orchestrator) {
    task->SetReturnCode(1);
    HLOG(kError, "Monitor(worker_stats): WorkOrchestrator not available");
    return;
  }

  size_t num_workers = work_orchestrator->GetWorkerCount();

  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);
  pk.pack_array(num_workers);

  for (size_t i = 0; i < num_workers; ++i) {
    clio::run::Worker *worker =
        work_orchestrator->GetWorker(static_cast<clio::run::u32>(i));
    if (!worker) {
      pk.pack_map(0);
      continue;
    }
    clio::run::WorkerStats stats = worker->GetWorkerStats();
    pk.pack_map(11);
    pk.pack("worker_id");
    pk.pack(stats.worker_id_);
    pk.pack("is_running");
    pk.pack(stats.is_running_);
    pk.pack("is_active");
    pk.pack(stats.is_active_);
    pk.pack("idle_iterations");
    pk.pack(stats.idle_iterations_);
    pk.pack("num_queued_tasks");
    pk.pack(stats.num_queued_tasks_);
    pk.pack("num_blocked_tasks");
    pk.pack(stats.num_blocked_tasks_);
    pk.pack("num_periodic_tasks");
    pk.pack(stats.num_periodic_tasks_);
    pk.pack("num_retry_tasks");
    pk.pack(stats.num_retry_tasks_);
    pk.pack("suspend_period_us");
    pk.pack(stats.suspend_period_us_);
    pk.pack("num_tasks_processed");
    pk.pack(stats.num_tasks_processed_);
    pk.pack("load");
    pk.pack(stats.load_);
  }

  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
}

void Runtime::MonitorContainerStats(clio::run::shared_ptr<MonitorTask> &task) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (!pool_manager) {
    task->SetReturnCode(1);
    return;
  }

  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);

  // One entry per REAL container hosted on this node (issue #994): the model
  // is per container, so each entry reports exactly the weights that container
  // schedules with. The static container owns no learned state and a pool with
  // no container on this node contributes nothing.
  struct Entry {
    PoolId pool_id_;
    std::string pool_name_;
    std::string chimod_name_;
    ContainerHold container_;
  };
  std::vector<Entry> entries;
  for (const auto &pid : pool_manager->GetAllPoolIds()) {
    const auto *info = pool_manager->GetPoolInfo(pid);
    if (!info) continue;
    std::string pool_name = info->pool_name_;
    std::string chimod_name = info->chimod_name_;
    for (const auto &dc : pool_manager->GetLocalContainers(pid)) {
      ContainerHold container = dc.get();
      if (!container) continue;
      entries.push_back(Entry{pid, pool_name, chimod_name, container});
    }
  }

  pk.pack_array(entries.size());
  for (const auto &entry : entries) {
    ContainerHold container = entry.container_;

    pk.pack_map(6);

    pk.pack("pool_id");
    pk.pack(entry.pool_id_.ToString());

    pk.pack("pool_name");
    pk.pack(entry.pool_name_);

    pk.pack("chimod_name");
    pk.pack(entry.chimod_name_);

    pk.pack("container_id");
    pk.pack(container->container_id_);

    // Model data: array of per-method entries
    const auto &model = container->GetMethodModel();
    const auto &mape = container->GetMethodMapeVec();
    const auto &model_wall = container->GetMethodModelWall();
    const auto &mape_wall = container->GetMethodMapeWallVec();
    const auto &names = container->GetMethodNames();

    pk.pack("methods");
    pk.pack_array(model.size());
    for (size_t i = 0; i < model.size(); ++i) {
      pk.pack_map(6);
      pk.pack("id");
      pk.pack(static_cast<uint32_t>(i));
      pk.pack("name");
      pk.pack(i < names.size() ? names[i] : std::string());
      pk.pack("coefficient");
      pk.pack(model[i]);
      pk.pack("mape");
      pk.pack(i < mape.size() ? mape[i] : 0.0f);
      pk.pack("wall_coefficient");
      pk.pack(i < model_wall.size() ? model_wall[i] : 0.0f);
      pk.pack("wall_mape");
      pk.pack(i < mape_wall.size() ? mape_wall[i] : 0.0f);
    }

    pk.pack("learning_rate");
    pk.pack(container->GetLearningRate());
  }

  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
}

clio::run::TaskResume Runtime::MonitorPoolStats(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Parse pool_stats://PoolId:PoolQuery:selector
  // Format: pool_stats://<major.minor>:<routing_mode[:params...]>:<selector>
  std::string uri_body = task->query_.substr(13);  // skip "pool_stats://"

  // 1. Extract PoolId (everything before first ':')
  size_t first_colon = uri_body.find(':');
  if (first_colon == std::string::npos) {
    task->SetReturnCode(2);
    HLOG(kError, "Monitor(pool_stats): missing ':' after PoolId in '{}'",
         task->query_);
    CLIO_CO_RETURN;
  }
  std::string pool_id_str = uri_body.substr(0, first_colon);
  clio::run::PoolId target_pool_id;
  try {
    target_pool_id = clio::run::PoolId::FromString(pool_id_str);
  } catch (const std::exception &e) {
    task->SetReturnCode(2);
    HLOG(kError, "Monitor(pool_stats): invalid PoolId '{}': {}", pool_id_str,
         e.what());
    CLIO_CO_RETURN;
  }

  // 2. Token-based parse of routing mode and its parameters
  //    Tokens after PoolId: routing_mode[:extra1[:extra2]]:selector
  //    local/broadcast/dynamic = 0 extra tokens
  //    direct_id/direct_hash/physical = 1 extra token
  //    range = 2 extra tokens
  std::string remainder = uri_body.substr(first_colon + 1);
  size_t colon_pos = remainder.find(':');
  std::string routing_token = (colon_pos != std::string::npos)
                                  ? remainder.substr(0, colon_pos)
                                  : remainder;
  // Lowercase for comparison
  std::string routing_lower = routing_token;
  std::transform(routing_lower.begin(), routing_lower.end(),
                 routing_lower.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  // Determine how many extra colon-separated tokens the mode consumes
  int extra_tokens = 0;
  if (routing_lower == "direct_id" || routing_lower == "direct_hash" ||
      routing_lower == "physical") {
    extra_tokens = 1;
  } else if (routing_lower == "range") {
    extra_tokens = 2;
  }

  // Consume routing_token + extra tokens to build PoolQuery string
  std::string pool_query_str = routing_token;
  size_t parse_pos =
      (colon_pos != std::string::npos) ? colon_pos + 1 : remainder.size();
  for (int i = 0; i < extra_tokens; ++i) {
    if (parse_pos >= remainder.size()) {
      task->SetReturnCode(2);
      HLOG(kError,
           "Monitor(pool_stats): not enough tokens for routing mode '{}' "
           "in '{}'",
           routing_token, task->query_);
      CLIO_CO_RETURN;
    }
    size_t next_colon = remainder.find(':', parse_pos);
    std::string token =
        (next_colon != std::string::npos)
            ? remainder.substr(parse_pos, next_colon - parse_pos)
            : remainder.substr(parse_pos);
    pool_query_str += ":" + token;
    parse_pos =
        (next_colon != std::string::npos) ? next_colon + 1 : remainder.size();
  }

  // Everything remaining is the selector
  std::string selector;
  if (parse_pos < remainder.size()) {
    selector = remainder.substr(parse_pos);
  }

  // 3. Build PoolQuery from string
  clio::run::PoolQuery target_pool_query;
  try {
    target_pool_query = clio::run::PoolQuery::FromString(pool_query_str);
  } catch (const std::exception &e) {
    task->SetReturnCode(2);
    HLOG(kError, "Monitor(pool_stats): invalid PoolQuery '{}': {}",
         pool_query_str, e.what());
    CLIO_CO_RETURN;
  }

  // 4. Verify the target pool exists
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto container = pool_manager->GetStaticContainer(target_pool_id).get();
  if (!container) {
    task->SetReturnCode(3);
    HLOG(kError, "Monitor(pool_stats): pool {} not found", target_pool_id);
    CLIO_CO_RETURN;
  }

  // 5. Create sub-MonitorTask targeting the pool and dispatch it
  auto *ipc_manager = CLIO_IPC;
  auto sub_task = ipc_manager->NewTask<MonitorTask>(
      clio::run::CreateTaskId(), target_pool_id, target_pool_query, selector);
  clio::run::Future<MonitorTask> sub_future = ipc_manager->Send(sub_task);
  CLIO_CO_AWAIT(sub_future);

  // 6. Copy results from sub-task into this task
  if (sub_future->GetReturnCode() != 0) {
    task->SetReturnCode(sub_future->GetReturnCode());
    HLOG(kError, "Monitor(pool_stats): sub-task failed with rc={}",
         sub_future->GetReturnCode());
  } else {
    task->results_ = sub_future->results_;
    task->SetReturnCode(0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::MonitorStats(clio::run::shared_ptr<MonitorTask> &task) {
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);
  pk.pack_map(6);
  pk.pack("pools_destroyed");
  pk.pack(static_cast<clio::run::u64>(pools_destroyed_));
  pk.pack("unplugs");
  pk.pack(unplugs_.load());
  pk.pack("unplug_blobs_flushed");
  pk.pack(unplug_blobs_flushed_.load());
  pk.pack("unplug_bytes_flushed");
  pk.pack(unplug_bytes_flushed_.load());
  pk.pack("unplug_flush_failures");
  pk.pack(unplug_flush_failures_.load());
  pk.pack("redirects_installed");
  pk.pack(redirects_installed_.load());
  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
}

void Runtime::MonitorPoolIdOf(clio::run::shared_ptr<MonitorTask> &task) {
  const std::string kPrefix = "pool_id_of://";
  const std::string pool_name = task->query_.substr(kPrefix.size());
  auto *pool_manager = CLIO_POOL_MANAGER;
  clio::run::PoolId found = pool_manager->FindPoolByName(pool_name);
  // Empty string (not an error) when no pool on this node has that name.
  const std::string text = found.IsNull() ? std::string() : found.ToString();
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);
  pk.pack(text);
  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
}

void Runtime::MonitorSystemStats(clio::run::shared_ptr<MonitorTask> &task) {
  // system_stats or system_stats:<min_event_id>
  uint64_t min_event_id = 0;
  if (task->query_.size() > 13 && task->query_[12] == ':') {
    try {
      min_event_id = std::stoull(task->query_.substr(13));
    } catch (...) {
      // ignore parse errors, default to 0
    }
  }

  if (!system_stats_ring_) {
    task->SetReturnCode(1);
    return;
  }

  clio::run::u64 head = system_stats_ring_->GetHead();
  clio::run::u64 tail = system_stats_ring_->GetTail();
  clio::run::u64 start = (min_event_id > head) ? min_event_id : head;

  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);

  // Count entries first
  uint64_t count = (tail > start) ? (tail - start) : 0;
  pk.pack_array(static_cast<uint32_t>(count));

  for (clio::run::u64 idx = start; idx < tail; ++idx) {
    SystemStats s;
    if (system_stats_ring_->Peek(idx, s)) {
      pk.pack_map(16);
      pk.pack("event_id");
      pk.pack(idx);
      pk.pack("timestamp_ns");
      pk.pack(s.timestamp_ns_);
      pk.pack("wall_time_ns");
      pk.pack(s.wall_time_ns_);
      pk.pack("ram_total_bytes");
      pk.pack(s.ram_total_bytes_);
      pk.pack("ram_available_bytes");
      pk.pack(s.ram_available_bytes_);
      pk.pack("ram_usage_pct");
      pk.pack(s.ram_usage_pct_);
      pk.pack("cpu_usage_pct");
      pk.pack(s.cpu_usage_pct_);
      pk.pack("gpu_count");
      pk.pack(s.gpu_count_);
      pk.pack("gpu_usage_pct");
      pk.pack(s.gpu_usage_pct_);
      pk.pack("hbm_usage_pct");
      pk.pack(s.hbm_usage_pct_);
      pk.pack("hbm_used_bytes");
      pk.pack(s.hbm_used_bytes_);
      pk.pack("hbm_total_bytes");
      pk.pack(s.hbm_total_bytes_);
      pk.pack("hostname");
      pk.pack(CLIO_IPC->GetCurrentHostname());
      pk.pack("ip_address");
      pk.pack(CLIO_IPC->GetThisHost().ip_address);
      pk.pack("node_id");
      pk.pack(CLIO_IPC->GetNodeId());
      pk.pack("is_leader");
      pk.pack(CLIO_IPC->IsLeader());
    } else {
      pk.pack_map(0);
    }
  }

  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
}

void Runtime::MonitorGetHostInfo(clio::run::shared_ptr<MonitorTask> &task) {
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);
  pk.pack_map(3);
  pk.pack("hostname");
  pk.pack(CLIO_IPC->GetCurrentHostname());
  pk.pack("ip_address");
  pk.pack(CLIO_IPC->GetThisHost().ip_address);
  pk.pack("node_id");
  pk.pack(CLIO_IPC->GetNodeId());
  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
}

namespace {
/** Whether a dashboard bind address serves this machine only. */
bool IsLoopbackVizBind(const std::string &addr) {
  return addr == "localhost" || addr == "::1" || addr.rfind("127.", 0) == 0;
}
}  // namespace

void Runtime::MonitorViz(clio::run::shared_ptr<MonitorTask> &task) {
  const std::string &query = task->query_;
  std::string action = query;
  std::string args;
  if (size_t q = query.find('?'); q != std::string::npos) {
    action = query.substr(0, q);
    args = query.substr(q + 1);
  }

  std::string error;
  auto *viz = CLIO_VIZ;
  auto *config = CLIO_CONFIG_MANAGER;
  if (!viz || !config) {
    error = "viz server not available in this runtime";
  } else if (action == "viz_status") {
    // report only
  } else if (action == "viz_stop") {
    if (viz->IsRunning()) {
      // Bounded by VizServer's stop budget (3 s default), so this worker is
      // never parked on a wedged HTTP handler for long.
      viz->Stop();
      HLOG(kInfo, "Viz: dashboard stopped by request (clio-run viz stop)");
    }
    config->SetVizEnabled(false);
  } else if (action == "viz_start") {
    if (!viz->IsRunning()) {
      // Optional endpoint overrides: "bind=<addr>&port=<n>". Applied only
      // if every argument is valid.
      std::string bind;
      bool has_port = false;
      clio::run::u32 port = 0;
      size_t pos = 0;
      while (error.empty() && pos < args.size()) {
        size_t amp = args.find('&', pos);
        std::string kv = args.substr(
            pos, amp == std::string::npos ? std::string::npos : amp - pos);
        pos = amp == std::string::npos ? args.size() : amp + 1;
        size_t eq = kv.find('=');
        std::string key = kv.substr(0, eq);
        std::string val =
            eq == std::string::npos ? std::string() : kv.substr(eq + 1);
        if (key == "bind" && !val.empty()) {
          // The query may keep the dashboard on loopback or use the address
          // the runtime's configuration names. Serving it anywhere else is
          // the operator's choice (viz: bind, CLIO_VIZ_BIND or --viz-bind),
          // since the dashboard's routes include pool compose and destroy.
          if (IsLoopbackVizBind(val) ||
              val == config->GetConfiguredVizBindAddr()) {
            bind = val;
          } else {
            error = "bind '" + val + "' is not loopback or the configured " +
                    "dashboard address (" + config->GetConfiguredVizBindAddr() +
                    "); set viz: bind or CLIO_VIZ_BIND in the runtime's " +
                    "configuration to serve the dashboard there";
          }
        } else if (key == "port") {
          char *end = nullptr;
          unsigned long n = std::strtoul(val.c_str(), &end, 10);
          if (val.empty() || *end != '\0' || n > 65535) {
            error = "invalid port '" + val + "'";
          } else {
            has_port = true;
            port = static_cast<clio::run::u32>(n);
          }
        } else if (!kv.empty()) {
          error = "unknown viz_start argument '" + kv + "'";
        }
      }
      if (error.empty()) {
        if (!bind.empty()) config->UseVizBindAddr(bind);
        if (has_port) config->SetVizPort(port);
      }
      if (error.empty()) {
        config->SetVizEnabled(true);
        if (!viz->Start()) {
          error = "dashboard failed to start on " + config->GetVizBindAddr() +
                  ":" + std::to_string(config->GetVizPort()) +
                  " (port in use, or no HTTP support in this build; see the "
                  "runtime log)";
        }
      }
    }
  } else {
    error = "unknown viz query '" + action + "'";
  }

  const bool running = viz && viz->IsRunning();
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);
  pk.pack_map(4);
  pk.pack("running");
  pk.pack(running);
  pk.pack("bind");
  pk.pack(running ? viz->GetBindAddr() : std::string());
  pk.pack("port");
  pk.pack(running ? viz->GetPort() : clio::run::u32(0));
  pk.pack("error");
  pk.pack(error);
  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
}

clio::run::TaskResume Runtime::AnnounceShutdown(
    clio::run::shared_ptr<AnnounceShutdownTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 dead_node_id = task->shutting_down_node_id_;
  auto *ipc_manager = CLIO_IPC;

  HLOG(kInfo, "Admin: Received shutdown announcement for node {}",
       dead_node_id);

  // Mark the node as dead immediately — skips the SWIM detection delay
  ipc_manager->SetDead(dead_node_id);
  ipc_manager->AllowStandIn(dead_node_id);  // it said so itself: no votes

  // If we are the new leader, trigger recovery for the departing node
  if (ipc_manager->IsLeader()) {
    CLIO_CO_AWAIT(TriggerRecovery(dead_node_id));
  }

  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MonitorBdevStats(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Collect stats from all bdev pools on this node
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *ipc_manager = CLIO_IPC;
  auto all_pool_ids = pool_manager->GetAllPoolIds();
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);

  // Collect bdev pool ids first
  std::vector<clio::run::PoolId> bdev_pools;
  for (const auto &pid : all_pool_ids) {
    const auto *info = pool_manager->GetPoolInfo(pid);
    if (info && (info->chimod_name_ == "clio_bdev" || info->chimod_name_ == "clio_bdev")) {
      bdev_pools.push_back(pid);
    }
  }

  pk.pack_array(static_cast<uint32_t>(bdev_pools.size()));

  for (size_t i = 0; i < bdev_pools.size(); ++i) {
    const auto &pid = bdev_pools[i];
    const auto *info = pool_manager->GetPoolInfo(pid);
    // Create sub-MonitorTask targeting this bdev pool (local routing)
    clio::run::PoolQuery bdev_query;  // default = Local routing
    auto sub_task = ipc_manager->NewTask<MonitorTask>(clio::run::CreateTaskId(), pid,
                                                      bdev_query, "stats");
    clio::run::Future<MonitorTask> sub_future = ipc_manager->Send(sub_task);
    CLIO_CO_AWAIT(sub_future);

    if (sub_future->GetReturnCode() == 0 && !sub_future->results_.empty()) {
      // Wrap bdev stats with pool_id metadata
      const auto &bdev_result = sub_future->results_.begin()->second;
      pk.pack_map(2);
      pk.pack("pool_id");
      pk.pack(pid.ToString());
      pk.pack("stats");
      pk.pack_raw_msgpack(bdev_result);
    } else {
      // Pack an empty entry on failure
      pk.pack_map(2);
      pk.pack("pool_id");
      pk.pack(info ? info->pool_name_ : "unknown");
      pk.pack("stats");
      pk.pack_nil();
    }
  }

  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SubmitBatch(clio::run::shared_ptr<SubmitBatchTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kInfo, "Admin: Executing SubmitBatch task with {} tasks",
       task->task_infos_.size());

  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;

  // Initialize output values
  task->tasks_completed_ = 0;
  task->error_message_ = "";

  // If no tasks to submit
  if (task->task_infos_.empty()) {
    task->SetReturnCode(0);
    HLOG(kInfo, "SubmitBatch: No tasks to submit");
    CLIO_CO_RETURN;
  }

  // Create DefaultLoadArchive from the serialized data
  clio::run::priv::vector<char> load_buf(CLIO_PRIV_ALLOC);
  load_buf.reserve(task->serialized_data_.size());
  for (size_t i = 0; i < task->serialized_data_.size(); ++i) {
    load_buf.push_back(task->serialized_data_[i]);
  }
  clio::run::DefaultLoadArchive archive(load_buf);

  // Process tasks in batches of 32
  constexpr size_t kMaxParallelTasks = 32;
  std::vector<clio::run::Future<clio::run::Task>> pending_futures;
  pending_futures.reserve(kMaxParallelTasks);

  size_t task_idx = 0;
  size_t total_tasks = task->task_infos_.size();

  while (task_idx < total_tasks) {
    // Submit up to kMaxParallelTasks tasks
    pending_futures.clear();

    for (size_t i = 0; i < kMaxParallelTasks && task_idx < total_tasks;
         ++i, ++task_idx) {
      const clio::run::LocalTaskInfo &task_info = task->task_infos_[task_idx];

      // Get the container for this task's pool
      auto container =
          pool_manager->GetStaticContainer(task_info.pool_id_).get();
      if (!container) {
        HLOG(kError, "SubmitBatch: Container not found for pool_id {}",
             task_info.pool_id_);
        continue;
      }

      // Deserialize and allocate the task
      clio::run::shared_ptr<clio::run::Task> sub_task_ptr =
          container->LocalAllocLoadTask(task_info.method_id_, archive);

      if (sub_task_ptr.IsNull()) {
        HLOG(kError, "SubmitBatch: Failed to load task at index {}", task_idx);
        continue;
      }

      // Submit task and collect future
      clio::run::Future<clio::run::Task> future = ipc_manager->Send(sub_task_ptr);
      pending_futures.push_back(std::move(future));
    }

    // CLIO_CO_AWAIT all pending futures in this batch
    for (auto &future : pending_futures) {
      CLIO_CO_AWAIT(future);
      task->tasks_completed_++;
    }

    HLOG(kDebug, "SubmitBatch: Completed batch, total completed: {}",
         task->tasks_completed_);
  }

  task->SetReturnCode(0);
  HLOG(kInfo, "SubmitBatch: Completed {} of {} tasks", task->tasks_completed_,
       total_tasks);

  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RegisterMemory(clio::run::shared_ptr<RegisterMemoryTask> &task) {
  CLIO_TASK_BODY_BEGIN
  auto *ipc_manager = CLIO_IPC;
  MemoryType mem_type = static_cast<MemoryType>(task->memory_type_);

  switch (mem_type) {
    case MemoryType::kCpuMemory: {
      // Existing path: POSIX shared memory registration
      ctp::ipc::AllocatorId alloc_id(task->alloc_major_, task->alloc_minor_);
      HLOG(kInfo, "Admin::RegisterMemory: Registering CPU alloc_id ({}.{})",
           alloc_id.major_, alloc_id.minor_);
      task->success_ = ipc_manager->RegisterMemory(alloc_id);
      break;
    }
    case MemoryType::kPinnedHostMemory:
    case MemoryType::kGpuDeviceMemory:
    case MemoryType::kManagedUvm: {
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
      auto *gpu_ipc = ipc_manager->GetGpuIpcManager();
      if (!gpu_ipc) {
        HLOG(kError, "Admin::RegisterMemory: gpu_ipc_ not initialized");
        task->success_ = false;
        break;
      }
      clio::run::gpu::IpcManager::ClientBackend b;
      b.alloc_id = ctp::ipc::AllocatorId(task->alloc_major_, task->alloc_minor_);
      b.gpu_id = task->gpu_id_;
      b.capacity = task->data_capacity_;
      switch (mem_type) {
        case MemoryType::kPinnedHostMemory:
          b.kind = clio::run::gpu::IpcManager::MemKind::kPinnedHost;
          // The client passes the host pointer in ipc_handle_bytes_[0..7] for
          // pinned host (no IPC handle needed — same address space).
          memcpy(&b.host_view, task->ipc_handle_bytes_, sizeof(char *));
          b.device_ptr = b.host_view;  // pinned host is device-accessible
          break;
        case MemoryType::kManagedUvm:
          b.kind = clio::run::gpu::IpcManager::MemKind::kManagedUvm;
          memcpy(&b.host_view, task->ipc_handle_bytes_, sizeof(char *));
          b.device_ptr = b.host_view;
          break;
        case MemoryType::kGpuDeviceMemory:
          b.kind = clio::run::gpu::IpcManager::MemKind::kDeviceMem;
          // ipc_handle_bytes_ holds a cudaIpcMemHandle_t — opening it on the
          // runtime side is left as a follow-up; for now we record the
          // handle bytes verbatim and rely on the worker pop path to copy
          // POD bytes via cudaMemcpy through a runtime-side cudaIpcOpenMemHandle.
          b.host_view = nullptr;
          memcpy(&b.device_ptr, task->ipc_handle_bytes_, sizeof(char *));
          break;
        default: break;
      }
      HLOG(kInfo, "Admin::RegisterMemory: kind={} alloc_id=({}.{}) gpu_id={} "
           "capacity={}", static_cast<int>(b.kind), b.alloc_id.major_,
           b.alloc_id.minor_, b.gpu_id, b.capacity);
      task->success_ = gpu_ipc->RegisterClientBackend(b);
#else
      HLOG(kError, "Admin::RegisterMemory: GPU support not compiled in");
      task->success_ = false;
#endif
      break;
    }
    default:
      HLOG(kError, "Admin::RegisterMemory: Unknown memory type {}", task->memory_type_);
      task->success_ = false;
      break;
  }

  task->SetReturnCode(task->success_ ? 0 : 1);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RestartContainers(
    clio::run::shared_ptr<RestartContainersTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "Admin: Executing RestartContainers task");

  task->containers_restarted_ = 0;
  task->error_message_ = "";

  try {
    // The restart registry is this node's pool log (PoolManager): every
    // durable pool, compose `restart: true` or API-created with
    // SetPersistent. Re-create the ones missing here; pools already live
    // (e.g. recovered at server init) still count.
    auto *pool_manager = CLIO_POOL_MANAGER;
    const auto pools = pool_manager->LoadPoolLog();
    pool_manager->SetReplayingPools(true);
    for (const auto &e : pools) {
      if (!pool_manager->FindPoolByName(e.pool_name).IsNull()) {
        task->containers_restarted_++;
        continue;
      }
      HLOG(kInfo, "Admin: Restarting pool {} (module: {})", e.pool_name,
           e.chimod_name);
      auto future = client_.AsyncRecreatePool(e);
      CLIO_CO_AWAIT(future);
      const clio::run::u32 rc = future->GetReturnCode();
      if (rc != 0) {
        HLOG(kError, "Admin: Failed to restart pool {}: rc={}", e.pool_name,
             rc);
        continue;
      }
      task->containers_restarted_++;
    }
    pool_manager->SetReplayingPools(false);

    task->SetReturnCode(0);
    HLOG(kInfo, "Admin: RestartContainers completed, {} containers restarted",
         task->containers_restarted_);
  } catch (const std::exception &e) {
    task->return_code_ = 99;
    std::string error_msg =
        std::string("Exception during RestartContainers: ") + e.what();
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, error_msg);
    HLOG(kError, "Admin: RestartContainers failed: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListContainers(
    clio::run::shared_ptr<ListContainersTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "Admin: Executing ListContainers task");

  task->pool_names_.clear();
  task->pool_ids_.clear();

  auto *pool_manager = CLIO_POOL_MANAGER;
  for (const auto &pool_id : pool_manager->GetAllPoolIds()) {
    const auto *info = pool_manager->GetPoolInfo(pool_id);
    if (info == nullptr || !info->is_active_) {
      continue;
    }
    task->pool_names_.push_back(info->pool_name_);
    task->pool_ids_.push_back(pool_id.ToString());
  }

  task->SetReturnCode(0);
  HLOG(kDebug, "Admin: ListContainers found {} active pools",
       task->pool_names_.size());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RegisterFederation(
    clio::run::shared_ptr<RegisterFederationTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::FederationInfo info;
  info.id = task->fed_id_;
  info.name = task->fed_name_.str();
  info.addr = task->fed_addr_.str();
  info.port = task->fed_port_;
  clio::run::FederationInfo stored, before;
  std::string err;
  const bool existed =
      task->upsert_ != 0 && CLIO_IPC->GetFederationByName(info.name, &before);
  const int rc = task->upsert_ != 0
                     ? CLIO_IPC->ApplyFederation(info, &stored, &err)
                     : CLIO_IPC->RegisterFederation(info, &stored, &err);
  if (rc != 0) {
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, err);
    task->SetReturnCode(1);
  } else {
    if (existed &&
        (before.addr != stored.addr || before.port != stored.port)) {
      // Moved: a new peer, as for an edit.
      CLIO_IPC->GetRun2Run()->ResetFederationLink(stored.id);
    }
    task->out_id_ = stored.id;
    task->out_addr_ = clio::run::priv::string(CTP_MALLOC, stored.addr);
    task->out_port_ = stored.port;
    task->SetReturnCode(0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::EditFederation(
    clio::run::shared_ptr<EditFederationTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::FederationInfo stored;
  std::string err;
  if (CLIO_IPC->EditFederation(task->fed_name_.str(), task->new_addr_.str(),
                               task->new_port_, &stored, &err) != 0) {
    task->error_message_ = clio::run::priv::string(CTP_MALLOC, err);
    task->SetReturnCode(1);
  } else {
    // A new address is a new peer: forget the old one's liveness verdict
    // and incarnation.
    CLIO_IPC->GetRun2Run()->ResetFederationLink(stored.id);
    task->out_id_ = stored.id;
    task->out_addr_ = clio::run::priv::string(CTP_MALLOC, stored.addr);
    task->out_port_ = stored.port;
    task->SetReturnCode(0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListFederations(
    clio::run::shared_ptr<ListFederationsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->fed_ids_.clear();
  task->fed_names_.clear();
  task->fed_addrs_.clear();
  task->fed_ports_.clear();
  task->fed_alive_.clear();
  for (const auto &fed : CLIO_IPC->ListFederations()) {
    task->fed_ids_.push_back(fed.id);
    task->fed_names_.push_back(fed.name);
    task->fed_addrs_.push_back(fed.addr);
    task->fed_ports_.push_back(fed.port);
    task->fed_alive_.push_back(
        CLIO_IPC->GetRun2Run()->IsFederationDead(fed.id) ? 0 : 1);
  }
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/**
 * The client library beside a module's runtime library: the build and the
 * install put lib<name>_client next to lib<name>_runtime.
 * @param runtime_lib absolute path of the runtime library
 * @return the client library's path, or empty if there is none
 */
std::string ClientLibOf(const std::string &runtime_lib) {
  namespace fs = std::filesystem;
  static constexpr char kRuntimeSuffix[] = "_runtime";
  const fs::path p(runtime_lib);
  std::string stem = p.stem().string();
  const size_t n = sizeof(kRuntimeSuffix) - 1;
  if (stem.size() <= n || stem.compare(stem.size() - n, n, kRuntimeSuffix)) {
    return std::string();
  }
  stem.replace(stem.size() - n, n, "_client");
  const fs::path client = p.parent_path() / (stem + p.extension().string());
  std::error_code ec;
  return fs::exists(client, ec) ? client.string() : std::string();
}
}  // namespace

clio::run::TaskResume Runtime::GetPoolModule(
    clio::run::shared_ptr<GetPoolModuleTask> &task) {
  CLIO_TASK_BODY_BEGIN
  auto *pool_manager = CLIO_POOL_MANAGER;
  const std::string name = task->pool_name_.str();
  unsigned major = 0, minor = 0;
  char tail = 0;
  clio::run::PoolId id =
      std::sscanf(name.c_str(), "%u.%u%c", &major, &minor, &tail) == 2
          ? clio::run::PoolId(major, minor)
          : pool_manager->FindPoolByName(name);
  const auto *info = id.IsNull() ? nullptr : pool_manager->GetPoolInfo(id);
  if (info == nullptr || !info->is_active_) {
    HLOG(kDebug, "Admin: GetPoolModule: no pool '{}'", name);
    task->SetReturnCode(ENOENT);
    CLIO_CO_RETURN;
  }
  const std::string lib =
      ClientLibOf(CLIO_MODULE_MANAGER->GetChiModLibPath(info->chimod_name_));
  task->found_pool_id_ = id;
  task->chimod_name_ = clio::run::priv::string(CTP_MALLOC, info->chimod_name_);
  task->client_lib_path_ = clio::run::priv::string(CTP_MALLOC, lib);
  task->SetReturnCode(lib.empty() ? ENOENT : 0);
  HLOG(kDebug, "Admin: GetPoolModule '{}' -> {} ({}) client '{}'", name,
       id.ToString(), info->chimod_name_, lib);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AddNode(clio::run::shared_ptr<AddNodeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kInfo, "Admin: Executing AddNode for {}:{}", task->new_node_ip_.str(),
       task->new_node_port_);

  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;

  // Add the new node to the IpcManager's hostfile
  clio::run::u64 new_node_id =
      ipc_manager->AddNode(task->new_node_ip_.str(), task->new_node_port_);
  task->new_node_id_ = new_node_id;

  // Notify all containers about the new node
  clio::run::Host new_host(task->new_node_ip_.str(), new_node_id);
  std::vector<clio::run::PoolId> pool_ids = pool_manager->GetAllPoolIds();
  for (const auto &pool_id : pool_ids) {
    clio::run::ContainerHold container =
        pool_manager->GetContainer(pool_id, clio::run::kInvalidContainerId)
            .get();
    if (container) {
      container->Expand(new_host);
    }
  }

  HLOG(kInfo, "Admin: AddNode complete, assigned node_id={}", new_node_id);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WreapDeadIpcs(clio::run::shared_ptr<WreapDeadIpcsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  auto *ipc_manager = CLIO_IPC;

  // Reap shared memory from dead (or zombie) client processes. Disabled earlier because
  // reaping was not safe (7c37a1bed); it now skips any client that still has
  // tasks in flight or was active within runtime.client_reap_grace_s, which
  // also disables it when set to 0 (#1192).
  task->reaped_count_ = ipc_manager->WreapDeadIpcs();

  // Mark whether we did work (for periodic task efficiency tracking)
  if (task->reaped_count_ > 0) {
    cur_task->SetDidWork(true);
    HLOG(kInfo, "Admin: WreapDeadIpcs reaped {} shared memory segments",
         task->reaped_count_);
  } else {
    cur_task->SetDidWork(false);
  }

  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ChangeAddressTable(
    clio::run::shared_ptr<ChangeAddressTableTask> &task) {
  CLIO_TASK_BODY_BEGIN
  auto *pool_manager = CLIO_POOL_MANAGER;

  clio::run::PoolId target_pool_id = task->target_pool_id_;
  clio::run::ContainerId container_id = task->container_id_;
  clio::run::u32 new_node_id = task->new_node_id_;

  // Get old node for WAL
  clio::run::u32 old_node_id =
      pool_manager->GetContainerNodeId(target_pool_id, container_id);

  // Write WAL entry before applying change
  pool_manager->WriteAddressTableWAL(target_pool_id, container_id, old_node_id,
                                     new_node_id);

  // Update the address table mapping
  if (pool_manager->UpdateContainerNodeMapping(target_pool_id, container_id,
                                               new_node_id)) {
    HLOG(kInfo, "Admin: ChangeAddressTable pool {} container {} -> node {}",
         target_pool_id, container_id, new_node_id);
    task->SetReturnCode(0);
  } else {
    task->error_message_ = clio::run::priv::string(
        CTP_MALLOC, "Failed to update container node mapping");
    task->SetReturnCode(1);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MigrateContainers(
    clio::run::shared_ptr<MigrateContainersTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kInfo, "Admin: Executing MigrateContainers task");

  auto *pool_manager = CLIO_POOL_MANAGER;
  task->num_migrated_ = 0;
  task->error_message_ = "";

  // Deserialize migrations from binary
  std::string data = task->migrations_json_.str();
  std::vector<clio::run::MigrateInfo> migrations;
  {
    std::vector<char> buf(data.begin(), data.end());
    ctp::ipc::GlobalDeserialize<std::vector<char>> ar(buf);
    ar(migrations);
  }

  bool any_failed = false;
  for (const auto &info : migrations) {
    // Look up source node
    clio::run::u32 src_node =
        pool_manager->GetContainerNodeId(info.pool_id_, info.container_id_);

    // Only the node that hosts a container can migrate it. GetContainer below
    // falls back to this node's own container of the pool, so without this
    // check a request for a container hosted elsewhere migrated the wrong
    // container and reported success (issue #1179).
    if (!pool_manager->HasContainer(info.pool_id_, info.container_id_)) {
      std::string err = "container " + std::to_string(info.container_id_) +
                        " of pool " + info.pool_id_.ToString() +
                        " is not hosted on node " +
                        std::to_string(CLIO_IPC->GetNodeId()) +
                        " (address table: node " + std::to_string(src_node) +
                        "); run the migration on the node that hosts it";
      HLOG(kError, "Admin: MigrateContainers: {}", err);
      task->error_message_ = clio::run::priv::string(CTP_MALLOC, err);
      any_failed = true;
      continue;
    }

    // Plug the container to stop new tasks and wait for work to complete
    pool_manager->PlugContainer(info.pool_id_, info.container_id_);

    // Migrate the specific container on this node. DynamicContainer::Migrate
    // takes the write side of the slot lock, so the container-level state move
    // is serialized against any task still executing against it.
    clio::run::DynamicContainer dc =
        pool_manager->GetContainer(info.pool_id_, info.container_id_);
    if (dc) {
      CLIO_CO_AWAIT(dc.Migrate(info.dest_));
    }

    // Broadcast ChangeAddressTable to all nodes
    auto change_task = client_.AsyncChangeAddressTable(
        clio::run::PoolQuery::Broadcast(), info.pool_id_, info.container_id_,
        info.dest_);
    CLIO_CO_AWAIT(change_task);

    if (change_task->GetReturnCode() != 0) {
      HLOG(kError,
           "Admin: Failed to change address table for pool {} container {}",
           info.pool_id_, info.container_id_);
      continue;
    }

    // Unregister the container on source node so HasContainer() returns false.
    // This causes ResolveDirectHashQuery to fall through to address_map_
    // lookup. Note: UnregisterContainer preserves static_container_ for
    // deserialization.
    pool_manager->UnregisterContainer(info.pool_id_, info.container_id_);

    task->num_migrated_++;
    HLOG(kInfo, "Admin: Migrated pool {} container {} from node {} to node {}",
         info.pool_id_, info.container_id_, src_node, info.dest_);
  }

  task->SetReturnCode(any_failed ? 1 : 0);
  HLOG(kInfo, "Admin: MigrateContainers completed, {} migrated",
       task->num_migrated_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}


clio::run::TaskResume Runtime::Heartbeat(clio::run::shared_ptr<HeartbeatTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  task->SetReturnCode(0);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::QueryTaskProgress(
    clio::run::shared_ptr<QueryTaskProgressTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  // Answer from run2run's recv_map_: kRunning (1) if this node still holds the
  // queried replica task, kGone (0) otherwise (never received / already
  // responded / dropped by a restart). Issue #628.
  if (task->query_net_key_ == kDeadReprobeKey) {
    // Rejoin notice: the prober holds this node dead, so it may have failed
    // our homes over to a stand-in that changed them. Cached home state is
    // suspect; the filesystem reloads it (see IpcManager::HeldDeadSeq).
    // Honored only once at least half the peers sent one recently: only a
    // majority fails a node over (failover-quorum). A single cut-off node
    // holds every peer dead and re-probes them all; acting on its notices
    // alone made healthy majority nodes drop and reload home directory
    // blocks, and the reload lost recent entries (safe_partition_during_
    // writes). A sender-side majority check raced the heal.
    CLIO_IPC->NoteRejoinNotice();
    const auto now = std::chrono::steady_clock::now();
    const clio::run::u64 sender = task->pool_query_.GetReturnNode();
    std::lock_guard<std::mutex> g(held_dead_mu_);
    held_dead_by_[sender] = now;
    for (auto it = held_dead_by_.begin(); it != held_dead_by_.end();) {
      it = now - it->second > std::chrono::seconds(60)
               ? held_dead_by_.erase(it)
               : std::next(it);
    }
    const size_t peers = CLIO_IPC->GetNodeIds().size() > 0
                             ? CLIO_IPC->GetNodeIds().size() - 1
                             : 0;
    if (peers > 0 && held_dead_by_.size() * 2 >= peers) {
      CLIO_IPC->NoteHeldDeadByPeer();
      held_dead_by_.clear();  // one reload per failover
    }
  }
  bool present = CLIO_IPC->GetRun2Run()->HasRecvTask(task->query_net_key_,
                                                     task->query_replica_id_);
  task->status_ = present ? 1u : 0u;
  task->SetReturnCode(0);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Record a liveness probe to node_id that returned an error, and mark the
 * node dead after kProbeFailuresToDeclareDead consecutive ones.
 *
 * A probe fails when the target does not answer within the probe's own net
 * timeout. One failure is inconclusive (the target may be busy); three in a
 * row, an interval apart, means the node is not there. Marking it dead lets
 * ScanSendMapTimeouts fail the tasks waiting on it instead of hanging.
 * @param node_id the probed node
 */
bool Runtime::SilentPastProbeWindow(clio::run::u64 node_id) {
  auto *ipc_manager = CLIO_IPC;
  if (ipc_manager->GetNodeState(node_id) == clio::run::NodeState::kDead) {
    return false;  // already held dead
  }
  const clio::run::u64 heard_ns = ipc_manager->NsSinceHeardFrom(node_id);
  if (heard_ns == ~0ull) return false;  // never heard: nothing to judge
  return heard_ns / 1e9 >= ProbeSilenceSec() &&
         ipc_manager->NsSincePong(node_id) / 1e9 >= ProbeSilenceSec();
}

void Runtime::NoteProbeFailure(clio::run::u64 node_id) {
  auto *ipc_manager = CLIO_IPC;
  if (ipc_manager->NsSincePong(node_id) / 1e9 < ProbeSilenceSec()) {
    // Answering pongs on the control channel: alive, just congested.
    probe_failures_.erase(node_id);
    return;
  }
  const clio::run::u32 failures = ++probe_failures_[node_id];
  if (failures < kProbeFailuresToDeclareDead) {
    HLOG(kWarning,
         "[TaskProgress] node {} did not answer a liveness probe ({}/{})",
         node_id, failures, kProbeFailuresToDeclareDead);
    return;
  }
  if (!ipc_manager->TakeoverSettled(node_id)) {
    awaiting_votes_.insert(node_id);  // JudgeAwaitingVotes declares it
    return;
  }
  HLOG(kError,
       "[TaskProgress] node {} failed {} consecutive liveness probes; marking "
       "it dead so the tasks waiting on it can fail",
       node_id, failures);
  probe_failures_.erase(node_id);
  ipc_manager->SetDead(node_id);
}

void Runtime::JudgeAwaitingVotes() {
  auto *ipc_manager = CLIO_IPC;
  for (auto it = awaiting_votes_.begin(); it != awaiting_votes_.end();) {
    const clio::run::u64 node = *it;
    const bool answers =
        ipc_manager->NsSincePong(node) / 1e9 < ProbeSilenceSec();
    if (!answers && !ipc_manager->TakeoverSettled(node)) {
      ++it;
      continue;
    }
    it = awaiting_votes_.erase(it);
    probe_failures_.erase(node);
    if (answers) continue;
    HLOG(kError, "[TaskProgress] node {} still answers no liveness probe; "
         "marking it dead ({})", node,
         ipc_manager->MayStandInFor(node)
             ? "the other nodes agree"
             : "for this node only: too few others miss it");
    ipc_manager->SetDead(node);
  }
}

// Origin-side periodic task-progress validity check (issue #628). Fire-and-poll:
// reap completed probes, then fire new ones for replicas outstanding beyond the
// configured interval. Never awaits, so the net-processing tick that drives the
// probes' own transmission is never blocked waiting on itself.
void Runtime::ScanTaskProgress() {
  const auto now = std::chrono::steady_clock::now();
  // A probe's silence only means something if THIS node was listening. When
  // our own scan ran late (this worker was stuck, or the whole node was
  // starved), every pending probe looks silent at once and the old code
  // declared every live peer dead in one sweep -- after which fail-fast turned
  // each remote operation into EIO. Re-arm instead of judging.
  const bool first = last_progress_scan_.time_since_epoch().count() == 0;
  const double gap_s =
      first ? 0.0
            : std::chrono::duration<double>(now - last_progress_scan_).count();
  last_progress_scan_ = now;
  const bool judge = gap_s < ProbeSilenceSec() / 2.0;
  if (!judge) {
    HLOG(kWarning,
         "[TaskProgress] this node's progress scan was delayed {} s; "
         "re-arming {} probes instead of judging their targets",
         static_cast<clio::run::u32>(gap_s), pending_progress_queries_.size());
  }
  ReapProgressProbes(now, judge);
  JudgeAwaitingVotes();
  const clio::run::u32 interval_ms =
      CLIO_CONFIG_MANAGER->GetTaskProgressIntervalMs();
  FireStuckProbes(interval_ms);
  if (interval_ms != 0) FireIdleProbes();
  ScanFederations(now, judge);
  CLIO_IPC->GetRun2Run()->ReportOldRecvTasks();
}

/**
 * Mark a federation dead and fail the tasks in flight to it.
 * @param run2run The runtime's run-to-run IPC layer.
 * @param fed_id The federation that stopped answering.
 * @param silent_s How long it has been silent (s), for the log.
 */
static void DeclareFederationDead(clio::run::IpcManagerRun2Run *run2run,
                                  clio::run::FederationId fed_id,
                                  double silent_s) {
  HLOG(kError,
       "[Federation] federation {} has not answered a liveness probe for {} s",
       fed_id, static_cast<clio::run::u32>(silent_s));
  run2run->SetFederationDead(fed_id, true);
  run2run->FailFederationInFlight(fed_id, clio::run::kFederationDeadRc);
}

void Runtime::ScanFederations(std::chrono::steady_clock::time_point now,
                              bool judge) {
  auto *ipc_manager = CLIO_IPC;
  auto *run2run = ipc_manager->GetRun2Run();
  const double silence_s = FederationSilenceSec();

  // Reap answered probes; judge silent ones.
  size_t keep = 0;
  for (size_t i = 0; i < pending_fed_probes_.size(); ++i) {
    PendingFederationProbe &pp = pending_fed_probes_[i];
    if (pp.future.IsComplete()) {
      // Only a successful answer proves life. A failed probe was completed
      // by a dead verdict or a send that could not go out; the next round
      // probes again.
      if (pp.future->GetReturnCode() == 0) {
        run2run->SetFederationDead(pp.fed_id, false);
      } else if (judge && !run2run->IsFederationDead(pp.fed_id)) {
        // A transport that reports a refused connection (plain sockets)
        // fails each probe at once instead of leaving it pending, so no
        // probe ever ages past the silence bound. The silence since the
        // federation was last heard from is the verdict then (one never
        // heard from is still coming up, not dead).
        const clio::run::u64 heard_ns =
            run2run->NsSinceFederationHeard(pp.fed_id);
        if (heard_ns != ~clio::run::u64(0) && heard_ns / 1e9 >= silence_s) {
          DeclareFederationDead(run2run, pp.fed_id, heard_ns / 1e9);
        }
      }
      continue;
    }
    if (!judge) {
      pp.fired_at = now;
    } else {
      const double silent_s =
          std::chrono::duration<double>(now - pp.fired_at).count();
      const double heard_s =
          run2run->NsSinceFederationHeard(pp.fed_id) / 1e9;
      if (silent_s >= silence_s && heard_s >= silence_s) {
        // Also completes this probe (and any earlier one stuck in a queue
        // to the dead peer), so the next round can probe again.
        DeclareFederationDead(run2run, pp.fed_id, silent_s);
      }
    }
    if (keep != i) pending_fed_probes_[keep] = std::move(pp);
    ++keep;
  }
  pending_fed_probes_.resize(keep);

  // Fire: one probe per federation every FederationProbeMs(), even while
  // earlier ones are unanswered. A probe in flight when the federation
  // crashed is lost with it; the next one reaches the restarted process
  // (the peer socket reconnects) and its answer carries the new incarnation,
  // so a restart is seen within a probe period instead of after the
  // silence. Capped so a dead federation does not pile them up.
  constexpr size_t kMaxProbesInFlight = 16;
  if (std::chrono::duration<double, std::milli>(now - last_fed_probe_round_)
          .count() < FederationProbeMs()) {
    return;
  }
  last_fed_probe_round_ = now;
  for (const auto &fed : ipc_manager->ListFederations()) {
    size_t in_flight = 0;
    for (const auto &pp : pending_fed_probes_) {
      if (pp.fed_id == fed.id) ++in_flight;
    }
    if (in_flight >= kMaxProbesInFlight) continue;
    PendingFederationProbe pp;
    pp.fed_id = fed.id;
    pp.future = client_.AsyncHeartbeat(clio::run::PoolQuery::Federated(fed.id));
    pp.fired_at = now;
    pending_fed_probes_.push_back(std::move(pp));
  }
}

bool Runtime::InNodeMinority() const {
  auto *ipc_manager = CLIO_IPC;
  const std::vector<clio::run::u64> nodes = ipc_manager->GetNodeIds();
  size_t alive = 0;
  for (clio::run::u64 id : nodes) {
    alive += ipc_manager->IsAlive(id) ? 1 : 0;
  }
  return alive * 2 < nodes.size();
}

void Runtime::ReapProgressProbes(std::chrono::steady_clock::time_point now,
                                 bool judge) {
  auto *ipc_manager = CLIO_IPC;
  auto *run2run = ipc_manager->GetRun2Run();
  size_t keep = 0;
  for (size_t i = 0; i < pending_progress_queries_.size(); ++i) {
    PendingProgressQuery &pq = pending_progress_queries_[i];
    if (!pq.future.IsComplete()) {
      const double silent_s =
          std::chrono::duration<double>(now - pq.fired_at).count();
      if (!judge) {
        pq.fired_at = now;
      } else if (!pq.silence_reported && silent_s >= ProbeSilenceSec()) {
        // A node whose workers are saturated answers no probe for tens of
        // seconds while plainly alive; anything received from it inside the
        // window is proof of life, only total silence kills.
        const clio::run::u64 heard_ns =
            ipc_manager->NsSinceHeardFrom(pq.target_node_id);
        // A pong on the control channel inside the window proves the node
        // and the path both ways are alive; the probe is only stuck behind
        // bulk data on the main socket (decision control_port).
        const clio::run::u64 pong_ns =
            ipc_manager->NsSincePong(pq.target_node_id);
        if (heard_ns / 1e9 < ProbeSilenceSec() ||
            pong_ns / 1e9 < ProbeSilenceSec()) {
          pq.fired_at = now;
        } else if (ipc_manager->TakeoverSettled(pq.target_node_id)) {
          pq.silence_reported = true;
          HLOG(kError,
               "[TaskProgress] node {} has not answered a liveness probe for "
               "{} s; marking it dead so the tasks waiting on it can fail",
               pq.target_node_id, static_cast<clio::run::u32>(silent_s));
          ipc_manager->SetDead(pq.target_node_id);
        }
      }
      if (keep != i) pending_progress_queries_[keep] = std::move(pq);
      ++keep;
      continue;
    }
    // A failed probe is inconclusive -- only a successful answer decides.
    if (pq.future->GetReturnCode() == 0) {
      if (pq.net_key != kIdleProbeKey && pq.net_key != kDeadReprobeKey) {
        bool gone = (pq.future->status_ == 0);
        run2run->HandleTaskProgressResult(
            static_cast<clio::run::u64>(pq.net_key), pq.replica_id, gone,
            pq.gen);
      }
      probe_failures_.erase(pq.target_node_id);
      if (ipc_manager->GetNodeState(pq.target_node_id) ==
          clio::run::NodeState::kDead) {
        // #1222: a node we held dead answered: it is back. Same path SWIM
        // takes on a rejoin (issue #856): drop the state parked for it, then
        // mark it alive so routing, retries and the dead-node sweep stop
        // treating it as gone.
        HLOG(kWarning,
             "[TaskProgress] node {} answered a liveness probe -- REJOINED, "
             "marking alive",
             pq.target_node_id);
        // No FlushStaleStateForNode here. A restart is caught when its new
        // incarnation's first message arrives (RecvIn FailInFlightToNode),
        // which drops the old incarnation's state then; what is still parked
        // now was owed to the CURRENT incarnation while we held it dead (a
        // node is no longer revived by its own messages, only by this
        // round trip). Discarding it left a restarted node's mount waiting
        // forever for answers; the retry queues deliver it now it is alive.
        (void)run2run;
        if (InNodeMinority()) {
          // This node was the cut-off one. Its peers' own notices may still
          // be on the way, and it must not use what it owns as current
          // before asking what stand-ins changed (#1564).
          ipc_manager->NoteRejoinNotice();
        }
        ipc_manager->SetAlive(pq.target_node_id);
        last_dead_reprobe_.erase(pq.target_node_id);
      }
    } else if (judge && SilentPastProbeWindow(pq.target_node_id)) {
      // A transport that fails a send to a dead peer at once (socket:
      // connection refused) completes the probe with an error instead of
      // leaving it unanswered, so the silent-probe rule above never fires
      // and only kProbeFailuresToDeclareDead failures would, ~5 s later
      // than under ZeroMQ. The same silence decides here.
      HLOG(kError,
           "[TaskProgress] node {} failed a liveness probe after {} s of "
           "silence; marking it dead so the tasks waiting on it can fail",
           pq.target_node_id,
           static_cast<clio::run::u32>(
               ipc_manager->NsSinceHeardFrom(pq.target_node_id) / 1e9));
      probe_failures_.erase(pq.target_node_id);
      ipc_manager->SetDead(pq.target_node_id);
    } else {
      NoteProbeFailure(pq.target_node_id);
    }
  }
  pending_progress_queries_.resize(keep);
}

void Runtime::FireStuckProbes(clio::run::u32 interval_ms) {
  auto *ipc_manager = CLIO_IPC;
  auto *run2run = ipc_manager->GetRun2Run();
  auto stuck = run2run->CollectStuckReplicas(interval_ms);
  if (stuck.empty()) return;
  // (net_key, replica) pairs already probed: a hash set, not a scan of every
  // pending probe per candidate (O(stuck x pending) under load).
  std::unordered_set<clio::run::u64> probed;
  probed.reserve(pending_progress_queries_.size() * 2);
  auto key_of = [](size_t net_key, clio::run::u32 rid) {
    return static_cast<clio::run::u64>(net_key) * 1000003ULL + rid;
  };
  for (const auto &pq : pending_progress_queries_) {
    probed.insert(key_of(pq.net_key, pq.replica_id));
  }
  // Bound the probes fired per scan: a burst of thousands of slow replicas
  // must not turn liveness checking into the load that starves the node.
  constexpr size_t kMaxNewProbesPerScan = 256;
  size_t fired = 0;
  for (const auto &sr : stuck) {
    if (ipc_manager->ServesForeignProtocol(sr.target_node_id)) {
      // It drops requests of this build, and its pongs would keep this one
      // waiting for good.
      run2run->HandleTaskProgressResult(sr.net_key, sr.replica_id,
                                        /*gone=*/true, sr.gen);
      continue;
    }
    if (fired >= kMaxNewProbesPerScan) break;
    if (!probed.insert(key_of(static_cast<size_t>(sr.net_key), sr.replica_id))
             .second) {
      continue;
    }
    // Bounded net_timeout so a target that dies mid-probe fails fast.
    clio::run::PoolQuery q = clio::run::PoolQuery::Physical(
        static_cast<clio::run::u32>(sr.target_node_id));
    q.SetNetTimeout(5.0f);
    auto task = ipc_manager->NewTask<QueryTaskProgressTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, q, sr.net_key,
        sr.replica_id);
    // A stuck-replica probe is a liveness probe too: it must reach a node
    // held dead. Without the flag it failed fast there, and while it was in
    // flight it marked the node "busy", so FireIdleProbes never sent the
    // flagged re-probe either -- a node held dead with replicas stuck on it
    // (any partition) could never answer, so never rejoin (dead-node-rejoin).
    task->SetFlags(TASK_LIVENESS_PROBE);
    auto fut = ipc_manager->Send(task);
    pending_progress_queries_.push_back(
        {std::move(fut), static_cast<size_t>(sr.net_key), sr.replica_id,
         sr.gen, sr.target_node_id, std::chrono::steady_clock::now(), false});
    ++fired;
  }
}

void Runtime::FireIdleProbes() {
  // Idle liveness probes (see kIdleProbeSec): peers heard from before and
  // silent since, with nothing in flight to them. One probe per peer at a
  // time; an answer refreshes the heard-from stamp.
  auto *ipc_manager = CLIO_IPC;
  std::unordered_set<clio::run::u64> busy;
  for (const auto &pq : pending_progress_queries_) {
    busy.insert(pq.target_node_id);
  }
  const clio::run::u64 self = ipc_manager->GetNodeId();
  const auto now = std::chrono::steady_clock::now();
  // Whether this node sees at least half the cluster alive. Only such a
  // node can have failed a peer over (failover-quorum), so only its
  // re-probes carry the rejoin notice. A cut-off minority node sees every
  // peer dead; its notices made the majority drop and reload home
  // directory blocks that nobody had failed over, and the reload lost
  // recent entries (safe_partition_during_writes, baseline1).
  // (Kept as a first filter; the receiver makes the real decision by
  // counting distinct senders, see QueryTaskProgress.)
  bool majority = true;
  {
    size_t total = 0, alive = 0;
    for (clio::run::u64 n : ipc_manager->GetNodeIds()) {
      ++total;
      if (n == self || ipc_manager->IsAlive(n)) ++alive;
    }
    majority = total == 0 || alive * 2 >= total;
  }
  for (clio::run::u64 node : ipc_manager->GetNodeIds()) {
    if (node == self || busy.count(node) != 0) continue;
    const bool dead =
        ipc_manager->GetNodeState(node) == clio::run::NodeState::kDead;
    if (dead) {
      // #1222: keep knocking on a dead node's door, slowly, so a node that
      // only lost connectivity can answer and rejoin. Nothing else ever
      // reaches it: its own sends to us are parked because it holds us dead.
      auto lt = last_dead_reprobe_.find(node);
      if (lt != last_dead_reprobe_.end() &&
          std::chrono::duration<float>(now - lt->second).count() <
              kDeadReprobeSec) {
        continue;
      }
      last_dead_reprobe_[node] = now;
    } else {
      last_dead_reprobe_.erase(node);
      // A probe to a node with another build fails at once: only pongs tell
      // whether it is alive.
      if (ipc_manager->ServesForeignProtocol(node) &&
          (ipc_manager->NsSincePong(node) / 1e9 < ProbeSilenceSec() ||
           awaiting_votes_.count(node) != 0)) {
        continue;
      }
      const clio::run::u64 heard_ns = ipc_manager->NsSinceHeardFrom(node);
      // A node we failed to send to recently is probed even while it is
      // heard from: one-way loss (it reaches us, we cannot reach it) never
      // goes silent, so it was never probed and never declared dead, and
      // every request to its state failed for good instead of failing over
      // (partitioned_cache_not_stale).
      const clio::run::u64 fail_ns = ipc_manager->NsSinceSendFailure(node);
      const bool unreachable = fail_ns != ~clio::run::u64(0) &&
                               fail_ns / 1e9 < kIdleProbeSec;
      if (!unreachable &&
          (heard_ns == ~clio::run::u64(0) || heard_ns / 1e9 < kIdleProbeSec)) {
        continue;
      }
    }
    clio::run::PoolQuery q =
        clio::run::PoolQuery::Physical(static_cast<clio::run::u32>(node));
    q.SetNetTimeout(5.0f);
    const size_t key = dead && majority ? kDeadReprobeKey : kIdleProbeKey;
    auto task = ipc_manager->NewTask<QueryTaskProgressTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, q, key, 0u);
    task->SetFlags(TASK_LIVENESS_PROBE);  // transmitted even to a dead node
    auto fut = ipc_manager->Send(task);
    pending_progress_queries_.push_back(
        {std::move(fut), key, 0u, 0ull, node,
         std::chrono::steady_clock::now(), false});
  }
}

void Runtime::StartIndirectProbes(clio::run::u64 target_node_id,
                                  clio::run::u64 self_node_id,
                                  const std::string &reason) {
  auto *ipc_manager = CLIO_IPC;
  // A node already known DEAD must STAY dead on probe failure (issue #856).
  // We probe dead nodes so a rejoin can be observed, but a failed probe must
  // not move it to kProbeFailed: that silently takes it out of kDead, so the
  // dead-node completion sweep stops firing and tasks addressed to it hang
  // forever again. Only a SUCCESSFUL probe may revive a dead node.
  if (ipc_manager->GetNodeState(target_node_id) !=
      clio::run::NodeState::kDead) {
    ipc_manager->SetNodeState(target_node_id,
                              clio::run::NodeState::kProbeFailed);
  }
  HLOG(kWarning, "SWIM: Direct probe to node {} {}, starting indirect probes",
       target_node_id, reason);

  // Select k random alive helpers (excluding self and target)
  const auto &hosts = ipc_manager->GetAllHosts();
  std::vector<clio::run::u64> candidates;
  for (const auto &h : hosts) {
    if (h.node_id != self_node_id && h.node_id != target_node_id &&
        h.IsAlive()) {
      candidates.push_back(h.node_id);
    }
  }
  std::shuffle(candidates.begin(), candidates.end(), probe_rng_);
  size_t num_helpers = std::min(kIndirectProbeHelpers, candidates.size());
  if (num_helpers == 0) {
    // No live peer can probe on our behalf, so "every indirect probe failed"
    // holds vacuously: suspect it now. Waiting for indirect results that were
    // never sent left the node in kProbeFailed forever -- never re-probed,
    // never suspected, never declared dead or recovered (issue #1178).
    if (ipc_manager->GetNodeState(target_node_id) !=
        clio::run::NodeState::kDead) {
      ipc_manager->SetNodeState(target_node_id,
                                clio::run::NodeState::kSuspected);
    }
    HLOG(kWarning,
         "SWIM: no live helper to probe node {} indirectly, marking suspected",
         target_node_id);
    return;
  }
  for (size_t i = 0; i < num_helpers; ++i) {
    auto future = client_.AsyncProbeRequest(
        clio::run::PoolQuery::Physical(candidates[i]), target_node_id);
    pending_indirect_probes_.push_back({std::move(future), target_node_id,
                                        candidates[i],
                                        std::chrono::steady_clock::now()});
  }
}

clio::run::TaskResume Runtime::HeartbeatProbe(clio::run::shared_ptr<HeartbeatProbeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  auto *ipc_manager = CLIO_IPC;
  auto *config_manager = CLIO_CONFIG_MANAGER;

  // Master kill-switch: when disabled, the failure-detector is a no-op.
  // Used for bring-up / perf debugging where we want to take SWIM out
  // of the picture and trust that nodes don't go away mid-run. Every
  // task that consults SWIM state (SendIn IsAlive check, SendOut return-
  // node check, recovery) still works — `kAlive` is the default node
  // state, so without SWIM mutating it, IsAlive() trivially returns true
  // and the cross-node paths just keep retrying on transient errors.
  if (!config_manager->GetSwimEnabled()) {
    cur_task->SetDidWork(false);
    task->SetReturnCode(0);
    CLIO_CO_RETURN;
  }

  // Pull SWIM timeouts from config each tick so the values are
  // hot-reloadable in principle and live close to the call site.
  const float kDirectProbeTimeoutSec_cfg =
      config_manager->GetSwimDirectProbeTimeoutSec();
  const float kIndirectProbeTimeoutSec_cfg =
      config_manager->GetSwimIndirectProbeTimeoutSec();
  const float kSuspicionTimeoutSec_cfg =
      config_manager->GetSwimSuspicionTimeoutSec();

  auto now = std::chrono::steady_clock::now();
  clio::run::u64 self_node_id = ipc_manager->GetNodeId();
  bool did_work = false;

  // 1. Check pending direct probes
  for (auto it = pending_direct_probes_.begin();
       it != pending_direct_probes_.end();) {
    if (it->future.IsComplete()) {
      it->future.Wait();  // Finalize (already complete — IsComplete() above)
      clio::run::u32 rc = it->future->GetReturnCode();
      if (rc != 0) {
        // Completed, but with an error -- e.g. the send to an unreachable
        // node timed out (kRun2RunNetworkTimeoutRC). That is a failed probe,
        // not an answer: treating any completion as alive marked unreachable
        // nodes REJOINED (issue #1171).
        StartIndirectProbes(it->target_node_id, self_node_id,
                            "failed (rc=" + std::to_string(rc) + ")");
        it = pending_direct_probes_.erase(it);
        did_work = true;
        continue;
      }
      // Direct probe answered - node is alive.
      // Use SetAlive, not SetNodeState (issue #856): SetNodeState only flips
      // the enum, leaving the node in dead_nodes_, which is what the
      // dead-node timeout scan consults — so a REVIVED node would keep having
      // its tasks failed with network-timeout RCs. SetAlive also erases that
      // entry, and flushing the retry queues drops replicas parked while it
      // was considered gone.
      if (ipc_manager->GetNodeState(it->target_node_id) ==
          clio::run::NodeState::kDead) {
        HLOG(kInfo, "SWIM: node {} answered a probe — REJOINED, marking alive",
             it->target_node_id);
        // Parked work is owed to the current incarnation (see ReapProgressProbes).
        ipc_manager->SetAlive(it->target_node_id);
      } else {
        ipc_manager->SetNodeState(it->target_node_id,
                                  clio::run::NodeState::kAlive);
      }
      it = pending_direct_probes_.erase(it);
      did_work = true;
    } else {
      float elapsed = std::chrono::duration<float>(now - it->sent_at).count();
      if (elapsed > kDirectProbeTimeoutSec_cfg) {
        StartIndirectProbes(it->target_node_id, self_node_id, "timed out");
        it = pending_direct_probes_.erase(it);
        did_work = true;
      } else {
        ++it;
      }
    }
  }

  // 2. Check pending indirect probes
  for (auto it = pending_indirect_probes_.begin();
       it != pending_indirect_probes_.end();) {
    if (it->future.IsComplete()) {
      it->future.Wait();   // Finalize (already complete — IsComplete() above)
      if (it->future->probe_result_ == 0) {
        // Indirect probe succeeded - node is alive (see the direct-probe note:
        // a previously-DEAD node must go through SetAlive so it leaves
        // dead_nodes_, otherwise its tasks keep being failed).
        if (ipc_manager->GetNodeState(it->target_node_id) ==
            clio::run::NodeState::kDead) {
          HLOG(kInfo,
               "SWIM: node {} answered an indirect probe — REJOINED, marking "
               "alive",
               it->target_node_id);
          // Parked work is owed to the current incarnation (see ReapProgressProbes).
          ipc_manager->SetAlive(it->target_node_id);
        } else {
          ipc_manager->SetNodeState(it->target_node_id,
                                    clio::run::NodeState::kAlive);
        }
        HLOG(kInfo, "SWIM: Indirect probe via node {} confirmed node {} alive",
             it->helper_node_id, it->target_node_id);
        // Remove all pending indirects for this target
        clio::run::u64 alive_target = it->target_node_id;
        pending_indirect_probes_.erase(
            std::remove_if(pending_indirect_probes_.begin(),
                           pending_indirect_probes_.end(),
                           [alive_target](const PendingIndirectProbe &p) {
                             return p.target_node_id == alive_target;
                           }),
            pending_indirect_probes_.end());
        did_work = true;
        break;  // Iterator invalidated, restart on next invocation
      } else {
        clio::run::u64 target = it->target_node_id;
        it = pending_indirect_probes_.erase(it);
        did_work = true;
        // If no more pending indirects for this target, move to suspected
        bool has_more = false;
        for (const auto &p : pending_indirect_probes_) {
          if (p.target_node_id == target) {
            has_more = true;
            break;
          }
        }
        if (!has_more &&
            ipc_manager->GetNodeState(target) == clio::run::NodeState::kProbeFailed) {
          // Never downgrade a node already known DEAD (issue #856): dead
          // nodes are probed so a rejoin can be seen, but a failed probe must
          // leave kDead intact or the dead-node completion sweep stops firing.
          if (ipc_manager->GetNodeState(target) !=
              clio::run::NodeState::kDead) {
            ipc_manager->SetNodeState(target, clio::run::NodeState::kSuspected);
          }
          HLOG(
              kWarning,
              "SWIM: All indirect probes for node {} failed, marking suspected",
              target);
        }
      }
    } else {
      float elapsed = std::chrono::duration<float>(now - it->sent_at).count();
      if (elapsed > kIndirectProbeTimeoutSec_cfg) {
        clio::run::u64 target = it->target_node_id;
        it = pending_indirect_probes_.erase(it);
        did_work = true;
        // If no more pending indirects for this target, move to suspected
        bool has_more = false;
        for (const auto &p : pending_indirect_probes_) {
          if (p.target_node_id == target) {
            has_more = true;
            break;
          }
        }
        if (!has_more &&
            ipc_manager->GetNodeState(target) == clio::run::NodeState::kProbeFailed) {
          // Never downgrade a node already known DEAD (issue #856): dead
          // nodes are probed so a rejoin can be seen, but a failed probe must
          // leave kDead intact or the dead-node completion sweep stops firing.
          if (ipc_manager->GetNodeState(target) !=
              clio::run::NodeState::kDead) {
            ipc_manager->SetNodeState(target, clio::run::NodeState::kSuspected);
          }
          HLOG(
              kWarning,
              "SWIM: All indirect probes for node {} failed, marking suspected",
              target);
        }
      } else {
        ++it;
      }
    }
  }

  // 3. Check suspicion timeouts
  {
    const auto &hosts = ipc_manager->GetAllHosts();
    for (const auto &h : hosts) {
      if (h.state == clio::run::NodeState::kSuspected) {
        float since_change =
            std::chrono::duration<float>(now - h.state_changed_at).count();
        if (since_change >= kSuspicionTimeoutSec_cfg) {
          // Do NOT declare a node dead while it is still talking to us
          // (issue #856). SWIM's probe/ack rides ordinary admin tasks, so a
          // node whose workers are merely STARVED — a bulk-IO burst, an
          // oversubscribed CI runner — can miss its probe window and look
          // dead. Acting on that is destructive: recovery redistributes a
          // LIVE node's containers, and once enough peers look bad the
          // survivors self-fence and stop recovering anything at all. Bytes
          // arriving from the peer are proof it is up, so they veto the
          // promotion and the node stays suspected (probing continues, and
          // it returns to kAlive on the next successful probe).
          float quiet_for = ipc_manager->SecondsSinceInbound(h.node_id);
          if (quiet_for < kSuspicionTimeoutSec_cfg) {
            HLOG(kWarning,
                 "SWIM: NOT declaring node {} dead — it sent us traffic {:.1f}s "
                 "ago (suspicion timeout {:.1f}s). Probe replies are starved, "
                 "the node is not gone.",
                 h.node_id, quiet_for, kSuspicionTimeoutSec_cfg);
          } else {
            HLOG(kError,
                 "SWIM: Node {} confirmed dead after suspicion timeout "
                 "(silent for {:.1f}s)",
                 h.node_id, quiet_for);
            ipc_manager->SetDead(h.node_id);
            did_work = true;
            CLIO_CO_AWAIT(TriggerRecovery(h.node_id));
          }
        }
      }
    }
  }

  // 4. Self-fencing: if majority of other nodes are suspected/dead, fence self
  {
    const auto &hosts = ipc_manager->GetAllHosts();
    size_t other_count = 0;
    size_t bad_count = 0;
    for (const auto &h : hosts) {
      if (h.node_id == self_node_id) continue;
      other_count++;
      if (h.state == clio::run::NodeState::kSuspected ||
          h.state == clio::run::NodeState::kDead) {
        bad_count++;
      }
    }
    if (other_count > 0 && bad_count * 2 > other_count) {
      if (!ipc_manager->IsSelfFenced()) {
        // HLOG(kFatal, ...) calls exit(1) (see logging.h:270), which would
        // tear down the daemon before SetSelfFenced has a chance to run and
        // before SWIM has any chance to recover. The intent here is "log
        // loudly and set the flag," not "abort." Use kError so the message
        // still stands out in stderr but the daemon stays up and keeps
        // probing — the kInfo branch below clears the fence once peers come
        // back. Killing the daemon on suspicion was the actual root cause
        // of the 4n/8n IOR hangs: under bulk-IO bursts a probe round-trip
        // can miss its window on >=2 peers, the kFatal exit-on-log fires,
        // the node goes away, and now its peers see >50% bad and self-fence
        // too -> full cluster collapse.
        HLOG(kError,
             "SWIM: Self-fencing (continuing to probe)! {} of {} other "
             "nodes are suspected/dead",
             bad_count, other_count);
        ipc_manager->SetSelfFenced(true);
      }
    } else {
      if (ipc_manager->IsSelfFenced()) {
        HLOG(kInfo, "SWIM: Clearing self-fence, cluster connectivity restored");
        ipc_manager->SetSelfFenced(false);
      }
    }
  }

  // 5. Send new direct probe (round-robin, one per invocation)
  {
    const auto &hosts = ipc_manager->GetAllHosts();
    if (hosts.size() > 1) {
      size_t start_idx = probe_round_robin_idx_;
      for (size_t i = 0; i < hosts.size(); ++i) {
        size_t idx = (start_idx + i) % hosts.size();
        const auto &h = hosts[idx];
        if (h.node_id == self_node_id) continue;
        // NOTE: kDead nodes ARE probed (issue #856). Skipping them made death
        // PERMANENT: a restarted node could only be noticed by a peer that
        // happened to receive traffic from it (RecvIn's SetAlive), so any peer
        // without direct traffic kept a stale kDead forever and silently
        // dropped that node's responses — which is exactly how the
        // post-restart pool creation hung: the client ran on the rejoined
        // node, and a peer still believing it dead never routed the reply
        // back. Re-probing is cheap and is the only way rejoin is observed.
        // Skip suspected nodes — let the suspicion timeout fire
        // before re-probing, otherwise the state cycles
        // kSuspected→kProbeFailed→kSuspected and resets the timer
        if (h.state == clio::run::NodeState::kSuspected) continue;
        if (h.state == clio::run::NodeState::kProbeFailed) continue;
        // Skip if already probing this node
        bool already_probing = false;
        for (const auto &p : pending_direct_probes_) {
          if (p.target_node_id == h.node_id) {
            already_probing = true;
            break;
          }
        }
        if (already_probing) continue;

        // Send direct probe
        auto future =
            client_.AsyncHeartbeat(clio::run::PoolQuery::Physical(h.node_id));
        pending_direct_probes_.push_back(
            {std::move(future), h.node_id, std::chrono::steady_clock::now()});
        probe_round_robin_idx_ = (idx + 1) % hosts.size();
        did_work = true;
        break;  // One probe per invocation
      }
    }
  }

  cur_task->SetDidWork(did_work);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ProbeRequest(clio::run::shared_ptr<ProbeRequestTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  // Probe the target node on behalf of the requester using cooperative yield
  auto future =
      client_.AsyncHeartbeat(clio::run::PoolQuery::Physical(task->target_node_id_));
  auto start = std::chrono::steady_clock::now();

  const float indirect_probe_timeout_sec =
      CLIO_CONFIG_MANAGER->GetSwimIndirectProbeTimeoutSec();
  while (!future.IsComplete()) {
    float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - start)
            .count();
    if (elapsed >= indirect_probe_timeout_sec) break;
    CLIO_CO_AWAIT(clio::run::yield(1000.0));
  }

  // Alive only if the heartbeat completed SUCCESSFULLY. A heartbeat to an
  // unreachable node also completes, with a network error rc, once its send
  // times out; counting that as an answer reported dead nodes as alive and
  // made the requester mark them REJOINED (issue #1171).
  task->probe_result_ = -1;  // unreachable
  if (future.IsComplete()) {
    future.Wait();  // Finalize (already complete)
    if (future->GetReturnCode() == 0) {
      task->probe_result_ = 0;  // alive
    }
  }

  task->SetReturnCode(0);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {

/**
 * Cost of the admin's network periodics (Send/Recv/ClientSend/ClientRecv).
 *
 * They carry no payload of their own: compute_ is the current net_queue
 * backlog across priorities (each queued task is roughly one microsecond of
 * marshalling), wall_time_ adds a fixed poll cost on top, and io_size_ is a
 * 1 MiB stand-in so the scheduler never treats them as zero-cost metadata.
 * @return the task's cost features
 */
clio::run::TaskStat AdminNetStats() {
  clio::run::TaskStat stat;
  auto *net_queue = CLIO_IPC->GetNetQueue();
  size_t total = 0;
  if (net_queue) {
    for (clio::run::u32 p = 0; p < 4; ++p) {
      total += net_queue->GetLane(0, p).Size();
    }
  }
  stat.compute_ = total;
  stat.wall_time_ = 5.0f + static_cast<float>(total);
  stat.io_size_ = 1024 * 1024;
  return stat;
}

/**
 * Cost of a SubmitBatch: deserializing and submitting every packed task.
 * @param task the SubmitBatchTask
 * @return io_size_ = serialized bytes, plus ~2 us CPU per packed task
 */
clio::run::TaskStat SubmitBatchStats(const SubmitBatchTask *task) {
  namespace cost = clio::run::cost;
  const size_t n = task->task_infos_.size();
  return cost::Data(task->serialized_data_.size(), cost::kCopyBytesPerCpuUs,
                    cost::kMemoryBytesPerWallUs, 5 + 2 * n,
                    10.0f + 3.0f * static_cast<float>(n));
}

/**
 * Cost of the admin's cluster-membership and recovery verbs.
 * @param method the admin method id
 * @param stat output; set when the method is one of these verbs
 * @return true if `method` was handled
 */
bool AdminClusterStats(clio::run::u32 method, clio::run::TaskStat *stat) {
  namespace cost = clio::run::cost;
  switch (method) {
    case Method::kAddNode:
      *stat = cost::Fixed(100, 1000.0f);  // hostfile + address-table update
      return true;
    case Method::kChangeAddressTable:
    case Method::kAnnounceShutdown:
    case Method::kRegisterGpuContainer:
    case Method::kQueryTaskProgress:
    case Method::kGetPoolModule:
      *stat = cost::Metadata();  // one table/map update or lookup
      return true;
    case Method::kMigrateContainers:
      *stat = cost::Fixed(500, 5000.0f);  // move containers between nodes
      return true;
    case Method::kRestartContainers:
    case Method::kRecoverContainers:
      *stat = cost::Fixed(1000, 10000.0f);  // re-create containers from logs
      return true;
    case Method::kHeartbeat:
      *stat = cost::Trivial();  // answer "alive"
      return true;
    case Method::kHeartbeatProbe:
      *stat = cost::IdlePeriodic();  // SWIM probe round, usually idle
      return true;
    case Method::kProbeRequest:
      *stat = cost::Fixed(10, 50.0f);  // indirect probe of one node
      return true;
    default:
      return false;
  }
}

/**
 * Cost of the admin's pool, client and housekeeping verbs.
 * @param method the admin method id
 * @param stat output; set when the method is one of these verbs
 * @return true if `method` was handled
 */
bool AdminControlStats(clio::run::u32 method, clio::run::TaskStat *stat) {
  namespace cost = clio::run::cost;
  switch (method) {
    case Method::kCreate:
    case Method::kGetOrCreatePool:
      *stat = cost::ContainerCreate();  // loads the chimod, runs its Create
      return true;
    case Method::kDestroy:
    case Method::kDestroyPool:
      *stat = cost::ContainerDestroy();
      return true;
    case Method::kStopRuntime:
      *stat = cost::Fixed(100, 1000.0f);
      return true;
    case Method::kFlush:
      *stat = cost::Fixed(20, 50.0f);  // polls work remaining per container
      return true;
    case Method::kClientConnect:
      *stat = cost::Fixed(20, 50.0f);  // fills the connect response
      return true;
    case Method::kWreapDeadIpcs:
      *stat = cost::Fixed(20, 100.0f);  // periodic scan of the memfd dir
      return true;
    case Method::kRegisterMemory:
      *stat = cost::Fixed(50, 500.0f);  // attach (mmap) a client segment
      return true;
    case Method::kSystemMonitor:
      *stat = cost::Fixed(50, 200.0f);  // /proc sampling + model flush
      return true;
    case Method::kListContainers:
      *stat = cost::Fixed(20, 30.0f);
      return true;
    case Method::kMonitor:
      *stat = cost::Fixed(10, 15.0f);
      return true;
    default:
      return false;
  }
}

}  // namespace

/**
 * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
 * Every admin method gets an explicit estimate; see AdminNetStats,
 * SubmitBatchStats, AdminClusterStats and AdminControlStats.
 * @param task the task to estimate
 * @return the task's cost features
 */
clio::run::TaskStat Runtime::GetTaskStats(const clio::run::Task *task) const {
  if (!task) return clio::run::TaskStat();
  switch (task->method_) {
    case Method::kSend:
    case Method::kRecv:
    case Method::kClientRecv:
    case Method::kClientSend:
      return AdminNetStats();
    case Method::kSubmitBatch:
      return SubmitBatchStats(static_cast<const SubmitBatchTask *>(task));
    default:
      break;
  }
  clio::run::TaskStat stat;
  if (AdminClusterStats(task->method_, &stat) ||
      AdminControlStats(task->method_, &stat)) {
    return stat;
  }
  return clio::run::cost::Metadata();
}

clio::run::u64 Runtime::GetWorkRemaining() const {
  auto *run2run = CLIO_IPC->GetRun2Run();
  return run2run->GetSendMapSize() + run2run->GetRecvMapSize();
}

//===========================================================================
// Recovery Methods
//===========================================================================

std::vector<clio::run::RecoveryAssignment> Runtime::ComputeRecoveryPlan(
    clio::run::u64 dead_node_id) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *ipc_manager = CLIO_IPC;

  // Collect alive nodes for round-robin assignment
  std::vector<clio::run::u64> alive_nodes;
  for (const auto &h : ipc_manager->GetAllHosts()) {
    if (h.IsAlive()) alive_nodes.push_back(h.node_id);
  }
  if (alive_nodes.empty()) return {};

  std::vector<clio::run::RecoveryAssignment> assignments;
  size_t rr_idx = 0;

  for (const auto &pool_id : pool_manager->GetAllPoolIds()) {
    // NEVER redistribute the admin pool (issue #856). Admin is per-node
    // control-plane infrastructure: the pool is created with one container
    // per node and every node builds its own at startup. A dead node's admin
    // container has no work to take over — moving it to a survivor just
    // constructs a SECOND admin Runtime there, duplicating the periodics that
    // instance owns (HeartbeatProbe, SystemMonitor, ...) and racing them
    // against the node's real admin container. It also means RecoverContainers
    // registers a new admin container on a node whose HeartbeatProbe fibers
    // are executing on the existing one — and ContainerHold is a bare
    // Container* whose header states the container "is never swapped or
    // migrated while handles are live".
    if (pool_id == clio::run::kAdminPoolId) {
      continue;
    }
    const clio::run::PoolInfo *info = pool_manager->GetPoolInfo(pool_id);
    if (!info) continue;
    for (const auto &[container_id, node_id] : info->address_map_) {
      if (node_id == static_cast<clio::run::u32>(dead_node_id)) {
        clio::run::RecoveryAssignment ra;
        ra.pool_id_ = pool_id;
        ra.chimod_name_ = info->chimod_name_;
        ra.pool_name_ = info->pool_name_;
        ra.chimod_params_ = info->chimod_params_;
        ra.container_id_ = container_id;
        ra.dead_node_id_ = static_cast<clio::run::u32>(dead_node_id);
        clio::run::u32 dest = static_cast<clio::run::u32>(-1);
        if (clio::run::ContainerHold local = info->local_container_.get()) {
          dest = local->ScheduleRecover();
        }
        if (dest == static_cast<clio::run::u32>(-1)) {
          dest =
              static_cast<clio::run::u32>(alive_nodes[rr_idx % alive_nodes.size()]);
          rr_idx++;
        }
        ra.dest_node_id_ = dest;
        assignments.push_back(std::move(ra));
      }
    }
  }
  return assignments;
}

bool Runtime::ClaimRecovery(clio::run::u64 dead_node_id) {
  // Function-local statics: process-wide lifetime, immune to admin containers
  // being destroyed/re-registered by recovery itself, and constructed exactly
  // once (thread-safe by the standard). insert().second both tests and claims
  // in one locked call, so no check-then-act window. Never awaits while
  // holding the lock — a fiber must not suspend holding a std::mutex.
  //
  // The claim is keyed by (membership epoch, dead node), not by node alone
  // (issue #856). "Leader" here is not consensus: every node computes
  // `lowest alive id` from its OWN SWIM view, so during churn two nodes can
  // briefly both believe they lead. Keying by node alone also meant a node
  // that died, REJOINED, and died again could never be recovered a second
  // time — its id was already claimed forever. The epoch advances on every
  // membership change, so a later death is a distinct claim while a duplicate
  // or stale coordinator inside the same epoch is still refused exactly once.
  static std::mutex mtx;
  static std::set<std::pair<clio::run::u64, clio::run::u64>> initiated;
  const clio::run::u64 epoch = CLIO_IPC->GetMembershipEpoch();
  std::lock_guard<std::mutex> lk(mtx);
  return initiated.insert({epoch, dead_node_id}).second;
}

clio::run::TaskResume Runtime::TriggerRecovery(clio::run::u64 dead_node_id) {
  CLIO_TASK_BODY_BEGIN
  auto *ipc_manager = CLIO_IPC;
  if (!ipc_manager->IsLeader()) CLIO_CO_RETURN;
  // Claim this dead node's recovery exactly once for the whole PROCESS
  // (issue #856). See ClaimRecovery's contract for why the state is not a
  // member: recovery re-registers admin containers while HeartbeatProbe
  // fibers are still running on them, so per-instance dedup state is exactly
  // what gets pulled out from under the probe — and a node hosting two admin
  // containers would otherwise dedup twice and recover the same node twice.
  if (!ClaimRecovery(dead_node_id)) {
    CLIO_CO_RETURN;
  }
  if (ipc_manager->IsSelfFenced()) {
    HLOG(kWarning, "Recovery: Skipping for node {} - self-fenced",
         dead_node_id);
    CLIO_CO_RETURN;
  }

  HLOG(kInfo, "Recovery: Leader initiating for dead node {}", dead_node_id);
  auto assignments = ComputeRecoveryPlan(dead_node_id);
  if (assignments.empty()) {
    HLOG(kInfo, "Recovery: No containers to recover from node {}",
         dead_node_id);
    CLIO_CO_RETURN;
  }

  HLOG(kInfo, "Recovery: {} containers to redistribute from node {}",
       assignments.size(), dead_node_id);
  {
    // NOTE (issue #856): an earlier theory held that keeping this vector
    // alive across the suspend caused the crash. That is WRONG — instrumented
    // runs showed the vector VALID (size/capacity/data/contents all intact)
    // both before and after the serializing call, and the faulting free()
    // sometimes succeeds. The heap is being corrupted by something ELSE
    // during recovery; frees in this function are just the first victim,
    // which is why the reported symptom moves with build layout
    // (invalid pointer / double free / tpp.c assertion / silent SIGSEGV).
    auto fut = client_.AsyncRecoverContainers(
        clio::run::PoolQuery::Broadcast(0), assignments, dead_node_id);
    // Release the plan's heap before suspending. This is good hygiene (the
    // plan is already serialized into the task by the call above, so nothing
    // needs it afterwards) but it is NOT the crash fix — see the note above.
    assignments.clear();
    assignments.shrink_to_fit();
    CLIO_CO_AWAIT(fut);
  }
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RecoverContainers(
    clio::run::shared_ptr<RecoverContainersTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  auto *ipc_manager = CLIO_IPC;
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *module_manager = CLIO_MODULE_MANAGER;
  clio::run::u64 self_node_id = ipc_manager->GetNodeId();
  task->num_recovered_ = 0;

  // Deserialize assignments
  std::vector<clio::run::RecoveryAssignment> assignments;
  {
    std::string data = task->assignments_data_.str();
    std::vector<char> buf(data.begin(), data.end());
    ctp::ipc::GlobalDeserialize<std::vector<char>> ar(buf);
    ar(assignments);
  }

  // TRACE856 bisect knob 2 (diagnostic; default OFF). With
  // CLIO_856_NOOP_RECOVER=1 the handler deserializes the plan and returns
  // without touching the address map or the WAL, isolating the BROADCAST/TASK
  // machinery from the work the handler does. Knob 1
  // (CLIO_856_SKIP_RECOVER_CREATE) already showed the corruption survives with
  // zero container creation.
  {
    static const bool noop_recover = [] {
      const char *e = std::getenv("CLIO_856_NOOP_RECOVER");
      return e != nullptr && e[0] == '1';
    }();
    if (noop_recover) {
      HLOG(kWarning, "[TRACE856] RecoverContainers no-op ({} assignments)",
           assignments.size());
      task->SetReturnCode(0);
      cur_task->SetDidWork(true);
      CLIO_CO_RETURN;
    }
  }

  for (const auto &ra : assignments) {
    // ALL nodes update address_map_
    pool_manager->UpdateContainerNodeMapping(ra.pool_id_, ra.container_id_,
                                             ra.dest_node_id_);
    pool_manager->WriteAddressTableWAL(ra.pool_id_, ra.container_id_,
                                       ra.dead_node_id_, ra.dest_node_id_);

    // Only dest node creates the container
    if (static_cast<clio::run::u64>(ra.dest_node_id_) != self_node_id) continue;

    // Idempotence guard (issue #856): a Broadcast task executes once per
    // LOCAL container of the pool, and after a prior recovery a survivor
    // hosts more than one admin container — so this handler runs multiple
    // times with the same assignment list. Re-creating and re-registering an
    // already-recovered container constructs a second module instance and
    // drops the first mid-use (the free(): invalid pointer aborts that kill
    // the new leader during leader-election). Skip assignments that are
    // already satisfied locally.
    //
    // HasContainer (an exact lookup), not GetContainer: GetContainer falls
    // back to the pool's local container when this container id is not
    // registered, and every survivor has a local container of every pool, so
    // the guard skipped every assignment and recovery never re-created
    // anything (issue #1170).
    if (pool_manager->HasContainer(ra.pool_id_, ra.container_id_)) {
      HLOG(kInfo,
           "Recovery: container {} for pool {} already present locally; "
           "skipping duplicate recovery",
           ra.container_id_, ra.pool_name_);
      continue;
    }

    // TRACE856 bisect knob (diagnostic; default OFF = normal behaviour).
    // CLIO_856_SKIP_RECOVER_CREATE=1 performs the address-map updates but
    // skips container construction/registration, to isolate whether the
    // recovery-path memory corruption comes from creating+registering a
    // container underneath live fibers, or from the broadcast/task machinery.
    {
      static const bool skip_create = [] {
        const char *e = std::getenv("CLIO_856_SKIP_RECOVER_CREATE");
        return e != nullptr && e[0] == '1';
      }();
      if (skip_create) {
        HLOG(kWarning,
             "[TRACE856] skipping container {} creation for pool {} "
             "(CLIO_856_SKIP_RECOVER_CREATE=1)",
             ra.container_id_, ra.pool_name_);
        continue;
      }
    }
    HLOG(kInfo, "Recovery: Creating container {} for pool {} ({})",
         ra.container_id_, ra.pool_name_, ra.chimod_name_);
    clio::run::DynamicContainer container(ra.chimod_name_, ra.pool_id_,
                                          ra.pool_name_);
    if (!container) {
      HLOG(kError, "Recovery: Failed to create container for {}",
           ra.chimod_name_);
      continue;
    }
    container.get()->Recover(ra.pool_id_, ra.pool_name_, ra.container_id_);
    pool_manager->RegisterContainer(ra.pool_id_, ra.container_id_, container);
    task->num_recovered_++;
  }

  task->SetReturnCode(0);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

//===========================================================================
// System Monitor
//===========================================================================

clio::run::TaskResume Runtime::SystemMonitor(clio::run::shared_ptr<SystemMonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  SystemStats stats;

  // Timestamps
  auto mono_now = std::chrono::steady_clock::now();
  auto wall_now = std::chrono::system_clock::now();
  stats.timestamp_ns_ = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          mono_now.time_since_epoch())
          .count());
  stats.wall_time_ns_ = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          wall_now.time_since_epoch())
          .count());

  // DRAM
  stats.ram_total_bytes_ = CTP_SYSTEM_INFO->ram_size_;
  stats.ram_available_bytes_ = ctp::SystemInfo::GetRamAvailable();
  if (stats.ram_total_bytes_ > 0) {
    stats.ram_usage_pct_ =
        (1.0f - static_cast<float>(stats.ram_available_bytes_) /
                    static_cast<float>(stats.ram_total_bytes_)) *
        100.0f;
  }

  // CPU
  ctp::CpuTimes cur = ctp::SystemInfo::GetCpuTimes();
  stats.cpu_usage_pct_ =
      ctp::SystemInfo::ComputeCpuUtilization(prev_cpu_times_, cur);
  prev_cpu_times_ = cur;

  // GPU/HBM — stub (zeroed by default constructor)

  // Push into ring buffer
  if (system_stats_ring_) {
    system_stats_ring_->Push(stats);
  }

  // Persist each pool's learned task-stat model (issue #956). This 1 Hz task is
  // the runtime's existing "sample everything" heartbeat, so it is the natural
  // driver; FlushModels throttles itself to one write per pool per flush
  // interval and skips pools whose weights have not changed, so the common tick
  // does no I/O at all. Without a periodic save the weights would only survive
  // a graceful shutdown.
  if (auto *pool_manager = CLIO_POOL_MANAGER) {
    pool_manager->FlushModels();
  }

  cur_task->SetDidWork(true);
  (void)task;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RegisterGpuContainer(
    clio::run::shared_ptr<RegisterGpuContainerTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
  // This task is handled on the CPU side.
  // The GPU orchestrator's gpu::PoolManager is updated via a GPU kernel launch,
  // not directly from the admin runtime. The pool_manager.cc CreatePool
  // handles the actual GPU container creation and registration.
  // This method exists as a no-op placeholder for task routing completeness.
  HLOG(kDebug, "RegisterGpuContainer: pool_id={}, container_id={}",
       task->target_pool_id_, task->container_id_);
  cur_task->SetDidWork(true);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

//===========================================================================
// Task Serialization Method Implementations
//===========================================================================

// Task Serialization Method Implementations now in autogen/admin_lib_exec.cc

}  // namespace clio::run::admin

// Define ChiMod entry points using CLIO_TASK_CC macro
CLIO_TASK_CC(clio::run::admin::Runtime)
