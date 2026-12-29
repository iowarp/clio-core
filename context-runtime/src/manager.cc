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
 * CLIO Runtime manager implementation
 */

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <thread>

#ifndef _WIN32
#include <sys/resource.h>  // RaiseFdLimit
#if defined(__APPLE__)
#include <sys/syslimits.h>  // OPEN_MAX (RaiseFdLimit)
#include <sys/sysctl.h>     // kern.maxfilesperproc (RaiseFdLimit)
#endif
#if defined(__linux__)
#include <sys/prctl.h>  // MaybeAllowPtrace
#endif
#endif

#include "clio_runtime/admin/admin_client.h"
#include "clio_runtime/restart_log.h"
#include "clio_runtime/singletons.h"

#ifdef CLIO_COVERAGE
// The force/watchdog stop paths end in std::_Exit, which skips the gcov
// at-exit flush; declared here so those paths can dump counters explicitly.
extern "C" void __gcov_dump(void);
#endif

// Global pointer variable definition for CLIO Runtime manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_CC(clio::run::RuntimeManager, g_runtime_manager);

/**
 * Set by RuntimeManager::ServerFinalize, polled by the RequestStop watchdog.
 *
 * Deliberately NOT a RuntimeManager member. The watchdog thread is detached —
 * it has to survive a teardown that wedges, which is the whole point of it —
 * so it is typically parked between two 100 ms ticks when the normal exit path
 * finishes, and the atexit handler below then deletes the manager out from
 * under it. The next tick read a freed object: AddressSanitizer caught exactly
 * that (heap-use-after-free in the watchdog lambda, freed by
 * RuntimeManagerCleanupAtExit), and it failed every shutdown-battletest plus
 * cfs_shm_read in the asan build. Static storage outlives every thread, so the
 * flag is readable for as long as a detached watchdog can possibly look at it.
 */
static std::atomic<bool> g_finalize_complete{false};

static void RuntimeManagerCleanupAtExit() {
  // exchange, not load-then-store: this runs from atexit while other threads
  // may still be resolving CLIO_RUNTIME_MANAGER, and claiming the pointer in
  // one step means it can never be deleted twice.
  if (auto *manager = g_runtime_manager.exchange(nullptr,
                                                 std::memory_order_acq_rel)) {
    delete manager;
  }
}

namespace clio::run {

// CTP Thread-local storage key definitions
CLIO_RUN_API ctp::ThreadLocalKey chi_cur_worker_key_;
CLIO_RUN_API bool chi_cur_worker_key_created_ = false;
// Fallback current-RunContext for threads that are NOT workers (e.g. tests that
// invoke Container::Run directly). On a worker thread the worker's own context
// takes precedence; this TLS is only consulted when there is no current worker.
CLIO_RUN_API ctp::ThreadLocalKey chi_cur_runctx_key_;
CLIO_RUN_API bool chi_cur_runctx_key_created_ = false;
CLIO_RUN_API ctp::ThreadLocalKey chi_task_counter_key_;
CLIO_RUN_API bool chi_task_counter_key_created_ = false;
CLIO_RUN_API ctp::ThreadLocalKey chi_is_client_thread_key_;

/**
 * Create a new TaskId with current process/thread info and next major counter
 */
TaskId CreateTaskId() {
  // Get thread-local task counter at the beginning
  TaskCounter *counter =
      CTP_THREAD_MODEL->GetTls<TaskCounter>(chi_task_counter_key_);
  if (!counter) {
    // Initialize counter if not present
    counter = new TaskCounter();
    CTP_THREAD_MODEL->SetTls(chi_task_counter_key_, counter);
  }

  // Get node_id from IpcManager
  auto *ipc_manager = CLIO_IPC;
  u64 node_id = ipc_manager ? ipc_manager->GetNodeId() : 0;

  // In runtime mode, check if we have a current worker
  auto *runtime_manager = CLIO_RUNTIME_MANAGER;
  if (runtime_manager && runtime_manager->IsRuntime()) {
    Worker *current_worker = CLIO_CUR_WORKER;
    if (current_worker) {
      // Get current task from worker
      clio::run::shared_ptr<Task> current_task = current_worker->GetCurrentTask();
      if (!current_task.IsNull()) {
        // Copy TaskId from current task, keep replica_id_ same, and allocate
        // new unique from counter
        TaskId new_id = current_task->task_id_;
        new_id.unique_ = counter->GetNext();
        return new_id;
      }
    }
  }

  // Fallback: Create new TaskId using counter (client mode or no current task)
  // Get system information singleton (avoid direct dereferencing)
  auto *system_info = CTP_SYSTEM_INFO;
  u32 pid = system_info ? system_info->pid_ : 0;

  // Get thread ID
  u32 tid = static_cast<u32>(CTP_THREAD_MODEL->GetTid().tid_);

  // Get next counter value for both major and unique
  u32 major = counter->GetNext();

  return TaskId(
      pid, tid, major, 0, major,
      node_id);  // replica_id_ starts at 0, unique = major for root tasks
}

RuntimeManager::~RuntimeManager() {
  if (is_initialized_) {
    // Finalize server first (stops worker threads that may be processing tasks)
    if (is_runtime_mode_) {
      ServerFinalize();
    }

    // Then finalize client (closes DEALER socket on the shared ZMQ context)
    if (is_client_mode_) {
      ClientFinalize();
    }
  }
}

namespace {
void MaybeAllowPtrace();  // defined with ServerInit below
}  // namespace

bool RuntimeManager::ClientInit() {
  HLOG(kInfo, "RuntimeManager::ClientInit");
  if (is_client_initialized_ || client_is_initializing_ ||
      runtime_is_initializing_) {
    return true;
  }

  // Set mode flags at the start
  is_client_mode_ = true;
  client_is_initializing_ = true;
  // A wedged client (the FUSE daemon above all) needs inspecting as much as a
  // wedged runtime; the allowance is opt-in by the same variable.
  MaybeAllowPtrace();

  HLOG(kDebug, "IpcManager::ClientInit");
  // Initialize configuration manager
  auto *config_manager = CLIO_CONFIG_MANAGER;
  if (!config_manager->Init()) {
    is_client_mode_ = false;
    client_is_initializing_ = false;
    return false;
  }

  HLOG(kDebug, "IpcManager::ClientInit");
  // Initialize IPC manager for client
  auto *ipc_manager = CLIO_IPC;
  if (!ipc_manager->ClientInit()) {
    is_client_mode_ = false;
    client_is_initializing_ = false;
    return false;
  }

  // Pool manager is not initialized in client mode
  // It's only needed for server/runtime mode

  // Initialize CLIO_ADMIN singleton
  // The admin container is already created by the runtime, so we just
  // construct the admin client directly with the admin pool ID
  HLOG(kDebug, "Initializing CLIO_ADMIN singleton");
  // IMPORTANT: Publish g_admin directly, NOT via the CLIO_ADMIN macro.
  // CLIO_ADMIN goes through GetGlobalPtrVar, which default-constructs; the
  // admin client must be built with kAdminPoolId instead.
  //
  // The CAS matters as much as the pool id: a plain "if null then assign" is
  // the same check-then-set that let two PoolManagers exist at once (#929).
  // Losing that race here would leave two admin clients, with the published
  // one not necessarily the one this thread went on to use.
  clio::run::admin::Client *existing_admin = g_admin.load(std::memory_order_acquire);
  if (existing_admin == nullptr) {
    HLOG(kInfo, "ClientInit: Creating admin client with kAdminPoolId={}",
         clio::run::kAdminPoolId);
    auto *fresh_admin = new clio::run::admin::Client(clio::run::kAdminPoolId);
    if (g_admin.compare_exchange_strong(existing_admin, fresh_admin,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
      HLOG(kInfo, "ClientInit: Admin client created, pool_id_={}",
           fresh_admin->pool_id_);
    } else {
      delete fresh_admin;
      HLOG(kInfo, "ClientInit: lost the admin publish race, pool_id_={}",
           existing_admin->pool_id_);
    }
  } else {
    HLOG(kInfo, "ClientInit: g_admin already exists, pool_id_={}",
         existing_admin->pool_id_);
  }

  is_client_initialized_ = true;
  is_initialized_ = true;
  client_is_initializing_ = false;
  std::atexit(RuntimeManagerCleanupAtExit);

  return true;
}

namespace {
/**
 * Restart replay of this node's pool log -- the one restart registry: every
 * durable pool (compose `restart: true`, or API-created by a client with
 * SetPersistent) is re-created here, in creation order, taking the
 * Restart() path. A fresh start forgets them instead (ServerInit clears the
 * log before the server compose): it begins a new cluster lifetime, and test
 * pools must never come back.
 * @param is_restart true for a recovering `clio_run start`, false for
 *        `clio_run start --fresh`
 */
void ReplayPoolLog(bool is_restart) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *admin = CLIO_ADMIN;
  if (!is_restart) {
    return;  // a fresh start cleared the log before its compose (ServerInit)
  }
  const auto pools = pool_manager->LoadPoolLog();
  if (pools.empty() || admin == nullptr) return;
  pool_manager->SetReplayingPools(true);
  size_t made = 0;
  for (const auto &e : pools) {
    if (!pool_manager->FindPoolByName(e.pool_name).IsNull()) {
      ++made;  // already back (e.g. from the server config's compose)
      continue;
    }
    auto fut = admin->AsyncRecreatePool(e);
    fut.Wait();
    if (fut->GetReturnCode() == 0) {
      ++made;
    } else {
      HLOG(kError, "Restart: could not re-create pool '{}' ({}): rc={}",
           e.pool_name, e.chimod_name, fut->GetReturnCode());
    }
  }
  pool_manager->SetReplayingPools(false);
  HLOG(kInfo, "Restart: {} of {} durable pool(s) back from {}", made,
       pools.size(), pool_manager->PoolLogPath());
}

#ifndef _WIN32
/**
 * The highest open-file soft limit setrlimit will accept on this platform.
 * macOS reports an unlimited hard limit (RLIM_INFINITY) but rejects a soft
 * limit above kern.maxfilesperproc with EINVAL, so asking for the hard limit
 * there fails and leaves the process at the default 256.
 * @param hard the RLIMIT_NOFILE hard limit
 * @return the target soft limit
 */
rlim_t FdLimitTarget(rlim_t hard) {
#if defined(__APPLE__)
  rlim_t cap = OPEN_MAX;
  int per_proc = 0;
  size_t len = sizeof(per_proc);
  if (sysctlbyname("kern.maxfilesperproc", &per_proc, &len, nullptr, 0) ==
          0 &&
      per_proc > 0) {
    cap = static_cast<rlim_t>(per_proc);
  }
  return hard < cap ? hard : cap;
#else
  return hard;
#endif
}
#endif

/**
 * Raise this process's open-file soft limit to its hard limit (clamped to
 * what the platform accepts, see FdLimitTarget). Every file bdev opens its
 * backing file once per worker, so an array of several disks on 16 workers
 * runs past the usual 1024 soft limit (256 on macOS), and the next member's
 * workers then fail to open it. Storage daemons raise the limit themselves.
 */
void RaiseFdLimit() {
#ifndef _WIN32
  struct rlimit rl;
  if (getrlimit(RLIMIT_NOFILE, &rl) != 0) {
    return;
  }
  const rlim_t target = FdLimitTarget(rl.rlim_max);
  if (rl.rlim_cur >= target) {
    return;
  }
  const rlim_t old = rl.rlim_cur;
  rl.rlim_cur = target;
  if (setrlimit(RLIMIT_NOFILE, &rl) == 0) {
    HLOG(kDebug, "Raised open-file limit from {} to {}", old, rl.rlim_cur);
  } else {
    HLOG(kWarning, "Could not raise the open-file limit from {} to {} ({}); "
         "file bdevs may fail to open once it is reached", old, target,
         std::strerror(errno));
  }
#endif
}
/**
 * CLIO_ALLOW_PTRACE=1: let any process of this user attach a debugger to the
 * runtime (kernel.yama.ptrace_scope=1 otherwise allows only its parent), so
 * a wedged daemon's state can be inspected in place (#1147).
 */
void MaybeAllowPtrace() {
#if defined(__linux__) && defined(PR_SET_PTRACER)
  const char *e = std::getenv("CLIO_ALLOW_PTRACE");
  if (e != nullptr && e[0] == '1') {
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
  }
#endif
}
}  // namespace

bool RuntimeManager::ServerInit() {
  if (is_runtime_initialized_ || runtime_is_initializing_ ||
      client_is_initializing_) {
    return true;
  }
  RaiseFdLimit();
  MaybeAllowPtrace();

  // Set mode flags at the start
  is_runtime_mode_ = true;
  runtime_is_initializing_ = true;

  // Initialize configuration manager first
  auto *config_manager = CLIO_CONFIG_MANAGER;
  if (!config_manager->Init()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Initialize IPC manager for server
  auto *ipc_manager = CLIO_IPC;
  if (!ipc_manager->ServerInit()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  HLOG(kDebug, "Host identification successful: {}",
       ipc_manager->GetCurrentHostname());

  // Initialize module manager first (needed for admin chimod)
  auto *module_manager = CLIO_MODULE_MANAGER;
  if (!module_manager->Init()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Start the control channel only now that every ChiMod is loaded. Its
  // thread opens its own ZMQ context, which spawns ZMQ's I/O and reaper
  // threads; started earlier, those pthread_create calls ran while this
  // thread dlopen()ed the ChiMods. Under ASan that is a crash: libasan
  // (GCC 14) allocates a new thread's context and the globals list of a
  // dlopen()ed library from the same LowLevelAllocator under two different
  // mutexes, so the two allocations can overlap, and the daemon died with
  // "CHECK failed: sanitizer_thread_registry.cpp:161 ((tctx->status)) ==
  // ((ThreadStatusInvalid))" in ControlChannelLoop -> zmq_socket while the
  // main thread was loading a module (the shutdown-battletest flake).
  // Nothing before this point needs the control channel: it carries only
  // inter-node liveness pings.
  ipc_manager->StartControlChannel();
  // Before any store is opened: a node with another build must not take part.
  if (!ipc_manager->AgreeOnProtocol()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Initialize work orchestrator before pool manager
  auto *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
  if (!work_orchestrator->Init()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Start worker threads
  if (!work_orchestrator->StartWorkers()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Initialize pool manager (server mode only) after work orchestrator
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (!pool_manager->ServerInit()) {
    is_runtime_mode_ = false;
    runtime_is_initializing_ = false;
    return false;
  }

  // Whatever happens below (success, a failed compose, an ephemeral
  // runtime), mark composition finished when ServerInit returns.
  struct ComposeDoneGuard {
    std::atomic<bool> &flag_;
    ~ComposeDoneGuard() { flag_.store(true, std::memory_order_release); }
  } compose_done_guard{compose_done_};
  // A failure from here on leaves a RUNNING server: the workers are up and the
  // pools so far exist. Mark it initialized so CLIO_RUNTIME_FINALIZE still stops
  // it, while ServerInit reports the failure. Returning without this left the
  // workers running and unreachable from finalize (ServerFinalize requires
  // is_initialized_) all the way into process teardown, where they polled
  // pinned queues CUDA was freeing: an access violation at every exit of a
  // process whose compose failed (e.g. a ChiMod that is not built).
  auto FailedRunning = [this]() {
    is_initialized_ = true;
    runtime_is_initializing_ = false;
    return false;
  };

  // Process compose section if present — unless this runtime is ephemeral
  // (--ephemeral / CLIO_EPHEMERAL), in which case it starts bare and is
  // composed explicitly (e.g. a spawned per-app runtime backed by a main
  // runtime via the fallback).
  const auto &compose_config = config_manager->GetComposeConfig();
  // A fresh start forgets the previous lifetime's durable pools BEFORE the
  // server compose runs: clearing after it (in ReplayPoolLog) also erased the
  // entries the compose had just recorded for its own `restart: true` pools,
  // so `clio_run pool start` and `compose list --restartable` could not see
  // them until the next recovering start.
  if (!is_restart_ && !config_manager->IsEphemeral()) {
    pool_manager->ClearPoolLog();
  }

  // Federations (issue #270): a recovering start restores the registry from
  // its journal, a fresh one forgets it (like the pool log). Then the
  // config's own `federations:` section is applied on top, so editing the
  // config and restarting updates them.
  if (!config_manager->IsEphemeral()) {
    auto *ipc = CLIO_IPC;
    if (is_restart_) {
      const size_t n = ipc->LoadFederationLog();
      if (n > 0) {
        HLOG(kInfo, "Restart: {} federation(s) back from {}", n,
             ipc->FederationLogPath());
      }
    } else {
      ipc->ClearFederationLog();
    }
    ipc->EnableFederationJournal();
    // An ephemeral runtime starts bare: it skips the config's federations
    // like its compose pools.
    for (const auto &fed : compose_config.federations_) {
      std::string err;
      if (ipc->ApplyFederation(fed, nullptr, &err) != 0) {
        HLOG(kError, "Compose: federation '{}' not registered: {}", fed.name,
             err);
        return FailedRunning();
      }
    }
  }
  if (config_manager->IsEphemeral() && !compose_config.pools_.empty()) {
    HLOG(kInfo,
         "Ephemeral runtime: skipping default compose ({} pools in config)",
         compose_config.pools_.size());
  }
  if (!config_manager->IsEphemeral() && !compose_config.pools_.empty()) {
    HLOG(kInfo, "Processing compose configuration with {} pools",
         compose_config.pools_.size());

    // Get admin client to process compose
    auto *admin_client = CLIO_ADMIN;
    if (!admin_client) {
      HLOG(kError, "Failed to get admin client for compose processing");
      return FailedRunning();
    }

    // Iterate over each pool configuration and create asynchronously
    for (auto pool_config : compose_config.pools_) {
      // On restart, force restart_=true so containers call Restart() instead of
      // Init()
      if (is_restart_) {
        pool_config.restart_ = true;
      }

      HLOG(kInfo, "Compose: Creating pool {} (module: {}, restart: {})",
           pool_config.pool_name_, pool_config.mod_name_, pool_config.restart_);

      // Create pool asynchronously and wait
      auto task = admin_client->AsyncCompose(pool_config);
      task.Wait();

      // Check return code
      u32 return_code = task->GetReturnCode();
      if (return_code != 0) {
        HLOG(kError,
             "Compose: Failed to create pool {} (module: {}), return code: {}",
             pool_config.pool_name_, pool_config.mod_name_, return_code);
        return FailedRunning();
      }

      HLOG(kInfo, "Compose: Successfully created pool {} (module: {})",
           pool_config.pool_name_, pool_config.mod_name_);

      // Cleanup task
    }

    HLOG(kInfo, "Compose: All {} pools created successfully",
         compose_config.pools_.size());

    // After compose, replay WAL to recover address table state from before
    // crash
    if (is_restart_) {
      HLOG(kInfo, "Replaying address table WAL for restart recovery...");
      pool_manager->ReplayAddressTableWAL();
    }
  }

  if (!config_manager->IsEphemeral()) {
    ReplayPoolLog(is_restart_);
  }

  // LEGACY migration: compose files registered in the old restart log
  // (~/.clio/restart_log.bin) by `clio_run compose start` before the pool
  // log became the one restart registry. Nothing registers there any more
  // (only entries whose file is gone are pruned):
  // on a restart their pools are re-composed with restart semantics, which
  // records them in this node's pool log like any durable compose pool.
  if (is_restart_) {
    clio::run::RestartLog restart_log;
    std::vector<std::string> containers = restart_log.LiveSet();
    if (!containers.empty()) {
      auto *admin_client = CLIO_ADMIN;
      if (!admin_client) {
        HLOG(kError, "Failed to get admin client for restart-log replay");
        return FailedRunning();
      }
      HLOG(kInfo, "Restart log: replaying {} registered container(s) from {}",
           containers.size(), restart_log.path());
      bool pruned_any = false;
      for (const auto &container_path : containers) {
        // A registered compose file can disappear out from under us (deleted,
        // moved, or on a since-unmounted volume). ConfigManager::LoadYaml is
        // fatal on a missing/unreadable file, so guard with an existence check
        // first and self-heal by pruning the dead entry from the WAL. Without
        // this, one dangling entry would abort every future startup.
        std::error_code ec;
        if (!std::filesystem::exists(container_path, ec) || ec) {
          HLOG(kWarning,
               "Restart log: registered container '{}' no longer exists; "
               "unregistering it",
               container_path);
          restart_log.AppendRm(container_path);
          pruned_any = true;
          continue;
        }
        clio::run::ConfigManager file_config;
        if (!file_config.LoadYaml(container_path)) {
          HLOG(kError, "Restart log: failed to load container '{}' (skipping)",
               container_path);
          continue;
        }
        for (auto pool_config : file_config.GetComposeConfig().pools_) {
          // Skip pools already created (e.g. also in the server compose
          // section) to avoid a double create.
          if (pool_manager->HasPool(pool_config.pool_id_)) {
            continue;
          }
          pool_config.restart_ = is_restart_;  // Restart() on recovery only.
          HLOG(kInfo, "Restart log: restarting pool {} (module: {})",
               pool_config.pool_name_, pool_config.mod_name_);
          auto task = admin_client->AsyncCompose(pool_config);
          task.Wait();
          if (task->GetReturnCode() != 0) {
            HLOG(kError, "Restart log: failed to restart pool {} (rc={})",
                 pool_config.pool_name_, task->GetReturnCode());
            // Keep restarting the remaining containers rather than aborting.
          }
        }
      }
      // Collapse the appended rm entries so dead paths don't linger in the log.
      if (pruned_any) {
        restart_log.Compact();
      }
    }
  }

  // GPU work orchestrator removed: kernels submit tasks to the CPU
  // runtime via gpu2cpu_queue and the CPU executes them through the
  // standard clio::run::Container path. No orchestrator launch needed —
  // ChiServerBootstrap{Hip,Sycl}Gpu in IpcManager::ServerInit already
  // set up the gpu2cpu_queue + gpu2cpu_copy_backend at server-init
  // time.

  // NOTE: the local server port is no longer claimed here. It is bound at the
  // very top of IpcManager::ServerInit (issue #1015), because that bind is the
  // atomic claim deciding which of several racing processes becomes this node's
  // runtime -- a decision that cannot wait until initialization is complete.

  is_runtime_initialized_ = true;
  is_initialized_ = true;
  runtime_is_initializing_ = false;
  std::atexit(RuntimeManagerCleanupAtExit);

  return true;
}

void RuntimeManager::ClientFinalize() {
  if (!is_initialized_ || !is_client_mode_) {
    return;
  }

  // An embedded process (client and runtime in one) shares the pool manager
  // and the peer connection pool with its own server. Tearing them down under
  // the running workers empties the admin pool while the network worker still
  // routes to it: every send then fails RouteLocal (Dne), is re-queued, and
  // fails again until the workers stop -- thousands of ERROR lines per clean
  // exit -- and the peers lose their DEALER connections early. Stop the server
  // first, in the order CLIO_RUNTIME_FINALIZE and ~RuntimeManager already use.
  if (is_runtime_mode_) {
    ServerFinalize();
  }

  // Leak shared-context ZMQ sockets on Windows during teardown (see
  // ServerFinalize) to avoid libzmq's WSASTARTUP signaler assertion.
  ctp::lbm::sock::SetSocketLibShutdown();

  // Finalize client components
  auto *pool_manager = CLIO_POOL_MANAGER;
  pool_manager->Finalize();
  auto *ipc_manager = CLIO_IPC;
  ipc_manager->ClientFinalize();

  is_client_mode_ = false;
  is_client_initialized_ = false;
  // Only set is_initialized_ = false if both modes are inactive
  if (!is_runtime_mode_) {
    is_initialized_ = false;
  }
}

void RuntimeManager::DrainPendingTasks(u64 timeout_ms) {
  if (!is_initialized_ || !is_runtime_mode_) {
    return;
  }
  auto *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
  auto *ipc_manager = CLIO_IPC;
  if (!work_orchestrator || !ipc_manager) {
    return;
  }

  // Sum the depth of every cross-node/client net-send queue.
  auto net_pending = [&]() -> size_t {
    size_t total = 0;
    for (u32 p = 0; p < kNetQueueNumPriorities; ++p) {
      total += ipc_manager->GetNetQueueSize(static_cast<NetQueuePriority>(p));
    }
    return total;
  };

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  u64 work_remaining = 0;
  while (true) {
    bool has_work = work_orchestrator->HasWorkRemaining(work_remaining);
    size_t pending = net_pending();
    if (!has_work && pending == 0) {
      HLOG(kDebug, "DrainPendingTasks: drained (no pending work or net tasks)");
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      HLOG(kWarning,
           "DrainPendingTasks: timed out after {} ms (work_remaining={}, "
           "net_pending={}) — proceeding with shutdown",
           timeout_ms, work_remaining, pending);
      break;
    }
    // Workers are still running here, so yield to let them finish in-flight
    // tasks and flush the net queues.
    CTP_THREAD_MODEL->Yield();
  }
}

void RuntimeManager::ServerFinalize() {
  if (!is_initialized_ || !is_runtime_mode_) {
    return;
  }

  // Mark shutdown before any transport teardown so ZeroMqTransport leaks
  // shared-context sockets on Windows instead of zmq_close-ing them (which
  // trips libzmq's signaler WSASTARTUP assert during teardown). Must precede
  // StopWorkers / ClearClientPool below.
  ctp::lbm::sock::SetSocketLibShutdown();

  // Stop the web dashboard first (issue #990). Its request handlers submit
  // tasks and wait on Futures, so they must be drained before the workers stop:
  // a handler that started after StopWorkers() would wait out its whole timeout
  // for a task nothing will ever run. Stop() waits for in-flight requests.
  if (auto *viz = CLIO_VIZ) {
    viz->Stop();
  }

  // Flush in-flight (non-periodic) tasks and the net queues while the workers
  // are still running, so client/runtime work completes on its normal path and
  // its task + Future allocations are reclaimed instead of being abandoned by
  // the abrupt StopWorkers() below. The budget is the stop grace period
  // (default 5000 ms; overridden by clio_run stop --grace-period).
  // Modules flush volatile state to durable storage first (e.g. the CTE
  // moves RAM-tier data to disk), while the workers can still run it.
  RunStopHooks();

  DrainPendingTasks(stop_grace_period_ms_.load());

  // Stop workers and finalize server components
  auto *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
  auto *ipc_manager = CLIO_IPC;
  work_orchestrator->StopWorkers();

  // Destroy all containers now: the workers are stopped (no concurrent
  // container access) but the Worker objects, event queues and transports are
  // still alive, which the ChiMod Destroy methods / coroutine machinery may
  // touch. Each container runs its Destroy method (releasing module-managed
  // state — e.g. CTE clears its maps and closes WAL files) and is then deleted
  // so ~Runtime() frees the rest (bdev RAM pages + fds, the object itself).
  // Must run before ModuleManager::Finalize() unloads the ChiMod libraries.
  // Without this the container state leaks until process exit.
  auto *pool_manager = CLIO_POOL_MANAGER;
  pool_manager->DestroyAllContainers();

  // Reset transports while Worker::EventManager objects are still alive.
  // Transports hold raw EventManager* pointers registered via
  // admin_runtime; Finalize() below destroys the workers that own them.
  if (ipc_manager) {
    ipc_manager->ClearTransports();
  }
  work_orchestrator->Finalize();

  auto *module_manager = CLIO_MODULE_MANAGER;
  module_manager->Finalize();

  // Finalize shared components (metadata-only now that containers are gone)
  pool_manager->Finalize();

  // Reap all shared memory segments before finalizing IPC
  size_t reaped = ipc_manager->WreapAllIpcs();
  if (reaped > 0) {
    HLOG(kInfo, "ServerFinalize: Reaped {} shared memory segments", reaped);
  }

  ipc_manager->ServerFinalize();

  is_runtime_mode_ = false;
  is_runtime_initialized_ = false;
  // Only set is_initialized_ = false if both modes are inactive
  if (!is_client_mode_) {
    is_initialized_ = false;
  }

  // Signal the RequestStop watchdog (if any) that teardown completed so it
  // stands down instead of force-exiting. Must be the last statement here.
  g_finalize_complete.store(true, std::memory_order_release);
}

namespace {
/** Extra time beyond the drain grace period that the stop watchdog allows the
 *  full teardown (worker joins, container destruction) before force-exiting. */
constexpr u64 kShutdownTeardownMarginMs = 15000;
/** Delay before a forced stop kills the process, letting the worker that ran
 *  the StopRuntime handler flush the task ack to the client. */
constexpr u64 kForceAckFlushMs = 500;

/**
 * Unlink this runtime's filesystem artifacts, flush coverage counters, and
 * terminate the process WITHOUT running atexit handlers or static destructors.
 * Used by the force-stop and watchdog paths, where running the normal
 * teardown is either unwanted (force) or already wedged (watchdog) — atexit
 * would re-enter ServerFinalize from a non-main thread and deadlock.
 * @param exit_code process exit code (0 = forced stop, 2 = watchdog escalation)
 */
[[noreturn]] void ForceProcessExit(int exit_code) {
  auto *ipc_manager = CLIO_IPC;
  if (ipc_manager) {
    ipc_manager->UnlinkOwnArtifacts();
  }
#ifdef CLIO_COVERAGE
  __gcov_dump();
#endif
  std::_Exit(exit_code);
}
}  // namespace

u64 RuntimeManager::AddStopHook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lk(stop_hooks_mu_);
  const u64 id = next_stop_hook_++;
  stop_hooks_[id] = std::move(hook);
  return id;
}

void RuntimeManager::RemoveStopHook(u64 id) {
  std::lock_guard<std::mutex> lk(stop_hooks_mu_);
  stop_hooks_.erase(id);
}

void RuntimeManager::RunStopHooks() {
  std::map<u64, std::function<void()>> hooks;
  {
    std::lock_guard<std::mutex> lk(stop_hooks_mu_);
    hooks.swap(stop_hooks_);
  }
  for (auto &kv : hooks) {
    try {
      kv.second();
    } catch (const std::exception &e) {
      HLOG(kError, "ServerFinalize: stop hook {} threw: {}", kv.first,
           e.what());
    }
  }
}

void RuntimeManager::RequestStop(StopMode mode, u32 grace_period_ms) {
  if (!is_runtime_mode_) {
    HLOG(kWarning, "RequestStop: ignored - not in runtime mode");
    return;
  }
  if (mode == StopMode::kGraceful && grace_period_ms == 0) {
    grace_period_ms = stop_grace_period_ms_.load();
  }
  if (stop_requested_.exchange(true)) {
    HLOG(kDebug, "RequestStop: stop already in progress");
    return;
  }
  stop_grace_period_ms_.store(grace_period_ms);

  if (mode == StopMode::kForce) {
    HLOG(kInfo, "RequestStop: forced stop - process exits in {} ms",
         kForceAckFlushMs);
    std::thread([]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(kForceAckFlushMs));
      ForceProcessExit(0);
    }).detach();
    return;
  }

  HLOG(kInfo,
       "RequestStop: graceful stop requested (grace period: {} ms); main loop "
       "will run the full teardown",
       grace_period_ms);
  // Watchdog: guarantee the process dies even if the graceful teardown wedges
  // (stuck worker join, hung container destroy). Uses stderr instead of HLOG
  // at escalation time — the logging system may be part of what wedged.
  const u64 deadline_ms =
      static_cast<u64>(grace_period_ms) + kShutdownTeardownMarginMs;
  // Captures nothing but the deadline: `this` must not outlive the exit path
  // into a detached thread (see g_finalize_complete).
  g_finalize_complete.store(false, std::memory_order_release);
  std::thread([deadline_ms]() {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(deadline_ms);
    while (std::chrono::steady_clock::now() < deadline) {
      if (g_finalize_complete.load(std::memory_order_acquire)) {
        return;  // teardown finished; normal process exit proceeds
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::fprintf(stderr,
                 "RequestStop watchdog: graceful teardown exceeded %llu ms - "
                 "forcing exit (code 2)\n",
                 static_cast<unsigned long long>(deadline_ms));
    ForceProcessExit(2);
  }).detach();
}

bool RuntimeManager::IsStopRequested() const { return stop_requested_.load(); }

bool RuntimeManager::IsInitialized() const { return is_initialized_; }

bool RuntimeManager::IsClient() const { return is_client_mode_; }

bool RuntimeManager::IsRuntime() const { return is_runtime_mode_; }

const std::string &RuntimeManager::GetCurrentHostname() const {
  auto *ipc_manager = CLIO_IPC;
  return ipc_manager->GetCurrentHostname();
}

u64 RuntimeManager::GetNodeId() const {
  auto *ipc_manager = CLIO_IPC;
  return ipc_manager->GetNodeId();
}

bool RuntimeManager::IsInitializing() const {
  return client_is_initializing_ || runtime_is_initializing_;
}

}  // namespace clio::run
