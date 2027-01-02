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
 * IPC manager implementation
 */

// Guarded for the same reason gpu_api.h guards it: execinfo.h is glibc/BSD and
// MSVC has none, so an unguarded include fails the Windows build of
// clio_run_cxx outright ("C1083: Cannot open include file: 'execinfo.h'").
// The one call site -- an opt-in CLIO_SHM_TRACE diagnostic -- carries the same
// guard and degrades to a line saying the backtrace is unavailable there.
#if defined(__has_include)
#if __has_include(<execinfo.h>)
#define CLIO_RUN_HAS_EXECINFO 1
#include <execinfo.h>
#endif
#endif
#ifndef CLIO_RUN_HAS_EXECINFO
#define CLIO_RUN_HAS_EXECINFO 0
#endif

#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/evlat.h"

#include <clio_ctp/lightbeam/transport_factory_impl.h>
#include <zmq.h>
#include <limits>

#include <algorithm>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "clio_runtime/admin.h"
#include "clio_runtime/admin/admin_client.h"
#include "clio_runtime/manager.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/container.h"
#include "clio_runtime/local_task_archives.h"
#include "clio_runtime/pool_manager.h"
#include "clio_runtime/runtime_pid_record.h"
#include "clio_runtime/scheduler/scheduler_factory.h"
#include "clio_runtime/task_archives.h"
#include "clio_ctp/util/msan.h"

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM
#include <clio_ctp/util/gpu_api.h>
#endif

// Global pointer variable definition for IPC manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_CC(clio::run::IpcManager, g_ipc_manager);

/* Interruptible wait between liveness probes.
 *
 * The probe used to nap with a plain 1s sleep, which ClientFinalize's join()
 * then had to sit through: EVERY client process paid up to a full second at
 * exit, no matter how little work it did. That is invisible in a long-running
 * application and lethal in a fan-out of short ones -- the netCDF-C tool tests
 * spawn hundreds of one-file ncgen/ncdump processes, and a ~1s floor per
 * process turned a 10s test into a ctest timeout (ncdump/tst_ncgen4 and
 * friends). The condition variable lets the shutdown store wake the probe
 * immediately while keeping the idle cost at one wakeup per second.
 *
 * Deliberately file-scope rather than IpcManager members: ipc_manager.h is
 * included by every client of the runtime, and growing the class changes its
 * layout -- any .so not rebuilt in the same pass then disagrees about where
 * every following member lives, which shows up as a lock taken on the wrong
 * address and a hang that looks nothing like its cause. There is one
 * IpcManager per process (the g_ipc_manager global), so a process-wide pair is
 * exactly as precise as members would be. */
static std::mutex g_heartbeat_mtx;
static std::condition_variable g_heartbeat_cv;

namespace clio::run {

/** Whether an address names this machine's loopback interface. */
static bool IsLoopbackAddr(const std::string &addr) {
  return addr == "localhost" || addr == "::1" || addr.rfind("127.", 0) == 0;
}

// Bind address for the server sockets that are not tied to a hostfile entry:
// the client ROUTER, each client's response listener, the control channel, and
// node 0 of a single-node runtime. Keep all bind sites going through this.
//
// The runtime does not authenticate peers or clients, so the default is
// loopback and listening on the network is opt-in:
//   1. CLIO_BIND_ADDR, when set, always wins. Set it (for example to 0.0.0.0)
//      to serve clients on other hosts from a single-node runtime.
//   2. CLIO_TEST_MODE: loopback, as before.
//   3. A configured hostfile (multi-node): 0.0.0.0, unchanged, because peers
//      and failover clients connect to every node. Multi-node deployments
//      stay reachable until peers authenticate.
//   4. A client of a runtime on another host (CLIO_SERVER_ADDR is not
//      loopback): 0.0.0.0, so the runtime can dial back to this client's
//      response listener.
//   5. Otherwise: loopback. (This used to be 0.0.0.0.)
static std::string DefaultServerBindAddr() {
  if (const char *env = clio::run::env::GetCompat("BIND_ADDR")) {
    if (*env) return std::string(env);
  }
  if (const char *tm = clio::run::env::GetCompat("TEST_MODE")) {
    if (*tm && std::string(tm) != "0") return std::string("127.0.0.1");
  }
  if (ConfigManager *config = CLIO_CONFIG_MANAGER) {
    if (!config->GetHostfilePath().empty()) return std::string("0.0.0.0");
    const std::string server = config->GetServerAddr();
    if (!server.empty() && !IsLoopbackAddr(server)) {
      return std::string("0.0.0.0");
    }
  }
  return std::string("127.0.0.1");
}

// True for bind addresses that can only ever serve this machine. A loopback
// listener is single-node by construction: no process on another host can
// reach it, so there is no such thing as a loopback-bound cluster peer.
static bool IsLoopbackBindAddr(const std::string &addr) {
  return addr == "localhost" || addr == "::1" ||
         addr.compare(0, 4, "127.") == 0;
}

// ChiServerBootstrap{Hip,Sycl}Gpu are defined in the GPU companion lib
// (clio_run_cxx_gpu) and called from ServerInit below. Declare them at
// namespace scope (not block scope) so MSVC mangles the references as
// clio::run::ChiServerBootstrap*Gpu to match the GPU lib's exports — a
// block-scope `extern` declaration binds to the global namespace on MSVC
// (it binds to the enclosing namespace on GCC, which is why it worked there).
CLIO_RUN_GPU_API bool ChiServerBootstrapHipGpu(IpcManager *self,
                                               u32 queue_depth,
                                               size_t backend_bytes);
CLIO_RUN_GPU_API bool ChiServerBootstrapSyclGpu(IpcManager *self,
                                                u32 queue_depth,
                                                size_t backend_bytes);

namespace {

// Issue #482: libzmq's TCP-loopback engine on macOS fails to route ROUTER
// replies back to a connected DEALER (zmq_send -> EHOSTUNREACH) even though the
// ZMTP handshake succeeds, which blocks every same-host client that reaches the
// runtime over the local client ROUTER (the port+3 endpoint). libzmq's ipc://
// (unix-domain) transport carries the identical ROUTER/DEALER identity routing
// but over a different engine that is not affected. So run the LOCAL
// client<->runtime ROUTER/DEALER over ipc:// there. The cross-node ROUTER (the
// main port) is untouched, so multi-node TCP is unaffected; on Linux/Windows
// nothing changes. Override the platform default with CLIO_ZMQ_LOCAL_IPC=0/1.
inline bool UseLocalZmqIpc() {
  if (const char *env = clio::run::env::GetCompat("ZMQ_LOCAL_IPC")) {
    return *env != '\0' && std::strcmp(env, "0") != 0;
  }
#ifdef __APPLE__
  return true;
#else
  return false;
#endif
}

// Unix-domain socket path for the local ZMQ ROUTER/DEALER. Distinct from the
// non-ZMQ SocketTransport endpoint (clio_<port>.ipc) so the two local
// servers never collide.
inline std::string LocalZmqIpcPath(u32 port) {
  return ctp::SystemInfo::GetMemfdPath(
      "clio_zmq_" + std::to_string(port + 3) + ".ipc");
}

/**
 * Whether a client's control path to its local runtime is the unix
 * SocketTransport (as ClientInit builds it) rather than a ZMQ DEALER.
 * @param mode the client's IPC mode
 * @return true for IPC mode, and for every local mode where UseLocalZmqIpc
 */
inline bool ControlUsesSocket(IpcMode mode) {
  return mode == IpcMode::kIpc || UseLocalZmqIpc();
}

}  // namespace

// Host struct methods

// IpcManager methods

// Constructor and destructor removed - handled by CTP singleton pattern

// Auto-select the fastest client IPC transport that is actually usable, when
// CLIO_IPC_MODE is unset. Probe order (fastest first, issue #768):
//
//   1. SHM  -- a same-host runtime always creates its main shared segment
//              (ServerInitShm is unconditional), so the segment existing means
//              a local server is up and the shared-memory data path is usable.
//   2. IPC  -- a unix-domain (AF_UNIX) socket the server bound for the local
//              control path; only present when the server itself runs in IPC
//              mode (or on macOS, issue #482). Probed by the socket file.
//   3. TCP  -- always available; the cross-host and last-resort fallback.
//
// The probes are cheap and side-effect free (an open/close on the segment
// handle; a filesystem stat on the socket path). An explicit CLIO_IPC_MODE
// bypasses this entirely.
IpcMode IpcManager::SelectBestIpcMode() {
  ConfigManager *config = CLIO_CONFIG_MANAGER;

  // Both probes look in the per-user memfd dir. If another user controls it,
  // what is found there is not this user's runtime.
  switch (ctp::SystemInfo::CheckMemfdDir()) {
    case ctp::SystemInfo::MemfdDirState::kPrivate:
      break;
    case ctp::SystemInfo::MemfdDirState::kMissing:
      HLOG(kDebug, "SelectBestIpcMode: no memfd dir -> TCP");
      return IpcMode::kTcp;
    case ctp::SystemInfo::MemfdDirState::kUnsafe:
      HLOG(kWarning,
           "SelectBestIpcMode: {} is not a private directory of this user; "
           "using TCP",
           ctp::SystemInfo::GetMemfdDir());
      return IpcMode::kTcp;
  }

  // 1. SHM: is the server's main segment present on this host?
  if (config) {
    std::string main_seg = config->GetSharedMemorySegmentName(kMainSegment);
    if (ctp::SystemInfo::SharedMemoryExists(main_seg)) {
      HLOG(kDebug, "SelectBestIpcMode: SHM segment '{}' present -> SHM",
           main_seg);
      return IpcMode::kShm;
    }
    HLOG(kDebug, "SelectBestIpcMode: SHM segment '{}' absent", main_seg);
  }

  // 2. IPC: did the server bind a local unix-domain socket?
  u32 port = GetEffectivePort();
  std::string ipc_path =
      ctp::SystemInfo::GetMemfdPath("clio_" + std::to_string(port) + ".ipc");
  std::error_code ec;
  if (std::filesystem::exists(ipc_path, ec) && !ec) {
    HLOG(kDebug, "SelectBestIpcMode: IPC socket '{}' present -> IPC", ipc_path);
    return IpcMode::kIpc;
  }
  HLOG(kDebug, "SelectBestIpcMode: IPC socket '{}' absent", ipc_path);

  // 3. TCP: always available.
  HLOG(kDebug, "SelectBestIpcMode: falling back to TCP");
  return IpcMode::kTcp;
}

bool IpcManager::ClientInit() {
  HLOG(kDebug, "IpcManager::ClientInit");
  if (is_initialized_) {
    return true;
  }
  // A genuine (re)initialisation builds fresh transports, so clear the
  // finalized flag (issue #970). Deliberately AFTER the early return above:
  // when ClientInit is a no-op because the manager is already initialised, the
  // transports torn down by a previous ClientFinalize are NOT rebuilt, and a
  // wait on them must keep failing fast rather than parking forever.
  client_finalized_.store(false, std::memory_order_release);
  std::random_device rng;
  client_inc_ = static_cast<u64>(rng()) << 32 | rng();
  // Optional Windows timer-resolution bump (CLIO_WIN_TIMER_MS, issue #768).
  ctp::SystemInfo::RequestTimerResolutionFromEnv();

  // Resolve the client IPC mode. An explicit CLIO_IPC_MODE forces that exact
  // transport (no probing); when unset, auto-select the fastest path that is
  // actually available. On this host a same-host SHM round-trip is ~190x
  // faster than TCP and ~5x faster than the unix-socket path (issue #768), so
  // defaulting to TCP left the slowest transport as the default.
  if (const char *ipc_mode_env = clio::run::env::GetCompat("IPC_MODE")) {
    std::string mode_str(ipc_mode_env);
    if (mode_str == "SHM" || mode_str == "shm") {
      ipc_mode_ = IpcMode::kShm;
    } else if (mode_str == "IPC" || mode_str == "ipc") {
      ipc_mode_ = IpcMode::kIpc;
    } else {
      ipc_mode_ = IpcMode::kTcp;
    }
    HLOG(kInfo, "IpcManager::ClientInit: IPC mode = {} (from CLIO_IPC_MODE)",
         ipc_mode_ == IpcMode::kShm   ? "SHM"
         : ipc_mode_ == IpcMode::kIpc ? "IPC"
                                      : "TCP");
  } else {
    ipc_mode_ = SelectBestIpcMode();
    HLOG(kInfo, "IpcManager::ClientInit: IPC mode = {} (auto-selected)",
         ipc_mode_ == IpcMode::kShm   ? "SHM"
         : ipc_mode_ == IpcMode::kIpc ? "IPC"
                                      : "TCP");
  }

  // SHM and IPC reach the runtime through the per-user memfd dir (and so does
  // the local control socket on macOS); refuse a dir another user controls.
  if ((ipc_mode_ != IpcMode::kTcp || UseLocalZmqIpc()) &&
      !ctp::SystemInfo::EnsureMemfdDir()) {
    HLOG(kError,
         "IpcManager::ClientInit: {} is not a private directory of this user",
         ctp::SystemInfo::GetMemfdDir());
    return false;
  }

  // Parse retry timeout environment variable
  // Semantics: 0 = fail immediately, -1 = wait forever, >0 = timeout in seconds
  const char *retry_env = clio::run::env::GetCompat("CLIENT_RETRY_TIMEOUT");
  if (retry_env) {
    client_retry_timeout_ = static_cast<float>(std::atof(retry_env));
  }
  HLOG(kInfo, "IpcManager::ClientInit: retry_timeout = {}s",
       client_retry_timeout_);

  // Parse CLIO_CLIENT_TRY_NEW_SERVERS environment variable
  const char *try_new_env = clio::run::env::GetCompat("CLIENT_TRY_NEW_SERVERS");
  if (try_new_env) {
    client_try_new_servers_ = std::atoi(try_new_env);
  }
  HLOG(kInfo, "IpcManager::ClientInit: try_new_servers = {}",
       client_try_new_servers_);

  // Load hostfile so Phase 2 failover has hosts to try
  if (client_try_new_servers_ > 0) {
    if (LoadHostfile()) {
      HLOG(kInfo, "IpcManager::ClientInit: Loaded {} hosts from hostfile",
           GetNumHosts());
    } else {
      HLOG(kWarning, "IpcManager::ClientInit: Failed to load hostfile, "
           "Phase 2 failover will be disabled");
    }
  }

  // Create lightbeam transport for client-server communication
  {
    auto *config = CLIO_CONFIG_MANAGER;
    // Effective port: a fallback client connects to the MAIN runtime's port.
    u32 port = GetEffectivePort();

    if (ipc_mode_ == IpcMode::kIpc || UseLocalZmqIpc()) {
      // Unix-domain SocketTransport for the client<->runtime control path.
      //
      // IPC mode always uses it. On macOS (issue #482) every other local mode
      // uses it too: the ZMQ ROUTER->DEALER reply path is broken cross-process
      // on macOS 14+ even over ipc:// (the in-process #490 ipc:// workaround did
      // not fix the cross-process case -- the daemon receives the request and
      // the reply reports no error but never reaches the client's DEALER). This
      // connection-oriented unix socket routes replies back over the same fd
      // with no identity routing, so it is unaffected; the kIpc transport tests
      // (cr_ipc_transport_ipc, cr_client_retry_*_ipc) pass on macOS 14+. Only
      // the control path moves -- ipc_mode_ is unchanged, so SHM mode keeps its
      // shared-memory data path and the mode assertions still hold.
      ctp::SystemInfo::EnsureMemfdDir();
      std::string ipc_path =
          ctp::SystemInfo::GetMemfdPath("clio_" + std::to_string(port) + ".ipc");
      try {
        SetControlTransport(ctp::lbm::TransportFactory::Get(
            ipc_path, ctp::lbm::TransportType::kSocket,
            ctp::lbm::TransportMode::kClient, "ipc", 0));
        HLOG(kInfo, "IpcManager: IPC transport connected to {}", ipc_path);
      } catch (const std::exception &e) {
        HLOG(kError,
             "IpcManager::ClientInit: Failed to create IPC transport: {}",
             e.what());
        return false;
      }
    } else {
      // TCP mode: ZMQ DEALER transport
      try {
        SetControlTransport(ctp::lbm::TransportFactory::Get(
            config->GetServerAddr(), ctp::lbm::TransportType::kZeroMq,
            ctp::lbm::TransportMode::kClient, "tcp", port + 3));
        HLOG(kInfo, "IpcManager: DEALER transport connected to port {}",
             port + 3);
      } catch (const std::exception &e) {
        HLOG(kError,
             "IpcManager::ClientInit: Failed to create DEALER transport: {}",
             e.what());
        return false;
      }

      // Decoupled response path: bind an ephemeral ROUTER on which this client
      // receives task responses, independent of the request DEALER above. Its
      // OS-assigned port is advertised to the runtime via client_port_ so the
      // runtime opens a dedicated dial-back connection (see RecvIn). This
      // keeps the client's RX off the request socket — no shared sock_mtx_
      // between send and recv.
      //
      // Constructed directly (not via the factory) for two reasons: (1) the
      // factory maps port 0 -> 8192, but we need a genuinely OS-assigned
      // ephemeral port so multiple clients on one host don't collide; (2) it
      // must bind on the shared, leaked-at-exit ZMQ context (use_shared_ctx)
      // — a ROUTER on its own owned context would zmq_ctx_destroy at clean exit
      // and abort on Windows (libzmq signaler WSASTARTUP assertion).
#if CTP_ENABLE_ZMQ
      try {
        client_response_listener_ = ctp::lbm::TransportPtr(
            new ctp::lbm::ZeroMqTransport(ctp::lbm::TransportMode::kServer,
                                          DefaultServerBindAddr(), "tcp",
                                          /*port=*/0,
                                          /*use_shared_ctx=*/true));
        client_response_port_ = client_response_listener_->GetBoundPort();
        HLOG(kInfo, "IpcManager: client response listener bound to port {}",
             client_response_port_);
      } catch (const std::exception &e) {
        HLOG(kError,
             "IpcManager::ClientInit: Failed to bind response listener: {}",
             e.what());
        return false;
      }
#endif
    }

    zmq_recv_running_.store(true);
    zmq_recv_thread_ = std::thread([this]() { RecvZmqClientThread(); });
  }

  // Initialize CTP TLS key for task counter before calling WaitForLocalServer,
  // which calls CreateTaskId(). Without the key registered first, GetTls() on
  // the zero-initialized key may return a stale/freed pointer → crash.
  // Guard against re-creating the global key: a fallback runtime brings up a
  // second IpcManager (client) inside a process that already created it.
  if (!chi_task_counter_key_created_) {
    CTP_THREAD_MODEL->CreateTls<TaskCounter>(chi_task_counter_key_, nullptr);
    chi_task_counter_key_created_ = true;
  }
  auto *tls_counter = new TaskCounter();
  CTP_THREAD_MODEL->SetTls(chi_task_counter_key_, tls_counter);

  // CLIO_WAIT_SERVER is read once, here. WaitForLocalServer used to re-read
  // it on every call, which overrode the short per-attempt caps the
  // reconnect paths set -- a client with CLIO_WAIT_SERVER=60 spent a full
  // minute per reconnect attempt against a dead runtime.
  // Semantics: 0 = fail immediately, -1 = wait forever, >0 = seconds.
  if (const char *wait_env = clio::run::env::GetCompat("WAIT_SERVER")) {
    wait_server_timeout_ = static_cast<float>(std::atof(wait_env));
  }

  // Wait for local server using lightbeam transport
  if (!WaitForLocalServer()) {
    HLOG(kError, "CRITICAL ERROR: Cannot connect to local server.");
    HLOG(kError, "Client initialization failed. Exiting.");
    zmq_recv_running_.store(false);
    if (zmq_recv_thread_.joinable()) zmq_recv_thread_.join();
    SetControlTransport(nullptr);
    return false;
  }

  // Start heartbeat thread for server liveness detection
  server_alive_.store(true);
  heartbeat_running_.store(true);
  heartbeat_thread_ = std::thread([this]() { HeartbeatThread(); });

  // Create TLS key for current worker if not already created.
  // Must happen before any CoRwLock/CoMutex operations (e.g. IncreaseClientShm).
  // Server mode creates it earlier in WorkOrchestrator::Init.
  if (!chi_cur_worker_key_created_) {
    CTP_THREAD_MODEL->CreateTls<Worker>(chi_cur_worker_key_, nullptr);
    chi_cur_worker_key_created_ = true;
  }
  CTP_THREAD_MODEL->SetTls(chi_cur_worker_key_,
                            static_cast<Worker *>(nullptr));

  // SHM mode: Attach to main SHM segment and initialize queues
  if (ipc_mode_ == IpcMode::kShm) {
    if (!ClientInitShm()) {
      return false;
    }
    if (!ClientInitQueues()) {
      return false;
    }
    shm_generation_ = GetConnectedGeneration();

    // Create per-process shared memory for client allocations
    auto *config = CLIO_CONFIG_MANAGER;
    size_t initial_size =
        config && config->IsValid()
            ? config->GetMemorySegmentSize(kClientDataSegment)
            : ctp::Unit<size_t>::Megabytes(256);  // Default 256MB
    if (!IncreaseClientShm(initial_size)) {
      HLOG(
          kError,
          "IpcManager::ClientInit: Failed to create per-process shared memory");
      return false;
    }

    // Create SHM lightbeam transports for client-side transport
    shm_send_transport_ = ctp::lbm::TransportFactory::Get(
        "", ctp::lbm::TransportType::kShm, ctp::lbm::TransportMode::kClient);
    shm_recv_transport_ = ctp::lbm::TransportFactory::Get(
        "", ctp::lbm::TransportType::kShm, ctp::lbm::TransportMode::kServer);

    // Start the dedicated SHM response recv thread: it drains shm_out_server_
    // and wakes waiters (the SHM analogue of zmq_recv_thread_). App threads now
    // block on their EventManager in RecvOut instead of polling a per-thread
    // ring, so this thread MUST be running before any response can land.
    shm_recv_running_.store(true);
    shm_recv_thread_ = std::thread([this]() { RecvShmClientThread(); });
  }

  // Default host until identified
  this_host_ = Host();

  // Task counter TLS key was already created before WaitForLocalServer (above).
  // Do NOT create it again here — doing so leaks the previous pthread key and
  // causes all TLS operations to collide on key 0.

  // Create scheduler using factory
  auto *config = CLIO_CONFIG_MANAGER;
  if (config && config->IsValid()) {
    std::string sched_name = config->GetLocalSched();
    scheduler_ = SchedulerFactory::Get(sched_name);
    HLOG(kDebug, "Scheduler initialized: {}", sched_name);
  }

  is_initialized_ = true;
  return true;
}

bool IpcManager::ServerInit() {
  // Optional Windows timer-resolution bump (CLIO_WIN_TIMER_MS, issue #768).
  ctp::SystemInfo::RequestTimerResolutionFromEnv();
  if (is_initialized_) {
    return true;
  }

  // CLIO_FORCE_NET (legacy CLIO_FORCE_NET also honored via GetCompat):
  // when set to anything non-empty, every task whose PoolQuery isn't
  // explicitly Local() is routed via the network path even on a
  // single-node deployment. Used by the bench to stress the ZMQ
  // serialize/send/recv loop without needing a real multi-node
  // setup.  Read once here; IsTaskLocal consults force_net_ on the
  // hot path.
  if (const char *env = clio::run::env::GetCompat("FORCE_NET")) {
    if (*env != '\0' && std::strcmp(env, "0") != 0) {
      force_net_ = true;
      HLOG(kInfo, "IpcManager: CLIO_FORCE_NET=1 — routing all non-Local "
                  "tasks via network path");
    }
  }

  // Create chi_cur_worker_key_ TLS key early in server path.
  // ServerInitGpuQueues() calls RegisterGpuAllocator() which acquires a
  // CoRwLock, which calls GetCurrentLockOwnerId() → pthread_getspecific().
  // Without a valid TLS key, pthread_getspecific(0) returns a garbage pointer
  // that crashes on dereference.  WorkOrchestrator::Init() normally creates
  // this key, but it runs after ServerInit(), so we create it here first.
  if (!chi_cur_worker_key_created_) {
    CTP_THREAD_MODEL->CreateTls<Worker>(chi_cur_worker_key_, nullptr);
    chi_cur_worker_key_created_ = true;
  }
  CTP_THREAD_MODEL->SetTls(chi_cur_worker_key_, static_cast<Worker *>(nullptr));

  // Segments, the IPC socket and the pid record all go in the per-user memfd
  // dir. Its default name under /tmp is predictable, so another user may have
  // created it first; do not start in a dir this user does not own.
  if (!ctp::SystemInfo::EnsureMemfdDir()) {
    HLOG(kError,
         "IpcManager::ServerInit: {} is not a private directory of this user; "
         "refusing to start",
         ctp::SystemInfo::GetMemfdDir());
    return false;
  }

  // Clear leftover shared memory segments from previous runs
  ClearUserIpcs();

  // Initialize memory segments for server
  if (!ServerInitShm()) {
    return false;
  }

  // Claim the local server port before ANY state is created (issue #1015).
  // Binding it is a kernel-level atomic claim, which makes it the natural
  // mutual exclusion between processes racing to become this node's runtime:
  // exactly one can win, and the losers fall back to attaching as clients.
  //
  // Placement is load-bearing at BOTH ends. It must come after the
  // chi_cur_worker_key_ setup above -- binding takes a lock, and lock
  // acquisition reads that TLS key, so claiming the port any earlier
  // dereferences a garbage pointer and kills the daemon on startup. And it must
  // come before ClearUserIpcs and everything after it: those steps are
  // non-transactional with no rollback, and reaching the end of this function
  // sets is_initialized_, which makes a later ClientInit a no-op that reports
  // success -- a loser that got that far would report a healthy client attached
  // to a runtime that does not exist.
  //
  // Nothing polls local_transport_; it exists to hold the port. So claiming it
  // here costs nothing and does not expose a half-built runtime to clients.
  if (!StartLocalServer()) {
    HLOG(kInfo,
         "IpcManager::ServerInit: local server port is already bound - "
         "this process will not be the runtime");
    return false;
  }


  // Publish this runtime's pid as soon as its segments exist, and withdraw it
  // in UnlinkOwnArtifacts when they go: the record's lifetime brackets the
  // segments' exactly like the /proc/<pid>/fd symlink Linux memfds carry. It
  // is what `clio_run stop`/`status` fall back to on platforms whose segments
  // are plain files naming no owner (macOS/BSD) — including against a runtime
  // that wedges partway through this ServerInit.
  if (ConfigManager *config = CLIO_CONFIG_MANAGER) {
    WriteRuntimePidRecord(config->GetPort(),
                          static_cast<int>(ctp::SystemInfo::GetPid()));
  }

  // Initialize priority queues
  if (!ServerInitQueues()) {
    return false;
  }

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM
  // CUDA / ROCm slim path: GPU is a pure task producer that pushes onto
  // gpu2cpu_queue. The bootstrap mirrors the SYCL one — pinned host
  // gpu2cpu_queue + gpu2cpu_copy_backend, on-device GpuTaskQueue
  // construction. Source lives in src/gpu/gpu2cpu_init_hip.cc and is
  // compiled by nvcc/hipcc so the kernel launch syntax resolves.
  // (Device-aware memcpy is now ctp::DeviceAwareMemcpy in gpu_api.h.)
  {
    ConfigManager *config = CLIO_CONFIG_MANAGER;
    // ONE lane serves every block on the GPU, so it must be sized for the
    // whole device, not for a single producer. The generic runtime depth is
    // sized for CPU lanes (one per worker); reusing it here let a burst of
    // faults overrun the ring, and an overrun is unrecoverable because a
    // dropped task leaves its kernel waiting on a completion that will never
    // come. Entries are ~32 bytes against a 16 MB backend, so a deep ring
    // costs ~2 MB and removes the cliff.
    constexpr u32 kGpuQueueDepth = 64 * 1024;
    u32 queue_depth =
        (config->GetQueueDepth() > kGpuQueueDepth) ? config->GetQueueDepth()
                                                  : kGpuQueueDepth;
    constexpr size_t kHipClientBackendBytes = 64 * 1024 * 1024;  // 64 MB
    if (!ChiServerBootstrapHipGpu(this, queue_depth,
                                   kHipClientBackendBytes)) {
      return false;
    }
  }
#elif CTP_ENABLE_SYCL
  // SYCL backend: same shape as the CUDA/HIP path above. Bootstrap
  // helper lives in clio_run_cxx_gpu (gpu2cpu_init_sycl.cc) — call
  // into it via a free function with normal linkage; both libraries
  // see the same IpcManager layout because CTP_ENABLE_SYCL=1 is set
  // on both.
  {
    ConfigManager *config = CLIO_CONFIG_MANAGER;
    // ONE lane serves every block on the GPU, so it must be sized for the
    // whole device, not for a single producer. The generic runtime depth is
    // sized for CPU lanes (one per worker); reusing it here let a burst of
    // faults overrun the ring, and an overrun is unrecoverable because a
    // dropped task leaves its kernel waiting on a completion that will never
    // come. Entries are ~32 bytes against a 16 MB backend, so a deep ring
    // costs ~2 MB and removes the cliff.
    constexpr u32 kGpuQueueDepth = 64 * 1024;
    u32 queue_depth =
        (config->GetQueueDepth() > kGpuQueueDepth) ? config->GetQueueDepth()
                                                  : kGpuQueueDepth;
    constexpr size_t kSyclClientBackendBytes = 64 * 1024 * 1024;  // 64 MB
    if (!ChiServerBootstrapSyclGpu(this, queue_depth,
                                    kSyclClientBackendBytes)) {
      return false;
    }
  }
#endif

  // Identify this host
  if (!IdentifyThisHost()) {
    HLOG(kError, "Warning: Could not identify host, using default node ID");
    this_host_ = Host();  // Default constructor gives node_id = 0
  } else {
    HLOG(kDebug, "Node ID identified: {}", this_host_.node_id);
  }

  // Initialize CTP TLS key for task counter (needed for CreateTaskId in
  // runtime). Guarded so a later fallback-client bring-up in this process does
  // not re-create the global key.
  if (!chi_task_counter_key_created_) {
    CTP_THREAD_MODEL->CreateTls<TaskCounter>(chi_task_counter_key_, nullptr);
    chi_task_counter_key_created_ = true;
  }

  // Create scheduler using factory
  auto *config = CLIO_CONFIG_MANAGER;
  if (config && config->IsValid()) {
    std::string sched_name = config->GetLocalSched();
    scheduler_ = SchedulerFactory::Get(sched_name);
    HLOG(kDebug, "Scheduler initialized: {}", sched_name);
  }

  // ManyToOne collective batch/aggregation manager (leader-side).
  batch_manager_ = std::make_unique<BatchManager>(this);

  // Create lightbeam transports for client task reception.
  // This is all-or-nothing: ServerInit fails if ANY bind fails. The port
  // cluster is: base (main ROUTER), base+1 (local), base+3 (client ROUTER).
  // A partial bind leaves the runtime half-initialized and unusable (issue
  // #725).
  {
    u32 port = config->GetPort();
    std::string router_bind = DefaultServerBindAddr();

    try {
      // TCP ROUTER server on port+3. Bind via DefaultServerBindAddr so it
      // honors CLIO_BIND_ADDR / loopback-under-test-mode and never defaults to
      // 0.0.0.0 (which trips the Windows Defender Firewall prompt on the ROUTER
      // port even when the main server is on loopback).
      if (UseLocalZmqIpc()) {
        // macOS (issue #482): bind the local client ROUTER on an ipc:// unix
        // socket so replies route reliably; same-host clients connect their
        // DEALER to the matching path. Cross-node clients are served by the
        // main net ROUTER, which is unaffected.
        ctp::SystemInfo::EnsureMemfdDir();
        std::string zmq_ipc = LocalZmqIpcPath(port);
        client_tcp_transport_ = ctp::lbm::TransportFactory::Get(
            zmq_ipc, ctp::lbm::TransportType::kZeroMq,
            ctp::lbm::TransportMode::kServer, "ipc", 0);
        HLOG(kInfo, "IpcManager: client ZMQ ROUTER bound on ipc {}", zmq_ipc);
      } else {
        client_tcp_transport_ = ctp::lbm::TransportFactory::Get(
            router_bind, ctp::lbm::TransportType::kZeroMq,
            ctp::lbm::TransportMode::kServer, "tcp", port + 3);
        HLOG(kInfo, "IpcManager: TCP ROUTER transport bound on {}:{}",
             router_bind, port + 3);
      }
      if (!client_tcp_transport_) {
        HLOG(kError,
             "IpcManager::ServerInit: failed to bind the client ROUTER on "
             "port {} (base+3). The runtime needs ports {}, {} and {} "
             "together; refusing to start half-bound.",
             port + 3, port, port + 1, port + 3);
        return false;
      }
    } catch (const std::exception &e) {
      HLOG(kError,
           "IpcManager::ServerInit: failed to bind the client ROUTER on port "
           "{} (base+3): {}. The runtime needs ports {}, {} and {} together; "
           "refusing to start half-bound.",
           port + 3, e.what(), port, port + 1, port + 3);
      return false;
    }

    try {
      // IPC server on Unix domain socket. Ensure the per-user bookkeeping
      // directory exists first -- on Windows it lives under %TEMP% and is
      // not created by default, so binding the socket would otherwise fail.
      ctp::SystemInfo::EnsureMemfdDir();
      std::string ipc_path =
          ctp::SystemInfo::GetMemfdPath("clio_" + std::to_string(port) + ".ipc");
      client_ipc_transport_ = ctp::lbm::TransportFactory::Get(
          ipc_path, ctp::lbm::TransportType::kSocket,
          ctp::lbm::TransportMode::kServer, "ipc", 0);
      HLOG(kInfo, "IpcManager: IPC lightbeam server bound on {}", ipc_path);
      if (!client_ipc_transport_) {
        HLOG(kError,
             "IpcManager::ServerInit: failed to bind the IPC server at {}; "
             "refusing to start half-bound.",
             ipc_path);
        return false;
      }
    } catch (const std::exception &e) {
      HLOG(kError,
           "IpcManager::ServerInit: failed to bind the IPC server: {}; "
           "refusing to start half-bound.",
           e.what());
      return false;
    }
  }

  is_initialized_ = true;
  // The control channel thread is NOT started here: RuntimeManager::ServerInit
  // starts it once the ChiMods are loaded. See the note there.

  return true;
}

void IpcManager::ClientFinalize() {
  // FIRST, before anything is torn down (issue #970): publish that this client
  // is going away, so any wait — one already parked on another thread, or one
  // submitted later from a still-to-run atexit handler — fails fast instead of
  // blocking on a response that provably cannot arrive.
  client_finalized_.store(true, std::memory_order_release);

  // Mark shutdown so ZeroMqTransport leaks shared-context sockets instead of
  // zmq_close-ing them on Windows (avoids libzmq's signaler WSASTARTUP abort).
  ctp::lbm::sock::SetSocketLibShutdown();

  // Clean up thread-local task counter
  TaskCounter *counter =
      CTP_THREAD_MODEL->GetTls<TaskCounter>(chi_task_counter_key_);
  if (counter) {
    delete counter;
    CTP_THREAD_MODEL->SetTls(chi_task_counter_key_,
                              static_cast<TaskCounter *>(nullptr));
  }

  // Stop heartbeat thread. The store must be published under the same mutex
  // the probe waits on, or the notify can slip into the gap between the
  // predicate check and the wait and be missed -- which would put the full
  // interval back into every process's exit path.
  if (heartbeat_running_.load()) {
    {
      std::lock_guard<std::mutex> lk(g_heartbeat_mtx);
      heartbeat_running_.store(false);
    }
    g_heartbeat_cv.notify_all();
    if (heartbeat_thread_.joinable()) {
      heartbeat_thread_.join();
    }
  }

  StopZmqRecvThread();

  // Stop the SHM response recv thread and tear down the response ring. Join
  // BEFORE Shutdown so the thread cannot touch a detached segment.
#if CTP_IS_HOST
  if (shm_recv_running_.load()) {
    shm_recv_running_.store(false);
    // Wake it if parked, and end a wait for the rest of an answer, so the
    // join is prompt (see StopShmServerRecvThread).
    shm_out_server_.StopConsumer();
    if (shm_recv_thread_.joinable()) {
      shm_recv_thread_.join();
    }
  }
  if (shm_out_server_ok_) {
    shm_out_server_.Shutdown();  // unmap + unlink "clio-<pid>-shm-out"
    shm_out_server_ok_ = false;
  }
#endif

  // Clean up lightbeam transport objects. The recv thread that reads the
  // response listener is already stopped above, so closing it here is safe.
  // NOTE (Windows): the listener is a ROUTER on the shared ZMQ context; at
  // process exit libzmq's static-destructor context shutdown touches it and
  // can abort in the signaler ("Successful WSASTARTUP not yet performed") —
  // the same teardown landmine the codebase bypasses via TerminateProcess in
  // tests. Closing vs leaking the listener does not change that, so we close
  // it cleanly (no leak on POSIX, where teardown is well-behaved).
  client_response_listener_.reset();
  ClearClientPool();
  SetControlTransport(nullptr);

  // Clients must not destroy SHARED resources (the runtime's segments), but
  // they should remove their OWN memfd-dir entries (per-thread MPSC receive
  // segments, on-demand data segments) so short-lived clients don't pile up
  // dead symlinks that only the next runtime start would reap.
  UnlinkOwnPidEntries();
}

void IpcManager::RegisterTransportShutdownHook(std::function<void()> hook) {
  std::lock_guard<std::mutex> lock(transport_shutdown_hooks_mutex_);
  transport_shutdown_hooks_.push_back(std::move(hook));
}

void IpcManager::ClearTransports() {
  // Stop any module-owned threads that hold a raw transport pointer BEFORE we
  // free the transports below. Hooks run once; move them out under the lock so
  // a hook that re-enters (or a second ClearTransports call from
  // ServerFinalize) sees an empty list.
  std::vector<std::function<void()>> hooks;
  {
    std::lock_guard<std::mutex> lock(transport_shutdown_hooks_mutex_);
    hooks.swap(transport_shutdown_hooks_);
  }
  for (auto &hook : hooks) {
    if (hook) hook();
  }

  // Close the persistent outbound DEALER sockets (run-to-run peer clients)
  // BEFORE destroying the owned server contexts below. On Windows, destroying
  // the last owned ZMQ context tears Winsock down (WSACleanup); a DEALER
  // closed afterwards trips libzmq's signaler assertion ("Successful WSASTARTUP
  // not yet performed", signaler.cpp) -> abort() -> the process wedges until
  // the ctest timeout. This first ClearTransports() runs while the owned
  // contexts (and thus Winsock) are still alive, so the DEALERs close cleanly;
  // the later ClearClientPool() in ServerFinalize is then a harmless no-op.
  ClearClientPool();

  local_transport_.reset();
  main_transport_.reset();
  tier_transports_.clear();
  client_tcp_transport_.reset();
  client_ipc_transport_.reset();
#if CTP_ENABLE_THALLIUM
  // Every Thallium listener and connection is gone (peer pool, main and tier
  // listeners above), so Margo can stop its progress and handler threads.
  // No-op when the Thallium peer transport was never used.
  ctp::lbm::ThalliumEngine::Finalize();
#endif
}

void IpcManager::ServerFinalize() {
  if (!is_initialized_) {
    return;
  }
  StopControlChannel();

  // Mark shutdown so ZeroMqTransport leaks shared-context sockets instead of
  // zmq_close-ing them on Windows (avoids libzmq's signaler WSASTARTUP abort).
  ctp::lbm::sock::SetSocketLibShutdown();

  // GPU orchestrator finalization removed along with the GPU runtime.
  // gpu2cpu_queue + gpu2cpu_copy_backend are torn down by
  // gpu::IpcManager::FinalizeGpuQueuesHip / FinalizeGpuQueuesSycl
  // when gpu_ipc_'s unique_ptr is destroyed.

  // Close persistent outbound DEALER sockets before resetting transports
  ClearClientPool();

  // Transports may have already been reset by ClearTransports() (called
  // earlier in the shutdown sequence before workers are freed); these are
  // no-ops in that case.
  ClearTransports();

  // Tear down the single inbound SHM ring. Join its recv thread FIRST so it
  // cannot touch a detached segment (or push onto lanes whose workers are
  // already stopped). The admin ChiMod also stops it via a transport-shutdown
  // hook on the normal path; both call sites are idempotent.
#if CTP_IS_HOST
  StopShmServerRecvThread();
  if (shm_in_server_ok_) {
    for (auto &ring : shm_in_servers_) {
      if (ring) ring->Shutdown();  // unmap + unlink clio-<pid>-shm-in-<k>
    }
    shm_in_servers_.clear();
    shm_in_server_ok_ = false;
  }
#endif

  // Clear main allocator pointer
  main_allocator_ = nullptr;
  // issue #783: metadata segment is runtime-owned; clients only detach.
  metadata_allocator_ = nullptr;

  // Leak scan while the SHM segments are still mapped (alloc_vector_ is not
  // cleared here). This is the reliable trigger for the IpcManager leak scan:
  // the CLIO_IPC global is intentionally leaked, so ~IpcManager rarely runs.
  // No-op unless built with CTP_ALLOC_TRACK_SIZE (CLIO_CORE_ENABLE_LEAK_CHECK).
  ReportRuntimeLeaks("ServerFinalize");

  // Remove this runtime's directory entries (main/queue segment symlinks,
  // control sockets) so a clean stop leaves the per-user memfd dir empty.
  // Unlink-only: the segments stay mapped for the leaked singletons above.
  UnlinkOwnArtifacts();

  is_initialized_ = false;
}

// Template methods (NewTask, DelTask, AllocateBuffer, Enqueue) are implemented
// inline in the header

TaskQueue *IpcManager::GetTaskQueue() { return worker_queues_.ptr_; }

bool IpcManager::IsInitialized() const { return is_initialized_; }

u32 IpcManager::GetWorkerCount() {
  return num_workers_;
}

u32 IpcManager::GetNumSchedQueues() const {
  return num_sched_queues_;
}

void IpcManager::SetNumSchedQueues(u32 num_sched_queues) {
  num_sched_queues_ = num_sched_queues;
  HLOG(kInfo, "IpcManager: Updated num_sched_queues to {}", num_sched_queues);
}

void IpcManager::AwakenWorker(TaskLane *lane, bool force) {
  if (!lane) {
    // No lane to target — wake every worker so a task parked with no resolvable
    // owning lane is still re-checked (lost-wakeup safety net).
    HLOG(kWarning, "AwakenWorker: lane is null; waking all workers");
    CLIO_WORK_ORCHESTRATOR->AwakenAllWorkers();
    return;
  }

  // Signal ONLY a PARKED worker. The caller has already pushed to `lane` (or to
  // the event queue whose owner runs on this lane); the seq_cst fence here plus
  // Worker::SuspendMe's seq_cst SetActive(false)+fence form a Dekker StoreLoad,
  // so a running worker that we skip is GUARANTEED to observe the just-pushed
  // task in its post-park re-check and not park. That closes the lost-wakeup the
  // earlier gated attempt hit; and even a hypothetical residual miss self-heals
  // within the worker's max_sleep cap (<=50ms) rather than hanging forever (that
  // cap did not exist when the earlier attempt was reverted). On small requests
  // this removes the per-op tgkill that made SHM lose to Redis's pipelined TCP.
  int tid = lane->GetTid();
  if (tid > 0) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!force && lane->IsActive()) {
      return;  // worker is polling; it will drain this task without a wake
    }
    int runtime_pid = runtime_pid_ ? runtime_pid_ : ctp::SystemInfo::GetPid();

    // Send SIGUSR1 to the (parked) worker thread in the runtime process
    int result = ctp::lbm::EventManager::Signal(runtime_pid, tid);
    if (result != 0) {
      HLOG(kError,
           "AwakenWorker: Failed to send SIGUSR1 to runtime_pid={}, tid={} "
           "(active={}) - errno={}",
           runtime_pid, tid, lane->IsActive(), errno);
    }
  } else {
    // The target lane has no worker tid (only a worker's OWN assigned_lane_
    // ever gets a tid, so a task parked on any secondary lane reads tid==0).
    // A targeted signal is impossible, but some worker DOES own this task's
    // event queue, so wake them all and let the owner re-check and resume the
    // parked parent. This closes a lost-wakeup that hung sustained O_APPEND
    // writes (#680 generic/069): a completed PutBlob subtask emplaced its
    // result on the parent WriteTask's event queue but could not signal, so
    // the parent slept forever while all workers idled in epoll.
    CLIO_WORK_ORCHESTRATOR->AwakenAllWorkers();
  }
}

namespace {

/**
 * Frees the IpcManagerTls values a thread created when the thread exits
 * (#1663). Each holds an EventManager with an epoll fd and a signalfd on
 * Linux; the TLS key has no destructor (SystemInfo::CreateTls takes none,
 * and Windows TlsAlloc has no callback), so a client that started and
 * retired threads -- libfuse retires idle workers -- leaked two fds per
 * thread until EMFILE. A C++ thread_local destructor runs at thread exit on
 * every platform.
 */
struct IpcTlsReaper {
  /** The (key, value) pairs this thread created. */
  std::vector<std::pair<ctp::ThreadLocalKey *, IpcManagerTls *>> owned_;

  ~IpcTlsReaper();
};

/** Set once this thread's reaper ran: later values are not registered. */
thread_local bool g_ipc_tls_reaped = false;

/**
 * This thread's reaper.
 * @return the reaper, or nullptr once it has been destroyed
 */
IpcTlsReaper *ThisThreadReaper() {
  if (g_ipc_tls_reaped) return nullptr;
  thread_local IpcTlsReaper reaper;
  return &reaper;
}

IpcTlsReaper::~IpcTlsReaper() {
  g_ipc_tls_reaped = true;
  for (auto &kv : owned_) {
    // Clear the slot first: anything that asks for this thread's state
    // later in its teardown gets a fresh one, never a freed pointer.
    CTP_THREAD_MODEL->SetTls<IpcManagerTls>(*kv.first, nullptr);
    delete kv.second;
  }
}

}  // namespace

IpcManagerTls *IpcManager::GetTls() {
  // One-time key registration (double-checked under the mutex). The key is
  // process-wide; the per-thread value below is what differs per thread.
  if (!ipc_tls_key_created_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(ipc_tls_key_mutex_);
    if (!ipc_tls_key_created_.load(std::memory_order_relaxed)) {
      CTP_THREAD_MODEL->CreateTls<IpcManagerTls>(ipc_tls_key_, nullptr);
      ipc_tls_key_created_.store(true, std::memory_order_release);
    }
  }
  // Lazily allocate this thread's IpcManagerTls. Its EventManager ctor runs on
  // THIS thread, registering this thread's (pid, tid) signal event.
  IpcManagerTls *tls = CTP_THREAD_MODEL->GetTls<IpcManagerTls>(ipc_tls_key_);
  if (tls == nullptr) {
    tls = new IpcManagerTls();
    CTP_THREAD_MODEL->SetTls(ipc_tls_key_, tls);
    if (IpcTlsReaper *reaper = ThisThreadReaper()) {
      reaper->owned_.emplace_back(&ipc_tls_key_, tls);
    }
  }
  return tls;
}

ctp::lbm::ShmMpscTransport *IpcManager::GetOrCreateShmConn(
    const std::string &name) {
  std::lock_guard<std::mutex> lk(shm_conns_mutex_);
  auto it = shm_conns_.find(name);
  if (it != shm_conns_.end()) {
    return it->second.get();
  }
  auto conn = std::make_unique<ctp::lbm::ShmMpscTransport>();
  if (!conn->ClientInit(name)) {
    return nullptr;
  }
  ctp::lbm::ShmMpscTransport *raw = conn.get();
  shm_conns_[name] = std::move(conn);
  return raw;
}

/**
 * Keep a large shared mapping out of core dumps (Linux MADV_DONTDUMP).
 *
 * The runtime shuts down via std::abort() (admin_runtime.cc), so every clean
 * `clio_run stop` raises SIGABRT and the kernel dumps core wherever cores are
 * enabled. With a multi-gigabyte metadata segment mapped that dump takes long
 * enough to blow the 60s shutdown budget in the CLI lifecycle tests
 * (cr_cli_runtime_command_tests, cr_cli_cte_wal_restart, cr_cli_compose_restart
 * all failed this way on docker AND ubuntu-arm). It never reproduced locally
 * because this dev box has `ulimit -c 0`, so no core is written at all.
 *
 * The segment is a cache; its contents have no diagnostic value in a core, so
 * excluding it costs nothing and removes gigabytes of dump work.
 */
static void ExcludeFromCoreDump(void *addr, size_t size, const char *what) {
#if defined(__linux__) && defined(MADV_DONTDUMP)
  if (addr == nullptr || size == 0) {
    return;
  }
  if (madvise(addr, size, MADV_DONTDUMP) != 0) {
    HLOG(kWarning, "MADV_DONTDUMP failed for {} ({} bytes): {}", what, size,
         strerror(errno));
  } else {
    HLOG(kInfo, "{}: excluded {} bytes from core dumps", what, size);
  }
#else
  (void)addr;
  (void)size;
  (void)what;
#endif
}

bool IpcManager::ServerInitShm() {
  ConfigManager *config = CLIO_CONFIG_MANAGER;

  try {
    // Allocator IDs are based on this runtime's pid so that multiple runtimes
    // on one node (the fallback topology) own globally-distinct allocators
    // instead of every runtime claiming (1,0)/(2,0). Convention: pid.1 = main,
    // pid.2 = queue. Clients learn these dynamically via ClientConnect.
    u32 pid = static_cast<u32>(ctp::SystemInfo::GetPid());
    main_allocator_id_ = ctp::ipc::AllocatorId::Get(pid, 1);

    // Get configurable segment name
    std::string main_segment_name =
        config->GetSharedMemorySegmentName(kMainSegment);

    // Main segment size (issue #727): yaml `runtime: main_segment_size` /
    // CLIO_MAIN_SEGMENT_SIZE when set, otherwise the auto default
    // CalculateMainSegmentSize() resolves — the machine's RAM capacity,
    // mirroring the metadata segment. On Linux the segment is a sparse memfd,
    // so the exposure is not the reservation but the LIVE SET in
    // memory-limited containers — and on Windows the whole size is commit
    // charge up front.
    //
    // Both the auto default and explicit values pass the same half-budget
    // guard the metadata segment uses — beyond that the live set can only end
    // in SIGBUS/OOM, so clamp instead of booting a time bomb. The RAM-sized
    // auto default trips it by design (RAM > budget/2 always), landing the
    // segment at half the cgroup-aware budget.
    size_t main_segment_size = config->CalculateMainSegmentSize();
    {
      const size_t budget = ctp::SystemInfo::GetProcessMemoryBudget();
      if (budget > 0 && main_segment_size > budget / 2) {
        HLOG(kInfo,
             "Main segment: requested {} bytes exceeds half the memory "
             "budget ({} bytes); clamping to {} bytes",
             main_segment_size, budget, budget / 2);
        main_segment_size = budget / 2;
      }

      // OFF LINUX THE SEGMENT IS NOT SPARSE MEMORY (issues #727/#817):
      // macOS/BSD back it with a regular file (no memfd) and Windows charges
      // the whole reservation as commit up front — a RAM-sized request there
      // is a real cost, exactly what #727 complained about. Keep the
      // historical 1 GiB cap on those platforms; explicit configuration can
      // still go smaller.
#ifndef __linux__
      constexpr size_t kNonLinuxMainCap = 1024ULL * 1024 * 1024;  // 1 GiB
      if (main_segment_size > kNonLinuxMainCap) {
        HLOG(kInfo,
             "Main segment: not sparse memory on this platform; "
             "clamping {} bytes to {} bytes",
             main_segment_size, kNonLinuxMainCap);
        main_segment_size = kNonLinuxMainCap;
      }
#endif
    }

    HLOG(kInfo, "Initializing main shared memory segment: {} bytes ({} MB)",
         main_segment_size, main_segment_size / (1024 * 1024));

    // Initialize main backend with custom header size
    if (!main_backend_.shm_init(main_allocator_id_,
                                ctp::Unit<size_t>::Bytes(main_segment_size),
                                main_segment_name)) {
      return false;
    }

    // Create main allocator (CLIO_TASK_ALLOC_T = BuddyAllocator) for task data
    main_allocator_ = main_backend_.MakeAlloc<CLIO_TASK_ALLOC_T>();
    if (!main_allocator_) {
      return false;
    }

    // Initialize queue segment (CLIO_QUEUE_ALLOC_T = ArenaAllocator) for TaskQueues
    queue_allocator_id_ = ctp::ipc::AllocatorId::Get(pid, 2);
    std::string queue_segment_name =
        config->GetSharedMemorySegmentName(kQueueSegment);
    size_t queue_segment_size = config->CalculateQueueSegmentSize();
    HLOG(kInfo, "Initializing queue shared memory segment: {} bytes ({} KB)",
         queue_segment_size, queue_segment_size / 1024);
    if (!queue_backend_.shm_init(queue_allocator_id_,
                                 ctp::Unit<size_t>::Bytes(queue_segment_size),
                                 queue_segment_name)) {
      return false;
    }
    queue_allocator_ = queue_backend_.MakeAlloc<CLIO_QUEUE_ALLOC_T>();
    if (!queue_allocator_) {
      return false;
    }

    // issue #783: runtime-wide metadata segment (pid.3). Backs the CTE
    // shared-memory metadata cache. Deliberately NON-FATAL: if it cannot be
    // created the runtime still starts and every client simply falls back to
    // the RPC path. That matters because the reservation is huge (the host's
    // RAM capacity by default) and a constrained host can legitimately refuse it --
    // losing an optimization is acceptable, failing to boot is not.
    metadata_allocator_id_ = ctp::ipc::AllocatorId::Get(pid, 3);
    std::string metadata_segment_name =
        config->GetSharedMemorySegmentName(kMetadataSegment);
    size_t metadata_segment_size = config->CalculateMetadataSegmentSize();

    // Sanity-clamp the reservation against the memory this process may
    // actually use -- which is NOT the same as physical RAM in a container.
    //
    // SystemInfo::GetRamCapacity() reads sysinfo().totalram, i.e. the HOST's
    // memory, and knows nothing about cgroup limits. Inside the docker CI
    // image that made this reserve half the RUNNER's RAM, several times the
    // container's own limit, which showed up as daemon lifecycle timeouts
    // (cr_cli_runtime_command_tests, cr_cli_cte_wal_restart,
    // cr_cli_compose_restart) in a job that is green on dev. Read the cgroup
    // limit first and fall back to physical RAM only when there is none.
    // Sanity-clamp the reservation against physical RAM.
    //
    // NOTE ON WHAT BACKS THIS: on Linux these segments are memfd_create()
    // objects (SystemInfo::CreateNewSharedMemory), NOT files under /dev/shm.
    // memfd lives in the kernel's internal shmem pool, bounded by RAM+swap and
    // the memory cgroup -- the /dev/shm mount size is irrelevant here, which is
    // why a 1 GB main segment works fine on a host whose /dev/shm is 64 MB.
    // Do not "fix" this by measuring std::filesystem::space("/dev/shm"); that
    // reads an unrelated filesystem and needlessly shrinks the cache.
    //
    // The reservation itself is nearly free because the segment is sparse and
    // never pre-faulted. The hazard is only the LIVE SET: pages actually
    // written come out of RAM, and exhausting shmem surfaces as SIGBUS or the
    // OOM killer rather than a clean allocation failure. Clamping to half of
    // RAM keeps the default a no-op on real nodes while protecting small
    // dev boxes and constrained containers.
    {
      size_t budget = ctp::SystemInfo::GetProcessMemoryBudget();
      if (budget > 0 && metadata_segment_size > budget / 2) {
        size_t clamped = budget / 2;
        HLOG(kInfo,
             "Metadata segment: requested {} bytes exceeds half the memory "
             "budget ({} bytes); clamping to {} bytes",
             metadata_segment_size, budget, clamped);
        metadata_segment_size = clamped;
      }

      // OFF LINUX THE SEGMENT IS A FILE, NOT MEMORY (issue #817).
      // SystemInfo::CreateNewSharedMemory uses memfd_create only on Linux;
      // macOS/BSD fall back to a regular file under /tmp/clio_$USER (POSIX
      // shm_open names cap at 31 chars and have no filesystem path, which
      // breaks the readiness probes). Everything above -- "the reservation is
      // nearly free because it is sparse and never pre-faulted" -- is a
      // statement about memfd and RAM, and it is simply not true of a file:
      // the ftruncate/mmap goes against the DISK, and a multi-GB request on a
      // CI runner fails outright.
      //
      // That is why macOS has no metadata segment at all today, and therefore
      // no SHM metadata cache (#783) and no clio-fs fast path (#817) -- both
      // silently degrade to RPC. Ask for something a filesystem will actually
      // give us there. Still generous: at 560 B per cached blob this holds
      // ~1.9M entries.
#ifndef __linux__
      constexpr size_t kNonLinuxMetadataCap = 1024ULL * 1024 * 1024;  // 1 GB
      if (metadata_segment_size > kNonLinuxMetadataCap) {
        HLOG(kInfo,
             "Metadata segment: file-backed on this platform (no memfd); "
             "clamping {} bytes to {} bytes",
             metadata_segment_size, kNonLinuxMetadataCap);
        metadata_segment_size = kNonLinuxMetadataCap;
      }
#endif
    }

    HLOG(kInfo,
         "Initializing metadata shared memory segment: {} bytes ({} MB), "
         "sparse/not pre-faulted",
         metadata_segment_size, metadata_segment_size / (1024 * 1024));
    if (metadata_backend_.shm_init(
            metadata_allocator_id_,
            ctp::Unit<size_t>::Bytes(metadata_segment_size),
            metadata_segment_name)) {
      metadata_allocator_ = metadata_backend_.MakeAlloc<CLIO_TASK_ALLOC_T>();
    }
    if (!metadata_allocator_) {
      HLOG(kWarning,
           "ServerInitShm: metadata segment '{}' unavailable ({} bytes) -- "
           "SHM metadata caching disabled, clients will use the RPC path",
           metadata_segment_name, metadata_segment_size);
    } else {
      ExcludeFromCoreDump(metadata_backend_.region_,
                          metadata_backend_.backend_size_,
                          "metadata segment");
      // Publish the directory of well-known roots as the FIRST object in the
      // segment. Clients learn its offset from ClientConnect, which is what
      // makes discovery independent of who created a pool first.
      try {
        auto dir_fp =
            metadata_allocator_->template Allocate<MetadataDirectory>(
                sizeof(MetadataDirectory));
        if (!dir_fp.IsNull()) {
          auto *dir = dir_fp.ptr_;
          std::memset(dir, 0, sizeof(MetadataDirectory));
          dir->version_ = MetadataDirectory::kVersion;
          metadata_dir_off_ = static_cast<u64>(
              reinterpret_cast<char *>(dir) -
              reinterpret_cast<char *>(metadata_allocator_));
          HLOG(kInfo, "ServerInitShm: metadata directory at offset {}",
               metadata_dir_off_);
        }
      } catch (const std::exception &e) {
        HLOG(kWarning, "ServerInitShm: metadata directory alloc failed: {}",
             e.what());
      }
    }

    // Reserve segment indices 0-3 of this pid's allocator-id space: index 1 is
    // the main segment, index 2 the queue segment, index 3 the metadata
    // segment (see above). Runtime data segments created on demand by
    // IncreaseClientShm (for AllocateBuffer / FutureShm) start at index 4 so
    // their AllocatorId never collides. Clients use a different pid, so they
    // keep starting at 0.
    shm_count_.store(4, std::memory_order_relaxed);

#if CTP_IS_HOST
    // Single inbound MPSC ring shared by every SHM client (replaces the old
    // per-worker "clio-<pid>-<tid>" servers). Clients SendBytes serialized tasks
    // here; the dedicated RecvShmServerThread drains it (-> IpcCpu2Cpu::RecvIn)
    // and fans tasks out to worker lanes, mirroring how the ZMQ path funnels
    // all inbound client traffic through one dedicated recv thread. Sized
    // large (~128MB) so bursty async fan-out from many clients rarely blocks a
    // producer in SendBytes. The name is derived from the runtime pid so a
    // client can form it from the server_pid_ it learns via ClientConnect.
    {
      // issue #807: S parallel inbound rings clio-<pid>-shm-in-<k>, each drained
      // by its own thread, replacing the single ring. Spreads MPSC-tail
      // contention and deserialize+route work across cores. Each ring is sized
      // down proportionally so total inbound SHM stays ~128MB regardless of S.
      // issue #807: 0 = auto = one shard per worker (default). Worker w owns
      // shard w, so cap at the worker count — a shard beyond the last worker
      // would have no consumer and its clients would hang.
      u32 nworkers = CLIO_CONFIG_MANAGER->GetNumThreads();
      u32 shards = CLIO_CONFIG_MANAGER->GetShmInShards();
      shm_in_shards_auto_ = (shards == 0);
      if (shards == 0 || shards > nworkers) shards = nworkers;
      if (shards < 1) shards = 1;
      shm_in_shards_ = shards;
      size_t per_ring_mb = std::max<size_t>(8, 128 / shards);
      shm_in_servers_.clear();
      shm_in_server_ok_ = true;
      for (u32 k = 0; k < shards; ++k) {
        std::string in_name =
            "clio-" + std::to_string(pid) + "-shm-in-" + std::to_string(k);
        auto ring = std::make_unique<ctp::lbm::ShmMpscTransport>();
        if (!ring->ServerInit(in_name,
                              ctp::Unit<size_t>::Megabytes(per_ring_mb))) {
          HLOG(kError, "ServerInitShm: failed to create inbound SHM ring '{}'",
               in_name);
          shm_in_server_ok_ = false;
          return false;
        }
        shm_in_servers_.push_back(std::move(ring));
      }
      HLOG(kInfo, "ServerInitShm: {} inbound SHM ring(s) '{}-shm-in-0..{}' ({}MB each)",
           shards, "clio-" + std::to_string(pid), shards - 1, per_ring_mb);
    }
#endif

    return true;
  } catch (const std::exception &e) {
    return false;
  }
}

namespace {
/** Per-thread inbound ring choice (#1489): the ring and the request last sent
 *  on it, whose completion frees the thread to pick again. */
struct ShmShardChoice {
  u32 shard = 0;
  size_t last_key = 0;
  bool have_last = false;
};
thread_local ShmShardChoice tl_shm_shard;
}  // namespace

u32 IpcManager::PickShmShardLocked(size_t net_key) {
  const u32 shards = shm_in_shards_ >= 1 ? shm_in_shards_ : 1;
  ShmShardChoice &c = tl_shm_shard;
  const bool busy = c.have_last && c.shard < shards &&
                    pending_zmq_futures_.count(c.last_key) != 0;
  if (!busy) {
    // Least-loaded ring. The map holds this process's in-flight requests
    // (tens at most), so a scan per send is cheap next to the send itself.
    u32 load[64] = {};
    const u32 n = shards < 64 ? shards : 64;
    for (const auto &kv : pending_zmq_futures_) {
      if (kv.second.shard < n) ++load[kv.second.shard];
    }
    u32 best = 0;
    for (u32 k = 1; k < n; ++k) {
      if (load[k] < load[best]) best = k;
    }
    c.shard = best;
  }
  c.last_key = net_key;
  c.have_last = true;
  return c.shard;
}

void IpcManager::LimitShmInShards(u32 max_shards) {
  if (!shm_in_shards_auto_ || max_shards < 1 ||
      max_shards >= shm_in_shards_) {
    return;
  }
  HLOG(kInfo, "SHM ingest: clients use {} of {} inbound ring(s), one per "
       "task worker", max_shards, shm_in_shards_);
  shm_in_shards_ = max_shards;
}

bool IpcManager::ClientInitShm() {
  ConfigManager *config = CLIO_CONFIG_MANAGER;

  try {
    // Allocator IDs are NOT hardcoded: the server's are pid-based (pid.1 main,
    // pid.2 queue) and differ per runtime. They are recovered from each
    // segment's header on attach (and also reported by ClientConnect).

    // Get configurable segment names with environment variable expansion.
    std::string main_segment_name =
        config->GetSharedMemorySegmentName(kMainSegment);
    std::string queue_segment_name =
        config->GetSharedMemorySegmentName(kQueueSegment);

    // Attach to existing main shared memory segment created by server
    if (!main_backend_.shm_attach(main_segment_name)) {
      HLOG(kError, "ClientInitShm: shm_attach(main='{}') failed",
           main_segment_name);
      return false;
    }

    // Attach to main allocator (CLIO_TASK_ALLOC_T = BuddyAllocator)
    main_allocator_ = main_backend_.AttachAlloc<CLIO_TASK_ALLOC_T>();
    if (!main_allocator_) {
      HLOG(kError, "ClientInitShm: AttachAlloc(main='{}') failed",
           main_segment_name);
      return false;
    }
    // Recover the server's actual (pid-based) allocator id from the header.
    main_allocator_id_ = main_allocator_->GetId();

    // Attach to queue segment (CLIO_QUEUE_ALLOC_T = ArenaAllocator)
    if (!queue_backend_.shm_attach(queue_segment_name)) {
      HLOG(kError, "ClientInitShm: shm_attach(queue='{}') failed",
           queue_segment_name);
      return false;
    }
    queue_allocator_ = queue_backend_.AttachAlloc<CLIO_QUEUE_ALLOC_T>();
    if (!queue_allocator_) {
      HLOG(kError, "ClientInitShm: AttachAlloc(queue='{}') failed",
           queue_segment_name);
      return false;
    }
    queue_allocator_id_ = queue_allocator_->GetId();

    // issue #783: attach the runtime-wide metadata segment for SHM metadata
    // caching. BEST-EFFORT -- unlike main/queue, a failure here is not fatal.
    // The segment is an optimization; a client that cannot attach it just uses
    // the RPC path. It is also legitimately absent when the runtime chose not
    // to create it (small /dev/shm), so this must not log at error level.
    //
    // Mapped read-write, not PROT_READ: acquiring a lease is a store. Clients
    // are trusted by convention to write ONLY lock words, never metadata --
    // the runtime never treats this segment as authoritative, so a
    // misbehaving client can degrade other clients but cannot corrupt the
    // runtime's own state.
    {
      std::string metadata_segment_name =
          config->GetSharedMemorySegmentName(kMetadataSegment);
      if (metadata_backend_.shm_attach(metadata_segment_name)) {
        metadata_allocator_ = metadata_backend_.AttachAlloc<CLIO_TASK_ALLOC_T>();
      }
      if (metadata_allocator_) {
        metadata_allocator_id_ = metadata_allocator_->GetId();
        HLOG(kInfo, "ClientInitShm: attached metadata segment '{}'",
             metadata_segment_name);
      } else {
        HLOG(kInfo,
             "ClientInitShm: metadata segment '{}' unavailable -- SHM metadata "
             "caching disabled for this client (RPC path still works)",
             metadata_segment_name);
      }
    }

#if CTP_IS_HOST
    // Single per-process response ring (replaces the old per-thread
    // "clio-<pid>-<tid>" servers). The runtime routes every response for this
    // process here (IpcCpu2Cpu::SendOut -> "clio-<client_pid>-shm-out"); the
    // dedicated RecvShmClientThread drains it and wakes waiters. ~1MB is ample
    // for the response stream from one runtime, continuously drained.
    {
      std::string out_name =
          "clio-" + std::to_string(ctp::SystemInfo::GetPid()) + "-shm-out";
      shm_out_server_ok_ =
          shm_out_server_.ServerInit(out_name, ctp::Unit<size_t>::Megabytes(1));
      if (!shm_out_server_ok_) {
        HLOG(kError, "ClientInitShm: failed to create response SHM ring '{}'",
             out_name);
        return false;
      }
      HLOG(kInfo, "ClientInitShm: response SHM ring '{}' (1MB)", out_name);
    }
#endif

    return true;
  } catch (const std::exception &e) {
    HLOG(kError, "ClientInitShm: exception: {}", e.what());
    return false;
  }
}

bool IpcManager::ServerInitQueues() {
  if (!queue_allocator_) {
    return false;
  }

  try {
    // Initialize runtime metadata
    runtime_pid_ = ctp::SystemInfo::GetPid();
    server_generation_.store(
        static_cast<u64>(
            std::chrono::steady_clock::now().time_since_epoch().count()),
        std::memory_order_release);

    // Get worker counts from ConfigManager
    ConfigManager *config = CLIO_CONFIG_MANAGER;
    u32 thread_count = config->GetNumThreads();
    // Note: Last worker serves dual roles as both task worker and network
    // worker
    // issue #785: reserve lanes for elastic replacements as well — see
    // ConfigManager::GetElasticLaneHeadroom. Sizing in
    // CalculateQueueSegmentSize accounts for the same headroom.
    u32 total_workers = thread_count + config->GetElasticLaneHeadroom();

    // Store worker count and scheduling queue count
    num_workers_ = thread_count;
    num_sched_queues_ = thread_count;

    // Get configured queue depth (no longer hardcoded)
    u32 queue_depth = config->GetQueueDepth();

    HLOG(kInfo,
         "Initializing {} worker queues with depth {} (last worker serves dual "
         "role)",
         total_workers, queue_depth);

    // Allocate TaskQueue in queue segment (CLIO_QUEUE_ALLOC_T = ArenaAllocator)
    worker_queues_ = queue_allocator_->NewObj<TaskQueue>(
        queue_allocator_,
        total_workers,  // num_lanes equals total worker count
        2,  // num_priorities (2 priorities: 0=normal, 1=resumed tasks)
        queue_depth);  // Use configured depth instead of hardcoded 1024
    worker_queues_off_ = worker_queues_.shm_.off_.load();

    // Initialize network queue for send operations.
    // Cross-node sends are split latency vs I/O so SWIM probes and
    // small ACKs never queue behind bulk PutBlob/GetBlob payloads.
    // See NetQueuePriority for the priority order and the drain
    // strategy in Runtime::Send.
    net_queue_ = queue_allocator_->NewObj<NetQueue>(
        queue_allocator_,
        1,                          // num_lanes
        kNetQueueNumPriorities,     // num_priorities
        queue_depth);

    return !worker_queues_.IsNull() && !net_queue_.IsNull();
  } catch (const std::exception &e) {
    return false;
  }
}

void IpcManager::AssignGpuLanesToWorker() {
  size_t num_gpus = GetGpuQueueCount();
  if (num_gpus == 0 || !scheduler_) return;
  Worker *gpu_worker = scheduler_->GetGpuWorker();
  if (!gpu_worker) return;
  std::vector<GpuTaskLane *> gpu_lanes;
  gpu_lanes.reserve(num_gpus);
  for (size_t gpu_id = 0; gpu_id < num_gpus; ++gpu_id) {
    GpuTaskQueue *gpu_queue = GetGpuQueue(gpu_id);
    if (gpu_queue) {
      GpuTaskLane *gpu_lane = &gpu_queue->GetLane(0, 0);
      gpu_lanes.push_back(gpu_lane);
      gpu_lane->SetAssignedWorkerId(gpu_worker->GetId());
    }
  }
  gpu_worker->SetGpuLanes(gpu_lanes);

  // Wake the GPU worker in case it's sleeping in epoll_wait.
  // The worker may have entered sleep before gpu_lanes_ was set.
  TaskLane *lane = gpu_worker->GetLane();
  if (lane) {
    int tid = lane->GetTid();
    if (tid > 0) {
      ctp::lbm::EventManager::Signal(ctp::SystemInfo::GetPid(), tid);
    }
  }
}


bool IpcManager::ClientInitQueues() {
  if (!queue_allocator_) {
    return false;
  }

  try {
    // Reconstruct the worker_queues_ FullPtr from the SHM offset received
    // during WaitForLocalServer() (via ClientConnectTask::worker_queues_off_).
    // The offset is relative to queue_allocator_->GetBackendData().
    if (worker_queues_off_ == 0) {
      HLOG(kError, "ClientInitQueues: worker_queues_off_ not set "
           "(server did not send queue offset)");
      return false;
    }

    worker_queues_.shm_.off_ = worker_queues_off_;
    worker_queues_.shm_.alloc_id_ = queue_allocator_->GetId();
    worker_queues_.ptr_ = reinterpret_cast<TaskQueue *>(
        queue_allocator_->GetBackendData() + worker_queues_off_);

    return !worker_queues_.IsNull();
  } catch (const std::exception &e) {
    return false;
  }
}

bool IpcManager::StartLocalServer() {
  ConfigManager *config = CLIO_CONFIG_MANAGER;
  std::string addr = "127.0.0.1";
  u32 port = config->GetPort() + 1;

  try {
    // Bind the local server (base+1) for shared-memory client queue ingestion.
    // This claim decides which process becomes the runtime: failing to bind
    // is the normal outcome for every process after the first, so it is NOT
    // an error here. ServerInit turns it into "this process is not the
    // runtime". A foreign process squatting on base+1 looks the same, which
    // is why the message names the port.
    std::string protocol = "tcp";

    local_transport_ = ctp::lbm::TransportFactory::Get(
        addr, ctp::lbm::TransportType::kZeroMq,
        ctp::lbm::TransportMode::kServer, protocol, port);

    if (local_transport_ != nullptr) {
      HLOG(kSuccess, "Successfully started local server at {}:{}", addr, port);
      return true;
    }

    HLOG(kInfo,
         "IpcManager::StartLocalServer: could not bind local server port "
         "{}:{} (base+1 of the runtime port cluster). Either another runtime "
         "already owns this port, or a foreign process holds it -- in the "
         "latter case pick a different networking.port / CLIO_PORT.",
         addr, port);
    return false;
  } catch (const std::exception &e) {
    HLOG(kInfo,
         "IpcManager::StartLocalServer: could not bind local server port "
         "{}:{} (base+1 of the runtime port cluster): {}",
         addr, port, e.what());
    return false;
  }
}

bool IpcManager::SameProtocolAsRuntime() const {
  const std::string addr = CLIO_CONFIG_MANAGER->GetServerAddr();
  const bool local = ipc_mode_ != IpcMode::kTcp || addr == "localhost" ||
                     addr.rfind("127.", 0) == 0;
  if (!local) return true;
  const u32 port = GetEffectivePort();
  const int pid = ReadRuntimePidRecord(port);
  if (pid <= 0 || !ctp::SystemInfo::IsProcessAlive(pid)) return true;
  u32 theirs = ReadRuntimeProtocol(port);
  if (theirs == 0) {  // perhaps it is just writing the second line
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    theirs = ReadRuntimeProtocol(port);
  }
  // Read again: a runtime that has just been replaced is not to blame.
  if (theirs == OwnProtocol() || ReadRuntimePidRecord(port) != pid) return true;
  HLOG(kError, "the runtime on this node (pid {}, port {}) runs another build: "
       "its protocol number is {}, this client's is {}{}. Not connecting. Use "
       "programs and a runtime from the same build", pid, port, theirs,
       OwnProtocol(),
       theirs == 0 ? " (0: a build from before the number)" : "");
  return false;
}

bool IpcManager::WaitForLocalServer() {
  // wait_server_timeout_: CLIO_WAIT_SERVER (read in ClientInit), or a
  // caller's temporary cap. 0 = fail immediately, -1 = forever, >0 = seconds.
  HLOG(kInfo, "Waiting for runtime via lightbeam (timeout={}s)",
       wait_server_timeout_);

  // 0 = don't wait at all
  if (wait_server_timeout_ == 0) {
    HLOG(kError, "CLIO_WAIT_SERVER=0: not waiting for runtime");
    return false;
  }

  // At scale (>=64 clio daemons) the daemon's local 9416 ROUTER's I/O
  // thread is starved by initial cross-node SWIM probes when this DEALER
  // first connects, the ZMTP greeting EPIPE's, and the DEALER ends up in
  // a half-open state ZMQ's auto-reconnect cannot recover from. Sending a
  // ClientConnectTask through that DEALER then sits in Future.Wait()
  // forever — IsServerAlive's TCP-level connect() probe still succeeds
  // (the ROUTER does accept()), so server_alive_ stays true and the
  // ClientRecv spin loop never triggers WaitForServerAndReconnect.
  // Defend ourselves with a per-attempt timeout + DEALER recreate loop;
  // we keep the total wait budget = wait_server_timeout_ but split it
  // across attempts so a single dead greeting can't burn the whole window.
  float total_timeout = wait_server_timeout_ > 0 ? wait_server_timeout_ : 0;
  float per_attempt = total_timeout > 0 ? std::min(total_timeout, 15.0f) : 0;
  auto attempt_start = std::chrono::steady_clock::now();
  int attempt_idx = 0;

retry_attempt:
  ++attempt_idx;
  other_build_.store(false, std::memory_order_release);
  if (!SameProtocolAsRuntime()) {
    other_build_.store(true, std::memory_order_release);
    return false;
  }
  runtime_foreign_.store(false, std::memory_order_release);
  // Send a ClientConnectTask via the lightbeam transport
  auto task = NewTask<clio::run::admin::ClientConnectTask>(
      CreateTaskId(), kAdminPoolId, PoolQuery::Local());
  task->client_pid_ = static_cast<u32>(ctp::SystemInfo::GetPid());
#if CTP_IS_HOST
  if (shm_generation_ != 0) task->shm_ring_id_ = shm_out_server_.GetRingId();
#endif
  auto future = IpcCpu2CpuZmq::SendIn(this,task, ipc_mode_);

  // Wait for response with per-attempt timeout
  if (!future.Wait(per_attempt)) {
    task.reset();
    if (runtime_foreign_.load(std::memory_order_acquire)) {
      HLOG(kError, "The runtime runs another build and does not serve this "
           "client. Use programs and a runtime from the same build");
      other_build_.store(true, std::memory_order_release);
      return false;
    }
    float elapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - attempt_start).count();
    if (total_timeout > 0 && elapsed >= total_timeout) {
      HLOG(kError, "Timeout waiting for runtime after {} seconds ({} attempts)",
           wait_server_timeout_, attempt_idx);
      HLOG(kError, "This usually means:");
      HLOG(kError, "1. Clio runtime is not running");
      HLOG(kError, "2. Runtime failed to start");
      HLOG(kError, "3. Network connectivity issues");
      HLOG(kError, "4. The runtime is from an older build that can't say so");
      return false;
    }
    HLOG(kWarning, "Attempt {} timed out after {}s; recreating DEALER",
         attempt_idx, per_attempt);
    // A unix SocketTransport, unlike a ZMQ DEALER, never reconnects by
    // itself: one to a runtime that went away fails every send (EPIPE).
    if (ipc_mode_ == IpcMode::kTcp || ControlUsesSocket(ipc_mode_)) {
      // Effective port: a fallback client recreates its DEALER to the MAIN port.
      if (!RebuildControlTransport(GetEffectivePort())) return false;
    }
    goto retry_attempt;
  }

  if (task->response_ == 0) {
    worker_queues_off_ = task->worker_queues_off_;
    worker_tids_.assign(task->worker_tids_,
                        task->worker_tids_ + task->num_worker_tids_);
    // Adopt the runtime's dynamic (pid-based) allocator ids rather than
    // assuming (1,0)/(2,0).
    main_allocator_id_ = task->main_alloc_id_;
    queue_allocator_id_ = task->queue_alloc_id_;
    // issue #783: learn where the metadata-segment directory lives so this
    // client can find module cache roots without depending on having been the
    // process that created the pool.
    metadata_dir_off_ = task->metadata_dir_off_;
    if (task->server_pid_ > 0) {
      runtime_seen_ticks_ = ctp::SystemInfo::GetBootTicks();
      runtime_pid_ = static_cast<int>(task->server_pid_);
    }
    // After the pid: HeartbeatThread relies on it.
    client_generation_.store(task->server_generation_,
                             std::memory_order_release);
    // issue #807: learn how many inbound SHM rings to shard requests across.
    if (task->shm_in_shards_ >= 1) {
      shm_in_shards_ = task->shm_in_shards_;
    }
    HLOG(kInfo,
         "Successfully connected to runtime (generation={}, server_pid={}, "
         "shm_in_shards={})",
         client_generation_.load(), runtime_pid_, shm_in_shards_);

    // Client-side GPU queue init was for the cpu2gpu / gpu2gpu queues
    // of the GPU runtime. With the runtime gone, kernels submit
    // directly via gpu2cpu_queue from server-init's pinned-host
    // backend; no client-side attach needed.

    // Task cleanup is handled by ~Future() since Wait() marked it consumed.
    return true;
  }

  // A response arrived but carries a non-zero code. The server's
  // ClientConnect handler ALWAYS sets response_ = 0 (admin_runtime.cc), so a
  // non-zero value here is not an intentional rejection — it is a transient
  // artifact (e.g. a stale/mismatched correlation while the daemon is reaping
  // an abruptly-dead client that left an in-flight response on the wire, the
  // cr_client_retry_client_death_* reconnect race, issue #486). Treat it like
  // a timed-out attempt: retry within the remaining wait budget instead of
  // hard-failing, so the reconnect is deterministic rather than flaky.
  {
    float elapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - attempt_start).count();
    if (total_timeout > 0 && elapsed >= total_timeout) {
      HLOG(kError,
           "Runtime responded with error code {} on every attempt within {}s "
           "({} attempts)",
           task->response_, wait_server_timeout_, attempt_idx);
      // Task cleanup is handled by ~Future() since Wait() marked it consumed.
      return false;
    }
    HLOG(kWarning,
         "Attempt {} got transient non-zero response {}; retrying connect",
         attempt_idx, task->response_);
    goto retry_attempt;
  }
}

bool IpcManager::WaitForLocalRuntimeStop(u32 timeout_sec) {
  HLOG(kInfo, "Waiting for runtime to stop (timeout={}s)", timeout_sec);

  // Temporarily disable reconnection so that Recv() returns false
  // immediately when the heartbeat detects the server is dead, instead
  // of blocking in WaitForServerAndReconnect for up to 60 seconds.
  float saved_retry = client_retry_timeout_;
  int saved_try_new = client_try_new_servers_;
  client_retry_timeout_ = 0;
  client_try_new_servers_ = 0;

  for (u32 elapsed = 0; elapsed < timeout_sec; ++elapsed) {
    // Send a ClientConnectTask with a 1-second timeout
    auto task = NewTask<clio::run::admin::ClientConnectTask>(
        CreateTaskId(), kAdminPoolId, PoolQuery::Local());
    auto future = IpcCpu2CpuZmq::SendIn(this,task, ipc_mode_);

    if (!future.Wait(1.0f)) {
      // Timeout or server dead: runtime is no longer responding
      client_retry_timeout_ = saved_retry;
      client_try_new_servers_ = saved_try_new;
      HLOG(kInfo, "Runtime stopped (no response after {}s)", elapsed + 1);
      return true;
    }

    // Runtime still responded — it's still alive, keep waiting
    HLOG(kDebug, "Runtime still alive after {}s, retrying...", elapsed + 1);
  }

  client_retry_timeout_ = saved_retry;
  client_try_new_servers_ = saved_try_new;
  HLOG(kError, "Runtime still running after {}s timeout", timeout_sec);
  return false;
}

void IpcManager::SetNodeId(const std::string &hostname) {
  (void)hostname;  // Unused parameter
}

u64 IpcManager::GetNodeId() const {
  // Return the node ID from the identified host
  return this_host_.node_id;
}

/**
 * Split a hostfile entry of the form "host:port" into its parts.
 *
 * Only a trailing ":<digits>" on an entry with exactly one ':' is a port; a
 * bare IPv6 address has several colons and no port, and is left whole.
 *
 * @param entry the hostfile entry as read
 * @param host receives the host part (the whole entry when there is no port)
 * @param port receives the port, or 0 when the entry names none
 */
static void SplitHostPort(const std::string &entry, std::string &host,
                          u32 &port) {
  host = entry;
  port = 0;
  const size_t colon = entry.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= entry.size() ||
      entry.find(':') != colon) {
    return;
  }
  const std::string digits = entry.substr(colon + 1);
  if (digits.find_first_not_of("0123456789") != std::string::npos) {
    return;
  }
  host = entry.substr(0, colon);
  port = static_cast<u32>(std::stoul(digits));
}

bool IpcManager::LoadHostfile() {
  std::unique_lock<std::shared_mutex> hl(hostfile_mu_);
  ConfigManager *config = CLIO_CONFIG_MANAGER;
  std::string hostfile_path = config->GetHostfilePath();

  // Clear existing hostfile map
  hostfile_map_.clear();
  hosts_cache_valid_ = false;

  // A loopback bind target means "single node, this machine only", so a
  // configured hostfile cannot apply: we could not serve any peer listed in it,
  // nor could a peer reach us. Drop the hostfile and take the single-node path
  // below. DefaultServerBindAddr() only yields loopback when CLIO_BIND_ADDR
  // says so explicitly or CLIO_TEST_MODE is set -- a real deployment gets
  // 0.0.0.0 -- so this cannot change multi-node behavior.
  //
  // This matters because the hostfile comes from the *developer's* config
  // (~/.clio/clio.yaml). Without this, running the unit tests on a machine that
  // is also a node of a real cluster silently promotes each test into a peer of
  // that cluster: it binds the cluster IP as node N, and any cluster-wide
  // operation then blocks waiting for peers that aren't running (the config's
  // `wait_for_restart`), so the test hangs until its ctest timeout instead of
  // running single-node on loopback as CLIO_TEST_MODE asked.
  if (!hostfile_path.empty()) {
    const std::string bind_addr = DefaultServerBindAddr();
    if (IsLoopbackBindAddr(bind_addr)) {
      HLOG(kInfo,
           "Bind address {} is loopback (single-node); ignoring hostfile {}",
           bind_addr, hostfile_path);
      hostfile_path.clear();
    }
  }

  if (hostfile_path.empty()) {
    // No hostfile configured: a single-node runtime. Node 0 binds
    // DefaultServerBindAddr(), which is loopback unless CLIO_BIND_ADDR asks
    // for more (for example 0.0.0.0, to serve clients on other hosts).
    // IdentifyThisHost treats both loopback and the 0.0.0.0 wildcard as this
    // node, so neither needs a one-line hostfile.
    std::string bind_addr = DefaultServerBindAddr();
    HLOG(kDebug, "No hostfile configured, binding {} as node 0", bind_addr);
    Host host(bind_addr, 0);
    hostfile_map_[0] = host;
    return true;
  }

  try {
    // Use CTP to parse hostfile
    std::vector<std::string> host_ips =
        ctp::ConfigParse::ParseHostfile(hostfile_path);

    // Create Host structs and populate map using linear offset-based node IDs
    HLOG(kDebug, "=== Container to Node ID Mapping (Linear Offset) ===");
    for (size_t offset = 0; offset < host_ips.size(); ++offset) {
      u64 node_id = static_cast<u64>(offset);
      std::string name;
      u32 entry_port = 0;
      SplitHostPort(host_ips[offset], name, entry_port);
      Host host(name, node_id, entry_port);
      hostfile_map_[node_id] = host;
      HLOG(kDebug, "  Hostfile[{}]: {} port {} -> Node ID: {}", offset, name,
           entry_port, node_id);
    }
    HLOG(kDebug, "=== Total hosts loaded: {} ===", hostfile_map_.size());
    if (hostfile_map_.empty()) {
      HLOG(kFatal, "There were no hosts in the hostfile {}", hostfile_path);
    }
    return true;

  } catch (const std::exception &e) {
    HLOG(kError, "Error loading hostfile {}: {}", hostfile_path, e.what());
    return false;
  }
}

const Host *IpcManager::GetHost(u64 node_id) const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) {
    // Log all available node IDs when lookup fails
    HLOG(kError,
         "GetHost: Looking for node_id {} but not found. Available nodes:",
         node_id);
    for (const auto &pair : hostfile_map_) {
      HLOG(kError, "  Node ID: {} -> IP: {}", pair.first,
           pair.second.ip_address);
    }
    return nullptr;
  }
  return &it->second;
}

const Host *IpcManager::GetHostByIp(const std::string &ip_address) const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  // Search through hostfile_map_ for matching IP address
  for (const auto &pair : hostfile_map_) {
    if (pair.second.ip_address == ip_address) {
      return &pair.second;
    }
  }
  return nullptr;
}

const std::vector<Host> &IpcManager::GetAllHosts() const {
  // Exclusive: a rebuild writes hosts_cache_.
  std::unique_lock<std::shared_mutex> hl(hostfile_mu_);
  // Rebuild cache if invalid
  if (!hosts_cache_valid_) {
    hosts_cache_.clear();
    hosts_cache_.reserve(hostfile_map_.size());

    for (const auto &pair : hostfile_map_) {
      hosts_cache_.push_back(pair.second);
    }

    hosts_cache_valid_ = true;
  }

  return hosts_cache_;
}

size_t IpcManager::GetNumHosts() const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  return hostfile_map_.size();
}

bool IpcManager::IsAlive(u64 node_id) const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) return false;
  return it->second.state == NodeState::kAlive;
}

void IpcManager::SetDead(u64 node_id) {
  // Every confirmed membership change advances the epoch (issue #856):
  // recovery claims are scoped by (epoch, dead node), so a node that dies,
  // rejoins and dies again is recoverable each time, while duplicate
  // coordinators within one epoch are still refused.
  membership_epoch_.fetch_add(1, std::memory_order_acq_rel);
  // EXCLUSIVE, not shared: this mutates the node's state and dead_nodes_.
  // Under a shared lock, several network send threads marking peers dead at
  // once pushed into dead_nodes_ concurrently and corrupted the heap (256-node
  // IO500: free(): invalid pointer / SIGSEGV inside SetDead).
  std::string ip;
  int port = 0;
  {
    std::unique_lock<std::shared_mutex> hl(hostfile_mu_);
    auto it = hostfile_map_.find(node_id);
    if (it == hostfile_map_.end()) return;
    if (it->second.state == NodeState::kDead) return;  // Already dead
    NoteLivenessChange(node_id);

    SetNodeStateLocked(node_id, NodeState::kDead);

    // Record dead-node entry for retry tracking
    DeadNodeEntry entry;
    entry.node_id = node_id;
    entry.detected_at = std::chrono::steady_clock::now();
    dead_nodes_.push_back(entry);
    dead_count_.fetch_add(1, std::memory_order_acq_rel);

    auto *config_manager = CLIO_CONFIG_MANAGER;
    ip = it->second.ip_address;
    port = static_cast<int>(it->second.PortOr(config_manager->GetPort()));
  }

  // Remove cached client connections to the dead node (hostfile_mu_ is
  // released first, so this adds no hostfile -> client_pool lock order).
  {
    std::string key = ip + ":" + std::to_string(port);
    client_pool_.Erase(key);
    client_pool_.Erase(key + "#resp");
  }

  HLOG(kWarning, "IpcManager: Node {} ({}) marked as DEAD (last heard {} ms "
       "ago)", node_id, ip, NsSinceHeardFrom(node_id) == ~0ull
                                ? -1.0
                                : NsSinceHeardFrom(node_id) / 1e6);
}

namespace {
/** @return wall-clock ns since the Unix epoch */
u64 WallNowNs() {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}
}  // namespace

u64 IpcManager::LivenessAgeNs() const {
  const u64 change = LastLivenessChangeNs();
  if (change == 0) return ~0ull;
  const u64 now = WallNowNs();
  return now > change ? now - change : 0;
}

bool IpcManager::NotePeerIncarnation(u64 node_id, u64 incarnation) {
  if (incarnation == 0 || node_id == GetNodeId()) return false;
  const u64 now = WallNowNs();
  u64 ended = 0;
  {
    std::lock_guard<std::mutex> g(peer_inc_mu_);
    PeerProcess &cur = peer_inc_[node_id];
    if (std::find(cur.ended.begin(), cur.ended.end(), incarnation) !=
        cur.ended.end()) {
      // Late, from a process that has ended: the one now running stays. What
      // this message acknowledges was held by the old process, so the loss
      // is dated to now for fsync.
      ended_heard_ns_.store(
          std::max(ended_heard_ns_.load(std::memory_order_relaxed), now),
          std::memory_order_release);
      return false;
    }
    if (cur.incarnation != 0 && cur.incarnation != incarnation) {
      cur.ended.push_back(cur.incarnation);
      ended = cur.incarnation;
      // Before the new incarnation is stored: another receive thread that
      // finds it already noted must find the loss recorded too.
      ended_heard_ns_.store(
          std::max(ended_heard_ns_.load(std::memory_order_relaxed),
                   cur.heard_ns),
          std::memory_order_release);
    }
    cur.incarnation = incarnation;
    cur.heard_ns = now;
  }
  if (ended != 0) {
    NoteIncarnationEnded(node_id, ended);
    return true;
  }
  // The peer's own process stamped this: it may settle a rejoin (#1440).
  if (held_count_.load(std::memory_order_acquire) != 0) {
    SettleRejoined(node_id, incarnation);
  }
  return false;
}

u64 IpcManager::PeerIncarnation(u64 node_id) {
  std::lock_guard<std::mutex> g(peer_inc_mu_);
  auto it = peer_inc_.find(node_id);
  return it == peer_inc_.end() ? 0 : it->second.incarnation;
}

u64 IpcManager::WallLastHeardNs(u64 node_id) const {
  const u64 now = WallNowNs();
  const u64 since = NsSinceHeardFrom(node_id);
  return (since == ~0ull || since > now) ? now : now - since;
}

void IpcManager::PublishLivenessLocked() {
  u64 latest = lost_heard_ns_;
  for (const auto &kv : held_dead_) {
    latest = std::max(latest, kv.second.heard_ns);
  }
  last_liveness_change_ns_.store(latest, std::memory_order_release);
}

void IpcManager::NoteLivenessChange(u64 node_id) {
  HeldDeath d;
  d.heard_ns = WallLastHeardNs(node_id);
  d.incarnation = PeerIncarnation(node_id);
  std::lock_guard<std::mutex> g(liveness_mu_);
  auto ins = held_dead_.emplace(node_id, d);
  if (!ins.second) {
    // A second verdict before the first settled: keep the later time and
    // the first verdict's incarnation, and wait for a new rejoin.
    HeldDeath &cur = ins.first->second;
    cur.heard_ns = std::max(cur.heard_ns, d.heard_ns);
    cur.rejoined = false;
  }
  held_count_.store(held_dead_.size(), std::memory_order_release);
  PublishLivenessLocked();
}

void IpcManager::CountHeldAsLossLocked(
    std::unordered_map<u64, HeldDeath>::iterator it) {
  lost_heard_ns_ = std::max(lost_heard_ns_, it->second.heard_ns);
  held_dead_.erase(it);
  held_count_.store(held_dead_.size(), std::memory_order_release);
  PublishLivenessLocked();
}

void IpcManager::NoteIncarnationEnded(u64 node_id, u64 incarnation) {
  std::lock_guard<std::mutex> g(liveness_mu_);
  auto it = held_dead_.find(node_id);
  if (it == held_dead_.end()) return;
  if (it->second.incarnation != incarnation && it->second.incarnation != 0) {
    return;  // the verdict is about the new process; its rejoin decides it
  }
  // The verdict was about the process that ended: it did die, and what it
  // held is gone. Keep it, at the time it was last heard from.
  CountHeldAsLossLocked(it);
}

void IpcManager::ResolveHeldDeath(u64 node_id) {
  std::lock_guard<std::mutex> g(liveness_mu_);
  auto it = held_dead_.find(node_id);
  if (it != held_dead_.end()) it->second.rejoined = true;
}

/** A pong this recent shows that a peer held dead is answering again. */
static constexpr u64 kAnswersAgainNs = 1000000000ull;

bool IpcManager::DeathVerdictOpen() {
  if (held_count_.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> g(liveness_mu_);
  for (const auto &kv : held_dead_) {
    if (kv.second.rejoined || NsSincePong(kv.first) < kAnswersAgainNs) {
      return true;
    }
  }
  return false;
}

void IpcManager::SettleRejoined(u64 node_id, u64 incarnation) {
  std::lock_guard<std::mutex> g(liveness_mu_);
  auto it = held_dead_.find(node_id);
  if (it == held_dead_.end()) return;
  if (it->second.incarnation != 0 && it->second.incarnation != incarnation) {
    // Another process: it died. (NotePeerIncarnation also gets here first
    // through NoteIncarnationEnded when the change is seen as one.)
    CountHeldAsLossLocked(it);
    return;
  }
  if (!it->second.rejoined) return;  // still held dead: nothing to settle
  if (it->second.incarnation == 0) {
    CountHeldAsLossLocked(it);  // never knew which process: assume it died
    return;
  }
  HLOG(kWarning, "IpcManager: node {} rejoined and its own process "
       "(incarnation {}) answered: it never died, so its death verdict is "
       "withdrawn for fsync", node_id, incarnation);
  held_dead_.erase(it);
  held_count_.store(held_dead_.size(), std::memory_order_release);
  PublishLivenessLocked();
}

void IpcManager::NoteHeardFrom(u64 node_id) {
  if (node_id >= kHeardSlots) return;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  last_heard_ns_[node_id].store(now, std::memory_order_relaxed);
}

std::vector<u64> IpcManager::GetNodeIds() const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  std::vector<u64> ids;
  ids.reserve(hostfile_map_.size());
  for (const auto &kv : hostfile_map_) ids.push_back(kv.first);
  return ids;
}

bool Run2RunTestPartitioned(u32 node_id, bool incoming);  // ipc_run2run.cc

u64 IpcManager::NsSincePong(u64 node_id) const {
  if (node_id >= kHeardSlots) return ~0ull;
  const u64 last = last_pong_ns_[node_id].load(std::memory_order_relaxed);
  if (last == 0) return ~0ull;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return now > last ? now - last : 0;
}

double IpcManager::ProbeSilenceSec() {
  static const double v = [] {
    const char *e = std::getenv("CLIO_PROBE_SILENCE_S");
    const double d = e != nullptr ? std::strtod(e, nullptr) : 0.0;
    return d > 0.0 ? d : 30.0;
  }();
  return v;
}

double IpcManager::ReturnWaitSec() {
  static const double v = [] {
    const char *e = std::getenv("CLIO_RETURN_WAIT_S");
    return e != nullptr && *e != '\0' ? std::max(0.0, std::strtod(e, nullptr))
                                      : 5.0;
  }();
  return v;
}

double IpcManager::DeadForSec(u64 node_id) const {
  if (IsAlive(node_id)) return 0.0;
  for (const DeadNodeEntry &e : GetDeadNodes()) {
    if (e.node_id != node_id) continue;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         e.detected_at).count();
  }
  return 0.0;
}

bool IpcManager::ComingBack(u64 node_id) const {
  if (node_id >= kHeardSlots) return false;
  const u64 at = handed_back_ns_[node_id].load(std::memory_order_acquire);
  if (at == 0) return false;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return now < at || (now - at) / 1e9 < ReturnWaitSec();
}

/** Controls of the #1592 tests, CLIO_TEST_PEER_LEASE: "off": assume no peer
 *  ever gives this node up; "pings": an answered ping alone proves it. */
static std::string TestPeerLease() {
  const char *e = std::getenv("CLIO_TEST_PEER_LEASE");
  return e != nullptr ? e : "";
}

void IpcManager::TakePong(u64 node, size_t peer, const char *text) {
  if (CLIO_CONFIG_MANAGER->GetSwimEnabled()) return;
  u64 v[3] = {0, PeerLease::kUnknown, 0};
  for (u64 &x : v) {
    char *end = nullptr;
    const u64 n = std::strtoull(text, &end, 10);
    if (end == text) break;
    x = n;
    text = end;
  }
  static const std::string test = TestPeerLease();
  if (test == "off") return;
  if (test == "pings") v[1] = 0;
  if (!peer_lease_.Renew(peer, v[0], v[1], v[2])) {
    HLOG_EVERY_N(kError, 120, "control channel: node {} declares a silent "
         "peer dead after {} ms, this node after {} ms (0: an older build). "
         "CLIO_PROBE_SILENCE_S must be the same on every node", node,
         v[2] / 1e6, ProbeSilenceSec() * 1e3);
  }
}

/** Room for a pong that names every node of a large cluster. */
static constexpr size_t kMaxPongBytes = 1 << 20;

void IpcManager::NoteProtocol(u64 node_id, const char *text, char tag) {
  const PeerProtocols::Peer peer = PeerProtocols::Decode(text, tag);
  const bool news = protocols_.Note(node_id, peer);
  if (news || protocols_.ForeignServing() != 0) UpdateForeignServer();
  if (!news) return;
  HLOG(kError, "node {} runs another build: its protocol number is {}, this "
       "node's ({}) is {}{}. They cannot work together. Install the same build "
       "on every node", node_id, peer.number, GetNodeId(), OwnProtocol(),
       peer.number == 0 ? " (0: a build from before the number)" : "");
}

void IpcManager::UpdateForeignServer() {
  u64 found = 0;
  if (protocols_.ForeignServing() != 0) {
    for (u64 n : GetNodeIds()) {
      if (n >= kHeardSlots || !protocols_.ServesForeign(n)) continue;
      if (!IsAlive(n) && NsSincePong(n) / 1e9 >= ProbeSilenceSec()) continue;
      found = n + 1;
      break;
    }
  }
  if (foreign_server_.load(std::memory_order_acquire) == found) return;
  // Who may stand in for that node changes with it, and what was cached before
  // may be out of date: whoever watches the epoch must look again. Raised on
  // both sides of the change, so that no operation sees the new state with the
  // old epoch, and none that began before it keeps an epoch that stays valid.
  membership_epoch_.fetch_add(1, std::memory_order_acq_rel);
  const u64 had = foreign_server_.exchange(found, std::memory_order_acq_rel);
  membership_epoch_.fetch_add(1, std::memory_order_acq_rel);
  if (had != 0 && found == 0) {
    HLOG(kWarning, "node {} no longer serves with another build: this node ({}) "
         "goes on", had - 1, GetNodeId());
  }
}

bool IpcManager::AgreeOnProtocol() {
  const u64 self = GetNodeId();
  const std::vector<u64> nodes = GetNodeIds();
  const auto end = std::chrono::steady_clock::now() +
                   std::chrono::duration<double>(kProtocolWaitSec);
  u64 other = 0;  // the node that forbids it, plus one
  while (control_thread_.joinable() &&
         !protocols_.MayServe(nodes, self, &other) &&
         std::chrono::steady_clock::now() < end) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if (other == 0) {
    protocol_agreed_.store(true, std::memory_order_release);
    // Again: a node that asked in between was told that this one is starting.
    protocols_.MayServe(nodes, self, &other);
    if (other == 0) return true;
    protocol_agreed_.store(false, std::memory_order_release);
  }
  protocol_refused_ = true;
  HLOG(kError, "this node ({}) does not start: node {} runs another build (its "
       "protocol number is {}, this node's is {}). No store was opened. "
       "Install the same build on every node, then start this one again", self,
       other - 1, ProtocolNumberOf(other - 1), OwnProtocol());
  // Go on answering for a moment: if the other one is starting too, it must
  // hear of this node, and stop as well.
  std::this_thread::sleep_for(
      std::chrono::duration<double>(kProtocolWaitSec));
  return false;
}

void IpcManager::StartControlChannel() {
  if (control_thread_.joinable()) return;
  control_stop_.store(false);
  control_thread_ = std::thread([this] { ControlChannelLoop(); });
}

void IpcManager::StopControlChannel() {
  control_stop_.store(true);
  if (control_thread_.joinable()) control_thread_.join();
}

void IpcManager::InitVotes(VoteState *st, u64 now) {
  st->ids = GetNodeIds();
  st->index_of.clear();
  for (size_t i = 0; i < st->ids.size(); ++i) st->index_of[st->ids[i]] = i;
  auto self = st->index_of.find(GetNodeId());
  if (self == st->index_of.end()) return;
  st->votes.Reset(st->ids.size(), self->second,
                  static_cast<u64>(ProbeSilenceSec() * 1e9),
                  static_cast<u64>(kVotesGraceSec * 1e9), now);
  // SWIM asks other nodes itself (its indirect probes).
  if (CLIO_CONFIG_MANAGER->GetSwimEnabled()) return;
  for (u64 node : st->ids) {
    if (node >= kHeardSlots) continue;
    // Not a plain store: the node may have announced its shutdown already.
    auto none = TakeoverVotes::Right::kNoVotes;
    may_stand_in_[node].compare_exchange_strong(
        none, TakeoverVotes::Right::kRefused);
  }
}

void IpcManager::WarnUnreachable(VoteState *st, u64 node_id,
                                 const TakeoverVotes::Tally &tally,
                                 bool unreachable, u64 now) {
  auto it = st->warned_ns.find(node_id);
  if (!unreachable) {
    if (it == st->warned_ns.end()) return;
    st->warned_ns.erase(it);
    HLOG(kWarning, "node {} is no longer unreachable from this node ({}) "
         "alone: {}", node_id, GetNodeId(),
         tally.self_silent ? "the others miss it too, it is taken over"
                           : "it answers again");
    return;
  }
  if (it != st->warned_ns.end() && now - it->second < kUnreachableWarnNs) {
    return;
  }
  st->warned_ns[node_id] = now;
  auto list = [st](const std::vector<size_t> &nodes) {
    std::string s;
    for (size_t i : nodes) s += " " + std::to_string(st->ids[i]);
    return s.empty() ? std::string(" none") : s;
  };
  HLOG(kError, "node {} has not answered this node ({}) for {} s, but {} of "
       "{} nodes missing it are too few to take over. Nodes that still hear "
       "it:{}; that cannot say yet:{}. This node does not stand in for it, "
       "and what it owns gives I/O errors here. Check the network between "
       "nodes {} and {}", node_id, GetNodeId(),
       NsSincePong(node_id) == ~0ull ? 0 : NsSincePong(node_id) / 1000000000,
       tally.silent, st->ids.size(), list(tally.hearing), list(tally.unknown),
       GetNodeId(), node_id);
}

void IpcManager::CountVotes(VoteState *st, u64 now) {
  if (CLIO_CONFIG_MANAGER->GetSwimEnabled()) return;
  using Right = TakeoverVotes::Right;
  const u64 self = GetNodeId();
  for (size_t i = 0; i < st->ids.size(); ++i) {
    const u64 node = st->ids[i];
    if (node == self || node >= kHeardSlots) continue;
    Right had = may_stand_in_[node].load(std::memory_order_acquire);
    const bool alive = IsAlive(node);
    const bool heard = st->votes.Own(i, now) == TakeoverVotes::View::kHears;
    if (heard && had == Right::kRefused && st->warned_ns.count(node) == 0) {
      continue;
    }
    const TakeoverVotes::Tally tally = st->votes.Count(i, now);
    // A returning node is heard before its rejoin settles: until then the
    // stand-in goes on, as the rejoin expects.
    const Right now_has = alive && heard ? Right::kRefused
                                         : st->votes.Decide(tally, had);
    const bool may = TakeoverVotes::Allows(now_has);
    const bool changes = may != TakeoverVotes::Allows(had);
    if (changes && !may && !alive) {
      // Before the right ends, so that nobody sees the node as out of reach.
      handed_back_ns_[node].store(now, std::memory_order_release);
    }
    // Not a plain store: AllowStandIn may have come in between.
    if (may_stand_in_[node].compare_exchange_strong(had, now_has) &&
        changes && !alive) {
      // Votes that came after the verdict move what the node owned, like the
      // verdict itself: whoever watches the epoch must look again.
      membership_epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    WarnUnreachable(st, node, tally, !alive && !heard && !may, now);
  }
}

/** @return steady-clock time in ns, the clock of last_pong_ns_ */
static u64 SteadyNs() {
  return static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
}

void IpcManager::ConnectControlPeers(
    void *ctx, std::vector<std::pair<u64, void *>> *dealers, VoteState *vote) {
  const u64 self = GetNodeId();
  ConfigManager *config = CLIO_CONFIG_MANAGER;
  const u32 base = config->GetPort();
  int zero = 0, hwm = 64;
  for (u64 n : GetNodeIds()) {
    if (n == self) continue;
    const Host *h = GetHost(n);
    if (h == nullptr) continue;
    const std::string addr = "tcp://" + h->ip_address + ":" +
                             std::to_string(h->PortOr(base) + 2);
    void *d = zmq_socket(ctx, ZMQ_DEALER);
    zmq_setsockopt(d, ZMQ_LINGER, &zero, sizeof(zero));
    zmq_setsockopt(d, ZMQ_SNDHWM, &hwm, sizeof(hwm));
    zmq_connect(d, addr.c_str());
    dealers->emplace_back(n, d);
  }
  // The hostfile may not be loaded yet when the thread starts.
  if (GetNodeIds().empty()) return;
  peer_lease_.Reset(TestPeerLease() == "off" ? 0 : dealers->size(),
                    static_cast<u64>(ProbeSilenceSec() * 1e9));
  InitVotes(vote, SteadyNs());
}

void IpcManager::AnswerPings(void *router, VoteState *vote) {
  const u64 silence = static_cast<u64>(ProbeSilenceSec() * 1e9);
  char id[256], buf[64];
  while (true) {
    int idn = zmq_recv(router, id, sizeof(id), ZMQ_DONTWAIT);
    if (idn < 0) break;
    int n = zmq_recv(router, buf, sizeof(buf) - 1, ZMQ_DONTWAIT);
    if (n <= 1 || buf[0] != 'P') continue;
    // The full length, also of a message that was cut off.
    buf[std::min<int>(n, static_cast<int>(sizeof(buf)) - 1)] = '\0';
    char *sent = nullptr;
    const u64 from = std::strtoull(buf + 1, &sent, 10);
    if (Run2RunTestPartitioned(static_cast<u32>(from), true)) continue;
    NoteProtocol(from, buf, 'p');
    if (char *own = std::strstr(sent, " p")) *own = '\0';  // not sent back
    const u64 silent = IsAlive(from) ? NsSincePong(from) : PeerLease::kUnknown;
    std::string pong = "Q" + std::to_string(GetNodeId()) + sent + " " +
                       std::to_string(silent) + " " + std::to_string(silence) +
                       PeerProtocols::Encode('q', OwnProtocol(),
                                             protocol_agreed_.load());
    if (!vote->ids.empty()) {  // else: not set up, no say yet
      pong += "|" + vote->votes.Encode(vote->ids, SteadyNs());
    }
    zmq_send(router, id, idn, ZMQ_SNDMORE | ZMQ_DONTWAIT);
    zmq_send(router, pong.data(), pong.size(), ZMQ_DONTWAIT);
  }
}

void IpcManager::TakePongs(void *dealer, u64 node_id, size_t lease_index,
                           std::vector<char> *frame, VoteState *vote) {
  char *buf = frame->data();
  int n = 0;
  while ((n = zmq_recv(dealer, buf, frame->size() - 1, ZMQ_DONTWAIT)) > 0) {
    buf[std::min<int>(n, static_cast<int>(frame->size()) - 1)] = '\0';
    if (buf[0] != 'Q' || node_id >= kHeardSlots) continue;
    NoteProtocol(node_id, buf, 'q');
    // It is only about to stop: the others go on as if it were down, with a
    // stand-in for it if there is one.
    if (protocols_.Foreign(node_id) && !protocols_.ServesForeign(node_id)) {
      continue;
    }
    last_pong_ns_[node_id].store(SteadyNs(), std::memory_order_relaxed);
    char *rest = nullptr;
    std::strtoull(buf + 1, &rest, 10);
    TakePong(node_id, lease_index, rest);
    const char *missing = std::strchr(rest, '|');
    auto from = vote->index_of.find(node_id);
    if (missing == nullptr || from == vote->index_of.end()) continue;
    vote->votes.Report(from->second, missing + 1, vote->index_of);
    vote->votes.Heard(from->second, SteadyNs());
  }
}

void IpcManager::ControlChannelLoop() {
  // Own context: its I/O thread never queues behind the main context's bulk
  // traffic. Frames: ping = "P<node_id> <time sent> <protocol>", pong =
  // "Q<node_id> <that time> <ns since the sender had a pong from the receiver>
  // <its silence limit in ns> <protocol>|<the nodes it misses, see
  // TakeoverVotes::Encode>". <protocol>: see PeerProtocols::Encode.
  void *ctx = zmq_ctx_new();
  ConfigManager *config = CLIO_CONFIG_MANAGER;
  const u32 base = config->GetPort();
  void *router = zmq_socket(ctx, ZMQ_ROUTER);
  int zero = 0, hwm = 64;
  zmq_setsockopt(router, ZMQ_LINGER, &zero, sizeof(zero));
  zmq_setsockopt(router, ZMQ_SNDHWM, &hwm, sizeof(hwm));
  // Through DefaultServerBindAddr like every other bind site: a wildcard bind
  // here ignored CLIO_BIND_ADDR / CLIO_TEST_MODE and tripped the Windows
  // Defender Firewall prompt for every binary that starts a runtime.
  const std::string bind =
      "tcp://" + DefaultServerBindAddr() + ":" + std::to_string(base + 2);
  if (zmq_bind(router, bind.c_str()) != 0) {
    HLOG(kWarning, "control channel: cannot bind {} ({}); liveness falls "
         "back to the main sockets", bind, zmq_strerror(zmq_errno()));
    zmq_close(router);
    zmq_ctx_term(ctx);
    return;
  }
  const u64 self = GetNodeId();
  std::vector<std::pair<u64, void *>> dealers;
  static const bool keep_pings =  // test hook: the partition hook spares them
      std::getenv("CLIO_TEST_PARTITION_KEEP_PINGS") != nullptr;
  u64 last_ping = 0;
  VoteState vote;
  std::vector<char> frame(kMaxPongBytes);
  while (!control_stop_.load(std::memory_order_relaxed)) {
    if (dealers.empty()) ConnectControlPeers(ctx, &dealers, &vote);
    const u64 t = SteadyNs();
    CountVotes(&vote, t);
    UpdateForeignServer();
    if (t - last_ping > 500000000ull) {  // ping every 0.5 s
      last_ping = t;
      const std::string ping =
          "P" + std::to_string(self) + " " + std::to_string(PeerLease::Now()) +
          PeerProtocols::Encode('p', OwnProtocol(), protocol_agreed_.load());
      for (auto &d : dealers) {
        if (!keep_pings &&
            Run2RunTestPartitioned(static_cast<u32>(d.first), false)) {
          continue;
        }
        zmq_send(d.second, ping.data(), ping.size(), ZMQ_DONTWAIT);
      }
    }
    std::vector<zmq_pollitem_t> items(1 + dealers.size());
    items[0] = {router, 0, ZMQ_POLLIN, 0};
    for (size_t i = 0; i < dealers.size(); ++i) {
      items[i + 1] = {dealers[i].second, 0, ZMQ_POLLIN, 0};
    }
    if (zmq_poll(items.data(), static_cast<int>(items.size()), 100) <= 0) {
      continue;
    }
    if (items[0].revents & ZMQ_POLLIN) AnswerPings(router, &vote);
    for (size_t i = 0; i < dealers.size(); ++i) {
      if (!(items[i + 1].revents & ZMQ_POLLIN)) continue;
      TakePongs(dealers[i].second, dealers[i].first, i, &frame, &vote);
    }
  }
  for (auto &d : dealers) zmq_close(d.second);
  zmq_close(router);
  zmq_ctx_term(ctx);
}

void IpcManager::NoteSendFailure(u64 node_id) {
  if (node_id >= kHeardSlots) return;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  last_send_fail_ns_[node_id].store(now, std::memory_order_relaxed);
}

u64 IpcManager::NsSinceSendFailure(u64 node_id) const {
  if (node_id >= kHeardSlots) return ~0ull;
  const u64 last = last_send_fail_ns_[node_id].load(std::memory_order_relaxed);
  if (last == 0) return ~0ull;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return now > last ? now - last : 0;
}

u64 IpcManager::NsSinceHeardFrom(u64 node_id) const {
  if (node_id >= kHeardSlots) return ~0ull;
  const u64 last = last_heard_ns_[node_id].load(std::memory_order_relaxed);
  if (last == 0) return ~0ull;
  const u64 now = static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  return now > last ? now - last : 0;
}

void IpcManager::SetAlive(u64 node_id) {
  // Every confirmed membership change advances the epoch (issue #856):
  // recovery claims are scoped by (epoch, dead node), so a node that dies,
  // rejoins and dies again is recoverable each time, while duplicate
  // coordinators within one epoch are still refused.
  membership_epoch_.fetch_add(1, std::memory_order_acq_rel);
  std::string ip;
  {
    // EXCLUSIVE: mutates the node's state and dead_nodes_ (see SetDead).
    std::unique_lock<std::shared_mutex> hl(hostfile_mu_);
    auto it = hostfile_map_.find(node_id);
    if (it == hostfile_map_.end()) return;
    if (it->second.state == NodeState::kAlive) return;  // Already alive
    // A dead node's rejoin adds no risk to unsynced data: whatever it held
    // was lost when it died (recorded then, in SetDead), and writes made
    // while it was down went to live successors. A node that never died
    // lost nothing: its verdict is withdrawn once its own process proves
    // it is the same one (SettleRejoined), never on the rejoin alone.
    ResolveHeldDeath(node_id);

    SetNodeStateLocked(node_id, NodeState::kAlive);

    // Remove from dead_nodes_ list
    dead_nodes_.erase(std::remove_if(dead_nodes_.begin(), dead_nodes_.end(),
                                     [node_id](const DeadNodeEntry &e) {
                                       return e.node_id == node_id;
                                     }),
                      dead_nodes_.end());
    ip = it->second.ip_address;
  }

  HLOG(kInfo, "IpcManager: Node {} ({}) marked as ALIVE", node_id, ip);
}

NodeState IpcManager::GetNodeState(u64 node_id) const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) return NodeState::kDead;
  return it->second.state;
}

void IpcManager::NoteInbound(u64 node_id) {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) return;
  it->second.last_inbound = std::chrono::steady_clock::now();
}

float IpcManager::SecondsSinceInbound(u64 node_id) const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) {
    return std::numeric_limits<float>::max();
  }
  return std::chrono::duration<float>(std::chrono::steady_clock::now() -
                                      it->second.last_inbound)
      .count();
}

void IpcManager::SetNodeState(u64 node_id, NodeState new_state) {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  SetNodeStateLocked(node_id, new_state);
}

void IpcManager::SetNodeStateLocked(u64 node_id, NodeState new_state) {
  auto it = hostfile_map_.find(node_id);
  if (it == hostfile_map_.end()) return;
  it->second.state = new_state;
  it->second.state_changed_at = std::chrono::steady_clock::now();
  hosts_cache_valid_ = false;
  node_states_version_.fetch_add(1, std::memory_order_acq_rel);
}

void IpcManager::SetSelfFenced(bool fenced) { self_fenced_ = fenced; }

u64 IpcManager::GetLeaderNodeId() const {
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  u64 leader = std::numeric_limits<u64>::max();
  for (const auto &[id, host] : hostfile_map_) {
    if (host.state == NodeState::kAlive && host.node_id < leader) {
      leader = host.node_id;
    }
  }
  return (leader == std::numeric_limits<u64>::max()) ? 0 : leader;
}

bool IpcManager::IsLeader() const { return GetNodeId() == GetLeaderNodeId(); }

u64 IpcManager::GetNeighborhoodLeaderNodeId(u64 for_node) const {
  // The neighborhood is the window [base, base + N) where N is the configured
  // neighborhood size and base = floor(for_node / N) * N. The leader is the
  // lowest *alive* node in that window. Computed from local SWIM membership,
  // so every node in the neighborhood agrees deterministically. Falls back to
  // for_node itself if the window has no other alive members.
  u32 n = CLIO_CONFIG_MANAGER->GetNeighborhoodSize();
  if (n == 0) {
    n = 1;
  }
  u64 base = (for_node / n) * n;
  u64 end = base + n;
  u64 leader = std::numeric_limits<u64>::max();
  std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
  for (const auto &[id, host] : hostfile_map_) {
    if (host.state == NodeState::kAlive && host.node_id >= base &&
        host.node_id < end && host.node_id < leader) {
      leader = host.node_id;
    }
  }
  return (leader == std::numeric_limits<u64>::max()) ? for_node : leader;
}

u64 IpcManager::GetNeighborhoodLeaderNodeId() const {
  return GetNeighborhoodLeaderNodeId(GetNodeId());
}

u64 IpcManager::AddNode(const std::string &ip_address, u32 port) {
  (void)port;  // Port stored elsewhere (ConfigManager) for now

  // Check if node already exists. SetAlive takes hostfile_mu_ itself, so it
  // runs after the scan's lock is released.
  auto find_existing = [&]() -> u64 {
    for (const auto &pair : hostfile_map_) {
      if (pair.second.ip_address == ip_address) return pair.first;
    }
    return std::numeric_limits<u64>::max();
  };
  u64 existing;
  {
    std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
    existing = find_existing();
  }
  if (existing != std::numeric_limits<u64>::max()) {
    HLOG(kInfo, "AddNode: Node {} already registered as node_id={}",
         ip_address, existing);
    SetAlive(existing);
    return existing;
  }

  // Assign next node ID (linear offset). Re-check under the exclusive lock:
  // another thread may have registered the same address in between.
  u64 new_node_id;
  {
    std::unique_lock<std::shared_mutex> hl(hostfile_mu_);
    existing = find_existing();
    if (existing != std::numeric_limits<u64>::max()) return existing;
    new_node_id = static_cast<u64>(hostfile_map_.size());
    Host host(ip_address, new_node_id);
    hostfile_map_[new_node_id] = host;
    hosts_cache_valid_ = false;
  }

  HLOG(kInfo, "AddNode: Registered {} as node_id={}", ip_address, new_node_id);
  return new_node_id;
}

namespace {

// Collect every IPv4/IPv6 address bound to a local network interface
// (loopback included). Used so IdentifyThisHost can recognize a hostfile
// entry that is an IP literal (or a hostname resolving to one of our
// interface IPs) as "this node" — hostname string matching alone breaks
// when the hostfile uses addresses instead of names.
std::set<std::string> CollectLocalInterfaceIps() {
  auto v = ctp::SystemInfo::GetLocalInterfaceIps();
  return std::set<std::string>(v.begin(), v.end());
}

// True when `entry` (an IP literal or a resolvable hostname from the
// hostfile) names an address that is bound to one of this node's local
// interfaces. Handles the case the hostname-only matcher misses:
// hostfiles written with raw IPs, or DNS/hosts names that resolve to a
// local NIC IP whose reverse name differs from gethostname().
bool HostMatchesLocalIp(const std::string &entry,
                        const std::set<std::string> &local_ips) {
  if (entry.empty() || local_ips.empty()) return false;
  if (local_ips.count(entry)) return true;  // already an IP literal we hold
  for (const auto &ip : ctp::SystemInfo::ResolveHostname(entry)) {
    if (local_ips.count(ip)) return true;
  }
  return false;
}

}  // namespace

bool IpcManager::IdentifyThisHost() {
  HLOG(kDebug, "Identifying current host");

  // Load hostfile if not already loaded
  if (hostfile_map_.empty()) {
    if (!LoadHostfile()) {
      HLOG(kError, "Error: Failed to load hostfile");
      return false;
    }
  }

  if (hostfile_map_.empty()) {
    HLOG(kError, "ERROR: No hosts available for identification");
    return false;
  }

  HLOG(kDebug, "Attempting to identify host among {} candidates",
       hostfile_map_.size());

  // Get port number for error reporting
  ConfigManager *config = CLIO_CONFIG_MANAGER;
  u32 port = config->GetPort();

  // Collect list of attempted hosts for error reporting
  std::vector<std::string> attempted_hosts;

  // Resolve our local hostname so we can identify which hostfile entry
  // corresponds to this node *without* using bind-failure as the test.
  // Bind-failure-based identity used to work, but breaks on multi-rail
  // fabrics like Aurora's Slingshot HSN: binding to a specific FQDN
  // succeeds on whichever rail the FQDN resolves to, then peers
  // routing via the *other* rail get silently dropped (the listener
  // is on the wrong interface). Solution: identify by hostname match,
  // then bind the actual server on "0.0.0.0" so it listens on every
  // local interface (mirrors how `client_tcp_transport_` is bound).
  std::string local_host = ctp::SystemInfo::GetHostname();
  if (local_host.empty()) {
    HLOG(kError, "Error: GetHostname() failed");
    return false;
  }
  std::string local_short =
      local_host.substr(0, local_host.find('.'));

  // All IPs bound to local interfaces, so a hostfile entry written as a
  // raw IP (or a name resolving to a local NIC) is recognized as this
  // node even when its reverse name differs from gethostname(). This also
  // covers containerized deployments (Docker networks) where the hostfile
  // lists IPs but gethostname() returns the compose service name.
  const std::set<std::string> local_ips = CollectLocalInterfaceIps();

  // Try to identify (by hostname OR local-IP match) and start the server.
  for (const auto &pair : hostfile_map_) {
    const Host &host = pair.second;
    attempted_hosts.push_back(host.ip_address);
    std::string entry_short =
        host.ip_address.substr(0, host.ip_address.find('.'));

    // Treat the synthetic "0.0.0.0" wildcard (pushed by LoadHostfile()
    // when no hostfile is configured) and loopback addresses as "always
    // me" so the runtime binds without needing the user to predeclare
    // the local hostname.
    bool is_loopback = (host.ip_address == "127.0.0.1") ||
                       (host.ip_address == "localhost") ||
                       (host.ip_address == "::1");
    // The hostfile may use NIC-suffixed names (e.g. "ares-comp-31-40g")
    // that resolve to a non-default fabric, while gethostname() returns
    // the plain short name ("ares-comp-31"). Accept a match when the
    // entry's short name starts with `<local_short>-` so suffixed
    // hostnames identify the same node correctly.
    bool suffix_match =
        entry_short.size() > local_short.size() + 1 &&
        entry_short.compare(0, local_short.size(), local_short) == 0 &&
        entry_short[local_short.size()] == '-';
    bool is_me = (host.ip_address == "0.0.0.0") ||
                 is_loopback ||
                 (host.ip_address == local_host) ||
                 (entry_short == local_short) ||
                 suffix_match ||
                 HostMatchesLocalIp(host.ip_address, local_ips);
    if (!is_me) continue;
    // An entry that names a port is this process only if the port is ours:
    // that is how several runtimes on one host tell themselves apart.
    if (host.port != 0 && host.port != port) {
      HLOG(kDebug, "Hostfile entry {}:{} is local but not our port {}",
           host.ip_address, host.port, port);
      continue;
    }

    // Bind to whatever address the hostfile entry advertises so an
    // override like CLIO_BIND_ADDR=127.0.0.1 actually pins the listener
    // to loopback (no Defender Firewall prompt). The fallback "0.0.0.0"
    // path is preserved for the synthetic wildcard and hostname-only
    // entries that don't resolve to a literal local IP.
    std::string bind_target =
        (host.ip_address == "0.0.0.0" ||
         host.ip_address == local_host ||
         entry_short == local_short || suffix_match)
            ? std::string("0.0.0.0")
            : host.ip_address;
    HLOG(kDebug, "Hostfile entry {} matches local host {}; binding {}",
         host.ip_address, local_host, bind_target);

    try {
      if (TryStartMainServer(bind_target, host.ip_address)) {
        HLOG(kInfo,
             "SUCCESS: Main server started on {}:{} "
             "(advertised as {}, node={})",
             bind_target, port, host.ip_address, host.node_id);
        this_host_ = host;
        return true;
      }
    } catch (const std::exception &e) {
      HLOG(kDebug, "Failed to bind {}:{} for {}: {}", bind_target,
           port, host.ip_address, e.what());
    } catch (...) {
      HLOG(kDebug, "Failed to bind 0.0.0.0:{} for {}: unknown error",
           port, host.ip_address);
    }
  }

  // Build detailed error message with hosts and port
  HLOG(kError, "ERROR: Could not start TCP server on any host from hostfile");
  HLOG(kError, "Port attempted: {}", port);
  HLOG(kError, "Hosts checked ({} total):", attempted_hosts.size());
  for (const auto &host_ip : attempted_hosts) {
    HLOG(kError, "  - {}", host_ip);
  }
  HLOG(kError, "");
  HLOG(
      kError,
      "This usually means another process is already running on the same port");
  HLOG(kError, "");
  HLOG(kError, "To check which process is using port {}, run:", port);
  HLOG(kError, "  Linux:   sudo lsof -i :{} -P -n", port);
  HLOG(kError, "           sudo netstat -tulpn | grep :{}", port);
  HLOG(kError, "  macOS:   sudo lsof -i :{} -P -n", port);
  HLOG(kError, "           sudo lsof -nP -iTCP:{} | grep LISTEN", port);
  HLOG(kError, "");
  HLOG(kError, "To stop the Clio runtime, run:");
  HLOG(kError, "  clio runtime stop");
  HLOG(kError, "");
  HLOG(kError, "Or kill the process directly:");
  HLOG(kError, "  pkill -9 clio");
  HLOG(kFatal, "  kill -9 <PID>");
  return false;
}

const std::string &IpcManager::GetCurrentHostname() const {
  return this_host_.ip_address;
}

namespace {
// Peer (run2run) transport, experiment: CLIO_PEER_TRANSPORT=socket swaps the
// peer listener(s) and peer connections from ZeroMQ to lightbeam's plain TCP
// SocketTransport (one sendmsg per message, TCP_NODELAY, no I/O threads).
// Measured on ares: a raw libzmq DEALER->ROUTER 64 B round trip is 253 us vs
// 79 us for blocking TCP between the same two nodes.
//
// CLIO_PEER_TRANSPORT=thallium (builds with CLIO_CORE_ENABLE_THALLIUM=ON)
// runs the same listeners and connections over Mercury on the fabric named
// by CLIO_LBM_THALLIUM_PROTOCOL (e.g. ofi+cxi on Slingshot); see
// clio_ctp/lightbeam/thallium_transport.h. Each listener keeps its TCP port,
// which then only answers the address exchange.
ctp::lbm::TransportType PeerTransportType() {
  static const ctp::lbm::TransportType t = [] {
    const char *e = std::getenv("CLIO_PEER_TRANSPORT");
    if (e != nullptr && std::string(e) == "socket") {
      return ctp::lbm::TransportType::kSocket;
    }
    if (e != nullptr && std::string(e) == "thallium") {
#if CTP_ENABLE_THALLIUM
      return ctp::lbm::TransportType::kThallium;
#else
      HLOG(kError,
           "CLIO_PEER_TRANSPORT=thallium needs a build with "
           "CLIO_CORE_ENABLE_THALLIUM=ON; using ZeroMQ");
#endif
    }
    return ctp::lbm::TransportType::kZeroMq;
  }();
  return t;
}

/**
 * Address handed to a peer listener of the given transport type.
 * ZeroMQ and socket listeners bind `bind_addr`. A Thallium listener's TCP
 * port binds every interface regardless; its address only tells Mercury
 * which interface an IP protocol should use, so it gets the address this
 * node advertises in the hostfile (the one peers dial) when that is known.
 *
 * @param type Transport type of the listener.
 * @param bind_addr Address ZeroMQ would bind (often 0.0.0.0).
 * @param advertise_addr Hostfile address of this node ("" if unknown).
 * @return The address to construct the listener with.
 */
const std::string &PeerListenAddr(ctp::lbm::TransportType type,
                                  const std::string &bind_addr,
                                  const std::string &advertise_addr) {
  if (type == ctp::lbm::TransportType::kThallium && !advertise_addr.empty()) {
    return advertise_addr;
  }
  return bind_addr;
}
}  // namespace

bool IpcManager::TryStartMainServer(const std::string &hostname,
                                    const std::string &advertise_addr) {
  ConfigManager *config = CLIO_CONFIG_MANAGER;

  try {
    // Create main server using Lightbeam TransportFactory
    std::string protocol = "tcp";
    u32 port = config->GetPort();

    HLOG(kDebug, "Attempting to start main server on {}:{}", hostname, port);

    // Size-tier listeners first: the peer recv thread starts once
    // main_transport_ is set and then reads tier_transports_ as final.
    tier_transports_.clear();
    for (int i = 0; i < NetTierSlots(); ++i) {
      u32 tport = port + kNetTierPortOffset + static_cast<u32>(i);
      const ctp::lbm::TransportType ttype =
          NetTierUsesZmq(i) ? ctp::lbm::TransportType::kZeroMq
                            : PeerTransportType();
      ctp::lbm::TransportPtr t = ctp::lbm::TransportFactory::Get(
          PeerListenAddr(ttype, hostname, advertise_addr), ttype,
          ctp::lbm::TransportMode::kServer, protocol, tport);
      if (!t) {
        HLOG(kError, "Failed to bind size-tier peer port {}:{}", hostname,
             tport);
        tier_transports_.clear();
        return false;
      }
      tier_transports_.push_back(std::move(t));
    }
    if (!tier_transports_.empty()) {
      HLOG(kInfo, "Size-tier peer ports: {} slots on {}..{}",
           tier_transports_.size(), port + kNetTierPortOffset,
           port + kNetTierPortOffset + tier_transports_.size() - 1);
    }

    main_transport_ = ctp::lbm::TransportFactory::Get(
        PeerListenAddr(PeerTransportType(), hostname, advertise_addr),
        PeerTransportType(), ctp::lbm::TransportMode::kServer, protocol, port);

    if (!main_transport_) {
      HLOG(kDebug,
           "Failed to create main server on {}:{} - server creation returned "
           "null",
           hostname, port);
      return false;
    }

    HLOG(kDebug, "Main server successfully bound to {}:{}", hostname, port);

    return true;

  } catch (const std::exception &e) {
    HLOG(kError, "Failed to start main server on {}:{} - exception: {}",
         hostname, config->GetPort(), e.what());
    return false;
  } catch (...) {
    HLOG(kError, "Failed to start main server on {}:{} - unknown exception",
         hostname, config->GetPort());
    return false;
  }
}

ctp::lbm::Transport *IpcManager::GetMainTransport() const {
  return main_transport_.get();
}

namespace {
struct NetTierCfg {
  std::vector<size_t> bounds;  // ascending upper bounds; tiers = bounds+1
  int lanes = 1;
  int slots = 0;
};
const NetTierCfg &GetNetTierCfg() {
  static const NetTierCfg cfg = [] {
    NetTierCfg c;
    if (const char *e = std::getenv("CLIO_NET_TIERS")) {
      std::string s(e);
      size_t pos = 0;
      while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = s.substr(pos, comma == std::string::npos
                                            ? std::string::npos
                                            : comma - pos);
        if (!tok.empty() && tok != "0") {
          c.bounds.push_back(
              static_cast<size_t>(ctp::ConfigParse::ParseSize(tok)));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
      }
      std::sort(c.bounds.begin(), c.bounds.end());
    }
    if (const char *e = std::getenv("CLIO_NET_TIER_LANES")) {
      c.lanes = std::max(1, std::atoi(e));
    }
    if (!c.bounds.empty() || c.lanes > 1) {
      c.slots = static_cast<int>(c.bounds.size() + 1) * c.lanes;
    }
    return c;
  }();
  return cfg;
}
}  // namespace

int IpcManager::NetTierSlots() { return GetNetTierCfg().slots; }

bool IpcManager::NetTierUsesZmq(int slot) {
  static const int zmq_from = [] {
    const char *e = std::getenv("CLIO_NET_TIER_ZMQ_FROM");
    return (e != nullptr && *e != '\0') ? std::atoi(e) : -1;
  }();
  const NetTierCfg &c = GetNetTierCfg();
  if (zmq_from < 0 || slot < 0 || slot >= c.slots) return false;
  return slot / c.lanes >= zmq_from;
}

int IpcManager::NetTierSlot(size_t bytes) {
  const NetTierCfg &c = GetNetTierCfg();
  if (c.slots == 0) return -1;
  size_t tier = 0;
  while (tier < c.bounds.size() && bytes >= c.bounds[tier]) ++tier;
  int lane = 0;
  if (c.lanes > 1) {
    // Senders are single threads (the net send worker), but keep it safe.
    static std::atomic<u32> rr{0};
    lane = static_cast<int>(rr.fetch_add(1, std::memory_order_relaxed) %
                            static_cast<u32>(c.lanes));
  }
  return static_cast<int>(tier) * c.lanes + lane;
}

ctp::lbm::Transport *IpcManager::GetClientTransport(IpcMode mode) const {
  if (mode == IpcMode::kTcp) return client_tcp_transport_.get();
  if (mode == IpcMode::kIpc) return client_ipc_transport_.get();
  return nullptr;
}

const Host &IpcManager::GetThisHost() const { return this_host_; }

size_t IpcManager::GetRuntimeHeapAllocatedBytes() const {
#if CTP_IS_HOST
  // CTP_MALLOC is the private heap backing NewObj and the client-ZMQ
  // AllocateBuffer path. GetCurrentlyAllocatedSize() returns 0 unless built
  // with CTP_ALLOC_TRACK_SIZE (CLIO_CORE_ENABLE_LEAK_CHECK).
  // Tasks are carved from CTP_MALLOC (ctp::make_shared(CTP_MALLOC, ...) in
  // NewTask) and freed by RAII when the last shared_ptr owner drops, so a leaked
  // task is already visible in GetCurrentlyAllocatedSize() below. (The former
  // RuntimeTaskAllocBytes side-counter — needed when NewTask used global
  // operator new — was removed with DelTask; keeping its now-undecremented
  // increment made every freed task look leaked.)
  size_t total = CTP_MALLOC->GetCurrentlyAllocatedSize();
#if defined(CTP_ALLOC_TRACK_SIZE)
  // The runtime's AllocateBuffer draws from the per-process SHM
  // MultiProcessAllocator segments (not CTP_MALLOC), so add their outstanding
  // bytes too — otherwise a leaked runtime buffer is invisible here.
  {
    std::lock_guard<std::mutex> lock(shm_mutex_);
    for (auto *alloc : alloc_vector_) {
      if (alloc != nullptr) {
        total += alloc->GetCurrentlyAllocatedSize();
      }
    }
  }
#endif
  return total;
#else
  return 0;
#endif
}

size_t IpcManager::ReportRuntimeLeaks(const char *phase) const {
#if defined(CTP_ALLOC_TRACK_SIZE) && CTP_IS_HOST
  // Private heap (NewTask/NewObj/client-ZMQ buffers). At shutdown this
  // legitimately still holds process-lifetime runtime state (pools, config,
  // module manager) that is only released at static teardown -- so report it at
  // INFO, NOT as a leak, to avoid false positives. Genuinely unfreed CTP_MALLOC
  // allocations are caught for real by the MallocAllocator destructor
  // (ctp::ipc::AllocatorLeakChecker) which runs at static teardown, after that
  // process-lifetime state is gone.
  const size_t priv = CTP_MALLOC->GetCurrentlyAllocatedSize();
  if (priv != 0) {
    HLOG(kInfo,
         "[leak][runtime] {}: CTP_MALLOC private heap holds {} bytes (may be "
         "process-lifetime state; verified clean at static teardown)",
         phase, priv);
  }

  // Per-process SHM segments the runtime's AllocateBuffer draws from. These
  // MultiProcessAllocators are placement-constructed in shared memory and never
  // get a C++ destructor, so this scan is the ONLY place their leaks surface.
  // Every buffer MUST be freed by shutdown, so any outstanding bytes here are a
  // real shared-memory leak (reported at ERROR). This is the return value.
  size_t shm_leaked = 0;
  {
    std::lock_guard<std::mutex> lock(shm_mutex_);
    for (size_t i = 0; i < alloc_vector_.size(); ++i) {
      auto *alloc = alloc_vector_[i];
      if (alloc == nullptr) {
        continue;
      }
      const size_t out = alloc->GetCurrentlyAllocatedSize();
      if (out != 0) {
        shm_leaked += out;
        HLOG(kError,
             "[leak][runtime] {}: SHM allocator #{} leaked {} bytes "
             "(outstanding at shutdown)",
             phase, i, out);
      }
    }
  }

  if (shm_leaked == 0) {
    HLOG(kInfo, "[leak][runtime] {}: no outstanding SHM buffers", phase);
  } else {
    HLOG(kError, "[leak][runtime] {}: {} total SHM bytes leaked", phase,
         shm_leaked);
  }
  return shm_leaked;
#else
  (void)phase;
  return 0;
#endif
}

IpcManager::~IpcManager() {
  // One-shot client-response send tally (#968). Emitted here because SendOut
  // is driven from a periodic admin task and has no exit of its own to hook.
  // No-ops in a process that never sent a client response, so clients and
  // short-lived tools stay silent.
  IpcCpu2CpuZmq::LogSendTally();
#if defined(CTP_ALLOC_TRACK_SIZE) && CTP_IS_HOST
  ReportRuntimeLeaks("~IpcManager");
#endif
}

FullPtr<char> IpcManager::AllocateBuffer(size_t size) {
#if CTP_IS_HOST
  // HOST-ONLY PATH: The device implementation is in ipc_manager.h

  // RUNTIME PATH: draw from per-process shared-memory segments (same growable
  // MultiProcessAllocator strategy as the SHM client below), NOT CTP_MALLOC.
  // Buffers and FutureShm allocated here must be resolvable from another
  // process so a task this runtime punts to its fallback (main) can have its
  // FutureShm completed IN PLACE by main. MultiProcessAllocator gives each
  // worker thread its own lock-free block (like malloc's per-thread arenas), so
  // unlike the single-lock main BuddyAllocator it absorbs the runtime's
  // high-concurrency churn without contending. The runtime falls through to the
  // shared steps 1-4 (it is the SHM owner; IsRuntime() gates registration in
  // IncreaseClientShm so it does not ClientSend to itself).
  const bool is_runtime =
      (CLIO_RUNTIME_MANAGER != nullptr) && CLIO_RUNTIME_MANAGER->IsRuntime();

  // CLIENT TCP/IPC PATH: Use private memory (no shared memory needed). The
  // runtime always uses the SHM path regardless of ipc_mode_.
  if (!is_runtime && ipc_mode_ != IpcMode::kShm) {
    FullPtr<char> buffer = CTP_MALLOC->AllocateObjs<char>(size);
    if (buffer.IsNull()) {
      HLOG(kError,
           "AllocateBuffer: CTP_MALLOC failed for {} bytes (client ZMQ mode)",
           size);
    }
    return buffer;
  }

  // CLIENT SHM PATH: Use per-process shared memory allocation strategy
  // 1. Check last accessed allocator first (fast path)
  if (last_alloc_ != nullptr) {
    FullPtr<char> buffer = last_alloc_->AllocateObjs<char>(size);
    if (!buffer.IsNull()) {
      return buffer;
    }
  }

  // 2. Check all allocators in alloc_vector_
  {
    std::lock_guard<std::mutex> lock(shm_mutex_);
    for (auto *alloc : alloc_vector_) {
      if (alloc != nullptr && alloc != last_alloc_) {
        FullPtr<char> buffer = alloc->AllocateObjs<char>(size);
        if (!buffer.IsNull()) {
          last_alloc_ = alloc;  // Update last accessed
          return buffer;
        }
      }
    }
  }

  // 3. All existing allocators are full - create new shared memory segment
  // Calculate segment size: (requested_size + 32MB metadata) * 1.2 multiplier
  //
  // These segments are never released, so a workload that keeps landing here
  // grows shared memory without bound (measured: 509 segments / 57 GiB in one
  // papers100M epoch). CLIO_SHM_TRACE=1 prints who asked, which is the only
  // way to tell a genuine capacity need from an allocation the existing
  // arenas should have been able to serve.
  if (std::getenv("CLIO_SHM_TRACE") != nullptr) {
#if CLIO_RUN_HAS_EXECINFO
    void *frames[24];
    int n = backtrace(frames, 24);
    char **syms = backtrace_symbols(frames, n);
    HLOG(kError, "[SHM-TRACE] growing for a {} byte request; callers:", size);
    for (int i = 0; i < n && syms != nullptr; ++i) {
      HLOG(kError, "[SHM-TRACE]   {}", syms[i]);
    }
    free(syms);
#else
    HLOG(kError, "[SHM-TRACE] growing for a {} byte request; no backtrace on "
         "this platform (execinfo.h absent)", size);
#endif
  }
  size_t new_size = static_cast<size_t>((size + kShmMetadataOverhead) *
                                        kShmAllocationMultiplier);
  if (!IncreaseClientShm(new_size)) {
    HLOG(kError, "AllocateBuffer: Failed to increase memory for {} bytes",
         size);
    return FullPtr<char>::GetNull();
  }

  // 4. Retry allocation from the newly created allocator (last_alloc_)
  if (last_alloc_ != nullptr) {
    FullPtr<char> buffer = last_alloc_->AllocateObjs<char>(size);
    if (!buffer.IsNull()) {
      return buffer;
    }
  }

  HLOG(kError,
       "AllocateBuffer: Failed to allocate {} bytes even after increasing "
       "memory",
       size);
  return FullPtr<char>::GetNull();
#else
  // GPU PATH: Implementation is in ipc_manager.h as inline function
  return FullPtr<char>::GetNull();
#endif  // CTP_IS_HOST
}

namespace {

/** The buffer one thread reuses (AcquireScratchBuffer). */
struct ThreadScratch {
  FullPtr<char> buf_ = FullPtr<char>::GetNull();  ///< kept buffer, or null
  size_t cap_ = 0;     ///< its size
  u64 gen_ = 0;        ///< runtime generation it was allocated under
  bool out_ = false;   ///< handed out and not yet released
  /** Free the kept buffer when the thread ends, if it is safe to. */
  ~ThreadScratch() {
    auto *ipc = CLIO_IPC;
    if (buf_.IsNull() || out_ || ipc == nullptr) return;
    if (ipc->GetConnectedGeneration() == gen_) ipc->FreeBuffer(buf_);
  }
};
thread_local ThreadScratch t_scratch;

}  // namespace

FullPtr<char> IpcManager::AcquireScratchBuffer(size_t size) {
#if CTP_IS_HOST
  ThreadScratch &s = t_scratch;
  if (size == 0 || size > kMaxScratchBuffer || s.out_) {
    return AllocateBuffer(size);
  }
  const u64 gen = GetConnectedGeneration();
  if (!s.buf_.IsNull() && s.gen_ != gen) {
    // Allocated before the runtime was replaced: never reused, and not freed
    // either (its allocator may no longer be this client's). One leaked
    // buffer per thread per restart.
    s.buf_ = FullPtr<char>::GetNull();
  }
  if (!s.buf_.IsNull() && s.cap_ < size) {
    FreeBuffer(s.buf_);
    s.buf_ = FullPtr<char>::GetNull();
  }
  if (s.buf_.IsNull()) {
    size_t cap = 64 * 1024;
    while (cap < size) cap <<= 1;
    s.buf_ = AllocateBuffer(cap);
    if (s.buf_.IsNull()) return AllocateBuffer(size);
    s.cap_ = cap;
    s.gen_ = gen;
  }
  s.out_ = true;
  return s.buf_;
#else
  return AllocateBuffer(size);
#endif
}

void IpcManager::ReleaseScratchBuffer(FullPtr<char> buf, bool done) {
#if CTP_IS_HOST
  if (buf.IsNull()) return;
  ThreadScratch &s = t_scratch;
  if (s.out_ && buf.ptr_ == s.buf_.ptr_) {
    s.out_ = false;
    if (!done) s.buf_ = FullPtr<char>::GetNull();  // retired: never reused
    return;
  }
  if (done) FreeBuffer(buf);
#endif
}

void IpcManager::FreeBuffer(FullPtr<char> buffer_ptr) {
#if CTP_IS_HOST
  // HOST PATH: Check various allocators
  if (buffer_ptr.IsNull()) {
    return;
  }

  // Check if allocator ID is null (private memory allocated with CTP_MALLOC)
  if (buffer_ptr.shm_.alloc_id_ == ctp::ipc::AllocatorId::GetNull()) {
    // Private memory - use CTP_MALLOC->Free() for RUNTIME-allocated buffers
    // In RUNTIME mode, AllocateBuffer uses CTP_MALLOC which adds MallocPage
    // header
    CTP_MALLOC->Free(buffer_ptr);
    return;
  }

  // Check main allocator
  if (main_allocator_ && buffer_ptr.shm_.alloc_id_ == main_allocator_id_) {
    main_allocator_->Free(buffer_ptr);
    return;
  }

  // Check per-process shared memory allocators via alloc_map_.
  //
  // alloc_map_ is a std::unordered_map; mutation (IncreaseClientShm,
  // RegisterMemory, WreapDeadIpcs, KillIpcs) is serialised under
  // allocator_map_lock_'s write-side. A bare find() here races with
  // those writers, and a concurrent rehash can deref a stale bucket
  // pointer — caught here under sustained write load as a segfault
  // in the runtime's bdev path. Match ToFullPtr's read-locked pattern.
  u64 alloc_key = (static_cast<u64>(buffer_ptr.shm_.alloc_id_.major_) << 32) |
                  static_cast<u64>(buffer_ptr.shm_.alloc_id_.minor_);
  ctp::ipc::MultiProcessAllocator *resolved_alloc = nullptr;
  {
    allocator_map_lock_.ReadLock();
    auto it = alloc_map_.find(alloc_key);
    if (it != alloc_map_.end()) {
      resolved_alloc = it->second;
    }
    allocator_map_lock_.ReadUnlock();
  }
  if (resolved_alloc != nullptr) {
    // A process that died holding its segment's allocator lock would hold
    // this thread forever: the free is abandoned instead (the reaper
    // unmaps the dead process's segments whole).
    if (!resolved_alloc->FreeOffsetUnlessHolderDead(
            ctp::ipc::OffsetPtr<>(buffer_ptr.shm_.off_.load()))) {
      HLOG(kDebug, "FreeBuffer: allocator {}.{} held by a dead process; "
           "free abandoned", buffer_ptr.shm_.alloc_id_.major_,
           buffer_ptr.shm_.alloc_id_.minor_);
    }
    return;
  }

  // GPU client-registered backends use AllocatorIds outside alloc_map_ —
  // the host never frees them here (the client owns the device memory and
  // releases it through FreeGpuBackend / admin DeregisterMemory). Silently
  // skip the free for those allocator ids by checking gpu_ipc_ first.
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
  if (gpu_ipc_) {
    for (const auto &dev : gpu_ipc_->per_gpu_devices_) {
      if (dev.client_backends.find(alloc_key) != dev.client_backends.end()) {
        return;
      }
    }
  }
#endif

  HLOG(kWarning, "FreeBuffer: Could not find allocator for alloc_id ({}.{})",
       buffer_ptr.shm_.alloc_id_.major_, buffer_ptr.shm_.alloc_id_.minor_);
#else
  // GPU PATH: Implementation is in ipc_manager.h as inline function
#endif  // CTP_IS_HOST
}

namespace {
thread_local int tls_send_slot = -1;
}  // namespace

int IpcManager::NetSendThreads() {
  static const int n = [] {
    const char *e = std::getenv("CLIO_NET_SEND_THREADS");
    return e != nullptr ? std::max(0, std::atoi(e)) : 0;
  }();
  return n;
}

void IpcManager::SetSendSlot(int slot) { tls_send_slot = slot; }

ctp::lbm::Transport *IpcManager::GetOrCreateClient(const std::string &addr,
                                                    int port,
                                                    const char *lane) {
  // Create key for the pool map. The lane suffix gives distinct traffic
  // classes (bulk task payloads vs small responses) their own connection
  // and thus their own socket mutex + ZMQ pipe (issue #892). Backoff is per
  // peer (addr:port), shared by every lane and send slot.
  std::string peer = addr + ":" + std::to_string(port);
  std::string key = peer;
  if (lane != nullptr && *lane != '\0') {
    key += "#";
    key += lane;
  }
  if (tls_send_slot >= 0) {
    key += "#s" + std::to_string(tls_send_slot);
  }

  // A failed dial returns nullptr and the caller retries; the table bounds
  // how often that retry really dials (exponential backoff per peer) and
  // never holds a lock across the dial. TransportFactory::Get throws when the
  // address is unroutable; the table turns that into a failure, so a
  // malformed identity never terminates the runtime.
  ctp::lbm::PeerDialReport rep;
  ctp::lbm::Transport *t = client_pool_.GetOrDial(
      key, peer,
      [this, &addr, port](std::string *error) {
        return DialPeerClient(addr, port, error);
      },
      &rep);
  switch (rep.status_) {
    case ctp::lbm::PeerDialStatus::kDialed:
      if (rep.log_) {
        HLOG(kInfo,
             "[ClientPool] Connection established to {} after {} failed "
             "dials",
             key, rep.streak_);
      } else {
        HLOG(kInfo, "[ClientPool] Connection established to {}", key);
      }
      break;
    case ctp::lbm::PeerDialStatus::kFailed:
      if (rep.log_) {
        HLOG(kError,
             "[ClientPool] Failed to dial {}: {} (failure {} in a row, "
             "{} unlogged since last report, next dial in {} ms)",
             key, rep.error_, rep.streak_, rep.suppressed_,
             rep.backoff_.count());
      }
      break;
    default:
      break;
  }
  return t;
}

ctp::lbm::TransportPtr IpcManager::DialPeerClient(const std::string &addr,
                                                  int port,
                                                  std::string *error) {
  HLOG(kDebug, "[ClientPool] Dialing {}:{}", addr, port);
  ctp::lbm::TransportType ttype = PeerTransportType();
  {
    auto *config_manager = CLIO_CONFIG_MANAGER;
    const int slot = port - static_cast<int>(config_manager->GetPort()) -
                     static_cast<int>(kNetTierPortOffset);
    if (NetTierUsesZmq(slot)) ttype = ctp::lbm::TransportType::kZeroMq;
  }
  ctp::lbm::TransportPtr transport = ctp::lbm::TransportFactory::Get(
      addr, ttype, ctp::lbm::TransportMode::kClient, "tcp", port);
  if (!transport) *error = "transport factory returned no client";
  return transport;
}

std::shared_ptr<ctp::lbm::Transport> IpcManager::GetOrCreateClientByIdentity(
    const std::string &key_id, const std::string &dial_addr, int port) {
  // Key: routing identity + advertised response port. Two clients that happen
  // to pick the same ephemeral port still differ by identity, and the same
  // client reusing a port across reconnects re-resolves to a fresh dial.
  std::string key = key_id + ":" + std::to_string(port);

  std::lock_guard<std::mutex> lock(client_pool_mutex_);
  auto it = client_dial_backs_.find(key);
  if (it != client_dial_backs_.end()) {
    client_dial_back_lru_.splice(client_dial_back_lru_.begin(),
                                 client_dial_back_lru_, it->second.lru_pos_);
    return it->second.transport_;
  }

  // Miss: make room first, so the table never holds more than the cap. An
  // evicted entry's socket closes once its last in-flight response is sent.
  TrimClientDialBacksLocked(max_client_dial_backs_ - 1);

  // TransportFactory::Get throws when the address is unroutable; a malformed
  // client identity must never terminate the runtime, so report and return
  // nullptr (RecvIn then logs the response as undeliverable).
  ctp::lbm::TransportPtr transport;
  try {
    transport = ctp::lbm::TransportFactory::Get(
        dial_addr, ctp::lbm::TransportType::kZeroMq,
        ctp::lbm::TransportMode::kClient, "tcp", port);
  } catch (const std::exception &e) {
    HLOG(kError, "[DialBack] Failed to dial back to {}:{} (id={}): {}",
         dial_addr, port, key_id, e.what());
    return nullptr;
  }
  if (!transport) {
    HLOG(kError, "[DialBack] Failed to dial back to {}:{} (id={})", dial_addr,
         port, key_id);
    return nullptr;
  }

  client_dial_back_lru_.push_front(key);
  ClientDialBack &entry = client_dial_backs_[key];
  entry.transport_ = std::shared_ptr<ctp::lbm::Transport>(std::move(transport));
  entry.lru_pos_ = client_dial_back_lru_.begin();
  HLOG(kDebug, "[DialBack] dial-back to {}:{} cached (id={}, {} cached)",
       dial_addr, port, key_id, client_dial_backs_.size());
  return entry.transport_;
}

void IpcManager::TrimClientDialBacksLocked(size_t limit) {
  while (client_dial_backs_.size() > limit && !client_dial_back_lru_.empty()) {
    const std::string &victim = client_dial_back_lru_.back();
    HLOG(kDebug, "[DialBack] evicting least recently used dial-back {}",
         victim);
    client_dial_backs_.erase(victim);
    client_dial_back_lru_.pop_back();
  }
}

size_t IpcManager::GetClientDialBackCount() const {
  std::lock_guard<std::mutex> lock(client_pool_mutex_);
  return client_dial_backs_.size();
}

size_t IpcManager::GetMaxClientDialBacks() const {
  std::lock_guard<std::mutex> lock(client_pool_mutex_);
  return max_client_dial_backs_;
}

void IpcManager::SetMaxClientDialBacks(size_t max_dial_backs) {
  std::lock_guard<std::mutex> lock(client_pool_mutex_);
  max_client_dial_backs_ = max_dial_backs < 1 ? 1 : max_dial_backs;
  TrimClientDialBacksLocked(max_client_dial_backs_);
}

void IpcManager::ClearClientPool() {
  size_t n_dial_backs = 0;
  {
    std::lock_guard<std::mutex> lock(client_pool_mutex_);
    n_dial_backs = client_dial_backs_.size();
    client_dial_backs_.clear();
    client_dial_back_lru_.clear();
  }
  size_t n_peers = client_pool_.Size();
  client_pool_.Clear();
  HLOG(kInfo,
       "[ClientPool] Cleared {} persistent connections and {} dial-backs",
       n_peers, n_dial_backs);
}

void IpcManager::EvictClientByIdentity(const std::string &key_id, int port) {
  // Called when a client response was dropped as undeliverable (issue #722).
  // Removing the entry closes the socket once no in-flight response holds it
  // (issue #1065), and the client's next request dials afresh.
  std::string key = key_id + ":" + std::to_string(port);
  std::lock_guard<std::mutex> lock(client_pool_mutex_);
  auto it = client_dial_backs_.find(key);
  if (it == client_dial_backs_.end()) {
    return;
  }
  client_dial_back_lru_.erase(it->second.lru_pos_);
  client_dial_backs_.erase(it);
  HLOG(kInfo, "[DialBack] Evicted dead client connection (id={}, port={})",
       key_id, port);
}

// CLIO_NET_QPROF=1: how long a task sits on a net_queue_ priority lane between
// EnqueueNetTask and the net worker popping it. This is queue+wakeup latency
// only -- serialization and the wire are measured separately by CLIO_NET_TRACE.
// Exact when at most one task per priority is outstanding (the synchronous
// request/response pattern the collective benchmark drives); under concurrency
// it reads as "age of the most recent push", which still bounds the wait.
namespace netqprof {
static std::atomic<uint64_t> push_ns[kNetQueueNumPriorities];
static std::atomic<uint64_t> wait_sum_ns[kNetQueueNumPriorities];
static std::atomic<uint64_t> wait_max_ns[kNetQueueNumPriorities];
static std::atomic<uint64_t> wait_n[kNetQueueNumPriorities];
static std::atomic<uint64_t> dump_n{0};
inline bool On() {
  static bool on = [] {
    const char *e = std::getenv("CLIO_NET_QPROF");
    return e != nullptr && *e != '\0' && *e != '0';
  }();
  return on;
}
inline uint64_t NowNs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
// Server-side residency: RecvIn (a peer's task lands here) -> the moment its
// response is handed to the send queue. Everything the receiving node spends on
// somebody else's task: lane push, worker wakeup, execute, EndTask. Keyed by
// the originating node + its task id so concurrent inbound tasks don't collide.
static std::mutex life_mu;
static std::unordered_map<uint64_t, uint64_t> life_start;
static std::atomic<uint64_t> life_sum_ns{0};
static std::atomic<uint64_t> life_max_ns{0};
static std::atomic<uint64_t> life_n{0};
inline uint64_t LifeKey(u32 node_id, u32 unique, size_t net_key) {
  return (static_cast<uint64_t>(node_id) << 56) ^
         (static_cast<uint64_t>(unique) << 24) ^
         static_cast<uint64_t>(net_key);
}
inline void Dump() {
  uint64_t c = dump_n.fetch_add(1) + 1;
  if (c % 256 != 0) return;
  {
    uint64_t ln = life_n.load();
    if (ln > 0) {
      HLOG(kInfo, "[NETQPROF] server_residency n={} mean={}us max={}us", ln,
           life_sum_ns.load() / 1000 / ln, life_max_ns.load() / 1000);
    }
  }
  static const char *names[kNetQueueNumPriorities] = {
      "sendin_lat", "sendin_io", "sendout_lat",
      "sendout_io", "cli_tcp",   "cli_ipc"};
  for (u32 i = 0; i < kNetQueueNumPriorities; ++i) {
    uint64_t n = wait_n[i].load();
    if (n == 0) continue;
    HLOG(kInfo, "[NETQPROF] {} n={} mean_wait={}us max_wait={}us", names[i], n,
         wait_sum_ns[i].load() / 1000 / n, wait_max_ns[i].load() / 1000);
  }
}
}  // namespace netqprof

void IpcManager::NetProfMarkRecvIn(const clio::run::shared_ptr<Task> &task) {
  if (!netqprof::On() || task.IsNull()) return;
  uint64_t key = netqprof::LifeKey(task->task_id_.node_id_,
                                   task->task_id_.unique_,
                                   task->task_id_.net_key_);
  std::lock_guard<std::mutex> lk(netqprof::life_mu);
  netqprof::life_start[key] = netqprof::NowNs();
}

/** The four cross-node Send priorities (not the client response ones). */
static inline bool IsCrossNodeSend(NetQueuePriority p) {
  return p == NetQueuePriority::kSendInLatency ||
         p == NetQueuePriority::kSendInIO ||
         p == NetQueuePriority::kSendOutLatency ||
         p == NetQueuePriority::kSendOutIO;
}

void IpcManager::EnqueueNetTask(Future<Task> future,
                                NetQueuePriority priority) {
  if (net_queue_.IsNull()) {
    HLOG(kError, "EnqueueNetTask: net_queue_ is null");
    return;
  }

  // Get lane 0 (single lane) with the specified priority
  u32 priority_idx = static_cast<u32>(priority);
  auto &lane = net_queue_->GetLane(0, priority_idx);
  bool was_empty = lane.Empty();
  if (evlat::On() && IsCrossNodeSend(priority)) {
    auto t = future.GetTaskPtr();
    if (!t.IsNull()) {
      if (RunContext *rc = t->RunCtxPtr()) rc->net_enq_cyc_ = CycleNow();
    }
  }
  if (netqprof::On()) {
    netqprof::push_ns[priority_idx].store(netqprof::NowNs(),
                                          std::memory_order_relaxed);
    if (priority == NetQueuePriority::kSendOutLatency ||
        priority == NetQueuePriority::kSendOutIO) {
      auto t = future.GetTaskPtr();
      if (!t.IsNull()) {
        uint64_t key = netqprof::LifeKey(t->task_id_.node_id_,
                                         t->task_id_.unique_,
                                         t->task_id_.net_key_);
        uint64_t started = 0;
        {
          std::lock_guard<std::mutex> lk(netqprof::life_mu);
          auto it = netqprof::life_start.find(key);
          if (it != netqprof::life_start.end()) {
            started = it->second;
            netqprof::life_start.erase(it);
          }
        }
        if (started != 0) {
          uint64_t d = netqprof::NowNs() - started;
          netqprof::life_sum_ns += d;
          netqprof::life_n++;
          uint64_t cur = netqprof::life_max_ns.load();
          while (d > cur &&
                 !netqprof::life_max_ns.compare_exchange_weak(cur, d)) {}
        }
      }
    }
  }
  {
    // Never block: the net worker is this ring's only consumer AND one of
    // its producers (see net_overflow_). Spill instead of waiting for space.
    std::lock_guard<std::mutex> push_lk(net_push_mu_);
    auto &spill = net_overflow_[priority_idx];
    if (!spill.empty() || lane.Size() + 1 >= lane.GetDepth()) {
      spill.push_back(future);
      net_overflow_size_[priority_idx].fetch_add(1, std::memory_order_relaxed);
      was_empty = was_empty || spill.size() == 1;
    } else {
      lane.Push(future);
    }
  }

  // Pick the worker that drains this priority's queue. Cross-node Send
  // priorities (kSendIn{Latency,IO} / kSendOut{Latency,IO}) are owned
  // by net_send_worker; client response priorities (kClientSendTcp /
  // kClientSendIpc) are owned by net_recv_worker (the ROUTER socket is
  // shared with ClientRecv).
  if (was_empty) {
    TaskLane *wake_lane = nullptr;
    switch (priority) {
      case NetQueuePriority::kSendInLatency:
      case NetQueuePriority::kSendInIO:
      case NetQueuePriority::kSendOutLatency:
      case NetQueuePriority::kSendOutIO:
        wake_lane = net_send_lane_ ? net_send_lane_ : net_lane_;
        break;
      case NetQueuePriority::kClientSendTcp:
      case NetQueuePriority::kClientSendIpc:
        wake_lane = net_recv_lane_ ? net_recv_lane_ : net_lane_;
        break;
    }
    if (wake_lane) {
      // force=true: this push went to a net_queue_ priority lane, which is NOT
      // in the net worker's SuspendMe re-check set — the parked-skip handshake
      // is unpaired here, so the signal must be unconditional (see AwakenWorker).
      AwakenWorker(wake_lane, /*force=*/true);
    }
    HLOG(kDebug,
         "[TRACE768] t={} EnqueueNetTask prio={} was_empty={} wake_lane={} "
         "lane_tid={} send_lane_set={} recv_lane_set={} net_lane_set={}",
         std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), priority_idx, was_empty, wake_lane != nullptr,
         wake_lane ? wake_lane->GetTid() : -1, net_send_lane_ != nullptr,
         net_recv_lane_ != nullptr, net_lane_ != nullptr);
  } else {
    HLOG(kDebug, "[TRACE768] t={} EnqueueNetTask prio={} was_empty=FALSE (no wake)",
         std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(), priority_idx);
  }

  HLOG(kDebug,
       "EnqueueNetTask: priority={}, was_empty={}, send_lane={}, recv_lane={}",
       priority_idx, was_empty, net_send_lane_ != nullptr,
       net_recv_lane_ != nullptr);
}

bool IpcManager::TryPopNetTask(NetQueuePriority priority,
                               Future<Task> &future) {
  if (net_queue_.IsNull()) {
    return false;
  }

  // Get lane 0 (single lane) with the specified priority
  u32 priority_idx = static_cast<u32>(priority);
  auto &lane = net_queue_->GetLane(0, priority_idx);

  // With dedicated send threads the ring has several consumers; the pop is
  // cheap, the send that follows runs unlocked.
  std::unique_lock<std::mutex> pop_lk(net_pop_mu_, std::defer_lock);
  if (NetSendThreads() > 0) pop_lk.lock();
  bool popped = lane.Pop(future);
  if (!popped &&
      net_overflow_size_[priority_idx].load(std::memory_order_relaxed) != 0) {
    // The ring is empty, so every spilled task is now the oldest: serve the
    // spill in order until producers can use the ring again.
    std::lock_guard<std::mutex> push_lk(net_push_mu_);
    auto &spill = net_overflow_[priority_idx];
    if (!spill.empty()) {
      future = spill.front();
      spill.pop_front();
      net_overflow_size_[priority_idx].fetch_sub(1, std::memory_order_relaxed);
      popped = true;
    }
  }
  if (popped) {
    if (evlat::On() && IsCrossNodeSend(priority)) {
      auto t = future.GetTaskPtr();
      RunContext *rc = t.IsNull() ? nullptr : t->RunCtxPtr();
      if (rc != nullptr && rc->net_enq_cyc_ != 0) {
        const bool is_in = priority == NetQueuePriority::kSendInLatency ||
                           priority == NetQueuePriority::kSendInIO;
        evlat::Span(is_in ? evlat::kOriginNetQ : evlat::kRemoteNetQ,
                    rc->net_enq_cyc_, CycleNow());
        rc->net_enq_cyc_ = 0;
      }
    }
    if (netqprof::On()) {
      uint64_t pushed =
          netqprof::push_ns[priority_idx].load(std::memory_order_relaxed);
      if (pushed != 0) {
        uint64_t w = netqprof::NowNs() - pushed;
        netqprof::wait_sum_ns[priority_idx] += w;
        netqprof::wait_n[priority_idx]++;
        uint64_t cur = netqprof::wait_max_ns[priority_idx].load();
        while (w > cur &&
               !netqprof::wait_max_ns[priority_idx].compare_exchange_weak(cur, w)) {}
        netqprof::Dump();
      }
    }
    return true;
  }

  return false;
}

//==============================================================================
// Per-Process Shared Memory Management
//==============================================================================

bool IpcManager::IncreaseClientShm(size_t size) {
  HLOG(kDebug, "IncreaseClientShm CALLED: size={}", size);
  std::lock_guard<std::mutex> lock(shm_mutex_);
  // Acquire writer lock on allocator_map_lock_ during memory increase
  // This ensures exclusive access to the allocator_map_ structures
  allocator_map_lock_.WriteLock();

  int pid = ctp::SystemInfo::GetPid();
  u32 index = shm_count_.fetch_add(1, std::memory_order_relaxed);

  // Create shared memory name: clio_{pid}_{index}
  std::string shm_name =
      "clio_" + std::to_string(pid) + "_" + std::to_string(index);

  // Add 32MB metadata overhead
  size_t total_size = size + kShmMetadataOverhead;

  HLOG(kInfo,
       "IpcManager::IncreaseClientShm: Creating {} with size {} ({} + {} "
       "overhead)",
       shm_name, total_size, size, kShmMetadataOverhead);

  try {
    // Create the shared memory backend
    auto backend = std::make_unique<ctp::ipc::PosixShmMmap>();

    // Create allocator ID: major = pid, minor = index
    ctp::ipc::AllocatorId alloc_id(static_cast<u32>(pid), index);

    // Initialize shared memory using backend's shm_init method
    if (!backend->shm_init(alloc_id, ctp::Unit<size_t>::Bytes(total_size),
                           shm_name)) {
      HLOG(kError, "IpcManager::IncreaseClientShm: Failed to create shm for {}",
           shm_name);
      shm_count_.fetch_sub(1, std::memory_order_relaxed);
      allocator_map_lock_
          .WriteUnlock();  // CRITICAL: Release lock before returning
      return false;
    }

    // Create allocator using backend's MakeAlloc method
    ctp::ipc::MultiProcessAllocator *allocator =
        backend->MakeAlloc<ctp::ipc::MultiProcessAllocator>();

    if (allocator == nullptr) {
      HLOG(kError,
           "IpcManager::IncreaseClientShm: Failed to create allocator for {}",
           shm_name);
      shm_count_.fetch_sub(1, std::memory_order_relaxed);
      allocator_map_lock_
          .WriteUnlock();  // CRITICAL: Release lock before returning
      return false;
    }

    // Add to our tracking structures
    u64 alloc_key = (static_cast<u64>(alloc_id.major_) << 32) |
                    static_cast<u64>(alloc_id.minor_);
    alloc_map_[alloc_key] = allocator;
    alloc_vector_.push_back(allocator);
    client_backends_.push_back(std::move(backend));
    last_alloc_ = allocator;

    HLOG(kInfo,
         "IpcManager::IncreaseClientShm: Created allocator {} with ID ({}.{})",
         shm_name, alloc_id.major_, alloc_id.minor_);

    // Release the lock before returning
    allocator_map_lock_.WriteUnlock();

    // RUNTIME PATH: the server owns this segment and already inserted it into
    // its own alloc_map_ above, so it resolves its own buffers/FutureShm
    // directly — there is no server to ask and no client DEALER to send on (a
    // self-directed ClientSend().Wait() would block forever).
    if (CLIO_RUNTIME_MANAGER && CLIO_RUNTIME_MANAGER->IsRuntime()) {
      return true;
    }

    // CLIENT PATH: tell the runtime server to attach to this new shared memory
    // segment. Use kAdminPoolId directly (not admin_client->pool_id_) because
    // the admin client may not be initialized yet during ClientInit.
    auto reg_task = NewTask<clio::run::admin::RegisterMemoryTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, clio::run::PoolQuery::Local(),
        alloc_id);
    IpcCpu2CpuZmq::SendIn(this,reg_task, IpcMode::kTcp).Wait();

    return true;

  } catch (const std::exception &e) {
    allocator_map_lock_.WriteUnlock();
    HLOG(kError, "IpcManager::IncreaseClientShm: Exception creating {}: {}",
         shm_name, e.what());
    shm_count_.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
}

bool IpcManager::RegisterMemory(const ctp::ipc::AllocatorId &alloc_id) {
  HLOG(kDebug, "RegisterMemory CALLED: alloc_id=({}.{})", alloc_id.major_,
       alloc_id.minor_);
  std::lock_guard<std::mutex> lock(shm_mutex_);
  // Acquire writer lock on allocator_map_lock_ during memory registration
  allocator_map_lock_.WriteLock();

  // Derive shm_name from alloc_id: clio_{pid}_{index}
  int owner_pid = static_cast<int>(alloc_id.major_);
  u32 shm_index = alloc_id.minor_;
  std::string shm_name =
      "clio_" + std::to_string(owner_pid) + "_" + std::to_string(shm_index);

  HLOG(kInfo, "IpcManager::RegisterMemory: Registering {} from pid {}",
       shm_name, owner_pid);

  // Check if already registered
  u64 alloc_key = (static_cast<u64>(alloc_id.major_) << 32) |
                  static_cast<u64>(alloc_id.minor_);
  if (alloc_map_.find(alloc_key) != alloc_map_.end()) {
    HLOG(kInfo, "IpcManager::RegisterMemory: {} already registered, skipping",
         shm_name);
    allocator_map_lock_.WriteUnlock();
    return true;  // Already registered
  }

  try {
    // Attach to the shared memory backend (already created by client)
    auto backend = std::make_unique<ctp::ipc::PosixShmMmap>();
    if (!backend->shm_attach(shm_name)) {
      HLOG(kError, "IpcManager::RegisterMemory: Failed to attach to shm {}",
           shm_name);
      allocator_map_lock_
          .WriteUnlock();  // CRITICAL: Release lock before returning
      return false;
    }

    // Attach to the existing allocator in the backend
    ctp::ipc::MultiProcessAllocator *allocator =
        backend->AttachAlloc<ctp::ipc::MultiProcessAllocator>();

    if (allocator == nullptr) {
      HLOG(kError,
           "IpcManager::RegisterMemory: Failed to attach allocator for {}",
           shm_name);
      allocator_map_lock_
          .WriteUnlock();  // CRITICAL: Release lock before returning
      return false;
    }

    // Add to our tracking structures
    alloc_map_[alloc_key] = allocator;
    // Note: Don't add to alloc_vector_ since this is not our memory
    // (we don't allocate from it, just need to resolve ShmPtrs)
    client_backends_.push_back(std::move(backend));

    HLOG(kInfo, "IpcManager::RegisterMemory: Successfully registered {}",
         shm_name);

    // Release the lock before returning
    allocator_map_lock_.WriteUnlock();

    return true;

  } catch (const std::exception &e) {
    allocator_map_lock_.WriteUnlock();
    HLOG(kError, "IpcManager::RegisterMemory: Exception registering {}: {}",
         shm_name, e.what());
    return false;
  }
}

bool IpcManager::TryLazyRegisterClientSegment(
    const ctp::ipc::AllocatorId &alloc_id) {
#if CTP_IS_HOST
  // Runtime only: clients never resolve other processes' segments, and the
  // attach below is the server-side registration RegisterMemory performs.
  if (CLIO_RUNTIME_MANAGER == nullptr || !CLIO_RUNTIME_MANAGER->IsRuntime()) {
    return false;
  }
  if (alloc_id == ctp::ipc::AllocatorId::GetNull()) {
    return false;
  }
  HLOG(kWarning,
       "IpcManager::TryLazyRegisterClientSegment: resolving ({}.{}) before "
       "its RegisterMemory round-trip landed — attaching on demand (#807)",
       alloc_id.major_, alloc_id.minor_);
  // Idempotent: returns true if the segment is already registered.
  return RegisterMemory(alloc_id);
#else
  (void)alloc_id;
  return false;
#endif
}

ClientShmInfo IpcManager::GetClientShmInfo(u32 index) const {
  std::lock_guard<std::mutex> lock(shm_mutex_);

  if (index >= alloc_vector_.size()) {
    return ClientShmInfo();  // Return empty info
  }

  int pid = ctp::SystemInfo::GetPid();
  std::string shm_name =
      "clio_" + std::to_string(pid) + "_" + std::to_string(index);

  ctp::ipc::MultiProcessAllocator *allocator = alloc_vector_[index];
  ctp::ipc::AllocatorId alloc_id = allocator->GetId();

  // Get size from backend if available, otherwise use 0
  size_t size = 0;
  if (index < client_backends_.size() && client_backends_[index]) {
    size = client_backends_[index]->backend_size_;
  }

  return ClientShmInfo(shm_name, pid, index, size, alloc_id);
}

namespace {
/** Steady-clock nanoseconds (the reaper's grace bookkeeping). */
u64 SteadyNowNs() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count());
}
}  // namespace

void ReleaseClientInflight(u32 pid) {
  auto *ipc = CLIO_IPC;
  if (ipc != nullptr) ipc->ReleaseClientInflightCount(pid);
}

void IpcManager::AcquireClientInflight(u32 pid) {
  std::lock_guard<std::mutex> lk(client_activity_mu_);
  ClientActivity &a = client_activity_[pid];
  a.inflight++;
  a.last_admit_ns = SteadyNowNs();
  a.dead_since_ns = 0;  // it just sent a task: not dead
}

void IpcManager::ReleaseClientInflightCount(u32 pid) {
  std::lock_guard<std::mutex> lk(client_activity_mu_);
  auto it = client_activity_.find(pid);
  if (it != client_activity_.end() && it->second.inflight > 0) {
    it->second.inflight--;
  }
}

u64 IpcManager::GetClientInflight(u32 pid) {
  std::lock_guard<std::mutex> lk(client_activity_mu_);
  auto it = client_activity_.find(pid);
  return it == client_activity_.end() ? 0 : it->second.inflight;
}

bool IpcManager::ClientReapable(u32 pid, u64 grace_ns) {
  const u64 now = SteadyNowNs();
  std::lock_guard<std::mutex> lk(client_activity_mu_);
  ClientActivity &a = client_activity_[pid];
  if (a.dead_since_ns == 0) a.dead_since_ns = now;
  if (a.inflight != 0) return false;
  if (now - a.dead_since_ns < grace_ns) return false;
  if (a.last_admit_ns != 0 && now - a.last_admit_ns < grace_ns) return false;
  return true;
}

void IpcManager::ForgetReapedClients(const std::vector<u32> &pids) {
  if (pids.empty()) return;
  {
    std::lock_guard<std::mutex> lk(client_activity_mu_);
    for (u32 pid : pids) client_activity_.erase(pid);
  }
#if CTP_IS_HOST
  // The cached connection to each reaped client's response ring. Safe to
  // drop: the client had no task in flight, so nothing can be sending to it.
  std::lock_guard<std::mutex> lk(shm_conns_mutex_);
  for (u32 pid : pids) {
    shm_conns_.erase("clio-" + std::to_string(pid) + "-shm-out");
  }
#endif
}

size_t IpcManager::WreapDeadIpcs() {
  HLOG(kDebug, "WreapDeadIpcs CALLED");
  std::lock_guard<std::mutex> lock(shm_mutex_);
  // Acquire writer lock on allocator_map_lock_ during reaping
  allocator_map_lock_.WriteLock();

  int current_pid = ctp::SystemInfo::GetPid();
  size_t reaped_count = 0;
  // #1192: 0 disables reaping while running (ClearUserIpcs still cleans up
  // at the next start).
  auto *config = CLIO_CONFIG_MANAGER;
  const u64 grace_s = config ? config->GetClientReapGraceS() : 30;
  if (grace_s == 0) {
    allocator_map_lock_.WriteUnlock();
    return 0;
  }
  const u64 grace_ns = grace_s * 1000000000ull;
  std::vector<u32> reaped_pids;

  // Build list of allocator keys to remove (can't modify map while iterating)
  std::vector<u64> keys_to_remove;

  for (const auto &pair : alloc_map_) {
    u64 alloc_key = pair.first;

    // Extract pid from allocator key (major is in upper 32 bits)
    u32 major = static_cast<u32>(alloc_key >> 32);
    u32 minor = static_cast<u32>(alloc_key & 0xFFFFFFFF);

    // Skip main allocator (1.0)
    if (major == 1 && minor == 0) {
      continue;
    }

    // Skip our own process's segments
    int owner_pid = static_cast<int>(major);
    if (owner_pid == current_pid) {
      continue;
    }

    // Reap only a client that is gone (dead or a zombie) and none of whose
    // tasks can still be reading its segments (#1192).
    if (ctp::SystemInfo::IsProcessGone(owner_pid) &&
        ClientReapable(static_cast<u32>(owner_pid), grace_ns)) {
      // Process is dead - mark for removal
      HLOG(kInfo,
           "WreapDeadIpcs: Process {} is dead, marking allocator ({}.{}) for "
           "removal",
           owner_pid, major, minor);
      keys_to_remove.push_back(alloc_key);
    }
  }

  // Remove marked allocators and their backends
  for (u64 key : keys_to_remove) {
    // Find the allocator in the map
    auto map_it = alloc_map_.find(key);
    if (map_it == alloc_map_.end()) {
      continue;
    }

    ctp::ipc::MultiProcessAllocator *allocator = map_it->second;

    // Get the allocator ID to construct shm_name
    ctp::ipc::AllocatorId alloc_id = allocator->GetId();
    std::string shm_name = "clio_" + std::to_string(alloc_id.major_) + "_" +
                           std::to_string(alloc_id.minor_);

    // Find and destroy the corresponding backend
    for (auto backend_it = client_backends_.begin();
         backend_it != client_backends_.end(); ++backend_it) {
      if (*backend_it && (*backend_it)->header_ &&
          (*backend_it)->header_->id_.major_ == alloc_id.major_ &&
          (*backend_it)->header_->id_.minor_ == alloc_id.minor_) {
        // Destroy the shared memory
        HLOG(kInfo,
             "WreapDeadIpcs: Destroying shared memory {} for allocator ({}.{})",
             shm_name, alloc_id.major_, alloc_id.minor_);
        (*backend_it)->shm_destroy();
        client_backends_.erase(backend_it);
        break;
      }
    }

    // Remove from alloc_vector_ if present
    auto vec_it =
        std::find(alloc_vector_.begin(), alloc_vector_.end(), allocator);
    if (vec_it != alloc_vector_.end()) {
      alloc_vector_.erase(vec_it);
    }

    // Clear last_alloc_ if it points to this allocator
    if (last_alloc_ == allocator) {
      last_alloc_ = alloc_vector_.empty() ? nullptr : alloc_vector_.back();
    }

    // Remove from alloc_map_
    reaped_pids.push_back(static_cast<u32>(map_it->first >> 32));
    alloc_map_.erase(map_it);
    reaped_count++;
  }

  if (reaped_count > 0) {
    HLOG(kInfo,
         "WreapDeadIpcs: Reaped {} shared memory segments from dead processes",
         reaped_count);
  }

  // Release the lock before returning
  allocator_map_lock_.WriteUnlock();
  ForgetReapedClients(reaped_pids);

  return reaped_count;
}

size_t IpcManager::WreapAllIpcs() {
  HLOG(kDebug, "WreapAllIpcs CALLED");
  std::lock_guard<std::mutex> lock(shm_mutex_);
  // Acquire writer lock on allocator_map_lock_ during cleanup
  allocator_map_lock_.WriteLock();

  size_t reaped_count = 0;

  // Build list of all allocator keys except main allocator (1.0)
  std::vector<u64> keys_to_remove;

  for (const auto &pair : alloc_map_) {
    u64 alloc_key = pair.first;

    // Extract pid from allocator key (major is in upper 32 bits)
    u32 major = static_cast<u32>(alloc_key >> 32);
    u32 minor = static_cast<u32>(alloc_key & 0xFFFFFFFF);

    // Skip main allocator (1.0) - it's managed separately
    if (major == 1 && minor == 0) {
      continue;
    }

    keys_to_remove.push_back(alloc_key);
  }

  // Destroy all backends and remove from tracking structures
  for (u64 key : keys_to_remove) {
    auto map_it = alloc_map_.find(key);
    if (map_it == alloc_map_.end()) {
      continue;
    }

    ctp::ipc::MultiProcessAllocator *allocator = map_it->second;

    // Get the allocator ID to construct shm_name
    ctp::ipc::AllocatorId alloc_id = allocator->GetId();
    std::string shm_name = "clio_" + std::to_string(alloc_id.major_) + "_" +
                           std::to_string(alloc_id.minor_);

    // Find and destroy the corresponding backend
    for (auto backend_it = client_backends_.begin();
         backend_it != client_backends_.end(); ++backend_it) {
      if (*backend_it && (*backend_it)->header_ &&
          (*backend_it)->header_->id_.major_ == alloc_id.major_ &&
          (*backend_it)->header_->id_.minor_ == alloc_id.minor_) {
        // Destroy the shared memory
        HLOG(kInfo,
             "WreapAllIpcs: Destroying shared memory {} for allocator ({}.{})",
             shm_name, alloc_id.major_, alloc_id.minor_);
        (*backend_it)->shm_destroy();
        client_backends_.erase(backend_it);
        break;
      }
    }

    // Remove from alloc_map_
    alloc_map_.erase(map_it);
    reaped_count++;
  }

  // Clear remaining structures
  alloc_vector_.clear();
  last_alloc_ = nullptr;

  // Note: client_backends_ may still have some entries if backends were
  // not found in the loop above (shouldn't happen in normal operation)
  if (!client_backends_.empty()) {
    HLOG(kWarning, "WreapAllIpcs: {} backends remaining after cleanup",
         client_backends_.size());
    // Destroy any remaining backends
    for (auto &backend : client_backends_) {
      if (backend) {
        backend->shm_destroy();
        reaped_count++;
      }
    }
    client_backends_.clear();
  }

  HLOG(kInfo, "WreapAllIpcs: Reaped {} shared memory segments", reaped_count);

  // Release the lock before returning
  allocator_map_lock_.WriteUnlock();

  return reaped_count;
}

namespace {

/**
 * The pid a per-process memfd-dir entry is named for, if it has such a name.
 *
 * Segments a process creates for itself carry its pid in the name: data
 * segments "clio_<pid>_<idx>", and response rings and per-thread receive
 * segments "clio-<pid>-...". This is the same naming UnlinkOwnPidEntries
 * relies on.
 * @param name the entry's file name, without the directory
 * @return the pid in the name, or 0 if the name has neither form
 */
int PidFromSegmentName(const std::string &name) {
  for (const char *prefix : {"clio_", "clio-"}) {
    if (name.rfind(prefix, 0) != 0) continue;
    const char sep = prefix[4];
    const char *digits = name.c_str() + 5;
    char *end = nullptr;
    const long pid = std::strtol(digits, &end, 10);
    if (end != digits && *end == sep && pid > 0 && pid <= INT32_MAX) {
      return static_cast<int>(pid);
    }
  }
  return 0;
}

/**
 * Whether a plain file may belong to a runtime that is starting right now.
 *
 * A runtime makes its segments and socket before it writes its pid record.
 * Where segments are plain files (macOS, BSD) nothing names their owner until
 * then, and a runtime starting beside it on another port deleted them.
 * @param name the file's name, without the directory
 * @param path the file
 * @return true if it is too young to be taken for a leftover
 */
bool MayBeStarting(const std::string &name, const std::string &path) {
  constexpr std::chrono::seconds kStarting{60};
  if (PidFromSegmentName(name) != 0) return false;  // its name tells its owner
  std::error_code ec;
  const auto written = std::filesystem::last_write_time(path, ec);
  return !ec && std::filesystem::file_time_type::clock::now() - written <
                    kStarting;
}

}  // namespace

size_t IpcManager::ClearUserIpcs() {
  size_t removed_count = 0;
  std::string memfd_dir = ctp::SystemInfo::GetMemfdDir();
  int current_pid = ctp::SystemInfo::GetPid();

  // Never garbage-collect while another runtime is alive on our port.
  //
  // The per-entry "keep it if a live pid owns it" test below reads the entry's
  // /proc/<pid>/fd symlink -- which only Linux has. On macOS and BSD the
  // segments are plain files naming no owner, so that test silently keeps
  // nothing and this sweep deletes a LIVE runtime's main segment, queue
  // segment and IPC socket out from under it (issue #1015: a second starter
  // racing for the port did exactly that, and only the pid record survived
  // because it is the one entry with a contents-based owner check).
  //
  // The pid record is enough to know better: if it names a living process that
  // is not us, that runtime owns this port's artifacts and none of them are
  // stale. Skip the sweep entirely and let the caller find out it lost the
  // port.
  if (ConfigManager *config = CLIO_CONFIG_MANAGER) {
    const int owner = ReadRuntimePidRecord(config->GetPort());
    if (owner > 0 && owner != current_pid &&
        ctp::SystemInfo::IsProcessAlive(owner)) {
      HLOG(kInfo,
           "ClearUserIpcs: runtime pid {} is alive on port {} - skipping the "
           "sweep so its segments survive",
           owner, config->GetPort());
      return 0;
    }
  }

  u32 our_port = CLIO_CONFIG_MANAGER ? CLIO_CONFIG_MANAGER->GetPort() : 9413;

  for (const auto &name : ctp::SystemInfo::ListDirectory(memfd_dir)) {
    std::string full_path = memfd_dir + "/" + name;

    // The per-user memfd dir is shared by every runtime on this node (the
    // fallback topology runs several). Only reap leftovers from DEAD processes
    // — never clobber a segment a still-running runtime owns, or we break its
    // clients (and its fallbacks). memfd entries are symlinks to
    // /proc/<pid>/fd/N; if that pid is alive and isn't us, keep the entry.
    std::error_code ec;
    auto target = std::filesystem::read_symlink(full_path, ec);
    // See UnlinkOwnPidEntries: uninstrumented libstdc++.so filled this path,
    // and its destructor is reported at the end of the iteration.
    CTP_MSAN_UNPOISON_PATH(target);
    if (!ec) {
      std::string t = target.string();
      CTP_MSAN_UNPOISON_STRING(t);
      constexpr const char *kProc = "/proc/";
      if (t.rfind(kProc, 0) == 0) {
        int owner_pid = std::atoi(t.c_str() + std::strlen(kProc));
        if (owner_pid > 0 && owner_pid != current_pid &&
            ctp::SystemInfo::IsProcessAlive(owner_pid)) {
          HLOG(kDebug,
               "ClearUserIpcs: keeping {} (owned by live pid {})", name,
               owner_pid);
          continue;
        }
      }
    } else {
      // Not a symlink: a plain file, which is how macOS and BSD back every
      // segment. A segment a client made for itself names its pid instead.
      // Keep it while that client lives -- a runtime restarted under a live
      // client must find the client's data segments when the client
      // reconnects; deleting them failed every write the client sent after
      // the restart (bdev "Bad address", reported to the app as EIO).
      const int owner_pid = PidFromSegmentName(name);
      if (owner_pid > 0 && owner_pid != current_pid &&
          ctp::SystemInfo::IsProcessAlive(owner_pid)) {
        HLOG(kDebug, "ClearUserIpcs: keeping {} (named for live pid {})",
             name, owner_pid);
        continue;
      }
    }

    // The runtime pid record (chi_runtime_pid_<user>_<port>) is a plain file,
    // so the symlink test above cannot see its owner — it names the owner in
    // its contents instead. Keep it while that runtime is alive: it is the
    // only handle `clio_run stop` has on a co-resident runtime whose segments
    // are not /proc symlinks (macOS/BSD).
    //
    // Issue #877: also check if files belong to OTHER PORTS. Only delete files
    // from a different port if that port's pid record names a dead process.
    // This prevents ClearUserIpcs from deleting segments owned by a different
    // (still-running) runtime on a different port.
    if (name.rfind(kRuntimePidRecordPrefix, 0) == 0) {
      std::ifstream pid_file(full_path);
      CTP_MSAN_UNPOISON_OBJ(pid_file);  // stream state is libstdc++.so's
      std::string pid_line;
      if (pid_file.is_open() && std::getline(pid_file, pid_line)) {
        CTP_MSAN_UNPOISON_STRING(pid_line);
        int owner_pid = std::atoi(pid_line.c_str());
        if (owner_pid > 0 && owner_pid != current_pid &&
            ctp::SystemInfo::IsProcessAlive(owner_pid)) {
          HLOG(kDebug, "ClearUserIpcs: keeping {} (runtime pid {} alive)", name,
               owner_pid);
          continue;
        }
      }
    } else {
      // Issue #877: a file named for ANOTHER port belongs to that port's
      // runtime. Keep it while that runtime's pid record names a live
      // process; only a dead (or record-less) owner's files are swept, and
      // plain files only once they are too old for a runtime that is starting.
      // Segment and socket names end in "_<port>" (optionally ".ipc"); the
      // client ROUTER socket is keyed on base+3, so try both readings.
      size_t last_underscore = name.rfind('_');
      if (last_underscore != std::string::npos) {
        const char *digits = name.c_str() + last_underscore + 1;
        char *end = nullptr;
        unsigned long file_port = std::strtoul(digits, &end, 10);
        bool parsed = (end != digits) && (*end == '\0' || *end == '.');
        if (parsed && file_port > 0 && file_port != our_port &&
            file_port != our_port + 3) {
          bool live_owner = false;
          for (unsigned long base : {file_port, file_port - 3}) {
            if (base == 0 || base > 65535) continue;
            int owner_pid = ReadRuntimePidRecord(static_cast<u32>(base));
            if (owner_pid > 0 && ctp::SystemInfo::IsProcessAlive(owner_pid)) {
              live_owner = true;
              break;
            }
          }
          if (!live_owner && ec && MayBeStarting(name, full_path)) continue;
          if (live_owner) {
            HLOG(kDebug,
                 "ClearUserIpcs: keeping {} (owned by a live runtime on "
                 "another port)",
                 name);
            continue;
          }
        }
      }
    }

    if (ctp::SystemInfo::RemoveFile(full_path)) {
      HLOG(kDebug, "ClearUserIpcs: Removed memfd symlink: {}", name);
      removed_count++;
    } else {
      HLOG(kDebug, "ClearUserIpcs: Could not remove {}", name);
    }
  }

  if (removed_count > 0) {
    HLOG(kInfo, "ClearUserIpcs: Removed {} memfd symlinks from previous runs",
         removed_count);
  }

  return removed_count;
}

size_t IpcManager::UnlinkOwnPidEntries() {
  size_t removed_count = 0;
  const std::string memfd_dir = ctp::SystemInfo::GetMemfdDir();
  const int current_pid = ctp::SystemInfo::GetPid();

  // Entries owned by THIS process — on-demand data segments
  // (clio_<pid>_<idx>) and per-thread MPSC receive segments
  // (clio-<pid>-<tid>) — identified by their symlink target /proc/<pid>/fd/N.
  // On platforms where the entries are regular files (macOS), fall back to
  // the name prefixes. Unlink-only: mapped memory stays valid.
  const std::string own_proc_prefix =
      "/proc/" + std::to_string(current_pid) + "/";
  const std::string own_name_prefixes[] = {
      "clio_" + std::to_string(current_pid) + "_",
      "clio-" + std::to_string(current_pid) + "-",
  };
  for (const auto &name : ctp::SystemInfo::ListDirectory(memfd_dir)) {
    const std::string full_path = memfd_dir + "/" + name;
    bool owned = false;
    std::error_code ec;
    auto target = std::filesystem::read_symlink(full_path, ec);
    // read_symlink is implemented in uninstrumented libstdc++.so, so the path
    // it returns -- pathname and component list alike -- carries no shadow;
    // even its destructor at the end of this iteration is reported.
    CTP_MSAN_UNPOISON_PATH(target);
    if (!ec) {
      std::string target_str = target.string();
      CTP_MSAN_UNPOISON_STRING(target_str);
      owned = target_str.rfind(own_proc_prefix, 0) == 0;
    } else {
      for (const auto &prefix : own_name_prefixes) {
        if (name.rfind(prefix, 0) == 0) {
          owned = true;
          break;
        }
      }
    }
    if (owned && ctp::SystemInfo::RemoveFile(full_path)) {
      removed_count++;
    }
  }
  return removed_count;
}

size_t IpcManager::UnlinkOwnArtifacts() {
  size_t removed_count = 0;
  ConfigManager *config = CLIO_CONFIG_MANAGER;

  // Named segments (main + queue) — unlink by name. The backing memfd stays
  // alive through this process's fds/mappings; only the directory entry goes.
  if (config) {
    for (MemorySegment seg : {kMainSegment, kQueueSegment}) {
      const std::string name = config->GetSharedMemorySegmentName(seg);
      if (ctp::SystemInfo::RemoveFile(
              ctp::SystemInfo::GetMemfdPath(name))) {
        removed_count++;
      }
    }
  }

  // Everything else this pid owns (on-demand + per-thread MPSC segments).
  removed_count += UnlinkOwnPidEntries();

  // Local control socket files for this runtime's port. Normally unlinked by
  // ~SocketTransport during graceful teardown; on the force/watchdog paths the
  // transports are never destroyed, so remove them here (no-op if gone).
  if (config) {
    const u32 port = config->GetPort();
    const std::string socket_paths[] = {
        ctp::SystemInfo::GetMemfdPath("clio_" + std::to_string(port) +
                                      ".ipc"),
        ctp::SystemInfo::GetMemfdPath("clio_zmq_" + std::to_string(port + 3) +
                                      ".ipc"),
    };
    for (const auto &path : socket_paths) {
      if (ctp::SystemInfo::RemoveFile(path)) {
        removed_count++;
      }
    }
    // The pid record published in ServerInit: this runtime no longer owns the
    // port, so nothing must be able to escalate a kill against it.
    RemoveRuntimePidRecord(port);
  }

  if (removed_count > 0) {
    HLOG(kInfo, "UnlinkOwnArtifacts: Removed {} filesystem entries",
         removed_count);
  }
  return removed_count;
}

void IpcManager::SetIsClientThread(bool is_client_thread) {
  // Create TLS key if not already created
  CTP_THREAD_MODEL->CreateTls<bool>(chi_is_client_thread_key_, nullptr);

  // Set the flag for the current thread
  bool *flag = new bool(is_client_thread);
  CTP_THREAD_MODEL->SetTls(chi_is_client_thread_key_, flag);

  HLOG(kDebug, "SetIsClientThread: Set to {} for current thread",
       is_client_thread);
}

bool IpcManager::GetIsClientThread() const {
  // Get the TLS value, defaulting to false if not set
  bool *flag = CTP_THREAD_MODEL->GetTls<bool>(chi_is_client_thread_key_);
  if (!flag) {
    return false;
  }
  return *flag;
}

//==============================================================================
// GPU Memory Management
//==============================================================================

//==============================================================================
// Client Retry / Reconnect Methods
//==============================================================================

std::shared_ptr<ctp::lbm::Transport> IpcManager::ControlTransport() const {
  std::lock_guard<std::mutex> lock(zmq_transport_mutex_);
  return zmq_transport_;
}

void IpcManager::SetControlTransport(
    std::shared_ptr<ctp::lbm::Transport> next) {
  {
    std::lock_guard<std::mutex> lock(zmq_transport_mutex_);
    zmq_transport_.swap(next);
  }
  // `next` is the old one now. It is closed here, without the lock, unless
  // another thread still uses it.
}

void IpcManager::StopZmqRecvThread() {
  if (!zmq_recv_running_.exchange(false)) return;
  if (zmq_recv_thread_.joinable()) zmq_recv_thread_.join();
}

void IpcManager::SendOnControlTransport(SaveTaskArchive &archive) {
  std::lock_guard<std::mutex> lock(zmq_client_send_mutex_);
  const auto transport = ControlTransport();
  if (transport) transport->Send(archive, ctp::lbm::LbmContext());
}

bool IpcManager::IsServerAlive() const {
  const auto transport = ControlTransport();
  if (!transport) return false;
  ctp::lbm::LbmContext ctx;
  if (ipc_mode_ == IpcMode::kShm) {
    // A new runtime may answer on the port already; this client's shared
    // memory is the old one's until it reconnects (#1583).
    if (runtime_pid_ > 0 && ctp::SystemInfo::IsProcessGone(
                                runtime_pid_, runtime_seen_ticks_)) {
      return false;
    }
    ctx.server_pid_ = static_cast<int>(runtime_pid_);
  }
  return transport->IsServerAlive(ctx);
}

bool IpcManager::ReattachShm() {
  shm_rebuilding_.store(true, std::memory_order_release);
#if CTP_IS_HOST
  // Nobody may read the response ring while ClientInitShm replaces it: the
  // receive thread is joined, inline drainers are kept out by the lock.
  if (shm_recv_running_.exchange(false)) {
    // Don't wait for the rest of an answer from the runtime being replaced.
    // If that runtime is dead, the ring drops its half answer anyway (#1574).
    // The stop is for an old runtime that still exists: one that closed its
    // port and is still exiting, or is hung, while a new one answers. Its
    // half answer would never finish, and the join below would wait forever.
    shm_out_server_.StopConsumer();
    if (shm_recv_thread_.joinable()) shm_recv_thread_.join();
  }
  std::unique_lock<std::mutex> drain(shm_out_drain_mutex_);
#endif
  // Detach old shared memory (don't destroy -- server owns it)
  main_allocator_ = nullptr;
  worker_queues_ = ctp::ipc::FullPtr<TaskQueue>();
  main_backend_ = ctp::ipc::PosixShmMmap();
  // issue #783: the metadata mapping points into the OLD server's segment;
  // drop it so ClientInitShm re-attaches the restarted server's one instead
  // of leaving a dangling pointer into an unmapped region.
  metadata_allocator_ = nullptr;
  metadata_backend_ = ctp::ipc::PosixShmMmap();

  const bool ok = ClientInitShm() && ClientInitQueues();
  shm_generation_ = ok ? GetConnectedGeneration() : 0;
  if (ok) {
    shm_send_transport_ = ctp::lbm::TransportFactory::Get(
        "", ctp::lbm::TransportType::kShm, ctp::lbm::TransportMode::kClient);
    shm_recv_transport_ = ctp::lbm::TransportFactory::Get(
        "", ctp::lbm::TransportType::kShm, ctp::lbm::TransportMode::kServer);
  }
#if CTP_IS_HOST
  drain.unlock();
  if (shm_out_server_ok_) {  // also after a failure: the next try stops it
    shm_recv_running_.store(true);
    shm_recv_thread_ = std::thread([this]() { RecvShmClientThread(); });
  }
#endif
  shm_rebuilding_.store(false, std::memory_order_release);
  return ok;
}

void IpcManager::StampRequest(RunContext &ctx, NetTaskArchive &archive,
                              bool resent) {
  if (ctx.request_seq_ == 0) {
    ctx.request_seq_ =
        last_request_seq_.fetch_add(1, std::memory_order_relaxed) + 1;
  }
  ctx.client_inc_ = client_inc_;
  ctx.sent_reconnects_ = reconnects_.load(std::memory_order_acquire);
  ctx.sent_generation_ = GetConnectedGeneration();
  archive.client_inc_ = ctx.client_inc_;
  archive.request_seq_ = ctx.request_seq_;
  archive.resent_ = resent;
}

void IpcManager::ForgetStaleClientRing(u32 pid, u64 ring_id) {
#if CTP_IS_HOST
  std::lock_guard<std::mutex> lk(shm_conns_mutex_);
  auto it = shm_conns_.find("clio-" + std::to_string(pid) + "-shm-out");
  if (it == shm_conns_.end() || it->second->GetRingId() == ring_id) return;
  HLOG(kInfo, "Client {} reads another response ring now; reopening it", pid);
  stale_shm_conns_.push_back(std::move(it->second));
  shm_conns_.erase(it);
#endif
}

bool IpcManager::RebuildControlTransport(u32 port) {
  // Connect before the old one goes: other threads send and drop answers all
  // the while, and must always find one (#1749).
  ctp::lbm::TransportPtr fresh;
  try {
    if (ControlUsesSocket(ipc_mode_)) {
      // Mirror ClientInit: the unix SocketTransport (issue #482 on macOS).
      ctp::SystemInfo::EnsureMemfdDir();
      std::string ipc_path = ctp::SystemInfo::GetMemfdPath(
          "clio_" + std::to_string(port) + ".ipc");
      fresh = ctp::lbm::TransportFactory::Get(
          ipc_path, ctp::lbm::TransportType::kSocket,
          ctp::lbm::TransportMode::kClient, "ipc", 0);
    } else {
      fresh = ctp::lbm::TransportFactory::Get(
          CLIO_CONFIG_MANAGER->GetServerAddr(),
          ctp::lbm::TransportType::kZeroMq, ctp::lbm::TransportMode::kClient,
          "tcp", port + 3);
    }
  } catch (const std::exception &e) {
    HLOG(kError, "RebuildControlTransport: connect to port {} failed: {}",
         port, e.what());
    return false;
  }
  StopZmqRecvThread();
  // The waiting tasks stay registered (their futures own them), and answers
  // that did arrive stay parked: another thread may be about to take one
  // (#1706). Each waiter sends its own task again (ConnectionLostSince).
  SetControlTransport(std::move(fresh));
  zmq_recv_running_.store(true);
  zmq_recv_thread_ = std::thread([this]() { RecvZmqClientThread(); });
  return true;
}

bool IpcManager::ReconnectToOriginalHost() {
  HLOG(kInfo, "ReconnectToOriginalHost: Attempting to reconnect to restarted server");

  if (ipc_mode_ == IpcMode::kShm) {
    // Confirm a server actually answers BEFORE touching shared memory, the
    // same order ClientInit uses. A runtime that died without cleanup leaves
    // its segment files behind (always on Windows, where they are plain
    // files), so ClientInitShm would happily attach a dead runtime's
    // segments and the RegisterMemory round trip below would wait forever --
    // a client whose runtime died hung instead of failing (#722).
    // On macOS the control path is a unix socket to the runtime that went
    // away (#482): every send on it fails with EPIPE, so connect anew.
    if (ControlUsesSocket(ipc_mode_) &&
        !RebuildControlTransport(GetEffectivePort())) {
      return false;
    }
    if (!WaitForLocalServer()) return false;

    // The runtime whose memory is attached answered: it was only paused
    // (#1706). Its rings and this client's still work, and it keeps writing
    // its answers to the response ring it knows, so that must not be replaced.
    if (GetConnectedGeneration() != shm_generation_ && !ReattachShm()) {
      return false;
    }

    // Re-register per-process shared memory segments with new server
    for (auto *alloc : alloc_vector_) {
      auto alloc_id = alloc->GetId();
      auto reg_task = NewTask<clio::run::admin::RegisterMemoryTask>(
          clio::run::CreateTaskId(), clio::run::kAdminPoolId, clio::run::PoolQuery::Local(),
          alloc_id);
      // Bounded: the server can die again between the probe above and here.
      if (!IpcCpu2CpuZmq::SendIn(this, reg_task, IpcMode::kTcp)
               .Wait(wait_server_timeout_)) {
        HLOG(kWarning,
             "ReconnectToOriginalHost: RegisterMemory got no reply within "
             "{}s",
             wait_server_timeout_);
        return false;
      }
    }
    server_alive_.store(true, std::memory_order_release);
    HLOG(kInfo, "ReconnectToOriginalHost: Reconnected, new generation={}",
         client_generation_.load());
    return true;
  }

  // For TCP mode the original WaitForLocalServer DEALER may have died
  // mid-greeting (e.g. starved by SWIM I/O at startup) and now sits in a
  // half-open state that ZMQ's auto-reconnect can't recover from — the
  // ROUTER already saw an EPIPE on this identity and HANDSHAKE keeps
  // failing on every retry. Tear the DEALER fully down and rebuild it
  // so the next WaitForLocalServer goes through a fresh socket. A unix
  // SocketTransport (IPC mode, and every local mode on macOS) is rebuilt
  // too: it is a connection to the runtime that went away.
  if (ipc_mode_ == IpcMode::kTcp || ControlUsesSocket(ipc_mode_)) {
    if (!RebuildControlTransport(CLIO_CONFIG_MANAGER->GetPort())) return false;
  }

  // Re-verify server via ClientConnectTask (updates client_generation_)
  if (!WaitForLocalServer()) return false;

  server_alive_.store(true, std::memory_order_release);
  HLOG(kInfo, "ReconnectToOriginalHost: Reconnected, new generation={}",
       client_generation_.load());
  return true;
}

bool IpcManager::ReconnectToNewHost(const std::string &new_addr) {
  HLOG(kInfo, "ReconnectToNewHost: Switching to {}", new_addr);
  auto *config = CLIO_CONFIG_MANAGER;
  u32 port = config->GetPort();

  // Connect first, as RebuildControlTransport does (#1749).
  ctp::lbm::TransportPtr fresh;
  try {
    fresh = ctp::lbm::TransportFactory::Get(
        new_addr, ctp::lbm::TransportType::kZeroMq,
        ctp::lbm::TransportMode::kClient, "tcp", port + 3);
  } catch (const std::exception &e) {
    HLOG(kError, "ReconnectToNewHost: Transport to {} failed: {}",
         new_addr, e.what());
    return false;
  }

  StopZmqRecvThread();

  // Clear orphaned pending state
  {
    std::lock_guard<std::mutex> lock(pending_futures_mutex_);
    pending_zmq_futures_.clear();
    pending_response_archives_.clear();
  }

  // Disable SHM/IPC — remote hosts require TCP
  ipc_mode_ = IpcMode::kTcp;
  shm_send_transport_.reset();
  shm_recv_transport_.reset();
  main_allocator_ = nullptr;
  // issue #783: remote host -> no shared memory at all, so the metadata cache
  // is unavailable and every read must take the RPC path.
  metadata_allocator_ = nullptr;
  runtime_pid_ = 0;

  SetControlTransport(std::move(fresh));

  // Restart recv thread
  zmq_recv_running_.store(true);
  zmq_recv_thread_ = std::thread([this]() { RecvZmqClientThread(); });

  // Verify connectivity — the server should respond almost instantly
  // if it's alive.  No long timer; just a quick round-trip check.
  float saved_timeout = wait_server_timeout_;
  wait_server_timeout_ = 0.5f;
  bool ok = WaitForLocalServer();
  wait_server_timeout_ = saved_timeout;
  if (!ok) {
    HLOG(kWarning, "ReconnectToNewHost: {} not responding", new_addr);
    return false;
  }

  server_alive_.store(true, std::memory_order_release);
  HLOG(kInfo, "ReconnectToNewHost: Connected to {} (generation={})",
       new_addr, client_generation_.load());
  return true;
}

bool IpcManager::WaitForServerAndReconnect(
    std::chrono::steady_clock::time_point start, float max_sec,
    const RunContext &ctx) {
  // The retry limit counts from here, where the outage was noticed: a request
  // can have waited longer than that on a runtime that still looked alive.
  const auto noticed = std::chrono::steady_clock::now();
  const u64 reconnects = reconnects_.load(std::memory_order_acquire);
  // Over a socket a reconnect counts from when the task was sent: this thread
  // may have been looking away while another one reconnected.
  const bool lost_before =
      ctx.origin_ != ClientOrigin::kClientShm && ConnectionLostSince(ctx);
  std::unique_lock<std::timed_mutex> lk(reconnect_mutex_, std::defer_lock);
  if (max_sec > 0) {
    const auto limit = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::duration<float>(max_sec));
    if (!lk.try_lock_until(start + limit)) return false;
  } else {
    lk.lock();
  }
  // Another thread may have reconnected while this one waited, or before it
  // came here. An alive flag alone proves nothing: the heartbeat raises it.
  if (server_alive_.load(std::memory_order_acquire) &&
      (SentToEarlierRuntime(ctx) || lost_before ||
       reconnects_.load(std::memory_order_acquire) != reconnects)) {
    return true;
  }
  if (!ReconnectLocked(start, noticed, max_sec)) return false;
  reconnects_.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

bool IpcManager::ReconnectLocked(std::chrono::steady_clock::time_point start,
                                 std::chrono::steady_clock::time_point noticed,
                                 float max_sec) {
  // Guard against recursive re-entry (WaitForLocalServer → Recv → here)
  reconnecting_.store(true, std::memory_order_release);

  // Phase 1: Try reconnecting to the original server
  // Skip entirely when client_retry_timeout_==0 (go straight to Phase 2).
  // Use a short WaitForLocalServer timeout so each attempt doesn't
  // block for the full 30s default.
  float saved_timeout = wait_server_timeout_;
  if (client_retry_timeout_ != 0) {
    float per_attempt_timeout = std::min(wait_server_timeout_, 3.0f);
    wait_server_timeout_ = per_attempt_timeout;
    while (true) {
      const auto now = std::chrono::steady_clock::now();
      const float elapsed = std::chrono::duration<float>(now - start).count();
      const float outage = std::chrono::duration<float>(now - noticed).count();
      if (client_retry_timeout_ >= 0 && outage >= client_retry_timeout_) {
        HLOG(kWarning, "WaitForServerAndReconnect: Original server timed out "
             "after {}s", outage);
        break;
      }
      // Issue #1096: thread max_sec through reconnect so timed waits return
      // (false) when the deadline elapses.
      if (max_sec > 0 && elapsed >= max_sec) {
        HLOG(kWarning, "WaitForServerAndReconnect: max_sec timeout "
             "after {}s", elapsed);
        wait_server_timeout_ = saved_timeout;
        reconnecting_.store(false, std::memory_order_release);
        return false;
      }
      CTP_THREAD_MODEL->SleepForUs(1000000);
      if (ReconnectToOriginalHost()) {
        wait_server_timeout_ = saved_timeout;
        reconnecting_.store(false, std::memory_order_release);
        return true;
      }
    }
    wait_server_timeout_ = saved_timeout;
  } else {
    HLOG(kInfo, "WaitForServerAndReconnect: retry_timeout=0, "
         "skipping Phase 1, going straight to Phase 2");
  }

  // Phase 2: Try random hosts from the hostfile
  if (client_try_new_servers_ <= 0 || GetNumHosts() == 0) {
    reconnecting_.store(false, std::memory_order_release);
    return false;
  }

  const auto &hosts = GetAllHosts();
  if (hosts.empty()) {
    HLOG(kWarning, "WaitForServerAndReconnect: No hosts in hostfile");
    reconnecting_.store(false, std::memory_order_release);
    return false;
  }

  // Build a DETERMINISTIC candidate order (issue #856), replacing uniform
  // random sampling over every host in the file:
  //   1. the presumptive leader (lowest alive node id) — it coordinates
  //      recovery, so it is the most useful node to be attached to;
  //   2. the remaining ALIVE hosts;
  //   3. hosts believed dead, last and only as a fallback — "dead" is a local
  //      opinion that can be stale (a peer may have rejoined without this
  //      client hearing about it), so they are tried rather than excluded.
  // Random sampling could burn every attempt re-dialling the node that just
  // died, and made post-failover behaviour irreproducible under test.
  std::vector<std::string> candidates;
  {
    const u64 leader = GetLeaderNodeId();
    std::vector<std::string> alive, dead;
    for (const auto &h : hosts) {
      if (h.node_id == GetNodeId()) continue;  // our own dead runtime
      if (h.node_id == leader && h.IsAlive()) continue;  // added first below
      (h.IsAlive() ? alive : dead).push_back(h.ip_address);
    }
    const Host *lh = GetHost(leader);
    if (lh != nullptr && lh->IsAlive() && leader != GetNodeId()) {
      candidates.push_back(lh->ip_address);
    }
    candidates.insert(candidates.end(), alive.begin(), alive.end());
    candidates.insert(candidates.end(), dead.begin(), dead.end());
    if (candidates.empty()) {  // degenerate: single-host file
      for (const auto &h : hosts) candidates.push_back(h.ip_address);
    }
  }

  HLOG(kInfo,
       "WaitForServerAndReconnect: trying up to {} host(s), leader-first: {}",
       client_try_new_servers_, candidates.front());
  for (int i = 0; i < client_try_new_servers_; ++i) {
    // Issue #1096: check max_sec timeout in Phase 2 as well
    float elapsed =
        std::chrono::duration<float>(std::chrono::steady_clock::now() - start)
            .count();
    if (max_sec > 0 && elapsed >= max_sec) {
      HLOG(kWarning, "WaitForServerAndReconnect: max_sec timeout "
           "after {}s", elapsed);
      reconnecting_.store(false, std::memory_order_release);
      return false;
    }

    const std::string &addr = candidates[i % candidates.size()];
    HLOG(kInfo, "WaitForServerAndReconnect: Trying {}/{}: {}",
         i + 1, client_try_new_servers_, addr);
    if (ReconnectToNewHost(addr)) {
      reconnecting_.store(false, std::memory_order_release);
      return true;
    }
  }

  HLOG(kError, "WaitForServerAndReconnect: All {} candidate hosts failed",
       client_try_new_servers_);
  reconnecting_.store(false, std::memory_order_release);
  return false;
}

//==============================================================================
// ZMQ Transport Methods
//==============================================================================

// Milliseconds a blocking zmq_poll waits before returning to re-check the
// running flag. zmq_poll returns immediately when a response is ready, so this
// only bounds idle re-poll + shutdown-join latency; while idle it also caps how
// long a concurrent Send can be held off (PollRecv holds the socket mutex).
// Replaces the EventManager/WSAEventSelect wait, which can't watch ZMQ_FD on
// Windows and there falls back to a tick-floored ::Sleep (~15.6ms → the 40ms
// TCP round-trip).
static constexpr int kZmqPollTimeoutMs = 1;

// Back-off after a failed (non-EAGAIN) client Recv. The first few retries stay
// fast so a transient error costs no measurable latency; after that the link is
// presumed down and the thread idles instead of burning a core.
static constexpr int kRecvErrorRetryUs = 1000;
static constexpr int kRecvErrorBackoffUs = 10000;
static constexpr size_t kRecvErrorFastRetries = 32;

// Milliseconds the unix-socket client (IPC mode, and every local mode on macOS)
// waits in poll() before re-checking the running flag. poll() returns as soon
// as a response arrives, so this only bounds shutdown and reconnect join
// latency; idle it costs 100 wakeups a second, like kRecvErrorBackoffUs.
static constexpr int kSocketPollTimeoutMs = 10;

/**
 * Whether a response that answers an older task at the same address is
 * rejected (#968). A pause of the runtime makes such responses: the client
 * gives up on a connect attempt, frees its task, and the answer comes later
 * (#1706). The task that lives there now still gets its own answer.
 * CLIO_STRICT_RESPONSE_IDENTITY=0 delivers them anyway, as before.
 * @return true to reject
 */
static bool StrictResponseIdentity() {
  static const bool strict = []() {
    const char *env = clio::run::env::GetCompat("STRICT_RESPONSE_IDENTITY");
    return env == nullptr || env[0] != '0';
  }();
  return strict;
}

void IpcManager::RecvZmqClientThread() {
  // Client-side thread: blocks for completed task responses. In TCP mode these
  // arrive on the dedicated response listener (an ephemeral ROUTER bound in
  // ClientInit) that the runtime dials back into — fully decoupled from the
  // request DEALER, so there is no shared sock_mtx_ between send and recv. In
  // IPC mode there is no listener; responses come back over the unix-socket
  // transport (zmq_transport_) as before. Waits via Transport::PollRecv (ZMQ's
  // native zmq_poll, or poll() on the unix socket) rather than the
  // EventManager, because ZMQ_FD cannot be registered with WSAEventSelect on
  // Windows.
  // Kept until this thread ends, also when it is replaced.
  const auto control = ControlTransport();
  ctp::lbm::Transport *recv_transport = client_response_listener_
                                            ? client_response_listener_.get()
                                            : control.get();
  if (!recv_transport) {
    HLOG(kError, "RecvZmqClientThread: No response transport");
    return;
  }
  const int poll_timeout_ms =
      recv_transport->type_ == ctp::lbm::TransportType::kSocket
          ? kSocketPollTimeoutMs
          : kZmqPollTimeoutMs;

  // Instrumentation: count of responses this client has received and signaled
  // (FUTURE_COMPLETE set). Mismatch vs daemon-side send count = lost responses.
  size_t recv_count = 0;
  size_t miss_count = 0;
  // #968: replies whose echoed client identity did not match the future found
  // at their net_key. See the identity check in the drain loop below.
  size_t identity_mismatch_count = 0;
  const bool strict_response_identity = StrictResponseIdentity();
  // Consecutive drains that ended in a Recv error rather than EAGAIN. A client
  // whose runtime has gone away sits here for the rest of its life: the
  // socket transport's client-mode Recv() keeps returning -1 on the dead fd,
  // and a dead fd is permanently POLLIN-readable, so neither this loop nor the
  // PollRecv() below ever blocks. Used to back off (and to log once instead of
  // per iteration) so that case costs a few wakeups a second rather than a
  // pegged core and a megabyte of log per second.
  size_t error_streak = 0;

  while (zmq_recv_running_.load()) {
    // Drain all available messages first
    bool drained_any = false;
    bool recv_error = false;
    bool got_message = true;
    while (got_message) {
      got_message = false;
      auto archive = std::make_unique<LoadTaskArchive>();
      auto info = recv_transport->Recv(*archive);
      int rc = info.rc;
      if (rc == EAGAIN) break;
      if (rc == EPROTO) {
        // The transport dropped a malformed response whole (a bulk frame
        // that did not match its declared size). Its future stays pending
        // rather than receiving corrupt data; keep draining the rest.
        recv_transport->ClearRecvHandles(*archive);
        HLOG(kError, "RecvZmqClientThread: dropped a malformed response");
        got_message = true;
        continue;
      }
      if (rc != 0) {
        recv_transport->ClearRecvHandles(*archive);
        if (!zmq_recv_running_.load()) break;
        // ETERM means the ZMQ context is being shut down (zmq_ctx_shutdown was
        // called).  Exit immediately so the context destructor is not blocked.
        if (rc == ETERM) return;
        // Nothing was drained, so there is nothing more to drain: end the
        // drain loop the same way the runtime-side PeerRecvThread does and let
        // the wait below decide how long to wait. (This used to `continue`,
        // which retried the same failing Recv immediately, forever.)
        recv_error = true;
        if (error_streak == 0) {
          HLOG(kDebug, "RecvZmqClientThread: Recv returned: {}", rc);
        }
        break;
      }
      got_message = true;
      drained_any = true;
      if (archive->ForeignProtocol()) {
        LogForeignMessage(*archive, "the runtime");
        recv_transport->ClearRecvHandles(*archive);
        runtime_foreign_.store(true, std::memory_order_release);
        continue;
      }
      // Whatever came before, the runtime there now is this build.
      if (runtime_foreign_.load(std::memory_order_relaxed)) {
        runtime_foreign_.store(false, std::memory_order_release);
      }

      // Look up pending future by net_key from task_infos
      if (archive->task_infos_.empty()) {
        HLOG(kError, "RecvZmqClientThread: No task_infos in response");
        continue;
      }
      const TaskId &wire_id = archive->task_infos_[0].task_id_;
      size_t net_key = wire_id.net_key_;

      std::lock_guard<std::mutex> lock(pending_futures_mutex_);
      auto it = pending_zmq_futures_.find(net_key);
      if (it == pending_zmq_futures_.end()) {
        ++miss_count;
        // #968: report the echoed identity too. A miss whose unique_ matches a
        // task this process has already completed is a LATE reply (the task finished and
        // was reaped before its second response arrived); a miss with an
        // unknown unique_ is a reply for something else entirely. The bare
        // net_key could not tell those apart.
        HLOG(kError,
             "[CountClientRecv] miss#{}: No pending future for net_key {} "
             "(echoed client_unique={} major={} pid={}, received={}, "
             "misses={})",
             miss_count, net_key, wire_id.unique_, wire_id.major_,
             wire_id.pid_, recv_count, miss_count);
        recv_transport->ClearRecvHandles(*archive);
        continue;
      }

      Task *task = it->second.task;

      // #968 IDENTITY CHECK. pending_zmq_futures_ is keyed by net_key, which is
      // the waiting task's heap address and is recycled the moment that task is
      // freed. The address matching therefore proves nothing on its own: a late
      // reply to a previous task at this address matches just as well as the
      // real one, and the client then deserializes THAT task's OUT fields over
      // the one it is waiting for -- a silent wrong answer, which is the #968
      // symptom. unique_ is monotonic per client process and never recycled, so
      // comparing it turns the address match into a real identity match.
      //
      // A mismatched response is rejected: it is a miss, and the task at this
      // address keeps waiting for its own (see StrictResponseIdentity).
      if (wire_id.unique_ != 0 &&
          (wire_id.unique_ != task->task_id_.unique_ ||
           wire_id.major_ != task->task_id_.major_)) {
        ++identity_mismatch_count;
        HLOG(kError,
             "[#968] RESPONSE IDENTITY MISMATCH on net_key {}: reply carries "
             "unique={} major={} pid={} but the future waiting at this address "
             "is unique={} major={} pid={}. This reply belongs to a DIFFERENT "
             "task ({}). mismatches={}",
             net_key, wire_id.unique_, wire_id.major_, wire_id.pid_,
             task->task_id_.unique_, task->task_id_.major_,
             task->task_id_.pid_,
             strict_response_identity ? "REJECTED, still waiting"
                                      : "delivered anyway -- observe-only mode",
             identity_mismatch_count);
        if (strict_response_identity) {
          ++miss_count;
          recv_transport->ClearRecvHandles(*archive);
          continue;
        }
      }

      // Store the archive for Recv() to pick up
      pending_response_archives_[net_key] = std::move(archive);

      // Memory fence before setting complete
      std::atomic_thread_fence(std::memory_order_release);

      // Signal completion on the client's task (per-process; polled by the
      // client thread's WaitCpu2Cpu loop).
      task->SetNewData();
      task->SetComplete();
      // Wake the client thread blocked in ClientRecv — it sleeps on its
      // EventManager rather than busy-polling. The waiter (pid,tid) lives on the
      // task's FutureInfo (recorded in ClientSend).
      if (task->WaiterPid() != 0) {
        ctp::lbm::EventManager::Signal(static_cast<int>(task->WaiterPid()),
                                       static_cast<int>(task->WaiterTid()));
      }

      // Remove from pending futures map
      pending_zmq_futures_.erase(it);
      ++recv_count;
      if ((recv_count & 0xff) == 0) {
        HLOG(kDebug,
             "[CountClientRecv] cumulative responses received = {} "
             "(misses so far = {})",
             recv_count, miss_count);
      }
    }

    // Only block when the drain loop found nothing; if we just processed
    // messages, loop back immediately to drain more. zmq_poll and poll() wake
    // the instant a response arrives, so this adds no latency to delivery.
    if (drained_any) {
      error_streak = 0;
      continue;
    }
    if (recv_error) {
      // Sleep instead of polling: the fd that just failed is readable (that is
      // what EOF looks like), so PollRecv returns instantly and would spin.
      // 1 ms keeps a one-off error cheap to recover from; a link that stays
      // broken (the runtime exited while this client was still up) settles at
      // 100 wakeups/sec, which also bounds how long the shutdown join waits.
      ++error_streak;
      CTP_THREAD_MODEL->SleepForUs(error_streak < kRecvErrorFastRetries
                                       ? kRecvErrorRetryUs
                                       : kRecvErrorBackoffUs);
      continue;
    }
    error_streak = 0;
    recv_transport->PollRecv(poll_timeout_ms);
  }

  // One-shot teardown tally (#968). recv_count / miss_count were only ever
  // observable through a 1-in-256 kDebug line that a default build compiles
  // out, so a run could end having silently mis-routed responses with nothing
  // in the log to say so. This is ONE line per client process, at kInfo, and
  // it is the denominator every rate in this area needs.
  //
  // misses > 0 means at least one response arrived naming a net_key with no
  // pending future -- i.e. a reply outlived the task it belonged to. That is
  // the signature the #968 read failures turn on, so it is promoted to
  // kWarning to survive a log level that hides kInfo.
  if (miss_count > 0 || identity_mismatch_count > 0) {
    HLOG(kWarning,
         "[CountClientRecv] TOTAL responses={} misses={} identity_mismatches={}"
         " -- a miss is a response naming a net_key with NO pending future; a "
         "mismatch is one that matched an address but named a different task; "
         "see #968 (strict_identity={})",
         recv_count, miss_count, identity_mismatch_count,
         strict_response_identity ? 1 : 0);
  } else {
    HLOG(kInfo,
         "[CountClientRecv] TOTAL responses={} misses=0 identity_mismatches=0",
         recv_count);
  }
}

namespace {
/**
 * Lost-wakeup safety net for the parked SHM drain loops.
 *
 * The park/signal handshake (ShmMpscTransport::SignalConsumerIfParked) is
 * designed so a wake can never be missed, so in principle these threads could
 * block forever. They don't: a bounded wait means a bug in that handshake — or
 * a producer killed between reserving its slot and signalling — degrades to a
 * few milliseconds of extra latency instead of a permanently wedged runtime.
 * This codebase has shipped that exact failure mode more than once (#768,
 * #774), and 20 idle wakeups/sec/thread is not a measurable cost.
 *
 * This is NOT the polling interval: under load the drainer is woken by the
 * producer's signal and never reaches the timeout.
 */
constexpr int kShmParkTimeoutUs = 50'000;  // 50ms

/**
 * How long a drainer stays hot before parking, in failed drain attempts.
 *
 * Parking is not free: the wake costs the producer a tgkill and the consumer a
 * signalfd read plus an epoll wakeup. Measured on the task round-trip, parking
 * on EVERY message is worse than either alternative — the drain thread ends up
 * asleep whenever a request arrives, so the signal round-trip lands on the
 * critical path:
 *
 *   bdev_allocation, 4 threads    park always   spin always   spin-then-park
 *   SHM throughput                  5,303/s      14,227/s        (below)
 *
 * So spin while there is any reason to believe more work is imminent, and park
 * only once the ring has been quiet for a while. Under load the drainer never
 * reaches the budget, stays unparked, and producers skip the signal entirely
 * (SignalConsumerIfParked checks parked_ first) — the fast path costs nothing.
 * When traffic genuinely stops, the drainer parks once and the machine goes
 * fully idle: no polling, no periodic wakeups beyond the safety-net timeout.
 */
constexpr size_t kShmSpinBudget = 4096;

/**
 * Block until this ring has work, using the park/signal handshake.
 *
 * Publishing `parked` BEFORE the final IsEmpty() re-check is what makes this
 * race-free: a producer that reserves its slot after our re-check must observe
 * parked_ and signal us, and one that reserved before it is seen by the
 * re-check so we never block on a non-empty ring.
 */
void ShmParkUntilWork(ctp::lbm::ShmMpscTransport &ring,
                      ctp::lbm::EventManager *em) {
  ring.SetConsumerParked(true);
  if (ring.IsEmpty()) {
    em->Wait(kShmParkTimeoutUs);
  }
  ring.SetConsumerParked(false);
}

/**
 * One idle iteration of a drain loop: spin while warm, then park.
 * `spins` is the caller's counter; it is reset by the caller on any work, and
 * here after a park so a woken drainer gets a fresh hot window.
 */
void ShmDrainIdle(ctp::lbm::ShmMpscTransport &ring, ctp::lbm::EventManager *em,
                  size_t &spins) {
  if (++spins < kShmSpinBudget) {
    CTP_THREAD_MODEL->Yield();
    return;
  }
  ShmParkUntilWork(ring, em);
  spins = 0;
}
}  // namespace

void IpcManager::RecvShmClientThread() {
#if CTP_IS_HOST
  // Client-side SHM analogue of RecvZmqClientThread. Drains the single
  // per-process response ring (shm_out_server_). For each response: match it to
  // the waiting Future by net_key (stamped in SendIn, echoed by SendOut), park
  // the archive for RecvOut to deserialize (RecvOut owns the concrete task
  // type), mark the client task complete, and wake its waiter via
  // EventManager::Signal. This replaces the old model where every client thread
  // polled its own per-thread ring in RecvOut.
  size_t recv_count = 0;
  size_t miss_count = 0;
  // GetTls() registers this thread's signalfd-backed EventManager (its ctor
  // calls AddSignalEvent, which also BLOCKS SIGUSR1 here — mandatory before
  // publishing ourselves as the drainer, or a producer's wake would kill the
  // process via SIGUSR1's default disposition).
  ctp::lbm::EventManager *em = &GetTls()->event_manager_;
  shm_out_server_.RegisterConsumer();
  size_t idle_spins = 0;
  while (shm_recv_running_.load()) {
    // issue #807: the shared drainer. When app threads are actively waiting they
    // drain inline (RecvOut) and win the try-lock, so this thread mostly falls
    // through to park; when they are parked, it wins the lock and drains for
    // them. Either way exactly one consumer runs at a time.
    bool drained_any = DrainShmResponses();
    if (drained_any) {
      idle_spins = 0;
    } else {
      ShmDrainIdle(shm_out_server_, em, idle_spins);
    }
  }
  shm_out_server_.UnregisterConsumer();
  (void)recv_count;
  (void)miss_count;
#endif
}

bool IpcManager::DrainShmResponses() {
#if CTP_IS_HOST
  if (!shm_out_server_ok_) {
    return false;
  }
  // Sole-consumer gate: if another thread (a spinning waiter or this fallback
  // thread) is already draining, back off — the caller polls its own IsComplete.
  std::unique_lock<std::mutex> drain_lk(shm_out_drain_mutex_, std::try_to_lock);
  if (!drain_lk.owns_lock()) {
    return false;
  }
  bool any = false;
  // The waiter that drains a response inline (RecvOut spin path) is THIS thread;
  // it will observe IsComplete on its next spin and needs no wake. Signalling it
  // is a wasted SYS_tgkill per response — and on a single pipelining thread that
  // is one syscall PER OP that never amortizes with depth (the whole reason CTE
  // pipelining lagged Redis, whose 64 replies cost ~1 read). Skip the self-wake;
  // still signal OTHER (possibly parked) waiters whose responses we demux.
  const int my_pid = static_cast<int>(ctp::SystemInfo::GetPid());
  const int my_tid = static_cast<int>(ctp::SystemInfo::GetTid());
  while (true) {
    // Cheap check before allocating: a spinning waiter calls this every
    // iteration, so allocating a LoadTaskArchive only to hit EAGAIN on an empty
    // ring dominated the spin (measured +7us). IsEmpty is two atomic loads and
    // is safe here — we hold the sole-consumer lock.
    if (shm_out_server_.IsEmpty()) {
      break;
    }
    auto archive = std::make_unique<LoadTaskArchive>();
    ctp::lbm::ClientInfo info =
        shm_out_server_.Recv(*archive, ctp::lbm::SHM_MPSC_DONTWAIT);
    if (info.rc != 0) {
      break;  // EAGAIN: nothing more in flight right now
    }
    any = true;
    if (archive->GetTaskInfos().empty()) {
      HLOG(kError, "DrainShmResponses: response with no task_infos");
      continue;
    }
    size_t net_key = archive->GetTaskInfos()[0].task_id_.net_key_;

    std::lock_guard<std::mutex> lock(pending_futures_mutex_);
    auto it = pending_zmq_futures_.find(net_key);
    if (it == pending_zmq_futures_.end()) {
      HLOG(kError, "DrainShmResponses: no pending future for net_key {}",
           net_key);
      continue;
    }
    Task *task = it->second.task;
    const TaskId &wire_id = archive->GetTaskInfos()[0].task_id_;
    if (StrictResponseIdentity() && wire_id.unique_ != 0 &&
        (wire_id.unique_ != task->task_id_.unique_ ||
         wire_id.major_ != task->task_id_.major_)) {
      HLOG(kError, "DrainShmResponses: rejected an answer to an earlier task "
           "at net_key {}", net_key);
      continue;
    }
    clio::run::evlat::Span(clio::run::evlat::kClientE2E, it->second.submit_cyc,
                           clio::run::evlat::Now());
    // Park the archive; RecvOut moves it out and deserializes into the task.
    // Demuxing here (not just for our own net_key) is what lets one draining
    // waiter serve every waiter's response.
    pending_response_archives_[net_key] = std::move(archive);
    // Publish the parked archive before the waiter observes completion.
    std::atomic_thread_fence(std::memory_order_release);
    task->SetNewData();
    task->SetComplete();
    if (task->WaiterPid() != 0 &&
        !(static_cast<int>(task->WaiterPid()) == my_pid &&
          static_cast<int>(task->WaiterTid()) == my_tid)) {
      ctp::lbm::EventManager::Signal(static_cast<int>(task->WaiterPid()),
                                     static_cast<int>(task->WaiterTid()));
    }
    pending_zmq_futures_.erase(it);
  }
  return any;
#else
  return false;
#endif
}

// issue #807: RecvShmServerThread removed — workers drain shards inline
// (Worker::DrainMyShard). No dedicated inbound drain thread exists.


void IpcManager::StartShmServerRecvThread() {
#if CTP_IS_HOST
  // issue #807: NO dedicated inbound drain threads. The workers drain the shard
  // rings themselves (RegisterShardConsumer / DrainShard from Worker::Run), so
  // parallel ingress comes from oversubscribing the existing pool rather than
  // from spawning threads that contend for cores — which is what made the first
  // cut regress. Intentionally a no-op; rings are created in ServerInitShm and
  // consumed by workers.
  shm_in_recv_running_.store(true, std::memory_order_release);
#endif
}

void IpcManager::StopShmServerRecvThread() {
#if CTP_IS_HOST
  shm_in_recv_running_.store(false, std::memory_order_release);
#endif
}

// --- issue #807: worker-driven shard draining --------------------------------

void IpcManager::RegisterShardConsumer(u32 worker_id) {
#if CTP_IS_HOST
  if (!shm_in_server_ok_ || worker_id >= shm_in_servers_.size() ||
      shm_in_servers_[worker_id] == nullptr) {
    return;
  }
  // Publishes THIS worker thread's tid as the ring's consumer, so a producing
  // client's SignalConsumerIfParked SIGUSR1s this worker — the same signalfd
  // path Worker::SuspendMe already parks on.
  shm_in_servers_[worker_id]->RegisterConsumer();
#else
  (void)worker_id;
#endif
}

void IpcManager::UnregisterShardConsumer(u32 worker_id) {
#if CTP_IS_HOST
  if (!shm_in_server_ok_ || worker_id >= shm_in_servers_.size() ||
      shm_in_servers_[worker_id] == nullptr) {
    return;
  }
  shm_in_servers_[worker_id]->UnregisterConsumer();
#else
  (void)worker_id;
#endif
}

bool IpcManager::ShardEmpty(u32 worker_id) const {
#if CTP_IS_HOST
  if (!shm_in_server_ok_ || worker_id >= shm_in_servers_.size() ||
      shm_in_servers_[worker_id] == nullptr) {
    return true;
  }
  return shm_in_servers_[worker_id]->IsEmpty();
#else
  (void)worker_id;
  return true;
#endif
}

void IpcManager::SetShardParked(u32 worker_id, bool parked) {
#if CTP_IS_HOST
  if (!shm_in_server_ok_ || worker_id >= shm_in_servers_.size() ||
      shm_in_servers_[worker_id] == nullptr) {
    return;
  }
  shm_in_servers_[worker_id]->SetConsumerParked(parked);
#else
  (void)worker_id;
  (void)parked;
#endif
}

// ===========================================================================
// issue #807 D2: nonblocking, per-destination, background response sender.
// ===========================================================================

void IpcManager::EnqueueShmSend(const std::string &dest,
                                clio::run::Future<Task> &&future) {
#if CTP_IS_HOST
  ShmSendQueue *q = nullptr;
  {
    std::lock_guard<std::mutex> lk(shm_send_queues_mutex_);
    auto it = shm_send_queues_.find(dest);
    if (it == shm_send_queues_.end()) {
      it = shm_send_queues_
               .emplace(dest, std::make_unique<ShmSendQueue>())
               .first;
    }
    q = it->second.get();
  }
  {
    std::lock_guard<std::mutex> lk(q->mtx);
    q->pending.push_back(std::move(future));
  }
  shm_send_pending_.fetch_add(1, std::memory_order_release);
  // No wake needed: the workers drain these queues in their poll loop
  // (DrainShmSends), and the enqueuing worker itself will drain on its next
  // iteration; the 50ms max_sleep cap bounds the worst case if all workers park.
#else
  (void)dest;
  (void)future;
#endif
}

u32 IpcManager::DrainShmSends(ctp::lbm::Transport *transport, u32 budget) {
#if CTP_IS_HOST
  // issue #807: called from the WORKERS' poll loop (and the shutdown flush), so
  // deferred response send is oversubscribed onto the existing pool rather than
  // owned by a dedicated thread. Bounded per call so one worker cannot spend a
  // whole iteration here and starve its own lane. A no-op when the queues are
  // empty, which is always the case on the inline-default path.
  //
  // Multiple workers may drain concurrently: pops are atomic under each queue's
  // mutex, and conn->Send serialises per client ring via its own send_mu_, so
  // two workers transferring to the same client are safe. The client demuxes
  // responses by net_key, so cross-worker delivery order does not matter.
  static const bool kFastEmpty = [] {
    const char *e = std::getenv("CLIO_SHM_DRAIN_FAST");
    return !(e != nullptr && (e[0] == '0' || e[0] == 'f' || e[0] == 'F'));
  }();
  if (kFastEmpty && shm_send_pending_.load(std::memory_order_acquire) == 0) {
    return 0;
  }
  u32 sent = 0;
  std::vector<ShmSendQueue *> queues;
  {
    std::lock_guard<std::mutex> lk(shm_send_queues_mutex_);
    queues.reserve(shm_send_queues_.size());
    for (auto &kv : shm_send_queues_) queues.push_back(kv.second.get());
  }
  for (ShmSendQueue *q : queues) {
    while (sent < budget) {
      clio::run::Future<Task> fut;
      {
        std::lock_guard<std::mutex> lk(q->mtx);
        if (q->pending.empty()) break;
        fut = std::move(q->pending.front());
        q->pending.pop_front();
      }
      shm_send_pending_.fetch_sub(1, std::memory_order_acq_rel);
      clio::run::shared_ptr<Task> task = fut.GetTaskPtr();
      if (!task.IsNull()) {
        IpcCpu2Cpu::SendOutTransfer(this, task, transport);
      }
      ++sent;
      // `fut` drops here, freeing the task by RAII on this worker thread.
    }
    if (sent >= budget) break;
  }
  return sent;
#else
  (void)transport;
  (void)budget;
  return 0;
#endif
}

void IpcManager::StartShmServerSendThread() {
#if CTP_IS_HOST
  // issue #807: no dedicated sender thread. The default (inline) send transfers
  // on the executing worker; the opt-in async send is drained by the workers via
  // DrainShmSends in their poll loop. Kept as a no-op so the admin bring-up call
  // site is unchanged.
  shm_send_running_.store(true, std::memory_order_release);
#endif
}

void IpcManager::StopShmServerSendThread() {
#if CTP_IS_HOST
  shm_send_running_.store(false, std::memory_order_release);
  // Shutdown flush: workers have stopped draining, so transfer whatever
  // responses are still queued instead of dropping them (which would hang the
  // waiting clients). A temp transport on this thread; bounded so a pathological
  // producer cannot hang shutdown.
  ctp::lbm::TransportPtr flush_transport = ctp::lbm::TransportFactory::Get(
      "", ctp::lbm::TransportType::kShm, ctp::lbm::TransportMode::kClient);
  int empty_passes = 0;
  int total_passes = 0;
  while (empty_passes < 2 && total_passes < 10000) {
    empty_passes = (DrainShmSends(flush_transport.get(), 4096) > 0)
                       ? 0
                       : empty_passes + 1;
    ++total_passes;
  }
#endif
}

void IpcManager::HeartbeatThread() {
  while (heartbeat_running_.load()) {
    const u64 generation = GetConnectedGeneration();
    const bool alive = IsServerAlive();
    // The answer is about the runtime of before; a reconnect overtook it.
    if (generation == GetConnectedGeneration()) {
      server_alive_.store(alive, std::memory_order_release);
    }
    // ClientFinalize clears heartbeat_running_ and notifies, so the join that
    // follows returns at once instead of waiting out the probe interval.
    std::unique_lock<std::mutex> lk(g_heartbeat_mtx);
    g_heartbeat_cv.wait_for(lk, std::chrono::seconds(1),
                            [this]() { return !heartbeat_running_.load(); });
  }
}

void IpcManager::CleanupResponseArchive(size_t net_key) {
  std::lock_guard<std::mutex> lock(pending_futures_mutex_);
  // Drop the in-flight registration FIRST. pending_zmq_futures_ holds a RAW
  // Task* that is only valid while the client's Future owns it, and the sole
  // caller is ~Future — the moment after which it does not. A response that
  // arrives later found the stale entry and wrote through the freed task
  // (RecvZmqClientThread -> Task::SetNewData), which is the heap-use-after-free
  // AddressSanitizer reported for cr_cli_client_crash_leak. Nothing can consume
  // the response once the future is gone, so forgetting it is the whole fix.
  pending_zmq_futures_.erase(net_key);
  auto it = pending_response_archives_.find(net_key);
  if (it != pending_response_archives_.end()) {
    // Frees ZMQ zero-copy recv handles (bulk.desc); a no-op for a SHM archive
    // (its recv bulks carry no desc). Reaching here means the future was dropped
    // WITHOUT a Recv — the consumed path erases the entry in RecvOut. NOTE: a
    // SHM archive's malloc'd recv payloads (bulk.data.ptr_) are intentionally
    // NOT freed here: bulk.data.ptr_ on the TCP/IPC path can be a CHI-allocated
    // (non-malloc) buffer, so a blanket free corrupts the heap. The consumed
    // path adopts SHM payloads into the task (TASK_DATA_OWNER); only a truly
    // dropped-before-Recv SHM future leaks its payload, which is rare and bounded.
    if (const auto transport = ControlTransport()) {
      transport->ClearRecvHandles(*(it->second));
    }
    pending_response_archives_.erase(it);
  }
}

// RegisterAcceleratorMemory was the GPU-runtime hook for staging device
// memory inside the now-removed GPU orchestrator. After the producer-only
// redesign, GPU client backends are registered through the admin
// RegisterMemory path, which calls
// gpu::IpcManager::RegisterClientBackend directly.

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
ctp::ipc::AllocatorId IpcManager::AllocateAndRegisterGpuBackend(
    u32 gpu_id, gpu::IpcManager::MemKind kind, size_t bytes,
    char **out_base) {
  ctp::ipc::AllocatorId result;
  result.SetNull();
  if (out_base) *out_base = nullptr;

  char *base = nullptr;
  switch (kind) {
    case gpu::IpcManager::MemKind::kPinnedHost:
      base = ctp::GpuApi::MallocHost<char>(bytes);
      break;
    case gpu::IpcManager::MemKind::kManagedUvm:
      base = ctp::GpuApi::MallocManaged<char>(bytes);
      break;
    case gpu::IpcManager::MemKind::kDeviceMem:
      ctp::GpuApi::SetDevice(static_cast<int>(gpu_id));
      base = ctp::GpuApi::Malloc<char>(bytes);
      break;
  }
  if (!base) {
    HLOG(kError, "AllocateAndRegisterGpuBackend: alloc failed (kind={}, "
         "bytes={}, gpu_id={})", static_cast<int>(kind), bytes, gpu_id);
    return result;
  }

  // Mint AllocatorId from PID + a counter (mirror IncreaseClientShm).
  u32 idx = shm_count_.fetch_add(1, std::memory_order_relaxed);
  ctp::ipc::AllocatorId alloc_id(
      static_cast<u32>(ctp::SystemInfo::GetPid()), idx);

  // In-process registration: when this IpcManager *is* the runtime
  // (kServer mode), short-circuit the admin RegisterMemoryTask round-trip
  // and call gpu_ipc_->RegisterClientBackend directly. Otherwise send the
  // admin task over the wire so the runtime can register it on our behalf.
  if (CLIO_RUNTIME_MANAGER->IsRuntime() && gpu_ipc_) {
    gpu::IpcManager::ClientBackend b;
    b.alloc_id = alloc_id;
    b.gpu_id = gpu_id;
    b.capacity = bytes;
    b.kind = kind;
    b.host_view = (kind == gpu::IpcManager::MemKind::kDeviceMem) ? nullptr
                                                                  : base;
    b.device_ptr = base;
    if (!gpu_ipc_->RegisterClientBackend(b)) {
      HLOG(kError, "AllocateAndRegisterGpuBackend: in-process register "
           "failed");
      return result;
    }
  } else {
    clio::run::admin::MemoryType admin_kind =
        clio::run::admin::MemoryType::kPinnedHostMemory;
    switch (kind) {
      case gpu::IpcManager::MemKind::kPinnedHost:
        admin_kind = clio::run::admin::MemoryType::kPinnedHostMemory;
        break;
      case gpu::IpcManager::MemKind::kManagedUvm:
        admin_kind = clio::run::admin::MemoryType::kManagedUvm;
        break;
      case gpu::IpcManager::MemKind::kDeviceMem:
        admin_kind = clio::run::admin::MemoryType::kGpuDeviceMemory;
        break;
    }
    ctp::ipc::MemoryBackendId backend_id(alloc_id.major_, alloc_id.minor_);
    char ipc_handle_bytes[64] = {0};
    std::memcpy(ipc_handle_bytes, &base, sizeof(char *));

    auto reg_task = NewTask<clio::run::admin::RegisterMemoryTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, clio::run::PoolQuery::Local(),
        backend_id, admin_kind, gpu_id, static_cast<u64>(bytes),
        ipc_handle_bytes);
    IpcCpu2CpuZmq::SendIn(this, reg_task, IpcMode::kTcp).Wait();
  }

  result = alloc_id;
  if (out_base) *out_base = base;
  return result;
}

void IpcManager::FreeGpuBackend(u32 gpu_id,
                                 const ctp::ipc::AllocatorId &alloc_id) {
  if (gpu_ipc_) {
    gpu_ipc_->UnregisterClientBackend(gpu_id, alloc_id);
  }
  // The actual ctp::GpuApi::Free relies on caller-tracked metadata —
  // the host caller passes the base back (out_base from
  // AllocateAndRegisterGpuBackend) and frees through the same API. In a
  // future iteration we could fold that bookkeeping into ClientBackend.
}
#endif  // CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL

// Allocate this task's owned RunContext and resolve its execution container.
//
// Called at the ipc_*.cc receive/send sites (NOT necessarily on a worker
// thread — e.g. the net recv worker, or the main thread during ServerInit's
// synchronous admin pool creation). It therefore does ONLY thread-independent
// setup: allocate the RunContext and resolve the container. The worker-specific
// per-execution parameters (worker id, lane, event queue, future, polling,
// predicted stats) are set later, on the worker, in Worker::ProcessNewTask and
// Task::StartCoroutine. Giving the task an active RunContext here is what lets
// RouteTask run before the worker picks the task up.
void Task::EnsureRunCtx() {
  // Allocate the RunContext storage if the task does not already have one. This
  // is the lightweight half of BeginRunContext (no container resolution): it is
  // what gives the task its embedded routing state (run_ctx_->route_) so the
  // client SendIn / server RecvIn can stamp it via GetFutureShm() before the
  // worker formally begins the task.
  if (!run_ctx_) {
    run_ctx_ = ctp::make_unique<RunContext>(CTP_MALLOC);
  }
}

/**
 * Point a task addressed to an unplugged pool at that pool's successor.
 * Used by RouteTask and Task::BeginRunContext, so a task still addressed to
 * an unplugged pool (sent by a pool stacked above it that was never
 * reconfigured) runs on the successor. Periodic tasks are NOT rewritten here:
 * RouteTask retires them instead (see RouteTask).
 * @param task Task whose pool_id_ may be rewritten in place
 * @param pool_manager PoolManager holding the redirects; null is a no-op
 * @return true if pool_id_ was rewritten
 */
static bool FollowUnplugRedirect(Task *task, PoolManager *pool_manager) {
  if (pool_manager == nullptr) {
    return false;
  }
  PoolId successor = pool_manager->RedirectOf(task->pool_id_);
  if (successor.IsNull()) {
    return false;
  }
  HLOG(kDebug, "Task: pool {} is unplugged; rerouting method {} to pool {}",
       task->pool_id_, task->method_, successor);
  task->pool_id_ = successor;
  return true;
}

void Task::BeginRunContext() {
  // Reuse an existing RunContext (e.g. one created at RecvIn to hold the
  // response-routing state) rather than clobbering it — re-allocating here
  // would wipe run_ctx_->route_ that the transport set before dispatch.
  EnsureRunCtx();
  // Fresh execution starts not-complete (the waiter must not observe a stale
  // completion from a prior life of a recycled task).
  UnsetComplete();
  UnsetNewData();
#if CTP_IS_HOST
  // Network-received tasks arrive already routed and skip RouteTask's redirect
  // step, so apply it here too (periodic tasks are retired by RouteTask).
  if (!IsPeriodic()) {
    FollowUnplugRedirect(this, CLIO_POOL_MANAGER);
  }
  // Resolve the execution container: the real (local) container if one exists
  // (the common case), otherwise the static container.
  ExecContainer() = CLIO_POOL_MANAGER->GetRealOrStaticContainer(pool_id_);
#endif
}

RouteResult IpcManager::RouteTask(Future<Task> &future, bool force_enqueue) {
  // Get task pointer from future
  clio::run::shared_ptr<Task> task_ptr = future.GetTaskPtr();

  if (task_ptr.IsNull()) {
    Worker *worker = CLIO_CUR_WORKER;
    HLOG(kWarning, "Worker {}: RouteTask - task_ptr is null",
         worker ? worker->GetId() : 0);
    return RouteResult::Dne;
  }

  // Pool unplugged with a successor (see PoolManager::RedirectOf). A periodic
  // task of it (e.g. the cache's FlushData) must die, never run against the
  // successor; any other task is rewritten to the successor and routed on.
  // This runs before the collective and routed branches below.
  PoolManager *redirect_pm = CLIO_POOL_MANAGER;
  if (redirect_pm != nullptr &&
      !redirect_pm->RedirectOf(task_ptr->pool_id_).IsNull()) {
    if (task_ptr->IsPeriodic()) {
      HLOG(kDebug, "RouteTask: retiring periodic task of unplugged pool {} "
           "(method {})", task_ptr->pool_id_, task_ptr->method_);
      task_ptr->SetReturnCode(1);
      future.SetComplete();
      return RouteResult::Dne;
    }
    FollowUnplugRedirect(task_ptr.get(), redirect_pm);
  }

  // Federated task (issue #270): it runs on another runtime's name node, not
  // in this cluster, so none of the pool resolution below applies. Hand it to
  // the network path as a single replica; IpcManagerRun2Run::SendIn sees the
  // federation id and sends it to the registered address. A task received
  // from a federation arrives with the id cleared, so this never loops.
  // An unknown federation id is failed there too (kFederationUnknownRc), through
  // the same completion path as any network task, so every kind of client
  // gets its answer.
  if (task_ptr->pool_query_.IsFederated() && !task_ptr->IsRouted()) {
    std::vector<PoolQuery> fed_queries{task_ptr->pool_query_};
    fed_queries[0].SetReturnNode(GetNodeId());
    return RouteGlobal(future, fed_queries);
  }

  // Collective (ManyToOne / AllToOne) routing is handled before the normal
  // resolve path: forward to the neighborhood leader, or park into the batch
  // manager if we are the leader. Both modes share this routing; they differ
  // only in the BatchManager flush condition (time window vs. all-containers
  // barrier). (The aggregate task the leader later runs is a plain Local task
  // and does not re-enter this branch.)
  //
  // This MUST come before the IsRouted() early-return below. A member submitted
  // on a non-leader node is forwarded here over the network, and RecvIn marks
  // EVERY net-received task routed before handing it to a worker. With the
  // early-return first, such a member never reached the BatchManager: it ran
  // standalone on the leader and returned its own un-combined result, while the
  // leader-local member sat in a group whose count could never reach the pool's
  // container count. So a collective whose members did not all originate on the
  // leader node silently did not happen -- an AllReduce returned each caller's
  // own value with rc=0, and any leader-local member hung forever. Collectives
  // only worked when every member was submitted on the leader, which is exactly
  // the case the single-client alltoone test covers.
  //
  // Re-entry is bounded: on the leader this parks the task (it is never routed
  // again), and the aggregate it later builds carries PoolQuery::Local(), so it
  // does not match IsCollectiveMode().
  if (task_ptr->pool_query_.IsCollectiveMode()) {
    return RouteManyToOne(future);
  }

  // Check if task has already been routed - if so, return ExecHere
  if (task_ptr->IsRouted()) {
    // Record the container that runs it (#503). RouteLocal does this for a
    // task routed on this node, but a task routed here by ANOTHER node
    // arrives already marked routed and never passes RouteLocal, so it went
    // back with the origin's completer (0): every remote PutBlob/GetBlob in a
    // 4-node cluster reported container 0. ExecContainer() is the container
    // BeginRunContext / RouteLocal resolved for this node.
    ContainerHold exec = task_ptr->ExecContainer().get();
    if (exec) {
      task_ptr->SetCompleter(exec->container_id_);
    }
    // A task received from a peer arrives routed (RecvIn sets it) on the
    // shared ingress lane 0, which one worker drains. Returning ExecHere for
    // it ran EVERY remote request on that worker: measured on 4 nodes, worker
    // 0 executed 100% of remote tasks (~5.4 s of a 10 s run) and they waited
    // 3-5 ms on the lane, capping each node at ~1/r_exec remote ops/s. Place
    // it once on the least-loaded pool worker instead. The worker passed to
    // RuntimeMapTask is null on purpose: "the submitter has room, run inline"
    // is for nested subtasks, and the lane-0 drainer is not this task's
    // submitter -- its lane backlog is not even counted as its load.
    // CLIO_NET_SPREAD=0 restores the old behaviour (A/B).
    // CLIO_NET_SPREAD: 0 = off, 1 = always hand off, 2 (default) = hand off
    // only when more peer tasks are queued behind this one on the ingress
    // lane. Mode 1 cost 10-20% at 1 outstanding request (an extra lane push +
    // wakeup per request); with an empty lane running it here is the fastest
    // path and delays nothing.
    static const int kSpreadMode = [] {
      const char *e = std::getenv("CLIO_NET_SPREAD");
      if (e == nullptr || *e == '\0') return 2;
      if (e[0] == 'f' || e[0] == 'F') return 0;
      return std::atoi(e);
    }();
    const bool kNetSpread =
        kSpreadMode == 1 ||
        (kSpreadMode == 2 && task_ptr->Lane() != nullptr &&
         task_ptr->Lane()->Size() > 0);
    Worker *cur = CLIO_CUR_WORKER;
    if (kNetSpread && exec && cur != nullptr && scheduler_ != nullptr &&
        !worker_queues_.IsNull() && task_ptr->IsRemote() &&
        !task_ptr->IsStarted() && !task_ptr->IsNetPlaced()) {
      task_ptr->SetNetPlaced();
      u32 dest = scheduler_->RuntimeMapTask(nullptr, future, exec);
      if (dest != cur->GetId()) {
        auto &dest_lane = worker_queues_->GetLane(dest, 0);
        dest_lane.Push(future);
        AwakenWorker(&dest_lane);
        return RouteResult::Local;
      }
    }
    return RouteResult::ExecHere;
  }

  // Only call ScheduleTask for Dynamic pool queries.
  // ScheduleTask resolves Dynamic routing into concrete modes (e.g.,
  // Broadcast, DirectHash, Local). Concrete routing modes (Range, Physical,
  // Local, Broadcast, etc.) were set by a previous routing step and must
  // not be overridden — doing so would cause infinite re-broadcast loops
  // when tasks arrive at remote nodes (e.g., GetOrCreatePool returns
  // Broadcast on every node since the pool doesn't exist yet).
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto static_container =
      pool_manager->GetStaticContainer(task_ptr->pool_id_).get();
  PoolQuery resolved_query = task_ptr->pool_query_;
  if (static_container && resolved_query.IsDynamicMode()) {
    resolved_query = static_container->ScheduleTask(task_ptr);
    task_ptr->pool_query_ = resolved_query;
  }

  // Snapshot the routing intent AFTER ScheduleTask resolves Dynamic but
  // BEFORE ResolvePoolQuery's DirectHash/DirectId → Local boundary-case
  // rewrite.  IsTaskLocal uses this to gate CLIO_FORCE_NET:
  //   - admin tasks that go through Dynamic-resolved-to-Local on single-
  //     node stay local (avoids dragging SaveTaskArchive through ZMQ);
  //   - DirectHash/DirectId/Range/Broadcast/Physical that the resolver
  //     would collapse to Local for the local-container case still take
  //     the network path under force_net_.
  const bool originally_local =
      resolved_query.GetRoutingMode() == RoutingMode::Local;

  // Resolve pool query into concrete physical addresses
  std::vector<PoolQuery> pool_queries =
      ResolvePoolQuery(resolved_query, task_ptr->pool_id_, task_ptr);

  // Check if pool_queries is empty - this indicates an error in resolution
  if (pool_queries.empty()) {
    Worker *worker = CLIO_CUR_WORKER;
    HLOG(kError,
         "Worker {}: Task routing failed - no pool queries resolved. "
         "Pool ID: {}, Method: {}",
         worker ? worker->GetId() : 0, task_ptr->pool_id_, task_ptr->method_);
    if (task_ptr->pool_id_.IsNull()) {
      // A task for the null pool can never be routed. Returning Dne without
      // completing it left its submitter waiting forever: a container used
      // before its Create set its clients (a restart race) wedged a whole
      // clio-fs directory this way, cluster-wide (#1125). Fail it instead.
      task_ptr->SetReturnCode(kRouteNullPoolRc);
      future.SetComplete();
    }
    return RouteResult::Dne;
  }

  // Check if task should be processed locally
  bool is_local = IsTaskLocal(task_ptr, pool_queries, originally_local);
  if (is_local) {
    RouteResult result = RouteLocal(future, force_enqueue);
    // If container is plugged or gone, add to retry queue
    if (result == RouteResult::Retry || result == RouteResult::Dne) {
      Worker *worker = CLIO_CUR_WORKER;
      auto *pool_manager = CLIO_POOL_MANAGER;
      if (task_ptr->IsPeriodic() && pool_manager != nullptr &&
          pool_manager->WasDestroyed(task_ptr->pool_id_)) {
        // A periodic task of a pool destroyed on this node: nothing will
        // ever serve it again. Retrying re-queued it -- and logged an error
        // -- every period, forever. Retire it.
        HLOG(kDebug, "RouteTask: retiring periodic task of destroyed pool {} "
             "(method {})", task_ptr->pool_id_, task_ptr->method_);
        task_ptr->SetReturnCode(1);
        future.SetComplete();
        return result;
      }
      if (worker) {
        RetryOrFail(worker, future, result);
      } else {
        HLOG(kError, "RouteTask: RouteLocal returned {} for pool={} method={} "
             "on a non-worker thread", (int)result, task_ptr->pool_id_,
             task_ptr->method_);
        // issue #822/#841: no worker context — this is a non-worker thread
        // (ServerInit's main thread, an embedded client). There is no retry
        // queue here, so the old code DROPPED the task on Retry/Dne and its
        // future was never completed: a task.Wait() caller then polls
        // FUTURE_COMPLETE forever. Concretely: the restart-log replay's
        // AsyncCompose can route before the just-created admin container's
        // registration (finished by a worker task) is visible, hit Dne, and
        // hang ServerInit — a startup-timing window that CI's 2-vCPU runners
        // open reliably. Retry inline first: the window is transient and
        // normally closes within a few milliseconds.
        //
        // EXCEPT for periodic tasks. The admin container's Create spawns its
        // periodic service tasks (kSend/kClientSend pumps, kHeartbeatProbe,
        // kSystemMonitor) on THIS thread, and the container is only
        // registered after Create returns — so for those, no amount of
        // waiting here can succeed: the retry blocks the exact thread whose
        // progress it awaits. Observed as 5 s x N stalls at every runtime
        // init (unit-amd64 +19 min; the icx windows gate's rotating per-test
        // timeouts, a retry storm filling the whole 300 s window). Fail them
        // immediately instead — the same harmless outcome as the historical
        // silent drop, but loud and with a completed future.
        //
        // The budget is a wall-clock DEADLINE, not an iteration count (issue
        // #849): sleep_for(1ms) rounds up to the platform timer granularity —
        // ~15.6ms on Windows — so a 5000-iteration loop actually burned ~75s
        // per unroutable task there, and ServerInit's handful of exhausted
        // retries alone exceeded a 300s ctest window.
        constexpr auto kInlineRetryBudget = std::chrono::seconds(5);
        // Admin-pool tasks get a longer leash (issue #883): the admin
        // container is GUARANTEED to register (ServerInit creates it), but on
        // loaded CI runners (Windows icx Debug, 2 vCPU) its worker-side
        // registration has been observed to outlast 5 s, terminally failing
        // embedded ClientInit -- and the whole test -- for a wedge that
        // clears moments later (3 distinct tests on 2026-07-31, all rerun
        // green). Waiting longer here cannot reintroduce the #849
        // recovery-test time burn: those exhausted retries target non-admin
        // pools and keep the 5 s deadline.
        const auto inline_retry_budget = (task_ptr->pool_id_ == kAdminPoolId)
                                             ? std::chrono::seconds(30)
                                             : kInlineRetryBudget;
        const auto retry_start = std::chrono::steady_clock::now();
        const auto deadline = retry_start + inline_retry_budget;
        const bool is_periodic = task_ptr->IsPeriodic();
        while (!is_periodic &&
               (result == RouteResult::Retry || result == RouteResult::Dne) &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          result = RouteLocal(future, force_enqueue);
        }
        if (result == RouteResult::Retry || result == RouteResult::Dne) {
          // Inline retry exhausted: this is no longer the ms-scale transient
          // window but a task that cannot resolve in this phase. FAIL the
          // future so the waiter unblocks loudly. (An earlier revision parked
          // the task on worker 0's retry queue here instead, to avoid the
          // deadline — but a task that is still unroutable after 5 s of
          // retries just churns the retry queue forever, and re-queuing it
          // through the RunFuture's non-owning task handle dangled the queue
          // entry once the popping iteration's owning reference died: the icx
          // windows-2025 cte_tag_large SEGFAULT. Terminal failure is the
          // correct end state.)
          // Report what actually happened, not the budget. A PERIODIC task
          // skips the loop entirely (see above) and is failed instantly and
          // by design -- printing the budget for it made five harmless drops
          // read as five 30-second stalls, and that misreading has cost real
          // diagnosis time twice (issue #923). Log elapsed time and say which
          // of the two cases this is.
          const auto elapsed_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - retry_start).count();
          if (is_periodic) {
            HLOG(kError,
                 "RouteTask: periodic task not routable at spawn time; failing "
                 "it immediately by design (no retry attempted) -- pool={} "
                 "method={}",
                 task_ptr->pool_id_, task_ptr->method_);
          } else {
            HLOG(kError,
                 "RouteTask: inline retry exhausted after {} ms (budget {} ms) "
                 "on non-worker thread; failing task pool={} method={}",
                 elapsed_ms,
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     inline_retry_budget).count(),
                 task_ptr->pool_id_, task_ptr->method_);
          }
          task_ptr->SetReturnCode(static_cast<u32>(-1));
          task_ptr->SetComplete();
        }
      }
    }
    return result;
  } else {
    return RouteGlobal(future, pool_queries);
  }
}

void IpcManager::RetryOrFail(Worker *worker, Future<Task> &future,
                             RouteResult result) {
  clio::run::shared_ptr<Task> task_ptr = future.GetTaskPtr();
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (result == RouteResult::Dne &&
      pool_manager->GiveUpOnPool(task_ptr->pool_id_)) {
    HLOG(kDebug, "RouteTask: pool {} is not on this node; failing its method "
         "{}", task_ptr->pool_id_, task_ptr->method_);
    worker->FailWithoutContainer(future, task_ptr);
    return;
  }
  worker->AddToRetryQueue(future);
}

RouteResult IpcManager::RouteManyToOne(Future<Task> &future) {
  clio::run::shared_ptr<Task> task_ptr = future.GetTaskPtr();
  u64 leader = GetNeighborhoodLeaderNodeId();
  if (leader == GetNodeId()) {
    // We are the neighborhood leader: park the task into its batch group. The
    // batch flusher aggregates, runs once, and completes each member later.
    // RouteResult::Local tells the worker the task is owned elsewhere now and
    // must not be executed here.
    //
    // Anchor the FutureShm to the task's RunContext: the batch holds the member
    // task by pointer, and the queued Future that owns the FutureShm is dropped
    // once routing returns. Without this bind the FutureShm is freed before the
    // batch flusher runs, so OnAggregateComplete can't signal the member's
    // waiter (future_shm is null) and the client's Wait() hangs. Mirrors the
    // bind in RouteGlobal; the batch path skips ProcessNewTask, which is the
    // only other place RunFuture is bound.
    task_ptr->RunFuture() = future;
    // Break the strong back-reference cycle (task -> RunContext -> future_ ->
    // task_ptr_ -> task) that would otherwise leak the member after the batch
    // completes, but keep the Future's task pointer pointing AT the member as a
    // NON-OWNING handle: GetFutureShm() now resolves the routing state through
    // the task (TaskRaw()->RunCtxPtr()), so a plain reset() would make
    // OnAggregateComplete -> EndTask see a null route and never signal the
    // member's waiter (the client's Wait() would hang).
    task_ptr->RunFuture().GetTaskPtr() =
        clio::run::shared_ptr<Task>::WrapNonOwning(task_ptr.get());
    task_ptr->SetRouted();
    batch_manager_->Add(task_ptr);
    return RouteResult::Local;
  }
  // Forward to the leader. The forwarded task keeps its collective pool_query_
  // (ManyToOne or AllToOne) so the leader re-enters this path and batches; only
  // the network address is the leader node.
  std::vector<PoolQuery> pool_queries = {PoolQuery::Physical((u32)leader)};
  pool_queries[0].SetReturnNode(GetNodeId());
  return RouteGlobal(future, pool_queries);
}

bool IpcManager::IsTaskLocal(const clio::run::shared_ptr<Task> & /*task_ptr*/,
                             const std::vector<PoolQuery> &pool_queries,
                             bool originally_local) {
  // CLIO_FORCE_NET stress mode: routing is determined entirely by the
  // caller's original intent.  Explicit PoolQuery::Local() stays local;
  // anything else (Dynamic, DirectHash, DirectId, Range, Broadcast,
  // Physical) takes the network path, even on single-node deployments
  // where ResolveDirectHashQuery / ResolveDirectIdQuery would otherwise
  // short-circuit to Local() via their boundary-case optimization.
  // force_net_ is read once in ServerInit; see force_net_ in
  // ipc_manager.h.
  if (force_net_) {
    return originally_local;
  }

  // A single Local() query — whether the user-facing API picked it or
  // ScheduleTask / ResolvePoolQuery collapsed it to Local — is local.
  if (pool_queries.size() == 1 &&
      pool_queries[0].GetRoutingMode() == RoutingMode::Local) {
    return true;
  }

  // If there's only one node, all tasks are local
  if (GetNumHosts() == 1) {
    return true;
  }

  // Task is local only if there is exactly one pool query
  if (pool_queries.size() != 1) {
    return false;
  }

  const PoolQuery &query = pool_queries[0];

  // Check routing mode first, then specific conditions
  RoutingMode routing_mode = query.GetRoutingMode();

  switch (routing_mode) {
    case RoutingMode::Local:
      return true;  // Always local

    case RoutingMode::Dynamic:
      // Dynamic queries should have been resolved by ScheduleTask before
      // reaching here. Treat as local as a safe fallback.
      return true;

    case RoutingMode::Physical: {
      // Physical mode is local only if targeting local node
      u64 local_node_id = GetNodeId();
      return query.GetNodeId() == local_node_id;
    }

    case RoutingMode::DirectId:
    case RoutingMode::DirectHash:
    case RoutingMode::Range:
    case RoutingMode::Broadcast:
    case RoutingMode::ManyToOne:
    case RoutingMode::AllToOne:
      // These modes should have been resolved (ManyToOne/AllToOne → Local on
      // the neighborhood leader, else Physical) by now. If we still see them
      // here, they are not local.
      return false;

    case RoutingMode::Null:
      return true;  // Null mode is a no-op, treat as local
  }

  return false;
}

RouteResult IpcManager::RouteLocal(Future<Task> &future, bool force_enqueue) {
  // Get task pointer from future
  clio::run::shared_ptr<Task> task_ptr = future.GetTaskPtr();

  // Mark as routed so the task is not re-routed on subsequent passes.
  task_ptr->SetRouted();

  // Resolve the actual execution container (resolve-once: this handle is cached
  // in the RunContext below and reused for the task's whole lifetime).
  auto *pool_manager = CLIO_POOL_MANAGER;
  ContainerId container_id = task_ptr->pool_query_.GetContainerId();
  DynamicContainer exec_dc =
      pool_manager->GetContainer(task_ptr->pool_id_, container_id);
  ContainerHold exec_container = exec_dc.get();

  if (!exec_container) {
    // kDebug, not kError: this is the routine transient-miss result that the
    // retry paths (worker retry queue, the non-worker inline retry loop) poll
    // against — at kError a single exhausted 5s inline retry emits ~5000
    // lines, and a green coverage run logs ~19k of these (issue #849). The
    // callers in RouteTask log the kError summary on first failure and on
    // retry exhaustion.
    // Include the pool manager's own state. GetContainer can only return an
    // invalid handle three ways: the manager is not initialized, the pool has
    // no metadata entry, or the entry exists but has no usable container --
    // and those want opposite fixes (issue #923). Printing initialized/pool
    // count here says which, without needing to reproduce.
    // The instance ADDRESS is the discriminator. CLIO_POOL_MANAGER resolves
    // through GetGlobalPtrVar, which lazily `new`s a blank PoolManager when the
    // global pointer is null -- so "initialized=0, pools=0" can mean either a
    // second, duplicated instance (one per module) or a genuine
    // access-before-init window on the one instance. Those want different
    // fixes. Compare this against the address ServerInit logs: two addresses
    // is duplication, one address is ordering. (issue #923)
    auto *pm_diag = pool_manager;
    HLOG(kDebug,
         "RouteLocal: Container not found for pool={} container_id={} "
         "method={} (pool_manager={} initialized={}, pools known={})",
         task_ptr->pool_id_, container_id, task_ptr->method_,
         static_cast<const void *>(pm_diag),
         pm_diag != nullptr && pm_diag->IsInitialized(),
         pm_diag != nullptr ? pm_diag->GetPoolCount() : 0);
    return RouteResult::Dne;
  }
  if (exec_dc.IsPlugged()) {
    HLOG(kWarning, "RouteLocal: Container plugged for pool={}", task_ptr->pool_id_);
    return RouteResult::Retry;
  }

  // RouteToGpu was the cpu→gpu dispatch for the now-removed GPU
  // runtime. ToLocalGpu / LocalGpuBcast routing modes are no longer
  // honored — kernels are pure task producers, not consumers.

  // Set the completer_ field to track which container will execute this task
  task_ptr->SetCompleter(exec_container->container_id_);

  // Update RunContext to use the resolved execution container
  task_ptr->ExecContainer() = exec_dc;

  // Use scheduler to pick the destination worker
  Worker *worker = CLIO_CUR_WORKER;
  u32 dest_worker_id =
      scheduler_->RuntimeMapTask(worker, future, exec_container);

  // If destination matches this worker and not forced to enqueue, execute directly
  if (!force_enqueue && worker && dest_worker_id == worker->GetId()) {
    return RouteResult::ExecHere;
  }

  // Self-send deadlock avoidance: a worker force-enqueuing a subtask onto its
  // OWN lane busy-spins in the WAIT_FOR_SPACE ring Push when the lane is full,
  // and can never drain it — it IS the consumer, blocked here in Push rather
  // than in its Run loop. Redirect to an alternate worker whose own thread
  // drains it, converting the deadlock into transient backpressure. An earlier
  // "only redirect to a non-full sibling" guard failed under the mmap-writeback
  // storm (all lanes saturate → no non-full sibling → fell back to self-spin);
  // redirect UNCONDITIONALLY — briefly spinning on a *sibling's* full lane is
  // safe because that sibling's thread drains it. (generic/438: mmap read fault
  // -> GetBlob -> bdev::AsyncRead -> SendIn all on the scheduler worker; the
  // bdev subtask's predicted io_size is 0 so RuntimeMapTask routes it back to
  // the scheduler worker = self.)
  if (force_enqueue && worker && dest_worker_id == worker->GetId()) {
    Worker *alt = scheduler_->PickAltWorker(dest_worker_id);
    if (alt != nullptr) {
      dest_worker_id = alt->GetId();
    }
  }

  // Enqueue to the destination worker's lane, then ALWAYS signal. Gating the
  // wakeup on was_empty is the exact lost-wakeup race AwakenWorker's own
  // comment warns against: the consumer can drain the lane and park in
  // epoll_pwait2 in the window between our Empty() check and Push, so a
  // "non-empty" observation skips a wakeup the worker actually needed. The
  // extra SIGUSR1 is absorbed harmlessly by signalfd if the worker is already
  // awake. (Surfaced as a permanent hang in generic/208 aio-dio once self-sent
  // subtasks began routing to otherwise-idle I/O workers.)
  auto &dest_lane = worker_queues_->GetLane(dest_worker_id, 0);
  dest_lane.Push(future);
  AwakenWorker(&dest_lane);
  return RouteResult::Local;
}

RouteResult IpcManager::RouteGlobal(Future<Task> &future,
                             const std::vector<PoolQuery> &pool_queries) {
  // Get task pointer from future
  clio::run::shared_ptr<Task> task_ptr = future.GetTaskPtr();

  // Log the global routing for debugging
  if (!pool_queries.empty()) {
    Worker *worker = CLIO_CUR_WORKER;
    const auto &query = pool_queries[0];
    HLOG(kDebug,
         "Worker {}: RouteGlobal - routing task method={}, pool_id={} to node "
         "{} (routing_mode={})",
         worker ? worker->GetId() : 0, task_ptr->method_, task_ptr->pool_id_,
         query.GetNodeId(), static_cast<int>(query.GetRoutingMode()));
  }

  // Store pool_queries in task's RunContext for SendIn to access
  task_ptr->PoolQueries() = pool_queries;

  // Anchor the FutureShm to the task's RunContext. run2run's send_map_ holds a
  // net-forwarded task by Task pointer only; the queued Future that owns the
  // FutureShm is dropped as soon as the net-send worker pops and forwards it.
  // Without this bind the FutureShm is freed before the peer response returns,
  // so RecvOut -> EndTask sees a null future_shm and never sends the response,
  // hanging the waiting client. ProcessNewTask binds RunFuture for locally
  // executed tasks; net-routed tasks skip ProcessNewTask, so bind it here.
  task_ptr->RunFuture() = future;
  // Break the strong self-reference cycle (task -> RunContext -> future_ ->
  // task_ptr_ -> task) that would leak the origin task after send_map_ erases
  // it, but keep the Future's task pointer pointing AT the task as a NON-OWNING
  // handle: GetFutureShm() resolves the routing state through the task
  // (TaskRaw()->RunCtxPtr()), so a plain reset() would make RecvIn/RecvOut ->
  // EndTask see a null route and never send the response (hanging the client).
  task_ptr->RunFuture().GetTaskPtr() =
      clio::run::shared_ptr<Task>::WrapNonOwning(task_ptr.get());

  // Pick the latency vs I/O SendIn lane based on the task's actual
  // payload size — small probes / metadata sit on kSendInLatency so
  // they're not buried behind 1 MiB PutBlob bulks on the wire. The
  // scheduler (BeginTask / pre-routing) populates RunContext::
  // predicted_stat_ from container->GetTaskStats(task), so we just
  // read it here instead of recomputing.
  size_t io_size = task_ptr->PredictedStat().io_size_;
  NetQueuePriority sendin_prio = (io_size >= kNetQueueIoThreshold)
                                     ? NetQueuePriority::kSendInIO
                                     : NetQueuePriority::kSendInLatency;
  EnqueueNetTask(future, sendin_prio);

  // Set TASK_ROUTED flag on original task
  task_ptr->SetRouted();

  Worker *worker = CLIO_CUR_WORKER;
  HLOG(kDebug, "Worker {}: RouteGlobal - task enqueued to net_queue",
       worker ? worker->GetId() : 0);

  return RouteResult::Network;
}


std::vector<PoolQuery> IpcManager::ResolvePoolQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  // Basic validation
  if (pool_id.IsNull()) {
    return {};  // Invalid pool ID
  }

  RoutingMode routing_mode = query.GetRoutingMode();
  std::vector<PoolQuery> result;

  switch (routing_mode) {
    case RoutingMode::Local:
      result = ResolveLocalQuery(query, task_ptr);
      break;
    case RoutingMode::Dynamic:
      // Dynamic queries should have been resolved by Container::ScheduleTask
      // before reaching ResolvePoolQuery. Fall through to Local as safe default.
      result = ResolveLocalQuery(query, task_ptr);
      break;
    case RoutingMode::DirectId:
      result = ResolveDirectIdQuery(query, pool_id, task_ptr);
      break;
    case RoutingMode::DirectHash:
      result = ResolveDirectHashQuery(query, pool_id, task_ptr);
      break;
    case RoutingMode::Range:
      result = ResolveRangeQuery(query, pool_id, task_ptr);
      break;
    case RoutingMode::Broadcast:
      result = ResolveBroadcastQuery(query, pool_id, task_ptr);
      break;
    case RoutingMode::Physical:
      result = ResolvePhysicalQuery(query, pool_id, task_ptr);
      break;
    case RoutingMode::Null:
      // Null mode passes through.
      result = {query};
      break;
    case RoutingMode::ManyToOne:
    case RoutingMode::AllToOne:
      // Collective modes are intercepted in RouteTask (RouteManyToOne) before
      // reaching here. If one ever falls through, resolve to the neighborhood
      // leader.
      result = {PoolQuery::Physical(
          (u32)GetNeighborhoodLeaderNodeId())};
      break;
  }

  // Set ret_node_ on all resolved queries to this node's ID
  u32 this_node_id = GetNodeId();
  for (auto &pq : result) {
    pq.SetReturnNode(this_node_id);
  }

  return result;
}

std::vector<PoolQuery> IpcManager::ResolveLocalQuery(
    const PoolQuery &query, const clio::run::shared_ptr<Task> &task_ptr) {
  // Local routing - process on current node
  return {query};
}

std::vector<PoolQuery> IpcManager::ResolveDirectIdQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (pool_manager == nullptr) {
    return {query};  // Fallback to original query
  }

  // Get the container ID from the query
  ContainerId container_id = query.GetContainerId();

  // Boundary case optimization: Check if container exists on this node
  if (pool_manager->HasContainer(pool_id, container_id)) {
    // Container is local, resolve to Local query
    return {PoolQuery::Local()};
  }

  // Get the physical node ID for this container
  u32 node_id = pool_manager->GetContainerNodeId(pool_id, container_id);

  // Create a Physical PoolQuery to that node
  return {PoolQuery::Physical(node_id)};
}

std::vector<PoolQuery> IpcManager::ResolveDirectHashQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (pool_manager == nullptr) {
    return {query};  // Fallback to original query
  }

  // Get pool info to find the number of containers
  const PoolInfo *pool_info = pool_manager->GetPoolInfo(pool_id);
  if (pool_info == nullptr || pool_info->num_containers_ == 0) {
    return {query};  // Fallback to original query
  }

  // Hash to get container ID
  u32 hash_value = query.GetHash();
  ContainerId container_id = hash_value % pool_info->num_containers_;

  // Boundary case optimization: Check if container exists on this node
  if (pool_manager->HasContainer(pool_id, container_id)) {
    // Container is local, resolve to Local query
    return {PoolQuery::Local()};
  }

  // Check if the address_map_ points this container to the local node.
  // After migration, the container may be mapped here but not yet in
  // containers_ (e.g., forwarded tasks arriving at the destination).
  // Returning Local() prevents an infinite forwarding loop.
  u32 mapped_node = pool_manager->GetContainerNodeId(pool_id, container_id);
  if (mapped_node == GetNodeId()) {
    return {PoolQuery::Local()};
  }

  // Resolve to DirectId so SendIn can dynamically look up the current
  // node via GetContainerNodeId.  This preserves the container_id through
  // the routing chain, which is required for retry-after-recovery: if the
  // original node dies and the container is recovered elsewhere, the retry
  // queue re-resolves DirectId to the new node.
  return {PoolQuery::DirectId(container_id)};
}

std::vector<PoolQuery> IpcManager::ResolveRangeQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (pool_manager == nullptr) {
    return {query};  // Fallback to original query
  }

  u32 range_offset = query.GetRangeOffset();
  u32 range_count = query.GetRangeCount();

  // Validate range
  if (range_count == 0) {
    return {};  // Empty range
  }

  // Boundary case optimization: Check if single-container range is local
  if (range_count == 1) {
    ContainerId container_id = range_offset;
    if (pool_manager->HasContainer(pool_id, container_id)) {
      // Container is local, resolve to Local query
      return {PoolQuery::Local()};
    }
    // Check if address_map_ maps this container to the local node
    u32 mapped_node = pool_manager->GetContainerNodeId(pool_id, container_id);
    if (mapped_node == GetNodeId()) {
      return {PoolQuery::Local()};
    }
    // Resolve to DirectId to preserve container info for retry-after-recovery
    return {PoolQuery::DirectId(container_id)};
  }

  // ONE QUERY PER CONTAINER. This used to split a range wider than
  // networking.neighborhood_size into at most neighborhood_size
  // multi-container sub-ranges, each sent to the node owning its first
  // container. Nothing fans a received range out to its remaining
  // containers (RecvInHandleOne marks every received task routed, so the
  // receiver runs it locally once), and the origin counted one replica per
  // sub-range, so a 64-node Broadcast with the default neighborhood of 32
  // created a pool on nodes 0 and 32 only and reported success. The fan-out
  // is O(containers) from the origin, as it always was for ranges no wider
  // than the neighborhood.
  std::vector<PoolQuery> result_queries;
  result_queries.reserve(range_count);
  for (u32 i = 0; i < range_count; ++i) {
    result_queries.push_back(PoolQuery::Range(range_offset + i, 1));
  }
  return result_queries;
}

std::vector<PoolQuery> IpcManager::ResolveBroadcastQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (pool_manager == nullptr) {
    return {query};  // Fallback to original query
  }

  // Get pool info to find the total number of containers
  const PoolInfo *pool_info = pool_manager->GetPoolInfo(pool_id);
  if (pool_info == nullptr || pool_info->num_containers_ == 0) {
    return {query};  // Fallback to original query
  }

  // Create a Range query that covers all containers, then resolve it
  PoolQuery range_query = PoolQuery::Range(0, pool_info->num_containers_);
  return ResolveRangeQuery(range_query, pool_id, task_ptr);
}

std::vector<PoolQuery> IpcManager::ResolvePhysicalQuery(
    const PoolQuery &query, PoolId pool_id, const clio::run::shared_ptr<Task> &task_ptr) {
  // Physical routing - query is already resolved to a specific node
  return {query};
}


void IpcManager::SendRuntime(
    const clio::run::shared_ptr<Task> &task_ptr,
    ctp::lbm::Transport *send_transport) {
  auto future_shm = task_ptr->RunFuture().GetFutureShm();
  ClientOrigin origin = future_shm->origin_;

  switch (origin) {
    case ClientOrigin::kClientShm:
    default:
      IpcCpu2Cpu::SendOut(this, task_ptr, send_transport);
      break;
    case ClientOrigin::kClientTcp:
    case ClientOrigin::kClientIpc:
      IpcCpu2CpuZmq::EnqueueSendOut(this, task_ptr, origin);
      break;
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
    case ClientOrigin::kClientGpu2Cpu:
      IpcGpu2Cpu::SendOut(this, task_ptr);
      break;
#endif
    // FUTURE_CLIENT_CPU2GPU dispatch was removed with the GPU runtime.
  }
}

}  // namespace clio::run
