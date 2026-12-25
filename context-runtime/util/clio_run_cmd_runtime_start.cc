#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <thread>

#include <clio_ctp/thread/thread_model_manager.h>

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/admin/admin_client.h"
#include "clio_runtime/singletons.h"
#include "clio_runtime/types.h"
#include "clio_run_commands.h"

#ifdef __linux__
#include <sys/prctl.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#endif

namespace {
volatile sig_atomic_t g_keep_running = 1;

void SignalHandler(int /*sig*/) {
  g_keep_running = 0;
}

bool InitializeAdminChiMod() {
  HLOG(kDebug, "Initializing admin ChiMod...");

  auto* module_manager = CLIO_MODULE_MANAGER;
  if (!module_manager) {
    HLOG(kError, "Module manager not available");
    return false;
  }

  auto* admin_chimod = module_manager->GetChiMod("clio_admin");
  if (!admin_chimod) {
    HLOG(kError, "CRITICAL: Admin ChiMod not found! This is a required system component.");
    return false;
  }

  auto* pool_manager = CLIO_POOL_MANAGER;
  if (!pool_manager) {
    HLOG(kError, "Pool manager not available");
    return false;
  }

  try {
    HLOG(kDebug, "Admin pool creation handled by PoolManager::ServerInit()");

    if (!pool_manager->HasPool(clio::run::kAdminPoolId)) {
      // HasPool answers false for two very different states -- "the pool
      // manager is not initialized" and "the pool genuinely is not there" --
      // and the old message could not tell them apart. This check has fired
      // intermittently right after ServerInit reported the pool created,
      // killing the daemon at startup (issue #924, seen as a cr_detached_spawn
      // failure on macos-14). Say which state it is, so the next occurrence
      // answers the question instead of posing it.
      HLOG(kError,
           "Admin pool creation reported success but pool is not found "
           "(pool_manager initialized={}, pools known={}). {}",
           pool_manager->IsInitialized(), pool_manager->GetPoolCount(),
           pool_manager->IsInitialized()
               ? "The manager is up, so the admin pool's metadata is genuinely "
                 "absent -- it was inserted and lost, or never durably inserted."
               : "The manager reports NOT initialized, so this is an ordering "
                 "problem in startup, not a missing pool.");
      return false;
    }

    HLOG(kDebug, "Admin ChiPool created successfully (ID: {})", clio::run::kAdminPoolId);
    return true;

  } catch (const std::exception& e) {
    HLOG(kError, "Exception during admin ChiMod initialization: {}", e.what());
    return false;
  }
}

// NOTE: there is deliberately no ShutdownAdminChiMod() here any more.
//
// This used to call PoolManager::DestroyLocalPool(kAdminPoolId) right after
// RunUntilStopped() returned — i.e. while every worker was still running. The
// admin container owns the periodic service pumps (kSend=14, kClientSend=21,
// kHeartbeatProbe=28, kSystemMonitor=31); once its container is gone, each
// reschedule routes to a pool that no longer exists, RouteTask gets
// RouteResult::Dne, and Worker::AddToRetryQueue parks it. ProcessRetryQueue
// then re-routes it, gets Dne again, and re-parks it: an unbounded spin that
// DrainPendingTasks() can never drain, so the RequestStop watchdog force-exits
// the daemon with code 2 instead of a clean 0.
//
// The race was always here but the window was microseconds wide (destroy →
// return → atexit → StopWorkers), so nothing ever landed in it. Issue #990's
// dashboard put VizServer::Stop() at the top of ServerFinalize(), between the
// destroy and StopWorkers(); stopAll(true) drains in-flight HTTP requests and
// takes real time, holding the window open long enough for the pumps to fire.
// That is what broke cr_shutdown_bt_churn and
// cte_replication_persist_integration on 2026-08-19.
//
// Destroying the admin pool early was never necessary: ServerFinalize() calls
// PoolManager::DestroyAllContainers() after StopWorkers(), and that walks all
// of pool_metadata_ — admin included. Letting admin live exactly as long as
// every other pool restores the invariant that no container is torn down while
// a worker can still route to it.

bool InductNode() {
  auto* ipc_manager = CLIO_IPC;
  auto* config = CLIO_CONFIG_MANAGER;
  auto* admin_client = CLIO_ADMIN;

  std::string my_ip = ipc_manager->GetCurrentHostname();
  clio::run::u32 my_port = config->GetPort();

  HLOG(kInfo, "Inducting this node ({}:{}) into the cluster...", my_ip, my_port);

  auto task = admin_client->AsyncAddNode(
      clio::run::PoolQuery::Broadcast(), my_ip, my_port);
  task.Wait();

  if (task->GetReturnCode() != 0) {
    HLOG(kError, "Failed to induct node: {}", task->error_message_.str());
    return false;
  }

  HLOG(kInfo, "Node inducted successfully as node_id={}", task->new_node_id_);
  return true;
}

/**
 * Block until the runtime should exit: either a SIGTERM/SIGINT flipped
 * g_keep_running, or a StopRuntimeTask requested a graceful stop via
 * RuntimeManager::RequestStop. The caller then finalizes the runtime
 * (ServerFinalize) on this main thread while the workers are still alive.
 */
void RunUntilStopped() {
  auto* runtime_manager = CLIO_RUNTIME_MANAGER;
  while (g_keep_running &&
         !(runtime_manager && runtime_manager->IsStopRequested())) {
    CTP_THREAD_MODEL->SleepForUs(100000);
  }
  // Signal-triggered exit (SIGTERM/SIGINT): arm the same teardown watchdog
  // the task-driven stop uses, so a wedged ServerFinalize can never leave a
  // half-dead daemon behind (`docker stop` / Jarvis Kill rely on SIGTERM).
  // No-op if the stop was already requested through RequestStop.
  if (runtime_manager && !runtime_manager->IsStopRequested()) {
    runtime_manager->RequestStop(
        clio::run::RuntimeManager::StopMode::kGraceful, 0);
  }
}

void PrintVizUsage() {
  HIPRINT("  --viz / --no-viz: Serve (or don't serve) the web dashboard on this");
  HIPRINT("      node. Served by default; a `viz: enabled:` key in the config or");
  HIPRINT("      CLIO_VIZ_ENABLE in the environment wins over the default.");
  HIPRINT("  --viz-port <port>: Dashboard TCP port (default 8080, 0 = pick a");
  HIPRINT("      free one). Also CLIO_VIZ_PORT / `viz: port:`.");
  HIPRINT("  --viz-bind <addr>: Dashboard bind address (default 127.0.0.1).");
  HIPRINT("      Also CLIO_VIZ_BIND / `viz: bind:`.");
  HIPRINT("  The dashboard can be started/stopped later without a restart:");
  HIPRINT("      clio-run viz <start|stop|status>");
}

void PrintRuntimeStartUsage() {
  HIPRINT("Usage: clio-run start [--fresh] [--induct] [--ephemeral] [viz options]");
  HIPRINT("  Starts the Clio runtime server. It RECOVERS every piece of persistent");
  HIPRINT("  state it finds (pools, metadata logs, allocators, data); it never");
  HIPRINT("  discards state unless asked to.");
  HIPRINT("  --fresh: Discard this node's persistent state and start empty.");
  HIPRINT("      Data other nodes have copies of is not fetched back either:");
  HIPRINT("      for a node that lost its disk, start WITHOUT --fresh");
  HIPRINT("  --induct: Register this node with all existing cluster nodes");
  HIPRINT("  --ephemeral: Skip the default compose; start bare (admin only)");
  HIPRINT("  --disk <path>: Override storage root directory for this run");
  HIPRINT("      (default: ~/.clio). Also CLIO_STORAGE_ROOT env var.");
  PrintVizUsage();
}

/** Set an environment variable portably. The CLI communicates with
 *  ConfigManager through the environment (as --ephemeral already did) because
 *  the manager does not exist yet at argument-parsing time, and because
 *  environment overrides are re-applied after every config (re)load, so the
 *  setting survives one. */
void SetEnv(const char* name, const std::string& value) {
#ifdef _WIN32
  _putenv_s(name, value.c_str());
#else
  setenv(name, value.c_str(), 1);
#endif
}

/** Outcome of looking at one argument through the viz flags' eyes. */
enum class VizArg {
  kNotMine,   ///< not a viz flag; the caller should handle it
  kConsumed,  ///< consumed (i advanced past any value)
  kBadValue,  ///< a viz flag, but malformed
  // NOTE: not kError -- logging.h #defines kError as a log level, so it cannot
  // be used as an identifier anywhere in this tree.
};

/** Outcome of looking at one argument through the disk flag's eyes. */
enum class DiskArg {
  kNotMine,   ///< not a disk flag; the caller should handle it
  kConsumed,  ///< consumed (i advanced past any value)
  kBadValue,  ///< a disk flag, but malformed
};

/**
 * Parse one argument as a disk flag.
 *
 * The value is pushed into the environment rather than into ConfigManager
 * because ConfigManager does not exist yet (this runs before CLIO_INIT) and
 * because environment overrides are re-applied after every config load.
 * The directory is created if it does not exist.
 */
DiskArg ParseDiskArg(int argc, char* argv[], int& i) {
  const std::string arg = argv[i];
  if (arg == "--disk") {
    if (i + 1 >= argc) {
      HLOG(kError, "--disk requires a path value");
      return DiskArg::kBadValue;
    }
    const std::string disk_path = argv[i + 1];
    if (disk_path.empty()) {
      HLOG(kError, "--disk path cannot be empty");
      return DiskArg::kBadValue;
    }

    // Create the directory if it does not exist.
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(disk_path, ec);
    if (ec) {
      HLOG(kError, "Failed to create disk directory {}: {}", disk_path,
           ec.message());
      return DiskArg::kBadValue;
    }

    // Set the environment variable so ConfigManager picks it up during CLIO_INIT.
    SetEnv("CLIO_STORAGE_ROOT", disk_path);
    ++i;
    return DiskArg::kConsumed;
  }
  return DiskArg::kNotMine;
}

/**
 * Parse one argument as a viz flag.
 *
 * The values are pushed into the environment rather than into ConfigManager
 * because ConfigManager does not exist yet (this runs before CLIO_INIT) and
 * because environment overrides are re-applied after every config load -- the
 * same reason --ephemeral uses CLIO_EPHEMERAL.
 */
VizArg ParseVizArg(int argc, char* argv[], int& i) {
  const std::string arg = argv[i];
  if (arg == "--no-viz") {
    SetEnv("CLIO_VIZ_ENABLE", "0");
    return VizArg::kConsumed;
  }
  if (arg == "--viz") {
    SetEnv("CLIO_VIZ_ENABLE", "1");
    return VizArg::kConsumed;
  }
  if (arg == "--viz-port" || arg == "--viz-bind") {
    if (i + 1 >= argc) {
      HLOG(kError, "{} requires a value", arg);
      return VizArg::kBadValue;
    }
    SetEnv(arg == "--viz-port" ? "CLIO_VIZ_PORT" : "CLIO_VIZ_BIND", argv[i + 1]);
    // Naming an endpoint means the operator wants the dashboard.
    SetEnv("CLIO_VIZ_ENABLE", "1");
    ++i;
    return VizArg::kConsumed;
  }
  return VizArg::kNotMine;
}

/**
 * Serve the dashboard for a daemon whose operator neither asked for it nor
 * refused it.
 *
 * A real daemon gets the dashboard by default; an embedded runtime (a unit test,
 * an adapter, a library user's CLIO_INIT) does not -- which is why the default
 * lives here in the daemon CLI instead of in ConfigManager, whose default is
 * off. An explicit `viz: enabled:` key or CLIO_VIZ_ENABLE always wins, and this
 * has to run after CLIO_INIT to know whether one of them spoke, by which point
 * the admin container has already started the dashboard if it was enabled --
 * hence the IsRunning() check rather than an unconditional Start().
 */
void EnableVizForDaemon() {
  auto* config = CLIO_CONFIG_MANAGER;
  if (!config) {
    return;
  }
  config->SetVizEnabledDefault(true);
  auto* viz = CLIO_VIZ;
  if (viz && !viz->IsRunning()) {
    viz->Start();
  }
}

}  // namespace

/**
 * Let a debugger attach to this daemon when CLIO_ALLOW_PTRACE=1. Hosts with
 * kernel.yama.ptrace_scope=1 only allow tracing of descendants, so a hung or
 * stalled runtime could not be sampled with `gdb -p` without restarting it
 * under gdb (which yields one snapshot and then kills it). Opt-in only.
 */
static void MaybeAllowPtrace() {
#if defined(__linux__) && defined(PR_SET_PTRACER)
  const char *e = std::getenv("CLIO_ALLOW_PTRACE");
  if (e != nullptr && e[0] == '1') {
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
  }
#endif
}

namespace {

#if defined(__SANITIZE_ADDRESS__)
#define CLIO_FATAL_REPORT_ENABLED 0  // ASan reports SEGV itself, better
#elif defined(__linux__)
#define CLIO_FATAL_REPORT_ENABLED 1
#else
#define CLIO_FATAL_REPORT_ENABLED 0  // siginfo_t/backtrace are POSIX/glibc
#endif

#if CLIO_FATAL_REPORT_ENABLED
/**
 * Fatal-signal reporter: the runtime has died mid-run with nothing in its
 * log and no core (core dumps are often off on clusters), so a crash was
 * indistinguishable from a kill. Writes the signal, faulting address and a
 * raw backtrace to stderr (the runtime log) with async-signal-safe calls,
 * then re-raises with the default action so the exit status is unchanged.
 */
void FatalSignalReport(int sig, siginfo_t *si, void *) {
  char msg[160];
  int n = std::snprintf(msg, sizeof(msg),
                        "\n=== clio_run FATAL signal %d (%s) addr=%p pid=%d\n",
                        sig, strsignal(sig), si ? si->si_addr : nullptr,
                        static_cast<int>(getpid()));
  if (n > 0) {
    ssize_t w = write(STDERR_FILENO, msg, static_cast<size_t>(n));
    (void)w;
  }
  void *frames[64];
  int depth = backtrace(frames, 64);
  backtrace_symbols_fd(frames, depth, STDERR_FILENO);
  signal(sig, SIG_DFL);
  raise(sig);
}

void InstallFatalSignalReport() {
  // backtrace() loads libgcc on first use, which is not signal-safe: do it
  // now.
  void *warm[1];
  (void)backtrace(warm, 1);
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = FatalSignalReport;
  sa.sa_flags = SA_SIGINFO | SA_RESETHAND | SA_ONSTACK;
  sigemptyset(&sa.sa_mask);
  for (int sig : {SIGSEGV, SIGBUS, SIGABRT, SIGFPE, SIGILL}) {
    sigaction(sig, &sa, nullptr);
  }
}
#else
void InstallFatalSignalReport() {}
#endif

}  // namespace

int RuntimeStart(int argc, char* argv[]) {
  InstallFatalSignalReport();
  MaybeAllowPtrace();
  bool induct = false;
  bool fresh = false;
  for (int i = 0; i < argc; ++i) {
    DiskArg disk_arg = ParseDiskArg(argc, argv, i);
    if (disk_arg == DiskArg::kBadValue) {
      PrintRuntimeStartUsage();
      return 1;
    }
    if (disk_arg == DiskArg::kConsumed) {
      continue;
    }

    VizArg viz_arg = ParseVizArg(argc, argv, i);
    if (viz_arg == VizArg::kBadValue) {
      PrintRuntimeStartUsage();
      return 1;
    }
    if (viz_arg == VizArg::kConsumed) {
      continue;
    }
    if (std::strcmp(argv[i], "--fresh") == 0) {
      fresh = true;
      continue;
    }
    if (std::strcmp(argv[i], "--induct") == 0) {
      induct = true;
    } else if (std::strcmp(argv[i], "--ephemeral") == 0) {
      // Skip the default compose: start bare (admin only), to be composed
      // explicitly. Communicated to ConfigManager via CLIO_EPHEMERAL, read
      // during the CLIO_INIT below.
      SetEnv("CLIO_EPHEMERAL", "1");
    } else if (std::strcmp(argv[i], "--help") == 0 ||
               std::strcmp(argv[i], "-h") == 0) {
      PrintRuntimeStartUsage();
      return 0;
    } else {
      HLOG(kError, "Unknown argument: {}", argv[i]);
      PrintRuntimeStartUsage();
      return 1;
    }
  }

  std::signal(SIGTERM, SignalHandler);
  std::signal(SIGINT, SignalHandler);

  // Recovery is the default and only `--fresh` discards state: an operator
  // (re)starting a service must never lose its data because a flag was
  // missing.
  const bool recover = !fresh;
  if (recover) {
    HLOG(kInfo, "Starting Clio runtime (recovering persistent state)...");
  } else {
    HLOG(kWarning, "Starting Clio runtime with --fresh: this node's "
         "persistent state is discarded, and what other nodes have copies of "
         "is not fetched back. If this node only lost its disk, stop it and "
         "start it without --fresh");
  }

  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kRuntime, true,
                           /*is_restart=*/recover)) {
    HLOG(kError, "Failed to initialize Clio runtime");
    return 1;
  }

  HLOG(kDebug, "Clio runtime started successfully");

  if (!InitializeAdminChiMod()) {
    HLOG(kError, "FATAL ERROR: Failed to find or initialize admin ChiMod");
    return 1;
  }

  HLOG(kDebug, "Admin ChiMod initialized successfully with pool ID {}", clio::run::kAdminPoolId);

  EnableVizForDaemon();

  if (induct) {
    if (!InductNode()) {
      HLOG(kError, "FATAL ERROR: Failed to induct node into cluster");
      return 1;
    }
  }

  RunUntilStopped();

  HLOG(kDebug, "Shutting down Clio runtime...");
  // The admin pool is NOT destroyed here — ServerFinalize()'s
  // DestroyAllContainers() does it after StopWorkers(). See the
  // "no ShutdownAdminChiMod()" note near the top of this file for why tearing
  // it down while the workers still run wedges the shutdown.
  //
  // Finalize explicitly, here on the main thread, instead of leaving it to
  // the atexit handler (#1365, #1357). On Windows that handler belongs to the
  // runtime DLL and runs while the DLL unloads, after the OS has already
  // terminated every other thread: the stop hooks then queue work that no
  // worker will ever run and wait out the whole grace period. Calling it here
  // runs the teardown with the workers alive on every platform; the atexit
  // registration stays as the fallback and is a no-op once this has run.
  clio::run::CLIO_RUNTIME_FINALIZE();
  HLOG(kDebug, "Clio runtime stopped");
  return 0;
}

