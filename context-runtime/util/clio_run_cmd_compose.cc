#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/config_manager.h>
#include <clio_runtime/pool_manager.h>

#include "clio_run_commands.h"

namespace {
namespace fs = std::filesystem;

void PrintComposeUsage() {
  HIPRINT("Usage: clio-run compose <start|stop|rm|list> [options]");
  HIPRINT("  start <config.yaml>    Create the pools in the compose file.");
  HIPRINT("                         Pools with 'restart: true' are recorded in");
  HIPRINT("                         each node's pool log (<conf_dir>/wal) and");
  HIPRINT("                         re-created by the next `clio_run start`.");
  HIPRINT("                         Entries of a 'federations:' list are");
  HIPRINT("                         registered as by `federation register`.");
  HIPRINT("  stop  <config.yaml> [--force]");
  HIPRINT("                         Flush and stop the pools in the compose file.");
  HIPRINT("                         Keeps them in the pool log (still restartable).");
  HIPRINT("                         --force skips the flush.");
  HIPRINT("  rm    <config.yaml> [--force]");
  HIPRINT("                         Flush and stop the pools AND drop them from the");
  HIPRINT("                         pool log, and forget the file's federations.");
  HIPRINT("                         Does NOT delete the compose file.");
  HIPRINT("  list  [--restartable]  List active containers in the local daemon.");
  HIPRINT("                         --restartable: list the pool-log entries.");
}

// Resolve a compose-file path to a stable absolute form so the same file
// referenced from different working directories maps to one WAL key.
std::string AbsPath(const std::string& path) {
  std::error_code ec;
  fs::path abs = fs::weakly_canonical(fs::absolute(path, ec), ec);
  if (ec || abs.empty()) {
    return fs::absolute(path).string();
  }
  return abs.string();
}

// RAII: join the ZMQ recv thread / close the DEALER socket on every return
// path (the heap-allocated runtime singleton's dtor never runs otherwise, so
// zmq_ctx_destroy would block forever at exit).
struct ClientFinalizeGuard {
  ~ClientFinalizeGuard() {
    auto* mgr = CLIO_RUNTIME_MANAGER;
    if (mgr != nullptr) {
      mgr->ClientFinalize();
    }
  }
};

bool InitClient() {
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    HLOG(kError, "Failed to initialize Clio runtime client");
    return false;
  }
  return true;
}

// Load a compose file into a local ConfigManager (avoids clobbering the
// process-wide singleton) and copy out its pool list.
bool LoadComposeFile(const std::string& path, clio::run::ComposeConfig* out) {
  clio::run::ConfigManager cfg;
  if (!cfg.LoadYaml(path)) {
    HLOG(kError, "Failed to load compose file: {}", path);
    return false;
  }
  *out = cfg.GetComposeConfig();
  return true;
}

int ComposeStart(const std::string& path) {
  if (!InitClient()) {
    return 1;
  }
  ClientFinalizeGuard guard;

  clio::run::ComposeConfig compose;
  if (!LoadComposeFile(path, &compose)) {
    return 1;
  }
  if (compose.pools_.empty() && compose.federations_.empty()) {
    HLOG(kError, "No compose or federations section found in {}", path);
    return 1;
  }

  auto* admin = CLIO_ADMIN;
  if (admin == nullptr) {
    HLOG(kError, "Failed to get admin client");
    return 1;
  }

  // federations: registered like `clio-run federation register`, except an
  // entry already registered under the same name is updated, so composing a
  // file twice is fine. The runtime journals them (survive a restart).
  for (const auto& fed : compose.federations_) {
    auto task = admin->AsyncRegisterFederation(
        clio::run::PoolQuery::Local(), fed.name, fed.addr, fed.port, fed.id,
        /*upsert=*/true);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      HLOG(kError, "Failed to register federation {}: {}", fed.name,
           task->error_message_.str());
      return 1;
    }
    HLOG(kSuccess, "Federation {} registered as id {} at {}:{}", fed.name,
         task->out_id_, task->out_addr_.str(), task->out_port_);
  }

  bool any_restart = false;
  for (const auto& pool_config : compose.pools_) {
    HLOG(kInfo, "Creating pool {} (module: {})", pool_config.pool_name_,
         pool_config.mod_name_);
    auto task = admin->AsyncCompose(pool_config);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      HLOG(kError, "Failed to create pool {} (module: {}), return code: {}",
           pool_config.pool_name_, pool_config.mod_name_,
           task->GetReturnCode());
      return 1;
    }
    HLOG(kSuccess, "Successfully created pool {}", pool_config.pool_name_);
    if (pool_config.restart_) {
      any_restart = true;
    }
  }

  // Pools with `restart: true` are recorded by every node that holds one in
  // its pool log (the one restart registry), so nothing is registered here.
  if (any_restart) {
    HLOG(kInfo, "Restartable pools of '{}' are recorded in each node's pool "
         "log", AbsPath(path));
  }

  HLOG(kSuccess, "compose start: all {} pools created, {} federation(s) "
       "registered", compose.pools_.size(), compose.federations_.size());
  return 0;
}

/**
 * Unplug every pool listed in a compose file. Used by both stop and rm. Each
 * pool is flushed (module Destroy) before it is removed, unless force is set.
 * @param path compose file
 * @param keep_restartable true (stop) to keep the pools in the nodes' pool
 *        logs so the next start re-creates them; false (rm) to forget them
 * @param force true to skip the flush (kDestroyPoolNoFlush)
 * @return 0 on success, 1 if the file or admin client is unavailable
 */
int DestroyComposePools(const std::string& path, bool keep_restartable,
                        bool force) {
  clio::run::ComposeConfig compose;
  if (!LoadComposeFile(path, &compose)) {
    return 1;
  }
  auto* admin = CLIO_ADMIN;
  if (admin == nullptr) {
    HLOG(kError, "Failed to get admin client");
    return 1;
  }
  clio::run::u32 flags = 0;
  if (keep_restartable) {
    flags |= clio::run::admin::kDestroyPoolKeepRestartable;
  }
  if (force) {
    flags |= clio::run::admin::kDestroyPoolNoFlush;
  }
  for (const auto& pool_config : compose.pools_) {
    HLOG(kInfo, "Stopping pool {} (module: {})", pool_config.pool_name_,
         pool_config.mod_name_);
    std::string err;
    clio::run::u64 blobs = 0;
    clio::run::u64 bytes = 0;
    const clio::run::u32 rc = admin->UnplugPool(pool_config.pool_id_, flags,
                                                &err, &blobs, &bytes);
    if (rc != 0) {
      HLOG(kWarning, "Failed to stop pool {}, return code: {}: {}",
           pool_config.pool_name_, rc, err);
    } else {
      HLOG(kSuccess, "Stopped pool {}: flushed {} blobs, {} bytes",
           pool_config.pool_name_, blobs, bytes);
    }
  }
  return 0;
}

int ComposeStop(const std::string& path, bool force) {
  if (!InitClient()) {
    return 1;
  }
  ClientFinalizeGuard guard;
  return DestroyComposePools(path, /*keep_restartable=*/true, force);
}

int ComposeRm(const std::string& path, bool force) {
  if (!InitClient()) {
    return 1;
  }
  ClientFinalizeGuard guard;
  int rc = DestroyComposePools(path, /*keep_restartable=*/false, force);
  if (rc != 0) {
    return rc;
  }

  // The file's federations: are forgotten too, as `federation rm` would
  // (stop leaves them: a federation is not running anything here). One
  // that is not registered is only a warning, like a pool that is gone.
  clio::run::ComposeConfig compose;
  if (LoadComposeFile(path, &compose)) {
    auto* admin = CLIO_ADMIN;
    for (const auto& fed : compose.federations_) {
      auto task = admin->AsyncRemoveFederation(clio::run::PoolQuery::Local(),
                                               fed.name);
      task.Wait();
      if (task->GetReturnCode() != 0) {
        HLOG(kWarning, "Federation {} not removed: {}", fed.name,
             task->error_message_.str());
      } else {
        HLOG(kSuccess, "Removed federation {} (id {})", fed.name,
             task->out_id_);
      }
    }
  }

  // DestroyPool removes each pool from the nodes' pool logs; the compose
  // file itself is kept.
  return rc;
}

int ComposeList(bool restartable) {
  if (restartable) {
    // The restartable set is every node pool log under this host's conf_dir
    // (<conf_dir>/wal/pools.<node>.bin) -- no daemon query needed.
    auto *cfg = CLIO_CONFIG_MANAGER;
    cfg->Init();
    const std::filesystem::path wal = cfg->GetConfDir() + "/wal";
    std::error_code ec;
    size_t n = 0, n_feds = 0;
    for (const auto &f : std::filesystem::directory_iterator(wal, ec)) {
      const std::string name = f.path().filename().string();
      if (name.rfind("pools.", 0) != 0 || f.path().extension() != ".bin") {
        continue;
      }
      std::vector<clio::run::FederationInfo> feds;
      for (const auto &e :
           clio::run::PoolManager::ReadPoolLogFile(f.path().string(), &feds)) {
        std::cout << "  " << e.pool_name << "  (pool_id=" << e.pool_id
                  << ", " << e.chimod_name << ", "
                  << (e.compose ? "compose" : "api") << ", " << name << ")\n";
        ++n;
      }
      for (const auto &fed : feds) {
        std::cout << "  federation " << fed.name << "  (fed_id=" << fed.id
                  << ", " << fed.addr << ":" << fed.port << ", " << name
                  << ")\n";
        ++n_feds;
      }
    }
    std::cout << "Restartable pools: " << n << "\n";
    std::cout << "Restartable federations: " << n_feds << "\n";
    return 0;
  }

  if (!InitClient()) {
    return 1;
  }
  ClientFinalizeGuard guard;
  auto* admin = CLIO_ADMIN;
  if (admin == nullptr) {
    HLOG(kError, "Failed to get admin client");
    return 1;
  }
  auto task = admin->AsyncListContainers(clio::run::PoolQuery::Local());
  task.Wait();
  if (task->GetReturnCode() != 0) {
    HLOG(kError, "ListContainers failed, return code: {}",
         task->GetReturnCode());
    return 1;
  }
  std::cout << "Active containers (" << task->pool_names_.size() << "):\n";
  for (size_t i = 0; i < task->pool_names_.size(); ++i) {
    std::cout << "  " << task->pool_names_[i] << "  (pool_id="
              << (i < task->pool_ids_.size() ? task->pool_ids_[i] : "?")
              << ")\n";
  }
  return 0;
}
}  // namespace

int Compose(int argc, char** argv) {
  if (argc < 1) {
    PrintComposeUsage();
    return 1;
  }

  std::string sub = argv[0];
  if (sub == "-h" || sub == "--help") {
    PrintComposeUsage();
    return 0;
  }

  std::vector<std::string> rest;
  rest.reserve(argc);
  for (int i = 1; i < argc; ++i) {
    rest.emplace_back(argv[i]);
  }

  if (sub == "start" || sub == "stop" || sub == "rm") {
    const bool force =
        std::find(rest.begin(), rest.end(), std::string("--force")) != rest.end();
    std::string path;
    for (const auto& a : rest) {
      if (a != "--force") {
        path = a;
        break;
      }
    }
    if (path.empty()) {
      HLOG(kError, "compose {} requires a config file path", sub);
      PrintComposeUsage();
      return 1;
    }
    if (sub == "start") {
      return ComposeStart(path);
    }
    if (sub == "stop") {
      return ComposeStop(path, force);
    }
    return ComposeRm(path, force);
  }

  if (sub == "list") {
    bool restartable = false;
    for (const auto& a : rest) {
      if (a == "--restartable") {
        restartable = true;
      }
    }
    return ComposeList(restartable);
  }

  // Backward-compatible fallback: `compose <file>` (== start) and the old
  // `compose --unregister <file>` (== rm). Emits a deprecation warning.
  bool unregister = false;
  std::string path;
  for (int i = 0; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--unregister") {
      unregister = true;
    } else if (a == "-h" || a == "--help") {
      PrintComposeUsage();
      return 0;
    } else {
      path = a;
    }
  }
  if (path.empty()) {
    PrintComposeUsage();
    return 1;
  }
  HLOG(kWarning,
       "`clio_run compose <file>` is deprecated; use `clio_run compose start`");
  return unregister ? ComposeRm(path, /*force=*/false) : ComposeStart(path);
}
