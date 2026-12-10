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
 * Module manager implementation with dynamic ChiMod loading
 */

#include "clio_runtime/module_manager.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "clio_runtime/container.h"
#include "clio_runtime/admin/admin_client.h"

static_assert(sizeof(CLIO_RUNTIME_ABI_FINGERPRINT) > 1,
              "clio_run_cxx must be compiled with the generated ABI "
              "fingerprint header (clio_runtime/abi_fingerprint_generated.h)");

// Global pointer variable definition for Module manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_CC(clio::run::ModuleManager, g_module_manager);

namespace clio::run {

// Helper function to get a symbol address for dladdr
// This avoids issues with member function pointer casts
static void *GetSymbolForDlAddr() {
  return reinterpret_cast<void *>(&GetSymbolForDlAddr);
}

// Constructor and destructor removed - handled by CTP singleton pattern

bool ModuleManager::ServerInit() {
  if (is_initialized_) {
    return true;
  }

  HLOG(kDebug, "Initializing Module Manager...");

  // Scan for and load ChiMods
  ScanForChiMods();

  HLOG(kDebug, "Module Manager initialized with {} ChiMods loaded",
       chimods_.size());

  is_initialized_ = true;
  return true;
}

void ModuleManager::Finalize() {
  if (!is_initialized_) {
    return;
  }

  HLOG(kDebug, "Finalizing Module Manager...");

  // Clear all loaded ChiMods - SharedLibrary destructor handles cleanup
  chimods_.clear();

  is_initialized_ = false;
}

bool ModuleManager::LoadChiMod(const std::string &lib_path) {
  auto chimod_info = std::make_unique<ChiModInfo>();
  chimod_info->lib_path = lib_path;

  // Load the shared library
  chimod_info->lib.Load(lib_path);
  if (chimod_info->lib.IsNull()) {
    // A WARNING, not debug: only files named like a ChiMod (*_runtime.<ext>)
    // get here, and a module that silently fails to load surfaces later as
    // "ChiMod '<name>' not found" with no hint why (a missing dependency DLL,
    // an architecture mismatch, ...). Release builds compile debug logs out.
    HLOG(kWarning, "Skipping ChiMod candidate {} (failed to load): {}", lib_path,
         chimod_info->lib.GetError());
    return false;
  }

  // Validate ChiMod entry points
  if (!ValidateChiMod(chimod_info->lib)) {
    HLOG(kWarning,
         "Skipping ChiMod candidate {} (missing alloc_chimod / new_chimod / "
         "get_chimod_name / destroy_chimod exports)",
         lib_path);
    return false;
  }

  // Refuse a module built against different runtime headers before any of
  // its code (alloc_chimod, get_chimod_name) runs.
  if (!IsAbiCompatible(chimod_info->lib, lib_path)) {
    return false;
  }

  // Get function pointers
  chimod_info->alloc_func =
      (alloc_chimod_t)chimod_info->lib.GetSymbol("alloc_chimod");
  chimod_info->new_func =
      (new_chimod_t)chimod_info->lib.GetSymbol("new_chimod");
  chimod_info->name_func =
      (get_chimod_name_t)chimod_info->lib.GetSymbol("get_chimod_name");
  chimod_info->destroy_func =
      (destroy_chimod_t)chimod_info->lib.GetSymbol("destroy_chimod");

  // Get ChiMod name
  if (chimod_info->name_func) {
    chimod_info->name = chimod_info->name_func();
  } else {
    return false;
  }

  // Interfaces the module implements (CLIO_MOD_INTERFACES), optional. Only a
  // symbol defined in this very file counts: dlsym also searches the
  // library's dependencies (see IsAbiCompatible).
  if (void *ifs = chimod_info->lib.GetSymbol("get_chimod_interfaces")) {
    std::error_code ec;
    const std::string at = ctp::SystemInfo::GetModulePathFor(ifs);
    if (!at.empty() && std::filesystem::equivalent(at, lib_path, ec)) {
      const char *list = reinterpret_cast<get_chimod_interfaces_t>(ifs)();
      std::string item;
      for (const char *c = list ? list : ""; ; ++c) {
        if (*c == ',' || *c == '\0') {
          if (!item.empty()) chimod_info->interfaces.push_back(item);
          item.clear();
          if (*c == '\0') break;
        } else if (*c != ' ') {
          item.push_back(*c);
        }
      }
    }
  }

  // First-wins policy: skip if this module name is already loaded.
  // This prevents duplicate directories (e.g. same path via different NFS
  // mount points or LD_LIBRARY_PATH entries) or stale spack installations
  // from overwriting a freshly-built module.
  auto existing = chimods_.find(chimod_info->name);
  if (existing != chimods_.end()) {
    HLOG(kDebug,
         "Skipping duplicate ChiMod: {} from {} (already loaded from {})",
         chimod_info->name, lib_path, existing->second->lib_path);
    return false;
  }

  HLOG(kInfo, "Loaded ChiMod: {} from {}", chimod_info->name, lib_path);

  // Store in map
  const std::string name = chimod_info->name;
  alloc_chimod_t alloc_func = chimod_info->alloc_func;
  destroy_chimod_t destroy_func = chimod_info->destroy_func;
  chimods_[name] = std::move(chimod_info);

  // Give the module its dashboard presence (viz/ assets + routes) NOW, at load
  // time, not at first pool creation: the Add Pool form a ChiMod registers at
  // /api/mod/<mod>/create must exist BEFORE any pool of that module does --
  // that form is how the first one gets made. RegisterViz runs on a throwaway
  // default-constructed prototype and is documented to depend on no container
  // state; constructing-then-destroying an un-Created container is a lifecycle
  // the failed-create paths in PoolManager::CreatePool already exercise.
  // PoolManager::RegisterContainer calls the same hook per real container,
  // which is a no-op here thanks to first-wins route registration.
  if (alloc_func && destroy_func) {
    if (auto *viz = CLIO_VIZ) {
      Container *prototype = alloc_func();
      if (prototype) {
        viz->OnContainerRegistered(name, *prototype);
        destroy_func(prototype);
      }
    }
  }
  return true;
}

ChiModInfo *ModuleManager::GetChiMod(const std::string &chimod_name) {
  auto it = chimods_.find(chimod_name);
  if (it != chimods_.end()) {
    return it->second.get();
  }
  // Backward-compat alias table: when a module is renamed, list the legacy
  // name here so older YAML configs (compose entries, persistent pool
  // metadata in the WAL) keep loading the module under the old `mod_name`.
  // The table is checked only on cache miss, so the rename does not slow
  // down the hot path.
  static const std::pair<const char *, const char *> kAliases[] = {
      {"clio_bdev", "clio_bdev"},   // renamed 2026
      {"clio_admin", "clio_admin"}, // renamed 2026
  };
  for (const auto &alias : kAliases) {
    if (chimod_name == alias.first) {
      it = chimods_.find(alias.second);
      if (it != chimods_.end()) {
        return it->second.get();
      }
    }
  }
  return nullptr;
}

Container *ModuleManager::CreateContainer(const std::string &chimod_name,
                                          const PoolId &pool_id,
                                          const std::string &pool_name) {
  ChiModInfo *chimod = GetChiMod(chimod_name);
  if (!chimod || !chimod->new_func) {
    return nullptr;
  }

  return chimod->new_func(&pool_id, pool_name.c_str());
}

void ModuleManager::DestroyContainer(const std::string &chimod_name,
                                     Container *container) {
  ChiModInfo *chimod = GetChiMod(chimod_name);
  if (chimod && chimod->destroy_func && container) {
    chimod->destroy_func(container);
  }
}

std::vector<std::string> ModuleManager::GetLoadedChiMods() const {
  std::vector<std::string> names;
  for (const auto &pair : chimods_) {
    names.push_back(pair.first);
  }
  return names;
}

bool ModuleManager::IsInitialized() const { return is_initialized_; }

std::string ModuleManager::GetChiModLibPath(const std::string &chimod_name) {
  ChiModInfo *chimod = GetChiMod(chimod_name);
  return chimod ? chimod->lib_path : std::string();
}

void ModuleManager::ScanForChiMods() {
  std::vector<std::string> scan_dirs = GetScanDirectories();

  for (const std::string &dir : scan_dirs) {
    if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) {
      continue;
    }

    try {
      for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_regular_file()) {
          std::string file_path = entry.path().string();
          if (IsSharedLibrary(file_path) &&
              HasModuleNamingConvention(file_path)) {
            HLOG(kDebug, "Attempting to load ChiMod from: {}", file_path);
            LoadChiMod(file_path);
          }
        }
      }
    } catch (const std::exception &e) {
      HLOG(kError, "Error scanning directory {}: {}", dir, e.what());
    }
  }
}

std::vector<std::string> ModuleManager::GetScanDirectories() const {
  std::vector<std::string> directories;

  // Add module directory first (highest priority)
  std::string module_dir = GetModuleDirectory();
  if (!module_dir.empty()) {
    directories.push_back(module_dir);
  }

  // Get CLIO_REPO_PATH
  const char *chi_repo_path = clio::run::env::GetCompat("REPO_PATH");
  if (chi_repo_path) {
    std::string path_str(chi_repo_path);
    // Split by colon (Unix) or semicolon (Windows)
    char delimiter = ':';
#ifdef _WIN32
    delimiter = ';';
#endif

    size_t start = 0;
    size_t end = path_str.find(delimiter);
    while (end != std::string::npos) {
      directories.push_back(path_str.substr(start, end - start));
      start = end + 1;
      end = path_str.find(delimiter, start);
    }
    directories.push_back(path_str.substr(start));
  }

  // Get LD_LIBRARY_PATH
  const char *ld_path = std::getenv("LD_LIBRARY_PATH");
  if (ld_path) {
    std::string path_str(ld_path);
    size_t start = 0;
    size_t end = path_str.find(':');
    while (end != std::string::npos) {
      directories.push_back(path_str.substr(start, end - start));
      start = end + 1;
      end = path_str.find(':', start);
    }
    directories.push_back(path_str.substr(start));
  }

  // Add default directories
  directories.push_back("./lib");
  directories.push_back("../lib");
  directories.push_back("/usr/local/lib");

  // Print all scan directories
  HLOG(kDebug, "ChiMod scan directories:");
  for (const auto &dir : directories) {
    HLOG(kDebug, "  {}", dir);
  }

  return directories;
}

std::string ModuleManager::GetModuleDirectory() const {
  // Resolve the directory of *this* shared library (clio_run_cxx) by passing
  // the address of a symbol defined in this module. Cross-platform impl lives
  // in ctp::SystemInfo.
  return ctp::SystemInfo::GetModuleDirectoryFor(GetSymbolForDlAddr());
}

bool ModuleManager::IsSharedLibrary(const std::string &file_path) const {
  // Check file extension
#ifdef _WIN32
  const std::string ext = ".dll";
#elif __APPLE__
  const std::string ext = ".dylib";
#else
  const std::string ext = ".so";
#endif
  return file_path.length() >= ext.length() &&
         file_path.compare(file_path.length() - ext.length(), ext.length(),
                           ext) == 0;
}

bool ModuleManager::HasModuleNamingConvention(
    const std::string &file_path) const {
  // ChiMod libraries must end with "_runtime<sharedlibext>"
  // (not "_runtime_gpu<sharedlibext>"). The extension is per-platform — on
  // Linux .so, macOS .dylib, Windows .dll — and the canonical source comes
  // from ctp::SystemInfo so we don't duplicate the table.
  const std::string suffix =
      std::string("_runtime") + ctp::SystemInfo::GetSharedLibExtension();
  if (file_path.size() < suffix.size()) return false;
  return file_path.compare(file_path.size() - suffix.size(), suffix.size(),
                           suffix) == 0;
}

bool ModuleManager::ValidateChiMod(ctp::SharedLibrary &lib) const {
  // Check for required ChiMod functions
  void *alloc_func = lib.GetSymbol("alloc_chimod");
  void *new_func = lib.GetSymbol("new_chimod");
  void *name_func = lib.GetSymbol("get_chimod_name");
  void *destroy_func = lib.GetSymbol("destroy_chimod");

  return (alloc_func != nullptr && new_func != nullptr &&
          name_func != nullptr && destroy_func != nullptr);
}

bool ModuleManager::IsAbiCompatible(ctp::SharedLibrary &lib,
                                    const std::string &lib_path) const {
  const char *check = std::getenv("CLIO_CHIMOD_ABI_CHECK");
  if (check != nullptr && std::strcmp(check, "0") == 0) {
    return true;
  }
  auto abi_func =
      reinterpret_cast<get_chimod_abi_t>(lib.GetSymbol("get_chimod_abi"));
  if (abi_func == nullptr) {
    HLOG(kWarning,
         "Skipping ChiMod {}: it has no ABI fingerprint, so it was built "
         "against an older runtime. Rebuild it or remove it "
         "(CLIO_CHIMOD_ABI_CHECK=0 loads it anyway).",
         lib_path);
    return false;
  }
  // dlsym on a library handle also searches the library's dependencies, and
  // every non-admin module runtime links libclio_admin_runtime, which has its
  // own get_chimod_abi(). Accept only a symbol defined in this very file.
  // Compare by file identity, not by string: Windows may spell the same
  // path with other separators or letter case.
  std::string abi_path =
      ctp::SystemInfo::GetModulePathFor(reinterpret_cast<void *>(abi_func));
  std::error_code ec;
  if (abi_path.empty() ||
      !std::filesystem::equivalent(abi_path, lib_path, ec)) {
    HLOG(kWarning,
         "Skipping ChiMod {}: it has no ABI fingerprint of its own (the one "
         "found is in {}), so it was built against an older runtime. "
         "Rebuild it or remove it (CLIO_CHIMOD_ABI_CHECK=0 loads it anyway).",
         lib_path, abi_path);
    return false;
  }
  const char *mod_abi = abi_func();
  if (mod_abi == nullptr ||
      std::strcmp(mod_abi, CLIO_RUNTIME_ABI_FINGERPRINT) != 0) {
    HLOG(kWarning,
         "Skipping ChiMod {}: ABI fingerprint '{}' does not match the "
         "runtime's '{}' (stale build?). Rebuild it or remove it "
         "(CLIO_CHIMOD_ABI_CHECK=0 loads it anyway).",
         lib_path, mod_abi ? mod_abi : "", CLIO_RUNTIME_ABI_FINGERPRINT);
    return false;
  }
  return true;
}

ClientModInfo *ModuleManager::ClientLoadModule(const std::string &pool,
                                               PoolId *pool_id) {
  auto *admin = CLIO_ADMIN;
  if (admin == nullptr) {
    HLOG(kError, "ClientLoadModule: no admin client (runtime not initialized)");
    return nullptr;
  }
  auto fut = admin->AsyncGetPoolModule(PoolQuery::Local(), pool);
  fut.Wait();
  if (fut->GetReturnCode() != 0) {
    HLOG(kError,
         "ClientLoadModule: pool '{}' has no loadable client library (rc={}, "
         "module '{}')", pool, fut->GetReturnCode(), fut->chimod_name_.str());
    return nullptr;
  }
  if (pool_id != nullptr) *pool_id = fut->found_pool_id_;
  const std::string lib_path = fut->client_lib_path_.str();

  std::lock_guard<std::mutex> g(client_mods_mu_);
  auto it = client_mods_.find(lib_path);
  if (it != client_mods_.end()) return it->second.get();

  auto mod = std::make_unique<ClientModInfo>();
  mod->name = fut->chimod_name_.str();
  mod->lib_path = lib_path;
  mod->lib.Load(lib_path);
  if (mod->lib.IsNull()) {
    HLOG(kError, "ClientLoadModule: cannot load {}: {}", lib_path,
         mod->lib.GetError());
    return nullptr;
  }
  // dlsym on a handle also searches the library's dependencies: accept only
  // entry points defined in this very file (see IsAbiCompatible).
  auto own = [&](void *sym) {
    if (sym == nullptr) return false;
    std::error_code ec;
    const std::string at = ctp::SystemInfo::GetModulePathFor(sym);
    return !at.empty() && std::filesystem::equivalent(at, lib_path, ec);
  };
  void *alloc = mod->lib.GetSymbol("alloc_chimod_client");
  void *destroy = mod->lib.GetSymbol("destroy_chimod_client");
  void *abi = mod->lib.GetSymbol("get_chimod_client_abi");
  if (!own(alloc) || !own(destroy) || !own(abi)) {
    HLOG(kError,
         "ClientLoadModule: {} does not export its own client entry points "
         "(CLIO_CLIENT_CC)", lib_path);
    return nullptr;
  }
  const char *check = std::getenv("CLIO_CHIMOD_ABI_CHECK");
  const char *mod_abi = reinterpret_cast<get_chimod_client_abi_t>(abi)();
  if (!(check != nullptr && std::strcmp(check, "0") == 0) &&
      (mod_abi == nullptr ||
       std::strcmp(mod_abi, CLIO_RUNTIME_ABI_FINGERPRINT) != 0)) {
    HLOG(kError,
         "ClientLoadModule: {} ABI fingerprint '{}' does not match '{}' "
         "(stale build?)", lib_path, mod_abi ? mod_abi : "",
         CLIO_RUNTIME_ABI_FINGERPRINT);
    return nullptr;
  }
  mod->alloc_func = reinterpret_cast<alloc_chimod_client_t>(alloc);
  mod->destroy_func = reinterpret_cast<destroy_chimod_client_t>(destroy);
  HLOG(kDebug, "ClientLoadModule: pool '{}' -> {} ({})", pool, mod->name,
       lib_path);
  ClientModInfo *out = mod.get();
  client_mods_.emplace(lib_path, std::move(mod));
  return out;
}

std::string ModuleManager::FindPool(const std::string &what) {
  auto *admin = CLIO_ADMIN;
  if (admin == nullptr) {
    HLOG(kError,
         "FindPool: no admin client (runtime not initialized)");
    return std::string();
  }
  auto fut = admin->AsyncGetPoolModule(PoolQuery::Local(), std::string(),
                                       what);
  fut.Wait();
  if (fut->match_count_ != 1) {
    HLOG(kError,
         "FindPool: {} composed pools match '{}' ({}); a match is a pool "
         "whose module implements it, or a module or pool of that name",
         fut->match_count_, what,
         fut->match_names_.str());
    return std::string();
  }
  return fut->found_pool_id_.ToString();
}

}  // namespace clio::run
