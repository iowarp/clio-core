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
 * Pool manager implementation
 */

#include "clio_runtime/pool_manager.h"

#include "clio_runtime/admin/admin_tasks.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/container.h"
#include "clio_runtime/module_manager.h"
#include "clio_runtime/task.h"
#include "clio_runtime/task_stat_model.h"
#include "clio_runtime/viz/viz_server.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

// Global pointer variable definition for Pool manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_CC(clio::run::PoolManager, g_pool_manager);

namespace clio::run {

// Convenience aliases for the pool_metadata_ reader/writer lock (issue #572).
// Readers (lookups) take the shared lock; structural and PoolInfo mutators take
// the exclusive lock.
using PoolMetaReadLock = std::shared_lock<std::shared_mutex>;
using PoolMetaWriteLock = std::unique_lock<std::shared_mutex>;

// Constructor and destructor removed - handled by CTP singleton pattern

bool PoolManager::ServerInit() {
  if (is_initialized_) {
    return true;
  }

  // Initialize pool metadata
  {
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    pool_metadata_.clear();
  }

  is_initialized_ = true;
  // Log the instance address so a later "container not found" miss can be told
  // apart: same address as the miss => access-before-init ordering; different
  // address => this manager is duplicated per module (issue #923).
  HLOG(kInfo, "PoolManager::ServerInit: instance={}",
       static_cast<const void *>(this));

  // Create the admin chimod pool (kAdminPoolId = 1)
  // This is required for flush operations and other admin tasks
  PoolId admin_pool_id;

  // Create proper admin task and RunContext for pool creation
  auto* ipc_manager = CLIO_IPC;
  if (!ipc_manager) {
    HLOG(kError, "PoolManager: IPC manager not available during ServerInit");
    return false;
  }

  auto admin_task = ipc_manager->NewTask<clio::run::admin::CreateTask>(
      CreateTaskId(),
      kAdminPoolId,  // Use admin pool for admin container creation
      PoolQuery::Local(), "clio_admin", "admin", kAdminPoolId,
      nullptr);  // No client for internal admin pool creation

  // CreatePool is now a coroutine - we need to run it to completion
  // For admin pool creation during ServerInit, the coroutine won't yield
  // (admin Create doesn't co_await anything), so we can run it synchronously
  TaskResume task_resume = CreatePool(admin_task.Cast<Task>());
  auto handle = task_resume.release();
  if (handle) {
    // Run the coroutine to completion
    handle.resume();
    // For admin Create, it should complete immediately (no yields)
    if (!handle.done()) {
      HLOG(kError, "PoolManager: Admin pool creation coroutine didn't complete");
      handle.destroy();
      return false;
    }
    handle.destroy();
  }

  // Check if pool creation succeeded by examining the task return code
  if (admin_task->GetReturnCode() != 0) {
    // Cleanup the task we created
    HLOG(kError,
         "PoolManager: Failed to create admin chimod pool during ServerInit");
    return false;
  }

  // Get the pool ID from the updated task
  admin_pool_id = admin_task->new_pool_id_;

  // Cleanup the task after successful pool creation

  HLOG(kInfo,
       "PoolManager: Admin chimod pool created successfully with PoolId {}",
       admin_pool_id);
  return true;
}

void PoolManager::DestroyAllContainers() {
  if (!is_initialized_) {
    return;
  }
  auto *module_manager = CLIO_MODULE_MANAGER;
  if (!module_manager) {
    return;
  }
  // Delete every container via its ChiMod's destroy_func, running ~Runtime() so
  // the module frees its own runtime-heap data: CTE's metadata maps (members),
  // bdev's RAM pages + file descriptors (~Runtime / CleanupWorkerIOContexts),
  // and the container object itself. Without this the container state leaks
  // until process exit — the leaks papered over by CI/lsan_suppressions.txt
  // (new_chimod, Container::Init, the CTE/bdev module allocations, etc.).
  //
  // This runs the C++ destructor only. It does NOT invoke the ChiMod Destroy
  // *task method* (e.g. CTE's explicit WAL flush + map clear): that is a
  // coroutine and must be executed by a worker with a fully-initialized
  // RunContext — driving it inline during finalize jumps through uninitialized
  // coroutine continuation state and crashes. Running the Destroy method on
  // shutdown (route it through the workers before StopWorkers) is tracked as a
  // follow-up in #563.
  // Persist what each container learned before the containers are deleted.
  // This is the only unconditional save; the periodic flush is best-effort.
  FlushModels(/*force=*/true);

  PoolMetaWriteLock lock(pool_metadata_mutex_);  // #572 locking discipline
  size_t destroyed = 0;
  for (auto &pair : pool_metadata_) {
    PoolInfo &info = pair.second;
    for (auto &cpair : info.containers_) {
      if (ContainerHold c = cpair.second.get()) {
        c.Destroy(info.chimod_name_);
        ++destroyed;
      }
    }
    // The static container is NOT in containers_ (issue #956), so it needs its
    // own Destroy or it leaks until process exit.
    if (ContainerHold sc = info.static_container_.get()) {
      sc.Destroy(info.chimod_name_);
      ++destroyed;
    }
    info.containers_.clear();
    info.static_container_ = DynamicContainer();
    info.local_container_ = DynamicContainer();
  }
  // Containers of pools destroyed earlier (see UnregisterAllContainers). Each
  // was retired once, when its pool's handles were dropped, so none is also in
  // a live pool's maps above.
  for (auto &r : retired_containers_) {
    if (ContainerHold c = r.second.get()) {
      c.Destroy(r.first);
      ++destroyed;
    }
  }
  retired_containers_.clear();
  if (destroyed > 0) {
    HLOG(kInfo, "PoolManager: Destroyed {} container(s) on shutdown", destroyed);
  }
}

void PoolManager::Finalize() {
  if (!is_initialized_) {
    return;
  }

  // Clear all containers in each PoolInfo, then clear metadata. Container
  // objects are deleted earlier by DestroyAllContainers() (while ChiMod
  // libraries are still loaded), so by the time Finalize() runs the maps may
  // already be empty; this is a metadata-only clear under the #572 write lock.
  {
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    for (auto &pair : pool_metadata_) {
      pair.second.containers_.clear();
      pair.second.static_container_ = DynamicContainer();
      pair.second.local_container_ = DynamicContainer();
    }
    pool_metadata_.clear();
  }

  is_initialized_ = false;
}

bool PoolManager::RegisterContainer(PoolId pool_id, ContainerId container_id,
                                     DynamicContainer container) {
  if (!is_initialized_ || !container) {
    return false;
  }

  // Make sure the pool's static (stateless) container exists so routing can
  // find it. Done outside the write lock because it constructs a container.
  EnsureStaticContainer(pool_id);

  // Restore what a previous run of THIS container learned on this node (issue
  // #994: the model is per container, so each one reads its own file). Done
  // BEFORE the container is published: once it is in containers_ a worker can
  // route a task to it, and a restore landing after that task's EndTask would
  // overwrite fresh learning. Outside the lock: this reads a file.
  std::string chimod_name;
  std::string pool_name;
  {
    PoolMetaReadLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it == pool_metadata_.end()) {
      return false;
    }
    chimod_name = it->second.chimod_name_;
    pool_name = it->second.pool_name_;
  }
  RestoreModel(chimod_name, pool_name, container);

  {
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it == pool_metadata_.end()) {
      return false;
    }

    PoolInfo &info = it->second;
    // Publish the (already-built) DynamicContainer handle. Copies are by value, so
    // any handle already cached in a RunContext keeps pointing at the same
    // ModuleManager-owned container. Store is serialized by pool_metadata_mutex_.
    info.containers_[container_id] = container;

    if (!info.local_container_.IsValid()) {
      info.local_container_ = info.containers_[container_id];
    }
  }
  ForgetMissingPool(pool_id);

  // Let the ChiMod publish its web-dashboard assets and routes (issue #990).
  // Outside the metadata lock: a RegisterViz() override is module code that may
  // read pool metadata itself, and holding a write lock across it would
  // deadlock. Registration is idempotent, so being called once per container is
  // fine.
  if (auto *viz = CLIO_VIZ) {
    viz->OnContainerRegistered(chimod_name, *container.get());
  }

  return true;
}

DynamicContainer PoolManager::EnsureStaticContainer(PoolId pool_id) {
  if (!is_initialized_) {
    return DynamicContainer();
  }

  std::string chimod_name;
  std::string pool_name;
  {
    PoolMetaReadLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it == pool_metadata_.end()) {
      return DynamicContainer();
    }
    if (it->second.static_container_.IsValid()) {
      return it->second.static_container_;  // common case: already built
    }
    chimod_name = it->second.chimod_name_;
    pool_name = it->second.pool_name_;
  }

  // Build outside the lock: constructing a container calls into the
  // ModuleManager's dlopen'd factory, which does not belong under the pool
  // metadata write lock that the task-routing hot path takes for reading.
  DynamicContainer static_container(chimod_name, pool_id, pool_name);
  if (!static_container) {
    HLOG(kError,
         "PoolManager: failed to create static container for ChiMod '{}' "
         "(pool '{}')",
         chimod_name, pool_name);
    return DynamicContainer();
  }
  // Init() only wires up the container's identity, client handle and model
  // table (it is the autogenerated ChiMod Init). The module's Create method is
  // deliberately NOT run here: the static container must hold no module state.
  // Its model table is never restored or reinforced either — the learned model
  // is per real container (issue #994).
  static_container.get()->Init(pool_id, pool_name, kStaticContainerId);

  // Install, unless another thread won the race.
  DynamicContainer duplicate;
  {
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it == pool_metadata_.end()) {
      duplicate = static_container;  // pool erased underneath us
      static_container = DynamicContainer();
    } else if (it->second.static_container_.IsValid()) {
      duplicate = static_container;
      static_container = it->second.static_container_;
    } else {
      it->second.static_container_ = static_container;
    }
  }
  if (duplicate.IsValid()) {
    duplicate.get().Destroy(chimod_name);
  }
  return static_container;
}

bool PoolManager::UnregisterContainer(PoolId pool_id, ContainerId container_id) {
  if (!is_initialized_) {
    return false;
  }

  // The model lives on the container being removed (issue #994), so persist it
  // first or its learning goes with it. Outside the write lock: file I/O.
  {
    DynamicContainer leaving;
    std::string chimod_name;
    std::string pool_name;
    {
      PoolMetaReadLock lock(pool_metadata_mutex_);
      auto it = pool_metadata_.find(pool_id);
      if (it != pool_metadata_.end()) {
        auto cit = it->second.containers_.find(container_id);
        if (cit != it->second.containers_.end()) {
          leaving = cit->second;
          chimod_name = it->second.chimod_name_;
          pool_name = it->second.pool_name_;
        }
      }
    }
    if (leaving.IsValid()) {
      SaveModel(chimod_name, pool_name, leaving, /*force=*/true);
    }
  }

  PoolMetaWriteLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return false;
  }

  PoolInfo &info = it->second;
  auto cit = info.containers_.find(container_id);
  if (cit == info.containers_.end()) {
    return false;
  }

  ContainerHold removed = cit->second.get();
  info.containers_.erase(cit);

  // static_container_ is never modified after pool creation — it is a
  // persistent reference used for stateless operations (task deserialization).
  if (info.local_container_.get() == removed) {
    info.RecalculateLocalContainer();
  }

  return true;
}

void PoolManager::UnregisterAllContainers(PoolId pool_id) {
  if (!is_initialized_) {
    return;
  }

  // Persist every container's model before the handles are dropped, so a pool
  // that is destroyed and later re-created starts from what each container had
  // learned. Done outside the write lock (it writes files), on handle copies.
  {
    std::vector<DynamicContainer> containers;
    std::string chimod_name;
    std::string pool_name;
    {
      PoolMetaReadLock lock(pool_metadata_mutex_);
      auto it = pool_metadata_.find(pool_id);
      if (it != pool_metadata_.end()) {
        chimod_name = it->second.chimod_name_;
        pool_name = it->second.pool_name_;
        containers.reserve(it->second.containers_.size());
        for (const auto &cpair : it->second.containers_) {
          containers.push_back(cpair.second);
        }
      }
    }
    for (const auto &c : containers) {
      SaveModel(chimod_name, pool_name, c, /*force=*/true);
    }
  }

  PoolMetaWriteLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return;
  }

  // Retire the pool's containers instead of just dropping the handles: nothing
  // else owns them, so dropping them leaked every destroyed pool's real and
  // static containers (the intermittent cte_cli_cache_unplug LSan failure --
  // intermittent only because a stale handle copy sometimes kept them
  // reachable). They cannot be deleted here, since other workers may still
  // hold cached handles; DestroyAllContainers() deletes them after the
  // workers stop. local_container_ is one of containers_, so it is not added.
  PoolInfo &info = it->second;
  for (auto &cpair : info.containers_) {
    if (cpair.second.IsValid()) {
      retired_containers_.emplace_back(info.chimod_name_, cpair.second);
    }
  }
  if (info.static_container_.IsValid()) {
    retired_containers_.emplace_back(info.chimod_name_, info.static_container_);
  }
  info.containers_.clear();
  info.static_container_ = DynamicContainer();
  info.local_container_ = DynamicContainer();
}

template <typename Pick>
DynamicContainer PoolManager::PickFromServingPool(PoolId pool_id,
                                                  Pick pick) const {
  {
    PoolMetaReadLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it != pool_metadata_.end()) {
      return pick(it->second);
    }
  }
  // Pool has no metadata here: it may have been unplugged. Serve from its
  // successor so tasks still addressed to it resolve (see RedirectOf).
  PoolId successor = RedirectOf(pool_id);
  if (successor.IsNull()) {
    return DynamicContainer();
  }
  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(successor);
  return it != pool_metadata_.end() ? pick(it->second) : DynamicContainer();
}

PoolId PoolManager::RedirectOf(PoolId pool_id) const {
  if (!has_redirects_.load(std::memory_order_relaxed)) {
    return PoolId::GetNull();
  }
  std::shared_lock<std::shared_mutex> lk(redirects_mu_);
  PoolId result = PoolId::GetNull();
  PoolId current = pool_id;
  for (size_t hop = 0; hop < kMaxRedirectHops; ++hop) {
    auto it = redirects_.find(current);
    if (it == redirects_.end()) {
      break;
    }
    result = it->second;
    current = result;
  }
  return result;
}

void PoolManager::InstallRedirect(PoolId from, PoolId to) {
  if (from == to) {
    return;
  }
  std::unique_lock<std::shared_mutex> lk(redirects_mu_);
  redirects_[from] = to;
  has_redirects_.store(true, std::memory_order_release);
}

void PoolManager::ClearRedirect(PoolId pool_id) {
  std::unique_lock<std::shared_mutex> lk(redirects_mu_);
  redirects_.erase(pool_id);
  if (redirects_.empty()) {
    has_redirects_.store(false, std::memory_order_release);
  }
}

DynamicContainer PoolManager::GetContainer(PoolId pool_id,
                                           ContainerId container_id) const {
  if (!is_initialized_) {
    return DynamicContainer();
  }
  return PickFromServingPool(pool_id, [container_id](const PoolInfo &info) {
    if (container_id != kInvalidContainerId) {
      auto cit = info.containers_.find(container_id);
      if (cit != info.containers_.end()) {
        return cit->second;  // copy the handle (shared_ptr refcount bump)
      }
    }
    return info.local_container_;  // copy (may be invalid)
  });
}

DynamicContainer PoolManager::GetContainerRaw(PoolId pool_id,
                                              ContainerId container_id) const {
  if (!is_initialized_) {
    return DynamicContainer();
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return DynamicContainer();
  }

  const PoolInfo &info = it->second;
  auto cit = info.containers_.find(container_id);
  return (cit != info.containers_.end()) ? cit->second : DynamicContainer();
}

DynamicContainer PoolManager::GetStaticContainer(PoolId pool_id) const {
  if (!is_initialized_) {
    return DynamicContainer();
  }
  return PickFromServingPool(pool_id, [](const PoolInfo &info) {
    return info.static_container_;
  });
}

DynamicContainer PoolManager::GetRealOrStaticContainer(PoolId pool_id) const {
  if (!is_initialized_) {
    return DynamicContainer();
  }
  // Prefer the real (local) container if this node hosts one; fall back to the
  // static container otherwise.
  return PickFromServingPool(pool_id, [](const PoolInfo &info) {
    return info.local_container_.IsValid() ? info.local_container_
                                           : info.static_container_;
  });
}

DynamicContainer PoolManager::GetLocalContainer(PoolId pool_id) const {
  if (!is_initialized_) {
    return DynamicContainer();
  }
  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return DynamicContainer();
  }
  return it->second.local_container_;
}

void PoolManager::PlugContainer(PoolId pool_id, ContainerId container_id) {
  DynamicContainer dc = GetContainerRaw(pool_id, container_id);
  ContainerHold container = dc.get();
  if (!container) {
    return;
  }
  container->SetPlugged();
  while (container->GetWorkRemaining() > 0) {
    CTP_THREAD_MODEL->Yield();
  }
}

bool PoolManager::WasDestroyed(PoolId pool_id) const {
  std::lock_guard<std::mutex> lk(destroyed_pools_mu_);
  return destroyed_pools_.count(pool_id) != 0;
}

bool PoolManager::GiveUpOnPool(PoolId pool_id) {
  if (IsPoolCreating(pool_id)) return false;
  auto *config = CLIO_CONFIG_MANAGER;
  const u32 wait_ms = config->GetMissingPoolWaitMs();
  const bool destroyed = WasDestroyed(pool_id);
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lk(missing_pools_mu_);
  auto [it, first] = missing_pools_.try_emplace(pool_id);
  MissingPool &m = it->second;
  // Not asked for in a long time: it gets the full wait again.
  if (first || now - m.last_ > std::chrono::minutes(10)) {
    m.since_ = now;
    m.gave_up_ = false;
    if (!destroyed) {
      HLOG(kWarning, "Pool {} is not on this node; tasks for it wait up to {} "
           "ms (runtime.missing_pool_wait_ms)", pool_id, wait_ms);
    }
  }
  m.last_ = now;
  if (!destroyed && now - m.since_ < std::chrono::milliseconds(wait_ms)) {
    return false;
  }
  if (!m.gave_up_) {
    m.gave_up_ = true;
    HLOG(kError, "Pool {} {}; its tasks fail until it is created", pool_id,
         destroyed ? "was destroyed on this node"
                   : "did not appear on this node in time");
  }
  return true;
}

void PoolManager::ForgetMissingPool(PoolId pool_id) {
  std::lock_guard<std::mutex> lk(missing_pools_mu_);
  if (missing_pools_.erase(pool_id) != 0) {
    HLOG(kInfo, "Pool {} is on this node now; tasks waiting for it go on",
         pool_id);
  }
}

bool PoolManager::HasPool(PoolId pool_id) const {
  if (!is_initialized_) {
    return false;
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  return pool_metadata_.find(pool_id) != pool_metadata_.end();
}

bool PoolManager::HasContainer(PoolId pool_id, ContainerId container_id) const {
  if (!is_initialized_) {
    return false;
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return false;
  }

  return it->second.containers_.find(container_id) != it->second.containers_.end();
}

PoolId PoolManager::FindPoolByName(const std::string& pool_name) const {
  if (!is_initialized_) {
    return PoolId::GetNull();
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  // Iterate through pool metadata to find matching pool_name (globally unique)
  for (const auto& pair : pool_metadata_) {
    const PoolInfo& pool_info = pair.second;
    if (pool_info.pool_name_ == pool_name) {
      return pair.first;  // Return the PoolId
    }
  }

  return PoolId::GetNull();  // Not found
}

size_t PoolManager::GetPoolCount() const {
  if (!is_initialized_) {
    return 0;
  }
  PoolMetaReadLock lock(pool_metadata_mutex_);
  return pool_metadata_.size();
}

std::vector<PoolId> PoolManager::GetAllPoolIds() const {
  std::vector<PoolId> pool_ids;
  if (!is_initialized_) {
    return pool_ids;
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  pool_ids.reserve(pool_metadata_.size());
  for (const auto& pair : pool_metadata_) {
    pool_ids.push_back(pair.first);
  }
  return pool_ids;
}

std::vector<DynamicContainer> PoolManager::GetLocalContainers(
    PoolId pool_id) const {
  std::vector<DynamicContainer> containers;
  if (!is_initialized_) {
    return containers;
  }

  std::vector<std::pair<ContainerId, DynamicContainer>> entries;
  {
    PoolMetaReadLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it == pool_metadata_.end()) {
      return containers;
    }
    entries.reserve(it->second.containers_.size());
    for (const auto &cpair : it->second.containers_) {
      if (cpair.second.IsValid()) {
        entries.emplace_back(cpair.first, cpair.second);
      }
    }
  }
  // Deterministic order for reporting (unordered_map iteration is not).
  std::sort(entries.begin(), entries.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  containers.reserve(entries.size());
  for (auto &e : entries) {
    containers.push_back(e.second);
  }
  return containers;
}

bool PoolManager::IsInitialized() const { return is_initialized_; }

bool PoolManager::DestroyLocalPool(PoolId pool_id) {
  if (!is_initialized_) {
    HLOG(kError, "PoolManager: Not initialized for pool destruction");
    return false;
  }

  // Check if pool exists
  if (!HasPool(pool_id)) {
    HLOG(kError, "PoolManager: Pool {} not found on this node", pool_id);
    return false;
  }

  try {
    // Unregister all containers for this pool
    UnregisterAllContainers(pool_id);

    HLOG(kInfo, "PoolManager: Destroyed local pool {}", pool_id);
    return true;

  } catch (const std::exception& e) {
    HLOG(kError, "PoolManager: Exception during local pool destruction: {}",
         e.what());
    return false;
  }
}

PoolId PoolManager::GeneratePoolId() {
  if (!is_initialized_) {
    return PoolId::GetNull();
  }

  // Use atomic fetch_add to get unique minor number, then construct PoolId
  u32 minor = next_pool_minor_.fetch_add(1);
  auto* ipc_manager = CLIO_IPC;
  u32 major = ipc_manager->GetNodeId();  // Use this node's ID as major number
  return PoolId(major, minor);
}

bool PoolManager::ValidatePoolParams(const std::string& chimod_name,
                                     const std::string& pool_name) {
  if (!is_initialized_) {
    return false;
  }

  // Check for empty or invalid names
  if (chimod_name.empty() || pool_name.empty()) {
    HLOG(kError, "PoolManager: ChiMod name and pool name cannot be empty");
    return false;
  }

  // Check if the ChiMod exists
  auto* module_manager = CLIO_MODULE_MANAGER;
  if (!module_manager) {
    HLOG(kError, "PoolManager: Module manager not available for validation");
    return false;
  }

  auto* chimod = module_manager->GetChiMod(chimod_name);
  if (!chimod) {
    HLOG(kError, "PoolManager: ChiMod '{}' not found", chimod_name);
    return false;
  }

  return true;
}

void PoolManager::InitAddressMap(PoolId pool_id, u32 num_containers) {
  if (!is_initialized_) {
    return;
  }

  PoolMetaWriteLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    return;
  }

  PoolInfo &info = it->second;
  info.address_map_.clear();

  HLOG(kDebug, "=== Address Map for Pool {} ===", pool_id);
  HLOG(kDebug, "Creating address map with {} containers", num_containers);

  // ContainerId == NodeId. This mapping must be globally consistent — every
  // node derives routing from it — so it deliberately does NOT consult
  // liveness (issue #856): a view-dependent map lets two nodes disagree about
  // where a container lives. A container whose node is dead is handled by
  // recovery (which redistributes it) and by forgiving its undeliverable
  // replica at completion, not by quietly moving it here.
  for (u32 container_idx = 0; container_idx < num_containers; ++container_idx) {
    info.address_map_[container_idx] = container_idx;
    HLOG(kDebug, "  Container[{}] -> Node[{}] (pool: {})", container_idx,
         container_idx, pool_id);
  }

  HLOG(kDebug, "=== Address Map Complete ===");
}

bool PoolManager::RegisterRemotePool(PoolId pool_id,
                                     const std::string& pool_name,
                                     const std::string& chimod_name,
                                     const std::string& chimod_params,
                                     u32 num_containers) {
  if (!is_initialized_ || pool_id.IsNull()) {
    return false;
  }
  {
    // Insert-if-absent under the write lock: a pool this node created (or
    // already learned) keeps its metadata and containers untouched.
    // The address map is the same ContainerId == NodeId mapping that
    // InitAddressMap builds for every pool (issue #856).
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    if (pool_metadata_.find(pool_id) == pool_metadata_.end()) {
      PoolInfo info(pool_id, pool_name, chimod_name, chimod_params,
                    num_containers);
      for (u32 c = 0; c < num_containers; ++c) {
        info.address_map_[c] = c;
      }
      pool_metadata_[pool_id] = std::move(info);
      HLOG(kDebug,
           "PoolManager: registered remote pool '{}' {} ({}) for routing",
           pool_name, pool_id, chimod_name);
    }
  }
  return EnsureStaticContainer(pool_id).IsValid();
}

u64 PoolManager::BeginCreate(const std::string &pool_name,
                             const std::string &chimod_name) {
  std::lock_guard<std::mutex> lock(creates_mu_);
  const u64 handle = next_create_++;
  creates_[handle] = {pool_name, chimod_name, std::chrono::steady_clock::now(),
                      PoolId()};
  return handle;
}

void PoolManager::EndCreate(u64 handle) {
  std::lock_guard<std::mutex> lock(creates_mu_);
  auto it = creates_.find(handle);
  if (it == creates_.end()) {
    return;
  }
  if (!it->second.pool_id_.IsNull()) {
    creating_ids_.fetch_sub(1, std::memory_order_release);
  }
  creates_.erase(it);
}

void PoolManager::SetCreatingPoolId(u64 handle, PoolId pool_id) {
  std::lock_guard<std::mutex> lock(creates_mu_);
  auto it = creates_.find(handle);
  if (it != creates_.end() && it->second.pool_id_.IsNull() &&
      !pool_id.IsNull()) {
    it->second.pool_id_ = pool_id;
    creating_ids_.fetch_add(1, std::memory_order_release);
  }
}

bool PoolManager::IsPoolCreating(PoolId pool_id) const {
  // Every client request asks this at ingress; with no create in flight (the
  // steady state) answer without taking the lock.
  if (creating_ids_.load(std::memory_order_acquire) == 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(creates_mu_);
  for (const auto &kv : creates_) {
    if (kv.second.pool_id_ == pool_id) {
      return true;
    }
  }
  return false;
}

bool PoolManager::IsClientAdmissible(PoolId pool_id) const {
  return GetStaticContainer(pool_id).IsValid() && !IsPoolCreating(pool_id);
}

std::string PoolManager::DescribeCreatesInProgress() const {
  std::vector<std::pair<u64, std::string>> parts;
  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(creates_mu_);
    for (const auto &kv : creates_) {
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now - kv.second.start_)
                          .count();
      parts.emplace_back(kv.first, "creating '" + kv.second.pool_name_ +
                                       "' (" + kv.second.chimod_ + ") for " +
                                       std::to_string(ms) + " ms");
    }
  }
  std::sort(parts.begin(), parts.end());
  std::string out;
  for (const auto &p : parts) {
    out += (out.empty() ? "" : "; ") + p.second;
  }
  return out;
}

namespace {
/** Keeps a pool create listed in PoolManager while CreatePool runs (#1180). */
class CreateInProgressGuard {
 public:
  /**
   * @param pm the pool manager
   * @param pool_name the pool being created
   * @param chimod_name its module
   */
  CreateInProgressGuard(PoolManager *pm, const std::string &pool_name,
                        const std::string &chimod_name)
      : pm_(pm), handle_(pm->BeginCreate(pool_name, chimod_name)) {}
  ~CreateInProgressGuard() { pm_->EndCreate(handle_); }
  /**
   * Record the id of the pool being created (issue #1039).
   * @param pool_id the pool's id, once CreatePool has resolved it
   */
  void SetPoolId(PoolId pool_id) { pm_->SetCreatingPoolId(handle_, pool_id); }
  CreateInProgressGuard(const CreateInProgressGuard &) = delete;
  CreateInProgressGuard &operator=(const CreateInProgressGuard &) = delete;

 private:
  PoolManager *pm_;
  u64 handle_;
};
}  // namespace

/**
 * Let an existing pool's local container fill the OUT fields of a
 * get-or-create that found it (Container::FillExistingCreate). Skipped when
 * this node hosts no container of the pool, or when the task names a
 * different ChiMod than the pool runs: the OUT params are typed by the
 * requesting ChiMod, so another module's params would not deserialize.
 * @param pm this node's pool manager
 * @param task the create task
 * @param pool_id the existing pool
 * @param chimod_name the ChiMod the task asked for
 */
static void FillExistingCreateOut(PoolManager *pm, Task *task, PoolId pool_id,
                                  const std::string &chimod_name) {
  const PoolInfo *info = pm->GetPoolInfo(pool_id);
  if (info == nullptr || info->chimod_name_ != chimod_name) {
    return;
  }
  DynamicContainer container = pm->GetLocalContainer(pool_id);
  if (!container) {
    return;
  }
  container.get()->FillExistingCreate(task);
}

/** How often a create waits for another create's container to register. */
static constexpr double kRegisterPollUs = 50.0;

/**
 * Finish a create whose pool exists already. The other create may still be
 * building this node's container: wait for it to be registered, or the caller
 * goes on with the pool's stateless static container (#1832). Create itself
 * may still be running then; it is not waited for, since it may be waiting for
 * this very task (nested creates).
 * @param pm the pool manager
 * @param task the create task; EIO if the other create failed
 * @param pool_id the existing pool
 * @param chimod_name the ChiMod the task asked for
 */
static TaskResume FinishExistingCreate(PoolManager *pm,
                                       clio::run::shared_ptr<Task> &task,
                                       PoolId pool_id,
                                       const std::string &chimod_name) {
  CLIO_TASK_BODY_BEGIN
  // A pool whose container lives elsewhere (migrated) is not being created.
  while (!pm->GetLocalContainer(pool_id) && pm->HasPool(pool_id) &&
         pm->IsPoolCreating(pool_id)) {
    CLIO_CO_AWAIT(clio::run::yield(kRegisterPollUs));
  }
  if (!pm->HasPool(pool_id)) {
    HLOG(kError, "PoolManager: the create of pool {} that this one joined "
         "failed", pool_id);
    task->SetReturnCode(EIO);
    CLIO_CO_RETURN;
  }
  FillExistingCreateOut(pm, task.get(), pool_id, chimod_name);
  HLOG(kInfo, "PoolManager: Pool {} for ChiMod '{}' already exists, returning "
       "existing pool", pool_id, chimod_name);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

TaskResume PoolManager::CreatePool(clio::run::shared_ptr<Task> &task) {
  CLIO_TASK_BODY_BEGIN
  if (!is_initialized_) {
    HLOG(kError, "PoolManager: Not initialized for pool creation");
    CLIO_CO_RETURN;
  }

  // Cast generic Task to the create task's pool-operation fields. Every create
  // task reaching here is SOME BaseCreateTask instantiation -- admin's own,
  // GetOrCreatePoolTask<XConfig>, ComposeTask<XConfig> -- and which one depends
  // on the calling ChiMod, so there is no instantiation to name. They all share
  // CreatePoolFields, which carries exactly the fields this function reads, so
  // the downcast is to that: an ordinary derived-class cast rather than the
  // reinterpret_cast to one arbitrary instantiation this used to do, which was
  // undefined behaviour and which UBSan reported on every test that creates a
  // pool.
  auto* create_task =
      static_cast<clio::run::admin::CreatePoolFields*>(task.get());

  // Debug: Log do_compose_ value after cast
  HLOG(kDebug, "PoolManager::CreatePool: After cast, do_compose_={}, is_admin_={}",
       create_task->do_compose_, create_task->is_admin_);

  // Extract parameters from the task
  const std::string chimod_name = create_task->chimod_name_.str();
  const std::string pool_name = create_task->pool_name_.str();
  const std::string chimod_params = create_task->chimod_params_.str();
  // Listed until this coroutine ends, so a stall report can name the pool.
  CreateInProgressGuard in_progress(this, pool_name, chimod_name);

  // Set num_containers equal to number of nodes in the cluster
  auto* ipc_manager = CLIO_IPC;
  std::vector<Host> all_hosts = ipc_manager->GetAllHosts();
  // Pool geometry MUST be identical on every node (issue #856). Sizing this to
  // the live cluster instead was tried and reverted: CreatePool runs on every
  // node handling the broadcast, so each computed its own count from its own
  // transient liveness view — a restarted node built the pool with 4
  // containers while the survivors built it with 3, i.e. a split-brain layout.
  // The hostfile size is the same everywhere, so it stays the source of truth;
  // an undeliverable replica for a dead node is forgiven at completion instead
  // (BaseCreateTask::PostWait).
  const u32 num_containers = static_cast<u32>(all_hosts.size());

  HLOG(kInfo,
       "PoolManager: Creating pool '{}' with {} containers (one per node)",
       pool_name, num_containers);

  // Make was_created a local variable
  bool was_created;

  // Validate pool parameters.
  //
  // EVERY failure below must set a return code. Without one the task completes
  // with 0, and 0 means success to the compose driver -- which then logs
  // "Successfully created pool" for a pool that does not exist. A ChiMod whose
  // .so fails to dlopen took exactly that path: the pool was silently absent,
  // every blob bypassed the module, and the only symptom was a stored size of
  // zero much later.
  if (!ValidatePoolParams(chimod_name, pool_name)) {
    task->SetReturnCode(EINVAL);
    CLIO_CO_RETURN;
  }

  // Check if pool already exists by name (get-or-create semantics)
  PoolId existing_pool_id = FindPoolByName(pool_name);
  if (!existing_pool_id.IsNull()) {
    // Pool with this name already exists, update task with existing pool ID
    create_task->new_pool_id_ = existing_pool_id;
    was_created = false;
    CLIO_CO_AWAIT(
        FinishExistingCreate(this, task, existing_pool_id, chimod_name));
    CLIO_CO_RETURN;
  }

  // Get the target pool ID from the task
  PoolId target_pool_id = create_task->new_pool_id_;

  // CRITICAL: Reject null pool IDs - users must provide explicit pool IDs
  if (target_pool_id.IsNull()) {
    HLOG(kError,
         "PoolManager: Cannot create pool with null PoolId. Users must provide "
         "explicit pool ID.");
    task->SetReturnCode(EINVAL);
    CLIO_CO_RETURN;
  }

  // Check if pool already exists by ID (should not happen with proper
  // generation, but safety check)
  if (HasPool(target_pool_id)) {
    // Pool already exists by ID, task already has correct new_pool_id_
    was_created = false;
    CLIO_CO_AWAIT(
        FinishExistingCreate(this, task, target_pool_id, chimod_name));
    CLIO_CO_RETURN;
  }

  // From here until this coroutine ends, client requests for this pool are
  // held at ingress rather than run against a half-created pool (#1039).
  in_progress.SetPoolId(target_pool_id);

  // Create pool metadata
  PoolInfo pool_info(target_pool_id, pool_name, chimod_name, chimod_params,
                     num_containers);

  // Store pool metadata first so InitAddressMap can find it. The checks above
  // are not atomic with this: another create of the pool may have come first.
  existing_pool_id = ClaimPool(target_pool_id, pool_info);
  if (!existing_pool_id.IsNull()) {
    create_task->new_pool_id_ = existing_pool_id;
    CLIO_CO_AWAIT(
        FinishExistingCreate(this, task, existing_pool_id, chimod_name));
    CLIO_CO_RETURN;
  }
  {
    // Re-created under a destroyed id: its periodic tasks are live again.
    std::lock_guard<std::mutex> lk(destroyed_pools_mu_);
    destroyed_pools_.erase(target_pool_id);
  }
  // A live pool no longer forwards to its former successor.
  ClearRedirect(target_pool_id);

  // Initialize address map for the pool (ContainerId -> NodeId)
  InitAddressMap(target_pool_id, num_containers);

  // Build the pool's static container up front (issue #956). It is created
  // once per pool, at pool-creation time, for the stateless routing APIs. It
  // never runs Create, so it carries no module state, and it owns no learned
  // state either: each real container keeps its own task-stat model, restored
  // by RegisterContainer (issue #994).
  EnsureStaticContainer(target_pool_id);

  // Create local pool with containers (merged from CreateLocalPool)
  // Get module manager to create containers
  auto* module_manager = CLIO_MODULE_MANAGER;
  if (!module_manager) {
    HLOG(kError, "PoolManager: Module manager not available");
    ErasePoolMetadata(target_pool_id);
    task->SetReturnCode(ENODEV);
    CLIO_CO_RETURN;
  }

  DynamicContainer container;
  auto* ipc_manager2 = CLIO_IPC;
  u32 node_id = ipc_manager2->GetNodeId();
  try {
    // Create container in-place via the ModuleManager (DynamicContainer builds
    // its ContainerHold from the chimod/pool identity).
    container = DynamicContainer(chimod_name, target_pool_id, pool_name);
    if (!container) {
      HLOG(kError, "PoolManager: Failed to create container for ChiMod: {}",
           chimod_name);
      ErasePoolMetadata(target_pool_id);
      task->SetReturnCode(ENOENT);
      CLIO_CO_RETURN;
    }

    // node_id already obtained above try block
    HLOG(kInfo,
         "Creating container for pool {} on node {} with container_id={}",
         target_pool_id, node_id, node_id);

    // Check if this is a restart scenario (compose mode with restart flag).
    // The compose PoolConfig also carries optional per-RPC access control
    // (container_visibility / container_rpc_acl), applied after Init below.
    bool is_restart = false;
    clio::run::PoolConfig pool_config;
    if (create_task->do_compose_) {
      pool_config =
          clio::run::Task::Deserialize<clio::run::PoolConfig>(create_task->chimod_params_);
      is_restart = pool_config.restart_;
    } else if (replaying_pools_) {
      is_restart = true;  // re-created from the pool log after a restart
    }

    // Initialize container with pool ID, name, and container ID
    if (is_restart) {
      HLOG(kInfo, "PoolManager: Restart detected for pool {}, calling Restart()", pool_name);
      container.get()->Restart(target_pool_id, pool_name, node_id);
    } else {
      container.get()->Init(target_pool_id, pool_name, node_id);
    }

    // Apply per-RPC access control now that the module's Init has populated the
    // method-name table (via SetMethodNames). Defaults (public, no overrides)
    // make this a no-op for pools that don't opt in.
    container.get()->ConfigureAcl(pool_config.container_visibility_,
                                  pool_config.rpc_acl_);

    HLOG(kInfo,
         "Container initialized with pool ID {}, name {}, and container ID {}",
         target_pool_id, pool_name, container.get()->container_id_);

    // Register the container BEFORE running Create method
    // This allows Create to spawn tasks that can find this container in the map
    if (!RegisterContainer(target_pool_id, node_id, container)) {
      HLOG(kError, "PoolManager: Failed to register container");
      container.get().Destroy(chimod_name);
      ErasePoolMetadata(target_pool_id);
      task->SetReturnCode(EIO);
      CLIO_CO_RETURN;
    }

    // Run create method on container as a coroutine
    // The Create method returns a TaskResume that may yield (co_await) for
    // nested pool creation (e.g., CTE Create calling bdev Create).
    // By using co_await, we properly suspend and resume, allowing the worker
    // to process nested tasks while we wait.
    //
    HLOG(kInfo, "CreatePool: Running Create method for pool {}",
         target_pool_id);
    CLIO_CO_AWAIT(container.get()->Run(0, task));  // Method::kCreate = 0
    HLOG(kInfo, "CreatePool: Create method completed for pool {}",
         target_pool_id);

    if (task->GetReturnCode() != 0) {
      HLOG(kError, "PoolManager: Failed to create container for ChiMod: {}",
           chimod_name);
      // Unregister the container since Create failed
      UnregisterContainer(target_pool_id, node_id);
      container.get().Destroy(chimod_name);
      ErasePoolMetadata(target_pool_id);
      CLIO_CO_RETURN;
    }

    // GPU container allocation removed along with the GPU runtime.
    // ChiMods now have CPU-only handlers; kernels submit tasks via
    // gpu2cpu_queue and the CPU dispatches into the standard
    // clio::run::Container path.

  } catch (const std::exception& e) {
    HLOG(kError, "PoolManager: Exception during pool creation: {}", e.what());
    task->SetReturnCode(EIO);
    if (container) {
      // Unregister if it was registered before the exception
      UnregisterContainer(target_pool_id, node_id);
      container.get().Destroy(chimod_name);
    }
    ErasePoolMetadata(target_pool_id);
    CLIO_CO_RETURN;
  }

  // Set success results
  was_created = true;
  (void)was_created;  // Suppress unused variable warning
  // Durable pools (compose `restart: true`, or an API create from a client
  // with SetPersistent) go to this node's pool log -- the one restart
  // registry. Re-creations from the log itself are already there.
  if (!create_task->is_admin_ && !replaying_pools_) {
    // From the params captured at entry: chimod_params_ is INOUT, and a
    // module's Create may have rewritten it by now (reading it here as a
    // PoolConfig overran it and threw bad_alloc mid-compose).
    bool durable = create_task->persist_;
    if (create_task->do_compose_) {
      durable = clio::run::Task::Deserialize<clio::run::PoolConfig>(
                    clio::run::priv::string(CLIO_PRIV_ALLOC, chimod_params))
                    .restart_;
    }
    if (durable) {
      LogPool(true, PoolLogEntry{target_pool_id, pool_name, chimod_name,
                                 chimod_params, create_task->do_compose_});
    }
  }
  // Note: create_task->new_pool_id_ already contains target_pool_id

  HLOG(kInfo,
       "PoolManager: Created complete pool {} with ChiMod {} ({} containers)",
       target_pool_id, chimod_name, num_containers);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

TaskResume PoolManager::DestroyPool(PoolId pool_id, bool keep_in_pool_log,
                                    PoolId successor) {
  CLIO_TASK_BODY_BEGIN
  if (!is_initialized_) {
    HLOG(kError, "PoolManager: Not initialized for pool destruction");
    CLIO_CO_RETURN;
  }

  // Check if pool exists in metadata
  if (!HasPool(pool_id)) {
    HLOG(kError, "PoolManager: Pool {} metadata not found", pool_id);
    CLIO_CO_RETURN;
  }

  // Destroy local pool components
  if (!DestroyLocalPool(pool_id)) {
    HLOG(kError,
         "PoolManager: Failed to destroy local pool components for pool {}",
         pool_id);
    CLIO_CO_RETURN;
  }

  // Leave the redirect before the metadata goes, so no lookup sees a gap.
  if (!successor.IsNull()) {
    InstallRedirect(pool_id, successor);
    HLOG(kInfo, "PoolManager: pool {} unplugged; redirecting to {}", pool_id,
         successor);
  }
  // Remove pool metadata
  ErasePoolMetadata(pool_id);
  if (!keep_in_pool_log) {
    LogPool(false, PoolLogEntry{pool_id, "", "", "", false});
  }
  {
    std::lock_guard<std::mutex> lk(destroyed_pools_mu_);
    destroyed_pools_.insert(pool_id);
  }

  HLOG(kInfo, "PoolManager: Destroyed complete pool {}", pool_id);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

const PoolInfo* PoolManager::GetPoolInfo(PoolId pool_id) const {
  if (!is_initialized_) {
    return nullptr;
  }

  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  return (it != pool_metadata_.end()) ? &it->second : nullptr;
}

void PoolManager::UpdatePoolMetadata(PoolId pool_id, const PoolInfo& info) {
  if (!is_initialized_) {
    return;
  }

  PoolMetaWriteLock lock(pool_metadata_mutex_);
  pool_metadata_[pool_id] = info;
}

PoolId PoolManager::ClaimPool(PoolId pool_id, const PoolInfo &info) {
  PoolMetaWriteLock lock(pool_metadata_mutex_);
  for (const auto &kv : pool_metadata_) {
    if (kv.first == pool_id || kv.second.pool_name_ == info.pool_name_) {
      return kv.first;
    }
  }
  pool_metadata_.emplace(pool_id, info);
  return PoolId::GetNull();
}

void PoolManager::ErasePoolMetadata(PoolId pool_id) {
  // The static container is created by EnsureStaticContainer and lives outside
  // containers_, so the CreatePool error paths that erase a half-built pool
  // would otherwise leak it (and its model tables).
  DynamicContainer static_container;
  std::string chimod_name;
  {
    PoolMetaWriteLock lock(pool_metadata_mutex_);
    auto it = pool_metadata_.find(pool_id);
    if (it != pool_metadata_.end()) {
      static_container = it->second.static_container_;
      chimod_name = it->second.chimod_name_;
    }
    pool_metadata_.erase(pool_id);
  }
  if (ContainerHold sc = static_container.get()) {
    sc.Destroy(chimod_name);
  }
}

//=============================================================================
// Task-stat model persistence (issues #956, #994)
//=============================================================================

/** How often FlushModels() is allowed to write, in seconds. The admin
 *  SystemMonitor calls it at 1 Hz; the models change slowly (an EMA over task
 *  completions) and there is one small file per pool, so a rewrite per second
 *  is pure I/O for no analytical gain. A crash therefore costs at most this
 *  much learning. */
static constexpr double kModelFlushIntervalSec = 30.0;

void PoolManager::RestoreModel(const std::string &chimod_name,
                               const std::string &pool_name,
                               const DynamicContainer &container) {
  ContainerHold c = container.get();
  if (c == nullptr) {
    return;
  }
  auto *ipc_manager = CLIO_IPC;
  u32 node_id = ipc_manager ? ipc_manager->GetNodeId() : 0;
  const std::string path =
      TaskStatModelPath(chimod_name, pool_name, node_id, c->container_id_);
  TaskStatModelSnapshot snapshot;
  if (!snapshot.Load(path)) {
    return;  // first run for this container on this node
  }
  size_t restored = c->ImportModel(snapshot);
  HLOG(kInfo,
       "PoolManager: restored {} method weight(s) for pool '{}' container {} "
       "from {}",
       restored, pool_name, c->container_id_, path);
}

void PoolManager::SaveModel(const std::string &chimod_name,
                            const std::string &pool_name,
                            const DynamicContainer &container, bool force) {
  ContainerHold c = container.get();
  if (c == nullptr) {
    return;
  }
  if (!force && !c->IsModelDirty()) {
    return;
  }
  auto *ipc_manager = CLIO_IPC;
  u32 node_id = ipc_manager ? ipc_manager->GetNodeId() : 0;
  const std::string path =
      TaskStatModelPath(chimod_name, pool_name, node_id, c->container_id_);
  if (path.empty()) {
    return;
  }
  // One writer at a time, across every path that reaches here: the 1 Hz
  // SystemMonitor flush (on a worker), the force=true flush
  // DestroyAllContainers issues during shutdown, and the direct force=true
  // saves on the container-leave / pool-destroy paths below. They can target
  // the SAME container, and Save() writes "<path>.tmp" and renames it over the
  // real file -- two of them interleaved means one rename lands on a temp file
  // the other is still writing. FlushModels used to take model_flush_mutex_
  // only for its throttle bookkeeping and release it before saving, and the two
  // direct call sites never took it at all, so its "one writer at a time"
  // comment described an exclusion nothing enforced. Held here rather than
  // around the FlushModels loop so it covers those call sites too, and so it is
  // never held while pool_metadata_mutex_ is (no lock-order inversion).
  std::lock_guard<std::mutex> guard(model_flush_mutex_);
  TaskStatModelSnapshot snapshot = c->ExportModel();
  if (snapshot.Empty()) {
    return;  // module never registered method names — nothing to analyze
  }
  snapshot.chimod_name_ = chimod_name;
  if (snapshot.Save(path)) {
    c->ClearModelDirty();
    HLOG(kDebug,
         "PoolManager: saved task-stat model for pool '{}' container {} to {}",
         pool_name, c->container_id_, path);
  }
}

void PoolManager::FlushModels(bool force) {
  if (!is_initialized_) {
    return;
  }

  // No more often than the flush interval. Mutual exclusion between writers is
  // SaveModel's job, not this throttle's -- see the lock there.
  {
    std::lock_guard<std::mutex> guard(model_flush_mutex_);
    auto now = std::chrono::steady_clock::now();
    if (!force) {
      if (last_model_flush_.time_since_epoch().count() != 0 &&
          std::chrono::duration<double>(now - last_model_flush_).count() <
              kModelFlushIntervalSec) {
        return;
      }
    }
    last_model_flush_ = now;
  }

  // Copy the handles out from under the lock: saving does filesystem I/O, and
  // pool_metadata_mutex_ is taken for reading by the task-routing hot path.
  // Every REAL container is saved (issue #994: one model, one file, per
  // container); the static container carries no learned state and is skipped.
  struct ContainerModel {
    std::string chimod_name_;
    std::string pool_name_;
    DynamicContainer container_;
  };
  std::vector<ContainerModel> models;
  {
    PoolMetaReadLock lock(pool_metadata_mutex_);
    models.reserve(pool_metadata_.size());
    for (const auto &pair : pool_metadata_) {
      const PoolInfo &info = pair.second;
      for (const auto &cpair : info.containers_) {
        if (!cpair.second.IsValid()) {
          continue;
        }
        models.push_back(ContainerModel{info.chimod_name_, info.pool_name_,
                                        cpair.second});
      }
    }
  }

  for (const auto &m : models) {
    SaveModel(m.chimod_name_, m.pool_name_, m.container_, force);
  }
}

u32 PoolManager::GetContainerNodeId(PoolId pool_id,
                                    ContainerId container_id) const {
  if (!is_initialized_) {
    HLOG(kDebug, "GetContainerNodeId - not initialized, returning 0");
    return 0;  // Default to local node
  }

  // Hold the read lock across the address_map_ lookup. Resolving via a
  // PoolInfo* and reading address_map_ after the lock dropped would race a
  // concurrent UpdateContainerNodeMapping / pool insert (issue #572).
  PoolMetaReadLock lock(pool_metadata_mutex_);
  auto pit = pool_metadata_.find(pool_id);
  if (pit == pool_metadata_.end()) {
    HLOG(kDebug, "GetContainerNodeId - pool not found, returning 0");
    return 0;  // Pool not found, assume local
  }
  const PoolInfo &pool_info = pit->second;

  // Look up node ID from the address map
  auto it = pool_info.address_map_.find(container_id);
  if (it != pool_info.address_map_.end()) {
    return it->second;
  }

  HLOG(kDebug, "GetContainerNodeId - mapping not found, returning 0");
  // Default to local node if mapping not found
  return 0;
}

bool PoolManager::UpdateContainerNodeMapping(PoolId pool_id,
                                              ContainerId container_id,
                                              u32 new_node_id) {
  if (!is_initialized_) {
    HLOG(kError, "PoolManager: Not initialized for mapping update");
    return false;
  }

  PoolMetaWriteLock lock(pool_metadata_mutex_);
  auto it = pool_metadata_.find(pool_id);
  if (it == pool_metadata_.end()) {
    HLOG(kError, "PoolManager: Pool {} not found for mapping update", pool_id);
    return false;
  }

  PoolInfo &pool_info = it->second;
  pool_info.address_map_[container_id] = new_node_id;

  HLOG(kInfo,
       "PoolManager: Updated mapping for pool {} container {} -> node {}",
       pool_id, container_id, new_node_id);
  return true;
}

namespace {
void SyncFileAndDir(const std::string &path);  // defined with the pool log

/** One address-table WAL record, as replay orders them. */
struct AddressTableRecord {
  u64 order_ns;      ///< timestamp, raised to keep each file's append order
  size_t file_rank;  ///< tie-break: the file's position in name order
  size_t seq;        ///< tie-break: the record's position in its file
  PoolId pool_id;
  ContainerId container_id;
  u32 new_node;
};

/**
 * Read one domain_table.* file. A record stamped earlier than the one before
 * it (the wall clock stepped back) is ordered right after it: append order
 * is the truth within a file.
 * @param path the file
 * @param file_rank its position among the WAL files, sorted by name
 * @param out records are appended here
 */
void ReadAddressTableFile(const std::filesystem::path &path, size_t file_rank,
                          std::vector<AddressTableRecord> *out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return;
  u64 floor_ns = 0;
  size_t seq = 0;
  while (ifs.good()) {
    u64 timestamp;
    PoolId pool_id;
    u32 container_id, old_node, new_node;
    ifs.read(reinterpret_cast<char *>(&timestamp), sizeof(timestamp));
    ifs.read(reinterpret_cast<char *>(&pool_id), sizeof(pool_id));
    ifs.read(reinterpret_cast<char *>(&container_id), sizeof(container_id));
    ifs.read(reinterpret_cast<char *>(&old_node), sizeof(old_node));
    ifs.read(reinterpret_cast<char *>(&new_node), sizeof(new_node));
    if (ifs.fail()) break;  // torn tail
    floor_ns = std::max(floor_ns, timestamp);
    out->push_back({floor_ns, file_rank, seq++, pool_id,
                    static_cast<ContainerId>(container_id), new_node});
  }
}
}  // namespace

void PoolManager::WriteAddressTableWAL(PoolId pool_id,
                                        ContainerId container_id,
                                        u32 old_node, u32 new_node) {
  auto *config_manager = CLIO_CONFIG_MANAGER;
  if (!config_manager) {
    HLOG(kError, "PoolManager: ConfigManager not available for WAL write");
    return;
  }

  // Create WAL directory
  std::string wal_dir = config_manager->GetConfDir() + "/wal";
  // With an error_code: an unusable conf_dir must fail this write, not throw
  // a filesystem_error that terminates the process from a worker (#1356).
  std::error_code wal_ec;
  std::filesystem::create_directories(wal_dir, wal_ec);
  if (wal_ec) {
    HLOG(kError, "PoolManager: cannot create WAL directory {}: {}", wal_dir,
         wal_ec.message());
    return;
  }

  // Determine this node's ID for the WAL filename
  auto *ipc_manager = CLIO_IPC;
  u32 node_id = ipc_manager->GetNodeId();

  std::string wal_path = wal_dir + "/domain_table." +
                          std::to_string(pool_id.major_) + "." +
                          std::to_string(pool_id.minor_) + "." +
                          std::to_string(node_id) + ".bin";

  // Append WAL entry: [timestamp:u64][pool_id:PoolId][container_id:u32][old_node:u32][new_node:u32]
  std::ofstream ofs(wal_path, std::ios::binary | std::ios::app);
  if (!ofs.is_open()) {
    HLOG(kError, "PoolManager: Failed to open WAL file: {}", wal_path);
    return;
  }

  auto now = std::chrono::system_clock::now();
  u64 timestamp = static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          now.time_since_epoch())
          .count());

  ofs.write(reinterpret_cast<const char *>(&timestamp), sizeof(timestamp));
  ofs.write(reinterpret_cast<const char *>(&pool_id), sizeof(pool_id));
  ofs.write(reinterpret_cast<const char *>(&container_id),
            sizeof(container_id));
  ofs.write(reinterpret_cast<const char *>(&old_node), sizeof(old_node));
  ofs.write(reinterpret_cast<const char *>(&new_node), sizeof(new_node));
  ofs.flush();
  ofs.close();
  // A remap that a power loss erased would route the container back to the
  // node it moved off (#1193). Remaps are rare: sync each one, as the pool
  // log does.
  SyncFileAndDir(wal_path);

  HLOG(kDebug, "PoolManager: WAL entry written to {}", wal_path);
}

void PoolManager::ReplayAddressTableWAL() {
  auto *config_manager = CLIO_CONFIG_MANAGER;
  if (!config_manager) {
    HLOG(kError, "ReplayAddressTableWAL: ConfigManager not available");
    return;
  }

  std::string wal_dir = config_manager->GetConfDir() + "/wal";

  namespace fs = std::filesystem;
  if (!fs::exists(wal_dir) || !fs::is_directory(wal_dir)) {
    HLOG(kInfo, "ReplayAddressTableWAL: No WAL directory at {}", wal_dir);
    return;
  }

  // Only this WAL's own files: the directory also holds other logs (the
  // pool log, pools.<node>.bin), whose records parsed as mappings here
  // produced garbage pool ids -- and could remap a real pool's containers.
  std::vector<fs::path> files;
  for (const auto &dir_entry : fs::directory_iterator(wal_dir)) {
    if (dir_entry.path().extension() == ".bin" &&
        dir_entry.path().filename().string().rfind("domain_table.", 0) == 0) {
      files.push_back(dir_entry.path());
    }
  }
  std::sort(files.begin(), files.end());

  // Apply in time order, not directory-iteration order: with several files
  // remapping the same container, the result after a restart depended on
  // the order the filesystem listed them (#1193).
  std::vector<AddressTableRecord> records;
  for (size_t i = 0; i < files.size(); ++i) {
    ReadAddressTableFile(files[i], i, &records);
  }
  std::sort(records.begin(), records.end(),
            [](const AddressTableRecord &x, const AddressTableRecord &y) {
              if (x.order_ns != y.order_ns) return x.order_ns < y.order_ns;
              if (x.file_rank != y.file_rank) return x.file_rank < y.file_rank;
              return x.seq < y.seq;
            });
  size_t entries_replayed = 0;
  for (const auto &r : records) {
    // Last writer (in time) wins.
    UpdateContainerNodeMapping(r.pool_id, r.container_id, r.new_node);
    entries_replayed++;
  }

  HLOG(kInfo, "ReplayAddressTableWAL: Replayed {} entries", entries_replayed);
}

// ===========================================================================
// Pool log: the one restart registry for durable pools (compose and API)
// ===========================================================================

namespace {
/** Append a length-prefixed string. */
void PutStr(std::ofstream &o, const std::string &v) {
  const u32 n = static_cast<u32>(v.size());
  o.write(reinterpret_cast<const char *>(&n), sizeof(n));
  o.write(v.data(), n);
}
/** Read a length-prefixed string; false at a torn tail. */
bool GetStr(std::ifstream &i, std::string *v) {
  u32 n = 0;
  if (!i.read(reinterpret_cast<char *>(&n), sizeof(n))) return false;
  if (n > (64u << 20)) return false;  // garbage length: torn record
  v->resize(n);
  return n == 0 || static_cast<bool>(i.read(&(*v)[0], n));
}
/**
 * fsync a file and the directory holding it, so its contents and its name
 * (a create or a rename onto it) survive power loss. Best effort: a failure
 * is logged.
 * @param path the file
 */
void SyncFileAndDir(const std::string &path) {
#ifndef _WIN32
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    if (::fsync(fd) != 0) {
      HLOG(kError, "PoolManager: fsync of {} failed: {}", path,
           std::strerror(errno));
    }
    ::close(fd);
  }
  const std::string dir = std::filesystem::path(path).parent_path().string();
  const int dfd = ::open(dir.empty() ? "." : dir.c_str(),
                         O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dfd >= 0) {
    (void)::fsync(dfd);
    ::close(dfd);
  }
#else
  (void)path;
#endif
}
/** Write one record: [u8 op][u8 compose][PoolId][name][chimod][params]. */
void PutRecord(std::ofstream &o, bool add, const PoolManager::PoolLogEntry &e) {
  const uint8_t op = add ? 1 : 0;
  const uint8_t compose = e.compose ? 1 : 0;
  o.write(reinterpret_cast<const char *>(&op), sizeof(op));
  o.write(reinterpret_cast<const char *>(&compose), sizeof(compose));
  o.write(reinterpret_cast<const char *>(&e.pool_id), sizeof(e.pool_id));
  PutStr(o, e.pool_name);
  PutStr(o, e.chimod_name);
  PutStr(o, e.chimod_params);
}
}  // namespace

void PoolManager::SyncFileAndDirectory(const std::string &path) {
  SyncFileAndDir(path);
}

std::string PoolManager::PoolLogPath() const {
  auto *config_manager = CLIO_CONFIG_MANAGER;
  auto *ipc_manager = CLIO_IPC;
  return config_manager->GetConfDir() + "/wal/pools." +
         std::to_string(ipc_manager->GetNodeId()) + ".bin";
}

void PoolManager::LogPool(bool add, const PoolLogEntry &e) {
  if (CLIO_CONFIG_MANAGER == nullptr) return;
  const std::string path = PoolLogPath();
  std::error_code ec;
  std::filesystem::create_directories(
      std::filesystem::path(path).parent_path(), ec);
  std::ofstream ofs(path, std::ios::binary | std::ios::app);
  if (!ofs.is_open()) {
    HLOG(kError, "PoolManager: cannot open pool log {}; pool {} will not be "
         "re-created after a restart", path, e.pool_id);
    return;
  }
  PutRecord(ofs, add, e);
  ofs.flush();
  ofs.close();
  // Pools change rarely; a pool created just before a power loss must not
  // vanish with its data at the next start.
  SyncFileAndDir(path);
}

std::vector<PoolManager::PoolLogEntry> PoolManager::ReadPoolLogFile(
    const std::string &path) {
  std::vector<PoolLogEntry> live;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return live;
  while (true) {
    uint8_t op = 0, compose = 0;
    PoolLogEntry e;
    if (!ifs.read(reinterpret_cast<char *>(&op), sizeof(op))) break;
    if (!ifs.read(reinterpret_cast<char *>(&compose), sizeof(compose)) ||
        !ifs.read(reinterpret_cast<char *>(&e.pool_id), sizeof(e.pool_id)) ||
        !GetStr(ifs, &e.pool_name) || !GetStr(ifs, &e.chimod_name) ||
        !GetStr(ifs, &e.chimod_params)) {
      break;  // torn tail from a crash mid-append
    }
    e.compose = compose != 0;
    auto it = std::find_if(live.begin(), live.end(),
                           [&](const PoolLogEntry &x) {
                             return x.pool_id == e.pool_id;
                           });
    if (it != live.end()) live.erase(it);
    if (op == 1) live.push_back(std::move(e));
  }
  return live;
}

std::vector<PoolManager::PoolLogEntry> PoolManager::LoadPoolLog() {
  if (CLIO_CONFIG_MANAGER == nullptr) return {};
  const std::string path = PoolLogPath();
  std::vector<PoolLogEntry> live = ReadPoolLogFile(path);
  if (!std::filesystem::exists(path)) return live;
  const std::string tmp = path + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    for (const auto &e : live) PutRecord(ofs, true, e);
  }
  // The compacted copy must be on disk before it replaces the log: renamed
  // over it unsynced, a power loss could leave an empty log (every pool
  // forgotten).
  SyncFileAndDir(tmp);
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (!ec) SyncFileAndDir(path);
  return live;
}

void PoolManager::ClearPoolLog() {
  auto *config_manager = CLIO_CONFIG_MANAGER;
  if (config_manager == nullptr) return;
  std::error_code ec;
  std::filesystem::remove(PoolLogPath(), ec);
  // This node's address-table WAL too (domain_table.<pool>.<node>.bin): a
  // fresh start begins a new cluster lifetime, and a later recovering start
  // must not remap containers from the previous one.
  auto *ipc_manager = CLIO_IPC;
  if (ipc_manager == nullptr) return;
  const std::string suffix =
      "." + std::to_string(ipc_manager->GetNodeId()) + ".bin";
  const std::filesystem::path wal_dir = config_manager->GetConfDir() + "/wal";
  for (const auto &ent : std::filesystem::directory_iterator(wal_dir, ec)) {
    const std::string name = ent.path().filename().string();
    if (name.rfind("domain_table.", 0) == 0 && name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      std::filesystem::remove(ent.path(), ec);
    }
  }
}

ContainerClient *PoolManager::MakePoolClientBase(const std::string &pool) {
  PoolId pool_id;
  ClientModInfo *mod = CLIO_MODULE_MANAGER->ClientLoadModule(pool, &pool_id);
  if (mod == nullptr) return nullptr;
  ContainerClient *client = mod->alloc_func();
  if (client == nullptr) return nullptr;
  client->Init(pool_id);
  std::lock_guard<std::mutex> g(pool_clients_mu_);
  pool_clients_[pool] = client;
  pool_clients_[pool_id.ToString()] = client;
  return client;
}

ContainerClient *PoolManager::GetPoolClientBase(const std::string &pool) {
  {
    std::lock_guard<std::mutex> g(pool_clients_mu_);
    auto it = pool_clients_.find(pool);
    if (it != pool_clients_.end()) return it->second;
  }
  return MakePoolClientBase(pool);
}

}  // namespace clio::run
