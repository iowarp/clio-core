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

#include <clio_cte/shm_singlefs/data_cache.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include <clio_cte/core/shm_wtc.h>

namespace clio::cte::shm_singlefs {

namespace core = clio::cte::core;

namespace {

/**
 * Seconds to wait for a cache that registered its locator but is still
 * leasing and formatting its segment (CLIO_SHM_SINGLEFS_CACHE_WAIT_S,
 * default 120).
 * @return the wait bound in seconds
 */
unsigned SetupWaitSeconds() {
  const char *e = std::getenv("CLIO_SHM_SINGLEFS_CACHE_WAIT_S");
  return (e != nullptr && *e != '\0')
             ? static_cast<unsigned>(std::strtoul(e, nullptr, 10))
             : 120u;
}

/**
 * Read the cache locator registered for @p pool in this runtime's metadata
 * directory (the pool itself is a shm write-through cache). A cache
 * registers its locator at the start of its Create, before its segment
 * exists, so a client that mounts while the cache is still being set up
 * waits for it rather than falling back to the task path (#1463).
 * @param pool the pool id
 * @param keys receives the keys
 * @return true when the pool's segment is ready
 */
bool OwnLocatorKeys(const clio::run::PoolId &pool, core::ShmCacheKeys *keys) {
  auto *ipc = CLIO_CPU_IPC;
  if (ipc == nullptr) return false;
  auto *meta = ipc->GetMetadataAllocator();
  const clio::run::MetadataDirectory *dir = ipc->GetMetadataDirectory();
  if (meta == nullptr || dir == nullptr) return false;
  const clio::run::u64 off = dir->FindRoot(pool.ToU64());
  if (off == 0) return false;
  const auto *loc = reinterpret_cast<const core::wtc::Locator *>(
      reinterpret_cast<const char *>(meta) + off);
  if (loc->magic_ != core::wtc::Locator::kMagic) return false;
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(SetupWaitSeconds());
  bool waited = false;
  while (loc->ready_.load(std::memory_order_acquire) ==
             core::wtc::Locator::kSettingUp &&
         std::chrono::steady_clock::now() < deadline) {
    if (!waited) {
      std::fprintf(stderr, "shm_singlefs: waiting for the shm cache %s to "
                   "finish setting up\n", pool.ToString().c_str());
      waited = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (loc->ready_.load(std::memory_order_acquire) !=
      core::wtc::Locator::kReady) {
    return false;
  }
  keys->runtime_pid_ = loc->runtime_pid_;
  keys->cache_pool_ = pool.ToU64();
  keys->root_off_ = loc->root_off_;
  keys->entry_pool_ = loc->entry_pool_;
  return true;
}

/**
 * Wait until @p core's pool answers a task. A runtime that was just started
 * (or restarted) listens before it has composed its pools, so a mount can
 * look for the cache's locator before the cache's Create has run, find
 * none, and stay on the task path for its whole life. A cache registers its
 * locator at the start of its Create, so once the pool answers the locator
 * is there to find. Bounded by SetupWaitSeconds(); a pool that does not
 * answer leaves the caller on the task path, as before.
 * @param core a client bound to the pool single_fs stores through
 */
void WaitPoolAnswers(core::Client *core) {
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(SetupWaitSeconds());
  bool logged = false;
  while (true) {
    auto f = core->AsyncGetCapacity(clio::run::PoolQuery::Local());
    f.Wait();
    if (f->GetReturnCode() == 0) return;
    if (std::chrono::steady_clock::now() >= deadline) return;
    if (!logged) {
      std::fprintf(stderr, "shm_singlefs: waiting for pool %s to be "
                   "composed\n", core->pool_id_.ToString().c_str());
      logged = true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

}  // namespace

bool FindCacheKeys(core::Client *core, core::ShmCacheKeys *keys) {
  if (OwnLocatorKeys(core->pool_id_, keys) && keys->Valid()) return true;
  *keys = core::ShmCacheKeys();
  return core->FetchCacheKeys(keys) && keys->Valid();
}

bool ConnectDataCache(clio::cte::single_fs::Fs *fs) {
  core::Client *core = fs->GetStore()->Core();
  core::ShmCacheKeys keys;
  bool found = FindCacheKeys(core, &keys);
  if (!found) {
    // Maybe not composed yet: wait for the pool, then look again.
    const auto t0 = std::chrono::steady_clock::now();
    WaitPoolAnswers(core);
    found = FindCacheKeys(core, &keys);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr, "shm_singlefs: no cache locator at first look; "
                 "pool %s answered after %.1f ms, cache %s\n",
                 core->pool_id_.ToString().c_str(), ms,
                 found ? "found" : "still absent");
  }
  const bool on = found && core->ConnectCache(keys);
  if (on) {
    std::fprintf(stderr, "shm_singlefs: data path through the shm cache "
                 "segment (pool %s)\n", core->pool_id_.ToString().c_str());
  } else {
    std::fprintf(stderr, "shm_singlefs: WARNING: data path on the task path: "
                 "%s (pool %s)\n",
                 found ? "the cache segment did not attach"
                       : "no shm cache fronts this pool",
                 core->pool_id_.ToString().c_str());
  }
  return on;
}

}  // namespace clio::cte::shm_singlefs
