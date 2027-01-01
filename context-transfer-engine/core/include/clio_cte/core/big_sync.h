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

#ifndef CLIO_CTE_CORE_BIG_SYNC_H_
#define CLIO_CTE_CORE_BIG_SYNC_H_

#include <chrono>
#include <mutex>
#include <set>

#include "clio_runtime/types.h"

namespace clio::cte::core {

/** Least bytes a file must still have to write for its sync to count as big. */
static constexpr clio::run::u64 kBigSyncBytes = 64ull << 20;

/** A finished big file also waits for others that start this much later (ns):
 *  files synced together do not start at the same instant. */
static constexpr clio::run::u64 kBigSyncGroupNs = 2000000000ull;

/** Longest a finished big file waits for the others (ns). */
static constexpr clio::run::u64 kBigSyncMaxWaitNs = 30000000000ull;

/** Least bytes for a medium file: it waits as a big one does, but not longer
 *  than SyncWaitLimitNs. A file of many synced together on several nodes has
 *  only a small part on each. */
static constexpr clio::run::u64 kMediumSyncBytes = 4ull << 20;

/**
 * How long a finished file may wait for the others synced with it.
 * @param bytes what its sync had to write here
 * @param took_ns how long writing that took
 * @return 0 for a small file, up to twice \a took_ns for a medium one (its
 *         sync then takes at most three times as long), else kBigSyncMaxWaitNs
 */
inline clio::run::u64 SyncWaitLimitNs(clio::run::u64 bytes,
                                      clio::run::u64 took_ns) {
  if (bytes < kMediumSyncBytes) return 0;
  if (bytes >= kBigSyncBytes || took_ns >= kBigSyncMaxWaitNs / 2) {
    return kBigSyncMaxWaitNs;
  }
  return 2 * took_ns;
}

/**
 * The big files a module is writing out for syncs at the moment.
 *
 * Big files synced at the same time wait for each other and then share one
 * flush of the drives: a flush for the first one done would slow down what the
 * others still write, for seconds. A file waits only for syncs that started
 * before it finished or within kBigSyncGroupNs after, so later ones cannot
 * hold it up, and for at most kBigSyncMaxWaitNs. Small files never wait.
 */
class BigSyncs {
 public:
  /** @return the steady clock (ns) */
  static clio::run::u64 NowNs() {
    return static_cast<clio::run::u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }
  /** A big file starts writing. @param start_ns the time, for End */
  void Start(clio::run::u64 start_ns) {
    std::lock_guard<std::mutex> g(mu_);
    starts_.insert(start_ns);
  }
  /** A big file is written. @param start_ns what Start was given */
  void End(clio::run::u64 start_ns) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = starts_.find(start_ns);
    if (it != starts_.end()) starts_.erase(it);
  }
  /**
   * @param done_ns when the asking file was written
   * @param now_ns the time
   * @param limit_ns how long it may wait at most
   * @return whether it should wait on for another one
   */
  bool ShouldWait(clio::run::u64 done_ns, clio::run::u64 now_ns = NowNs(),
                  clio::run::u64 limit_ns = kBigSyncMaxWaitNs) const {
    if (now_ns >= done_ns + limit_ns) return false;
    std::lock_guard<std::mutex> g(mu_);
    return !starts_.empty() && *starts_.begin() <= done_ns + kBigSyncGroupNs;
  }

 private:
  mutable std::mutex mu_;                ///< guards starts_
  std::multiset<clio::run::u64> starts_; ///< start time of each one writing
};

/** Counts one file in a BigSyncs until Done or destruction. */
class BigSync {
 public:
  /** @param all the module's big syncs; null: this file is not big */
  explicit BigSync(BigSyncs *all) : all_(all), start_ns_(BigSyncs::NowNs()) {
    if (all_ != nullptr) all_->Start(start_ns_);
  }
  BigSync(const BigSync &) = delete;
  BigSync &operator=(const BigSync &) = delete;
  ~BigSync() { Done(); }
  /** The file is written, or its sync gave up. */
  void Done() {
    if (all_ != nullptr) all_->End(start_ns_);
    all_ = nullptr;
  }

 private:
  BigSyncs *all_;            ///< null: not a big file, or done
  clio::run::u64 start_ns_;  ///< when it started
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_BIG_SYNC_H_
