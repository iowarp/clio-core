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

#ifndef CLIO_CTE_CORE_EXTENT_HOLD_H_
#define CLIO_CTE_CORE_EXTENT_HOLD_H_

#include <clio_runtime/bdev/bdev_tasks.h>
#include <clio_runtime/clio_runtime.h>

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clio::cte::core {

/**
 * Blocks a core freed but may not hand out again yet (#1605).
 *
 * A block may be reused only once the WAL record that drops its old owner is
 * durable. Otherwise a power loss can keep the new owner's bytes and lose
 * that record, and the old blob comes back holding another blob's data. So a
 * freed block is held: the bdev keeps it allocated and marks it in its
 * allocator log, and the core frees it after the next WAL sync.
 *
 * Use: log the drop, Add(). Around a sync: Take(), sync, then free what was
 * taken and Settled(), or PutBack() if the sync failed. Thread-safe.
 */
class ExtentHold {
 public:
  /** Blocks grouped by bdev pool, with the query that reaches the pool. */
  using Plan = std::unordered_map<
      clio::run::PoolId,
      std::pair<clio::run::PoolQuery, std::vector<clio::run::bdev::Block>>>;

  /**
   * Hold blocks whose drop record is in the WAL file (synced or not).
   * @param pool bdev pool the blocks belong to
   * @param query how to reach it
   * @param blocks the blocks
   * @return bytes held now, these included
   */
  clio::run::u64 Add(const clio::run::PoolId &pool,
                     const clio::run::PoolQuery &query,
                     const std::vector<clio::run::bdev::Block> &blocks) {
    clio::run::u64 n = 0;
    for (const auto &b : blocks) n += b.size_;
    std::lock_guard<std::mutex> lk(mu_);
    AppendLocked(pool, query, blocks);
    return bytes_.fetch_add(n, std::memory_order_relaxed) + n;
  }

  /**
   * Take every block held so far, to free it after a sync that starts now.
   * They still count in Bytes(). Every Take() is matched by one Done().
   * @return the blocks
   */
  Plan Take() {
    releasing_.fetch_add(1);
    std::lock_guard<std::mutex> lk(mu_);
    Plan out;
    out.swap(held_);
    return out;
  }

  /**
   * Return blocks whose sync failed.
   * @param plan what Take() returned
   */
  void PutBack(const Plan &plan) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &e : plan) {
      AppendLocked(e.first, e.second.first, e.second.second);
    }
  }

  /**
   * Note that taken blocks are free.
   * @param bytes their total size
   */
  void Settled(clio::run::u64 bytes) {
    bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    settled_.fetch_add(bytes, std::memory_order_relaxed);
  }

  /**
   * Note that what a Take() returned is freed, or was put back. An
   * allocation that failed before this may succeed now.
   */
  void Done() {
    released_.fetch_add(1);
    releasing_.fetch_sub(1);
  }

  /** @return bytes held, including those a running sync has taken */
  clio::run::u64 Bytes() const {
    return bytes_.load(std::memory_order_relaxed);
  }

  std::atomic<bool> sync_requested_{false};  ///< the limit started a sync
  std::atomic<bool> reclaiming_{false};      ///< a ReclaimHeld runs
  std::atomic<clio::run::u64> reclaims_{0};  ///< ReclaimHeld syncs begun
  std::atomic<clio::run::u64> released_{0};  ///< Done() calls so far
  std::atomic<int> releasing_{0};            ///< Take() calls not Done()
  std::atomic<clio::run::u64> settled_{0};   ///< bytes freed so far

 private:
  /** Append blocks to their pool's list (mu_ held). */
  void AppendLocked(const clio::run::PoolId &pool,
                    const clio::run::PoolQuery &query,
                    const std::vector<clio::run::bdev::Block> &blocks) {
    auto &slot = held_[pool];
    slot.first = query;
    slot.second.insert(slot.second.end(), blocks.begin(), blocks.end());
  }

  std::mutex mu_;
  Plan held_;                              ///< not taken by a sync yet
  std::atomic<clio::run::u64> bytes_{0};   ///< held_ plus what is taken
};

/** Matches an ExtentHold::Take() with its Done(), however the scope ends
 *  (a coroutine's early CLIO_CO_RETURN included). */
struct ReleaseGuard {
  ExtentHold &hold_;  ///< the hold whose Take() this matches
  ~ReleaseGuard() { hold_.Done(); }
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_EXTENT_HOLD_H_
