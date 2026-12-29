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

#ifndef CLIO_CTE_CORE_GROUP_COMMIT_H_
#define CLIO_CTE_CORE_GROUP_COMMIT_H_

#include <array>
#include <chrono>
#include <cstdint>
#include <mutex>

namespace clio::cte::core {

/**
 * Bookkeeping of the core's group commit (#1615). Concurrent fsyncs share
 * commit rounds: at most one round runs at a time, whoever finds none
 * running leads the next, and everyone who arrived meanwhile takes its
 * result.
 *
 * A caller is covered by the first round that STARTS after it arrives: a
 * round already running may have taken its cut before the caller's records.
 * A caller gets the result of that round, never of a later one: after a
 * failed device sync the kernel may have dropped the pages, so a later
 * round's success says nothing about them. A round whose leader goes away
 * (Abandon) counts as never run: its waiters lead a new one.
 *
 * Thread-safe; it never blocks beyond its own short mutex, so callers poll.
 */
class GroupCommit {
 public:
  /** What Poll tells a caller to do. */
  enum class Step { kWait, kLead, kDone };

  /**
   * Register a caller.
   * @return the round that covers it
   */
  uint64_t Arrive() {
    std::lock_guard<std::mutex> lk(mu_);
    return started_ + 1;
  }

  /**
   * Check on a caller's round.
   * @param need what Arrive returned
   * @param rc receives the round's result when the step is kDone
   * @param synced receives the round's device count when kDone
   * @return kDone (rc and synced set), kLead (run the next round, then
   *         Finish or Abandon), or kWait (poll again)
   */
  Step Poll(uint64_t need, uint32_t &rc, uint64_t &synced) {
    std::lock_guard<std::mutex> lk(mu_);
    if (done_ >= need) {
      if (done_ - need < kHistory) {
        rc = rc_[need % kHistory];
        synced = synced_[need % kHistory];
      } else {
        // Its result has been overwritten: an error if any round since
        // failed (a false error at worst, never a false success).
        rc = last_fail_ >= need ? last_fail_rc_ : 0;
        synced = 0;
      }
      return Step::kDone;
    }
    if (running_ || Clock::now() < not_before_) return Step::kWait;
    running_ = true;
    ++started_;
    return Step::kLead;
  }

  /**
   * The leader's round ended.
   * @param rc its result (0 or an error code)
   * @param synced how many devices it synced
   * @param pause how long the next round must wait before it starts.
   *        Whoever arrives meanwhile shares it. For a device that is taking
   *        a lot of data: each round makes it flush its cache.
   */
  void Finish(uint32_t rc, uint64_t synced,
              std::chrono::milliseconds pause = std::chrono::milliseconds(0)) {
    std::lock_guard<std::mutex> lk(mu_);
    if (pause.count() > 0) not_before_ = Clock::now() + pause;
    done_ = started_;
    rc_[done_ % kHistory] = rc;
    synced_[done_ % kHistory] = synced;
    if (rc != 0) {
      last_fail_ = done_;
      last_fail_rc_ = rc;
    }
    running_ = false;
  }

  /**
   * Let the next round start now: what Finish's pause was for is over (the
   * device takes no more data), and a waiting caller would wait for nothing.
   */
  void EndPause() {
    std::lock_guard<std::mutex> lk(mu_);
    not_before_ = Clock::time_point{};
  }

  /** The leader went away mid-round: the round counts as never run. */
  void Abandon() {
    std::lock_guard<std::mutex> lk(mu_);
    --started_;
    running_ = false;
  }

 private:
  /** Rounds whose results are kept for late pollers. */
  static constexpr uint64_t kHistory = 64;
  using Clock = std::chrono::steady_clock;
  std::mutex mu_;
  Clock::time_point not_before_{};  ///< no round starts before (Finish)
  uint64_t started_ = 0;
  uint64_t done_ = 0;
  bool running_ = false;
  uint64_t last_fail_ = 0;
  uint32_t last_fail_rc_ = 0;
  std::array<uint32_t, kHistory> rc_{};
  std::array<uint64_t, kHistory> synced_{};
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_GROUP_COMMIT_H_
