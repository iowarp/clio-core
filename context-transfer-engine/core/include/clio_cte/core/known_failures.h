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

#ifndef CLIO_CTE_CORE_KNOWN_FAILURES_H_
#define CLIO_CTE_CORE_KNOWN_FAILURES_H_

#include <clio_cte/core/core_tasks.h>

#include <mutex>
#include <unordered_map>
#include <vector>

namespace clio::cte::core {

/** Set in the id of a failure that lost no bytes (kDropOwedRc). */
static constexpr clio::run::u64 kFailureNoLoss = 1ull << 63;

/**
 * The failed writes of each tag that a client has reported
 * (SyncTagTask::known_failures_). The node where a buffered write failed
 * keeps the record of it, so that a sync by one client doesn't hide the
 * failure from the others; this makes each client report it once (#1732).
 * Thread-safe.
 */
class KnownFailures {
 public:
  /** @param tag the tag
   *  @return the failures of it reported so far, at most one with a loss and
   *  one without (kFailureNoLoss) per node */
  std::vector<clio::run::u64> Of(const TagId &tag) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = known_.find(Pack(tag));
    return it == known_.end() ? std::vector<clio::run::u64>() : it->second;
  }

  /**
   * Remember a failure that is being reported.
   * @param tag the tag
   * @param id the failure's id
   * @return whether it is new: false if it was reported before
   */
  bool Add(const TagId &tag, clio::run::u64 id) {
    std::lock_guard<std::mutex> g(mu_);
    auto &ids = known_[Pack(tag)];
    for (clio::run::u64 &have : ids) {
      if (have == id) return false;
      if (Node(have) != Node(id)) continue;
      have = id;  // a node names only its latest of each kind
      return true;
    }
    ids.push_back(id);
    return true;
  }

 private:
  static clio::run::u64 Pack(const TagId &tag) {
    return (static_cast<clio::run::u64>(tag.major_) << 32) | tag.minor_;
  }
  /** @return the part of an id that says which node it is from, and whether
   *  bytes were lost */
  static clio::run::u64 Node(clio::run::u64 id) { return id >> 48; }

  std::mutex mu_;
  std::unordered_map<clio::run::u64, std::vector<clio::run::u64>> known_;
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_KNOWN_FAILURES_H_
