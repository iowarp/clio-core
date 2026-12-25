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

#ifndef CLIO_CTE_REPLICATION_COMPARE_STATES_H_
#define CLIO_CTE_REPLICATION_COMPARE_STATES_H_

#include <clio_runtime/types.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace clio::cte::replication {

/**
 * After a restart an owner compares each blob with its remote copies before
 * it first serves it: the copy may hold more. This says which blobs are still
 * to be compared, and when a copy may no longer be fetched because it can be
 * older than what was changed here (#1602, #1745). Thread-safe.
 */
class CompareStates {
 public:
  /**
   * Start a comparison.
   * @param key the blob's key
   * @return the comparison's number, or 0 if none is due
   */
  clio::run::u64 Begin(const std::string &key) {
    std::lock_guard<std::mutex> g(mu_);
    Entry &e = blobs_[key];
    if (e.state_ == State::kDone || e.state_ == State::kRunning) return 0;
    e.last_ = e.state_ == State::kChanged;
    e.state_ = State::kRunning;
    e.round_ = ++rounds_;
    return e.round_;
  }

  /**
   * @param key the blob's key
   * @param round what Begin() returned
   * @return whether that comparison may still fetch the copy: false once the
   *         blob was changed here
   */
  bool Running(const std::string &key, clio::run::u64 round) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = blobs_.find(key);
    return it != blobs_.end() && it->second.state_ == State::kRunning &&
           it->second.round_ == round;
  }

  /**
   * End a comparison.
   * @param key the blob's key
   * @param round what Begin() returned
   * @param answered whether every node that may hold a copy answered; if not,
   *        the blob is compared again, unless it was changed here before
   */
  void End(const std::string &key, clio::run::u64 round, bool answered) {
    std::lock_guard<std::mutex> g(mu_);
    Entry &e = blobs_[key];
    if (e.state_ != State::kRunning || e.round_ != round) return;
    e.state_ = answered || e.last_ ? State::kDone : State::kOpen;
  }

  /**
   * A blob is about to change here.
   * @param key the blob's key
   * @param drops the change removes bytes (delete, truncate, replacing put):
   *        no copy may bring them back
   * @param copies_up whether every node with a copy is up. If not, the change
   *        does not reach that copy, which must not land over it later
   * @return whether a comparison was running: it may be fetching the copy
   */
  bool Changed(const std::string &key, bool drops, bool copies_up) {
    std::lock_guard<std::mutex> g(mu_);
    Entry &e = blobs_[key];
    const bool running = e.state_ == State::kRunning;
    if (drops || !copies_up) {
      e.state_ = State::kDone;
    } else if (e.state_ != State::kDone) {
      e.state_ = State::kChanged;
    }
    return running;
  }

 private:
  enum class State : std::uint8_t {
    kOpen,     ///< to be compared, also after a node did not answer
    kRunning,  ///< being compared
    kChanged,  ///< written here, and the copy with it: compare once at most
    kDone,     ///< compared, or no copy may be fetched any more
  };
  struct Entry {
    State state_ = State::kOpen;
    bool last_ = false;         ///< the running comparison is the last one
    clio::run::u64 round_ = 0;  ///< the running comparison
  };
  std::mutex mu_;
  std::unordered_map<std::string, Entry> blobs_;
  clio::run::u64 rounds_ = 0;
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_COMPARE_STATES_H_
