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

#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace clio::cte::replication {

/**
 * After a restart an owner compares each blob with its remote copies before
 * it first serves it: the copy may hold more. This says which comparisons may
 * run (#1602, #1745). It holds only what is under way, plus a cache of
 * compared blobs whose size is fixed: a blob that drops out of it is compared
 * once more. Blobs whose copy missed a change must never be compared; the
 * runtime lists those until the copy has the change (CopyMissedChange).
 * Thread-safe.
 */
class CompareStates {
 public:
  /** Keeps a blob from being compared while an operation removes bytes of
   *  it, until the copies have it too or are listed as having missed it. */
  class Hold {
   public:
    Hold() = default;
    Hold(const Hold &) = delete;
    Hold &operator=(const Hold &) = delete;
    ~Hold() { End(); }
    /** The copies are dealt with: the blob may be compared again. */
    void End() {
      if (states_ != nullptr) states_->EndHold(key_);
      states_ = nullptr;
    }

   private:
    friend class CompareStates;
    CompareStates *states_ = nullptr;
    std::string key_;
  };

  /** @param cache how many compared blobs to remember, at most */
  explicit CompareStates(size_t cache = kCache) : half_(cache / 2) {}

  /**
   * Start a comparison.
   * @param key the blob's key
   * @return the comparison's number, or 0 if none is due
   */
  clio::run::u64 Begin(const std::string &key) {
    std::lock_guard<std::mutex> g(mu_);
    if (running_.count(key) != 0 || held_.count(key) != 0 || Compared(key)) {
      return 0;
    }
    running_[key] = ++rounds_;
    return rounds_;
  }

  /**
   * @param key the blob's key
   * @param round what Begin() returned
   * @return whether that comparison may still fetch the copy: false once the
   *         blob was changed here
   */
  bool Running(const std::string &key, clio::run::u64 round) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = running_.find(key);
    return it != running_.end() && it->second == round;
  }

  /**
   * End a comparison.
   * @param key the blob's key
   * @param round what Begin() returned
   * @param answered whether every node that may hold a copy answered; if not,
   *        the blob is compared again
   */
  void End(const std::string &key, clio::run::u64 round, bool answered) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = running_.find(key);
    if (it == running_.end() || it->second != round) return;
    running_.erase(it);
    if (!answered) return;
    if (young_.size() >= half_) {
      old_ = std::move(young_);
      young_.clear();
    }
    young_.insert(std::hash<std::string>()(key));
  }

  /**
   * A blob is about to change here: a running comparison must not fetch.
   * @param key the blob's key
   * @param hold armed if given: the change removes bytes
   * @return whether a comparison was running: it may be fetching the copy
   */
  bool Changed(const std::string &key, Hold *hold) {
    std::lock_guard<std::mutex> g(mu_);
    if (hold != nullptr && hold->states_ == nullptr) {
      hold->states_ = this;
      hold->key_ = key;
      ++held_[key];
    }
    return running_.erase(key) != 0;
  }

  /**
   * @param key the blob's key
   * @return whether every node that may hold a copy has answered, or the copy
   *         was fetched; also false once that is forgotten
   */
  bool IsCompared(const std::string &key) {
    std::lock_guard<std::mutex> g(mu_);
    return Compared(key);
  }

  /**
   * @param key the blob's key
   * @return whether a comparison runs or an operation removes bytes: the
   *         outcome is open
   */
  bool Busy(const std::string &key) {
    std::lock_guard<std::mutex> g(mu_);
    return running_.count(key) != 0 || held_.count(key) != 0;
  }

  /** Nothing has been compared: answers from before no longer count, nor do
   *  those of comparisons that are running. */
  void Forget() {
    std::lock_guard<std::mutex> g(mu_);
    running_.clear();
    young_.clear();
    old_.clear();
  }

  /** @return entries kept in memory */
  size_t Size() {
    std::lock_guard<std::mutex> g(mu_);
    return running_.size() + held_.size() + young_.size() + old_.size();
  }

  /** Compared blobs remembered by default: some 16 MB. */
  static constexpr size_t kCache = 512 * 1024;

 private:
  bool Compared(const std::string &key) const {
    const size_t h = std::hash<std::string>()(key);
    return young_.count(h) != 0 || old_.count(h) != 0;
  }
  void EndHold(const std::string &key) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = held_.find(key);
    if (it != held_.end() && --it->second == 0) held_.erase(it);
  }

  const size_t half_;
  std::mutex mu_;
  /** Running comparisons, by blob key: their number. */
  std::unordered_map<std::string, clio::run::u64> running_;
  /** Operations that remove bytes, by blob key. */
  std::unordered_map<std::string, int> held_;
  /** Hashes of compared blobs. When `young_` is full it replaces `old_`. */
  std::unordered_set<size_t> young_, old_;
  clio::run::u64 rounds_ = 0;
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_COMPARE_STATES_H_
