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

#ifndef CLIO_RUNTIME_TAKEOVER_VOTES_H_
#define CLIO_RUNTIME_TAKEOVER_VOTES_H_

#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "clio_runtime/types.h"

namespace clio::run {

/**
 * Whether this node may stand in for a silent one. A node that hears nothing
 * from another cannot tell a dead node from a broken link. If only the link
 * is broken, the others still reach that node, it goes on serving them, and
 * a stand-in would be a second server for the same data. So the nodes say in
 * every pong which others they have not heard lately, and a node stands in
 * only when enough of them miss the same one:
 *
 * - more than half of all nodes, this one included, or
 * - exactly half, if no node heard from here may still hear it.
 *
 * A node that has just started says "unknown" until it has listened for the
 * full silence: it counts for neither side.
 *
 * Nodes are indices here, times ns of one clock of this node. Not thread
 * safe: the control thread owns it.
 */
class TakeoverVotes {
 public:
  /** What one node knows about another. */
  enum class View { kHears, kSilent, kUnknown };

  /** Whether this node may stand in for another one it holds dead. */
  enum class Right : u32 {
    kNoVotes = 0,  ///< nobody votes about that node: the verdict is enough
    kRefused,      ///< too many may still hear it
    kUndecided,    ///< not yet, but votes still unknown could allow it
    kAllowed,      ///< enough nodes miss it
    kAnnounced,    ///< it announced its shutdown
  };

  /** @return whether `r` lets this node stand in */
  static bool Allows(Right r) {
    return r != Right::kRefused && r != Right::kUndecided;
  }

  /** The votes about one node, for the decision and for the log. */
  struct Tally {
    size_t silent = 0;                ///< nodes that miss it, with this one
    std::vector<size_t> hearing;      ///< nodes that still hear it
    std::vector<size_t> unknown;      ///< nodes that cannot say yet
    bool self_silent = false;         ///< this node misses it
    bool settled = false;  ///< and has for so long that the others' votes
                           ///< have had time to follow
  };

  /**
   * Forget everything; the clock for nodes never heard starts now.
   * @param nodes number of nodes
   * @param self index of this node
   * @param silence_ns time without a pong after which a node counts as silent
   * @param grace_ns longest time the others' votes take to follow
   * @param now current time
   */
  void Reset(size_t nodes, size_t self, u64 silence_ns, u64 grace_ns,
             u64 now) {
    self_ = self;
    silence_ns_ = silence_ns;
    grace_ns_ = grace_ns;
    started_ = now;
    heard_.assign(nodes, 0);
    reports_.assign(nodes, {});
  }

  /** A pong from `node` arrived. @param node index @param now its time */
  void Heard(size_t node, u64 now) { heard_[node] = now; }

  /**
   * @param node index of another node
   * @param now current time
   * @return what this node itself knows about it
   */
  View Own(size_t node, u64 now) const {
    if (SilentFor(node, now) >= silence_ns_) return View::kSilent;
    return heard_[node] != 0 ? View::kHears : View::kUnknown;
  }

  /**
   * @param ids node ids by index
   * @param now current time
   * @return this node's report for a pong: "<id>s" for each node it misses,
   *         "<id>u" for each it cannot speak for; every other one it hears
   */
  std::string Encode(const std::vector<u64> &ids, u64 now) const {
    std::string out;
    for (size_t i = 0; i < heard_.size(); ++i) {
      if (i == self_) continue;
      const View v = Own(i, now);
      if (v == View::kHears) continue;
      out += (out.empty() ? "" : " ") + std::to_string(ids[i]) +
             (v == View::kSilent ? "s" : "u");
    }
    return out;
  }

  /**
   * Take a node's report; it replaces that node's previous one.
   * @param from index of the reporting node
   * @param text what its Encode returned
   * @param index_of index by node id
   */
  void Report(size_t from, const char *text,
              const std::unordered_map<u64, size_t> &index_of) {
    std::vector<View> &r = reports_[from];
    r.assign(heard_.size(), View::kHears);
    while (true) {
      char *end = nullptr;
      const u64 id = std::strtoull(text, &end, 10);
      if (end == text) return;
      auto it = index_of.find(id);
      if (it != index_of.end()) {
        r[it->second] = *end == 's' ? View::kSilent : View::kUnknown;
      }
      text = *end == '\0' ? end : end + 1;
    }
  }

  /**
   * Count the votes about a node. Only nodes heard from here count, with
   * their latest report: the others may be down themselves.
   * @param node index of the node in question
   * @param now current time
   * @return the votes
   */
  Tally Count(size_t node, u64 now) const {
    Tally t;
    t.self_silent = Own(node, now) == View::kSilent;
    t.settled = SilentFor(node, now) >= silence_ns_ + grace_ns_;
    t.silent = t.self_silent ? 1 : 0;
    for (size_t i = 0; i < heard_.size(); ++i) {
      if (i == self_ || i == node || Own(i, now) != View::kHears) continue;
      const View v = reports_[i].empty() ? View::kUnknown : reports_[i][node];
      if (v == View::kSilent) {
        ++t.silent;
      } else {
        (v == View::kHears ? t.hearing : t.unknown).push_back(i);
      }
    }
    return t;
  }

  /**
   * @param t the votes about a node this one holds dead
   * @param had the right this node had so far
   * @return the right it has from now on
   */
  Right Decide(const Tally &t, Right had) const {
    // A node that said it goes away falls silent for one node after the
    // other. The last reports of those that heard it a moment longer do not
    // mean that it is still serving.
    if (had == Right::kAnnounced && !t.settled) return had;
    if (MayStandIn(t, Allows(had))) return Right::kAllowed;
    const size_t n = heard_.size();
    const size_t most = t.silent + t.unknown.size();
    const bool open = t.self_silent && !t.unknown.empty() &&
                      (most * 2 > n || (most * 2 == n && t.hearing.empty()));
    return open ? Right::kUndecided : Right::kRefused;
  }

 private:
  /** @return ns since the last pong from `node`, or since the start */
  u64 SilentFor(size_t node, u64 now) const {
    return now - (heard_[node] != 0 ? heard_[node] : started_);
  }

  /**
   * @param t the votes about a node this one holds dead
   * @param standing_in whether this node may stand in for it so far
   * @return whether it may from now on. A right once given is not lost
   *         because a vote is missing (another node restarts), only when
   *         the node is heard by so many that it may be serving.
   */
  bool MayStandIn(const Tally &t, bool standing_in) const {
    const size_t n = heard_.size();
    if (standing_in) {
      const bool may_serve =
          !t.hearing.empty() && (t.hearing.size() + 1) * 2 >= n;
      // This node hears it too: a return, which the rejoin settles.
      return !t.self_silent || !may_serve;
    }
    if (!t.self_silent) return false;
    if (t.silent * 2 > n) return true;
    return t.silent * 2 == n && t.hearing.empty() && t.unknown.empty();
  }

  size_t self_ = 0;
  u64 silence_ns_ = 0;
  u64 grace_ns_ = 0;
  u64 started_ = 0;
  std::vector<u64> heard_;                  ///< last pong; 0: never
  std::vector<std::vector<View>> reports_;  ///< [from][about]; empty: none
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_TAKEOVER_VOTES_H_
