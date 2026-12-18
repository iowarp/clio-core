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

#ifndef CLIO_CTE_REPLICATION_OWED_BLOBS_H_
#define CLIO_CTE_REPLICATION_OWED_BLOBS_H_

#include <clio_runtime/types.h>

#include <chrono>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clio::cte::replication {

/** What one container still has to hand back to an owner. */
struct OwedList {
  struct Blob {
    /** Bytes a write must cover, from offset 0, to replace the stand-in's
     *  copy whole; ~0 when unknown. */
    clio::run::u64 cover_ = ~0ull;
    /** Age of the change (ns) on the stand-in's clock, +1; 0 unknown. An
     *  age, not a time: node clocks differ by seconds. */
    clio::run::u64 age_plus_one_ = 0;
  };
  std::unordered_map<std::string, Blob> blobs_;
  /** Containers seen standing in for the owner during its last absence. */
  std::set<clio::run::u32> stood_in_;

  /** @return the wire form (HandoffPullTask::owed_) */
  std::string Encode() const;
  /**
   * Parse Encode()'s output.
   * @param s wire form
   * @param out receives the list
   * @return false if s is malformed
   */
  static bool Decode(const std::string &s, OwedList *out);
};

/**
 * The owner's side of a rejoin (#1564): which peers have said what they
 * changed in its absence, and which blobs have still not come back. Holds no
 * lock and sends nothing, so its rules can be tested alone.
 */
class OwedBlobs {
 public:
  using Clock = std::chrono::steady_clock;

  /** Whether an operation on a blob may go ahead. */
  enum class Verdict {
    kGo,    ///< not owed
    kWait,  ///< the lists are not in, or the blob is on its way back
    kLost,  ///< owed by a container that is down: fail with EIO
  };

  /**
   * Start, or restart, a round: every peer must be asked again. Blobs
   * already known to be owed stay owed until their holder answers.
   * @param seq the rejoin notice count this round answers
   * @param peers every other container
   * @param now current time
   * @param fresh the previous round finished: the time limit starts over
   *        (notices repeat while a peer still holds this node dead)
   */
  void Begin(clio::run::u64 seq, const std::vector<clio::run::u32> &peers,
             Clock::time_point now, bool fresh);
  /**
   * Record a peer's answer.
   * @param peer the container that answered
   * @param list what it still owes
   * @param wall_ns this node's wall clock
   */
  void Answer(clio::run::u32 peer, OwedList list, clio::run::u64 wall_ns);
  /** @return true if `peer` should be asked: it has not answered this
   *  round, or still owed something when it last did */
  bool MustAsk(clio::run::u32 peer) const;
  /**
   * Whether every list that matters is in. A peer that is down counts only
   * if another peer saw it stand in: one that was already down when this
   * node dropped out cannot have changed anything (#1564).
   * @param alive tells whether a container's node is alive
   * @param missing receives the peers still waited for
   */
  template <typename AliveT>
  bool ListsIn(const AliveT &alive, std::vector<clio::run::u32> *missing) const {
    missing->clear();
    bool any = false;
    for (const auto &p : peers_) any = any || p.second.answered_;
    for (const auto &p : peers_) {
      if (p.second.answered_ || p.second.given_up_) continue;
      if (any && !alive(p.first) && stood_in_.count(p.first) == 0) continue;
      missing->push_back(p.first);
    }
    return missing->empty();
  }
  /** Stop waiting for a peer's list in this round. */
  void GiveUp(clio::run::u32 peer) { peers_[peer].given_up_ = true; }
  /**
   * @param key blob key
   * @param lists_in ListsIn()'s answer
   * @param alive tells whether a container's node is alive
   */
  template <typename AliveT>
  Verdict Check(const std::string &key, bool lists_in,
                const AliveT &alive) const {
    for (const auto &p : peers_) {
      if (p.second.list_.blobs_.count(key) == 0) continue;
      return alive(p.first) ? Verdict::kWait : Verdict::kLost;
    }
    return lists_in ? Verdict::kGo : Verdict::kWait;
  }
  /**
   * Whether a write replaces the owed copy whole, so nothing has to land.
   * @param key blob key
   * @param off write offset
   * @param size write size
   * @param have bytes of the blob here
   */
  bool Replaces(const std::string &key, clio::run::u64 off,
                clio::run::u64 size, clio::run::u64 have) const;
  /** The owner replaced or deleted the blob: it is no longer owed, and a
   *  hand-back of that change must not land however late it comes. */
  void Supersede(const std::string &key, clio::run::u64 wall_ns);
  /**
   * @param key blob key
   * @param age_plus_one the stand-in's change, as in OwedList::Blob. A
   *        change after the owner's (a later absence) is not superseded.
   * @param wall_ns this node's wall clock
   * @return true if a hand-back of that change must be refused
   */
  bool Superseded(const std::string &key, clio::run::u64 age_plus_one,
                  clio::run::u64 wall_ns) const;
  /** @return blobs still owed */
  size_t Pending() const;
  clio::run::u64 Seq() const { return seq_; }
  Clock::time_point Started() const { return started_; }

 private:
  struct Peer {
    bool answered_ = false;
    bool given_up_ = false;
    OwedList list_;
  };
  std::map<clio::run::u32, Peer> peers_;
  std::set<clio::run::u32> stood_in_;
  /** Blob key -> wall time (ns) the owner replaced or deleted it. */
  std::unordered_map<std::string, clio::run::u64> superseded_;
  clio::run::u64 seq_ = 0;
  Clock::time_point started_{};
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_OWED_BLOBS_H_
