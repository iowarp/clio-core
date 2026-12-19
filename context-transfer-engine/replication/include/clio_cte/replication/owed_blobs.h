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
#include <memory>
#include <mutex>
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
    /** When the change was made, on the reader's clock (Answer; not sent). */
    clio::run::u64 at_ns_ = 0;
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
  bool ListsIn(const AliveT &alive,
               std::vector<clio::run::u32> *missing) const {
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
  /**
   * The owner replaced or deleted the blob: it is no longer owed, and a
   * hand-back of that change must not land however late it comes. Only for
   * an operation that succeeded: until then the stand-in's copy may be the
   * only one left (see BeginReplace).
   * @param key blob key
   * @param wall_ns this node's wall clock when the operation was let through;
   *        a change listed since then stays owed
   */
  void Supersede(const std::string &key, clio::run::u64 wall_ns);
  /**
   * An operation of the owner that replaces the blob whole starts. The blob
   * stays owed, and pushes of it are put off, until EndReplace.
   */
  void BeginReplace(const std::string &key) { ++replacing_[key]; }
  /**
   * @param key blob key
   * @param ok the operation succeeded: Supersede. Otherwise the blob is
   *        still owed and the next push may land.
   * @param began_ns wall clock at BeginReplace
   */
  void EndReplace(const std::string &key, bool ok, clio::run::u64 began_ns);
  /** @return whether an operation replacing the blob is running */
  bool Replacing(const std::string &key) const {
    return replacing_.count(key) != 0;
  }
  /** A push of the blob starts to be applied here. */
  void BeginLanding(const std::string &key);
  /** The push was applied, or failed. More of the same blob may follow (a
   *  big one takes several, then a truncate) until its holder drops it. */
  void EndLanding(const std::string &key);
  /**
   * Whether an operation may replace the blob now. Not while a push is being
   * applied: its bytes could land on top. Nor between the pushes of one
   * hand-back: the truncate that ends it could cut the new bytes.
   * @param key blob key
   * @param deleting a delete: only a push being applied is in its way
   * @param lists_in ListsIn()'s answer
   * @param alive tells whether a container's node is alive
   */
  template <typename AliveT>
  bool MayReplace(const std::string &key, bool deleting, bool lists_in,
                  const AliveT &alive) const {
    auto it = landing_.find(key);
    if (it == landing_.end()) return true;
    if (it->second != 0) return false;
    if (deleting) return true;
    for (const auto &p : peers_) {
      if (p.second.list_.blobs_.count(key) != 0 && alive(p.first)) return false;
    }
    return lists_in;
  }
  /** Nothing is owed any more: forget hand-backs that finished. */
  void ForgetLandings();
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
  /** Blob key -> operations replacing it now. */
  std::unordered_map<std::string, clio::run::u32> replacing_;
  /** Blob key -> pushes being applied now; 0 between two of them. */
  std::unordered_map<std::string, clio::run::u32> landing_;
  clio::run::u64 seq_ = 0;
  Clock::time_point started_{};
};

/** OwedBlobs and its lock. Shared, so that an operation still running when
 *  its container goes away can end its hold (OwedHold). */
struct OwedState {
  std::mutex mu_;
  OwedBlobs blobs_;  ///< mu_
};

/**
 * One running operation's mark on an owed blob. Lives in the operation's
 * frame: however that ends -- an error, a cancelled task -- the mark goes,
 * and the blob counts as replaced only if Succeed() was reached.
 */
class OwedHold {
 public:
  OwedHold() = default;
  OwedHold(const OwedHold &) = delete;
  OwedHold &operator=(const OwedHold &) = delete;
  ~OwedHold() { End(false); }
  /**
   * The operation replaces the blob whole (state->mu_ held).
   * @param state the container's state
   * @param key blob key
   * @param wall_ns this node's wall clock
   */
  void ReplaceLocked(const std::shared_ptr<OwedState> &state,
                     const std::string &key, clio::run::u64 wall_ns);
  /** The operation applies a hand-back push (state->mu_ held). */
  void LandLocked(const std::shared_ptr<OwedState> &state,
                  const std::string &key);
  /** @return whether the operation is replacing an owed blob */
  bool Replacing() const { return state_ != nullptr && !landing_; }
  /** The operation succeeded. Without a mark, does nothing. */
  void Succeed() { End(true); }

 private:
  void End(bool ok);
  std::shared_ptr<OwedState> state_;  ///< null: no mark
  std::string key_;
  clio::run::u64 began_ns_ = 0;
  bool landing_ = false;
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_OWED_BLOBS_H_
