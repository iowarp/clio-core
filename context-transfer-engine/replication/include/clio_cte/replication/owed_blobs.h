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

#include <clio_cte/replication/change_id.h>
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
    ChangeId id_;        ///< which change it is
    bool meta_ = false;  ///< the filesystem's own metadata: never held for
  };
  std::unordered_map<std::string, Blob> blobs_;
  /** The sender holds the owner dead now, so it may still take changes. */
  bool holds_dead_ = false;
  /** A note on this node's disk: `holder_` changed blobs while the owner was
   *  away, and the owner has not taken all of them over yet (#1801). Or, with
   *  kOldCopies for a store: `holder_` changed its own blobs, and the copies
   *  of them on the node the mark is about missed that (#1691). */
  struct Mark {
    static constexpr clio::run::u64 kOldCopies = 0;  ///< never a store's id
    clio::run::u32 holder_ = 0;
    clio::run::u64 store_ = 0;  ///< store the holder keeps the changes in
    ChangeId token_;            ///< which mark it is: a later one stays
    /** @return whether it is about copies, not about changes to hand back */
    bool OldCopies() const { return store_ == kOldCopies; }
  };
  std::vector<Mark> marks_;
  clio::run::u64 store_ = 0;  ///< the sender's own store
  /** The sender would know of every mark that was left with it: it has not
   *  lost its store since, or all others have left theirs again. */
  bool vouches_ = false;

  /** @return the wire form (HandoffPullTask::owed_) */
  std::string Encode() const;
  /**
   * Parse Encode()'s output.
   * @param s wire form
   * @param out receives the list
   * @return false if s is malformed, or from a node running another version
   */
  static bool Decode(const std::string &s, OwedList *out);
};

/**
 * The owner's side of a rejoin (#1564): which peers have said what they
 * changed in its absence, which blobs have still not come back, and which
 * changes must not land any more because the owner has changed the blob since
 * (#1592). Holds no lock and sends nothing, so its rules can be tested alone.
 *
 * A stand-in's change is placed in time without comparing clocks. It reports
 * the change's age, and the owner knows when it asked and when the answer
 * came, so the change was made between (asked - age) and (answered - age).
 * Once the owner has decided against a change it remembers the change's id.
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
   * Record a peer's answer. Changes surely older than the owner's own are
   * void: they are dropped from what is owed. An answer to a question from
   * before this round only helps to judge changes.
   * @param peer the container that answered
   * @param list what it still owes
   * @param asked when the question was sent
   * @param answered when the answer was seen
   * @return the changes this voided, to be logged
   */
  std::vector<std::pair<std::string, ChangeId>> Answer(
      clio::run::u32 peer, const OwedList &list, SteadyNs asked,
      SteadyNs answered);
  /** @return true if `peer` should be asked: it has not answered this
   *  round, or still owed something when it last did */
  bool MustAsk(clio::run::u32 peer) const;
  /** @return true if `peer` should be asked although no round needs it: it
   *  may owe something from an earlier absence, or marks can be pruned */
  bool WantAsk(clio::run::u32 peer) const;
  /** These peers may still owe something: the owner has just restarted, a
   *  round ended without their answer, or they are out of reach and may hold
   *  this owner dead. Until each has said it owes nothing, the owner logs its
   *  changes. */
  void Unsettle(const std::vector<clio::run::u32> &peers) {
    unsettled_.insert(peers.begin(), peers.end());
  }
  /** @return whether `peer` may still owe something */
  bool Unsettled(clio::run::u32 peer) const {
    return unsettled_.count(peer) != 0;
  }
  /** @return whether any peer may still owe something */
  bool Unsettled() const { return !unsettled_.empty() || !voided_.empty(); }
  /** What the answers of the other containers allow. */
  enum class Lists {
    kIn,      ///< every change made in the owner's absence is known
    kWait,    ///< a container that is up has not answered yet
    kRefuse,  ///< changes may exist that nobody up knows of
  };
  /**
   * Whether the owner knows what was changed in its absence (#1801). One
   * container may be missing if every other one answered and would know of a
   * mark that names it, and none does: a stand-in confirms no change before
   * such a mark is on another node's disk.
   * @param alive tells whether a container's node is alive
   * @param marked stand-ins confirm nothing without a mark
   * @param accepted containers whose changes an operator gave up waiting for
   * @param missing receives the containers waited for
   */
  template <typename AliveT>
  Lists Known(const AliveT &alive, bool marked,
              const std::set<clio::run::u32> &accepted,
              std::set<clio::run::u32> *missing) const {
    missing->clear();
    bool vouched = marked && peers_.size() > 1, asking = false;
    std::set<clio::run::u32> named, lost;
    for (const auto &p : peers_) {
      if (!p.second.answered_) {
        if (accepted.count(p.first) == 0) missing->insert(p.first);
        continue;
      }
      vouched = vouched && p.second.list_.vouches_;
      for (const OwedList::Mark &m : p.second.list_.marks_) {
        if (m.OldCopies()) continue;  // not about the owner's own blobs
        named.insert(m.holder_);
        auto h = peers_.find(m.holder_);
        if (h != peers_.end() && h->second.answered_ &&
            h->second.list_.store_ != m.store_ &&
            accepted.count(m.holder_) == 0) {
          lost.insert(m.holder_);  // its disk is gone, the changes with it
        }
      }
    }
    if (missing->size() == 1 && vouched &&
        named.count(*missing->begin()) == 0) {
      missing->clear();
    }
    for (clio::run::u32 c : *missing) asking = asking || alive(c);
    missing->insert(lost.begin(), lost.end());
    if (missing->empty()) return Lists::kIn;
    return asking && lost.empty() ? Lists::kWait : Lists::kRefuse;
  }
  /** @return what `peer` answered in this round, or null */
  const OwedList *AnswerOf(clio::run::u32 peer) const {
    auto p = peers_.find(peer);
    return p == peers_.end() || !p->second.answered_ ? nullptr
                                                     : &p->second.list_;
  }
  /** @return the marks the last answers named */
  std::vector<OwedList::Mark> NamedMarks() const;
  /**
   * @param key blob key
   * @param lists_in whether Known() said kIn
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
  /** What the owner must log about one of its changes. */
  struct Logged {
    bool needed_ = false;
    std::vector<ChangeId> voided_;
  };
  /**
   * The owner changed the blob. Every stand-in's change of it known to be
   * older is void: no longer owed, and refused however late it comes. Only
   * for an operation that succeeded: until then the stand-in's copy may be
   * the only one left (see BeginReplace).
   * @param key blob key
   * @param began when the operation started: a stand-in's change made while
   *        it ran stays owed
   * @param gen log generation (every change is logged); 0: no log needed
   * @return what to log, if anything can still be owed
   */
  Logged Changed(const std::string &key, SteadyNs began, clio::run::u64 gen);
  /**
   * An operation of the owner that replaces the blob whole starts. The blob
   * stays owed, and pushes of it are put off, until EndReplace.
   */
  void BeginReplace(const std::string &key) { ++replacing_[key]; }
  /** The operation ended. If it succeeded, Changed() came first. */
  void EndReplace(const std::string &key);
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
   * @param lists_in whether Known() said kIn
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
  /** Nothing is owed any more: the round is over. */
  void EndRound();
  /** Whether a stand-in's change may land here. */
  enum class Judgement {
    kLand,   ///< the owner has not changed the blob since
    kStale,  ///< the owner's copy is newer, or the change is already settled
    kAsk,    ///< cannot tell yet: ask its maker for a fresh list
  };
  /**
   * @param key blob key
   * @param id the change
   * @param age_plus_one its age when it was sent, as in OwedList::Blob
   * @param received when it arrived here
   * @param lo receives the earliest it can have been made
   * @param hi receives the latest it can have been made
   */
  Judgement Judge(const std::string &key, const ChangeId &id,
                  clio::run::u64 age_plus_one, SteadyNs received, SteadyNs *lo,
                  SteadyNs *hi) const;
  /** A stand-in's change, made no earlier than `at`, is being applied. */
  void NoteLanded(const std::string &key, SteadyNs at) { landed_[key] = at; }
  /**
   * Whether a stand-in changed the blob after the owner did.
   * @param key blob key
   * @param written when the owner took the write it is about to apply
   * @return true if a change still owed, or already handed back, is surely
   *         newer
   */
  bool NewerThan(const std::string &key, SteadyNs written) const;
  /** @return when the owner last changed the blob, or 0 */
  SteadyNs ChangedAt(const std::string &key) const;
  /** Decide against a change that could not be placed in time. */
  void Void(const std::string &key, const ChangeId &id);
  /**
   * Forget changes of the owner that no peer's list names. Possible once
   * every peer has answered a question sent after PruneFrom() was set.
   * @param peers every other container
   */
  void Prune(const std::vector<clio::run::u32> &peers);
  /** Set the number of marks above which pruning starts (tests). */
  void SetPruneAt(size_t n) { prune_min_ = prune_at_ = n; }
  size_t Marks() const { return marks_.size(); }

  /** Take back a logged change of the owner after a restart. */
  void Restore(const std::string &key, SteadyNs at, clio::run::u64 gen,
               const std::vector<ChangeId> &voided);
  /**
   * Visit everything the log must hold: each mark logged in generation
   * `gen`, then the voided changes.
   * @param gen log generation
   * @param fn called with (key, time of the owner's change, voided ids)
   */
  template <typename FnT>
  void ForEachLogged(clio::run::u64 gen, const FnT &fn) const {
    for (const auto &m : marks_) {
      if (m.second.gen_ == gen) {
        fn(m.first, m.second.at_, std::vector<ChangeId>());
      }
    }
    for (const auto &v : voided_) {
      fn(v.second.key_, ChangedAt(v.second.key_),
         std::vector<ChangeId>{v.first});
    }
  }
  /** @return blobs still owed */
  size_t Pending() const;
  clio::run::u64 Seq() const { return seq_; }
  Clock::time_point Started() const { return started_; }

 private:
  struct Peer {
    bool answered_ = false;
    OwedList list_;
  };
  /** One change in a peer's last list, and when it was made. */
  struct Seen {
    ChangeId id_;
    SteadyNs lo_ = 0;  ///< not before
    SteadyNs hi_ = 0;  ///< not after
  };
  struct SeenList {
    SteadyNs asked_ = 0;
    std::unordered_map<std::string, Seen> blobs_;
  };
  /** The owner's last change of a blob. */
  struct Mark {
    SteadyNs at_ = 0;         ///< when that operation started
    clio::run::u64 gen_ = 0;  ///< log generation it is logged in; 0: none
  };
  struct Voided {
    std::string key_;
    SteadyNs made_ = 0;  ///< when it was voided
  };
  /** @return the owner's change against a stand-in's of [lo, hi] */
  Judgement Compare(const std::string &key, const ChangeId &id, SteadyNs lo,
                    SteadyNs hi) const;

  std::map<clio::run::u32, Peer> peers_;
  std::map<clio::run::u32, SeenList> seen_;  ///< kept between rounds
  std::set<clio::run::u32> unsettled_;
  std::unordered_map<std::string, Mark> marks_;
  std::unordered_map<ChangeId, Voided, ChangeIdHash> voided_;
  /** Hand-backs applied since the round before this one began: when they were
   *  made. A cache above may still flush an older write of the blob. */
  std::unordered_map<std::string, SteadyNs> landed_;
  std::unordered_map<std::string, SteadyNs> landed_before_;
  /** Voided changes per container that made them. */
  std::map<clio::run::u32, size_t> voided_by_;
  size_t prune_min_ = 65536;
  size_t prune_at_ = 65536;
  SteadyNs prune_from_ = 0;  ///< marks older than this may go; 0: none
  /** Blob key -> operations replacing it now. */
  std::unordered_map<std::string, clio::run::u32> replacing_;
  /** Blob key -> pushes being applied now; 0 between two of them. */
  std::unordered_map<std::string, clio::run::u32> landing_;
  clio::run::u64 seq_ = 0;
  Clock::time_point started_{};
  bool open_ = false;       ///< a round is running
  SteadyNs round_at_ = 0;   ///< when its questions could first be sent
};

/**
 * Files that lost an acknowledged write here: a cache had buffered it, and by
 * its flush a stand-in had changed the blob (#1592). Every fsync asks, so a
 * node whose client has not seen a file's latest drop yet fails that fsync.
 * Holds no lock.
 */
class DroppedWrites {
 public:
  /** Tags remembered one by one unless the caller says otherwise. */
  static constexpr size_t kDefaultLimit = 65536;

  /** @param limit tags remembered one by one */
  explicit DroppedWrites(size_t limit = kDefaultLimit) : limit_(limit) {}
  /**
   * A write was dropped.
   * @param tag the blob's tag, as a key
   * @param container this container: ids differ between nodes
   */
  void Note(const std::string &tag, clio::run::u32 container);
  /**
   * @param tag the tag, as a key
   * @return the id of its latest drop, or 0. Past the limit every tag has
   *         one: a false report is better than a missing one.
   */
  clio::run::u64 Latest(const std::string &tag) const;

 private:
  size_t limit_;
  std::unordered_map<std::string, clio::run::u64> latest_;
  clio::run::u64 all_ = 0;  ///< id for every tag not in latest_
  clio::run::u64 made_ = 0;
};

/** OwedBlobs and its lock. Shared, so that an operation still running when
 *  its container goes away can end its hold (OwedHold). */
struct OwedState {
  std::mutex mu_;
  OwedBlobs blobs_;  ///< mu_
  DroppedWrites drops_;  ///< mu_
};

/**
 * One running operation's hold on a blob. Lives in the operation's frame:
 * however that ends -- an error, a cancelled task -- the hold goes, and the
 * blob counts as changed only if OwedBlobs::Changed() was reached.
 */
class OwedHold {
 public:
  OwedHold() = default;
  OwedHold(const OwedHold &) = delete;
  OwedHold &operator=(const OwedHold &) = delete;
  ~OwedHold() { End(); }
  /**
   * The operation changes the blob (state->mu_ held): pushes of it wait.
   * @param state the container's state
   * @param key blob key
   * @param whole it replaces the blob whole, so nothing has to land first
   */
  void ChangeLocked(const std::shared_ptr<OwedState> &state,
                    const std::string &key, bool whole);
  /** The operation applies a hand-back push (state->mu_ held). */
  void LandLocked(const std::shared_ptr<OwedState> &state,
                  const std::string &key);
  /** @return whether the operation is replacing an owed blob */
  bool Replacing() const { return state_ != nullptr && whole_; }
  bool Armed() const { return state_ != nullptr; }
  /** End the hold. Without one, does nothing. */
  void End();

 private:
  std::shared_ptr<OwedState> state_;  ///< null: no hold
  std::string key_;
  bool landing_ = false;
  bool whole_ = false;
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_OWED_BLOBS_H_
