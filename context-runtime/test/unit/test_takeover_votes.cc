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

/**
 * TakeoverVotes: when a node may stand in for one it no longer hears.
 * A small cluster on a simulated clock (ms): every step of 500 ms each node
 * hears those it has a working link to and passes on what it knows.
 */

#include "clio_runtime/takeover_votes.h"

#include <set>
#include <utility>

#include "../simple_test.h"

using clio::run::TakeoverVotes;
using clio::run::u64;
using Right = TakeoverVotes::Right;

namespace {

constexpr u64 kSilence = 30000;
constexpr u64 kGrace = 3000;
constexpr u64 kStep = 500;

/** Nodes, links and what each node decided about each other one. */
class Cluster {
 public:
  explicit Cluster(size_t n) : up_(n, true), votes_(n), right_(n) {
    for (size_t i = 0; i < n; ++i) {
      ids_.push_back(i + 10);  // ids are not indices
      index_[i + 10] = i;
      Start(i);
    }
    Run(kSilence + 5000);
  }
  /** (Re)start node i: it forgets everything. */
  void Start(size_t i) {
    up_[i] = true;
    votes_[i].Reset(up_.size(), i, kSilence, kGrace, now_);
    right_[i].assign(up_.size(), Right::kRefused);
  }
  void Kill(size_t i) { up_[i] = false; }
  void Cut(size_t a, size_t b) { cut_.insert(std::minmax(a, b)); }
  void Heal(size_t a, size_t b) { cut_.erase(std::minmax(a, b)); }
  bool Linked(size_t a, size_t b) const {
    return a != b && up_[a] && up_[b] && cut_.count(std::minmax(a, b)) == 0;
  }
  void Run(u64 ms) {
    for (const u64 end = now_ + ms; now_ < end;) {
      now_ += kStep;
      for (size_t i = 0; i < up_.size(); ++i) {
        for (size_t j = 0; j < up_.size(); ++j) {
          if (!Linked(i, j)) continue;
          votes_[i].Report(j, votes_[j].Encode(ids_, now_).c_str(), index_);
          votes_[i].Heard(j, now_);
        }
      }
      for (size_t i = 0; i < up_.size(); ++i) Decide(i);
    }
  }
  /** Whether `node` may stand in for `home`. */
  bool May(size_t node, size_t home) const {
    return TakeoverVotes::Allows(right_[node][home]);
  }
  /** Whether a vote still missing could let `node` stand in for `home`. */
  bool Undecided(size_t node, size_t home) const {
    return right_[node][home] == Right::kUndecided;
  }
  /** `node` learns that `home` announced its shutdown: it holds it dead from
   *  now on, however long it still answers. */
  void Announce(size_t home, size_t node) {
    right_[node][home] = Right::kAnnounced;
    left_.insert({node, home});
  }

 private:
  void Decide(size_t i) {
    for (size_t j = 0; up_[i] && j < up_.size(); ++j) {
      if (j == i) continue;
      if (votes_[i].Own(j, now_) == TakeoverVotes::View::kHears &&
          left_.count({i, j}) == 0) {
        right_[i][j] = Right::kRefused;  // alive again, as after a rejoin
        continue;
      }
      right_[i][j] = votes_[i].Decide(votes_[i].Count(j, now_), right_[i][j]);
    }
  }
  u64 now_ = 1000;
  std::vector<bool> up_;
  std::vector<TakeoverVotes> votes_;
  std::vector<std::vector<Right>> right_;
  std::set<std::pair<size_t, size_t>> left_;  ///< (who knows, who leaves)
  std::vector<u64> ids_;
  std::unordered_map<u64, size_t> index_;
  std::set<std::pair<size_t, size_t>> cut_;
};

}  // namespace

TEST_CASE("TakeoverVotes - a dead node is taken over at once", "[votes]") {
  for (size_t n : {2, 3, 4, 5}) {
    Cluster c(n);
    c.Kill(0);
    c.Run(kSilence - 1000);
    REQUIRE(!c.May(1, 0));
    c.Run(2500);  // one round for the silence, one for the votes
    for (size_t i = 1; i < n; ++i) REQUIRE(c.May(i, 0));
  }
}

TEST_CASE("TakeoverVotes - one broken link gives no second home", "[votes]") {
  for (size_t n : {3, 4, 5}) {
    Cluster c(n);
    c.Cut(0, 1);
    c.Run(10 * kSilence);
    REQUIRE(!c.May(1, 0));
    REQUIRE(!c.May(0, 1));
    c.Kill(0);  // now it is dead: the others notice, and it is taken over
    c.Run(kSilence + 1500);
    REQUIRE(c.May(1, 0));
  }
}

TEST_CASE("TakeoverVotes - a home that reaches only one node", "[votes]") {
  Cluster four(4);  // the home and node 2 are half: it may go on serving
  four.Cut(0, 1);
  four.Cut(0, 3);
  four.Run(10 * kSilence);
  REQUIRE(!four.May(1, 0));
  REQUIRE(!four.May(3, 0));

  Cluster five(5);  // two of five: the other three take over
  five.Cut(0, 1);
  five.Cut(0, 3);
  five.Cut(0, 4);
  five.Run(kSilence + 1500);
  REQUIRE(five.May(1, 0));
  REQUIRE(!five.May(2, 0));

  Cluster dead(5);  // two against two, one dead: neither side has half
  dead.Kill(4);
  dead.Cut(0, 1);
  dead.Cut(0, 3);
  dead.Run(10 * kSilence);
  REQUIRE(!dead.May(1, 0));
}

TEST_CASE("TakeoverVotes - a cut-off node takes over nobody", "[votes]") {
  Cluster c(4);
  for (size_t i = 1; i < 4; ++i) c.Cut(0, i);
  c.Run(10 * kSilence);
  for (size_t i = 1; i < 4; ++i) {
    REQUIRE(!c.May(0, i));
    REQUIRE(c.May(i, 0));
  }
}

TEST_CASE("TakeoverVotes - two of four nodes die", "[votes]") {
  Cluster c(4);
  c.Kill(0);
  c.Run(5000);
  c.Kill(3);
  c.Run(kSilence + 1500);
  REQUIRE(c.May(1, 0));
  REQUIRE(c.May(1, 3));
  REQUIRE(c.May(2, 0));
}

TEST_CASE("TakeoverVotes - a node that has just started is no vote",
          "[votes]") {
  Cluster c(4);
  c.Cut(0, 1);
  c.Cut(0, 3);
  c.Run(kSilence + 5000);
  // Node 2 hears the home, restarts and cannot say for a while. Its silence
  // about the home must not count, not even for the moment before it hears.
  c.Start(2);
  c.Cut(0, 2);
  c.Run(kSilence - 2000);
  REQUIRE(!c.May(1, 0));
  c.Run(4000);
  REQUIRE(c.May(1, 0));
}

TEST_CASE("TakeoverVotes - a restart elsewhere does not end a takeover",
          "[votes]") {
  Cluster c(4);
  c.Kill(0);
  c.Run(kSilence + 1500);
  REQUIRE(c.May(1, 0));
  c.Start(2);
  for (int i = 0; i < 80; ++i) {
    c.Run(kStep);
    REQUIRE(c.May(1, 0));
  }
}

TEST_CASE("TakeoverVotes - the stand-in stops when others hear the home",
          "[votes]") {
  Cluster c(4);
  for (size_t i = 1; i < 4; ++i) c.Cut(0, i);
  c.Run(kSilence + 1500);
  REQUIRE(c.May(1, 0));
  c.Heal(0, 2);  // node 1 still does not hear it
  c.Run(1500);
  REQUIRE(!c.May(1, 0));
}

TEST_CASE("TakeoverVotes - an announced shutdown is never taken back",
          "[votes]") {
  for (size_t n : {3, 4, 5}) {
    Cluster c(n);
    for (size_t i = 1; i < n; ++i) c.Announce(0, i);
    c.Run(5000);  // it drains, and still answers
    REQUIRE(c.May(1, 0));
    // Node 1 hears it last 1 s before the others do.
    c.Cut(0, 1);
    c.Run(1000);
    c.Kill(0);
    for (u64 ms = 0; ms < 2 * kSilence; ms += kStep) {
      c.Run(kStep);
      REQUIRE(c.May(1, 0));
    }
  }
}

TEST_CASE("TakeoverVotes - a node that left and came back for others only",
          "[votes]") {
  Cluster c(4);
  for (size_t i = 1; i < 4; ++i) c.Announce(0, i);
  c.Cut(0, 1);  // it restarts at once, and node 1 cannot reach it
  c.Start(0);
  c.Run(kSilence + kGrace + 1000);
  REQUIRE(!c.May(1, 0));
}

TEST_CASE("TakeoverVotes - undecided while a restarted node may still say it",
          "[votes]") {
  Cluster c(3);
  c.Kill(0);
  c.Run(kSilence / 2);
  c.Start(2);
  c.Run(kSilence / 2 + 1000);
  REQUIRE(!c.May(1, 0));
  REQUIRE(c.Undecided(1, 0));
  c.Run(kSilence / 2 + 1000);
  REQUIRE(c.May(1, 0));

  Cluster four(4);  // one broken link: no vote is missing, none will come
  four.Cut(0, 1);
  four.Run(2 * kSilence);
  REQUIRE(!four.May(1, 0));
  REQUIRE(!four.Undecided(1, 0));
}

SIMPLE_TEST_MAIN()
