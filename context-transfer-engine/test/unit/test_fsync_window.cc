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
 * @file test_fsync_window.cc
 * Issue #1498: the fuse_cte (filesystem module) fsync decided whether a node
 * died during a file's unsynced-write window by comparing a runtime's
 * wall-clock SyncTagTask::liveness_change_ns_ with the client's own wall
 * clock. These cases model a cluster whose nodes' wall clocks disagree and
 * show that comparison deciding wrongly both ways under skew, while the
 * one-clock rule (fsync_window.h: the runtime's age placed back from the
 * client's steady receive time) decides right.
 */

#include <cstdint>

#include "clio_cte/filesystem/fsync_window.h"
#include "simple_test.h"

namespace {

using u64 = std::uint64_t;
namespace cfs = clio::cte::filesystem;

constexpr u64 kSec = 1000000000ull;
constexpr u64 kMs = 1000000ull;

/**
 * One scenario on a true timeline (ns). The client's wall clock reads true
 * time; the answering runtime's wall clock reads true time + skew; the
 * client's steady clock has an unrelated epoch.
 */
struct Scenario {
  u64 window_open;   /**< true time of the file's first unsynced write */
  u64 peer_last;     /**< true time the dead peer was last heard from */
  u64 answered;      /**< true time the runtime stamped its reply */
  u64 transit;       /**< reply transit to the client */
  long long skew;    /**< runtime wall clock minus true time */
};

/** Client steady-clock epoch: steady reads true time + this. */
constexpr u64 kSteadyEpoch = 777 * kSec;

/** @return the runtime's wall clock at true time t */
u64 RuntimeWall(const Scenario &s, u64 t) {
  return static_cast<u64>(static_cast<long long>(t) + s.skew);
}

/**
 * The pre-#1498 rule: the runtime's wall-clock liveness change against the
 * client's wall-clock window start.
 * @param s the scenario
 * @return true when it reported EIO
 */
bool OldRuleEio(const Scenario &s) {
  const u64 liveness_change_ns = RuntimeWall(s, s.peer_last);
  const u64 opened_wall = s.window_open;  // client wall == true time
  return liveness_change_ns >= opened_wall;
}

/**
 * The #1498 rule: the runtime reports an age on its own clock; the client
 * places it back from its steady receive time and judges on that clock.
 * @param s the scenario
 * @return true when it reports EIO
 */
bool NewRuleEio(const Scenario &s) {
  // Runtime side (core_runtime.cc SyncTag): now - change, both its clock.
  const u64 age = RuntimeWall(s, s.answered) - RuntimeWall(s, s.peer_last);
  // Client side (filesystem_client.cc): everything on its steady clock.
  const u64 opened = s.window_open + kSteadyEpoch;
  const u64 recv = s.answered + s.transit + kSteadyEpoch;
  const u64 death = cfs::LivenessAgeToLocalNs(age, recv);
  return cfs::UnsyncedWindowLost(true, false, opened, death);
}

}  // namespace

TEST_CASE("missed loss: peer died in the window, runtime clock behind",
          "[fsync_window][1498]") {
  // Window opens at 100 s; the peer is last heard from at 101 s; the
  // answering runtime's wall clock runs 5 s behind the client's.
  Scenario s{100 * kSec, 101 * kSec, 102 * kSec, 1 * kMs, -5LL * 1000000000};
  REQUIRE_FALSE(OldRuleEio(s));  // the bug: fsync reports success
  REQUIRE(NewRuleEio(s));        // the fix: EIO
}

TEST_CASE("false EIO: peer died before the window, runtime clock ahead",
          "[fsync_window][1498]") {
  // open_handle_survives_home_loss: the home is last heard from at 99 s,
  // the file is written after it died (100 s). Runtime clock 5 s ahead.
  Scenario s{100 * kSec, 99 * kSec, 102 * kSec, 1 * kMs, 5LL * 1000000000};
  REQUIRE(OldRuleEio(s));       // the bug: a spurious EIO
  REQUIRE_FALSE(NewRuleEio(s)); // the fix: success
}

TEST_CASE("no skew: both rules agree", "[fsync_window][1498]") {
  Scenario in{100 * kSec, 101 * kSec, 102 * kSec, 1 * kMs, 0};
  REQUIRE(OldRuleEio(in));
  REQUIRE(NewRuleEio(in));
  Scenario before{100 * kSec, 99 * kSec, 102 * kSec, 1 * kMs, 0};
  REQUIRE_FALSE(OldRuleEio(before));
  REQUIRE_FALSE(NewRuleEio(before));
}

TEST_CASE("the new rule is skew-independent", "[fsync_window][1498]") {
  for (long long skew_s = -60; skew_s <= 60; skew_s += 7) {
    const long long skew = skew_s * 1000000000LL;
    Scenario in{100 * kSec, 101 * kSec, 102 * kSec, 1 * kMs, skew};
    Scenario before{100 * kSec, 99 * kSec, 102 * kSec, 1 * kMs, skew};
    REQUIRE(NewRuleEio(in));
    REQUIRE_FALSE(NewRuleEio(before));
  }
}

TEST_CASE("transit only makes the death look later", "[fsync_window]") {
  // Peer last heard 1 ms before the window opened, reply transit 2 ms: the
  // placed-back death lands inside the window -- conservative EIO, never a
  // missed loss.
  Scenario s{100 * kSec, 100 * kSec - 1 * kMs, 102 * kSec, 2 * kMs, 0};
  REQUIRE(NewRuleEio(s));
}

TEST_CASE("decision edges", "[fsync_window]") {
  const u64 open = 50 * kSec;
  // No unsynced writes: never EIO.
  REQUIRE_FALSE(cfs::UnsyncedWindowLost(false, true, open, open + 1));
  // A node still down and not declared dead: EIO.
  REQUIRE(cfs::UnsyncedWindowLost(true, true, open, 0));
  // No peer ever died.
  REQUIRE(cfs::LivenessAgeToLocalNs(cfs::kNoLivenessAge, open) == 0);
  REQUIRE_FALSE(cfs::UnsyncedWindowLost(true, false, open, 0));
  // An age longer than this node's uptime: dated to the beginning of time,
  // before any window.
  REQUIRE(cfs::LivenessAgeToLocalNs(open + 5, open) == 1);
  REQUIRE_FALSE(cfs::UnsyncedWindowLost(true, false, open, 1));
  // A death at the very instant the window opened counts.
  REQUIRE(cfs::UnsyncedWindowLost(true, false, open, open));
}

SIMPLE_TEST_MAIN()
