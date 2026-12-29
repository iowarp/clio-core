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
 * GroupCommit (#1615): the bookkeeping that lets concurrent fsyncs share
 * commit rounds. Single-threaded walks through the interleavings that
 * matter; no runtime.
 */

#include "clio_cte/core/group_commit.h"

#include <chrono>
#include <thread>

#include "simple_test.h"

using clio::cte::core::GroupCommit;
using Step = GroupCommit::Step;

namespace {
constexpr uint32_t kErr = 5;
}  // namespace

TEST_CASE("group commit: one round serves every caller that waited for it",
          "[group_commit]") {
  GroupCommit gc;
  uint32_t rc = 99;
  uint64_t synced = 0;
  const uint64_t a = gc.Arrive();
  REQUIRE(gc.Poll(a, rc, synced) == Step::kLead);
  // Arrived while a's round runs: that round may have taken its cut before
  // their records, so they need the next one.
  const uint64_t b = gc.Arrive();
  const uint64_t c = gc.Arrive();
  REQUIRE(b == a + 1);
  REQUIRE(gc.Poll(b, rc, synced) == Step::kWait);
  gc.Finish(0, 1);
  REQUIRE(gc.Poll(a, rc, synced) == Step::kDone);
  REQUIRE(rc == 0);
  REQUIRE(synced == 1);
  // b leads the next round, c shares it.
  REQUIRE(gc.Poll(b, rc, synced) == Step::kLead);
  REQUIRE(gc.Poll(c, rc, synced) == Step::kWait);
  gc.Finish(0, 2);
  REQUIRE(gc.Poll(c, rc, synced) == Step::kDone);
  REQUIRE(rc == 0);
  REQUIRE(synced == 2);
  REQUIRE(gc.Poll(b, rc, synced) == Step::kDone);
}

TEST_CASE("group commit: a failed round fails every caller it covered",
          "[group_commit]") {
  GroupCommit gc;
  uint32_t rc = 0;
  uint64_t synced = 0;
  const uint64_t lead = gc.Arrive();
  REQUIRE(gc.Poll(lead, rc, synced) == Step::kLead);
  gc.Finish(0, 1);
  const uint64_t a = gc.Arrive();
  const uint64_t b = gc.Arrive();
  REQUIRE(gc.Poll(a, rc, synced) == Step::kLead);
  gc.Finish(kErr, 1);  // the device sync failed
  // A caller that arrives now starts a fresh round, which succeeds.
  const uint64_t late = gc.Arrive();
  REQUIRE(late == a + 1);
  REQUIRE(gc.Poll(late, rc, synced) == Step::kLead);
  gc.Finish(0, 1);
  REQUIRE(gc.Poll(late, rc, synced) == Step::kDone);
  REQUIRE(rc == 0);
  // b was covered by the failed round. It polls only now, after a later
  // round succeeded: it must still get the error (the kernel may have
  // dropped its pages; the later sync says nothing about them).
  rc = 0;
  REQUIRE(gc.Poll(b, rc, synced) == Step::kDone);
  REQUIRE(rc == kErr);
  rc = 0;
  REQUIRE(gc.Poll(a, rc, synced) == Step::kDone);
  REQUIRE(rc == kErr);
}

TEST_CASE("group commit: a caller that polls very late errs on the safe side",
          "[group_commit]") {
  GroupCommit gc;
  uint32_t rc = 0;
  uint64_t synced = 0;
  const uint64_t slow = gc.Arrive();
  REQUIRE(gc.Poll(slow, rc, synced) == Step::kLead);
  gc.Finish(kErr, 0);
  // Far more rounds than the history keeps.
  for (int i = 0; i < 200; ++i) {
    const uint64_t n = gc.Arrive();
    REQUIRE(gc.Poll(n, rc, synced) == Step::kLead);
    gc.Finish(0, 1);
  }
  rc = 0;
  REQUIRE(gc.Poll(slow, rc, synced) == Step::kDone);
  REQUIRE(rc == kErr);
}

TEST_CASE("group commit: a leader that goes away does not strand its waiters",
          "[group_commit]") {
  GroupCommit gc;
  uint32_t rc = 0;
  uint64_t synced = 0;
  const uint64_t a = gc.Arrive();
  REQUIRE(gc.Poll(a, rc, synced) == Step::kLead);
  const uint64_t b = gc.Arrive();
  REQUIRE(gc.Poll(b, rc, synced) == Step::kWait);
  gc.Abandon();  // the leader's coroutine was destroyed mid-round
  // Nobody got a result from the abandoned round; a waiter leads anew.
  REQUIRE(gc.Poll(b, rc, synced) == Step::kLead);
  gc.Finish(0, 1);
  // a needed the abandoned round. The new one started after a arrived, so
  // it covers a too -- but b's need was one past it: b waits for another.
  REQUIRE(gc.Poll(a, rc, synced) == Step::kDone);
  REQUIRE(rc == 0);
  REQUIRE(gc.Poll(b, rc, synced) == Step::kLead);
  gc.Finish(0, 1);
  REQUIRE(gc.Poll(b, rc, synced) == Step::kDone);
  REQUIRE(rc == 0);
}

TEST_CASE("group commit: callers that arrive during a pause share one round",
          "[group_commit]") {
  constexpr std::chrono::milliseconds kPause(200);
  GroupCommit gc;
  uint32_t rc = 0;
  uint64_t synced = 0;
  const uint64_t a = gc.Arrive();
  REQUIRE(gc.Poll(a, rc, synced) == Step::kLead);
  gc.Finish(0, 1, kPause);
  // The round that ended is reported at once; the next one waits.
  REQUIRE(gc.Poll(a, rc, synced) == Step::kDone);
  const uint64_t b = gc.Arrive();
  REQUIRE(gc.Poll(b, rc, synced) == Step::kWait);
  const uint64_t c = gc.Arrive();
  REQUIRE(c == b);
  std::this_thread::sleep_for(2 * kPause);
  REQUIRE(gc.Poll(c, rc, synced) == Step::kLead);
  gc.Finish(kErr, 1);
  REQUIRE(gc.Poll(b, rc, synced) == Step::kDone);
  REQUIRE(rc == kErr);
  // No pause was asked for this time.
  const uint64_t d = gc.Arrive();
  REQUIRE(gc.Poll(d, rc, synced) == Step::kLead);
  gc.Finish(0, 1);
}

TEST_CASE("group commit: a pause that is ended lets the next round start",
          "[group_commit]") {
  GroupCommit gc;
  uint32_t rc = 0;
  uint64_t synced = 0;
  const uint64_t first = gc.Arrive();
  REQUIRE(gc.Poll(first, rc, synced) == GroupCommit::Step::kLead);
  gc.Finish(0, 1, std::chrono::milliseconds(60000));
  const uint64_t second = gc.Arrive();
  REQUIRE(gc.Poll(second, rc, synced) == GroupCommit::Step::kWait);
  gc.EndPause();
  // It still takes a round of its own, never the result of the one before.
  REQUIRE(gc.Poll(second, rc, synced) == GroupCommit::Step::kLead);
  gc.Finish(5, 1);
  REQUIRE(gc.Poll(second, rc, synced) == GroupCommit::Step::kDone);
  REQUIRE(rc == 5);
}

SIMPLE_TEST_MAIN()
