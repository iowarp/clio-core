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
 * The rules a returning owner follows for blobs stand-ins changed while it
 * was cut off (#1564): whose list it waits for, which blobs it holds, and
 * what ends a hold. No runtime.
 */

#include <clio_cte/replication/owed_blobs.h>

#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "simple_test.h"

using clio::cte::replication::OwedBlobs;
using clio::cte::replication::OwedList;
using Verdict = OwedBlobs::Verdict;
using u32 = clio::run::u32;
using u64 = clio::run::u64;

namespace {
constexpr u64 kSec = 1000000000ull;
constexpr u64 kNow = 1000 * kSec;

/** A list of one blob changed `age_s` seconds ago, `cover` bytes long. */
OwedList OneBlob(const std::string &key, u64 age_s, u64 cover,
                 std::set<u32> stood_in) {
  OwedList l;
  l.blobs_[key] = {cover, age_s * kSec + 1};
  l.stood_in_ = std::move(stood_in);
  return l;
}

/** Peers 0 and 2 of owner 1, with a settable set of live containers. */
struct Round {
  OwedBlobs owed;
  std::set<u32> live{0, 2};
  std::vector<u32> missing;
  Round() { owed.Begin(1, {0, 2}, OwedBlobs::Clock::now(), true); }
  bool Alive(u32 c) const { return live.count(c) != 0; }
  bool ListsIn() {
    return owed.ListsIn([this](u32 c) { return Alive(c); }, &missing);
  }
  Verdict Check(const std::string &key) {
    return owed.Check(key, ListsIn(), [this](u32 c) { return Alive(c); });
  }
};
}  // namespace

TEST_CASE("OwedList wire form", "[owed]") {
  OwedList a = OneBlob("3.7.12", 5, 1 << 20, {0, 2});
  a.blobs_["4.1.x"] = {~0ull, 0};
  OwedList b;
  REQUIRE(OwedList::Decode(a.Encode(), &b));
  REQUIRE(b.stood_in_ == a.stood_in_);
  REQUIRE(b.blobs_.size() == 2);
  REQUIRE(b.blobs_["3.7.12"].cover_ == (1u << 20));
  REQUIRE(b.blobs_["3.7.12"].age_plus_one_ == 5 * kSec + 1);
  const std::string s = a.Encode();
  REQUIRE(!OwedList::Decode(s.substr(0, s.size() - 1), &b));
  REQUIRE(!OwedList::Decode("", &b));
}

TEST_CASE("Only the owed blob is held, until it lands", "[owed]") {
  Round r;
  REQUIRE(r.Check("a") == Verdict::kWait);  // nobody answered yet
  r.owed.Answer(0, OwedList(), kNow);
  REQUIRE(r.Check("a") == Verdict::kWait);  // 2 is alive: ask it too
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Check("b") == Verdict::kGo);
  REQUIRE(r.owed.MustAsk(2));
  REQUIRE(!r.owed.MustAsk(0));
  r.owed.Answer(2, OwedList(), kNow);
  REQUIRE(r.Check("a") == Verdict::kGo);
  REQUIRE(r.owed.Pending() == 0);
}

TEST_CASE("A peer that was down all along is not waited for", "[owed]") {
  Round r;
  r.live = {0};
  REQUIRE(r.Check("a") == Verdict::kWait);
  OwedList none;
  none.stood_in_ = {0};
  r.owed.Answer(0, none, kNow);
  REQUIRE(r.Check("a") == Verdict::kGo);
}

TEST_CASE("A dead stand-in that never listed is waited for", "[owed]") {
  Round r;
  r.live = {0};
  OwedList names2;
  names2.stood_in_ = {2};
  r.owed.Answer(0, names2, kNow);
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.missing == std::vector<u32>{2});
  r.owed.GiveUp(2);  // the time limit
  REQUIRE(r.Check("a") == Verdict::kGo);
}

TEST_CASE("EIO lasts only while the holder is down", "[owed]") {
  Round r;
  r.owed.Answer(0, OwedList(), kNow);
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  r.live = {0};
  REQUIRE(r.Check("a") == Verdict::kLost);
  REQUIRE(r.Check("b") == Verdict::kGo);
  r.owed.Begin(2, {0, 2}, OwedBlobs::Clock::now(), false);
  REQUIRE(r.Check("a") == Verdict::kLost);  // a new notice forgets nothing
  r.live = {0, 2};
  REQUIRE(r.Check("a") == Verdict::kWait);
}

TEST_CASE("A write that replaces the blob ends the hold", "[owed]") {
  Round r;
  r.owed.Answer(0, OwedList(), kNow);
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  REQUIRE(!r.owed.Replaces("a", 1, 200, 0));   // not from the start
  REQUIRE(!r.owed.Replaces("a", 0, 99, 0));    // the stand-in wrote further
  REQUIRE(!r.owed.Replaces("a", 0, 100, 150)); // the copy here is longer
  REQUIRE(r.owed.Replaces("a", 0, 100, 100));
  r.owed.Supersede("a", kNow);
  REQUIRE(r.Check("a") == Verdict::kGo);
  // The old change stays refused, however late it comes ...
  REQUIRE(r.owed.Superseded("a", 3605 * kSec + 1, kNow + 3600 * kSec));
  r.owed.Answer(2, OneBlob("a", 65, 100, {2}), kNow + 60 * kSec);
  REQUIRE(r.Check("a") == Verdict::kGo);
  // ... but a change from a later absence must land.
  REQUIRE(!r.owed.Superseded("a", 5 * kSec + 1, kNow + 60 * kSec));
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow + 60 * kSec);
  REQUIRE(r.Check("a") == Verdict::kWait);
}

TEST_CASE("A failed replacement keeps the blob owed", "[owed]") {
  Round r;
  r.owed.Answer(0, OwedList(), kNow);
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  r.owed.BeginReplace("a");
  REQUIRE(r.owed.Replacing("a"));               // a push is put off
  REQUIRE(r.Check("a") == Verdict::kWait);      // others wait for the outcome
  REQUIRE(!r.owed.Superseded("a", 6 * kSec + 1, kNow + kSec));
  r.owed.EndReplace("a", false, kNow);
  REQUIRE(!r.owed.Replacing("a"));
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(!r.owed.Superseded("a", 6 * kSec + 1, kNow + kSec));  // may land
  // Two at once: pushes are put off until both ended; one success is enough.
  r.owed.BeginReplace("a");
  r.owed.BeginReplace("a");
  r.owed.EndReplace("a", true, kNow);
  REQUIRE(r.owed.Replacing("a"));
  REQUIRE(r.Check("a") == Verdict::kGo);
  r.owed.EndReplace("a", false, kNow);
  REQUIRE(!r.owed.Replacing("a"));
  REQUIRE(r.owed.Superseded("a", 6 * kSec + 1, kNow + kSec));
}

TEST_CASE("A change listed while it is replaced stays owed", "[owed]") {
  Round r;
  r.owed.Answer(0, OwedList(), kNow);
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  r.owed.BeginReplace("a");
  r.owed.Answer(2, OneBlob("a", 1, 200, {2}), kNow + 3 * kSec);
  r.owed.EndReplace("a", true, kNow);
  REQUIRE(r.Check("a") == Verdict::kWait);
}

TEST_CASE("A blob is not replaced under a hand-back", "[owed]") {
  Round r;
  auto alive = [&r](u32 c) { return r.Alive(c); };
  r.owed.Answer(0, OwedList(), kNow);
  r.owed.Answer(2, OneBlob("a", 5, 100, {2}), kNow);
  REQUIRE(r.owed.MayReplace("a", false, true, alive));
  r.owed.BeginLanding("a");
  REQUIRE(!r.owed.MayReplace("a", false, true, alive));
  REQUIRE(!r.owed.MayReplace("a", true, true, alive));
  r.owed.EndLanding("a");
  // Between two pushes the closing truncate is still to come.
  REQUIRE(!r.owed.MayReplace("a", false, true, alive));
  REQUIRE(r.owed.MayReplace("a", true, true, alive));
  r.live = {0};  // its holder died half way: nothing more will come
  REQUIRE(r.owed.MayReplace("a", false, true, alive));
  r.live = {0, 2};
  r.owed.Answer(2, OwedList(), kNow);  // handed back
  REQUIRE(r.owed.MayReplace("a", false, true, alive));
  REQUIRE(r.Check("a") == Verdict::kGo);
}

TEST_CASE("A hold ends with its operation", "[owed]") {
  using clio::cte::replication::OwedHold;
  using clio::cte::replication::OwedState;
  auto st = std::make_shared<OwedState>();
  st->blobs_.Begin(1, {0}, OwedBlobs::Clock::now(), true);
  st->blobs_.Answer(0, OneBlob("a", 5, 100, {0}), kNow);
  {
    OwedHold h;  // the operation is cancelled: never Succeed()
    { std::lock_guard<std::mutex> g(st->mu_); h.ReplaceLocked(st, "a", kNow); }
    REQUIRE(st->blobs_.Replacing("a"));
    REQUIRE(h.Replacing());
  }
  REQUIRE(!st->blobs_.Replacing("a"));
  REQUIRE(st->blobs_.Pending() == 1);
  std::weak_ptr<OwedState> gone = st;
  {
    OwedHold h;
    { std::lock_guard<std::mutex> g(st->mu_); h.ReplaceLocked(st, "a", kNow); }
    st.reset();  // the container goes away first
    h.Succeed();
  }
  REQUIRE(gone.expired());
}

TEST_CASE("An unknown length is never replaced", "[owed]") {
  Round r;
  r.owed.Answer(2, OneBlob("a", 5, ~0ull, {2}), kNow);
  REQUIRE(!r.owed.Replaces("a", 0, 1ull << 40, 0));
}

SIMPLE_TEST_MAIN()
