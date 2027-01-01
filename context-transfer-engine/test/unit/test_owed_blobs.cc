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

using clio::cte::replication::ChangeId;
using clio::cte::replication::ChangeIds;
using clio::cte::replication::DroppedWrites;
using clio::cte::replication::OwedBlobs;
using clio::cte::replication::OwedList;
using clio::cte::replication::SteadyNow;
using clio::cte::replication::SteadyNs;
using Lists = OwedBlobs::Lists;
using Judgement = OwedBlobs::Judgement;
using Verdict = OwedBlobs::Verdict;
using u32 = clio::run::u32;
using u64 = clio::run::u64;

namespace {
constexpr SteadyNs kSec = 1000000000ll;
/** The store every peer has unless a test says otherwise. */
constexpr u64 kStore = 9;
/** Every time here is seconds after this, which the first round precedes. */
const SteadyNs kNow = SteadyNow() + 3600 * kSec;

/** @return the k-th change container 2 made */
ChangeId Change(u64 k) { return ChangeId{(2ull << 48) | 77, k}; }

/** An answer of a container that would know of marks. */
OwedList Nothing() {
  OwedList l;
  l.vouches_ = true;
  l.store_ = kStore;
  return l;
}

/** The same, with a mark that names `holder`, whose store is `store`. */
OwedList Marked(u32 holder, u64 store = kStore) {
  OwedList l = Nothing();
  OwedList::Mark m;
  m.holder_ = holder;
  m.store_ = store;
  m.token_ = Change(3);
  l.marks_.push_back(m);
  return l;
}

/** A list of one blob changed `age_s` seconds ago, `cover` bytes long. */
OwedList OneBlob(const std::string &key, u64 age_s, u64 cover,
                 ChangeId id = Change(1)) {
  OwedList l = Nothing();
  l.blobs_[key] = {cover, age_s * kSec + 1, id, false};
  return l;
}

/** Peers 0 and 2 of owner 1, with a settable set of live containers. */
struct Round {
  OwedBlobs owed;
  std::set<u32> live{0, 2};
  std::set<u32> missing, accepted;
  bool marked = true;
  Round() { owed.Begin(1, {0, 2}, OwedBlobs::Clock::now(), true); }
  bool Alive(u32 c) const { return live.count(c) != 0; }
  Lists Known() {
    return owed.Known([this](u32 c) { return Alive(c); }, marked, accepted,
                      &missing);
  }
  bool ListsIn() { return Known() == Lists::kIn; }
  /** `peer` answers at once, at kNow + at_s. */
  void Answer(u32 peer, const OwedList &l, SteadyNs at_s = 0) {
    owed.Answer(peer, l, kNow + at_s * kSec, kNow + at_s * kSec);
  }
  /** A push of change `id`, `age_s` old, arrives at kNow + at_s. */
  Judgement Push(const std::string &key, ChangeId id, u64 age_s,
                 SteadyNs at_s) {
    SteadyNs lo = 0, hi = 0;
    return owed.Judge(key, id, age_s * kSec + 1, kNow + at_s * kSec, &lo, &hi);
  }
  Verdict Check(const std::string &key) {
    return owed.Check(key, ListsIn(), [this](u32 c) { return Alive(c); });
  }
};
}  // namespace

TEST_CASE("OwedList wire form", "[owed]") {
  OwedList a = OneBlob("3.7.12", 5, 1 << 20);
  a.marks_ = Marked(2, 7).marks_;
  a.store_ = 41;
  a.blobs_["4.1.x"] = {~0ull, 0, Change(9), true};
  OwedList b;
  REQUIRE(OwedList::Decode(a.Encode(), &b));
  REQUIRE(b.vouches_);
  REQUIRE(b.store_ == 41);
  REQUIRE(b.marks_.size() == 1);
  REQUIRE(b.marks_[0].holder_ == 2);
  REQUIRE(b.marks_[0].store_ == 7);
  REQUIRE(b.marks_[0].token_ == Change(3));
  REQUIRE(b.blobs_.size() == 2);
  REQUIRE(b.blobs_["3.7.12"].cover_ == (1u << 20));
  REQUIRE(b.blobs_["3.7.12"].age_plus_one_ == 5ull * kSec + 1);
  REQUIRE(b.blobs_["3.7.12"].id_ == Change(1));
  REQUIRE(!b.blobs_["3.7.12"].meta_);
  REQUIRE(b.blobs_["4.1.x"].id_ == Change(9));
  REQUIRE(b.blobs_["4.1.x"].meta_);
  const std::string s = a.Encode();
  REQUIRE(!OwedList::Decode(s.substr(0, s.size() - 1), &b));
  REQUIRE(!OwedList::Decode("", &b));
  // What a node from before change ids sends when it owes nothing.
  REQUIRE(!OwedList::Decode(std::string(4, '\0'), &b));
}

TEST_CASE("Written ranges round trip", "[owed]") {
  using clio::cte::replication::GetRanges;
  using clio::cte::replication::PutRanges;
  using clio::cte::replication::WrittenRange;
  std::string s = "x";
  PutRanges(&s, {});
  PutRanges(&s, {{4096, 100, 7}, {1 << 20, 5, 9}});
  size_t off = 1;
  std::vector<WrittenRange> r;
  REQUIRE(GetRanges(s, &off, &r));
  REQUIRE(r.empty());
  const size_t second = off;
  REQUIRE(GetRanges(s, &off, &r));
  REQUIRE(off == s.size());
  REQUIRE(r.size() == 2);
  REQUIRE(r[1].off_ == (1u << 20));
  REQUIRE(r[0].size_ == 100);
  REQUIRE(r[1].when_ == 9);
  off = second;
  REQUIRE(!GetRanges(s.substr(0, s.size() - 1), &off, &r));
}

TEST_CASE("A late flush loses against a newer change", "[owed]") {
  Round r;
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));  // made at kNow - 5 s
  REQUIRE(r.owed.NewerThan("a", kNow - 6 * kSec));
  REQUIRE(!r.owed.NewerThan("a", kNow - 4 * kSec));
  REQUIRE(!r.owed.NewerThan("b", kNow - 6 * kSec));
  // Handed back and no longer listed: still newer, in the next round too.
  r.owed.NoteLanded("a", kNow - 5 * kSec);
  r.Answer(2, OwedList(), 1);
  REQUIRE(r.owed.NewerThan("a", kNow - 6 * kSec));
  r.owed.EndRound();
  r.owed.Begin(2, {0, 2}, OwedBlobs::Clock::now(), true);
  REQUIRE(r.owed.NewerThan("a", kNow - 6 * kSec));
  r.owed.Begin(3, {0, 2}, OwedBlobs::Clock::now(), true);
  REQUIRE(!r.owed.NewerThan("a", kNow - 6 * kSec));
}

TEST_CASE("A dropped write has an id until a newer drop", "[owed]") {
  DroppedWrites d(2);
  REQUIRE(d.Latest("a") == 0);
  d.Note("a", 1);
  const clio::run::u64 first = d.Latest("a");
  REQUIRE(first != 0);
  REQUIRE(d.Latest("a") == first);
  REQUIRE(d.Latest("b") == 0);
  d.Note("a", 1);
  REQUIRE(d.Latest("a") != first);
  DroppedWrites other;
  other.Note("a", 2);
  REQUIRE(other.Latest("a") != d.Latest("a"));
  // Past the limit no drop is forgotten: every tag reports one.
  d.Note("b", 1);
  d.Note("c", 1);
  REQUIRE(d.Latest("a") != 0);
  REQUIRE(d.Latest("c") != 0);
  REQUIRE(d.Latest("never") != 0);
}

TEST_CASE("Only the owed blob is held, until it lands", "[owed]") {
  Round r;
  REQUIRE(r.Check("a") == Verdict::kWait);  // nobody answered yet
  r.Answer(0, OwedList());
  REQUIRE(r.Check("a") == Verdict::kWait);  // 2 is alive: ask it too
  r.Answer(2, OneBlob("a", 5, 100));
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Check("b") == Verdict::kGo);
  REQUIRE(r.owed.MustAsk(2));
  REQUIRE(!r.owed.MustAsk(0));
  r.Answer(2, OwedList());
  REQUIRE(r.Check("a") == Verdict::kGo);
  REQUIRE(r.owed.Pending() == 0);
}

TEST_CASE("One missing peer that no mark names is not waited for",
          "[owed]") {
  Round r;
  r.live = {0};
  REQUIRE(r.Known() == Lists::kWait);  // 0 is up and has not answered
  r.Answer(0, Nothing());
  REQUIRE(r.Known() == Lists::kIn);
  REQUIRE(r.Check("a") == Verdict::kGo);
  // The same if it is up and only slow.
  r.live = {0, 2};
  REQUIRE(r.Known() == Lists::kIn);
  // Without the rule that stand-ins need marks, none means nothing.
  r.marked = false;
  REQUIRE(r.Known() == Lists::kWait);
  r.live = {0};
  REQUIRE(r.Known() == Lists::kRefuse);
}

TEST_CASE("A missing peer that a mark names is waited for", "[owed]") {
  Round r;
  r.live = {0};
  r.Answer(0, Marked(2));
  REQUIRE(r.Known() == Lists::kRefuse);
  REQUIRE(r.missing == std::set<u32>{2});
  r.accepted = {2};
  REQUIRE(r.Known() == Lists::kIn);
  r.accepted.clear();
  r.live = {0, 2};
  REQUIRE(r.Known() == Lists::kWait);
  r.Answer(2, Nothing());
  REQUIRE(r.Known() == Lists::kIn);
}

TEST_CASE("A mark about old copies does not hold up the node's own blobs",
          "[owed]") {
  // 2 is down; its blobs' copies here missed changes (#1691). That says
  // nothing about the blobs this node owns.
  Round r;
  r.live = {0};
  const OwedList answer = Marked(2, OwedList::Mark::kOldCopies);
  OwedList seen;
  REQUIRE(OwedList::Decode(answer.Encode(), &seen));
  REQUIRE(seen.marks_.size() == 1);
  REQUIRE(seen.marks_[0].OldCopies());
  r.Answer(0, seen);
  REQUIRE(r.Known() == Lists::kIn);
  // Nor has 2 lost anything when it is back: no store is named.
  r.live = {0, 2};
  r.Answer(2, Nothing());
  REQUIRE(r.Known() == Lists::kIn);
}

TEST_CASE("A peer that may have lost its marks vouches for nobody",
          "[owed]") {
  Round r;
  r.live = {0};
  r.Answer(0, OwedList());
  REQUIRE(r.Known() == Lists::kRefuse);
  REQUIRE(r.missing == std::set<u32>{2});
  r.live = {0, 2};
  r.Answer(2, OwedList());
  REQUIRE(r.Known() == Lists::kIn);  // all answered
}

TEST_CASE("A stand-in back with an empty disk has lost the changes",
          "[owed]") {
  Round r;
  r.Answer(0, Marked(2, 7));
  OwedList emptied = Nothing();
  emptied.store_ = 8;
  r.Answer(2, emptied);
  REQUIRE(r.Known() == Lists::kRefuse);
  REQUIRE(r.missing == std::set<u32>{2});
  r.accepted = {2};
  REQUIRE(r.Known() == Lists::kIn);
}

TEST_CASE("With a single peer its answer is needed", "[owed]") {
  OwedBlobs owed;
  std::set<u32> missing;
  owed.Begin(1, {0}, OwedBlobs::Clock::now(), true);
  const auto dead = [](u32) { return false; };
  REQUIRE(owed.Known(dead, true, {}, &missing) == Lists::kRefuse);
  owed.Answer(0, OwedList(), kNow, kNow);
  REQUIRE(owed.Known(dead, true, {}, &missing) == Lists::kIn);
}

TEST_CASE("EIO lasts only while the holder is down", "[owed]") {
  Round r;
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));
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
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));
  REQUIRE(!r.owed.Replaces("a", 1, 200, 0));   // not from the start
  REQUIRE(!r.owed.Replaces("a", 0, 99, 0));    // the stand-in wrote further
  REQUIRE(!r.owed.Replaces("a", 0, 100, 150)); // the copy here is longer
  REQUIRE(r.owed.Replaces("a", 0, 100, 100));
  r.owed.Changed("a", kNow, 1);
  REQUIRE(r.Check("a") == Verdict::kGo);
  // The old change stays refused, however late it comes and however young it
  // then looks ...
  REQUIRE(r.Push("a", Change(1), 1, 3600) == Judgement::kStale);
  r.Answer(2, OneBlob("a", 65, 100), 60);
  REQUIRE(r.Check("a") == Verdict::kGo);
  // ... but a change from a later absence must land.
  REQUIRE(r.Push("a", Change(2), 5, 61) == Judgement::kAsk);
  r.Answer(2, OneBlob("a", 5, 100, Change(2)), 60);
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Push("a", Change(2), 5, 60) == Judgement::kLand);
}

TEST_CASE("A failed replacement keeps the blob owed", "[owed]") {
  Round r;
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));
  r.owed.BeginReplace("a");
  REQUIRE(r.owed.Replacing("a"));               // a push is put off
  REQUIRE(r.Check("a") == Verdict::kWait);      // others wait for the outcome
  REQUIRE(r.Push("a", Change(1), 6, 1) == Judgement::kLand);
  r.owed.EndReplace("a");
  REQUIRE(!r.owed.Replacing("a"));
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Push("a", Change(1), 6, 1) == Judgement::kLand);
  // Two at once: pushes are put off until both ended; one success is enough.
  r.owed.BeginReplace("a");
  r.owed.BeginReplace("a");
  r.owed.Changed("a", kNow, 1);
  r.owed.EndReplace("a");
  REQUIRE(r.owed.Replacing("a"));
  REQUIRE(r.Check("a") == Verdict::kGo);
  r.owed.EndReplace("a");
  REQUIRE(!r.owed.Replacing("a"));
  REQUIRE(r.Push("a", Change(1), 6, 1) == Judgement::kStale);
}

TEST_CASE("A change listed while it is replaced stays owed", "[owed]") {
  Round r;
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));
  r.owed.BeginReplace("a");
  r.Answer(2, OneBlob("a", 1, 200, Change(2)), 3);
  r.owed.Changed("a", kNow, 1);
  r.owed.EndReplace("a");
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Push("a", Change(2), 1, 3) == Judgement::kLand);
}

TEST_CASE("A blob is not replaced under a hand-back", "[owed]") {
  Round r;
  auto alive = [&r](u32 c) { return r.Alive(c); };
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 5, 100));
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
  r.Answer(2, OwedList());  // handed back
  REQUIRE(r.owed.MayReplace("a", false, true, alive));
  REQUIRE(r.Check("a") == Verdict::kGo);
}

TEST_CASE("A hold ends with its operation", "[owed]") {
  using clio::cte::replication::OwedHold;
  using clio::cte::replication::OwedState;
  auto st = std::make_shared<OwedState>();
  st->blobs_.Begin(1, {0}, OwedBlobs::Clock::now(), true);
  st->blobs_.Answer(0, OneBlob("a", 5, 100, {0}), kNow, kNow);
  {
    OwedHold h;  // the operation is cancelled: never Changed()
    { std::lock_guard<std::mutex> g(st->mu_); h.ChangeLocked(st, "a", true); }
    REQUIRE(st->blobs_.Replacing("a"));
    REQUIRE(h.Replacing());
  }
  REQUIRE(!st->blobs_.Replacing("a"));
  REQUIRE(st->blobs_.Pending() == 1);
  std::weak_ptr<OwedState> gone = st;
  {
    OwedHold h;
    { std::lock_guard<std::mutex> g(st->mu_); h.ChangeLocked(st, "a", true); }
    st.reset();  // the container goes away first
    h.End();
  }
  REQUIRE(gone.expired());
}

TEST_CASE("An unknown length is never replaced", "[owed]") {
  Round r;
  r.Answer(2, OneBlob("a", 5, ~0ull));
  REQUIRE(!r.owed.Replaces("a", 0, 1ull << 40, 0));
}

TEST_CASE("A stand-in's write after the owner's lands", "[changes]") {
  // The owner is back and replaced the blob, but container 2 still holds it
  // dead and takes a client's write 2 s later. Then it answers.
  Round r;
  REQUIRE(r.owed.Changed("a", kNow, 1).needed_);
  r.Answer(0, OwedList());
  r.Answer(2, OneBlob("a", 3, 100), 5);
  REQUIRE(r.Check("a") == Verdict::kWait);
  REQUIRE(r.Push("a", Change(1), 3, 5) == Judgement::kLand);
}

TEST_CASE("A change made before the owner's is void", "[changes]") {
  Round r;
  REQUIRE(r.owed.Changed("a", kNow, 1).needed_);  // before any list is in
  REQUIRE(r.owed.Changed("a", kNow, 1).needed_);  // and its newer time too
  REQUIRE(!r.owed.Changed("a", kNow, 0).needed_);  // nothing can be owed
  const auto voided = r.owed.Answer(2, OneBlob("a", 9, 100),
                                    kNow + 5 * kSec, kNow + 6 * kSec);
  REQUIRE(voided.size() == 1);
  REQUIRE(voided[0].second == Change(1));
  r.Answer(0, OwedList());
  REQUIRE(r.Check("a") == Verdict::kGo);
  REQUIRE(r.Push("a", Change(1), 0, 600) == Judgement::kStale);
  // Forgotten once its maker no longer names it.
  REQUIRE(r.owed.Unsettled());
  const SteadyNs later = SteadyNow() + 7200 * kSec;
  r.owed.Answer(2, OwedList(), later, later);
  REQUIRE(!r.owed.Unsettled());
}

TEST_CASE("A peer that still holds the owner dead settles nothing",
          "[changes]") {
  OwedBlobs owed;
  owed.Unsettle({2});
  OwedList l;
  l.holds_dead_ = true;
  OwedList wire;
  REQUIRE(OwedList::Decode(l.Encode(), &wire));
  owed.Answer(2, wire, kNow, kNow);
  REQUIRE(owed.Unsettled());  // it may take another change
  owed.Answer(2, OwedList(), kNow + kSec, kNow + kSec);
  REQUIRE(!owed.Unsettled());
}

TEST_CASE("A slow answer decides nothing, a quick one does", "[changes]") {
  Round r;
  r.owed.Changed("a", kNow, 1);
  // Made 1 s after the owner's, but the answer took 4 s.
  r.owed.Answer(2, OneBlob("a", 2, 100), kNow, kNow + 4 * kSec);
  REQUIRE(r.Push("a", Change(1), 2, 4) == Judgement::kAsk);
  r.owed.Answer(2, OneBlob("a", 4, 100), kNow + 5 * kSec,
                kNow + 5 * kSec);
  REQUIRE(r.Push("a", Change(1), 4, 5) == Judgement::kLand);
  // An answer overtaken by that one changes nothing.
  r.owed.Answer(2, OwedList(), kNow + kSec, kNow + 6 * kSec);
  REQUIRE(r.Push("a", Change(1), 5, 6) == Judgement::kLand);
}

TEST_CASE("A push its maker has settled is refused", "[changes]") {
  Round r;
  r.owed.Changed("a", kNow, 1);
  REQUIRE(r.Push("a", Change(1), 0, 5) == Judgement::kAsk);
  r.Answer(2, OwedList(), 6);
  REQUIRE(r.Push("a", Change(1), 0, 5) == Judgement::kStale);
}

TEST_CASE("A restart keeps marks and voided changes", "[changes]") {
  OwedBlobs owed;  // a new process: no round
  owed.Unsettle({0, 2});
  owed.Restore("a", kNow - 10 * kSec, 1, {Change(1)});
  owed.Restore("b", kNow - 10 * kSec, 1, {});
  REQUIRE(owed.Unsettled());
  REQUIRE(owed.WantAsk(0));
  SteadyNs lo = 0, hi = 0;
  REQUIRE(owed.Judge("a", Change(1), 1, kNow, &lo, &hi) == Judgement::kStale);
  REQUIRE(owed.Judge("b", Change(3), 60 * kSec, kNow, &lo, &hi) ==
          Judgement::kStale);
  REQUIRE(owed.Judge("b", Change(4), 1, kNow, &lo, &hi) == Judgement::kAsk);
  int logged = 0;
  owed.ForEachLogged(1, [&logged](const std::string &, SteadyNs,
                                  const std::vector<ChangeId> &) { ++logged; });
  REQUIRE(logged == 3);  // two marks and one voided change
  owed.Answer(2, OneBlob("b", 1, 100, Change(4)), kNow, kNow);
  REQUIRE(owed.Judge("b", Change(4), 1 * kSec, kNow, &lo, &hi) ==
          Judgement::kLand);
}

TEST_CASE("A change of unknown age never beats the owner's", "[changes]") {
  Round r;
  OwedList l = OneBlob("a", 0, 100);
  l.blobs_["a"].age_plus_one_ = 0;
  r.Answer(2, l, 5);
  SteadyNs lo = 0, hi = 0;
  REQUIRE(r.owed.Judge("a", Change(1), 0, kNow, &lo, &hi) == Judgement::kLand);
  r.owed.Changed("a", kNow, 1);
  REQUIRE(r.owed.Judge("a", Change(1), 0, kNow + kSec, &lo, &hi) ==
          Judgement::kAsk);
}

TEST_CASE("Marks go only once every peer was asked", "[changes]") {
  OwedBlobs owed;
  owed.SetPruneAt(2);
  const SteadyNs old = SteadyNow() - 3600 * kSec;
  for (const char *k : {"a", "b", "c", "d"}) owed.Changed(k, old, 0);
  REQUIRE(owed.WantAsk(0));
  owed.Answer(0, OwedList(), SteadyNow(), SteadyNow());
  owed.Prune({0, 2});  // 2 is down: it may hold an older change of any
  REQUIRE(owed.Marks() == 4);
  REQUIRE(!owed.WantAsk(0));
  REQUIRE(owed.WantAsk(2));
  // It is back, with a change of "a" made after the owner's.
  owed.Answer(2, OneBlob("a", 60, 100), SteadyNow(), SteadyNow());
  owed.Prune({0, 2});
  REQUIRE(owed.Marks() == 1);
  REQUIRE(owed.ChangedAt("a") == old);
}

TEST_CASE("Change ids are never reused", "[changes]") {
  ChangeIds a;
  a.Start(3, 0, 1000);
  const ChangeId first = a.Next();
  REQUIRE(first.Container() == 3);
  REQUIRE(!(first == a.Next()));
  ChangeIds b;  // restarted in the same ms, or with the clock set back
  b.Start(3, a.Boot(), 1000);
  REQUIRE(b.Boot() > a.Boot());
  ChangeIds c;
  c.Start(3, b.Boot(), 5);
  REQUIRE(c.Boot() > b.Boot());
  REQUIRE(c.Next().Container() == 3);
}

SIMPLE_TEST_MAIN()
