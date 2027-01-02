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
 * When an unlinked inode may be purged (#1657, fs_purge.h), without a
 * runtime: what a commit round over several nodes proves, the retry delay
 * and the orphan record's format.
 */
#include <string>
#include <vector>

#include "simple_test.h"
#include <clio_cte/hash_fs/fs_purge.h>

using namespace clio::cte::hash_fs;
using clio::cte::core::SyncTagTask;

namespace {

constexpr clio::run::u32 kLostRc =
    static_cast<clio::run::u32>(clio::run::kRun2RunNetworkTimeoutRC);

/** One container's answer to a sync. */
struct Answer {
  clio::run::u32 rc_ = 0;
  clio::run::u32 containers_ = 1;
};

/**
 * Fold answers into one, in this order, as a broadcast's origin does.
 * @param answers the containers' answers
 * @param age_ns youngest peer death they report
 */
PurgeCommit Fold(const std::vector<Answer> &answers,
                 clio::run::u64 age_ns = ~0ull) {
  SyncTagTask origin;
  for (const Answer &a : answers) {
    SyncTagTask replica;
    replica.SetReturnCode(a.rc_);
    replica.containers_ = a.containers_;
    replica.liveness_age_ns_ = age_ns;
    ctp::ipc::FullPtr<SyncTagTask> p(&replica);
    origin.AggregateOut(p.template Cast<clio::run::Task>());
  }
  PurgeCommit c;
  c.ran_ = true;
  c.rc_ = origin.GetReturnCode();
  c.containers_ = origin.containers_;
  c.data_rc_ = origin.data_rc_;
  c.liveness_age_ns_ = origin.liveness_age_ns_;
  return c;
}

constexpr clio::run::u64 kNow = 1000000;  ///< steady ms
constexpr clio::run::u64 kMargin = PurgeDeathMarginMs(4);

}  // namespace

TEST_CASE("purge rule: every container committed", "[purge_rule]") {
  REQUIRE(JudgePurge(Fold({{0}, {0}, {0}}), kNow, false, kNow, kMargin) ==
          PurgeVerdict::kPurge);
}

TEST_CASE("purge rule: a live node's failed commit blocks the batch",
          "[purge_rule]") {
  const clio::run::u32 io = clio::cte::core::kSyncIoRc;
  // A lost node must not hide it, whichever answer comes last.
  for (const auto &answers : std::vector<std::vector<Answer>>{
           {{0}, {io}, {0}},
           {{io}, {kLostRc, 0}},
           {{kLostRc, 0}, {io}},
           {{io}, {0}, {kLostRc, 0}}}) {
    const PurgeCommit c = Fold(answers);
    REQUIRE(c.data_rc_ == io);
    REQUIRE(JudgePurge(c, kNow, false, kNow, kMargin) == PurgeVerdict::kRetry);
  }
  // The rule that looked at the return code only let this one through.
  const PurgeCommit masked = Fold({{io}, {kLostRc, 0}});
  REQUIRE(clio::cte::core::IsNodeLostRc(masked.rc_));
}

TEST_CASE("purge rule: a round nobody ran proves nothing", "[purge_rule]") {
  REQUIRE(JudgePurge(PurgeCommit(), kNow, false, kNow, kMargin) ==
          PurgeVerdict::kRetry);
  REQUIRE(JudgePurge(Fold({{kLostRc, 0}}), kNow, false, kNow, kMargin) ==
          PurgeVerdict::kRetry);
}

TEST_CASE("purge rule: a lost node means asking first", "[purge_rule]") {
  const clio::run::u64 ms = 1000000;  // ns
  REQUIRE(JudgePurge(Fold({{0}, {kLostRc, 0}}), kNow, false, kNow, kMargin) ==
          PurgeVerdict::kProbe);
  // Known dead already: the round answers 0, only the age tells.
  REQUIRE(JudgePurge(Fold({{0}}, 5 * ms), kNow - 100, false, kNow, kMargin) ==
          PurgeVerdict::kProbe);
  // Dated a little before the removal: last heard from is not its end.
  REQUIRE(JudgePurge(Fold({{0}}, 1000 * ms), kNow - 100, false, kNow, kMargin) ==
          PurgeVerdict::kProbe);
  // Long before it: the removal went to the stand-in.
  REQUIRE(JudgePurge(Fold({{0}}, (kMargin + 1000) * ms),
                     kNow - 100, false, kNow, kMargin) == PurgeVerdict::kPurge);
  // Before this node booted.
  REQUIRE(JudgePurge(Fold({{0}}, 9 * kNow * ms), kNow, false, kNow, kMargin) ==
          PurgeVerdict::kPurge);
  // Recovered after a restart: nothing is known.
  REQUIRE(JudgePurge(Fold({{0}}), kNow, true, kNow, kMargin) == PurgeVerdict::kProbe);
}

TEST_CASE("purge rule: the earliest removal counts, not the last close",
          "[purge_rule]") {
  // Unlinked at 5 min, its directory's node died a little later, closed now.
  const clio::run::u64 unlinked = kNow - 300000;
  const std::vector<GoneName> names = {{1, "b", kNow - 1000},
                                       {1, "a", unlinked}};
  REQUIRE(EarliestGone(names) == unlinked);
  const PurgeCommit c = Fold({{0}}, 290000ull * 1000000);
  REQUIRE(JudgePurge(c, EarliestGone(names), false, kNow, kMargin) ==
          PurgeVerdict::kProbe);
  // Dating the names to the close would have purged it.
  REQUIRE(JudgePurge(c, kNow, false, kNow, kMargin) == PurgeVerdict::kPurge);
}

TEST_CASE("purge rule: the margin grows with the cluster", "[purge_rule]") {
  REQUIRE(PurgeDeathMarginMs(2) == 60000);
  REQUIRE(PurgeDeathMarginMs(100) == 400000);
}

TEST_CASE("purge rule: a name is noted once", "[purge_rule]") {
  std::vector<GoneName> v;  // mv a b; mv b a; rm a
  NoteGoneName(&v, {1, "a", 10});
  NoteGoneName(&v, {1, "b", 20});
  NoteGoneName(&v, {1, "a", 30});
  REQUIRE(v.size() == 2);
  REQUIRE(v[0].leaf_ == "b");
  REQUIRE(v[1].leaf_ == "a");
  REQUIRE(v[1].at_ms_ == 30);
  for (int i = 0; i < 100; ++i) NoteGoneName(&v, {2, std::to_string(i), 40});
  REQUIRE(v.size() == 64);
  REQUIRE(v.back().leaf_ == "99");
}

TEST_CASE("purge rule: a name that is there again is struck",
          "[purge_rule]") {
  std::vector<GoneName> v;
  NoteGoneName(&v, {1, "a", 10});
  NoteGoneName(&v, {2, "a", 20});
  REQUIRE_FALSE(TakeGoneName(&v, 1, "b"));
  REQUIRE_FALSE(TakeGoneName(&v, 0, "a"));
  REQUIRE(TakeGoneName(&v, 1, "a"));
  REQUIRE_FALSE(TakeGoneName(&v, 1, "a"));
  REQUIRE(v.size() == 1);
  REQUIRE(v[0].dir_ == 2);
}

TEST_CASE("purge rule: retries back off and log once", "[purge_rule]") {
  PurgeBackoff b;
  REQUIRE(b.Due(0));
  REQUIRE(b.Fail(100));
  REQUIRE_FALSE(b.Due(119));
  REQUIRE(b.Due(120));
  for (int i = 0; i < 20; ++i) REQUIRE_FALSE(b.Fail(200));
  REQUIRE_FALSE(b.Due(2199));
  REQUIRE(b.Due(2200));
  REQUIRE(b.Succeed());
  REQUIRE_FALSE(b.Succeed());
  REQUIRE(b.Due(0));
}

TEST_CASE("purge rule: the orphan record", "[purge_rule]") {
  std::string rec, longer;
  EncodeOrphans({{7, {{1, "a"}, {2, "b"}}}, {8, {}}}, &rec);
  EncodeOrphans({{1, {{1, std::string(200, 'x')}}}}, &longer);
  // Written in place over a longer record.
  rec += longer.substr(rec.size());
  std::vector<OrphanNames> v;
  DecodeOrphans(rec, &v);
  REQUIRE(v.size() == 2);
  REQUIRE(v[0].id_ == 7);
  REQUIRE(v[0].names_.size() == 2);
  REQUIRE(v[0].names_[1].dir_ == 2);
  REQUIRE(v[0].names_[1].leaf_ == "b");
  REQUIRE(v[1].names_.empty());
  // An earlier build's record: ids only.
  std::string old;
  FsEnc e(&old);
  e.U32(1);
  e.U64(9);
  DecodeOrphans(old, &v);
  REQUIRE(v.size() == 1);
  REQUIRE(v[0].id_ == 9);
  REQUIRE(v[0].names_.empty());
}

SIMPLE_TEST_MAIN()
