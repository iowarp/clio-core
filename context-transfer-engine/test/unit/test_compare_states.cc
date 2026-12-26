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
 * When an owner that restarted may still fetch a blob from its remote copy
 * (#1602, #1745). Rules only, no runtime.
 */

#include <clio_cte/replication/compare_states.h>
#include <clio_cte/replication/store_ids.h>

#include <string>

#include "simple_test.h"

using clio::cte::replication::CompareStates;

namespace {
const std::string kKey = "1.2/d.0";
}  // namespace

TEST_CASE("compare: once every copy answered, not again", "[compare]") {
  CompareStates s;
  const auto r = s.Begin(kKey);
  REQUIRE(r != 0);
  REQUIRE(s.Begin(kKey) == 0);  // one at a time
  REQUIRE(s.Running(kKey, r));
  s.End(kKey, r, true);
  REQUIRE_FALSE(s.Running(kKey, r));
  REQUIRE(s.Begin(kKey) == 0);
}

TEST_CASE("compare: again while a node did not answer", "[compare]") {
  CompareStates s;
  for (int i = 0; i < 3; ++i) {
    const auto r = s.Begin(kKey);
    REQUIRE(r != 0);
    s.End(kKey, r, false);
  }
  const auto r = s.Begin(kKey);
  s.End(kKey, r, true);
  REQUIRE(s.Begin(kKey) == 0);
}

TEST_CASE("compare: not while bytes are being removed", "[compare]") {
  CompareStates s;
  {
    CompareStates::Hold a, b;
    REQUIRE_FALSE(s.Changed(kKey, &a));
    REQUIRE_FALSE(s.Changed(kKey, &b));
    REQUIRE(s.Begin(kKey) == 0);
    a.End();
    REQUIRE(s.Begin(kKey) == 0);  // the other one is still at it
  }
  REQUIRE(s.Size() == 0);
  REQUIRE(s.Begin(kKey) != 0);
}

TEST_CASE("compare: a change stops the running one", "[compare]") {
  CompareStates s;
  const auto a = s.Begin(kKey);
  REQUIRE(s.Changed(kKey, nullptr));
  REQUIRE_FALSE(s.Running(kKey, a));
  const auto b = s.Begin(kKey);  // compared anew
  REQUIRE(b != 0);
  REQUIRE_FALSE(s.Running(kKey, a));
  s.End(kKey, a, true);  // the stopped one ends nothing
  REQUIRE(s.Running(kKey, b));
}

TEST_CASE("compare: changes leave nothing behind", "[compare]") {
  CompareStates s;
  for (int i = 0; i < 100000; ++i) {
    const std::string key = "1.3/" + std::to_string(i);
    s.Changed(key, nullptr);
    CompareStates::Hold hold;
    s.Changed(key, &hold);
  }
  REQUIRE(s.Size() == 0);
}

TEST_CASE("compare: what was compared takes bounded memory", "[compare]") {
  constexpr size_t kMax = 1000;
  CompareStates s(kMax);
  for (int i = 0; i < 100000; ++i) {
    const std::string key = "1.4/" + std::to_string(i);
    s.End(key, s.Begin(key), true);
    REQUIRE(s.Begin(key) == 0);
    REQUIRE(s.Size() <= kMax);
  }
  REQUIRE(s.Begin("1.4/0") != 0);  // dropped: compared once more
}

TEST_CASE("compare: answers from before a rejoin don't count", "[compare]") {
  CompareStates s;
  s.End(kKey, s.Begin(kKey), true);
  REQUIRE(s.IsCompared(kKey));
  const std::string other = "1.2/d.1";
  const auto r = s.Begin(other);
  REQUIRE(s.Busy(other));
  s.Forget();
  REQUIRE_FALSE(s.IsCompared(kKey));
  REQUIRE_FALSE(s.Running(other, r));
  s.End(other, r, true);  // asked before: says nothing
  REQUIRE_FALSE(s.IsCompared(other));
  REQUIRE(s.Begin(other) != 0);
}

TEST_CASE("store ids: which answer means a replaced store", "[compare]") {
  using clio::cte::replication::JudgeStoreId;
  using clio::cte::replication::StoreVerdict;
  REQUIRE(JudgeStoreId(0, 7) == StoreVerdict::kNone);
  REQUIRE(JudgeStoreId(7, 7) == StoreVerdict::kSame);
  REQUIRE(JudgeStoreId(8, 7) == StoreVerdict::kOther);
}

SIMPLE_TEST_MAIN()
