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

TEST_CASE("compare: never after a delete, also if it came first",
          "[compare]") {
  for (bool up : {false, true}) {
    CompareStates first;
    REQUIRE_FALSE(first.Changed(kKey, true, up));
    REQUIRE(first.Begin(kKey) == 0);
    CompareStates open;
    open.End(kKey, open.Begin(kKey), false);
    REQUIRE_FALSE(open.Changed(kKey, true, up));
    REQUIRE(open.Begin(kKey) == 0);
    REQUIRE_FALSE(open.Changed(kKey, false, true));  // written anew
    REQUIRE(open.Begin(kKey) == 0);
  }
}

TEST_CASE("compare: a write that missed a copy ends it", "[compare]") {
  CompareStates s;
  s.Changed(kKey, false, false);
  REQUIRE(s.Begin(kKey) == 0);
  CompareStates later;  // the first write reached the copy, the second not
  later.Changed(kKey, false, true);
  later.Changed(kKey, false, false);
  REQUIRE(later.Begin(kKey) == 0);
}

TEST_CASE("compare: once at most after a write the copy has", "[compare]") {
  CompareStates s;
  s.Changed(kKey, false, true);
  const auto r = s.Begin(kKey);
  REQUIRE(r != 0);
  s.End(kKey, r, false);
  REQUIRE(s.Begin(kKey) == 0);
}

TEST_CASE("compare: a change stops the running one", "[compare]") {
  CompareStates gone;
  const auto r = gone.Begin(kKey);
  REQUIRE(gone.Changed(kKey, true, true));
  REQUIRE_FALSE(gone.Running(kKey, r));
  gone.End(kKey, r, false);
  REQUIRE(gone.Begin(kKey) == 0);

  CompareStates written;
  const auto a = written.Begin(kKey);
  REQUIRE(written.Changed(kKey, false, true));
  const auto b = written.Begin(kKey);  // compared anew
  REQUIRE(b != 0);
  REQUIRE_FALSE(written.Running(kKey, a));
  written.End(kKey, a, true);  // the stopped one ends nothing
  REQUIRE(written.Running(kKey, b));
}

SIMPLE_TEST_MAIN()
