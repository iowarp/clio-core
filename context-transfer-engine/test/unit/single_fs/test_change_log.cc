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
 * Who changed a file's data (#1814): the mark hash_fs keeps per file and the
 * log single_fs keeps for its mounts. A mount must hear of every change by
 * others and of none of its own. No runtime is needed.
 */

#include <vector>

#include "clio_cte/generic_fs/data_mark.h"
#include "clio_cte/single_fs/change_log.h"
#include "simple_test.h"

using clio::cte::fs::ClientOf;
using clio::cte::fs::DataMark;
using clio::cte::single_fs::ChangeLog;

TEST_CASE("DataMark: only the changes of others move it", "[change_log]") {
  const uint64_t a = ClientOf(10, 0), b = ClientOf(10, 1);
  REQUIRE(a != b);
  REQUIRE(ClientOf(0, 3) == 0);
  DataMark m;
  m.Init(100);
  REQUIRE(m.ForeignTo(a) == 100);
  m.Note(a, 200);
  m.Note(a, 200);  // the clock stood still: a later stamp all the same
  REQUIRE(m.ForeignTo(a) == 100);
  REQUIRE(m.ForeignTo(b) == 201);
  m.Note(b, 150);  // the clock went back
  REQUIRE(m.ForeignTo(a) == 202);
  REQUIRE(m.ForeignTo(b) == 201);
  m.Note(a, 300);  // a's own change does not hide b's
  REQUIRE(m.ForeignTo(a) == 202);
  m.Note(0, 400);  // nobody knows whose
  REQUIRE(m.ForeignTo(a) == 400);
  REQUIRE(m.ForeignTo(b) == 400);
  REQUIRE(m.ForeignTo(0) == 400);
}

TEST_CASE("ChangeLog: a mount hears of others' changes", "[change_log]") {
  const uint64_t mount = ClientOf(1, 0), other = ClientOf(2, 0);
  ChangeLog log;
  std::vector<clio::run::u64> ids;
  auto at = log.Collect(mount, 0, &ids);
  REQUIRE(ids.empty());
  const auto f5 = log.ForeignTo(5, mount);
  log.Note(5, mount);
  at = log.Collect(mount, at, &ids);
  REQUIRE(ids.empty());
  REQUIRE(log.ForeignTo(5, mount) == f5);
  // The first sight of a second client: what was not recorded may be old.
  log.Note(6, other);
  at = log.Collect(mount, at, &ids);
  REQUIRE(ids == std::vector<clio::run::u64>{0});
  const auto f6 = log.ForeignTo(6, mount);
  log.Note(6, other);
  log.Note(5, mount);
  log.Note(7, other);
  at = log.Collect(mount, at, &ids);
  REQUIRE(ids == std::vector<clio::run::u64>({6, 7}));
  REQUIRE(log.ForeignTo(6, mount) > f6);
  // A run of writes is one entry, and is reported again after each look.
  log.Note(7, other);
  at = log.Collect(mount, at, &ids);
  REQUIRE(ids == std::vector<clio::run::u64>{7});
  at = log.Collect(mount, at, &ids);
  REQUIRE(ids.empty());
}

TEST_CASE("ChangeLog: a mount that fell behind drops everything",
          "[change_log]") {
  const uint64_t mount = ClientOf(1, 0), other = ClientOf(2, 0);
  ChangeLog log;
  std::vector<clio::run::u64> ids;
  log.Collect(mount, 0, &ids);
  log.Note(1, other);
  const auto at = log.Collect(mount, 0, &ids);
  for (clio::run::u64 i = 0; i < 70000; ++i) log.Note(2 + i % 2, other);
  log.Collect(mount, at, &ids);
  REQUIRE(ids == std::vector<clio::run::u64>{0});
}

SIMPLE_TEST_MAIN()
