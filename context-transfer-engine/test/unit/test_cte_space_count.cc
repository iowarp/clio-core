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
 * Issue #1741: the periodic stats refresh must not disturb a target's count
 * of free bytes while an allocation or free is under way. The bdev has done
 * its part by then, so the refreshed figure includes the change, and booking
 * it afterwards counts it twice. CLIO_TEST_SPACE_PAUSE_MS holds every change
 * at that point for longer than the refresh period.
 */

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::core::TagId;

namespace {

constexpr clio::run::u64 kMiB = 1u << 20;
constexpr clio::run::u64 kTier = 32 * kMiB;

/** @return directory for test scratch files. */
std::string DataDir() {
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  return (d && *d) ? d : ".";
}

/** Start a runtime whose CTE has one RAM tier of kTier bytes. */
void StartRuntime() {
  const std::string conf = DataDir() + "/space_count_config.yaml";
  std::ofstream f(conf);
  f << R"(
runtime:
  num_threads: 4
  queue_depth: 1024
compose:
  - mod_name: clio_cte_core
    pool_name: clio_cte
    pool_query: local
    pool_id: 512.0
    targets:
      neighborhood: 1
    performance:
      stat_targets_period_ms: 1000
    storage:
      - path: "ram::space_count_dram"
        bdev_type: "ram"
        capacity_limit: "32MB"
        score: 1.0
    dpe:
      dpe_type: "max_bw"
)";
  f.close();
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.c_str(), 1);
  ctp::SystemInfo::Setenv("CLIO_RESTART_LOG",
                          (DataDir() + "/space_count_restart.bin").c_str(), 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SPACE_PAUSE_MS", "2500", 1);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
}

/** @return the free bytes the core counts. */
clio::run::u64 FreeBytes() {
  auto t = CLIO_CTE_CLIENT->AsyncGetCapacity();
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  return t->remaining_capacity_;
}

/**
 * Write `size` bytes at `offset` of blob `name`.
 * @return the put's return code
 */
clio::run::u32 Put(const TagId &tag, const std::string &name,
                   clio::run::u64 offset, clio::run::u64 size) {
  const std::string data(size, 'x');
  auto p = CLIO_CTE_CLIENT->AsyncPutBlob(tag, name, offset, size, data.data(),
                                         1.0f);
  p.Wait();
  return p->GetReturnCode();
}

}  // namespace

TEST_CASE("a refresh between an allocation or free and its booking",
          "[cte][space][1741]") {
  StartRuntime();
  auto t = CLIO_CTE_CLIENT->AsyncGetOrCreateTag("space_count");
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  const TagId tag = t->tag_id_;
  REQUIRE(FreeBytes() == kTier);

  const auto start = std::chrono::steady_clock::now();
  REQUIRE(Put(tag, "a", 0, 12 * kMiB) == 0);
  const clio::run::u64 after_put = FreeBytes();
  // The pause must have been there, or this tests nothing.
  REQUIRE(std::chrono::steady_clock::now() - start >
          std::chrono::milliseconds(2000));
  INFO("after a put of 12 MiB: " << after_put / kMiB << " MiB free");
  REQUIRE(after_put == kTier - 12 * kMiB);
  REQUIRE(Put(tag, "b", 0, 12 * kMiB) == 0);  // refused with 8 MiB counted

  auto cut = CLIO_CTE_CLIENT->AsyncDelBlob(tag, "a");
  cut.Wait();
  REQUIRE(cut->GetReturnCode() == 0);
  const clio::run::u64 after_del = FreeBytes();
  INFO("after deleting 12 of 24 MiB: " << after_del / kMiB << " MiB free");
  REQUIRE(after_del == kTier - 12 * kMiB);

  // Two extents, so that the cut frees one.
  REQUIRE(Put(tag, "c", 0, 4 * kMiB) == 0);
  REQUIRE(Put(tag, "c", 4 * kMiB, 4 * kMiB) == 0);
  auto trunc = CLIO_CTE_CLIENT->AsyncTruncateBlob(tag, "c", 4 * kMiB);
  trunc.Wait();
  REQUIRE(trunc->GetReturnCode() == 0);
  const clio::run::u64 after_cut = FreeBytes();
  INFO("after a cut from 8 to 4 MiB: " << after_cut / kMiB << " MiB free");
  REQUIRE(after_cut == kTier - 16 * kMiB);
}

SIMPLE_TEST_MAIN()
