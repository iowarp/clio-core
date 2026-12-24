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
 * it afterwards counts it twice. Each phase (CLIO_SPACE_PHASE) needs its own
 * runtime and is a ctest entry of its own:
 *  - booking: every allocation and free is held, after the bdev did it and
 *    before it is booked, for longer than the refresh period.
 *  - release: the same for blocks held until a commit, which the bdev moves
 *    from held to free in two steps.
 *  - load: the count is wrong and some allocation or free is always under
 *    way: the refresh must still get to correct it.
 */

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::core::TagId;
using Clock = std::chrono::steady_clock;

namespace {

constexpr clio::run::u64 kMiB = 1u << 20;
constexpr clio::run::u64 kTier = 32 * kMiB;

/** @return whether this process runs that phase */
bool Phase(const std::string &name) {
  return ctp::SystemInfo::Getenv("CLIO_SPACE_PHASE") == name;
}

/** @return this phase's empty directory for test scratch files */
std::string WorkDir() {
  std::string base = ctp::SystemInfo::Getenv("CLIO_TEST_DATA_DIR");
  if (base.empty()) base = ".";
  return base + "/space_count_" + ctp::SystemInfo::Getenv("CLIO_SPACE_PHASE");
}

/**
 * Start a runtime whose CTE has one tier of kTier bytes.
 * @param file a persistent file tier with a metadata log, instead of RAM
 */
void StartRuntime(bool file) {
  const std::string dir = WorkDir();
  fs::remove_all(dir);
  fs::create_directories(dir);
  const std::string conf = dir + "/config.yaml";
  std::ofstream f(conf);
  f << "runtime:\n  num_threads: 4\n  queue_depth: 1024\n"
       "compose:\n"
       "  - mod_name: clio_cte_core\n"
       "    pool_name: clio_cte\n"
       "    pool_query: local\n"
       "    pool_id: 512.0\n"
       "    targets:\n      neighborhood: 1\n"
       "    storage:\n";
  if (file) {
    f << "      - path: \"" << dir << "/tier.dat\"\n"
         "        bdev_type: \"file\"\n"
         "        persistence_level: long_term\n";
  } else {
    f << "      - path: \"ram::space_count_dram\"\n"
         "        bdev_type: \"ram\"\n";
  }
  f << "        capacity_limit: \"32MB\"\n"
       "        score: 1.0\n"
       "    dpe:\n      dpe_type: \"max_bw\"\n"
       "    performance:\n"
       "      stat_targets_period_ms: 1000\n"
       "      flush_metadata_period_ms: 0\n";
  if (file) f << "      metadata_log_path: \"" << dir << "/wal\"\n";
  f.close();
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.c_str(), 1);
  ctp::SystemInfo::Setenv("CLIO_RESTART_LOG", (dir + "/restart.bin").c_str(),
                          1);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
}

/** @return the free bytes the core counts. */
clio::run::u64 FreeBytes() {
  auto *cte = CLIO_CTE_CLIENT;
  auto t = cte->AsyncGetCapacity();
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  return t->remaining_capacity_;
}

/** @return the test's tag */
TagId MakeTag() {
  auto *cte = CLIO_CTE_CLIENT;
  auto t = cte->AsyncGetOrCreateTag("space_count");
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  return t->tag_id_;
}

/**
 * Write `size` bytes at `offset` of blob `name`.
 * @return the put's return code
 */
clio::run::u32 Put(const TagId &tag, const std::string &name,
                   clio::run::u64 offset, clio::run::u64 size) {
  auto *cte = CLIO_CTE_CLIENT;
  const std::string data(size, 'x');
  auto p = cte->AsyncPutBlob(tag, name, offset, size, data.data(), 1.0f);
  p.Wait();
  return p->GetReturnCode();
}

/** Delete blob `name`; @return the return code */
clio::run::u32 Del(const TagId &tag, const std::string &name) {
  auto *cte = CLIO_CTE_CLIENT;
  auto d = cte->AsyncDelBlob(tag, name);
  d.Wait();
  return d->GetReturnCode();
}

}  // namespace

TEST_CASE("a refresh between an allocation or free and its booking",
          "[cte][space][1741]") {
  if (!Phase("booking")) return;
  ctp::SystemInfo::Setenv("CLIO_TEST_SPACE_PAUSE_MS", "2500", 1);
  StartRuntime(false);
  const TagId tag = MakeTag();
  REQUIRE(FreeBytes() == kTier);

  const auto start = Clock::now();
  REQUIRE(Put(tag, "a", 0, 12 * kMiB) == 0);
  const clio::run::u64 after_put = FreeBytes();
  // The pause must have been there, or this tests nothing.
  REQUIRE(Clock::now() - start > std::chrono::milliseconds(2000));
  INFO("after a put of 12 MiB: " << after_put / kMiB << " MiB free");
  REQUIRE(after_put == kTier - 12 * kMiB);
  REQUIRE(Put(tag, "b", 0, 12 * kMiB) == 0);  // refused with 8 MiB counted

  REQUIRE(Del(tag, "a") == 0);
  const clio::run::u64 after_del = FreeBytes();
  INFO("after deleting 12 of 24 MiB: " << after_del / kMiB << " MiB free");
  REQUIRE(after_del == kTier - 12 * kMiB);

  // Two extents, so that the cut frees one.
  REQUIRE(Put(tag, "c", 0, 4 * kMiB) == 0);
  REQUIRE(Put(tag, "c", 4 * kMiB, 4 * kMiB) == 0);
  auto *cte = CLIO_CTE_CLIENT;
  auto trunc = cte->AsyncTruncateBlob(tag, "c", 4 * kMiB);
  trunc.Wait();
  REQUIRE(trunc->GetReturnCode() == 0);
  const clio::run::u64 after_cut = FreeBytes();
  INFO("after a cut from 8 to 4 MiB: " << after_cut / kMiB << " MiB free");
  REQUIRE(after_cut == kTier - 16 * kMiB);
}

TEST_CASE("a refresh while held blocks are released", "[cte][space][1741]") {
  if (!Phase("release")) return;
  ctp::SystemInfo::Setenv("CLIO_TEST_RELEASE_PAUSE_MS", "2500", 1);
  StartRuntime(true);
  const TagId tag = MakeTag();
  const clio::run::u64 empty = FreeBytes();
  REQUIRE(Put(tag, "a", 0, 8 * kMiB) == 0);
  REQUIRE(Put(tag, "b", 0, 8 * kMiB) == 0);
  REQUIRE(Del(tag, "a") == 0);  // held until the flush
  REQUIRE(FreeBytes() == empty - 8 * kMiB);

  auto *cte = CLIO_CTE_CLIENT;
  const auto start = Clock::now();
  auto flush = cte->AsyncFlushMetadata();
  clio::run::u64 most = 0;
  while (Clock::now() - start < std::chrono::milliseconds(5000)) {
    most = std::max(most, FreeBytes());
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  flush.Wait();
  INFO("most free during the release: " << most / kMiB << " MiB, right: "
       << (empty - 8 * kMiB) / kMiB);
  REQUIRE(most == empty - 8 * kMiB);
}

TEST_CASE("a wrong count is corrected under constant load",
          "[cte][space][1741]") {
  if (!Phase("load")) return;
  constexpr int kThreads = 4;
  constexpr clio::run::u64 kDrift = 12 * kMiB;
  ctp::SystemInfo::Setenv("CLIO_TEST_SPACE_DRIFT",
                          std::to_string(kDrift).c_str(), 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SPACE_PAUSE_MS", "5", 1);
  // Not overwritten: with an hour here the count must stay wrong.
  ctp::SystemInfo::Setenv("CLIO_TEST_SPACE_SYNC_AGE_MS", "3000", 0);
  StartRuntime(false);
  const TagId tag = MakeTag();
  std::atomic<bool> stop{false};
  std::atomic<int> failed{0};
  std::vector<std::thread> load;
  for (int t = 0; t < kThreads; ++t) {
    load.emplace_back([&, t] {
      const std::string name = "load" + std::to_string(t);
      while (!stop.load()) {
        if (Put(tag, name, 0, kMiB) != 0 || Del(tag, name) != 0) ++failed;
      }
    });
  }
  // At most kThreads MiB are really in use.
  const clio::run::u64 least = kTier - kThreads * kMiB;
  const auto start = Clock::now();
  bool wrong = false, corrected = false;
  while (!corrected && Clock::now() - start < std::chrono::seconds(20)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const clio::run::u64 now = FreeBytes();
    if (now < least) wrong = true;
    if (wrong && now >= least) corrected = true;
  }
  stop.store(true);
  for (auto &t : load) t.join();
  REQUIRE(failed.load() == 0);
  REQUIRE(wrong);
  REQUIRE(corrected);
}

SIMPLE_TEST_MAIN()
