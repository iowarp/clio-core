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
 * Policy caches over a volatile and a persistent core.
 *
 * One runtime composes two DISCONNECTED cores -- persistent 512.0 (file tier,
 * WAL on) and volatile 540.0 (a small RAM tier, given a metadata_log_path it
 * must ignore) -- and the test creates three caches over them:
 *   566.0 write-through, 567.0 write-back (fallback on, no periodic flush),
 *   568.0 write-back with fallback_to_persistent: false,
 *   571.0 write-back with write_around_kb 64,
 *   572.0 write-back with flush_dirty_mb 1 (continuous flushing),
 *   569.0 write-back with flush_fill_pct 50 over its own volatile core 595.0,
 *   570.0 write-back with flush_fill_pct 100 over its own volatile core 596.0
 *         (the fill-trigger tests: their flushes cannot disturb the others).
 * Each section uses its own tag, and reads the cores directly to see where
 * the bytes are.
 */

#include <iostream>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/cache_base/cache_base.h>
#include <clio_cte/core/big_sync.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_config.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_cte/core_persist_write_back/core_persist_write_back_client.h>
#include <clio_cte/core_persist_write_thru/core_persist_write_thru_client.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <algorithm>
#include <atomic>
#include <random>
#include <thread>
#include <vector>

#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::core::TagId;

static std::string TestDir() {
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  return (d && *d) ? d : ".";
}

static const clio::run::PoolId kPersistentPool(512, 0);
static const clio::run::PoolId kVolatilePool(540, 0);
static const clio::run::PoolId kThruPool(566, 0);
static const clio::run::PoolId kBackPool(567, 0);
static const clio::run::PoolId kStrictPool(568, 0);
/** Write-back cache that writes 64 KiB and more around, over kVolatilePool. */
static const clio::run::PoolId kAroundPool(571, 0);
/** Write-back cache that flushes continuously, over kVolatilePool. */
static const clio::run::PoolId kFlowPool(572, 0);
/** Write-back cache with the fill trigger at kFillPct, over kFillVolPool. */
static const clio::run::PoolId kFillPool(569, 0);
/** Write-back cache with the fill trigger at 100%, over kWedgeVolPool. */
static const clio::run::PoolId kWedgePool(570, 0);
/** kFillPool's own volatile core (an 8 MiB RAM tier). */
static const clio::run::PoolId kFillVolPool(595, 0);
/** kWedgePool's own volatile core (an 8 MiB RAM tier). */
static const clio::run::PoolId kWedgeVolPool(596, 0);
/** kFillPool's flush_fill_pct. */
static constexpr clio::run::u32 kFillPct = 50;
// Durability cores (majors spaced: bdev ids are core major + device index).
/** Unstated durability, persistent bdev only: inferred persistent. */
static const clio::run::PoolId kInferPersPool(580, 0);
/** Unstated durability, persistent + volatile bdevs: inferred volatile. */
static const clio::run::PoolId kInferVolPool(585, 0);
/** durability: volatile stated over a persistent bdev; switched at runtime. */
static const clio::run::PoolId kSwitchPool(590, 0);
/** Volatile RAM tier: small, so eviction and fallback are reachable. */
static constexpr clio::run::u64 kVolatileBytes = 8ULL << 20;
static constexpr clio::run::u64 kMiB = 1ULL << 20;

/** Paths the fixture owns. */
struct Paths {
  std::string dir = TestDir();
  std::string config = dir + "/policy_cache_config.yaml";
  std::string file_tier = dir + "/policy_cache_file.dat";
  std::string pers_log = dir + "/policy_cache_pers_log";
  std::string vol_log = dir + "/policy_cache_vol_log";
  std::string restart = dir + "/policy_cache_restart.bin";
  std::string dur_file = dir + "/policy_cache_dur_file.dat";
  std::string dur_mixed_file = dir + "/policy_cache_dur_mixed.dat";
  std::string dur_switch_file = dir + "/policy_cache_dur_switch.dat";
  std::string dur_extra_file = dir + "/policy_cache_dur_extra.dat";
  std::string dur_pers_log = dir + "/policy_cache_dur_pers_log";
  std::string dur_mixed_log = dir + "/policy_cache_dur_mixed_log";
  std::string dur_switch_log = dir + "/policy_cache_dur_switch_log";
  std::string fill_log = dir + "/policy_cache_fill_log";
  std::string wedge_log = dir + "/policy_cache_wedge_log";
  std::string size_fail = dir + "/policy_cache_size_fail";
  std::string flush_fail = dir + "/policy_cache_flush_fail";
  std::string flush_hold = dir + "/policy_cache_flush_hold";
};

/** Remove every file under the test dir whose name starts with `prefix`. */
static void RemovePrefixed(const std::string &dir, const std::string &prefix) {
  std::error_code ec;
  for (const auto &e : fs::directory_iterator(dir, ec)) {
    if (e.path().filename().string().rfind(prefix, 0) == 0) {
      fs::remove_all(e.path(), ec);
    }
  }
}

/** Count files under `dir` whose names start with `prefix`. */
static size_t CountPrefixed(const std::string &dir, const std::string &prefix) {
  size_t n = 0;
  std::error_code ec;
  for (const auto &e : fs::directory_iterator(dir, ec)) {
    if (e.path().filename().string().rfind(prefix, 0) == 0) ++n;
  }
  return n;
}

/** Write the compose config: the two cores, nothing else. */
static void WriteConfig(const Paths &p) {
  std::ofstream f(p.config);
  REQUIRE(f.is_open());
  f << R"(
runtime:
  num_threads: 2
  queue_depth: 1024

compose:
  - mod_name: clio_cte_core
    pool_name: cte_persistent
    pool_query: local
    pool_id: 512.0
    durability: persistent
    targets:
      neighborhood: 1
    storage:
      - path: ")" << p.file_tier << R"("
        bdev_type: "file"
        capacity_limit: "256MB"
        score: 0.2
        persistence_level: "temporary"
    performance:
      metadata_log_path: ")" << p.pers_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_volatile
    pool_query: local
    pool_id: 540.0
    targets:
      neighborhood: 1
    storage:
      - path: "ram::policy_cache_vram"
        bdev_type: "ram"
        capacity_limit: "8MB"
        score: 1.0
    performance:
      metadata_log_path: ")" << p.vol_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_dur_inferred_persistent
    pool_query: local
    pool_id: 580.0
    targets:
      neighborhood: 1
    storage:
      - path: ")" << p.dur_file << R"("
        bdev_type: "file"
        capacity_limit: "16MB"
        persistence_level: "temporary"
    performance:
      metadata_log_path: ")" << p.dur_pers_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_dur_inferred_volatile
    pool_query: local
    pool_id: 585.0
    targets:
      neighborhood: 1
    storage:
      - path: ")" << p.dur_mixed_file << R"("
        bdev_type: "file"
        capacity_limit: "16MB"
        persistence_level: "temporary"
      - path: "ram::policy_cache_dur_mixed_ram"
        bdev_type: "ram"
        capacity_limit: "8MB"
    performance:
      metadata_log_path: ")" << p.dur_mixed_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_dur_switch
    pool_query: local
    pool_id: 590.0
    durability: volatile
    targets:
      neighborhood: 1
    storage:
      - path: ")" << p.dur_switch_file << R"("
        bdev_type: "file"
        capacity_limit: "16MB"
        persistence_level: "temporary"
    performance:
      metadata_log_path: ")" << p.dur_switch_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_fill_volatile
    pool_query: local
    pool_id: 595.0
    targets:
      neighborhood: 1
    storage:
      - path: "ram::policy_cache_fill_vram"
        bdev_type: "ram"
        capacity_limit: "8MB"
        score: 1.0
    performance:
      metadata_log_path: ")" << p.fill_log << R"("

  - mod_name: clio_cte_core
    pool_name: cte_wedge_volatile
    pool_query: local
    pool_id: 596.0
    targets:
      neighborhood: 1
    storage:
      - path: "ram::policy_cache_wedge_vram"
        bdev_type: "ram"
        capacity_limit: "8MB"
        score: 1.0
    performance:
      metadata_log_path: ")" << p.wedge_log << R"("
)";
}

/** Runtime + cache pools, created once for the whole binary. */
class PolicyCacheFixture {
 public:
  Paths p_;

  PolicyCacheFixture() {
    RemovePrefixed(p_.dir, "policy_cache_");
    WriteConfig(p_);
    ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", p_.config.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_RESTART_LOG", p_.restart.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_CACHE_SIZE_FAIL_FILE",
                            p_.size_fail.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_CACHE_FLUSH_FAIL_FILE",
                            p_.flush_fail.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_HOLD_FLUSH_FILE",
                            p_.flush_hold.c_str(), 1);
    REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
    CreateCaches();
  }

  void CreateCaches() {
    {
      clio::cte::core_persist_write_thru::Client c;
      clio::cte::core_persist_write_thru::WriteThruCacheConfig params;
      params.volatile_pool_ = kVolatilePool;
      params.persistent_pool_ = kPersistentPool;
      auto f = c.AsyncCreateCache(clio::run::PoolQuery::Local(),
                                  "policy_thru", kThruPool, params);
      f.Wait();
      REQUIRE(f->GetReturnCode() == 0);
    }
    for (int kind = 0; kind < 4; ++kind) {
      const bool strict = kind == 1;
      const bool around = kind == 2;
      const bool flow = kind == 3;
      clio::cte::core_persist_write_back::Client c;
      clio::cte::core_persist_write_back::WriteBackCacheConfig params;
      params.volatile_pool_ = kVolatilePool;
      params.persistent_pool_ = kPersistentPool;
      // Flushes only when the test asks: no period, and neither the fill
      // trigger (volatile >= flush_fill_pct full) nor the continuous one
      // (flush_dirty_mb of new dirty data). Left on, the fill trigger fires
      // once an earlier test has filled the 8 MiB volatile core with clean
      // copies, and its asynchronous flush races the "dirty, not flushed"
      // checks: whether a write is on persistent yet depends on the clock.
      params.flush_period_ms_ = 0;
      params.flush_fill_pct_ = 0;
      params.flush_dirty_mb_ = flow ? 1 : 0;
      params.fallback_to_persistent_ = !strict;
      params.write_around_kb_ = around ? 64 : 0;
      auto f = c.AsyncCreateCache(
          clio::run::PoolQuery::Local(),
          flow     ? "policy_flow"
          : around ? "policy_around"
          : strict ? "policy_strict"
                   : "policy_back",
          flow     ? kFlowPool
          : around ? kAroundPool
          : strict ? kStrictPool
                   : kBackPool,
          params);
      f.Wait();
      REQUIRE(f->GetReturnCode() == 0);
    }
    // The fill-trigger caches: only the fill trigger flushes on its own.
    for (int wedge = 0; wedge < 2; ++wedge) {
      clio::cte::core_persist_write_back::Client c;
      clio::cte::core_persist_write_back::WriteBackCacheConfig params;
      params.volatile_pool_ = wedge ? kWedgeVolPool : kFillVolPool;
      params.persistent_pool_ = kPersistentPool;
      params.flush_period_ms_ = 0;
      params.flush_fill_pct_ = wedge ? 100 : kFillPct;
      params.flush_dirty_mb_ = 0;
      auto f = c.AsyncCreateCache(
          clio::run::PoolQuery::Local(), wedge ? "policy_wedge" : "policy_fill",
          wedge ? kWedgePool : kFillPool, params);
      f.Wait();
      REQUIRE(f->GetReturnCode() == 0);
    }
  }
};

static PolicyCacheFixture *Fixture() {
  static PolicyCacheFixture *f = new PolicyCacheFixture();
  return f;
}

/** A tag created on the persistent core (the tag authority). */
static TagId MakeTag(const std::string &name) {
  clio::cte::core::Client pers(kPersistentPool);
  auto f = pers.AsyncGetOrCreateTag(name);
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  return f->tag_id_;
}

/** Deterministic payload; `seed` changes every byte. */
static std::string Payload(clio::run::u64 size, char seed) {
  std::string v(size, '\0');
  for (clio::run::u64 i = 0; i < size; ++i) {
    v[i] = static_cast<char>(seed + (i * 7) % 61);
  }
  return v;
}

static clio::run::u32 Put(const clio::run::PoolId &pool, const TagId &tag,
                          const std::string &name, clio::run::u64 off,
                          const std::string &data) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncPutBlob(tag, name, off, data.size(), data.data());
  f.Wait();
  return f.get() == nullptr ? 1u : f->GetReturnCode();
}

/** Read [off, off+size); empty string when the read fails. */
static std::string Get(const clio::run::PoolId &pool, const TagId &tag,
                       const std::string &name, clio::run::u64 off,
                       clio::run::u64 size) {
  clio::cte::core::Client c(pool);
  std::string out(size, '\0');
  auto f = c.AsyncGetBlob(tag, name, off, size, 0, out.data());
  f.Wait();
  if (f.get() == nullptr || f->GetReturnCode() != 0) return std::string();
  return out;
}

/** Blob size on one pool, or -1 when that pool does not have it. */
static long long SizeOn(const clio::run::PoolId &pool, const TagId &tag,
                        const std::string &name) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncGetBlobSize(tag, name, clio::run::PoolQuery::Local());
  f.Wait();
  return f->GetReturnCode() == 0 ? static_cast<long long>(f->size_) : -1;
}

static clio::run::u32 FlushCache(const clio::run::PoolId &pool) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncFlushData(clio::run::PoolQuery::Local(), 0);
  f.Wait();
  return f->GetReturnCode();
}

/**
 * Delete a tag and its cached copies. A case that fills the small volatile
 * core calls this last: the caches share that core, and one cannot evict
 * what another put there, so a later case's optional fill would find no room.
 * @param pool the cache the tag was written through
 * @param tag the tag
 */
static void DropTag(const clio::run::PoolId &pool, const TagId &tag) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncMultiDelTag({tag}, clio::run::PoolQuery::Local());
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
}

TEST_CASE("Config - durability: stated wins, else inferred from bdevs",
          "[cte][policy_cache][config]") {
  const std::string pers_file = R"(
  - path: "/tmp/dur.dat"
    bdev_type: "file"
    capacity_limit: "1MB"
    persistence_level: "long_term"
)";
  const std::string vol_ram = R"(
  - path: "ram::dur"
    bdev_type: "ram"
    capacity_limit: "1MB"
)";
  clio::cte::core::CoreDurability d;
  std::string err;
  auto resolve = [&](const std::string &yaml) {
    clio::cte::core::Config c;
    REQUIRE(c.LoadFromString(yaml));
    REQUIRE(c.ResolveDurability(&d, &err));
    return d;
  };
  using clio::cte::core::CoreDurability;
  // Unstated: persistent only when every bdev is persistent.
  REQUIRE(resolve("storage:" + pers_file) == CoreDurability::kPersistent);
  REQUIRE(resolve("storage:" + vol_ram) == CoreDurability::kVolatile);
  REQUIRE(resolve("storage:" + pers_file + vol_ram) ==
          CoreDurability::kVolatile);
  // A file bdev with no persistence_level is volatile.
  REQUIRE(resolve(R"(storage:
  - path: "/tmp/dur2.dat"
    bdev_type: "file"
    capacity_limit: "1MB"
)") == CoreDurability::kVolatile);
  REQUIRE(resolve("dpe:\n  dpe_type: random\n") == CoreDurability::kVolatile);
  // Stated wins over the bdevs (they are checked as they register).
  REQUIRE(resolve("durability: volatile\nstorage:" + pers_file) ==
          CoreDurability::kVolatile);
  REQUIRE(resolve("durability: persistent\nstorage:" + vol_ram) ==
          CoreDurability::kPersistent);
  // An unknown class is a config error.
  clio::cte::core::Config bad;
  REQUIRE_FALSE(bad.LoadFromString("durability: sometimes\nstorage:" + vol_ram));
}

TEST_CASE("Volatile core runs without a WAL", "[cte][policy_cache][wal]") {
  auto *fx = Fixture();
  // The volatile core was given metadata_log_path; it must create nothing
  // there, while the persistent core's log shards exist.
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_vol_log") == 0);
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_pers_log") > 0);
}

TEST_CASE("Write-back: put acks from volatile, flush makes it durable",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_basic");
  const std::string v = Payload(256 * 1024, 'a');
  REQUIRE(Put(kBackPool, tag, "b0", 0, v) == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "b0") == (long long)v.size());
  REQUIRE(SizeOn(kPersistentPool, tag, "b0") == -1);  // dirty, not flushed
  REQUIRE(Get(kBackPool, tag, "b0", 0, v.size()) == v);
  // A partial overwrite of the cached copy stays in volatile.
  const std::string patch = Payload(4096, 'q');
  REQUIRE(Put(kBackPool, tag, "b0", 8192, patch) == 0);
  std::string want = v;
  want.replace(8192, patch.size(), patch);
  REQUIRE(Get(kBackPool, tag, "b0", 0, v.size()) == want);

  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(SizeOn(kPersistentPool, tag, "b0") == (long long)v.size());
  REQUIRE(Get(kPersistentPool, tag, "b0", 0, v.size()) == want);
}

TEST_CASE("Write-back: a partial write to a new blob is absorbed",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_partial_new");
  // Not from offset 0: before, this went synchronously to persistent.
  const std::string data = Payload(4096, 'n');
  REQUIRE(Put(kBackPool, tag, "p0", 4096, data) == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "p0") == 8192);
  REQUIRE(SizeOn(kPersistentPool, tag, "p0") == -1);  // dirty, not flushed
  std::string want(4096, '\0');
  want += data;  // the gap before the write reads as zeros
  REQUIRE(Get(kBackPool, tag, "p0", 0, want.size()) == want);

  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(SizeOn(kPersistentPool, tag, "p0") == (long long)want.size());
  REQUIRE(Get(kPersistentPool, tag, "p0", 0, want.size()) == want);
}

TEST_CASE("Write-back: a partial overwrite of a persistent blob is absorbed",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_partial_old");
  // The blob exists only on persistent (written below the cache).
  const std::string base = Payload(64 * 1024, 'b');
  REQUIRE(Put(kPersistentPool, tag, "o0", 0, base) == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "o0") == -1);
  const std::string patch = Payload(500, 'x');
  REQUIRE(Put(kBackPool, tag, "o0", 1000, patch) == 0);
  // Fetch-on-write: the copy holds the whole blob with the patch applied,
  // and persistent is untouched until the flush.
  std::string want = base;
  want.replace(1000, patch.size(), patch);
  REQUIRE(SizeOn(kVolatilePool, tag, "o0") == (long long)base.size());
  REQUIRE(Get(kBackPool, tag, "o0", 0, base.size()) == want);
  REQUIRE(Get(kPersistentPool, tag, "o0", 0, base.size()) == base);

  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "o0", 0, base.size()) == want);
}

TEST_CASE("Write-back: a partial write past a persistent blob's end",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_partial_grow");
  const std::string base = Payload(16 * 1024, 'g');
  REQUIRE(Put(kPersistentPool, tag, "g0", 0, base) == 0);
  const std::string tail = Payload(8192, 't');
  REQUIRE(Put(kBackPool, tag, "g0", 12 * 1024, tail) == 0);
  std::string want = base.substr(0, 12 * 1024) + tail;
  REQUIRE(SizeOn(kVolatilePool, tag, "g0") == (long long)want.size());
  REQUIRE(Get(kBackPool, tag, "g0", 0, want.size()) == want);

  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(SizeOn(kPersistentPool, tag, "g0") == (long long)want.size());
  REQUIRE(Get(kPersistentPool, tag, "g0", 0, want.size()) == want);
}

/**
 * Write shuffled chunks of many blobs from several threads, then compare every
 * blob through the cache and, once flushed, on persistent.
 * @param pool the write-back cache
 * @param tag_name a tag of this case's own
 */
static void CheckPartialWritesExact(const clio::run::PoolId &pool,
                                    const std::string &tag_name) {
  Fixture();
  const TagId tag = MakeTag(tag_name);
  // 48 x 1 MiB blobs >> the 8 MiB volatile core: every blob is created,
  // evicted (flush first), re-fetched and falls back to persistent while
  // other threads write other ranges of the same blobs.
  constexpr int kBlobs = 48;
  constexpr clio::run::u64 kBlob = kMiB;
  constexpr clio::run::u64 kChunk = 64 * 1024;
  constexpr int kChunks = static_cast<int>(kBlob / kChunk);
  constexpr int kThreads = 8;
  std::vector<std::pair<int, int>> work;  // (blob, chunk), shuffled
  for (int b = 0; b < kBlobs; ++b) {
    for (int c = 0; c < kChunks; ++c) work.emplace_back(b, c);
  }
  std::mt19937 rng(1234);
  std::shuffle(work.begin(), work.end(), rng);
  auto chunk_bytes = [](int b, int c) {
    return Payload(kChunk, static_cast<char>('A' + (b * 7 + c) % 50));
  };
  std::atomic<size_t> next{0};
  std::atomic<int> put_fail{0};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < work.size();) {
        const auto [b, c] = work[i];
        if (Put(pool, tag, "s" + std::to_string(b), c * kChunk,
                chunk_bytes(b, c)) != 0) {
          put_fail.fetch_add(1);
        }
      }
    });
  }
  for (auto &th : threads) th.join();
  REQUIRE(put_fail.load() == 0);
  auto expect = [&](int b) {
    std::string want;
    for (int c = 0; c < kChunks; ++c) want += chunk_bytes(b, c);
    return want;
  };
  int bad_cache = 0;
  for (int b = 0; b < kBlobs; ++b) {
    if (Get(pool, tag, "s" + std::to_string(b), 0, kBlob) != expect(b)) {
      ++bad_cache;
    }
  }
  INFO("blobs read back wrong through the cache: " << bad_cache);
  REQUIRE(bad_cache == 0);
  REQUIRE(FlushCache(pool) == 0);
  int bad_pers = 0;
  for (int b = 0; b < kBlobs; ++b) {
    if (Get(kPersistentPool, tag, "s" + std::to_string(b), 0, kBlob) !=
        expect(b)) {
      ++bad_pers;
    }
  }
  INFO("blobs wrong on persistent after the flush: " << bad_pers);
  REQUIRE(bad_pers == 0);
  DropTag(pool, tag);
  for (int b = 0; b < kBlobs; ++b) {
    REQUIRE(SizeOn(kVolatilePool, tag, "s" + std::to_string(b)) == -1);
  }
}

TEST_CASE("Write-back: concurrent partial writes under eviction are exact",
          "[cte][policy_cache][write_back][stress]") {
  CheckPartialWritesExact(kBackPool, "pc_wb_partial_stress");
}

TEST_CASE("Write-back: partial writes under continuous flushing are exact",
          "[cte][policy_cache][write_back][stress]") {
  CheckPartialWritesExact(kFlowPool, "pc_wb_flow_stress");
}

/**
 * Write a blob while a flush of another one is held up, and return how many
 * blobs that flush made durable.
 * @param pool the write-back cache
 * @param tag_name a tag of this case's own
 * @param late_bytes size of the blob written meanwhile
 * @param cached receives whether that blob was dirty in the cache: it goes
 *        straight to the persistent pool when the volatile one is full, as an
 *        earlier case's deletes may leave it for a while
 */
static clio::run::u64 FlushedWithLateWriteOnce(const clio::run::PoolId &pool,
                                               const std::string &tag_name,
                                               size_t late_bytes,
                                               bool *cached) {
  auto *fx = Fixture();
  const TagId tag = MakeTag(tag_name);
  const std::string early = Payload(4096, 'e'), late = Payload(late_bytes, 'l');
  REQUIRE(FlushCache(pool) == 0);  // nothing of earlier cases is dirty
  REQUIRE(Put(pool, tag, "early", 0, early) == 0);
  { std::ofstream f(fx->p_.flush_hold); }
  clio::cte::core::Client c(pool);
  auto flush = c.AsyncFlushData(clio::run::PoolQuery::Local(), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const clio::run::u32 put = Put(pool, tag, "late", 0, late);
  *cached = SizeOn(kPersistentPool, tag, "late") == -1 &&
            SizeOn(kPersistentPool, tag, "early") == -1;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  fs::remove(fx->p_.flush_hold);
  flush.Wait();
  REQUIRE(put == 0);
  REQUIRE(flush->GetReturnCode() == 0);
  const clio::run::u64 blobs = flush->blobs_flushed_;
  REQUIRE(FlushCache(pool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "early", 0, early.size()) == early);
  REQUIRE(Get(kPersistentPool, tag, "late", 0, late.size()) == late);
  DropTag(pool, tag);
  return blobs;
}

/** FlushedWithLateWriteOnce, again until both blobs fit into the cache. */
static clio::run::u64 FlushedWithLateWrite(const clio::run::PoolId &pool,
                                           const std::string &tag_name,
                                           size_t late_bytes) {
  for (int i = 0; i < 50; ++i) {
    bool cached = false;
    const clio::run::u64 blobs = FlushedWithLateWriteOnce(
        pool, tag_name + std::to_string(i), late_bytes, &cached);
    if (cached) return blobs;
    INFO("the volatile pool was full; flushed " << blobs << ", trying again");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return 0;
}

TEST_CASE("Write-back: a blob written during a continuous flush joins it",
          "[cte][policy_cache][write_back]") {
  REQUIRE(FlushedWithLateWrite(kFlowPool, "pc_wb_flow_join", 65536) == 2);
  // Small blobs wait for the next flush: many are written again and again.
  REQUIRE(FlushedWithLateWrite(kFlowPool, "pc_wb_flow_small", 4096) == 1);
  // Without continuous flushing a flush takes what was dirty at its start.
  REQUIRE(FlushedWithLateWrite(kBackPool, "pc_wb_no_join", 65536) == 1);
}

TEST_CASE("Write-back: a background flush leaves a blob with a hole",
          "[cte][policy_cache][write_back]") {
  // Persistent would fill the hole with zeros, and the late writer's bytes
  // would go over them. Only the cache's own flushes wait for it.
  Fixture();
  const TagId tag = MakeTag("pc_wb_hole");
  const std::string part = Payload(4096, 'p');
  const long long two = 2 * static_cast<long long>(part.size());
  auto background = [] {
    clio::cte::core::Client c(kBackPool);
    auto f = c.AsyncFlushData(clio::run::PoolQuery::Local(),
                              clio::cte::cache_base::kBackgroundFlush);
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  };
  REQUIRE(FlushCache(kBackPool) == 0);
  for (const char *name : {"filled", "synced"}) {
    REQUIRE(Put(kBackPool, tag, name, part.size(), part) == 0);
  }
  REQUIRE(Put(kBackPool, tag, "whole", 0, part) == 0);
  background();
  REQUIRE(SizeOn(kPersistentPool, tag, "whole") == two / 2);
  REQUIRE(SizeOn(kPersistentPool, tag, "filled") == -1);
  REQUIRE(SizeOn(kPersistentPool, tag, "synced") == -1);
  // Filled, it goes with the next one.
  REQUIRE(Put(kBackPool, tag, "filled", 0, part) == 0);
  background();
  REQUIRE(Get(kPersistentPool, tag, "filled", 0, two) == part + part);
  REQUIRE(SizeOn(kPersistentPool, tag, "synced") == -1);
  // A caller's flush takes it as it is; the hole reads as zeros.
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "synced", 0, two) ==
          std::string(part.size(), '\0') + part);
  // Appending to what is stored makes no hole.
  REQUIRE(Put(kBackPool, tag, "filled", two, part) == 0);
  background();
  REQUIRE(SizeOn(kPersistentPool, tag, "filled") == two + two / 2);
  DropTag(kBackPool, tag);
}

TEST_CASE("Write-back: a batch of partial writes is absorbed",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_batch");
  // m0 exists on persistent; m1 is new. The batch patches m0 twice (in
  // order, overlapping) and writes m1 from a nonzero offset, as the FUSE
  // adapter's write-behind batches do.
  const std::string base = Payload(64 * 1024, 'm');
  REQUIRE(Put(kPersistentPool, tag, "m0", 0, base) == 0);
  const std::string a = Payload(4096, 'x');
  const std::string b = Payload(2048, 'y');
  const std::string c = Payload(4096, 'z');
  const std::string staged = a + b + c;
  std::vector<clio::cte::core::MultiPutDesc> descs(3);
  descs[0] = {tag, "m0", 8192, a.size(), 0};
  descs[1] = {tag, "m0", 9216, b.size(), a.size()};
  descs[2] = {tag, "m1", 4096, c.size(), a.size() + b.size()};
  auto buf = CLIO_IPC->AllocateBuffer(staged.size());
  REQUIRE(!buf.IsNull());
  memcpy(buf.ptr_, staged.data(), staged.size());
  clio::cte::core::Client back(kBackPool);
  auto f = back.AsyncMultiPutVectored(buf.shm_.template Cast<void>(),
                                      staged.size(), descs);
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  REQUIRE(f->num_ok_ == 3);

  std::string want0 = base;
  want0.replace(8192, a.size(), a);
  want0.replace(9216, b.size(), b);
  std::string want1(4096, '\0');
  want1 += c;
  // Both land in the cache; persistent still has the old m0 and no m1.
  REQUIRE(SizeOn(kVolatilePool, tag, "m0") == (long long)base.size());
  REQUIRE(SizeOn(kPersistentPool, tag, "m1") == -1);
  REQUIRE(Get(kPersistentPool, tag, "m0", 0, base.size()) == base);
  REQUIRE(Get(kBackPool, tag, "m0", 0, base.size()) == want0);
  REQUIRE(Get(kBackPool, tag, "m1", 0, want1.size()) == want1);

  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "m0", 0, base.size()) == want0);
  REQUIRE(Get(kPersistentPool, tag, "m1", 0, want1.size()) == want1);
}

/**
 * Put records of one tag as a batch.
 * @param pool the pool to write to
 * @param tag the tag
 * @param recs blob name and bytes of each record, written from offset 0
 * @return the batch's return code
 */
static clio::run::u32 PutBatch(
    const clio::run::PoolId &pool, const TagId &tag,
    const std::vector<std::pair<std::string, std::string>> &recs) {
  std::string staged;
  std::vector<clio::cte::core::MultiPutDesc> descs;
  for (const auto &r : recs) {
    descs.push_back({tag, r.first, 0, r.second.size(), staged.size()});
    staged += r.second;
  }
  auto buf = CLIO_IPC->AllocateBuffer(staged.size());
  REQUIRE(!buf.IsNull());
  memcpy(buf.ptr_, staged.data(), staged.size());
  clio::cte::core::Client c(pool);
  auto f = c.AsyncMultiPutVectored(buf.shm_.template Cast<void>(),
                                   staged.size(), descs);
  f.Wait();
  return f->GetReturnCode();
}

TEST_CASE("Write-back: large new writes go around the cache, in order",
          "[cte][policy_cache][write_back][around]") {
  auto *fx = Fixture();
  const TagId tag = MakeTag("pc_wb_around");
  const std::string big = Payload(128 * 1024, 'b');
  const std::string big2 = Payload(128 * 1024, 'c');
  const std::string small = Payload(4096, 's');
  // Alone and as a batch: on persistent at once, no copy in the cache.
  REQUIRE(Put(kAroundPool, tag, "a0", 0, big) == 0);
  REQUIRE(PutBatch(kAroundPool, tag, {{"a1", big}, {"a2", big2}}) == 0);
  for (const char *n : {"a0", "a1", "a2"}) {
    REQUIRE(SizeOn(kVolatilePool, tag, n) == -1);
    REQUIRE(SizeOn(kPersistentPool, tag, n) == (long long)big.size());
  }
  // A batch with a small record is buffered as before.
  REQUIRE(PutBatch(kAroundPool, tag, {{"a3", big}, {"a4", small}}) == 0);
  REQUIRE(SizeOn(kPersistentPool, tag, "a3") == -1);
  REQUIRE(SizeOn(kPersistentPool, tag, "a4") == -1);
  // A small write over a page that went around, then the whole page again:
  // the cache holds the small one, so the page may not pass it.
  REQUIRE(Put(kAroundPool, tag, "a0", 8192, small) == 0);
  std::string want = big;
  want.replace(8192, small.size(), small);
  REQUIRE(Get(kAroundPool, tag, "a0", 0, want.size()) == want);
  { std::ofstream f(fx->p_.flush_fail); }  // and it cannot be flushed now
  REQUIRE(PutBatch(kAroundPool, tag, {{"a0", big2}}) == 0);
  REQUIRE(Get(kAroundPool, tag, "a0", 0, big2.size()) == big2);
  fs::remove(fx->p_.flush_fail);
  REQUIRE(FlushCache(kAroundPool) == 0);
  REQUIRE(Get(kAroundPool, tag, "a0", 0, big2.size()) == big2);
  REQUIRE(Get(kPersistentPool, tag, "a0", 0, big2.size()) == big2);
  REQUIRE(Get(kPersistentPool, tag, "a1", 0, big.size()) == big);
  REQUIRE(Get(kPersistentPool, tag, "a4", 0, small.size()) == small);
}

/**
 * A partial write while the persistent core can't say how large the blob is:
 * whatever the write returns, a read must never give zeros for the rest.
 * @param cache the cache pool to write through
 * @param tag_name name of the test's tag
 * @param batch send the write as a batch
 */
static void CheckSizeFails(const clio::run::PoolId &cache,
                           const std::string &tag_name, bool batch) {
  auto *fx = Fixture();
  const TagId tag = MakeTag(tag_name);
  const std::string base = Payload(64 * 1024, 's');
  const std::string patch = Payload(500, 'x');
  REQUIRE(Put(kPersistentPool, tag, "s0", 0, base) == 0);
  { std::ofstream f(fx->p_.size_fail); }
  REQUIRE(fs::exists(fx->p_.size_fail));
  if (batch) {
    std::vector<clio::cte::core::MultiPutDesc> descs(1);
    descs[0] = {tag, "s0", 1000, patch.size(), 0};
    auto buf = CLIO_IPC->AllocateBuffer(patch.size());
    REQUIRE(!buf.IsNull());
    memcpy(buf.ptr_, patch.data(), patch.size());
    clio::cte::core::Client c(cache);
    auto f = c.AsyncMultiPutVectored(buf.shm_.template Cast<void>(),
                                     patch.size(), descs);
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  } else {
    REQUIRE(Put(cache, tag, "s0", 1000, patch) == 0);
  }
  REQUIRE_FALSE(fs::exists(fx->p_.size_fail));  // the question did fail
  std::string want = base;
  want.replace(1000, patch.size(), patch);
  REQUIRE(Get(cache, tag, "s0", 0, base.size()) == want);
  REQUIRE(SizeOn(cache, tag, "s0") == (long long)base.size());
  REQUIRE(FlushCache(cache) == 0);
  REQUIRE(Get(cache, tag, "s0", 0, base.size()) == want);
  REQUIRE(Get(kPersistentPool, tag, "s0", 0, base.size()) == want);
}

TEST_CASE("Write-back: a partial write whose blob size can't be asked",
          "[cte][policy_cache][write_back][size_fails]") {
  CheckSizeFails(kBackPool, "pc_size_fails_back", false);
}

TEST_CASE("Write-back: a batch whose blob size can't be asked",
          "[cte][policy_cache][write_back][size_fails]") {
  CheckSizeFails(kBackPool, "pc_size_fails_batch", true);
}

TEST_CASE("Write-through: a partial write whose blob size can't be asked",
          "[cte][policy_cache][write_thru][size_fails]") {
  CheckSizeFails(kThruPool, "pc_size_fails_thru", false);
}

TEST_CASE("Write-back: an append lands after the cached bytes",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_append");
  const std::string base = Payload(8192, 'k');
  REQUIRE(Put(kPersistentPool, tag, "a0", 0, base) == 0);
  // A dirty, absorbed patch first: the append must see it and land after
  // the blob's current end, not at offset 0 of a fresh copy.
  const std::string patch = Payload(1024, 'p');
  REQUIRE(Put(kBackPool, tag, "a0", 2048, patch) == 0);
  const std::string tail = Payload(4096, 't');
  clio::cte::core::Client back(kBackPool);
  auto f = back.AsyncPutBlob(tag, "a0", 0, tail.size(), tail.data(), -1.0f,
                             clio::cte::core::Context(),
                             clio::cte::core::kCtePutAppend);
  f.Wait();
  REQUIRE(f.get() != nullptr);
  REQUIRE(f->GetReturnCode() == 0);
  std::string want = base;
  want.replace(2048, patch.size(), patch);
  want += tail;
  REQUIRE(SizeOn(kPersistentPool, tag, "a0") == (long long)want.size());
  REQUIRE(Get(kBackPool, tag, "a0", 0, want.size()) == want);
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "a0", 0, want.size()) == want);
}

TEST_CASE("Write-back: SyncTag flushes the tag's dirty copies",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_sync");
  const std::string v = Payload(64 * 1024, 'c');
  REQUIRE(Put(kBackPool, tag, "s0", 0, v) == 0);
  REQUIRE(SizeOn(kPersistentPool, tag, "s0") == -1);
  clio::cte::core::Client c(kBackPool);
  auto f = c.AsyncSyncTag(tag);
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  REQUIRE(Get(kPersistentPool, tag, "s0", 0, v.size()) == v);
}

TEST_CASE("Big files synced together wait for the right ones",
          "[cte][policy_cache][big_sync]") {
  using clio::cte::core::BigSyncs;
  using clio::cte::core::kBigSyncGroupNs;
  using clio::cte::core::kBigSyncMaxWaitNs;
  const clio::run::u64 done = 1000 * kBigSyncMaxWaitNs;
  BigSyncs all;
  REQUIRE(!all.ShouldWait(done, done));  // nobody else
  all.Start(done - 5);
  all.Start(done + kBigSyncGroupNs);      // starts a little later
  all.Start(done + kBigSyncGroupNs + 1);  // a later group
  REQUIRE(all.ShouldWait(done, done));
  all.End(done - 5);
  REQUIRE(all.ShouldWait(done, done));
  REQUIRE(all.ShouldWait(done, done + kBigSyncMaxWaitNs - 1));
  REQUIRE(!all.ShouldWait(done, done + kBigSyncMaxWaitNs));  // long enough
  all.End(done + kBigSyncGroupNs);
  REQUIRE(!all.ShouldWait(done, done));  // later ones do not hold it up
  // Two that start at the same instant count twice.
  all.Start(done);
  all.Start(done);
  all.End(done);
  REQUIRE(all.ShouldWait(done, done));
  REQUIRE(all.ShouldWait(done, done + 9, 10));  // a shorter limit
  REQUIRE(!all.ShouldWait(done, done + 10, 10));
  REQUIRE(!all.ShouldWait(done, done, 0));
  all.End(done);
  REQUIRE(!all.ShouldWait(done, done));
}

TEST_CASE("How long a synced file waits for others depends on its size",
          "[cte][policy_cache][big_sync]") {
  using clio::cte::core::kBigSyncBytes;
  using clio::cte::core::kBigSyncMaxWaitNs;
  using clio::cte::core::kMediumSyncBytes;
  using clio::cte::core::SyncWaitLimitNs;
  REQUIRE(SyncWaitLimitNs(0, 1000) == 0);
  REQUIRE(SyncWaitLimitNs(kMediumSyncBytes - 1, 1000) == 0);
  REQUIRE(SyncWaitLimitNs(kMediumSyncBytes, 1000) == 2000);
  REQUIRE(SyncWaitLimitNs(kBigSyncBytes - 1, 1000) == 2000);
  REQUIRE(SyncWaitLimitNs(kBigSyncBytes - 1, kBigSyncMaxWaitNs) ==
          kBigSyncMaxWaitNs);
  REQUIRE(SyncWaitLimitNs(kBigSyncBytes, 1) == kBigSyncMaxWaitNs);
}

TEST_CASE("Write-back: a flush that fails is reported and done again",
          "[cte][policy_cache][write_back][flush_fails]") {
  auto *fx = Fixture();
  const TagId tag = MakeTag("pc_wb_flush_fails");
  const std::string old = Payload(64 * 1024, 'o');
  const std::string v = Payload(64 * 1024, 'n');
  REQUIRE(Put(kBackPool, tag, "f0", 0, old) == 0);
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Put(kBackPool, tag, "f0", 0, v) == 0);
  clio::cte::core::Client c(kBackPool);
  { std::ofstream f(fx->p_.flush_fail); }
  for (int i = 0; i < 2; ++i) {  // not only the first sync says so
    auto f = c.AsyncSyncTag(tag);
    f.Wait();
    REQUIRE(f->GetReturnCode() != 0);
  }
  REQUIRE(FlushCache(kBackPool) != 0);
  REQUIRE(Get(kBackPool, tag, "f0", 0, v.size()) == v);  // still held
  REQUIRE(Get(kPersistentPool, tag, "f0", 0, v.size()) == old);
  fs::remove(fx->p_.flush_fail);
  auto f = c.AsyncSyncTag(tag);
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  REQUIRE(Get(kPersistentPool, tag, "f0", 0, v.size()) == v);
}

TEST_CASE("Write-back: an outdated copy goes once it can be flushed",
          "[cte][policy_cache][write_back][cache_drop]") {
  auto *fx = Fixture();
  const TagId tag = MakeTag("pc_wb_drop_retry");
  const std::string part = Payload(4096, 'p');
  const std::string other = Payload(4096, 's');
  REQUIRE(Put(kBackPool, tag, "d0", 0, Payload(64 * 1024, 'o')) == 0);
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Put(kBackPool, tag, "d0", 0, part) == 0);  // unflushed
  // What a stand-in changed arrives below the cache while nothing can be
  // flushed.
  REQUIRE(Put(kPersistentPool, tag, "d0", 32768, other) == 0);
  { std::ofstream f(fx->p_.flush_fail); }
  CLIO_IPC->NoteHandbackLanded();
  REQUIRE(Get(kBackPool, tag, "d0", 0, 4096) == part);  // not lost
  fs::remove(fx->p_.flush_fail);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  REQUIRE(Get(kBackPool, tag, "d0", 32768, 4096) == other);
  REQUIRE(Get(kBackPool, tag, "d0", 0, 4096) == part);
  DropTag(kBackPool, tag);
}

TEST_CASE("Write-back: no read returns what a cache drop was for",
          "[cte][policy_cache][write_back][cache_drop]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_drop_busy");
  constexpr int kBlobs = 8, kRounds = 150, kReaders = 3;
  auto name = [](int b) { return "b" + std::to_string(b); };
  auto seed = [](int round) { return static_cast<char>(round % 64); };
  for (int b = 0; b < kBlobs; ++b) {
    REQUIRE(Put(kBackPool, tag, name(b), 0, Payload(65536, seed(0))) == 0);
  }
  REQUIRE(FlushCache(kBackPool) == 0);
  std::atomic<bool> stop{false};
  std::atomic<int> bad{0};
  // Keeps the first page of every blob unflushed all the time.
  std::vector<std::string> last(kBlobs);
  std::thread writer([&] {
    for (int k = 0; !stop.load(); ++k) {
      const std::string v = Payload(4096, static_cast<char>(k % 50));
      if (Put(kBackPool, tag, name(k % kBlobs), 0, v) != 0) ++bad;
      last[k % kBlobs] = v;
    }
  });
  for (int r = 1; r <= kRounds; ++r) {
    const std::string v = Payload(4096, seed(r));
    for (int b = 0; b < kBlobs; ++b) {
      if (Put(kPersistentPool, tag, name(b), 32768, v) != 0) ++bad;
    }
    CLIO_IPC->NoteHandbackLanded();
    std::vector<std::thread> readers;
    for (int t = 0; t < kReaders; ++t) {
      readers.emplace_back([&, t] {
        for (int b = 0; b < kBlobs; ++b) {
          if (Get(kBackPool, tag, name((b + t) % kBlobs), 32768, 4096) != v) {
            ++bad;
          }
        }
      });
    }
    for (auto &t : readers) t.join();
  }
  stop = true;
  writer.join();
  REQUIRE(bad.load() == 0);
  for (int b = 0; b < kBlobs; ++b) {
    REQUIRE(Get(kBackPool, tag, name(b), 0, 4096) == last[b]);
  }
  DropTag(kBackPool, tag);
}

/**
 * Put a blob under a new tag of the persistent core and fsync that tag.
 * @param tag_name name of the tag
 * @return the fsync's return code
 */
static clio::run::u32 PutAndSync(const std::string &tag_name) {
  const TagId tag = MakeTag(tag_name);
  REQUIRE(Put(kPersistentPool, tag, "c0", 0, Payload(4096, 'c')) == 0);
  clio::cte::core::Client c(kPersistentPool);
  auto f = c.AsyncSyncTag(tag);
  f.Wait();
  return f->GetReturnCode();
}

TEST_CASE("Core: a commit does the steps other containers gave it first",
          "[cte][policy_cache][commit_step]") {
  Fixture();
  std::atomic<int> calls{0};
  std::atomic<bool> works{true};
  auto step = std::make_shared<clio::run::CommitStep>([&] {
    ++calls;
    return works.load();
  });
  auto *pm = CLIO_POOL_MANAGER;
  auto core = pm->GetLocalContainer(kPersistentPool);
  REQUIRE(static_cast<bool>(core));
  core.get()->AddCommitStep(step);
  REQUIRE(PutAndSync("pc_commit_step_ok") == 0);
  REQUIRE(calls.load() > 0);
  // A step that fails fails the commit, so the fsync too.
  works = false;
  REQUIRE(PutAndSync("pc_commit_step_fails") != 0);
  // A closed one is never called again.
  step->Close();
  const int before = calls.load();
  REQUIRE(PutAndSync("pc_commit_step_closed") == 0);
  REQUIRE(calls.load() == before);
}

TEST_CASE("Write-back: deleting a never-flushed blob succeeds",
          "[cte][policy_cache][write_back]") {
  Fixture();
  const TagId tag = MakeTag("pc_wb_del");
  REQUIRE(Put(kBackPool, tag, "d0", 0, Payload(4096, 'd')) == 0);
  clio::cte::core::Client c(kBackPool);
  auto f = c.AsyncDelBlob(tag, "d0");
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "d0") == -1);
  REQUIRE(SizeOn(kBackPool, tag, "d0") == -1);
}

TEST_CASE("Write-through: persistent first, copy kept current",
          "[cte][policy_cache][write_thru]") {
  Fixture();
  const TagId tag = MakeTag("pc_wt_basic");
  const std::string v1 = Payload(128 * 1024, 'e');
  REQUIRE(Put(kThruPool, tag, "t0", 0, v1) == 0);
  REQUIRE(Get(kPersistentPool, tag, "t0", 0, v1.size()) == v1);
  REQUIRE(SizeOn(kVolatilePool, tag, "t0") == (long long)v1.size());
  // A partial write reaches both; the copy never serves stale bytes.
  const std::string patch = Payload(1000, 'z');
  REQUIRE(Put(kThruPool, tag, "t0", 500, patch) == 0);
  std::string want = v1;
  want.replace(500, patch.size(), patch);
  REQUIRE(Get(kThruPool, tag, "t0", 0, v1.size()) == want);
  REQUIRE(Get(kVolatilePool, tag, "t0", 0, v1.size()) == want);
  REQUIRE(Get(kPersistentPool, tag, "t0", 0, v1.size()) == want);
}

TEST_CASE("A blob read twice is filled into the volatile core",
          "[cte][policy_cache][fill]") {
  Fixture();
  const TagId tag = MakeTag("pc_fill");
  const std::string v = Payload(300 * 1024, 'f');
  REQUIRE(Put(kPersistentPool, tag, "f0", 0, v) == 0);  // behind the cache
  REQUIRE(SizeOn(kVolatilePool, tag, "f0") == -1);
  // Default admission (on_hit_count:2): a one-time read is not copied in.
  REQUIRE(Get(kThruPool, tag, "f0", 0, v.size()) == v);
  REQUIRE(SizeOn(kVolatilePool, tag, "f0") == -1);
  REQUIRE(Get(kThruPool, tag, "f0", 0, v.size()) == v);   // 2nd miss -> fill
  REQUIRE(SizeOn(kVolatilePool, tag, "f0") == (long long)v.size());
  REQUIRE(Get(kThruPool, tag, "f0", 0, v.size()) == v);   // hit
  // A partial read fills the whole blob on its second miss.
  REQUIRE(Put(kPersistentPool, tag, "f1", 0, v) == 0);
  REQUIRE(Get(kThruPool, tag, "f1", 1000, 2000) == v.substr(1000, 2000));
  REQUIRE(Get(kThruPool, tag, "f1", 1000, 2000) == v.substr(1000, 2000));
  REQUIRE(Get(kVolatilePool, tag, "f1", 0, v.size()) == v);
}

TEST_CASE("A read-ahead hint copies a whole page in before it is read",
          "[cte][policy_cache][fill]") {
  Fixture();
  const TagId tag = MakeTag("pc_ahead");
  auto *ipc = CLIO_IPC;
  ctp::ipc::FullPtr<char> byte = ipc->AllocateBuffer(1);
  REQUIRE(!byte.IsNull());
  clio::cte::core::Client client(kBackPool);
  auto hint = [&](const char *name) {
    auto g = client.AsyncGetBlob(tag, name, 0, 1,
                                 clio::cte::core::kCtePrefetchHint,
                                 ctp::ipc::ShmPtr<>(byte.shm_),
                                 clio::run::PoolQuery::Local());
    g.Wait();
    return g->GetReturnCode();
  };
  // A page is larger than what a read miss fills (64 KiB).
  const std::string v = Payload(kMiB, 'p');
  REQUIRE(Put(kPersistentPool, tag, "0", 0, v) == 0);  // behind the cache
  REQUIRE(SizeOn(kVolatilePool, tag, "0") == -1);
  REQUIRE(hint("0") == 0);
  REQUIRE(Get(kVolatilePool, tag, "0", 0, v.size()) == v);
  REQUIRE(Get(kBackPool, tag, "0", 5000, 47008) == v.substr(5000, 47008));
  // A hint for a page with unflushed bytes leaves them alone.
  const std::string w = Payload(5000, 'w');
  REQUIRE(Put(kBackPool, tag, "0", 7000, w) == 0);
  REQUIRE(hint("0") == 0);
  REQUIRE(Get(kBackPool, tag, "0", 7000, w.size()) == w);
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "0", 7000, w.size()) == w);
  REQUIRE(hint("none") == 0);  // a hole
  REQUIRE(SizeOn(kVolatilePool, tag, "none") == -1);
  ipc->FreeBuffer(byte);
  DropTag(kBackPool, tag);
}

TEST_CASE("Write-back: eviction under a small volatile core loses nothing",
          "[cte][policy_cache][evict]") {
  Fixture();
  const TagId tag = MakeTag("pc_evict");
  // 12 x 1 MiB through an 8 MiB volatile core: early copies must be
  // flushed before they are evicted.
  std::vector<std::string> vals;
  for (int i = 0; i < 12; ++i) {
    vals.push_back(Payload(kMiB, static_cast<char>('A' + i)));
    REQUIRE(Put(kBackPool, tag, "e" + std::to_string(i), 0, vals.back()) == 0);
  }
  for (int i = 0; i < 12; ++i) {
    REQUIRE(Get(kBackPool, tag, "e" + std::to_string(i), 0, kMiB) == vals[i]);
  }
  REQUIRE(FlushCache(kBackPool) == 0);
  for (int i = 0; i < 12; ++i) {
    REQUIRE(Get(kPersistentPool, tag, "e" + std::to_string(i), 0, kMiB) ==
            vals[i]);
  }
  DropTag(kBackPool, tag);
}

TEST_CASE("Write-back: volatile-full fallback to persistent",
          "[cte][policy_cache][fallback]") {
  Fixture();
  const TagId tag = MakeTag("pc_fallback");
  // Larger than the whole volatile tier: no eviction can make it fit.
  const std::string big = Payload(kVolatileBytes + 4 * kMiB, 'k');
  REQUIRE(Put(kBackPool, tag, "big", 0, big) == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "big") == -1);
  REQUIRE(Get(kPersistentPool, tag, "big", 0, big.size()) == big);
  REQUIRE(Get(kBackPool, tag, "big", 0, big.size()) == big);

  // The same put with fallback off fails with the no-space code.
  const clio::run::u32 rc = Put(kStrictPool, tag, "big_strict", 0, big);
  REQUIRE(rc == clio::cte::core::kPutNoSpaceRc);
  REQUIRE(SizeOn(kPersistentPool, tag, "big_strict") == -1);
}

/** SetDurability on one core; returns rc and stores the previous class. */
static clio::run::u32 SetDur(const clio::run::PoolId &pool, clio::run::u32 want,
                             clio::run::u32 *previous = nullptr) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncSetDurability(want);
  f.Wait();
  if (previous != nullptr) *previous = f->previous_;
  return f->GetReturnCode();
}

/** Register a target on `pool` at runtime with an explicit level. */
static clio::run::u32 RegisterAt(const clio::run::PoolId &pool,
                                 const std::string &path,
                                 clio::run::bdev::BdevType type,
                                 const clio::run::PoolId &bdev_id,
                                 clio::run::i32 level) {
  clio::cte::core::Client c(pool);
  auto f = c.AsyncRegisterTarget(path, type, 4 * kMiB,
                                 clio::run::PoolQuery::Local(), bdev_id,
                                 clio::run::PoolQuery::Local(), 0,
                                 clio::run::u64(1) << 30, level);
  f.Wait();
  return f->GetReturnCode();
}

TEST_CASE("Durability - inferred at Create from the bdevs",
          "[cte][policy_cache][durability]") {
  auto *fx = Fixture();
  using namespace clio::cte::core;
  clio::run::u32 prev = 99;
  // All bdevs persistent: persistent (asking again changes nothing).
  REQUIRE(SetDur(kInferPersPool, kCteDurabilityPersistent, &prev) == 0);
  REQUIRE(prev == kCteDurabilityPersistent);
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_dur_pers_log") > 0);
  // A volatile bdev among them: volatile, no WAL written, and it cannot be
  // made persistent while that bdev is registered.
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_dur_mixed_log") == 0);
  REQUIRE(SetDur(kInferVolPool, kCteDurabilityPersistent, &prev) ==
          kCteVolatileTargetRc);
  REQUIRE(prev == kCteDurabilityVolatile);
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_dur_mixed_log") == 0);
}

TEST_CASE("Durability - RegisterTarget checks the bdev against the core",
          "[cte][policy_cache][durability]") {
  auto *fx = Fixture();
  using namespace clio::cte::core;
  using clio::run::bdev::BdevType;
  // A persistent core refuses a volatile bdev, whether the level is given
  // or defaulted (an unlisted target is volatile).
  REQUIRE(RegisterAt(kInferPersPool, "ram::policy_cache_dur_reject", BdevType::kRam,
                     clio::run::PoolId(580, 50), -1) == kCteVolatileTargetRc);
  REQUIRE(RegisterAt(kInferPersPool, "ram::policy_cache_dur_reject2",
                     BdevType::kRam, clio::run::PoolId(580, 51),
                     0) == kCteVolatileTargetRc);
  // A volatile core accepts a persistent bdev (with a warning).
  REQUIRE(RegisterAt(kSwitchPool, fx->p_.dur_extra_file, BdevType::kFile,
                     clio::run::PoolId(590, 50), 1) == 0);
}

TEST_CASE("Durability - SetDurability switches the WAL at runtime",
          "[cte][policy_cache][durability]") {
  auto *fx = Fixture();
  using namespace clio::cte::core;
  clio::cte::core::Client sw(kSwitchPool);
  auto tf = sw.AsyncGetOrCreateTag("dur_switch_tag");
  tf.Wait();
  REQUIRE(tf->GetReturnCode() == 0);
  const TagId tag = tf->tag_id_;
  const std::string a = Payload(64 * 1024, 'a');
  // Volatile (stated): puts work and no WAL is written.
  REQUIRE(Put(kSwitchPool, tag, "while_volatile", 0, a) == 0);
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_dur_switch_log") == 0);
  // To persistent: the WAL opens and a snapshot is written.
  clio::run::u32 prev = 99;
  REQUIRE(SetDur(kSwitchPool, kCteDurabilityPersistent, &prev) == 0);
  REQUIRE(prev == kCteDurabilityVolatile);
  REQUIRE(CountPrefixed(fx->p_.dir, "policy_cache_dur_switch_log") > 0);
  REQUIRE(Put(kSwitchPool, tag, "while_persistent", 0, a) == 0);
  REQUIRE(Get(kSwitchPool, tag, "while_volatile", 0, a.size()) == a);
  // A persistent core refuses an unknown class and volatile bdevs.
  REQUIRE(SetDur(kSwitchPool, 7) == kCteInvalidDurabilityRc);
  REQUIRE(RegisterAt(kSwitchPool, "ram::policy_cache_dur_sw_ram",
                     clio::run::bdev::BdevType::kRam, clio::run::PoolId(590, 51),
                     -1) == kCteVolatileTargetRc);
  // Back to volatile; then a volatile bdev registers, after which the core
  // cannot become persistent again.
  REQUIRE(SetDur(kSwitchPool, kCteDurabilityVolatile, &prev) == 0);
  REQUIRE(prev == kCteDurabilityPersistent);
  REQUIRE(RegisterAt(kSwitchPool, "ram::policy_cache_dur_sw_ram",
                     clio::run::bdev::BdevType::kRam, clio::run::PoolId(590, 52),
                     -1) == 0);
  REQUIRE(SetDur(kSwitchPool, kCteDurabilityPersistent) == kCteVolatileTargetRc);
  REQUIRE(Get(kSwitchPool, tag, "while_persistent", 0, a.size()) == a);
}

/**
 * Put `data` as blob `name` on `pool`, then pause past the fill trigger's
 * 10 ms check interval, so the next put checks the fill level again.
 * @return the put's return code
 */
static clio::run::u32 PutPaced(const clio::run::PoolId &pool, const TagId &tag,
                               const std::string &name,
                               const std::string &data) {
  const clio::run::u32 rc = Put(pool, tag, name, 0, data);
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  return rc;
}

/**
 * Wait (up to 3 s) until the persistent core holds a blob.
 * @return true when it got there
 */
static bool WaitOnPersistent(const TagId &tag, const std::string &name,
                             long long size) {
  for (int i = 0; i < 300; ++i) {
    if (SizeOn(kPersistentPool, tag, name) == size) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

TEST_CASE("Write-back fill trigger: clean copies do not start a flush",
          "[cte][policy_cache][fill]") {
  Fixture();
  const TagId tag = MakeTag("pc_fill_clean");
  // 7 MiB of the 8 MiB core, flushed: far past the 50% mark, all clean.
  for (int i = 0; i < 7; ++i) {
    REQUIRE(Put(kFillPool, tag, "c" + std::to_string(i), 0,
                Payload(kMiB, static_cast<char>('a' + i))) == 0);
  }
  REQUIRE(FlushCache(kFillPool) == 0);
  // A small dirty write, checked by several later puts: a flush cannot free
  // the clean copies, so none starts, and the write stays in volatile only.
  const std::string v = Payload(64 * 1024, 'x');
  for (int i = 0; i < 4; ++i) REQUIRE(PutPaced(kFillPool, tag, "x", v) == 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  REQUIRE(SizeOn(kPersistentPool, tag, "x") == -1);
  REQUIRE(Get(kFillPool, tag, "x", 0, v.size()) == v);
  REQUIRE(FlushCache(kFillPool) == 0);
  REQUIRE(Get(kPersistentPool, tag, "x", 0, v.size()) == v);
}

TEST_CASE("Write-back fill trigger: dirty copies past the mark are flushed",
          "[cte][policy_cache][fill]") {
  Fixture();
  REQUIRE(FlushCache(kFillPool) == 0);  // what earlier tests left is clean
  const TagId tag = MakeTag("pc_fill_dirty");
  // 6 MiB dirty in the 8 MiB core: past the 50% mark, so a put's check
  // starts a flush with no FlushData asked for.
  std::vector<std::string> vals;
  for (int i = 0; i < 6; ++i) {
    vals.push_back(Payload(kMiB, static_cast<char>('k' + i)));
    REQUIRE(PutPaced(kFillPool, tag, "d" + std::to_string(i), vals.back()) ==
            0);
  }
  REQUIRE(WaitOnPersistent(tag, "d0", static_cast<long long>(kMiB)));
  for (int i = 0; i < 6; ++i) {
    const std::string name = "d" + std::to_string(i);
    REQUIRE(Get(kFillPool, tag, name, 0, kMiB) == vals[i]);
  }
}

TEST_CASE("Write-back fill trigger: a core full of dirty copies is flushed",
          "[cte][policy_cache][fill]") {
  Fixture();
  const TagId tag = MakeTag("pc_fill_wedge");
  // flush_fill_pct 100 and blobs that cannot fill the core exactly: the
  // dirty bytes never reach the mark. Once a put finds the core full with
  // nothing clean to drop, the trigger flushes anyway, so the dirty copies
  // become clean (evictable) instead of every later put going through.
  constexpr clio::run::u64 kBlob = 1000 * 1000;
  std::vector<std::string> vals;
  for (int i = 0; i < 12; ++i) {
    vals.push_back(Payload(kBlob, static_cast<char>('A' + i)));
    REQUIRE(PutPaced(kWedgePool, tag, "w" + std::to_string(i), vals.back()) ==
            0);
  }
  REQUIRE(WaitOnPersistent(tag, "w0", static_cast<long long>(kBlob)));
  for (int i = 0; i < 12; ++i) {
    const std::string name = "w" + std::to_string(i);
    REQUIRE(Get(kWedgePool, tag, name, 0, kBlob) == vals[i]);
  }
  REQUIRE(FlushCache(kWedgePool) == 0);
  for (int i = 0; i < 12; ++i) {
    const std::string name = "w" + std::to_string(i);
    REQUIRE(Get(kPersistentPool, tag, name, 0, kBlob) == vals[i]);
  }
}

TEST_CASE("Write-back: MultiDelTag drops the tag's cached copies",
          "[cte][policy_cache][unlink]") {
  // hash_fs deletes a file's pages with MultiDelTag(Local) on every node's
  // cache container. Its copies must go with them: a clean one would hold
  // volatile space, a dirty one would be flushed later under the dead tag.
  Fixture();
  const TagId tag = MakeTag("pc_unlink");
  const std::string clean = Payload(64 * 1024, 'c');
  const std::string dirty = Payload(64 * 1024, 'd');
  REQUIRE(Put(kBackPool, tag, "clean", 0, clean) == 0);
  REQUIRE(FlushCache(kBackPool) == 0);
  REQUIRE(Put(kBackPool, tag, "dirty", 0, dirty) == 0);
  REQUIRE(SizeOn(kVolatilePool, tag, "clean") == 64 * 1024);
  REQUIRE(SizeOn(kVolatilePool, tag, "dirty") == 64 * 1024);
  REQUIRE(SizeOn(kPersistentPool, tag, "dirty") == -1);
  {
    clio::cte::core::Client c(kBackPool);
    auto f = c.AsyncMultiDelTag({tag}, clio::run::PoolQuery::Local());
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  }
  const long long vol_clean = SizeOn(kVolatilePool, tag, "clean");
  const long long vol_dirty = SizeOn(kVolatilePool, tag, "dirty");
  const clio::run::u32 frc = FlushCache(kBackPool);
  const long long pers_dirty = SizeOn(kPersistentPool, tag, "dirty");
  const long long pers_clean = SizeOn(kPersistentPool, tag, "clean");
  const clio::run::u32 frc2 = FlushCache(kBackPool);
  const long long vol_dirty2 = SizeOn(kVolatilePool, tag, "dirty");
  std::cout << "unlink: after MultiDelTag volatile clean=" << vol_clean
            << " dirty=" << vol_dirty << "; flush rc=" << frc
            << " persistent dirty=" << pers_dirty << " clean=" << pers_clean
            << "; second flush rc=" << frc2 << " volatile dirty=" << vol_dirty2
            << std::endl;
  REQUIRE(vol_clean == -1);   // clean copy dropped
  REQUIRE(vol_dirty == -1);   // dirty copy dropped, not kept
  REQUIRE(frc == 0);          // nothing left that fails to flush
  REQUIRE(pers_dirty == -1);  // no orphan landed under the dead tag
  REQUIRE(pers_clean == -1);
  REQUIRE(frc2 == 0);
}

SIMPLE_TEST_MAIN()
