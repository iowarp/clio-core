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
 * Write-back cache reads racing writes, flushes, evictions and fills.
 *
 * Blobs are 1 MiB pages made of 47008-byte slots (ior-hard's transfer size),
 * so slot edges never fall on 4 KiB boundaries. Writer threads rewrite single
 * slots (partial writes: a page with no volatile copy is filled first, a
 * cached one gets a dirty range); reader threads read single slots and
 * ranges spanning two slots; the volatile core is far smaller than the pages,
 * so copies are evicted and refilled all the time, and the cache flushes
 * every 200 ms. A slot is never read while it is being written (the test's
 * own per-slot lock), so every read must return exactly the slot's last
 * acknowledged version: a stale persistent byte under a dirty copy, a fill
 * that overwrote a newer write, or a half-installed copy all show up as a
 * wrong byte.
 *
 * Env knobs: CSR_FILL (the cache's `fill`: none, on_read_miss,
 * on_hit_count:N, with no fill_max_size; unset = the write-back defaults,
 * under which these 1 MiB pages are never filled) selects whether reads
 * fill copies in, so fills race writes too; CSR_SECONDS (8) sets the run
 * length.
 */

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_ctp/introspect/system_info.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "simple_test.h"

namespace {

constexpr clio::run::u64 kSlot = 47008;
constexpr clio::run::u64 kSlotsPerPage = 22;  // 22 * 47008 = 1034176 B
constexpr clio::run::u64 kPage = kSlot * kSlotsPerPage;
constexpr int kPages = 48;  // 48 MiB of pages over a 16 MiB volatile core

/** Byte j of slot s of page p at version v. */
char Pattern(int p, clio::run::u64 s, clio::run::u32 v, clio::run::u64 j) {
  return static_cast<char>((p * 37 + s * 131 + v * 29 + j * 7 + (j >> 9)) &
                           0xff);
}

/** @return the compose line setting the cache's fill from CSR_FILL, or "" */
std::string FillLine() {
  const char *fill = std::getenv("CSR_FILL");
  if (fill == nullptr || *fill == '\0') return "";
  // No size limit: the pages here (1 MiB) are larger than write-back's
  // default fill_max_size, and the fills must race the writes.
  return std::string("    fill: ") + fill + "\n    fill_max_size: \"0\"\n";
}

/**
 * Compose a persistent core (file tier), a 16 MiB volatile core and a
 * write-back cache flushing every 200 ms, and bind the client to the cache.
 * Written before CLIO_INIT so the runtime composes from it.
 */
void WriteConfig() {
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  const std::string dir = (d && *d) ? d : ".";
  const std::string path = dir + "/cache_shared_reads.yaml";
  const std::string tier = dir + "/cache_shared_reads_tier.dat";
  std::remove(tier.c_str());
  const std::string yaml =
      "runtime:\n  num_threads: 4\n  queue_depth: 1024\ncompose:\n"
      "  - mod_name: clio_cte_core\n    pool_name: clio_cte\n"
      "    pool_query: local\n    pool_id: 512.0\n"
      "    durability: persistent\n"
      "    targets:\n      neighborhood: 1\n"
      "    storage:\n"
      "      - path: \"" + tier + "\"\n        bdev_type: \"file\"\n"
      "        capacity_limit: \"1GB\"\n        score: 0.2\n"
      "        persistence_level: \"temporary\"\n"
      "    dpe:\n      dpe_type: \"max_bw\"\n"
      "  - mod_name: clio_cte_core\n    pool_name: clio_cte_volatile\n"
      "    pool_query: local\n    pool_id: 540.0\n"
      "    durability: volatile\n"
      "    targets:\n      neighborhood: 1\n"
      "    storage:\n"
      "      - path: \"ram::cache_shared_reads_dram\"\n"
      "        bdev_type: \"ram\"\n"
      "        capacity_limit: \"16MB\"\n        score: 1.0\n"
      "    dpe:\n      dpe_type: \"max_bw\"\n"
      "  - mod_name: clio_cte_core_persist_write_back\n"
      "    pool_name: clio_cte_core_persist_write_back\n"
      "    pool_query: local\n    pool_id: 567.0\n"
      "    next_volatile: \"540.0\"\n    next_persistent: \"512.0\"\n"
      "    flush_period_ms: 200\n" + FillLine();
  FILE *f = std::fopen(path.c_str(), "w");
  REQUIRE(f != nullptr);
  std::fputs(yaml.c_str(), f);
  std::fclose(f);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", path.c_str(), 1);
  ctp::SystemInfo::Setenv("CLIO_CTE_POOL", "567.0", 1);
}

/** Pages, slot versions and per-slot locks shared by the threads. */
struct Pages {
  clio::cte::core::Tag tag{"cache_shared_reads_tag"};
  std::vector<std::mutex> locks{kPages * kSlotsPerPage};
  std::vector<clio::run::u32> ver = std::vector<clio::run::u32>(
      kPages * kSlotsPerPage, 0);
  std::atomic<int> bad{0};
  std::atomic<int> io_err{0};
  std::atomic<clio::run::u64> reads{0};
  std::atomic<clio::run::u64> writes{0};

  static std::string Name(int p) { return "page" + std::to_string(p); }

  /** Write slots [s, s + n) of page p at the versions in ver (locks held). */
  void Put(int p, clio::run::u64 s, clio::run::u64 n) {
    auto *ipc = CLIO_IPC;
    ctp::ipc::FullPtr<char> b = ipc->AllocateBuffer(n * kSlot);
    for (clio::run::u64 k = 0; k < n; ++k) {
      const clio::run::u32 v = ver[p * kSlotsPerPage + s + k];
      for (clio::run::u64 j = 0; j < kSlot; ++j) {
        b.ptr_[k * kSlot + j] = Pattern(p, s + k, v, j);
      }
    }
    auto put = tag.AsyncPutBlob(Name(p), b.shm_.template Cast<void>(),
                                n * kSlot, s * kSlot, 1.0f);
    put.Wait();
    if (put->GetReturnCode() != 0) io_err++;
    writes++;
    ipc->FreeBuffer(b);
  }

  /** Read [off, off + len) of page p and check every byte (locks held). */
  void Check(int p, clio::run::u64 off, clio::run::u64 len) {
    auto *ipc = CLIO_IPC;
    ctp::ipc::FullPtr<char> b = ipc->AllocateBuffer(len);
    std::memset(b.ptr_, 0x5a, len);
    auto get = CLIO_CTE_CLIENT->AsyncGetBlob(
        tag.GetTagId(), Name(p), off, len, 0u, b.shm_.template Cast<void>(),
        clio::run::PoolQuery::Local());
    get.Wait();
    if (get->GetReturnCode() != 0) {
      io_err++;
    } else {
      for (clio::run::u64 i = 0; i < len; ++i) {
        const clio::run::u64 s = (off + i) / kSlot;
        const clio::run::u64 j = (off + i) % kSlot;
        const char want = Pattern(p, s, ver[p * kSlotsPerPage + s], j);
        if (b.ptr_[i] != want) {
          if (bad++ < 5) {
            HLOG(kError, "page {} slot {} byte {} version {}: wrong", p, s, j,
                 ver[p * kSlotsPerPage + s]);
          }
          break;
        }
      }
      reads++;
    }
    ipc->FreeBuffer(b);
  }
};

/**
 * Read a range of two neighbouring slots (or one) of a random page, holding
 * both slot locks so neither is written meanwhile.
 */
void ReadSome(Pages &pg, std::mt19937 &rng) {
  const int p = static_cast<int>(rng() % kPages);
  const clio::run::u64 s = rng() % (kSlotsPerPage - 1);
  const clio::run::u64 n = 1 + rng() % 2;
  // Start inside slot s, end inside slot s + n - 1: unaligned both ends.
  const clio::run::u64 off = s * kSlot + rng() % 4096;
  const clio::run::u64 len = n * kSlot - rng() % 8192 - (off - s * kSlot);
  std::lock_guard<std::mutex> a(pg.locks[p * kSlotsPerPage + s]);
  if (n == 2) {
    std::lock_guard<std::mutex> b(pg.locks[p * kSlotsPerPage + s + 1]);
    pg.Check(p, off, len);
  } else {
    pg.Check(p, off, len);
  }
}

}  // namespace

TEST_CASE("CacheSharedReads - a partly dirty copy reads back whole",
          "[cache][shared_reads]") {
  // Deterministic: a page made clean (flushed), evicted, then written in one
  // slot (the fill makes the copy whole first), must read back with that
  // slot new and its neighbours from the old version, across the edges.
  Pages pg;
  const int p = 0;
  pg.Put(p, 0, kSlotsPerPage);
  std::this_thread::sleep_for(std::chrono::milliseconds(600));  // flushed
  for (int q = 1; q < kPages; ++q) pg.Put(q, 0, kSlotsPerPage);  // evicts p
  pg.ver[p * kSlotsPerPage + 7] = 1;
  pg.Put(p, 7, 1);
  pg.Check(p, 6 * kSlot + 100, 3 * kSlot - 200);
  pg.Check(p, 0, kPage);
  REQUIRE(pg.io_err.load() == 0);
  REQUIRE(pg.bad.load() == 0);
}

TEST_CASE("CacheSharedReads - readers race writers, flushes and evictions",
          "[cache][shared_reads]") {
  Pages pg;
  for (int p = 0; p < kPages; ++p) pg.Put(p, 0, kSlotsPerPage);
  const char *sec = std::getenv("CSR_SECONDS");
  const auto stop_at = std::chrono::steady_clock::now() +
                       std::chrono::seconds(sec != nullptr ? std::atoi(sec) : 8);
  auto writer = [&](unsigned seed) {
    std::mt19937 rng(seed);
    while (std::chrono::steady_clock::now() < stop_at) {
      const int p = static_cast<int>(rng() % kPages);
      const clio::run::u64 s = rng() % kSlotsPerPage;
      std::lock_guard<std::mutex> g(pg.locks[p * kSlotsPerPage + s]);
      ++pg.ver[p * kSlotsPerPage + s];
      pg.Put(p, s, 1);
    }
  };
  auto reader = [&](unsigned seed) {
    std::mt19937 rng(seed);
    while (std::chrono::steady_clock::now() < stop_at) ReadSome(pg, rng);
  };
  std::vector<std::thread> th;
  for (unsigned i = 0; i < 3; ++i) th.emplace_back(writer, 7 + i);
  for (unsigned i = 0; i < 8; ++i) th.emplace_back(reader, 70 + i);
  for (auto &t : th) t.join();
  HLOG(kInfo, "cache shared reads: {} reads, {} writes, {} wrong, {} errors",
       pg.reads.load(), pg.writes.load(), pg.bad.load(), pg.io_err.load());
  REQUIRE(pg.io_err.load() == 0);
  REQUIRE(pg.bad.load() == 0);
  REQUIRE(pg.reads.load() > 100);
}

int main(int argc, char **argv) {
  WriteConfig();
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const std::string filter = (argc > 1) ? argv[1] : "";
  return SimpleTest::run_all_tests(filter);
}
