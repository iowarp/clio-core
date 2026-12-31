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
 * A program that connects while the daemon is still composing its pools gets
 * the shared-memory cache of the finished stack.
 *
 * The daemon composes the CTE core first and the cache in front of it last,
 * with many small pools in between. The client connects as soon as the daemon
 * answers, which is while those pools are being created. The core names its
 * cache in the answer to the client's bind, so an answer given too early says
 * "no cache", and the client would run without one for good.
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "clio_cte/core/core_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

/** Port of this test's daemon; no other test uses it. */
constexpr unsigned kPort = 11460;

/** Pools composed between the core and its cache. */
constexpr int kPoolsBetween = 200;

/**
 * Write the daemon's config: core, kPoolsBetween RAM devices, cache.
 * @param path file to write
 */
void WriteServerConfig(const std::string &path) {
  std::ofstream f(path);
  REQUIRE(f.is_open());
  f << R"(
runtime:
  num_threads: 4
  queue_depth: 1024

compose:
  - mod_name: clio_cte_core
    pool_name: clio_cte
    pool_query: local
    pool_id: 512.0
    storage:
      - path: "ram::early_client_dram"
        bdev_type: "ram"
        capacity_limit: "64MB"
        score: 1.0
    dpe:
      dpe_type: "max_bw"
)";
  for (int i = 0; i < kPoolsBetween; ++i) {
    f << "  - mod_name: clio_bdev\n"
      << "    pool_name: \"ram::early_client_" << i << "\"\n"
      << "    pool_query: local\n"
      << "    pool_id: \"" << 3000 + i << ".0\"\n"
      << "    bdev_type: ram\n"
      << "    capacity: \"1MB\"\n";
  }
  f << R"(
  - mod_name: clio_cte_core_shm_cache_writethru
    pool_name: clio_cte_core_shm_cache_writethru
    pool_query: local
    pool_id: "568.0"
    next_pool_id: "512.0"
    capacity: "16M"
    log_depth: 1024
    max_blobs: 1024
)";
}

/**
 * Whether a directory lists a file. Windows cannot open a socket file, so
 * asking for the file itself (fs::exists) throws there.
 * @param path the file
 * @return true when its directory has an entry of its name
 */
bool Listed(const fs::path &path) {
  std::error_code ec;
  fs::directory_iterator it(path.parent_path(), ec);
  for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
    if (it->path().filename() == path.filename()) return true;
  }
  return false;
}

/**
 * Wait up to 30 s for a file to appear, and a moment more for its owner to
 * listen on it.
 * @param path the file
 */
void WaitForFile(const fs::path &path) {
  bool there = Listed(path);
  for (int i = 0; i < 3000 && !there; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    there = Listed(path);
  }
  REQUIRE(there);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

}  // namespace

TEST_CASE("EarlyClient - a client that beats the compose still gets the cache",
          "[cte][early_client]") {
  const char *data_dir = std::getenv("CLIO_TEST_DATA_DIR");
  REQUIRE(data_dir != nullptr);
  const fs::path conf = fs::path(data_dir) / "early_client.yaml";
  WriteServerConfig(conf.string());
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.string(), 1);

  const std::string socket = ctp::SystemInfo::GetMemfdPath(
      "clio_" + std::to_string(kPort) + ".ipc");
  std::error_code ignored;
  fs::remove(socket, ignored);  // of an earlier daemon
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort));
  // No WaitForReady: the client must arrive before the compose is finished.
  // Only the socket has to be there, which the daemon binds before it
  // composes: macOS refuses a connection to a missing one at once.
  WaitForFile(socket);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  const auto t0 = std::chrono::steady_clock::now();
  REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
  std::printf("early client: bound to the cache after %lld ms\n",
              static_cast<long long>(
                  std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count()));

  auto *cte = CLIO_CTE_CLIENT;
  REQUIRE(cte->HasCache());

  // The cache works: a put is served by it, and reads back.
  clio::cte::core::Tag tag("early_client");
  const std::string want(4096, 'e');
  auto put = cte->AsyncPutBlob(tag.GetTagId(), "b", 0, want.size(),
                               want.data());
  put.Wait();
  REQUIRE(put->GetReturnCode() == 0);
  std::string got(want.size(), 0);
  auto get = cte->AsyncGetBlob(tag.GetTagId(), "b", 0, got.size(), 0,
                               got.data());
  get.Wait();
  REQUIRE(get->GetReturnCode() == 0);
  REQUIRE(got == want);

  server.Stop();
  std::error_code ec;
  fs::remove(conf, ec);
}

SIMPLE_TEST_MAIN()
