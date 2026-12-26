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
 * A container's first tasks can arrive together and before its Create is
 * done. Each needs the container's shared core client, which used to be made
 * by whoever found it missing: two did at once, one freed the client the
 * other was using, and that one's task went to a garbage pool id and was
 * dropped by the send path, so the flush that waited for it never returned.
 */

#include <clio_cte/core/core_client.h>
#include <clio_cte/core/shared_client.h>
#include <clio_cte/replication/replication_client.h>
#include <clio_ctp/introspect/system_info.h>
#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/ipc/ipc_run2run.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "simple_test.h"

namespace {

namespace cte = clio::cte::core;
namespace repl = clio::cte::replication;
using clio::run::PoolId;
using clio::run::PoolQuery;

constexpr int kPuts = 16;
constexpr size_t kPutSize = 4096;

/** Start the runtime with one file-backed core (pool 512.0), once. */
void StartRuntime() {
  static bool done = false;
  if (done) return;
  done = true;
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  const std::string dir = (d != nullptr && *d != '\0') ? d : ".";
  const std::string conf = dir + "/first_client_race.yaml";
  const std::string data = dir + "/first_client_race.dat";
  for (const auto &e : std::filesystem::directory_iterator(dir)) {
    if (e.path().filename().string().rfind("first_client_race", 0) == 0) {
      std::error_code ec;
      std::filesystem::remove(e.path(), ec);
    }
  }
  std::ofstream(conf) << "runtime:\n  num_threads: 4\n"
                         "compose:\n"
                         "  - mod_name: clio_cte_core\n"
                         "    pool_name: clio_cte\n"
                         "    pool_query: local\n"
                         "    pool_id: 512.0\n"
                         "    storage:\n"
                         "      - path: \"" << data << "\"\n"
                         "        bdev_type: \"file\"\n"
                         "        capacity_limit: \"64MB\"\n"
                         "        score: 0.2\n"
                         "        persistence_level: \"temporary\"\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.c_str(), 1);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  REQUIRE(cte::CLIO_CTE_CLIENT_INIT());
}

/** Wait for a future without risking a hang. @return whether it completed */
template <typename FutureT>
bool DoneWithin(FutureT &fut, int seconds) {
  for (int i = 0; i < seconds * 100; ++i) {
    if (fut.IsComplete()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

/** Create a replication pool over the default core (next pool left null, so
 *  that it falls back to it). */
clio::run::u32 CreateReplication(const PoolId &id, const char *name) {
  repl::Client client(id, cte::kCtePoolId);
  repl::ReplicationConfig params;
  params.next_pool_id_ = PoolId::GetNull();
  params.num_replicas_ = 1;
  params.replicate_period_ms_ = 0;  // the put itself writes the replica
  auto create =
      client.AsyncCreateReplication(PoolQuery::Local(), name, id, params);
  create.Wait();
  return create->GetReturnCode();
}

}  // namespace

TEST_CASE("SharedClient - first users at once share one client",
          "[cte][shared_client]") {
  ctp::SystemInfo::Setenv("CLIO_TEST_FIRST_CLIENT_DELAY_MS", "50", 1);
  cte::SharedClient client;
  constexpr int kThreads = 8;
  std::atomic<int> ready{0};
  std::vector<cte::Client *> got(kThreads, nullptr);
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i]() {
      ready.fetch_add(1);
      while (ready.load() != kThreads) std::this_thread::yield();
      got[i] = client.Ensure(PoolId(900, 1));
    });
  }
  for (auto &t : threads) t.join();
  for (cte::Client *c : got) {
    REQUIRE(c == client.get());
    REQUIRE(c->pool_id_ == PoolId(900, 1));
  }
  // A client already handed out survives a change of pool.
  REQUIRE(client.Set(PoolId(901, 2))->pool_id_ == PoolId(901, 2));
  REQUIRE(got[0]->pool_id_ == PoolId(900, 1));
  REQUIRE(client.Ensure(PoolId(900, 1))->pool_id_ == PoolId(901, 2));
}

TEST_CASE("Replication - first puts at once all complete",
          "[cte][shared_client][replication]") {
  StartRuntime();
  ctp::SystemInfo::Setenv("CLIO_TEST_FIRST_CLIENT_DELAY_MS", "200", 1);
  const PoolId pool(593, 0);
  REQUIRE(CreateReplication(pool, "first_client_race_repl") == 0);
  auto tag_task = CLIO_CTE_CLIENT->AsyncGetOrCreateTag("first_client_race");
  tag_task.Wait();
  REQUIRE(tag_task->GetReturnCode() == 0);
  const cte::TagId tag = tag_task->tag_id_;

  cte::Client client(pool);
  std::vector<std::string> bytes;
  for (int i = 0; i < kPuts; ++i) {
    bytes.emplace_back(kPutSize, static_cast<char>('a' + i));
  }
  std::vector<clio::run::Future<cte::PutBlobTask>> puts;
  for (int i = 0; i < kPuts; ++i) {
    puts.push_back(client.AsyncPutBlob(tag, "b" + std::to_string(i), 0,
                                       kPutSize, bytes[i].data()));
  }
  for (auto &p : puts) {
    REQUIRE(DoneWithin(p, 30));
    REQUIRE(p->GetReturnCode() == 0);
  }
}

/** Send a tag create bound for the network to @p pool; it must come back with
 *  kUnknownPoolRc, at once. */
void RequireUnknownPool(const PoolId &pool) {
  cte::Client client(pool);
  auto tag = client.AsyncGetOrCreateTag("unknown_pool_tag",
                                        cte::TagId::GetNull(),
                                        PoolQuery::Physical(0));
  REQUIRE(DoneWithin(tag, 5));
  REQUIRE(static_cast<int>(tag->GetReturnCode()) ==
          clio::run::kUnknownPoolRc);
}

TEST_CASE("SendIn - a task for a pool that is not here fails, not hangs",
          "[runtime][unknown_pool]") {
  StartRuntime();
  // Never created: the pool id a freed client left behind in #1568.
  const PoolId nowhere(3811057000u, 3807851014u);
  RequireUnknownPool(nowhere);

  // The same pool id works once its pool exists, and fails after a destroy.
  const PoolId late(594, 0);
  RequireUnknownPool(late);
  REQUIRE(CreateReplication(late, "unknown_pool_late") == 0);
  cte::Client client(late);
  auto served = client.AsyncGetOrCreateTag("unknown_pool_tag",
                                           cte::TagId::GetNull(),
                                           PoolQuery::Physical(0));
  REQUIRE(DoneWithin(served, 30));
  REQUIRE(served->GetReturnCode() == 0);
  auto destroy = CLIO_ADMIN->AsyncDestroyPool(PoolQuery::Local(), late);
  REQUIRE(DoneWithin(destroy, 30));
  REQUIRE(destroy->GetReturnCode() == 0);
  RequireUnknownPool(late);

  // Senders that do not wait: each task is still completed once, and the
  // runtime keeps serving.
  cte::Client lost(nowhere);
  for (int i = 0; i < 64; ++i) {
    lost.AsyncGetOrCreateTag("unknown_pool_tag", cte::TagId::GetNull(),
                             PoolQuery::Physical(0));
  }
  std::this_thread::sleep_for(std::chrono::seconds(1));
  auto after = CLIO_CTE_CLIENT->AsyncGetOrCreateTag("after_dropped");
  REQUIRE(DoneWithin(after, 30));
  REQUIRE(after->GetReturnCode() == 0);
}

SIMPLE_TEST_MAIN()
