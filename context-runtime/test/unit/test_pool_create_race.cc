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
 * #1832: creates of one pool that arrive together. Each must come back with
 * the pool's one real container in place: a module that took the stateless
 * static container instead (hash_fs did, of its stream pool) answers from
 * empty state from then on.
 */

#include "../simple_test.h"

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/container.h"
#include "clio_runtime/pool_manager.h"

#include <clio_runtime/bdev/bdev_client.h>
#include <clio_runtime/bdev/bdev_tasks.h>

namespace {

constexpr clio::run::u32 kPools = 20;      ///< pools created
constexpr clio::run::u32 kCreates = 8;     ///< creates of each, at once
constexpr clio::run::u32 kFirstMajor = 7000;

/**
 * This node's real container of a pool, as a module looks it up.
 * @param id the pool
 * @return its address, null if none is registered
 */
const clio::run::Container *LocalContainer(const clio::run::PoolId &id) {
  auto *pm = CLIO_POOL_MANAGER;
  clio::run::ContainerHold h = pm->GetLocalContainer(id).get();
  return h ? &*h : nullptr;
}

/**
 * Create one pool kCreates times at once and look its container up the moment
 * each create is done.
 * @param i the pool's number
 * @param missing creates that were done before a container was registered
 * @param differ creates that saw another container than the pool ends up with
 */
void CreateAtOnce(clio::run::u32 i, int *missing, int *differ) {
  const clio::run::PoolId id(kFirstMajor + i, 0);
  const std::string name = "ram::create_race_" + std::to_string(i);
  clio::run::bdev::Client client(id);
  using CreateFuture = decltype(client.AsyncCreate(
      clio::run::PoolQuery::Local(), name, id, clio::run::bdev::BdevType::kRam,
      1024 * 1024));
  std::vector<CreateFuture> creates;
  for (clio::run::u32 k = 0; k < kCreates; ++k) {
    creates.push_back(client.AsyncCreate(clio::run::PoolQuery::Local(), name,
                                         id, clio::run::bdev::BdevType::kRam,
                                         1024 * 1024));
  }
  std::vector<const clio::run::Container *> seen(kCreates, nullptr);
  std::vector<bool> done(kCreates, false);
  for (clio::run::u32 left = kCreates; left > 0;) {
    for (clio::run::u32 k = 0; k < kCreates; ++k) {
      if (done[k] || !creates[k].IsComplete()) continue;
      seen[k] = LocalContainer(id);
      done[k] = true;
      --left;
    }
  }
  for (auto &c : creates) {
    c.Wait();
    REQUIRE(c->GetReturnCode() == 0);
  }
  const clio::run::Container *now = LocalContainer(id);
  REQUIRE(now != nullptr);
  for (const clio::run::Container *s : seen) {
    if (s == nullptr) {
      ++*missing;
    } else if (s != now) {
      ++*differ;
    }
  }
}

}  // namespace

TEST_CASE("creates of one pool at once all end with its one container",
          "[pool][create][race]") {
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  SimpleTest::g_test_finalize = clio::run::CLIO_RUNTIME_FINALIZE;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  int missing = 0, differ = 0;
  for (clio::run::u32 i = 0; i < kPools; ++i) {
    CreateAtOnce(i, &missing, &differ);
  }
  INFO("done before the container was there: " << missing
       << ", saw a container that was replaced: " << differ);
  REQUIRE(missing == 0);
  REQUIRE(differ == 0);
}

SIMPLE_TEST_MAIN()
