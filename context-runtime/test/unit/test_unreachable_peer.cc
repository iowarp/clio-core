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
 * Responses to a node that cannot be dialed. The walk over the parked
 * responses met each one again as soon as its send had failed, so it never
 * ended while the node was out of reach, and the thread that does all of the
 * node's sending did nothing else.
 */

#include <clio_ctp/introspect/system_info.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/ipc/ipc_run2run.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>

#include "../simple_test.h"

namespace {

/** No runtime listens here: every dial is refused. */
constexpr const char *kNobody = "127.0.0.2";
/** The port it would listen on. */
constexpr clio::run::u32 kPort = 10620;
constexpr int kResponses = 3;

/**
 * Hand a finished task's response to the network, as a worker does.
 * @param node the node that sent the task
 */
void Respond(clio::run::u64 node) {
  auto *ipc = CLIO_IPC;
  auto task = ipc->NewTask<clio::run::admin::HeartbeatTask>(
      clio::run::CreateTaskId(), clio::run::kAdminPoolId,
      clio::run::PoolQuery::Local());
  task->pool_query_.SetReturnNode(static_cast<clio::run::u32>(node));
  auto base = task.template Cast<clio::run::Task>();
  base->BeginRunContext();
  ipc->GetRun2Run()->SendOut(base);
}

}  // namespace

TEST_CASE("UnreachablePeer - its responses do not hold up the sender",
          "[runtime][unreachable_peer]") {
  // ZeroMQ connects in the background, so only a plain socket's dial fails.
  ctp::SystemInfo::Setenv("CLIO_PEER_TRANSPORT", "socket", 1);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  auto *ipc = CLIO_IPC;
  const clio::run::u64 node = ipc->AddNode(kNobody, kPort);
  REQUIRE(ipc->IsAlive(node));
  for (int i = 0; i < kResponses; ++i) Respond(node);

  static std::atomic<bool> done{false};
  std::thread([ipc] {
    ipc->GetRun2Run()->ProcessRetryQueues();
    done = true;
  }).detach();  // the broken walk cannot be joined
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!done && std::chrono::steady_clock::now() < end) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  REQUIRE(done);
}

SIMPLE_TEST_MAIN()
