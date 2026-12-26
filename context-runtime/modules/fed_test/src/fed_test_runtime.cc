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

/** Runtime of the federation test ChiMod (issue #270). */

#include "../include/clio_runtime/fed_test/fed_test_runtime.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>

#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/ipc_manager.h"

namespace clio::run::fed_test {

clio::run::TaskResume Runtime::Create(
    clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // For tests of what happens to requests while a pool is being created.
  if (const char *slow = std::getenv("CLIO_TEST_SLOW_CREATE_MS")) {
    const auto end = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(std::atoi(slow));
    while (std::chrono::steady_clock::now() < end) {
      CLIO_CO_AWAIT(clio::run::yield(10000));
    }
  }
  HLOG(kDebug, "fed_test: created pool {}", task->pool_id_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(
    clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  task->error_message_ = "";
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(
    clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Echo(clio::run::shared_ptr<EchoTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->delay_ms_ > 0) {
    // Test-only: hold a worker so the task stays in flight.
    std::this_thread::sleep_for(std::chrono::milliseconds(task->delay_ms_));
  }
  const clio::run::u32 port = CLIO_CONFIG_MANAGER->GetPort();
  const clio::run::u64 node = CLIO_IPC->GetNodeId();
  const std::string reply = std::string(task->msg_.str()) + " from " +
                            ctp::SystemInfo::GetHostname() + ":" +
                            std::to_string(port) + " node " +
                            std::to_string(node);
  task->reply_ = clio::run::priv::string(CTP_MALLOC, reply);
  task->exec_port_ = port;
  task->exec_node_ = node;
  task->SetReturnCode(0);
  HLOG(kDebug, "fed_test: Echo '{}'", reply);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

}  // namespace clio::run::fed_test

// Define ChiMod entry points using CLIO_TASK_CC macro
CLIO_TASK_CC(clio::run::fed_test::Runtime)
