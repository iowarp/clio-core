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

#ifndef CLIO_FED_TEST_CLIENT_H_
#define CLIO_FED_TEST_CLIENT_H_

#include <clio_runtime/clio_runtime.h>

#include "fed_test_tasks.h"

namespace clio::run::fed_test {

/** Client API for the federation test ChiMod (issue #270). */
class Client : public clio::run::ContainerClient {
 public:
  /** Default constructor */
  CTP_CROSS_FUN Client() = default;

  /** Constructor with pool ID */
  CTP_CROSS_FUN explicit Client(const clio::run::PoolId &pool_id) {
    Init(pool_id);
  }

  /**
   * Create the container
   * @param pool_query Pool routing information
   * @param pool_name Unique name for the pool
   * @param custom_pool_id Pool id to create
   * @return Future for the CreateTask
   */
  clio::run::Future<CreateTask> AsyncCreate(
      const clio::run::PoolQuery &pool_query, const std::string &pool_name,
      const clio::run::PoolId &custom_pool_id) {
    auto *ipc_manager = CLIO_CPU_IPC;
    auto task = ipc_manager->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        CreateParams::chimod_lib_name, pool_name, custom_pool_id, this);
    return ipc_manager->Send(task);
  }

  /**
   * Monitor container state
   * @param pool_query Pool routing information
   * @param query Monitor query string
   * @return Future for the MonitorTask
   */
  clio::run::Future<MonitorTask> AsyncMonitor(
      const clio::run::PoolQuery &pool_query, const std::string &query) {
    auto *ipc_manager = CLIO_CPU_IPC;
    auto task = ipc_manager->NewTask<MonitorTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, query);
    return ipc_manager->Send(task);
  }

  /**
   * Echo a message; the reply names the runtime that executed the task.
   * Route with PoolQuery::Federated(id) to run it on a federation.
   * @param pool_query Pool routing information
   * @param msg Message to echo
   * @param delay_ms Sleep this long before replying (keeps it in flight)
   * @return Future for the EchoTask
   */
  clio::run::Future<EchoTask> AsyncEcho(const clio::run::PoolQuery &pool_query,
                                        const std::string &msg,
                                        clio::run::u32 delay_ms = 0) {
    auto *ipc_manager = CLIO_CPU_IPC;
    auto task = ipc_manager->NewTask<EchoTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, msg, delay_ms);
    return ipc_manager->Send(task);
  }
};

}  // namespace clio::run::fed_test

#endif  // CLIO_FED_TEST_CLIENT_H_
