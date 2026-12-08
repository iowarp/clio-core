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

#ifndef CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_CLIENT_H_
#define CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_CLIENT_H_

#include <clio_runtime/clio_runtime.h>
// admin_client.h has methods outside CTP_IS_HOST that call NewTask, which the
// GPU IpcManager lacks; GPU benchmarks include this header (bench_phase.h),
// and only the host-only methods below need it.
#if CTP_IS_HOST
#include <clio_runtime/admin/admin_client.h>
#endif
#include <clio_cte/data_reorganizer/data_reorganizer_tasks.h>

#include <string>

namespace clio::cte::data_reorganizer {

/**
 * Data reorganizer chimod client. Creates the reorganizer container and sets
 * the policy phase hint. Blob data never flows through this client: the
 * reorganizer only changes where blobs sit, by scoring them through the core.
 */
class Client : public clio::run::ContainerClient {
 public:
  /** Default: unbound client; call AsyncCreate before using the others. */
  Client() = default;

  /**
   * Bind to an existing reorganizer pool.
   * @param pool_id Pool the reorganizer container was created under
   */
  explicit Client(const clio::run::PoolId &pool_id) { Init(pool_id); }

#if CTP_IS_HOST
  /**
   * Create the reorganizer container and bind this client to it.
   * @param pool_query Routing for the create (Dynamic is the usual choice)
   * @param pool_name Pool name; the admin pool name is reserved
   * @param custom_pool_id Pool id to create the reorganizer under
   * @param params Policy, replica count, period and core pool id
   * @return future for the CreateTask
   */
  clio::run::Future<CreateTask> AsyncCreate(
      const clio::run::PoolQuery &pool_query, const std::string &pool_name,
      const clio::run::PoolId &custom_pool_id,
      const DataReorganizerConfig &params) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        DataReorganizerConfig::chimod_lib_name, pool_name, custom_pool_id,
        this, params);
    auto fut = ipc->Send(task);
    Init(custom_pool_id);
    return fut;
  }

  /**
   * Asynchronously set the policy phase hint on every reorganizer replica.
   * @param hint Opaque phase value; its meaning is the policy's
   * @param pool_query Routing (default Broadcast, so all nodes agree)
   * @return future for the ReorganizeHintTask
   */
  clio::run::Future<ReorganizeHintTask> AsyncReorganizeHint(
      clio::run::i32 hint,
      const clio::run::PoolQuery &pool_query =
          clio::run::PoolQuery::Broadcast()) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ReorganizeHintTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, hint);
    return ipc->Send(task);
  }

  /**
   * Set the policy phase hint and wait for every replica to acknowledge.
   * @param hint Opaque phase value; see AsyncReorganizeHint
   * @return return code of the hint task (0 on success)
   */
  clio::run::u32 ReorganizeHint(clio::run::i32 hint) {
    auto task = AsyncReorganizeHint(hint);
    task.Wait();
    return task->GetReturnCode();
  }
#endif  // CTP_IS_HOST

};

}  // namespace clio::cte::data_reorganizer

#endif  // CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_CLIENT_H_
