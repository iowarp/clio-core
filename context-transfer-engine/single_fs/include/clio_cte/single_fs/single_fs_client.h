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
 * Client of the single_fs pool. The namespace is not reached through tasks:
 * Attach maps the node's shared-memory segment and returns a View that
 * clients use for every namespace operation. The tasks here create the
 * pool, wait for the drain and run the periodic drain.
 */
#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_

#include <memory>
#include <string>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/single_fs/sfs_ns.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::single_fs {

/** Client of one single_fs pool (one node's namespace). */
class Client : public clio::run::ContainerClient {
 public:
  Client() { pool_id_ = clio::run::PoolId::GetNull(); }
  explicit Client(const clio::run::PoolId &pool_id) { pool_id_ = pool_id; }

  /** @return the bound pool id. */
  const clio::run::PoolId &GetPoolId() const { return pool_id_; }

#if CTP_IS_HOST
  /**
   * Create the single_fs pool.
   * @param pool_query where to create (use Dynamic)
   * @param pool_name pool name
   * @param custom_pool_id pool id to create
   * @param params namespace sizing
   * @return creation future
   */
  clio::run::Future<CreateTask> AsyncCreate(
      const clio::run::PoolQuery &pool_query, const std::string &pool_name,
      const clio::run::PoolId &custom_pool_id, const SingleFsConfig &params) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        SingleFsConfig::chimod_lib_name, pool_name, custom_pool_id, this,
        params);
    pool_id_ = custom_pool_id;
    return ipc->Send(task);
  }

  /**
   * Wait until the op log is applied through a seq (a mutation's seq, or
   * the segment's PushedSeq). Completes with ETIMEDOUT after timeout_ms.
   * @param seq the seq to wait for
   * @param timeout_ms give up after this long
   * @return sync future; applied_ is valid after Wait()
   */
  clio::run::Future<SyncTask> AsyncSync(clio::run::u64 seq, double timeout_ms) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<SyncTask>(clio::run::CreateTaskId(), pool_id_,
                                       clio::run::PoolQuery::Local(), seq,
                                       timeout_ms);
    return ipc->Send(task);
  }

  /**
   * Periodic drain of the op log (the runtime's own task: it never completes).
   * @param period_us the drain period in microseconds
   * @return the periodic task's future (dropped by the caller)
   */
  clio::run::Future<DrainTask> AsyncDrain(double period_us) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<DrainTask>(clio::run::CreateTaskId(), pool_id_,
                                        clio::run::PoolQuery::Local());
    task->SetPeriod(period_us, clio::run::kMicro);
    task->SetFlags(TASK_PERIODIC);
    return ipc->Send(task);
  }
#endif  // CTP_IS_HOST

  /**
   * Map this pool's namespace segment on this node. The View is cached: the
   * first successful call attaches, later calls return the same View.
   * @return the mapped View, or null when the segment is not formatted yet
   *         (or this process has no metadata segment, e.g. a remote client)
   */
  std::shared_ptr<ns::View> Attach();

 private:
  std::shared_ptr<ns::View> view_;  ///< the cached mapping (null until Attach)
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
