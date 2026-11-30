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
 * single_fs runtime: the owner of one node's namespace segment.
 *
 * Create formats the shared-memory segment for this pool (sized from the
 * pool's SingleFsConfig). Clients attach and work on it directly. The
 * periodic Drain pops the segment's op log and marks it applied, and
 * repairs the segment after a client died holding it. Sync waits for the
 * drain to reach a seq. Nothing here talks to another node.
 */
#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_

#include <cerrno>
#include <string>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/single_fs/sfs_ns.h>
#include <clio_cte/single_fs/single_fs_client.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::single_fs {

/** single_fs container: formats, drains and repairs the node's segment. */
class Runtime : public clio::run::Container {
 public:
  using CreateParams = SingleFsConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override = default;

  /**
   * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
   * Every method is explicit.
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(
      const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    if (task == nullptr) {
      return clio::run::TaskStat();
    }
    switch (task->method_) {
      case Method::kDrain:
        return cost::Fixed(10, 20.0f);  // periodic: pop the op log
      case Method::kSync:
        return cost::Fixed(10, 50.0f);  // waits for the drain
      case Method::kCreate:
        return cost::ContainerCreate();  // formats the segment
      case Method::kDestroy:
        return cost::ContainerDestroy();
      case Method::kMonitor:
        return cost::Fixed(5, 10.0f);
      default:
        return cost::Metadata();
    }
  }

  // ---- Method handlers ----
  /** Format the node's segment for this pool and register its locator. */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  /** Detach the segment (the owner destroys it). */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  /** No-op monitor. */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  /** Periodic: pop and apply-mark the op log; repair dead clients. */
  clio::run::TaskResume Drain(clio::run::shared_ptr<DrainTask> &task);
  /** Wait until the op log is applied through the task's seq. */
  clio::run::TaskResume Sync(clio::run::shared_ptr<SyncTask> &task);

  // ---- Container virtuals (autogen/single_fs_lib_exec.cc) ----
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  /** Recovering start: Create formats the segment again (no journal yet). */
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(
      clio::run::u32 method,
      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method,
                     clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method,
                     clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void AggregateOut(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
      const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
      const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(
      clio::run::u32 method, clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig,
      bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(
      clio::run::u32 method) override;

 private:
  /**
   * Format (or, failing that, attach to) this pool's segment and publish its
   * locator in the metadata directory. Uses config_ for the sizes.
   * @param pool the pool the segment serves
   * @return true when the segment is ready
   */
  bool FormatSegment(const clio::run::PoolId &pool);
  /**
   * Pop up to one batch of op records and mark the last one applied.
   * @return records consumed
   */
  clio::run::u32 DrainLog();
  /** Repair dead clients' holds now, or when the repair period is due. */
  void RepairIfDue();

  SingleFsConfig config_;
  std::string segment_name_;
  ns::View ns_view_;             ///< the segment this runtime owns
  clio::run::u64 last_repair_ns_ = 0;  ///< when RepairDead last ran
  Client client_;                ///< this pool: its periodic tasks, bound by Init
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
