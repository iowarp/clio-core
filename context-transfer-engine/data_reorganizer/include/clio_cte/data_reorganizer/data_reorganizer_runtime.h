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

#ifndef CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_RUNTIME_H_
#define CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_RUNTIME_H_

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/data_reorganizer/data_reorganizer_client.h>
#include <clio_cte/data_reorganizer/data_reorganizer_tasks.h>
#include <clio_cte/data_reorganizer/policies/data_organizer.h>

namespace clio::cte::data_reorganizer {

/**
 * Data reorganizer chimod runtime. Owns the data-reorganization policy that
 * used to live in the CTE core (issue #738). Every input the policies need
 * comes from the core through tasks, and every output goes back to it as a
 * ReorganizeBlob. Assumes a LOCAL core: each task it sends uses
 * PoolQuery::Local() against the configured core pool.
 *
 * Periodic driver: Create() spawns `organizer_tasks` ReorganizePass tasks;
 * each round calls the configured DataOrganizer::Reorganize on this
 * replica's hash slice. Stopping (Destroy or the process stop hook) makes
 * every later round and score application a no-op.
 */
class Runtime : public clio::run::Container {
 public:
  using CreateParams = DataReorganizerConfig;  ///< Required by CLIO_TASK_CC

  Runtime() = default;
  /** Removes the stop hook if Destroy has not already done so. */
  ~Runtime() override;

  /**
   * Create the reorganizer: store the config, build the core client and the
   * policy, register the stop hook, and spawn the periodic pass tasks.
   * @param task Create task; its params are the DataReorganizerConfig
   */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);

  /**
   * Stop issuing moves and release the stop hook.
   * @param task Destroy task (no outputs)
   */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);

  /**
   * Health probe: always succeeds once the container is up.
   * @param task Monitor task (no outputs)
   */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Store the phase hint the policy reads on its next round.
   * @param task Hint task carrying the opaque value
   */
  clio::run::TaskResume ReorganizeHint(
      clio::run::shared_ptr<ReorganizeHintTask> &task);

  /**
   * Periodic driver body: one DataOrganizer::Reorganize round over this
   * replica's slice. Skipped once the reorganizer is stopping, and while the
   * core has fewer than two distinct tier scores (see HasMultipleTiers).
   * @param task Pass task carrying replica_id_
   */
  clio::run::TaskResume ReorganizePass(
      clio::run::shared_ptr<ReorganizePassTask> &task);

  /**
   * Snapshot the blob metadata this replica's slice owns, from the core.
   * Skips empty blobs and blobs whose access timestamps are both zero (#792).
   * @param replica_id 0-based replica index; selects the hash slice
   * @param out Filled with one OrganizerBlobStat per blob in the slice
   * @return coroutine yielding until the core answers
   */
  clio::run::TaskResume CollectOrganizerBlobStats(
      clio::run::u32 replica_id, std::vector<OrganizerBlobStat> &out);

  /**
   * Total capacity, in bytes, of the highest-score registered tier. Reads
   * each target's score and capacity from the core (ListTargets +
   * GetTargetInfo) and keeps the best-scoring one.
   * @param out Set to the capacity; 0 when no target is registered
   * @return coroutine yielding until the core answers
   */
  clio::run::TaskResume FastTierCapacityBytes(clio::run::u64 &out);

  /**
   * Whether the core has somewhere to move a blob to: at least two
   * registered targets with different scores. With a single tier a score
   * change would rewrite the blob in place, so ReorganizePass skips the
   * round. Re-read every round, since targets can be registered at runtime.
   * @param out Set to true when two or more distinct target scores exist
   * @return coroutine yielding until the core answers
   */
  clio::run::TaskResume HasMultipleTiers(bool &out);

  /**
   * Apply one score change through the core's ReorganizeBlob. Blobs whose
   * new score is within kScoreEpsilon of their current score, and every call
   * made while stopping, are skipped with rc 0. Awaited serially by policies:
   * concurrent moves measured worse than serial ones (see PodMultiScore).
   * @param stat Blob to move (tag, name and current score)
   * @param new_score Target score in [0, 1]
   * @param rc Output: 0 on success or skip, the core's return code otherwise
   * @return coroutine yielding until the core answers
   */
  clio::run::TaskResume ApplyScore(const OrganizerBlobStat &stat,
                                   float new_score, clio::run::u32 &rc);

  /**
   * Phase hint last stored by ReorganizeHint (0 until one arrives).
   * @return the current hint; the policy owns its meaning
   */
  clio::run::i32 OrganizerHint() const {
    return organizer_hint_.load(std::memory_order_relaxed);
  }

  /**
   * Periodic replicas that partition the blob space (at least 1).
   * @return organizer_tasks from the config
   */
  clio::run::u32 OrganizerReplicas() const {
    return std::max(1u, config_.organizer_tasks_);
  }

  // ---- Container virtuals (defined in autogen/data_reorganizer_lib_exec.cc) ----
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                    const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
                   const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method,
                                             clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method,
                                           clio::run::shared_ptr<clio::run::Task> &orig,
                                           bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;

 private:
  /** Install the process stop hook that marks this reorganizer as stopping. */
  void RegisterStopHook();

  /** Remove the stop hook installed by RegisterStopHook, if any. */
  void UnregisterStopHook();

  /**
   * Build the policy and spawn the periodic ReorganizePass tasks.
   * @param num_replicas Number of replicas to spawn
   */
  void StartPeriodicPasses(clio::run::u32 num_replicas);

  Client client_;                                     ///< Self client (Init)
  DataReorganizerConfig config_;                      ///< From Create params
  std::unique_ptr<clio::cte::core::Client> core_;     ///< Client to the core
  std::unique_ptr<DataOrganizer> organizer_;          ///< Active policy
  std::atomic<clio::run::i32> organizer_hint_{0};     ///< Last hint
  std::atomic<bool> stopping_{false};                 ///< Set by stop/Destroy
  bool is_restart_ = false;                           ///< Set by Restart()
  clio::run::u64 stop_hook_id_ = 0;                   ///< Process stop hook
};

}  // namespace clio::cte::data_reorganizer

#endif  // CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_RUNTIME_H_
