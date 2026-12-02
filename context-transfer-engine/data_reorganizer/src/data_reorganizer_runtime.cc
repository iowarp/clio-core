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

#include <clio_cte/data_reorganizer/data_reorganizer_runtime.h>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace clio::cte::data_reorganizer {

namespace {

/**
 * Scores closer than this to a blob's current score are not worth a core
 * round trip. The core applies its own score_difference_threshold on top.
 */
constexpr float kApplyScoreEpsilon = 1e-4f;

/**
 * Convert the core's parallel ListBlobStats vectors into policy snapshots.
 * @param src Core task holding the parallel output vectors
 * @param out Snapshots are appended here, in the core's order
 */
void AppendBlobStats(const clio::cte::core::ListBlobStatsTask &src,
                     std::vector<OrganizerBlobStat> &out) {
  const size_t n = std::min({src.tag_ids_.size(), src.tag_names_.size(),
                             src.blob_names_.size(), src.scores_.size(),
                             src.last_modified_.size(), src.last_read_.size(),
                             src.access_counts_.size(), src.sizes_.size()});
  out.reserve(out.size() + n);
  for (size_t i = 0; i < n; ++i) {
    OrganizerBlobStat stat;
    stat.tag_id_.major_ = static_cast<clio::run::u32>(src.tag_ids_[i] >> 32);
    stat.tag_id_.minor_ =
        static_cast<clio::run::u32>(src.tag_ids_[i] & 0xffffffffULL);
    stat.tag_name_ = src.tag_names_[i];
    stat.blob_name_ = src.blob_names_[i];
    stat.score_ = src.scores_[i];
    stat.last_modified_ = src.last_modified_[i];
    stat.last_read_ = src.last_read_[i];
    stat.access_count_ = src.access_counts_[i];
    stat.size_ = src.sizes_[i];
    out.push_back(std::move(stat));
  }
}

}  // namespace

Runtime::~Runtime() { UnregisterStopHook(); }

void Runtime::Restart(const clio::run::PoolId &pool_id,
                      const std::string &pool_name,
                      clio::run::u32 container_id) {
  // Same protocol as the core: flag the warm start before Init/Create runs.
  // The reorganizer keeps no persistent state, so a restart simply re-arms
  // its periodic driver and stop hook.
  is_restart_ = true;
  Init(pool_id, pool_name, container_id);
}

clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  config_ = task->GetParams();
  core_ = std::make_unique<clio::cte::core::Client>(config_.core_pool_id_);
  organizer_ = DataOrganizerFactory::Get(config_.organizer_);
  RegisterStopHook();
  if (organizer_ && config_.organizer_period_ms_ > 0) {
    StartPeriodicPasses(OrganizerReplicas());
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::StartPeriodicPasses(clio::run::u32 num_replicas) {
  HLOG(kInfo,
       "DataReorganizer: {} periodic pass task(s), organizer={}, period {} ms",
       num_replicas, organizer_->GetName(), config_.organizer_period_ms_);
  auto *ipc = CLIO_CPU_IPC;
  for (clio::run::u32 replica_id = 0; replica_id < num_replicas; ++replica_id) {
    auto pass = ipc->NewTask<ReorganizePassTask>(
        clio::run::CreateTaskId(), pool_id_, clio::run::PoolQuery::Local(),
        replica_id);
    pass->SetPeriod(static_cast<double>(config_.organizer_period_ms_),
                    clio::run::kMilli);
    pass->SetFlags(TASK_PERIODIC);  // SetPeriod alone does not mark it
    ipc->Send(pass);
  }
}

void Runtime::RegisterStopHook() {
  auto *manager = CLIO_RUNTIME_MANAGER;
  if (manager == nullptr) return;
  stop_hook_id_ = manager->AddStopHook(
      [this]() { stopping_.store(true, std::memory_order_release); });
}

void Runtime::UnregisterStopHook() {
  if (stop_hook_id_ == 0) return;
  auto *manager = CLIO_RUNTIME_MANAGER;
  if (manager != nullptr) manager->RemoveStopHook(stop_hook_id_);
  stop_hook_id_ = 0;
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // No new moves from here on; in-flight ReorganizeBlob calls finish normally.
  stopping_.store(true, std::memory_order_release);
  UnregisterStopHook();
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReorganizeHint(
    clio::run::shared_ptr<ReorganizeHintTask> &task) {
  CLIO_TASK_BODY_BEGIN
  organizer_hint_.store(task->hint_, std::memory_order_relaxed);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReorganizePass(
    clio::run::shared_ptr<ReorganizePassTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // A stopping reorganizer starts no new round (the stop hook sets this).
  if (organizer_ && !stopping_.load(std::memory_order_acquire)) {
    bool multi_tier = false;
    CLIO_CO_AWAIT(HasMultipleTiers(multi_tier));
    if (multi_tier) {
      CLIO_CO_AWAIT(organizer_->Reorganize(this, task->replica_id_));
    }
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CollectOrganizerBlobStats(
    clio::run::u32 replica_id, std::vector<OrganizerBlobStat> &out) {
  CLIO_TASK_BODY_BEGIN
  out.clear();
  auto fut = core_->AsyncListBlobStats(replica_id, OrganizerReplicas(),
                                       clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(fut);
  if (fut->GetReturnCode() != 0) {
    HLOG(kWarning, "DataReorganizer: ListBlobStats failed (rc={})",
         fut->GetReturnCode());
    CLIO_CO_RETURN;
  }
  AppendBlobStats(*fut.get(), out);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FastTierCapacityBytes(clio::run::u64 &out) {
  CLIO_TASK_BODY_BEGIN
  out = 0;
  auto list = core_->AsyncListTargets(clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(list);
  if (list->GetReturnCode() != 0) {
    CLIO_CO_RETURN;
  }
  const std::vector<std::string> names = list->target_names_;
  float best_score = -1.0f;
  for (const std::string &name : names) {
    auto info = core_->AsyncGetTargetInfo(name, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(info);
    if (info->GetReturnCode() != 0) continue;
    if (info->target_score_ > best_score) {
      best_score = info->target_score_;
      out = info->capacity_;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HasMultipleTiers(bool &out) {
  CLIO_TASK_BODY_BEGIN
  out = false;
  auto list = core_->AsyncListTargets(clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(list);
  if (list->GetReturnCode() != 0) {
    CLIO_CO_RETURN;
  }
  const std::vector<std::string> names = list->target_names_;
  bool have_first = false;
  float first_score = 0.0f;
  for (const std::string &name : names) {
    auto info = core_->AsyncGetTargetInfo(name, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(info);
    if (info->GetReturnCode() != 0) continue;
    if (!have_first) {
      have_first = true;
      first_score = info->target_score_;
    } else if (info->target_score_ != first_score) {
      out = true;
      break;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ApplyScore(const OrganizerBlobStat &stat,
                                          float new_score,
                                          clio::run::u32 &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  if (stopping_.load(std::memory_order_acquire) ||
      std::fabs(new_score - stat.score_) < kApplyScoreEpsilon) {
    CLIO_CO_RETURN;
  }
  auto fut = core_->AsyncReorganizeBlob(stat.tag_id_, stat.blob_name_,
                                        new_score, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(fut);
  rc = fut->GetReturnCode();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::data_reorganizer

CLIO_TASK_CC(clio::cte::data_reorganizer::Runtime)
