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

#ifndef CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_TASKS_H_
#define CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_TASKS_H_

#include <clio_ctp/util/msan.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/task.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_cte/data_reorganizer/autogen/data_reorganizer_methods.h>

#include <string>

namespace clio::cte::data_reorganizer {

/** Blob and tag identity types are the CTE core's. */
using TagId = clio::cte::core::TagId;

/**
 * Well-known default pool id/name. The reorganizer is not on the data path:
 * clients address it to change the policy hint, and its own container drives
 * the periodic policy rounds. 571 is unused by the other CTE modules.
 */
static constexpr clio::run::PoolId kDataReorganizerPoolId(571, 0);
static constexpr const char *kDataReorganizerPoolName =
    "clio_cte_data_reorganizer";

/** Policy names accepted by the `organizer` create param. */
inline bool IsKnownOrganizerName(const std::string &name) {
  return name == "none" || name == "frecency" || name == "grayscott" ||
         name == "cyclic" || name == "scatter" || name == "hotset";
}

/**
 * Container creation params for the data reorganizer.
 *
 * Keys in the compose YAML (all optional):
 *  - core_pool_id: the core the reorganizer drives, "major.minor" (512.0)
 *  - organizer: policy name, "none" | "frecency" | "grayscott" | "cyclic" |
 *    "scatter" | "hotset". "none" disables the periodic driver entirely.
 *  - organizer_tasks: periodic replicas; each owns a hash slice of the blob
 *    space so the replicas parallelize instead of duplicating (must be >= 1)
 *  - organizer_period_ms: period between policy rounds (0 disables the driver)
 */
struct DataReorganizerConfig {
  static constexpr const char *chimod_lib_name = "clio_cte_data_reorganizer";

  clio::run::PoolId core_pool_id_;             ///< Core pool all tasks target
  std::string organizer_;                      ///< Policy name ("none" = off)
  clio::run::u32 organizer_tasks_ = 1;         ///< Periodic replicas (>= 1)
  clio::run::u32 organizer_period_ms_ = 5000;  ///< Period between rounds

  /** Defaults: no policy, one replica, 5 s period, core 512.0. */
  DataReorganizerConfig()
      : core_pool_id_(clio::cte::core::kCtePoolId), organizer_("none") {}

  /**
   * Copy-with-new-pool constructor required by the pool creation path.
   * @param pool_id Pool the container is created under (unused: the config
   *        carries no pool-relative state)
   * @param other Configuration to copy
   */
  DataReorganizerConfig(const clio::run::PoolId &pool_id,
                        const DataReorganizerConfig &other)
      : core_pool_id_(other.core_pool_id_),
        organizer_(other.organizer_),
        organizer_tasks_(other.organizer_tasks_),
        organizer_period_ms_(other.organizer_period_ms_) {
    (void)pool_id;
  }

  /**
   * Serialize every field so the config round-trips through the pool
   * creation task (a field missing here is silently lost on the far side).
   * @param ar Cereal-style archive
   */
  template <class Archive>
  void serialize(Archive &ar) {
    ar(core_pool_id_, organizer_, organizer_tasks_, organizer_period_ms_);
  }

  /**
   * Parse the compose YAML into this config. Invalid values are logged and
   * replaced by their defaults, so a bad key never leaves the reorganizer
   * half-configured.
   * @param pool_config Pool configuration carrying the YAML text
   */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    if (pool_config.config_.empty()) return;
    try {
      YAML::Node node = YAML::Load(pool_config.config_);
      ctp::MsanUnpoisonYaml(node);
      if (node["core_pool_id"]) {
        std::string id = node["core_pool_id"].as<std::string>();
        auto dot = id.find('.');
        if (dot != std::string::npos) {
          core_pool_id_ = clio::run::PoolId(
              static_cast<clio::run::u32>(std::stoul(id.substr(0, dot))),
              static_cast<clio::run::u32>(std::stoul(id.substr(dot + 1))));
        }
      }
      if (node["organizer"]) {
        std::string name = node["organizer"].as<std::string>();
        if (IsKnownOrganizerName(name)) {
          organizer_ = name;
        } else {
          HLOG(kError,
               "DataReorganizer: unknown organizer '{}', policy disabled", name);
          organizer_ = "none";
        }
      }
      if (node["organizer_tasks"]) {
        organizer_tasks_ = node["organizer_tasks"].as<clio::run::u32>();
        if (organizer_tasks_ == 0) {
          HLOG(kError, "DataReorganizer: organizer_tasks must be >= 1, using 1");
          organizer_tasks_ = 1;
        }
      }
      if (node["organizer_period_ms"]) {
        organizer_period_ms_ = node["organizer_period_ms"].as<clio::run::u32>();
      }
    } catch (const std::exception &e) {
      HLOG(kError, "DataReorganizer: bad config YAML: {}", e.what());
    }
  }
};

/** Create the data reorganizer container (admin-routed GetOrCreatePool). */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<DataReorganizerConfig>;

/** Destroy the data reorganizer container. Carries no outputs. */
struct DestroyTask : public clio::run::Task {
  DestroyTask() : clio::run::Task() {}

  /**
   * Emplace constructor.
   * @param task_id Unique task identifier
   * @param pool_id Pool being destroyed
   * @param pool_query Routing for the destroy
   */
  explicit DestroyTask(const clio::run::TaskId &task_id,
                       const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDestroy) {}

  /**
   * Copy from another DestroyTask.
   * @param other Task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<DestroyTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
  }

  /** Serialize IN parameters (none beyond the base task). */
  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
  }

  /** Serialize OUT parameters (none beyond the base task). */
  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
  }
};

/** Container health query; the admin Monitor task is reused. */
using MonitorTask = clio::run::admin::MonitorTask;

/**
 * ReorganizeHintTask (Method::kReorganizeHint) - set the phase hint the
 * active policy reads each round. The value is opaque to the module: each
 * policy decides what a number means (e.g. a streaming pass vs random
 * access). Broadcast by default so every node's reorganizer agrees.
 */
struct ReorganizeHintTask : public clio::run::Task {
  IN clio::run::i32 hint_;  ///< Opaque phase indicator

  /** SHM default constructor. */
  ReorganizeHintTask() : clio::run::Task(), hint_(0) {}

  /**
   * Emplace constructor.
   * @param task_id Unique task identifier
   * @param pool_id Reorganizer pool the hint is delivered to
   * @param pool_query Routing (the client defaults to Broadcast)
   * @param hint Opaque phase value stored for the policy to read
   */
  explicit ReorganizeHintTask(const clio::run::TaskId &task_id,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query,
                              clio::run::i32 hint)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReorganizeHint),
        hint_(hint) {}

  /**
   * Copy from another ReorganizeHintTask.
   * @param other Task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<ReorganizeHintTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    hint_ = other->hint_;
  }

  /** Serialize IN parameters. */
  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(hint_);
  }

  /** Serialize OUT parameters (none beyond the base task). */
  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
  }
};

/**
 * ReorganizePassTask (Method::kReorganizePass) - periodic driver. Spawned
 * `organizer_tasks` times from Create(); each firing runs one policy round
 * over the blob slice owned by its replica_id_.
 */
struct ReorganizePassTask : public clio::run::Task {
  IN clio::run::u32 replica_id_;  ///< 0-based replica index (slice owner)

  /** SHM default constructor. */
  ReorganizePassTask() : clio::run::Task(), replica_id_(0) {}

  /**
   * Emplace constructor.
   * @param task_id Unique task identifier
   * @param pool_id Reorganizer pool the pass runs in
   * @param pool_query Routing (always Local for the periodic driver)
   * @param replica_id Slice index this replica owns
   */
  explicit ReorganizePassTask(const clio::run::TaskId &task_id,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query,
                              clio::run::u32 replica_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReorganizePass),
        replica_id_(replica_id) {}

  /**
   * Copy from another ReorganizePassTask.
   * @param other Task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<ReorganizePassTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    replica_id_ = other->replica_id_;
  }

  /** Serialize IN parameters. */
  template <typename Ar>
  void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(replica_id_);
  }

  /** Serialize OUT parameters (none beyond the base task). */
  template <typename Ar>
  void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
  }
};

}  // namespace clio::cte::data_reorganizer

#endif  // CLIO_CTE_DATA_REORGANIZER_DATA_REORGANIZER_TASKS_H_
