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
 * Tasks of the single_fs chimod. The namespace itself is not reached through
 * tasks: clients use the shared-memory segment directly. These tasks cover
 * the pool's life (Create, Destroy, Monitor) and the runtime's own work on
 * the segment (Drain, Sync).
 */
#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_

#include <string>

#include <yaml-cpp/yaml.h>

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_cte/single_fs/autogen/single_fs_methods.h>

namespace clio::cte::single_fs {

/**
 * Sizing, durability and the core pool of one node's namespace segment (see
 * ns::Limits and single_fs/DESIGN.md, 2.2).
 */
struct SingleFsConfig {
  static constexpr const char *chimod_lib_name = "clio_cte_single_fs";

  /** Inode table capacity (rounded up to a power of two). */
  clio::run::u32 max_inodes_ = 256 * 1024;
  /** Directory entry table capacity (rounded up to a power of two). */
  clio::run::u32 max_dentries_ = 256 * 1024;
  /** Symlink target table capacity. */
  clio::run::u32 max_targets_ = 4096;
  /** Append-lock table capacity (rounded up to a power of two). */
  clio::run::u32 max_append_files_ = 4096;
  /** Xattr table capacity (rounded up to a power of two). */
  clio::run::u32 max_xattrs_ = 4096;
  /** Op log ring size in bytes. */
  clio::run::u64 log_bytes_ = 16ULL * 1024 * 1024;
  /** The node's CTE core pool: holds the journal, checkpoints and file data
   *  (required; key core_pool_id). */
  clio::run::PoolId core_pool_id_ = clio::run::PoolId::GetNull();
  /** A checkpoint after this many records since the last one. */
  clio::run::u32 checkpoint_records_ = 16384;
  /** A checkpoint at least this often while records arrive (ms). */
  clio::run::u32 checkpoint_ms_ = 5000;
  /** The journal is made durable at least this often while it has records
   *  not yet durable (ms). fsync does not wait for this period. */
  clio::run::u32 journal_sync_ms_ = 100;

  SingleFsConfig() = default;
  SingleFsConfig(const clio::run::PoolId &pool_id, const SingleFsConfig &other)
      : max_inodes_(other.max_inodes_), max_dentries_(other.max_dentries_),
        max_targets_(other.max_targets_),
        max_append_files_(other.max_append_files_),
        max_xattrs_(other.max_xattrs_), log_bytes_(other.log_bytes_),
        core_pool_id_(other.core_pool_id_),
        checkpoint_records_(other.checkpoint_records_),
        checkpoint_ms_(other.checkpoint_ms_),
        journal_sync_ms_(other.journal_sync_ms_) {
    (void)pool_id;
  }

  /** Serialize every field. */
  template <class Archive>
  void serialize(Archive &ar) {
    ar(max_inodes_, max_dentries_, max_targets_, max_append_files_,
       max_xattrs_, log_bytes_, core_pool_id_, checkpoint_records_,
       checkpoint_ms_, journal_sync_ms_);
  }

  /**
   * Load sizing from compose YAML. Unknown keys are ignored; a missing key
   * keeps its default.
   * @param pool_config compose entry for this pool
   */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    if (pool_config.config_.empty()) return;
    try {
      YAML::Node node = YAML::Load(pool_config.config_);
      if (node["max_inodes"]) max_inodes_ = node["max_inodes"].as<clio::run::u32>();
      if (node["max_dentries"]) {
        max_dentries_ = node["max_dentries"].as<clio::run::u32>();
      }
      if (node["max_targets"]) max_targets_ = node["max_targets"].as<clio::run::u32>();
      if (node["max_append_files"]) {
        max_append_files_ = node["max_append_files"].as<clio::run::u32>();
      }
      if (node["max_xattrs"]) max_xattrs_ = node["max_xattrs"].as<clio::run::u32>();
      if (node["log_bytes"]) log_bytes_ = node["log_bytes"].as<clio::run::u64>();
      if (node["core_pool_id"]) {
        core_pool_id_ = clio::run::PoolId::FromString(
            node["core_pool_id"].as<std::string>());
      }
      if (node["checkpoint_records"]) {
        checkpoint_records_ = node["checkpoint_records"].as<clio::run::u32>();
      }
      if (node["checkpoint_ms"]) {
        checkpoint_ms_ = node["checkpoint_ms"].as<clio::run::u32>();
      }
      if (node["journal_sync_ms"]) {
        journal_sync_ms_ = node["journal_sync_ms"].as<clio::run::u32>();
      }
    } catch (const std::exception &) {
      // Malformed config: keep the defaults; Create logs the sizes used.
    }
  }

 };

/** Pool creation: the segment is formatted (or attached) at the runtime. */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<SingleFsConfig>;
/** Pool monitoring (admin). */
using MonitorTask = clio::run::admin::MonitorTask;

/** Pool destruction: the segment is detached and destroyed. */
struct DestroyTask : public clio::run::Task {
  DestroyTask() : clio::run::Task() {}
  explicit DestroyTask(const clio::run::TaskId &task_id,
                       const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDestroy) {}
  void Copy(const ctp::ipc::FullPtr<DestroyTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
  }
  /** No OUT fields beyond the base. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &o) {
    Task::AggregateOut(o);
  }
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Drain: periodic. Flushes the op ring to the journal, makes the journal
 * durable when asked, checkpoints when due, and repairs a dead writer.
 */
struct DrainTask : public clio::run::Task {
  OUT clio::run::u32 popped_;  ///< records consumed by this pass
  DrainTask() : clio::run::Task(), popped_(0) {}
  explicit DrainTask(const clio::run::TaskId &task_id,
                     const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDrain),
        popped_(0) {}
  void Copy(const ctp::ipc::FullPtr<DrainTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
    popped_ = o->popped_;
  }
  /** Merge OUT fields only. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &b) {
    Task::AggregateOut(b);
    popped_ = b.template Cast<DrainTask>()->popped_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(popped_);
  }
};

/**
 * Sync: completes once the journal is durable through seq_ (every record
 * through it is in a journal chunk or checkpoint the core has made durable).
 */
struct SyncTask : public clio::run::Task {
  IN clio::run::u64 seq_;        ///< the seq to make durable
  IN double timeout_ms_;         ///< give up (ETIMEDOUT) after this long
  OUT clio::run::u64 applied_;   ///< the durable seq when it returned
  SyncTask() : clio::run::Task(), seq_(0), timeout_ms_(0), applied_(0) {}
  explicit SyncTask(const clio::run::TaskId &task_id,
                    const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query,
                    clio::run::u64 seq, double timeout_ms)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSync),
        seq_(seq), timeout_ms_(timeout_ms), applied_(0) {}
  void Copy(const ctp::ipc::FullPtr<SyncTask> &o) {
    Task::Copy(o.template Cast<clio::run::Task>());
    seq_ = o->seq_;
    timeout_ms_ = o->timeout_ms_;
    applied_ = o->applied_;
  }
  /** Merge OUT fields only. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &b) {
    Task::AggregateOut(b);
    applied_ = b.template Cast<SyncTask>()->applied_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(seq_, timeout_ms_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(applied_);
  }
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_
