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

#ifndef WRPCTE_CORE_TASKS_H_
#define WRPCTE_CORE_TASKS_H_

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>

#include <clio_runtime/ipc/ipc_run2run.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/autogen/core_methods.h>
#include <clio_cte/core/core_config.h>
#include <clio_cte/core/blob_transform.h>
// Include admin tasks for GetOrCreatePoolTask
#include <clio_runtime/admin/admin_tasks.h>
// Include bdev tasks for BdevType enum
#include <clio_runtime/bdev/bdev_tasks.h>
// Include bdev client for TargetInfo
#include <clio_runtime/bdev/bdev_client.h>
// Include mutex for BlobInfo prealloc_lock_
#include <clio_ctp/thread/lock/mutex.h>
// Include atomic_ref for BlobInfo write_owner_ (per-blob async write lock)
#include <clio_ctp/types/atomic.h>
#if CTP_IS_HOST
#include <yaml-cpp/yaml.h>

#include <clio_ctp/data_structures/serialization/global_serialize.h>
#include <chrono>
#endif

namespace clio::cte::core {

using MonitorTask = clio::run::admin::MonitorTask;

// CTE Core Pool ID constant (major: 512, minor: 0)
static constexpr clio::run::PoolId kCtePoolId(512, 0);

// CTE Core Pool Name constant
static constexpr const char *kCtePoolName = "clio_cte_core";

// Timestamp type definition - nanoseconds since epoch (0 on GPU)
using Timestamp = clio::run::u64;

#if CTP_IS_GPU_COMPILER
// CUDA/ROCm GPU compiler: CROSS_FUN so __device__ bodies can call it in
// both passes. Use __CUDA_ARCH__ (defined in device pass only) to select
// the right impl.
CTP_CROSS_FUN inline Timestamp GetCurrentTimeNs() {
#ifdef __CUDA_ARCH__
  return 0;  // GPU device code: return 0 (no clock available)
#else
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
#endif
}
#elif CTP_IS_SYCL_COMPILER
// SYCL: device pass has no portable clock and the SYCL frontend traces
// through inline functions during kernel parsing, so std::chrono is
// unreachable. Pick by CTP_IS_DEVICE_PASS — host pass uses chrono,
// device pass returns 0. Both branches must compile under the SYCL
// driver since it processes the file twice.
inline Timestamp GetCurrentTimeNs() {
#if CTP_IS_DEVICE_PASS
  return 0;
#else
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
#endif
}
#else
inline Timestamp GetCurrentTimeNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
#endif

/** UTC WALL-clock nanoseconds. For the POSIX-visible tag timestamps
 *  The clocks' native units differ by platform (system_clock counts 100 ns
 *  ticks on MSVC and microseconds on macOS libc++), so every helper here
 *  converts to nanoseconds explicitly; a raw count() was 100x / 1000x too
 *  small there.
 *  (mtime/ctime served to stat) — GetCurrentTimeNs above is STEADY-clock
 *  (process-uptime-like) and reads as 1970-era when interpreted as an
 *  epoch: fine for relative bookkeeping (scores, LRU), wrong for stat.
 *  Host-only paths use this; a device pass has no wall clock and the tag
 *  metadata never lives there. */
inline Timestamp GetWallTimeNs() {
#if CTP_IS_GPU_COMPILER && defined(__CUDA_ARCH__)
  return 0;
#elif CTP_IS_SYCL_COMPILER && CTP_IS_DEVICE_PASS
  return 0;
#else
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
#endif
}

/**
 * Convert a steady-clock blob timestamp (GetCurrentTimeNs) to wall-clock ns,
 * for persisting it: the steady clock restarts at boot, so only a wall-clock
 * value means anything to the next runtime (issue #796).
 * @param steady steady-clock ns; 0 (never set) stays 0
 * @return the equivalent wall-clock ns
 */
inline Timestamp SteadyToWallNs(Timestamp steady) {
  if (steady == 0) return 0;
  const Timestamp now_steady = GetCurrentTimeNs();
  const Timestamp now_wall = GetWallTimeNs();
  const Timestamp age = now_steady > steady ? now_steady - steady : 0;
  return now_wall > age ? now_wall - age : 1;
}

/**
 * Convert a persisted wall-clock timestamp back to this boot's steady clock.
 * Anything older than this boot clamps to 1: still non-zero ("was written"),
 * still older than every timestamp taken since.
 * @param wall wall-clock ns; 0 (never set) stays 0
 * @return the equivalent steady-clock ns
 */
inline Timestamp WallToSteadyNs(Timestamp wall) {
  if (wall == 0) return 0;
  const Timestamp now_steady = GetCurrentTimeNs();
  const Timestamp now_wall = GetWallTimeNs();
  const Timestamp age = now_wall > wall ? now_wall - wall : 0;
  return now_steady > age ? now_steady - age : 1;
}

/**
 * Keys a client needs to connect to the shared-memory cache module
 * (core_shm_cache_writethru) that fronts a CTE stack. Returned by the CTE
 * Create (CreateParams::cache_keys_): a client that holds them maps the
 * cache's segment and completes puts, covered gets and known sizes there,
 * with no task. All zero when no cache fronts the stack.
 */
struct ShmCacheKeys {
  clio::run::u32 runtime_pid_ = 0;  /**< pid of the runtime owning the segment */
  clio::run::u64 cache_pool_ = 0;   /**< PoolId::ToU64 of the cache pool; 0 = none */
  clio::run::u64 root_off_ = 0;     /**< offset of the segment root */
  clio::run::u64 entry_pool_ = 0;   /**< pool clients bind to; 0 = the cache pool */

  /** @return true when the keys name a cache segment */
  CTP_CROSS_FUN bool Valid() const {
    return cache_pool_ != 0 && root_off_ != 0 && runtime_pid_ != 0;
  }

  /** @return the pool a connected client sends its tasks to */
  CTP_CROSS_FUN clio::run::u64 FrontPool() const {
    return entry_pool_ != 0 ? entry_pool_ : cache_pool_;
  }

#if CTP_IS_HOST
  /**
   * Serialize the keys.
   * @param ar the archive
   */
  template <class Archive>
  void serialize(Archive &ar) {
    ar(runtime_pid_, cache_pool_, root_off_, entry_pool_);
  }
#endif
};

/**
 * CreateParams for CTE Core chimod
 * Contains configuration parameters for CTE container creation
 */
struct CreateParams {
  // CTE configuration object (not serialized, loaded from pool_config)
  Config config_;

  // OUT: keys of the shared-memory cache module fronting this CTE pool on the
  // answering node. Filled by Create and, for a pool that already exists, by
  // Runtime::FillExistingCreate -- so every client receives them, not just
  // the one that caused the pool to be created.
  ShmCacheKeys cache_keys_;

  // Required: chimod library name for module manager
  static constexpr const char *chimod_lib_name = "clio_cte_core";

  // Default constructor
  CreateParams() {}

  // Copy constructor (required for task creation)
  CreateParams(const CreateParams &other)
      : config_(other.config_), cache_keys_(other.cache_keys_) {}

  // Constructor with pool_id and CreateParams (required for admin
  // task creation)
  CreateParams(const clio::run::PoolId &pool_id, const CreateParams &other)
      : config_(other.config_), cache_keys_(other.cache_keys_) {
    // pool_id is used by the admin task framework, but we don't need to store
    // it
    (void)pool_id;  // Suppress unused parameter warning
  }

#if CTP_IS_HOST
  // Serialization support for cereal
  template <class Archive>
  void serialize(Archive &ar) {
    // Most of Config is loaded server-side from pool_config.config_ via
    // LoadConfig (compose mode); only the settings a caller may want to
    // pass directly via CreateParams (no compose YAML required) are on
    // the wire.
    //
    // cache_keys_ flows back on the OUT path: the server writes it into
    // chimod_params_ at the end of Create (and in FillExistingCreate).
    ar(config_.performance_.stat_targets_period_ms_, cache_keys_);
  }

  /**
   * Load configuration from PoolConfig (for compose mode)
   * Required for compose feature support
   * @param pool_config Pool configuration from compose section
   */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    // The pool_config.config_ contains the full CTE configuration YAML
    // in the format of config/cte_config.yaml (targets, storage, dpe sections).
    // Parse it directly into the Config object
    HLOG(kDebug, "CTE CreateParams::LoadConfig() - config string length: {}",
         pool_config.config_.length());
    if (!pool_config.config_.empty()) {
      bool success = config_.LoadFromString(pool_config.config_);
      if (!success) {
        HLOG(kError,
             "CTE CreateParams::LoadConfig() - Failed to load config from "
             "string");
      } else {
        HLOG(kDebug,
             "CTE CreateParams::LoadConfig() - Successfully loaded config with "
             "{} storage devices",
             config_.storage_.devices_.size());
      }
    } else {
      HLOG(kWarning,
           "CTE CreateParams::LoadConfig() - Empty config string provided");
    }
  }
#endif
};

/**
 * CreateTask - Initialize the CTE Core container
 * Type alias for GetOrCreatePoolTask with CreateParams (uses kGetOrCreatePool
 * method) Non-admin modules should use GetOrCreatePoolTask instead of
 * BaseCreateTask
 */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<CreateParams>;

/**
 * DestroyTask - Destroy the CTE Core container
 * Type alias for DestroyPoolTask (uses kDestroy method)
 */
using DestroyTask = clio::run::admin::DestroyTask;

/**
 * Target information structure
 */
struct TargetInfo {
  clio::run::priv::string target_name_;
  clio::run::priv::string bdev_pool_name_;
  clio::run::bdev::Client bdev_client_;  // Bdev client for this target
  clio::run::PoolQuery target_query_;         // Target pool query for bdev API calls
  clio::run::u64 bytes_read_;
  clio::run::u64 bytes_written_;
  clio::run::u64 ops_read_;
  clio::run::u64 ops_written_;
  float target_score_;        // Target score (0-1, normalized log bandwidth)
  clio::run::u64 remaining_space_;  // Remaining allocatable space in bytes
  // Guards remaining_space_ against the periodic stats refresh, whose GetStats
  // answer may or may not include an allocation or free that is not booked
  // here yet (#1741). space_open_ counts those under way (Runtime::SpaceOp),
  // space_epoch_ those finished. The refresh keeps the count as it is while
  // one is open, or when one finished since it asked.
  clio::run::u64 space_epoch_;
  clio::run::u64 space_open_;
  // When (steady ms) the refresh last set remaining_space_, and when it last
  // held bookings back to get there (Runtime::SyncOverdueSpace).
  clio::run::u64 space_synced_ms_;
  clio::run::u64 space_held_ms_;
  clio::run::u64 max_capacity_;     // Total (max) capacity in bytes, fixed at register
  clio::run::bdev::PerfMetrics perf_metrics_;  // Performance metrics from bdev
  clio::run::u32 expected_ttl_days_; // Predictive device TTL (defaults to 999999)
  clio::run::bdev::PersistenceLevel persistence_level_;
  // Underlying bdev type, captured at RegisterTarget time. Used by the
  // GPU metadata cache projection to decide whether a blob landed in a
  // GPU-reachable tier (kRam / kHbm / kPinned).
  clio::run::bdev::BdevType bdev_type_;

  CTP_CROSS_FUN TargetInfo()
      : target_name_(CLIO_PRIV_ALLOC),
        bdev_pool_name_(CLIO_PRIV_ALLOC),
        bytes_read_(0),
        bytes_written_(0),
        ops_read_(0),
        ops_written_(0),
        target_score_(0.0f),
        remaining_space_(0),
        space_epoch_(0),
        space_open_(0),
        space_synced_ms_(0),
        space_held_ms_(0),
        max_capacity_(0),
        expected_ttl_days_(999999),
        persistence_level_(clio::run::bdev::PersistenceLevel::kVolatile),
        bdev_type_(clio::run::bdev::BdevType::kFile) {}

#if CTP_IS_HOST
  TargetInfo(const std::string &name, const std::string &bdev_name)
      : target_name_(CLIO_PRIV_ALLOC, name),
        bdev_pool_name_(CLIO_PRIV_ALLOC, bdev_name),
        bytes_read_(0),
        bytes_written_(0),
        ops_read_(0),
        ops_written_(0),
        target_score_(0.0f),
        remaining_space_(0),
        space_epoch_(0),
        space_open_(0),
        space_synced_ms_(0),
        space_held_ms_(0),
        max_capacity_(0),
        expected_ttl_days_(999999),
        persistence_level_(clio::run::bdev::PersistenceLevel::kVolatile) {}
#endif

  CTP_CROSS_FUN TargetInfo(const TargetInfo &other)
      : target_name_(other.target_name_),
        bdev_pool_name_(other.bdev_pool_name_),
        bdev_client_(other.bdev_client_),
        target_query_(other.target_query_),
        bytes_read_(other.bytes_read_),
        bytes_written_(other.bytes_written_),
        ops_read_(other.ops_read_),
        ops_written_(other.ops_written_),
        target_score_(other.target_score_),
        remaining_space_(other.remaining_space_),
        space_epoch_(other.space_epoch_),
        space_open_(other.space_open_),
        space_synced_ms_(other.space_synced_ms_),
        space_held_ms_(other.space_held_ms_),
        max_capacity_(other.max_capacity_),
        perf_metrics_(other.perf_metrics_),
        expected_ttl_days_(other.expected_ttl_days_),
        persistence_level_(other.persistence_level_),
        bdev_type_(other.bdev_type_) {}

  CTP_CROSS_FUN TargetInfo &operator=(const TargetInfo &other) {
    if (this != &other) {
      target_name_ = other.target_name_;
      bdev_pool_name_ = other.bdev_pool_name_;
      bdev_client_ = other.bdev_client_;
      target_query_ = other.target_query_;
      bytes_read_ = other.bytes_read_;
      bytes_written_ = other.bytes_written_;
      ops_read_ = other.ops_read_;
      ops_written_ = other.ops_written_;
      target_score_ = other.target_score_;
      remaining_space_ = other.remaining_space_;
      space_epoch_ = other.space_epoch_;
      space_open_ = other.space_open_;
      space_synced_ms_ = other.space_synced_ms_;
      space_held_ms_ = other.space_held_ms_;
      max_capacity_ = other.max_capacity_;
      perf_metrics_ = other.perf_metrics_;
      expected_ttl_days_ = other.expected_ttl_days_;
      persistence_level_ = other.persistence_level_;
      bdev_type_ = other.bdev_type_;
    }
    return *this;
  }
};

/**
 * RegisterTarget task - Get/create bdev locally, create Target struct
 */
struct RegisterTargetTask : public clio::run::Task {
  // Task-specific data using CTP macros
  IN clio::run::priv::string
      target_name_;  // Name and file path of the target to register
  IN clio::run::bdev::BdevType bdev_type_;  // Block device type enum
  IN clio::run::u64 total_size_;                 // Total size for allocation
  IN clio::run::PoolQuery target_query_;  // Target pool query for bdev API calls
  IN clio::run::PoolId bdev_id_;          // PoolId to create for the underlying bdev
  // 0 = create a new bdev at bdev_id_ (default, as before); 1 = bind to the
  // ALREADY-EXISTING pool at bdev_id_ without creating it (e.g. a safe-bdev
  // pool). When attaching, the handler validates the pool via GetStats and
  // skips AsyncCreate.
  IN clio::run::u32 attach_existing_;
  // File bdevs: lazy-growth (and reservation) step passed to the bdev create.
  IN clio::run::u64 growth_unit_;
  // Durability label of this bdev (clio::run::bdev::PersistenceLevel as an
  // int). -1 = take it from the core's storage config entry for this target,
  // or volatile for a target the config does not list.
  IN clio::run::i32 persistence_level_;

  // SHM constructor
  CTP_CROSS_FUN RegisterTargetTask()
      : clio::run::Task(),
        target_name_(CLIO_PRIV_ALLOC),
        bdev_type_(clio::run::bdev::BdevType::kFile),
        total_size_(0),
        bdev_id_(clio::run::PoolId::GetNull()),
        attach_existing_(0),
        growth_unit_(clio::run::u64(1) << 30),
        persistence_level_(-1) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit RegisterTargetTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const std::string &target_name,
      clio::run::bdev::BdevType bdev_type, clio::run::u64 total_size,
      const clio::run::PoolQuery &target_query, const clio::run::PoolId &bdev_id,
      clio::run::u32 attach_existing = 0,
      clio::run::u64 growth_unit = clio::run::u64(1) << 30,
      clio::run::i32 persistence_level = -1)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kRegisterTarget),
        target_name_(CLIO_PRIV_ALLOC, target_name),
        bdev_type_(bdev_type),
        total_size_(total_size),
        target_query_(target_query),
        bdev_id_(bdev_id),
        attach_existing_(attach_existing),
        growth_unit_(growth_unit),
        persistence_level_(persistence_level) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kRegisterTarget;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_name_, bdev_type_, total_size_, target_query_, bdev_id_,
       attach_existing_, growth_unit_, persistence_level_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  /**
   * Copy from another RegisterTargetTask
   * Used when creating replicas for remote execution
   */
  void Copy(const ctp::ipc::FullPtr<RegisterTargetTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy RegisterTargetTask-specific fields
    target_name_ = other->target_name_;
    bdev_type_ = other->bdev_type_;
    total_size_ = other->total_size_;
    target_query_ = other->target_query_;
    bdev_id_ = other->bdev_id_;
    attach_existing_ = other->attach_existing_;
    growth_unit_ = other->growth_unit_;
    persistence_level_ = other->persistence_level_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * UnregisterTarget task - Unlink bdev from container (don't destroy bdev
 * container)
 */
struct UnregisterTargetTask : public clio::run::Task {
  IN clio::run::priv::string target_name_;  // Name of the target to unregister

  // SHM constructor
  UnregisterTargetTask() : clio::run::Task(), target_name_(CLIO_PRIV_ALLOC) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit UnregisterTargetTask(const clio::run::TaskId &task_id,
                                               const clio::run::PoolId &pool_id,
                                               const clio::run::PoolQuery &pool_query,
                                               const std::string &target_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kUnregisterTarget),
        target_name_(CLIO_PRIV_ALLOC, target_name) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kUnregisterTarget;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_name_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // No output parameters (return_code_ handled by base class)
  }

  /**
   * Copy from another UnregisterTargetTask
   */
  void Copy(const ctp::ipc::FullPtr<UnregisterTargetTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    target_name_ = other->target_name_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * ListTargets task - Return set of registered target names on this node
 */
struct ListTargetsTask : public clio::run::Task {
  OUT std::vector<std::string>
      target_names_;  // List of registered target names

  // SHM constructor
  ListTargetsTask() : clio::run::Task() {}

  // Emplace constructor
  CTP_CROSS_FUN explicit ListTargetsTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kListTargets) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kListTargets;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    // No input parameters
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(target_names_);
  }

  /**
   * Copy from another ListTargetsTask
   */
  void Copy(const ctp::ipc::FullPtr<ListTargetsTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    target_names_ = other->target_names_;
  }

  /**
   * AggregateOut entries from another ListTargetsTask
   * Appends all target names from the other task to this one
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ListTargetsTask>();
    for (const auto &target_name : other->target_names_) {
      target_names_.push_back(target_name);
    }
  }
};

/**
 * StatTargets task - Poll each target in vector, update performance stats
 */
struct StatTargetsTask : public clio::run::Task {
  // SHM constructor
  StatTargetsTask() : clio::run::Task() {}

  // Emplace constructor
  CTP_CROSS_FUN explicit StatTargetsTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kStatTargets) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kStatTargets;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    // No input parameters
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // No output parameters (return_code_ handled by base class)
  }

  /**
   * Copy from another StatTargetsTask
   */
  void Copy(const ctp::ipc::FullPtr<StatTargetsTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // No task-specific fields to copy
    (void)other;  // Suppress unused parameter warning
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * GetTargetInfo task - Get information about a specific target
 * Returns target score, remaining space, and performance metrics
 */
struct GetTargetInfoTask : public clio::run::Task {
  IN clio::run::priv::string target_name_;  // Name of target to query
  OUT float target_score_;  // Target score (0-1, normalized log bandwidth)
  OUT clio::run::u64 remaining_space_;  // Remaining allocatable space in bytes
  OUT clio::run::u64 bytes_read_;       // Bytes read from target
  OUT clio::run::u64 bytes_written_;    // Bytes written to target
  OUT clio::run::u64 ops_read_;         // Read operations
  OUT clio::run::u64 ops_written_;      // Write operations
  OUT clio::run::u64 capacity_;         // Total (max) capacity in bytes, fixed at register

  // SHM constructor
  GetTargetInfoTask()
      : clio::run::Task(),
        target_name_(CLIO_PRIV_ALLOC),
        target_score_(0.0f),
        remaining_space_(0),
        bytes_read_(0),
        bytes_written_(0),
        ops_read_(0),
        ops_written_(0),
        capacity_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetTargetInfoTask(const clio::run::TaskId &task_id,
                                            const clio::run::PoolId &pool_id,
                                            const clio::run::PoolQuery &pool_query,
                                            const std::string &target_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetTargetInfo),
        target_name_(CLIO_PRIV_ALLOC, target_name),
        target_score_(0.0f),
        remaining_space_(0),
        bytes_read_(0),
        bytes_written_(0),
        ops_read_(0),
        ops_written_(0),
        capacity_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetTargetInfo;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_name_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(target_score_, remaining_space_, bytes_read_, bytes_written_, ops_read_,
       ops_written_, capacity_);
  }

  /**
   * Copy from another GetTargetInfoTask
   */
  void Copy(const ctp::ipc::FullPtr<GetTargetInfoTask> &other) {
    Task::Copy(other.template Cast<Task>());
    target_name_ = other->target_name_;
    target_score_ = other->target_score_;
    remaining_space_ = other->remaining_space_;
    bytes_read_ = other->bytes_read_;
    bytes_written_ = other->bytes_written_;
    ops_read_ = other->ops_read_;
    ops_written_ = other->ops_written_;
    capacity_ = other->capacity_;
  }

  /**
   * AggregateOut replica results
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetTargetInfoTask>();
    // Target info is PARTITIONED across nodes: only the node that owns the
    // target has real numbers, every other replica answers zeros. Summing the
    // counters and taking the best score therefore reproduces the owner's
    // answer for one replica and a true collective total for many.
    if (replica->target_score_ > target_score_) {
      target_score_ = replica->target_score_;
    }
    remaining_space_ += replica->remaining_space_;
    bytes_read_ += replica->bytes_read_;
    bytes_written_ += replica->bytes_written_;
    ops_read_ += replica->ops_read_;
    ops_written_ += replica->ops_written_;
    capacity_ += replica->capacity_;
  }
};

/**
 * TagId type definition
 * Uses clio::run::UniqueId with node_id as major and atomic counter as minor
 */
using TagId = clio::run::UniqueId;

}  // namespace clio::cte::core

// Hash specialization for TagId (TagId uses same hash as clio::run::UniqueId)
namespace ctp {
template <>
struct hash<clio::cte::core::TagId> {
  std::size_t operator()(const clio::cte::core::TagId &id) const {
    std::hash<clio::run::u32> hasher;
    return hasher(id.major_) ^ (hasher(id.minor_) << 1);
  }
};
}  // namespace ctp

namespace clio::cte::core {

/**
 * Pool name of the checkpoint chimod (the copy-on-write fault handler).
 * The core keys copy-on-write links off a fault registration that names this
 * pool; checkpoint_tasks.h takes its own kCheckpointPoolName from here so the
 * two cannot drift apart.
 */
static constexpr const char *kCowFaultPoolName = "clio_cte_checkpoint";

/**
 * Materialise error: the copy's fault pool is not present on this node. The
 * router would retry a task for an absent pool forever, so the write or
 * delete is failed with this code instead of dispatching the fault.
 */
static constexpr clio::run::u32 kCowErrFaultPoolMissing = 2;

/**
 * Fault-parameter form of a source tag id: "#major.minor". A copy registered
 * with this form names its source by id, so it still resolves after the
 * source's NAME has been unbound (a tag delete that keeps blobs for an
 * un-materialised copy).
 * @param id the source tag
 * @return the parameter string (well inside Context::kFaultParamsSize)
 */
inline std::string CowSourceParam(const TagId &id) {
  return "#" + std::to_string(id.major_) + "." + std::to_string(id.minor_);
}

/**
 * Parses a CowSourceParam string back into a tag id.
 * @param param a fault parameter; a plain tag name is not in id form
 * @param id    receives the id when the parameter is in id form
 * @return true when param was in id form (and id was set)
 */
inline bool ParseCowSourceParam(const std::string &param, TagId *id) {
  if (param.size() < 4 || param[0] != '#') return false;
  const size_t dot = param.find('.', 1);
  if (dot == std::string::npos || dot == 1 || dot + 1 >= param.size()) {
    return false;
  }
  // Reads the decimal digits of [from, to) into *out; false on any non-digit
  // or on a value that does not fit a u32.
  auto digits = [&param](size_t from, size_t to, unsigned long long *out) {
    unsigned long long v = 0;
    for (size_t i = from; i < to; ++i) {
      if (param[i] < '0' || param[i] > '9') return false;
      v = v * 10 + static_cast<unsigned long long>(param[i] - '0');
      if (v > 0xFFFFFFFFull) return false;
    }
    *out = v;
    return true;
  };
  unsigned long long major = 0, minor = 0;
  if (!digits(1, dot, &major) || !digits(dot + 1, param.size(), &minor)) {
    return false;
  }
  id->major_ = static_cast<clio::run::u32>(major);
  id->minor_ = static_cast<clio::run::u32>(minor);
  return true;
}

/**
 * Tag information structure for blob grouping
 */
struct TagInfo {
  clio::run::priv::string tag_name_;  // Canonical (non-alias) name of this tag
  TagId tag_id_;
  clio::run::u64
      total_size_;  // Total size of all blobs in this tag (non-atomic for GPU)
  Timestamp last_modified_;
  Timestamp last_read_;
  // Change time (ctime): bumped whenever this tag's METADATA changes — create,
  // rename, hard-link add/remove, or size change. Distinct from last_modified_
  // (content/mtime) and last_read_ (atime). Tags only; blobs are not tracked.
  Timestamp last_changed_;
  // Additional names bound to this tag's id (tag-level hard links). The
  // canonical name lives in tag_name_; aliases_ holds every extra name. When
  // the canonical tag is deleted, all of these bindings are removed too.
  clio::run::priv::vector<clio::run::priv::string> aliases_;

  // FAULT HANDLER (checkpointing / lazy copy). When set, a Get or Put that
  // finds NO blob under this tag is first dispatched as a GetBlob to
  // fault_pool_id_ with fault_params_ in the context; the handler (e.g.
  // the checkpoint chimod) materialises the blob -- typically from a source
  // tag named in the params -- before the operation proceeds. Null pool id
  // means no handler; empty blobs then behave exactly as before.
  clio::run::PoolId fault_pool_id_;
  clio::run::priv::string fault_pool_name_;
  clio::run::priv::string fault_params_;

  CTP_CROSS_FUN TagInfo()
      : tag_name_(CLIO_PRIV_ALLOC),
        tag_id_(TagId::GetNull()),
        total_size_(0),
        last_modified_(0),
        last_read_(0),
        last_changed_(0),
        aliases_(CLIO_PRIV_ALLOC),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC),
        fault_params_(CLIO_PRIV_ALLOC) {}

  CTP_CROSS_FUN TagInfo(const clio::run::priv::string &tag_name, const TagId &tag_id)
      : tag_name_(tag_name),
        tag_id_(tag_id),
        total_size_(0),
        last_modified_(0),
        last_read_(0),
        last_changed_(0),
        aliases_(CLIO_PRIV_ALLOC),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC),
        fault_params_(CLIO_PRIV_ALLOC) {}

#if CTP_IS_HOST
  TagInfo(const std::string &tag_name, const TagId &tag_id)
      : tag_name_(CLIO_PRIV_ALLOC, tag_name),
        tag_id_(tag_id),
        total_size_(0),
        last_modified_(GetCurrentTimeNs()),
        last_read_(GetCurrentTimeNs()),
        last_changed_(GetCurrentTimeNs()),
        aliases_(CLIO_PRIV_ALLOC),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC),
        fault_params_(CLIO_PRIV_ALLOC) {}
#endif

  CTP_CROSS_FUN TagInfo(const TagInfo &other)
      : tag_name_(other.tag_name_),
        tag_id_(other.tag_id_),
        total_size_(other.total_size_),
        last_modified_(other.last_modified_),
        last_read_(other.last_read_),
        last_changed_(other.last_changed_),
        aliases_(other.aliases_),
        fault_pool_id_(other.fault_pool_id_),
        fault_pool_name_(other.fault_pool_name_),
        fault_params_(other.fault_params_) {}

  CTP_CROSS_FUN TagInfo &operator=(const TagInfo &other) {
    if (this != &other) {
      tag_name_ = other.tag_name_;
      tag_id_ = other.tag_id_;
      total_size_ = other.total_size_;
      last_modified_ = other.last_modified_;
      last_read_ = other.last_read_;
      last_changed_ = other.last_changed_;
      aliases_ = other.aliases_;
      fault_pool_id_ = other.fault_pool_id_;
      fault_pool_name_ = other.fault_pool_name_;
      fault_params_ = other.fault_params_;
    }
    return *this;
  }
};

/**
 * Block structure for blob management
 * Each block represents a portion of a blob stored in a target
 */
struct BlobBlock {
  clio::run::bdev::Client bdev_client_;  // Bdev client for this block's target
  clio::run::PoolQuery target_query_;         // Target pool query for bdev API calls
  clio::run::u64 target_offset_;  // Offset within target where this block is stored
  clio::run::u64 size_;           // Logical bytes used in this block
  // Physical bytes allocated on the bdev (>= size_). The bdev rounds every
  // allocation up to a 4 KB slab, so a tiny append otherwise burns a whole slab
  // for a few bytes AND pushes a new block. Tracking the slab capacity lets
  // ExtendBlob grow size_ into a block's spare capacity on the next append
  // instead of allocating a fresh block -- collapsing the O(writes) block list
  // and physical waste that made generic/069 O(N^2)+ENOSPC. Frees and
  // remaining_space_ accounting use capacity_ (the real footprint). The 4-arg
  // ctor defaults capacity_ = size_ (no spare) so legacy call sites are safe.
  clio::run::u64 capacity_;

  CTP_CROSS_FUN BlobBlock() : target_offset_(0), size_(0), capacity_(0) {}

  CTP_CROSS_FUN BlobBlock(const clio::run::bdev::Client &client,
                           const clio::run::PoolQuery &target_query, clio::run::u64 offset,
                           clio::run::u64 size)
      : bdev_client_(client),
        target_query_(target_query),
        target_offset_(offset),
        size_(size),
        capacity_(size) {}

  CTP_CROSS_FUN BlobBlock(const clio::run::bdev::Client &client,
                           const clio::run::PoolQuery &target_query, clio::run::u64 offset,
                           clio::run::u64 size, clio::run::u64 capacity)
      : bdev_client_(client),
        target_query_(target_query),
        target_offset_(offset),
        size_(size),
        capacity_(capacity) {}
};

/** Replica flags (issue #886). OR'd into a replica via
 *  Context::replica_flags_ on any replica-targeted write. */
/// The reorganizer must not move this replica: ReorganizeBlob on it is a
/// no-op. For copies pinned to a hand-picked tier.
static constexpr clio::run::u32 REPLICA_FIXED = 0x1;
/// This replica's blocks may never be placed on a volatile tier — every
/// placement (write extend AND reorganize) runs with min persistence level
/// kTemporaryNonVolatile or stronger. The durability contract of a replica
/// that exists to survive a crash.
static constexpr clio::run::u32 REPLICA_PERSISTENT = 0x2;

/** This replica is a droppable CACHE copy (issue #886 cache chimod): it
 *  holds the blob's UNTRANSFORMED bytes for fast (and zero-IPC) reads while
 *  the authoritative data lives transformed further down the chain. Unlike
 *  FIXED|PERSISTENT reliability replicas it is reclaimable: capacity
 *  eviction may free its blocks under tier pressure, and the organizer may
 *  rescore it only down to its min_score_ floor. */
static constexpr clio::run::u32 REPLICA_CACHE = 0x4;
/** REQUEST-only flag (never persisted): the replica write applies ONLY if
 *  the slot already exists — an absent slot returns rc kReplicaAbsentRc
 *  without writing. Fuses the cache layer's exists-probe + update into one
 *  task (issue #886 locality). */
static constexpr clio::run::u32 REPLICA_UPDATE_ONLY = 0x8;
/** REQUEST-only flag (never persisted), rides the PRIMARY put next to
 *  Context::origin_node_: the writer created its local copy SPECULATIVELY
 *  from this put alone, so the owner must verify the put covers the whole
 *  pre-existing blob (scalar, offset 0, size >= prior size) before
 *  registering — and CLEAR origin_node_ in the OUT context to tell the
 *  writer to drop the copy otherwise. Without the flag, registration is
 *  unconditional (the writer mirrors an existing complete copy in place). */
static constexpr clio::run::u32 REPLICA_VERIFY_COMPLETE = 0x10;
/** Return code of an UPDATE_ONLY replica write against an absent slot. */
static constexpr clio::run::u32 kReplicaAbsentRc = 12;
/** PutBlob could not place the bytes: every eligible tier is full (10 +
 *  ExtendBlob's out-of-space code). A filesystem reports it as ENOSPC. */
static constexpr clio::run::u32 kPutNoSpaceRc = 13;
/** PutBlob reports a failed data write (ModifyExistingData) as this base +
 *  the write's code (kPutWriteIoErr, kPutWriteNoSpaceErr). */
static constexpr clio::run::u32 kPutWriteRcBase = 20;
/** ModifyExistingData: a device write failed (an I/O error): PutBlob rc 21. */
static constexpr clio::run::u32 kPutWriteIoErr = 1;
/** PutBlob rc of a write a device refused for lack of space (ENOSPC, EDQUOT,
 *  EFBIG from the bdev: a full disk, a DAOS pool out of space). Placement
 *  succeeded -- the bdev's capacity accounting had room -- but the storage
 *  underneath did not. A filesystem reports it as ENOSPC, like kPutNoSpaceRc. */
static constexpr clio::run::u32 kPutDeviceNoSpaceRc = 28;  // ENOSPC
/** ModifyExistingData: the device refused the write for lack of space. */
static constexpr clio::run::u32 kPutWriteNoSpaceErr =
    kPutDeviceNoSpaceRc - kPutWriteRcBase;
/**
 * Whether a task's return code means the node it ran on was lost with the
 * task in flight (kRun2RunNetworkTimeoutRC), or has no such pool, as a node
 * that is still starting (kPeerLacksPoolRc): the
 * task may or may not have run there, so an idempotent op should be resent
 * once failover names a live owner.
 * @param rc task return code
 * @return true for a lost-node failure
 */
inline constexpr bool IsNodeLostRc(clio::run::u32 rc) {
  return clio::run::IsPeerLostRc(rc);
}

/** The replication chimod reports a failed write-through (durable) copy as
 *  this offset + the core's PutBlob code. */
static constexpr clio::run::u32 kReplicaPutRcBase = 30;
/**
 * Whether a PutBlob return code means the bytes did not fit: 11-13 are
 * 10 + ExtendBlob's capacity codes (no target with space, no target able to
 * hold the request, tier exhausted), and 41-43 are the same codes from the
 * replication chimod's durable copy (kReplicaPutRcBase + 11-13) -- which is
 * what a full persistent tier returns when replication is on. 28
 * (kPutDeviceNoSpaceRc) is a device that refused the write itself, directly
 * or through the replication chimod (kReplicaPutRcBase + 28). A filesystem
 * reports all of them as ENOSPC. (Replica-protocol UPDATE_ONLY writes reuse
 * 12 as kReplicaAbsentRc; this is for ordinary puts.)
 * @param rc PutBlob return code
 * @return true for an out-of-space failure
 */
inline constexpr bool PutRcIsNoSpace(clio::run::u32 rc) {
  // 28 (ENOSPC) is also what the filesystem chimod's write task returns for
  // a full store; the write-behind awaits those tasks too, and latched it as
  // EIO -- a full store must stay ENOSPC (#1129).
  return rc == kPutDeviceNoSpaceRc || (rc >= 11 && rc <= kPutNoSpaceRc) ||
         (rc >= kReplicaPutRcBase + 11 &&
          rc <= kReplicaPutRcBase + kPutNoSpaceRc) ||
         rc == kReplicaPutRcBase + kPutDeviceNoSpaceRc;
}
/** PutBlob refused: kCtePutAppend was combined with a shape the append path
 *  cannot honour (with kCtePutReplace, on a replica-targeted put, or vectored).
 *  See kCtePutAppend. */
static constexpr clio::run::u32 kCtePutAppendInvalidRc = 15;
/** PutBlob with Context::kPutIfAbsent found the blob already there. */
static constexpr clio::run::u32 kPutExistsRc = 60;
/** PutBlob with Context::kPutIfVersion found a different version. */
static constexpr clio::run::u32 kPutVersionMismatchRc = 61;
/**
 * GetBlob could not read bytes the blob has: a block's device (or the node
 * holding it) did not return them. Distinct from 1 ("no such blob"), which
 * readers such as the filesystem treat as a hole of zeros -- an unreachable
 * block must surface as an I/O error, never as zeros.
 */
static constexpr clio::run::u32 kGetBlobIoErrorRc = 62;
/**
 * The blob's owner node is down and this container, standing in for it,
 * holds no copy of the blob (#1166: the owner's successor, which holds the
 * copies, is down too). Whether the blob exists cannot be known here.
 * Distinct from 1 ("no such blob"), which is an authoritative absence that
 * a reader may act on (a directory block that is not there, a hole).
 */
static constexpr clio::run::u32 kBlobOwnerDownRc = 63;
/**
 * The blob is not there, and its tag's blobs were deleted here on purpose
 * while somebody may still use the tag (kTagGoneKey). Distinct from 1 ("no
 * such blob"): a reader must not take it for a hole (#1766).
 */
static constexpr clio::run::u32 kBlobGoneRc = 64;
/**
 * Whether an answer says that the node asked does not have the blob, for
 * callers to whom it does not matter why.
 * @param rc return code of a read, or of a question for the size
 * @return true for 1 ("no such blob") and kBlobGoneRc
 */
static constexpr bool IsBlobAbsentRc(clio::run::u32 rc) {
  return rc == 1 || rc == kBlobGoneRc;
}

/**
 * Whether the blob's owner did not take a request, so that nothing changed: it
 * can't be reached, or it refuses.
 * @param rc return code of a change of a blob
 */
static constexpr bool IsBlobOwnerAwayRc(clio::run::u32 rc) {
  return rc == kBlobOwnerDownRc || IsNodeLostRc(rc);
}

/**
 * The blob's owner is up but lost its store, and the nodes with the copies
 * can't be asked: whether the blob exists, and what is in it, is unknown.
 * Nothing was changed. A put that replaces the whole blob works, as does a
 * delete. Distinct from 1 ("no such blob"), which reads as a hole of zeros.
 */
static constexpr clio::run::u32 kDataAwayRc = 65;
/**
 * The shm cache's: a change landed, but a node has not confirmed that it
 * dropped its copies; the answering node goes on telling it. Not to be landed
 * again.
 */
static constexpr clio::run::u32 kDropOwedRc = 66;

/**
 * One replica of a blob's data (issue #886): an independent block list,
 * placed by the same DPE/persistence machinery as the primary. A replica is
 * PURE MECHANISM — the CTE stores and addresses it (Context::replica_
 * selects it on put/get); which blobs get replicas, where, and when is the
 * replication chimod's policy. The name is a free-form label for operators
 * ("nvme", "pfs", ...); addressing is by index (replica N == replicas_[N-1]).
 *
 * A replica carries its OWN score and flags: the organizer can migrate a
 * replica across tiers independently of the primary (ReorganizeBlob with
 * Context::replica_ set), unless REPLICA_FIXED pins it, and
 * REPLICA_PERSISTENT constrains every placement to non-volatile tiers.
 */
struct Replica {
  clio::run::priv::string name_;
  clio::run::priv::vector<BlobBlock> blocks_;
  // Mirror of sum(blocks_[i].size_), same contract as
  // BlobInfo::total_size_cache_ but for this replica's layout.
  clio::run::u64 total_size_cache_;
  // This replica's own placement score. -1 = never explicitly scored: the
  // first write that resolves it seeds it from the put's score (or the
  // primary's). Distinct from BlobInfo::score_ by design — "primary hot in
  // RAM, replica cold on disk" is the whole point.
  float score_;
  // REPLICA_* bits. Sticky-OR via Context::replica_flags_ (matching the
  // transform_flags_ precedent); clearing is not supported yet.
  clio::run::u32 flags_;
  // THIS COPY's transform state (issue #886 cache/replication split). A
  // blob's copies legitimately differ: the cache replica holds raw bytes
  // while the primary and reliability replicas hold the transformed
  // (compressed) form. Stamped from Context::transform_flags_ by every
  // replica-targeted write (full-copy semantics: assignment, not OR — a
  // replica write replaces the copy's content, so its transform state is
  // whatever the writer declares). Replica-targeted reads report it OUT.
  clio::run::u32 transform_flags_;
  // Score floor for this replica (-1 = none). The organizer never rescores
  // the replica below it; capacity eviction under genuine tier pressure may
  // still reclaim a REPLICA_CACHE copy's blocks regardless. Propagated via
  // Context::replica_min_score_.
  float min_score_;

  CTP_CROSS_FUN Replica()
      : name_(CLIO_PRIV_ALLOC), blocks_(CLIO_PRIV_ALLOC),
        total_size_cache_(0), score_(-1.0f), flags_(0),
        transform_flags_(0), min_score_(-1.0f) {}

  /** True when this copy's stored bytes are not the producer's bytes. */
  CTP_CROSS_FUN bool IsTransformed() const { return transform_flags_ != 0; }

  /** Effective min persistence level for placing this replica's blocks. */
  CTP_CROSS_FUN int MinPersistenceLevel(int requested) const {
    if ((flags_ & REPLICA_PERSISTENT) && requested < 1) {
      return 1;  // kTemporaryNonVolatile: excludes volatile tiers
    }
    return requested;
  }
};

/** Context::replica_ value meaning "write through to primary + every
 *  existing replica" (writes only; a read needs one concrete source). */
static constexpr int kAllReplicas = -1;

/** Context::replica_ selector for THE cache replica — whichever slot
 *  carries REPLICA_CACHE (issue #886 cache chimod). Writes find-or-create
 *  it (with the flag set); reads and size probes of an absent cache copy
 *  fail cleanly like any absent replica. Index-free addressing keeps the
 *  cache slot from colliding with the reliability replicas at 1..N. */
static constexpr int kCacheReplica = -2;

/**
 * GetBlobSizeTask::replica_ value asking whether any node's store has bytes of
 * the blob. A core answers for its own store, the replication module asks the
 * core of every node. In a chain without that module only the blob's owner is
 * asked: no other node is given copies then. Return code 0: one has. 1 together with size_ ==
 * kSurelyNoCopy: none has, and every store asked was read completely.
 * Anything else, also 1 alone (a build that does not know the question):
 * not known.
 */
static constexpr int kAnyNodeCopy = -3;
/** GetBlobSizeTask::size_ of a definite "no" to kAnyNodeCopy. */
static constexpr clio::run::u64 kSurelyNoCopy = 0x4E4F434F50590001ull;

/**
 * RegisterReplicaContainerTask (issue #886, Method::kRegisterReplicaContainer)
 * — tell the blob's OWNER container that `node_id_` holds a cached or
 * replicated copy of the blob. Routed like any blob op (Dynamic → the owner
 * by DirectHash). The next primary write invalidates every registered
 * node's copy (write-invalidate coherence) and clears the set.
 */
struct RegisterReplicaContainerTask : public clio::run::Task {
  IN TagId tag_id_;
  IN clio::run::priv::string blob_name_;
  IN clio::run::u64 node_id_;  // the node holding the copy
  /** Expected content version (issue #894): the Context::version_ the copy
   *  was fetched at. Non-zero => the owner registers ONLY IF the blob's
   *  content version still matches, and reports kVersionMismatchRc
   *  otherwise — the copy is stale and the registrant must drop it. 0 =
   *  unconditional (legacy). */
  IN clio::run::u64 expected_version_;

  static constexpr clio::run::u32 kVersionMismatchRc = 2;

  RegisterReplicaContainerTask()
      : clio::run::Task(), tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC), node_id_(0), expected_version_(0) {}

  CTP_CROSS_FUN explicit RegisterReplicaContainerTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id,
      const std::string &blob_name, clio::run::u64 node_id,
      clio::run::u64 expected_version = 0)
      : clio::run::Task(task_id, pool_id, pool_query,
                        Method::kRegisterReplicaContainer),
        tag_id_(tag_id), blob_name_(CLIO_PRIV_ALLOC, blob_name),
        node_id_(node_id), expected_version_(expected_version) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kRegisterReplicaContainer;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, node_id_, expected_version_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<RegisterReplicaContainerTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    node_id_ = other->node_id_;
    expected_version_ = other->expected_version_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
  }
};

/**
 * Blob information structure with block-based management
 */
struct BlobInfo {
  clio::run::priv::string blob_name_;
  clio::run::priv::vector<BlobBlock> blocks_;
  // The layout a copy-on-write replace put moved aside (#1619): its extents
  // are freed only after the record naming the new ones is logged, and are
  // put back if the put fails. Empty outside such a put; never copied or
  // persisted.
  clio::run::priv::vector<BlobBlock> cow_old_blocks_;
  // Replicas of this blob's data (issue #886). Empty unless the replication
  // module (or a caller using Context::replica_) created some — the common
  // no-replica blob pays only an empty vector. Replica block lifecycles are
  // owned here exactly like blocks_: DelBlob frees them, and their layouts
  // persist through kExtendReplica WAL records.
  clio::run::priv::vector<Replica> replicas_;
  // Nodes that registered a cached/replicated copy of this blob (issue #886
  // distributed coherence; kRegisterReplicaContainer). The next primary
  // write invalidates each registered node's copy and clears the list —
  // caches re-register when they re-populate. Deliberately NOT persisted:
  // remote caches are volatile, so a rebooted owner starts with no
  // registrations and no stale invalidation targets.
  clio::run::priv::vector<clio::run::u64> replica_nodes_;
  float score_;  // 0-1 score for reorganization
  /**
   * Highest generation stamped by a generational put (Context::generation_).
   * A generational get blocks until this reaches what it asked for, which is
   * how a reader learns its writer is DONE rather than merely that the blob
   * exists. Monotonic: an older generation arriving late never lowers it.
   */
  clio::run::u64 generation_;
  Timestamp last_modified_;
  Timestamp last_read_;
  // Number of data ops (PutBlob/GetBlob) served by this blob since creation.
  // Consumed by the frecency data organizer (issue #738) as the "frequency"
  // half of the frecency score. Persisted by the metadata snapshot (#796) but
  // not by the WAL, so it can lag after a crash (organizers must treat a zero
  // count as "cold or freshly restored", which decays gracefully).
  clio::run::u64 access_count_;
  // Authoritative record of whether the stored bytes have been rewritten by
  // some transform (compression, encryption, ...). See BlobTransformFlags.
  // STICKY: once set it is never cleared by a later put. A partial overwrite of
  // a compressed blob with raw bytes leaves a blob that is neither wholly raw
  // nor wholly transformed, and the only safe reading of that is "transformed"
  // -- over-refusing the direct-read fast path costs a round-trip, whereas
  // under-refusing hands back codec bytes as if they were data. Cleared only
  // when the blob itself is destroyed.
  clio::run::u32 transform_flags_;
  // Non-zero when this blob is an expendable cache copy the tier may evict.
  // Write-once: set at creation, never changed. See kCtePutDroppable.
  clio::run::u32 droppable_;
  /** A shadow copy of a blob another container owns (Context::kShadowCopy).
   *  In memory only: a restarted container relearns it from the next
   *  mirrored write. */
  bool shadow_ = false;
  int compress_lib_;     // Compression library ID *requested* for this blob
                         // (0 = none). Provenance/telemetry only -- NOT a
                         // reliable answer to "is this blob compressed?";
                         // ask IsTransformed(). See BlobTransformFlags.
  int compress_preset_;  // Compression preset used (1=FAST, 2=BALANCED, 3=BEST)
  clio::run::u64
      trace_key_;  // Unique trace ID for linking to trace logs (0 = not traced)
  clio::run::u64 preallocated_size_;  // Total preallocated capacity in bytes
  ctp::Mutex prealloc_lock_;   // Mutex for preallocation
  // Per-blob async write-serialization token (issue #680 / generic/074).
  // Concurrent PutBlob/Resize/Truncate tasks for the SAME blob hash to the same
  // container and interleave on ONE worker across co_await points, racing on
  // blocks_ (the block layout) and the size read-modify-write — corrupting
  // data (fsx O_DIRECT mismatches). This token serializes them WITHOUT blocking
  // the worker thread: a contender busy-polls via `co_await yield()` (see
  // PutBlobImpl), which is lost-wakeup-proof because it re-checks every worker
  // iteration. A thread-blocking lock (ctp::Mutex / CoRwLock) CANNOT be used
  // here — it would deadlock the single worker the instant the holder suspends
  // at a co_await. 0 == unlocked; otherwise a non-zero per-task owner token.
  clio::run::u64 write_owner_;
  // Who holds write_owner_ and since when (diagnostics only; #1147).
  const char *write_site_ = nullptr;
  clio::run::u64 write_since_ns_ = 0;
  // Reader-pin word (issue #753, reader half). GetBlob deliberately reads with
  // no lock held: it snapshots blocks_ and then co_awaits bdev reads, so a
  // concurrent ReorganizeBlob/DelBlob/Truncate that takes the write token
  // AFTER the snapshot could free the snapshot's extents mid-read -- the
  // reader would return reused bytes with rc=0. This word closes that hole
  // without serializing readers against PutBlob (which modifies data in place
  // but never frees extents): readers hold a PIN for the duration of
  // snapshot+read, and only the extent-FREEING mutators drain pins to zero
  // (under the write token) before freeing.
  //
  // Layout: bit 63 = drain flag (an extent-freeing mutator is waiting/active);
  // bits 0..62 = pin count. Readers must NEVER wait while pinned (they back
  // off and retry un-pinned), which makes the protocol deadlock-free: the
  // drainer waits only on pin holders, and pin holders only wait on bdev I/O.
  // Same atomic_ref discipline as write_owner_ above.
  clio::run::u64 read_state_;
  // Maintained mirror of sum(blocks_[i].size_). GetTotalSize() returns this in
  // O(1) instead of an O(blocks) sum; every blocks_ mutation MUST keep it in
  // sync (ExtendBlob updates it incrementally; cold paths call
  // RecomputeTotalSize()). Without it, a file built by millions of tiny
  // O_APPEND writes pays an O(blocks) sum on every put -> O(N^2) (generic/069).
  clio::run::u64 total_size_cache_;
  // Bytes a restart LOST (#1163): blocks that lived on a volatile tier are
  // gone when the node comes back, and so is everything the blob held after
  // the first of them (a later block cannot keep its logical offset once an
  // earlier one is missing). Restore truncates blocks_ at that point and
  // records the lost range here as [GetTotalSize(), GetTotalSize() +
  // lost_bytes_). A read into it is an error, not zeros; a put that rewrites
  // it from the front shrinks it (NoteWritten). Runtime-only, not persisted.
  // The range's start is kept explicitly (#1167): the size cache grows as
  // puts land, so deriving the start from it after a put moved the loss to
  // the new end instead of retiring what the put rewrote.
  clio::run::u64 lost_bytes_ = 0;
  clio::run::u64 lost_from_ = 0;
  // Monotonic counter bumped by EVERY mutation of blocks_ (issue #817). It is
  // copied into ShmBlobRecord::placement_gen_, which a client reads before and
  // after copying a payload out of shared memory: if it moved, the bytes may
  // be a mix of two blobs and must be discarded.
  //
  // The field existed on the cache record from #783 but nothing ever
  // incremented it, so the client's before/after comparison was 0 == 0 and
  // could only ever catch an outright erase. Every writer that touches blocks_
  // must call BumpPlacementGen() and re-publish the mirror -- a stale mirror
  // with an unchanged generation is exactly the case the check cannot see.
  clio::run::u64 placement_gen_;
  /**
   * Content sequence: a seqlock over IN-PLACE overwrites, which leave
   * placement_gen_ alone. PutBlob bumps it to ODD before the first byte of
   * an in-place write lands and to EVEN after the last, republishing the
   * shm mirror both times; a zero-IPC reader refuses an odd value and
   * discards a copy across which it changed. Without it a client memcpy
   * racing a put returned pages that were half old, half new, rc=0
   * (clio_cte_vector_stress, 64 threads, one rank: 3 torn pages in 11 s).
   */
  clio::run::u64 content_seq_;

#if CTP_IS_HOST
  /**
   * Source of placement generations: a runtime-wide monotonic counter, NOT a
   * per-blob increment.
   *
   * Per-blob counting is unsafe across a re-create (a DelBlob followed by a
   * PutBlob of the same name): the replacement BlobInfo starts at zero, so a
   * blob of the same size re-extends into the same number of blocks and lands
   * on the SAME generation value it had before. A client that copied from the
   * old (now freed, possibly reallocated) blocks would then re-read an equal
   * generation and accept the bytes. A global counter cannot collide that way.
   * (ReorganizeBlob used to be such a re-create; since issue #753 it keeps the
   * BlobInfo alive and moves the blocks in place, but user-driven del+put
   * re-creates remain.)
   */
  static std::atomic<clio::run::u64> &PlacementGenCounter() {
    static std::atomic<clio::run::u64> counter{1};
    return counter;
  }

  /** Record that this blob's physical placement changed. */
  void BumpPlacementGen() {
    placement_gen_ =
        PlacementGenCounter().fetch_add(1, std::memory_order_relaxed);
  }
#endif

  /** Fetch replica by 1-based index (Context::replica_ semantics).
   *  create=true grows replicas_ as needed (write paths); create=false
   *  returns nullptr for an absent replica (read paths). */
  CTP_CROSS_FUN Replica *GetReplica(int idx, bool create) {
    if (idx <= 0) {
      return nullptr;
    }
    if (static_cast<size_t>(idx) > replicas_.size()) {
      if (!create) {
        return nullptr;
      }
      while (replicas_.size() < static_cast<size_t>(idx)) {
        replicas_.push_back(Replica());
      }
    }
    return &replicas_[static_cast<size_t>(idx) - 1];
  }

  /**
   * Resolve the kCacheReplica sentinel to a concrete 1-based index: the
   * first replica carrying REPLICA_CACHE, or (when create) a fresh slot
   * appended with the flag pre-set. 0 = absent and not created.
   */
  CTP_CROSS_FUN int CacheReplicaIndex(bool create) {
    for (size_t i = 0; i < replicas_.size(); ++i) {
      if (replicas_[i].flags_ & REPLICA_CACHE) {
        return static_cast<int>(i) + 1;
      }
    }
    if (!create) {
      return 0;
    }
    Replica rep;
    rep.flags_ = REPLICA_CACHE;
    replicas_.push_back(rep);
    return static_cast<int>(replicas_.size());
  }

  /**
   * Resolve a Context::replica_ SELECTOR to a raw 1-based replicas_ index.
   * kCacheReplica -> the REPLICA_CACHE slot (CacheReplicaIndex); N > 0 ->
   * the N-th NON-cache slot. The cache copy is an internal slot addressed
   * only via its sentinel, so explicit replica numbering (e.g. the
   * replication chimod's fixed 1..N) must never land on it — whichever
   * write created its slot first, "replica 1" and "the cache replica" are
   * different copies (a raw index would silently clobber one with the
   * other). Returns 0 when the selected slot is absent and !create. Raw
   * indices already resolved (WAL records, snapshot entries, internal
   * replicas_ walks) must NOT come back through here.
   */
  CTP_CROSS_FUN int ResolveReplicaSel(int sel, bool create) {
    if (sel == kCacheReplica) {
      return CacheReplicaIndex(create);
    }
    if (sel <= 0) {
      return 0;
    }
    int seen = 0;
    for (size_t i = 0; i < replicas_.size(); ++i) {
      if (replicas_[i].flags_ & REPLICA_CACHE) {
        continue;
      }
      if (++seen == sel) {
        return static_cast<int>(i) + 1;
      }
    }
    if (!create) {
      return 0;
    }
    while (seen < sel) {
      replicas_.push_back(Replica());
      ++seen;
    }
    return static_cast<int>(replicas_.size());
  }

  CTP_CROSS_FUN BlobInfo()
      : blob_name_(CLIO_PRIV_ALLOC),
        blocks_(CLIO_PRIV_ALLOC),
        cow_old_blocks_(CLIO_PRIV_ALLOC),
        replicas_(CLIO_PRIV_ALLOC),
        replica_nodes_(CLIO_PRIV_ALLOC),
        score_(0.0f),
        last_modified_(0),
        last_read_(0),
        access_count_(0),
        transform_flags_(kBlobTransformNone),
        droppable_(0),
        compress_lib_(0),
        compress_preset_(2),
        trace_key_(0),
        preallocated_size_(0),
        write_owner_(0),
        read_state_(0),
        total_size_cache_(0),
        placement_gen_(0),
        content_seq_(0) {
    prealloc_lock_.Init();
  }

  CTP_CROSS_FUN BlobInfo(const clio::run::priv::string &blob_name, float score)
      : blob_name_(blob_name),
        blocks_(CLIO_PRIV_ALLOC),
        cow_old_blocks_(CLIO_PRIV_ALLOC),
        replicas_(CLIO_PRIV_ALLOC),
        replica_nodes_(CLIO_PRIV_ALLOC),
        score_(score),
        last_modified_(0),
        last_read_(0),
        access_count_(0),
        transform_flags_(kBlobTransformNone),
        droppable_(0),
        compress_lib_(0),
        compress_preset_(2),
        trace_key_(0),
        preallocated_size_(0),
        write_owner_(0),
        read_state_(0),
        total_size_cache_(0),
        placement_gen_(0),
        content_seq_(0) {
    prealloc_lock_.Init();
  }

#if CTP_IS_HOST
  BlobInfo(const std::string &blob_name, float score)
      : blob_name_(CLIO_PRIV_ALLOC, blob_name),
        blocks_(CLIO_PRIV_ALLOC),
        cow_old_blocks_(CLIO_PRIV_ALLOC),
        replicas_(CLIO_PRIV_ALLOC),
        replica_nodes_(CLIO_PRIV_ALLOC),
        score_(score),
        last_modified_(GetCurrentTimeNs()),
        last_read_(GetCurrentTimeNs()),
        access_count_(0),
        transform_flags_(kBlobTransformNone),
        droppable_(0),
        compress_lib_(0),
        compress_preset_(2),
        trace_key_(0),
        preallocated_size_(0),
        write_owner_(0),
        read_state_(0),
        total_size_cache_(0),
        placement_gen_(0),
        content_seq_(0) {
    prealloc_lock_.Init();
  }
#endif

  CTP_CROSS_FUN BlobInfo(const BlobInfo &other)
      : blob_name_(other.blob_name_),
        blocks_(other.blocks_),
        cow_old_blocks_(CLIO_PRIV_ALLOC),  // never copied (#1619)
        replicas_(other.replicas_),
        replica_nodes_(other.replica_nodes_),
        score_(other.score_),
        last_modified_(other.last_modified_),
        last_read_(other.last_read_),
        access_count_(other.access_count_),
        transform_flags_(other.transform_flags_),
        droppable_(other.droppable_),
        shadow_(other.shadow_),
        compress_lib_(other.compress_lib_),
        compress_preset_(other.compress_preset_),
        trace_key_(other.trace_key_),
        preallocated_size_(other.preallocated_size_),
        write_owner_(0),  // a fresh copy is unlocked; never inherit lock state
        read_state_(0),  // ...and has no readers pinned
        total_size_cache_(other.total_size_cache_),
        lost_bytes_(other.lost_bytes_),
        lost_from_(other.lost_from_),
        placement_gen_(other.placement_gen_),
        content_seq_(other.content_seq_) {
    prealloc_lock_.Init();
  }

  CTP_CROSS_FUN BlobInfo &operator=(const BlobInfo &other) {
    if (this != &other) {
      blob_name_ = other.blob_name_;
      blocks_ = other.blocks_;
      replicas_ = other.replicas_;
      replica_nodes_ = other.replica_nodes_;
      score_ = other.score_;
      last_modified_ = other.last_modified_;
      last_read_ = other.last_read_;
      access_count_ = other.access_count_;
      transform_flags_ = other.transform_flags_;
      droppable_ = other.droppable_;
      shadow_ = other.shadow_;
      compress_lib_ = other.compress_lib_;
      compress_preset_ = other.compress_preset_;
      trace_key_ = other.trace_key_;
      preallocated_size_ = other.preallocated_size_;
      total_size_cache_ = other.total_size_cache_;
      lost_bytes_ = other.lost_bytes_;
      lost_from_ = other.lost_from_;
      placement_gen_ = other.placement_gen_;
      content_seq_ = other.content_seq_;
    }
    return *this;
  }

  /**
   * THE question to ask before handing a blob's stored bytes to a caller as if
   * they were data: true means they must be run back through the inverse
   * transform first (or the request refused).
   *
   * Tests the whole word, not one bit, so a transform introduced by a newer
   * writer than this reader still answers "yes".
   */
  CTP_CROSS_FUN bool IsTransformed() const {
    return transform_flags_ != kBlobTransformNone;
  }

  /**
   * Record that the bytes being stored are transformed. Called by whoever
   * actually rewrote them (e.g. the compressor chimod), never inferred.
   *
   * `kind` is the descriptive bit(s); kBlobTransformed is added automatically
   * so a caller cannot set a kind without also setting the authoritative bit.
   * Accumulates -- see the stickiness note on transform_flags_.
   */
  CTP_CROSS_FUN void MarkTransformed(clio::run::u32 kind) {
    transform_flags_ |= kBlobTransformed | kind;
  }

  // Authoritative O(blocks) sum; the source of truth for total_size_cache_.
  CTP_CROSS_FUN clio::run::u64 ComputeTotalSizeSlow() const {
    clio::run::u64 total = 0;
    for (size_t i = 0; i < blocks_.size(); ++i) {
      total += blocks_[i].size_;
    }
    return total;
  }

  // Reset the cache to the authoritative sum. Call after any blocks_ mutation
  // that does not update the cache incrementally (Resize/Truncate/WAL replay/
  // restore) -- these are cold paths where the O(blocks) recompute is fine.
  CTP_CROSS_FUN void RecomputeTotalSize() {
    total_size_cache_ = ComputeTotalSizeSlow();
  }

  /**
   * Whether a read of [offset, offset+size) touches bytes a restart lost.
   * @param offset first byte of the read
   * @param size bytes read
   * @return true when the range overlaps the lost range
   */
  CTP_CROSS_FUN bool ReadTouchesLost(clio::run::u64 offset,
                                     clio::run::u64 size) const {
    if (lost_bytes_ == 0 || size == 0) return false;
    return offset < lost_from_ + lost_bytes_ && offset + size > lost_from_;
  }

  /**
   * The blob's logical size: what is stored, or the end of the lost range
   * when a restart took bytes past what is stored (#1163, #1167).
   * @return bytes the blob holds or lost
   */
  CTP_CROSS_FUN clio::run::u64 LogicalSize() const {
    const clio::run::u64 lost_end = lost_from_ + lost_bytes_;
    return lost_end > total_size_cache_ ? lost_end : total_size_cache_;
  }

  /**
   * Record what a restart lost: the blocks_ prefix that survived is in
   * place and the size cache current; `lost` bytes after it are gone.
   * @param lost bytes lost after the stored prefix; 0 leaves no range, or
   *        the blob would keep today's size when it is cut later
   */
  CTP_CROSS_FUN void SetRestoreLoss(clio::run::u64 lost) {
    lost_bytes_ = lost;
    lost_from_ = lost != 0 ? total_size_cache_ : 0;
  }

  /**
   * A put landed on [offset, offset+size): whatever it rewrote of the lost
   * range from its front is no longer lost. A write that lands inside the
   * range without covering its front leaves it (a read there still fails:
   * conservative). Call after the blocks are in place.
   * @param offset first byte written
   * @param size bytes written
   */
  CTP_CROSS_FUN void NoteWritten(clio::run::u64 offset, clio::run::u64 size) {
    if (lost_bytes_ == 0 || size == 0) return;
    const clio::run::u64 end = offset + size;
    const clio::run::u64 lost_end = lost_from_ + lost_bytes_;
    if (offset > lost_from_ || end <= lost_from_) return;
    if (end >= lost_end) {
      lost_bytes_ = 0;
      lost_from_ = 0;
    } else {
      lost_from_ = end;
      lost_bytes_ = lost_end - end;
    }
  }

  /**
   * The blob was cut to `new_size`: lost bytes at or past it are discarded
   * with the rest, not lost any more.
   * @param new_size the size after the truncate
   */
  CTP_CROSS_FUN void NoteTruncated(clio::run::u64 new_size) {
    if (lost_bytes_ == 0) return;
    if (new_size <= lost_from_) {
      lost_bytes_ = 0;
      lost_from_ = 0;
    } else if (new_size < lost_from_ + lost_bytes_) {
      lost_bytes_ = new_size - lost_from_;
    }
  }

  // O(1) total size. Returns the maintained cache; a debug/sanitizer build
  // asserts it still equals the authoritative sum so any missed mutation site
  // is caught during testing before it can corrupt a size in release.
  CTP_CROSS_FUN clio::run::u64 GetTotalSize() const {
#if !defined(NDEBUG) && CTP_IS_HOST
    // Only checkable while no writer holds the blob: GetBlob reads the cache
    // while a PutBlob may be mid-update (it polls this under IsWriteLocked),
    // and re-summing blocks_ under that writer both races it and sees blocks_
    // ahead of the cache. A writer can also take the blob after that first
    // look and move blocks_ during the sum, so compare only when the blob was
    // unlocked, and its placement generation and content sequence unchanged,
    // both before and after the sum (#1233). Every PutBlob moves
    // content_seq_; the other blocks_ mutators bump placement_gen_.
    auto load = [](const clio::run::u64 &word) {
      return ctp::ipc::atomic_ref<clio::run::u64>(
                 const_cast<clio::run::u64 &>(word))
          .load();
    };
    const clio::run::u64 gen_before = load(placement_gen_);
    const clio::run::u64 seq_before = load(content_seq_);
    if (load(write_owner_) == 0) {
      const clio::run::u64 sum = ComputeTotalSizeSlow();
      const clio::run::u64 cached = load(total_size_cache_);
      const bool quiet = load(write_owner_) == 0 &&
                         load(placement_gen_) == gen_before &&
                         load(content_seq_) == seq_before;
      assert((!quiet || sum == cached) &&
             "BlobInfo::total_size_cache_ drifted from sum(blocks_)");
    }
#endif
    return total_size_cache_;
  }

#if CTP_IS_HOST
  /**
   * Try to acquire the per-blob write lock for owner token `tok` (must be
   * non-zero). Returns true if it was free (now held by `tok`) or already held
   * by `tok` (reentrant, same task). There is NO co_await inside, so this whole
   * method is atomic with respect to other coroutines on the same worker
   * (cooperative scheduling only switches at co_await). The atomic_ref makes it
   * additionally safe if the container is ever serviced from another thread.
   * @param tok Non-zero per-task owner token (e.g. the Task pointer).
   * @return true if the caller now holds the lock.
   */
  bool TryLockWrite(clio::run::u64 tok) {
    ctp::ipc::atomic_ref<clio::run::u64> ref(write_owner_);
    clio::run::u64 expected = 0;
    if (ref.compare_exchange_strong(expected, tok)) return true;
    return ref.load() == tok;  // reentrant: already ours
  }

  /**
   * TryLockWrite that records who took the lock and when, so a waiter stuck
   * behind it can name the holder ([HANGWATCH-TOK], #1147).
   * @param tok Non-zero per-task owner token.
   * @param site Static name of the acquiring code path.
   * @param now_ns Current steady time (ns).
   * @return true if the caller now holds the lock.
   */
  bool TryLockWrite(clio::run::u64 tok, const char *site,
                    clio::run::u64 now_ns) {
    ctp::ipc::atomic_ref<clio::run::u64> ref(write_owner_);
    clio::run::u64 expected = 0;
    if (ref.compare_exchange_strong(expected, tok)) {
      write_site_ = site;
      write_since_ns_ = now_ns;
      return true;
    }
    return ref.load() == tok;  // reentrant: already ours
  }

  /**
   * Release the per-blob write lock if (and only if) it is held by `tok`.
   * Synchronous (no co_await), so it is safe to call from a RAII destructor on
   * any coroutine exit path.
   * @param tok The owner token used to acquire.
   */
  void UnlockWrite(clio::run::u64 tok) {
    ctp::ipc::atomic_ref<clio::run::u64> ref(write_owner_);
    clio::run::u64 expected = tok;
    ref.compare_exchange_strong(expected, 0);
  }

  /**
   * True while some task holds the per-blob write lock. Advisory only — the
   * answer can change the instant after it is read — so it is NOT a substitute
   * for acquiring the lock. Readers use it to tell a torn mid-mutation layout
   * (a reorganize has freed the old placement and not yet published the new
   * one, issue #753) apart from a plain read past EOF.
   */
  bool IsWriteLocked() {
    return ctp::ipc::atomic_ref<clio::run::u64>(write_owner_).load() != 0;
  }

  // ---- reader pins (issue #753, reader half; see read_state_) --------------

  static constexpr clio::run::u64 kReadDrainBit = 1ULL << 63;

  /**
   * Try to pin this blob's extents for a read. On success the caller may
   * snapshot blocks_ and read the referenced extents; no extent-freeing
   * mutator will free them until UnpinRead. Fails (returns false) while such
   * a mutator is draining -- the caller must back off WITHOUT holding a pin
   * (co_await yield) and retry; waiting while pinned would deadlock the
   * drainer. Pairs with UnpinRead (use BlobReadPinGuard).
   */
  bool TryPinRead() {
    ctp::ipc::atomic_ref<clio::run::u64> ref(read_state_);
    // Cheap pre-check so retries during a drain do not touch the counter and
    // livelock the drainer's pins==0 poll with transient +1/-1 flickers.
    if (ref.load() & kReadDrainBit) return false;
    clio::run::u64 prev = ref.fetch_add(1);
    if ((prev & kReadDrainBit) == 0) return true;
    ref.fetch_sub(1);  // lost the race with a drainer: back off un-pinned
    return false;
  }

  /** Drop a pin taken by TryPinRead. Synchronous; safe in RAII destructors. */
  void UnpinRead() {
    ctp::ipc::atomic_ref<clio::run::u64>(read_state_).fetch_sub(1);
  }

  /**
   * Begin draining readers. Caller MUST already hold the per-blob write token
   * (so at most one drainer exists, and no new layout-mutation races it).
   * After this, new readers back off and existing pins can only decrease;
   * poll HasReadPins() to zero (co_await yield) before freeing any extent.
   * Pairs with EndDrainReaders (use BlobReaderDrainGuard).
   */
  void BeginDrainReaders() {
    // atomic_ref has no fetch_or; CAS-set the bit (single drainer per blob is
    // guaranteed by the write token, so this only races reader fetch_add/sub).
    ctp::ipc::atomic_ref<clio::run::u64> ref(read_state_);
    clio::run::u64 cur = ref.load();
    while (!ref.compare_exchange_weak(cur, cur | kReadDrainBit)) {
    }
  }

  /** True while any reader still holds a pin. */
  bool HasReadPins() {
    return (ctp::ipc::atomic_ref<clio::run::u64>(read_state_).load() &
            ~kReadDrainBit) != 0;
  }

  /** End the drain, re-admitting readers. Synchronous; RAII-safe. */
  void EndDrainReaders() {
    ctp::ipc::atomic_ref<clio::run::u64> ref(read_state_);
    clio::run::u64 cur = ref.load();
    while (!ref.compare_exchange_weak(cur, cur & ~kReadDrainBit)) {
    }
  }
#endif  // CTP_IS_HOST

  /**
   * PUBLISHED RANGES, at the granularity the CALLER wrote them.
   *
   * Neither the blob nor its extents can carry this. Per blob is raised by
   * whichever writer lands first, so with two writers sharing a blob a
   * reader waiting for generation g is released by its OWN put and reads the
   * peer's stale half. Per extent is no better: the bdev rounds allocations
   * into slabs and grows a block in place, so two logically separate regions
   * routinely share one extent and stamping either stamps both.
   *
   * Fixed size, so BlobInfo gains no allocation. A blob written in more
   * distinct ranges than this falls back to the blob-wide generation, which
   * is the coarse behaviour rather than a wrong one.
   */
  static constexpr clio::run::u32 kMaxPublishedRanges = 8;
  struct PublishedRange {
    clio::run::u64 off_ = 0;
    clio::run::u64 size_ = 0;
    clio::run::u64 gen_ = 0;
  };
  PublishedRange published_[kMaxPublishedRanges];
  clio::run::u32 published_n_ = 0;
  bool published_overflow_ = false;

  /**
   * Generation covering [off, off+size): the lowest generation among the
   * published ranges overlapping it, or 0 if any of it is unpublished --
   * which for a generational reader is the same as "not ready".
   */
  clio::run::u64 RangeGeneration(clio::run::u64 off,
                                 clio::run::u64 size) const {
    if (size == 0) return 0;
    if (published_n_ == 0 || published_overflow_) return generation_;
    const clio::run::u64 hi = off + size;
    clio::run::u64 lowest = ~0ull, covered_to = off;
    for (clio::run::u32 pass = 0; pass < published_n_; ++pass) {
      bool grew = false;
      for (clio::run::u32 i = 0; i < published_n_; ++i) {
        const auto &p = published_[i];
        const clio::run::u64 p_hi = p.off_ + p.size_;
        if (p_hi <= covered_to || p.off_ > covered_to || p.off_ >= hi) continue;
        if (p.gen_ < lowest) lowest = p.gen_;
        covered_to = p_hi;
        grew = true;
      }
      if (!grew || covered_to >= hi) break;
    }
    if (covered_to < hi) return 0;
    return lowest == ~0ull ? 0 : lowest;
  }

  /**
   * Record a generational put, per range or blob-wide.
   *
   * A put whose stored bytes are TRANSFORMED (e.g. compressed by the
   * compressor chimod) carries offsets and sizes in stored-byte coordinates,
   * which say nothing about which logical bytes it covers: a 64 KiB page
   * compressed to 33 KB would publish [0, 33 KB) and leave every reader of
   * [0, 64 KiB) waiting forever. Such a put replaces the whole blob, so it
   * publishes its generation blob-wide. Untransformed puts publish the
   * extent they wrote, as before.
   *
   * @param off          offset of the put, in stored bytes
   * @param size         size of the put, in stored bytes
   * @param gen          generation the writer published
   * @param transformed  true if the stored bytes are not the caller's bytes
   */
  void PublishGeneration(clio::run::u64 off, clio::run::u64 size,
                         clio::run::u64 gen, bool transformed) {
    if (gen > generation_) generation_ = gen;
    if (transformed) {
      published_n_ = 0;
      published_overflow_ = true;  // RangeGeneration -> generation_
      return;
    }
    StampRangeGeneration(off, size, gen);
  }

  /** Record that [off, off+size) is now published at `gen`. */
  void StampRangeGeneration(clio::run::u64 off, clio::run::u64 size,
                            clio::run::u64 gen) {
    if (size == 0) return;
    for (clio::run::u32 i = 0; i < published_n_; ++i) {
      if (published_[i].off_ == off && published_[i].size_ == size) {
        if (published_[i].gen_ < gen) published_[i].gen_ = gen;
        return;
      }
    }
    if (published_n_ < kMaxPublishedRanges) {
      published_[published_n_].off_ = off;
      published_[published_n_].size_ = size;
      published_[published_n_].gen_ = gen;
      ++published_n_;
    } else {
      published_overflow_ = true;   // degrade to blob-wide, never to wrong
    }
  }
};

#if CTP_IS_HOST
/**
 * RAII release guard for BlobInfo's per-blob write lock. Acquisition is done by
 * the caller (it needs `co_await yield()` to busy-poll, which cannot live in a
 * constructor); this guard only guarantees the lock is released on EVERY scope
 * exit — normal return, early CLIO_CO_RETURN, or a thrown exception — so no
 * error path can leak the lock and wedge the blob. UnlockWrite is a plain CAS,
 * legal in a destructor (no co_await).
 */
struct BlobWriteLockGuard {
  BlobInfo *blob_;
  clio::run::u64 tok_;
  BlobWriteLockGuard(BlobInfo *blob, clio::run::u64 tok)
      : blob_(blob), tok_(tok) {}
  ~BlobWriteLockGuard() {
    if (blob_ != nullptr) blob_->UnlockWrite(tok_);
  }
  BlobWriteLockGuard(const BlobWriteLockGuard &) = delete;
  BlobWriteLockGuard &operator=(const BlobWriteLockGuard &) = delete;
};

/**
 * RAII release guard for a reader pin (issue #753). Acquisition is done by the
 * caller (TryPinRead needs a `co_await yield()` back-off loop, which cannot
 * live in a constructor); this guard only guarantees UnpinRead on EVERY scope
 * exit -- a leaked pin would wedge the next Reorganize/DelBlob/Truncate of the
 * blob forever in its drain loop.
 */
struct BlobReadPinGuard {
  BlobInfo *blob_;
  explicit BlobReadPinGuard(BlobInfo *blob) : blob_(blob) {}
  ~BlobReadPinGuard() {
    if (blob_ != nullptr) blob_->UnpinRead();
  }
  BlobReadPinGuard(const BlobReadPinGuard &) = delete;
  BlobReadPinGuard &operator=(const BlobReadPinGuard &) = delete;
};

/**
 * RAII end guard for a reader drain (issue #753). BeginDrainReaders/the
 * pins==0 poll are done by the caller (the poll co_awaits); this guard only
 * guarantees EndDrainReaders on EVERY scope exit -- a leaked drain bit would
 * lock every future reader of the blob out of the pin fast path forever.
 */
struct BlobReaderDrainGuard {
  BlobInfo *blob_;
  explicit BlobReaderDrainGuard(BlobInfo *blob) : blob_(blob) {}
  ~BlobReaderDrainGuard() {
    if (blob_ != nullptr) blob_->EndDrainReaders();
  }
  BlobReaderDrainGuard(const BlobReaderDrainGuard &) = delete;
  BlobReaderDrainGuard &operator=(const BlobReaderDrainGuard &) = delete;
};
#endif  // CTP_IS_HOST

/** Context::dynamic_compress_: store the blob uncompressed. */
GLOBAL_CROSS_CONST int kCompressSkip = 0;
/** Context::dynamic_compress_: compress with exactly compress_lib_ (and
 *  compress_preset_); codec autoselection is bypassed. */
GLOBAL_CROSS_CONST int kCompressStatic = 1;
/** Context::dynamic_compress_: let the compressor's models choose the codec
 *  (overwrites compress_lib_/compress_preset_). */
GLOBAL_CROSS_CONST int kCompressDynamic = 2;

/**
 * Context structure for workflow-aware compression
 * Provides metadata for compression decision-making
 */
struct Context {
  int persistence_target_;     // Specific persistence level to target (-1 = use
                               // min_persistence_level_)
  int min_persistence_level_;  // 0=volatile,
                               //   1=temp-nonvolatile, 2=long-term

  clio::run::u64 preallocate_;  // Preallocate this many bytes for GPU block storage
                          // (0 = disabled)

  // I/O emulation (issue #747). When emulate_ is set, PutBlob/GetBlob skip
  // the data-transfer phase (and all WAL logging) and instead estimate how
  // long the I/O WOULD have taken from the targets' latency-bandwidth model,
  // returned in emulated_time_ns_. Metadata effects (blob creation, block
  // allocation, tag sizes, access stats) still happen, so tier capacities
  // and placement decisions stay realistic — but emulated blob bytes are
  // never written (reads of them return whatever the recycled blocks hold).
  // Built for training RL data-organization policies without paying for the
  // actual I/O.
  bool emulate_;                    // IN: skip real I/O, model the time
  clio::run::u64 emulated_time_ns_;  // OUT: modeled duration of the skipped I/O

  // IN (PutBlob): set by a caller that has ALREADY rewritten the bytes it is
  // handing over (compressor chimod today, encryption later), so the runtime
  // can mark the blob authoritatively. See BlobTransformFlags.
  // OUT (GetBlob): the blob's recorded transform state, so a Get caller --
  // scalar, POD, or vectored -- can detect that the returned bytes are stored
  // form, not the producer's original bytes (GetBlob does not undo
  // transforms).
  //
  // Deliberately OUTSIDE the #if below: a field whose presence depends on a
  // compile flag changes Context's (and therefore PutBlobTask's) layout between
  // translation units built with different flags, which is a live ABI-skew
  // hazard in this tree -- some targets hardcode CTP_ENABLE_COMPRESS=1 while
  // the option itself defaults OFF. The safety bit must never be the thing that
  // goes missing.
  clio::run::u32 transform_flags_;

  // Which copy of the blob this operation addresses (issue #886):
  //   0            — the primary (default; today's behavior, bit for bit)
  //   N > 0        — replica N (lazily created by writes; reads of an absent
  //                  replica fail cleanly)
  //   kAllReplicas — writes only: write through to the primary AND every
  //                  existing replica
  // Composes with persistence_target_/min_persistence_level_, so "durable
  // replica of a RAM-cached blob" is just {replica_=1, min_persistence=2}.
  // OUTSIDE the #if below for the same ABI reason as transform_flags_.
  int replica_;

  // REPLICA_* bits OR'd into the targeted replica on a replica-targeted
  // write (replica_ > 0 or kAllReplicas). 0 = leave flags untouched.
  // OUTSIDE the #if below, same reason as above.
  clio::run::u32 replica_flags_;

  // Score floor stamped on the targeted replica by a replica-targeted write
  // (issue #886 cache chimod): the organizer never rescores the replica
  // below it. -1 = leave the replica's floor untouched. Unconditional, same
  // ABI rule as every Context field.
  float replica_min_score_;
  // IN (issue #886 locality): the node id holding a raw node-local copy of
  // this blob, registered ATOMICALLY with the put under the blob's write
  // token — the owner invalidates every OTHER registered copy and then
  // records this one, so a writer's own fresh local copy survives its own
  // put and dies on the next foreign put. kNoOriginNode = none.
  clio::run::u64 origin_node_;
  static constexpr clio::run::u64 kNoOriginNode = ~0ULL;
  // OUT (issue #894 coherence): the blob's content version at the moment a
  // GetBlob served it (the owner's last_modified_ tick). A reader that
  // populates a node-local copy from the fetched bytes registers it with
  // this as the EXPECTED version; the owner rejects the registration if the
  // content moved on in between — closing the fetch->populate->register
  // window that otherwise leaves a permanently stale registered copy when
  // a racing put's invalidation snapshot ran before the registration.
  clio::run::u64 version_;

  // ---- Compression / tracing controls and stats -------------------------
  // UNCONDITIONAL by design (issue #886 unified API): these fields exist in
  // EVERY build so Context — and with it every Put/Get task — has exactly
  // ONE layout and ONE wire format across core, replication, compressor,
  // clients and tools, regardless of CTP_ENABLE_COMPRESS. That flag gates
  // codec CODE (the compression factory, the compressor module), never
  // structure: a layout that depends on a compile flag is a standing
  // ABI-skew hazard (two of these bit this tree already — see the
  // transform_flags_ note above and blob_transform.h). A build without
  // codecs simply carries zeroed fields.
  // IN (GetBlob): create the blob's metadata if it does not exist, and
  // return success with the caller's buffer untouched. Lets a reader treat a
  // never-written page as empty without the caller having to distinguish
  // "missing" from "read failed" itself.
  bool create_on_get_;

  /**
   * Per-operation flags. One u32 of bits rather than a boolean per feature,
   * which is how Context grew four of those already.
   *
   * kBlobNameRawInt32 -- blob_name_ holds a 32-bit page number as raw bytes,
   *   not digits; the runtime renders it decimal. Lets a GPU caller name a
   *   page without formatting a string in a kernel.
   * kGenerational -- this operation is generational; see generation_.
   */
  clio::run::u32 op_flags_;
  static constexpr clio::run::u32 kBlobNameRawInt32 = 1u << 0;
  static constexpr clio::run::u32 kGenerational = 1u << 1;
  /** kNoFault -- suppress tag fault-handler dispatch for THIS operation.
   *  Set by a fault handler on every core op it issues while resolving a
   *  fault, or the handler's own materialising get/put would re-fault and
   *  recurse forever. */
  static constexpr clio::run::u32 kNoFault = 1u << 2;
  /** kPutIfAbsent -- conditional PutBlob: fail with kPutExistsRc if the blob
   *  already exists (a put completed on it, or it holds data). Decided at the
   *  owner under the blob's write token, so of two racing conditional puts
   *  exactly one wins. Primary puts only (replica_ == 0); ignored by
   *  MultiPutBlob. */
  static constexpr clio::run::u32 kPutIfAbsent = 1u << 3;
  /** kPutIfVersion -- compare-and-swap PutBlob: apply only if the blob's
   *  current version equals version_ (an absent blob is version 0), else
   *  fail with kPutVersionMismatchRc. On success version_ returns the new
   *  version, so a caller can chain. Versions come from GetBlob (version_)
   *  or a previous put. Same scope as kPutIfAbsent. */
  static constexpr clio::run::u32 kPutIfVersion = 1u << 4;
  /** kShadowCopy -- this put writes a SHADOW copy of a blob another
   *  container owns (replication remote_copies, or a failover write while
   *  the owner is down). Shadows are left out of blob listings, queries and
   *  tag sizes, so a blob is never counted twice. */
  static constexpr clio::run::u32 kShadowCopy = 1u << 5;
  /** kMetaBlob -- the blob holds the tag's own metadata (e.g. clio-fs
   *  inode records), not its content: the put does not stamp the tag's
   *  modify/change times. Size accounting is unchanged. */
  static constexpr clio::run::u32 kMetaBlob = 1u << 6;
  /** kHandoffPush -- a stand-in handing a blob changed during an outage
   *  back to its returning owner. The owner applies it while it still
   *  holds back client traffic until its hand-back pull is done (#1154). */
  static constexpr clio::run::u32 kHandoffPush = 1u << 7;
  /** kStandInRead -- set by the routing node when it sent this GetBlob to
   *  a stand-in because it holds the owner dead. A stand-in that misses
   *  such a read answers kBlobOwnerDownRc even if it still sees the owner
   *  alive: its liveness view can lag the router's, and "not found" there
   *  reads as a hole -- zeros returned for data held by the dead owner. */
  static constexpr clio::run::u32 kStandInRead = 1u << 8;
  /** kNoCow -- skip the copy-on-write hook for THIS write. Set by the
   *  checkpoint handler on the puts that materialise a copy: they are the
   *  copy's own bytes, not a mutation of a source, and running the hook on
   *  them would recurse into the copy's own copies. */
  static constexpr clio::run::u32 kNoCow = 1u << 9;
  /** kKeepScore -- a put of an EXISTING blob keeps the blob's score; the put's score applies only to a new blob.
   *  For writers that rewrite bytes they did not place, such as a page cache writing a frame back: the rewrite
   *  lands where the blob already is, so recording the writer's default score would describe a placement that did
   *  not happen -- and a later ReorganizeBlob to that score would see no difference and leave the blob where it
   *  is (a page promoted to a fast tier, then written back, could never be demoted). */
  static constexpr clio::run::u32 kKeepScore = 1u << 10;
  /** kBypassShmCache -- keep THIS put or get out of the shm cache segment.
   *  The client skips the segment and sends a task; the shm cache treats any
   *  op flag as a non-plain operation, so it drains the blob's buffered
   *  ranges, drops its copy and forwards the operation down the chain, and
   *  the data is not held twice. Other layers ignore the bit. */
  static constexpr clio::run::u32 kBypassShmCache = 1u << 11;

  /**
   * Fault-handler parameters (checkpointing / lazy copy). When the core
   * faults a missing blob to a tag's registered fault pool, it copies the
   * tag's stored fault_params_ here so the handler learns its resolution
   * context (for the checkpoint chimod: the SOURCE tag name) without a
   * second metadata round trip. A fixed POD array, not a string: Context
   * must keep ONE layout, and its serialize() is an address-range copy, so
   * a field placed between the first and last ranged members rides the
   * existing wire format automatically.
   */
  static constexpr clio::run::u32 kFaultParamsSize = 64;
  char fault_params_[kFaultParamsSize];

  /**
   * GENERATIONAL PUT/GET (readiness, not recency).
   *
   * A caller-chosen constant, not a clock: `version_` above is the owner's
   * last_modified_ tick reported OUT of a get, which answers "did this
   * change?" but cannot answer "is the data I am waiting for here yet?".
   *
   * PUT stamps the blob with generation_ (monotonically -- a late-arriving
   * older generation never lowers it).
   *
   * GET names the generation it needs and IS NOT SERVED UNTIL THE BLOB HAS
   * REACHED IT. That is the point: a reader that runs ahead of its writer
   * waits instead of being handed whatever exists, which with
   * create_on_get_ would be a zero-filled blob that reads as success.
   *
   * Both are inert unless kGenerational is set in op_flags_, so every
   * existing caller is unaffected.
   */
  clio::run::u64 generation_;

  /**
   * When these bytes were written (steady clock, ns), set by a write-back
   * cache that flushes them later; 0: now. The replication layer needs it to
   * order them against changes made on a stand-in meanwhile (#1592). Means
   * nothing to another node, so it is not serialized.
   */
  clio::run::u64 written_at_ns_;

  int dynamic_compress_;  // kCompressSkip / kCompressStatic / kCompressDynamic
  int compress_lib_;      // The compression library to apply (0-10)
  int compress_preset_;   // Compression preset: 1=FAST, 2=BALANCED, 3=BEST
                          // (default=2)
  clio::run::u32 target_psnr_;  // The acceptable PSNR for lossy compression (0 means
                          // infinity)
  int psnr_chance_;       // The chance PSNR will be validated (default 100%)
  bool max_performance_;  // Compression objective (performance vs ratio)

  int consumer_node_;   // The node where consumer will access data (-1 for
                        // unknown)
  int data_type_;       // The type of data (e.g., float, char, int, double)
  bool trace_;          // Enable tracing for this operation
  clio::run::u64 trace_key_;  // Unique trace ID for this Put operation
  int trace_node_;      // Node ID where trace was initiated
                        //
  // Dynamic statistics (populated after compression)
  clio::run::u64 actual_original_size_;    // Original data size in bytes
  clio::run::u64 actual_compressed_size_;  // Actual size after compression in bytes
  double actual_compression_ratio_;  // Actual compression ratio
                                     // (original/compressed)
  double actual_compress_time_ms_;   // Actual compression time in milliseconds
  double actual_psnr_db_;  // Actual PSNR for lossy compression (0 if lossless)

  CTP_CROSS_FUN Context()
      : persistence_target_(-1),
        min_persistence_level_(0),
        preallocate_(0),
        emulate_(false),
        emulated_time_ns_(0),
        transform_flags_(kBlobTransformNone),
        replica_(0),
        replica_flags_(0),
        replica_min_score_(-1.0f),
        origin_node_(kNoOriginNode),
        version_(0),
        create_on_get_(false),
        op_flags_(0),
        fault_params_{},
        generation_(0),
        written_at_ns_(0),
        dynamic_compress_(0),
        compress_lib_(0),
        compress_preset_(2),
        target_psnr_(0),
        psnr_chance_(100),
        max_performance_(false),
        consumer_node_(-1),
        data_type_(0),
        trace_(false),
        trace_key_(0),
        trace_node_(-1),
        actual_original_size_(0),
        actual_compressed_size_(0),
        actual_compression_ratio_(1.0),
        actual_compress_time_ms_(0.0),
        actual_psnr_db_(0.0) {
  }

  /**
   * Merge a REPLICA's OUT state into this (origin) Context. Issue #915.
   *
   * Context is INOUT on every Put/Get task, so a task's AggregateOut may not
   * simply assign it: the IN half (persistence targets, emulate_, replica_,
   * origin_node_, the compression controls) belongs to the CALLER and has to
   * survive the gather untouched. Only the fields the RUNTIME writes are
   * merged here, with reductions chosen so that a single-replica gather --
   * which is what almost every route does -- lands on exactly the replica's
   * values, the same result the old whole-task copy produced.
   */
  CTP_CROSS_FUN void AggregateOut(const Context &replica) {
    // Modeled I/O time and compression cost are per-replica WORK: they sum.
    emulated_time_ns_ += replica.emulated_time_ns_;
    actual_original_size_ += replica.actual_original_size_;
    actual_compressed_size_ += replica.actual_compressed_size_;
    actual_compress_time_ms_ += replica.actual_compress_time_ms_;
    // transform_flags_ is a bit set describing the STORED bytes; every replica
    // that transformed its share contributes its bits.
    transform_flags_ |= replica.transform_flags_;
    // Coherence version (#894): newest wins. A stale replica must never roll
    // the origin's view of the content backwards.
    if (replica.version_ > version_) {
      version_ = replica.version_;
    }
    // origin_node_ is INOUT, not IN. The caller sets it to "I hold a local
    // copy at node N, please register it"; the OWNER answers by either leaving
    // it (registration accepted) or CLEARING it to kNoOriginNode (refused --
    // the blob pre-existed beyond this put, so the speculative copy is only a
    // prefix). The cache chimod reads that answer back:
    //
    //   if (wrote_local && (rc != 0 || out_ctx.origin_node_ == kNoOriginNode))
    //       -> DelBlob the speculative local copy
    //
    // Treating it as pure IN kept the caller's value and silently swallowed
    // the refusal, so the cache kept a copy the owner told it to drop and
    // served STALE bytes on the next round -- the coherence suite read
    // 'w1r0' where it expected 'w1r1'. A refusal from any replica must win;
    // when nobody refuses the caller's value survives untouched, which is what
    // the removed whole-task Copy() did for a single-replica gather.
    if (replica.origin_node_ == kNoOriginNode) {
      origin_node_ = kNoOriginNode;
    }
    // PSNR is a quality bound, not a total: keep the WORST (lowest) figure any
    // replica reported. 0 means "lossless / not measured", hence the guard.
    if (replica.actual_psnr_db_ > 0.0 &&
        (actual_psnr_db_ == 0.0 || replica.actual_psnr_db_ < actual_psnr_db_)) {
      actual_psnr_db_ = replica.actual_psnr_db_;
    }
    // Derive the ratio from the merged totals so it stays consistent with
    // them. It defaults to 1.0, so a first-non-zero rule could not work.
    if (actual_compressed_size_ > 0) {
      actual_compression_ratio_ =
          static_cast<double>(actual_original_size_) /
          static_cast<double>(actual_compressed_size_);
    }
  }

  template <class Archive>
  CTP_CROSS_FUN void serialize(Archive &ar) {
    // ONE unconditional range = ONE wire format in every build (see the
    // field-block comment above).
    ar.range(persistence_target_, min_persistence_level_, preallocate_,
             emulate_, emulated_time_ns_, transform_flags_, replica_,
             replica_flags_, replica_min_score_, origin_node_, version_,
             dynamic_compress_,
             compress_lib_,
             compress_preset_, target_psnr_, psnr_chance_, max_performance_,
             consumer_node_, data_type_, trace_, trace_key_, trace_node_,
             actual_original_size_, actual_compressed_size_,
             actual_compression_ratio_, actual_compress_time_ms_,
             actual_psnr_db_,
             // A FIELD NOT LISTED HERE DOES NOT CROSS THE WIRE. These three
             // were set on the task and then silently dropped on the first
             // remote hop, so every behaviour they select was local-only:
             // a generational get forwarded to the blob's owner arrived as
             // an ordinary one and was served immediately with stale bytes,
             // while the same call on the owning node worked perfectly.
             create_on_get_, op_flags_, generation_);
  }

  CTP_CROSS_FUN static Context Preallocate(clio::run::u64 size) {
    Context ctx;
    ctx.preallocate_ = size;
    return ctx;
  }

  /** Convenience: a context with I/O emulation enabled (issue #747). */
  CTP_CROSS_FUN static Context Emulate() {
    Context ctx;
    ctx.emulate_ = true;
    return ctx;
  }
};

/**
 * CTE Operation types for telemetry
 */
enum class CteOp : clio::run::u32 {
  kPutBlob = 0,
  kGetBlob = 1,
  kDelBlob = 2,
  kGetOrCreateTag = 3,
  kDelTag = 4,
  kGetTagSize = 5
};

/**
 * PutBlobTask::flags_ bits.
 *
 * By default PutBlob is a partial modify: it writes [offset, offset+size),
 * growing the blob if needed, and NEVER shrinks/clears it (POSIX write
 * semantics). kCtePutReplace opts into wholesale replacement: the blob is
 * resized to exactly offset+size (shrinking if needed) before the write, so a
 * smaller put truly replaces a larger blob. Both the replace path and the
 * explicit TruncateBlob op share Runtime::ResizeBlob.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutReplace = 0x1u;

/**
 * PodMultiGetBlob hint: this batch is a PREFETCH — its completion latency is
 * off the caller's critical path. The handler dispatches such batches across
 * workers instead of servicing them inline, so a concurrent DEMAND fault
 * (which IS latency-critical) never queues behind them. Stripped before the
 * flag word is forwarded to the per-blob subtasks.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePrefetchHint = 0x80000000u;

/**
 * PutBlob hint, shm cache only: the caller guarantees that no copy of this
 * blob exists anywhere -- not below the cache, not on another node -- and
 * that no other put of it has started. The cache may then answer every read
 * of the blob from its own bytes (zeros where nothing was written) instead
 * of asking the chain (#1550). A put that takes the task path has the hint
 * stripped first, so the core never sees it.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutNewBlob = 0x40000000u;

/**
 * kCtePutDroppable: this blob's bytes are EXPENDABLE -- a cache copy of data
 * that is authoritative elsewhere, which the tier may discard at any time.
 *
 * Only the writer can know this, so only the writer may say it. Two effects,
 * and both are needed for the guarantee to hold: the put may trigger eviction
 * when placement fails, and the blob becomes eligible to BE evicted by such a
 * put. Without the flag a put neither evicts nor is evicted.
 *
 * Droppability is decided at creation and never changes. Eviction selects
 * candidates from a scan and deletes them afterwards, so a blob that changed
 * sides in between would be deleted on an answer that is no longer true. A put
 * WITHOUT the flag to a blob that has it is therefore refused with
 * kCteDroppabilityConflictRc: a cache copy and authoritative data claiming one
 * name is a collision worth surfacing. The reverse is allowed and leaves the
 * blob authoritative.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutDroppable = 0x2u;

/**
 * kCtePutAppend: write the put's bytes at the blob's CURRENT end, like a
 * journal append, without the caller knowing the size.
 *
 * The task's offset_ input is IGNORED. Under the blob's write token the put
 * writes its size_ bytes at the blob's logical size as it stands then (0 for a
 * blob the put creates). Concurrent appenders are ordered by write-token
 * acquisition, first come first served, and nothing more. An append never
 * shrinks the blob and never zero-fills: it is exactly a modify of
 * [old_size, old_size + size).
 *
 * Output: the offset the bytes landed at is written back into the task's
 * offset_ field, which is serialized OUT (PutBlobTask and PodPutBlobTask).
 * Read it after Wait() as task->offset_. The landed offset is only valid when
 * the return code is 0.
 *
 * Not supported, rejected with kCtePutAppendInvalidRc:
 *  - combined with kCtePutReplace (an append cannot also replace);
 *  - on a replica-targeted put (Context::replica_ != 0);
 *  - on a vectored put (non-empty segments_).
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutAppend = 0x4u;

/**
 * kCtePutInPlace, only with kCtePutReplace: overwrite the blob's old bytes
 * where they are, instead of writing fresh extents and freeing the old ones
 * after the new layout is logged (#1619).
 *
 * A crash during the put, or one that loses its record, can leave the blob
 * unreadable. Only a writer that never needs the old bytes again may set it:
 * one that keeps another complete copy and syncs this one before using it, or
 * that has not told anyone about this blob yet. In return a replace that does
 * not grow the blob needs no free space, so it works on a full store.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutInPlace = 0x8u;

/**
 * kCtePutReserve: when no space is left, this put may use the reserve that a
 * full store keeps (core_reserve.cc). Only for a write that lets its caller
 * free at least as much soon after: nothing else refills the reserve.
 * The last quarter of it stays out of reach without kCtePutReserveLast.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutReserve = 0x10u;

/**
 * kCtePutReserveLast, with kCtePutReserve: the put may use all of the reserve.
 * For the write that has to succeed before anything can be freed (a log's
 * commit record), so that the writer's other puts cannot take its space.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCtePutReserveLast = 0x20u;

/**
 * PutBlob refused: the blob is an expendable cache copy (kCtePutDroppable) and
 * this put would take ownership of bytes the tier may discard.
 */
GLOBAL_CROSS_CONST clio::run::u32 kCteDroppabilityConflictRc = 14;
/** Create return code: `durability` is neither "volatile" nor
 *  "persistent". */
GLOBAL_CROSS_CONST clio::run::u32 kCteInvalidDurabilityRc = 15;
/** RegisterTarget / SetDurability return code: a volatile bdev cannot back a
 *  persistent core (the registration or the mode change is refused). */
GLOBAL_CROSS_CONST clio::run::u32 kCteVolatileTargetRc = 16;
/** Create return code: a restart found metadata (a WAL shard) written by a
 *  newer build in a format this one cannot read; the pool is not created
 *  rather than started without that metadata. */
GLOBAL_CROSS_CONST clio::run::u32 kCteNewerFormatRc = 40;

/**
 * GetOrCreateTag task - Get or create a tag for blob grouping
 * Template parameter allows different CreateParams types
 */
template <typename CreateParamsT = CreateParams>
struct GetOrCreateTagTask : public clio::run::Task {
  IN clio::run::priv::string tag_name_;  // Tag name (required)
  INOUT TagId tag_id_;  // Tag unique ID (default null, output on creation)
  // Optional FAULT HANDLER registration (checkpointing / lazy copy): a pool
  // that resolves gets/puts of blobs this tag does not hold yet, plus the
  // opaque params handed to it in Context::fault_params_. The name is kept
  // for listing/debugging; the id is what dispatch uses (the caller knows
  // it -- fault pools are well-known chimods it created).
  IN clio::run::PoolId fault_pool_id_;
  IN clio::run::priv::string fault_pool_name_;
  IN clio::run::priv::string fault_params_;
  // Fused metadata (one round trip instead of three for callers like the
  // clio-fs Open, which needed existence + id + size):
  OUT clio::run::u32 created_;    // 1 = this call created the tag
  OUT clio::run::u64 tag_size_;   // total bytes (0 for a fresh tag)

  // SHM constructor
  CTP_CROSS_FUN GetOrCreateTagTask()
      : clio::run::Task(), tag_name_(CLIO_PRIV_ALLOC), tag_id_(TagId::GetNull()),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC), fault_params_(CLIO_PRIV_ALLOC),
        created_(0), tag_size_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetOrCreateTagTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const std::string &tag_name,
      const TagId &tag_id = TagId::GetNull())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetOrCreateTag),
        tag_name_(CLIO_PRIV_ALLOC, tag_name),
        tag_id_(tag_id),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC), fault_params_(CLIO_PRIV_ALLOC),
        created_(0), tag_size_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetOrCreateTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_name_, tag_id_, fault_pool_id_, fault_pool_name_, fault_params_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_id_, created_, tag_size_);
  }

  /**
   * Copy from another GetOrCreateTagTask
   */
  void Copy(const ctp::ipc::FullPtr<GetOrCreateTagTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_name_ = other->tag_name_;
    tag_id_ = other->tag_id_;
    fault_pool_id_ = other->fault_pool_id_;
    fault_pool_name_ = other->fault_pool_name_;
    fault_params_ = other->fault_params_;
    created_ = other->created_;
    tag_size_ = other->tag_size_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetOrCreateTagTask>();
    // tag_id_ is INOUT and every replica resolves the SAME tag, so the first
    // non-null id wins. created_ is a one-shot flag (the tag is created once,
    // by one node). tag_size_ lives on the owning shard, the only replica that
    // answers non-zero.
    if (tag_id_.IsNull()) {
      tag_id_ = replica->tag_id_;
    }
    if (replica->created_) {
      created_ = replica->created_;
    }
    if (replica->tag_size_ > tag_size_) {
      tag_size_ = replica->tag_size_;
    }
  }
};

/**
 * PutBlob task - Store a blob with optional compression context
 */
/**
 * One region of a vectored PutBlob/GetBlob (issue #820).
 *
 * A vectored task carries N of these instead of a single (offset, size, data)
 * triple, so the runtime can acquire the blob's #680 write token ONCE and apply
 * every region in one pass. Each segment keeps its OWN buffer, which is what
 * lets the worker's batching layer merge N independent tasks without gathering
 * their payloads into one contiguous allocation — the members' buffers become
 * the segments directly.
 *
 * The buffer is a shared-memory pointer, so segments are valid to any process
 * on THIS node. A vectored task is therefore node-local in v1 (the batching
 * layer only ever builds them for tasks that already routed ExecHere); a
 * cross-node vectored submit would need one bulk transfer per segment and is
 * not supported yet.
 */
struct BlobSegment {
  clio::run::u64 blob_off_;  // offset of this region within the blob
  clio::run::u64 size_;      // bytes in this region
  ctp::ipc::ShmPtr<> data_;  // this region's own buffer (src for put, dst for get)

  CTP_CROSS_FUN BlobSegment()
      : blob_off_(0), size_(0), data_(ctp::ipc::ShmPtr<>::GetNull()) {}
  CTP_CROSS_FUN BlobSegment(clio::run::u64 blob_off, clio::run::u64 size,
                            ctp::ipc::ShmPtr<> data)
      : blob_off_(blob_off), size_(size), data_(data) {}

  template <typename Archive>
  CTP_CROSS_FUN void serialize(Archive &ar) {
    ar(blob_off_, size_, data_);
  }
};


/**
 * A blob name as the runtime should see it.
 *
 * Context::kBlobNameRawInt32 means the name field holds a 32-bit page number
 * as raw bytes rather than digits, so a GPU caller need not format a string
 * inside a kernel. Every task exposes GetBlobName(), so call sites get the
 * decoding for free instead of each one remembering to check the flag.
 */
template <typename NameT>
CTP_CROSS_FUN std::string DecodeBlobName(const NameT &name,
                                         const Context &ctx) {
  // c_str()/size(), not str(): the name is priv::string on some tasks and a
  // fixed_string on the batched records, and only the former has str().
  const char *p = name.c_str();
  const size_t len = name.size();
  if ((ctx.op_flags_ & Context::kBlobNameRawInt32) == 0) {
    return std::string(p, len);
  }
  clio::run::u32 v = 0;
  memcpy(&v, p, len < sizeof(v) ? len : sizeof(v));
  return std::to_string(v);
}

struct PutBlobTask : public clio::run::Task {
  IN TagId tag_id_;                    // Tag ID for blob grouping
  INOUT clio::run::priv::string blob_name_;  // Blob name (required)

  /** This task's blob name, decoded (see DecodeBlobName). */
  CTP_CROSS_FUN std::string GetBlobName() const {
    return DecodeBlobName(blob_name_, context_);
  }

  /** Render the name decimal IN PLACE and clear the flag. A pool that
   *  decodes and then forwards must do this: otherwise the child carries a
   *  decimal name with the raw-int flag still set, and the next pool decodes
   *  it a second time. */
  CTP_CROSS_FUN void NormalizeBlobName() {
    if ((context_.op_flags_ & Context::kBlobNameRawInt32) == 0) return;
    const std::string dec = GetBlobName();
    // CLEAR ONLY THE NAME BIT. op_flags_ carries the generational flag too,
    // and wiping the whole field here silently un-generationalised EVERY task
    // that used a raw-int32 blob name -- which is every gpu_vector task.
    context_.op_flags_ &= ~Context::kBlobNameRawInt32;
    blob_name_ = dec.c_str();
  }
  // Offset within blob. IN for ordinary puts. For kCtePutAppend it is ignored
  // on input and OUT on completion: the offset the bytes landed at.
  INOUT clio::run::u64 offset_;
  IN clio::run::u64 size_;                   // Size of blob data
  IN ctp::ipc::ShmPtr<> blob_data_;        // Blob data (shared memory pointer)
  /**
   * Vectored regions (issue #820). EMPTY is the normal single-region case, in
   * which (offset_, size_, blob_data_) above are authoritative — every existing
   * caller and both emplace constructors leave this empty, so nothing changes
   * for them. When non-empty this task is VECTORED: the regions below are
   * authoritative and offset_/size_/blob_data_ are ignored.
   *
   * Segments are applied in LIST ORDER, so two segments covering the same bytes
   * resolve last-writer-wins — which is the ordering guarantee the #680 token
   * race does not provide when the same writes arrive as separate tasks.
   */
  IN clio::run::priv::vector<BlobSegment> segments_;

  /** Compile-time capability: this task type carries `segments_`. The GPU POD
   *  variant (PodPutBlobTask) sets this false and stays a plain POD — vectored
   *  puts are a host-side batching feature and the device path never needs
   *  them. PutBlobImpl is templated over both, so it guards with
   *  `if constexpr (TaskT::kSupportsVectored)`. */
  static constexpr bool kSupportsVectored = true;
  IN float score_;         // Score for placement: -1.0=unknown (use defaults),
                           // 0.0-1.0=explicit
  INOUT Context context_;  // Context for compression control and statistics
  IN clio::run::u32 flags_;      // Operation flags
  /**
   * Optional page index appended to blob_name_ at handler time as
   * "_pi<gpu_page_idx_>" so each cache page in a gpu_vector::Vector
   * resolves to its own blob. Sentinel kNoPageIdx (~0u) disables the
   * suffix (default for non-GPU clients). Mutated from device kernels
   * (FlushPage / FaultPage) which can't safely rebuild a clio::run::priv::
   * string at flush time, so the suffix is composed runtime-side.
   */
  static constexpr clio::run::u32 kNoPageIdx = ~static_cast<clio::run::u32>(0);
  IN clio::run::u32 gpu_page_idx_;

  // Submit-side timestamp (steady_clock nanoseconds), stamped by the
  // CTE client just before Send so the receiving daemon can compute
  // end-to-end submit→recv latency. 0 means "not stamped" and the
  // receiver-side accumulator ignores those tasks. Cross-node clocks
  // need ntp synchronization; on the same cluster that's usually
  // within a few hundred μs which is fine for ms-resolution diagnostics.
  IN clio::run::u64 submit_ts_ns_;

  // SHM constructor
  // Default score -1.0f means "unknown" - runtime will use 1.0 for new blobs
  // or preserve existing score for modifications
  CTP_CROSS_FUN PutBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        offset_(0),
        size_(0),
        blob_data_(ctp::ipc::ShmPtr<>::GetNull()),
        segments_(CLIO_PRIV_ALLOC),
        score_(-1.0f),
        context_(),
        flags_(0),
        gpu_page_idx_(kNoPageIdx),
        submit_ts_ns_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit PutBlobTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id,
                                      const std::string &blob_name,
                                      clio::run::u64 offset, clio::run::u64 size,
                                      ctp::ipc::ShmPtr<> blob_data, float score,
                                      const Context &context, clio::run::u32 flags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kPutBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        offset_(offset),
        size_(size),
        blob_data_(blob_data),
        segments_(CLIO_PRIV_ALLOC),
        score_(score),
        context_(context),
        flags_(flags),
        gpu_page_idx_(kNoPageIdx),
        submit_ts_ns_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kPutBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  // GPU-compatible emplace constructor (const char* instead of std::string)
  CTP_CROSS_FUN explicit PutBlobTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id,
                                      const char *blob_name, clio::run::u64 offset,
                                      clio::run::u64 size, ctp::ipc::ShmPtr<> blob_data,
                                      float score, const Context &context,
                                      clio::run::u32 flags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kPutBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        offset_(offset),
        size_(size),
        blob_data_(blob_data),
        segments_(CLIO_PRIV_ALLOC),
        score_(score),
        context_(context),
        flags_(flags),
        gpu_page_idx_(kNoPageIdx),
        submit_ts_ns_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kPutBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Destructor — frees blob_data_ when this task owns the buffer.
   *
   * The destructor runs for every PutBlobTask, but TASK_DATA_OWNER is
   * only set on the receiver side when LoadTaskArchive::bulk had to copy
   * a ZMQ-owned BULK_XFER input into a fresh CHI buffer (zmq zero-copy
   * recv on the client TCP/IPC path — IpcCpu2CpuZmq::RuntimeRecv, or the
   * cross-node admin RecvIn path). The original libzmq buffer is freed
   * separately via ClearRecvHandles right after AllocLoadTask; this frees
   * the owned copy when the task is destroyed.
   *
   * Client-side PutBlobTask (created by an emplace constructor) calls
   * task_flags_.Clear() so the flag is off and the destructor leaves the
   * client's blob_data_ alone (the client allocated it and frees it
   * itself after task.Wait()). The SHM zero-copy recv path also leaves
   * the flag clear (no copy was made). Without this destructor every
   * inbound ZMQ BULK_XFER PutBlob leaked one io_size allocation.
   */
  CTP_CROSS_FUN ~PutBlobTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !blob_data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(blob_data_.template Cast<char>());
      }
    }
#endif
  }

  /**
   * Serialize IN and INOUT parameters.
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    ar.PushPod(blob_name_.UsingSso());
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, offset_, size_, blob_data_,
       score_, context_, flags_, gpu_page_idx_, submit_ts_ns_, segments_);
    ar.PopPod();
    // Emulated puts (issue #747) never write the payload, so don't ship it
    // over the wire either — the whole point is to not pay for the I/O.
    // context_ is (de)serialized above, so both the save and load sides
    // agree on whether the bulk follows.
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_XFER);
    }
  }

  /**
   * Serialize OUT and INOUT parameters.
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    ar.PushPod(blob_name_.UsingSso());
    Task::SerializeOut(ar);
    // Only INOUT fields travel back on the OUT path. The IN-only fields —
    // crucially blob_data_ — must NOT be serialized here: blob_data_ is the
    // CLIENT's SHM buffer pointer, but the receiver runs with its own
    // (daemon-allocated) buffer. Echoing the receiver's blob_data_ back would
    // clobber the origin task's blob_data_ during AggregateOut, so a later
    // FreeBuffer(task->blob_data_) frees a foreign/already-freed buffer and
    // corrupts the allocator — observed as a hang in CAE assimilators under
    // CLIO_FORCE_NET (issue #500).
    // offset_ travels back as well: it is the landed offset of a kCtePutAppend
    // put. It is a plain integer, so echoing its input value is harmless.
    ar(offset_, blob_name_, context_);
    ar.PopPod();
  }

  /**
   * Copy from another PutBlobTask
   */
  void Copy(const ctp::ipc::FullPtr<PutBlobTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    offset_ = other->offset_;
    size_ = other->size_;
    blob_data_ = other->blob_data_;
    segments_ = other->segments_;
    score_ = other->score_;
    context_ = other->context_;
    flags_ = other->flags_;
    gpu_page_idx_ = other->gpu_page_idx_;
    submit_ts_ns_ = other->submit_ts_ns_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<PutBlobTask>();
    // blob_name_ is INOUT only because the wire protocol echoes it; the server
    // never modifies it, so the origin's copy is already correct. Do NOT assign
    // it: it is the CLIENT's shm string, and taking the replica's would free
    // the client's buffer through the runtime's allocator (the #500 class of
    // corruption). context_ is the only field carrying real OUT state, plus
    // the landed offset of a kCtePutAppend put (a plain integer, safe to copy).
    context_.AggregateOut(replica->context_);
    offset_ = replica->offset_;
  }
};

/**
 * GetBlob task - Retrieve a blob (unimplemented for now)
 */
struct GetBlobTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;  // Blob name (required)

  /** This task's blob name, decoded (see DecodeBlobName). */
  CTP_CROSS_FUN std::string GetBlobName() const {
    return DecodeBlobName(blob_name_, context_);
  }

  /** Render the name decimal IN PLACE and clear the flag. A pool that
   *  decodes and then forwards must do this: otherwise the child carries a
   *  decimal name with the raw-int flag still set, and the next pool decodes
   *  it a second time. */
  CTP_CROSS_FUN void NormalizeBlobName() {
    if ((context_.op_flags_ & Context::kBlobNameRawInt32) == 0) return;
    const std::string dec = GetBlobName();
    // CLEAR ONLY THE NAME BIT. op_flags_ carries the generational flag too,
    // and wiping the whole field here silently un-generationalised EVERY task
    // that used a raw-int32 blob name -- which is every gpu_vector task.
    context_.op_flags_ &= ~Context::kBlobNameRawInt32;
    blob_name_ = dec.c_str();
  }
  IN clio::run::u64 offset_;              // Offset within blob
  IN clio::run::u64 size_;                // Size of data to retrieve
  IN clio::run::u32 flags_;               // Operation flags
  IN ctp::ipc::ShmPtr<>
      blob_data_;  // Input buffer for blob data (shared memory pointer)
  /**
   * Vectored regions (issue #820). EMPTY is the ordinary single-region case;
   * non-empty makes this a vectored read, where each region is read straight
   * into ITS OWN buffer. That is what lets the batching layer merge N reads of
   * one blob without a post-hoc scatter copy: each member's destination buffer
   * is a segment, so the runtime fills it directly.
   *
   * All segments are served from ONE block-layout snapshot, so a vectored read
   * sees a single consistent view of the blob rather than N independent ones.
   */
  IN clio::run::priv::vector<BlobSegment> segments_;
  /** @copydoc PutBlobTask::kSupportsVectored */
  static constexpr bool kSupportsVectored = true;
  /**
   * Optional page index appended to blob_name_ at handler time as
   * "_pi<gpu_page_idx_>". See PutBlobTask::gpu_page_idx_ for rationale.
   */
  static constexpr clio::run::u32 kNoPageIdx = ~static_cast<clio::run::u32>(0);
  IN clio::run::u32 gpu_page_idx_;
  INOUT Context context_;  // Emulation control + modeled time (issue #747)

  /**
   * Private-memory destination for the client-mode fast path (issue #823).
   *
   * Both are HOST-ONLY process pointers and are deliberately NOT serialized
   * (they are absent from SerializeIn/SerializeOut) — a raw address is
   * meaningless in the daemon's address space, and adding them here does not
   * change the wire layout. They matter only on the client instance the
   * Future retains.
   *
   * When a private-memory AsyncGetBlob runs in CLIENT mode it must stage the
   * read through a shared-memory buffer (the daemon cannot reach the caller's
   * private buffer). `priv_src_` is the client-local address of that SHM
   * staging buffer (also referenced as blob_data_ in offset form) and
   * `priv_dest_` is the caller's private buffer. PostWait() copies size_ bytes
   * src→dest once the read completes; TASK_DATA_OWNER then frees the staging
   * buffer when the task is destroyed. Left null on every other path (runtime
   * mode writes straight into the private buffer via a null-allocator ShmPtr,
   * and every pre-existing caller passes SHM buffers), so PostWait() is a
   * no-op for them.
   */
  char *priv_dest_ = nullptr;  // caller's private buffer (copy target)
  char *priv_src_ = nullptr;   // client-local addr of the SHM staging buffer

  /**
   * Vectored-private scatter list (client-local, NOT serialized): when a
   * private-memory AsyncGetBlobVectored stages N segments through ONE SHM
   * buffer in client mode, PostWait() copies each staged slice out to its
   * caller-owned private destination. Heap-owned by the CLIENT task instance
   * (deleted in the destructor); the daemon's deserialized copy stays null.
   */
  struct PrivScatter {
    char *dst_;
    const char *src_;
    size_t len_;
  };
  std::vector<PrivScatter> *priv_scatter_ = nullptr;

  // SHM constructor
  CTP_CROSS_FUN GetBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        segments_(CLIO_PRIV_ALLOC),
        offset_(0),
        size_(0),
        flags_(0),
        blob_data_(ctp::ipc::ShmPtr<>::GetNull()),
        gpu_page_idx_(kNoPageIdx),
        context_() {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetBlobTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id,
                                      const std::string &blob_name,
                                      clio::run::u64 offset, clio::run::u64 size,
                                      clio::run::u32 flags, ctp::ipc::ShmPtr<> blob_data,
                                      const Context &context = Context())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        segments_(CLIO_PRIV_ALLOC),
        offset_(offset),
        size_(size),
        flags_(flags),
        blob_data_(blob_data),
        gpu_page_idx_(kNoPageIdx),
        context_(context) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Destructor — frees blob_data_ when this task owns the buffer.
   *
   * The destructor runs for every GetBlobTask, but TASK_DATA_OWNER is only
   * set on cross-node-receiver instances (admin RecvIn sets it when
   * LoadTaskArchive::bulk had to AllocateBuffer for the BULK_EXPOSE
   * input — i.e. on the remote daemon that allocated a fresh buffer to
   * receive the read response from its bdev).
   *
   * Client-side GetBlobTask (created by emplace constructor) has
   * task_flags_.Clear() so the flag is off and the destructor leaves the
   * client's blob_data_ alone (the client allocated it and will free it
   * itself after task.Wait() returns).
   *
   * Without this destructor the BULK_EXPOSE buffer on the responder side
   * leaked one 1 MiB allocation per cross-node read; at 24 PPN × 256 MiB
   * blocks the 1 GiB main shared-memory segment ran out, AllocateBuffer
   * started failing, RecvIn's deserialization silently dropped the
   * response, and the client's task.Wait() spun forever.
   */
  CTP_CROSS_FUN ~GetBlobTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !blob_data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(blob_data_.template Cast<char>());
      }
    }
    delete priv_scatter_;  // client-local vectored-private scatter list
#endif
  }

  /**
   * Post-completion hook (issue #823): deliver a client-mode private-memory
   * read into the caller's buffer. Called by Future::Wait() after the read
   * completes and before the task is reaped. A no-op unless both private
   * pointers were set (only CoreClient::AsyncGetBlob(char*)'s client-mode path
   * sets them), so it never disturbs the SHM/runtime-direct/vectored callers.
   * The staging buffer itself is freed by ~GetBlobTask via TASK_DATA_OWNER.
   */
  void PostWait() {
#if !CTP_IS_DEVICE_PASS
    if (priv_dest_ != nullptr && priv_src_ != nullptr && size_ > 0 &&
        GetReturnCode() == 0) {
      std::memcpy(priv_dest_, priv_src_, size_);
    }
    // Vectored-private (client mode): scatter each staged slice out to its
    // caller-owned destination. Null everywhere else.
    if (priv_scatter_ != nullptr && GetReturnCode() == 0) {
      for (const auto &s : *priv_scatter_) {
        if (s.dst_ != nullptr && s.src_ != nullptr && s.len_ > 0) {
          std::memcpy(s.dst_, s.src_, s.len_);
        }
      }
    }
#endif
  }

  // GPU-compatible emplace constructor (const char* instead of std::string)
  CTP_CROSS_FUN explicit GetBlobTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id,
                                      const char *blob_name, clio::run::u64 offset,
                                      clio::run::u64 size, clio::run::u32 flags,
                                      ctp::ipc::ShmPtr<> blob_data,
                                      const Context &context = Context())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        segments_(CLIO_PRIV_ALLOC),
        offset_(offset),
        size_(size),
        flags_(flags),
        blob_data_(blob_data),
        gpu_page_idx_(kNoPageIdx),
        context_(context) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters.
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    ar.PushPod(blob_name_.UsingSso());
    Task::SerializeIn(ar);
    ar(segments_);
    ar(tag_id_, blob_name_, offset_, size_, flags_, blob_data_,
       gpu_page_idx_, context_);
    ar.PopPod();
    // Emulated gets (issue #747) return no data, so the caller's buffer
    // does not need to be exposed for the response.
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_EXPOSE);
    }
  }

  /**
   * Serialize OUT and INOUT parameters.
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // context_ is INOUT: carries emulated_time_ns_ back (issue #747). An
    // emulated get read nothing, so no data bulk follows — the caller's
    // buffer is left untouched and the wire cost is metadata-only.
    ar(context_);
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_XFER);
    }
  }

  /**
   * Copy from another GetBlobTask
   */
  void Copy(const ctp::ipc::FullPtr<GetBlobTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    offset_ = other->offset_;
    size_ = other->size_;
    flags_ = other->flags_;
    blob_data_ = other->blob_data_;
    segments_ = other->segments_;
    gpu_page_idx_ = other->gpu_page_idx_;
    context_ = other->context_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetBlobTask>();
    // blob_data_ is never merged: the payload is bulk-transferred straight into
    // the ORIGIN's buffer, and the replica's ShmPtr points into a foreign
    // segment. context_ carries the OUT state (emulated time, transform flags,
    // coherence version).
    context_.AggregateOut(replica->context_);
  }
};

/**
 * ReorganizeBlob task - Change score for a single blob
 */
struct ReorganizeBlobTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID containing blob
  IN clio::run::priv::string blob_name_;  // Blob name to reorganize
  IN float new_score_;              // New score for the blob (0-1)
  IN int replica_;                  // 0 = primary; N > 0 = migrate replica N
                                    // (issue #886; REPLICA_FIXED = no-op)

  // SHM constructor
  ReorganizeBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        new_score_(0.0f),
        replica_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit ReorganizeBlobTask(const clio::run::TaskId &task_id,
                                             const clio::run::PoolId &pool_id,
                                             const clio::run::PoolQuery &pool_query,
                                             const TagId &tag_id,
                                             const std::string &blob_name,
                                             float new_score,
                                             int replica = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReorganizeBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        new_score_(new_score),
        replica_(replica) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kReorganizeBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, new_score_, replica_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // No output parameters (return_code_ handled by base class)
  }

  /**
   * Copy from another ReorganizeBlobTask
   */
  void Copy(const ctp::ipc::FullPtr<ReorganizeBlobTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    new_score_ = other->new_score_;
    replica_ = other->replica_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * EvictTask - score-driven capacity reclamation.
 *
 * Frees the lowest-score blobs that occupy a tier until a byte budget is met.
 * A "tier to evict from" is named by min_tier_score_: any registered target
 * whose target_score_ >= min_tier_score_ qualifies (so 0.0 means "any tier",
 * a high value means "only the fast/expensive tiers"). Blobs are ranked by
 * their own score_ ascending and evicted (blocks freed, metadata removed)
 * cheapest-first until bytes_ of physical capacity has been reclaimed from
 * qualifying targets, or no candidates remain.
 *
 * Broadcast op: each container evicts from its own metadata shard and reports
 * its share; AggregateOut sums bytes_evicted_/blobs_evicted_ across shards.
 */
struct EvictTask : public clio::run::Task {
  IN float min_tier_score_;   // Only evict blobs on targets with score >= this
  IN clio::run::u64 bytes_;   // Reclaim at least this many bytes from the tier
  // Non-zero: reclaim only from blobs marked kCtePutDroppable, so eviction
  // cannot destroy data somebody still owns. Set by PutBlob's make-room retry;
  // 0 for callers that ask for eviction directly.
  IN clio::run::u32 droppable_only_;
  OUT clio::run::u64 bytes_evicted_;  // Physical bytes actually reclaimed
  OUT clio::run::u64 blobs_evicted_;  // Number of blobs evicted

  // SHM constructor
  EvictTask()
      : clio::run::Task(),
        min_tier_score_(0.0f),
        bytes_(0),
        droppable_only_(0),
        bytes_evicted_(0),
        blobs_evicted_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit EvictTask(const clio::run::TaskId &task_id,
                                   const clio::run::PoolId &pool_id,
                                   const clio::run::PoolQuery &pool_query,
                                   float min_tier_score, clio::run::u64 bytes,
                                   clio::run::u32 droppable_only = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kEvict),
        min_tier_score_(min_tier_score),
        bytes_(bytes),
        droppable_only_(droppable_only),
        bytes_evicted_(0),
        blobs_evicted_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kEvict;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(min_tier_score_, bytes_, droppable_only_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(bytes_evicted_, blobs_evicted_);
  }

  void Copy(const ctp::ipc::FullPtr<EvictTask> &other) {
    Task::Copy(other.template Cast<Task>());
    min_tier_score_ = other->min_tier_score_;
    bytes_ = other->bytes_;
    // Every IN field must be copied here: this is the per-replica duplication
    // path, so an omission silently reverts to the default on remote shards.
    droppable_only_ = other->droppable_only_;
    bytes_evicted_ = other->bytes_evicted_;
    blobs_evicted_ = other->blobs_evicted_;
  }

  /**
   * Broadcast aggregation: SUM the per-shard eviction totals rather than
   * overwrite, so the client sees the tier-wide bytes/blobs reclaimed.
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<EvictTask>();
    bytes_evicted_ += other->bytes_evicted_;
    blobs_evicted_ += other->blobs_evicted_;
  }
};

/**
 * MultiPutBlobTask (issue #862) - batched multi-blob put.
 *
 * Carries up to ~64 whole-value puts to DIFFERENT blobs in ONE task: all
 * payloads live in a single staged buffer (data_), and descs_ is a
 * GlobalSerialize'd std::vector<MultiPutDesc> naming each put's tag, blob,
 * offset, size, and payload offset within data_. The handler executes each
 * put as a NESTED PutBlob call, so per-task scheduling, completion
 * signalling, and staging allocation are amortized across the batch.
 *
 * Routing uses route_tag_id_/route_blob_ (the first put) — callers are
 * single-node/local (the deferred pipeline); multi-node callers must ensure
 * every put maps to the same container.
 *
 * The destructor frees data_ when TASK_DATA_OWNER is set (client-side
 * staging ownership, same contract as PutBlobTask).
 */
/**
 * Routing blob name (route_blob_) of a MultiPutBlob that lands a write-back
 * cache's flushed ranges on their owner (cache_base). An interposer between
 * the write-back cache's flush_pool and its persistent chain must pass such
 * a batch down unchanged: absorbing it as a new write (the shm cache in data
 * mode) would send it back to the write-back cache as dirty data, forever,
 * and it would never reach persistent storage.
 */
inline constexpr const char kCacheLandBlob[] = "\x01" "cache_base.land";

struct MultiPutDesc {
  TagId tag_id_;
  std::string blob_name_;
  clio::run::u64 offset_ = 0;
  clio::run::u64 size_ = 0;
  clio::run::u64 payload_off_ = 0;
  /** Per-record put flags (kCtePutDroppable). Records needing replace or
   *  append semantics are not batched. */
  clio::run::u32 flags_ = 0;
  /** Placement score of this record's nested put, with PutBlob's meaning:
   *  -1 (default) = the blob's existing score, or 1.0 for a new blob. */
  float score_ = -1.0f;

  /** Serialize every field (the wire format of MultiPutBlobTask::descs_). */
  template <typename Ar>
  void serialize(Ar &ar) {
    ar(tag_id_, blob_name_, offset_, size_, payload_off_, flags_,
       score_);
  }
};

/**
 * Placement-score rule for the page blobs of a paged file (the filesystem
 * module's `data_score` / `data_score_head_pages` settings).
 *
 * File data is stored as fixed-size page blobs named by page index. With the
 * rule off (the default) every page is put with score -1, exactly as before
 * the rule existed. With it on, pages at or past `head_pages_` are put with
 * `data_score_`, while the first `head_pages_` pages of every file keep -1 so
 * small files and file heads stay on the fastest tier next to the metadata.
 */
struct PageScorePolicy {
  /** Score for file data pages; anything outside (0, 1] turns the rule off. */
  float data_score_ = -1.0f;
  /** Leading pages of each file that keep the default score. */
  clio::run::u32 head_pages_ = 1;

  /** @return true when data_score_ is a usable score, i.e. in (0, 1]. */
  bool Enabled() const { return data_score_ > 0.0f && data_score_ <= 1.0f; }

  /**
   * Score to pass to PutBlob for one page of a file.
   * @param page_index index of the page blob (byte offset / page size)
   * @return data_score_ for a data page under an enabled rule, else -1
   */
  float ScoreOf(clio::run::u64 page_index) const {
    return (Enabled() && page_index >= head_pages_) ? data_score_ : -1.0f;
  }
};

struct MultiPutBlobTask : public clio::run::Task {
  IN TagId route_tag_id_;                    // routing key (first put)
  IN clio::run::priv::string route_blob_;    // routing key (first put)
  IN ctp::ipc::ShmPtr<> data_;               // all payloads, one staging
  IN clio::run::u64 data_len_;
  IN clio::run::priv::string descs_;         // serialized vector<MultiPutDesc>
  /** Batch-wide put context, applied to EVERY record's nested put — a batch
   *  must be able to express everything a scalar put can (replica
   *  addressing, transform flags, persistence, score floors) or the
   *  interposition chain cannot give batches scalar-equivalent semantics
   *  (issue #886: batched puts silently bypassed the cache layer). Records
   *  needing DIFFERENT contexts belong in different batches. */
  IN Context context_;
  OUT clio::run::u32 num_ok_;
  OUT int first_rc_;                         // first nonzero put rc (0 = all ok)

  MultiPutBlobTask()
      : clio::run::Task(),
        route_blob_(CLIO_PRIV_ALLOC),
        data_len_(0),
        descs_(CLIO_PRIV_ALLOC),
        num_ok_(0),
        first_rc_(0) {}

  CTP_CROSS_FUN explicit MultiPutBlobTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &route_tag_id,
      const std::string &route_blob, ctp::ipc::ShmPtr<> data,
      clio::run::u64 data_len, const std::string &descs,
      const Context &context = Context())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kMultiPutBlob),
        route_tag_id_(route_tag_id),
        route_blob_(CLIO_PRIV_ALLOC, route_blob),
        data_(data),
        data_len_(data_len),
        descs_(CLIO_PRIV_ALLOC, descs),
        context_(context),
        num_ok_(0),
        first_rc_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kMultiPutBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  CTP_CROSS_FUN ~MultiPutBlobTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(data_.template Cast<char>());
      }
    }
#endif
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(route_tag_id_, route_blob_, data_, data_len_, descs_, context_);
    // The payload must travel with the task. The batch is routed by its
    // FIRST blob, which on a multi-node pool is often another node; shipping
    // only the staging pointer made the receiver dereference an address in
    // the SENDER's shared memory (SIGSEGV in MultiPutBatchView::Attach, the
    // node then dropped out of the cluster). Same bulk contract as PutBlob:
    // a co-located SHM hop still passes the pointer, a network hop copies
    // into a receiver-owned buffer (TASK_DATA_OWNER, freed by ~this).
    ar.bulk(data_, data_len_, BULK_XFER);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_ok_, first_rc_);
  }

  void Copy(const ctp::ipc::FullPtr<MultiPutBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    route_tag_id_ = other->route_tag_id_;
    route_blob_ = other->route_blob_;
    data_ = other->data_;
    data_len_ = other->data_len_;
    descs_ = other->descs_;
    context_ = other->context_;
    num_ok_ = other->num_ok_;
    first_rc_ = other->first_rc_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<MultiPutBlobTask>();
    num_ok_ += other->num_ok_;
    if (first_rc_ == 0) first_rc_ = other->first_rc_;
  }
};

/** One blob a MultiDelBlob deletes. */
struct MultiDelKey {
  TagId tag_id_;
  std::string blob_name_;

  template <typename Ar>
  void serialize(Ar &ar) {
    ar(tag_id_, blob_name_);
  }
};

/**
 * Delete a set of blobs in ONE task. The core splits the set by owner: the
 * blobs this container owns are deleted as one plan (each locked and
 * invalidated, then all their blocks freed with one FreeBlocks per pool);
 * every other owner's subset goes out as one MultiDelBlob, all concurrently.
 * Routed by its first key (Dynamic), like MultiPutBlob.
 */
struct MultiDelBlobTask : public clio::run::Task {
  IN TagId route_tag_id_;                  // routing key (first blob)
  IN clio::run::priv::string route_blob_;  // routing key (first blob)
  IN clio::run::priv::string keys_;        // serialized vector<MultiDelKey>
  IN clio::run::u32 del_flags_;            // kDelCacheCopyOnly, or 0
  OUT clio::run::u32 num_ok_;              // blobs deleted
  OUT int first_rc_;                       // first nonzero rc (1 = not found)

  MultiDelBlobTask()
      : clio::run::Task(),
        route_blob_(CLIO_PRIV_ALLOC),
        keys_(CLIO_PRIV_ALLOC),
        del_flags_(0),
        num_ok_(0),
        first_rc_(0) {}

  CTP_CROSS_FUN explicit MultiDelBlobTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &route_tag_id,
      const std::string &route_blob, const std::string &keys,
      clio::run::u32 del_flags = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kMultiDelBlob),
        route_tag_id_(route_tag_id),
        route_blob_(CLIO_PRIV_ALLOC, route_blob),
        keys_(CLIO_PRIV_ALLOC, keys),
        del_flags_(del_flags),
        num_ok_(0),
        first_rc_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kMultiDelBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(route_tag_id_, route_blob_, keys_, del_flags_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_ok_, first_rc_);
  }

  void Copy(const ctp::ipc::FullPtr<MultiDelBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    route_tag_id_ = other->route_tag_id_;
    route_blob_ = other->route_blob_;
    keys_ = other->keys_;
    del_flags_ = other->del_flags_;
    num_ok_ = other->num_ok_;
    first_rc_ = other->first_rc_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<MultiDelBlobTask>();
    num_ok_ += other->num_ok_;
    if (first_rc_ == 0) first_rc_ = other->first_rc_;
  }
};

/**
 * Delete a set of tags (by id) in ONE task. Like DelTag by id, each
 * container that runs it removes ITS share of every listed tag (TagInfo,
 * aliases, descendants and the blobs it holds, deleted as one plan per
 * tag); broadcast it once to delete the set cluster-wide.
 */
struct MultiDelTagTask : public clio::run::Task {
  IN clio::run::priv::string tags_;  // serialized vector<TagId>
  OUT clio::run::u32 num_ok_;        // tags this container deleted
  OUT int first_rc_;                 // first nonzero per-tag rc

  MultiDelTagTask()
      : clio::run::Task(), tags_(CLIO_PRIV_ALLOC), num_ok_(0), first_rc_(0) {}

  CTP_CROSS_FUN explicit MultiDelTagTask(const clio::run::TaskId &task_id,
                                         const clio::run::PoolId &pool_id,
                                         const clio::run::PoolQuery &pool_query,
                                         const std::string &tags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kMultiDelTag),
        tags_(CLIO_PRIV_ALLOC, tags),
        num_ok_(0),
        first_rc_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kMultiDelTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tags_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_ok_, first_rc_);
  }

  void Copy(const ctp::ipc::FullPtr<MultiDelTagTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tags_ = other->tags_;
    num_ok_ = other->num_ok_;
    first_rc_ = other->first_rc_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<MultiDelTagTask>();
    num_ok_ += other->num_ok_;
    if (first_rc_ == 0) first_rc_ = other->first_rc_;
  }
};

/**
 * Broadcast: register a copy-on-write link on this container (kCowLink).
 *
 * Sent once per lazy copy by the copy's name owner, to every container of the
 * core pool. On receipt each container records two things locally:
 *   - the copy-on-write link: before a write lands on a blob of source_tag_
 *     here, copy_tag_ must already hold that blob (materialised from the
 *     source's pre-write bytes by fault_pool_id_ / fault_params_);
 *   - the copy tag's fault handler, so a miss on the copy resolves on this
 *     container too (the blob's owner is not necessarily the name owner).
 * The receiver does only this local part and never re-broadcasts.
 *
 * source_tag_      the tag being copied (its blobs are the snapshot)
 * copy_tag_        the lazy copy
 * fault_pool_id_   pool that materialises the copy (the checkpoint chimod)
 * fault_pool_name_ name of fault_pool_id_ (kCowFaultPoolName)
 * fault_params_    source tag NAME, as the fault handler resolves it
 */
struct CowLinkTask : public clio::run::Task {
  IN TagId source_tag_;
  IN TagId copy_tag_;
  IN clio::run::PoolId fault_pool_id_;
  IN clio::run::priv::string fault_pool_name_;
  IN clio::run::priv::string fault_params_;

  // SHM constructor
  CowLinkTask()
      : clio::run::Task(),
        source_tag_(TagId::GetNull()),
        copy_tag_(TagId::GetNull()),
        fault_pool_id_(clio::run::PoolId::GetNull()),
        fault_pool_name_(CLIO_PRIV_ALLOC),
        fault_params_(CLIO_PRIV_ALLOC) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit CowLinkTask(const clio::run::TaskId &task_id,
                                     const clio::run::PoolId &pool_id,
                                     const clio::run::PoolQuery &pool_query,
                                     const TagId &source_tag,
                                     const TagId &copy_tag,
                                     const clio::run::PoolId &fault_pool_id,
                                     const std::string &fault_pool_name,
                                     const std::string &fault_params)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kCowLink),
        source_tag_(source_tag),
        copy_tag_(copy_tag),
        fault_pool_id_(fault_pool_id),
        fault_pool_name_(CLIO_PRIV_ALLOC, fault_pool_name),
        fault_params_(CLIO_PRIV_ALLOC, fault_params) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kCowLink;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(source_tag_, copy_tag_, fault_pool_id_, fault_pool_name_, fault_params_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<CowLinkTask> &other) {
    Task::Copy(other.template Cast<Task>());
    source_tag_ = other->source_tag_;
    copy_tag_ = other->copy_tag_;
    fault_pool_id_ = other->fault_pool_id_;
    fault_pool_name_ = other->fault_pool_name_;
    fault_params_ = other->fault_params_;
  }
};


// ===========================================================================
// Fully-POD, GPU-compatible blob tasks (issue #556).
//
// These mirror PutBlob/GetBlob/ReorganizeBlob but carry the blob name in an
// inline clio::run::priv::fixed_string<32> (no allocator, no SSO) instead of a
// priv::string. Every field is therefore POD and the whole task is
// bitwise-relocatable: a cudaMemcpy D<->H of the task is correct with zero
// post-copy fixup. Blob names are capped at 31 chars + NUL.
// They share the runtime handler logic with the non-POD tasks via the
// Runtime::*Impl<TaskT> member templates (same field names; both name types
// expose .str()).
// ===========================================================================

/** Inline POD blob name used by all Pod*Blob tasks. */
using PodBlobName = clio::run::priv::fixed_string<32>;

/**
 * PodPutBlob - fully-POD, GPU-compatible variant of PutBlobTask.
 */
struct PodPutBlobTask : public clio::run::Task {
  /** No `segments_`: vectored puts are a host-side batching feature and this
   *  variant must stay a plain POD for the device path (issue #820). */
  static constexpr bool kSupportsVectored = false;
  IN TagId tag_id_;
  INOUT PodBlobName blob_name_;

  /** This task's blob name, decoded (see DecodeBlobName). */
  CTP_CROSS_FUN std::string GetBlobName() const {
    return DecodeBlobName(blob_name_, context_);
  }

  /** Render the name decimal IN PLACE and clear the flag. A pool that
   *  decodes and then forwards must do this: otherwise the child carries a
   *  decimal name with the raw-int flag still set, and the next pool decodes
   *  it a second time. */
  CTP_CROSS_FUN void NormalizeBlobName() {
    if ((context_.op_flags_ & Context::kBlobNameRawInt32) == 0) return;
    const std::string dec = GetBlobName();
    // CLEAR ONLY THE NAME BIT. op_flags_ carries the generational flag too,
    // and wiping the whole field here silently un-generationalised EVERY task
    // that used a raw-int32 blob name -- which is every gpu_vector task.
    context_.op_flags_ &= ~Context::kBlobNameRawInt32;
    blob_name_ = dec.c_str();
  }
  INOUT clio::run::u64 offset_;  // IN; OUT landed offset for kCtePutAppend
  IN clio::run::u64 size_;
  IN ctp::ipc::ShmPtr<> blob_data_;
  IN float score_;
  INOUT Context context_;
  IN clio::run::u32 flags_;
  static constexpr clio::run::u32 kNoPageIdx = ~static_cast<clio::run::u32>(0);
  IN clio::run::u32 gpu_page_idx_;
  IN clio::run::u64 submit_ts_ns_;

  // SHM constructor
  CTP_CROSS_FUN PodPutBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(),
        offset_(0),
        size_(0),
        blob_data_(ctp::ipc::ShmPtr<>::GetNull()),
        score_(-1.0f),
        context_(),
        flags_(0),
        gpu_page_idx_(kNoPageIdx),
        submit_ts_ns_(0) {}

  // GPU-compatible emplace constructor (const char* blob name, no allocator)
  CTP_CROSS_FUN explicit PodPutBlobTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id,
      const char *blob_name, clio::run::u64 offset, clio::run::u64 size,
      ctp::ipc::ShmPtr<> blob_data, float score, const Context &context,
      clio::run::u32 flags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kPodPutBlob),
        tag_id_(tag_id),
        blob_name_(blob_name),
        offset_(offset),
        size_(size),
        blob_data_(blob_data),
        score_(score),
        context_(context),
        flags_(flags),
        gpu_page_idx_(kNoPageIdx),
        submit_ts_ns_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kPodPutBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

#if CTP_IS_HOST
  // std::string convenience overload (host clients).
  explicit PodPutBlobTask(const clio::run::TaskId &task_id,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query,
                          const TagId &tag_id, const std::string &blob_name,
                          clio::run::u64 offset, clio::run::u64 size,
                          ctp::ipc::ShmPtr<> blob_data, float score,
                          const Context &context, clio::run::u32 flags)
      : PodPutBlobTask(task_id, pool_id, pool_query, tag_id, blob_name.c_str(),
                       offset, size, blob_data, score, context, flags) {}
#endif

  /** Destructor — frees blob_data_ when this task owns the buffer (see
   *  PutBlobTask::~PutBlobTask for the TASK_DATA_OWNER rationale). */
  CTP_CROSS_FUN ~PodPutBlobTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !blob_data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(blob_data_.template Cast<char>());
      }
    }
#endif
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, offset_, size_, blob_data_, score_, context_,
       flags_, gpu_page_idx_, submit_ts_ns_);
    // Emulated puts never write the payload — skip the wire transfer too
    // (issue #747; see PutBlobTask::SerializeIn).
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_XFER);
    }
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // Only INOUT fields travel back (see PutBlobTask::SerializeOut for why
    // blob_data_ must NOT be echoed). offset_ carries the landed offset of a
    // kCtePutAppend put.
    ar(offset_, blob_name_, context_);
  }

  void Copy(const ctp::ipc::FullPtr<PodPutBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    offset_ = other->offset_;
    size_ = other->size_;
    blob_data_ = other->blob_data_;
    score_ = other->score_;
    context_ = other->context_;
    flags_ = other->flags_;
    gpu_page_idx_ = other->gpu_page_idx_;
    submit_ts_ns_ = other->submit_ts_ns_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<PodPutBlobTask>();
    // blob_name_ round-trips unchanged (the server never writes it), so the
    // origin's copy is already correct. See PutBlobTask::AggregateOut.
    context_.AggregateOut(replica->context_);
  }
};

/**
 * PodGetBlob - fully-POD, GPU-compatible variant of GetBlobTask.
 */
struct PodGetBlobTask : public clio::run::Task {
  /** No `segments_`: vectored reads are a host-side feature; this variant
   *  stays a plain POD for the device path (issue #820). */
  static constexpr bool kSupportsVectored = false;
  IN TagId tag_id_;
  IN PodBlobName blob_name_;

  /** This task's blob name, decoded (see DecodeBlobName). */
  CTP_CROSS_FUN std::string GetBlobName() const {
    return DecodeBlobName(blob_name_, context_);
  }

  /** Render the name decimal IN PLACE and clear the flag. A pool that
   *  decodes and then forwards must do this: otherwise the child carries a
   *  decimal name with the raw-int flag still set, and the next pool decodes
   *  it a second time. */
  CTP_CROSS_FUN void NormalizeBlobName() {
    if ((context_.op_flags_ & Context::kBlobNameRawInt32) == 0) return;
    const std::string dec = GetBlobName();
    // CLEAR ONLY THE NAME BIT. op_flags_ carries the generational flag too,
    // and wiping the whole field here silently un-generationalised EVERY task
    // that used a raw-int32 blob name -- which is every gpu_vector task.
    context_.op_flags_ &= ~Context::kBlobNameRawInt32;
    blob_name_ = dec.c_str();
  }
  IN clio::run::u64 offset_;
  IN clio::run::u64 size_;
  IN clio::run::u32 flags_;
  IN ctp::ipc::ShmPtr<> blob_data_;
  static constexpr clio::run::u32 kNoPageIdx = ~static_cast<clio::run::u32>(0);
  IN clio::run::u32 gpu_page_idx_;
  INOUT Context context_;  // Emulation control + modeled time (issue #747)

  // SHM constructor
  CTP_CROSS_FUN PodGetBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(),
        offset_(0),
        size_(0),
        flags_(0),
        blob_data_(ctp::ipc::ShmPtr<>::GetNull()),
        gpu_page_idx_(kNoPageIdx),
        context_() {}

  // GPU-compatible emplace constructor (const char* blob name, no allocator)
  CTP_CROSS_FUN explicit PodGetBlobTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id,
      const char *blob_name, clio::run::u64 offset, clio::run::u64 size,
      clio::run::u32 flags, ctp::ipc::ShmPtr<> blob_data,
      const Context &context = Context())
      : clio::run::Task(task_id, pool_id, pool_query, Method::kPodGetBlob),
        tag_id_(tag_id),
        blob_name_(blob_name),
        offset_(offset),
        size_(size),
        flags_(flags),
        blob_data_(blob_data),
        gpu_page_idx_(kNoPageIdx),
        context_(context) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kPodGetBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

#if CTP_IS_HOST
  // std::string convenience overload (host clients).
  explicit PodGetBlobTask(const clio::run::TaskId &task_id,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query,
                          const TagId &tag_id, const std::string &blob_name,
                          clio::run::u64 offset, clio::run::u64 size,
                          clio::run::u32 flags, ctp::ipc::ShmPtr<> blob_data,
                          const Context &context = Context())
      : PodGetBlobTask(task_id, pool_id, pool_query, tag_id, blob_name.c_str(),
                       offset, size, flags, blob_data, context) {}
#endif

  /** Destructor — frees blob_data_ when this task owns the buffer (see
   *  GetBlobTask::~GetBlobTask for the TASK_DATA_OWNER rationale). */
  CTP_CROSS_FUN ~PodGetBlobTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !blob_data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(blob_data_.template Cast<char>());
      }
    }
#endif
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, offset_, size_, flags_, blob_data_, gpu_page_idx_,
       context_);
    // Emulated gets return no data — no buffer expose needed (issue #747).
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_EXPOSE);
    }
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // context_ is INOUT: carries emulated_time_ns_ back (issue #747). No
    // data bulk on the emulated path — the caller's buffer stays untouched.
    ar(context_);
    if (!context_.emulate_) {
      ar.bulk(blob_data_, size_, BULK_XFER);
    }
  }

  void Copy(const ctp::ipc::FullPtr<PodGetBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    offset_ = other->offset_;
    size_ = other->size_;
    flags_ = other->flags_;
    blob_data_ = other->blob_data_;
    gpu_page_idx_ = other->gpu_page_idx_;
    context_ = other->context_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<PodGetBlobTask>();
    // blob_data_ is bulk-transferred into the ORIGIN's buffer; never merge the
    // replica's pointer. See GetBlobTask::AggregateOut.
    context_.AggregateOut(replica->context_);
  }
};

/**
 * PodReorganizeBlob - fully-POD, GPU-compatible variant of ReorganizeBlobTask.
 */
struct PodReorganizeBlobTask : public clio::run::Task {
  IN TagId tag_id_;
  IN PodBlobName blob_name_;
  IN float new_score_;
  IN int replica_;  // 0 = primary; N > 0 = migrate replica N (issue #886)

  // SHM constructor
  CTP_CROSS_FUN PodReorganizeBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(),
        new_score_(0.0f),
        replica_(0) {}

  // GPU-compatible emplace constructor (const char* blob name, no allocator)
  CTP_CROSS_FUN explicit PodReorganizeBlobTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id,
      const char *blob_name, float new_score)
      : clio::run::Task(task_id, pool_id, pool_query,
                        Method::kPodReorganizeBlob),
        tag_id_(tag_id),
        blob_name_(blob_name),
        new_score_(new_score),
        replica_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kPodReorganizeBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

#if CTP_IS_HOST
  // std::string convenience overload (host clients).
  explicit PodReorganizeBlobTask(const clio::run::TaskId &task_id,
                                 const clio::run::PoolId &pool_id,
                                 const clio::run::PoolQuery &pool_query,
                                 const TagId &tag_id,
                                 const std::string &blob_name, float new_score)
      : PodReorganizeBlobTask(task_id, pool_id, pool_query, tag_id,
                              blob_name.c_str(), new_score) {}
#endif

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, new_score_, replica_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<PodReorganizeBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    new_score_ = other->new_score_;
    replica_ = other->replica_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * One page request inside a batched POD blob task.
 *
 * Fixed layout on purpose: these are filled by a CUDA kernel, so there is no
 * allocator, no serialization, and no indirection -- the same reason the
 * scalar Pod* tasks exist. Names are fixed_string<32>, which is what
 * gpu_vector's PageBlobName already produces.
 */
struct PodBlobReq {
  IN PodBlobName blob_name_;
  IN clio::run::u64 offset_;
  IN clio::run::u64 size_;
  IN ctp::ipc::ShmPtr<> data_;
  IN float score_;        // puts and score updates; ignored by gets
  OUT clio::run::u32 rc_; // per-record result, so one bad page cannot hide

  CTP_CROSS_FUN PodBlobReq()
      : blob_name_(),
        offset_(0),
        size_(0),
        data_(ctp::ipc::ShmPtr<>::GetNull()),
        score_(0.0f),
        rc_(0) {}
};

/**
 * How many requests one batched POD task carries.
 *
 * A page fault costs ~110 us of round trip against ~6 us for the 256 KB
 * device-to-device copy it exists to perform -- data movement is roughly 5% of
 * a read and the trip is the rest. Batching is therefore the only change that
 * touches the dominant term. 64 is the default batch; a caller that needs to
 * move more (a full block cache flush of 256 pages) uses several of these
 * tasks rather than a bigger one, so the task stays a fixed, kernel-fillable
 * size instead of scaling with someone's cache geometry.
 */
GLOBAL_CROSS_CONST clio::run::u32 kPodMultiMax = 64;


/** Common body of the batched POD tasks: a tag, N records, and a tally. */
#define CLIO_POD_MULTI_BODY(TaskName, MethodId)                               \
  IN TagId tag_id_;                                                           \
  IN clio::run::u32 count_;                                                   \
  IN clio::run::u32 flags_;                                                   \
  INOUT Context context_;                                                     \
  INOUT PodBlobReq reqs_[kPodMultiMax];                                       \
  OUT clio::run::u32 num_ok_;                                                 \
                                                                              \
  CTP_CROSS_FUN TaskName()                                                    \
      : clio::run::Task(),                                                    \
        tag_id_(TagId::GetNull()),                                            \
        count_(0),                                                            \
        flags_(0),                                                            \
        context_(),                                                           \
        num_ok_(0) {}                                                         \
                                                                              \
  CTP_CROSS_FUN explicit TaskName(const clio::run::TaskId &task_id,           \
                                  const clio::run::PoolId &pool_id,           \
                                  const clio::run::PoolQuery &pool_query,     \
                                  const TagId &tag_id)                        \
      : clio::run::Task(task_id, pool_id, pool_query, MethodId),              \
        tag_id_(tag_id),                                                      \
        count_(0),                                                            \
        flags_(0),                                                            \
        context_(),                                                           \
        num_ok_(0) {                                                          \
    task_flags_.Clear();                                                      \
  }                                                                           \
                                                                              \
  /** Record i's blob name, decoded (see DecodeBlobName). */                  \
  CTP_CROSS_FUN std::string GetBlobName(clio::run::u32 i) const {             \
    return DecodeBlobName(reqs_[i].blob_name_, context_);                     \
  }                                                                           \
                                                                              \
  /** Render every record's name decimal IN PLACE and clear the flag; see     \
   *  the scalar NormalizeBlobName. */                                        \
  CTP_CROSS_FUN void NormalizeBlobName() {                                    \
    if ((context_.op_flags_ & Context::kBlobNameRawInt32) == 0) {      \
      return;                                                                 \
    }                                                                         \
    clio::run::u32 n = count_;                                                \
    if (n > kPodMultiMax) n = kPodMultiMax;                                   \
    for (clio::run::u32 i = 0; i < n; ++i) {                                  \
      const std::string dec = GetBlobName(i);                                 \
      reqs_[i].blob_name_ = dec.c_str();                                      \
    }                                                                         \
    context_.op_flags_ &= ~Context::kBlobNameRawInt32; /* NAME BIT ONLY */ \
  }                                                                           \
                                                                              \
  /** Append a record. Returns false when the batch is full, which is the      \
   *  caller's signal to submit and start another. */                         \
  CTP_CROSS_FUN bool Add(const char *blob_name, clio::run::u64 offset,        \
                         clio::run::u64 size, ctp::ipc::ShmPtr<> data,        \
                         float score = 0.0f) {                                \
    if (count_ >= kPodMultiMax) {                                             \
      return false;                                                           \
    }                                                                         \
    PodBlobReq &r = reqs_[count_];                                            \
    r.blob_name_ = blob_name;                                                 \
    r.offset_ = offset;                                                       \
    r.size_ = size;                                                           \
    r.data_ = data;                                                           \
    r.score_ = score;                                                         \
    r.rc_ = 0;                                                                \
    ++count_;                                                                 \
    return true;                                                              \
  }                                                                           \
                                                                              \
  /** Only `count_` records are live; serializing the whole fixed array would \
   *  put 64 records on the wire to move one. Each record's payload is bulked  \
   *  separately because they are separate buffers. */                        \
  template <typename Archive>                                                 \
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {                               \
    Task::SerializeIn(ar);                                                    \
    ar(tag_id_, count_, flags_, context_);                                    \
    for (clio::run::u32 i = 0; i < count_ && i < kPodMultiMax; ++i) {         \
      ar(reqs_[i].blob_name_, reqs_[i].offset_, reqs_[i].size_,               \
         reqs_[i].data_, reqs_[i].score_, reqs_[i].rc_);                      \
      ar.bulk(reqs_[i].data_, reqs_[i].size_, BULK_EXPOSE);                   \
    }                                                                         \
  }                                                                           \
                                                                              \
  template <typename Archive>                                                 \
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {                              \
    Task::SerializeOut(ar);                                                   \
    ar(context_, num_ok_);                                                    \
    for (clio::run::u32 i = 0; i < count_ && i < kPodMultiMax; ++i) {         \
      ar(reqs_[i].rc_);                                                       \
      ar.bulk(reqs_[i].data_, reqs_[i].size_, BULK_XFER);                     \
    }                                                                         \
  }

/** Many POD gets in one task: a batched page fault. */
struct PodMultiGetBlobTask : public clio::run::Task {
  static constexpr bool kSupportsVectored = false;
  CLIO_POD_MULTI_BODY(PodMultiGetBlobTask, Method::kPodMultiGetBlob)

  CTP_CROSS_FUN void Copy(const ctp::ipc::FullPtr<PodMultiGetBlobTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    tag_id_ = other->tag_id_;
    count_ = other->count_;
    flags_ = other->flags_;
    context_ = other->context_;
    num_ok_ = other->num_ok_;
    for (clio::run::u32 i = 0; i < other->count_; ++i) {
      reqs_[i] = other->reqs_[i];
    }
  }
};

/** Many POD puts in one task: a batched page flush. */
struct PodMultiPutBlobTask : public clio::run::Task {
  static constexpr bool kSupportsVectored = false;
  CLIO_POD_MULTI_BODY(PodMultiPutBlobTask, Method::kPodMultiPutBlob)

  CTP_CROSS_FUN void Copy(const ctp::ipc::FullPtr<PodMultiPutBlobTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    tag_id_ = other->tag_id_;
    count_ = other->count_;
    flags_ = other->flags_;
    context_ = other->context_;
    num_ok_ = other->num_ok_;
    for (clio::run::u32 i = 0; i < other->count_; ++i) {
      reqs_[i] = other->reqs_[i];
    }
  }
};

/** Many POD score updates in one task: batched reorganize hints. */
struct PodMultiScoreTask : public clio::run::Task {
  static constexpr bool kSupportsVectored = false;
  CLIO_POD_MULTI_BODY(PodMultiScoreTask, Method::kPodMultiScore)

  CTP_CROSS_FUN void Copy(const ctp::ipc::FullPtr<PodMultiScoreTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
    tag_id_ = other->tag_id_;
    count_ = other->count_;
    flags_ = other->flags_;
    context_ = other->context_;
    num_ok_ = other->num_ok_;
    for (clio::run::u32 i = 0; i < other->count_; ++i) {
      reqs_[i] = other->reqs_[i];
    }
  }
};


/**
 * DelBlob task - Remove blob and decrement tag size
 */
/** DelBlobTask::del_flags_: drop only this node's cache copy (REPLICA_CACHE)
 *  of the blob -- a coherence invalidation that must leave any primary or
 *  durable copy the node holds alone. */
static constexpr clio::run::u32 kDelCacheCopyOnly = 1u;

struct DelBlobTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;  // Blob name (required)
  IN clio::run::u32 del_flags_;     // kDelCacheCopyOnly, or 0: the whole blob

  // SHM constructor
  DelBlobTask()
      : clio::run::Task(), tag_id_(TagId::GetNull()), blob_name_(CLIO_PRIV_ALLOC),
        del_flags_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit DelBlobTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id,
                                      const std::string &blob_name,
                                      clio::run::u32 del_flags = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDelBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        del_flags_(del_flags) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kDelBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, del_flags_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // No output parameters (return_code_ handled by base class)
  }

  /**
   * Copy from another DelBlobTask
   */
  void Copy(const ctp::ipc::FullPtr<DelBlobTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    del_flags_ = other->del_flags_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * TruncateBlob task - resize a blob to an exact logical size.
 * Grows (zero-extends) or shrinks (frees trailing blocks). Shares
 * Runtime::ResizeBlob with PutBlob's replace path.
 */
struct TruncateBlobTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;  // Blob name (required)
  IN clio::run::u64 new_size_;            // Target logical size in bytes

  // SHM constructor
  TruncateBlobTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        new_size_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit TruncateBlobTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query,
                                          const TagId &tag_id,
                                          const std::string &blob_name,
                                          clio::run::u64 new_size)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kTruncateBlob),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        new_size_(new_size) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kTruncateBlob;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, new_size_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<TruncateBlobTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    new_size_ = other->new_size_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * DelTag task - Remove all blobs from tag and remove tag
 * Supports lookup by either tag ID or tag name
 */
struct DelTagTask : public clio::run::Task {
  INOUT TagId tag_id_;             // Tag ID to delete (input or lookup result)
  IN clio::run::priv::string tag_name_;  // Tag name for lookup (optional)
  // POSIX-unlink semantics (#680): when 1, deleting a tag's canonical NAME while
  // hard-link aliases remain promotes a surviving alias and keeps the tag/blobs
  // alive (the file survives until its last link is removed). When 0 (default),
  // deleting the canonical name/id cascade-deletes the tag and all its aliases.
  // The FUSE/filesystem unlink+rename set this; direct core "delete tag" does not.
  IN clio::run::u32 posix_unlink_ = 0;

  // SHM constructor
  DelTagTask()
      : clio::run::Task(), tag_id_(TagId::GetNull()), tag_name_(CLIO_PRIV_ALLOC) {}

  // Emplace constructor with tag ID
  CTP_CROSS_FUN explicit DelTagTask(const clio::run::TaskId &task_id,
                                     const clio::run::PoolId &pool_id,
                                     const clio::run::PoolQuery &pool_query,
                                     const TagId &tag_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDelTag),
        tag_id_(tag_id),
        tag_name_(CLIO_PRIV_ALLOC) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kDelTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  // Emplace constructor with tag name
  CTP_CROSS_FUN explicit DelTagTask(const clio::run::TaskId &task_id,
                                     const clio::run::PoolId &pool_id,
                                     const clio::run::PoolQuery &pool_query,
                                     const std::string &tag_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDelTag),
        tag_id_(TagId::GetNull()),
        tag_name_(CLIO_PRIV_ALLOC, tag_name) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kDelTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, tag_name_, posix_unlink_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_id_);
  }

  /**
   * Copy from another DelTagTask
   */
  void Copy(const ctp::ipc::FullPtr<DelTagTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    tag_name_ = other->tag_name_;
    posix_unlink_ = other->posix_unlink_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<DelTagTask>();
    // tag_id_ is INOUT (input, or the result of a name lookup). Every replica
    // resolves the same tag, so the first non-null id wins.
    if (tag_id_.IsNull()) {
      tag_id_ = replica->tag_id_;
    }
  }
};

/**
 * RenameTag task - change a tag's name, keeping its TagId (and therefore all
 * of its blobs) intact. Broadcast: each container moves the name->id binding
 * it holds (old_name_ -> new_name_) and updates the tag's stored name.
 */
struct RenameTagTask : public clio::run::Task {
  INOUT TagId tag_id_;                 // Tag ID (input, or resolved from name)
  IN clio::run::priv::string old_name_;      // Current tag name
  IN clio::run::priv::string new_name_;      // Desired tag name

  RenameTagTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        old_name_(CLIO_PRIV_ALLOC),
        new_name_(CLIO_PRIV_ALLOC) {}

  CTP_CROSS_FUN explicit RenameTagTask(const clio::run::TaskId &task_id,
                                       const clio::run::PoolId &pool_id,
                                       const clio::run::PoolQuery &pool_query,
                                       const TagId &tag_id,
                                       const std::string &old_name,
                                       const std::string &new_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kRenameTag),
        tag_id_(tag_id),
        old_name_(CLIO_PRIV_ALLOC, old_name),
        new_name_(CLIO_PRIV_ALLOC, new_name) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kRenameTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, old_name_, new_name_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_id_);
  }

  void Copy(const ctp::ipc::FullPtr<RenameTagTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    old_name_ = other->old_name_;
    new_name_ = other->new_name_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY (issue #856). RenameTag is BROADCAST (every container
    // holding part of the tag must rename), so this runs per surviving
    // replica. Delegating to Copy() ran Task::Copy — overwriting the
    // ORIGIN's task_id_/pool_query_/completer_ with the replica's while
    // send_map_ and completion bookkeeping still referenced the origin —
    // and re-assigned the IN priv::strings old_name_/new_name_ across
    // shared-memory segments (free() through the wrong allocator). tag_id_
    // is the only INOUT the replicas resolve; take the first non-null so a
    // container that did not host the tag cannot erase it.
    auto other = other_base.template Cast<RenameTagTask>();
    if (tag_id_.IsNull()) {
      tag_id_ = other->tag_id_;
    }
  }
};

/**
 * GetOrCreateTagAlias task - bind an additional name (alias_name_) to an
 * EXISTING tag's TagId, so the alias shares the target's id and therefore all
 * of its blobs (a hard link at the tag level). The target may be given by id
 * (tag_id_) or by name (existing_name_); if it does not exist, found_ stays 0
 * and the caller treats it as an error. Idempotent: if alias_name_ is already
 * bound, its existing id is returned. Broadcast.
 */
struct GetOrCreateTagAliasTask : public clio::run::Task {
  INOUT TagId tag_id_;              // Target tag id (input, or resolved by name)
  IN clio::run::priv::string existing_name_;  // Target tag name (used if tag_id_ null)
  IN clio::run::priv::string alias_name_;     // New name to bind to the target id
  OUT clio::run::u32 found_;              // 1 if the target tag exists (success)

  GetOrCreateTagAliasTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        existing_name_(CLIO_PRIV_ALLOC),
        alias_name_(CLIO_PRIV_ALLOC),
        found_(0) {}

  CTP_CROSS_FUN explicit GetOrCreateTagAliasTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id,
      const std::string &existing_name, const std::string &alias_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetOrCreateTagAlias),
        tag_id_(tag_id),
        existing_name_(CLIO_PRIV_ALLOC, existing_name),
        alias_name_(CLIO_PRIV_ALLOC, alias_name),
        found_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetOrCreateTagAlias;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, existing_name_, alias_name_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_id_, found_);
  }

  void Copy(const ctp::ipc::FullPtr<GetOrCreateTagAliasTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    existing_name_ = other->existing_name_;
    alias_name_ = other->alias_name_;
    found_ = other->found_;
  }

  // Broadcast aggregation: the alias exists if ANY container confirmed the
  // target, and the resolved id is whichever non-null id a replica reported.
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<GetOrCreateTagAliasTask>();
    if (other->found_) {
      found_ = 1;
    }
    if (tag_id_.IsNull() && !other->tag_id_.IsNull()) {
      tag_id_ = other->tag_id_;
    }
  }
};

/**
 * GetTagName task - resolve a TagId to its full (absolute) tag name.
 *
 * Tag names are stored RELATIVELY: a hierarchical child holds
 * "$tagid{major.minor}/leaf" referencing its parent's id, so moving a
 * directory tag is O(1). This task walks those parent references on the
 * owning container and returns the fully-resolved name (e.g. "/a/b/c").
 * Flat (non-path) tags resolve to themselves. Broadcast; the container that
 * owns the tag's metadata produces the answer.
 */
struct GetTagNameTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID to resolve
  OUT clio::run::priv::string tag_name_;  // Resolved full name (empty if not found)
  OUT clio::run::u32 found_;              // 1 if the tag's metadata was located

  GetTagNameTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        tag_name_(CLIO_PRIV_ALLOC),
        found_(0) {}

  CTP_CROSS_FUN explicit GetTagNameTask(const clio::run::TaskId &task_id,
                                        const clio::run::PoolId &pool_id,
                                        const clio::run::PoolQuery &pool_query,
                                        const TagId &tag_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetTagName),
        tag_id_(tag_id),
        tag_name_(CLIO_PRIV_ALLOC),
        found_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetTagName;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_name_, found_);
  }

  void Copy(const ctp::ipc::FullPtr<GetTagNameTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    tag_name_ = other->tag_name_;
    found_ = other->found_;
  }

  // Broadcast aggregation: keep the answer from whichever container owns the
  // tag (the one that set found_ and a non-empty resolved name).
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<GetTagNameTask>();
    if (other->found_ && !found_) {
      found_ = 1;
      tag_name_ = other->tag_name_;
    }
  }
};

/**
 * GetTagSize task - Get the total size of a tag
 */
struct GetTagSizeTask : public clio::run::Task {
  IN TagId tag_id_;      // Tag ID to query
  OUT size_t tag_size_;  // Total size of all blobs in tag
  OUT clio::run::u64 ctime_;   // Tag change-time (last_changed_), ns; 0 if unknown
  OUT clio::run::u64 mtime_;   // Tag modify-time (last_modified_), ns; 0 if unknown
  OUT clio::run::u64 atime_;   // Tag access-time (last_read_), ns; 0 if unknown

  // SHM constructor
  GetTagSizeTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        tag_size_(0),
        ctime_(0),
        mtime_(0),
        atime_(0) {
    // Seed the aggregate accumulator as "not found" so a Broadcast GetTagSize
    // reports rc=1 only when EVERY container missed the tag; AggregateOut flips
    // it to 0 as soon as any container reports a share (see AggregateOut). A
    // locally-executed task overwrites this in Runtime::GetTagSize.
    return_code_.store(1);
  }

  // Emplace constructor
  CTP_CROSS_FUN explicit GetTagSizeTask(const clio::run::TaskId &task_id,
                                         const clio::run::PoolId &pool_id,
                                         const clio::run::PoolQuery &pool_query,
                                         const TagId &tag_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetTagSize),
        tag_id_(tag_id),
        tag_size_(0),
        ctime_(0),
        mtime_(0),
        atime_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetTagSize;
    task_flags_.Clear();
    pool_query_ = pool_query;
    // See the SHM constructor: seed "not found" for the Broadcast aggregate.
    return_code_.store(1);
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_size_, ctime_, mtime_, atime_);
  }

  /**
   * Copy from another GetTagSizeTask
   */
  void Copy(const ctp::ipc::FullPtr<GetTagSizeTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    tag_size_ = other->tag_size_;
    ctime_ = other->ctime_;
    mtime_ = other->mtime_;
    atime_ = other->atime_;
  }

  /**
   * AggregateOut results from a replica task.
   *
   * GetTagSize is a Broadcast SUM: the tag's bytes are spread across every
   * container that `HashBlobToContainer` routed one of its blobs to, and each
   * such container carries a TagInfo holding its share. A container that holds
   * NONE of the tag's blobs has no local TagInfo and legitimately returns
   * return_code_=1 ("not found here") with tag_size_=0 — that is a zero
   * contribution to the sum, NOT an error for the whole query.
   *
   * The base Task::AggregateOut propagates any non-zero replica return code onto
   * the aggregate, which poisoned the result: on a multi-node cluster the
   * reader's own container often holds none of a just-written file's blobs, so
   * its rc=1 replica made the aggregate rc=1 even though another container
   * returned the real size. Client::OpenFd only trusts the size when rc==0,
   * so it discarded the correct size and every cross-node read of that file
   * returned 0 bytes (issue #714, Bug 2).
   *
   * Correct semantics — "found if ANY": the aggregate succeeds (rc=0) if at
   * least one replica found the tag, summing the found replicas' shares; it
   * stays "not found" (rc=1) only if EVERY replica missed (e.g. the tag was
   * deleted cluster-wide — readdir's liveness check relies on this). The origin
   * accumulator is seeded rc=1 in the constructors so that this holds
   * regardless of the order replicas are aggregated in.
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    if (other_base.IsNull()) return;
    auto replica = other_base.template Cast<GetTagSizeTask>();
    // Keep the base completer bookkeeping, but NOT its return-code poisoning.
    SetCompleter(other_base->GetCompleter());
    // Sum each container's share. A container that holds none of the tag's
    // blobs reports tag_size_=0, so summing it is a no-op — the total is the
    // sum of the found containers' shares.
    tag_size_ += replica->tag_size_;
    // "found if ANY": the tag exists cluster-wide if at least one container has
    // a local TagInfo (rc==0). Clear the "not found" seed as soon as a replica
    // reports the tag; a not-found replica (rc=1) must NEVER poison the
    // aggregate (that discarded correctly-summed sizes on cross-node reads --
    // #714). rc stays 1 only if every container missed (tag deleted
    // cluster-wide), which readdir's liveness check relies on.
    if (replica->GetReturnCode() == 0) {
      SetReturnCode(0);
    }
    if (replica->ctime_ > ctime_) ctime_ = replica->ctime_;
    if (replica->mtime_ > mtime_) mtime_ = replica->mtime_;
    if (replica->atime_ > atime_) atime_ = replica->atime_;
  }
};

/**
 * GetCapacity task - total and remaining storage capacity.
 *
 * The handler sums max_capacity_ (total) and remaining_space_ (free) over the
 * targets registered on this node, so a Local query returns this node's
 * capacity. Because AggregateOut sums both fields across replicas, a Broadcast
 * query returns the whole cluster's total and remaining capacity.
 */
struct GetCapacityTask : public clio::run::Task {
  OUT clio::run::u64 total_capacity_;      // Summed total capacity in bytes
  OUT clio::run::u64 remaining_capacity_;  // Summed remaining (free) capacity in bytes

  // SHM constructor
  GetCapacityTask()
      : clio::run::Task(), total_capacity_(0), remaining_capacity_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetCapacityTask(const clio::run::TaskId &task_id,
                                            const clio::run::PoolId &pool_id,
                                            const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetCapacity),
        total_capacity_(0),
        remaining_capacity_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetCapacity;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(total_capacity_, remaining_capacity_);
  }

  void Copy(const ctp::ipc::FullPtr<GetCapacityTask> &other) {
    Task::Copy(other.template Cast<Task>());
    total_capacity_ = other->total_capacity_;
    remaining_capacity_ = other->remaining_capacity_;
  }

  /**
   * AggregateOut: sum capacity from each node so a Broadcast yields the total
   * and remaining cluster capacity.
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<GetCapacityTask>();
    total_capacity_ += other->total_capacity_;
    remaining_capacity_ += other->remaining_capacity_;
  }
};

/**
 * GetNumAliases task - number of extra names (tag-level hard links) bound to a
 * tag, identified by name or id. The canonical name is NOT counted, so a file
 * with no hard links returns 0; the POSIX link count is num_aliases_ + 1.
 *
 * The tag's metadata (and its aliases_ list) lives on a single container, so
 * this is a Broadcast-safe op: AggregateOut keeps the answer from whichever
 * replica located the tag (mirrors GetTagName).
 */
struct GetNumAliasesTask : public clio::run::Task {
  IN clio::run::priv::string tag_name_;  // Tag name/path (empty => use tag_id_)
  IN TagId tag_id_;                // Tag id (used when tag_name_ is empty)
  OUT clio::run::u32 num_aliases_;       // # of extra names bound to the tag
  OUT clio::run::u32 found_;             // 1 if the tag's metadata was located

  // SHM constructor
  GetNumAliasesTask()
      : clio::run::Task(),
        tag_name_(CLIO_PRIV_ALLOC),
        tag_id_(TagId::GetNull()),
        num_aliases_(0),
        found_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetNumAliasesTask(const clio::run::TaskId &task_id,
                                           const clio::run::PoolId &pool_id,
                                           const clio::run::PoolQuery &pool_query,
                                           const std::string &tag_name,
                                           const TagId &tag_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetNumAliases),
        tag_name_(CLIO_PRIV_ALLOC, tag_name),
        tag_id_(tag_id),
        num_aliases_(0),
        found_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetNumAliases;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_name_, tag_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_aliases_, found_);
  }

  void Copy(const ctp::ipc::FullPtr<GetNumAliasesTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_name_ = other->tag_name_;
    tag_id_ = other->tag_id_;
    num_aliases_ = other->num_aliases_;
    found_ = other->found_;
  }

  // Broadcast aggregation: keep the answer from whichever container owns the
  // tag (the one that set found_).
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<GetNumAliasesTask>();
    if (other->found_ && !found_) {
      found_ = 1;
      num_aliases_ = other->num_aliases_;
    }
  }
};

/**
 * Operations carried by UpdateTagNamesTask (see EncodeTagNameOp).
 *
 * Names are flat strings. A name's binding (name -> tag) lives on the
 * container the name hashes to (NameHash, the same hash GetOrCreateTag routes
 * by); a tag's name list (canonical name + aliases) lives on its home
 * container (TagHomeHash). Callers send the first three ops; the core expands
 * each into the per-container steps below and sends every step to the
 * container that holds that state.
 */
enum class TagNameOp : clio::run::u32 {
  kAddName = 1,     ///< bind `name` to the tag (canonical if it has none, else an alias)
  kRemoveName = 2,  ///< unbind `name` from the tag
  kRename = 3,      ///< rebind the tag's `name` to `name2` (replaces another tag's `name2`)
  // ---- per-container steps (sent by the core to the container that holds the state) ----
  kBind = 10,       ///< name owner: bind name -> tag (seq_ & kTnReplace: take it from another tag)
  kUnbind = 11,     ///< name owner: drop the binding if it names the tag
  kLookup = 12,     ///< name owner: report the bound tag
  kHomeAdd = 20,    ///< tag home: add a name (seq_ & kTnMustExist: only to a known tag)
  kHomeRemove = 21, ///< tag home: remove a name, promoting an alias if it was canonical
  kHomeRename = 22, ///< tag home: replace name with name2 in place
  kHomeUnlink = 23, ///< tag home: unlink a name; drops the tag when it was its last
  kHomeDrop = 24,   ///< tag home: drop the whole name list (the tag is being deleted)
  kHomeNames = 25,  ///< tag home: report the name list
};

/** kBind flag: take the name from another tag (rename semantics). */
constexpr clio::run::u64 kTnReplace = 1;
/** kHomeAdd flag: only when the home knows the tag. */
constexpr clio::run::u64 kTnMustExist = 2;
/** kHomeUnlink flag: POSIX unlink (keep the tag while another name is left). */
constexpr clio::run::u64 kTnPosix = 4;

/**
 * Name versions (TagNameOpRec::ver_, #1519). A publisher whose name changes
 * can reach the core from more than one sender stamps each change with a
 * version that grows, per name, in the order the changes were made. Every
 * container that holds a name's state remembers the newest version it
 * applied for that name -- a removed name keeps it as a tombstone -- and
 * drops a step older than that, so a change that arrives late can no
 * longer undo a newer one (a late add resurrecting a renamed-away name).
 *
 *  - 0 (kNameVerNone): unversioned; applied as is, remembers nothing.
 *  - 1 (kNameVerFirst): the name's first change (a create's add, or a
 *    re-publication of a name that exists): dropped when any versioned
 *    change of the name was applied, remembers nothing.
 *  - >= 2: a versioned change; dropped when an older-than-applied one,
 *    remembered otherwise.
 */
constexpr clio::run::u64 kNameVerNone = 0;
/** See kNameVerNone: a name's first change (create / re-publication). */
constexpr clio::run::u64 kNameVerFirst = 1;

/** Step results (TagNameOpRec::op_ of a result record). */
enum TagNameResult : clio::run::u32 {
  kTnOk = 0,        ///< applied; tag_ = the tag now bound / affected
  kTnMissing = 1,   ///< name not bound / tag unknown at its home
  kTnTaken = 2,     ///< kBind: name bound to another tag (tag_ = that tag)
  kTnDeleted = 3,   ///< kHomeUnlink / kHomeDrop: the tag lost its last name
                    ///< (name_ = every name it had, '\0'-separated)
  kTnUnreached = 4, ///< a container holding this op's state did not answer
                    ///< (down): nothing was undone; send the op again
};

/**
 * Hash that picks a tag's home container (DirectHash), from its id.
 * Fixed and cheap: the server mints ids whose home is the minting container.
 * @param id tag id
 * @return routing hash
 */
inline clio::run::u32 TagHomeHash(const TagId &id) {
  return id.minor_ + (id.major_ * 2654435761u) % 65521u;
}

/**
 * Hash that picks the container holding a name's binding (DirectHash).
 * @param name tag name
 * @return routing hash
 */
inline clio::run::u32 NameHash(const std::string &name) {
  return static_cast<clio::run::u32>(std::hash<std::string>{}(name));
}

/**
 * Append one tag-name operation to an UpdateTagNames batch.
 * Record: [u32 op][u32 major][u32 minor][u64 flags][u64 ver]
 *         [u32 len][name][u32 len][name2]
 * @param out batch buffer
 * @param op operation
 * @param tag tag id
 * @param flags kTn* flags (kTnMustExist on kAddName; step flags); 0 for none
 * @param name tag name
 * @param name2 new tag name (kRename / kHomeRename only)
 * @param ver the change's name version (kNameVerNone: unversioned)
 */
inline void EncodeTagNameOp(std::string *out, TagNameOp op, const TagId &tag,
                            clio::run::u64 flags, const std::string &name,
                            const std::string &name2 = std::string(),
                            clio::run::u64 ver = kNameVerNone) {
  auto put32 = [out](clio::run::u32 v) {
    out->append(reinterpret_cast<const char *>(&v), sizeof(v));
  };
  put32(static_cast<clio::run::u32>(op));
  put32(tag.major_);
  put32(tag.minor_);
  out->append(reinterpret_cast<const char *>(&flags), sizeof(flags));
  out->append(reinterpret_cast<const char *>(&ver), sizeof(ver));
  put32(static_cast<clio::run::u32>(name.size()));
  out->append(name);
  put32(static_cast<clio::run::u32>(name2.size()));
  out->append(name2);
}

/** One decoded tag-name operation. */
struct TagNameOpRec {
  TagNameOp op_ = TagNameOp::kAddName;
  TagId tag_;
  clio::run::u64 flags_ = 0;  ///< kTn* flags; a kBind result: the displaced tag
  clio::run::u64 ver_ = kNameVerNone;  ///< name version (see kNameVerNone)
  std::string name_;
  std::string name2_;
};

/**
 * Decode an UpdateTagNames batch.
 * @param data batch bytes
 * @param len batch length
 * @param out decoded records (in order)
 * @return false on a malformed batch (records before the damage are kept)
 */
inline bool DecodeTagNameOps(const char *data, size_t len,
                             std::vector<TagNameOpRec> *out) {
  size_t off = 0;
  auto get = [&](void *dst, size_t n) {
    if (off + n > len) return false;
    std::memcpy(dst, data + off, n);
    off += n;
    return true;
  };
  auto get_str = [&](std::string *s) {
    clio::run::u32 n = 0;
    if (!get(&n, sizeof(n)) || off + n > len) return false;
    s->assign(data + off, n);
    off += n;
    return true;
  };
  while (off < len) {
    TagNameOpRec r;
    clio::run::u32 op = 0;
    if (!get(&op, 4) || !get(&r.tag_.major_, 4) || !get(&r.tag_.minor_, 4) ||
        !get(&r.flags_, 8) || !get(&r.ver_, 8) || !get_str(&r.name_) ||
        !get_str(&r.name2_)) {
      return false;
    }
    r.op_ = static_cast<TagNameOp>(op);
    out->push_back(std::move(r));
  }
  return true;
}

/**
 * UpdateTagNames task - the batched tag-name verb (MultiRenameTag,
 * MultiGetOrCreateTagAlias and name removal in one). Each record names one
 * tag and flat name(s); the core sends every step to the container that
 * holds that state -- a name's binding to the container the name hashes to,
 * a tag's name list to the tag's home -- and applies the steps for one
 * container in record order. Send it Local: the receiving container routes.
 */
struct UpdateTagNamesTask : public clio::run::Task {
  IN clio::run::priv::string ops_;       // EncodeTagNameOp records
  OUT clio::run::u32 applied_;           // records applied
  OUT clio::run::priv::string results_;  // one EncodeTagNameOp record per op
                                         // (op_ = TagNameResult)

  // SHM constructor
  UpdateTagNamesTask()
      : clio::run::Task(),
        ops_(CLIO_PRIV_ALLOC),
        applied_(0),
        results_(CLIO_PRIV_ALLOC) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit UpdateTagNamesTask(const clio::run::TaskId &task_id,
                                            const clio::run::PoolId &pool_id,
                                            const clio::run::PoolQuery &pool_query,
                                            const std::string &ops)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kUpdateTagNames),
        ops_(CLIO_PRIV_ALLOC, ops),
        applied_(0),
        results_(CLIO_PRIV_ALLOC) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kUpdateTagNames;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(ops_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(applied_, results_);
  }

  void Copy(const ctp::ipc::FullPtr<UpdateTagNamesTask> &other) {
    Task::Copy(other.template Cast<Task>());
    ops_ = other->ops_;
    applied_ = other->applied_;
    results_ = other->results_;
  }

  // Broadcast aggregation: report the largest per-container count.
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<UpdateTagNamesTask>();
    // A remote reply reaches the sender through here too: carry the
    // per-record results (a broadcast concatenates them).
    applied_ += other->applied_;
    results_ = clio::run::priv::string(
        CLIO_PRIV_ALLOC, results_.str() + other->results_.str());
  }
};

/**
 * GetBlobScore task - Get the score of a blob
 */
struct GetBlobScoreTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;  // Blob name (required)
  OUT float score_;                 // Blob score (0-1)

  // SHM constructor
  GetBlobScoreTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        score_(0.0f) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetBlobScoreTask(const clio::run::TaskId &task_id,
                                           const clio::run::PoolId &pool_id,
                                           const clio::run::PoolQuery &pool_query,
                                           const TagId &tag_id,
                                           const std::string &blob_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetBlobScore),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        score_(0.0f) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetBlobScore;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(score_);
  }

  /**
   * Copy from another GetBlobScoreTask
   */
  void Copy(const ctp::ipc::FullPtr<GetBlobScoreTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    score_ = other->score_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetBlobScoreTask>();
    // The blob lives on one shard; every other replica answers 0, so max
    // yields the owner's score for one replica and for many.
    if (replica->score_ > score_) {
      score_ = replica->score_;
    }
  }
};

/**
 * GetBlobSize task - Get the size of a blob
 */
struct GetBlobSizeTask : public clio::run::Task {
  IN TagId tag_id_;                 // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;  // Blob name (required)
  IN int replica_;                  // 0 = primary; N > 0 = replica N's size
                                    // (issue #886; absent replica = error)
  OUT clio::run::u64 size_;               // LOGICAL blob size in bytes: the
                                          // bytes stored plus lost_bytes_
  // Bytes of the primary a restart lost (BlobInfo::lost_bytes_, #1163):
  // reads into [size_ - lost_bytes_, size_) fail; a copy of the blob must be
  // built from a replica (#1164). 0 for replicas and healthy primaries.
  OUT clio::run::u64 lost_bytes_;

  // SHM constructor
  GetBlobSizeTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        replica_(0),
        size_(0),
        lost_bytes_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetBlobSizeTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query,
                                          const TagId &tag_id,
                                          const std::string &blob_name,
                                          int replica = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetBlobSize),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        replica_(replica),
        size_(0),
        lost_bytes_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetBlobSize;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, replica_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(size_, lost_bytes_);
  }

  /**
   * Copy from another GetBlobSizeTask
   */
  void Copy(const ctp::ipc::FullPtr<GetBlobSizeTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    replica_ = other->replica_;
    size_ = other->size_;
    lost_bytes_ = other->lost_bytes_;
  }

  /**
   * AggregateOut replica results into this task
   * @param other Pointer to the replica task to aggregate from
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetBlobSizeTask>();
    // This N->1 gather does run (the former diagnostic here printed once per
    // replica of every broadcast GetBlobSize -- the checkpoint's size-0
    // materialise gets alone made it the loudest line in a clean run).
    // Task::AggregateOut takes ANY non-zero replica rc, and GetBlobSize is
    // an owner-shard query where non-owners legitimately answer rc=1/size=0;
    // size_ merges with MAX below, which is the part this override owns.
    // The blob lives on one shard; non-owners answer 0, so max yields the
    // owner's size for one replica and for many.
    if (replica->size_ > size_) {
      size_ = replica->size_;
      lost_bytes_ = replica->lost_bytes_;  // travels with the owner's answer
    }
  }
};

/**
 * Ask the tier whether a byte range of a blob is physically present.
 *
 * The question this exists to answer is the one a client CANNOT answer from
 * its shared-memory mirror: a lookup miss there means "not in the mirror",
 * which conflates "no such bytes exist" with "exists, but not reachable from
 * here". Those need opposite responses — the first is a hole, where zeros are
 * the correct data and no round trip is needed; the second requires the RPC
 * path. Only the runtime is authoritative about which it is.
 *
 * Deliberately one operation, not a residency framework: it reports what the
 * tier already knows from BlobInfo's block list and does not build, cache or
 * maintain interval state of its own. Interval bookkeeping in a telemetry or
 * lookup path is what this is meant to prevent, not introduce.
 */
struct GetResidencyTask : public clio::run::Task {
  IN TagId tag_id_;                       // Tag owning the blob
  IN clio::run::priv::string blob_name_;  // Blob name (required)
  IN clio::run::u64 offset_;              // Start of the range of interest
  IN clio::run::u64 size_;                // Length of the range, 0 = whole blob

  /** 1 if the blob exists at all. 0 means a hole: zeros are the correct
   *  answer for the range and the caller needs no further round trip. */
  OUT clio::run::u32 exists_;
  /** Bytes of the requested range physically present, counting from
   *  `offset_`. Short of the request means the range runs off the end of what
   *  is stored (a sparse write or an ftruncate-grow), and the remainder is a
   *  hole.
   *
   *  Derived from the total of the blob's stored blocks, which the block list
   *  represents in logical order with no per-block logical offset -- so this
   *  is the length of the stored PREFIX, not a map of which sub-ranges exist.
   *  A caller needing per-range detail inside a blob does not get it here. */
  OUT clio::run::u64 present_bytes_;
  /** 1 if a shared-memory read can serve the requested range: every block
   *  covering it is on a directly-readable target AND the range lies inside
   *  the prefix the SHM record actually describes. 0 means present but only
   *  reachable through the RPC path — a file/remote/GPU tier, transformed
   *  bytes, or a range past the record's cached prefix. */
  OUT clio::run::u32 direct_readable_;

  // SHM constructor
  GetResidencyTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        offset_(0),
        size_(0),
        exists_(0),
        present_bytes_(0),
        direct_readable_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetResidencyTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query,
                                          const TagId &tag_id,
                                          const std::string &blob_name,
                                          clio::run::u64 offset = 0,
                                          clio::run::u64 size = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetResidency),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        offset_(offset),
        size_(size),
        exists_(0),
        present_bytes_(0),
        direct_readable_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetResidency;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_, offset_, size_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(exists_, present_bytes_, direct_readable_);
  }

  void Copy(const ctp::ipc::FullPtr<GetResidencyTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    offset_ = other->offset_;
    size_ = other->size_;
    exists_ = other->exists_;
    present_bytes_ = other->present_bytes_;
    direct_readable_ = other->direct_readable_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetResidencyTask>();
    // The blob lives on one container; non-owners answer 0 for all three, so
    // max yields the owner's verdict for one replica and for many. exists_ and
    // direct_readable_ are 0/1, where max is a logical OR.
    if (replica->exists_ > exists_) {
      exists_ = replica->exists_;
    }
    if (replica->present_bytes_ > present_bytes_) {
      present_bytes_ = replica->present_bytes_;
    }
    if (replica->direct_readable_ > direct_readable_) {
      direct_readable_ = replica->direct_readable_;
    }
  }
};

/**
 * Block information for GetBlobInfo response
 * Contains the target pool ID and size for each block
 */
struct BlobBlockInfo {
  clio::run::PoolId
      target_pool_id_;     // Pool ID of the target (bdev) storing this block
  clio::run::u64 block_size_;    // Size of this block in bytes
  clio::run::u64 block_offset_;  // Offset within target where block is stored

  BlobBlockInfo() : target_pool_id_(), block_size_(0), block_offset_(0) {}
  BlobBlockInfo(const clio::run::PoolId &pool_id, clio::run::u64 size, clio::run::u64 offset)
      : target_pool_id_(pool_id), block_size_(size), block_offset_(offset) {}

  template <typename Archive>
  void serialize(Archive &ar) {
    clio::run::u64 pool_id_u64 =
        target_pool_id_.IsNull() ? 0 : target_pool_id_.ToU64();
    ar(pool_id_u64, block_size_, block_offset_);
    // Restore PoolId from u64 when deserializing
    target_pool_id_ = clio::run::PoolId::FromU64(pool_id_u64);
  }
};

/**
 * GetBlobInfo task - Get comprehensive blob metadata
 * Returns score, size, and block placement information
 */
struct GetBlobInfoTask : public clio::run::Task {
  IN TagId tag_id_;                        // Tag ID for blob lookup
  IN clio::run::priv::string blob_name_;         // Blob name (required)
  OUT float score_;                        // Blob score (0.0-1.0)
  OUT clio::run::u64 total_size_;                // Total blob size in bytes
  OUT std::vector<BlobBlockInfo> blocks_;  // Block placement info

  // SHM constructor
  GetBlobInfoTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        blob_name_(CLIO_PRIV_ALLOC),
        score_(0.0f),
        total_size_(0),
        blocks_() {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetBlobInfoTask(const clio::run::TaskId &task_id,
                                          const clio::run::PoolId &pool_id,
                                          const clio::run::PoolQuery &pool_query,
                                          const TagId &tag_id,
                                          const std::string &blob_name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetBlobInfo),
        tag_id_(tag_id),
        blob_name_(CLIO_PRIV_ALLOC, blob_name),
        score_(0.0f),
        total_size_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetBlobInfo;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, blob_name_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(score_, total_size_);
    // NOTE: blocks_ temporarily removed from serialization for debugging
  }

  /**
   * Copy from another GetBlobInfoTask
   */
  void Copy(const ctp::ipc::FullPtr<GetBlobInfoTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_name_ = other->blob_name_;
    score_ = other->score_;
    total_size_ = other->total_size_;
    blocks_ = other->blocks_;
  }

  /**
   * AggregateOut replica results into this task
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetBlobInfoTask>();
    // Score/size live on the owning shard (non-owners answer 0), while block
    // placement is genuinely partitioned across the nodes holding the data.
    if (replica->score_ > score_) {
      score_ = replica->score_;
    }
    if (replica->total_size_ > total_size_) {
      total_size_ = replica->total_size_;
    }
    blocks_.insert(blocks_.end(), replica->blocks_.begin(),
                   replica->blocks_.end());
  }
};

/**
 * GetContainedBlobs task - Get all blob names contained in a tag
 */
struct GetContainedBlobsTask : public clio::run::Task {
  IN TagId tag_id_;                          // Tag ID to query
  OUT std::vector<std::string> blob_names_;  // Vector of blob names in the tag

  // SHM constructor
  GetContainedBlobsTask() : clio::run::Task(), tag_id_(TagId::GetNull()) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit GetContainedBlobsTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const TagId &tag_id)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetContainedBlobs),
        tag_id_(tag_id) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kGetContainedBlobs;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(blob_names_);
  }

  /**
   * Copy from another GetContainedBlobsTask
   */
  void Copy(const ctp::ipc::FullPtr<GetContainedBlobsTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    blob_names_ = other->blob_names_;
  }

  /**
   * AggregateOut results from a replica task
   * Merges the blob_names_ vectors from multiple nodes
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<GetContainedBlobsTask>();
    // Merge blob names from replica into this task's blob_names_
    for (size_t i = 0; i < replica->blob_names_.size(); ++i) {
      blob_names_.push_back(replica->blob_names_[i]);
    }
  }
};

/**
 * TagQuery task - Query tags by regex pattern
 * New behavior:
 * - Accepts an input maximum number of tags to store (max_tags_). 0 means no
 *   limit.
 * - Returns a vector of tag names matching the query.
 * - total_tags_matched_ sums the total number of tags that matched the
 *   pattern across replicas during AggregateOut.
 */
struct TagQueryTask : public clio::run::Task {
  IN clio::run::priv::string tag_regex_;
  IN clio::run::u32 max_tags_;
  OUT clio::run::u64 total_tags_matched_;
  OUT std::vector<std::string> results_;
  // Packed TagId per matched tag, index-aligned with results_:
  // (major_ << 32) | minor_. Lets callers (e.g. the filesystem readdir) assign
  // a stable per-tag inode without a second round trip per entry.
  OUT std::vector<clio::run::u64> result_ids_;

  // SHM constructor
  TagQueryTask()
      : clio::run::Task(),
        tag_regex_(CLIO_PRIV_ALLOC),
        max_tags_(0),
        total_tags_matched_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit TagQueryTask(const clio::run::TaskId &task_id,
                                       const clio::run::PoolId &pool_id,
                                       const clio::run::PoolQuery &pool_query,
                                       const std::string &tag_regex,
                                       clio::run::u32 max_tags = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kTagQuery),
        tag_regex_(CLIO_PRIV_ALLOC, tag_regex),
        max_tags_(max_tags),
        total_tags_matched_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kTagQuery;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_regex_, max_tags_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(total_tags_matched_, results_, result_ids_);
  }

  /**
   * Copy from another TagQueryTask
   */
  void Copy(const ctp::ipc::FullPtr<TagQueryTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_regex_ = other->tag_regex_;
    max_tags_ = other->max_tags_;
    total_tags_matched_ = other->total_tags_matched_;
    results_ = other->results_;
    result_ids_ = other->result_ids_;
  }

  /**
   * AggregateOut results from multiple nodes
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<TagQueryTask>();
    // Sum total matched tags across replicas
    total_tags_matched_ += other->total_tags_matched_;

    // Append results (and their packed ids, in lockstep) up to max_tags_.
    for (size_t i = 0; i < other->results_.size(); ++i) {
      if (max_tags_ != 0 && results_.size() >= static_cast<size_t>(max_tags_))
        break;
      results_.push_back(other->results_[i]);
      if (i < other->result_ids_.size())
        result_ids_.push_back(other->result_ids_[i]);
    }
  }
};

/**
 * BlobQuery task - Query blobs by tag and blob regex patterns
 * New behavior:
 * - Accepts an input maximum number of blobs to store (max_blobs_). 0 means no
 *   limit.
 * - Returns a vector of pairs where each pair contains (tag_name, blob_name)
 *   for blobs matching the query.
 * - total_blobs_matched_ sums the total number of blobs that matched across
 *   replicas during AggregateOut.
 */
struct BlobQueryTask : public clio::run::Task {
  IN clio::run::priv::string tag_regex_;
  IN clio::run::priv::string blob_regex_;
  IN clio::run::u32 max_blobs_;
  OUT clio::run::u64 total_blobs_matched_;
  OUT std::vector<std::string> tag_names_;
  OUT std::vector<std::string> blob_names_;

  // SHM constructor
  BlobQueryTask()
      : clio::run::Task(),
        tag_regex_(CLIO_PRIV_ALLOC),
        blob_regex_(CLIO_PRIV_ALLOC),
        max_blobs_(0),
        total_blobs_matched_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit BlobQueryTask(const clio::run::TaskId &task_id,
                                        const clio::run::PoolId &pool_id,
                                        const clio::run::PoolQuery &pool_query,
                                        const std::string &tag_regex,
                                        const std::string &blob_regex,
                                        clio::run::u32 max_blobs = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kBlobQuery),
        tag_regex_(CLIO_PRIV_ALLOC, tag_regex),
        blob_regex_(CLIO_PRIV_ALLOC, blob_regex),
        max_blobs_(max_blobs),
        total_blobs_matched_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kBlobQuery;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_regex_, blob_regex_, max_blobs_);
  }

  /**
   * Serialize OUT and INOUT parameters
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(total_blobs_matched_, tag_names_, blob_names_);
  }

  /**
   * Copy from another BlobQueryTask
   */
  void Copy(const ctp::ipc::FullPtr<BlobQueryTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    tag_regex_ = other->tag_regex_;
    blob_regex_ = other->blob_regex_;
    max_blobs_ = other->max_blobs_;
    total_blobs_matched_ = other->total_blobs_matched_;
    tag_names_ = other->tag_names_;
    blob_names_ = other->blob_names_;
  }

  /**
   * AggregateOut results from multiple nodes
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<BlobQueryTask>();
    // Sum total matched blobs across replicas
    total_blobs_matched_ += other->total_blobs_matched_;

    // Append results up to max_blobs_ (if non-zero)
    for (size_t i = 0; i < other->tag_names_.size(); ++i) {
      if (max_blobs_ != 0 &&
          tag_names_.size() >= static_cast<size_t>(max_blobs_))
        break;
      tag_names_.push_back(other->tag_names_[i]);
      blob_names_.push_back(other->blob_names_[i]);
    }
  }
};

/**
 * FlushMetadataTask - Periodic task to flush tag/blob metadata to durable
 * storage
 */
struct FlushMetadataTask : public clio::run::Task {
  OUT clio::run::u64 entries_flushed_;

  /** SHM default constructor */
  FlushMetadataTask() : clio::run::Task(), entries_flushed_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit FlushMetadataTask(const clio::run::TaskId &task_node,
                                            const clio::run::PoolId &pool_id,
                                            const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kFlushMetadata),
        entries_flushed_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kFlushMetadata;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(entries_flushed_);
  }

  void Copy(const ctp::ipc::FullPtr<FlushMetadataTask> &other) {
    Task::Copy(other.template Cast<Task>());
    entries_flushed_ = other->entries_flushed_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<FlushMetadataTask>();
    // Each node flushes its own metadata shard, so the collective total is the
    // SUM (a whole-task copy clobbered it with the last replica's count).
    entries_flushed_ += replica->entries_flushed_;
  }
};

/** Durability argument of SetDurabilityTask (matches CoreDurability). */
GLOBAL_CROSS_CONST clio::run::u32 kCteDurabilityVolatile = 0;
GLOBAL_CROSS_CONST clio::run::u32 kCteDurabilityPersistent = 1;

/**
 * SetDurabilityTask - switch a core between volatile and persistent at
 * runtime. To persistent: refused with kCteVolatileTargetRc while any
 * volatile bdev is registered; otherwise the WAL (if metadata_log_path is
 * configured) is opened and a full snapshot written. To volatile: the WAL
 * stops. The change lasts until the core restarts, which uses the config.
 */
struct SetDurabilityTask : public clio::run::Task {
  IN clio::run::u32 durability_;   ///< kCteDurabilityVolatile / Persistent
  OUT clio::run::u32 previous_;    ///< the class before this call

  /** SHM default constructor */
  SetDurabilityTask()
      : clio::run::Task(), durability_(kCteDurabilityVolatile), previous_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit SetDurabilityTask(const clio::run::TaskId &task_node,
                                           const clio::run::PoolId &pool_id,
                                           const clio::run::PoolQuery &pool_query,
                                           clio::run::u32 durability)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSetDurability),
        durability_(durability),
        previous_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSetDurability;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(durability_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(previous_);
  }

  void Copy(const ctp::ipc::FullPtr<SetDurabilityTask> &other) {
    Task::Copy(other.template Cast<Task>());
    durability_ = other->durability_;
    previous_ = other->previous_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // OUT fields only (issue #915). With a broadcast, previous_ is whichever
    // container answered last; the return code carries any refusal.
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<SetDurabilityTask>();
    previous_ = replica->previous_;
  }
};

/**
 * FlushDataTask - Periodic task to flush data from volatile to non-volatile
 * targets
 */
struct FlushDataTask : public clio::run::Task {
  IN int target_persistence_level_;
  OUT clio::run::u64 bytes_flushed_;
  OUT clio::run::u64 blobs_flushed_;

  /** SHM default constructor */
  FlushDataTask()
      : clio::run::Task(),
        target_persistence_level_(1),
        bytes_flushed_(0),
        blobs_flushed_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit FlushDataTask(const clio::run::TaskId &task_node,
                                        const clio::run::PoolId &pool_id,
                                        const clio::run::PoolQuery &pool_query,
                                        int target_persistence_level = 1)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kFlushData),
        target_persistence_level_(target_persistence_level),
        bytes_flushed_(0),
        blobs_flushed_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kFlushData;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_persistence_level_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(bytes_flushed_, blobs_flushed_);
  }

  void Copy(const ctp::ipc::FullPtr<FlushDataTask> &other) {
    Task::Copy(other.template Cast<Task>());
    target_persistence_level_ = other->target_persistence_level_;
    bytes_flushed_ = other->bytes_flushed_;
    blobs_flushed_ = other->blobs_flushed_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<FlushDataTask>();
    // Each node flushes its own data, so the collective totals are SUMS.
    bytes_flushed_ += replica->bytes_flushed_;
    blobs_flushed_ += replica->blobs_flushed_;
  }
};

/**
 * SyncTagTask - fsync(2) for one tag: make every blob of the tag durable.
 *
 * Broadcast so every core container handles the blobs it owns (primaries,
 * shadows and persistent replicas alike). Each container moves any of those
 * blobs still on a tier below the persistence level to one at or above it,
 * syncs every bdev that holds their blocks, then syncs its metadata WAL. With
 * performance.fsync_mode "deferred" the container does nothing and reports
 * deferred_ = 1 so a caller can skip later syncs.
 */
/**
 * ListLocalBlobsTask - list the blobs a container holds (by tag id, not tag
 * name) whose names match a pattern. For modules that keep state in blobs
 * of nameless tags and must find it again after a restart.
 */
struct ListLocalBlobsTask : public clio::run::Task {
  IN clio::run::priv::string blob_regex_;  ///< full-match on blob names
  OUT std::vector<clio::run::u64> tag_ids_;  ///< packed (major << 32 | minor)
  OUT std::vector<std::string> blob_names_;  ///< parallel to tag_ids_

  /** SHM default constructor */
  ListLocalBlobsTask() : clio::run::Task(), blob_regex_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit ListLocalBlobsTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, const std::string &blob_regex)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kListLocalBlobs),
        blob_regex_(CLIO_PRIV_ALLOC, blob_regex) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kListLocalBlobs;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(blob_regex_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_ids_, blob_names_);
  }

  /** Copy from another ListLocalBlobsTask */
  void Copy(const ctp::ipc::FullPtr<ListLocalBlobsTask> &other) {
    Task::Copy(other.template Cast<Task>());
    blob_regex_ = other->blob_regex_;
    tag_ids_ = other->tag_ids_;
    blob_names_ = other->blob_names_;
  }

  /** AggregateOut: concatenate the per-container lists. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ListLocalBlobsTask>();
    tag_ids_.insert(tag_ids_.end(), other->tag_ids_.begin(),
                    other->tag_ids_.end());
    blob_names_.insert(blob_names_.end(), other->blob_names_.begin(),
                       other->blob_names_.end());
  }
};

/**
 * ListBlobStatsTask (Method::kListBlobStats) - read-only snapshot of the
 * per-blob placement and access metadata a reorganization policy scores from.
 *
 * Runs on the containers the PoolQuery reaches (a reorganizer uses Local, so
 * it sees its own container's map). Blobs are filtered to the slice
 * `std::hash(key) % num_shards_ == shard_id_`, so `num_shards_` cooperating
 * callers partition the blob space disjointly without each receiving the
 * whole map. num_shards_ of 0 or 1 returns every blob. Empty blobs and blobs
 * whose access timestamps are both still zero are skipped: a zero is a
 * sentinel, not a point in time (see the #792 note in the frecency policy).
 * The output vectors are parallel, one entry per blob.
 */
struct ListBlobStatsTask : public clio::run::Task {
  IN clio::run::u32 shard_id_;          ///< Slice this caller owns
  IN clio::run::u32 num_shards_;        ///< Number of cooperating slices
  OUT std::vector<clio::run::u64> tag_ids_;      ///< packed (major << 32 | minor)
  OUT std::vector<std::string> tag_names_;       ///< canonical name ("" if gone)
  OUT std::vector<std::string> blob_names_;      ///< blob name within the tag
  OUT std::vector<float> scores_;                ///< current placement score
  OUT std::vector<clio::run::u64> last_modified_;  ///< steady-clock ns
  OUT std::vector<clio::run::u64> last_read_;      ///< steady-clock ns
  OUT std::vector<clio::run::u64> access_counts_;  ///< Put+Get data ops
  OUT std::vector<clio::run::u64> sizes_;          ///< logical size in bytes

  /** SHM default constructor */
  ListBlobStatsTask() : clio::run::Task(), shard_id_(0), num_shards_(1) {}

  /**
   * Emplace constructor
   * @param task_id Unique task identifier
   * @param pool_id Core pool the task is addressed to
   * @param pool_query Routing (the reorganizer always passes Local)
   * @param shard_id Slice index owned by the caller, in [0, num_shards)
   * @param num_shards Number of cooperating slices (0 is treated as 1)
   */
  CTP_CROSS_FUN explicit ListBlobStatsTask(
      const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, clio::run::u32 shard_id,
      clio::run::u32 num_shards)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kListBlobStats),
        shard_id_(shard_id),
        num_shards_(num_shards) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kListBlobStats;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(shard_id_, num_shards_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tag_ids_, tag_names_, blob_names_, scores_, last_modified_, last_read_,
       access_counts_, sizes_);
  }

  /** Copy from another ListBlobStatsTask */
  void Copy(const ctp::ipc::FullPtr<ListBlobStatsTask> &other) {
    Task::Copy(other.template Cast<Task>());
    shard_id_ = other->shard_id_;
    num_shards_ = other->num_shards_;
    tag_ids_ = other->tag_ids_;
    tag_names_ = other->tag_names_;
    blob_names_ = other->blob_names_;
    scores_ = other->scores_;
    last_modified_ = other->last_modified_;
    last_read_ = other->last_read_;
    access_counts_ = other->access_counts_;
    sizes_ = other->sizes_;
  }

  /** AggregateOut: concatenate the per-container lists (parallel order kept). */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ListBlobStatsTask>();
    auto append = [](auto &dst, const auto &src) {
      dst.insert(dst.end(), src.begin(), src.end());
    };
    append(tag_ids_, other->tag_ids_);
    append(tag_names_, other->tag_names_);
    append(blob_names_, other->blob_names_);
    append(scores_, other->scores_);
    append(last_modified_, other->last_modified_);
    append(last_read_, other->last_read_);
    append(access_counts_, other->access_counts_);
    append(sizes_, other->sizes_);
  }
};

/** TagXattrTask::op_: insert or replace one key. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrSet = 0;
/** TagXattrTask::op_: read one key (found_ says whether it exists). */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrGet = 1;
/** TagXattrTask::op_: remove one key; an empty key removes every key. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrDel = 2;
/** TagXattrTask::op_: list keys, in order, after the cursor in key_. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrList = 3;
/** TagXattrTask::op_: a replica that missed changes gets the owner's present
 *  value of key_ (kTagXattrAbsent: the owner has none). Refused, with
 *  kTagXattrChangedHereRc, for a key changed here with kTagXattrStandIn. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrCatchUp = 4;

/** TagXattrTask::flags_ for kTagXattrSet: fail if the key exists. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrCreate = 0x1;
/** TagXattrTask::flags_ for kTagXattrSet: fail if the key is absent. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrReplace = 0x2;
/** TagXattrTask::flags_ for kTagXattrDel: fail if the key is absent. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrMustExist = 0x4;
/** TagXattrTask::flags_ for kTagXattrSet/Del: this container makes the change
 *  in place of an owner that is away. The key is marked, in the same log as
 *  the change, until the owner replaces it (kTagXattrCopy). */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrStandIn = 0x40;
/** TagXattrTask::flags_ for kTagXattrSet/Del: the owner's change, sent to a
 *  replica as it is made. Ends a mark of kTagXattrStandIn. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrCopy = 0x10;
/** TagXattrTask::flags_ for kTagXattrCatchUp: the owner has no such key. */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrAbsent = 0x20;
/** TagXattrTask::flags_ for kTagXattrSet: fail if this container holds
 *  anything of the tag, a key or a blob. For the first record of a tag id
 *  that was just made up: an id in use is never taken over (#1727). */
GLOBAL_CROSS_CONST clio::run::u32 kTagXattrNewTag = 0x8;

/** Tag xattr that marks the tag's blobs as deleted: a missing blob of the tag
 *  is answered with kBlobGoneRc. The value is the caller's. Unlike all other
 *  keys it outlives DelTag; only kTagXattrDel removes it. */
GLOBAL_CROSS_CONST char kTagGoneKey[] = "~gone";

/** TagXattr return code: kTagXattrCreate and the key exists, or
 *  kTagXattrNewTag and the tag is in use. */
static constexpr clio::run::u32 kTagXattrExistsRc = 17;   // EEXIST
/** TagXattr return code: kTagXattrReplace / kTagXattrMustExist and the key
 *  is absent. */
static constexpr clio::run::u32 kTagXattrMissingRc = 61;  // ENODATA
/** TagXattr return code: the key or value exceeds its limit. */
static constexpr clio::run::u32 kTagXattrTooBigRc = 7;    // E2BIG
/** TagXattr return code: an unknown op_. */
static constexpr clio::run::u32 kTagXattrBadOpRc = 22;    // EINVAL
/** TagXattr return code: kTagXattrCatchUp of a key this container changed
 *  itself in place of the owner; nothing was changed. */
static constexpr clio::run::u32 kTagXattrChangedHereRc = 116;  // ESTALE
/** Longest key a tag's xattr section accepts, in bytes. */
static constexpr size_t kTagXattrMaxKey = 255;
/** Largest value a tag's xattr section accepts, in bytes. */
static constexpr size_t kTagXattrMaxValue = 64 * 1024;

/**
 * TagXattrTask - one operation on a tag's xattr section: a key/value map
 * kept beside the tag's blobs, in memory on the container the task reaches
 * and logged one key at a time in that container's WAL. Keys and values are
 * opaque bytes. With PoolQuery::Dynamic the task goes to the container the
 * tag id hashes to; a caller that keeps its own placement (one writer per
 * tag) may route it explicitly instead.
 */
struct TagXattrTask : public clio::run::Task {
  IN TagId tag_id_;                   ///< Tag whose section is addressed
  IN clio::run::u32 op_;              ///< kTagXattrSet/Get/Del/List/CatchUp
  IN clio::run::u32 flags_;           ///< kTagXattrCreate/Replace/...
  IN clio::run::priv::string key_;    ///< Key; for List, the cursor
  INOUT clio::run::priv::string value_;  ///< Set: the value; Get: result
  IN clio::run::u32 max_keys_;        ///< List: page size (0 = all)
  OUT std::vector<std::string> keys_; ///< List: keys after the cursor. Get:
                                      ///< the key, if kTagXattrStandIn
                                      ///< changed it here
  OUT clio::run::u32 found_;          ///< Get: 1 if the key exists; List: 1
                                      ///< if keys remain after this page

  /** SHM default constructor */
  TagXattrTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        op_(kTagXattrGet),
        flags_(0),
        key_(CLIO_PRIV_ALLOC),
        value_(CLIO_PRIV_ALLOC),
        max_keys_(0),
        found_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit TagXattrTask(const clio::run::TaskId &task_id,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      const TagId &tag_id, clio::run::u32 op,
                                      clio::run::u32 flags,
                                      const std::string &key,
                                      const std::string &value,
                                      clio::run::u32 max_keys)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kTagXattr),
        tag_id_(tag_id),
        op_(op),
        flags_(flags),
        key_(CLIO_PRIV_ALLOC, key),
        value_(CLIO_PRIV_ALLOC, value),
        max_keys_(max_keys),
        found_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kTagXattr;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, op_, flags_, key_, value_, max_keys_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(value_, keys_, found_);
  }

  /** Copy from another TagXattrTask */
  void Copy(const ctp::ipc::FullPtr<TagXattrTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    op_ = other->op_;
    flags_ = other->flags_;
    key_ = other->key_;
    value_ = other->value_;
    max_keys_ = other->max_keys_;
    keys_ = other->keys_;
    found_ = other->found_;
  }

  /** AggregateOut: keep the answer of a container that found the key. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<TagXattrTask>();
    if (other->found_ && !found_) {
      found_ = other->found_;
      value_ = other->value_;
    }
    keys_.insert(keys_.end(), other->keys_.begin(), other->keys_.end());
  }
};

/** SyncTag return code: a persistent tier had no room for the tag's bytes. */
static constexpr clio::run::u32 kSyncNoSpaceRc = 28;  // ENOSPC
/** SyncTag return code: a device sync or a read of the tag's bytes failed. */
static constexpr clio::run::u32 kSyncIoRc = 5;  // EIO
/**
 * The worse of two SyncTag results. A lost node counts least: the caller
 * answers it by syncing again, and would then never hear of a failed write.
 * Next is a node that may go on serving old copies (kDropOwedRc: the bytes
 * themselves are safe), then a full store, which clears up once there is
 * space; the worst is any other failure, kDataAwayRc among them: written bytes
 * were dropped.
 * @param a a SyncTag return code
 * @param b another; a is kept if both are equally bad
 * @return a or b
 */
inline constexpr clio::run::u32 WorseSyncRc(clio::run::u32 a,
                                            clio::run::u32 b) {
  const auto rank = [](clio::run::u32 rc) {
    return rc == 0                ? 0
           : IsNodeLostRc(rc)     ? 1
           : rc == kDropOwedRc    ? 2
           : rc == kSyncNoSpaceRc ? 3
                                  : 4;
  };
  return rank(b) > rank(a) ? b : a;
}

/** SyncTagTask::sync_flags_: every durable replica of the tag's blobs was
 *  brought up to date by the module in front of the core (replication's
 *  barrier), so a blob with one at the persistence level needs no second
 *  durable copy of its primary (#1143). */
GLOBAL_CROSS_CONST clio::run::u32 kSyncReplicasCurrent = 0x1;
/** SyncTagTask::sync_flags_: the sync was broadcast, so every container of
 *  the pool is running it. A cache that holds copies on several containers
 *  then flushes only its own instead of asking every container again (one
 *  fsync was otherwise a broadcast of broadcasts). */
GLOBAL_CROSS_CONST clio::run::u32 kSyncFannedOut = 0x2;
/** SyncTagTask::sync_flags_: the caller keeps track of the failed writes it
 *  has reported (SyncTagTask::known_failures_). The sync then leaves the
 *  record of a failure where it is, for the other clients (#1732). */
GLOBAL_CROSS_CONST clio::run::u32 kSyncKnowsFailures = 0x4;
/** SyncTagTask::sync_flags_: land, do not sync. Only the shared-memory
 *  write-through cache handles it (it never forwards one): the container
 *  waits until every write buffered on its node before the task arrived has
 *  landed at its blob's owner, then returns. Nothing is made durable. A
 *  truncate sends it to every node before it cuts pages, so a page written
 *  before the truncate cannot land after the cut (#1662). An fsync sends it
 *  to its own node, so its file lands ahead of others' (#1821). Send it only
 *  to a pool of that module. */
GLOBAL_CROSS_CONST clio::run::u32 kSyncLandOnly = 0x8;
/** SyncTagTask::sync_flags_: hand over, do not flush. Every module does its
 *  part of the sync, but the core flushes no drive: what was written before
 *  the task survives the death of every process, not a power loss. For
 *  background saves, which an ordinary sync completes later. */
GLOBAL_CROSS_CONST clio::run::u32 kSyncHandOver = 0x10;
/** SyncTagTask::sync_flags_, with kSyncLandOnly: an fsync follows. If the
 *  file had much to land, the answer waits, for at most a few times as long
 *  as that took (kBigSyncPatience), until the other such files of the node
 *  have landed too. Their fsyncs then share one flush of the drives, where
 *  one flush per file would slow down what the others still write. */
GLOBAL_CROSS_CONST clio::run::u32 kSyncTogether = 0x20;

struct SyncTagTask : public clio::run::Task {
  IN TagId tag_id_;              ///< Tag whose blobs must become durable
  IN int min_persistence_;       ///< Minimum tier level; < 0 = config default
  IN clio::run::u32 sync_flags_; ///< kSyncReplicasCurrent
  /** With kSyncKnowsFailures: failures_ of earlier syncs that the caller has
   *  reported. Only another one fails this sync. */
  IN std::vector<clio::run::u64> known_failures_;
  OUT clio::run::u32 deferred_;  ///< 1 when fsync_mode is "deferred"
  OUT clio::run::u64 blobs_moved_;  ///< Blobs moved to a persistent tier
  OUT clio::run::u64 bdevs_synced_; ///< Devices synced (summed over nodes)
  /** Core containers that handled the sync (summed). 0 means a module in
   *  front of the core dropped it -- nothing was made durable. */
  OUT clio::run::u32 containers_;
  /** Wall-clock ns at which the latest peer the answering runtimes have
   *  declared dead was last heard from (the max over containers). Later
   *  than the start of a file's unsynced window means that node may have
   *  accepted, and lost, some of its unsynced bytes (issue #1133). */
  OUT clio::run::u64 liveness_change_ns_;
  /** How long before it answered (ns, its own clock) each container's
   *  runtime last declared a peer dead, dated to when that peer was last
   *  heard from; the min over containers, ~0 when none ever died. A
   *  DURATION, so a caller places the change on its own clock (its receive
   *  time minus this, which can only make the change look later) instead
   *  of comparing another node's wall clock with its own (#1494). */
  OUT clio::run::u64 liveness_age_ns_;
  /** One id per container that ever dropped an acknowledged write of this
   *  tag, naming its latest such drop. An fsync that sees an id for the
   *  first time must fail (#1592). Empty unless that happened. */
  OUT std::vector<clio::run::u64> dropped_ids_;
  /** The worst failure any container reported, lost nodes aside; 0 if none.
   *  A broadcast keeps only one return code, and a lost node's can replace a
   *  live node's failure, which that node reports only once (#1722). Read it
   *  through ResultRc(). */
  OUT clio::run::u32 data_rc_;
  /** With kSyncKnowsFailures: the failed writes this sync reports, one id
   *  per node at most, a loss first. The caller names them from then on. */
  OUT std::vector<clio::run::u64> failures_;
  /** 1 while a container's runtime holds a peer dead that answers again
   *  (IpcManager::DeathVerdictOpen): liveness_age_ns_ and a lost-node code
   *  may be withdrawn in a moment, so ask again before failing (#1764). */
  OUT clio::run::u32 verdict_open_;

  /** SHM default constructor */
  SyncTagTask()
      : clio::run::Task(),
        tag_id_(TagId::GetNull()),
        min_persistence_(-1),
        sync_flags_(0),
        deferred_(0),
        blobs_moved_(0),
        bdevs_synced_(0),
        containers_(0),
        liveness_change_ns_(0),
        liveness_age_ns_(~0ull),
        data_rc_(0),
        verdict_open_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit SyncTagTask(const clio::run::TaskId &task_id,
                                     const clio::run::PoolId &pool_id,
                                     const clio::run::PoolQuery &pool_query,
                                     const TagId &tag_id,
                                     int min_persistence = -1)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSyncTag),
        tag_id_(tag_id),
        min_persistence_(min_persistence),
        sync_flags_(0),
        deferred_(0),
        blobs_moved_(0),
        bdevs_synced_(0),
        containers_(0),
        liveness_change_ns_(0),
        liveness_age_ns_(~0ull),
        data_rc_(0),
        verdict_open_(0) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kSyncTag;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_id_, min_persistence_, sync_flags_, known_failures_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(deferred_, blobs_moved_, bdevs_synced_, containers_, liveness_change_ns_,
       liveness_age_ns_, dropped_ids_, data_rc_, failures_,
       verdict_open_);
  }

  /** Copy from another SyncTagTask */
  void Copy(const ctp::ipc::FullPtr<SyncTagTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_id_ = other->tag_id_;
    min_persistence_ = other->min_persistence_;
    sync_flags_ = other->sync_flags_;
    deferred_ = other->deferred_;
    blobs_moved_ = other->blobs_moved_;
    bdevs_synced_ = other->bdevs_synced_;
    containers_ = other->containers_;
    liveness_change_ns_ = other->liveness_change_ns_;
    liveness_age_ns_ = other->liveness_age_ns_;
    dropped_ids_ = other->dropped_ids_;
    data_rc_ = other->data_rc_;
    known_failures_ = other->known_failures_;
    failures_ = other->failures_;
    verdict_open_ = other->verdict_open_;
  }

  /** @return the sync's result: the worst failure of any container */
  clio::run::u32 ResultRc() const {
    return WorseSyncRc(GetReturnCode(), data_rc_);
  }

  /** AggregateOut: sums the counts; deferred if any container defers;
   *  the latest liveness change (and the youngest age); the worst failure. */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<SyncTagTask>();
    deferred_ |= replica->deferred_;
    verdict_open_ |= replica->verdict_open_;
    blobs_moved_ += replica->blobs_moved_;
    bdevs_synced_ += replica->bdevs_synced_;
    containers_ += replica->containers_;
    const clio::run::u32 rc = replica->ResultRc();
    if (!IsNodeLostRc(rc)) data_rc_ = WorseSyncRc(data_rc_, rc);
    if (replica->liveness_change_ns_ > liveness_change_ns_) {
      liveness_change_ns_ = replica->liveness_change_ns_;
    }
    if (replica->liveness_age_ns_ < liveness_age_ns_) {
      liveness_age_ns_ = replica->liveness_age_ns_;
    }
    dropped_ids_.insert(dropped_ids_.end(), replica->dropped_ids_.begin(),
                        replica->dropped_ids_.end());
    failures_.insert(failures_.end(), replica->failures_.begin(),
                     replica->failures_.end());
    // This runtime may have learned only from this very reply that its
    // sender restarted, after every container (the sender included, which
    // knows nothing of its old process) had stamped its answer.
    auto *ipc = CLIO_CPU_IPC;
    if (ipc != nullptr) {
      liveness_age_ns_ = std::min(liveness_age_ns_, ipc->LivenessAgeNs());
    }
  }
};

/**
 * One row in a SemanticSearchTask result vector. blob_name_ acts as
 * the "BlobId" within tag_id_ — CTE doesn't have a separate BlobId
 * type, blobs are addressed by (TagId, name).
 */
struct SemanticSearchResult {
  TagId tag_id_;
  std::string tag_name_;
  std::string blob_name_;
  double score_;  // BM25; higher = better

  SemanticSearchResult() : tag_id_(TagId::GetNull()), score_(0.0) {}
  SemanticSearchResult(const TagId &t, std::string tn, std::string n, double s)
      : tag_id_(t), tag_name_(std::move(tn)), blob_name_(std::move(n)), score_(s) {}

  template <typename Archive>
  void serialize(Archive &ar) {
    ar(tag_id_, tag_name_, blob_name_, score_);
  }
};

/**
 * SemanticSearchTask — keyword search over blob contents with BM25.
 *
 * Step 1: tag_regex_ AND blob_regex_ filter the candidate (tag, blob)
 *         pairs, exactly like BlobQuery.
 * Step 2: every candidate blob's bytes are tokenized into lowercase
 *         alphanumeric terms and BM25-scored against the same
 *         tokenization of query_text_.
 * Step 3: results are sorted descending by score and trimmed to k_.
 *
 * BM25 corpus statistics (avgdl, df) are computed over the matched
 * working set rather than the whole CTE — the query is "find the
 * best matches *within this regex slice*", not "rank against
 * everything CTE has ever seen".
 *
 * Regexes use std::regex_match (full-string) for parity with
 * BlobQueryTask. Use ".*pattern.*" for substring matching.
 */
struct SemanticSearchTask : public clio::run::Task {
  IN clio::run::priv::string tag_regex_;
  IN clio::run::priv::string blob_regex_;
  IN clio::run::priv::string query_text_;
  IN clio::run::u32 k_;
  OUT std::vector<SemanticSearchResult> results_;

  // SHM constructor
  SemanticSearchTask()
      : clio::run::Task(),
        tag_regex_(CLIO_PRIV_ALLOC),
        blob_regex_(CLIO_PRIV_ALLOC),
        query_text_(CLIO_PRIV_ALLOC),
        k_(10) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit SemanticSearchTask(const clio::run::TaskId &task_id,
                                             const clio::run::PoolId &pool_id,
                                             const clio::run::PoolQuery &pool_query,
                                             const std::string &tag_regex,
                                             const std::string &blob_regex,
                                             const std::string &query_text,
                                             clio::run::u32 k)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSemanticSearch),
        tag_regex_(CLIO_PRIV_ALLOC, tag_regex),
        blob_regex_(CLIO_PRIV_ALLOC, blob_regex),
        query_text_(CLIO_PRIV_ALLOC, query_text),
        k_(k) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kSemanticSearch;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_regex_, blob_regex_, query_text_, k_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(results_);
  }

  void Copy(const ctp::ipc::FullPtr<SemanticSearchTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_regex_ = other->tag_regex_;
    blob_regex_ = other->blob_regex_;
    query_text_ = other->query_text_;
    k_ = other->k_;
    results_ = other->results_;
  }

  /**
   * AggregateOut one replica's results into this (origin) task.
   *
   * SemanticSearch defaults to a Broadcast query, so every tag-owning
   * container runs BM25 over its own slice and returns its local top-k
   * (already sorted descending by score). AggregateOut is called once per
   * replica; it must MERGE those partial result sets and keep the global
   * top-k by score — not overwrite (the previous Copy() dropped every
   * replica but the last). Merge → sort descending by BM25 score → trim
   * to k_ (k_ == 0 means "no cap", keep all).
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<SemanticSearchTask>();
    if (other->results_.empty()) {
      return;
    }
    results_.insert(results_.end(), other->results_.begin(),
                    other->results_.end());
    std::sort(results_.begin(), results_.end(),
              [](const SemanticSearchResult &a, const SemanticSearchResult &b) {
                return a.score_ > b.score_;
              });
    if (k_ > 0 && results_.size() > k_) {
      results_.resize(k_);
    }
  }
};

/**
 * One row in a TemporalSearchTask result vector.
 */
struct TemporalSearchResult {
  TagId tag_id_;
  std::string tag_name_;
  std::string blob_name_;
  Timestamp last_modified_;  // epoch nanoseconds from blob metadata

  TemporalSearchResult() : tag_id_(TagId::GetNull()), last_modified_(0) {}
  TemporalSearchResult(const TagId &t, std::string tn, std::string n, Timestamp ts)
      : tag_id_(t), tag_name_(std::move(tn)), blob_name_(std::move(n)), last_modified_(ts) {}

  template <typename Archive>
  void serialize(Archive &ar) {
    ar(tag_id_, tag_name_, blob_name_, last_modified_);
  }
};

/**
 * TemporalSearchTask — find blobs by last-modified timestamp.
 *
 * Filters tags by tag_regex_ and blobs by blob_regex_, then returns
 * every matching blob whose last_modified_ falls within
 * [time_begin_, time_end_] (inclusive; 0 on either bound means
 * "no constraint on that side").  Results are sorted by ascending
 * last_modified_.  max_entries_ caps the output (0 = unlimited).
 *
 * The bounds and each result's last_modified_ are wall-clock epoch
 * nanoseconds; the handler converts the steady-clock blob timestamps
 * (SteadyToWallNs) before comparing (#1241).
 *
 * This is a pure metadata scan — no blob bytes are read.
 */
struct TemporalSearchTask : public clio::run::Task {
  IN clio::run::priv::string tag_regex_;
  IN clio::run::priv::string blob_regex_;
  IN Timestamp time_begin_;
  IN Timestamp time_end_;
  IN clio::run::u32 max_entries_;
  OUT std::vector<TemporalSearchResult> results_;

  // SHM constructor
  TemporalSearchTask()
      : clio::run::Task(),
        tag_regex_(CLIO_PRIV_ALLOC),
        blob_regex_(CLIO_PRIV_ALLOC),
        time_begin_(0),
        time_end_(0),
        max_entries_(0) {}

  // Emplace constructor
  CTP_CROSS_FUN explicit TemporalSearchTask(const clio::run::TaskId &task_id,
                                             const clio::run::PoolId &pool_id,
                                             const clio::run::PoolQuery &pool_query,
                                             const std::string &tag_regex,
                                             const std::string &blob_regex,
                                             Timestamp time_begin,
                                             Timestamp time_end,
                                             clio::run::u32 max_entries)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kTemporalSearch),
        tag_regex_(CLIO_PRIV_ALLOC, tag_regex),
        blob_regex_(CLIO_PRIV_ALLOC, blob_regex),
        time_begin_(time_begin),
        time_end_(time_end),
        max_entries_(max_entries) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kTemporalSearch;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(tag_regex_, blob_regex_, time_begin_, time_end_, max_entries_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(results_);
  }

  void Copy(const ctp::ipc::FullPtr<TemporalSearchTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tag_regex_ = other->tag_regex_;
    blob_regex_ = other->blob_regex_;
    time_begin_ = other->time_begin_;
    time_end_ = other->time_end_;
    max_entries_ = other->max_entries_;
    results_ = other->results_;
  }

  /**
   * AggregateOut one replica's results into this (origin) task.
   *
   * Like SemanticSearch, TemporalSearch defaults to a Broadcast query: every
   * tag-owning container returns its own oldest `max_entries_` blobs (sorted
   * ascending by last-modified timestamp). AggregateOut is called once per
   * replica; it must MERGE those partial sets and keep the global oldest
   * `max_entries_` — not overwrite (the previous Copy() dropped every replica
   * but the last). Merge → sort ascending by timestamp → trim to max_entries_
   * (max_entries_ == 0 means "no cap", keep all).
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<TemporalSearchTask>();
    if (other->results_.empty()) {
      return;
    }
    results_.insert(results_.end(), other->results_.begin(),
                    other->results_.end());
    std::sort(results_.begin(), results_.end(),
              [](const TemporalSearchResult &a, const TemporalSearchResult &b) {
                return a.last_modified_ < b.last_modified_;
              });
    if (max_entries_ > 0 && results_.size() > max_entries_) {
      results_.resize(max_entries_);
    }
  }
};

}  // namespace clio::cte::core

#endif  // WRPCTE_CORE_TASKS_H_
