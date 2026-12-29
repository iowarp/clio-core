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

#ifndef CLIO_RUNTIME_INCLUDE_CONTAINER_H_
#define CLIO_RUNTIME_INCLUDE_CONTAINER_H_

#include <atomic>
#include <cmath>
#include <clio_ctp/data_structures/serialization/global_serialize.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "clio_runtime/batch_groups.h"
#include "clio_runtime/commit_step.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/corwlock.h"
#include "clio_runtime/pool_query.h"
#include "clio_runtime/task.h"
#include "clio_runtime/task_archives.h"
#include "clio_runtime/task_cost.h"
#include "clio_runtime/local_task_archives.h"
#include "clio_runtime/task_stat_model.h"
#include "clio_runtime/types.h"
#include "clio_runtime/viz/viz_server.h"

// ABI fingerprint of the headers this TU is compiled against (generated at
// build time; see cmake/ClioAbiFingerprint.cmake). Exported by every ChiMod
// through get_chimod_abi() so ModuleManager can refuse a stale module. The
// fallback only matters for TUs outside the clio_run_cxx include set, which
// never define a ChiMod; a ChiMod built with it is refused at load time.
#if __has_include("clio_runtime/abi_fingerprint_generated.h")
#include "clio_runtime/abi_fingerprint_generated.h"
#endif
#ifndef CLIO_RUNTIME_ABI_FINGERPRINT
#define CLIO_RUNTIME_ABI_FINGERPRINT ""
#endif

// Forward declarations to avoid circular dependencies
namespace clio::run {
class WorkOrchestrator;
}

/**
 * Container Base Class with Default Implementations
 *
 * Provides default implementations of ChiContainer methods for simpler modules.
 * Modules can inherit from this class instead of ChiContainer to get basic
 * queue and lane management functionality out of the box.
 */

namespace clio::run {

/**
 * Monitor mode identifiers for task scheduling
 */
enum class MonitorModeId : u32 {
  kLocalSchedule = 0,   ///< Route task to local container queue lane
  kGlobalSchedule = 1,  ///< Coordinate global task distribution
  kEstLoad = 2,         ///< Estimate task execution time for waiting
};

/**
 * Queue identifier
 */
using QueueId = u32;

/**
 * Container - Base class for all containers
 *
 * Unified container class that provides all functionality for task processing,
 * monitoring, and scheduling. Replaces the previous ChiContainer/Container
 * split.
 */
class Container {
 public:
  static constexpr u32 CONTAINER_PLUG = BIT_OPT(u32, 0);

  /** RPC visibility, as a small bitfield. A "private" RPC rejects calls from
   *  external user clients; runtime-internal callers are always allowed. */
  struct MethodProperty {
    static constexpr u32 kPrivate = BIT_OPT(u32, 0);
    u32 bits_ = 0;
    bool IsPrivate() const { return (bits_ & kPrivate) != 0; }
  };

  PoolId pool_id_;         ///< The unique ID of this pool
  std::string pool_name_;  ///< The semantic name of this pool
  u32 container_id_;       ///< The logical ID of this container instance
  ctp::abitfield32_t flags_;  ///< Atomic bitfield for container state

  /** Group affinity map: TaskGroup id -> pinned Worker* */
  std::unordered_map<int64_t, Worker*> task_group_map_;
  /** Lock protecting task_group_map_ */
  CoRwLock task_group_lock_;

 protected:
  PoolQuery pool_query_;
  std::vector<float> method_model_;  ///< Per-method CPU coefficient: predicted_us = a * compute
  std::vector<float> method_mape_;   ///< Per-method CPU MAPE (exponential moving average)
  std::vector<float> method_model_wall_;  ///< Per-method wall clock coefficient "b"
  std::vector<float> method_mape_wall_;   ///< Per-method wall clock MAPE
  std::vector<std::string> method_names_;  ///< Per-method human-readable names
  float learning_rate_ = 0.2f;      ///< SGD learning rate for model updates
  /** Set by every model write, cleared once the weights have been written to
   *  disk, so the periodic flush skips containers that learned nothing since
   *  the last save. Atomic because task completions on many workers set it
   *  concurrently. */
  std::atomic<bool> model_dirty_{false};
  /** Default RPC visibility for this container (from compose
   *  container_visibility). */
  MethodProperty container_visibility_;
  /** Per-method visibility overrides keyed by method id (from compose
   *  container_rpc_acl). Built once in ConfigureAcl, then read-only — no
   *  locking needed on the enforcement hot path. */
  std::unordered_map<u32, MethodProperty> method_acl_;

 public:
  Container() = default;
  virtual ~Container() {
    // Note: Lane mappings are managed by WorkOrchestrator lifecycle
    // No explicit cleanup needed since lanes are mapped, not registered
  }

  /**
   * Initialize container with pool information
   * @param pool_id The unique ID of this pool
   * @param pool_name The semantic name of this pool (user-provided)
   * @param container_id The container ID (typically the node ID where this container exists)
   *
   * ChiMod runtime classes should override this method to initialize their client member.
   */
  virtual void Init(const PoolId& pool_id, const std::string& pool_name,
                    u32 container_id = 0) {
    pool_id_ = pool_id;
    pool_name_ = pool_name;
    container_id_ = container_id;
    flags_.Clear();
    pool_query_ = PoolQuery();  // Default pool query
    task_group_map_.clear();
  }

  /**
   * Initialize the per-method linear model table.
   * Called by autogenerated Init() after container setup.
   * Override to set custom initial coefficients per method.
   * @param max_method_id Size of model table (from Method::kMaxMethodId)
   */
  virtual void DefineModel(u32 max_method_id) {
    method_model_.resize(max_method_id, 1.0f);
    method_mape_.resize(max_method_id, 0.0f);
    method_model_wall_.resize(max_method_id, 1.0f);
    method_mape_wall_.resize(max_method_id, 0.0f);
    auto *config = CLIO_CONFIG_MANAGER;
    if (config) {
      learning_rate_ = config->GetLearningRate();
    }
  }

  /**
   * Set method names for model introspection.
   * Called by autogenerated Init() after DefineModel().
   * @param names Vector of method names indexed by method ID
   */
  void SetMethodNames(const std::vector<std::string>& names) {
    method_names_ = names;
  }

  /**
   * Configure per-RPC access control from a compose PoolConfig. Must be called
   * once after Init()/SetMethodNames() (so method_names_ is populated), before
   * the container serves tasks. Translates the name-keyed ACL into a
   * method_id-keyed map; afterwards the ACL state is read-only.
   * @param container_visibility default visibility (0 public, 1 private)
   * @param rpc_acl per-RPC overrides: method NAME -> 0 public / 1 private
   */
  void ConfigureAcl(u32 container_visibility,
                    const std::unordered_map<std::string, u32>& rpc_acl) {
    container_visibility_.bits_ =
        container_visibility ? MethodProperty::kPrivate : 0u;
    method_acl_.clear();
    for (const auto& kv : rpc_acl) {
      for (u32 id = 0; id < method_names_.size(); ++id) {
        if (method_names_[id] == kv.first) {
          method_acl_[id].bits_ = kv.second ? MethodProperty::kPrivate : 0u;
          break;
        }
      }
    }
  }

  /**
   * @return true if a caller may invoke `method_id`. Runtime-internal callers
   * (is_external == false) are always allowed. External user clients are
   * rejected when the method is private (per-method override if present, else
   * the container default visibility).
   */
  bool IsRpcAllowed(u32 method_id, bool is_external) const {
    if (!is_external) {
      return true;
    }
    auto it = method_acl_.find(method_id);
    const MethodProperty& mp =
        (it != method_acl_.end()) ? it->second : container_visibility_;
    return !mp.IsPrivate();
  }

  /**
   * Get live task statistics for THIS specific task instance.
   *
   * Receives a pointer to the actual task so the override can read its
   * payload-bearing fields (e.g. WriteTask::length_, PutBlobTask::size_)
   * and report the real I/O size for routing/scheduling. Returning a
   * static per-method estimate is almost never what callers want — the
   * scheduler routes "large I/O" tasks to I/O workers and "small/
   * metadata" tasks to the scheduler worker, and that decision needs the
   * actual byte count, not a placeholder constant.
   *
   * Default returns zeros; override in modules whose tasks carry
   * variable-size payloads.
   *
   * @param task Pointer to the task instance (must not be null; cast to
   *             the module's concrete task type to read payload fields).
   * @return TaskStat with compute/io_size/wall_time populated for this task.
   */
  virtual TaskStat GetTaskStats(const Task *task) const {
    (void)task;
    return TaskStat();
  }

  /**
   * OPT-IN inline (same-thread) execution for pure in-memory methods.
   *
   * A caller that is ALREADY on a worker thread and holds an in-process
   * container may invoke this instead of submitting a task, skipping the
   * whole enqueue -> other worker -> event-queue-completion round trip
   * (~20us). Only a method that is synchronous (no I/O, no co_await, no
   * suspension) and safe to run on ANY worker thread may be wired up here;
   * everything else must keep returning false so the caller falls back to
   * the normal task path. First user: bdev kAllocateBlocks, a pure block-
   * allocator call that was costing a full task round trip per fresh-blob
   * PutBlob (the dominant small-write cost: 4 KiB Put d64 39k -> 91k IOPS
   * when allocation is skipped entirely).
   *
   * @param method  The module's method id being requested inline.
   * @param in      Method-specific input (documented at the override).
   * @param out     Method-specific output (documented at the override).
   * @return true if the method was executed inline (out is valid);
   *         false if unsupported here — caller must submit the task instead.
   */
  virtual bool InlineOp(u32 method, void *in, void *out) {
    (void)method;
    (void)in;
    (void)out;
    return false;
  }

  /**
   * Predict CPU time: a * (compute + 1).
   *
   * The model is per CONTAINER (issue #994): the coefficients read here are
   * the ones this container's own completed tasks reinforced. Nothing is
   * shared with the pool's other containers on this node or with the static
   * container, so a container that backs a slower device (or was recovered
   * from another node) cannot drag its neighbours' predictions, and every
   * task begin/end touches only the container it ran on.
   *
   * @param method_id Method being executed
   * @param stat Task statistics from GetTaskStats()
   * @return Predicted CPU time in microseconds
   */
  float InferCpuTime(u32 method_id, const TaskStat &stat) const {
    float x = static_cast<float>(stat.compute_) + 1.0f;
    if (method_id < method_model_.size()) {
      return SanePrediction(method_model_[method_id] * x, x);
    }
    return x;
  }

  /**
   * Predict wall clock time: b * (wall_time + 1).
   * @param method_id Method being executed
   * @param stat Task statistics from GetTaskStats()
   * @return Predicted wall clock time in microseconds
   */
  float InferWallClockTime(u32 method_id, const TaskStat &stat) const {
    float x = SaneInput(stat.wall_time_) + 1.0f;
    if (method_id < method_model_wall_.size()) {
      return SanePrediction(method_model_wall_[method_id] * x, x);
    }
    return x;
  }

  /** Smallest coefficient a model keeps: an update that overshoots below
   *  zero (a large over-prediction with a high learning rate) lands here. */
  static constexpr float kMinModelCoef = 1.0e-6f;

  /**
   * A model coefficient that inference and learning can use. A NaN or
   * infinity (one bad sample makes every later update NaN, and it persists
   * in the saved model) becomes the seed 1.0; an overshoot below zero is
   * clamped to kMinModelCoef, keeping the direction of the update.
   * @param coef the stored or updated coefficient
   * @return a finite coefficient >= kMinModelCoef
   */
  static float SaneCoef(float coef) {
    if (!std::isfinite(coef)) return 1.0f;
    return coef < kMinModelCoef ? kMinModelCoef : coef;
  }

  /**
   * A model input (TaskStat field) clamped to a finite, non-negative value.
   * @param v the input
   * @return v, or 0 when it is negative or not finite
   */
  static float SaneInput(float v) {
    return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
  }

  /**
   * A prediction the scheduler can book: finite and non-negative.
   * @param pred the model's prediction (us)
   * @param x the model input it was computed from (fallback: one us per unit)
   * @return pred, or x when pred is unusable
   */
  static float SanePrediction(float pred, float x) {
    return (std::isfinite(pred) && pred >= 0.0f) ? pred : x;
  }

  /**
   * Whether a completed task's measurement may train a model. A negative or
   * non-finite time is a timer artifact, not a cost (a thread CPU timer read
   * on two threads when the task resumed on another worker).
   * @param pred the prediction made for it
   * @param real the measured time
   * @param x the model input
   * @return true if the sample is usable
   */
  static bool SaneSample(float pred, float real, float x) {
    return std::isfinite(pred) && std::isfinite(real) && real >= 0.0f &&
           std::isfinite(x) && x >= 1.0f;
  }

  /**
   * Update this container's CPU model coefficient after task completion.
   * SGD: a' <- a - LR * (e / x), where e = predicted - real.
   */
  void ReinforceCpuModel(u32 method_id, float pred_cpu, float real_cpu,
                         const TaskStat &stat) {
    if (method_id >= method_model_.size()) return;
    float lr = learning_rate_;
    float x = static_cast<float>(stat.compute_) + 1.0f;
    if (!SaneSample(pred_cpu, real_cpu, x)) return;
    float e = pred_cpu - real_cpu;
    method_model_[method_id] =
        SaneCoef(method_model_[method_id] - lr * (e / x));
    if (real_cpu > 0) {
      float ape = std::abs(e) / real_cpu;
      method_mape_[method_id] =
          (1.0f - lr) * method_mape_[method_id] + lr * ape;
    }
    model_dirty_.store(true, std::memory_order_relaxed);
  }

  /**
   * Update this container's wall clock model coefficient after task
   * completion. SGD: b' <- b - LR * (e / x), where e = predicted - real.
   */
  void ReinforceWallModel(u32 method_id, float pred_wall, float real_wall,
                          const TaskStat &stat) {
    if (method_id >= method_model_wall_.size()) return;
    float lr = learning_rate_;
    float x = SaneInput(stat.wall_time_) + 1.0f;
    if (!SaneSample(pred_wall, real_wall, x)) return;
    float e = pred_wall - real_wall;
    method_model_wall_[method_id] =
        SaneCoef(method_model_wall_[method_id] - lr * (e / x));
    if (real_wall > 0) {
      float ape = std::abs(e) / real_wall;
      method_mape_wall_[method_id] =
          (1.0f - lr) * method_mape_wall_[method_id] + lr * ape;
    }
    model_dirty_.store(true, std::memory_order_relaxed);
  }

  /**
   * Seed a method's CPU / wall-clock coefficient directly, bypassing SGD.
   * For modules that restore their own measured device profile at Create time
   * (bdev does this from its perf-stats file) so inference starts warm instead
   * of at the 1.0 seed. Writes land on THIS container only.
   */
  void SetMethodCpuCoef(u32 method_id, float coef) {
    if (method_id >= method_model_.size()) return;
    method_model_[method_id] = SaneCoef(coef);
    model_dirty_.store(true, std::memory_order_relaxed);
  }
  void SetMethodWallCoef(u32 method_id, float coef) {
    if (method_id >= method_model_wall_.size()) return;
    method_model_wall_[method_id] = SaneCoef(coef);
    model_dirty_.store(true, std::memory_order_relaxed);
  }

  /**
   * Snapshot this container's per-method weights, keyed by method name, for
   * persistence or introspection. Defined in task_stat_model.cc.
   */
  TaskStatModelSnapshot ExportModel() const;

  /**
   * Overwrite this container's weights from a previously saved snapshot,
   * matching entries by method NAME. Methods missing from the snapshot keep
   * whatever DefineModel seeded; names the binary no longer defines are
   * ignored. Defined in task_stat_model.cc.
   * @return number of methods restored.
   */
  size_t ImportModel(const TaskStatModelSnapshot &snapshot);

  /** @return true if this container's model has been updated since the last
   *  ClearModelDirty() — used to skip rewriting an unchanged model file. */
  bool IsModelDirty() const {
    return model_dirty_.load(std::memory_order_relaxed);
  }
  /** Mark this container's weights as persisted. */
  void ClearModelDirty() {
    model_dirty_.store(false, std::memory_order_relaxed);
  }

  /**
   * Get the MAPE for a given method.
   * @param method_id Method to query
   * @return MAPE as a fraction (0.0 = perfect, 1.0 = 100% error)
   */
  float GetMethodMape(u32 method_id) const {
    if (method_id < method_mape_.size()) {
      return method_mape_[method_id];
    }
    return 0.0f;
  }

  // Model accessors: this container's own weights, i.e. exactly what the
  // scheduler uses for tasks routed to it.
  const std::vector<float>& GetMethodModel() const { return method_model_; }
  const std::vector<float>& GetMethodMapeVec() const { return method_mape_; }
  const std::vector<float>& GetMethodModelWall() const {
    return method_model_wall_;
  }
  const std::vector<float>& GetMethodMapeWallVec() const {
    return method_mape_wall_;
  }
  const std::vector<std::string>& GetMethodNames() const { return method_names_; }
  float GetLearningRate() const { return learning_rate_; }

  /** Mark container as plugged (no new tasks accepted) */
  void SetPlugged() { flags_.SetBits(CONTAINER_PLUG); }

  /** Check if container is plugged */
  bool IsPlugged() const { return flags_.Any(CONTAINER_PLUG) != 0; }

  /**
   * Schedule a task by resolving its PoolQuery before routing.
   * Called from RouteTask on the static container (no container state).
   * Override in chimods to implement dynamic scheduling logic (e.g.,
   * checking local caches, hashing blob names to containers).
   * Default: returns the task's existing pool_query_ unchanged.
   *
   * @param task Full pointer to the task being scheduled
   * @return The PoolQuery to use for routing this task
   */
  virtual PoolQuery ScheduleTask(
      const clio::run::shared_ptr<Task> &task) {
    return task->pool_query_;
  }

  /**
   * Execute a method on a task - must be implemented by derived classes
   *
   * This method returns TaskResume to support C++20 coroutine-based execution.
   * The returned TaskResume holds the coroutine handle that the worker uses
   * to suspend and resume task execution. The RunContext is obtained inside
   * handlers via clio::run::GetCurrentRunContext() (the worker sets it before
   * every Run/resume), so it is no longer a parameter.
   */
  virtual TaskResume Run(u32 method,
                         clio::run::shared_ptr<Task> task_ptr) = 0;

  /**
   * Get remaining work count for this container - PURE VIRTUAL
   * Must be implemented by all derived container classes
   * @return Number of work units remaining in this container
   */
  virtual u64 GetWorkRemaining() const = 0;

  /**
   * Update work count for a task - should be overridden by derived classes
   * @param task_ptr Task being executed
   * @param rctx Current run context
   * @param increment Work count change (positive or negative)
   */
  virtual void UpdateWork(clio::run::shared_ptr<Task> &task_ptr,
                          i64 increment) {
    // Default: no work tracking
    (void)task_ptr;
    (void)increment;  // Suppress unused warnings
  }

  /**
   * Restart container on the SAME node after a brief shutdown.
   * Called during warm-start via RestartContainers / Compose pathway.
   * Aims to rebuild metadata only (data assumed intact on local storage).
   * Default: calls Init. Override to reload metadata from WAL/config.
   */
  virtual void Restart(const PoolId& pool_id, const std::string& pool_name,
                       u32 container_id = 0) {
    Init(pool_id, pool_name, container_id);
  }

  /**
   * Schedule which node should host recovery of this container.
   * Called on the LEADER node's local_container_ during ComputeRecoveryPlan.
   * Default: return static_cast<u32>(-1) to let the admin choose at random.
   * Override to direct recovery to a specific node (e.g., nearest replica).
   * @return Destination node ID, or static_cast<u32>(-1) for random placement
   */
  virtual u32 ScheduleRecover() {
    return static_cast<u32>(-1);
  }

  /**
   * Recover container after node failure onto a DIFFERENT node.
   * Called on the DESTINATION node during RecoverContainers.
   * Aims to reconstruct both data and metadata from replicas/checkpoints.
   * Default: calls Init (clean slate). Override for state restoration.
   * @param pool_id The pool this container belongs to
   * @param pool_name The pool name
   * @param container_id The container ID being recovered
   */
  virtual void Recover(const PoolId& pool_id, const std::string& pool_name,
                       u32 container_id = 0) {
    Init(pool_id, pool_name, container_id);
  }

  /**
   * Expand container to accommodate a new node in the cluster
   * Called when a new node is registered via Admin::AddNode.
   * Default implementation is a no-op.
   * Override to re-partition data or update routing when nodes join.
   * @param new_host The newly registered host
   */
  virtual void Expand(const Host& new_host) {
    (void)new_host;
  }

  /**
   * Migrate this container's data to a destination node
   * Called during container migration. Override to serialize and transfer state.
   * Default implementation is a no-op.
   * @param dest_node_id The node ID to migrate to
   */
  virtual void Migrate(u32 dest_node_id) {
    (void)dest_node_id;
  }

  /**
   * Register this ChiMod's web-dashboard routes.
   *
   * Called TWICE-over: once at module-load time on a throwaway
   * default-constructed prototype instance (ModuleManager::LoadChiMod) -- so a
   * module's pages and its /api/mod/<mod>/create form exist BEFORE any pool of
   * the module does -- and again per container by
   * PoolManager::RegisterContainer (a no-op thanks to first-wins route
   * registration). The ChiMod's `viz/` asset directory (if it ships one) is
   * mounted at /viz/<mod_name> by the same hooks, so an override only needs to
   * add the endpoints its pages fetch:
   *
   *   void RegisterViz(viz::VizServer &viz, const std::string &mod) override {
   *     viz.AddRoute({"GET", "/api/mod/" + mod + "/{pool}/stats", mod,
   *                   "Per-pool device stats",
   *                   [](const viz::Request &req, viz::Response &resp) { ... }});
   *   }
   *
   * Registration is idempotent: the first (method, path) wins, so being called
   * once per container (and once per pool of the same ChiMod) is harmless.
   *
   * Handlers run on the dashboard's own HTTP thread pool, NOT on a worker: they
   * may read node-local manager state and may submit a task and wait on its
   * Future, but they are not coroutines and must not co_await.
   *
   * Because the load-time call runs on an UNINITIALIZED prototype that is
   * destroyed immediately after, neither this method's body nor any handler it
   * registers may read container state or capture `this`. Capture by value and
   * reach state through the manager singletons or a locally-constructed
   * client (Client(pool_id) resolved from the request), as above. A module
   * that violates this and captures `this` must call
   * viz.RemoveModule(mod_name) before the container dies, or a later request
   * runs the handler over freed memory.
   *
   * @param viz The node-local viz server / route registry
   * @param mod_name This container's ChiMod name (what get_chimod_name()
   *                 reports, and the name its assets are mounted under)
   */
  virtual void RegisterViz(viz::VizServer &viz, const std::string &mod_name) {
    (void)viz;
    (void)mod_name;
  }

  /**
   * Called after the GPU container for this pool has been allocated and
   * registered with the GPU work orchestrator (and the orchestrator has been
   * resumed). Override to send GPU-init tasks that must arrive after the
   * GPU container is registered (e.g., bdev's UpdateTask).
   * Default implementation is a no-op.
   */
  virtual void PostGpuContainerCreate() {}

  /**
   * The pool this container forwards requests to when it sits in a module
   * chain (an interposer's next pool). Lets the runtime walk a chain from
   * its top to the pool at its bottom without knowing any module's config.
   * @return the next pool, or a null PoolId when this container does not
   *         forward (the bottom of a chain, or a standalone module)
   */
  virtual PoolId GetNextPool() const { return PoolId::GetNull(); }

  /**
   * The pool that takes this pool's traffic once it is unplugged (stopped or
   * removed). When non-null, destroying this pool leaves a redirect behind:
   * tasks still addressed to it -- from pools stacked above it that were
   * never reconfigured -- are routed to the successor instead of failing.
   * Opt-in, unlike GetNextPool: only a module whose next pool speaks its
   * full interface and holds a superset of its data may name one (a cache
   * over its backing store; not a compressor, whose next pool holds
   * transformed bytes).
   * @return the successor pool, or a null PoolId for no redirect
   */
  virtual PoolId GetUnplugSuccessor() const { return PoolId::GetNull(); }

  /**
   * Containers of this pool that may refuse a write because they can't tell
   * what they hold. A cache above must not acknowledge a write for them
   * before they have taken it.
   * @return bit i set: container i (ids below 64)
   */
  virtual u64 UnsureContainers() { return 0; }

  /**
   * Have a step done before every commit of this container: a change is made
   * durable only after the steps that ran since it was made have succeeded.
   * For a container that commits (the CTE core); any other ignores the step.
   * @param step the step; the caller closes it when it goes away
   */
  virtual void AddCommitStep(const std::shared_ptr<CommitStep> &step) {
    (void)step;
  }

  /**
   * Fill the OUT fields of a create task that found this pool already
   * existing. Get-or-create on an existing pool never runs the module's
   * Create, so without this hook a later caller would receive only the
   * params it sent. Called on the node that answered the create, only when
   * the task names this pool's ChiMod.
   * @param create_task the create task (an admin::CreatePoolFields)
   */
  virtual void FillExistingCreate(Task *create_task) { (void)create_task; }

  /**
   * Serialize task parameters for network transfer (unified method)
   * Must be implemented by derived classes
   * Uses switch-case structure based on method ID to dispatch to appropriate serialization
   * @param method The method ID to serialize
   * @param archive SaveTaskArchive configured with srl_mode (true=In, false=Out)
   * @param task_ptr Full pointer to the task to serialize
   */
  virtual void SaveTask(u32 method, SaveTaskArchive& archive,
                        clio::run::shared_ptr<Task> &task_ptr) = 0;

  /**
   * Deserialize task parameters into an existing task from network transfer
   * Must be implemented by derived classes
   * Uses switch-case structure based on method ID to dispatch to appropriate deserialization
   * Does not allocate - assumes task_ptr is already allocated
   * @param method The method ID to deserialize
   * @param archive LoadTaskArchive configured with srl_mode (true=In, false=Out)
   * @param task_ptr Full pointer to the pre-allocated task to load into
   */
  virtual void LoadTask(u32 method, LoadTaskArchive& archive,
                        clio::run::shared_ptr<Task> &task_ptr) = 0;

  /**
   * Allocate and deserialize task parameters from network transfer
   * Wrapper that calls NewTask followed by LoadTask
   * @param method The method ID to deserialize
   * @param archive LoadTaskArchive configured with srl_mode (true=In, false=Out)
   * @return Full pointer to the newly allocated and deserialized task
   */
  virtual clio::run::shared_ptr<Task> AllocLoadTask(u32 method, LoadTaskArchive& archive) = 0;

  /**
   * Deserialize task input parameters into an existing task using LocalSerialize
   * Must be implemented by derived classes
   * Uses switch-case structure based on method ID to dispatch to appropriate deserialization
   * Does not allocate - assumes task_ptr is already allocated
   * @param method The method ID to deserialize
   * @param archive DefaultLoadArchive for deserializing inputs
   * @param task_ptr Full pointer to the pre-allocated task to load into
   */
  virtual void LocalLoadTask(u32 method, DefaultLoadArchive& archive,
                             clio::run::shared_ptr<Task> &task_ptr) = 0;

  /**
   * Allocate and deserialize task input parameters using LocalSerialize
   * Wrapper that calls NewTask followed by LocalLoadTask
   * @param method The method ID to deserialize
   * @param archive DefaultLoadArchive for deserializing inputs
   * @return Full pointer to the newly allocated and loaded task
   */
  virtual clio::run::shared_ptr<Task> LocalAllocLoadTask(u32 method, DefaultLoadArchive& archive) = 0;

  /**
   * Serialize task output parameters using LocalSerialize (for local transfers)
   * Must be implemented by derived classes
   * Uses switch-case structure based on method ID to dispatch to appropriate serialization
   * @param method The method ID to serialize
   * @param archive DefaultSaveArchive for serializing outputs
   * @param task_ptr Full pointer to the task to save outputs from
   */
  virtual void LocalSaveTask(u32 method, DefaultSaveArchive& archive,
                              clio::run::shared_ptr<Task> &task_ptr) = 0;

  /**
   * Create a new copy of a task (deep copy for distributed execution) - must be
   * implemented by derived classes Uses switch-case structure based on method
   * ID to dispatch to appropriate task type copying
   * @param method The method ID for the task type
   * @param orig_task_ptr Full pointer to the original task
   * @param deep Whether to perform a deep copy
   * @return Full pointer to the newly created copy
   */
  CTP_DLL virtual clio::run::shared_ptr<Task> NewCopyTask(u32 method,
                                                    clio::run::shared_ptr<Task> &orig_task_ptr,
                                                    bool deep) = 0;

  /**
   * Create a new task of the specified method type
   * Must be implemented by derived classes
   * Uses switch-case structure based on method ID to dispatch to appropriate task type allocation
   * @param method The method ID for the task type to create
   * @return Full pointer to the newly allocated task (cast to base Task type)
   */
  CTP_DLL virtual clio::run::shared_ptr<Task> NewTask(u32 method) = 0;

  /**
   * AggregateOut replica OUTPUTS into the origin task via Container dispatch
   * (a.k.a. AggregateOut). This is the existing output-merge semantics: every
   * chimod's per-task AggregateOut() merges OUT fields of a replica into the
   * origin (used by the replica/gather path in RecvOutAggregate and by the
   * ManyToOne result broadcast).
   * Replaces virtual Task::AggregateOut to avoid vtable on Task
   * @param method The method ID for proper task type casting
   * @param orig_task The origin task to aggregate into
   * @param replica_task The replica task to aggregate from
   */
  virtual void AggregateOut(u32 method, clio::run::shared_ptr<Task> &orig_task,
                          const clio::run::shared_ptr<Task>& replica_task) = 0;

  /**
   * AggregateOut member INPUTS into a collective aggregate task (ManyToOne).
   * Combines the IN fields of a batched member into the synthetic aggregate
   * task that will run once for the whole batch. Distinct from AggregateOut
   * (AggregateOut), which merges OUT fields. Default is a no-op: with no
   * override the aggregate runs as a copy of the first member (e.g. a barrier
   * / dedup collective). Chimods whose collective combines inputs (sum, max,
   * concat, ...) override this. Dispatched per method by the chimod.
   * @param method The method ID for proper task type casting
   * @param agg_task The synthetic aggregate task to combine into
   * @param member_task A batched member whose inputs are folded in
   */
  virtual void AggregateIn(u32 method, clio::run::shared_ptr<Task> &agg_task,
                           const clio::run::shared_ptr<Task>& member_task) {
    (void)method;
    (void)agg_task;
    (void)member_task;
  }

  // ---- issue #820: worker-local task batching ----------------------------
  //
  // A worker may collect a bounded run of ready tasks and give a container the
  // chance to COALESCE them before any of them executes: N independent tasks
  // become a minimal set of merged tasks, each completing the parents it
  // subsumed. This is not the ManyToOne collective in BatchManager (which
  // reduces N inputs to 1 and broadcasts one result back); here the output is
  // a *subset* of tasks and each carries a different parent set.
  //
  // Both hooks default to "not batchable" / "nothing to do", so a container
  // that does not opt in behaves exactly as before.

  /**
   * Offer `task` to this container's batching policy.
   *
   * Return true to take ownership: the task has been parked in `groups` under
   * whatever key the container chose, and the worker will NOT execute it now.
   * Return false to decline, and the worker runs it as-is.
   *
   * @param method   the task's method id
   * @param task     the candidate (already routed ExecHere, so it is local)
   * @param groups   the worker's per-key parking area, reused across phases
   */
  virtual bool BuildBatch(u32 method, const clio::run::shared_ptr<Task> &task,
                          BatchGroups &groups) {
    (void)method;
    (void)task;
    (void)groups;
    return false;
  }

  /**
   * Collapse everything parked in `groups` into merged tasks and hand each to
   * `sink`, naming the parent tasks it completes. Called once per phase after
   * all BuildBatch offers. The container must leave `groups` empty.
   */
  virtual void SmashBatch(BatchGroups &groups, BatchSink &sink) {
    (void)groups;
    (void)sink;
  }

  // NOTE: There is no DelTask virtual. Tasks are clio::run::shared_ptr handles
  // freed automatically (RAII) when their last owner drops. Type-correct
  // destruction is guaranteed by the type-erased deleter in the control header.
};

/**
 * Container Client Interface (Client-Side)
 *
 * Minimal client interface for task submission.
 * Executes in user processes, performs only task allocation and queueing.
 */
class ContainerClient {
 public:
  PoolId pool_id_;  ///< The unique ID of the pool this client connects to
  u32 return_code_; ///< Return code from the last Create operation (0=success, non-zero=error)
  /** Pools this client creates are recorded in each node's pool log and
   *  re-created when the node restarts (see SetPersistent). */
  bool persist_create_ = false;

  /**
   * Make the pools this client creates durable: each node records the
   * create in its pool log and re-creates its container after a restart --
   * the API counterpart of `restart: true` on a compose pool. Off by
   * default, so test and benchmark pools are never resurrected.
   * @param v true to persist later creates
   */
  CTP_CROSS_FUN void SetPersistent(bool v) { persist_create_ = v; }

  /**
   * Default constructor
   */
  CTP_CROSS_FUN ContainerClient() : pool_id_(), return_code_(0) {}

#if CTP_IS_HOST
  /**
   * Initialize client with pool ID
   * @param pool_id Pool identifier to connect to
   */
  virtual void Init(const PoolId& pool_id) {
    pool_id_ = pool_id;
    return_code_ = 0;
  }

  /**
   * Virtual destructor
   */
  virtual ~ContainerClient() = default;
#else
  /**
   * Initialize client with pool ID (GPU version, non-virtual)
   * @param pool_id Pool identifier to connect to
   */
  CTP_GPU_FUN void Init(const PoolId& pool_id) {
    pool_id_ = pool_id;
    return_code_ = 0;
  }
#endif

  /**
   * Serialization support
   */
  template <typename Ar>
  void serialize(Ar& ar) {
    ar(pool_id_, return_code_);
  }

  /**
   * Check if the client's pool ID is null/invalid
   * @return true if pool_id_ is null, false otherwise
   */
  bool IsNull() const {
    return pool_id_.IsNull();
  }

  /**
   * Get the return code from the last Create operation
   * @return Return code (0=success, non-zero=error)
   */
  u32 GetReturnCode() const {
    return return_code_;
  }

  /**
   * Set the return code for the client
   * @param return_code Return code to set (0=success, non-zero=error)
   */
  void SetReturnCode(u32 return_code) {
    return_code_ = return_code;
  }

 protected:
  /**
   * Helper method to allocate a new task
   * @param args Arguments for task construction
   * @return Full pointer to allocated task
   */
  template <typename TaskT, typename... Args>
  clio::run::shared_ptr<TaskT> AllocateTask(MemorySegment segment, Args&&... args);
};

}  // namespace clio::run

/**
 * ChiMod Entry Point Macros
 *
 * These macros must be used in the runtime implementation file to
 * export the required C symbols for dynamic loading.
 */

extern "C" {
// Required ChiMod entry points
typedef clio::run::Container* (*alloc_chimod_t)();
typedef clio::run::Container* (*new_chimod_t)(const clio::run::PoolId* pool_id,
                                        const char* pool_name);
typedef const char* (*get_chimod_name_t)(void);
typedef void (*destroy_chimod_t)(clio::run::Container* container);
typedef const char* (*get_chimod_abi_t)(void);
}

/**
 * Macro to define ChiMod entry points in runtime source file (deprecated)
 *
 * Usage: CLIO_CHIMOD_CC(MyContainerClass, "my_chimod_name")
 * Note: Use CLIO_TASK_CC instead for new modules
 */
#define CLIO_CHIMOD_CC(CONTAINER_CLASS, MOD_NAME)                    \
  extern "C" {                                                       \
  clio::run::Container* alloc_chimod() {                                   \
    return reinterpret_cast<clio::run::Container*>(new CONTAINER_CLASS()); \
  }                                                                  \
                                                                     \
  clio::run::Container* new_chimod(const clio::run::PoolId* pool_id,             \
                             const char* pool_name) {                \
    clio::run::Container* container =                                      \
        reinterpret_cast<clio::run::Container*>(new CONTAINER_CLASS());    \
    /* Initialization is handled by the container's Create method */ \
    return container;                                                \
  }                                                                  \
                                                                     \
  const char* get_chimod_name() { return MOD_NAME; }                 \
                                                                     \
  void destroy_chimod(clio::run::Container* container) {                   \
    delete reinterpret_cast<CONTAINER_CLASS*>(container);            \
  }                                                                  \
                                                                     \
  const char* get_chimod_abi() { return CLIO_RUNTIME_ABI_FINGERPRINT; } \
                                                                     \
  static bool is_clio_chimod_ = true;                            \
  }
// Backward-compat alias (clio_run rebrand). External code that still
// uses the legacy CHI_* spelling keeps working unchanged.

/**
 * Macro to define ChiMod entry points for task-based modules
 *
 * Usage: CLIO_TASK_CC(MyContainerClass)
 * This macro provides a cleaner interface for modules that use the Container
 * base class. The ChiMod name is automatically retrieved from
 * CONTAINER_CLASS::CreateParams::chimod_lib_name.
 */
#define CLIO_TASK_CC(CONTAINER_CLASS)                                \
  extern "C" {                                                       \
  clio::run::Container* alloc_chimod() {                                   \
    return reinterpret_cast<clio::run::Container*>(new CONTAINER_CLASS()); \
  }                                                                  \
                                                                     \
  clio::run::Container* new_chimod(const clio::run::PoolId* pool_id,             \
                             const char* pool_name) {                \
    auto* container = new CONTAINER_CLASS();                         \
    /* Initialization is handled by the container's Create method */ \
    return reinterpret_cast<clio::run::Container*>(container);             \
  }                                                                  \
                                                                     \
  const char* get_chimod_name() {                                    \
    return CONTAINER_CLASS::CreateParams::chimod_lib_name;           \
  }                                                                  \
                                                                     \
  void destroy_chimod(clio::run::Container* container) {                   \
    delete reinterpret_cast<CONTAINER_CLASS*>(container);            \
  }                                                                  \
                                                                     \
  const char* get_chimod_abi() { return CLIO_RUNTIME_ABI_FINGERPRINT; } \
                                                                     \
  static bool is_clio_chimod_ = true;                            \
  }
// Backward-compat alias (clio_run rebrand). External code that still
// uses the legacy CHI_* spelling keeps working unchanged.


/**
 * Macro to define a module's client entry points, in its client source file
 * (#1509). ModuleManager::ClientLoadModule resolves these from the client
 * library the runtime names for a pool, so a client process can talk to a
 * pool without linking, or naming, the module that implements it.
 *
 * Usage: CLIO_CLIENT_CC(my_module::Client)
 */
#define CLIO_CLIENT_CC(CLIENT_CLASS)                                  \
  extern "C" {                                                        \
  clio::run::ContainerClient* alloc_chimod_client() {                 \
    return static_cast<clio::run::ContainerClient*>(new CLIENT_CLASS()); \
  }                                                                   \
                                                                      \
  void destroy_chimod_client(clio::run::ContainerClient* client) {    \
    delete client;                                                    \
  }                                                                   \
                                                                      \
  const char* get_chimod_client_abi() {                               \
    return CLIO_RUNTIME_ABI_FINGERPRINT;                              \
  }                                                                   \
  }

#endif  // CLIO_RUNTIME_INCLUDE_CONTAINER_H_
