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

#ifndef ADMIN_TASKS_H_
#define ADMIN_TASKS_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/config_manager.h>
#include <clio_ctp/memory/allocator/malloc_allocator.h>
#if CTP_IS_HOST
#include <yaml-cpp/yaml.h>
#include "clio_ctp/data_structures/serialization/global_serialize.h"
#include <unordered_map>
#endif
#include <cstring>

#include "autogen/admin_methods.h"

/**
 * Task struct definitions for Admin ChiMod
 *
 * Critical ChiMod for managing ChiPools and runtime lifecycle.
 * Responsible for pool creation/destruction and runtime shutdown.
 */

namespace clio::run::admin {

/**
 * CreateParams for admin chimod
 * Contains configuration parameters for admin container creation
 */
struct CreateParams {
  // Admin-specific parameters can be added here
  // For now, admin doesn't need special parameters beyond the base ones

  // Required: chimod library name for module manager
  static constexpr const char *chimod_lib_name = "clio_admin";

  // Default constructor
  CreateParams() = default;

  // Serialization support
  template <class Archive>
  void serialize(Archive &ar) {
    // No additional fields to serialize for admin
  }

  /**
   * Load configuration from PoolConfig (for compose mode)
   * @param pool_config Pool configuration from compose section
   */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    // Admin doesn't have additional configuration fields
    // YAML config parsing would go here for modules with config fields
    (void)pool_config;  // Suppress unused parameter warning
  }
};

/**
 * CreatePoolFields - the pool-operation state every ChiMod's create task
 * carries, in a type that does NOT depend on which CreateParams it was built
 * for.
 *
 * It exists so the runtime can reach those fields on a create task whose
 * CreateParamsT it cannot know. PoolManager::CreatePool serves every ChiMod:
 * admin::CreateTask, GetOrCreatePoolTask<XConfig> and ComposeTask<XConfig> all
 * arrive there as a plain Task, and there is no one instantiation of
 * BaseCreateTask that names them all. It used to reinterpret_cast to an
 * arbitrary one; every instantiation lays these members out identically, so it
 * worked, but reading an object through an unrelated type is undefined
 * behaviour, and UBSan's vptr check said so on all 187 tests that create a
 * pool. Downcasting to this shared base is the same access, spelled in a way
 * the language defines.
 *
 * Layout is deliberately unchanged: single non-virtual inheritance that adds
 * no virtual function of its own keeps the Task subobject at offset 0 and
 * these members after it, exactly where they were. That matters here -- these
 * tasks live in shared memory and are serialized field by field.
 */
struct CreatePoolFields : public clio::run::Task {
  // Pool operation parameters
  INOUT clio::run::priv::string chimod_name_;
  IN clio::run::priv::string pool_name_;
  INOUT clio::run::priv::string
      chimod_params_;  // Serialized parameters for the specific ChiMod
  INOUT clio::run::PoolId new_pool_id_;

  // Results for pool operations
  OUT clio::run::priv::string error_message_;

  // Flags set by the derived task's template parameters (must be serialized
  // for remote execution)
  bool is_admin_;
  bool do_compose_;
  /** API create whose pool is recorded in each node's pool log and
   *  re-created after a restart (ContainerClient::SetPersistent). */
  bool persist_;

  // Client pointer for PostWait callback (not serialized)
  clio::run::ContainerClient *client_;

  /** SHM default constructor. The flags come from the derived task's template
   *  arguments, which this base cannot see. */
  CTP_CROSS_FUN CreatePoolFields(bool is_admin, bool do_compose)
      : clio::run::Task(),
        chimod_name_(CLIO_PRIV_ALLOC),
        pool_name_(CLIO_PRIV_ALLOC),
        chimod_params_(CLIO_PRIV_ALLOC),
        new_pool_id_(clio::run::PoolId::GetNull()),
        error_message_(CLIO_PRIV_ALLOC),
        is_admin_(is_admin),
        do_compose_(do_compose),
        persist_(false),
        client_(nullptr) {}

  /** Emplace constructor. The two name parameters are templated so one
   *  definition serves every spelling the derived constructors use --
   *  std::string, const char*, and the mix of the two -- since priv::string
   *  accepts them all. chimod_params_ is left empty: what goes in it depends
   *  on CreateParamsT, so only the derived constructor can fill it. */
  template <typename ChimodNameT, typename PoolNameT>
  CTP_CROSS_FUN CreatePoolFields(const clio::run::TaskId &task_node,
                                 const clio::run::PoolId &task_pool_id,
                                 const clio::run::PoolQuery &pool_query,
                                 const ChimodNameT &chimod_name,
                                 const PoolNameT &pool_name,
                                 const clio::run::PoolId &target_pool_id,
                                 clio::run::ContainerClient *client,
                                 bool is_admin, bool do_compose)
      : clio::run::Task(task_node, task_pool_id, pool_query, 0),
        chimod_name_(CLIO_PRIV_ALLOC, chimod_name),
        pool_name_(CLIO_PRIV_ALLOC, pool_name),
        chimod_params_(CLIO_PRIV_ALLOC),
        new_pool_id_(target_pool_id),
        error_message_(CLIO_PRIV_ALLOC),
        is_admin_(is_admin),
        do_compose_(do_compose),
        persist_(client != nullptr && client->persist_create_),
        client_(client) {}

#if CTP_IS_HOST
  /**
   * Deserialize chimod_params_ as @p CreateParamsT.
   *
   * The params type belongs to the READER, not to the object: what is in
   * chimod_params_ is either a serialized CreateParams written by the same
   * ChiMod that is now reading it, or -- in compose mode -- a PoolConfig whose
   * YAML that ChiMod's config parses via LoadConfig. Which is why this is a
   * member template on the shared base rather than a member of one
   * instantiation: the runtime routinely hands a ChiMod a create task that was
   * BUILT as some other instantiation (the compose path builds
   * ComposeTask<PoolConfig> for every pool it brings up), and calling a member
   * of the reader's instantiation on that object is undefined behaviour --
   * UBSan's vptr check reports it on exactly the tests that take that path.
   */
  template <typename CreateParamsT>
  CreateParamsT GetParamsAs() const {
    if (do_compose_) {
      // Compose mode: deserialize PoolConfig and load into CreateParams
      clio::run::PoolConfig pool_config =
          clio::run::Task::Deserialize<clio::run::PoolConfig>(chimod_params_);
      CreateParamsT params;
      params.LoadConfig(pool_config);
      return params;
    }
    // Normal mode: deserialize CreateParams directly
    return clio::run::Task::Deserialize<CreateParamsT>(chimod_params_);
  }

  /** Serialize @p CreateParamsT into chimod_params_. Does nothing in compose
   *  mode, where chimod_params_ holds the PoolConfig instead. See
   *  GetParamsAs for why the params type is a parameter of the call. */
  template <typename CreateParamsT, typename... Args>
  void SetParamsAs(Args &&...args) {
    if (do_compose_) {
      return;  // Skip SetParams in compose mode
    }
    CreateParamsT params(std::forward<Args>(args)...);
    clio::run::Task::Serialize(CLIO_PRIV_ALLOC, chimod_params_, params);
  }
#endif

  /**
   * AggregateOut replica results into this task.
   *
   * Lives here, not on BaseCreateTask, for the same reason as GetParamsAs: the
   * generated AggregateOut dispatch reaches a create task through whatever
   * instantiation the ChiMod's method table names, which is not the one the
   * object was built as. It touches only the fields above, so the shared base
   * is where it belongs.
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY (issue #856). Pool creation is BROADCAST, so this runs
    // once per surviving node with a foreign replica. Delegating to Copy()
    // ran Task::Copy — overwriting the ORIGIN's task_id_, pool_query_ and
    // completer_ with the replica's while send_map_/completion bookkeeping
    // still referenced the origin — and re-assigned IN priv::strings across
    // shared-memory segments (free() through the wrong allocator). See the
    // RecoverContainersTask note: that is the `free(): invalid pointer`
    // abort behind the leader-election recovery crash.
    auto other = other_base.template Cast<CreatePoolFields>();
    // Every replica creates the same pool and reports the same id; take the
    // first non-null so a later empty answer cannot erase it.
    if (new_pool_id_.IsNull()) {
      new_pool_id_ = other->new_pool_id_;
    }
    if (error_message_.size() == 0 && other->error_message_.size() > 0) {
      error_message_ = other->error_message_;
    }
    // A replica that could not be delivered because its target node DIED must
    // not fail the whole create (issue #856). Pool creation is a broadcast:
    // Task::AggregateOut propagates any non-zero replica RC to the origin, so
    // one unreachable node turned an otherwise-successful create into an
    // error — which is exactly what the leader-election suite asserts on right
    // after it kills a node (and, before dead-node tasks completed at all,
    // what HUNG instead). The pool genuinely exists once any node created it
    // and reported its id; the dead node's container is created when it
    // rejoins or when recovery redistributes it. Only the codes for a node that
    // did not run it (IsPeerLostRc) are forgiven — a real create failure
    // still propagates.
    if (!new_pool_id_.IsNull() &&
        clio::run::IsPeerLostRc(GetReturnCode())) {
      SetReturnCode(0);
    }
  }
};

/**
 * BaseCreateTask - Templated base class for all ChiMod CreateTasks
 * @tparam CreateParamsT The parameter structure containing chimod-specific
 * configuration
 * @tparam MethodId The method ID for this task type
 * @tparam IS_ADMIN Whether this is an admin operation (sets volatile variable)
 * @tparam DO_COMPOSE Whether this task is called from compose (minimal error
 * checking)
 *
 * Everything that does not depend on CreateParamsT lives in CreatePoolFields
 * above; see the note there for why that split exists.
 */
template <typename CreateParamsT, clio::run::u32 MethodId = Method::kCreate,
          bool IS_ADMIN = false, bool DO_COMPOSE = false>
struct BaseCreateTask : public CreatePoolFields {
  /** SHM default constructor */
  BaseCreateTask() : CreatePoolFields(IS_ADMIN, DO_COMPOSE) {
#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask default constructor: IS_ADMIN={}, DO_COMPOSE={}, "
         "do_compose_={}",
         IS_ADMIN, DO_COMPOSE, do_compose_);
#endif
  }

  /** Emplace constructor with CreateParams arguments (HOST only) */
  template <typename... CreateParamsArgs>
  explicit BaseCreateTask(
      const clio::run::TaskId &task_node, const clio::run::PoolId &task_pool_id,
      const clio::run::PoolQuery &pool_query, const std::string &chimod_name,
      const std::string &pool_name, const clio::run::PoolId &target_pool_id,
      clio::run::ContainerClient *client, CreateParamsArgs &&...create_params_args)
      : CreatePoolFields(task_node, task_pool_id, pool_query, chimod_name,
                         pool_name, target_pool_id, client, IS_ADMIN,
                         DO_COMPOSE) {
    // Initialize base task
    task_id_ = task_node;
    method_ = MethodId;
    task_flags_.Clear();
    pool_query_ = pool_query;

#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask emplace constructor: chimod_name={}, pool_name={}",
         chimod_name, pool_name);
#endif

    // In compose mode, skip CreateParams construction - PoolConfig will be set
    // via SetParams
    if (!do_compose_) {
      // Create and serialize the CreateParams with provided arguments
      CreateParamsT params(
          std::forward<CreateParamsArgs>(create_params_args)...);
      clio::run::Task::Serialize(CLIO_PRIV_ALLOC, chimod_params_, params);
    }
  }

  /** Overload: const char* for chimod_name and std::string for pool_name */
  explicit BaseCreateTask(
      const clio::run::TaskId &task_node, const clio::run::PoolId &task_pool_id,
      const clio::run::PoolQuery &pool_query, const char *chimod_name,
      const std::string &pool_name, const clio::run::PoolId &target_pool_id,
      clio::run::ContainerClient *client)
      : CreatePoolFields(task_node, task_pool_id, pool_query, chimod_name,
                         pool_name, target_pool_id, client, IS_ADMIN,
                         DO_COMPOSE) {
    // Initialize base task
    task_id_ = task_node;
    method_ = MethodId;
    task_flags_.Clear();
    pool_query_ = pool_query;

#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask emplace constructor (const char* chimod): chimod_name={}, pool_name={}",
         chimod_name, pool_name);
#endif

    // In compose mode, skip CreateParams construction - PoolConfig will be set
    // via SetParams
    if (!do_compose_) {
      // Create and serialize the CreateParams with provided arguments
      // Note: No variadic args here - for zero-arg CreateParams
      CreateParamsT params;
      clio::run::Task::Serialize(CLIO_PRIV_ALLOC, chimod_params_, params);
    }
  }

  /** Emplace constructor for GPU: takes const char* names, leaves chimod_params_ empty */
  CTP_CROSS_FUN explicit BaseCreateTask(
      const clio::run::TaskId &task_node, const clio::run::PoolId &task_pool_id,
      const clio::run::PoolQuery &pool_query, const char *chimod_name,
      const char *pool_name, const clio::run::PoolId &target_pool_id,
      clio::run::ContainerClient *client)
      // do_compose_ is hard-false here rather than DO_COMPOSE, as it was
      // before this constructor delegated.
      : CreatePoolFields(task_node, task_pool_id, pool_query, chimod_name,
                         pool_name, target_pool_id, client, IS_ADMIN, false) {
    task_id_ = task_node;
    method_ = MethodId;
    task_flags_.Clear();
    pool_query_ = pool_query;
    // chimod_params_ stays empty — CreateParams::serialize() serializes nothing
  }

  /** Compose constructor - takes PoolConfig directly */
  explicit BaseCreateTask(const clio::run::TaskId &task_node,
                          const clio::run::PoolId &task_pool_id,
                          const clio::run::PoolQuery &pool_query,
                          const clio::run::PoolConfig &pool_config)
      : CreatePoolFields(task_node, task_pool_id, pool_query,
                         pool_config.mod_name_, pool_config.pool_name_,
                         pool_config.pool_id_, nullptr, IS_ADMIN, DO_COMPOSE) {
#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask COMPOSE constructor: IS_ADMIN={}, DO_COMPOSE={}, "
         "do_compose_={}, pool_name={}",
         IS_ADMIN, DO_COMPOSE, do_compose_, pool_config.pool_name_);
#endif
    // Initialize base task
    task_id_ = task_node;
    method_ = MethodId;
    task_flags_.Clear();
    pool_query_ = pool_query;

    // Serialize PoolConfig directly into chimod_params_
    clio::run::Task::Serialize(CLIO_PRIV_ALLOC, chimod_params_, pool_config);
  }

#if CTP_IS_HOST
  /**
   * Set parameters by serializing them to chimod_params_
   * Does nothing if do_compose_ is true (compose mode)
   */
  template <typename... Args>
  void SetParams(Args &&...args) {
    CreatePoolFields::template SetParamsAs<CreateParamsT>(
        std::forward<Args>(args)...);
  }

  /**
   * Get the CreateParams by deserializing from chimod_params_
   * In compose mode (do_compose_=true), deserializes PoolConfig and calls
   * LoadConfig
   */
  CreateParamsT GetParams() const {
    return CreatePoolFields::template GetParamsAs<CreateParamsT>();
  }
#else
  CTP_GPU_FUN CreateParamsT GetParams() const {
    return CreateParamsT{};
  }
#endif

  /**
   * Serialize IN and INOUT parameters for network transfer
   * This includes: chimod_name_, pool_name_, chimod_params_, new_pool_id_,
   * is_admin_, do_compose_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask::SerializeIn BEFORE: do_compose_={}, is_admin_={}",
         do_compose_, is_admin_);
#endif
    Task::SerializeIn(ar);
    ar(chimod_name_, pool_name_, chimod_params_, new_pool_id_, is_admin_,
       do_compose_, persist_);
#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask::SerializeIn AFTER: do_compose_={}, is_admin_={}",
         do_compose_, is_admin_);
#endif
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: chimod_name_, chimod_params_, new_pool_id_, error_message_,
   * is_admin_, do_compose_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(chimod_name_, chimod_params_, new_pool_id_, error_message_, is_admin_,
       do_compose_);
  }

  /**
   * Copy from another BaseCreateTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<BaseCreateTask> &other) {
#if CTP_IS_HOST
    HLOG(kDebug,
         "BaseCreateTask::Copy() BEFORE: this->do_compose_={}, "
         "other->do_compose_={}",
         do_compose_, other->do_compose_);
#endif
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy BaseCreateTask-specific fields
    chimod_name_ = other->chimod_name_;
    pool_name_ = other->pool_name_;
    chimod_params_ = other->chimod_params_;
    new_pool_id_ = other->new_pool_id_;
    error_message_ = other->error_message_;
    is_admin_ = other->is_admin_;
    do_compose_ = other->do_compose_;
    persist_ = other->persist_;
#if CTP_IS_HOST
    HLOG(kDebug, "BaseCreateTask::Copy() AFTER: this->do_compose_={}",
         do_compose_);
#endif
  }

  /**
   * Post-wait callback called after task completion
   * Sets client_->pool_id_ and client_->return_code_ from task results
   */
  void PostWait() {
    // Forgive a replica that could not be delivered because its target node
    // DIED (issue #856). This has to happen HERE, not in AggregateOut: the
    // dead-replica verdict is applied straight to the origin by
    // HandleTaskProgressResult, which runs AFTER the surviving replicas have
    // aggregated. Pool creation is a broadcast over the admin pool, which has
    // one container per node INCLUDING a node that just died, so a single
    // undeliverable replica turned an otherwise-successful create into an
    // error — the leader-election suite's assertion right after it kills a
    // node (and, before dead-node tasks completed at all, an infinite hang).
    // The pool genuinely exists once a node created it and reported its id;
    // the dead node's container follows on rejoin or recovery. Only the
    // codes for a node that did not run it (IsPeerLostRc) are forgiven — real
    // create failures still propagate.
    if (!new_pool_id_.IsNull() &&
        clio::run::IsPeerLostRc(GetReturnCode())) {
      SetReturnCode(0);
    }
    if (client_ != nullptr) {
      client_->pool_id_ = new_pool_id_;
      client_->return_code_ = return_code_;
    }
  }
};

/**
 * CreateTask - Admin container creation task
 * Uses MethodId=kCreate and IS_ADMIN=true
 */
using CreateTask = BaseCreateTask<CreateParams, Method::kCreate, true>;

// The CreatePoolFields split must stay free: these tasks are placed in shared
// memory and serialized field by field, and PoolManager::CreatePool downcasts
// to the base expecting the very same object. Adding a data member or a
// virtual function to BaseCreateTask would break both, silently.
static_assert(sizeof(CreateTask) == sizeof(CreatePoolFields),
              "BaseCreateTask must add no storage to CreatePoolFields");

/**
 * GetOrCreatePoolTask - Template typedef for pool creation by external ChiMods
 * Other ChiMods should inherit this to create their pool creation tasks
 * @tparam CreateParamsT The parameter structure for the specific ChiMod
 */
template <typename CreateParamsT>
using GetOrCreatePoolTask =
    BaseCreateTask<CreateParamsT, Method::kGetOrCreatePool, false>;

/**
 * ComposeTask - Typedef for compose-based creation with minimal error checking
 * Used when creating pools from compose configuration
 * Uses kGetOrCreatePool method and IS_ADMIN=false to create pools in other
 * ChiMods
 * @tparam CreateParamsT The parameter structure for the specific ChiMod
 */
template <typename CreateParamsT>
using ComposeTask =
    BaseCreateTask<CreateParamsT, Method::kGetOrCreatePool, false, true>;

/**
 * DestroyPoolTask::destruction_flags_ bit: keep the pool's entry in each
 * node's pool log, so the next `clio_run start` re-creates it (`compose stop`
 * sets it; `compose rm` and plain destroys do not).
 */
GLOBAL_CROSS_CONST clio::run::u32 kDestroyPoolKeepRestartable = 0x1;

/**
 * Destroy levels. A pool is stopped or removed at one of four levels; the
 * same flags reach the module's own Destroy method (kDestroy), which decides
 * what each means for its data:
 *
 *  | command                        | flags                              |
 *  |--------------------------------|------------------------------------|
 *  | `clio_run pool stop <pool>`    | KeepRestartable                    |
 *  | `... pool stop <pool> --force` | KeepRestartable | NoFlush          |
 *  | `clio_run pool rm <pool>`      | DeleteData                         |
 *  | `... pool rm <pool> --force`   | DeleteData | NoFlush               |
 *
 * `clio_run compose stop|rm <file> [--force]` applies the same levels to
 * every pool of a compose file.
 *
 * Without NoFlush a module must make every acknowledged write durable before
 * its Destroy returns 0 (a write-back cache flushes its dirty copies); a
 * nonzero return aborts the destroy and leaves the pool running.
 */
/** Skip the flush: buffered, unflushed data is discarded (`--force`). */
GLOBAL_CROSS_CONST clio::run::u32 kDestroyPoolNoFlush = 0x2;
/** Delete the pool's data (backing files, metadata logs, cached copies). */
GLOBAL_CROSS_CONST clio::run::u32 kDestroyPoolDeleteData = 0x4;
/**
 * Phase one of a two-phase destroy: run the module's Destroy (drain and
 * flush) on every node but keep the pool. A multi-node pool's containers
 * flush to each other, so none may be removed until all have flushed;
 * phase two is the same DestroyPool without this flag.
 */
GLOBAL_CROSS_CONST clio::run::u32 kDestroyPoolQuiesceOnly = 0x8;

/**
 * DestroyPoolTask - Destroy an existing ChiPool
 *
 * Also the standard DestroyTask every module's kDestroy method receives;
 * a module reports what its teardown flushed in the OUT counters.
 */
struct DestroyPoolTask : public clio::run::Task {
  // Pool destruction parameters
  IN clio::run::PoolId target_pool_id_;  ///< ID of pool to destroy
  IN clio::run::u32 destruction_flags_;  ///< Flags controlling destruction behavior

  // Output results
  OUT clio::run::priv::string
      error_message_;  ///< Error description if destruction failed
  OUT clio::run::u64 blobs_flushed_;  ///< blobs the teardown made durable
  OUT clio::run::u64 bytes_flushed_;  ///< bytes the teardown made durable

  /** SHM default constructor */
  DestroyPoolTask()
      : clio::run::Task(),
        target_pool_id_(),
        destruction_flags_(0),
        error_message_(CLIO_PRIV_ALLOC),
        blobs_flushed_(0),
        bytes_flushed_(0) {}

  /** Emplace constructor */
  explicit DestroyPoolTask(const clio::run::TaskId &task_node,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           clio::run::PoolId target_pool_id,
                           clio::run::u32 destruction_flags = 0)
      : clio::run::Task(task_node, pool_id, pool_query, 10),
        target_pool_id_(target_pool_id),
        destruction_flags_(destruction_flags),
        error_message_(CLIO_PRIV_ALLOC),
        blobs_flushed_(0),
        bytes_flushed_(0) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kDestroyPool;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   * This includes: target_pool_id_, destruction_flags_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_pool_id_, destruction_flags_);
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: error_message_, blobs_flushed_, bytes_flushed_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(error_message_, blobs_flushed_, bytes_flushed_);
  }

  /**
   * Copy from another DestroyPoolTask (assumes this task is already
   * constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<DestroyPoolTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy DestroyPoolTask-specific fields
    target_pool_id_ = other->target_pool_id_;
    destruction_flags_ = other->destruction_flags_;
    error_message_ = other->error_message_;
    blobs_flushed_ = other->blobs_flushed_;
    bytes_flushed_ = other->bytes_flushed_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<DestroyPoolTask>();
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
    // Each node flushes its own containers: the pool's totals are the sum.
    blobs_flushed_ += replica->blobs_flushed_;
    bytes_flushed_ += replica->bytes_flushed_;
  }
};

/**
 * StopRuntimeTask - Stop the entire CLIO Runtime runtime
 */
struct StopRuntimeTask : public clio::run::Task {
  /** shutdown_flags_ bit: skip the graceful teardown — unlink this runtime's
   *  filesystem artifacts and _exit(0) immediately (clio_run stop --force) */
  static constexpr clio::run::u32 kForceShutdown = 0x1;

  // Runtime shutdown parameters
  IN clio::run::u32 shutdown_flags_;   ///< Flags controlling shutdown behavior
  IN clio::run::u32 grace_period_ms_;  ///< Grace period for clean shutdown

  // Output results
  OUT clio::run::priv::string
      error_message_;  ///< Error description if shutdown failed

  /** SHM default constructor */
  StopRuntimeTask()
      : clio::run::Task(),
        shutdown_flags_(0),
        grace_period_ms_(5000),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit StopRuntimeTask(const clio::run::TaskId &task_node,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           clio::run::u32 shutdown_flags = 0,
                           clio::run::u32 grace_period_ms = 5000)
      : clio::run::Task(task_node, pool_id, pool_query, 10),
        shutdown_flags_(shutdown_flags),
        grace_period_ms_(grace_period_ms),
        error_message_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kStopRuntime;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   * This includes: shutdown_flags_, grace_period_ms_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(shutdown_flags_, grace_period_ms_);
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: error_message_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(error_message_);
  }

  /**
   * Copy from another StopRuntimeTask (assumes this task is already
   * constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<StopRuntimeTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy StopRuntimeTask-specific fields
    shutdown_flags_ = other->shutdown_flags_;
    grace_period_ms_ = other->grace_period_ms_;
    error_message_ = other->error_message_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<StopRuntimeTask>();
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * FlushTask - Flush administrative operations
 * Simple task with no additional inputs beyond basic task parameters
 */
struct FlushTask : public clio::run::Task {
  // Output results
  OUT clio::run::u64 total_work_done_;  ///< Total amount of work remaining across all
                                  ///< containers

  /** SHM default constructor */
  FlushTask() : clio::run::Task(), total_work_done_(0) {}

  /** Emplace constructor */
  explicit FlushTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, 10), total_work_done_(0) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kFlush;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   * No additional parameters for FlushTask
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    // No additional parameters to serialize for flush
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: total_work_done_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(total_work_done_);
  }

  /**
   * Copy from another FlushTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<FlushTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy FlushTask-specific fields
    total_work_done_ = other->total_work_done_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<FlushTask>();
    // Flush is broadcast to every node and each reports the work IT did, so
    // the collective figure is the SUM. This is the field the flush loop polls
    // to decide whether the system is quiesced: clobbering it with the last
    // replica's count (what the whole-task copy did) makes a busy system look
    // idle as soon as one node happens to be.
    total_work_done_ += replica->total_work_done_;
  }
};

/**
 * Standard DestroyTask for reuse by all ChiMods
 * All ChiMods should use this same DestroyTask structure
 */
using DestroyTask = DestroyPoolTask;

/**
 * SendTask - Periodic task for sending queued tasks over network
 * Polls net_queue_ for tasks and sends them to remote nodes
 * This is a periodic task similar to RecvTask
 */
// issue #785 / D8: scheduling affinity groups for the network periodics.
//
// Tasks in a TaskGroup are pinned to the same worker once routed
// (Container::task_group_map_). The grouping follows SOCKET OWNERSHIP, not
// verb, because "ZeroMQ sockets are not safe to share across threads, so each
// socket has exactly one owner thread" (see DefaultScheduler::RuntimeMapTask).
//
// Group ids are Container-scoped, so these only need to be unique within the
// admin pool. Named rather than bare literals: kSend and kRecv previously BOTH
// used TaskGroup(0), and since RuntimeMapTask consults the group map BEFORE the
// periodic role table and the insert is first-writer-wins, whichever routed
// first bound the group and the other simply followed it — silently defeating
// the deliberate send/recv split (keeping outbound DEALER sends off the recv
// worker so inbound SWIM probes still get polled). Separate groups restore it.
static constexpr int64_t kGroupNetPeerSend = 0;  ///< kSend: peer DEALER pool
static constexpr int64_t kGroupNetPeerRecv = 1;  ///< kRecv: peer ROUTER (9413)
static constexpr int64_t kGroupNetClient = 2;    ///< kClientRecv + kClientSend
                                                 ///< share the client ROUTER,
                                                 ///< so they MUST co-locate.

struct SendTask : public clio::run::Task {
  // Network transfer parameters
  IN clio::run::u32 transfer_flags_;  ///< Flags controlling transfer behavior

  // Results
  OUT clio::run::priv::string
      error_message_;  ///< Error description if transfer failed

  /** SHM default constructor */
  SendTask() : clio::run::Task(), transfer_flags_(0), error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit SendTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query,
                    clio::run::u32 transfer_flags = 0)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSend),
        transfer_flags_(transfer_flags),
        error_message_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSend;
    task_flags_.Clear();
    pool_query_ = pool_query;
    task_group_ = clio::run::TaskGroup(kGroupNetPeerSend);
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(transfer_flags_);
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(error_message_);
  }

  /**
   * Copy from another SendTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<SendTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy SendTask-specific fields
    transfer_flags_ = other->transfer_flags_;
    error_message_ = other->error_message_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<SendTask>();
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * RecvTask - Unified task for receiving task inputs or outputs from network
 * Replaces ServerRecvTaskIn and ClientRecvTaskOut
 * This is a periodic task that polls for incoming network messages
 */
struct RecvTask : public clio::run::Task {
  // Network transfer parameters
  IN clio::run::u32 transfer_flags_;  ///< Flags controlling transfer behavior

  // Results
  OUT clio::run::priv::string
      error_message_;  ///< Error description if transfer failed

  /** SHM default constructor */
  RecvTask() : clio::run::Task(), transfer_flags_(0), error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit RecvTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query,
                    clio::run::u32 transfer_flags = 0)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRecv),
        transfer_flags_(transfer_flags),
        error_message_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRecv;
    task_flags_.Clear();
    pool_query_ = pool_query;
    task_group_ = clio::run::TaskGroup(kGroupNetPeerRecv);
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(transfer_flags_);
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(error_message_);
  }

  /**
   * Copy from another RecvTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<RecvTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy RecvTask-specific fields
    transfer_flags_ = other->transfer_flags_;
    error_message_ = other->error_message_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<RecvTask>();
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/** Maximum number of GPUs supported for queue info in ClientConnectTask */
static constexpr int kMaxGpuDevices = 8;

/**
 * ClientConnectTask - Client connection handshake
 * Received via lightbeam transport and responds with success
 * Returns 0 on success to indicate runtime is healthy
 *
 * Extended with GPU queue information so clients can attach to
 * the server's GPU queues for SendToGpu() and kernel submission.
 */
struct ClientConnectTask : public clio::run::Task {
  // Who connects, and the id of the response ring it reads now (#1706), so
  // that the runtime stops writing to an earlier one. 0 = it has no ring.
  IN clio::run::u32 client_pid_;
  IN clio::run::u64 shm_ring_id_;

  // Connect response
  OUT int32_t response_;            ///< 0 = success, non-zero = error
  OUT clio::run::u64 server_generation_;  ///< Server's generation counter for restart
                                    ///< detection
  OUT int32_t server_pid_;          ///< Server process PID (for AwakenWorker SIGUSR1)

  // Worker task queue SHM offset (for SHM-mode client attach)
  OUT clio::run::u64 worker_queues_off_;  ///< SHM offset of worker_queues_ within queue allocator
  // issue #807: number of parallel inbound SHM rings the runtime is draining.
  // The client shards its requests across clio-<pid>-shm-in-<k> for k in [0,S).
  OUT clio::run::u32 shm_in_shards_;

  // #642: worker OS thread ids so an SHM client can address each worker's
  // "clio-<server_pid>-<worker_tid>" MPSC receive server.
  static constexpr clio::run::u32 kMaxWorkerTids = 64;
  OUT clio::run::u32 num_worker_tids_;
  OUT clio::run::u32 worker_tids_[kMaxWorkerTids];

  // Pid-based allocator ids of the server's SHM segments (pid.1 main, pid.2
  // queue). Returned dynamically so the client attaches the right allocators
  // rather than assuming (1,0)/(2,0).
  OUT ctp::ipc::AllocatorId main_alloc_id_;
  OUT ctp::ipc::AllocatorId queue_alloc_id_;
  // issue #783: offset of the MetadataDirectory inside the metadata segment,
  // or 0 when the runtime has no metadata segment. Sent here rather than on a
  // per-module Create path so discovery does not depend on which client
  // happened to create a pool first.
  OUT clio::run::u64 metadata_dir_off_;

  // GPU queue info (populated by server if GPUs are present)
  OUT clio::run::u32 num_gpus_;  ///< Number of GPU devices
  OUT clio::run::u64 cpu2gpu_queue_off_[kMaxGpuDevices];  ///< ShmPtr offsets for CPU→GPU queues
  OUT clio::run::u64 gpu2cpu_queue_off_[kMaxGpuDevices];  ///< ShmPtr offsets for GPU→CPU queues
  OUT clio::run::u64 gpu2gpu_queue_off_[kMaxGpuDevices];  ///< ShmPtr offsets for GPU→GPU queues
  OUT clio::run::u64 cpu2gpu_backend_size_[kMaxGpuDevices];  ///< CPU→GPU queue backend sizes
  OUT clio::run::u64 gpu2cpu_backend_size_[kMaxGpuDevices];  ///< GPU→CPU queue backend sizes
  OUT clio::run::u32 gpu_queue_depth_;                       ///< Queue depth configuration
  OUT char gpu2gpu_ipc_handle_bytes_[kMaxGpuDevices][64];  ///< GpuMalloc IPC handles for gpu2gpu

  /** SHM default constructor */
  ClientConnectTask()
      : clio::run::Task(),
        client_pid_(0),
        shm_ring_id_(0),
        response_(-1),
        server_generation_(0),
        server_pid_(0),
        worker_queues_off_(0),
        shm_in_shards_(1),
        num_worker_tids_(0),
        num_gpus_(0),
        gpu_queue_depth_(0) {
    memset(worker_tids_, 0, sizeof(worker_tids_));
    memset(cpu2gpu_queue_off_, 0, sizeof(cpu2gpu_queue_off_));
    memset(gpu2cpu_queue_off_, 0, sizeof(gpu2cpu_queue_off_));
    memset(gpu2gpu_queue_off_, 0, sizeof(gpu2gpu_queue_off_));
    memset(cpu2gpu_backend_size_, 0, sizeof(cpu2gpu_backend_size_));
    memset(gpu2cpu_backend_size_, 0, sizeof(gpu2cpu_backend_size_));
    memset(gpu2gpu_ipc_handle_bytes_, 0, sizeof(gpu2gpu_ipc_handle_bytes_));
  }

  /** Emplace constructor */
  explicit ClientConnectTask(const clio::run::TaskId &task_node,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kClientConnect),
        client_pid_(0),
        shm_ring_id_(0),
        response_(-1),
        server_generation_(0),
        server_pid_(0),
        worker_queues_off_(0),
        shm_in_shards_(1),
        num_worker_tids_(0),
        num_gpus_(0),
        gpu_queue_depth_(0) {
    memset(worker_tids_, 0, sizeof(worker_tids_));
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kClientConnect;
    task_flags_.Clear();
    pool_query_ = pool_query;
    memset(cpu2gpu_queue_off_, 0, sizeof(cpu2gpu_queue_off_));
    memset(gpu2cpu_queue_off_, 0, sizeof(gpu2cpu_queue_off_));
    memset(gpu2gpu_queue_off_, 0, sizeof(gpu2gpu_queue_off_));
    memset(cpu2gpu_backend_size_, 0, sizeof(cpu2gpu_backend_size_));
    memset(gpu2cpu_backend_size_, 0, sizeof(gpu2cpu_backend_size_));
    memset(gpu2gpu_ipc_handle_bytes_, 0, sizeof(gpu2gpu_ipc_handle_bytes_));
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(client_pid_, shm_ring_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(response_, server_generation_, server_pid_, worker_queues_off_,
       main_alloc_id_, queue_alloc_id_, num_gpus_, gpu_queue_depth_,
       metadata_dir_off_, shm_in_shards_);
    ar(num_worker_tids_);
    for (clio::run::u32 i = 0; i < kMaxWorkerTids; ++i) {
      ar(worker_tids_[i]);
    }
    for (clio::run::u32 i = 0; i < kMaxGpuDevices; ++i) {
      ar(cpu2gpu_queue_off_[i], gpu2cpu_queue_off_[i], gpu2gpu_queue_off_[i],
         cpu2gpu_backend_size_[i], gpu2cpu_backend_size_[i]);
    }
    if constexpr (Archive::is_saving::value) {
      ar.write_binary(reinterpret_cast<const char *>(gpu2gpu_ipc_handle_bytes_),
                      sizeof(gpu2gpu_ipc_handle_bytes_));
    } else {
      ar.read_binary(reinterpret_cast<char *>(gpu2gpu_ipc_handle_bytes_),
                     sizeof(gpu2gpu_ipc_handle_bytes_));
    }
  }

  void Copy(const ctp::ipc::FullPtr<ClientConnectTask> &other) {
    Task::Copy(other.template Cast<Task>());
    client_pid_ = other->client_pid_;
    shm_ring_id_ = other->shm_ring_id_;
    response_ = other->response_;
    server_generation_ = other->server_generation_;
    server_pid_ = other->server_pid_;
    worker_queues_off_ = other->worker_queues_off_;
    main_alloc_id_ = other->main_alloc_id_;
    queue_alloc_id_ = other->queue_alloc_id_;
    metadata_dir_off_ = other->metadata_dir_off_;
    num_gpus_ = other->num_gpus_;
    gpu_queue_depth_ = other->gpu_queue_depth_;
    memcpy(cpu2gpu_queue_off_, other->cpu2gpu_queue_off_,
           sizeof(cpu2gpu_queue_off_));
    memcpy(gpu2cpu_queue_off_, other->gpu2cpu_queue_off_,
           sizeof(gpu2cpu_queue_off_));
    memcpy(gpu2gpu_queue_off_, other->gpu2gpu_queue_off_,
           sizeof(gpu2gpu_queue_off_));
    memcpy(cpu2gpu_backend_size_, other->cpu2gpu_backend_size_,
           sizeof(cpu2gpu_backend_size_));
    memcpy(gpu2cpu_backend_size_, other->gpu2cpu_backend_size_,
           sizeof(gpu2cpu_backend_size_));
    memcpy(gpu2gpu_ipc_handle_bytes_, other->gpu2gpu_ipc_handle_bytes_,
           sizeof(gpu2gpu_ipc_handle_bytes_));
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ClientConnectTask>();
    // The handshake describes ONE runtime instance's shm layout — allocator
    // ids, queue offsets, worker tids, GPU IPC handles. There is no meaningful
    // N-to-1 merge of two different runtimes' layouts, so the first replica to
    // answer wins and later ones are ignored (server_pid_ is 0 until a replica
    // has filled the block). Aggregating instead of copying keeps the origin's
    // identity intact either way.
    if (server_pid_ != 0) {
      return;
    }
    response_ = replica->response_;
    server_generation_ = replica->server_generation_;
    server_pid_ = replica->server_pid_;
    worker_queues_off_ = replica->worker_queues_off_;
    shm_in_shards_ = replica->shm_in_shards_;
    main_alloc_id_ = replica->main_alloc_id_;
    queue_alloc_id_ = replica->queue_alloc_id_;
    metadata_dir_off_ = replica->metadata_dir_off_;
    num_gpus_ = replica->num_gpus_;
    gpu_queue_depth_ = replica->gpu_queue_depth_;
    num_worker_tids_ = replica->num_worker_tids_;
    for (clio::run::u32 i = 0; i < kMaxWorkerTids; ++i) {
      worker_tids_[i] = replica->worker_tids_[i];
    }
    for (clio::run::u32 i = 0; i < kMaxGpuDevices; ++i) {
      cpu2gpu_queue_off_[i] = replica->cpu2gpu_queue_off_[i];
      gpu2cpu_queue_off_[i] = replica->gpu2cpu_queue_off_[i];
      gpu2gpu_queue_off_[i] = replica->gpu2gpu_queue_off_[i];
      cpu2gpu_backend_size_[i] = replica->cpu2gpu_backend_size_[i];
      gpu2cpu_backend_size_[i] = replica->gpu2cpu_backend_size_[i];
    }
    for (clio::run::u32 i = 0; i < kMaxGpuDevices; ++i) {
      const char *src = replica->gpu2gpu_ipc_handle_bytes_[i];
      for (size_t b = 0; b < sizeof(gpu2gpu_ipc_handle_bytes_[i]); ++b) {
        gpu2gpu_ipc_handle_bytes_[i][b] = src[b];
      }
    }
  }
};

/**
 * ClientRecvTask - Receive tasks from ZMQ clients (TCP/IPC)
 * Periodic task that polls ZMQ ROUTER sockets for client task submissions
 */
struct ClientRecvTask : public clio::run::Task {
  OUT clio::run::u32 tasks_received_;

  /** SHM default constructor */
  ClientRecvTask() : clio::run::Task(), tasks_received_(0) {}

  /** Emplace constructor */
  explicit ClientRecvTask(const clio::run::TaskId &task_node,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kClientRecv),
        tasks_received_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kClientRecv;
    task_flags_.Clear();
    pool_query_ = pool_query;
    // issue #785 / D8: kClientRecv and kClientSend drive the SAME
    // client-facing ROUTER socket, so they must never run on two workers
    // at once. Today they co-locate only because the periodic role table
    // sends both to net_recv_worker_; stating it as a group makes the
    // constraint explicit and survives that table being removed.
    task_group_ = clio::run::TaskGroup(kGroupNetClient);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tasks_received_);
  }

  void Copy(const ctp::ipc::FullPtr<ClientRecvTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tasks_received_ = other->tasks_received_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ClientRecvTask>();
    // Each replica drains its own client queues, so the collective count is
    // the SUM.
    tasks_received_ += replica->tasks_received_;
  }
};

/**
 * ClientSendTask - Send completed task outputs to ZMQ clients
 * Periodic task that polls net_queue_ kClientSendTcp/kClientSendIpc priorities
 */
struct ClientSendTask : public clio::run::Task {
  OUT clio::run::u32 tasks_sent_;

  /** SHM default constructor */
  ClientSendTask() : clio::run::Task(), tasks_sent_(0) {}

  /** Emplace constructor */
  explicit ClientSendTask(const clio::run::TaskId &task_node,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kClientSend),
        tasks_sent_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kClientSend;
    task_flags_.Clear();
    pool_query_ = pool_query;
    // issue #785 / D8: kClientRecv and kClientSend drive the SAME
    // client-facing ROUTER socket, so they must never run on two workers
    // at once. Today they co-locate only because the periodic role table
    // sends both to net_recv_worker_; stating it as a group makes the
    // constraint explicit and survives that table being removed.
    task_group_ = clio::run::TaskGroup(kGroupNetClient);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tasks_sent_);
  }

  void Copy(const ctp::ipc::FullPtr<ClientSendTask> &other) {
    Task::Copy(other.template Cast<Task>());
    tasks_sent_ = other->tasks_sent_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ClientSendTask>();
    // Each replica sends from its own client queues, so the collective count
    // is the SUM.
    tasks_sent_ += replica->tasks_sent_;
  }
};

/**
 * WreapDeadIpcsTask - Periodic task to reap shared memory from dead processes
 *
 * This task periodically calls IpcManager::WreapDeadIpcs() to clean up
 * shared memory segments belonging to processes that have terminated.
 * Scheduled by default every second during admin container creation.
 */
struct WreapDeadIpcsTask : public clio::run::Task {
  // Output: Number of segments reaped in this invocation
  OUT clio::run::u64 reaped_count_;

  /** SHM default constructor */
  WreapDeadIpcsTask() : clio::run::Task(), reaped_count_(0) {}

  /** Emplace constructor */
  explicit WreapDeadIpcsTask(const clio::run::TaskId &task_node,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kWreapDeadIpcs),
        reaped_count_(0) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kWreapDeadIpcs;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   * No additional parameters for WreapDeadIpcsTask
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    // No additional parameters to serialize
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: reaped_count_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(reaped_count_);
  }

  /**
   * Copy from another WreapDeadIpcsTask (assumes this task is already
   * constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<WreapDeadIpcsTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy WreapDeadIpcsTask-specific fields
    reaped_count_ = other->reaped_count_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<WreapDeadIpcsTask>();
    // Each node reaps its own dead IPCs, so the collective count is the SUM.
    reaped_count_ += replica->reaped_count_;
  }
};

/**
 * Unified MonitorTask - Query any chimod for runtime state
 * All chimods implement kMonitor:9 with this task type.
 * Query is a free-form string; response values are msgpack-encoded.
 */
struct MonitorTask : public clio::run::Task {
  IN std::string query_;
  OUT std::unordered_map<clio::run::ContainerId, std::string> results_;

  MonitorTask() : clio::run::Task() {}

  explicit MonitorTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query,
                       const std::string &query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kMonitor),
        query_(query) {
    task_id_ = task_id;
    pool_id_ = pool_id;
    method_ = Method::kMonitor;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(query_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(results_);
  }

  void Copy(const ctp::ipc::FullPtr<MonitorTask> &other) {
    Task::Copy(other.template Cast<Task>());
    query_ = other->query_;
    results_ = other->results_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<MonitorTask>();
    for (auto &[k, v] : other->results_) {
      results_[k] = std::move(v);
    }
  }
};

/**
 * TaskBatch - Container for batch task submission
 * Stores task metadata and serialized task data for efficient batch submission
 */
class TaskBatch {
 private:
  std::vector<clio::run::LocalTaskInfo>
      task_infos_;                    /**< Task metadata for deserialization */
  std::vector<char> serialized_data_; /**< Serialized task data */

 public:
  /**
   * Default constructor
   */
  TaskBatch() = default;

  /**
   * Add a task to the batch
   * @tparam TaskT Task type to add
   * @tparam Args Constructor argument types
   * @param args Arguments to pass to task constructor
   */
  template <typename TaskT, typename... Args>
  void Add(Args &&...args) {
#if !CTP_IS_DEVICE_PASS
    // Host-only: under any device pass (CUDA __device__, SYCL device
    // compilation) `CLIO_IPC` resolves to a `clio::run::gpu::IpcManager*` which
    // has no `NewTask` after the producer-only redesign. Skip the body
    // on device passes — Add() is never reachable from kernel code.
    auto task = CLIO_IPC->NewTask<TaskT>(std::forward<Args>(args)...);

    // Serialize task inputs using DefaultSaveArchive
    clio::run::priv::vector<char> ser_buf(CLIO_PRIV_ALLOC);
    ser_buf.reserve(256);
    clio::run::DefaultSaveArchive archive(clio::run::LocalMsgType::kSerializeIn, ser_buf);
    archive << (*task);

    // Record task info
    const auto &task_infos = archive.GetTaskInfos();
    if (!task_infos.empty()) {
      task_infos_.insert(task_infos_.end(), task_infos.begin(),
                         task_infos.end());
    }

    // Append serialized data
    const auto &data = archive.GetData();
    serialized_data_.insert(serialized_data_.end(), data.begin(), data.end());
#endif  // CTP_IS_HOST
  }

  /**
   * Get task infos
   * @return Vector of task information
   */
  const std::vector<clio::run::LocalTaskInfo> &GetTaskInfos() const {
    return task_infos_;
  }

  /**
   * Get serialized data
   * @return Vector of serialized task data
   */
  const std::vector<char> &GetSerializedData() const {
    return serialized_data_;
  }

  /**
   * Get number of tasks in batch
   * @return Number of tasks
   */
  size_t GetTaskCount() const { return task_infos_.size(); }

  /**
   * Serialize
   * @tparam Archive Archive type
   * @param ar Archive instance
   */
  template <typename Archive>
  void serialize(Archive &ar) {
    ar(task_infos_, serialized_data_);
  }
};

/**
 * SubmitBatchTask - Submit a batch of tasks in a single RPC
 * Allows efficient submission of multiple tasks with minimal network overhead
 */
struct SubmitBatchTask : public clio::run::Task {
  // Batch task data
  IN std::vector<clio::run::LocalTaskInfo> task_infos_;  ///< Task metadata
  IN std::vector<char> serialized_data_;           ///< Serialized task data

  // Results
  OUT clio::run::u32 tasks_completed_;         ///< Number of tasks completed
  OUT clio::run::priv::string error_message_;  ///< Error description if failed

  /**
   * SHM default constructor
   */
  SubmitBatchTask()
      : clio::run::Task(),
        task_infos_(),
        serialized_data_(),
        tasks_completed_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /**
   * Emplace constructor
   */
  explicit SubmitBatchTask(const clio::run::TaskId &task_node,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSubmitBatch),
        task_infos_(),
        serialized_data_(),
        tasks_completed_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSubmitBatch;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Constructor with batch data
   */
  explicit SubmitBatchTask(const clio::run::TaskId &task_node,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           const TaskBatch &batch)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSubmitBatch),
        task_infos_(batch.GetTaskInfos()),
        serialized_data_(batch.GetSerializedData()),
        tasks_completed_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSubmitBatch;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /**
   * Serialize IN and INOUT parameters for network transfer
   * This includes: task_infos_, serialized_data_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(task_infos_, serialized_data_);
  }

  /**
   * Serialize OUT and INOUT parameters for network transfer
   * This includes: tasks_completed_, error_message_
   */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(tasks_completed_, error_message_);
  }

  /**
   * Copy from another SubmitBatchTask
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<SubmitBatchTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy SubmitBatchTask-specific fields
    task_infos_ = other->task_infos_;
    serialized_data_ = other->serialized_data_;
    tasks_completed_ = other->tasks_completed_;
    error_message_ = other->error_message_;
  }

  /**
   * AggregateOut replica results into this task
   */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<SubmitBatchTask>();
    // Each replica completes its own slice of the batch, so the collective
    // count is the SUM.
    tasks_completed_ += replica->tasks_completed_;
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * Memory type for RegisterMemoryTask
 * Distinguishes between CPU shared memory, pinned host memory, and GPU device
 * memory
 */
enum class MemoryType : clio::run::u32 {
  kCpuMemory = 0,         ///< Regular POSIX shared memory (current default)
  kPinnedHostMemory = 1,  ///< cudaHostAlloc / hipHostMalloc / sycl::malloc_host
  kGpuDeviceMemory = 2,   ///< cudaMalloc + IPC handle / sycl::malloc_device
  kManagedUvm = 3,        ///< cudaMallocManaged / sycl::malloc_shared (UVM)
};

/**
 * RegisterMemoryTask - Register client shared memory with runtime
 *
 * When a SHM-mode client creates a new shared memory segment via
 * IncreaseMemory(), it sends this task over TCP to tell the runtime
 * server to attach to the new segment.
 *
 * Extended to support GPU memory backends via MemoryType:
 * - kCpuMemory: Existing POSIX shared memory path
 * - kPinnedHostMemory: GpuShmMmap pinned host memory
 * - kGpuDeviceMemory: GpuMalloc IPC handle-based GPU memory
 */
struct RegisterMemoryTask : public clio::run::Task {
  IN clio::run::u32 alloc_major_;       ///< AllocatorId/BackendId major (pid)
  IN clio::run::u32 alloc_minor_;       ///< AllocatorId/BackendId minor (index)
  IN clio::run::u32 memory_type_;       ///< MemoryType enum value
  IN clio::run::u32 gpu_id_;            ///< GPU device ID (for kGpuDeviceMemory)
  IN clio::run::u64 data_capacity_;     ///< Memory capacity (for kGpuDeviceMemory)
  IN char ipc_handle_bytes_[64];  ///< cudaIpcMemHandle_t raw bytes (for
                                  ///< kGpuDeviceMemory)
  OUT bool success_;

  /** SHM default constructor */
  RegisterMemoryTask()
      : clio::run::Task(),
        alloc_major_(0),
        alloc_minor_(0),
        memory_type_(0),
        gpu_id_(0),
        data_capacity_(0),
        success_(false) {
    memset(ipc_handle_bytes_, 0, sizeof(ipc_handle_bytes_));
  }

  /** Emplace constructor (backward compatible - CPU memory) */
  explicit RegisterMemoryTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query,
                              const ctp::ipc::AllocatorId &alloc_id)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRegisterMemory),
        alloc_major_(alloc_id.major_),
        alloc_minor_(alloc_id.minor_),
        memory_type_(static_cast<clio::run::u32>(MemoryType::kCpuMemory)),
        gpu_id_(0),
        data_capacity_(0),
        success_(false) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRegisterMemory;
    task_flags_.Clear();
    pool_query_ = pool_query;
    memset(ipc_handle_bytes_, 0, sizeof(ipc_handle_bytes_));
  }

  /** Emplace constructor for GPU device memory */
  explicit RegisterMemoryTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query,
                              const ctp::ipc::MemoryBackendId &backend_id,
                              MemoryType mem_type, clio::run::u32 gpu_id,
                              clio::run::u64 data_capacity,
                              const void *ipc_handle_data)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRegisterMemory),
        alloc_major_(backend_id.major_),
        alloc_minor_(backend_id.minor_),
        memory_type_(static_cast<clio::run::u32>(mem_type)),
        gpu_id_(gpu_id),
        data_capacity_(data_capacity),
        success_(false) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRegisterMemory;
    task_flags_.Clear();
    pool_query_ = pool_query;
    if (ipc_handle_data) {
      memcpy(ipc_handle_bytes_, ipc_handle_data, 64);
    } else {
      memset(ipc_handle_bytes_, 0, sizeof(ipc_handle_bytes_));
    }
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(alloc_major_, alloc_minor_, memory_type_, gpu_id_, data_capacity_);
    if constexpr (Archive::is_saving::value) {
      ar.write_binary(ipc_handle_bytes_, 64);
    } else {
      ar.read_binary(ipc_handle_bytes_, 64);
    }
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(success_);
  }

  void Copy(const ctp::ipc::FullPtr<RegisterMemoryTask> &other) {
    Task::Copy(other.template Cast<Task>());
    alloc_major_ = other->alloc_major_;
    alloc_minor_ = other->alloc_minor_;
    memory_type_ = other->memory_type_;
    gpu_id_ = other->gpu_id_;
    data_capacity_ = other->data_capacity_;
    memcpy(ipc_handle_bytes_, other->ipc_handle_bytes_, 64);
    success_ = other->success_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<RegisterMemoryTask>();
    // Registration must hold on EVERY node, so one failure fails the
    // collective and is sticky: a failing replica also forces a non-zero
    // return code, which stops any later success from setting the flag again.
    if (!replica->success_) {
      success_ = false;
      if (GetReturnCode() == 0) {
        SetReturnCode(1);
      }
    } else if (GetReturnCode() == 0) {
      success_ = true;
    }
  }
};

/**
 * RestartContainersTask - Restart containers from saved compose configs
 * Re-creates this node's durable pools from its pool log (conf_dir/wal)
 */
struct RestartContainersTask : public clio::run::Task {
  OUT clio::run::u32 containers_restarted_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  RestartContainersTask()
      : clio::run::Task(), containers_restarted_(0), error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit RestartContainersTask(const clio::run::TaskId &task_node,
                                 const clio::run::PoolId &pool_id,
                                 const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRestartContainers),
        containers_restarted_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRestartContainers;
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
    ar(containers_restarted_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<RestartContainersTask> &other) {
    Task::Copy(other.template Cast<Task>());
    containers_restarted_ = other->containers_restarted_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<RestartContainersTask>();
    // Each node restarts the containers IT hosts, so the collective count is
    // the SUM.
    containers_restarted_ += replica->containers_restarted_;
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * ListContainersTask - Enumerate the active pools/containers in the local
 * daemon. Returns parallel vectors of pool names and pool-id strings (one
 * entry per active pool).
 */
struct ListContainersTask : public clio::run::Task {
  OUT std::vector<std::string> pool_names_;
  OUT std::vector<std::string> pool_ids_;

  /** SHM default constructor */
  ListContainersTask() : clio::run::Task() {}

  /** Emplace constructor */
  explicit ListContainersTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kListContainers) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kListContainers;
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
    ar(pool_names_, pool_ids_);
  }

  void Copy(const ctp::ipc::FullPtr<ListContainersTask> &other) {
    Task::Copy(other.template Cast<Task>());
    pool_names_ = other->pool_names_;
    pool_ids_ = other->pool_ids_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ListContainersTask>();
    for (auto &n : other->pool_names_) {
      pool_names_.push_back(n);
    }
    for (auto &i : other->pool_ids_) {
      pool_ids_.push_back(i);
    }
  }
};

/**
 * GetPoolModuleTask - Resolve a pool to the client library of the module
 * that implements it (issue #1509). A client process loads that library to
 * talk to the pool without linking, or naming, the module itself.
 */
struct GetPoolModuleTask : public clio::run::Task {
  /** Pool name, or "major.minor" for a pool id */
  IN clio::run::priv::string pool_name_;
  /** The pool's id */
  OUT clio::run::PoolId found_pool_id_;
  /** The module's library name (PoolInfo::chimod_name_) */
  OUT clio::run::priv::string chimod_name_;
  /** Absolute path of the module's client library; empty if none */
  OUT clio::run::priv::string client_lib_path_;

  /** SHM default constructor */
  GetPoolModuleTask()
      : clio::run::Task(),
        pool_name_(CLIO_PRIV_ALLOC),
        chimod_name_(CLIO_PRIV_ALLOC),
        client_lib_path_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit GetPoolModuleTask(const clio::run::TaskId &task_node,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query,
                             const std::string &pool_name)
      : clio::run::Task(task_node, pool_id, pool_query,
                        Method::kGetPoolModule),
        pool_name_(CLIO_PRIV_ALLOC, pool_name),
        chimod_name_(CLIO_PRIV_ALLOC),
        client_lib_path_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kGetPoolModule;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(pool_name_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(found_pool_id_, chimod_name_, client_lib_path_);
  }

  void Copy(const ctp::ipc::FullPtr<GetPoolModuleTask> &other) {
    Task::Copy(other.template Cast<Task>());
    pool_name_ = other->pool_name_;
    found_pool_id_ = other->found_pool_id_;
    chimod_name_ = other->chimod_name_;
    client_lib_path_ = other->client_lib_path_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields only (issue #915). The first replica that resolved wins.
    auto replica = other_base.template Cast<GetPoolModuleTask>();
    if (found_pool_id_.IsNull()) {
      found_pool_id_ = replica->found_pool_id_;
      chimod_name_ = replica->chimod_name_;
      client_lib_path_ = replica->client_lib_path_;
    }
  }
};

/**
 * AddNodeTask - Register a new node with all existing nodes in the cluster
 * Broadcasts to all nodes to update their internal hostfile
 */
struct AddNodeTask : public clio::run::Task {
  IN clio::run::priv::string new_node_ip_;
  IN clio::run::u32 new_node_port_;
  OUT clio::run::u64 new_node_id_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  AddNodeTask()
      : clio::run::Task(),
        new_node_ip_(CLIO_PRIV_ALLOC),
        new_node_port_(0),
        new_node_id_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit AddNodeTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query,
                       const std::string &new_node_ip, clio::run::u32 new_node_port)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kAddNode),
        new_node_ip_(CLIO_PRIV_ALLOC, new_node_ip),
        new_node_port_(new_node_port),
        new_node_id_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kAddNode;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(new_node_ip_, new_node_port_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(new_node_id_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<AddNodeTask> &other) {
    Task::Copy(other.template Cast<Task>());
    new_node_ip_ = other->new_node_ip_;
    new_node_port_ = other->new_node_port_;
    new_node_id_ = other->new_node_id_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<AddNodeTask>();
    // Exactly one replica (the leader) allocates the id; the rest answer 0.
    if (new_node_id_ == 0) {
      new_node_id_ = replica->new_node_id_;
    }
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * ChangeAddressTableTask - Update ContainerId->NodeId mapping on a node
 * Broadcasts to all nodes to update their address table for a pool
 */
struct ChangeAddressTableTask : public clio::run::Task {
  IN clio::run::PoolId target_pool_id_;
  IN clio::run::ContainerId container_id_;
  IN clio::run::u32 new_node_id_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  ChangeAddressTableTask()
      : clio::run::Task(),
        target_pool_id_(),
        container_id_(0),
        new_node_id_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit ChangeAddressTableTask(const clio::run::TaskId &task_node,
                                  const clio::run::PoolId &pool_id,
                                  const clio::run::PoolQuery &pool_query,
                                  const clio::run::PoolId &target_pool_id,
                                  clio::run::ContainerId container_id,
                                  clio::run::u32 new_node_id)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kChangeAddressTable),
        target_pool_id_(target_pool_id),
        container_id_(container_id),
        new_node_id_(new_node_id),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kChangeAddressTable;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_pool_id_, container_id_, new_node_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<ChangeAddressTableTask> &other) {
    Task::Copy(other.template Cast<Task>());
    target_pool_id_ = other->target_pool_id_;
    container_id_ = other->container_id_;
    new_node_id_ = other->new_node_id_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY (issue #856) — this task is BROADCAST during container
    // migration, so Copy()'s whole-task assignment would overwrite the
    // origin's identity and re-assign IN fields / priv::strings across
    // segments. See the RecoverContainersTask note.
    auto other = other_base.template Cast<ChangeAddressTableTask>();
    if (error_message_.size() == 0 && other->error_message_.size() > 0) {
      error_message_ = other->error_message_;
    }
  }
};

/**
 * MigrateContainersTask - Orchestrate container migration
 * Processes a list of MigrateInfo entries to move containers between nodes
 */
struct MigrateContainersTask : public clio::run::Task {
  IN clio::run::priv::string migrations_json_;
  OUT clio::run::u32 num_migrated_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  MigrateContainersTask()
      : clio::run::Task(),
        migrations_json_(CLIO_PRIV_ALLOC),
        num_migrated_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit MigrateContainersTask(const clio::run::TaskId &task_node,
                                 const clio::run::PoolId &pool_id,
                                 const clio::run::PoolQuery &pool_query,
                                 const std::string &migrations_json)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kMigrateContainers),
        migrations_json_(CLIO_PRIV_ALLOC, migrations_json),
        num_migrated_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kMigrateContainers;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(migrations_json_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_migrated_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<MigrateContainersTask> &other) {
    Task::Copy(other.template Cast<Task>());
    migrations_json_ = other->migrations_json_;
    num_migrated_ = other->num_migrated_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<MigrateContainersTask>();
    // Migration is partitioned across nodes: each reports what IT moved, so
    // the collective figure is the SUM.
    num_migrated_ += replica->num_migrated_;
    // error_message_ is diagnostic: keep the FIRST replica that reported one,
    // so the failure that set the collective return code is the one the caller
    // sees (last-replica-wins would hide it behind a later success).
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * HeartbeatTask - Liveness probe that just returns success
 * No input or output fields beyond base Task
 */
struct HeartbeatTask : public clio::run::Task {
  /** SHM default constructor */
  HeartbeatTask() : clio::run::Task() {}

  /** Emplace constructor */
  explicit HeartbeatTask(const clio::run::TaskId &task_node,
                         const clio::run::PoolId &pool_id,
                         const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kHeartbeat) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kHeartbeat;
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
  }

  void Copy(const ctp::ipc::FullPtr<HeartbeatTask> &other) {
    Task::Copy(other.template Cast<Task>());
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // Must NOT delegate to Copy(): Copy runs Task::Copy, which overwrites the
    // ORIGIN's task_id_/pool_query_/completer_ with the replica's (issue #915).
    // Corrupting the origin of a SWIM heartbeat is worse than corrupting an
    // ordinary task -- this is the machinery that decides which nodes are
    // alive, so a mangled origin feeds bad liveness into leader election
    // (issue #929, seen firing as the AggregateOut contract-violation guard
    // during leader_elect).
    // HeartbeatTask has no OUT fields of its own -- SerializeOut is just
    // Task::SerializeOut -- so the base aggregation is the whole merge.
    Task::AggregateOut(other_base);
  }
};

/**
 * QueryTaskProgressTask - ask a node whether a specific in-flight replica task
 * is still alive (issue #628). Sent by the origin to a replica's target node
 * when the origin has been waiting on that replica beyond the task-progress
 * interval. The target answers from its recv_map_: kRunning if the replica is
 * still present (received, not yet responded), kGone otherwise (never received,
 * already responded, or dropped by a restart).
 */
struct QueryTaskProgressTask : public clio::run::Task {
  IN clio::run::u64 query_net_key_;    // origin's send_map key (origin task ptr)
  IN clio::run::u32 query_replica_id_; // which replica of that origin
  OUT clio::run::u32 status_;          // 0 = kGone, 1 = kRunning

  /** SHM default constructor */
  QueryTaskProgressTask()
      : clio::run::Task(), query_net_key_(0), query_replica_id_(0), status_(0) {}

  /** Emplace constructor */
  explicit QueryTaskProgressTask(const clio::run::TaskId &task_node,
                                 const clio::run::PoolId &pool_id,
                                 const clio::run::PoolQuery &pool_query,
                                 clio::run::u64 query_net_key,
                                 clio::run::u32 query_replica_id)
      : clio::run::Task(task_node, pool_id, pool_query,
                        Method::kQueryTaskProgress),
        query_net_key_(query_net_key), query_replica_id_(query_replica_id),
        status_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kQueryTaskProgress;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(query_net_key_, query_replica_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(status_);
  }

  void Copy(const ctp::ipc::FullPtr<QueryTaskProgressTask> &other) {
    Task::Copy(other.template Cast<Task>());
    query_net_key_ = other->query_net_key_;
    query_replica_id_ = other->query_replica_id_;
    status_ = other->status_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // Must NOT delegate to Copy(): Task::Copy would overwrite the ORIGIN's
    // identity fields (issue #915) and copy the IN fields query_net_key_ /
    // query_replica_id_ back from the replica.
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<QueryTaskProgressTask>();
    // status_ is 0 = kGone, 1 = kRunning, and the origin starts at 0.
    // "Still running" wins: this answer decides whether a stuck replica gets
    // failed, and wrongly concluding kGone completes a task that is still
    // executing. Sticky-kRunning is also order-independent, unlike Copy's
    // last-replica-wins.
    if (other->status_ != 0) {
      status_ = other->status_;
    }
  }
};

/**
 * RegisterFederationTask - remember a federated runtime (issue #270).
 *
 * Runs on the runtime it is sent to (route with Local()). Stores
 * {fed_id_, fed_name_, fed_addr_, fed_port_} in that runtime's IpcManager so
 * tasks whose PoolQuery carries the id are sent to fed_addr_:fed_port_.
 * fed_id_ 0 = pick the next free id; fed_addr_ empty = 127.0.0.1;
 * fed_port_ 0 = the runtime's own port. upsert_ 1 updates an entry already
 * registered under the same name instead of refusing it (compose). The
 * entry as stored comes back in the out_* fields.
 */
struct RegisterFederationTask : public clio::run::Task {
  IN clio::run::priv::string fed_name_;
  IN clio::run::priv::string fed_addr_;
  IN clio::run::u32 fed_port_;
  IN clio::run::u32 fed_id_;
  IN clio::run::u32 upsert_;
  OUT clio::run::u32 out_id_;
  OUT clio::run::priv::string out_addr_;
  OUT clio::run::u32 out_port_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  RegisterFederationTask()
      : clio::run::Task(),
        fed_name_(CLIO_PRIV_ALLOC),
        fed_addr_(CLIO_PRIV_ALLOC),
        fed_port_(0),
        fed_id_(0),
        upsert_(0),
        out_id_(0),
        out_addr_(CLIO_PRIV_ALLOC),
        out_port_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit RegisterFederationTask(const clio::run::TaskId &task_node,
                                  const clio::run::PoolId &pool_id,
                                  const clio::run::PoolQuery &pool_query,
                                  const std::string &fed_name,
                                  const std::string &fed_addr,
                                  clio::run::u32 fed_port,
                                  clio::run::u32 fed_id,
                                  clio::run::u32 upsert = 0)
      : clio::run::Task(task_node, pool_id, pool_query,
                        Method::kRegisterFederation),
        fed_name_(CLIO_PRIV_ALLOC, fed_name),
        fed_addr_(CLIO_PRIV_ALLOC, fed_addr),
        fed_port_(fed_port),
        fed_id_(fed_id),
        upsert_(upsert),
        out_id_(0),
        out_addr_(CLIO_PRIV_ALLOC),
        out_port_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRegisterFederation;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(fed_name_, fed_addr_, fed_port_, fed_id_, upsert_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(out_id_, out_addr_, out_port_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<RegisterFederationTask> &other) {
    Task::Copy(other.template Cast<Task>());
    fed_name_ = other->fed_name_;
    fed_addr_ = other->fed_addr_;
    fed_port_ = other->fed_port_;
    fed_id_ = other->fed_id_;
    upsert_ = other->upsert_;
    out_id_ = other->out_id_;
    out_addr_ = other->out_addr_;
    out_port_ = other->out_port_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // OUT fields only (issue #915).
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<RegisterFederationTask>();
    out_id_ = replica->out_id_;
    out_addr_ = replica->out_addr_;
    out_port_ = replica->out_port_;
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * EditFederationTask - change where a registered federation is reached
 * (issue #270). new_addr_ empty = keep; new_port_ 0 = keep. Route Local().
 */
struct EditFederationTask : public clio::run::Task {
  IN clio::run::priv::string fed_name_;
  IN clio::run::priv::string new_addr_;
  IN clio::run::u32 new_port_;
  OUT clio::run::u32 out_id_;
  OUT clio::run::priv::string out_addr_;
  OUT clio::run::u32 out_port_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  EditFederationTask()
      : clio::run::Task(),
        fed_name_(CLIO_PRIV_ALLOC),
        new_addr_(CLIO_PRIV_ALLOC),
        new_port_(0),
        out_id_(0),
        out_addr_(CLIO_PRIV_ALLOC),
        out_port_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit EditFederationTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query,
                              const std::string &fed_name,
                              const std::string &new_addr,
                              clio::run::u32 new_port)
      : clio::run::Task(task_node, pool_id, pool_query,
                        Method::kEditFederation),
        fed_name_(CLIO_PRIV_ALLOC, fed_name),
        new_addr_(CLIO_PRIV_ALLOC, new_addr),
        new_port_(new_port),
        out_id_(0),
        out_addr_(CLIO_PRIV_ALLOC),
        out_port_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kEditFederation;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(fed_name_, new_addr_, new_port_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(out_id_, out_addr_, out_port_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<EditFederationTask> &other) {
    Task::Copy(other.template Cast<Task>());
    fed_name_ = other->fed_name_;
    new_addr_ = other->new_addr_;
    new_port_ = other->new_port_;
    out_id_ = other->out_id_;
    out_addr_ = other->out_addr_;
    out_port_ = other->out_port_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // OUT fields only (issue #915).
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<EditFederationTask>();
    out_id_ = replica->out_id_;
    out_addr_ = replica->out_addr_;
    out_port_ = replica->out_port_;
    if (error_message_.size() == 0 && replica->error_message_.size() > 0) {
      error_message_ = replica->error_message_;
    }
  }
};

/**
 * ListFederationsTask - the federations a runtime knows (issue #270), as
 * parallel vectors ordered by id. Route Local().
 */
struct ListFederationsTask : public clio::run::Task {
  OUT std::vector<clio::run::u32> fed_ids_;
  OUT std::vector<std::string> fed_names_;
  OUT std::vector<std::string> fed_addrs_;
  OUT std::vector<clio::run::u32> fed_ports_;
  OUT std::vector<clio::run::u32> fed_alive_;  // 1 = alive, 0 = held dead

  /** SHM default constructor */
  ListFederationsTask() : clio::run::Task() {}

  /** Emplace constructor */
  explicit ListFederationsTask(const clio::run::TaskId &task_node,
                               const clio::run::PoolId &pool_id,
                               const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query,
                        Method::kListFederations) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kListFederations;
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
    ar(fed_ids_, fed_names_, fed_addrs_, fed_ports_, fed_alive_);
  }

  void Copy(const ctp::ipc::FullPtr<ListFederationsTask> &other) {
    Task::Copy(other.template Cast<Task>());
    fed_ids_ = other->fed_ids_;
    fed_names_ = other->fed_names_;
    fed_addrs_ = other->fed_addrs_;
    fed_ports_ = other->fed_ports_;
    fed_alive_ = other->fed_alive_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ListFederationsTask>();
    fed_ids_.insert(fed_ids_.end(), other->fed_ids_.begin(),
                    other->fed_ids_.end());
    fed_names_.insert(fed_names_.end(), other->fed_names_.begin(),
                      other->fed_names_.end());
    fed_addrs_.insert(fed_addrs_.end(), other->fed_addrs_.begin(),
                      other->fed_addrs_.end());
    fed_ports_.insert(fed_ports_.end(), other->fed_ports_.begin(),
                      other->fed_ports_.end());
    fed_alive_.insert(fed_alive_.end(), other->fed_alive_.begin(),
                      other->fed_alive_.end());
  }
};

/**
 * HeartbeatProbeTask - Periodic SWIM failure detector
 * Local periodic task, no extra fields needed
 */
struct HeartbeatProbeTask : public clio::run::Task {
  /** SHM default constructor */
  HeartbeatProbeTask() : clio::run::Task() {}

  /** Emplace constructor */
  explicit HeartbeatProbeTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kHeartbeatProbe) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kHeartbeatProbe;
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
  }

  void Copy(const ctp::ipc::FullPtr<HeartbeatProbeTask> &other) {
    Task::Copy(other.template Cast<Task>());
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // See HeartbeatTask::AggregateOut -- delegating to Copy() would overwrite
    // the ORIGIN's identity fields via Task::Copy (issue #915). This task has
    // no OUT fields of its own, so base aggregation is the whole merge.
    Task::AggregateOut(other_base);
  }
};

/**
 * ProbeRequestTask - Indirect probe request to helper node
 * Remote task: asks a helper node to probe a target on our behalf
 */
struct ProbeRequestTask : public clio::run::Task {
  IN clio::run::u64 target_node_id_;  // node to probe on behalf of requester
  OUT int32_t probe_result_;    // 0 = alive, -1 = unreachable

  /** SHM default constructor */
  ProbeRequestTask() : clio::run::Task(), target_node_id_(0), probe_result_(-1) {}

  /** Emplace constructor */
  explicit ProbeRequestTask(const clio::run::TaskId &task_node,
                            const clio::run::PoolId &pool_id,
                            const clio::run::PoolQuery &pool_query,
                            clio::run::u64 target_node_id)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kProbeRequest),
        target_node_id_(target_node_id),
        probe_result_(-1) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kProbeRequest;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(target_node_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(probe_result_);
  }

  void Copy(const ctp::ipc::FullPtr<ProbeRequestTask> &other) {
    Task::Copy(other.template Cast<Task>());
    target_node_id_ = other->target_node_id_;
    probe_result_ = other->probe_result_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // Must NOT delegate to Copy(): it would overwrite the ORIGIN's identity
    // fields via Task::Copy (issue #915), and it would also copy the IN field
    // target_node_id_ back from the replica.
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<ProbeRequestTask>();
    // SWIM indirect probe: several helpers are asked to reach the same target,
    // and the target is alive if ANY of them got through. probe_result_ is
    // 0 = alive, -1 = unreachable, and the origin starts at -1, so success is
    // sticky and the merge is order-independent. Taking the last replica's
    // answer instead (what Copy did) would let one helper's failed probe
    // erase another's success and declare a live node dead.
    if (other->probe_result_ == 0) {
      probe_result_ = 0;
    }
  }
};

/**
 * RecoverContainersTask - Leader broadcasts recovery plan to surviving nodes
 * Each node updates address_map_, only dest node creates the container
 */
struct RecoverContainersTask : public clio::run::Task {
  IN clio::run::priv::string
      assignments_data_;  // Serialized vector<RecoveryAssignment>
  IN clio::run::u64 dead_node_id_;
  OUT clio::run::u32 num_recovered_;
  OUT clio::run::priv::string error_message_;

  /** SHM default constructor */
  RecoverContainersTask()
      : clio::run::Task(),
        assignments_data_(CLIO_PRIV_ALLOC),
        dead_node_id_(0),
        num_recovered_(0),
        error_message_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  explicit RecoverContainersTask(const clio::run::TaskId &task_node,
                                 const clio::run::PoolId &pool_id,
                                 const clio::run::PoolQuery &pool_query,
                                 const std::string &assignments_data,
                                 clio::run::u64 dead_node_id)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRecoverContainers),
        assignments_data_(CLIO_PRIV_ALLOC, assignments_data),
        dead_node_id_(dead_node_id),
        num_recovered_(0),
        error_message_(CLIO_PRIV_ALLOC) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kRecoverContainers;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(assignments_data_, dead_node_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(num_recovered_, error_message_);
  }

  void Copy(const ctp::ipc::FullPtr<RecoverContainersTask> &other) {
    Task::Copy(other.template Cast<Task>());
    assignments_data_ = other->assignments_data_;
    dead_node_id_ = other->dead_node_id_;
    num_recovered_ = other->num_recovered_;
    error_message_ = other->error_message_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY (issue #856). This used to delegate to Copy(), which
    // is a whole-task assignment: it dragged in Task::Copy — overwriting the
    // ORIGIN's task_id_, pool_query_ and completer_ with the REPLICA's
    // (destroying the origin's identity mid-aggregation, while send_map_ /
    // completion bookkeeping still referenced it) — and re-assigned the IN
    // priv::string assignments_data_ from the replica's shared-memory
    // segment, freeing the origin's buffer through the wrong allocator.
    // That is the `free(): invalid pointer` abort that killed the recovery
    // leader, then the next leader, until the survivors self-fenced and
    // recovery never ran (the leader-election CI hang).
    auto other = other_base.template Cast<RecoverContainersTask>();
    // Recovery is partitioned across nodes: each dest node reports what IT
    // created, so the collective total is the SUM (the old whole-task copy
    // clobbered it with the last replica's count instead).
    num_recovered_ += other->num_recovered_;
    if (error_message_.size() == 0 && other->error_message_.size() > 0) {
      error_message_ = other->error_message_;
    }
  }
};

/**
 * SystemStats - A single sample of system resource utilization.
 * Trivially copyable for ring buffer storage.
 */
struct SystemStats {
  uint64_t timestamp_ns_;       // steady_clock nanoseconds (monotonic)
  uint64_t wall_time_ns_;       // system_clock nanoseconds since Unix epoch
  size_t ram_total_bytes_;      // Total physical RAM
  size_t ram_available_bytes_;  // Available RAM
  float ram_usage_pct_;         // (1 - avail/total) * 100
  float cpu_usage_pct_;         // AggregateOut CPU util 0-100
  uint32_t gpu_count_;          // 0 if no GPUs
  float gpu_usage_pct_;         // Average GPU compute util
  float hbm_usage_pct_;         // Average GPU memory util
  size_t hbm_used_bytes_;       // Total HBM used
  size_t hbm_total_bytes_;      // Total HBM capacity

  SystemStats()
      : timestamp_ns_(0),
        wall_time_ns_(0),
        ram_total_bytes_(0),
        ram_available_bytes_(0),
        ram_usage_pct_(0),
        cpu_usage_pct_(0),
        gpu_count_(0),
        gpu_usage_pct_(0),
        hbm_usage_pct_(0),
        hbm_used_bytes_(0),
        hbm_total_bytes_(0) {}
};

/**
 * SystemMonitorTask - Periodic task that samples system resource utilization.
 * No IN/OUT fields — the task is just a trigger.
 */
struct SystemMonitorTask : public clio::run::Task {
  /** SHM default constructor */
  SystemMonitorTask() : clio::run::Task() {}

  /** Emplace constructor */
  explicit SystemMonitorTask(const clio::run::TaskId &task_node,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSystemMonitor) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSystemMonitor;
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
  }

  void Copy(const ctp::ipc::FullPtr<SystemMonitorTask> &other) {
    Task::Copy(other.template Cast<Task>());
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
 * AnnounceShutdownTask - Broadcast to all nodes that a node is shutting down.
 * Receiving nodes mark the departing node as dead immediately, skipping the
 * SWIM failure detection delay, and the new leader triggers recovery.
 */
struct AnnounceShutdownTask : public clio::run::Task {
  IN clio::run::u64 shutting_down_node_id_;  ///< Node ID that is shutting down

  /** SHM default constructor */
  AnnounceShutdownTask() : clio::run::Task(), shutting_down_node_id_(0) {}

  /** Emplace constructor */
  explicit AnnounceShutdownTask(const clio::run::TaskId &task_node,
                                const clio::run::PoolId &pool_id,
                                const clio::run::PoolQuery &pool_query,
                                clio::run::u64 shutting_down_node_id)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kAnnounceShutdown),
        shutting_down_node_id_(shutting_down_node_id) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kAnnounceShutdown;
    task_flags_.Clear();
    task_flags_.SetBits(TASK_FIRE_AND_FORGET);
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(shutting_down_node_id_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<AnnounceShutdownTask> &other) {
    Task::Copy(other.template Cast<Task>());
    shutting_down_node_id_ = other->shutting_down_node_id_;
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
 * RegisterGpuContainerTask - Register a GPU container with the GPU
 * orchestrator's gpu::PoolManager. Called during pool creation when a ChiMod
 * has a GPU companion library. The device_ptr is obtained from
 * new_chimod_gpu().
 *
 * On GPU: updates gpu::PoolManager::RegisterContainer(pool_id, device_ptr).
 * On CPU: this is a no-op (GPU orchestrator handles it).
 */
struct RegisterGpuContainerTask : public clio::run::Task {
  IN clio::run::PoolId target_pool_id_;
  IN clio::run::u32 container_id_;
  IN void *gpu_container_ptr_;  // Device pointer to gpu::Container

  RegisterGpuContainerTask() : clio::run::Task(), gpu_container_ptr_(nullptr) {}

  explicit RegisterGpuContainerTask(const clio::run::TaskId &task_node,
                                    const clio::run::PoolId &pool_id,
                                    const clio::run::PoolQuery &pool_query,
                                    const clio::run::PoolId &target_pool_id,
                                    clio::run::u32 container_id,
                                    void *gpu_container_ptr)
      : clio::run::Task(task_node, pool_id, pool_query,
                  Method::kRegisterGpuContainer),
        target_pool_id_(target_pool_id),
        container_id_(container_id),
        gpu_container_ptr_(gpu_container_ptr) {}

  // Serialization support
  template <class Archive>
  void save(Archive &ar) const {
    ar(target_pool_id_, container_id_);
    // gpu_container_ptr_ is a device pointer, not serializable across nodes
  }

  template <class Archive>
  void load(Archive &ar) {
    ar(target_pool_id_, container_id_);
    gpu_container_ptr_ = nullptr;
  }

  void Copy(const ctp::ipc::FullPtr<RegisterGpuContainerTask> &other) {
    target_pool_id_ = other->target_pool_id_;
    container_id_ = other->container_id_;
    gpu_container_ptr_ = other->gpu_container_ptr_;
  }

  void CopyStart(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Copy(other_base.template Cast<RegisterGpuContainerTask>());
  }
};

}  // namespace clio::run::admin

#endif  // ADMIN_TASKS_H_
