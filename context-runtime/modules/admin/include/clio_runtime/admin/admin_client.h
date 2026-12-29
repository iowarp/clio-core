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

#ifndef ADMIN_CLIENT_H_
#define ADMIN_CLIENT_H_

#include <clio_runtime/clio_runtime.h>

#include "clio_ctp/data_structures/serialization/global_serialize.h"

#include "admin_tasks.h"
#include <clio_runtime/pool_manager.h>

#include <cctype>
#include <string>
#if CTP_IS_HOST
#include "clio_ctp/serialize/msgpack_wrapper.h"
#endif

/**
 * Client API for Admin ChiMod
 *
 * Critical ChiMod for managing ChiPools and runtime lifecycle.
 * Provides methods for external programs to create/destroy pools and stop
 * runtime.
 */

namespace clio::run::admin {

class Client : public clio::run::ContainerClient {
 public:
  /**
   * Default constructor: targets the admin pool.
   *
   * There is exactly one admin pool (kAdminPoolId), so a default admin
   * client means that pool. CLIO_ADMIN default-constructs on first use; when
   * that first use came before ClientInit published its client (ServerInit's
   * pool-log replay does), g_admin kept PoolId(0,0) for the life of the
   * process and every admin task it sent -- `clio_run start`'s AddNode
   * induction among them -- failed to route.
   */
  Client() { Init(clio::run::kAdminPoolId); }

  /**
   * Constructor with pool ID
   */
  explicit Client(const clio::run::PoolId& pool_id) { Init(pool_id); }

  /**
   * Create the Admin container (asynchronous)
   * @param pool_query Pool routing information
   * @param pool_name Unique name for the admin pool (user-provided)
   * @param custom_pool_id Explicit pool ID for the pool being created
   */
  clio::run::Future<CreateTask> AsyncCreate(const clio::run::PoolQuery& pool_query,
                                      const std::string& pool_name,
                                      const clio::run::PoolId& custom_pool_id) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate CreateTask for admin container creation
    // Note: Admin uses BaseCreateTask pattern, not GetOrCreatePoolTask
    // The custom_pool_id is the ID for the pool being created (not the task
    // pool) Pass 'this' as client pointer for PostWait callback
    auto task = ipc_manager->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query, "", pool_name,
        custom_pool_id, this);

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Destroy an existing ChiPool (asynchronous)
   */
  clio::run::Future<DestroyPoolTask> AsyncDestroyPool(
      const clio::run::PoolQuery& pool_query, clio::run::PoolId target_pool_id,
      clio::run::u32 destruction_flags = 0) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate DestroyPoolTask
    auto task = ipc_manager->NewTask<DestroyPoolTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, target_pool_id,
        destruction_flags);

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

#if CTP_IS_HOST
  /**
   * Parse "major.minor" (or a bare "major", minor 0) into a PoolId.
   * @param text candidate pool id text
   * @param out receives the parsed id on success
   * @return true if text is a well-formed pool id
   */
  static bool ParsePoolIdText(const std::string &text, clio::run::PoolId *out) {
    const size_t dot = text.find('.');
    const std::string major_text = text.substr(0, dot);
    const std::string minor_text =
        dot == std::string::npos ? std::string("0") : text.substr(dot + 1);
    auto all_digits = [](const std::string &s) {
      if (s.empty()) return false;
      for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
      }
      return true;
    };
    // Ids are u32; the length cap keeps std::stoul from throwing out_of_range.
    constexpr size_t kMaxDigits = 9;
    if (!all_digits(major_text) || !all_digits(minor_text) ||
        major_text.size() > kMaxDigits || minor_text.size() > kMaxDigits) {
      return false;
    }
    *out = clio::run::PoolId(static_cast<clio::run::u32>(std::stoul(major_text)),
                             static_cast<clio::run::u32>(std::stoul(minor_text)));
    return true;
  }

  /**
   * Resolve a user-supplied pool reference to a pool id. Accepts "major.minor",
   * a bare "major", or a pool name; a name is looked up on the local runtime
   * with the admin Monitor query "pool_id_of://<name>".
   * @param name_or_id pool id text or pool name
   * @return the pool id, or a null PoolId when nothing matches
   */
  clio::run::PoolId ResolvePoolId(const std::string &name_or_id) {
    clio::run::PoolId resolved;
    if (ParsePoolIdText(name_or_id, &resolved)) {
      return resolved;
    }
    auto task = AsyncMonitor(clio::run::PoolQuery::Local(),
                             "pool_id_of://" + name_or_id);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      return clio::run::PoolId::GetNull();
    }
    for (const auto &[container_id, blob] : task->results_) {
      if (blob.empty()) continue;
      msgpack::object_handle oh = msgpack::unpack(blob.data(), blob.size());
      std::string text;
      oh.get().convert(text);
      if (ParsePoolIdText(text, &resolved)) {
        return resolved;
      }
    }
    return clio::run::PoolId::GetNull();
  }

  /**
   * Stop or remove a pool across the cluster, synchronously. Two phases:
   * phase one (kDestroyPoolQuiesceOnly) runs every node's module Destroy so
   * dirty data is made durable while all containers still exist; phase two
   * removes the pool. A nonzero module rc stops the unplug before phase two
   * (the pool stays running) unless kDestroyPoolNoFlush is set. Both phases
   * use Broadcast: a Dynamic query on kDestroyPool resolves to Local.
   * @param pool_id pool to unplug
   * @param flags level flags (kDestroyPoolKeepRestartable, NoFlush, DeleteData)
   * @param err receives the failure message when the result is nonzero (may be null)
   * @param blobs_flushed receives the blobs phase one made durable (may be null)
   * @param bytes_flushed receives the bytes phase one made durable (may be null)
   * @return 0 on success, otherwise the failing return code
   */
  clio::run::u32 UnplugPool(clio::run::PoolId pool_id, clio::run::u32 flags,
                            std::string *err, clio::run::u64 *blobs_flushed,
                            clio::run::u64 *bytes_flushed) {
    auto quiesce = AsyncDestroyPool(clio::run::PoolQuery::Broadcast(), pool_id,
                                    flags | kDestroyPoolQuiesceOnly);
    quiesce.Wait();
    if (blobs_flushed != nullptr) *blobs_flushed = quiesce->blobs_flushed_;
    if (bytes_flushed != nullptr) *bytes_flushed = quiesce->bytes_flushed_;
    const clio::run::u32 flush_rc = quiesce->GetReturnCode();
    if (flush_rc != 0 && (flags & kDestroyPoolNoFlush) == 0) {
      if (err != nullptr) *err = quiesce->error_message_.str();
      return flush_rc;
    }

    auto remove = AsyncDestroyPool(clio::run::PoolQuery::Broadcast(), pool_id, flags);
    remove.Wait();
    const clio::run::u32 rc = remove->GetReturnCode();
    if (rc != 0 && err != nullptr) *err = remove->error_message_.str();
    return rc;
  }
#endif  // CTP_IS_HOST

  /**
   * Create a periodic SendTask for polling the network queue
   * This task polls net_queue_ and processes send operations
   * @param pool_query Pool query for routing
   * @param transfer_flags Transfer flags
   * @param period_us Period in microseconds (default 25us)
   * @return Future for the periodic SendTask
   */
  clio::run::Future<SendTask> AsyncSendPoll(const clio::run::PoolQuery& pool_query,
                                      clio::run::u32 transfer_flags = 0,
                                      double period_us = 25) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate SendTask for polling
    auto task = ipc_manager->NewTask<SendTask>(clio::run::CreateTaskId(), pool_id_,
                                               pool_query, transfer_flags);

    // Set task as periodic if period is specified
    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Receive tasks from network (asynchronous)
   * Can be used for both SerializeIn (receiving inputs) and SerializeOut
   * (receiving outputs)
   */
  clio::run::Future<RecvTask> AsyncRecv(const clio::run::PoolQuery& pool_query,
                                  clio::run::u32 transfer_flags = 0,
                                  double period_us = 25) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate RecvTask
    auto task = ipc_manager->NewTask<RecvTask>(clio::run::CreateTaskId(), pool_id_,
                                               pool_query, transfer_flags);

    // Set task as periodic if period is specified
    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Flush administrative operations (asynchronous)
   */
  clio::run::Future<FlushTask> AsyncFlush(const clio::run::PoolQuery& pool_query) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate FlushTask
    auto task = ipc_manager->NewTask<FlushTask>(clio::run::CreateTaskId(), pool_id_,
                                                pool_query);

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Stop the entire CLIO Runtime runtime (asynchronous)
   */
  clio::run::Future<StopRuntimeTask> AsyncStopRuntime(
      const clio::run::PoolQuery& pool_query, clio::run::u32 shutdown_flags = 0,
      clio::run::u32 grace_period_ms = 5000) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate StopRuntimeTask
    auto task = ipc_manager->NewTask<StopRuntimeTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, shutdown_flags,
        grace_period_ms);

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Compose - Create a pool from a PoolConfig (asynchronous)
   * @param pool_config Configuration for the pool to create
   * @return Future for the compose task
   */
  clio::run::Future<ComposeTask<clio::run::PoolConfig>> AsyncCompose(
      const clio::run::PoolConfig& pool_config) {
    auto* ipc_manager = CLIO_IPC;

    // Create ComposeTask with PoolConfig passed directly to constructor
    auto task_ptr =
        ipc_manager->NewTask<clio::run::admin::ComposeTask<clio::run::PoolConfig>>(
            clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_config.pool_query_,
            pool_config);

    // Submit to runtime and return Future
    return ipc_manager->Send(task_ptr);
  }

  /**
   * ClientConnect - Check if runtime is alive (asynchronous)
   * Polls for ZMQ connect requests and responds
   * @param pool_query Pool routing information
   * @param period_us Period in microseconds (default 5000us = 5ms, 0 =
   * one-shot)
   * @return Future for the connect task
   */
  clio::run::Future<ClientConnectTask> AsyncClientConnect(
      const clio::run::PoolQuery& pool_query, double period_us = 5000) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<ClientConnectTask>(clio::run::CreateTaskId(),
                                                        pool_id_, pool_query);

    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    return ipc_manager->Send(task);
  }

  /**
   * ClientRecv - Receive tasks from ZMQ clients (asynchronous, periodic)
   * Polls ZMQ ROUTER sockets for incoming client task submissions
   * @param pool_query Pool routing information
   * @param period_us Period in microseconds (default 100us)
   * @return Future for the client recv task
   */
  clio::run::Future<ClientRecvTask> AsyncClientRecv(const clio::run::PoolQuery& pool_query,
                                              double period_us = 100) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<ClientRecvTask>(clio::run::CreateTaskId(),
                                                     pool_id_, pool_query);

    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    return ipc_manager->Send(task);
  }

  /**
   * ClientSend - Send completed task outputs to ZMQ clients (asynchronous, periodic)
   * Polls net_queue_ kClientSendTcp/kClientSendIpc priorities
   * @param pool_query Pool routing information
   * @param period_us Period in microseconds (default 100us)
   * @return Future for the client send task
   */
  clio::run::Future<ClientSendTask> AsyncClientSend(const clio::run::PoolQuery& pool_query,
                                              double period_us = 100) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<ClientSendTask>(clio::run::CreateTaskId(),
                                                     pool_id_, pool_query);

    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    return ipc_manager->Send(task);
  }

  /**
   * WreapDeadIpcs - Periodic task to reap shared memory from dead processes
   * Calls IpcManager::WreapDeadIpcs() to clean up orphaned shared memory
   * segments
   * @param pool_query Pool routing information
   * @param period_us Period in microseconds (default 1000000us = 1s)
   * @return Future for the WreapDeadIpcs task
   */
  clio::run::Future<WreapDeadIpcsTask> AsyncWreapDeadIpcs(
      const clio::run::PoolQuery& pool_query, double period_us = 1000000) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate WreapDeadIpcsTask
    auto task = ipc_manager->NewTask<WreapDeadIpcsTask>(clio::run::CreateTaskId(),
                                                        pool_id_, pool_query);

    // Set task as periodic if period is specified
    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }

  /**
   * Unified Monitor - Query any chimod for runtime state (asynchronous)
   * All chimods implement kMonitor:9 with this task type.
   *
   * @param pool_query Query for routing this task
   * @param query Free-form query string
   * @return Future for MonitorTask with results
   */
  clio::run::Future<MonitorTask> AsyncMonitor(const clio::run::PoolQuery& pool_query,
                                        const std::string& query) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<MonitorTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, query);
    return ipc_manager->Send(task);
  }

  /**
   * Submit a batch of tasks in a single RPC (asynchronous)
   * Allows efficient submission of multiple tasks with minimal network overhead
   *
   * @param pool_query Query for routing this task
   * @param batch TaskBatch containing the tasks to submit
   * @return Future for SubmitBatchTask with completion results
   */
  clio::run::Future<SubmitBatchTask> AsyncSubmitBatch(
      const clio::run::PoolQuery& pool_query, const TaskBatch& batch) {
    auto* ipc_manager = CLIO_IPC;

    // Allocate SubmitBatchTask with batch data
    auto task = ipc_manager->NewTask<SubmitBatchTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, batch);

    // Submit to runtime and return Future
    return ipc_manager->Send(task);
  }
  /**
   * RegisterMemory - Tell runtime to attach to a client shared memory segment
   * @param pool_query Pool routing information
   * @param alloc_id Allocator ID (major=pid, minor=index) to register
   * @return Future for RegisterMemoryTask
   */
  clio::run::Future<RegisterMemoryTask> AsyncRegisterMemory(
      const clio::run::PoolQuery& pool_query, const ctp::ipc::AllocatorId& alloc_id) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<RegisterMemoryTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, alloc_id);

    return clio::run::IpcCpu2CpuZmq::SendIn(
        ipc_manager, task,
        clio::run::IpcMode::kTcp);
  }
  /**
   * RestartContainers - Re-create pools from saved restart configs
   * @param pool_query Pool routing information
   * @return Future for the RestartContainers task
   */
  clio::run::Future<RestartContainersTask> AsyncRestartContainers(
      const clio::run::PoolQuery& pool_query) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<RestartContainersTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);

    return ipc_manager->Send(task);
  }

#if CTP_IS_HOST
  /**
   * Re-create THIS node's container of a durable pool from its pool-log
   * entry (restart replay). Compose entries are re-composed with restart
   * semantics; API entries re-run their create with the recorded params.
   * @param e the pool-log entry
   * @return Future for the create task
   */
  clio::run::Future<GetOrCreatePoolTask<CreateParams>> AsyncRecreatePool(
      const clio::run::PoolManager::PoolLogEntry &e) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<GetOrCreatePoolTask<CreateParams>>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId,
        clio::run::PoolQuery::Local(), e.chimod_name, e.pool_name, e.pool_id,
        nullptr);
    task->do_compose_ = e.compose;
    clio::run::priv::string raw(CLIO_PRIV_ALLOC, e.chimod_params);
    if (e.compose) {
      auto pool_config =
          clio::run::Task::Deserialize<clio::run::PoolConfig>(raw);
      pool_config.restart_ = true;
      clio::run::Task::Serialize(CLIO_PRIV_ALLOC, task->chimod_params_,
                                 pool_config);
    } else {
      task->chimod_params_ = raw;  // byte for byte: binary CreateParams
    }
    return ipc_manager->Send(task);
  }
#endif

  /**
   * ListContainers - Enumerate active pools/containers in the local daemon.
   * @param pool_query Pool routing information (use Dynamic/local).
   * @return Future for the ListContainers task; on completion the task's
   *         pool_names_ / pool_ids_ vectors hold the active pools.
   */
  clio::run::Future<ListContainersTask> AsyncListContainers(
      const clio::run::PoolQuery& pool_query) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<ListContainersTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);

    return ipc_manager->Send(task);
  }

  /**
   * RegisterFederation - remember a federated runtime (issue #270) on the
   * runtime this client is connected to.
   * @param pool_query Pool routing (use Local())
   * @param fed_name Semantic name to remember the federation by (required)
   * @param fed_addr Name node address ("" = 127.0.0.1, same machine)
   * @param fed_port Name node peer port (0 = the runtime's own port)
   * @param fed_id Federation id tasks will carry (0 = pick the next free one)
   * @return Future for the RegisterFederationTask; out_id_/out_addr_/
   *         out_port_ hold the entry as stored
   */
  clio::run::Future<RegisterFederationTask> AsyncRegisterFederation(
      const clio::run::PoolQuery& pool_query, const std::string& fed_name,
      const std::string& fed_addr = "", clio::run::u32 fed_port = 0,
      clio::run::FederationId fed_id = clio::run::kNullFederationId,
      bool upsert = false) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<RegisterFederationTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, fed_name, fed_addr,
        fed_port, fed_id, upsert ? 1u : 0u);
    return ipc_manager->Send(task);
  }

  /**
   * EditFederation - change where a registered federation is reached.
   * @param pool_query Pool routing (use Local())
   * @param fed_name Name the federation was registered under
   * @param new_addr New name node address ("" = keep)
   * @param new_port New name node port (0 = keep)
   * @return Future for the EditFederationTask
   */
  clio::run::Future<EditFederationTask> AsyncEditFederation(
      const clio::run::PoolQuery& pool_query, const std::string& fed_name,
      const std::string& new_addr, clio::run::u32 new_port) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<EditFederationTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, fed_name, new_addr,
        new_port);
    return ipc_manager->Send(task);
  }

  /**
   * ListFederations - the federations a runtime knows.
   * @param pool_query Pool routing (use Local())
   * @return Future for the ListFederationsTask
   */
  clio::run::Future<ListFederationsTask> AsyncListFederations(
      const clio::run::PoolQuery& pool_query) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<ListFederationsTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);
    return ipc_manager->Send(task);
  }

  /**
   * GetPoolModule - Resolve a pool to its module's client library (#1509).
   * @param pool_query Pool routing information (use Local)
   * @param pool_name the pool's name, or "major.minor" for its id
   * @return Future whose task holds found_pool_id_, chimod_name_ and
   *         client_lib_path_; return code ENOENT if the pool or its client
   *         library does not exist
   */
  clio::run::Future<GetPoolModuleTask> AsyncGetPoolModule(
      const clio::run::PoolQuery& pool_query, const std::string& pool_name) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<GetPoolModuleTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, pool_name);
    return ipc_manager->Send(task);
  }

  /**
   * AddNode - Register a new node with all nodes in the cluster
   * @param pool_query Pool routing (use Broadcast to reach all nodes)
   * @param new_node_ip IP address of the new node
   * @param new_node_port Port of the new node's runtime
   * @return Future for the AddNode task
   */
  clio::run::Future<AddNodeTask> AsyncAddNode(const clio::run::PoolQuery& pool_query,
                                        const std::string& new_node_ip,
                                        clio::run::u32 new_node_port) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<AddNodeTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query,
        new_node_ip, new_node_port);
    return ipc_manager->Send(task);
  }

  /**
   * ChangeAddressTable - Update ContainerId->NodeId mapping on nodes
   * @param pool_query Pool routing (use Broadcast to reach all nodes)
   * @param target_pool_id Pool whose address table to update
   * @param container_id Container being remapped
   * @param new_node_id New node ID for the container
   * @return Future for the ChangeAddressTable task
   */
  clio::run::Future<ChangeAddressTableTask> AsyncChangeAddressTable(
      const clio::run::PoolQuery& pool_query,
      const clio::run::PoolId& target_pool_id,
      clio::run::ContainerId container_id,
      clio::run::u32 new_node_id) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<ChangeAddressTableTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query,
        target_pool_id, container_id, new_node_id);
    return ipc_manager->Send(task);
  }

  /**
   * Heartbeat - Liveness probe to a specific node
   * @param pool_query Pool routing (use Physical(node_id) to target a node)
   * @return Future for the HeartbeatTask
   */
  clio::run::Future<HeartbeatTask> AsyncHeartbeat(const clio::run::PoolQuery& pool_query) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<HeartbeatTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);
    task->SetFlags(TASK_LIVENESS_PROBE);  // reaches a node marked dead (#1222)
    return ipc_manager->Send(task);
  }

  /**
   * QueryTaskProgress - ask a node whether a specific replica task is still
   * alive (issue #628). Route with Physical(node_id) to the replica's node.
   * The task's status_ is 1 (kRunning) if that node still holds the replica,
   * 0 (kGone) otherwise.
   * @param pool_query Pool routing (use Physical(node_id) to target a node)
   * @param net_key The origin's send_map key (origin task pointer)
   * @param replica_id Which replica of that origin
   * @return Future for the QueryTaskProgressTask
   */
  clio::run::Future<QueryTaskProgressTask> AsyncQueryTaskProgress(
      const clio::run::PoolQuery& pool_query, clio::run::u64 net_key,
      clio::run::u32 replica_id) {
    auto* ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<QueryTaskProgressTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, net_key, replica_id);
    return ipc_manager->Send(task);
  }

  /**
   * HeartbeatProbe - Periodic SWIM failure detector
   * @param pool_query Pool routing (use Local())
   * @param period_us Period in microseconds (default 2000000us = 2s)
   * @return Future for the HeartbeatProbeTask
   */
  clio::run::Future<HeartbeatProbeTask> AsyncHeartbeatProbe(
      const clio::run::PoolQuery& pool_query, double period_us = 2000000) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<HeartbeatProbeTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);

    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }

    return ipc_manager->Send(task);
  }

  /**
   * ProbeRequest - Ask a helper node to probe a target on our behalf
   * @param pool_query Pool routing (use Physical(helper_node_id))
   * @param target_node_id Node to probe
   * @return Future for the ProbeRequestTask
   */
  clio::run::Future<ProbeRequestTask> AsyncProbeRequest(
      const clio::run::PoolQuery& pool_query, clio::run::u64 target_node_id) {
    auto* ipc_manager = CLIO_IPC;

    auto task = ipc_manager->NewTask<ProbeRequestTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, target_node_id);
    task->SetFlags(TASK_LIVENESS_PROBE);  // reaches a node marked dead (#1222)

    return ipc_manager->Send(task);
  }

  /**
   * MigrateContainers - Orchestrate container migration
   * @param pool_query Pool routing
   * @param migrations Vector of MigrateInfo describing migrations to perform
   * @return Future for the MigrateContainers task
   */
  clio::run::Future<MigrateContainersTask> AsyncMigrateContainers(
      const clio::run::PoolQuery& pool_query,
      const std::vector<clio::run::MigrateInfo>& migrations) {
    auto* ipc_manager = CLIO_IPC;
    // Serialize migrations using GlobalSerialize
    std::vector<char> buf;
    {
      ctp::ipc::GlobalSerialize<std::vector<char>> ar(buf);
      ar(migrations);
      ar.Finalize();
    }
    auto task = ipc_manager->NewTask<MigrateContainersTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, std::string(buf.begin(), buf.end()));
    return ipc_manager->Send(task);
  }
  /**
   * RecoverContainers - Broadcast recovery plan to all surviving nodes
   * @param pool_query Pool routing (typically Broadcast)
   * @param assignments Recovery assignments computed by leader
   * @param dead_node_id ID of the dead node being recovered
   * @return Future for the RecoverContainers task
   */
  clio::run::Future<RecoverContainersTask> AsyncRecoverContainers(
      const clio::run::PoolQuery& pool_query,
      const std::vector<clio::run::RecoveryAssignment>& assignments,
      clio::run::u64 dead_node_id) {
    auto* ipc_manager = CLIO_IPC;
    std::vector<char> buf;
    {
      ctp::ipc::GlobalSerialize<std::vector<char>> ar(buf);
      ar(assignments);
      ar.Finalize();
    }
    auto task = ipc_manager->NewTask<RecoverContainersTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, std::string(buf.begin(), buf.end()), dead_node_id);
    return ipc_manager->Send(task);
  }
  /**
   * SystemMonitor - Periodic system resource utilization sampling
   * @param pool_query Pool routing (use Local())
   * @param period_us Period in microseconds (default 1000000us = 1s)
   * @return Future for the SystemMonitorTask
   */
  clio::run::Future<SystemMonitorTask> AsyncSystemMonitor(
      const clio::run::PoolQuery &pool_query, double period_us = 1000000) {
    auto *ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<SystemMonitorTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query);
    if (period_us > 0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }
    return ipc_manager->Send(task);
  }

  /**
   * AnnounceShutdown - Broadcast that a node is shutting down
   * Receiving nodes mark the departing node as dead immediately.
   * @param pool_query Pool routing (use Broadcast())
   * @param shutting_down_node_id Node ID that is shutting down
   * @return Future for the AnnounceShutdownTask
   */
  clio::run::Future<AnnounceShutdownTask> AsyncAnnounceShutdown(
      const clio::run::PoolQuery &pool_query, clio::run::u64 shutting_down_node_id) {
    auto *ipc_manager = CLIO_IPC;
    auto task = ipc_manager->NewTask<AnnounceShutdownTask>(
        clio::run::CreateTaskId(), pool_id_, pool_query, shutting_down_node_id);
    return ipc_manager->Send(task);
  }
};

}  // namespace clio::run::admin

#endif  // ADMIN_CLIENT_H_