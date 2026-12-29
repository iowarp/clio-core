/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#include "clio_runtime/evlat.h"
#include "clio_runtime/ipc/ipc_cpu2cpu.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/singletons.h"

namespace clio::run {

Future<Task> IpcCpu2Cpu::RecvIn(IpcManager *ipc, u32 shard) {
  // Drain ONE task off inbound shard ring `shard` (DONTWAIT) and return it as a
  // resolved Future for the CALLING WORKER to route + execute INLINE. issue #807:
  // the ingesting worker executes the request itself (when it maps here) instead
  // of pushing to a lane and SIGUSR1-waking a worker — that lane round-trip and
  // per-request signal syscall were the bulk of the added latency vs the
  // original inline design. Returns an empty Future (get()==nullptr) when the
  // ring is empty. Each shard has exactly one consumer (worker `shard`), so the
  // MPSC contract holds.
  if (!ipc->shm_in_server_ok_ || shard >= ipc->shm_in_servers_.size() ||
      ipc->shm_in_servers_[shard] == nullptr) {
    return Future<Task>();
  }
  while (true) {
    LoadTaskArchive archive;
    ctp::lbm::ClientInfo info =
        ipc->shm_in_servers_[shard]->Recv(archive, ctp::lbm::SHM_MPSC_DONTWAIT);
    if (info.rc != 0) {
      return Future<Task>();
    }
    const auto &tis = archive.GetTaskInfos();
    if (tis.empty()) {
      continue;
    }
    // issue #1039: a request for a pool this node has not created yet (the
    // client connected while the runtime was still composing), or one it is
    // still creating, is HELD -- not dropped, and not run against a
    // half-created container. It used to be consumed off the ring and discarded right here,
    // silently, and its client waited forever: the 4-node coherence suite
    // starts its clients a fixed 5 s after the runtime, and a compose that
    // overran that lost each early client's first request. The client-recv
    // thread admits it once the pool's Create has finished.
    if (!CLIO_POOL_MANAGER->IsClientAdmissible(tis[0].pool_id_)) {
      ipc->GetRun2Run()->DeferClientRecv(std::move(archive), IpcMode::kShm,
                                         info, nullptr);
      continue;
    }
    Future<Task> f = AdmitShm(archive);
    if (f.get() != nullptr) {
      return f;
    }
  }
}

Future<Task> IpcCpu2Cpu::AdmitShm(LoadTaskArchive &archive) {
  const auto &tis = archive.GetTaskInfos();
  if (tis.empty()) {
    return Future<Task>();
  }
  const auto &ti = tis[0];
  auto container = CLIO_POOL_MANAGER->GetStaticContainer(ti.pool_id_).get();
  if (container == nullptr) {
    return Future<Task>();
  }
  clio::run::shared_ptr<clio::run::Task> tp =
      container->AllocLoadTask(ti.method_id_, archive);
  if (tp.IsNull()) {
    HLOG(kError, "IpcCpu2Cpu::AdmitShm: failed to deserialize a client task "
         "for pool {} method {}", ti.pool_id_, ti.method_id_);
    return Future<Task>();
  }
  tp->SetFlags(TASK_EXTERNAL_CLIENT);
  // The Future owns the FutureShm via shared_ptr; pushing it onto the lane
  // copies the Future, so the FutureShm stays alive until the worker (and its
  // RunContext copy) is done with it.
  // The Future ctor ensures tp's RunContext exists (its embedded route_ holds
  // the routing state); BeginRunContext below reuses it (idempotent).
  Future<Task> f(ti.pool_id_, ti.method_id_, tp);
  auto fs = f.GetFutureShm();
  fs->origin_ = ClientOrigin::kClientShm;
  fs->client_pid_ = ti.task_id_.pid_;
  // #1192: this task may read the client's SHM segments until it is gone;
  // the reaper must not unmap them before then. Released by ~RunContext.
  CLIO_IPC->AcquireClientInflight(fs->client_pid_);
  fs->counts_client_inflight_ = true;
  // Preserve the CLIENT's response-matching key (issue #774 / #768). The
  // runtime repurposes task_id_.net_key_ for its own bookkeeping when the task
  // is forwarded cross-node (IpcManagerRun2Run::SendIn overwrites it with the
  // daemon-side send_map key), so a forwarded task's response would otherwise
  // reach the client bearing the DAEMON's key — the client's net_key demux
  // then stashes it forever and Future::Wait() never returns. Mirror of the
  // ZMQ path's save (ipc_cpu2cpu_zmq.cc RecvIn) / restore (SendOut).
  fs->client_net_key_ = ti.task_id_.net_key_;
  // #968: echoed too, so the client can tell the answer from one to an
  // earlier task at the same address.
  fs->client_task_unique_ = ti.task_id_.unique_;
  fs->client_task_major_ = ti.task_id_.major_;
  // The SHM client blocks on its own MPSC server clio-<pid>-<tid>; SendOut routes
  // the result back there using the waiter (the OS pid/tid stamped by SendIn,
  // carried in task_id_). net_key (task_id_.net_key_) is already on the task.
  tp->SetWaiter(ti.task_id_.pid_, ti.task_id_.tid_);
  // Allocate the task's RunContext (and resolve its container) now that it is
  // deserialized, so RouteTask / the worker have an active RunContext.
  f.GetTaskPtr()->BeginRunContext();
  if (clio::run::evlat::On()) {
    if (clio::run::RunContext *rc = f.GetTaskPtr()->RunCtxPtr()) {
      rc->client_arrive_cyc_ = clio::run::evlat::Now();
    }
  }
  return f;
}

void IpcCpu2Cpu::Refuse(IpcManager *ipc, const LoadTaskArchive &request,
                        int rc) {
  const auto &infos = request.GetTaskInfos();
  const std::string name =
      "clio-" + std::to_string(infos.front().task_id_.pid_) + "-shm-out";
  ctp::lbm::ShmMpscTransport *conn = ipc->GetOrCreateShmConn(name);
  if (conn == nullptr) {
    HLOG(kError, "IpcCpu2Cpu::Refuse: no client server '{}'", name);
    return;
  }
  SaveTaskArchive answer(MsgType::kSerializeOut);
  answer.refused_rc_ = static_cast<u32>(rc);
  answer.task_infos_ = infos;
  conn->Send(answer);
}

clio::run::shared_ptr<clio::run::Task> IpcCpu2Cpu::RecvIn(
    IpcManager *ipc, Future<Task> &future,
    u32 method_id, ctp::lbm::Transport *recv_transport) {
  // The inbound MPSC SHM drain (the RecvIn(ipc, lane) overload above) already
  // deserialized the task from the client's serialized bytes and stamped the
  // Future's task pointer before enqueuing it. There is no inline copy_space to
  // deserialize from here, so just return the already-resolved task pointer.
  (void)ipc;
  (void)method_id;
  (void)recv_transport;
  return future.GetTaskPtr();
}

void IpcCpu2Cpu::SendOut(
    IpcManager *ipc, const clio::run::shared_ptr<Task> &task_ptr,
    ctp::lbm::Transport *send_transport) {
  // issue #807: two paths.
  //
  // Default (fast): serialize + transfer INLINE on the worker, right here. The
  // client's dedicated recv thread always drains its out-ring, so this Send only
  // ever blocks transiently under back-pressure, never deadlocks (that is what
  // the #768 refactor's client recv thread guarantees). Measured ~3x faster than
  // the deferred path on latency-bound workloads, because there is no thread
  // handoff on the critical path.
  //
  // Opt-in (CLIO_SHM_ASYNC_SEND): enqueue an OWNING future onto the destination's
  // per-client send queue and return nonblocking; the background sender thread
  // does the transfer. This never stalls a worker on a full client ring, which
  // matters under sustained overload — at a latency cost that is pure overhead
  // when the ring is not full. The owning copy is mandatory (same non-owning
  // self-handle hazard as IpcCpu2CpuZmq::EnqueueSendOut): RunFuture's task_ptr
  // may be a non-owning self-handle, so we take an owning copy to keep the task
  // alive until the sender drains it.
  if (!CLIO_CONFIG_MANAGER->GetShmAsyncSend()) {
    SendOutTransfer(ipc, task_ptr, send_transport);
    return;
  }
  clio::run::Future<Task> owning = task_ptr->RunFuture();
  owning.GetTaskPtr() = task_ptr;
  std::string dest =
      "clio-" + std::to_string(task_ptr->WaiterPid()) + "-shm-out";
  ipc->EnqueueShmSend(dest, std::move(owning));
}

void IpcCpu2Cpu::SendOutTransfer(
    IpcManager *ipc, const clio::run::shared_ptr<Task> &task_ptr,
    ctp::lbm::Transport *send_transport) {
  clio::run::ContainerHold container =
      CLIO_POOL_MANAGER->GetStaticContainer(task_ptr->pool_id_).get();
  auto future_shm = task_ptr->RunFuture().GetFutureShm();

  // Serialize the result and high-level Send it to the originating client's
  // SINGLE per-process response ring ("clio-<client_pid>-shm-out"), drained by
  // that client's RecvShmClientThread. The waiter tid is no longer part of the
  // ring name (one ring per process); it is still carried on the task so the
  // client recv thread can Signal the exact waiting thread. send_transport is
  // used only to Expose bulk descriptors while building the archive; conn->Send
  // performs the actual MPSC transfer (metadata + data).
  std::string name =
      "clio-" + std::to_string(task_ptr->WaiterPid()) + "-shm-out";
  ctp::lbm::ShmMpscTransport *conn = ipc->GetOrCreateShmConn(name);
  if (conn != nullptr) {
    // Restore the CLIENT's response-matching key before serializing: a
    // cross-node round trip leaves task_id_.net_key_ holding run2run's
    // send_map key (see RecvIn above); the client demuxes responses by ITS
    // key, so echo back what it sent. Mirror of ipc_cpu2cpu_zmq.cc SendOut.
    if (!future_shm.IsNull() && future_shm->client_net_key_ != 0) {
      task_ptr->task_id_.net_key_ = future_shm->client_net_key_;
      task_ptr->task_id_.unique_ = future_shm->client_task_unique_;
      task_ptr->task_id_.major_ = future_shm->client_task_major_;
    }
    SaveTaskArchive archive(MsgType::kSerializeOut, send_transport);
    // SaveTask takes a non-const shared_ptr&; copy the (const) handle.
    clio::run::shared_ptr<clio::run::Task> save_handle = task_ptr;
    container->SaveTask(save_handle->method_, archive, save_handle);
    conn->Send(archive);
    if (clio::run::evlat::On()) {
      if (clio::run::RunContext *rc = task_ptr->RunCtxPtr()) {
        // net_enq_cyc_ is stamped when an origin is queued for a peer (and is
        // never cleared; notify_ns_ is reset once rtt_remote is recorded).
        clio::run::evlat::Span(rc->net_enq_cyc_ != 0
                                   ? clio::run::evlat::kOriginResRemote
                                   : clio::run::evlat::kOriginResLocal,
                               rc->client_arrive_cyc_,
                               clio::run::evlat::Now());
      }
    }
  } else {
    HLOG(kError, "IpcCpu2Cpu::SendOut: no client server '{}'", name);
  }

  // Signal completion (per-process: the client's own task is woken via the MPSC
  // response above). The task frees via RAII when the owning shared_ptr (held by
  // the worker's RunContext/Future) drops — no explicit DelTask.
  task_ptr->SetComplete();
  task_ptr->ClearFlags(TASK_DATA_OWNER);
}

}  // namespace clio::run
