/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#ifndef CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_H_
#define CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_H_

#include "clio_runtime/types.h"
#include "clio_runtime/task.h"

namespace clio::run {

class IpcManager;
class LoadTaskArchive;

/**
 * IPC transport for CPU client → CPU runtime via shared memory (lightbeam).
 */
struct IpcCpu2Cpu {
  /** Serialize task into SHM ring buffer and enqueue to worker (inbound). */
  template <typename TaskT>
  static Future<TaskT> SendIn(IpcManager *ipc,
                              const clio::run::shared_ptr<TaskT> &task_ptr);

  /**
   * Drain one message from the runtime's single inbound MPSC SHM ring
   * (IpcManager::shm_in_server_, DONTWAIT). If a client task is waiting,
   * deserialize it, build a server-side FutureShm carrying the client's
   * response identity, pick a worker lane via Scheduler::ClientMapTask, and
   * push the Future there for the normal dispatch path.
   *
   * Called ONLY from IpcManager::RecvShmServerThread — a dedicated non-worker
   * thread, exactly like the ZMQ path's ClientRecvThread. The ring is
   * single-consumer, so that one caller is the whole contract; no worker or
   * scheduler involvement is needed to establish it.
   * @return true if a task was received and enqueued.
   */
  // #807: pop one task off shard ring `shard`, deserialize it, and return it as
  // a resolved Future for the calling worker to route + execute INLINE. Empty
  // Future (get()==nullptr) when the ring has nothing. No lane push, no wakeup.
  static Future<Task> RecvIn(IpcManager *ipc, u32 shard);

  /**
   * Turn one received SHM client request into a resolved server-side Future:
   * deserialize it with its pool's static container and stamp the client's
   * response identity (origin, pid, net_key, waiter) on it. Shared by RecvIn
   * and by the deferred-request replay (issue #1039), which admits a request
   * that arrived before its pool existed.
   * @param archive The received request; its task is consumed.
   * @return The resolved Future, or an empty one (get()==nullptr) when the
   *         pool is still unknown or the task fails to deserialize.
   */
  static Future<Task> AdmitShm(LoadTaskArchive &archive);

  /**
   * Answer a SHM client request that is not going to run (#1760): the
   * client's task ends with `rc`.
   * @param ipc IpcManager
   * @param request The received request, not deserialized.
   * @param rc The return code for the client's task.
   */
  static void Refuse(IpcManager *ipc, const LoadTaskArchive &request, int rc);

  /** Deserialize task from SHM ring buffer on runtime side (inbound). */
  static clio::run::shared_ptr<clio::run::Task> RecvIn(
      IpcManager *ipc, Future<Task> &future,
      u32 method_id, ctp::lbm::Transport *recv_transport);

  /** Outbound response (SHM). issue #807: this no longer transfers on the
   *  caller (worker) thread — it enqueues an owning future onto the
   *  destination's per-client send queue (IpcManager::EnqueueShmSend),
   *  nonblocking, and returns. The background sender thread later calls
   *  SendOutTransfer to do the serialize + ring transfer + completion. */
  static void SendOut(
      IpcManager *ipc, const clio::run::shared_ptr<Task> &task_ptr,
      ctp::lbm::Transport *send_transport);

  /** issue #807: the actual serialize + MPSC transfer + completion, run on the
   *  background sender thread (IpcManager::SendShmServerThread), never on a
   *  worker. `send_transport` is a SHM transport owned by the sender thread,
   *  used only to Expose bulk descriptors. */
  static void SendOutTransfer(
      IpcManager *ipc, const clio::run::shared_ptr<Task> &task_ptr,
      ctp::lbm::Transport *send_transport);

  /** Wait for COMPLETE, then deserialize outputs (outbound). */
  template <typename TaskT>
  static bool RecvOut(IpcManager *ipc,
                      Future<TaskT> &future, float max_sec);
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_H_
