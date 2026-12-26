/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#ifndef CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_ZMQ_H_
#define CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_ZMQ_H_

#include "clio_runtime/types.h"
#include "clio_runtime/task.h"

namespace clio::run {

class IpcManager;

/**
 * IPC transport for CPU client → CPU runtime via ZeroMQ (TCP or IPC).
 *
 * Two-phase SendOut/RecvIn:
 *   Phase 1 (worker inline): EnqueueSendOut enqueues to net_queue_
 *   Phase 2 (net worker periodic): SendOut/RecvIn do actual I/O
 */
struct IpcCpu2CpuZmq {
  /** Serialize and send via ZMQ (inbound). */
  template <typename TaskT>
  static Future<TaskT> SendIn(IpcManager *ipc,
                              const clio::run::shared_ptr<TaskT> &task_ptr,
                              IpcMode mode);

  /**
   * Net-worker RecvIn: poll ZMQ transports for incoming tasks.
   * Called by Admin::ClientRecv periodic coroutine.
   * Deserializes tasks, creates FutureShm, enqueues to worker lanes.
   * @param ipc IpcManager
   * @param tasks_received Output: number of tasks received
   * @return true if any work was done
   */
  static bool RecvIn(IpcManager *ipc, u32 &tasks_received);

  /**
   * Answer a TCP/IPC client request that is not going to run (#1760). The
   * client's task ends with `rc`. The send worker sends the answer.
   * @param ipc IpcManager
   * @param mode Client transport (kTcp or kIpc)
   * @param transport Transport the request arrived on
   * @param request The received request, not deserialized
   * @param recv_info The transport's receive info (fd / routing identity)
   * @param rc The return code for the client's task
   */
  static void Refuse(IpcManager *ipc, IpcMode mode,
                     ctp::lbm::Transport *transport,
                     const LoadTaskArchive &request,
                     const ctp::lbm::ClientInfo &recv_info, int rc);

  /**
   * Admit one received TCP/IPC client request: deserialize it, stamp the
   * client's response route on a new Future, and push it onto the ingress
   * lane. Used by RecvIn and by the deferred-request replay (issue #1039).
   * @param ipc IpcManager
   * @param mode Client transport (kTcp or kIpc)
   * @param transport Transport the request arrived on
   * @param archive The received request; its task is consumed and its
   *        transport-owned receive handles are released
   * @param recv_info The transport's receive info (fd / routing identity)
   * @return true if the request was enqueued for a worker
   */
  static bool AdmitZmq(IpcManager *ipc, IpcMode mode,
                       ctp::lbm::Transport *transport,
                       LoadTaskArchive &archive,
                       const ctp::lbm::ClientInfo &recv_info);

  /**
   * Worker-inline SendOut: enqueue completed task to net_queue_.
   * The actual ZMQ send happens in the net-worker SendOut phase.
   */
  static void EnqueueSendOut(IpcManager *ipc,
                             const clio::run::shared_ptr<Task> &task,
                             ClientOrigin origin);

  /**
   * Net-worker SendOut: serialize outputs and send via ZMQ.
   * Called by Admin::ClientSend periodic coroutine.
   * Pops from net_queue_, serializes, sends response to client.
   * @param ipc IpcManager
   * @param tasks_sent Output: number of tasks sent
   * @param deferred_deletes Tasks to delete on next invocation (zero-copy safety)
   * @return true if any work was done
   */
  static bool SendOut(IpcManager *ipc, u32 &tasks_sent,
                      std::vector<clio::run::shared_ptr<Task>> &deferred_deletes);

  /** Wait for COMPLETE, deserialize from pending archives (outbound). */
  template <typename TaskT>
  static bool RecvOut(IpcManager *ipc,
                      Future<TaskT> &future, float max_sec);

  /** Re-send a task via ZMQ after server restart. */
  template <typename TaskT>
  static void ResendTask(IpcManager *ipc, Future<TaskT> &future);

  /**
   * Emit the one-shot client-response send tally (#968).
   *
   * SendOut's send/fail counters were only observable through a 1-in-256
   * kDebug line, which a default build compiles out entirely, so a run could
   * retry or drop responses with nothing in the log to show it. Called once
   * from ~IpcManager(); a no-op when this process sent nothing.
   */
  static void LogSendTally();
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_ZMQ_H_
