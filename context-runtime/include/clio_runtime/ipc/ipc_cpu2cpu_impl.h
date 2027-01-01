/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#ifndef CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_IMPL_H_
#define CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_IMPL_H_

#include "clio_runtime/ipc/ipc_cpu2cpu.h"
#include "clio_runtime/ipc/ipc_cpu2cpu_zmq.h"
#include "clio_runtime/evlat.h"

#include <cerrno>
#include <unordered_map>

namespace clio::run {

// NOTE (SHM refactor): the thread-local ShmOutResponseStash that used to demux
// sibling responses off a per-thread ring is gone. Responses now arrive on the
// single per-process ring and are demuxed centrally by RecvShmClientThread,
// which parks each archive in IpcManager::pending_response_archives_ keyed by
// net_key and wakes the owning waiter — exactly like the ZMQ recv thread. Each
// RecvOut simply blocks on its EventManager and claims its own archive.

template <typename TaskT>
Future<TaskT> IpcCpu2Cpu::SendIn(IpcManager *ipc,
                                      const clio::run::shared_ptr<TaskT> &task_ptr) {
#if !CTP_IS_HOST
  // Host-only SHM client path (MPSC server, SystemInfo, mutex). Never invoked
  // from device kernels; provide an inert device definition so the template
  // compiles in the GPU device pass.
  (void)ipc;
  (void)task_ptr;
  return Future<TaskT>();
#else
  if (task_ptr.IsNull()) return Future<TaskT>();

  // Finalized-client guard (issue #970). ClientFinalize resets the transports
  // this function is about to use, so a submit after it dereferences a dangling
  // one. Complete the task with an error instead.
  //
  // Placed HERE rather than in IpcManager::Send, which is where it started: Send
  // is not the only way in. ClientConnect (reconnect) and RegisterMemory call
  // this directly from ipc_manager.cc -- five sites that bypass Send entirely --
  // and each of them would hit the same dangling transport. Guarding the
  // transport entry points covers those too, and needs no CTP_IS_HOST block of
  // its own because this body is already the host half of one.
  //
  // The runtime self-send path (IpcCpu2Self::SendIn) is deliberately untouched:
  // it uses none of these transports, so excluding it is structural here rather
  // than an is_runtime test.
  if (ipc->client_finalized_.load(std::memory_order_acquire)) {
    HLOG(kWarning,
         "Send(SHM): client is finalized; failing task instead of submitting on a "
         "torn-down transport (issue #970)");
    Future<TaskT> future(task_ptr->pool_id_, task_ptr->method_, task_ptr);
    task_ptr->SetReturnCode(static_cast<u32>(-1));
    task_ptr->SetComplete();
    return future;
  }

  // A reconnect by another thread is replacing what is used below.
  ipc->WaitReconnectDone();

  // #642: the task's virtual address is the response key the worker echoes back
  // so this client thread can match the result to the right Future.
  size_t net_key = reinterpret_cast<size_t>(task_ptr.get());
  task_ptr->task_id_.net_key_ = net_key;

  // The worker routes the result to "clio-<task_id_.pid_>-<task_id_.tid_>", which
  // MUST equal this client thread's MPSC server name. IpcManagerTls names that
  // server with ctp::SystemInfo::GetPid()/GetTid() (the OS tid), but CreateTaskId
  // stamps task_id_.tid_ from the thread model's *logical* id (PthreadModel hands
  // out a TLS counter, not the OS tid) — so without this the response is addressed
  // to a non-existent segment and the client hangs forever. Stamp the routing
  // identity from the same SystemInfo source the server is named with.
  task_ptr->task_id_.pid_ = static_cast<u32>(ctp::SystemInfo::GetPid());
  task_ptr->task_id_.tid_ = static_cast<u32>(ctp::SystemInfo::GetTid());

  // FutureShm now lives in PRIVATE memory owned by the Future's shared_ptr: the
  // worker never touches it; the result returns over this client thread's MPSC
  // server (clio-<pid>-<tid>).
  Future<TaskT> future(task_ptr->pool_id_, task_ptr->method_, task_ptr);
  RunContext *future_shm = future.GetFutureShm().ptr_;
  future_shm->origin_ = ClientOrigin::kClientShm;
  future_shm->sent_generation_ = ipc->GetConnectedGeneration();
  // Ensure this thread's MPSC receive server exists before the response lands.
  ipc->GetTls();
  // The waiter (this client thread) lives on the task's FutureInfo; the response
  // routes by task_id_.net_key_ (set above).
  task_ptr->SetWaiter(static_cast<u32>(ctp::SystemInfo::GetPid()),
                      static_cast<u32>(ctp::SystemInfo::GetTid()));

  // Register for response matching. The raw pointer stays valid as long as the
  // returned Future (or a copy) is alive — the client holds it until Recv.
  // issue #807 / #1489: pick one of the runtime's S inbound rings (see
  // PickShmShardLocked), under the same lock that registers the request.
  u32 shard = 0;
  {
    std::lock_guard<std::mutex> lock(ipc->pending_futures_mutex_);
    shard = ipc->PickShmShardLocked(net_key);
    ipc->pending_zmq_futures_[net_key] = {task_ptr.get(),
                                          clio::run::evlat::Now(), shard};
  }
  ctp::lbm::ShmMpscTransport *conn = ipc->GetOrCreateShmConn(
      "clio-" + std::to_string(ipc->runtime_pid_) + "-shm-in-" +
      std::to_string(shard));
  // A request that a dead runtime can't take stays pending, like one it had
  // when it died: RecvOut notices, reconnects and sends it again.
  auto runtime_gone = [ipc, future_shm] {
    return ipc->SentToEarlierRuntime(*future_shm) || !ipc->IsServerAlive();
  };
  if (conn == nullptr) {
    if (runtime_gone()) return future;
    HLOG(kError, "IpcCpu2Cpu::SendIn: inbound SHM ring unavailable");
    task_ptr->SetComplete();  // unblock the waiter on the error path
    return future;
  }
  // shm_send_transport_ is only used to Expose bulk descriptors while building
  // the archive; conn->Send performs the actual MPSC transfer (metadata+data).
  SaveTaskArchive archive(MsgType::kSerializeIn,
                           ipc->shm_send_transport_.get());
  archive << (*task_ptr);
  int send_rc = conn->Send(archive);
  if (send_rc != 0) {
    if (send_rc == -EPIPE && runtime_gone()) return future;
    // A submit that never reached the daemon must FAIL the future, not hang
    // it (issue #774: every silent drop on this path turns into a client
    // parked forever in Future::Wait).
    HLOG(kError, "IpcCpu2Cpu::SendIn: MPSC send failed rc={} for task {}",
         send_rc, task_ptr->task_id_);
    task_ptr->SetReturnCode(static_cast<clio::run::u32>(-send_rc));
    task_ptr->SetComplete();
  }
  return future;
#endif  // CTP_IS_HOST
}

template <typename TaskT>
bool IpcCpu2Cpu::RecvOut(IpcManager *ipc,
                             Future<TaskT> &future, float max_sec) {
#if !CTP_IS_HOST
  (void)ipc;
  (void)future;
  (void)max_sec;
  return false;
#else
  TaskT *task_ptr = future.get();
  const size_t want_key = task_ptr->task_id_.net_key_;

  // Never-sent task: nothing to wait for, nothing to claim.
  //
  // Both SendIn paths stamp net_key_ with the task's OWN heap address, which
  // cannot be null, and ResendTask re-stamps the same way -- so a zero
  // net_key_ is only ever TaskId's constructor default, i.e. a task that
  // never went over IPC at all. A future built around a task that was filled
  // in and SetComplete()'d locally, never Sent, carries exactly that (the
  // CLIO_RUN_INLINE path builds one). Returning true hands the caller the
  // locally-produced result and lets WaitCpu2Cpu run Destroy(true) ->
  // PostWait.
  //
  // Without this the #968 guard at the bottom treats every such future as a
  // protocol violation: the task IS complete (locally) and there IS no parked
  // archive, which is precisely the aliasing signature that guard looks for.
  // That turned every cache-hit read into rc=-1 (cr_cli_cfs,
  // cte_{get,put}blob_priv_separate, python_gil_release_test), with the bytes
  // already correctly copied.
  if (want_key == 0) {
    return true;
  }

  // Finalized-client escape (issue #970). A task submitted AFTER
  // ClientFinalize can never complete — the response listener is gone and the
  // recv threads are joined — so waiting for it is an unbounded park with no
  // possible wakeup. The reported case is an HDF5 VOL application: clio's
  // atexit handler runs before H5_term_library (atexit is LIFO and the
  // connector cannot register earlier than HDF5), so clio_file_close submits
  // a DelBlob on a torn-down client and exit() never returns.
  //
  // Checked before the spin/park below rather than only inside the loop, so
  // this costs nothing on the healthy path and returns immediately on the
  // dead one.
  if (ipc->client_finalized_.load(std::memory_order_acquire) &&
      !task_ptr->IsComplete()) {
    HLOG(kWarning,
         "Recv(SHM): client is finalized; failing task instead of waiting "
         "for a response that cannot arrive (issue #970)");
    return false;
  }

  // Block on this thread's EventManager until RecvShmClientThread marks this
  // task complete and signals us (SHM analogue of IpcCpu2CpuZmq::RecvOut). The
  // dedicated recv thread — not this thread — drains the single response ring,
  // so app threads no longer poll a per-thread ring or demux siblings here. The
  // 100us bounded Wait is a missed-signal / timeout safety re-check; the named
  // auto-reset event latches a Signal that races the Wait.
  ctp::lbm::EventManager *em = &ipc->GetTls()->event_manager_;
  ctp::Timepoint start;
  start.Now();

  // issue #807/#784: spin-poll for the response before parking. On SHM the
  // round-trip is microseconds; a brief spin catches the completion (set by
  // RecvShmClientThread when it demuxes our archive) without the park/wake +
  // signal syscall that otherwise dominates low-latency round-trips. Bounded by
  // config so a slow/absent response still falls through to the parked Wait.
  const double spin_us =
      static_cast<double>(CLIO_CONFIG_MANAGER->GetShmClientSpinUs());
  if (spin_us > 0.0 && !task_ptr->IsComplete()) {
    ctp::Timepoint spin_now;
    do {
      // issue #807: DRAIN INLINE while spinning instead of waiting for the
      // dedicated RecvShmClientThread to demux our response and signal us. The
      // try-lock inside makes us the sole consumer when we win it (no concurrent
      // Recv with the fallback thread); if another drainer holds it we just poll
      // our own completion below. Draining here also demuxes other waiters'
      // responses, so one active waiter serves the whole process — and it cuts
      // the entire RecvShmClientThread wake+demux hop off the response path,
      // which the split-timing showed dominates the round-trip.
      ipc->DrainShmResponses();
      if (task_ptr->IsComplete()) break;
      spin_now.Now();
    } while (start.GetUsecFromStart(spin_now) < spin_us);
  }

  const auto wait_start = std::chrono::steady_clock::now();
  double next_report_us = 60e6;  // [HANGWATCH-CLIENT], #1147
  while (!task_ptr->IsComplete()) {
    em->Wait(100);
    {
      ctp::Timepoint now;
      now.Now();
      const double waited_us = start.GetUsecFromStart(now);
      if (max_sec > 0 && waited_us >= static_cast<double>(max_sec) * 1e6) {
        return false;
      }
      if (waited_us >= next_report_us) {
        // A response this late is lost, not slow: name the task so the
        // runtimes' logs and tables can be searched for it.
        HLOG(kError, "[HANGWATCH-CLIENT] waited {} ms for task {} (pool {}, "
             "method {}) over SHM", waited_us / 1000.0, task_ptr->task_id_,
             task_ptr->pool_id_, task_ptr->method_);
        next_report_us *= 2;
      }
    }
    // Server-death escape (issue #851): unlike the ZMQ twin of this loop, the
    // SHM wait used to have NO liveness check — a task in flight over SHM when
    // the runtime died (reconnect test: AsyncStopRuntime, then submit) left
    // the client parked here forever, since a dead server can never set
    // FUTURE_COMPLETE. The 1s heartbeat flips server_alive_; reconnect, and
    // when another runtime answers hand the future to the ZMQ RecvOut, whose
    // kClientShm-origin head implements the failover + resend path. Thread
    // max_sec through so timed waits respect the deadline.
    // When the same runtime answers (it was paused, #1706), it still has the
    // request and will answer on the ring this client still reads: keep
    // waiting. Sending it again would run it twice.
    // So does a task whose runtime was already replaced: another thread
    // reconnected, perhaps between two looks of this one.
    // An answer that did arrive is kept: the task must not run twice.
    if (!task_ptr->IsComplete() &&
        !ipc->reconnecting_.load(std::memory_order_acquire) &&
        (!ipc->server_alive_.load(std::memory_order_acquire) ||
         ipc->SentToEarlierRuntime(*future.GetFutureShm().ptr_))) {
      HLOG(kWarning, "Recv(SHM): server died mid-wait; reconnecting");
      const bool retry =
          ipc->client_retry_timeout_ != 0 || ipc->client_try_new_servers_ > 0;
      if (retry) {
        if (!ipc->WaitForServerAndReconnect(wait_start, max_sec,
                                            *future.GetFutureShm().ptr_)) {
          return false;
        }
        if (!ipc->SentToEarlierRuntime(*future.GetFutureShm().ptr_)) continue;
      }
      return IpcCpu2CpuZmq::RecvOut(ipc, future, max_sec);
    }
    // The twin of the entry check above, for a wait that was already parked
    // when another thread began teardown (issue #970).
    if (ipc->client_finalized_.load(std::memory_order_acquire)) {
      HLOG(kWarning,
           "Recv(SHM): client finalized mid-wait; failing task (issue #970)");
      return false;
    }
  }

  // Claim our parked response archive and deserialize into the task. Moving it
  // out and letting it destruct here matches the old stack-archive freeing:
  // output buffers are adopted into the task (TASK_DATA_OWNER) and the archive
  // frees only the wire bytes. Erasing the entry means Future::~Future's
  // CleanupResponseArchive is a no-op on this (consumed) path.
  std::atomic_thread_fence(std::memory_order_acquire);
  std::unique_ptr<LoadTaskArchive> archive;
  {
    std::lock_guard<std::mutex> lock(ipc->pending_futures_mutex_);
    auto it = ipc->pending_response_archives_.find(want_key);
    if (it != ipc->pending_response_archives_.end()) {
      archive = std::move(it->second);
      ipc->pending_response_archives_.erase(it);
    }
  }
  if (archive) {
    archive->ResetBulkIndex();
    archive->msg_type_ = MsgType::kSerializeOut;
    if (archive->refused_rc_ != 0) {
      task_ptr->SetReturnCode(archive->refused_rc_);  // not run (#1760)
    } else {
      *archive >> (*task_ptr);
    }
  } else if (!future.consumed_ && want_key != 0) {
    // want_key == 0: the task never went on the wire. The client completes
    // some tasks itself -- a GetBlob served from the SHM metadata cache or
    // from a pending deferred put (core_client.h) -- and hands back a future
    // with origin kClientShm whose net_key was never stamped (SendIn stamps
    // it). No response exists to claim, so a missing archive is expected.
    //
    // Twin of the check in IpcCpu2CpuZmq::RecvOut -- see the long comment
    // there for why a complete task with no parked archive is a protocol
    // violation rather than a benign miss, and why returning true here hid
    // the #968 read failures behind untouched constructor defaults.
    //
    // consumed_ matters MORE on this path than on the ZMQ twin: the claim
    // above ERASES the entry, so a second Wait() on the same future finds
    // nothing legitimately. Destroy(true) sets consumed_ after Recv returns,
    // so it is false only on the first claim.
    HLOG(kError,
         "IpcCpu2Cpu::RecvOut: task completed with NO response archive for "
         "net_key {} -- the completion came from another task's response "
         "(recycled address). Failing instead of returning defaults. See #968.",
         want_key);
    return false;
  }
  return true;
#endif  // CTP_IS_HOST
}

}  // namespace clio::run

#endif  // CLIO_RUNTIME_INCLUDE_IPC_CPU2CPU_IMPL_H_
