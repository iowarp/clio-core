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

#ifndef CLIO_RUNTIME_INCLUDE_MANAGERS_IPC_MANAGER_H_
#define CLIO_RUNTIME_INCLUDE_MANAGERS_IPC_MANAGER_H_

#include <atomic>
#include <chrono>
#include <functional>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "clio_ctp/data_structures/priv/array_vector.h"
#include "clio_ctp/memory/allocator/round_robin_allocator.h"
#include "clio_ctp/util/gpu_intrinsics.h"
#include "clio_runtime/manager.h"
#include "clio_runtime/corwlock.h"
#include "clio_runtime/batch_manager.h"
#include "clio_runtime/scheduler/scheduler.h"
#include "clio_runtime/task.h"
#include "clio_runtime/task_archives.h"
#include "clio_runtime/peer_lease.h"
#include "clio_runtime/peer_protocols.h"
#include "clio_runtime/takeover_votes.h"
#include "clio_runtime/types.h"
#include "clio_runtime/worker.h"
#include "clio_runtime/ipc/client_request_log.h"
#include "clio_runtime/ipc/ipc_cpu2self.h"
#include "clio_runtime/ipc/ipc_cpu2cpu.h"
#include "clio_runtime/ipc/ipc_cpu2cpu_zmq.h"
#include "clio_runtime/ipc/ipc_gpu2cpu.h"
#include "clio_runtime/ipc/ipc_run2run.h"
#include "clio_ctp/data_structures/serialization/serialize_common.h"
#include "clio_ctp/lightbeam/transport_factory_impl.h"
#include "clio_ctp/lightbeam/peer_dial_table.h"
#include "clio_ctp/memory/backend/posix_shm_mmap.h"
#include "clio_ctp/lightbeam/shm_mpsc_transport.h"
#include "clio_runtime/gpu/gpu_info.h"

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
#include "clio_runtime/gpu/gpu_ipc_manager.h"
#endif
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM
#include "clio_ctp/memory/allocator/arena_allocator.h"
#include "clio_ctp/memory/backend/gpu_malloc.h"
#include "clio_ctp/memory/backend/gpu_shm_mmap.h"
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#endif

namespace clio::run {

// Forward declaration of gpu::IpcManager
namespace gpu { class IpcManager; }

// Forward declarations — full definitions in local_task_archives.h,
// included after CLIO_IPC is defined at the bottom of this header.
template <typename BufferT> class LocalSaveTaskArchive;
template <typename BufferT> class LocalLoadTaskArchive;
using DefaultSaveArchive = LocalSaveTaskArchive<clio::run::priv::vector<char>>;
using DefaultLoadArchive = LocalLoadTaskArchive<clio::run::priv::vector<char>>;
enum class LocalMsgType : uint8_t;

/**
 * Network queue priority levels for send operations
 */
enum class NetQueuePriority : u32 {
  // Cross-node sends are split into latency vs I/O lanes by the
  // routing layer (RouteGlobal / Worker::EndTask) using
  // container->GetTaskStats(task).io_size_:
  //   io_size_ <  kLargeIOThreshold (4 KiB) -> kSendIn/OutLatency
  //   io_size_ >= kLargeIOThreshold          -> kSendIn/OutIO
  // The Send periodic drains all latency-lane tasks first, then a
  // bounded byte budget (~8 MiB) of IO-lane tasks, then re-checks
  // latency. This is the same admission control the scheduler uses
  // for routing tasks to scheduler vs I/O workers, applied to the
  // network plane: SWIM heartbeats (io_size_ == 0) and small ACKs
  // never sit behind a 1 MiB PutBlob.
  kSendInLatency = 0,  ///< Cross-node forward, <4 KiB (probes, metadata)
  kSendInIO = 1,       ///< Cross-node forward, >=4 KiB (bulk data)
  kSendOutLatency = 2, ///< Cross-node response, <4 KiB
  kSendOutIO = 3,      ///< Cross-node response, >=4 KiB
  kClientSendTcp = 4,  ///< Client response via TCP
  kClientSendIpc = 5,  ///< Client response via IPC
};
static constexpr u32 kNetQueueNumPriorities = 6;
static constexpr size_t kNetQueueIoThreshold = 4096;        // 4 KiB
static constexpr size_t kNetQueueIoByteBudget = 8u << 20;   // 8 MiB / tick

/**
 * Network queue for storing Future<SendTask> objects
 * One lane with two priorities (SendIn and SendOut)
 */
using NetQueue = ctp::ipc::multi_mpsc_ring_buffer<Future<Task>, CLIO_QUEUE_ALLOC_T>;

/**
 * Typedef for worker queue type to simplify usage
 */
using WorkQueue = clio::run::ipc::mpsc_ring_buffer<ctp::ipc::ShmPtr<TaskLane>>;

/**
 * Metadata for client <-> server communication via lightbeam
 * Compatible with lightbeam Send/RecvMetadata via duck typing
 * (has send, recv, send_bulks, recv_bulks fields)
 */
struct ClientTaskMeta {
  std::vector<ctp::lbm::Bulk> send;
  std::vector<ctp::lbm::Bulk> recv;
  size_t send_bulks = 0;
  size_t recv_bulks = 0;
  std::vector<char> wire_data;

  template <class Archive>
  void serialize(Archive &ar) {
    ar(send, recv, send_bulks, recv_bulks, wire_data);
  }
};

/**
 * Information about a per-process shared memory segment
 * Used for registering client memory with the runtime
 */
struct ClientShmInfo {
  std::string shm_name;        // Shared memory name (clio_{pid}_{count})
  pid_t owner_pid;             // PID of the owning process
  u32 shm_index;               // Index within the owner's shm segments
  size_t size;                 // Size of the shared memory segment
  ctp::ipc::AllocatorId alloc_id;  // Allocator ID for this segment

  ClientShmInfo() : owner_pid(0), shm_index(0), size(0) {}

  ClientShmInfo(const std::string &name, pid_t pid, u32 idx, size_t sz,
                const ctp::ipc::AllocatorId &id)
      : shm_name(name),
        owner_pid(pid),
        shm_index(idx),
        size(sz),
        alloc_id(id) {}

  /**
   * Serialization support for cereal
   */
  template <class Archive>
  void serialize(Archive &ar) {
    ar(shm_name, owner_pid, shm_index, size, alloc_id.major_, alloc_id.minor_);
  }
};

// IpcManagerGpuInfo and IpcManagerGpu are defined in gpu_info.h

/**
 * IPC Manager singleton for inter-process communication
 *
 * Manages ZeroMQ server using lightbeam from CTP, three memory segments,
 * and priority queues for task processing.
 * Uses CTP global cross pointer variable singleton pattern.
 */
/**
 * Per-thread state for IpcManager, stored via CTP_THREAD_MODEL TLS and created
 * lazily by IpcManager::GetTls() on first use per thread. Holds an EventManager
 * whose AddSignalEvent() registers a named per-(pid,tid) signal event, so a
 * task completer can wake this thread with EventManager::Signal(pid, tid)
 * instead of the thread busy-polling FUTURE_COMPLETE.
 */
class IpcManagerTls {
 public:
  ctp::lbm::EventManager event_manager_;

  // NOTE (SHM refactor): the per-thread MPSC receive server ("clio-<pid>-<tid>")
  // that used to live here is gone. The runtime now owns ONE inbound ring
  // (IpcManager::shm_in_server_) and each client owns ONE response ring
  // (IpcManager::shm_out_server_), mirroring the ZMQ model. Only the
  // EventManager remains per-thread — it registers this thread's named (pid,tid)
  // signal event so a completer (the client shm/zmq recv thread) can wake it.

  IpcManagerTls() {
    // Register the named signal event for the CURRENT thread's (pid, tid) so a
    // remote completer can target it. Construction therefore must happen on the
    // owning thread (it does — GetTls creates it on first call from that
    // thread).
    event_manager_.AddSignalEvent();
  }
};

class IpcManager {
  friend struct IpcCpu2Self;
  friend struct IpcCpu2Cpu;
  friend struct IpcCpu2CpuZmq;
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
  friend struct IpcGpu2Cpu;
#endif

 public:
  /**
   * Destructor. In leak-tracking builds it scans the runtime-owned allocators
   * (see ReportRuntimeLeaks). Note the CLIO_IPC global is intentionally leaked
   * (GetGlobalPtrVar new's it and never deletes), so this rarely runs in
   * practice — ServerFinalize() is the guaranteed shutdown hook that performs
   * the same scan. Declared so the scan still fires if the object is ever
   * explicitly destroyed.
   */
  ~IpcManager();

  /**
   * Get the run-to-run IPC manager (cross-node task transfer logic).
   * @return Pointer to the IpcManagerRun2Run instance owned by this IpcManager.
   */
  IpcManagerRun2Run *GetRun2Run() { return &run2run_; }

  /**
   * Get this thread's IpcManagerTls (its EventManager), creating it on first
   * call from the thread. The EventManager registers a named signal event for
   * the calling thread's (pid, tid), so a completer can wake it via
   * EventManager::Signal. Pointer is owned by TLS and stays valid for the
   * thread's lifetime.
   */
  IpcManagerTls *GetTls();

  /**
   * Initialize client components
   * @return true if initialization successful, false otherwise
   */
  bool ClientInit();

  /**
   * Initialize server/runtime components
   * @return true if initialization successful, false otherwise
   */
  bool ServerInit();

  /**
   * Client finalize - does nothing for now
   */
  void ClientFinalize();

  /**
   * Reset transport objects before workers are destroyed.
   * Must be called after StopWorkers() but before WorkOrchestrator::Finalize()
   * to avoid use-after-free: transports hold raw EventManager* pointers that
   * are owned by Worker objects freed during Finalize().
   */
  void ClearTransports();

  /**
   * Register a callback to run at the very start of ClearTransports(), while
   * the transport objects are still alive. Modules that spawn background
   * threads holding a raw transport pointer (e.g. the admin module's
   * peer/client recv threads, which cache GetMainTransport()) MUST register a
   * hook here that stops and joins those threads. Otherwise the threads keep
   * calling Recv() on a transport that ClearTransports() has freed -- a
   * use-after-free that is benign on Linux (Recv returns EAGAIN and the thread
   * sleeps) but a hard crash on macOS (Recv busy-spins on ENOTSOCK over freed
   * memory). Hooks run once and are then cleared.
   */
  void RegisterTransportShutdownHook(std::function<void()> hook);

  /**
   * Server finalize - cleanup all IPC resources
   */
  void ServerFinalize();




  /**
   * Returns the per-thread task allocator (CLIO_TASK_ALLOC_T*).
   * Host: main_allocator_ (MultiProcessAllocator)
   */
  CLIO_TASK_ALLOC_T *GetMainAllocator() {
    return main_allocator_;
  }

  /**
   * Returns the runtime-wide metadata allocator (issue #783), or nullptr if
   * the metadata segment is not attached. Callers MUST null-check: the segment
   * is optional, and a client that failed to attach it simply falls back to
   * the RPC path rather than failing.
   */
  CLIO_TASK_ALLOC_T *GetMetadataAllocator() { return metadata_allocator_; }

  /** True if the metadata segment is available for shared-memory caching. */
  bool HasMetadataSegment() const { return metadata_allocator_ != nullptr; }

  /**
   * Directory of well-known roots in the metadata segment (issue #783), or
   * nullptr when unavailable. Resolved in THIS process from the offset the
   * server published, so it is valid for clients too.
   */
  MetadataDirectory *GetMetadataDirectory() {
    if (metadata_allocator_ == nullptr || metadata_dir_off_ == 0) {
      return nullptr;
    }
    auto *dir = reinterpret_cast<MetadataDirectory *>(
        reinterpret_cast<char *>(metadata_allocator_) + metadata_dir_off_);
    if (dir->version_ != MetadataDirectory::kVersion) {
      return nullptr;  // unknown layout -> decline rather than guess
    }
    return dir;
  }

  /** Offset of the metadata directory; 0 when unavailable. Sent to clients in
   *  the ClientConnect handshake. */
  u64 GetMetadataDirOffset() const { return metadata_dir_off_; }

  /** Client-side: record the directory offset learned from ClientConnect. */
  void SetMetadataDirOffset(u64 off) { metadata_dir_off_ = off; }

  /**
   * PID of the runtime this process talks to (its own pid when this IS the
   * runtime). Clients use it to reconstruct per-pool SHM segment names, e.g.
   * a RAM bdev's data segment (issue #783), without those names having to be
   * published anywhere.
   */
  int GetRuntimePid() const {
    return runtime_pid_ != 0 ? runtime_pid_
                             : static_cast<int>(ctp::SystemInfo::GetPid());
  }

  /** Pid-based allocator ids of this runtime's SHM segments (pid.1 main,
   *  pid.2 queue, pid.3 metadata). Reported to clients via ClientConnect so
   *  they attach the right allocators instead of assuming (1,0)/(2,0). */
  ctp::ipc::AllocatorId GetMainAllocatorId() const { return main_allocator_id_; }
  ctp::ipc::AllocatorId GetQueueAllocatorId() const {
    return queue_allocator_id_;
  }
  ctp::ipc::AllocatorId GetMetadataAllocatorId() const {
    return metadata_allocator_id_;
  }

  /**
   * Bytes currently allocated-but-not-freed from the runtime's private heap
   * (CTP_MALLOC). In runtime mode AllocateBuffer/NewObj/NewTask draw from this
   * allocator, so this is the figure a leak test snapshots before/after a
   * workload: a non-zero steady-state delta means a runtime-internal allocation
   * was never freed (e.g. the server-side FutureShm leak in #560).
   *
   * Only meaningful when built with CLIO_CORE_ENABLE_LEAK_CHECK
   * (CTP_ALLOC_TRACK_SIZE); returns 0 otherwise. Shared-memory allocator
   * coverage (main_allocator_, alloc_map_) is a planned follow-up.
   */
  size_t GetRuntimeHeapAllocatedBytes() const;

  // GetIpcManagerGpuInfo / GetIpcManagerGpu were the orchestrator-info
  // accessors and have been removed. Use
  // GetGpuIpcManager()->GetGpuInfo(gpu_id) to obtain per-device info.


  /**
   * Host-side stubs for GPU warp utilities (always lane 0 / warp 0)
   * These are used by host code that still references these methods
   * (e.g., Future templates). GPU code uses gpu::IpcManager versions.
   */
  static inline u32 GetWarpId() { return 0; }
  static inline u32 GetLaneId() { return 0; }
  static inline bool IsWarpScheduler() { return true; }

  /**
   * Base task allocation: Task + append_size extra bytes.
   * The caller is responsible for constructing any co-located objects
   * (FutureShm, RunContext, etc.) in the appended region.
   */
  template <typename TaskT, typename... Args>
  ctp::ipc::FullPtr<TaskT> NewTaskBase(size_t append_size,
                                   Args &&...args) {
    (void)append_size;
    TaskT *ptr = new TaskT(std::forward<Args>(args)...);
    return ctp::ipc::FullPtr<TaskT>(ptr);
  }

  /**
   * Create a task for client or orchestrator use.
   *
   * Returns an owning, reference-counted clio::run::shared_ptr carved from the
   * private MallocAllocator via ctp::make_shared (header + task POD share one
   * allocation; tasks are no longer stored in shared memory). The last
   * shared_ptr owner frees the block automatically (RAII). Pass the result into
   * Send (which moves it into the Future) or store it directly.
   */
  template <typename TaskT, typename... Args>
  clio::run::shared_ptr<TaskT> NewTask(Args &&...args) {
    clio::run::shared_ptr<TaskT> sp =
        ctp::make_shared<TaskT>(CTP_MALLOC, std::forward<Args>(args)...);
    if (!sp.IsNull()) {
      sp->fut_.task_size_ = static_cast<u32>(sizeof(TaskT));
    }
    return sp;
  }

  /**
   * Allocate a task for orchestrator-side execution (copy path).
   * Same as NewTask, but with explicit stack_size parameter.
   * Called by autogenerated AllocTaskImpl in LocalAllocLoadDeser.
   */
  template <typename TaskT, typename... Args>
  clio::run::shared_ptr<TaskT> NewTaskExec(size_t stack_size,
                                           Args &&...args) {
    (void)stack_size;
    return NewTask<TaskT>(std::forward<Args>(args)...);
  }

  // NOTE: There is no DelTask. Tasks are clio::run::shared_ptr handles and are
  // freed automatically (RAII) when the last owner is destroyed. The control
  // header carries a type-erased deleter so destruction is type-correct even
  // through a base Task view.

  /**
   * Delete a heap-allocated object.
   * Destructor + operator delete.
   * @param obj_ptr FullPtr to object to delete
   */
  template <typename T>
  void DelObj(ctp::ipc::FullPtr<T> obj_ptr) {
    if (obj_ptr.IsNull()) return;
    obj_ptr.ptr_->~T();
    void *raw = static_cast<void *>(obj_ptr.ptr_);
    ::operator delete(raw);
  }

  /**
   * Allocate buffer in appropriate memory segment
   * Client uses cdata segment, runtime uses rdata segment
   * Yields until buffer is allocated successfully
   * @param size Size in bytes to allocate
   * @return FullPtr<char> to allocated memory
   */
  FullPtr<char> AllocateBuffer(size_t size);

  /**
   * Push a bump arena for fast allocation.
   * All subsequent AllocateBuffer/NewObj/NewTask calls will bump-allocate
   * from this arena until it is popped (RAII).
   *
   * @param size Arena size in bytes
   * @return Arena RAII handle
   */
  ctp::ipc::Arena<ctp::ipc::RoundRobinAllocator> PushArena(size_t size);

  // AllocateDeviceData / AllocateGpuBuffer were removed along with the
  // GPU runtime concept. Kernel-side buffer allocation now goes
  // through clio::run::gpu::IpcManager::AllocateBuffer (carved out of the
  // gpu2cpu_copy_backend), and host-side device allocation uses
  // ctp::GpuApi::Malloc directly.

  /**
   * Free buffer from appropriate memory segment
   * Uses allocator's Free method
   * @param buffer_ptr FullPtr to buffer to free
   *
   * Host body lives in ipc_manager.cc. Under any device pass we provide an
   * inline empty stub so DPC++'s SYCL device pass can parse through call
   * sites in chimod ~Task destructors (traced via the autogen alloc kernel)
   * without an unresolved external reference.
   */
#if !CTP_IS_DEVICE_PASS
  void FreeBuffer(FullPtr<char> buffer_ptr);
#else
  CTP_INLINE_CROSS_FUN void FreeBuffer(FullPtr<char> /*buffer_ptr*/) {}
#endif

  /**
   * Free buffer from appropriate memory segment (ctp::ipc::ShmPtr<> overload)
   * Converts ctp::ipc::ShmPtr<> to FullPtr<char> and calls the main FreeBuffer
   * @param buffer_ptr ctp::ipc::ShmPtr<> to buffer to free
   */
  void FreeBuffer(ctp::ipc::ShmPtr<char> buffer_ptr) {
    if (buffer_ptr.IsNull()) {
      return;
    }
    // Convert ctp::ipc::ShmPtr<> to FullPtr<char> and call main FreeBuffer
    ctp::ipc::FullPtr<char> full_ptr(ToFullPtr<char>(buffer_ptr));
    FreeBuffer(full_ptr);
  }

  /** Largest buffer AcquireScratchBuffer keeps per thread (1 MiB). */
  static constexpr size_t kMaxScratchBuffer = size_t(1) << 20;

#if !CTP_IS_DEVICE_PASS
  /**
   * A shared-memory buffer for one task's data, reused by this thread.
   *
   * Each client alloc/free goes through the allocator's cross-process lock,
   * which costs FUSE reads and writes hundreds of microseconds per op when
   * a node's threads contend for it. A thread instead keeps one buffer and
   * reuses it for its next op. Requests larger than kMaxScratchBuffer, and a
   * request made while the thread's buffer is out, get AllocateBuffer.
   * Pair every call with ReleaseScratchBuffer.
   * @param size bytes needed
   * @return the buffer (null if allocation failed)
   */
  FullPtr<char> AcquireScratchBuffer(size_t size);

  /**
   * Return a buffer from AcquireScratchBuffer.
   * @param buf the buffer
   * @param done true only if every task given the buffer has completed;
   *        false (a wait that timed out or was abandoned: the runtime may
   *        still write into it) retires it, never to be reused or freed
   */
  void ReleaseScratchBuffer(FullPtr<char> buf, bool done);
#endif

  /**
   * Allocate and construct an object using placement new
   * Combines AllocateBuffer and placement new construction
   * @tparam T Type of object to construct
   * @tparam Args Constructor argument types
   * @param args Constructor arguments
   * @return FullPtr<T> to constructed object
   */
  template <typename T, typename... Args>
  ctp::ipc::FullPtr<T> NewObj(Args &&...args) {
    // Allocate from bulk buffer
    ctp::ipc::FullPtr<char> buffer = AllocateBuffer(sizeof(T));
    if (buffer.IsNull()) {
      return ctp::ipc::FullPtr<T>();
    }
    T *obj = new (buffer.ptr_) T(std::forward<Args>(args)...);
    return buffer.Cast<T>();
  }

  // MakeCopyFuture / MakePointerFuture / MakeFuture have been removed. Futures
  // are now constructed directly via the parameterized Future constructor
  // (Future(pool_id, method_id, task_ptr)), which make_shares the FutureShm;
  // each transport then sets origin_ and the routing fields on
  // future.GetFutureShm(). See the ipc_* transports (SendIn/RecvIn).

  /**
   * Send task asynchronously (serializes into Future)
   * Creates a Future wrapper, serializes task inputs, and enqueues to worker
   *
   * Two execution paths:
   * - Client thread (IsClientThread=true): Serialize task and copy Future with
   * null task pointer
   * - Runtime thread (IsClientThread=false): Create Future with task pointer
   * directly (no copy)
   *
   * @param task_ptr Task to send
   * @param awake_event Whether to awaken worker after enqueueing
   * @return Future<TaskT> for polling completion and retrieving results
   */

  template <typename TaskT>
  Future<TaskT> Send(clio::run::shared_ptr<TaskT> task_ptr,
                     bool awake_event = true) {
    (void)awake_event;
    bool is_runtime = CLIO_RUNTIME_MANAGER->IsRuntime();

    // Client TCP/IPC path
    if (!is_runtime && ipc_mode_ != IpcMode::kShm) {
      return IpcCpu2CpuZmq::SendIn(this, task_ptr, ipc_mode_);
    }

    // Client SHM path
    if (!is_runtime) {
      return IpcCpu2Cpu::SendIn(this, task_ptr);
    }

    // Runtime self-send: enqueue task by pointer (no serialization)
    Future<Task> base_future =
        IpcCpu2Self::SendIn(this, task_ptr.template Cast<Task>());
    return base_future.Cast<TaskT>();
  }



  /**
   * Send the runtime response back to the client after task execution.
   * Serializes outputs, completes futures, and handles cleanup for each
   * origin transport mode (SHM, TCP, IPC, GPU2CPU, CPU2GPU).
   *
   * @param task_ptr Executed task (its RunContext carries future/exec state)
   * @param send_transport SHM transport for sending serialized data
   */
  void SendRuntime(const clio::run::shared_ptr<Task> &task_ptr,
                   ctp::lbm::Transport *send_transport);

  /** Route a task: resolve pool query, determine local vs global.
   * If force_enqueue is true, always enqueue to the destination worker's lane
   * (used by EnqueueRuntime which cannot execute tasks directly). */
  RouteResult RouteTask(Future<Task> &future, bool force_enqueue = false);

  /**
   * On a worker, a task found no container: route it again later, or fail it
   * with kUnknownPoolRc once its pool has been missing for too long.
   * @param worker the current worker
   * @param future the task's future
   * @param result what RouteLocal said (Retry: plugged, always waits)
   */
  void RetryOrFail(Worker *worker, Future<Task> &future, RouteResult result);

  /** Resolve a pool query into concrete physical addresses */
  std::vector<PoolQuery> ResolvePoolQuery(const PoolQuery &query,
                                          PoolId pool_id,
                                          const clio::run::shared_ptr<Task> &task_ptr);

  /** Check if task should be processed locally.
   *  @param originally_local True iff the user-facing API call was made
   *    with PoolQuery::Local() — snapshotted in RouteTask BEFORE
   *    ScheduleTask (Dynamic → concrete) or ResolvePoolQuery (DirectHash /
   *    DirectId → Local boundary-case rewrite) gets a chance to mutate
   *    the query. Lets CLIO_FORCE_NET honor explicit Local requests while
   *    pushing every other query through the network path. */
  bool IsTaskLocal(const clio::run::shared_ptr<Task> &task_ptr,
                   const std::vector<PoolQuery> &pool_queries,
                   bool originally_local);

  /** Route task locally.
   * If force_enqueue is true, always enqueue even if dest == current worker. */
  RouteResult RouteLocal(Future<Task> &future, bool force_enqueue = false);

  /** Route task globally via network */
  RouteResult RouteGlobal(Future<Task> &future,
                          const std::vector<PoolQuery> &pool_queries);

  /**
   * Route a ManyToOne task: forward to the neighborhood leader, or — if this
   * node is the leader — park it in the BatchManager for collective
   * batch+aggregate. Returns RouteResult::Local when parked (the worker takes
   * no further action; completion happens later via the batch flush).
   */
  RouteResult RouteManyToOne(Future<Task> &future);

  // RouteToGpu / cpu→gpu dispatch removed along with the GPU runtime.

  /**
   * Receive task results on the client side.
   * Dispatches to the appropriate transport class based on origin.
   */
  template <typename TaskT>
  bool Recv(Future<TaskT> &future, float max_sec = 0) {
    bool is_runtime = CLIO_RUNTIME_MANAGER->IsRuntime();
    if (is_runtime) return true;

    auto future_shm = future.GetFutureShm();
    ClientOrigin origin = future_shm->origin_;

    if (origin == ClientOrigin::kClientShm && server_alive_.load()) {
      return IpcCpu2Cpu::RecvOut(this, future, max_sec);
    }
    return IpcCpu2CpuZmq::RecvOut(this, future, max_sec);
  }

  /**
   * Set the IsClientThread flag for the current thread
   * @param is_client_thread true if thread is running client code, false
   * otherwise
   */
  void SetIsClientThread(bool is_client_thread);

  /**
   * Get the IsClientThread flag for the current thread
   * @return true if thread is running client code, false otherwise
   */
  bool GetIsClientThread() const;

  /**
   * Get TaskQueue for task processing
   * @return Pointer to the TaskQueue or nullptr if not available
   */
  TaskQueue *GetTaskQueue();

  /**
   * Check if IPC manager is initialized
   * @return true if initialized, false otherwise
   */
  bool IsInitialized() const;

  /**
   * Get the current IPC transport mode
   * @return IpcMode enum value (kTcp, kIpc, or kShm)
   */
  IpcMode GetIpcMode() const { return ipc_mode_; }

  /**
   * Get the server's generation counter
   * @return Server generation value, 0 if not available
   */
  u64 GetServerGeneration() const {
    return server_generation_.load(std::memory_order_acquire);
  }

  /**
   * Generation of the runtime this client is connected to. It changes when
   * the client reconnects to a runtime that was restarted, so whatever was
   * learned from the earlier one (a mapped segment, data it acknowledged but
   * never synced) can be told apart.
   * @return the generation, 0 before the first connect and in the runtime
   */
  u64 GetConnectedGeneration() const {
    return client_generation_.load(std::memory_order_acquire);
  }

  u64 GetWorkerQueuesOffset() const { return worker_queues_off_; }

  /**
   * Check if the runtime server process is alive
   * SHM mode: checks runtime PID via kill(pid, 0)
   * Other modes: returns true (assume alive until timeout)
   * @return true if server is believed alive
   */
  bool IsServerAlive() const;

  /** Check cached server liveness (set by heartbeat thread) */
  bool IsServerAliveCache() const {
    return server_alive_.load(std::memory_order_acquire);
  }

  /** Background heartbeat thread function */
  void HeartbeatThread();

  /**
   * Reconnect to a restarted server (all transports)
   * Re-attaches SHM, re-verifies server via ClientConnectTask
   * @return true if reconnection succeeded
   */
  bool ReconnectToOriginalHost();

  /**
   * Wait for server to come back and reconnect.
   * Polls with 1-second intervals until client_retry_timeout_ has passed since
   * this call, or max_sec since `start`. Returns false then (issue #1096).
   *
   * One thread reconnects at a time. The others wait for it, and return as
   * soon as the client reconnected after their task was sent.
   *
   * @param start Time point when the wait started (for max_sec)
   * @param max_sec Maximum seconds to wait (from start), or <= 0 for no limit
   * @param ctx the context of the caller's task
   * @return true if reconnection succeeded within timeout
   */
  bool WaitForServerAndReconnect(std::chrono::steady_clock::time_point start,
                                 float max_sec, const RunContext &ctx);

  /**
   * Whether a task was sent to a runtime that was replaced since, so that its
   * answer can never come.
   * @param ctx the task's context
   * @return true when it has to be sent again
   */
  bool SentToEarlierRuntime(const RunContext &ctx) const {
    return ctx.sent_generation_ != GetConnectedGeneration();
  }

  /**
   * Whether the client reconnected since a task was sent over a socket. The
   * task, or its answer, may have been lost with the old connection, so it
   * has to be sent again; a runtime that did take it recognises the repeat
   * (ClientRequestLog). Not for tasks sent over shared memory: the rings stay
   * as long as the runtime does.
   * @param ctx the task's context
   * @return true when it has to be sent again
   */
  bool ConnectionLostSince(const RunContext &ctx) const {
    return ctx.sent_reconnects_ !=
           reconnects_.load(std::memory_order_acquire);
  }

  /**
   * Stamp a task that is about to go over a socket, and the message with it.
   * @param ctx the task's context
   * @param archive the message
   * @param resent whether the task was sent before
   */
  void StampRequest(RunContext &ctx, NetTaskArchive &archive, bool resent);

  /** @return what this runtime knows of its socket clients' requests */
  ClientRequestLog &GetClientRequests() { return client_requests_; }

  /**
   * Drop the cached connection to a client's response ring unless it is to
   * the ring the client reads now (#1706).
   * @param pid the client process
   * @param ring_id its ring's id (ShmMpscTransport::GetRingId)
   */
  void ForgetStaleClientRing(u32 pid, u64 ring_id);

  /**
   * Wait while another thread swaps this process's mappings and response ring
   * for a restarted runtime's. Returns at once otherwise.
   */
  void WaitReconnectDone() const {
    while (shm_rebuilding_.load(std::memory_order_acquire)) {
      ctp::SystemInfo::SleepForUs(100);
    }
  }

  /**
   * Reconnect the ZMQ transport to a different host.
   * Stops recv thread, destroys old transport, creates new TCP transport
   * to new_addr, restarts recv thread, verifies connectivity.
   * Forces ipc_mode_ to kTcp (SHM/IPC are same-machine only).
   * @param new_addr IP address of the new host
   * @return true if successfully connected to the new host
   */
  bool ReconnectToNewHost(const std::string &new_addr);

  /**
   * Get number of workers from shared memory header
   * @return Number of workers, 0 if not initialized
   */
  u32 GetWorkerCount();

  /**
   * Get number of scheduling queues from shared memory header
   * @return Number of scheduling queues, 0 if not initialized
   */
  u32 GetNumSchedQueues() const;

  /**
   * Set number of scheduling queues in shared memory header
   * Called by scheduler after DivideWorkers to inform IpcManager of actual
   * scheduler worker count
   * @param num_sched_queues Number of scheduler workers that process tasks
   */
  void SetNumSchedQueues(u32 num_sched_queues);

  /**
   * Awaken a worker by sending a signal to its thread
   * Sends SIGUSR1 to the worker's thread ID stored in the TaskLane
   * Only sends signal if the worker is inactive (blocked in epoll_wait)
   * @param lane Pointer to the TaskLane containing the worker's tid and active
   * status
   */
  /**
   * Wake the worker that drains `lane`. By default the signal is SKIPPED when
   * the lane's active_ flag says the worker is running — valid ONLY where the
   * producer's push target is a queue the parked worker re-checks in
   * Worker::SuspendMe (its assigned lane, its event queue, its inbound shard):
   * there the Dekker publish/re-check pairing makes the skip race-free.
   * Pass force=true when the push target is NOT in that re-check set (e.g.
   * EnqueueNetTask pushes to a net_queue_ priority lane but wakes via the net
   * worker's assigned lane — unpaired, so a skipped signal can strand the task
   * for a full max_sleep, which serially crawled cte_reorganize_force_net into
   * its timeout).
   */
  void AwakenWorker(TaskLane *lane, bool force = false);

  /**
   * Set the node ID in the shared memory header
   * @param hostname Hostname string to hash and store
   */
  void SetNodeId(const std::string &hostname);

  /**
   * Get the node ID from the shared memory header
   * @return 64-bit node ID, 0 if not initialized
   */
  u64 GetNodeId() const;

  /**
   * Load hostfile and populate hostfile map
   * Uses hostfile path from ConfigManager
   * @return true if loaded successfully, false otherwise
   */
  bool LoadHostfile();

  /**
   * Get Host struct by node ID
   * @param node_id 64-bit node ID
   * @return Pointer to Host struct if found, nullptr otherwise
   */
  const Host *GetHost(u64 node_id) const;

  /**
   * Get Host struct by IP address
   * @param ip_address IP address string
   * @return Pointer to Host struct if found, nullptr otherwise
   */
  const Host *GetHostByIp(const std::string &ip_address) const;

  // ---------------------------------------------------------------------
  // Federations (issue #270): separate runtimes this runtime does not
  // manage. A task whose PoolQuery carries a non-null FederationId is sent
  // to that federation's name node over the ordinary runtime-to-runtime
  // path and its reply comes back here. Runtime-only (clients hold none).
  // ---------------------------------------------------------------------

  /**
   * Register a federation.
   * @param info id (kNullFederationId = pick the next free id), name
   *        (required, unique), addr (empty = 127.0.0.1) and port
   *        (0 = this runtime's configured port)
   * @param out The entry as stored (with defaults filled in), if non-null
   * @param err Reason for a failure, if non-null
   * @return 0 on success, nonzero if the name or id is already taken or the
   *         name is empty
   */
  int RegisterFederation(const FederationInfo &info, FederationInfo *out,
                         std::string *err);

  /**
   * Change the address and/or port of a registered federation.
   * @param name Name it was registered under
   * @param new_addr New address (empty = keep)
   * @param new_port New port (0 = keep)
   * @param out The entry after the edit, if non-null
   * @param err Reason for a failure, if non-null
   * @return 0 on success, nonzero if no federation has that name
   */
  int EditFederation(const std::string &name, const std::string &new_addr,
                     u32 new_port, FederationInfo *out, std::string *err);

  /**
   * Register a federation, or update the one already registered under the
   * same name (what a compose file does, so composing it twice is fine).
   * An existing entry keeps its id; a different non-null info.id is an
   * error. Defaults as for RegisterFederation.
   * @param info federation to apply
   * @param out The entry as stored, if non-null
   * @param err Reason for a failure, if non-null
   * @return 0 on success, nonzero on an id conflict or an empty name
   */
  int ApplyFederation(const FederationInfo &info, FederationInfo *out,
                      std::string *err);

  // Federation journal: every register/edit is appended (and fsynced) to
  // <conf_dir>/wal/federations.<node>.<port>.bin, so the registry survives a
  // restart. Keyed by port too: runtimes on one host share the conf dir and
  // are all node 0 of their own cluster.

  /** Start journaling register/edit calls (ServerInit; off in clients and
   *  ephemeral runtimes). */
  void EnableFederationJournal() { fed_journal_enabled_ = true; }

  /** @return path of this runtime's federation journal */
  std::string FederationLogPath() const;

  /**
   * Restore the registry from the journal (a recovering start), compacting
   * it to one record per federation.
   * @return number of federations restored
   */
  size_t LoadFederationLog();

  /** Forget the journal (a `start --fresh` begins a new lifetime). */
  void ClearFederationLog();

  /**
   * Look up a federation by id.
   * @param fed_id Federation id
   * @param out Filled with the entry when found
   * @return true if registered
   */
  bool GetFederation(FederationId fed_id, FederationInfo *out) const;

  /**
   * Look up a federation by name.
   * @param name Registered name
   * @param out Filled with the entry when found
   * @return true if registered
   */
  bool GetFederationByName(const std::string &name, FederationInfo *out) const;

  /** @return Every registered federation, ordered by id */
  std::vector<FederationInfo> ListFederations() const;

  /**
   * The address a federated runtime should send replies to: this node's
   * own reachable address. CLIO_FEDERATION_ADDR overrides it; otherwise it
   * is this node's hostfile address, or the hostname when that is the
   * 0.0.0.0 wildcard.
   */
  std::string GetFederationReturnAddr() const;

  /**
   * Get all hosts from hostfile
   * @return Const reference to vector of all Host structs
   */
  const std::vector<Host> &GetAllHosts() const;

  /**
   * Get number of hosts in the cluster
   * @return Number of hosts
   */
  size_t GetNumHosts() const;

  /**
   * Check if a node is believed to be alive
   * @param node_id Node to check
   * @return true if alive, false if dead or unknown
   */
  bool IsAlive(u64 node_id) const;

  /**
   * Mark a node as dead and record it for retry tracking
   * Removes cached client connections for the dead node
   * @param node_id Node to mark as dead
   */
  void SetDead(u64 node_id);

  /**
   * Mark a node as alive and remove it from dead-node tracking
   * @param node_id Node to mark as alive
   */
  void SetAlive(u64 node_id);

  /**
   * Record that a message (a task or a response) just arrived from node_id.
   * Proof of life that does not depend on how busy that node's workers are:
   * a liveness probe is a task, so a node saturated by startup pool creates
   * can be silent to probes for tens of seconds while it is visibly sending.
   * Cheap (one relaxed atomic store), called from the receive threads.
   */
  void NoteHeardFrom(u64 node_id);

  /** A peer probed this node as one it holds DEAD (rejoin notice). */
  void NoteHeldDeadByPeer() {
    held_dead_seq_.fetch_add(1, std::memory_order_acq_rel);
  }
  /** Count of rejoin notices received; a change means a peer failed this
   *  node over since the caller last looked, so state it homes may have
   *  been changed by a stand-in. */
  u64 HeldDeadSeq() const {
    return held_dead_seq_.load(std::memory_order_acquire);
  }
  std::atomic<u64> held_dead_seq_{0};
  /** Any one peer told this node it had held it dead. Unlike
   *  NoteHeldDeadByPeer this needs no majority: it only makes owners ask
   *  what stand-ins changed, which is harmless when nothing was (#1564). */
  void NoteRejoinNotice() {
    rejoin_notice_seq_.fetch_add(1, std::memory_order_acq_rel);
  }
  /** Count of rejoin notices from any peer. */
  u64 RejoinNoticeSeq() const {
    return rejoin_notice_seq_.load(std::memory_order_acquire);
  }
  std::atomic<u64> rejoin_notice_seq_{0};
  /** Everything stand-ins changed here has landed: caches above the
   *  replication layer may hold pages from before it (#1564). */
  void NoteHandbackLanded() {
    handback_seq_.fetch_add(1, std::memory_order_acq_rel);
  }
  /** Changes whenever caches of this node's own blobs must drop their clean
   *  copies: a peer held the node dead, or hand-backs landed below them. */
  u64 CacheDropSeq() const {
    return held_dead_seq_.load(std::memory_order_acquire) +
           handback_seq_.load(std::memory_order_acquire);
  }
  std::atomic<u64> handback_seq_{0};
  /**
   * Record the incarnation a message from node_id carried (#1148).
   * @param node_id the sending node
   * @param incarnation its runtime's server generation (0 = unknown)
   * A late message of a process already replaced by another is no restart
   * (#1730): requests may arrive over several connections, so one can be read
   * after the new process's first.
   * @return true when node_id was known under another incarnation and this
   *         one is new: it restarted, and nothing sent to its old process
   *         will be answered
   */
  bool NotePeerIncarnation(u64 node_id, u64 incarnation);
  /** Nanoseconds since the last message from node_id; ~0ull if never. */
  u64 NsSinceHeardFrom(u64 node_id) const;

  /**
   * Record that a task for node_id could not be delivered (failed fast, or
   * timed out in the retry queue). Hearing from a node does not prove we can
   * reach it: one-way loss (it sends to us, we cannot send to it) leaves it
   * "heard from" while every request to it fails, and only a liveness probe
   * can then declare it dead so its state fails over. Cheap (one relaxed
   * store), called from the send paths.
   * @param node_id the unreachable target
   */
  void NoteSendFailure(u64 node_id);
  /** Nanoseconds since a send to node_id last failed; ~0ull if never. */
  u64 NsSinceSendFailure(u64 node_id) const;

  /**
   * Nanoseconds since this node last got a pong from node_id on the control
   * channel (~0 if never). The control channel (base port + 2) is a
   * separate ZMQ context, socket pair and thread that carries only tiny
   * ping/pong frames, so bulk data queued on the main peer sockets cannot
   * delay it (decision control_port: probes queued behind 1 MiB PutBlobs
   * missed the silence window and healthy nodes were declared dead).
   */
  u64 NsSincePong(u64 node_id) const;
  /**
   * How long a node may be silent before its peers declare it dead (s).
   * Default 30; CLIO_PROBE_SILENCE_S overrides it, and must be the same on
   * every node (see PeersHoldUsAlive).
   */
  static double ProbeSilenceSec();
  /**
   * Whether no peer can have declared this node dead yet (see PeerLease).
   * This node knows by its own clock, before its own failure detector
   * notices anything. With SWIM on there is no such bound: always false.
   * Ask after the operation the answer is needed for, not before it.
   * @param lapses the count of LeaseLapses() the caller has dealt with
   */
  bool PeersHoldUsAlive(u64 lapses) const {
    return peer_lease_.Holds(PeerLease::Now(), lapses);
  }
  /** @return times a peer may have held this node dead since it started */
  u64 LeaseLapses() const {
    return peer_lease_.Lapses();
  }
  /**
   * Whether this node may stand in for one it holds dead, that is, whether
   * enough nodes miss it too (see TakeoverVotes). One node's own silence may
   * be nothing but a broken link. The verdict alone decides, as before, where
   * there are no votes: with SWIM on, without a control channel, and about a
   * node added while this one runs (the control channel does not ping it).
   * A node that serves with another protocol number is not stood in for while
   * it answers; once it is gone, the votes decide as for any other. One that
   * stopped before it served counts as down all along (see TakePongs).
   * @param node_id a node that IsAlive() says is down
   * @return false while it may still be serving others
   */
  bool MayStandInFor(u64 node_id) const {
    if (protocols_.ServesForeign(node_id) &&
        NsSincePong(node_id) / 1e9 < ProbeSilenceSec()) {
      return false;
    }
    return node_id >= kHeardSlots ||
           TakeoverVotes::Allows(
               may_stand_in_[node_id].load(std::memory_order_acquire));
  }
  /**
   * Whether this node may not stand in for a dead one yet, but might once
   * nodes that have just started can say whether they hear it.
   * @param node_id a node that IsAlive() says is down
   */
  bool StandInUndecided(u64 node_id) const {
    return node_id < kHeardSlots &&
           may_stand_in_[node_id].load(std::memory_order_acquire) ==
               TakeoverVotes::Right::kUndecided;
  }
  /**
   * Whether a node that is held dead here is about to be back: others hear it
   * again, so nobody stands in for it any more, and this node will notice in a
   * moment (#1757). Nobody serves what it owns until then.
   * The right to stand in may also have ended because the nodes that voted
   * for it fell silent: then the wait is for nothing, but harmless.
   * @param node_id a node that IsAlive() says is down
   * @return false once ReturnWaitSec() is over: only the link to it is broken
   */
  bool ComingBack(u64 node_id) const;
  /**
   * How long this node has held another one dead.
   * @param node_id the other node
   * @return seconds since the verdict, 0 if it is not held dead
   */
  double DeadForSec(u64 node_id) const;
  /**
   * @return seconds a node may take to notice that another one is back after
   *         the first others have (env CLIO_RETURN_WAIT_S, default 5)
   */
  static double ReturnWaitSec();
  /**
   * Whether a death verdict of this node is about to be decided (#1764): a
   * peer it holds dead answers on the control channel again, or has rejoined
   * and not sent a message yet. The verdict is then withdrawn (it never died)
   * or confirmed (another process came back); until then fsync cannot know
   * whether unsynced bytes were lost.
   * @return false when no peer is held dead, or none of them answers
   */
  bool DeathVerdictOpen();
  /**
   * Whether waiting longer for the votes about a silent node is pointless:
   * they allow a stand-in, or have had time to arrive and do not. Declaring
   * it dead before would fail requests that a stand-in answers a moment
   * later.
   * @param node_id a node past its silence limit
   */
  bool TakeoverSettled(u64 node_id) const {
    return MayStandInFor(node_id) ||
           NsSincePong(node_id) / 1e9 >= ProbeSilenceSec() + kVotesGraceSec;
  }
  /**
   * Allow a takeover without votes: the node announced its shutdown.
   * @param node_id the node, already marked dead
   */
  void AllowStandIn(u64 node_id) {
    if (node_id >= kHeardSlots) return;
    may_stand_in_[node_id].store(TakeoverVotes::Right::kAnnounced);
  }
  /**
   * Before this node opens a store or takes part in anything: ask the other
   * nodes for their protocol numbers. Nodes that do not answer within
   * kProtocolWaitSec are taken to be down; they ask this one when they start.
   * From a true answer on, this node counts as serving.
   * @return false if a node on another number serves, or is starting while no
   *         node on this one's serves yet; the reason is logged, and this
   *         runtime must not go on
   */
  bool AgreeOnProtocol();
  /** @return whether AgreeOnProtocol() said no: do not serve, and do not wait
   *          for a runtime here either */
  bool ProtocolRefused() const { return protocol_refused_; }
  /** @return whether this client's last attempt to connect failed because the
   *          runtime runs another build: trying again cannot help */
  bool RuntimeIsOtherBuild() const {
    return other_build_.load(std::memory_order_acquire);
  }
  /**
   * Whether a node on another protocol number is serving now. No longer once
   * that node has been declared dead and is silent, or runs this build.
   * @return the lowest such node + 1, or 0
   */
  u64 ForeignServing() const {
    return foreign_server_.load(std::memory_order_acquire);
  }
  /** @return the protocol number `node_id` last named, 0 if none */
  u32 ProtocolNumberOf(u64 node_id) const {
    return protocols_.Get(node_id).number;
  }
  /** @return whether `node_id` is known to run another protocol number */
  bool ForeignProtocol(u64 node_id) const {
    return protocols_.Foreign(node_id);
  }
  /**
   * @return whether `node_id` serves with another protocol number. One that
   *         only starts and is about to stop is like any node that is down.
   */
  bool ServesForeignProtocol(u64 node_id) const {
    return protocols_.ServesForeign(node_id);
  }
  /** Start / stop the control channel thread (runtime only). */
  void StartControlChannel();
  void StopControlChannel();
  /** Every node id in the hostfile (fixed after init; safe from any thread). */
  std::vector<u64> GetNodeIds() const;
  /** Number of nodes marked dead so far; a collective can never complete
   *  once this is non-zero. Readable from any thread. */
  u32 DeadNodeCount() const {
    return dead_count_.load(std::memory_order_acquire);
  }
  /** Wall-clock time (ns since the Unix epoch) of the LAST MOMENT a peer
   *  this node has since declared dead was heard from, the latest over all
   *  such deaths; 0 if none. A node accepts nothing after it goes silent,
   *  so fsync (issue #1133) fails a file only if its unsynced window opened
   *  before that moment -- not merely before the (seconds later) death
   *  declaration, which failed fsyncs of writes made after the node had
   *  already died. Wall clock, so values from different nodes compare.
   *  Readable from any thread. */
  u64 LastLivenessChangeNs() const {
    return std::max(last_liveness_change_ns_.load(std::memory_order_acquire),
                    ended_heard_ns_.load(std::memory_order_acquire));
  }
  /**
   * LastLivenessChangeNs as an age on this node's clock, so a caller on
   * another node can place it on its own (#1494).
   * @return nanoseconds since then; ~0 when no peer was ever lost
   */
  u64 LivenessAgeNs() const;

  /**
   * Get the SWIM node state for a node
   * @param node_id Node to query
   * @return NodeState (kDead for unknown nodes)
   */
  NodeState GetNodeState(u64 node_id) const;

  /**
   * Set the SWIM node state and update state_changed_at timestamp
   * @param node_id Node to update
   * @param new_state New state to set
   */
  void SetNodeState(u64 node_id, NodeState new_state);

 private:
  /** SetNodeState for a caller that already holds hostfile_mu_. */
  void SetNodeStateLocked(u64 node_id, NodeState new_state);

 public:

  /**
   * Record that traffic was just received from this peer (issue #856).
   *
   * Called on every inbound task/response. SWIM's probes ride ordinary admin
   * tasks, so a merely STARVED node can miss its probe window and be declared
   * dead — which is destructive, since recovery then redistributes a live
   * node's containers. Bytes arriving from a peer prove it is alive
   * regardless, and NoteInbound records that evidence.
   */
  void NoteInbound(u64 node_id);

  /**
   * Seconds since traffic was last received from this peer, or a very large
   * value if we have never heard from it. Used to veto a spurious death.
   */
  float SecondsSinceInbound(u64 node_id) const;

  /**
   * Monotonic counter of CONFIRMED membership changes seen by this node
   * (issue #856): bumped whenever a peer is marked dead or alive.
   *
   * "Leader" in this runtime is not consensus — every node computes
   * `lowest alive id` from its own SWIM view — so during churn two nodes can
   * briefly both believe they lead, and a node may die, rejoin, and die
   * again. Recovery claims are therefore scoped by (epoch, dead node) rather
   * than by node alone: a duplicate coordinator inside one epoch is refused,
   * while a genuinely later death is a distinct, recoverable event.
   */
  u64 GetMembershipEpoch() const {
    return membership_epoch_.load(std::memory_order_acquire);
  }
  /**
   * Changes after every change of a node's state, so what was derived from
   * the states (read after this) holds until it changes again. The membership
   * epoch moves before the state does and can't be used for that.
   */
  u64 NodeStatesVersion() const {
    return node_states_version_.load(std::memory_order_acquire);
  }

  /**
   * Set self-fenced status (partition detection)
   * @param fenced true if this node should fence itself
   */
  void SetSelfFenced(bool fenced);

  /**
   * Check if this node is self-fenced
   * @return true if self-fenced
   */
  bool IsSelfFenced() const { return self_fenced_; }

  /**
   * Get the leader node ID (lowest alive node_id)
   * All nodes compute the same leader deterministically from local state
   */
  u64 GetLeaderNodeId() const;

  /**
   * Check if this node is the current leader
   */
  bool IsLeader() const;

  /**
   * Get the neighborhood leader for a given node: the lowest alive node_id in
   * the window [base, base + N), base = floor(for_node / N) * N, N =
   * GetNeighborhoodSize(). Used by ManyToOne routing. Deterministic across the
   * neighborhood; falls back to for_node if no other alive members.
   */
  u64 GetNeighborhoodLeaderNodeId(u64 for_node) const;

  /** Neighborhood leader for this node (GetNeighborhoodLeaderNodeId(self)). */
  u64 GetNeighborhoodLeaderNodeId() const;

  struct DeadNodeEntry {
    u64 node_id;
    std::chrono::steady_clock::time_point detected_at;
  };

  /**
   * Get the list of dead nodes for retry queue scanning
   * @return a snapshot of dead_nodes_, copied under hostfile_mu_ (SetDead
   *         and SetAlive modify it from network threads)
   */
  std::vector<DeadNodeEntry> GetDeadNodes() const {
    std::shared_lock<std::shared_mutex> hl(hostfile_mu_);
    return dead_nodes_;
  }

  /**
   * Add a new node to the internal hostfile
   * @param ip_address IP address of the new node
   * @param port Port of the new node's runtime
   * @return Assigned node ID for the new node
   */
  u64 AddNode(const std::string &ip_address, u32 port);

  /**
   * Identify current host from hostfile by attempting TCP server binding
   * Uses hostfile path from ConfigManager
   * @return true if host identified successfully, false otherwise
   */
  bool IdentifyThisHost();

  /**
   * Get current hostname identified during host identification
   * @return Current hostname string
   */
  const std::string &GetCurrentHostname() const;

  /**
   * Set lane mapping policy for task distribution
   * @param policy Lane mapping policy to use
   */
  /**
   * Get the main ZeroMQ server for network communication
   * @return Pointer to main server or nullptr if not initialized
   */
  ctp::lbm::Transport *GetMainTransport() const;

  /**
   * Size-tiered peer ports (experiment, CLIO_NET_TIERS / CLIO_NET_TIER_LANES).
   * CLIO_NET_TIERS="16k,256k" splits peer messages into tiers by payload
   * bytes (< 16k, < 256k, the rest); CLIO_NET_TIER_LANES=N gives each tier N
   * ports, used round-robin. Tier slot i listens on base port +
   * kNetTierPortOffset + i with its own ROUTER and recv thread, and peers
   * send each message to the slot for its size, so small messages never
   * queue behind bulk ones on one socket or one recv thread. Off (0 slots)
   * when neither variable is set.
   */
  static constexpr u32 kNetTierPortOffset = 16;
  /** @return number of tier slots (0 = tiers off) */
  static int NetTierSlots();
  /** @return tier slot for a message of `bytes` payload bytes */
  static int NetTierSlot(size_t bytes);
  /** CLIO_NET_TIER_ZMQ_FROM=k: tiers >= k (the larger messages) listen and
   *  dial with ZeroMQ even when CLIO_PEER_TRANSPORT=socket. Plain sockets win
   *  on small-message latency (4 KB 1x1 1.6x) but lose on loaded 1 MB
   *  transfers (0.73-0.85x: one recv thread per port reads each message
   *  synchronously, where ZeroMQ spreads it over its I/O threads).
   *  @return true if tier slot `slot` uses ZeroMQ */
  static bool NetTierUsesZmq(int slot);
  /** @return the tier listener transports (empty when tiers are off) */
  const std::vector<ctp::lbm::TransportPtr> &GetTierTransports() const {
    return tier_transports_;
  }

  /**
   * Get this host identified during host identification
   * @return Const reference to this Host struct
   */
  const Host &GetThisHost() const;

  /**
   * Get the lightbeam server for receiving client tasks
   * @param mode IPC mode (kTcp or kIpc)
   * @return Lightbeam Server pointer, or nullptr
   */
  ctp::lbm::Transport *GetClientTransport(IpcMode mode) const;

  /**
   * Client-side thread that receives completed task outputs via lightbeam
   */
  void RecvZmqClientThread();

  /**
   * Client-side thread that drains the single per-process SHM response ring
   * (shm_out_server_) in SHM mode. Demuxes each response by net_key against
   * pending_zmq_futures_, parks the archive in pending_response_archives_,
   * marks the client task complete, and wakes the waiting thread via
   * EventManager::Signal — the SHM analogue of RecvZmqClientThread.
   */
  void RecvShmClientThread();

  /** issue #807: drain + demux available SHM responses off the client out-ring,
   *  under a try-lock so exactly one thread consumes at a time. Called BOTH by a
   *  waiter spinning in RecvOut (inline fast path) and by RecvShmClientThread
   *  (fallback when waiters are parked). Returns true if it drained anything;
   *  false if another thread holds the drain lock (caller just polls its own
   *  completion) or the ring was empty. Sets IsComplete + stashes the archive
   *  for every response it demuxes, so one draining waiter serves all waiters. */
  bool DrainShmResponses();

  /**
   * Runtime-side thread that drains the single inbound SHM ring
   * (shm_in_server_) in SHM mode, deserializing each client task and pushing it
   * onto a scheduler-chosen worker lane via IpcCpu2Cpu::RecvIn. The server-side
   * analogue of the ZMQ path's ClientRecvThread, and the reason no worker or
   * scheduler needs to know the ring exists: this thread IS the ring's single
   * consumer.
   */

  // issue #807: WORKER-DRIVEN inbound shard draining. Instead of dedicated drain
  // threads (which oversubscribe cores on a small box — the whole reason the
  // first cut regressed), the EXISTING workers drain the shard rings in their
  // poll loop. Worker w owns shard w (shards are capped at the worker count), so
  // each ring still has exactly one consumer, satisfying MPSC. The worker's own
  // signalfd EventManager IS the ring's consumer wake target (consumer_tid_ =
  // worker tid), so a client send SIGUSR1s the owning worker exactly as a lane
  // push does.
  void RegisterShardConsumer(u32 worker_id);    // publish worker tid on its ring
  void UnregisterShardConsumer(u32 worker_id);  // withdraw at worker exit
  bool ShardEmpty(u32 worker_id) const;         // park-recheck
  void SetShardParked(u32 worker_id, bool parked);  // park protocol
  // Worker w drains + executes its own shard inline — see Worker::DrainMyShard.

  /**
   * Start RecvShmServerThread. Called once from the admin ChiMod's Create,
   * next to IpcManagerRun2Run::StartRecvThreads — by then the pool manager,
   * task queue and scheduler the thread pushes into all exist. No-op unless
   * this process is a SHM-mode runtime with a live inbound ring.
   */
  void StartShmServerRecvThread();

  /** Stop and join RecvShmServerThread. Idempotent; safe if never started. */
  void StopShmServerRecvThread();

  /**
   * Clean up a response archive and its zmq_msg_t handles
   * Called from Future::Destroy() to free zero-copy recv buffers
   * @param net_key Net key (client_task_vaddr_) used as map key
   */
  void CleanupResponseArchive(size_t net_key);

  /**
   * Start local ZeroMQ server
   * Uses ZMQ port + 1 for local server operations
   * Must be called after ServerInit completes to ensure runtime is ready
   * @return true if successful, false otherwise
   */
  bool StartLocalServer();

  /**
   * Convert ShmPtr to FullPtr by checking allocator IDs
   * Handles three cases:
   * 1. AllocatorId::GetNull() - offset is the actual memory address (raw
   * pointer)
   * 2. Main allocator - runtime shared memory for queues/futures
   * 3. Per-process shared memory allocators via alloc_map_
   * Acquires reader lock on allocator_map_lock_ for thread-safe access
   * @param shm_ptr The ShmPtr to convert
   * @return FullPtr with matching allocator and pointer, or null FullPtr if no
   * match
   */
  template <typename T>
  ctp::ipc::FullPtr<T> ToFullPtr(const ctp::ipc::ShmPtr<T> &shm_ptr) {
    // Full allocator lookup implementation
    // Case 1: the offset IS the raw address, with no allocator to resolve it
    // against. Two tags land here:
    //   GetNull()       - a private HOST address (new/delete).
    //   GetGpuPointer() - a GPU DEVICE address, which is only dereferenceable
    //                     in the owning context and must be moved with a
    //                     device-aware copy. Resolution is the same (pass the
    //                     address through); the difference is that a holder
    //                     can now tell the two apart and act on it.
    if (shm_ptr.alloc_id_.IsRawAddress()) {
      // The offset field contains the raw pointer address
      T *raw_ptr = reinterpret_cast<T *>(shm_ptr.off_.load());
      return ctp::ipc::FullPtr<T>(raw_ptr);
    }

    // Case 2: Check main allocator (runtime shared memory)
    if (main_allocator_ && shm_ptr.alloc_id_ == main_allocator_->GetId()) {
      return ctp::ipc::FullPtr<T>(main_allocator_, shm_ptr);
    }

    // Case 3: Check per-process shared memory allocators via alloc_map_
    // Acquire reader lock for thread-safe access to allocator_map_
    allocator_map_lock_.ReadLock();

    // Convert AllocatorId to lookup key (combine major and minor)
    u64 alloc_key = (static_cast<u64>(shm_ptr.alloc_id_.major_) << 32) |
                    static_cast<u64>(shm_ptr.alloc_id_.minor_);
    auto it = alloc_map_.find(alloc_key);
    ctp::ipc::FullPtr<T> result;
    if (it != alloc_map_.end()) {
      result = ctp::ipc::FullPtr<T>(it->second, shm_ptr);
    }

    // Release the lock before continuing
    allocator_map_lock_.ReadUnlock();
    if (result.ptr_ != nullptr) return result;

    // Issue #807: a multithreaded client can hand the runtime a ShmPtr into a
    // freshly created segment BEFORE the creating thread's RegisterMemory
    // admin round-trip lands — segment creation exposes the allocator to the
    // client's sibling threads immediately, and the SHM data plane is much
    // faster than the TCP control plane the registration rides on. Attach the
    // segment on demand and retry, instead of handing back a null resolution
    // (which a bdev write would memcpy from).
    if (TryLazyRegisterClientSegment(shm_ptr.alloc_id_)) {
      allocator_map_lock_.ReadLock();
      auto retry_it = alloc_map_.find(alloc_key);
      if (retry_it != alloc_map_.end()) {
        result = ctp::ipc::FullPtr<T>(retry_it->second, shm_ptr);
      }
      allocator_map_lock_.ReadUnlock();
      if (result.ptr_ != nullptr) return result;
    }

    // Case 4: Check GPU client backends (kPinnedHost / kManagedUvm /
    // kDeviceMem). The IpcGpu2Cpu producer convention stashes the raw
    // device-or-host-accessible address in `off_` directly, so resolution
    // is the same as the null-alloc_id case once we've confirmed the
    // alloc_id refers to a registered GPU backend. Callers that operate
    // on the resolved ptr_ via DeviceAwareMemcpy (which dispatches
    // through cudaMemcpyDefault / hipMemcpyDefault / sycl::queue::memcpy)
    // can copy from kDeviceMem pointers without first staging through
    // the host.
#if (CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL) && CTP_IS_HOST
    if (gpu_ipc_) {
      size_t ngpu = gpu_ipc_->GetGpuQueueCount();
      for (size_t g = 0; g < ngpu; ++g) {
        if (gpu_ipc_->FindClientBackend(static_cast<u32>(g),
                                         shm_ptr.alloc_id_)) {
          T *raw_ptr = reinterpret_cast<T *>(shm_ptr.off_.load());
          return ctp::ipc::FullPtr<T>(raw_ptr);
        }
      }
    }
#endif

    return result;
  }

  /**
   * Convert raw pointer to FullPtr by checking allocators
   * Uses ContainsPtr() on each allocator to find the matching one
   * Checks main allocator first, then per-process allocators
   * If no allocator contains the pointer, returns a FullPtr with null allocator
   * (private memory)
   * Acquires reader lock on allocator_map_lock_ for thread-safe access
   * @param ptr The raw pointer to convert
   * @return FullPtr with matching allocator and pointer, or FullPtr with null
   * allocator if no match (private memory)
   */
  template <typename T>
  ctp::ipc::FullPtr<T> ToFullPtr(T *ptr) {
    // Full allocator lookup implementation
    if (ptr == nullptr) {
      return ctp::ipc::FullPtr<T>();
    }

    // Check main allocator
    if (main_allocator_ && main_allocator_->ContainsPtr(ptr)) {
      return ctp::ipc::FullPtr<T>(main_allocator_, ptr);
    }

    // Check per-process shared memory allocators
    // Acquire reader lock for thread-safe access
    allocator_map_lock_.ReadLock();

    // (alloc_map_ is the live registry; a stale `alloc_vector_` member was
    // referenced here for a long time without anyone noticing, because no
    // caller instantiates this overload -- clang's definition-time lookup is
    // what finally flagged it.)
    ctp::ipc::FullPtr<T> result;
    for (auto &kv : alloc_map_) {
      auto *alloc = kv.second;
      if (alloc && alloc->ContainsPtr(ptr)) {
        result = ctp::ipc::FullPtr<T>(alloc, ptr);
        allocator_map_lock_.ReadUnlock();
        return result;
      }
    }

    // Release the lock before returning
    allocator_map_lock_.ReadUnlock();

    // No matching allocator found - treat as private memory
    // Return FullPtr with the raw pointer (null allocator ID)
    return ctp::ipc::FullPtr<T>(ptr);
  }

  /**
   * Get or create a persistent ZeroMQ client connection from the pool
   * Creates a new connection if one doesn't exist for the given address:port
   * Thread-safe using internal mutex protection
   * @param addr IP address to connect to
   * @param port Port number to connect to
   * @return Pointer to the ZeroMQ client (owned by the pool)
   */
  /** Get (or dial) a cached persistent DEALER to addr:port. `lane` splits
   *  the cache so different traffic classes get their OWN connection —
   *  issue #892: responses (small metadata) sharing one DEALER with 1 MiB
   *  task payloads serialize behind them on the connection's sock_mtx_,
   *  inflating every cross-node round trip. */
  ctp::lbm::Transport *GetOrCreateClient(const std::string &addr, int port,
                                         const char *lane = "");

  /**
   * Dial a new runtime-peer client connection (no caching; used by
   * GetOrCreateClient through the dial table, without any pool lock held).
   * @param addr Peer host/IP.
   * @param port Peer listener port.
   * @param error Receives the failure reason.
   * @return The connection, or null on failure.
   */
  ctp::lbm::TransportPtr DialPeerClient(const std::string &addr, int port,
                                        std::string *error);

  /**
   * Dedicated network send threads (experiment, CLIO_NET_SEND_THREADS=N).
   * Every cross-node request (SendIn) and reply (SendOut) used to be sent by
   * ONE worker (the admin Send periodic on net_send_worker_), so a node's
   * whole outbound path serialized there; under a 4-node 16x16 load tasks
   * waited 0.4-1.6 ms on its queues, and a 1 MB request blocked small
   * replies for ~0.5 s on the socket transport. With N > 0, N extra threads
   * also drain the net queues. Each uses its own peer connections (the
   * thread's slot is appended to the GetOrCreateClient key), because neither
   * ZeroMQ sockets nor plain-socket writes may be shared across threads.
   */
  static int NetSendThreads();
  /** Mark the calling thread as send slot `slot` (-1 = shared connections). */
  static void SetSendSlot(int slot);
  /** Number of inbound client SHM shards (worker w < this drains shard w). */
  u32 GetShmInShards() const { return shm_in_shards_; }

  /**
   * Choose the inbound SHM ring for a request this thread is about to send
   * (#1489). A thread keeps its ring while its previous request is still in
   * flight, so its requests stay in order. A thread with nothing in flight
   * picks the ring with the fewest of this process's requests in flight,
   * the lowest index on a tie: a serial client keeps landing on ring 0,
   * whose worker stays hot, and concurrent requests spread evenly. Keying
   * by thread id instead sent a serial client's requests round all the
   * rings and cost git rm 7%. Caller holds pending_futures_mutex_.
   * @param net_key the request's key in pending_zmq_futures_
   * @return the ring index, < shm_in_shards_
   */
  u32 PickShmShardLocked(size_t net_key);

  /**
   * Shrink the inbound SHM shard count clients are told to use (#1489), when
   * it was chosen automatically. The scheduler calls this with the number of
   * workers that serve client requests: a shard owned by a network or GPU
   * worker waits behind that worker's peer traffic. The rings past the new
   * count stay allocated and simply go unused. A count set in the config or
   * by CLIO_SHM_IN_SHARDS is left as configured.
   * @param max_shards workers 0..max_shards-1 drain client shards (>= 1)
   */
  void LimitShmInShards(u32 max_shards);

  /**
   * Get or create a dial-back connection for returning a response to a client.
   *
   * Dial-back connections live in their own LRU-bounded table, separate from
   * the runtime-peer client_pool_ (issue #1065): every short-lived client used
   * to leave a DEALER in client_pool_ for the life of the daemon, so the
   * 1024th distinct client exhausted ZeroMQ's socket limit and its response
   * was dropped. The table holds at most GetMaxClientDialBacks() entries; a
   * miss at capacity evicts the least recently used one.
   *
   * The caller receives shared ownership and must keep it for as long as it
   * may send on the transport (RecvIn stores it in
   * RunContext::response_transport_owner_). Eviction only drops the table's
   * reference, so an in-flight response is never sent on a freed socket.
   *
   * @param key_id Routing identity of the requesting client ("hostname:pid").
   * @param dial_addr Host/IP to connect the dial-back DEALER to.
   * @param port Client's ephemeral response port (SaveTaskArchive::client_port_).
   * @return Shared transport, or nullptr if the dial failed.
   */
  std::shared_ptr<ctp::lbm::Transport> GetOrCreateClientByIdentity(
      const std::string &key_id, const std::string &dial_addr, int port);

  /** @return the number of client dial-back connections currently cached. */
  size_t GetClientDialBackCount() const;

  /** @return the most client dial-back connections kept cached at once. */
  size_t GetMaxClientDialBacks() const;

  /**
   * Set the most client dial-back connections kept cached at once. Lowering
   * it evicts least recently used entries immediately.
   * @param max_dial_backs new capacity (at least 1)
   */
  void SetMaxClientDialBacks(size_t max_dial_backs);

  /** Port of this process's client-side response listener (0 if none). */
  int GetClientResponsePort() const { return client_response_port_; }

  /**
   * Clear all cached client connections
   * Should be called during shutdown
   */
  void ClearClientPool();

  /**
   * Evict the cached dial-back DEALER for an undeliverable client.
   * Called when a client response is dropped after exhausting retries (issue
   * #722). The connection leaves the table, so its socket is closed as soon as
   * no in-flight response still holds it, and a later request from the same
   * client dials afresh.
   *
   * Thread-safe: acquires client_pool_mutex_.
   *
   * @param key_id The client's identity string.
   * @param port The client's response port.
   */
  void EvictClientByIdentity(const std::string &key_id, int port);

  /**
   * Set the net worker's lane pointers for signaling on EnqueueNetTask.
   * Called by WorkOrchestrator once worker lanes are mapped (#768).
   *
   * With the recv/send split, the cross-node Send priorities
   * (kSendIn{Latency,IO} / kSendOut{Latency,IO}) are drained by the
   * send worker (peer DEALERs), while kClientSendTcp / kClientSendIpc
   * are drained by the recv worker (client-facing ROUTER).
   * EnqueueNetTask picks the right lane to awaken based on the
   * priority enqueued.
   *
   * Passing both lanes equal (single-net-worker fallback) is fine — the
   * same worker handles both directions.
   */
  void SetNetLane(TaskLane *send_lane, TaskLane *recv_lane) {
    net_send_lane_ = send_lane;
    net_recv_lane_ = recv_lane;
    net_lane_ = send_lane;  // back-compat for callers that haven't updated
  }

  /**
   * Enqueue a Future<SendTask> to the network queue.
   * @param future Future containing the SendTask to enqueue
   * @param priority Network queue priority (see NetQueuePriority for
   *                 the latency-vs-IO lane split).
   */
  /**
   * CLIO_NET_QPROF: mark the arrival of a peer's task on this node, so the
   * server-side residency (arrival -> response enqueued) can be attributed.
   * A no-op unless profiling is enabled.
   */
  void NetProfMarkRecvIn(const clio::run::shared_ptr<Task> &task);

  void EnqueueNetTask(Future<Task> future, NetQueuePriority priority);

  /**
   * Try to pop a Future<SendTask> from the network queue
   * @param priority Network queue priority to pop from
   * @param future Output parameter for the popped Future
   * @return true if a Future was popped, false if queue is empty
   */
  bool TryPopNetTask(NetQueuePriority priority, Future<Task> &future);

  /**
   * Approximate number of tasks currently queued on the given priority.
   * Snapshot at call time (MPSC head/tail atomics, no lock); producers
   * may push more after this returns. Used by the Send periodic to
   * bound its drain loop to the depth seen on entry — prevents one
   * priority's hot stream from monopolising the tick at the expense
   * of the other priorities, retries, and SWIM probes that share the
   * same periodic.
   * @return Current size of lane 0 at the given priority, or 0 if the
   *         net_queue_ isn't initialized.
   */
  size_t GetNetQueueSize(NetQueuePriority priority) const {
    if (net_queue_.IsNull()) {
      return 0;
    }
    const u32 p = static_cast<u32>(priority);
    return net_queue_->GetLane(0, p).Size() +
           net_overflow_size_[p].load(std::memory_order_relaxed);
  }

  /**
   * Get the network queue for direct access
   * @return Pointer to the network queue or nullptr if not initialized
   */
  NetQueue *GetNetQueue() { return net_queue_.ptr_; }

  /**
   * Get number of GPU→CPU queues (one per GPU device).
   * Forwards to gpu::IpcManager::per_gpu_devices_ — there is no longer a
   * separate gpu_queues_ vector on clio::run::IpcManager.
   */
  size_t GetGpuQueueCount() const {
#if CTP_IS_HOST && (CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL)
    if (gpu_ipc_) return gpu_ipc_->GetGpuQueueCount();
#endif
    return 0;
  }

  /**
   * Get GPU→CPU queue by index (CPU worker polls this).
   */
  GpuTaskQueue *GetGpuQueue(size_t gpu_id) {
#if CTP_IS_HOST && (CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL)
    if (gpu_ipc_) return gpu_ipc_->GetGpuQueue(static_cast<u32>(gpu_id));
#endif
    (void)gpu_id;
    return nullptr;
  }

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
  /** Get the GPU IPC manager for direct access to GPU operations. */
  gpu::IpcManager *GetGpuIpcManager() { return gpu_ipc_.get(); }
  const gpu::IpcManager *GetGpuIpcManager() const { return gpu_ipc_.get(); }
#endif  // CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL

  /**
   * Assign every per-device gpu2cpu_queue lane to the GPU worker so it
   * polls them. Call after gpu_ipc_->ServerInitGpuQueues() completes.
   */
  void AssignGpuLanesToWorker();

  /**
   * Get the scheduler instance
   * IpcManager is the single owner of the scheduler.
   * WorkOrchestrator and Worker should use this method to get the scheduler.
   * @return Pointer to the scheduler or nullptr if not initialized
   */
  Scheduler *GetScheduler() { return scheduler_.get(); }

  /** Get the ManyToOne batch/aggregation manager (leader-side). */
  BatchManager *GetBatchManager() { return batch_manager_.get(); }

  /**
   * Register an existing shared memory segment into the IpcManager
   * Called by worker when encountering an unknown allocator in a FutureShm
   * Derives shm_name from alloc_id: clio_{pid}_{index}
   * @param alloc_id Allocator ID (major=pid, minor=index)
   * @return true if successful (or already registered), false on error
   */
  bool RegisterMemory(const ctp::ipc::AllocatorId &alloc_id);

  /**
   * Runtime-side fallback for ToFullPtr: attach a client segment whose
   * RegisterMemory control-plane round-trip has not landed yet (issue #807 —
   * the SHM data plane outruns the TCP admin path, so a sibling client
   * thread's first use of a fresh segment can reach a worker before the
   * creating thread's registration does). No-op on clients / null ids.
   * @return true if the segment is now registered (attached here or already
   *         present), false otherwise
   */
  bool TryLazyRegisterClientSegment(const ctp::ipc::AllocatorId &alloc_id);

  /**
   * Get the current process's shared memory info for registration
   * @param index Index of the shared memory segment (0 to shm_count_-1)
   * @return ClientShmInfo for the specified segment
   */
  ClientShmInfo GetClientShmInfo(u32 index) const;

  /**
   * Reap shared memory segments from dead processes
   *
   * Iterates over all registered shared memory segments and checks if the
   * owning process (identified by pid = AllocatorId.major) is still alive.
   * For segments belonging to dead processes, destroys the shared memory
   * backend and removes tracking entries.
   *
   * Does not reap:
   * - Segments owned by the current process
   * - The main allocator segment (AllocatorId 1.0)
   * - A dead owner that still has tasks in flight, or that was admitted or
   *   last seen alive within runtime.client_reap_grace_s (#1192): those
   *   tasks may hold raw pointers into its segments, and a pid that only
   *   LOOKS dead (another pid namespace) keeps showing activity.
   *
   * @return Number of shared memory segments reaped
   */
  size_t WreapDeadIpcs();

  /**
   * Count one task admitted from SHM client `pid` as in flight (#1192).
   * @param pid the client process
   */
  void AcquireClientInflight(u32 pid);

  /**
   * Drop one in-flight task of client `pid` (see ReleaseClientInflight).
   * @param pid the client process
   */
  void ReleaseClientInflightCount(u32 pid);

  /**
   * Tasks of client `pid` currently in flight (for tests and diagnostics).
   * @param pid the client process
   * @return the count (0 for an unknown pid)
   */
  u64 GetClientInflight(u32 pid);

  /**
   * Reap all shared memory segments
   *
   * Destroys all shared memory backends (except main allocator) and clears
   * all tracking structures. This is typically called during shutdown to
   * clean up all IPC resources.
   *
   * @return Number of shared memory segments reaped
   */
  size_t WreapAllIpcs();

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
  /**
   * Allocate a client-owned device-memory backend and register it with the
   * runtime so the CPU GPU worker can resolve task ShmPtrs popped off
   * gpu2cpu_queue. Producer-only model: clients pre-allocate everything
   * before kernel launch.
   *
   * `kind` selects the memory type:
   *   - kPinnedHost (cudaHostAlloc / sycl::malloc_host): CPU readable directly,
   *     device sees it through PCIe — fastest path, lowest latency.
   *   - kManagedUvm  (cudaMallocManaged / sycl::malloc_shared): page-faulting.
   *   - kDeviceMem   (cudaMalloc / sycl::malloc_device): worker copies POD
   *     bytes via cudaMemcpy on every pop.
   *
   * Returns a fresh AllocatorId on success and writes the host-visible base
   * pointer (or device pointer for kDeviceMem) to *out_base. Returns an empty
   * AllocatorId on failure.
   */
  ctp::ipc::AllocatorId AllocateAndRegisterGpuBackend(
      u32 gpu_id, gpu::IpcManager::MemKind kind, size_t bytes,
      char **out_base);

  /** Unregister and free a previously allocated GPU backend. */
  void FreeGpuBackend(u32 gpu_id, const ctp::ipc::AllocatorId &alloc_id);
#endif

  /**
   * Clear all memfd symlinks from the per-user clio directory.
   *
   * Called during RuntimeInit to clean up leftover memfd symlinks
   * from previous runs or crashed processes. Entries a live process still
   * owns are kept: a /proc symlink to a live pid, a plain-file segment named
   * for a live pid ("clio_<pid>_<idx>", "clio-<pid>-..."; how macOS and BSD
   * back segments), and files of a live runtime on another port.
   *
   * @return Number of memfd symlinks successfully removed
   */
  size_t ClearUserIpcs();

  /**
   * Unlink this runtime's own filesystem artifacts without unmapping memory.
   *
   * Removes the directory entries this runtime created in the per-user memfd
   * directory: the main/queue segment symlinks, any on-demand data-segment
   * symlinks owned by this pid, and the local control socket files. The
   * backing memfds stay alive through this process's file descriptors and
   * mappings, so already-mapped memory remains valid (unlink-only, no
   * shm_destroy). Lock-free and async-signal-tolerant enough to be called
   * from the shutdown watchdog / force-stop threads.
   *
   * @return Number of filesystem entries removed
   */
  size_t UnlinkOwnArtifacts();

  /**
   * Unlink only the memfd-directory entries owned by THIS process: on-demand
   * data segments (clio_<pid>_<idx>) and per-thread MPSC receive segments
   * (clio-<pid>-<tid>). Safe in CLIENT mode — never touches the runtime's
   * named segments or sockets. Called from ClientFinalize so short-lived
   * clients (CLI tools, benchmarks) don't accumulate dead symlinks that
   * only the next runtime start would reap.
   *
   * @return Number of filesystem entries removed
   */
  size_t UnlinkOwnPidEntries();

 private:
  // Pool query resolution helpers
  std::vector<PoolQuery> ResolveLocalQuery(const PoolQuery &query,
                                           const clio::run::shared_ptr<Task> &task_ptr);
  std::vector<PoolQuery> ResolveDirectIdQuery(const PoolQuery &query,
                                              PoolId pool_id,
                                              const clio::run::shared_ptr<Task> &task_ptr);
  std::vector<PoolQuery> ResolveDirectHashQuery(const PoolQuery &query,
                                                PoolId pool_id,
                                                const clio::run::shared_ptr<Task> &task_ptr);
  std::vector<PoolQuery> ResolveRangeQuery(const PoolQuery &query,
                                           PoolId pool_id,
                                           const clio::run::shared_ptr<Task> &task_ptr);
  std::vector<PoolQuery> ResolveBroadcastQuery(const PoolQuery &query,
                                               PoolId pool_id,
                                               const clio::run::shared_ptr<Task> &task_ptr);
  std::vector<PoolQuery> ResolvePhysicalQuery(const PoolQuery &query,
                                              PoolId pool_id,
                                              const clio::run::shared_ptr<Task> &task_ptr);

  /**
   * Initialize memory segments for server
   * @return true if successful, false otherwise
   */
  bool ServerInitShm();

  /**
   * Initialize memory segments for client
   * @return true if successful, false otherwise
   */
  bool ClientInitShm();

  /**
   * Pick the fastest usable client IPC transport when CLIO_IPC_MODE is unset.
   * Probes SHM (same-host segment present), then IPC (local unix socket
   * present), then falls back to TCP. See the definition for the rationale
   * (issue #768).
   * @return the selected IpcMode
   */
  IpcMode SelectBestIpcMode();

  /**
   * Initialize priority queues for server
   * @return true if successful, false otherwise
   */
  bool ServerInitQueues();

  // GPU orchestrator-era init / lifecycle helpers (ServerInitGpuQueues,
  // InitCpu2GpuSendPools, PauseGpuOrchestrator, ResumeGpuOrchestrator,
  // SetGpuOrchestratorBlocks, PrintGpuOrchestratorProfile, etc.) are gone
  // with the producer-only redesign. Per-device init is invoked via
  // ChiServerBootstrap{Hip,Sycl}Gpu from IpcManager::ServerInit.

 private:
  /**
   * Initialize priority queues for client
   * @return true if successful, false otherwise
   */
  bool ClientInitQueues();

  /**
   * Wait for local server to become available via lightbeam transport
   * Sends a ClientConnectTask and waits for response with timeout
   * Uses CLIO_WAIT_SERVER environment variable for timeout (default 30s)
   * @return true if server responded, false on timeout
   */
  bool WaitForLocalServer();

  /**
   * Try to start main server on given hostname
   * Helper method for host identification
   * Uses ZMQ port from ConfigManager and sets main_transport_
   * @param hostname Hostname to bind to
   * @param advertise_addr Address this node advertises in the hostfile (the
   *        one peers dial), or "" if unknown. Only the Thallium peer
   *        transport uses it, to pick the interface for IP protocols.
   * @return true if server started successfully, false otherwise
   */
  bool TryStartMainServer(const std::string &hostname,
                          const std::string &advertise_addr = "");

  /**
   * Effective runtime port for this IpcManager. Used on the client-init path for
   * connect target + SHM segment names.
   */
  u32 GetEffectivePort() const { return CLIO_CONFIG_MANAGER->GetPort(); }

  bool is_initialized_ = false;

  // Run-to-run IPC manager: owns all cross-node task-transfer state
  // (send/recv maps, retry queues, per-peer net stats, recv threads).
  IpcManagerRun2Run run2run_;

  // CLIO_FORCE_NET: read once at ServerInit (and only on the server
  // path — clients route via the server's IsTaskLocal decision so a
  // client-side override would be a no-op).  When set, every task
  // whose PoolQuery isn't explicitly Local() is treated as remote so
  // the ZMQ serialize / send / deserialize loop gets exercised even
  // on a single-node bench.  See IsTaskLocal for the predicate.
  bool force_net_ = false;

  // Shared memory backend for main segment (task data, FutureShm)
  ctp::ipc::PosixShmMmap main_backend_;

  // Allocator ID for main segment
  ctp::ipc::AllocatorId main_allocator_id_;

  // Main allocator pointer for runtime shared memory (task data, FutureShm)
  // CPU: MultiProcessAllocator — shared across runtime + client processes
  // GPU: unused (gpu_alloc_table_ provides per-thread BuddyAllocator)
  CLIO_TASK_ALLOC_T *main_allocator_ = nullptr;

  // Shared memory backend for queue segment (TaskQueue ring buffers)
  ctp::ipc::PosixShmMmap queue_backend_;

  // Allocator ID for queue segment
  ctp::ipc::AllocatorId queue_allocator_id_;

  // Queue allocator pointer — ArenaAllocator for all TaskQueue structures
  CLIO_QUEUE_ALLOC_T *queue_allocator_ = nullptr;

  // issue #783: runtime-wide metadata segment. Large (default 8 GB), sparse,
  // never pre-faulted. Owned by the runtime; the CTE shared-memory metadata
  // cache is its first consumer. Clients attach it read-write but by
  // convention write only lock words -- metadata itself is runtime-owned.
  ctp::ipc::PosixShmMmap metadata_backend_;

  // Allocator ID for metadata segment
  ctp::ipc::AllocatorId metadata_allocator_id_;

  // Metadata allocator. BuddyAllocator (same as main) because the CTE cache
  // does variable-size allocation with frees, which an ArenaAllocator cannot
  // service.
  CLIO_TASK_ALLOC_T *metadata_allocator_ = nullptr;

  // Offset of the MetadataDirectory within metadata_allocator_. Set by the
  // server when it builds the segment, and by clients from ClientConnect.
  u64 metadata_dir_off_ = 0;

  // Number of workers for which queues are allocated
  u32 num_workers_ = 0;

  // Number of scheduling queues for task distribution
  u32 num_sched_queues_ = 0;

  // PID of the runtime process (for tgkill)
  pid_t runtime_pid_ = 0;

  // SystemInfo::GetBootTicks() when the client learned runtime_pid_, to tell
  // that process from a later one with the same pid.
  unsigned long long runtime_seen_ticks_ = 0;

  // issue #807: number of parallel inbound SHM rings. On the runtime this is
  // GetShmInShards(); on a client it is learned from ClientConnect and selects
  // which shard (clio-<pid>-shm-in-<k>) a request is sent to.
  u32 shm_in_shards_ = 1;
  // #1489: shm_in_shards_ was the automatic default (one per worker), so the
  // scheduler may lower it to the workers that serve clients.
  bool shm_in_shards_auto_ = false;

  // Monotonic counter, set from epoch nanos at init
  std::atomic<u64> server_generation_{0};
  /** Last incarnation seen per peer node (NotePeerIncarnation). */
  std::mutex peer_inc_mu_;
  /** A peer's runtime process, as its own messages identify it. */
  struct PeerProcess {
    u64 incarnation = 0;  ///< its server generation
    u64 heard_ns = 0;     ///< wall ns of the last message IT stamped
    std::vector<u64> ended;  ///< generations of its replaced predecessors
  };
  std::unordered_map<u64, PeerProcess> peer_inc_;
  /**
   * The latest wall ns a peer process that has since been replaced by
   * another was last heard from: it died, with what it held unsynced,
   * whether or not it was ever declared dead (one that restarts inside the
   * failure detector's silence window never is, and fsync reported its
   * lost bytes durable, #1561). Raised under peer_inc_mu_, before the new
   * incarnation is visible: whoever handles a message of the new process --
   * the reply that completes an fsync's SyncTag included -- already sees it.
   */
  std::atomic<u64> ended_heard_ns_{0};

  // The worker task queues (multi-lane queue)
  ctp::ipc::FullPtr<TaskQueue> worker_queues_;
  // SHM offset of worker_queues_ within queue_allocator_ (server sets it;
  // client receives it via ClientConnectTask and stores here for
  // ClientInitQueues)
  u64 worker_queues_off_ = 0;

  // #642: SHM-mode client → worker routing. worker_tids_ comes from
  // ClientConnect; worker_conns_ caches one MPSC client connection per worker
  // server ("clio-<runtime_pid_>-<worker_tid>").
  std::vector<u32> worker_tids_;
#if CTP_IS_HOST
  // Cached MPSC client connections keyed by server name: the client's
  // connection to the runtime's single inbound ring ("clio-<runtime_pid>-shm-in")
  // and the runtime's connections to each client's response ring
  // ("clio-<client_pid>-shm-out").
  std::unordered_map<std::string, std::unique_ptr<ctp::lbm::ShmMpscTransport>>
      shm_conns_;
  std::mutex shm_conns_mutex_;
  // Connections to rings their clients no longer read. Kept mapped: a worker
  // may still be writing an answer into one.
  std::vector<std::unique_ptr<ctp::lbm::ShmMpscTransport>> stale_shm_conns_;
#endif
  /** Requests taken from socket clients (runtime side). */
  ClientRequestLog client_requests_;
  // #1192: per-SHM-client activity, so WreapDeadIpcs never unmaps a segment
  // an admitted task can still read.
  struct ClientActivity {
    u64 inflight = 0;       ///< admitted tasks not yet destroyed
    u64 last_admit_ns = 0;  ///< steady clock, last admitted task
    u64 dead_since_ns = 0;  ///< steady clock, first reap scan that saw it dead
  };
  std::unordered_map<u32, ClientActivity> client_activity_;
  std::mutex client_activity_mu_;
  /**
   * Whether a dead client's segments may be reaped now: no task in flight,
   * nothing admitted and dead for at least the grace period. Records the
   * first time the pid was seen dead.
   * @param pid the client process (already found dead)
   * @param grace_ns the grace period
   * @return true when reaping is safe
   */
  bool ClientReapable(u32 pid, u64 grace_ns);
  /**
   * Forget reaped clients: their activity entries and cached response-ring
   * connections.
   * @param pids the clients whose segments were just reaped
   */
  void ForgetReapedClients(const std::vector<u32> &pids);
#if CTP_IS_HOST

  // The single named MPSC receive rings that replace the old per-thread servers.
  // Runtime: shm_in_server_ ("clio-<runtime_pid>-shm-in", ~128MB) receives every
  //   client's serialized tasks; drained by the dedicated RecvShmServerThread
  //   (see IpcCpu2Cpu::RecvIn), which fans them out to worker lanes.
  // Client: shm_out_server_ ("clio-<client_pid>-shm-out", ~1MB) receives this
  //   process's task responses; drained by the dedicated shm recv thread
  //   (RecvShmClientThread), which demuxes by net_key and wakes waiters. This
  //   mirrors the ZMQ model (one recv path, event-woken waiters) instead of
  //   clients load-balancing across per-worker rings.
  // issue #807: S parallel inbound rings (clio-<pid>-shm-in-<k>), each with its
  // own drain thread, replacing the single shm_in_server_. unique_ptr because
  // ShmMpscTransport owns SHM handles and is not movable into a vector. Index k
  // is the shard the producing client selected. shm_in_server_ok_ is true once
  // ALL shards initialised.
  std::vector<std::unique_ptr<ctp::lbm::ShmMpscTransport>> shm_in_servers_;
  bool shm_in_server_ok_ = false;
  ctp::lbm::ShmMpscTransport shm_out_server_;
  bool shm_out_server_ok_ = false;
  // issue #807: serialises out-ring consumption. The out-ring is single-consumer
  // (recv_conns_ reassembly state is shared, not thread-local), so a waiter that
  // drains inline (RecvOut spin) and the fallback RecvShmClientThread must never
  // Recv concurrently — whoever holds this try-lock is the sole consumer.
  std::mutex shm_out_drain_mutex_;

  // issue #807 D2: nonblocking, ordered, PER-DESTINATION response send.
  //
  // The old SHM SendOut ran INLINE on the executing worker: it serialized the
  // result and did a blocking MPSC transfer into the client's out-ring, so a
  // full client ring stalled task processing — the exact thing the transport
  // was meant to avoid. Now a worker ENQUEUES an owning future here (nonblocking)
  // and returns; a dedicated background sender thread drains each destination's
  // queue in order and does the serialize + transfer, mirroring the ZMQ path's
  // EnqueueSendOut. One queue per destination ring keeps per-client response
  // ordering while letting different clients' responses proceed independently.
  struct ShmSendQueue {
    std::mutex mtx;
    std::deque<clio::run::Future<Task>> pending;
  };
  std::unordered_map<std::string, std::unique_ptr<ShmSendQueue>>
      shm_send_queues_;
  std::mutex shm_send_queues_mutex_;   // guards the MAP (not the per-queue FIFOs)
  // Futures queued across all ShmSendQueues. DrainShmSends runs on every
  // worker loop pass; with the default inline send the queues are always
  // empty, yet each pass took shm_send_queues_mutex_ -- ~20 workers contending
  // on one mutex (1 in 6 gdb worker samples under a 4-node 16x16 load). This
  // lets an empty drain return without touching any lock.
  std::atomic<u64> shm_send_pending_{0};
  std::atomic<bool> shm_send_running_{false};  // #807: SHM-mode gate for flush

 public:
  /** Get (or lazily create) a cached MPSC client connection to `name`. Returns
   *  nullptr if the named server cannot be attached. #642 */
  ctp::lbm::ShmMpscTransport *GetOrCreateShmConn(const std::string &name);

  /** issue #807: enqueue an owning response future onto the per-destination SHM
   *  send queue named `dest` and wake the sender thread. Nonblocking; never runs
   *  serialization or a ring transfer on the caller (worker) thread. */
  void EnqueueShmSend(const std::string &dest, clio::run::Future<Task> &&future);

  /** issue #807: drain up to `budget` deferred responses across the
   *  per-destination queues (serialize + MPSC transfer). Called from the
   *  WORKERS' poll loop — no dedicated sender thread. Returns the count sent. */
  u32 DrainShmSends(ctp::lbm::Transport *transport, u32 budget);
  void StartShmServerSendThread();  // #807: no-op (workers drain)
  void StopShmServerSendThread();   // #807: shutdown flush

 private:
#endif

  // Network queue for send operations (one lane, two priorities)
  ctp::ipc::FullPtr<NetQueue> net_queue_;
  std::mutex net_pop_mu_;  // net_queue_ lanes are single-consumer rings

  /**
   * Spill-over for net_queue_ when a priority's ring is full.
   *
   * The ring waits for space when full, and its only consumer is the net
   * worker -- which itself enqueues net tasks (liveness probes from
   * ScanTaskProgress, retries, responses). Under a burst of cross-node
   * metadata traffic the ring filled, the net worker blocked pushing into
   * its own queue, and the node wedged for good (R-state spin in
   * EnqueueNetTask, peers declaring it dead). Enqueues are serialized by
   * net_push_mu_ so the space check and the push are atomic; once a
   * priority has spilled, later tasks queue behind the spill to keep FIFO.
   */
  std::mutex net_push_mu_;
  std::deque<Future<Task>> net_overflow_[kNetQueueNumPriorities];
  std::atomic<size_t> net_overflow_size_[kNetQueueNumPriorities] = {};

  // Net workers' lane pointers for signaling on EnqueueNetTask. With the
  // recv/send split, send-side priorities wake net_send_lane_ and
  // client-response priorities wake net_recv_lane_. net_lane_ remains as
  // an alias for legacy callers / logging.
  TaskLane *net_lane_ = nullptr;
  TaskLane *net_send_lane_ = nullptr;
  TaskLane *net_recv_lane_ = nullptr;

  // GPU per-device queues now live on gpu::IpcManager::per_gpu_devices_.

  // Local ZeroMQ transport (server mode, using lightbeam)
  ctp::lbm::TransportPtr local_transport_;

  // Main ZeroMQ transport (server mode) for distributed communication
  ctp::lbm::TransportPtr main_transport_;
  std::vector<ctp::lbm::TransportPtr> tier_transports_;  // size-tier listeners

  // Callbacks run at the start of ClearTransports() to stop module-owned
  // threads that hold raw transport pointers. See RegisterTransportShutdownHook.
  std::mutex transport_shutdown_hooks_mutex_;
  std::vector<std::function<void()>> transport_shutdown_hooks_;

  // IPC transport mode (TCP default, configurable via CLIO_IPC_MODE)
  IpcMode ipc_mode_ = IpcMode::kTcp;

  // SHM lightbeam transport (for SendShm / RecvShm)
  ctp::lbm::TransportPtr shm_send_transport_;
  ctp::lbm::TransportPtr shm_recv_transport_;

  // Per-thread IpcManagerTls (EventManager) accessed via GetTls(). The key is
  // created once (guarded by ipc_tls_key_mutex_); each thread lazily allocates
  // its own IpcManagerTls value on first GetTls() call.
  ctp::ThreadLocalKey ipc_tls_key_;
  // Atomic for the lock-free fast-path read in GetTls() (double-checked locking):
  // the unlocked outer check raced the locked write (TSan, #680). acquire/release
  // ordering pairs the outer load with the store so the key is fully published.
  std::atomic<bool> ipc_tls_key_created_{false};
  std::mutex ipc_tls_key_mutex_;

  // Client-side: DEALER transport for sending tasks and receiving responses
  // (issue #1749). Guarded by zmq_transport_mutex_: any thread may use it while
  // another one replaces it. Go through ControlTransport() and
  // SetControlTransport().
  std::shared_ptr<ctp::lbm::Transport> zmq_transport_;
  std::mutex zmq_client_send_mutex_;
  mutable std::mutex zmq_transport_mutex_;

  // Server-side: ROUTER transport for receiving client tasks and sending
  // responses
  ctp::lbm::TransportPtr client_tcp_transport_;
  // Server-side: Socket transport for IPC client communication
  ctp::lbm::TransportPtr client_ipc_transport_;

  // EventManager for the client recv thread.  Must outlive zmq_transport_ so
  // ~SocketTransport() can safely call em_->RemoveEvent() without use-after-free.
  ctp::lbm::EventManager zmq_client_em_;

  // Client recv thread (receives completed task outputs via lightbeam)
  std::thread zmq_recv_thread_;
  std::atomic<bool> zmq_recv_running_{false};

  // Client SHM recv thread (SHM mode): drains shm_out_server_ (the single
  // per-process response ring) and wakes waiters, mirroring RecvZmqClientThread.
  std::thread shm_recv_thread_;
  std::atomic<bool> shm_recv_running_{false};

  // Runtime SHM recv thread (SHM mode): drains shm_in_server_ (the single
  // inbound ring) and pushes tasks onto worker lanes, mirroring the ZMQ path's
  // ClientRecvThread. Owning the drain here — rather than on a designated
  // worker — is what keeps the schedulers and Worker free of transport state.
  std::vector<std::thread> shm_in_recv_threads_;  // #807: one per shard
  std::atomic<bool> shm_in_recv_running_{false};

  // Background heartbeat thread for server liveness detection
  std::thread heartbeat_thread_;
  std::atomic<bool> heartbeat_running_{false};
  std::atomic<bool> server_alive_{true};

  // Set at the TOP of ClientFinalize, before any transport is torn down
  // (issue #970). Once teardown has begun, a response can never arrive: the
  // response listener is destroyed and the recv threads are joined. The waits
  // in IpcCpu2Cpu::RecvOut and IpcCpu2CpuZmq::RecvOut therefore treat this as
  // a terminal condition and fail the task instead of parking on it.
  //
  // This is deliberately NOT folded into server_alive_. That flag means "the
  // runtime went away and we may be able to reconnect to it", and it drives a
  // reconnect/resend path that is exactly wrong here — the runtime is fine, it
  // is THIS client that is gone, and reconnecting during teardown would build
  // transports that the caller is in the middle of destroying.
  std::atomic<bool> client_finalized_{false};
  /** Client: the runtime said that it is another build (see protocol.h). */
  std::atomic<bool> runtime_foreign_{false};
  std::atomic<bool> other_build_{false};  ///< see RuntimeIsOtherBuild()

  // A client-side in-flight async submission, tracked by net_key. The async
  // recv thread marks the task complete (Task::is_complete_/is_new_data_) and
  // wakes the waiter thread recorded on the FutureShm. Both pointers stay valid
  // while the client's Future (which owns them) is alive.
  struct PendingClientFuture {
    Task *task = nullptr;  // waiter (task->fut_) + SetComplete()/SetNewData()
    unsigned long long submit_cyc = 0;  // CLIO_EVLAT c_e2e start (0 = off)
    u32 shard = 0xffffffffu;  // #1489: inbound SHM ring it went to (SHM only)
  };
  // Pending futures (client-side, keyed by net_key)
  std::unordered_map<size_t, PendingClientFuture> pending_zmq_futures_;
  std::mutex pending_futures_mutex_;

  // Pending response archives (client-side, keyed by net_key)
  // Archives stay alive after Recv() deserialization so that zmq zero-copy
  // buffers (stored in recv[].desc) remain valid until Future::Destroy().
  std::unordered_map<size_t, std::unique_ptr<LoadTaskArchive>>
      pending_response_archives_;

  // Dead node tracking for failure detection
  std::vector<DeadNodeEntry> dead_nodes_;
  std::atomic<u32> dead_count_{0};  ///< dead_nodes_.size(), for other threads

  // Self-fencing flag for partition detection (SWIM protocol)
  bool self_fenced_ = false;

  // Hostfile management
  std::unordered_map<u64, Host> hostfile_map_;  // Map node_id -> Host
  /**
   * Guards hostfile_map_'s STRUCTURE (and hosts_cache_). LoadHostfile and
   * AddNode rebuild or insert while worker threads iterate the map (e.g. the
   * admin idle probe's GetNodeIds), which ASan caught as a heap-use-after-free.
   * Writers that clear/insert hold it exclusively; lookups and iteration hold
   * it shared. Never taken recursively: callers already holding it use the
   * *Locked helpers.
   */
  mutable std::shared_mutex hostfile_mu_;

  /** Federations by id (issue #270). Guarded by federations_mu_. */
  std::unordered_map<FederationId, FederationInfo> federations_;
  /** Guards federations_. Lookups (every federated send) take it shared. */
  mutable std::shared_mutex federations_mu_;
  /** Journal register/edit calls (see EnableFederationJournal). */
  bool fed_journal_enabled_ = false;
  /** Append one federation record to the journal. Caller holds
   *  federations_mu_ exclusively, so records land in registry order. */
  void JournalFederationLocked(const FederationInfo &info);
  /** Last-heard-from steady-clock ns per node id (see NoteHeardFrom). */
  static constexpr u64 kHeardSlots = 65536;
  std::unique_ptr<std::atomic<u64>[]> last_heard_ns_{
      new std::atomic<u64>[kHeardSlots]()};
  /** Last failed-send steady-clock ns per node id (see NoteSendFailure). */
  std::unique_ptr<std::atomic<u64>[]> last_send_fail_ns_{
      new std::atomic<u64>[kHeardSlots]()};
  /** Last pong steady-clock ns per node id (control channel). */
  std::unique_ptr<std::atomic<u64>[]> last_pong_ns_{
      new std::atomic<u64>[kHeardSlots]()};
  PeerLease peer_lease_;  ///< renewed by the control thread
  /** How long a starting node waits for the others' protocol numbers. */
  static constexpr double kProtocolWaitSec = 1.0;
  PeerProtocols protocols_{kHeardSlots};  ///< written by the control thread
  /** ForeignServing(); written by the control thread. */
  std::atomic<u64> foreign_server_{0};
  std::atomic<bool> protocol_agreed_{false};  ///< this node serves
  bool protocol_refused_ = false;             ///< see ProtocolRefused()
  /**
   * Whether this client can work with the runtime on its node, by the
   * protocol number in the runtime's pid record. Read before anything is sent
   * or mapped: with another build, both would misread each other.
   * @return false if the runtime is another build; the reason is logged. True
   *         also if no runtime of this node has a record (it is remote, or
   *         not up yet)
   */
  bool SameProtocolAsRuntime() const;
  /**
   * Take in what a ping or pong says about its sender's protocol number, and
   * log it if that differs from ours.
   * @param node_id the sender
   * @param text the frame
   * @param tag 'p' for a ping, 'q' for a pong
   */
  void NoteProtocol(u64 node_id, const char *text, char tag);
  /**
   * Work out ForeignServing() again: a node that serves with another protocol
   * number counts until it is declared dead and silent (control thread only).
   */
  void UpdateForeignServer();
  /**
   * Read a pong's text after the sender's id: "<ping time> <ns without a pong
   * from us> <its silence limit in ns>" (control thread only).
   * @param node the peer that answered
   * @param peer its index in peer_lease_
   * @param text the rest of the frame; empty from an older build
   */
  void TakePong(u64 node, size_t peer, const char *text);
  /** Peers of the control channel and what they say about each other. Only
   *  the control thread uses it. */
  struct VoteState {
    TakeoverVotes votes;
    std::vector<u64> ids;                      ///< node id by index
    std::unordered_map<u64, size_t> index_of;  ///< and back
    std::unordered_map<u64, u64> warned_ns;    ///< see WarnUnreachable
  };
  /** Longest wait for the other nodes' votes after this node's own silence
   *  limit: pings go out every 0.5 s, and every node's clock started within
   *  one of them. */
  static constexpr double kVotesGraceSec = 3.0;
  /** How often a node that is only unreachable from here is logged. */
  static constexpr u64 kUnreachableWarnNs = 60ull * 1000000000ull;
  /** Whether this node may stand in for that one (see MayStandInFor). Zero is
   *  kNoVotes; InitVotes changes it for the nodes there are votes about. */
  std::unique_ptr<std::atomic<TakeoverVotes::Right>[]> may_stand_in_{
      new std::atomic<TakeoverVotes::Right>[kHeardSlots]()};
  /** When the right to stand in for a node ended because others hear it
   *  again (steady-clock ns; 0: never). See ComingBack. */
  std::unique_ptr<std::atomic<u64>[]> handed_back_ns_{
      new std::atomic<u64>[kHeardSlots]()};
  /**
   * Set up the votes for the nodes of the hostfile.
   * @param st receives the state
   * @param now steady-clock ns
   */
  void InitVotes(VoteState *st, u64 now);
  /**
   * Decide for every silent node whether this one may stand in for it.
   * @param st the votes
   * @param now steady-clock ns
   */
  void CountVotes(VoteState *st, u64 now);
  /**
   * Log a node that this one cannot reach while others still can, when it
   * begins, every minute, and when it ends.
   * @param st the votes
   * @param node_id the node
   * @param tally the votes about it
   * @param unreachable whether that is so now
   * @param now steady-clock ns
   */
  void WarnUnreachable(VoteState *st, u64 node_id,
                       const TakeoverVotes::Tally &tally, bool unreachable,
                       u64 now);
  /**
   * Open one control socket per other node of the hostfile, and set up the
   * lease and the votes once the hostfile is loaded.
   * @param ctx the control channel's ZMQ context
   * @param dealers receives (node id, socket)
   * @param vote receives the votes' state
   */
  void ConnectControlPeers(void *ctx,
                           std::vector<std::pair<u64, void *>> *dealers,
                           VoteState *vote);
  /**
   * Answer every ping that has arrived.
   * @param router the socket pings arrive on
   * @param vote the votes, for the list of nodes this one misses
   */
  void AnswerPings(void *router, VoteState *vote);
  /**
   * Take in every pong that has arrived from one node.
   * @param dealer the socket to that node
   * @param node_id the node
   * @param lease_index its index in the peer lease
   * @param frame receive buffer
   * @param vote receives what the node says about the others
   */
  void TakePongs(void *dealer, u64 node_id, size_t lease_index,
                 std::vector<char> *frame, VoteState *vote);
  std::thread control_thread_;
  std::atomic<bool> control_stop_{false};
  void ControlChannelLoop();
  /** Confirmed membership changes; see GetMembershipEpoch (issue #856). */
  std::atomic<u64> membership_epoch_{0};
  std::atomic<u64> node_states_version_{0};  ///< see NodeStatesVersion
  /** Time of the latest real peer liveness transition; see
   *  LastLivenessChangeNs (#1133). The maximum of lost_heard_ns_ and every
   *  held_dead_ entry, recomputed under liveness_mu_ on each change. */
  std::atomic<u64> last_liveness_change_ns_{0};
  /** A peer this node declared dead and has not yet seen come back. */
  struct HeldDeath {
    u64 heard_ns = 0;      ///< wall ns it was last heard from at the verdict
    u64 incarnation = 0;   ///< its incarnation then (0 = never heard)
    bool rejoined = false; ///< SetAlive seen; awaiting a stamped message
  };
  /** held_dead_.size(), readable without liveness_mu_ (hot receive path). */
  std::atomic<size_t> held_count_{0};
  /** Guards lost_heard_ns_ and held_dead_; may be taken under hostfile_mu_,
   *  never together with peer_inc_mu_. */
  std::mutex liveness_mu_;
  /** The latest wall ns a peer held dead was last heard from, over the
   *  verdicts confirmed as real deaths (it came back under another
   *  incarnation, or rejoined under an unknown one). */
  u64 lost_heard_ns_ = 0;
  /** Deaths declared and not yet resolved, by node id. */
  std::unordered_map<u64, HeldDeath> held_dead_;
  /**
   * Wall-clock ns `node_id` was last heard from (now, if never).
   * @param node_id the peer
   * @return the wall-clock time
   */
  u64 WallLastHeardNs(u64 node_id) const;
  /**
   * The incarnation last seen for `node_id` (peer_inc_mu_ taken here).
   * @param node_id the peer
   * @return its incarnation, 0 if never seen
   */
  u64 PeerIncarnation(u64 node_id);
  /** Recompute last_liveness_change_ns_ (liveness_mu_ held). */
  void PublishLivenessLocked();
  /**
   * Record that a peer was just declared dead: held at the wall-clock moment
   * it was last heard from (now, if never) until it is seen again (#1133).
   * @param node_id the peer
   */
  void NoteLivenessChange(u64 node_id);
  /**
   * Settle a held death verdict when `node_id` turns out to have restarted
   * (#1440): a verdict about the incarnation that ended was a real death
   * and stays counted, at the time that process was last heard from; a
   * verdict about the new process is left for its rejoin to settle. (The
   * death itself is counted by ended_heard_ns_, verdict or not.)
   * @param node_id the peer
   * @param incarnation the incarnation that ended
   */
  void NoteIncarnationEnded(u64 node_id, u64 incarnation);
  /**
   * Note that a peer held dead rejoined (SetAlive). The verdict is NOT
   * settled here: a rejoin proves a process answers at that address, not
   * which one (an indirect probe's answer, or an AddNode, carries no word
   * from the peer's own process). It stays held until SettleRejoined sees
   * the peer's own incarnation stamp (#1440).
   * @param node_id the peer
   */
  void ResolveHeldDeath(u64 node_id);
  /**
   * Settle a rejoined peer's held verdict on a message stamped by its own
   * process: the incarnation the verdict was about means that process never
   * died, and the verdict is withdrawn; any other (or a verdict about an
   * unknown incarnation) means it did, and the verdict stays as a loss.
   * Cheap when nothing is held (an atomic load).
   * @param node_id the peer that sent the message
   * @param incarnation the incarnation stamped on it (nonzero)
   */
  void SettleRejoined(u64 node_id, u64 incarnation);
  /** Count a held verdict as a real loss and drop it (liveness_mu_ held).
   *  @param it the verdict */
  void CountHeldAsLossLocked(
      std::unordered_map<u64, HeldDeath>::iterator it);
  mutable std::vector<Host>
      hosts_cache_;  // Cached vector of hosts for GetAllHosts
  // Atomic: SetNodeState clears it under hostfile_mu_'s SHARED side.
  mutable std::atomic<bool> hosts_cache_valid_{false};  // cache validity
  Host this_host_;                          // Identified host for this node

  // Client-side server waiting configuration (from environment variables)
  // Semantics: 0 = fail immediately, -1 = wait forever, >0 = timeout in seconds
  float wait_server_timeout_ =
      30.0f;  // CLIO_WAIT_SERVER: timeout in seconds (default 30)
  u32 poll_server_interval_ =
      1;  // CLIO_POLL_SERVER: poll interval in seconds (default 1)

  // Client-side retry configuration
  // Semantics: 0 = fail immediately, -1 = wait forever, >0 = timeout in seconds
  // from the start of the outage. Later tasks try once and fail (#1843).
  std::atomic<u64> client_generation_{0};  // Cached server generation at connect time
  float client_retry_timeout_ =
      60.0f;                        // CLIO_CLIENT_RETRY_TIMEOUT (default 60s)
  int client_try_new_servers_ = 0;  // CLIO_CLIENT_TRY_NEW_SERVERS (default 0)
  std::atomic<bool> reconnecting_{false};  // Guards against recursive reconnect
  /** Held by the one thread that reconnects. */
  std::timed_mutex reconnect_mutex_;
  /** When the first task noticed the present outage (steady clock ticks);
   *  0 = a runtime answers. */
  std::atomic<i64> outage_since_ns_{0};
  /** Reconnects that succeeded: tells a waiting thread that one happened. */
  std::atomic<u64> reconnects_{0};
  /** This process's identity towards runtimes, and its last request number
   *  (NetTaskArchive::client_inc_, request_seq_). The identity is drawn by
   *  ClientInit, not before: a forked child must not share its parent's. */
  u64 client_inc_ = 0;
  std::atomic<u64> last_request_seq_{0};
  /** Generation of the runtime whose shared memory is attached; 0 = none. */
  u64 shm_generation_ = 0;
  /** Set while ReattachShm swaps mappings and the response ring. */
  std::atomic<bool> shm_rebuilding_{false};

  /** When the outage a task noticed began, which may be earlier.
   *  @param noticed when the task noticed it
   *  @return when the first task did */
  std::chrono::steady_clock::time_point OutageSince(
      std::chrono::steady_clock::time_point noticed);
  /** Body of WaitForServerAndReconnect, under reconnect_mutex_; `noticed` is
   *  when the outage was. */
  bool ReconnectLocked(std::chrono::steady_clock::time_point start,
                       std::chrono::steady_clock::time_point noticed,
                       float max_sec);
  /**
   * Swap the shared memory of a dead runtime for its successor's, with the
   * response ring's consumer stopped meanwhile.
   * @return true when attached
   */
  bool ReattachShm();
  /**
   * The client's control transport as it is now. The caller's reference keeps
   * it usable while another thread replaces it; what is sent on a replaced one
   * is lost, and sent again by the request's waiter (ConnectionLostSince).
   * @return null only before ClientInit made one, and once the client is
   *  finalized
   */
  std::shared_ptr<ctp::lbm::Transport> ControlTransport() const;
  /**
   * Replace the client's control transport. The old one closes once nobody
   * uses it any more.
   * @param next the new one, or null when the client ends
   */
  void SetControlTransport(std::shared_ptr<ctp::lbm::Transport> next);
  /** Stop the thread that receives answers, if it runs. */
  void StopZmqRecvThread();
  /**
   * Send a request on the control transport. Without one (the client is
   * finalized) nothing is sent, and the request's wait fails.
   * @param archive the request, stamped by StampRequest already: a transport
   *  taken before that could be replaced unnoticed
   */
  void SendOnControlTransport(SaveTaskArchive &archive);
  /**
   * Replace the client's control transport (zmq_transport_) with a new
   * connection to the local runtime, restarting the receive thread on it.
   * When that fails the client keeps the old one.
   * Futures pending on the old one are dropped: the caller resends.
   * @param port the runtime port to connect to
   * @return true when connected
   */
  bool RebuildControlTransport(u32 port);

  // Persistent runtime-peer connection pool. Key format:
  // "ip_address:port[#lane][#sN]"; backoff is tracked per "ip_address:port".
  // The table has its own lock and never holds it while dialing, so one
  // slow/unreachable peer cannot stall connections to the others, and a
  // failing peer is redialed with exponential backoff, not on every retry.
  ctp::lbm::PeerDialTable<ctp::lbm::Transport, ctp::lbm::TransportDeleter>
      client_pool_;
  mutable std::mutex client_pool_mutex_;  // Guards the dial-back table below

  // Dial-back connections for returning responses to TCP clients (issue
  // #1065), keyed by "<client identity>:<response port>" and guarded by
  // client_pool_mutex_. Kept apart from client_pool_ (runtime peers, bounded
  // by the hostfile) because clients are unbounded over a daemon's life: the
  // table is LRU-capped at max_client_dial_backs_. Entries share ownership
  // with every in-flight response that will send on them
  // (RunContext::response_transport_owner_), so eviction never frees a socket
  // a response is about to use.
  struct ClientDialBack {
    std::shared_ptr<ctp::lbm::Transport> transport_;
    std::list<std::string>::iterator lru_pos_;  // position in the LRU list
  };
  /** Default cap: well under ZeroMQ's 1023-socket default, leaving room for
   *  the runtime's peer, listener and response sockets. */
  static constexpr size_t kDefaultMaxClientDialBacks = 512;
  std::unordered_map<std::string, ClientDialBack> client_dial_backs_;
  std::list<std::string> client_dial_back_lru_;  // front = most recently used
  size_t max_client_dial_backs_ = kDefaultMaxClientDialBacks;

  /**
   * Evict least recently used dial-backs until at most @p limit remain.
   * Caller must hold client_pool_mutex_.
   * @param limit the number of entries to keep
   */
  void TrimClientDialBacksLocked(size_t limit);

  // Client-side ephemeral ROUTER on which this process receives task responses.
  // Bound to an OS-assigned port at client init; that port is advertised to the
  // runtime via SaveTaskArchive::client_port_ so the runtime can dial back. The
  // client recv thread reads completed responses from this listener.
  ctp::lbm::TransportPtr client_response_listener_;
  int client_response_port_ = 0;

  // Scheduler for task routing
  std::unique_ptr<Scheduler> scheduler_;
  std::unique_ptr<BatchManager> batch_manager_;

  //============================================================================
  // Per-Process Shared Memory Management
  //============================================================================

  /** Counter for shared memory segments created by this process (starts at 0)
   */
  std::atomic<u32> shm_count_{0};

  /**
   * Map of AllocatorId -> Allocator for all registered shared memory segments
   * Key is the allocator ID (major.minor), value is the allocator pointer
   * Used by ToFullPtr to find the correct allocator for a ShmPtr
   * Protected by allocator_map_lock_ for thread-safe access
   */
  std::unordered_map<u64, ctp::ipc::MultiProcessAllocator *> alloc_map_;

  /**
   * Map of AllocatorId -> {data_ptr, capacity} for GPU backend memory
   * Used by ToFullPtr to resolve ShmPtrs allocated by GPU kernels.
   * GPU backends use pinned host memory, so data_ptr is CPU-accessible.
   */
 public:
  /**
   * Wait for local server to stop by polling with ClientConnectTask.
   * Sends repeated ClientConnectTask probes with a short timeout.
   * Returns true once the runtime stops responding (connection fails/times
   * out).
   * @param timeout_sec Maximum time to wait for the runtime to stop
   * @return true if runtime stopped, false if still running after timeout
   */
  bool WaitForLocalRuntimeStop(u32 timeout_sec = 30);

  /**
   * RwLock for protecting allocator_map_ access
   * Reader lock: for normal ToFullPtr lookups and allocation attempts
   * Writer lock: for IpcManager cleanup and memory increase operations
   */
  clio::run::CoRwLock allocator_map_lock_;


#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL
  /** GPU IPC manager: owns the per-device gpu2cpu_queues and the
   *  AllocatorId → ClientBackend registry. Producer-only design: GPU
   *  kernels just push, CPU worker pops and resolves. */
  std::unique_ptr<gpu::IpcManager> gpu_ipc_;
#else
  /** Layout placeholder — keeps struct size/offsets identical whether
   *  any GPU backend is enabled or not, preventing ODR violations when test
   *  binaries link clio_run_cxx without GPU support. */
  void *gpu_ipc_placeholder_ = nullptr;
#endif

 private:
#if CTP_IS_HOST
  /**
   * Create a new per-process shared memory segment and register it with the
   * runtime Client-only: sends Admin::RegisterMemory and waits for the server
   * to attach
   * @param size Size in bytes to allocate (32MB will be added for metadata)
   * @return true if successful, false otherwise
   */
  bool IncreaseClientShm(size_t size);

  /**
   * Leak scan over the runtime-owned allocators, tagged with \a phase. The
   * per-process SHM segments in alloc_vector_ (where AllocateBuffer draws from)
   * MUST be empty at shutdown, so any outstanding bytes there are logged as an
   * ERROR-level leak -- this is the ONLY observation point for those
   * placement-constructed allocators, whose C++ destructors never run (so the
   * AllocatorLeakChecker destructor path cannot see them). CTP_MALLOC's private
   * heap is only reported at INFO (it legitimately holds process-lifetime state
   * at shutdown; real CTP_MALLOC leaks are caught by the MallocAllocator
   * destructor at static teardown). Compiles to a no-op unless
   * CTP_ALLOC_TRACK_SIZE is set (CLIO_CORE_ENABLE_LEAK_CHECK). Returns the total
   * outstanding SHM bytes (the actionable leak signal).
   */
  size_t ReportRuntimeLeaks(const char *phase) const;

  /**
   * Vector of allocators owned by this process
   * Used for allocation attempts before calling IncreaseClientShm
   */
  std::vector<ctp::ipc::MultiProcessAllocator *> alloc_vector_;

  /**
   * Vector of backends owned by this process
   * Stored to ensure backends outlive allocators
   */
  std::vector<std::unique_ptr<ctp::ipc::PosixShmMmap>> client_backends_;

  /**
   * Most recently accessed allocator for fast allocation path
   * Checked first in AllocateBuffer before iterating alloc_vector_
   */
  ctp::ipc::MultiProcessAllocator *last_alloc_ = nullptr;

  /** Mutex for thread-safe access to shared memory structures */
  mutable std::mutex shm_mutex_;
#endif

  /** Metadata overhead to add to each shared memory segment: 32MB */
  static constexpr size_t kShmMetadataOverhead = 32ULL * 1024 * 1024;

  /** Multiplier for shared memory allocation to ensure space for metadata */
  static constexpr float kShmAllocationMultiplier = 2.5f;
};

}  // namespace clio::run

// Global pointer variable declaration for IPC manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_H(clio::run::IpcManager, g_ipc_manager);

#define CLIO_IPC CTP_GET_GLOBAL_PTR_VAR(::clio::run::IpcManager, g_ipc_manager)
#define CLIO_CPU_IPC CLIO_IPC

// Backward-compat aliases (clio_run rebrand). External code that still
// uses the legacy CHI_* spelling keeps working unchanged. These are
// text-substitution aliases — they resolve to whichever CLIO_* def is
// active in the current pass (host / GPU host pass / GPU device pass /
// SYCL device pass), surviving any later #undef/#define cycle on
// CLIO_IPC / CLIO_CPU_IPC further down in this file.

// Include local_task_archives after CLIO_IPC is defined, since on GPU
// CLIO_PRIV_ALLOC expands to clio::run::GetPrivAllocGpu() (defined below)
#include "clio_runtime/local_task_archives.h"

// ================================================================
// GPU translation unit support: override CLIO_IPC for device code
// ================================================================
#if CTP_IS_GPU_COMPILER

namespace clio::run {
namespace gpu {
CTP_CROSS_FUN inline IpcManager *GetGpuIpcManager() {
#if CTP_IS_GPU
  return IpcManager::GetBlockIpcManager();
#else
  return nullptr;
#endif
}
}  // namespace gpu
}  // namespace clio::run

// CLIO_IPC needs different expansions in nvcc/hipcc's two passes:
//   - Device pass (CTP_IS_GPU=1): GetBlockIpcManager() — the per-block
//     `__shared__` singleton initialized by CLIO_GPU_INIT.
//   - Host pass (CTP_IS_GPU=0): the global host pointer accessor —
//     same as the non-GPU-compiler default. Host-only client code
//     (bdev_client::AsyncCreate, etc.) gets compiled in this pass too
//     when the test .cc lives in an nvcc TU; it must reach the real
//     host IpcManager, not nullptr. Mirrors the SYCL two-form override.
#undef CLIO_IPC
#if CTP_IS_GPU
#define CLIO_IPC (::clio::run::gpu::GetGpuIpcManager())
#else
#define CLIO_IPC CTP_GET_GLOBAL_PTR_VAR(::clio::run::IpcManager, g_ipc_manager)
#endif
#undef CLIO_CPU_IPC
#define CLIO_CPU_IPC CTP_GET_GLOBAL_PTR_VAR(::clio::run::IpcManager, g_ipc_manager)

namespace clio::run {
// Producer-only model: kernels do not allocate. The legacy
// GetPrivAllocGpu / GetSharedAllocGpu helpers (which returned a private
// BuddyAllocator and the shared RoundRobinAllocator) returned null /
// gpu_alloc_ respectively; both are gone with the GPU runtime concept.
// Any device-pass code that still calls these gets a nullptr stub so it
// links cleanly while we excise the call sites.
#if !CTP_IS_HOST
CTP_GPU_FUN inline ctp::ipc::PrivateBuddyAllocator *GetPrivAllocGpu() {
  return nullptr;
}
CTP_GPU_FUN inline ctp::ipc::RoundRobinAllocator *GetSharedAllocGpu() {
  return nullptr;
}
#endif
}  // namespace clio::run

#endif  // CTP_IS_GPU_COMPILER

#if CTP_IS_SYCL_COMPILER

// SYCL has no analogue of CUDA's __shared__-backed GetBlockIpcManager(),
// and DPC++ rejects function-local static variables in device code. The
// CUDA path lets CLIO_IPC auto-resolve via a static method; the SYCL path
// instead binds a kernel-scope local variable named `g_ipc_manager_ptr`
// in the CLIO_GPU_*_INIT macros (see gpu_ipc_manager.h), and CLIO_IPC
// is a macro that resolves to that local via plain C++ name lookup.
//
// Consequence: CLIO_IPC works inside the kernel body and inside any
// device function called from the kernel where `g_ipc_manager_ptr` is
// in lexical scope (typically because the function takes it as a
// parameter or is inlined into the kernel). Free functions that take
// no parameters and reach for CLIO_IPC will not compile under SYCL —
// pass the IpcManager pointer through explicitly. The clio runtime
// follows this convention: chimod methods are called from the worker's
// kernel body, where g_ipc_manager_ptr is in scope.
//
// CLIO_CPU_IPC remains the host-side global pointer accessor for code
// that runs on the CPU even in a SYCL build.
namespace clio::run {
// SYCL stubs for the per-warp allocator getters that types.h's
// CLIO_PRIV_ALLOC macro expands to under any device pass. Code that wants
// a private allocator under SYCL should reach CLIO_IPC->gpu_alloc_
// directly; these stubs preserve build-time compatibility for paths that
// happened to call them.
inline ctp::ipc::PrivateBuddyAllocator *GetPrivAllocGpu() { return nullptr; }
inline ctp::ipc::RoundRobinAllocator *GetSharedAllocGpu() { return nullptr; }

}  // namespace clio::run

// Global-namespace fallback for `g_ipc_manager_ptr`. Code inside the
// kernel scope shadows this with a local established by
// CLIO_GPU_*_INIT and gets the real IpcManager pointer; host-only
// methods that get parsed (but never emitted) in the SYCL device pass —
// e.g. bdev_client's AsyncMonitor — find this nullptr fallback so they
// parse cleanly. They are never reachable from a kernel, so DPC++ does
// not emit device code for them and the nullptr is never dereferenced
// on device.
//
// Declared at global namespace scope (rather than in `chi`) so the
// unqualified name `g_ipc_manager_ptr` resolves to it from any
// surrounding namespace via the standard C++ unqualified-lookup walk.
//
// Declared `inline` so multiple TUs sharing this header don't generate
// conflicting definitions.
inline ::clio::run::gpu::IpcManager *g_ipc_manager_ptr = nullptr;

// CLIO_IPC under SYCL needs different expansions in the two compilation
// passes that DPC++ runs over a SYCL TU:
//
//   - Device pass (CTP_IS_SYCL_DEVICE=1): resolve to the kernel-scope
//     local `g_ipc_manager_ptr` established by CLIO_GPU_*_INIT, picked
//     up via unqualified C++ name lookup from the enclosing function.
//   - Host pass: keep using the global pointer accessor — host-only
//     functions (e.g. bdev_client::AsyncMonitor) get compiled in this
//     pass too even when they're never called from device, and they
//     legitimately want the host singleton.
//
// The two-form expansion lets CTP_CROSS_FUN-tagged code (compiled in
// both passes) get the right pointer in each.
#undef CLIO_IPC
#if CTP_IS_SYCL_DEVICE
#define CLIO_IPC (g_ipc_manager_ptr)
#else
#define CLIO_IPC CTP_GET_GLOBAL_PTR_VAR(::clio::run::IpcManager, g_ipc_manager)
#endif
#undef CLIO_CPU_IPC
#define CLIO_CPU_IPC CTP_GET_GLOBAL_PTR_VAR(::clio::run::IpcManager, g_ipc_manager)

#endif  // CTP_IS_SYCL_COMPILER

// ================================================================
// Future method implementations (unified for CPU and GPU TUs)
// ================================================================
namespace clio::run {

// ~Future() - cleans up the response archive if consumed (via
// Wait/await_resume). The task itself is freed automatically by task_ptr_'s
// shared_ptr destructor (host) when the last owner drops — no explicit free.
template <typename TaskT, typename AllocT>
CTP_HOST_FUN Future<TaskT, AllocT>::~Future() {
#if CTP_IS_HOST
  // A future dropped WITHOUT being waited on still has to deregister. Firing
  // AsyncX in a loop and letting each future die is legal use of the API (it is
  // exactly what test_client_crash_putblob does), and consumed_ is false on that
  // path, so the branch below never ran: the task's shared_ptr freed it while
  // pending_zmq_futures_ still held a RAW pointer to it, and the next response
  // wrote through that pointer (Task::SetNewData on freed memory —
  // AddressSanitizer's heap-use-after-free in cr_cli_client_crash_leak).
  //
  // Gated on being the LAST owner: a copy of a live future carries
  // consumed_ == false too, and deregistering for one of those would strand the
  // owner still waiting for the response. use_count() == 1 here means this
  // object's member destructor, which runs next, frees the task.
  if (!consumed_ && !task_ptr_.IsNull() && task_ptr_.use_count() == 1 &&
      !FutureShmIsNull()) {
    ctp::ipc::FullPtr<FutureT> fs = GetFutureShm();
    TaskT *t = TaskRaw();
    if (!fs.IsNull() && t != nullptr &&
        (fs->origin_ == ClientOrigin::kClientTcp ||
         fs->origin_ == ClientOrigin::kClientIpc ||
         fs->origin_ == ClientOrigin::kClientShm)) {
      CLIO_CPU_IPC->CleanupResponseArchive(t->task_id_.net_key_);
    }
  }
#endif
  if (consumed_) {
    // Clean up zero-copy response archive (TCP/IPC only, never used on GPU).
    // The FutureShm itself is owned by the host shared_ptr and freed
    // automatically when the last Future owner is destroyed — no manual
    // FreeBuffer here.
    if (!FutureShmIsNull()) {
#if CTP_IS_HOST
      ctp::ipc::FullPtr<FutureT> fs = GetFutureShm();
      TaskT *t = TaskRaw();
      if (!fs.IsNull() && t != nullptr &&
          (fs->origin_ == ClientOrigin::kClientTcp ||
           fs->origin_ == ClientOrigin::kClientIpc ||
           fs->origin_ == ClientOrigin::kClientShm)) {
        // Response archive is keyed by the client's net_key (task vaddr).
        // kClientShm parks archives in pending_response_archives_ too (via
        // RecvShmClientThread), so a future dropped without a Recv would
        // otherwise leak its parked archive. RecvOut already erases the entry on
        // the consumed path, so this is a no-op there.
        CLIO_CPU_IPC->CleanupResponseArchive(t->task_id_.net_key_);
      }
      FutureShmSetNull();
#endif
    }
  }
}

// GetFutureShm() - converts internal ShmPtr to FullPtr
//
// CTP_IS_HOST for the same reason as Future::await_suspend_impl in task.h:
// this body reads Task::RunCtxPtr(), which is itself #if CTP_IS_HOST, and a
// device pass member-checks the whole translation unit.
//
// CTP_HOST_FUN alone is not enough. Under clang-CUDA it nearly is -- wrong-
// side calls are diagnosed lazily, so an unused host function with a
// device-invalid body survives -- but SYCL has no deferred diagnostics and
// rejects it outright. The GPU path uses gpu::Future and never this.
#if CTP_IS_HOST
template <typename TaskT, typename AllocT>
CTP_HOST_FUN ctp::ipc::FullPtr<typename Future<TaskT, AllocT>::FutureT>
Future<TaskT, AllocT>::GetFutureShm() const {
  // The routing FutureShm is embedded in the task's RunContext (run_ctx_->route_);
  // wrap it in a FullPtr with a null allocator. Requires an active RunContext.
  TaskT* t = TaskRaw();
  if (t == nullptr) {
    return ctp::ipc::FullPtr<FutureT>();
  }
  return ctp::ipc::FullPtr<FutureT>(t->RunCtxPtr());
}
#endif  // CTP_IS_HOST

// ----------------------------------------------------------------
// IsComplete variants
// ----------------------------------------------------------------

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::IsComplete() const {
  if (FutureShmIsNull()) {
    return false;
  }
#if CTP_IS_GPU
  return IsCompleteGpu2Gpu();
#else
  auto future_shm = GetFutureShm();
  if (future_shm.IsNull()) {
    return false;
  }
  if (future_shm->origin_ == ClientOrigin::kClientGpu2Cpu) {
    return IsCompleteGpu2Cpu();
  }
  return IsCompleteCpu2Cpu();
#endif
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::IsCompleteCpu2Cpu() const {
  // CPU/host completion lives on the task (per-process), not RunContext::flags_.
  TaskT *task = TaskRaw();
  return task != nullptr && task->IsComplete();
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::IsCompleteGpu2Cpu() const {
  // Producer-only gpu2cpu: the CPU GPU-worker marks the task complete
  // (task->fut_.is_complete_) once it has written the outputs back to the
  // device; the host waiter polls that, not a separate flag.
  TaskT *t = TaskRaw();
  return t != nullptr && t->IsComplete();
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::IsCompleteCpu2Gpu() const {
  // The Task is its own completion record now (task->fut_.is_complete_); for the
  // Cpu2Gpu path the task lives in host-readable pinned/UVM memory, so read its
  // flag directly. (This path is vestigial under the producer-only GPU model and
  // is reworked with the rest of the Future completion machinery in phase 3.)
  TaskT *t = TaskRaw();
  return t != nullptr && t->IsComplete();
}

#if CTP_IS_GPU_COMPILER
template <typename TaskT, typename AllocT>
CTP_GPU_FUN bool Future<TaskT, AllocT>::IsCompleteGpu2Gpu() const {
  // Vestigial: the regular Future is host-only under the producer-only GPU
  // model (device code uses gpu::Future). RunContext (and its routing state)
  // does not exist on device, so there is nothing to poll here.
  return false;
}
#endif

// ----------------------------------------------------------------
// Wait dispatcher
// ----------------------------------------------------------------

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::Wait(float max_sec,
                                                 bool reuse_task) {
#if CTP_IS_GPU
  return WaitGpu2Gpu(max_sec, reuse_task);
#else
  if (task_ptr_.IsNull() || FutureShmIsNull()) {
    return true;
  }
  // Fire-and-forget: return immediately without waiting.
  if (task_ptr_->task_flags_.Any(TASK_FIRE_AND_FORGET)) {
    TaskSetNull();
    FutureShmSetNull();
    return true;
  }

  // Non-blocking poll (max_sec == 0): check FUTURE_COMPLETE without
  // entering the recv path. If the task is still in flight, return
  // false immediately so the caller can do other work. If it IS
  // complete, fall through; the underlying recv will see the flag and
  // deserialize without blocking.
  if (max_sec == 0.0f) {
    // IsComplete() dispatches by origin (CPU → Task::is_complete_, GPU → flags_).
    if (!IsComplete()) {
      return false;
    }
    // Complete -> fall through to normal wait path (cheap; flag is set).
  }

  bool is_runtime = CLIO_RUNTIME_MANAGER->IsRuntime();

  // Resolve the task's RunContext (routing state) for non-GPU paths
  ctp::ipc::FullPtr<FutureT> future_full = GetFutureShm();
  if (future_full.IsNull()) {
    HLOG(kError, "Future::Wait: GetFutureShm returned null");
    return false;
  }

  if (is_runtime) {
    return WaitCpu2Cpu(max_sec, reuse_task);
  }

  // Client path: detect GPU-originated futures
  if (future_full->origin_ == ClientOrigin::kClientGpu2Cpu) {
    return WaitGpu2Cpu(max_sec, reuse_task);
  }
  return WaitCpu2Cpu(max_sec, reuse_task);
#endif
}

// ----------------------------------------------------------------
// GPU Wait paths (CTP_GPU_FUN)
// ----------------------------------------------------------------

#if CTP_IS_GPU_COMPILER
template <typename TaskT, typename AllocT>
CTP_GPU_FUN bool Future<TaskT, AllocT>::WaitGpu2Gpu(float max_sec,
                                                      bool reuse_task) {
  // clio::run::Future should not be used for GPU-to-GPU paths.
  // Use gpu::Future::WaitGpu2Gpu instead.
  (void)max_sec; (void)reuse_task;
  return true;
}
#endif

// ----------------------------------------------------------------
// Host Wait paths (CTP_HOST_FUN)
// ----------------------------------------------------------------

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::WaitCpu2Gpu(float max_sec,
                                                       bool reuse_task) {
  // CPU->GPU transport was deleted with the GPU runtime concept; only the
  // signature is kept so existing dispatch tables compile. Producer-only
  // model never lands here at runtime.
  (void)max_sec; (void)reuse_task;
  return true;
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::WaitCpu2Cpu(float max_sec,
                                                       bool reuse_task) {
  bool is_runtime = CLIO_RUNTIME_MANAGER->IsRuntime();
  if (is_runtime) {
    // Runtime self-send: poll FUTURE_COMPLETE in SHM
    ctp::ipc::FullPtr<RunContext> future_full = GetFutureShm();
    if (future_full.IsNull()) return false;
    bool ok = IpcCpu2Self::RecvOut(*this, max_sec, future_full);
    if (!ok) return false;
  } else {
    // Client: SHM or ZMQ recv path
    if (!CLIO_CPU_IPC->Recv(*this, max_sec)) {
      task_ptr_->SetReturnCode(static_cast<u32>(-1));
      return false;
    }
  }
  if (reuse_task) TaskSetNull();
  Destroy(true);
  return true;
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN bool Future<TaskT, AllocT>::WaitGpu2Cpu(float max_sec,
                                                       bool reuse_task) {
#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM
  // Host-side polling path (test harness): polls clio::run::FutureShm with
  // system-scope atomics. The GPU kernel uses IpcGpu2Cpu::RecvOut
  // (device-side) which polls gpu::FutureShm instead.
  ctp::ipc::FullPtr<RunContext> future_full = GetFutureShm();
  if (future_full.IsNull()) {
    HLOG(kError, "Future::WaitGpu2Cpu: GetFutureShm returned null");
    return false;
  }
  ctp::abitfield32_t &flags = future_full->gpu_flags_;
  auto start = std::chrono::steady_clock::now();
  while (!flags.AnySystem(RunContext::FUTURE_COMPLETE)) {
    CTP_THREAD_MODEL->Yield();
    if (max_sec > 0) {
      float elapsed = std::chrono::duration<float>(
                          std::chrono::steady_clock::now() - start)
                          .count();
      if (elapsed >= max_sec) {
        task_ptr_->SetReturnCode(static_cast<u32>(-3));
        return false;
      }
    }
  }

  // NOTE: the legacy GPU->CPU output ring-buffer deserialization read from the
  // FutureShm's inline copy_space, which has been removed (the MPSC SHM
  // transport carries output bytes over the named server instead). This
  // host-side polling path is part of the deleted GPU-runtime concept and is
  // retained only for compilation; output deserialization is a no-op here.

  if (reuse_task) TaskSetNull();
  Destroy(true);
  return true;
#else
  (void)max_sec; (void)reuse_task;
  return true;
#endif
}

// ----------------------------------------------------------------
// Shared helpers (CTP_HOST_FUN)
// ----------------------------------------------------------------

template <typename TaskT, typename AllocT>
CTP_HOST_FUN void Future<TaskT, AllocT>::Destroy(bool post_wait) {
  if (post_wait && !task_ptr_.IsNull()) {
    task_ptr_->PostWait();
  }
  consumed_ = true;
}

// ----------------------------------------------------------------
// WaitPoll / WaitRecv (GPU-only, stubs on host)
// ----------------------------------------------------------------

template <typename TaskT, typename AllocT>
CTP_HOST_FUN void Future<TaskT, AllocT>::WaitPoll(float max_sec,
                                                     bool reuse_task) {
  (void)max_sec; (void)reuse_task;
#if CTP_IS_GPU
  if (threadIdx.x != 0) return;
  auto fshm_full = GetFutureShm();
  if (fshm_full.IsNull()) return;
  auto *fshm = fshm_full.ptr_;

  // Spin-wait on FUTURE_COMPLETE (device-scope atomics)
  while (!fshm->gpu_flags_.AnyDevice(RunContext::FUTURE_COMPLETE)) {
    CTP_THREAD_MODEL->Yield();
  }
  ctp::ipc::threadfence();
#endif
}

template <typename TaskT, typename AllocT>
CTP_HOST_FUN void Future<TaskT, AllocT>::WaitRecv(float max_sec,
                                                     bool reuse_task) {
  (void)max_sec; (void)reuse_task;
#if CTP_IS_GPU
  if (threadIdx.x != 0) return;
  auto fshm_full = GetFutureShm();
  if (fshm_full.IsNull()) return;
  auto *fshm = fshm_full.ptr_;

  // NOTE: the inline copy_space output buffer was removed from FutureShm; the
  // device-side output deserialization that read from it is no longer
  // applicable on clio::run::Future (gpu::Future handles the real GPU path).
  // Retained only for compilation; reading output is a no-op here.
  (void)fshm;

  // Cleanup
  Destroy(true);
  if (reuse_task) {
    TaskSetNull();
  }
#endif
}

// gpu::Future is fully defined inline in clio/gpu/future.h after the
// producer-only redesign — no out-of-line method implementations needed.
// gpu::Future::Wait() is defined in clio/ipc/ipc_gpu2cpu_impl.h
// alongside IpcGpu2Cpu::SendIn.

}  // namespace clio::run

// Template implementations for transport classes (need full IpcManager definition)
#include "clio_runtime/ipc/ipc_cpu2cpu_impl.h"
#include "clio_runtime/ipc/ipc_cpu2cpu_zmq_impl.h"

#endif  // CLIO_RUNTIME_INCLUDE_MANAGERS_IPC_MANAGER_H_