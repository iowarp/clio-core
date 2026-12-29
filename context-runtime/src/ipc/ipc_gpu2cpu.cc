/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#include <algorithm>
#include <chrono>
#include <atomic>
#include <unordered_map>
#include <vector>
#include "clio_runtime/cycle_counter.h"
#include "clio_runtime/evlat.h"
#include <exception>
#include <mutex>
#include <thread>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include "clio_runtime/ipc/ipc_gpu2cpu.h"
#include "clio_runtime/gpu/gpu_device_ring.h"

// Diagnostics live OUTSIDE the GPU platform guard: clio_evlat_add is
// called from CPU-only code too (bdev DirectRead, the CTE get path), and
// guarding the DEFINITION made every CPU-only build fail to link
// ("undefined reference to clio_evlat_add" in the deps-cpu CI images).
namespace clio::run {
// ---------------------------------------------------------------------------
// Lifecycle event log for the per-slot scratch race (issue #961).
//
// A tiny always-on ring of {seq, tid, kind, slot, aux} records, dumped from a
// chained std::terminate handler -- so when "null RunContext" throws anywhere,
// the last events for every slot print without instrumenting task.h. Lock-free
// via a relaxed atomic index; recording costs ~2 atomics per event on a path
// that already does synchronous CUDA copies.
// ---------------------------------------------------------------------------
namespace {
struct EvRec {
  unsigned long long seq;
  unsigned long long slot;   // device task address
  unsigned long long aux;    // task_id unique / rc
  unsigned long long tsc;    // clio::run::CycleNow(): a plain instruction, NOT a clock
                             // call -- steady_clock in this hot path shifted
                             // timing enough to hang the runtime (lost-wake).
  unsigned int tid;          // worker id (or 0xFFFF for unknown)
  char kind;                 // S=stage C=beginctx P=pod-writeback F=flip
};
constexpr unsigned kEvCap = 4096;
EvRec g_ev[kEvCap];
std::atomic<unsigned long long> g_ev_seq{0};

void EvPush(char kind, unsigned tid, unsigned long long slot,
            unsigned long long aux) {
  const unsigned long long n =
      g_ev_seq.fetch_add(1, std::memory_order_relaxed);
  EvRec &r = g_ev[n % kEvCap];
  r.tsc = clio::run::CycleNow();
  r.seq = n; r.slot = slot; r.aux = aux; r.tid = tid; r.kind = kind;
}

// Cross-module duration channels: CTE handlers and the bdev transport call
// clio_evlat_add with rdtsc deltas; the atexit report prints avg/max. Wall
// across coroutine suspends is deliberate -- waits are what we are hunting.
struct EvChan {
  std::atomic<unsigned long long> sum{0}, cnt{0}, mx{0};
  /** Log-scale histogram in microseconds: <10 <20 <50 <100 <200 <500 <1ms
   *  <2ms <5ms <10ms <20ms <50ms >=50ms. A mean says nothing about whether a
   *  channel is uniformly slow or fast with rare stalls. */
  static constexpr int kBuckets = 13;
  std::atomic<unsigned long long> hist[kBuckets]{};
};
constexpr double kEvBucketUs[EvChan::kBuckets - 1] = {
    10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000};
// 10, not 8: channels 8-9 measure REORGANIZATION AGAINST THE DATA PATH.
// A tier migration holds the blob's write token while it reads the whole
// blob into a host buffer, frees the old placement and writes the new one --
// and GetBlobImpl's torn-layout guard makes a concurrent reader WAIT on that
// token. So a prefetcher promoting a page that is about to be demanded can
// convert its own hint into a synchronous stall on that very page, which is
// invisible in every counter either side of the boundary. These two make it
// visible: reorg_stall is what the demand path lost, reorg_move is what the
// migration cost.
// 10-11: rtt_remote is SendIn -> RecvOutCompleteOriginTask on the origin
// (the whole remote round trip); evq_wait is a subtask's completion event
// sitting in the parent's event queue before the parent's worker pops it.
// 12-14: the remote-owner put on the origin -- bounce copy, client send
// call, await of the owner's reply.
// 15-16: inside ctp::DeviceAwareMemcpy (SYCL): the two pointer-type
// queries, and the copy itself.
// 17-18: from SYCL event profiling on the copy helpers' queues -- how long
// the copy waited on the device before starting, and how long it ran.
// 19-30: rtt_remote split into per-stage spans on the node that runs each
// stage -- see clio_runtime/evlat.h for the map.
// 34-60: the clio-fs create / unlink / size-advance stages (same header).
// 61-76: the clio-fs file read / write data path (same header).
// 77-79: the FUSE adapter's sequential read-ahead (same header).
// 80-82: the stages of one native DAOS bdev block I/O (same header).
constexpr int kNumEvChan = 89;
EvChan g_chan[kNumEvChan];
const char *g_chan_name[] = {"multi_total", "multi_await", "get_total",
                              "bdev_h2d",   "read_await",  "get_meta",
                              "bdev_read",  "direct_read",
                              "reorg_stall", "reorg_move",
                              "rtt_remote", "evq_wait",
                              "pput_bounce", "pput_send", "pput_await",
                              "dam_ptrq", "dam_copy",
                              "cp_queue", "cp_xfer",
                              "o_netq", "o_send",
                              "r_read", "r_recvin", "r_lane", "r_exec",
                              "r_netq", "r_send", "r_resid",
                              "o_read", "o_recvout", "peer_poll",
                              "c_e2e", "o_res_loc", "o_res_rem",
                              "fs_cr_total", "fs_cr_parent", "fs_cr_lookup",
                              "fs_cr_mint", "fs_cr_inode", "fs_cr_row",
                              "fs_cr_open",
                              "fs_row_exec", "fs_row_load", "fs_row_wait",
                              "fs_row_journal", "fs_row_blob", "fs_row_push",
                              "fs_row_holders", "fs_row_split",
                              "fs_ino_exec", "fs_ino_store", "fs_ino_mirror",
                              "fs_op_flush",
                              "fs_un_total", "fs_un_parent", "fs_un_row",
                              "fs_un_nlink",
                              "fs_sz_total", "fs_sz_home", "fs_sz_stream",
                              "fs_sz_flush",
                              "rd_total", "rd_size", "rd_page", "rd_pages",
                              "rd_bytes", "wr_total", "wr_page",
                              "gb_local", "gb_fwd", "pb_fwd", "gb_tok",
                              "pb_exec", "pb_tok", "pb_drain", "pb_alloc",
                              "pb_bdev",
                              "ra_hit", "ra_wait", "ra_miss",
                              "daos_q", "daos_io", "daos_done",
                              "wb_sync_loc", "wb_sync_all", "wb_sync_core",
                              "wtc_land", "wtc_note", "wtc_home"};
// A name for every channel: a missing initializer would be a null %s.
static_assert(sizeof(g_chan_name) / sizeof(g_chan_name[0]) == kNumEvChan,
              "g_chan_name must name every channel");
static_assert(kNumEvChan == clio::run::evlat::kNumChan,
              "kNumEvChan must match clio::run::evlat::kNumChan");

// TSC rate. The report used to assume a 3 GHz TSC (2995 cycles/us); on a
// 2.2 GHz part every printed microsecond was 27% short. Measured once at
// startup under CLIO_EVLAT (CalibrateTsc), 2995 otherwise (nothing reports).
double g_cyc_per_us = 2995.0;
unsigned long long g_tsc0 = 0;  // cycle stamp at calibration (busy windows)
void CalibrateTsc() {
  const auto w0 = std::chrono::steady_clock::now();
  const unsigned long long c0 = clio::run::CycleNow();
  while (std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(20)) {
  }
  const auto w1 = std::chrono::steady_clock::now();
  const unsigned long long c1 = clio::run::CycleNow();
  const double us =
      std::chrono::duration<double, std::micro>(w1 - w0).count();
  if (us > 0 && c1 > c0) g_cyc_per_us = static_cast<double>(c1 - c0) / us;
  g_tsc0 = c1;
}

// Busy time per ~1 s window for the single threads on the cross-node path
// (evlat.h Busy). A thread that is ~100% busy in its loaded windows is a
// serialization point no matter what its per-op latency says.
constexpr int kBusyWindows = 4096;
std::atomic<unsigned long long> g_busy_cyc[2][kBusyWindows];
std::atomic<unsigned long long> g_busy_ops[2][kBusyWindows];
const char *g_busy_name[2] = {"peer_recv", "net_send"};
std::terminate_handler g_prev_term = nullptr;
void EvDumpOnTerminate() {
  const unsigned long long end = g_ev_seq.load();
  const unsigned long long begin = end > 256 ? end - 256 : 0;
  fprintf(stderr, "==== gpu2cpu evlog (last %llu events) ====\n", end - begin);
  for (unsigned long long n = begin; n < end; ++n) {
    const EvRec &r = g_ev[n % kEvCap];
    if (r.seq != n) continue;   // overwritten mid-dump
    fprintf(stderr, "  #%llu w%u %c slot=%llx aux=%llu\n",
            r.seq, r.tid, r.kind, r.slot, r.aux);
  }
  fprintf(stderr, "==== end evlog ====\n");
  if (g_prev_term) g_prev_term();
  abort();
}
/**
 * Phase report over the ring: per slot, S->C (staging), C->P (route +
 * handler + storage read), P->F (completion copies). Cycles at ~TSC rate;
 * ratios are what matter. atexit only, and only under CLIO_EVLAT.
 */
void EvLatencyReport() {
  const unsigned long long end = g_ev_seq.load();
  const unsigned long long begin = end > kEvCap ? end - kEvCap : 0;
  struct Open { unsigned long long s = 0, c = 0, p = 0; };
  std::unordered_map<unsigned long long, Open> open;
  std::vector<double> sc, cp, pf;
  for (unsigned long long n = begin; n < end; ++n) {
    const EvRec &r = g_ev[n % kEvCap];
    if (r.seq != n) continue;
    Open &o = open[r.slot];
    switch (r.kind) {
      case 'S': o.s = r.tsc; break;
      case 'C': o.c = r.tsc; break;
      case 'P': o.p = r.tsc; break;
      case 'F':
        if (o.s && o.c && o.p && o.p > o.c && o.c > o.s && r.tsc > o.p) {
          sc.push_back((double) (o.c - o.s));
          cp.push_back((double) (o.p - o.c));
          pf.push_back((double) (r.tsc - o.p));
        }
        o = Open{};
        break;
      default: break;
    }
  }
  auto rep = [](const char *name, std::vector<double> &v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    const double us = 1.0 / g_cyc_per_us;
    fprintf(stderr, "clio-evlat %-4s n=%zu p50=%.0fus p90=%.0fus p99=%.0fus\n",
            name, v.size(), v[v.size() / 2] * us,
            v[(size_t) (v.size() * 0.9)] * us,
            v[(size_t) (v.size() * 0.99)] * us);
  };
  rep("S-C", sc);
  rep("C-P", cp);
  rep("P-F", pf);
}

}  // namespace

extern "C" void clio_evlat_add(int which, unsigned long long cycles) {
  if (which < 0 || which >= kNumEvChan) return;
  g_chan[which].sum.fetch_add(cycles, std::memory_order_relaxed);
  g_chan[which].cnt.fetch_add(1, std::memory_order_relaxed);
  unsigned long long m = g_chan[which].mx.load(std::memory_order_relaxed);
  while (cycles > m &&
         !g_chan[which].mx.compare_exchange_weak(m, cycles)) {
  }
  const double us = static_cast<double>(cycles) / g_cyc_per_us;
  int b = 0;
  while (b < EvChan::kBuckets - 1 && us >= kEvBucketUs[b]) ++b;
  g_chan[which].hist[b].fetch_add(1, std::memory_order_relaxed);
}

extern "C" void clio_evlat_busy(int which, unsigned long long start,
                                unsigned long long end) {
  if (which < 0 || which >= 2 || g_tsc0 == 0 || start < g_tsc0 || end <= start) {
    return;
  }
  const unsigned long long win = static_cast<unsigned long long>(
      static_cast<double>(start - g_tsc0) / (g_cyc_per_us * 1e6));
  if (win >= static_cast<unsigned long long>(kBusyWindows)) return;
  g_busy_cyc[which][win].fetch_add(end - start, std::memory_order_relaxed);
  g_busy_ops[which][win].fetch_add(1, std::memory_order_relaxed);
}

extern "C" double clio_evlat_cycles_per_us() { return g_cyc_per_us; }

/**
 * Record a plain number on a latency channel, scaled so the report's
 * microsecond figures for that channel read as the number itself (avg = mean,
 * max = largest), e.g. a fan-out per operation.
 * @param which channel index
 * @param n the number to record
 */
namespace {
/** Remote sends by pool major (below kOpMajors) and method (below
 *  kOpMethods); zero-initialized (static storage). */
constexpr unsigned kOpMajors = 1024;
constexpr unsigned kOpMethods = 128;
std::atomic<unsigned long long> g_remote_ops[kOpMajors * kOpMethods];
}  // namespace

extern "C" void clio_evlat_remote_op(unsigned major, unsigned method) {
  if (major < kOpMajors && method < kOpMethods) {
    g_remote_ops[major * kOpMethods + method].fetch_add(
        1, std::memory_order_relaxed);
  }
}

extern "C" void clio_evlat_count(int which, unsigned long long n) {
  clio_evlat_add(which, static_cast<unsigned long long>(
                            static_cast<double>(n) * g_cyc_per_us + 0.5));
}

namespace {

/** Per busy kind: the loaded windows (ops >= 10% of the busiest window's)
 *  and their mean / max busy fraction. */
void EvBusyReport() {
  const double win_cyc = g_cyc_per_us * 1e6;
  for (int k = 0; k < 2; ++k) {
    unsigned long long max_ops = 0;
    for (int w = 0; w < kBusyWindows; ++w) {
      max_ops = std::max(max_ops, g_busy_ops[k][w].load());
    }
    if (max_ops == 0) continue;
    int n = 0;
    double sum = 0, mx = 0;
    unsigned long long ops = 0;
    for (int w = 0; w < kBusyWindows; ++w) {
      const unsigned long long o = g_busy_ops[k][w].load();
      if (o * 10 < max_ops) continue;
      const double f = static_cast<double>(g_busy_cyc[k][w].load()) / win_cyc;
      ++n;
      sum += f;
      mx = std::max(mx, f);
      ops += o;
    }
    fprintf(stderr,
            "clio-evbusy %-9s loaded_windows=%d (1s) busy_avg=%.0f%% "
            "busy_max=%.0f%% ops/s=%.0f\n",
            g_busy_name[k], n, n ? 100.0 * sum / n : 0.0, 100.0 * mx,
            n ? static_cast<double>(ops) / n : 0.0);
  }
}

}  // namespace

namespace {

void EvChanReport() {
  const double us = 1.0 / g_cyc_per_us;
  fprintf(stderr, "clio-evchan tsc=%.1f cycles/us\n", g_cyc_per_us);
  for (int i = 0; i < kNumEvChan; ++i) {
    const unsigned long long c = g_chan[i].cnt.load();
    if (c == 0) continue;
    fprintf(stderr, "clio-evchan %-12s n=%llu avg=%.0fus max=%.0fus\n",
            g_chan_name[i], c, (double) g_chan[i].sum.load() * us / (double) c,
            (double) g_chan[i].mx.load() * us);
    fprintf(stderr, "clio-evhist %-12s", g_chan_name[i]);
    for (int b = 0; b < EvChan::kBuckets; ++b) {
      fprintf(stderr, " %llu", g_chan[i].hist[b].load());
    }
    fprintf(stderr, "  (<10us <20 <50 <100 <200 <500 <1ms <2 <5 <10 <20 <50 >=50ms)\n");
  }
  for (unsigned i = 0; i < kOpMajors * kOpMethods; ++i) {
    const unsigned long long n = g_remote_ops[i].load();
    if (n == 0) continue;
    fprintf(stderr, "clio-evremote pool=%u method=%u n=%llu\n",
            i / kOpMethods, i % kOpMethods, n);
  }
}

// On-demand dump for HANGS: kill -USR1 <pid> prints the last ring events
// and per-slot latency report without killing the process. fprintf in a
// signal handler is not strictly async-signal-safe; acceptable for a
// diagnosis tool that only ever runs on an already-wedged process.
#ifdef SIGUSR1
void EvDumpOnSignal(int) {
  const unsigned long long end = g_ev_seq.load();
  const unsigned long long begin = end > 256 ? end - 256 : 0;
  fprintf(stderr, "==== gpu2cpu evlog (SIGUSR1, last %llu of %llu) ====\n",
          end - begin, end);
  for (unsigned long long n = begin; n < end; ++n) {
    const EvRec &r = g_ev[n % kEvCap];
    if (r.seq != n) continue;
    fprintf(stderr, "  #%llu w%u %c slot=%llx aux=%llu\n", r.seq, r.tid,
            r.kind, r.slot, r.aux);
  }
  fprintf(stderr, "==== end evlog ====\n");
  // Under CLIO_EVLAT also the channel report so far: a process that is
  // killed rather than exited (a FUSE adapter at job teardown) never runs
  // the atexit report.
  if (std::getenv("CLIO_EVLAT") != nullptr) EvChanReport();
  fflush(stderr);
}
#endif

/**
 * CLIO_EVLAT_PERIOD_S=N: print the channel report (totals so far) every N
 * seconds. For a daemon, whose workers take SIGUSR1 as their wake-up and
 * which a harness kills before the atexit report.
 */
void StartPeriodicReport() {
  const char *e = std::getenv("CLIO_EVLAT_PERIOD_S");
  const int period = e != nullptr ? std::atoi(e) : 0;
  if (period <= 0) return;
  std::thread([period] {
    while (true) {
      std::this_thread::sleep_for(std::chrono::seconds(period));
      fprintf(stderr, "clio-evtime %lld\n",
              static_cast<long long>(std::time(nullptr)));
      EvChanReport();
      fflush(stderr);
    }
  }).detach();
}

struct EvInit {
  EvInit() {
    g_prev_term = std::set_terminate(EvDumpOnTerminate);
#ifdef SIGUSR1
    // kill -USR1 dump; POSIX only. Windows keeps the terminate/atexit paths.
    signal(SIGUSR1, EvDumpOnSignal);
#endif
    if (std::getenv("CLIO_EVLAT") != nullptr) {
      CalibrateTsc();
      StartPeriodicReport();
      std::atexit(EvChanReport);
      std::atexit(EvBusyReport);
    }
    if (std::getenv("CLIO_EVLAT") != nullptr) {
      std::atexit(EvLatencyReport);
    }
  }
} g_ev_init;
}  // namespace
}  // namespace clio::run

#if CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL

#include "clio_ctp/util/gpu_api.h"
#include "clio_runtime/gpu/future.h"
#include "clio_runtime/gpu/gpu_ipc_manager.h"
#include "clio_runtime/gpu/submit_probe.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/singletons.h"
#include "clio_runtime/worker.h"

namespace clio::run {

/**
 * RecvIn (producer-only gpu2cpu pop): pop one gpu::Future<Task> off `gpu_lane`,
 * D2H-copy the gpu::FutureShm + POD task out of device memory when the kernel
 * allocated in kDeviceMem (the CPU cannot dereference device pointers), wrap the
 * host-resident task in a clio::run::Future<Task>, stash the original device
 * pointers + size on the chi FutureShm (so SendOut can H2D-copy the mutated POD
 * back and flip FUTURE_COMPLETE), then route it. Moved here from the worker so
 * the worker never deserializes tasks/futures. Runs on the worker thread.
 */


bool IpcGpu2Cpu::RecvIn(IpcManager *ipc, GpuTaskLane *gpu_lane, Worker *worker) {
  gpu::Future<Task> gpu_future;
  // Device-ring path: the queue lives on the GPU, so there is nothing to Pop
  // from -- the mirror hands back one submission from its batched drain. The
  // entry carries exactly what the legacy queue entry did (raw task address,
  // its backend's AllocatorId, and the POD size), so everything below this
  // point is untouched by which transport delivered it.
  auto *gpu_ipc = ipc->GetGpuIpcManager();
  bool from_ring = false;
  if (gpu_ipc != nullptr) {
    GpuRingEntry e;
    if (gpu_ipc->RingNext(0, &e)) {
      ctp::ipc::FullPtr<Task> fp;
      fp.shm_.alloc_id_ = ctp::ipc::AllocatorId{e.alloc_major, e.alloc_minor};
      fp.shm_.off_ = e.task_addr;
      fp.ptr_ = reinterpret_cast<Task *>(e.task_addr);
      gpu_future = gpu::Future<Task>(fp, e.task_size);
      from_ring = true;
    }
  }
  if (!from_ring && !gpu_lane->Pop(gpu_future)) {
    return false;
  }
  // Sample the clock the instant the Pop succeeds — before any decoding — so the
  // cross-domain poll latency (device push -> CPU observes) is not inflated by
  // this function's own prologue.
  auto &probe = gpu::SubmitProbe::Get();
  const unsigned long long t_pop = probe.On() ? gpu::SubmitProbe::NowNs() : 0;
  const u32 worker_id = worker->GetId();
  HLOG(kDebug, "IpcGpu2Cpu::RecvIn: worker {} popped task from gpu2cpu queue",
       worker_id);

  worker->SetCurrentTask(clio::run::shared_ptr<Task>());

  ctp::ipc::ShmPtr<Task> task_shmptr = gpu_future.GetTaskPtr().shm_;
  if (task_shmptr.IsNull()) {
    HLOG(kError, "IpcGpu2Cpu::RecvIn: worker {} null task ShmPtr in queue entry",
         worker_id);
    return true;
  }

  void *gpu_task_raw = reinterpret_cast<void *>(task_shmptr.off_.load());
  if (!gpu_task_raw) {
    HLOG(kError, "IpcGpu2Cpu::RecvIn: worker {} null task off_ in queue entry",
         worker_id);
    return true;
  }

  // Detect whether the Task struct sits in pure device memory (host cannot
  // dereference it). ctp::IsDevicePointer returns false on host builds.
  bool task_on_device = ctp::IsDevicePointer(gpu_task_raw);

  // The self-contained Task carries its POD size in fut_.task_size_; the kernel
  // cached it in the queue entry so we know the copy size without reading the
  // task first.
  u32 task_pod_size = gpu_future.GetTaskSize();
  if (task_pod_size == 0) {
    HLOG(kError,
         "IpcGpu2Cpu::RecvIn: worker {} queue task_size_=0 — kernel did not "
         "stamp fut_.task_size_ before Send",
         worker_id);
    return true;
  }

  // Host-resident copy of the device task, allocated PER TASK.
  //
  // A shared buffer cannot work here. The copy is wrapped NON-OWNING and
  // handed to a COROUTINE, which parks at its first await (a PutBlob waiting
  // on bdev I/O). The worker then services the next GPU task, so any buffer
  // shared between them is overwritten while the parked coroutine is still
  // executing out of it. A thread_local buffer limited device work to ONE
  // task in flight per worker; a thread_local RING merely moved the limit to
  // its depth (and a depth large enough for 128 blocks x 4 pages blew the
  // thread's TLS and segfaulted).
  //
  // Allocating per CALL fixes the aliasing but creates an ownership problem:
  // nothing can say when the copy is dead. Freeing it in SendOut looks right
  // and is not -- SendOut is NOT the last reference, and doing so aborted with
  // "RunFuture: null RunContext" as soon as slots were reused concurrently.
  //
  // Keying on the DEVICE task address solves both. Distinct slots get distinct
  // buffers, so nothing aliases; and a slot is only re-submitted after its
  // previous completion has been observed by the kernel, so reusing its buffer
  // is safe by the same invariant the producer already relies on. Nothing is
  // freed, and the total is bounded by the task slots the client allocated.
  //
  // The buffer is sized to the TASK, not to a fixed constant. It used to be a
  // flat 4096 bytes, which silently rejected any task bigger than that -- the
  // batched paging tasks (PodMultiPutBlob and friends, ~5.4 KB with 64 records)
  // were dropped here with only a log line, so the kernel waited forever on a
  // completion that was never going to come. Sizing per slot also stops the
  // scalar slots, which need a few hundred bytes, from pinning 4 KB each.
  //
  // kTaskScratchMax is a sanity bound, not a working limit: a task_size_ past
  // it means the stamp is garbage, and copying that many bytes out of device
  // memory would be the actual bug.
  static constexpr size_t kTaskScratchMax = 1 << 20;  // 1 MB
  if (task_pod_size > kTaskScratchMax) {
    HLOG(kError,
         "IpcGpu2Cpu::RecvIn: worker {} task_pod_size {} exceeds max {}",
         worker_id, task_pod_size, kTaskScratchMax);
    return true;
  }
  struct TaskScratch {
    char *buf = nullptr;
    size_t bytes = 0;
  };
  thread_local std::unordered_map<const void *, TaskScratch>
      task_scratch_by_slot;
  TaskScratch &scratch = task_scratch_by_slot[gpu_task_raw];
  // A slot always submits the same task type, so this grows at most once.
  if (scratch.buf != nullptr && scratch.bytes < task_pod_size) {
    // Deliberately not freed: another in-flight coroutine may still be running
    // out of the old buffer (see the ownership note above). Slots are bounded,
    // and this can only happen once per slot.
    scratch.buf = nullptr;
  }
  const size_t kTaskScratchBytes = (task_pod_size > 4096)
                                       ? static_cast<size_t>(task_pod_size)
                                       : 4096;
  char *&slot_buf = scratch.buf;
  if (slot_buf == nullptr) {
    scratch.bytes = kTaskScratchBytes;
    // PINNED, not new[]. cudaMemcpyAsync from PAGEABLE host memory is
    // effectively synchronous -- the driver stages it through an internal
    // pinned buffer -- so SendOut's "async" completion copies degenerated to
    // synchronous ones and measured no faster than the stream-synchronising
    // path they replaced (read 785 -> 744 MB/s, i.e. slightly worse for the
    // extra bookkeeping). Pinning the staging buffer is the prerequisite that
    // makes the async completion path actually asynchronous. These buffers
    // are per device-task-slot and long-lived, so the pinning cost is paid
    // once per slot, not per task.
#if CTP_ENABLE_CUDA || CTP_ENABLE_SYCL
    // Slot scratch must be PINNED (pageable makes every completion copy an
    // internally staged synchronous one -- measured as the difference
    // between a working and a crawling MoE fault pipeline) and must NOT be
    // allocated with cudaHostAlloc here: this code runs on the fault-service
    // path while a faulting kernel is resident, and cudaHostAlloc takes the
    // CUDA context WRITE lock -- the session's recurring deadlock triangle.
    //
    // So the scratch comes from a pinned POOL allocated once, lazily, in
    // 64 MB slabs. The slab allocation itself still calls cudaHostAlloc, but
    // only when the pool is exhausted; the pool is sized so that happens at
    // startup (first slot discoveries) and effectively never mid-decode.
    // Slabs are never freed; slot scratch was already immortal by design.
    struct PinnedPool {
      char *cur = nullptr;
      size_t left = 0;
      char *take(size_t n) {
        n = (n + 255) & ~size_t(255);
        if (n > left) {
          const size_t slab = n > (64u << 20) ? n : (64u << 20);
          void *p = nullptr;
#if CTP_ENABLE_CUDA
          if (cudaHostAlloc(&p, slab, cudaHostAllocDefault) != cudaSuccess) {
            return nullptr;
          }
#else
          // SYCL: USM host memory. The GPU writes task PODs and completion
          // flags into this scratch through the ring stream; heap memory
          // there is a pageable userptr the driver can lose under THP
          // collapse (the host-address NotPresent faults at 64 nodes).
          try {
            p = ctp::GpuApi::MallocHost<char>(slab);
          } catch (const sycl::exception &) {
            p = nullptr;
          }
          if (p == nullptr) {
            return nullptr;
          }
#endif
          cur = static_cast<char *>(p);
          left = slab;
        }
        char *r = cur;
        cur += n;
        left -= n;
        return r;
      }
    };
    static thread_local PinnedPool pool;
    char *pooled = pool.take(kTaskScratchBytes);
    if (pooled != nullptr) {
      slot_buf = pooled;
    } else {
      slot_buf = new char[kTaskScratchBytes];
    }
#else
    slot_buf = new char[kTaskScratchBytes];
#endif
  }
  char *task_scratch = slot_buf;

  Task *task_raw = nullptr;
  if (task_on_device) {
    // ENGINE COPY, NOT DeviceAwareMemcpy. This stages the POD out of device
    // memory while the PRODUCER'S KERNEL IS STILL RESIDENT -- it is spinning
    // on the completion flag this task will set. DeviceAwareMemcpy may route
    // a device-to-device-addressable copy through a copy KERNEL, and that
    // kernel cannot be scheduled behind a producer that never exits: the
    // device-memory round trip hung here every time, on 448 bytes, with the
    // GPU at 100% and every worker healthy. A copy engine is not subject to
    // that, so this path names its transport explicitly.
    if (void *rs = gpu_ipc != nullptr ? gpu_ipc->GetRingStream(0) : nullptr) {
      ctp::GpuApi::MemcpyAsync(task_scratch,
                               reinterpret_cast<const char *>(gpu_task_raw),
                               task_pod_size, rs);
      ctp::GpuApi::PollSync(rs);
    } else {
      ctp::DeviceAwareMemcpy(task_scratch, gpu_task_raw, task_pod_size);
    }
    task_raw = reinterpret_cast<Task *>(task_scratch);
  } else {
    task_raw = static_cast<Task *>(gpu_task_raw);
  }
  EvPush('S', worker_id, reinterpret_cast<unsigned long long>(gpu_task_raw),
         task_raw->task_id_.unique_);

  // Signal completion directly on the (possibly device-resident) Task's
  // embedded flag so the kernel poll-loop unblocks on the error paths below.
  // is_complete_ is fut_'s first member (atomic<u32> whose storage is `.x`),
  // so its device address is gpu_task_raw + (offset of fut_.is_complete_.x).
  auto signal_task_complete = [&]() {
    if (task_on_device) {
      size_t off = reinterpret_cast<char *>(&task_raw->fut_.is_complete_.x) -
                   reinterpret_cast<char *>(task_raw);
      u32 one = 1;
      // Engine copy: this unblocks a kernel that may be spinning right now,
      // and a copy KERNEL cannot be scheduled behind it (see SendOut).
      void *rs = gpu_ipc != nullptr ? gpu_ipc->GetRingStream(0) : nullptr;
      if (rs != nullptr) {
        ctp::GpuApi::MemcpyAsync(reinterpret_cast<char *>(gpu_task_raw) + off,
                                 reinterpret_cast<const char *>(&one),
                                 sizeof(u32), rs);
        ctp::GpuApi::PollSync(rs);
      } else {
        ctp::DeviceAwareMemcpy(reinterpret_cast<char *>(gpu_task_raw) + off,
                               &one, sizeof(u32));
      }
    } else {
      task_raw->fut_.is_complete_.store(1);
    }
  };

  PoolId pool_id = task_raw->pool_id_;
  u32 method_id = task_raw->method_;

  // Producer-only reuse fix: for a kPinnedHost / kManagedUvm task the POD is the
  // CLIENT-OWNED slot itself (not the per-pop D2H scratch), and every device
  // Send re-submits that SAME slot as a fresh top-level execution. But the slot
  // still carries run_ctx_ from its PRIOR submission — the runtime never
  // destructs it (we WrapNonOwning below) and the device Send only clears fut_,
  // not run_ctx_. BeginRunContext/EnsureRunCtx deliberately REUSE a non-null
  // run_ctx_, so without this the second submission inherits the first's
  // IsStarted()/IsCoroCompleted() state: the worker drives it as a RESUME of an
  // already-finished coroutine, PutBlob never re-executes, SendOut never fires,
  // and the kernel's WriteWait spins forever (the historical "dataset REUSE
  // hangs / one-round-trip-per-dataset" symptom). Freeing the stale context here
  // makes EnsureRunCtx allocate a clean one — IsStarted() false → StartCoroutine.
  //
  // GUARDED on IsCoroCompleted(): only free the prior context once its coroutine
  // has FINISHED. Under the reuse contract (drain a slot's prior Put before
  // re-firing it) this is always true by the time the re-fire is popped, since
  // the device's WriteWait only unblocks after SendOut — which sets completion as
  // its last write (see SendOut) — so the prior run_ctx_ is idle here. If a caller
  // VIOLATES that contract and re-fires a slot whose prior coroutine is still in
  // flight, freeing it would be a use-after-free of a live coroutine frame; the
  // guard instead leaves the (busy) context alone. That reuse is already undefined
  // (a live buffer + task being overwritten), but we must not turn it into heap
  // corruption. Fresh slots (run_ctx_ null) and the D2H-scratch (kDeviceMem) path
  // are untouched.
  if (!task_on_device && task_raw->RunCtxPtr() != nullptr &&
      task_raw->IsCoroCompleted()) {
    task_raw->ResetRunCtx();
  }

  // task_raw points into a reused worker scratch buffer (or device memory), not
  // a make_shared block — wrap it NON-OWNING so the Future frees nothing.
  Future<Task> future(pool_id, method_id,
                      clio::run::shared_ptr<Task>::WrapNonOwning(task_raw));
  if (future.GetFutureShmPtr().IsNull()) {
    HLOG(kError,
         "IpcGpu2Cpu::RecvIn: worker {} Future construction failed (pool={}, "
         "method={})",
         worker_id, pool_id, method_id);
    signal_task_complete();

    return true;
  }

  auto chi_fshm = future.GetFutureShm();
  chi_fshm->origin_ = ClientOrigin::kClientGpu2Cpu;
  // Hand the probe record to the task itself. Every downstream hop (the
  // coroutine start, SendOut) reaches it through this pointer — no lookup, no
  // lock, and nothing at all for tasks the probe never opened.
  chi_fshm->probe_rec_ = reinterpret_cast<uintptr_t>(probe.Open(
      reinterpret_cast<unsigned long long>(gpu_task_raw), t_pop, worker_id,
      worker->GetIdleIterations(), worker->GetCurrentSleepUs()));
  // Stash the device-side task pointer + size so SendOut can H2D-copy the
  // mutated POD back and flip the task's completion flag (cudaMemcpy when in
  // kDeviceMem). The Task is its own completion record — no gpu::FutureShm.
  chi_fshm->gpu_task_device_ptr_ =
      task_on_device ? reinterpret_cast<uintptr_t>(gpu_task_raw) : 0;
  chi_fshm->gpu_task_size_ = task_pod_size;

  auto *pool_manager = CLIO_POOL_MANAGER;
  auto container = pool_manager->GetStaticContainer(pool_id).get();
  if (!container) {
    HLOG(kError,
         "IpcGpu2Cpu::RecvIn: worker {} Container not found (pool={}, method={})",
         worker_id, pool_id, method_id);
    task_raw->SetReturnCode(1);
    signal_task_complete();
    return true;
  }

  // No post-copy fixup: tasks that cross this boundary must be bitwise
  // relocatable (fully-POD, e.g. the Pod*Blob tasks) — the D2H copy above is
  // already a correct host-side task.

  // Allocate the task's RunContext (and resolve its container) now that it is
  // deserialized, so RouteTask / the worker have an active RunContext.
  future.GetTaskPtr()->BeginRunContext();
  EvPush('C', worker_id, reinterpret_cast<unsigned long long>(gpu_task_raw),
         task_raw->task_id_.unique_);

  // The dispatch hop, bracketed by the submit probe. Inline start when local
  // (CLIO_GPU2CPU_INLINE=1): force_enqueue costs a queue hop + worker pickup
  // on EVERY device task, and the rdtsc phase probe puts 95% of fault-service
  // latency (p50 349 us) between routing and write-back. The handler is a
  // coroutine -- it suspends on its awaits -- so starting it inline on the
  // drain worker does not stall the drain.
  auto *prec =
      reinterpret_cast<gpu::SubmitProbeHostRec *>(chi_fshm->probe_rec_);
  if (prec) prec->t_pre_route = gpu::SubmitProbe::NowNs();

  static const bool inline_start =
      std::getenv("CLIO_GPU2CPU_INLINE") != nullptr;
  RouteResult route_result =
      ipc->RouteTask(future, /*force_enqueue=*/!inline_start);

  if (prec) prec->t_post_route = gpu::SubmitProbe::NowNs();
  HLOG(kDebug,
       "IpcGpu2Cpu::RecvIn: worker {} RouteTask returned {} pool={} method={}",
       worker_id, (int)route_result, pool_id, method_id);
  return true;
}

/**
 * RecvIn (legacy copy-space overload): producer-only — the GPU never serializes
 * a task through lightbeam, and the gpu2cpu-pop RecvIn above already wrapped the
 * popped task pointer in a clio::run::Future<Task>. We just hand it back.
 */
clio::run::shared_ptr<Task> IpcGpu2Cpu::RecvIn(
    IpcManager *ipc, Future<Task> &future,
    u32 method_id, ctp::lbm::Transport *recv_transport) {
  (void)ipc; (void)method_id; (void)recv_transport;
  return future.GetTaskPtr();
}

/**
 * SendOut: writes the (mutated) POD task bytes back to the original device
 * address (when the kernel allocated in kDeviceMem) and flips the task's
 * embedded completion flag (task->fut_.is_complete_) so the kernel poll-loop
 * unblocks. There is no separate gpu::FutureShm — the Task is its own record.
 *
 * For kPinnedHost / kManagedUvm the host scratch copy IS the authoritative
 * storage (CPU and GPU share the address), so no writeback is needed and we
 * just mark complete in place. For kDeviceMem we cudaMemcpy the POD payload,
 * then a separate 4-byte cudaMemcpy of is_complete_=1 (ordered AFTER the POD,
 * so the kernel never sees completion before the outputs are written) — a
 * single aligned 32-bit write is observed whole by the device's volatile read.
 */
void IpcGpu2Cpu::SendOut(
    IpcManager *ipc, const clio::run::shared_ptr<Task> &task_ptr) {
  auto future_shm = task_ptr->RunFuture().GetFutureShm();
  HLOG(kDebug, "IpcGpu2Cpu::SendOut: pool={} method={}",
       task_ptr->pool_id_, task_ptr->method_);
  Task *host_task = task_ptr.get();
  const bool device_task =
      future_shm->gpu_task_device_ptr_ != 0 && future_shm->gpu_task_size_ != 0;

  auto *prec =
      reinterpret_cast<gpu::SubmitProbeHostRec *>(future_shm->probe_rec_);
  if (prec) prec->t_sendout_begin = gpu::SubmitProbe::NowNs();

  // ASYNC COMPLETION PATH.
  //
  // DeviceAwareMemcpy ends in cudaStreamSynchronize and opens with two
  // cudaPointerGetAttributes queries, and SendOut calls it TWICE per task --
  // so every completion cost two full stream syncs and four attribute queries
  // while the worker sat blocked. Issuing both copies async on the ring's
  // dedicated stream lets the driver pipeline them and returns the worker to
  // its lane immediately.
  //
  // The ordering invariant survives BY CONSTRUCTION rather than by blocking:
  // the two copies go to the SAME stream in the required order, so the flag
  // cannot land before the payload. That flag is the kernel's release signal
  // -- the moment it flips the producer may resubmit the slot -- and stream
  // order is exactly the guarantee that makes deferring it safe.
  //
  // The host staging buffer stays valid across the async copies: it is keyed
  // by device task address and only reused when the kernel resubmits that
  // slot, which it can only do after observing the flag, which the stream
  // orders after the payload copy has completed.
  void *ring_stream = nullptr;
  {
    auto *gpu_ipc = ipc ? ipc->GetGpuIpcManager() : nullptr;
    if (gpu_ipc != nullptr) ring_stream = gpu_ipc->GetRingStream(0);
  }
  // OFF by default: MEASURED SLOWER, twice, for a structural reason.
  //
  // The completion flag is the kernel's release signal, and a demand fault is
  // a BLOCKING round trip -- the kernel spins on that flag and can do nothing
  // until it lands. Deferring the write onto a stream (which also carries
  // RingNext's drain copies and their cudaStreamSynchronize) delays precisely
  // what the GPU is waiting for:
  //     sync completions   792 MB/s     async   672 MB/s   (read, pinned)
  //     sync completions  6119 MB/s     async  5746 MB/s   (flush, 8 blocks)
  // Pinning the staging buffer first (so cudaMemcpyAsync is genuinely async
  // rather than internally staged) did not rescue it -- that removed the
  // confound, and the result held.
  //
  // Asynchrony pays when nothing is blocked on the result. Here something
  // always is. It is kept behind this flag because it WOULD pay for a
  // fire-and-forget completion class (e.g. rescore hints, which no one waits
  // on) -- that is the shape worth revisiting, not this one.
  static const bool async_complete = [] {
    const char *e = std::getenv("CLIO_GPU_ASYNC_COMPLETE");
    return e != nullptr && !(std::string(e) == "0" || std::string(e) == "false");
  }();
  const bool use_async = device_task && async_complete && ring_stream != nullptr;

  if (device_task) {
    EvPush('P', 0xFFFF, future_shm->gpu_task_device_ptr_,
           host_task->task_id_.unique_);
  }
  if (device_task && !use_async) {
    // kDeviceMem: write back the mutated POD. is_complete_ is still 0 here on
    // purpose -- the flag is flipped at the END of this function, once nothing
    // else will touch the task (see below).
    //
    // ENGINE COPY, STILL SYNCHRONOUS. DeviceAwareMemcpy may route this to a
    // copy KERNEL (both ends are device-addressable), and a copy kernel
    // cannot be scheduled behind a producer kernel that spins on the very
    // flag this completion is about to set. Keeping it synchronous preserves
    // the measured ordering and latency; only the transport changes.
    if (ring_stream != nullptr) {
      ctp::GpuApi::MemcpyAsync(
          reinterpret_cast<char *>(future_shm->gpu_task_device_ptr_),
          reinterpret_cast<const char *>(host_task),
          future_shm->gpu_task_size_, ring_stream);
      ctp::GpuApi::PollSync(ring_stream);
    } else {
      ctp::DeviceAwareMemcpy(
          reinterpret_cast<void *>(future_shm->gpu_task_device_ptr_), host_task,
          future_shm->gpu_task_size_);
    }
  } else if (use_async) {
    ctp::GpuApi::MemcpyAsync(
        reinterpret_cast<char *>(future_shm->gpu_task_device_ptr_),
        reinterpret_cast<const char *>(host_task),
        future_shm->gpu_task_size_, ring_stream);
  }
  host_task->SetComplete();

  // Producer-only model: the client owns the device-memory backend that holds
  // the task -- the runtime does not free it. Done BEFORE signalling
  // completion so that completion is the LAST write SendOut makes to the
  // shared task POD: the instant the device observes is_complete_ it may
  // re-arm and re-fire this slot, and anything written after would race that.
  task_ptr->ClearFlags(TASK_DATA_OWNER);

  // The device completion flag goes LAST, once nothing here will touch this
  // task again. It is the kernel's release signal: the instant it flips, the
  // producer may re-submit that page's slot, and any work still pending in
  // this function would race the new submission.
  if (device_task) {
    size_t complete_off =
        reinterpret_cast<char *>(&host_task->fut_.is_complete_.x) -
        reinterpret_cast<char *>(host_task);
    if (use_async) {
      // The flag byte is read from the STAGING task, which already holds 1
      // after SetComplete() above -- so this needs no separate host source
      // whose lifetime we would have to manage past this return.
      ctp::GpuApi::MemcpyAsync(
          reinterpret_cast<char *>(future_shm->gpu_task_device_ptr_) +
              complete_off,
          reinterpret_cast<const char *>(host_task) + complete_off,
          sizeof(u32), ring_stream);
    } else {
      u32 one = 1;
      // The kernel's release signal -- an engine copy for the same reason as
      // the payload above. Issued after that copy's PollSync, so the flag
      // still cannot land before the bytes it advertises.
      if (ring_stream != nullptr) {
        ctp::GpuApi::MemcpyAsync(
            reinterpret_cast<char *>(future_shm->gpu_task_device_ptr_) +
                complete_off,
            reinterpret_cast<const char *>(&one), sizeof(u32), ring_stream);
        ctp::GpuApi::PollSync(ring_stream);
      } else {
        ctp::DeviceAwareMemcpy(
            reinterpret_cast<char *>(future_shm->gpu_task_device_ptr_) +
                complete_off,
            &one, sizeof(u32));
      }
      EvPush('F', 0xFFFF, future_shm->gpu_task_device_ptr_,
             host_task->task_id_.unique_);
    }
  }

  // Stamped immediately after completion: the instant the flag the device is
  // spinning on became writable-visible.
  if (prec) prec->t_sendout_end = gpu::SubmitProbe::NowNs();
  (void)ipc;
}

}  // namespace clio::run

#endif  // CTP_ENABLE_CUDA || CTP_ENABLE_ROCM || CTP_ENABLE_SYCL

// ---------------------------------------------------------------------------
// Direct-read registry: fault-chain level collapse. Deliberately OUTSIDE the
// GPU guard — CPU-only builds must still resolve these symbols.
//
// The measured systemic cost in the GPU fault chain is not the copy or the
// handler — it is the coroutine await-RESUME latency paid per dispatched task
// level (~240 µs/level, stacked 2-3 deep per record). A bdev transport whose
// read is synchronously servable in-process (the mem transport: resolve page,
// one pinned-H2D DMA) registers itself here keyed by pool id; the CTE read
// path then services tier-resident blocks inline on its own fiber with ZERO
// dispatched sub-tasks. Lives in the core runtime lib (like clio_evlat_add)
// because both the bdev module and the CTE module link it but not each other.
// ---------------------------------------------------------------------------
namespace {
struct DirectReadEntry {
  int (*fn)(void *, unsigned long long, unsigned long long, char *);
  void *ctx;
};
std::mutex g_direct_read_mu;
std::unordered_map<unsigned long long, DirectReadEntry> g_direct_read_map;
}  // namespace

extern "C" void clio_direct_read_register(
    unsigned long long pool_id,
    int (*fn)(void *, unsigned long long, unsigned long long, char *),
    void *ctx) {
  std::lock_guard<std::mutex> lk(g_direct_read_mu);
  g_direct_read_map[pool_id] = DirectReadEntry{fn, ctx};
}

extern "C" void clio_direct_read_unregister(unsigned long long pool_id) {
  std::lock_guard<std::mutex> lk(g_direct_read_mu);
  g_direct_read_map.erase(pool_id);
}

// Write-side twin of the direct-read registry. The put path pays the same
// per-dispatched-level await-resume latency the read path collapsed, and a
// mem-transport write is just as synchronously servable (resolve page, one
// DMA or memcpy). Same key, same fallback contract.
namespace {
struct DirectWriteEntry {
  int (*fn)(void *, unsigned long long, unsigned long long, const char *,
            void **);
  void *ctx;
};
std::mutex g_direct_write_mu;
std::unordered_map<unsigned long long, DirectWriteEntry> g_direct_write_map;
}  // namespace

extern "C" void clio_direct_write_register(
    unsigned long long pool_id,
    int (*fn)(void *, unsigned long long, unsigned long long, const char *,
              void **),
    void *ctx) {
  std::lock_guard<std::mutex> lk(g_direct_write_mu);
  g_direct_write_map[pool_id] = DirectWriteEntry{fn, ctx};
}

extern "C" void clio_direct_write_unregister(unsigned long long pool_id) {
  std::lock_guard<std::mutex> lk(g_direct_write_mu);
  g_direct_write_map.erase(pool_id);
}

/** @return 0 on success; nonzero → caller must fall back to the task path.
 *  On success *pending_stream may carry a borrowed GPU stream whose copies
 *  are still in flight: the CALLER must poll it done and return it (GpuApi
 *  StreamQuery/ReturnStream). This is what lets a coroutine caller YIELD
 *  during the DMA instead of the transport busy-spinning a worker. */
extern "C" int clio_direct_write(unsigned long long pool_id,
                                 unsigned long long off,
                                 unsigned long long size, const char *src,
                                 void **pending_stream) {
  DirectWriteEntry e{nullptr, nullptr};
  {
    std::lock_guard<std::mutex> lk(g_direct_write_mu);
    auto it = g_direct_write_map.find(pool_id);
    if (it == g_direct_write_map.end()) return -1;
    e = it->second;
  }
  return e.fn(e.ctx, off, size, src, pending_stream);
}

// Device-tier DIRECT MAP: a device-backed (kHbm) bdev publishes its
// device_base_ so a device-resident consumer (the gpu_vector) can resolve
// tier-resident bytes to a DIRECT DEVICE POINTER instead of copying.
// Rationale (measured, 2026-08-10): D2H reads from cudaMalloc memory queue
// behind a resident kernel's channel and wedge the fault service; a mapped
// pointer removes the copy entirely — zero DMA per fault.
namespace {
std::mutex g_dev_base_mu;
std::unordered_map<unsigned long long, char *> g_dev_base_map;
}  // namespace

extern "C" void clio_direct_dev_base_register(unsigned long long pool_id,
                                              char *base) {
  std::lock_guard<std::mutex> lk(g_dev_base_mu);
  g_dev_base_map[pool_id] = base;
}

extern "C" void clio_direct_dev_base_unregister(unsigned long long pool_id) {
  std::lock_guard<std::mutex> lk(g_dev_base_mu);
  g_dev_base_map.erase(pool_id);
}

// CTE blob locator: lets an in-process consumer (gpu_vector init) resolve a
// blob name to its (bdev pool, target offset) without a task round trip —
// the metadata needed to build the zero-copy device-offset table.
namespace {
struct LocateEntry {
  int (*fn)(void *, const void *, const char *, unsigned long long *,
            unsigned long long *, unsigned long long *);
  void *ctx;
};
std::mutex g_locate_mu;
LocateEntry g_locate{nullptr, nullptr};
}  // namespace

extern "C" void clio_cte_locate_register(
    int (*fn)(void *, const void *, const char *, unsigned long long *,
              unsigned long long *, unsigned long long *),
    void *ctx) {
  std::lock_guard<std::mutex> lk(g_locate_mu);
  g_locate = LocateEntry{fn, ctx};
}

/** @return 0 and fills (pool_u64, target_off) for blob `name` in `tag_id`
 *  (pointer to a cte TagId); nonzero when unknown. */
extern "C" int clio_cte_locate(const void *tag_id, const char *name,
                               unsigned long long *pool_u64,
                               unsigned long long *target_off,
                               unsigned long long *stored_size) {
  LocateEntry e{nullptr, nullptr};
  {
    std::lock_guard<std::mutex> lk(g_locate_mu);
    e = g_locate;
  }
  if (e.fn == nullptr) return -1;
  return e.fn(e.ctx, tag_id, name, pool_u64, target_off, stored_size);
}

/** @return the pool's device base pointer, or nullptr if not device-backed. */
extern "C" char *clio_direct_dev_base(unsigned long long pool_id) {
  std::lock_guard<std::mutex> lk(g_dev_base_mu);
  auto it = g_dev_base_map.find(pool_id);
  return it == g_dev_base_map.end() ? nullptr : it->second;
}

/** @return 0 on success; nonzero → caller must fall back to the task path. */
extern "C" int clio_direct_read(unsigned long long pool_id,
                                unsigned long long off, unsigned long long size,
                                char *dst) {
  DirectReadEntry e{nullptr, nullptr};
  {
    std::lock_guard<std::mutex> lk(g_direct_read_mu);
    auto it = g_direct_read_map.find(pool_id);
    if (it == g_direct_read_map.end()) return -1;
    e = it->second;
  }
  return e.fn(e.ctx, off, size, dst);
}
