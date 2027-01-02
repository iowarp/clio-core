/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 */

#include <cstddef>  // size_t, for the extern "C" declarations below (GCC does not get it from cycle_counter.h)
#include "clio_runtime/cycle_counter.h"
extern "C" void clio_evlat_add(int which, unsigned long long cycles);
extern "C" void ctp_copy_kernel_launch(char *dst, const char *src, size_t n,
                                       void *stream);
#include <clio_runtime/bdev/transports/mem_bdev_transport.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/worker.h>
#include <clio_runtime/work_orchestrator.h>
#include <clio_runtime/bdev/bdev_runtime.h>
#include <clio_ctp/util/config_parse.h>
#include <clio_ctp/util/gpu_api.h>
#include <chrono>
#include <thread>
#include <cstdlib>
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>
#if defined(__linux__)
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace clio::run::bdev {

bool MemBdevTransport::Init(const CreateParams& params,
                            const std::string& /*pool_name*/, Runtime* runtime) {
  ram_capacity_ = (params.total_size_ == 0) ? DefaultRamCapacityBytes() : params.total_size_;
  bdev_type_ = params.bdev_type_;
  populate_unit_ = params.populate_unit_;
  force_sync_gpu_ = (std::getenv("CLIO_BDEV_FORCE_SYNC") != nullptr);

  clio::run::WorkOrchestrator *work_orchestrator = CLIO_WORK_ORCHESTRATOR;
  size_t num_workers = work_orchestrator ? work_orchestrator->GetWorkerCount() :
                                           16;
  // RAM is byte-addressable — the alignment quantum here is only allocation
  // granularity, not a device requirement. At the 4096 default a ~1KB blob
  // pins a whole 4KB block (measured 3.6x capacity amplification, issue #862:
  // a 256MB tier "filled" at 65,536 small blobs). Drop the DEFAULT to 512 so
  // the new sub-4KB buckets (block_allocator.h) are actually reachable; an
  // explicit non-default config value is honored unchanged.
  clio::run::u32 align =
      (params.alignment_ == 0 || params.alignment_ == 4096) ? 512
                                                            : params.alignment_;
  allocator_.Init(num_workers, ram_capacity_, align);

  // issue #783: back a plain RAM device with shared memory so client processes
  // can read blob payloads directly.
  //
  // kPinned is deliberately excluded: its pages come from cudaMallocHost and
  // cannot be SHM-backed, so it keeps the private-heap path.
  //
  // BEST-EFFORT. If the segment cannot be created the device still works
  // exactly as before on the private heap; only the client fast path is lost.
  if (bdev_type_ == BdevType::kRam && runtime != nullptr) {
    InitShmBacking(runtime->pool_id_);
  }

  // kHbm is DEVICE memory. Until this existed it was silently the same host
  // heap as kRam, so a "GPU tier" cost exactly what the tier below it cost.
  if (bdev_type_ == BdevType::kHbm) {
    InitDeviceBacking();
  }

  // CLIO_PREFAULT: pre-fault the RAM segment at init instead of (or ahead of)
  // the incremental allocation-time population. "0" means the WHOLE mapping;
  // any other value is a size string (ConfigParse::ParseSize, e.g. "512MB",
  // "4GB") pre-faulting that prefix, clamped to the mapping. Unset keeps the
  // default: pages are populated one populate_unit at a time as allocations
  // cross the watermark.
  //
  // This trades memory for cold-write latency EXPLICITLY: whatever is
  // pre-faulted is committed RAM immediately, so "0" on a 16GB tier commits
  // 16GB at compose. The populated watermark starts past the pre-faulted
  // prefix, so incremental population resumes seamlessly beyond it.
  if (shm_backed_ && shm_base_ != nullptr) {
    InterleavePages();
    const char *prefault = std::getenv("CLIO_PREFAULT");
    if (prefault != nullptr && *prefault != '\0') {
      clio::run::u64 want;
      if (std::string(prefault) == "0") {
        want = shm_usable_;
      } else {
        want = std::min<clio::run::u64>(
            ctp::ConfigParse::ParseSize(prefault), shm_usable_);
      }
      if (want > 0) {
        auto begin = std::chrono::steady_clock::now();
        ctp::SystemInfo::BulkFaultParallel(shm_base_,
                                           static_cast<size_t>(want));
        populated_bytes_.store(want, std::memory_order_release);
        auto ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
        HLOG(kInfo,
             "RAM bdev '{}': CLIO_PREFAULT={} pre-faulted {} of {} bytes in "
             "{} ms",
             shm_name_, prefault, want, shm_usable_,
             static_cast<clio::run::u64>(ms));
      }
    }
  }

  InitPopulateAhead();

  // Resolve the page allocation policy (see AllocPolicy in bdev_tasks.h).
  //
  // A pool with total_size_ == 0 has no meaningful size to preallocate: the
  // capacity above fell back to DefaultRamCapacityBytes() (80% of system DRAM),
  // and committing that eagerly would OOM the node. So kEager degrades to lazy
  // there, with a warning — degrading is strictly safer than throwing, which
  // would break existing unsized configs for no gain.
  bool preallocate = false;
  switch (params.alloc_policy_) {
    case AllocPolicy::kEager:
      preallocate = (params.total_size_ != 0);
      if (!preallocate) {
        HLOG(kWarning,
             "bdev: alloc policy 'eager' requires an explicit capacity; this "
             "pool has none (capacity would default to {} bytes), so pages "
             "will be allocated lazily instead",
             ram_capacity_);
      }
      break;
    case AllocPolicy::kLazy:
      preallocate = false;
      break;
    case AllocPolicy::kAuto:
    default:
      preallocate = (params.total_size_ != 0);
      break;
  }

  // Eager preallocation commits REAL memory: PreallocateRamPages() allocates
  // and zeroes every kRamPageSize page, so a DRAM-derived capacity asks the
  // node to commit ~all of its RAM before the first write ever lands.
  //
  // The unsized-pool degradation above cannot catch that, because CTE resolves
  // `capacity_limit: "0g"` to DefaultRamCapacityBytes() (80% of
  // GetRamCapacity()) BEFORE the bdev sees it (core_config.cc, "0g" handling).
  // total_size_ is then non-zero, so the pool looks explicitly sized and the
  // guard passes it straight through.
  //
  // Apply the same half-budget clamp ipc_manager uses for the main/metadata
  // segments (ServerInitShm): past that point the live set can only end in
  // thrash, SIGBUS or OOM, so degrade to lazy rather than boot a time bomb.
  // Lazy is safe here because EnsureRamPage() allocates on demand and
  // AllocRamPage() zeroes what it hands back; capacity_limit stays a cap for
  // placement either way, only the up-front commit changes.
  //
  // Measured on a 15.9 GiB win-10 host: GetRamCapacity() reported 20 GiB, so
  // "0g" resolved to 16 GiB and this committed 16 x 1 GiB pages on the private
  // heap (the SHM mapping having already failed with "MapViewOfFile: Access is
  // denied" at that size). That wedged the worker inside Create and timed out
  // 8 CAE/CTE tests at 300 s apiece, while Linux CI stayed green because its
  // memfd mapping is sparse and never falls back to the heap.
  if (preallocate) {
    const size_t budget = ctp::SystemInfo::GetProcessMemoryBudget();
    if (budget > 0 && static_cast<size_t>(ram_capacity_) > budget / 2) {
      HLOG(kWarning,
           "bdev: capacity {} bytes exceeds half the memory budget ({} bytes); "
           "preallocating it would commit more memory than this host can hold, "
           "so pages will be allocated lazily instead",
           ram_capacity_, budget);
      preallocate = false;
    }
  }

  if (preallocate) {
    PreallocateRamPages();
  }

  return true;
}

void MemBdevTransport::InitDeviceBacking() {
#if CTP_ENABLE_GPU
  if (ram_capacity_ == 0) {
    return;
  }
  device_base_ = ctp::GpuApi::Malloc<char>(static_cast<size_t>(ram_capacity_));
  if (device_base_ == nullptr) {
    // Do NOT degrade to host memory. A kHbm tier that is quietly host-backed
    // turns every tiering number into a host-to-host measurement while still
    // reporting success, which is worse than not running at all.
    HLOG(kFatal,
         "HBM bdev: cudaMalloc of {} bytes failed. The kHbm tier must be "
         "real device memory; refusing to serve it from host memory.",
         ram_capacity_);
    return;
  }
  device_usable_ = static_cast<size_t>(ram_capacity_);
  device_backed_ = true;
  HLOG(kInfo, "HBM bdev: {} bytes of DEVICE memory allocated", ram_capacity_);
#else
  HLOG(kWarning,
       "HBM bdev requested in a build with no GPU support -- this tier is "
       "host memory, not device memory");
#endif
}

void MemBdevTransport::InterleavePages() {
#if defined(__linux__) && defined(SYS_mbind)
  // Spread the device's pages over every NUMA node (CLIO_NUMA_INTERLEAVE=0
  // opts out). Pages land on the node of whichever thread faults them first;
  // a pre-fault from one runtime thread puts the whole device on one socket,
  // halving the memory bandwidth every client that maps it can reach (shm
  // cache extents measured 12K -> 24K 1 MiB puts/s at 16 threads).
  const char *on = std::getenv("CLIO_NUMA_INTERLEAVE");
  if (on != nullptr && std::string(on) == "0") {
    return;
  }
  unsigned long mask = 0;  // NOLINT(runtime/int): the syscall's type
  DIR *d = opendir("/sys/devices/system/node");
  if (d == nullptr) {
    return;
  }
  while (dirent *ent = readdir(d)) {
    int n = -1;
    if (std::sscanf(ent->d_name, "node%d", &n) == 1 && n >= 0 && n < 64) {
      mask |= 1ul << n;
    }
  }
  closedir(d);
  if (__builtin_popcountl(mask) < 2) {
    return;  // one node: nothing to spread
  }
  constexpr int kMpolInterleave = 3;  // MPOL_INTERLEAVE (linux/mempolicy.h)
  // mbind wants a page-aligned start; the device begins just past the
  // header, so cover the whole pages around it.
  const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  const uintptr_t lo = reinterpret_cast<uintptr_t>(shm_base_) & ~(page - 1);
  const uintptr_t hi = reinterpret_cast<uintptr_t>(shm_base_) + shm_usable_;
  const long rc = syscall(SYS_mbind, lo, hi - lo,  // NOLINT(runtime/int)
                          kMpolInterleave, &mask, 64ul, 0u);
  HLOG(kInfo, "RAM bdev '{}': NUMA interleave over mask {:#x}: {}", shm_name_,
       mask, rc == 0 ? "ok" : std::strerror(errno));
#endif
}

void MemBdevTransport::InitShmBacking(const clio::run::PoolId &pool_id) {
  try {
    auto pid = static_cast<clio::run::u32>(ctp::SystemInfo::GetPid());
    shm_name_ = ShmSegmentName(pid, pool_id);
    // Reserve header + full capacity in one sparse mapping. memfd reservations
    // are lazily faulted, so this costs only the bytes actually written.
    // Ask for the device capacity PLUS slack for the backend's own header.
    // The backend carves that out of the region, so data_capacity_ comes back
    // smaller than requested (measured: exactly 65536 less). Without the slack
    // the last 64 KB of the device maps to nothing, and the original code
    // indexed into it -- an out-of-bounds write that Linux tolerated and
    // Windows turned into a SIGSEGV in cte_tiered_storage_all.
    static constexpr size_t kBackendHeaderSlack = 1024 * 1024;
    size_t total = sizeof(ShmRamHeader) + static_cast<size_t>(ram_capacity_) +
                   kBackendHeaderSlack;
    ctp::ipc::MemoryBackendId bid(pid, pool_id.major_);
    if (!shm_backend_.shm_init(bid, ctp::Unit<size_t>::Bytes(total),
                               shm_name_)) {
      HLOG(kWarning,
           "[#783] RAM bdev '{}': shm_init failed ({} bytes) -- falling back "
           "to private heap, client direct reads disabled",
           shm_name_, total);
      return;
    }
    char *base = reinterpret_cast<char *>(shm_backend_.data_);
    if (base == nullptr) {
      return;
    }
    // Trust the backend's reported capacity, not the size we asked for. The
    // backend carves out its own header (kBackendHeaderSize) and a platform
    // may hand back a smaller view than requested -- on Windows the metadata
    // segment failed outright with "MapViewOfFile: Access is denied" at a
    // similar size. Indexing to the REQUESTED capacity in that case walks off
    // the end of the mapping, which is what segfaulted cte_tiered_storage_all
    // on Windows while going unnoticed on Linux.
    // Use what the backend ACTUALLY mapped, which is less than requested: it
    // carves out its own header, and a platform may return a shorter view.
    // Do NOT reject a short mapping -- an all-or-nothing check disables SHM
    // backing entirely and sends every page to the 1 GiB private-heap path,
    // which OOM-killed the bdev suite. Pages past the end fall back
    // individually via ShmPageInBounds().
    size_t usable = shm_backend_.data_capacity_;
    if (usable <= sizeof(ShmRamHeader)) {
      HLOG(kWarning,
           "[#783] RAM bdev '{}': mapping unusably small ({} bytes) -- "
           "private heap",
           shm_name_, usable);
      shm_backend_.shm_destroy();
      return;
    }
    shm_header_ = reinterpret_cast<ShmRamHeader *>(base);
    std::memset(shm_header_, 0, sizeof(ShmRamHeader));
    shm_header_->version_ = ShmRamHeader::kVersion;
    shm_header_->capacity_ = ram_capacity_;
    shm_header_->data_off_ = sizeof(ShmRamHeader);
    shm_base_ = base + sizeof(ShmRamHeader);
    shm_usable_ = usable - sizeof(ShmRamHeader);
    // ready_ LAST, so a client that sees ready_ == 1 knows the mapping behind
    // it is fully described.
    shm_header_->ready_ = 1;
    shm_backed_ = true;
    HLOG(kInfo,
         "[#783] RAM bdev '{}' is shared-memory backed ({} of {} bytes mapped)",
         shm_name_, shm_usable_, ram_capacity_);
  } catch (const std::exception &e) {
    HLOG(kWarning, "[#783] RAM bdev shm backing failed: {}", e.what());
    shm_backed_ = false;
    shm_base_ = nullptr;
    shm_header_ = nullptr;
  }
}

void MemBdevTransport::PreallocateRamPages() {
  // SHM-backed devices need no per-page private-heap allocation at all:
  // EnsureRamPage resolves every offset directly into shm_base_ and never
  // touches ram_pages_ for them (see its shm_backed_ branch). Committing and
  // zeroing private-heap pages here would just be memory and time nobody
  // reads back through -- and at kRamPageSize == 1 GiB, doing that per pool
  // for every small kRam device a test suite creates is enough to exhaust a
  // CI runner outright.
  if (shm_backed_) return;

  size_t num_pages =
      static_cast<size_t>((ram_capacity_ + kRamPageSize - 1) / kRamPageSize);
  std::lock_guard<std::mutex> lock(ram_pages_mu_);
  ram_pages_.resize(num_pages);
  for (RamPage &page : ram_pages_) {
    // AllocRamPage() zeroes each page it allocates, which is both the
    // pre-fault and the read-as-zero guarantee: pageable pages are otherwise
    // faulted in 4 KiB at a time by the first write inside the I/O path, and a
    // GPU D2H into never-touched pageable memory is the slowest copy the
    // driver offers. Zeroing here as well would just write every page twice.
    AllocRamPage(page);
  }
}

void MemBdevTransport::Destroy() {
  StopAhead();
#if CTP_ENABLE_GPU
  {
    // Unpin before the mapping goes away; a registered range must not
    // outlive its backing.
    std::lock_guard<std::mutex> lock(pinned_spans_mu_);
    for (auto &span : pinned_spans_) {
      ctp::GpuApi::TryUnregisterHostMemory(span.first);
    }
    pinned_spans_.clear();
  }
#endif
  if (shm_backed_) {
    // Mark unusable before tearing the mapping down so a client that is
    // mid-attach refuses rather than reading a dying segment.
    if (shm_header_ != nullptr) {
      shm_header_->ready_ = 0;
    }
    shm_header_ = nullptr;
    shm_base_ = nullptr;
    shm_backed_ = false;
    shm_backend_.shm_destroy();
  }
#if CTP_ENABLE_GPU
  if (device_backed_ && device_base_ != nullptr) {
    ctp::GpuApi::Free(device_base_);
  }
#endif
  device_base_ = nullptr;
  device_usable_ = 0;
  device_backed_ = false;

  std::lock_guard<std::mutex> lock(ram_pages_mu_);
  for (RamPage &page : ram_pages_) {
    FreeRamPage(page);
  }
  ram_pages_.clear();
}

void MemBdevTransport::FreeRamPage(RamPage &page) {
  if (page.data == nullptr) return;
#if CTP_ENABLE_GPU
  if (page.pinned) {
    ctp::GpuApi::FreeHost(page.data);
    page.data = nullptr;
    page.pinned = false;
    return;
  }
#endif
  delete[] page.data;
  page.data = nullptr;
  page.pinned = false;
}

bool MemBdevTransport::AllocateBlocks(size_t size, int worker_id, std::vector<Block>& blocks,
    clio::run::u64 leave_free) {
  if (!allocator_.AllocateBlocks(size, worker_id, blocks, leave_free)) {
    return false;
  }
  // Bulk-fault any not-yet-populated pages these blocks cover, so the
  // upcoming data memcpy does not take one demand fault per 4KB. Recycled and
  // below-watermark blocks skip this with a single atomic load.
  clio::run::u64 end = 0;
  for (const Block &b : blocks) {
    clio::run::u64 e = b.offset_ + b.size_;
    if (e > end) end = e;
  }
  EnsurePopulated(end);
  return true;
}

void MemBdevTransport::EnsurePopulated(clio::run::u64 end) {
  if (!shm_backed_ || shm_base_ == nullptr || populate_unit_ == 0) {
    return;
  }
  clio::run::u64 cur = populated_bytes_.load(std::memory_order_acquire);
  while (end > cur) {
    clio::run::u64 target =
        ((end + populate_unit_ - 1) / populate_unit_) * populate_unit_;
    if (target > shm_usable_) {
      target = shm_usable_;
    }
    if (target <= cur) {
      break;  // range already covered (or mapping exhausted)
    }
    // Claim [cur, target) by CAS, then populate it. Claiming FIRST is what
    // makes this lock-free-safe: population is advisory, so a thread that
    // sees the advanced watermark before our BulkFault completes simply
    // demand-faults those pages as it always did. Losers re-read `cur` and
    // either find their range covered or claim the next disjoint span, so
    // concurrent claims never overlap and never double-populate.
    if (populated_bytes_.compare_exchange_weak(cur, target,
                                               std::memory_order_acq_rel,
                                               std::memory_order_acquire)) {
      RequestAhead(end);  // the helpers go on past our span meanwhile
      PopulateSpan(cur, target);
      return;
    }
  }
  RequestAhead(end);
}

void MemBdevTransport::PopulateSpan(clio::run::u64 begin, clio::run::u64 end) {
  ctp::SystemInfo::BulkFault(shm_base_ + begin, end - begin);
#if CTP_ENABLE_GPU
  // Pin the span we just committed. Unpinned SHM turns every
  // MemcpyAsync against this tier into a driver-staged SYNCHRONOUS
  // copy (~2.4 GB/s measured against ~12 GB/s pinned), which was the
  // whole flush-bench gap vs a raw cudaMemcpy. Spans are disjoint by
  // the caller's CAS claim, so no range registers twice. Best-effort: a
  // GPU-less host just skips it. CLIO_BDEV_NO_PIN=1 opts out (pinning
  // holds the committed pages in RAM).
  static const bool no_pin = std::getenv("CLIO_BDEV_NO_PIN") != nullptr;
  if (!no_pin && ctp::GpuApi::GetDeviceCount() > 0 &&
      ctp::GpuApi::TryRegisterHostMemory(shm_base_ + begin, end - begin)) {
    std::lock_guard<std::mutex> lock(pinned_spans_mu_);
    pinned_spans_.emplace_back(shm_base_ + begin, end - begin);
  }
#endif
}

void MemBdevTransport::InitPopulateAhead() {
  populate_ahead_ = 0;
  ahead_goal_.store(0, std::memory_order_relaxed);
  ahead_stop_ = false;
  if (!shm_backed_ || shm_base_ == nullptr || populate_unit_ == 0) {
    return;
  }
#if CTP_ENABLE_GPU
  // Populating also pins with a GPU present, which belongs on a worker.
  if (ctp::GpuApi::GetDeviceCount() > 0) {
    return;
  }
#endif
  populate_ahead_ = kPopulateAheadUnits * populate_unit_;
  const char *env = std::getenv("CLIO_POPULATE_AHEAD");
  if (env != nullptr && *env != '\0') {
    populate_ahead_ = ctp::ConfigParse::ParseSize(env);
  }
}

void MemBdevTransport::RequestAhead(clio::run::u64 end) {
  if (populate_ahead_ == 0) {
    return;
  }
  const clio::run::u64 done = populated_bytes_.load(std::memory_order_acquire);
  const clio::run::u64 want =
      std::min<clio::run::u64>(end + populate_ahead_, shm_usable_);
  // Wake the helpers for whole units only, or for the mapping's last bytes.
  if (done >= want || (want - done < populate_unit_ && want < shm_usable_)) {
    return;
  }
  clio::run::u64 goal = ahead_goal_.load(std::memory_order_relaxed);
  do {
    if (goal >= want) {
      return;  // somebody asked for as much already
    }
  } while (!ahead_goal_.compare_exchange_weak(goal, want,
                                              std::memory_order_acq_rel,
                                              std::memory_order_relaxed));
  std::lock_guard<std::mutex> lock(ahead_mu_);
  if (ahead_stop_) {
    return;
  }
  while (ahead_threads_.size() < static_cast<size_t>(kPopulateThreads)) {
    ahead_threads_.emplace_back([this] { AheadLoop(); });
  }
  ahead_cv_.notify_all();
}

void MemBdevTransport::AheadLoop() {
#if defined(__linux__)
  // The runtime's signals are for its workers.
  sigset_t all;
  sigfillset(&all);
  pthread_sigmask(SIG_BLOCK, &all, nullptr);
#endif
  clio::run::u64 cur = populated_bytes_.load(std::memory_order_acquire);
  while (cur < shm_usable_) {
    {
      std::unique_lock<std::mutex> lock(ahead_mu_);
      ahead_cv_.wait(lock, [this] {
        return ahead_stop_ || populated_bytes_.load(std::memory_order_acquire) <
                                  ahead_goal_.load(std::memory_order_acquire);
      });
      if (ahead_stop_) {
        return;
      }
    }
    cur = populated_bytes_.load(std::memory_order_acquire);
    if (cur >= ahead_goal_.load(std::memory_order_acquire)) {
      continue;
    }
    const clio::run::u64 target = std::min<clio::run::u64>(
        (cur / populate_unit_ + 1) * populate_unit_, shm_usable_);
    if (populated_bytes_.compare_exchange_strong(cur, target,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
      PopulateSpan(cur, target);
    }
  }
}

void MemBdevTransport::StopAhead() {
  std::vector<std::thread> threads;
  {
    std::lock_guard<std::mutex> lock(ahead_mu_);
    ahead_stop_ = true;
    threads.swap(ahead_threads_);
  }
  ahead_cv_.notify_all();
  for (std::thread &t : threads) {
    t.join();
  }
}

void MemBdevTransport::FreeBlocks(int worker_id, const std::vector<Block>& blocks) {
  allocator_.FreeBlocks(worker_id, blocks);
}

char* MemBdevTransport::AllocRamPage(RamPage &page) {
  if (page.data != nullptr) return page.data;
#if CTP_ENABLE_GPU
  if (bdev_type_ == BdevType::kPinned) {
    // Page-locked host memory keeps cudaMemcpyAsync/hipMemcpyAsync truly
    // asynchronous, so concurrent GPU transfers overlap instead of the
    // driver silently serializing them through a pageable staging copy.
    page.data = ctp::GpuApi::MallocHost<char>(kRamPageSize);
    if (page.data != nullptr) {
      page.pinned = true;
    }
    // MallocHost returns nullptr on a host with no usable GPU backend; fall
    // through to the pageable path below so kPinned still functions there.
  }
#endif
  if (page.data == nullptr) {
    page.data = new char[kRamPageSize];
    page.pinned = false;
    if (bdev_type_ == BdevType::kPinned) {
      // NOT silent: a pageable page on a kPinned tier turns every async DMA
      // out of it into a driver-staged synchronous copy (~2x per-read cost).
      // One run with a few of these looks like an unexplained 50->75 ms/tok
      // mode flip -- log it so the flip is attributable.
      HLOG(kError,
           "kPinned bdev '{}': page-locked alloc ({} MB) FAILED -- falling"
           " back to pageable memory; reads of this page will be"
           " staged-synchronous",
           shm_name_, kRamPageSize >> 20);
    }
  }
  // Zero every page we hand back. A region that was never written must read
  // back as zeros, and neither `new char[]` nor MallocHost guarantees that.
  // PreallocateRamPages() used to be the only thing zeroing these, so a page
  // allocated on the I/O path could expose heap garbage for whatever parts of
  // it nobody had written yet — already reachable for an unsized pool, and now
  // for any pool whose eager preallocation the half-budget clamp degraded.
  if (page.data != nullptr) {
    std::memset(page.data, 0, kRamPageSize);
  }
  return page.data;
}

char* MemBdevTransport::EnsureRamPage(size_t page_idx) {
  // Device-backed (kHbm): one cudaMalloc covers the capacity, so a page is an
  // offset into it -- nothing to allocate, and nothing on the host heap.
  if (device_backed_ && device_base_ != nullptr &&
      DevicePageInBounds(page_idx)) {
    return device_base_ + page_idx * kRamPageSize;
  }
  // SHM-backed devices need no per-page allocation at all: the whole capacity
  // is one sparse mapping, so a page is just an offset into it.
  //
  // The bounds check is NOT redundant: without it an offset past the mapping
  // returns a pointer the caller happily memcpy's into. That is a silent
  // out-of-bounds write, and it is what crashed Windows CI.
  if (shm_backed_ && shm_base_ != nullptr) {
    if (ShmPageInBounds(page_idx)) {
      return shm_base_ + page_idx * kRamPageSize;
    }
    HLOG(kWarning,
         "[#783] RAM bdev '{}': page {} is outside the {}-byte mapping -- "
         "using private heap for it",
         shm_name_, page_idx, shm_usable_);
    // Fall through to the private-heap path rather than hand back a bad
    // pointer; correctness first, the fast path is only an optimization.
  }
  // Fast path for a preallocated pool (total_size_ != 0): the page already
  // exists, so this is a lookup, not an allocation. Only an unsized pool still
  // allocates here, on the I/O path.
  std::lock_guard<std::mutex> lock(ram_pages_mu_);
  if (page_idx >= ram_pages_.size()) {
    ram_pages_.resize(page_idx + 1);
  }
  return AllocRamPage(ram_pages_[page_idx]);
}

char* MemBdevTransport::GetRamPage(size_t page_idx) const {
  if (device_backed_ && device_base_ != nullptr &&
      DevicePageInBounds(page_idx)) {
    return device_base_ + page_idx * kRamPageSize;
  }
  if (shm_backed_ && shm_base_ != nullptr && ShmPageInBounds(page_idx)) {
    return shm_base_ + page_idx * kRamPageSize;
  }
  std::lock_guard<std::mutex> lock(ram_pages_mu_);
  if (page_idx >= ram_pages_.size()) return nullptr;
  return ram_pages_[page_idx].data;
}

bool MemBdevTransport::IsRamPageCommitted(size_t page_idx) const {
  // GetRamPage takes ram_pages_mu_ and bounds-checks page_idx, so an
  // out-of-range index reports "not committed" rather than reading past the end.
  return GetRamPage(page_idx) != nullptr;
}

clio::run::u64 MemBdevTransport::CommittedRamBytes() const {
  std::lock_guard<std::mutex> lock(ram_pages_mu_);
  clio::run::u64 committed = 0;
  for (const RamPage &page : ram_pages_) {
    // Every committed page costs exactly kRamPageSize, whatever fraction of it
    // the pool is actually using (see AllocRamPage).
    if (page.data != nullptr) {
      committed += kRamPageSize;
    }
  }
  return committed;
}

void MemBdevTransport::WriteBlocksCpu(const ctp::ipc::FullPtr<WriteTask>& task,
                                      char* data) {
  clio::run::u64 total_bytes_written = 0;
  clio::run::u64 data_offset = 0;

  for (size_t i = 0; i < task->blocks_.size(); ++i) {
    const Block &block = task->blocks_[i];

    clio::run::u64 remaining = task->length_ - total_bytes_written;
    if (remaining == 0) break;
    clio::run::u64 block_write_size = std::min(remaining, block.size_);

    if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
        block.offset_ + block_write_size > ram_capacity_) {
      task->return_code_ = 1;
      task->bytes_written_ = total_bytes_written;
      return;
    }

    clio::run::u64 cur_off = block.offset_;
    clio::run::u64 left = block_write_size;
    while (left > 0) {
      size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
      clio::run::u64 intra = cur_off % kRamPageSize;
      clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
      char* page = EnsureRamPage(page_idx);
      // A RAM page is PINNED host memory, and that allocation can fail --
      // it is a scarcer resource than plain DRAM. Unchecked, the null went
      // straight into the copy below: a segfault on the CPU path and
      // "MemcpyAsync CUDA Error 1: invalid argument" on the GPU one. Report
      // a short write instead, which is the same shape a full device
      // reports and which callers already handle.
      if (page == nullptr) {
        task->return_code_ = 1;
        return;
      }
      memcpy(page + intra, data + data_offset, chunk);
      cur_off += chunk;
      data_offset += chunk;
      left -= chunk;
    }

    total_bytes_written += block_write_size;
  }

  task->return_code_ = 0;
  task->bytes_written_ = total_bytes_written;
}

int MemBdevTransport::LaunchWriteBlocksGpu(const ctp::ipc::FullPtr<WriteTask>& task,
                                           char* data, void* stream,
                                           clio::run::u64& bytes_written) {
  clio::run::u64 total_bytes_written = 0;
  clio::run::u64 data_offset = 0;

  for (size_t i = 0; i < task->blocks_.size(); ++i) {
    const Block &block = task->blocks_[i];

    clio::run::u64 remaining = task->length_ - total_bytes_written;
    if (remaining == 0) break;
    clio::run::u64 block_write_size = std::min(remaining, block.size_);

    if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
        block.offset_ + block_write_size > ram_capacity_) {
      bytes_written = total_bytes_written;
      return 1;
    }

    clio::run::u64 cur_off = block.offset_;
    clio::run::u64 left = block_write_size;
    while (left > 0) {
      size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
      clio::run::u64 intra = cur_off % kRamPageSize;
      clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
      char* page = EnsureRamPage(page_idx);
      // See the CPU path: a pinned-page allocation failure must not become a
      // null destination for the copy. This is the site that actually fired
      // -- a gpu_vector flush of ~5.6M atoms exhausted pinned memory and
      // crashed the run with "invalid argument" out of cudaMemcpyAsync.
      if (page == nullptr) {
        return 1;
      }
      // Enqueue only; the caller yields and waits on the stream afterward.
      ctp::GpuApi::MemcpyAsync(page + intra, data + data_offset, chunk, stream);
      cur_off += chunk;
      data_offset += chunk;
      left -= chunk;
    }

    total_bytes_written += block_write_size;
  }

  bytes_written = total_bytes_written;
  return 0;
}

clio::run::TaskResume MemBdevTransport::WriteBlocks(ctp::ipc::FullPtr<WriteTask> task) {
  CLIO_TASK_BODY_BEGIN

  auto *ipc_mgr = CLIO_IPC;
  ctp::ipc::FullPtr<char> data_ptr = ipc_mgr->ToFullPtr(task->data_).Cast<char>();

  // A task's data pointer comes from another process; if it does not resolve
  // (unregistered/reaped segment), fail the write instead of memcpy'ing from
  // NULL — this segfaulted the whole runtime under the #807 stress test.
  if (data_ptr.ptr_ == nullptr && task->length_ > 0) {
    HLOG(kError,
         "MemBdevTransport::WriteBlocks: unresolvable data ShmPtr "
         "alloc_id=({}.{}) off={} length={} — failing with EIO",
         task->data_.alloc_id_.major_, task->data_.alloc_id_.minor_,
         task->data_.off_.load(), task->length_);
    task->return_code_ = EIO;
    task->bytes_written_ = 0;
    CLIO_CO_RETURN;
  }

  // Host source AND host pages: a synchronous host->host memcpy is fastest and
  // gains nothing from a GPU stream.
  //
  // device_backed_ has to be part of this test, not just the source pointer.
  // On a kHbm pool the PAGE is device memory, so plain memcpy into it is
  // invalid no matter where the source lives -- the host->host path would
  // fault or silently corrupt. Routing on the source alone was safe only
  // while kHbm quietly used host memory.
  if (!device_backed_ && !ctp::IsDeviceAccessible(data_ptr.ptr_)) {
    WriteBlocksCpu(task, data_ptr.ptr_);
    CLIO_CO_RETURN;
  }

  // Device source: enqueue every chunk copy asynchronously on a per-task stream
  // and yield the worker while the transfers are in flight, so concurrent write
  // tasks overlap on the copy engines instead of each blocking a worker.
  // Borrowed from the pre-created pool -- see GpuApi::BorrowStream and the
  // matching comment in ReadBlocks below.
  void *stream = ctp::GpuApi::BorrowStream();
  // Unbounded, but NOT a thread-blocker: this is a coroutine, so the yield
  // hands the worker back and other tasks keep running. That distinction is
  // the whole reason the stream-pool deadlock was on the OTHER path --
  // DeviceAwareMemcpy waits from a non-coroutine context and blocks a worker,
  // which then cannot resume the very tasks holding the streams. The error
  // semantics are deliberately left alone here (a bounded wait would have to
  // surface as an I/O failure); what was missing was any way to SEE a task
  // stuck in this loop, since it produces no stack a `pgrep`/gdb sweep can
  // spot and the scheduler counts the worker as healthy.
  for (int waits = 0; stream == nullptr; ++waits) {
    if (waits == 1000) {   // ~10s of 10ms yields
      HLOG(kWarning,
           "[stream-pool] bdev write has waited ~10s for a stream "
           "(outstanding={}). Tasks keep running -- this is a stalled task, "
           "not a wedged worker -- but a pool that never refills means "
           "something is holding streams.",
           ctp::GpuApi::StreamBorrows().load() -
               ctp::GpuApi::StreamReturns().load());
    }
    CLIO_CO_AWAIT(clio::run::yield(10.0));
    stream = ctp::GpuApi::BorrowStream();
  }
  static const bool put_prof = std::getenv("CLIO_PUT_PROF") != nullptr;
  const auto bw_t0 = std::chrono::steady_clock::now();
  clio::run::u64 bytes_written = 0;
  int rc = LaunchWriteBlocksGpu(task, data_ptr.ptr_, stream, bytes_written);
  const auto bw_t1 = std::chrono::steady_clock::now();
  if (force_sync_gpu_) {
    // Benchmark A/B: block the worker like the old synchronous path.
    ctp::GpuApi::PollSync(stream);
  } else {
    while (!ctp::GpuApi::StreamQuery(stream)) {
      CLIO_CO_AWAIT(clio::run::yield(10.0));
    }
  }
  ctp::GpuApi::ReturnStream(stream);
  if (put_prof) {
    const auto bw_t2 = std::chrono::steady_clock::now();
    auto *w = CLIO_CUR_WORKER;
    fprintf(stderr, "[bwr] worker=%u launch_us=%lld wait_us=%lld len=%llu "
            "end_us=%lld\n",
            w != nullptr ? w->GetId() : 9999u,
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(
                bw_t1 - bw_t0).count(),
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(
                bw_t2 - bw_t1).count(),
            (unsigned long long) task->length_,
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(
                bw_t2.time_since_epoch()).count());
  }

  task->return_code_ = rc;
  task->bytes_written_ = bytes_written;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void MemBdevTransport::ReadBlocksCpu(const ctp::ipc::FullPtr<ReadTask>& task,
                                     char* data) {
  clio::run::u64 total_bytes_read = 0;
  clio::run::u64 data_offset = 0;

  for (size_t i = 0; i < task->blocks_.size(); ++i) {
    const Block &block = task->blocks_[i];

    clio::run::u64 remaining = task->length_ - total_bytes_read;
    if (remaining == 0) break;
    clio::run::u64 block_read_size = std::min(remaining, block.size_);

    if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
        block.offset_ + block_read_size > ram_capacity_) {
      task->return_code_ = 1;
      task->bytes_read_ = total_bytes_read;
      return;
    }

    clio::run::u64 cur_off = block.offset_;
    clio::run::u64 left = block_read_size;
    while (left > 0) {
      size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
      clio::run::u64 intra = cur_off % kRamPageSize;
      clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
      char* page = GetRamPage(page_idx);
      char *dst = data + data_offset;
      if (page) {
        memcpy(dst, page + intra, chunk);
      } else {
        // Never-written region reads back as zeros.
        memset(dst, 0, chunk);
      }
      cur_off += chunk;
      data_offset += chunk;
      left -= chunk;
    }

    total_bytes_read += block_read_size;
  }

  task->return_code_ = 0;
  task->bytes_read_ = total_bytes_read;
}

int MemBdevTransport::LaunchReadBlocksGpu(const ctp::ipc::FullPtr<ReadTask>& task,
                                          char* data, void* stream,
                                          clio::run::u64& bytes_read) {
  clio::run::u64 total_bytes_read = 0;
  clio::run::u64 data_offset = 0;
  // CLIO_DR_LOG=1: trace every device-destination read so a corrupted frame
  // address can be matched against the copy that wrote it (stale-page hunt).
  static const bool dr_log = getenv("CLIO_DR_LOG") != nullptr;
  if (dr_log) {
    fprintf(stderr, "[dr-task] dst %p sz %llu off %llu\n", (void *)data,
            (unsigned long long)task->length_,
            (unsigned long long)(task->blocks_.empty()
                                     ? 0
                                     : task->blocks_[0].offset_));
  }

  for (size_t i = 0; i < task->blocks_.size(); ++i) {
    const Block &block = task->blocks_[i];

    clio::run::u64 remaining = task->length_ - total_bytes_read;
    if (remaining == 0) break;
    clio::run::u64 block_read_size = std::min(remaining, block.size_);

    if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
        block.offset_ + block_read_size > ram_capacity_) {
      bytes_read = total_bytes_read;
      return 1;
    }

    clio::run::u64 cur_off = block.offset_;
    clio::run::u64 left = block_read_size;
    while (left > 0) {
      size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
      clio::run::u64 intra = cur_off % kRamPageSize;
      clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
      char* page = GetRamPage(page_idx);
      char *dst = data + data_offset;
      // dst is device memory here; enqueue the copy (or a zero-fill for a
      // never-written region) on the stream without waiting.
      if (page) {
        // Device pointer in, device pointer out -- one D2D copy, no host
        // staging. This used to bounce D2H+H2D through a mutex-serialized
        // pinned slab because an indefinitely resident faulting kernel
        // occupied every SM and starved the intra-device copy forever.
        // Yieldable kernels remove that premise: a faulting block SUSPENDS
        // and the kernel EXITS, so nothing is resident while this runs.
        // The bounce is not kept as a fallback -- a silent host detour would
        // hide exactly the regression that would matter here.
        ctp::GpuApi::MemcpyAsync(dst, page + intra, chunk, stream);
      } else {
        ctp::GpuApi::MemsetAsync(dst, 0, chunk, stream);
      }
      cur_off += chunk;
      data_offset += chunk;
      left -= chunk;
    }

    total_bytes_read += block_read_size;
  }

  bytes_read = total_bytes_read;
  return 0;
}

clio::run::TaskResume MemBdevTransport::ReadBlocks(ctp::ipc::FullPtr<ReadTask> task) {
  CLIO_TASK_BODY_BEGIN

  auto *ipc_mgr = CLIO_IPC;
  ctp::ipc::FullPtr<char> data_ptr = ipc_mgr->ToFullPtr(task->data_).Cast<char>();

  // Mirror of the WriteBlocks guard: never memset/memcpy into an
  // unresolvable destination pointer.
  if (data_ptr.ptr_ == nullptr && task->length_ > 0) {
    HLOG(kError,
         "MemBdevTransport::ReadBlocks: unresolvable data ShmPtr "
         "alloc_id=({}.{}) off={} length={} — failing with EIO",
         task->data_.alloc_id_.major_, task->data_.alloc_id_.minor_,
         task->data_.off_.load(), task->length_);
    task->return_code_ = EIO;
    task->bytes_read_ = 0;
    CLIO_CO_RETURN;
  }

  // Host destination AND host pages: synchronous host<->host copy.
  //
  // As on the write side, device_backed_ must be part of the test: on a kHbm
  // pool the SOURCE page is device memory, so memcpy out of it is invalid
  // however the destination is allocated.
  if (!device_backed_ && !ctp::IsDeviceAccessible(data_ptr.ptr_)) {
    ReadBlocksCpu(task, data_ptr.ptr_);
    CLIO_CO_RETURN;
  }

  // Device destination: enqueue async copies on a per-task stream and yield
  // while they run.
  // Borrowed from a pre-created pool, never created here: creating a stream
  // while a kernel is resident blocks until that kernel finishes, and the
  // kernels this serves spin until this very read completes. Yield until one
  // frees up rather than making a new one. See GpuApi::BorrowStream.
  void *stream = ctp::GpuApi::BorrowStream();
  // Unbounded, but NOT a thread-blocker: this is a coroutine, so the yield
  // hands the worker back and other tasks keep running. That distinction is
  // the whole reason the stream-pool deadlock was on the OTHER path --
  // DeviceAwareMemcpy waits from a non-coroutine context and blocks a worker,
  // which then cannot resume the very tasks holding the streams. The error
  // semantics are deliberately left alone here (a bounded wait would have to
  // surface as an I/O failure); what was missing was any way to SEE a task
  // stuck in this loop, since it produces no stack a `pgrep`/gdb sweep can
  // spot and the scheduler counts the worker as healthy.
  for (int waits = 0; stream == nullptr; ++waits) {
    if (waits == 1000) {   // ~10s of 10ms yields
      HLOG(kWarning,
           "[stream-pool] bdev read has waited ~10s for a stream "
           "(outstanding={}). Tasks keep running -- this is a stalled task, "
           "not a wedged worker -- but a pool that never refills means "
           "something is holding streams.",
           ctp::GpuApi::StreamBorrows().load() -
               ctp::GpuApi::StreamReturns().load());
    }
    CLIO_CO_AWAIT(clio::run::yield(10.0));
    stream = ctp::GpuApi::BorrowStream();
  }
  clio::run::u64 bytes_read = 0;
  int rc = LaunchReadBlocksGpu(task, data_ptr.ptr_, stream, bytes_read);
  if (force_sync_gpu_) {
    // Benchmark A/B: block the worker like the old synchronous path.
    ctp::GpuApi::PollSync(stream);
  } else {
    while (!ctp::GpuApi::StreamQuery(stream)) {
      CLIO_CO_AWAIT(clio::run::yield(10.0));
    }
  }
  ctp::GpuApi::ReturnStream(stream);

  task->return_code_ = rc;
  task->bytes_read_ = bytes_read;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int MemBdevTransport::DirectRead(clio::run::u64 off, clio::run::u64 size,
                                 char* dst) {
  if (size == 0) return 0;
  if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
      off + size > ram_capacity_) {
    return -1;
  }
  // Device-backed tiers used to refuse this path unconditionally ("its D2D
  // copies have their own scheduling constraints") and that refusal was,
  // measured, the single largest cost in the eternia fault path: with every
  // page resident in the hbm tier, EVERY get fell through to the dispatched
  // task route at ~264 us avg (evchan get_total; read_await 263 us of it),
  // while the direct-read channel stayed at n=0. The constraint the old
  // comment gestured at is real but belongs to a different design: an
  // intra-device D2D memcpy may be scheduled like a kernel, so a workload
  // that faults FROM A RESIDENT SPINNING KERNEL could see the copy never
  // schedule and PollSync spin its worker. The yieldable fault path -- the
  // only one that does not already deadlock for other reasons (see
  // HoldPageYield) -- services faults BETWEEN rounds with no kernel
  // resident, where a D2D is as safe as the H2D below. CLIO_DIRECT_READ_DEV=0
  // restores the old refusal for anything still faulting from a resident
  // kernel.
  static const bool dev_direct = [] {
    const char *e = getenv("CLIO_DIRECT_READ_DEV");
    return e == nullptr || e[0] != '0';
  }();
  if (device_backed_ && !dev_direct) return -1;

  const bool dev_dst = ctp::IsDeviceAccessible(dst);
  // The stream serves any copy with a device side: device destination, or a
  // device-backed SOURCE page (GetRamPage returns raw device pointers then,
  // and memcpy from device memory is invalid however dst is allocated).
  const bool use_stream = dev_dst || device_backed_;
  // CLIO_DR_LOG=1: trace device-destination direct reads (stale-page hunt).
  static const bool dr_log = getenv("CLIO_DR_LOG") != nullptr;
  if (dr_log && use_stream) {
    fprintf(stderr, "[dr-direct] dst %p sz %llu off %llu\n", (void *)dst,
            (unsigned long long)size, (unsigned long long)off);
  }
  void* stream = nullptr;
  if (use_stream) {
    // Borrowed, never created (creating a stream needs the context write lock
    // a resident faulting kernel holds — see ReadBlocks). If none is free
    // RIGHT NOW, fall back to the task path rather than spin on the caller's
    // fiber.
    stream = ctp::GpuApi::BorrowStream();
    if (stream == nullptr) return -1;
  }

  clio::run::u64 cur_off = off;
  clio::run::u64 left = size;
  clio::run::u64 data_offset = 0;
  while (left > 0) {
    size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
    clio::run::u64 intra = cur_off % kRamPageSize;
    clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
    // NEVER LET ONE CUDA COPY CROSS A REGISTRATION-SPAN BOUNDARY. The SHM
    // tier is pinned in populate_unit_ quanta as separate cudaHostRegister
    // calls, and CUDA requires a copy's whole range to lie within ONE
    // registration -- a range spanning two ADJACENT pinned spans fails with
    // "invalid argument" (measured: sync and async, base attributes clean,
    // rlimit unlimited). A tier that fits one span never crosses, which is
    // why small decks were immune. Split at the quanta like we already split
    // at page boundaries.
    if (shm_backed_ && populate_unit_ != 0) {
      const clio::run::u64 span_left =
          populate_unit_ - (cur_off % populate_unit_);
      if (chunk > span_left) chunk = span_left;
    }
    char* page = GetRamPage(page_idx);
    char* d = dst + data_offset;
    if (page != nullptr && use_stream) {
      // Direction inferred (cudaMemcpyDefault): covers H2D, D2H and the
      // device-backed tier's D2D with the same call.
      ctp::GpuApi::MemcpyAsync(d, page + intra, chunk, stream);
    } else if (page != nullptr) {
      std::memcpy(d, page + intra, chunk);
    } else if (dev_dst) {
      ctp::GpuApi::MemsetAsync(d, 0, chunk, stream);
    } else {
      std::memset(d, 0, chunk);
    }
    cur_off += chunk;
    data_offset += chunk;
    left -= chunk;
  }

  if (use_stream) {
    // Copy-engine work only — safe to block on even with a faulting kernel
    // resident (kernels block later LAUNCHES, not DMA).
    const unsigned long long ev_s0 = clio::run::CycleNow();
    ctp::GpuApi::PollSync(stream);   // never block in driver sync
    ctp::GpuApi::ReturnStream(stream);
    clio_evlat_add(3, clio::run::CycleNow() - ev_s0);  // ch3: DirectRead sync portion
  }
  return 0;
}

int MemBdevTransport::DirectWrite(clio::run::u64 off, clio::run::u64 size,
                                  const char* src, void** pending_stream) {
  if (pending_stream != nullptr) *pending_stream = nullptr;
  if (size == 0) return 0;
  if (ram_capacity_ != std::numeric_limits<clio::run::u64>::max() &&
      off + size > ram_capacity_) {
    return -1;
  }
  // Same device-tier gate as DirectRead, same rationale: an intra-device
  // copy issued from a fault serviced BETWEEN kernel rounds is safe; the
  // env knob restores the refusal for anything still faulting from a
  // resident kernel.
  static const bool dev_direct = [] {
    const char *e = getenv("CLIO_DIRECT_READ_DEV");
    return e == nullptr || e[0] != '0';
  }();
  if (device_backed_ && !dev_direct) return -1;

  const bool dev_src = ctp::IsDeviceAccessible(const_cast<char *>(src));
  const bool use_stream = dev_src || device_backed_;
  void* stream = nullptr;
  if (use_stream) {
    // Borrowed, never created; none free right now = task path, not a spin.
    stream = ctp::GpuApi::BorrowStream();
    if (stream == nullptr) return -1;
  }

  clio::run::u64 cur_off = off;
  clio::run::u64 left = size;
  clio::run::u64 data_offset = 0;
  while (left > 0) {
    size_t page_idx = static_cast<size_t>(cur_off / kRamPageSize);
    clio::run::u64 intra = cur_off % kRamPageSize;
    clio::run::u64 chunk = std::min<clio::run::u64>(left, kRamPageSize - intra);
    // NEVER LET ONE CUDA COPY CROSS A REGISTRATION-SPAN BOUNDARY. The SHM
    // tier is pinned in populate_unit_ quanta as separate cudaHostRegister
    // calls, and CUDA requires a copy's whole range to lie within ONE
    // registration -- a range spanning two ADJACENT pinned spans fails with
    // "invalid argument" (measured: sync and async, base attributes clean,
    // rlimit unlimited). A tier that fits one span never crosses, which is
    // why small decks were immune. Split at the quanta like we already split
    // at page boundaries.
    if (shm_backed_ && populate_unit_ != 0) {
      const clio::run::u64 span_left =
          populate_unit_ - (cur_off % populate_unit_);
      if (chunk > span_left) chunk = span_left;
    }
    // Ensure, not Get: a write ALLOCATES the page it lands in.
    char* page = EnsureRamPage(page_idx);
    if (page == nullptr) {
      if (use_stream) {
        ctp::GpuApi::PollSync(stream);
        ctp::GpuApi::ReturnStream(stream);
      }
      return -1;
    }
    const char* s = src + data_offset;
    if (use_stream) {
      ctp::GpuApi::MemcpyAsync(page + intra, s, chunk, stream);
    } else {
      std::memcpy(page + intra, s, chunk);
    }
    cur_off += chunk;
    data_offset += chunk;
    left -= chunk;
  }

  if (use_stream) {
    if (pending_stream != nullptr) {
      // Hand the in-flight stream to the caller: a coroutine caller yields
      // during the DMA instead of this function busy-spinning the worker,
      // which is what lets that worker run OTHER puts under the copy.
      *pending_stream = stream;
      return 0;
    }
    const unsigned long long ev_s0 = clio::run::CycleNow();
    ctp::GpuApi::PollSync(stream);
    ctp::GpuApi::ReturnStream(stream);
    clio_evlat_add(3, clio::run::CycleNow() - ev_s0);
  }
  return 0;
}

} // namespace clio::run::bdev
