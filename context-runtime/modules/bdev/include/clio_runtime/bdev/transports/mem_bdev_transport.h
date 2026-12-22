/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 */

#ifndef CLIO_BDEV_MEM_TRANSPORT_H_
#define CLIO_BDEV_MEM_TRANSPORT_H_

#include <clio_runtime/bdev/transports/bdev_transport.h>
#include <clio_runtime/bdev/transports/block_allocator.h>
// Must follow the runtime headers above: posix_shm_mmap.h needs the memory
// backend base types they pull in.
#include <clio_ctp/memory/backend/posix_shm_mmap.h>
#include <atomic>
#include <limits>
#include <mutex>
#include <string>

namespace clio::run::bdev {

class MemBdevTransport : public BdevTransport {
 public:
  MemBdevTransport() = default;
  ~MemBdevTransport() override { Destroy(); }

  bool Init(const CreateParams& params, const std::string& pool_name,
            Runtime* runtime) override;
  void Destroy() override;

  bool AllocateBlocks(size_t size, int worker_id, std::vector<Block>& blocks) override;
  /** Pick blocks; report in `need` how far the mapping must be populated
   *  first (0: already populated). See BdevTransport. */
  bool AllocateBlocksDeferred(size_t size, int worker_id,
                              std::vector<Block>& blocks,
                              clio::run::u64* need) override;
  /** Populate the mapping up to `end` (blocks; run off the worker), and
   *  one unit beyond it in the background. */
  bool EnsureBacked(clio::run::u64 end) override;
  /** Free the blocks if !backed_ok; population never fails an allocation. */
  void FinishAllocate(bool backed_ok, int worker_id,
                      std::vector<Block>& blocks) override;
  void FreeBlocks(int worker_id, const std::vector<Block>& blocks) override;

  clio::run::TaskResume WriteBlocks(ctp::ipc::FullPtr<WriteTask> task) override;
  clio::run::TaskResume ReadBlocks(ctp::ipc::FullPtr<ReadTask> task) override;

  clio::run::u64 GetCapacity() const override { return allocator_.GetCapacity(); }
  clio::run::u64 GetRemainingSize() const override { return allocator_.GetRemainingSize(); }

  /**
   * Synchronous single-extent read, callable from ANY worker fiber — the
   * fault-chain level-collapse entry (see clio_direct_read in the core lib).
   * No task, no coroutine, no yield: host destinations memcpy inline; device
   * destinations enqueue on a borrowed stream and block on it (~45 µs for a
   * pinned-tier page vs ~500 µs of await-resume latency on the task path).
   *
   * @return 0 on success; nonzero → caller must fall back to the task path
   *         (device-backed tier, out of bounds, or no stream available).
   */
  int DirectRead(clio::run::u64 off, clio::run::u64 size, char* dst);
  /** Write-side twin of DirectRead: in-process write of a tier-resident
   *  range, no dispatched task. Nonzero = use the task path. When
   *  `pending_stream` is non-null a GPU-involved copy is returned STILL IN
   *  FLIGHT through it; the caller polls it done and returns the stream. */
  int DirectWrite(clio::run::u64 off, clio::run::u64 size, const char* src,
                  void** pending_stream = nullptr);

  /** Device base of a kHbm tier (nullptr otherwise) — zero-copy mapping. */
  char *DeviceBase() const { return device_backed_ ? device_base_ : nullptr; }

  /**
   * Whether RAM page `page_idx` has been committed (its backing memory
   * allocated) yet.
   *
   * A pool commits pages either up front, at Init (AllocPolicy::kEager, and
   * kAuto on a sized pool), or one page at a time on first touch (kLazy, and
   * any unsized pool). This reports which has happened for a given page without
   * saying anything about where or how that page is stored. A page_idx past the
   * end of the pool is simply not committed.
   *
   * @param page_idx Index of the page: page i backs pool offsets
   *                 [i * RamPageSizeBytes(), (i + 1) * RamPageSizeBytes()).
   * @return true iff that page's memory is currently allocated.
   */
  bool IsRamPageCommitted(size_t page_idx) const;

  /**
   * Host memory this bdev has actually committed so far, in bytes — the sum of
   * its committed pages.
   *
   * This is a pool's true RAM footprint, which the AllocPolicy knob now decides
   * both the size and the timing of: an eager pool has already taken its whole
   * declared capacity out of host DRAM by the time Init returns, while a lazy
   * pool of the identical declared capacity may still be holding nothing and
   * will grow a page at a time under load. "How much has this pool actually
   * committed?" is therefore an operational question — the declared capacity no
   * longer answers it — and this is what answers it.
   *
   * Note the value is page-granular: a committed page costs RamPageSizeBytes()
   * regardless of how much of it is in use, so a sized pool commits its
   * capacity rounded up to a whole number of pages.
   *
   * @return Bytes of host memory currently committed by this bdev.
   */
  clio::run::u64 CommittedRamBytes() const;

  /**
   * Size of one RAM page, in bytes. Pool offset `off` falls in page
   * `off / RamPageSizeBytes()`.
   */
  static constexpr size_t RamPageSizeBytes() { return kRamPageSize; }

 private:
  StandardBlockAllocator allocator_;
  clio::run::u64 ram_capacity_{0};
  BdevType bdev_type_{BdevType::kRam};

  // Benchmark-only knob (env CLIO_BDEV_FORCE_SYNC): when set, the device copy
  // path blocks the worker on cudaStreamSynchronize right after enqueueing —
  // reproducing the old synchronous behaviour — instead of yield-polling the
  // stream. Lets one binary A/B the worker-block-vs-yield change over an
  // identical device workload. Off in all normal operation.
  bool force_sync_gpu_{false};

  static constexpr size_t kRamPageSize = 1ULL << 30; // 1 GiB pages

 public:
  /**
   * Header at the start of a RAM bdev's shared-memory segment (issue #783).
   *
   * Lets a client sanity-check a segment it attached by NAME before trusting
   * any offset in it. POD, fixed layout, no pointers.
   */
  struct ShmRamHeader {
    static constexpr clio::run::u32 kVersion = 1;
    clio::run::u32 version_;
    clio::run::u32 ready_;      /**< 0 until the mapping is usable */
    clio::run::u64 capacity_;   /**< bytes of addressable device space */
    clio::run::u64 data_off_;   /**< offset from header start to byte 0 */
    clio::run::u64 reserved_[5];
  };

  /**
   * Deterministic segment name for a node-local RAM bdev.
   *
   * Derived purely from (runtime pid, pool id) so a client can construct it
   * from information it already has -- the server pid from ClientConnect and
   * the target pool id carried in each cached block descriptor. That removes
   * any need to publish a name or a page table separately.
   */
  static std::string ShmSegmentName(clio::run::u32 server_pid,
                                    const clio::run::PoolId &pool_id) {
    return "clio_rambdev_" + std::to_string(server_pid) + "_" +
           std::to_string(pool_id.major_) + "_" +
           std::to_string(pool_id.minor_);
  }

 private:
  // issue #783: when this is a node-local kRam device, its bytes live in a
  // dedicated shared-memory segment so client processes can read blob payloads
  // directly instead of paying a round-trip.
  //
  // The whole capacity is mapped as ONE contiguous sparse region rather than a
  // page table: these segments are memfd-backed, so an untouched reservation
  // costs nothing, and a flat mapping means a reader resolves a block offset
  // with an addition instead of chasing an index. kRamPageSize is retained
  // only to keep the existing paged call sites unchanged.
  /** Create the shared-memory backing for a node-local RAM device. */
  void InitShmBacking(const clio::run::PoolId &pool_id);
  /** Interleave the shared pages over NUMA nodes before any pre-fault, which
   *  would otherwise put them all on one node (CLIO_NUMA_INTERLEAVE=0: off). */
  void InterleavePages();

  /**
   * True if this page's START lies inside the shared mapping.
   *
   * Deliberately NOT "the whole 1 GiB page fits": a device smaller than one
   * page has a partial page 0, and requiring the full page rejected it --
   * which silently pushed every RAM bdev back to the private heap and broke
   * direct payload reads. Callers clamp their access within the device
   * capacity, and the mapping is sized to cover it (see kBackendHeaderSlack).
   */
  bool ShmPageInBounds(size_t page_idx) const {
    if (kRamPageSize != 0 && page_idx > shm_usable_ / kRamPageSize) {
      return false;  // guards the multiply below from overflowing
    }
    return page_idx * kRamPageSize < shm_usable_;
  }

  ctp::ipc::PosixShmMmap shm_backend_;
  size_t shm_usable_ = 0;  /**< bytes of device space actually mapped */
  char *shm_base_ = nullptr;       /**< byte 0 of device space, or nullptr */
  ShmRamHeader *shm_header_ = nullptr;
  bool shm_backed_ = false;
  std::string shm_name_;

  /**
   * kHbm backing: ONE cudaMalloc'd device buffer covering the whole capacity,
   * indexed exactly like the SHM mapping (page N is an offset, not a separate
   * allocation).
   *
   * BdevType::kHbm has always been documented as "GPU High-Bandwidth Memory
   * via cudaMalloc (device memory)", but nothing ever allocated it: kHbm fell
   * through to the same `new char[]` as a plain RAM device, so a configured
   * GPU tier was host memory wearing a different name. Every measurement that
   * assumed a fast device tier and a slow spill tier was really measuring host
   * against host.
   *
   * One allocation rather than per-page: cudaMalloc is a synchronizing call,
   * and paying it per 1 GiB page during a write would stall every stream in
   * flight.
   */
  char *device_base_ = nullptr;
  size_t device_usable_ = 0;
  bool device_backed_ = false;

  /** @return true if `page_idx` lies inside the device allocation. */
  bool DevicePageInBounds(size_t page_idx) const {
    if (kRamPageSize != 0 && page_idx > device_usable_ / kRamPageSize) {
      return false;  // guards the multiply below from overflowing
    }
    return page_idx * kRamPageSize < device_usable_;
  }

  /** Allocate the device buffer for a kHbm pool. Best-effort: a host with no
   *  usable GPU keeps the previous host-memory behaviour. */
  void InitDeviceBacking();

  // Incremental population of the sparse SHM mapping (SystemInfo::BulkFault).
  // First-touch demand faulting made cold placement ~20x slower than warm on
  // WSL2 (one #PF per 4KB of memcpy), so an allocation that reaches past this
  // watermark first bulk-faults the mapping up to round_up(its end, unit).
  // The task path does that on a BlockingOffload thread while the task
  // yields (synchronous on the worker it stalled every task queued behind it,
  // ~130 ms per 64 MiB on ares), then starts the next unit in the
  // background; the inline path hands such allocations to the task path.
  // The watermark advances only once the pages are in, under populate_mu_,
  // so no allocation writes pages still being faulted. Committed memory
  // stays <= round_up(allocation high-water mark, unit) + unit.
  clio::run::u64 populate_unit_ = 64ULL << 20;
  /** Bytes [0, populated_bytes_) of the mapping are populated. */
  std::atomic<clio::run::u64> populated_bytes_{0};
  /** One populator at a time. */
  std::mutex populate_mu_;
  /** A span is populated by this many threads at once. */
  static constexpr clio::run::u64 kPopulatePieces = 4;
  /** No population thread covers less than this (bytes). */
  static constexpr clio::run::u64 kPopulatePieceMin = 4ULL << 20;
  /** Population running now (Destroy waits for it). */
  std::atomic<int> populate_inflight_{0};
  /**
   * @param end end offset an allocation reaches
   * @return true if [0, end) is not fully populated yet
   */
  bool NeedsPopulate(clio::run::u64 end) const;
  /** Populate (and, with a GPU, pin) the mapping up to round_up(end, unit).
   *  Blocks for the duration; thread-safe. */
  void PopulateTo(clio::run::u64 end);
  /**
   * Bulk-fault [base, base + len) with kPopulatePieces threads.
   * @param base start of the span
   * @param len length of the span in bytes
   */
  void BulkFaultParallel(char *base, clio::run::u64 len);
  /**
   * Register [base, base + len) for async GPU DMA (no-op without a GPU).
   * @param base start of the span
   * @param len length of the span in bytes
   */
  void PinSpan(char *base, clio::run::u64 len);
  /** Block until no population is running. */
  void WaitPopulated();
  /** SHM spans PopulateTo pinned for async GPU DMA; unpinned in
   *  Destroy() before the mapping is torn down. */
  std::mutex pinned_spans_mu_;
  std::vector<std::pair<char *, size_t>> pinned_spans_;

  // A lazily-allocated RAM page. A kPinned pool allocates page-locked host
  // memory through GpuApi (cudaMallocHost / hipHostMalloc / sycl::malloc_host)
  // so GPU DMA runs truly asynchronously and concurrent transfers overlap;
  // every other pool — and any build or host without a usable GPU backend —
  // uses ordinary pageable `new char[]`. The `pinned` flag records which
  // allocator owns `data` so it is released through the matching free path.
  //
  // A pool created with an explicit total_size_ has every page allocated and
  // zeroed in Init() (see PreallocateRamPages); a pool created with
  // total_size_ == 0 falls back to DefaultRamCapacityBytes(), which is too large
  // to commit eagerly, and allocates lazily in EnsureRamPage instead.
  struct RamPage {
    char* data = nullptr;
    bool pinned = false;
  };

  mutable std::mutex ram_pages_mu_;
  std::vector<RamPage> ram_pages_;

  // Allocate every page of a sized pool up front and zero it, so neither the
  // allocation nor the first-touch page fault lands in the I/O path. For kPinned
  // this removes a ~550 ms cudaMallocHost stall from the first write to each
  // 1 GiB page; for kRam it removes the 4 KiB-at-a-time faulting that pins a GPU
  // D2H to the cold-pageable floor. Zeroing also keeps "never written reads back
  // as zeros" true now that a live page is no longer distinguishable by a null
  // pointer. Assumes ram_capacity_ and bdev_type_ are already set.
  void PreallocateRamPages();

  // Allocate `page` in place if it is empty, choosing pinned vs pageable from
  // bdev_type_. Caller must hold ram_pages_mu_ (or be Init, pre-publication).
  char* AllocRamPage(RamPage& page);
  char* EnsureRamPage(size_t page_idx);
  char* GetRamPage(size_t page_idx) const;
  static void FreeRamPage(RamPage& page);

  // Host-source / host-dest copies: fully synchronous, set the task's result
  // fields directly. A host->host memcpy cannot be accelerated by a GPU stream.
  void WriteBlocksCpu(const ctp::ipc::FullPtr<WriteTask>& task, char* data);
  void ReadBlocksCpu(const ctp::ipc::FullPtr<ReadTask>& task, char* data);

  // Device-source / device-dest copies: enqueue every chunk on `stream` without
  // waiting, so the caller can yield the worker while the transfers run. Return
  // the transport return_code_ (0 = ok, 1 = capacity exceeded) and report the
  // number of bytes actually enqueued via the out-parameter. The caller waits on
  // the stream before publishing the result.
  int LaunchWriteBlocksGpu(const ctp::ipc::FullPtr<WriteTask>& task, char* data,
                           void* stream, clio::run::u64& bytes_written);
  int LaunchReadBlocksGpu(const ctp::ipc::FullPtr<ReadTask>& task, char* data,
                          void* stream, clio::run::u64& bytes_read);
};

} // namespace clio::run::bdev

#endif // CLIO_BDEV_MEM_TRANSPORT_H_
