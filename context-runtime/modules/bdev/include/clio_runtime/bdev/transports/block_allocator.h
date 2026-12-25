/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * ...
 */

#ifndef CLIO_BDEV_BLOCK_ALLOCATOR_H_
#define CLIO_BDEV_BLOCK_ALLOCATOR_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/bdev/bdev_tasks.h>
#include <clio_runtime/comutex.h>
#include <atomic>
#include <map>
#include <mutex>
#include <vector>
#include <iterator>
#include <set>

namespace clio::run::bdev {

// Free-list bucket sizes. MUST match kBlockSizes[] in block_allocator.cc.
// Sub-4KB buckets (issue #862): a ~1KB blob no longer pins a whole 4KB block
// on byte-addressable tiers — the RAM bdev allocates at 512B granularity (see
// mem_bdev_transport.cc); device-aligned tiers (file O_DIRECT) keep a 4KB
// alignment quantum, so their requests still round up past the small buckets.
enum class BlockSizeCategory : clio::run::u32 {
  k512B = 0,
  k1KB = 1,
  k2KB = 2,
  k4KB = 3,
  k16KB = 4,
  k32KB = 5,
  k64KB = 6,
  k128KB = 7,
  k1MB = 8,
  kMaxCategories = 9
};

extern const size_t kBlockSizes[];

/**
 * Coalescing free-extent index shared by every worker (issue #1333).
 *
 * Freed space is kept as maximal extents: a free merges with the extents on
 * either side, so 4 KiB blocks freed next to each other become one extent a
 * later 1 MiB request can take whole. The old design filed every freed block
 * in a per-worker, per-size-class list and never merged them; after small-I/O
 * churn a 1 MiB write was assembled from 256 scattered 4 KiB blocks and hit
 * the device as 256 separate writes (~4x slower on NVMe).
 *
 * Two indexes over the same extents: by offset (merge on free) and by
 * (length, offset) (best fit on allocate). All offsets/lengths are physical
 * footprints in allocator-alignment units. One CoMutex guards both; every
 * operation is O(log n) and never yields while holding it.
 */
class GlobalBlockMap {
 public:
  GlobalBlockMap();
  /** Kept for API compatibility; the index is shared, not per worker. */
  void Init(size_t num_workers);
  /** Best fit: take the smallest free extent >= footprint, split off the
   *  rest. On success block = {offset, footprint, type of footprint}. */
  bool AllocateBlock(int worker, size_t footprint, Block& block);
  /**
   * Like AllocateBlock, but the block starts on a multiple of `align`.
   * Takes the smallest free extent that holds an aligned run of `footprint`
   * bytes; the unaligned head and the tail of that extent stay free.
   * @param footprint physical bytes wanted
   * @param align required alignment of the block's offset in bytes (> 0)
   * @param block out: {aligned offset, footprint, type of footprint}
   * @return false if no free extent holds such a run
   */
  bool AllocateAlignedBlock(size_t footprint, clio::run::u64 align,
                            Block& block);
  /** Take the LARGEST free extent, clipped to max_bytes (the remainder stays
   *  free), so a request assembled from pieces uses as few as possible. */
  bool AllocateAnyUpTo(int worker, size_t max_bytes, Block& block);
  /** Return [offset_, offset_ + size_) (size_ = footprint), merging with
   *  adjacent free extents. */
  bool FreeBlock(int worker, Block& block);
  /** Return a free range (recovery). Same as FreeBlock. */
  void SeedFreeRange(clio::run::u64 offset, clio::run::u64 size);
  /** While the highest free extent [start, end) is accepted by
   *  retract(start, end) (run under the index lock), remove it -- hands the
   *  heap's free tail back to the bump cursor. @return true if any removed. */
  template <typename Fn>
  bool RetractTail(Fn&& retract);
  /** Map an I/O size to its block-size category, or -1 if larger than all. */
  static int FindBlockType(size_t io_size);
  /** Total free bytes and extent count (stats / tests). */
  clio::run::u64 FreeBytes();
  size_t NumExtents();

 private:
  void InsertLocked(clio::run::u64 off, clio::run::u64 len);
  void EraseLocked(std::map<clio::run::u64, clio::run::u64>::iterator it);
  void AddLocked(clio::run::u64 off, clio::run::u64 len);
  clio::run::CoMutex mu_;
  std::map<clio::run::u64, clio::run::u64> by_off_;                 // off -> len
  std::set<std::pair<clio::run::u64, clio::run::u64>> by_size_;     // (len, off)
  clio::run::u64 free_bytes_ = 0;
};

template <typename Fn>
bool GlobalBlockMap::RetractTail(Fn&& retract) {
  bool any = false;
  clio::run::ScopedCoMutex lock(mu_);
  for (;;) {
    if (by_off_.empty()) return any;
    auto last = std::prev(by_off_.end());
    const clio::run::u64 start = last->first;
    const clio::run::u64 end = start + last->second;
    if (!retract(start, end)) return any;
    EraseLocked(last);
    any = true;
  }
}


/**
 * Heap allocator for new blocks
 */
class Heap {
 public:
  Heap();

  void Init(clio::run::u64 total_size, clio::run::u32 alignment = 4096);
  bool Allocate(size_t block_size, int block_type, Block& block);
  /**
   * Like Allocate, but the block starts on a multiple of `align`. The bytes
   * skipped to reach that boundary are reported so the caller can return
   * them to the free index.
   * @param block_size bytes wanted (rounded up to the heap alignment)
   * @param block_type size category recorded in the block
   * @param align required alignment of the block's offset in bytes (> 0)
   * @param block out: the block, at an aligned offset
   * @param gap_off out: start of the skipped range
   * @param gap_len out: length of the skipped range (0 = none)
   * @return false if the heap has no room
   */
  bool AllocateAligned(size_t block_size, int block_type, clio::run::u64 align,
                       Block& block, clio::run::u64* gap_off,
                       clio::run::u64* gap_len);
  clio::run::u64 GetRemainingSize() const;

  /**
   * Move the bump cursor to `cursor` (used on recovery: past every live
   * block, so the heap can never hand out a live offset).
   * @param cursor New bump offset in bytes
   */
  void SetCursor(clio::run::u64 cursor) { heap_.store(cursor); }
  /**
   * Move the cursor back from `end` to `start` iff it is exactly `end`: the
   * free extent [start, end) is the heap's tail and becomes untouched heap
   * again. A concurrent Allocate that already advanced the cursor makes the
   * CAS fail, so a byte is never both free and handed out.
   */
  bool Retract(clio::run::u64 start, clio::run::u64 end) {
    clio::run::u64 expected = end;
    return heap_.compare_exchange_strong(expected, start);
  }
  clio::run::u64 GetCursor() const { return heap_.load(); }
  /** Set where the heap ends (recovery; nothing may be allocating). */
  void SetEnd(clio::run::u64 end) { total_size_ = end; }

 private:
  std::atomic<clio::run::u64> heap_;
  clio::run::u64 total_size_;
  clio::run::u32 alignment_;
};

/**
 * Standard Allocator containing GlobalBlockMap and Heap
 */
class StandardBlockAllocator {
 public:
  StandardBlockAllocator() : alignment_(4096), capacity_(0) {}

  void Init(size_t num_workers, clio::run::u64 capacity, clio::run::u32 alignment) {
    capacity_ = capacity;
    address_end_ = capacity;
    spare_.store(0);
    alignment_ = alignment;
    global_block_map_.Init(num_workers);
    heap_.Init(capacity, alignment);
  }

  /**
   * Allocate blocks holding `size` bytes in total, all or nothing.
   * @param size bytes wanted (rounded up to the alignment)
   * @param worker_id the requesting worker
   * @param blocks out: the blocks, appended
   * @param leave_free fail unless this many bytes stay free afterwards. Holds
   *        against concurrent requests that pass it too; near the limit one
   *        of those may fail although it alone would have fitted.
   * @return whether it was allocated
   */
  bool AllocateBlocks(size_t size, int worker_id, std::vector<Block>& blocks,
                      clio::run::u64 leave_free = 0);

  /**
   * Start every block of at least `align` bytes on a multiple of `align`.
   *
   * For devices whose backend stores data in fixed units (a DAOS file's
   * chunks, which are also its erasure-coding stripes): a block that
   * straddles two units costs two partial-unit writes instead of one whole
   * one. Smaller blocks are placed as before and fill the gaps this leaves.
   * @param align unit size in bytes; 0 (default) turns the rule off
   */
  void SetLargeBlockAlign(clio::run::u64 align) { large_align_ = align; }

  /**
   * Keep up to `bytes` allocatable on a device that is found full. When the
   * live extents are recovered (InitFromLive) and leave less than that free,
   * the device is extended past its capacity by what is missing. The extra
   * bytes stop counting as soon as as much is freed, and never come back
   * before the next recovery. Call it before InitFromLive.
   * @param bytes how much must be free; 0 (default) turns it off
   */
  void SetSpare(clio::run::u64 bytes) { spare_max_ = bytes; }
  /** @return bytes the device may currently use past its capacity */
  clio::run::u64 GetSpare() const { return spare_.load(); }
  /** @return end of the offsets that may hold data: the capacity, or further
   *          while the device is extended or a live extent lies past it */
  clio::run::u64 GetAddressEnd() const { return address_end_; }
  /** @return physical bytes allocated */
  clio::run::u64 GetAllocatedBytes() const { return allocated_bytes_.load(); }

  /**
   * Rebuild the allocator from a recovered set of live extents (after Init).
   * The heap cursor moves past the highest live byte, every gap below it is
   * returned to the free list, and the live bytes are charged as allocated,
   * so no live extent is ever handed out again and freed space is reused.
   * @param live Live extents as (offset, size) pairs; sizes may be unaligned
   */
  void InitFromLive(
      const std::vector<std::pair<clio::run::u64, clio::run::u64>>& live);

  /**
   * Like InitFromLive, for an allocator that already holds recovered state:
   * forget it first. Nothing may be allocating meanwhile.
   * @param live Live extents as (offset, size) pairs
   */
  void RebuildFromLive(
      const std::vector<std::pair<clio::run::u64, clio::run::u64>>& live);
  void FreeBlocks(int worker_id, const std::vector<Block>& blocks);

  clio::run::u64 GetRemainingSize() const;
  clio::run::u64 GetCapacity() const { return capacity_; }
  /** Free-index stats and heap cursor (tests / diagnostics). */
  clio::run::u64 GetFreeIndexBytes() { return global_block_map_.FreeBytes(); }
  size_t GetFreeExtentCount() { return global_block_map_.NumExtents(); }
  clio::run::u64 GetHeapCursor() const { return heap_.GetCursor(); }

  /** @return whether CLIO_BDEV_CHECK_ALLOC=1 enables the live-extent checker */
  static bool CheckEnabled();

 private:
  /**
   * Checker (CLIO_BDEV_CHECK_ALLOC=1): record newly allocated extents,
   * logging an error with a backtrace if one overlaps an extent already
   * live -- two owners of the same bytes.
   * @param blocks the blocks just handed out
   */
  void CheckAllocated(const std::vector<Block> &blocks);
  /**
   * Checker: drop freed extents, logging an error with a backtrace for a
   * range that is not (entirely) live -- a double free.
   * @param blocks the blocks being freed
   */
  void CheckFreed(const std::vector<Block> &blocks);
  /** AllocateBlocks without the checker. */
  bool AllocateBlocksImpl(size_t size, int worker_id,
                          std::vector<Block> &blocks);
  /**
   * One block starting on a multiple of large_align_, from the free index or
   * else the heap (SetLargeBlockAlign).
   * @param footprint physical bytes wanted
   * @param type size category recorded in the block
   * @param block out: the block (size_ = footprint)
   * @return false if neither has an aligned run of that size
   */
  bool AllocateLargeAligned(clio::run::u64 footprint, int type, Block &block);
  /**
   * Recompute the extension from the recovered state (SetSpare).
   * @param live_end end of the highest live extent
   */
  void InitSpare(clio::run::u64 live_end);
  /** After a free: drop the part of the extension that is not missing any
   *  more. */
  void ReturnSpare();
  /** Hand free extents at the top of the used range back to the heap. */
  void RetractHeapTail();
  std::mutex check_mu_;
  /** Live extents (offset -> aligned end), only with the checker on. */
  std::map<clio::run::u64, clio::run::u64> live_;

  GlobalBlockMap global_block_map_;
  Heap heap_;
  clio::run::u32 alignment_;
  clio::run::u64 capacity_;
  /** Blocks >= this start on a multiple of it; 0 = off. */
  clio::run::u64 large_align_ = 0;
  std::atomic<clio::run::u64> allocated_bytes_{0};
  /** Bytes of the running requests that passed a leave_free. */
  std::atomic<clio::run::u64> guarded_bytes_{0};
  clio::run::u64 spare_max_ = 0;             ///< SetSpare
  std::atomic<clio::run::u64> spare_{0};     ///< GetSpare
  clio::run::u64 address_end_ = 0;           ///< GetAddressEnd

  clio::run::u64 AlignSize(clio::run::u64 size) {
    if (alignment_ == 0) alignment_ = 4096;
    return ((size + alignment_ - 1) / alignment_) * alignment_;
  }
};

} // namespace clio::run::bdev

#endif // CLIO_BDEV_BLOCK_ALLOCATOR_H_
