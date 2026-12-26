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

#ifndef CLIO_BDEV_TRANSPORT_H_
#define CLIO_BDEV_TRANSPORT_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/bdev/bdev_alloc_log.h>
#include <clio_runtime/bdev/bdev_tasks.h>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>
#include <memory>
#include <string>

namespace clio::run::bdev {

class Runtime;

/**
 * Abstract factory class for block storage devices
 */
class BdevTransport {
 public:
  virtual ~BdevTransport() = default;

  /**
   * Initialize the transport
   * @param params Creation parameters
   * @param pool_name Pool name; doubles as the file path (kFile), the S3
   *   bucket name (kS3) or the daos:// URI (kDaos). Carried on the create
   *   task, not in CreateParams.
   * @param runtime Pointer to the parent bdev runtime
   * @return true if successful
   */
  virtual bool Init(const CreateParams& params, const std::string& pool_name,
                    Runtime* runtime) = 0;

  /**
   * Destroy the transport and release resources
   */
  virtual void Destroy() = 0;

  /**
   * Allocate blocks of a given size
   * @param size Total size to allocate
   * @param worker_id ID of the requesting worker
   * @param blocks Output vector to populate with allocated blocks
   * @param leave_free fail unless this many bytes stay free afterwards
   * @return true if successful
   */
  virtual bool AllocateBlocks(size_t size, int worker_id,
                              std::vector<Block>& blocks,
                              clio::run::u64 leave_free) = 0;

  /**
   * AllocateBlocks without its blocking part. Picks the blocks (fast,
   * worker-local state) and reports how far the device must be backed for
   * them; the caller runs EnsureBacked(need) OFF the runtime worker (it may
   * fallocate a file for seconds) and then FinishAllocate. A worker blocked
   * in that syscall can neither run tasks nor answer liveness probes.
   * @param need receives the end offset that must be backed (0: nothing to do,
   *        the allocation is already complete)
   */
  virtual bool AllocateBlocksDeferred(size_t size, int worker_id,
                                      std::vector<Block>& blocks,
                                      clio::run::u64 leave_free,
                                      clio::run::u64* need) {
    *need = 0;
    return AllocateBlocks(size, worker_id, blocks, leave_free);
  }
  /** Back the device up to end (may block; thread-safe). */
  virtual bool EnsureBacked(clio::run::u64 end) {
    (void)end;
    return true;
  }
  /** Complete a deferred allocation once EnsureBacked returned backed_ok. On
   *  failure the blocks are freed (into worker_id's list) and cleared. */
  virtual void FinishAllocate(bool backed_ok, int worker_id,
                              std::vector<Block>& blocks) {
    (void)backed_ok;
    (void)worker_id;
    (void)blocks;
  }

  /**
   * Free previously allocated blocks
   * @param worker_id ID of the requesting worker
   * @param blocks Blocks to free
   */
  virtual void FreeBlocks(int worker_id, const std::vector<Block>& blocks) = 0;

  /**
   * Mark blocks as dropped by their owner but not reusable yet (#1605). A
   * transport with an allocator log records the mark, so that a restart still
   * finds them; without one only the byte count is kept.
   * @param blocks allocated blocks
   * @param owner whose metadata log must be durable before they are freed
   */
  virtual void HoldBlocks(const std::vector<Block>& blocks,
                          const HoldOwner& owner) {
    (void)owner;
    held_bytes_.fetch_add(SumSpace(blocks), std::memory_order_relaxed);
  }

  /**
   * Restart, before anything is allocated: recovered blobs use these blocks.
   * A transport with an allocator log drops their hold, and allocates those
   * whose allocation record a power loss took while the metadata log kept
   * the blob. Nothing to do without one.
   * @param blocks blocks in use
   */
  virtual void AdoptBlocks(const std::vector<Block>& blocks) { (void)blocks; }

  /**
   * Free blocks that HoldBlocks marked.
   * @param worker_id ID of the requesting worker
   * @param blocks held blocks
   */
  void ReleaseHeld(int worker_id, const std::vector<Block>& blocks) {
    FreeBlocks(worker_id, blocks);
    // Test hook (#1741): between the two steps the space counts twice.
    static const int pause_ms = [] {
      const char* e = std::getenv("CLIO_TEST_RELEASE_PAUSE_MS");
      return e == nullptr ? 0 : std::atoi(e);
    }();
    if (pause_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
    }
    held_bytes_.fetch_sub(SumSpace(blocks), std::memory_order_relaxed);
  }

  /**
   * Blocks an owner held when the bdev restarted.
   * @param owner the owner asking
   * @return its held blocks; empty without an allocator log
   */
  virtual std::vector<Block> HeldBlocks(const HoldOwner& owner) {
    (void)owner;
    return {};
  }

  /** @return device space held: allocated, free once their owner's log is
   *  durable */
  clio::run::u64 HeldBytes() const {
    return held_bytes_.load(std::memory_order_relaxed);
  }

  /**
   * Write data to the storage blocks
   * @param task The write task containing data and target blocks
   * @param rctx The coroutine context
   * @return TaskResume to yield or complete the task
   */
  virtual clio::run::TaskResume WriteBlocks(ctp::ipc::FullPtr<WriteTask> task) = 0;

  /**
   * Read data from the storage blocks
   * @param task The read task containing dest buffer and source blocks
   * @param rctx The coroutine context
   * @return TaskResume to yield or complete the task
   */
  virtual clio::run::TaskResume ReadBlocks(ctp::ipc::FullPtr<ReadTask> task) = 0;

  /**
   * Get the total capacity of the storage device
   */
  virtual clio::run::u64 GetCapacity() const = 0;

  /**
   * Get the remaining allocatable size
   */
  virtual clio::run::u64 GetRemainingSize() const = 0;

  /**
   * Make the allocator-state log durable (fsync) and compact it once it has
   * grown well past the live-block count. No-op without a log.
   */
  virtual void FlushAllocLog() {}

  /**
   * Make every completed write durable, then the allocator state. Memory
   * tiers have nothing to sync.
   * @return false if the device could not be synced
   */
  virtual bool Sync() { return true; }

 protected:
  /** @return device space some blocks take (HeldSpace) */
  static clio::run::u64 SumSpace(const std::vector<Block>& blocks) {
    clio::run::u64 n = 0;
    for (const Block& b : blocks) n += HeldSpace(b.size_);
    return n;
  }

  std::atomic<clio::run::u64> held_bytes_{0};  ///< see HeldBytes()
};

/**
 * Factory for creating BdevTransport instances
 */
class BdevTransportFactory {
 public:
  static std::unique_ptr<BdevTransport> Create(BdevType type);
};

} // namespace clio::run::bdev

#endif // CLIO_BDEV_TRANSPORT_H_
