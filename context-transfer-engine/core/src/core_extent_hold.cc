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

/**
 * Freed extents are reused only once the WAL record that drops their old
 * owner is durable (#1605). See ExtentHold.
 */

#include <clio_cte/core/core_runtime.h>
#include <clio_ctp/introspect/system_info.h>

#include <algorithm>
#include <vector>

namespace clio::cte::core {

using clio::run::bdev::Block;
using clio::run::bdev::FreeMode;

namespace {
/** Blocks one release task carries, so that it does not hold its worker. */
constexpr size_t kReleaseBatch = 1024;
/** How often a waiting ReclaimHeld looks again. */
constexpr double kReclaimPollUs = 200.0;

/** Clears a flag on every way out of a coroutine. */
struct FlagGuard {
  std::atomic<bool> &flag_;  ///< set by the owner of the guard
  ~FlagGuard() { flag_.store(false, std::memory_order_release); }
};

/** Matches an ExtentHold::Take() with its Done(), however the scope ends. */
struct ReleaseGuard {
  ExtentHold &hold_;  ///< the hold whose Take() this matches
  ~ReleaseGuard() { hold_.Done(); }
};

/** Test hook (CLIO_TEST_RECLAIM_RACE): widen the window in which an
 *  allocation fails while another one's reclaim frees the space.
 *  @return whether it is on */
bool ReclaimRaceHook() {
  static const bool on =
      !ctp::SystemInfo::Getenv("CLIO_TEST_RECLAIM_RACE").empty();
  return on;
}

/** Test hook, the control of the reclaim race test (CLIO_TEST_NO_ALLOC_RETRY):
 *  a failed allocation retries only if bytes are still held, as before.
 *  @return whether it is on */
bool NoAllocRetryHook() {
  static const bool on =
      !ctp::SystemInfo::Getenv("CLIO_TEST_NO_ALLOC_RETRY").empty();
  return on;
}

/** How long the reclaim race hook stalls a reclaim, in microseconds. */
constexpr double kReclaimRaceStallUs = 200000.0;

/** Test hook, the control of the crash tests: CLIO_TEST_NO_EXTENT_HOLD frees
 *  at once and takes the allocator log as it is after a restart, as before
 *  #1605. @return whether the hold is on */
bool HoldEnabled() {
  static const bool on =
      ctp::SystemInfo::Getenv("CLIO_TEST_NO_EXTENT_HOLD").empty();
  return on;
}
}  // namespace

bool Runtime::HoldsFrees(const clio::run::PoolId &target_id) {
  if (!HoldEnabled()) return false;
  if (blob_txn_logs_.empty() || IsVolatileCore()) return false;
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  const TargetInfo *target = registered_targets_.find(target_id);
  return target != nullptr && target->persistence_level_ !=
                                  clio::run::bdev::PersistenceLevel::kVolatile;
}

clio::run::TaskResume Runtime::DropBlocks(
    const clio::run::PoolId &target_id,
    const clio::run::PoolQuery &target_query, const std::vector<Block> &blocks,
    clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    const bool hold = HoldsFrees(target_id);
    clio::run::bdev::Client bdev(target_id);
    auto f = bdev.AsyncFreeBlocks(target_query, blocks,
                                  hold ? FreeMode::kHold : FreeMode::kNow,
                                  pool_id_.ToU64(), container_id_);
    CLIO_CO_AWAIT(f);
    rc = f->GetReturnCode();
    if (hold && rc == 0) {
      const clio::run::u64 held =
          extent_hold_.Add(target_id, target_query, blocks);
      // Not awaited: the caller holds blob locks and needs no space itself.
      if (held > config_.performance_.held_free_limit_bytes_ &&
          !extent_hold_.sync_requested_.exchange(true)) {
        auto flush = client_.AsyncFlushMetadata(clio::run::PoolQuery::Local());
        flush.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncLogsReleaseHeld(bool offload, bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // Taken before the sync: the records that drop these are in the WAL files
    // now, so this sync covers them. Later ones wait for the next.
    const ExtentHold::Plan plan = extent_hold_.Take();
    ReleaseGuard release_guard{extent_hold_};
    extent_hold_.sync_requested_.store(false);
    if (offload) {
      CLIO_CO_AWAIT(RunOffWorker([this] { return SyncLogs(); }, ok));
    } else {
      ok = SyncLogs();
    }
    if (!ok) {
      extent_hold_.PutBack(plan);
      CLIO_CO_RETURN;
    }
    for (const auto &entry : plan) {
      clio::run::bdev::Client bdev(entry.first);
      const std::vector<Block> &all = entry.second.second;
      for (size_t i = 0; i < all.size(); i += kReleaseBatch) {
        const std::vector<Block> batch(
            all.begin() + i,
            all.begin() + std::min(all.size(), i + kReleaseBatch));
        clio::run::u64 bytes = 0;
        for (const Block &b : batch) bytes += b.size_;
        auto f = bdev.AsyncFreeBlocks(entry.second.first, batch,
                                      FreeMode::kRelease, pool_id_.ToU64(),
                                      container_id_);
        CLIO_CO_AWAIT(f);
        if (f->GetReturnCode() != 0) {
          HLOG(kWarning, "SyncLogsReleaseHeld: bdev {} did not free {} held "
               "bytes (rc {})", entry.first.major_, bytes, f->GetReturnCode());
        }
        extent_hold_.Settled(bytes);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReclaimHeld() {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (extent_hold_.Bytes() == 0) CLIO_CO_RETURN;
  {
    const clio::run::u64 seen = extent_hold_.reclaims_.load();
    const clio::run::u64 released = extent_hold_.released_.load();
    while (extent_hold_.reclaiming_.exchange(true)) {
      CLIO_CO_AWAIT(clio::run::yield(kReclaimPollUs));
    }
    FlagGuard guard{extent_hold_.reclaiming_};
    // One that began after this call did has taken what was held then.
    if (extent_hold_.reclaims_.load() != seen) CLIO_CO_RETURN;
    // A release another path started (a commit round, FlushMetadata) may be
    // freeing the space now: wait for it rather than take an empty plan.
    while (extent_hold_.releasing_.load() > 0) {
      CLIO_CO_AWAIT(clio::run::yield(kReclaimPollUs));
    }
    if (extent_hold_.released_.load() != released) CLIO_CO_RETURN;
    extent_hold_.reclaims_.fetch_add(1);
    if (ReclaimRaceHook()) {
      CLIO_CO_AWAIT(clio::run::yield(kReclaimRaceStallUs));
    }
    // Allocations before the WAL that names them (#1466).
    clio::run::u32 alloc_rc = 0;
    CLIO_CO_AWAIT(FlushTargetAllocLogs(alloc_rc));
    if (alloc_rc != 0) CLIO_CO_RETURN;
    bool ok = false;
    CLIO_CO_AWAIT(SyncLogsReleaseHeld(/*offload=*/true, ok));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AllocateFromTarget(
    TargetInfo &target_info, clio::run::u64 size,
    std::vector<Block> &out_blocks, bool &success) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // A release that completes after this try began may have freed the space
  // even if nothing is held any more by the time the try fails: retry then
  // too, not only while bytes are held.
  const clio::run::u64 released = extent_hold_.released_.load();
  CLIO_CO_AWAIT(TryAllocateFromTarget(target_info, size, out_blocks, success));
  if (!success && ReclaimRaceHook()) {
    // Fail inside another's reclaim and look only after it has settled.
    while (extent_hold_.reclaiming_.load()) {
      CLIO_CO_AWAIT(clio::run::yield(kReclaimPollUs));
    }
  }
  const bool freed_since = !NoAllocRetryHook() &&
                           extent_hold_.released_.load() != released;
  if (!success && (extent_hold_.Bytes() > 0 || freed_since)) {
    CLIO_CO_AWAIT(ReclaimHeld());
    out_blocks.clear();
    CLIO_CO_AWAIT(
        TryAllocateFromTarget(target_info, size, out_blocks, success));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::vector<Block> Runtime::BlocksInUse(const clio::run::PoolId &target_id) {
  std::vector<Block> used;
  auto scan = [&](const clio::run::priv::vector<BlobBlock> &blocks) {
    for (const auto &b : blocks) {
      if (b.bdev_client_.pool_id_ != target_id) continue;
      used.emplace_back(b.target_offset_, std::max(b.capacity_, b.size_), 0);
    }
  };
  tag_blob_name_to_info_.for_each(
      [&](const std::string &, const std::shared_ptr<BlobInfo> &info) {
        scan(info->blocks_);
        for (const auto &rep : info->replicas_) scan(rep.blocks_);
      });
  return used;
}

clio::run::TaskResume Runtime::AdoptExtentsAfterRestart() {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (IsVolatileCore() || !HoldEnabled()) CLIO_CO_RETURN;
  {
    std::vector<std::pair<clio::run::PoolId, clio::run::PoolQuery>> targets;
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      for (const auto &t : target_list_) {
        if (t.persistence_level_ !=
            clio::run::bdev::PersistenceLevel::kVolatile) {
          targets.emplace_back(t.bdev_client_.pool_id_, t.target_query_);
        }
      }
    }
    for (const auto &t : targets) {
      clio::run::bdev::Client bdev(t.first);
      const std::vector<Block> used = BlocksInUse(t.first);
      for (size_t i = 0; i < used.size(); i += kReleaseBatch) {
        const std::vector<Block> batch(
            used.begin() + i,
            used.begin() + std::min(used.size(), i + kReleaseBatch));
        auto f = bdev.AsyncFreeBlocks(t.second, batch, FreeMode::kInUse,
                                      pool_id_.ToU64(), container_id_);
        CLIO_CO_AWAIT(f);
        if (f->GetReturnCode() != 0) {
          HLOG(kError, "CTE restart: target {} did not take {} block(s) of "
               "recovered blobs (rc {}); new data may overwrite them",
               t.first.major_, batch.size(), f->GetReturnCode());
        }
      }
      auto list = bdev.AsyncListHeld(t.second, pool_id_.ToU64(), container_id_);
      CLIO_CO_AWAIT(list);
      std::vector<Block> held;
      for (size_t i = 0; i < list->blocks_.size(); ++i) {
        held.push_back(list->blocks_[i]);
      }
      if (held.empty()) continue;
      // The recovered WAL may itself not be durable yet (a process kill), so
      // these wait for the next sync like any other free.
      extent_hold_.Add(t.first, t.second, held);
      HLOG(kInfo, "CTE restart: {} block(s) of target {} freed before the "
           "stop wait for the next WAL sync", held.size(), t.first.major_);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::core
