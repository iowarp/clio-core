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

/** The space a full store keeps for the writes that free space (#1684).
 *
 * A replace put writes fresh extents, and the old ones become free only after
 * the next commit round (#1619). On a full store that left no way out: a
 * delete rewrites a directory block, so even deleting needed free space. So
 * the last bytes of every target that survives a restart are not given to
 * ordinary puts and are not reported as free. Two kinds of put may use them:
 *
 *  - a copy-on-write replace that takes no more space than the copy it
 *    replaces. After the next commit round the reserve is whole again, so no
 *    number of them can use it up;
 *  - a put that says so (kCtePutReserve), up to three quarters of it, or all
 *    of it with kCtePutReserveLast.
 *
 * The device's allocator enforces it: every other request asks to leave the
 * reserve free (AllocateBlocksTask::leave_free_).
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <clio_cte/core/core_runtime.h>
#include <clio_ctp/introspect/system_info.h>

namespace clio::cte::core {

using clio::run::bdev::Block;

namespace {
constexpr clio::run::u64 kAllocUnit = 4096;  ///< the bdev's block unit
/** A put keeps asking for the reserve while others return what they took from
 *  it, and gives up once nothing was freed for this long. */
constexpr std::chrono::milliseconds kReserveIdle(1000);
/** The same once a put has waited in vain and nothing was freed since: a
 *  store without a reserve must not take a second to refuse each delete. Still
 *  long enough for a commit round under way to return what it holds. */
constexpr std::chrono::milliseconds kReserveIdleDry(50);
constexpr double kReservePollUs = 1000.0;
constexpr double kSpaceHoldPollUs = 200.0;

/** Longest time a target's count goes unchecked before new allocations and
 *  frees are held back for the check, and for how long at most. */
constexpr clio::run::u64 kSpaceSyncMaxAgeMs = 30000;
constexpr clio::run::u64 kSpaceHoldMs = 100;

/** @return a steady clock in ms */
clio::run::u64 NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/** @return kSpaceSyncMaxAgeMs, or CLIO_TEST_SPACE_SYNC_AGE_MS (test hook) */
clio::run::u64 SpaceSyncMaxAgeMs() {
  static const clio::run::u64 ms = [] {
    const std::string e =
        ctp::SystemInfo::Getenv("CLIO_TEST_SPACE_SYNC_AGE_MS");
    return e.empty() ? kSpaceSyncMaxAgeMs : std::stoull(e);
  }();
  return ms;
}

/** Test hook: the first debit books this much too much, a count gone wrong. */
clio::run::u64 TakeTestDrift() {
  static std::atomic<clio::run::u64> drift{[] {
    const std::string e = ctp::SystemInfo::Getenv("CLIO_TEST_SPACE_DRIFT");
    return e.empty() ? 0ull : std::stoull(e);
  }()};
  return drift.load(std::memory_order_relaxed) == 0 ? 0 : drift.exchange(0);
}

clio::run::u64 AllocSize(clio::run::u64 size) {
  return (size + kAllocUnit - 1) / kAllocUnit * kAllocUnit;
}
}  // namespace

clio::run::u64 Runtime::ReserveOf(const TargetInfo &target) {
  return ReserveBytes(target.max_capacity_, target.persistence_level_);
}

clio::run::u64 Runtime::ReserveBytes(
    clio::run::u64 capacity, clio::run::bdev::PersistenceLevel level) {
  // Test hook, the control of the full-store tests.
  static const bool off =
      !ctp::SystemInfo::Getenv("CLIO_TEST_NO_RESERVE").empty();
  if (off || IsVolatileCore() ||
      level == clio::run::bdev::PersistenceLevel::kVolatile) {
    return 0;
  }
  // Test hook: a reserve small enough to run out.
  static const std::string fixed =
      ctp::SystemInfo::Getenv("CLIO_TEST_RESERVE_BYTES");
  if (!fixed.empty()) return std::stoull(fixed) / kAllocUnit * kAllocUnit;
  return std::min(capacity / kReserveFraction, kReserveMax) /
         kAllocUnit * kAllocUnit;
}

clio::run::u64 Runtime::UsableSpace(const TargetInfo &target) {
  const clio::run::u64 reserve = ReserveOf(target);
  return target.remaining_space_ > reserve ? target.remaining_space_ - reserve
                                           : 0;
}

Runtime::ReserveShare Runtime::MayUseReserve(const BlobInfo &blob_info,
                                             clio::run::u32 flags,
                                             clio::run::u64 size) {
  if ((flags & kCtePutReserveLast) != 0) return ReserveShare::kAll;
  clio::run::u64 old_bytes = 0;
  for (const auto &b : blob_info.cow_old_blocks_) {
    old_bytes += std::max(b.capacity_, b.size_);
  }
  if (old_bytes != 0 && AllocSize(size) <= old_bytes) {
    return ReserveShare::kAll;
  }
  return (flags & kCtePutReserve) != 0 ? ReserveShare::kMost
                                       : ReserveShare::kNone;
}

clio::run::TaskResume Runtime::ExtendFromReserve(BlobInfo &blob_info,
                                                 clio::run::u64 new_size,
                                                 int min_persistence_level,
                                                 ReserveShare share,
                                                 clio::run::u32 &error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    const clio::run::u64 old_size = blob_info.GetTotalSize();
    clio::run::u64 need = new_size > old_size ? new_size - old_size : 0;
    clio::run::u64 fill = 0;  // unused room of the last block
    if (need != 0 && !blob_info.blocks_.empty()) {
      const BlobBlock &last = blob_info.blocks_.back();
      if (last.capacity_ > last.size_) {
        fill = std::min(last.capacity_ - last.size_, need);
        need -= fill;
      }
    }
    std::vector<TargetInfo> targets;
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      targets = target_list_;
    }
    std::vector<Block> got;
    TargetInfo from;
    std::unique_ptr<SpaceOp> op;  // on the target that is asked
    bool ok = need == 0;
    clio::run::u64 seen = extent_hold_.settled_.load();
    const auto start = std::chrono::steady_clock::now();
    auto freed_at = start;
    bool waited = false;
    while (!ok && std::chrono::steady_clock::now() - freed_at <
                      (reserve_dry_.load() == seen ? kReserveIdleDry
                                                   : kReserveIdle)) {
      for (TargetInfo &t : targets) {
        if (ReserveOf(t) == 0 || !TargetNodeAlive(t) ||
            static_cast<int>(t.persistence_level_) < min_persistence_level) {
          continue;
        }
        // The allocator knows what is free; the count here lags it.
        t.remaining_space_ = std::numeric_limits<clio::run::u64>::max();
        got.clear();
        while (SpaceHeld()) {
          CLIO_CO_AWAIT(clio::run::yield(kSpaceHoldPollUs));
        }
        op = std::make_unique<SpaceOp>(this, t.bdev_client_.pool_id_);
        CLIO_CO_AWAIT(AllocateFromTarget(
            t, need, share == ReserveShare::kMost ? ReserveOf(t) / 4 : 0, got, ok));
        if (ok) {
          from = t;
          break;
        }
        op.reset();
      }
      if (ok) break;
      const clio::run::u64 now = extent_hold_.settled_.load();
      if (now != seen) freed_at = std::chrono::steady_clock::now();
      seen = now;
      waited = true;
      CLIO_CO_AWAIT(clio::run::yield(kReservePollUs));
    }
    if (waited) {
      NoteReserveWait(ok, std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count());
    }
    if (!ok) {
      reserve_dry_.store(extent_hold_.settled_.load());
      error_code = 3;
      CLIO_CO_RETURN;
    }
    // One step without an await: no reader sees half of it.
    if (fill != 0) blob_info.blocks_.back().size_ += fill;
    for (const Block &b : got) {
      const clio::run::u64 bytes = std::min(b.size_, need);
      blob_info.blocks_.push_back(BlobBlock(from.bdev_client_,
                                            from.target_query_, b.offset_,
                                            bytes, b.size_));
      need -= bytes;
    }
    blob_info.BumpPlacementGen();
    blob_info.total_size_cache_ = new_size;
    error_code = 0;
    if (!got.empty()) op->Debit(got);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteReserveWait(bool got_space, double waited_ms) {
  const clio::run::u64 waits = reserve_waits_.fetch_add(1) + 1;
  if (!got_space) reserve_refusals_.fetch_add(1);
  const clio::run::u64 now_s =
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count();
  clio::run::u64 last = reserve_logged_s_.load();
  if (now_s == last || !reserve_logged_s_.compare_exchange_strong(last, now_s)) {
    return;
  }
  HLOG(kWarning,
       "The store is full and its reserve was empty: {} write(s) waited for "
       "space so far, {} of them were refused; the last waited {} ms",
       waits, reserve_refusals_.load(), waited_ms);
}

clio::run::u64 Runtime::Footprint(const TargetInfo &target,
                                  const std::vector<Block> &blocks) {
  const bool whole_units = target.persistence_level_ !=
                           clio::run::bdev::PersistenceLevel::kVolatile;
  clio::run::u64 bytes = 0;
  for (const Block &b : blocks) {
    bytes += whole_units ? AllocSize(b.size_) : b.size_;
  }
  return bytes;
}

void Runtime::DebitTarget(const clio::run::PoolId &target_id,
                          const std::vector<Block> &blocks) {
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  TargetInfo *ti = registered_targets_.find(target_id);
  if (ti == nullptr) return;
  const clio::run::u64 bytes = Footprint(*ti, blocks) + TakeTestDrift();
  ctp::ipc::atomic_ref<clio::run::u64> rs(ti->remaining_space_);
  clio::run::u64 cur = rs.load(std::memory_order_relaxed);
  while (!rs.compare_exchange_weak(cur, cur > bytes ? cur - bytes : 0,
                                   std::memory_order_relaxed)) {
  }
}

void Runtime::CreditTarget(const clio::run::PoolId &target_id,
                           const std::vector<Block> &blocks) {
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  TargetInfo *ti = registered_targets_.find(target_id);
  if (ti == nullptr) return;
  ctp::ipc::atomic_ref<clio::run::u64>(ti->remaining_space_)
      .fetch_add(Footprint(*ti, blocks), std::memory_order_relaxed);
}

bool Runtime::SpaceHeld() const {
  const clio::run::u64 until =
      space_hold_until_ms_.load(std::memory_order_relaxed);
  return until != 0 && NowMs() < until;
}

bool Runtime::StoreSpace(TargetInfo &target, clio::run::u64 epoch_before,
                         clio::run::u64 remaining) {
  if (target.space_epoch_ != epoch_before || target.space_open_ != 0) {
    return false;
  }
  target.remaining_space_ = remaining;
  target.space_synced_ms_ = NowMs();
  return true;
}

clio::run::TaskResume Runtime::SyncOverdueSpace(
    const clio::run::PoolId &target_id) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    clio::run::bdev::Client bdev;
    clio::run::PoolQuery query;
    clio::run::u64 synced = 0;
    const clio::run::u64 now = NowMs();
    {
      clio::run::ScopedCoRwWriteLock write_lock(target_lock_);
      TargetInfo *ti = registered_targets_.find(target_id);
      if (ti == nullptr) CLIO_CO_RETURN;
      if (ti->space_synced_ms_ == 0) ti->space_synced_ms_ = now;
      synced = ti->space_synced_ms_;
      // Also that long between two attempts: each may cost kSpaceHoldMs.
      if (now - std::max(synced, ti->space_held_ms_) < SpaceSyncMaxAgeMs()) {
        CLIO_CO_RETURN;
      }
      ti->space_held_ms_ = now;
      bdev = ti->bdev_client_;
      query = ti->target_query_;
    }
    const clio::run::u64 until = now + kSpaceHoldMs;
    space_hold_until_ms_.store(until);
    clio::run::u64 open = 1;
    clio::run::u64 epoch = 0;
    while (true) {
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *ti = registered_targets_.find(target_id);
        if (ti == nullptr) break;
        open = ctp::ipc::atomic_ref<clio::run::u64>(ti->space_open_).load();
        epoch = ctp::ipc::atomic_ref<clio::run::u64>(ti->space_epoch_).load();
      }
      if (open == 0 || NowMs() >= until) break;
      CLIO_CO_AWAIT(clio::run::yield(kSpaceHoldPollUs));
    }
    bool stored = false;
    if (open == 0) {
      auto stats = bdev.AsyncGetStats(query);
      CLIO_CO_AWAIT(stats);
      if (stats->GetReturnCode() == 0) {
        clio::run::ScopedCoRwWriteLock write_lock(target_lock_);
        TargetInfo *ti = registered_targets_.find(target_id);
        stored = ti != nullptr && StoreSpace(*ti, epoch, stats->remaining_size_);
      }
    }
    space_hold_until_ms_.store(0);
    if (!stored) {
      HLOG(kWarning, "CTE target {}.{}: free space not checked against the "
           "device for {} ms ({} allocations or frees under way)",
           target_id.major_, target_id.minor_, NowMs() - synced, open);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::OpenSpaceOp(const clio::run::PoolId &target_id) {
  // The read lock orders this against the refresh, which checks under the
  // write lock.
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  TargetInfo *ti = registered_targets_.find(target_id);
  if (ti == nullptr) return;
  ctp::ipc::atomic_ref<clio::run::u64>(ti->space_open_)
      .fetch_add(1, std::memory_order_relaxed);
}

void Runtime::CloseSpaceOp(const clio::run::PoolId &target_id, bool changed) {
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  TargetInfo *ti = registered_targets_.find(target_id);
  if (ti == nullptr) return;
  if (changed) {
    ctp::ipc::atomic_ref<clio::run::u64>(ti->space_epoch_)
        .fetch_add(1, std::memory_order_relaxed);
  }
  // Not below 0: the target may have been registered anew meanwhile.
  ctp::ipc::atomic_ref<clio::run::u64> open(ti->space_open_);
  clio::run::u64 cur = open.load(std::memory_order_relaxed);
  while (cur != 0 && !open.compare_exchange_weak(cur, cur - 1,
                                                 std::memory_order_relaxed)) {
  }
}

}  // namespace clio::cte::core
