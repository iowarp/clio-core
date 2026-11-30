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
 * single_fs runtime: formats the node's namespace segment at Create, drains
 * its op log periodically and repairs it after client deaths.
 */

#include <clio_cte/single_fs/single_fs_runtime.h>

#include <chrono>

namespace clio::cte::single_fs {

namespace {
/** Period of the op log drain (microseconds). */
constexpr double kDrainPeriodUs = 100.0;
/** Most records one drain pass consumes (bounds the task's time). */
constexpr clio::run::u32 kDrainBatch = 4096;
/** Period of the dead-client repair (nanoseconds). */
constexpr clio::run::u64 kRepairPeriodNs = 500ULL * 1000 * 1000;
/** Poll interval of a waiting Sync (microseconds). */
constexpr double kSyncPollUs = 200.0;

/**
 * Convert the pool's sizing into the segment's limits.
 * @param c the pool configuration
 * @return the segment limits
 */
ns::Limits ToLimits(const SingleFsConfig &c) {
  ns::Limits lim;
  lim.max_inodes_ = c.max_inodes_;
  lim.max_dentries_ = c.max_dentries_;
  lim.max_targets_ = c.max_targets_;
  lim.max_append_files_ = c.max_append_files_;
  lim.max_xattrs_ = c.max_xattrs_;
  lim.log_bytes_ = c.log_bytes_;
  return lim;
}

/**
 * Nanoseconds on the steady clock.
 * @return the current steady time in ns
 */
clio::run::u64 SteadyNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
}  // namespace

bool Runtime::FormatSegment(const clio::run::PoolId &pool) {
  auto *ipc = CLIO_IPC;
  auto *alloc = ipc != nullptr ? ipc->GetMetadataAllocator() : nullptr;
  auto *dir = ipc != nullptr ? ipc->GetMetadataDirectory() : nullptr;
  if (alloc == nullptr || dir == nullptr) {
    HLOG(kError, "single_fs: no metadata segment; cannot publish {}", pool);
    return false;
  }
  const clio::run::u32 pid =
      static_cast<clio::run::u32>(ctp::SystemInfo::GetPid());
  segment_name_ = ns::SegmentName(pid, pool.ToU64());
  const ns::Limits lim = ToLimits(config_);
  if (!ns_view_.Format(segment_name_, lim)) {
    // A segment of this name from an earlier life of this pid: map it.
    if (!ns_view_.Attach(segment_name_)) {
      HLOG(kError, "single_fs: could not create or attach segment {}",
           segment_name_);
      return false;
    }
  }
  auto loc = alloc->template Allocate<ns::Locator>(sizeof(ns::Locator));
  if (loc.IsNull()) {
    HLOG(kError, "single_fs: no room for the namespace locator");
    return false;
  }
  ns::Locator *l = loc.ptr_;
  l->magic_ = ns::Locator::kMagic;
  l->pid_ = pid;
  l->ready_.store(1, std::memory_order_release);
  dir->RegisterRoot(ns::LocatorKey(pool.ToU64()),
                    static_cast<clio::run::u64>(
                        reinterpret_cast<char *>(l) -
                        reinterpret_cast<char *>(alloc)));
  HLOG(kInfo, "single_fs: segment {} (inodes={}, entries={}, log={} B)",
       segment_name_, lim.max_inodes_, lim.max_dentries_, lim.log_bytes_);
  return true;
}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  config_ = task->GetParams();
  client_.Init(task->new_pool_id_);
  if (!FormatSegment(task->new_pool_id_)) {
    task->SetReturnCode(EIO);
    CLIO_CO_RETURN;
  }
  // Periodic (100 us): the op log, drained as it fills. A periodic task
  // never completes, so the future is dropped.
  client_.AsyncDrain(kDrainPeriodUs);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(
    clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  ns_view_.Detach();  // the owner destroys the segment
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(
    clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u32 Runtime::DrainLog() {
  clio::run::u32 n = 0;
  clio::run::u64 last_seq = 0;
  ns::OpRec rec;
  std::string path;
  std::string path2;
  while (n < kDrainBatch && ns_view_.PeekOp(&rec, &path, &path2)) {
    ns_view_.PopOp();
    last_seq = rec.seq_;
    ++n;
  }
  // Consumed records are applied: there is no journal yet, so their effect
  // on the segment (made by the clients) is already the truth.
  if (n != 0) ns_view_.MarkApplied(last_seq);
  // A seq a dead writer took without its record: settled once the log is
  // empty (the cheap test first; the lock is only tried then).
  if (ns_view_.LogEmpty() && ns_view_.AppliedSeq() != ns_view_.PushedSeq()) {
    ns_view_.SettleApplied();
  }
  return n;
}

void Runtime::RepairIfDue() {
  const clio::run::u64 now = SteadyNs();
  if (now - last_repair_ns_ < kRepairPeriodNs && !ns_view_.Frozen()) return;
  last_repair_ns_ = now;
  const clio::run::u32 freed = ns_view_.RepairDead();
  if (freed != 0) {
    HLOG(kInfo, "single_fs: freed {} namespace thread registration(s) of "
         "exited processes", freed);
  }
}

clio::run::TaskResume Runtime::Drain(clio::run::shared_ptr<DrainTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (ns_view_.Ready()) {
    task->popped_ = DrainLog();
    RepairIfDue();
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Sync(clio::run::shared_ptr<SyncTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (!ns_view_.Ready()) {
    task->return_code_ = EIO;
    CLIO_CO_RETURN;
  }
  const auto t0 = std::chrono::steady_clock::now();
  while (ns_view_.AppliedSeq() < task->seq_) {
    const double waited_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    if (waited_ms >= task->timeout_ms_) {
      task->return_code_ = ETIMEDOUT;
      CLIO_CO_RETURN;
    }
    CLIO_CO_AWAIT(clio::run::yield(kSyncPollUs));
  }
  task->applied_ = ns_view_.AppliedSeq();
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::single_fs
