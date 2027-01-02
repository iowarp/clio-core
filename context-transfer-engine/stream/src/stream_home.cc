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
 * Stream runtime, home side: logical sizes (SizeOp) and the merge of
 * deferred appends (Plan -> ExecutePlan). A plan reserves its
 * byte range, is persisted, then copied; it stays open (and is retried at
 * the same offsets) until every copy succeeded.
 */

#include <clio_cte/stream/stream_runtime.h>

#include <algorithm>
#include <cstring>
#include <cerrno>
#include <memory>

namespace clio::cte::stream {

namespace {
/** Poll interval while waiting for a stream's in-flight merge (us). */
constexpr double kBusyPollUs = 100.0;
/** Return code for an I/O failure (matches EIO). */
constexpr clio::run::u32 kRcIo = EIO;
/** Pause after a staged copy could not be deleted. */
constexpr std::chrono::seconds kReapAgain(1);
/** Merged-name memory is pruned once it holds this many names. */
constexpr size_t kMaxMergedNames = 1u << 20;
/** Names whose staged copy was deleted this long ago are pruned (ns). */
constexpr clio::run::u64 kMergedNameTtlNs = 600ULL * 1000 * 1000 * 1000;
/** Compact the log once this many bytes were appended since the last. */
constexpr clio::run::u64 kCompactBytes = 64ULL << 20;

/** @return true if `op` must wait for an in-flight merge of the stream. */
bool WaitsForMerge(StreamSizeOp op) {
  return op == StreamSizeOp::kSet || op == StreamSizeOp::kDrop;
}
}  // namespace

// ===========================================================================
// Sizes
// ===========================================================================

bool Runtime::GatedAny() {
  if (unverified_.empty()) return false;
  if (std::chrono::steady_clock::now() < gate_deadline_) return true;
  unverified_.clear();  // gave up waiting (GatedLocked logs it)
  return false;
}

bool Runtime::GatedLocked(const clio::cte::core::TagId &tag) {
  if (unverified_.empty() || unverified_.count(tag) == 0) return false;
  if (std::chrono::steady_clock::now() < gate_deadline_) return true;
  HLOG(kWarning, "stream: {} restored stream(s) were never reconciled after "
       "{} s; releasing them with their logged sizes", unverified_.size(),
       kRestoreGateS);
  unverified_.clear();
  return false;
}

std::vector<clio::cte::core::TagId> Runtime::UnverifiedStreams() {
  std::lock_guard<std::mutex> g(mu_);
  return std::vector<clio::cte::core::TagId>(unverified_.begin(),
                                             unverified_.end());
}

void Runtime::ReconcileRestored(const clio::cte::core::TagId &tag,
                                StreamSizeOp op, clio::run::u64 value,
                                bool in_wal) {
  std::vector<AppendEntry> dropped;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (in_wal && op == StreamSizeOp::kMax && suspect_.count(tag) != 0) {
      op = StreamSizeOp::kSet;
    }
    clio::run::u64 old_size = 0;
    ApplySizeOpLocked(tag, op, value, &old_size);
    unverified_.erase(tag);
    if (op == StreamSizeOp::kSet) {
      // The file was served elsewhere while this node was down, or its size
      // is from before a reboot, so merge plans it had in flight belong to a
      // size that no longer exists: replaying them would write their bytes at
      // pre-crash offsets (past a truncate, or over newer appends). They hold
      // only appends no fsync had waited for yet, which a crash may lose.
      for (auto it = open_plans_.begin(); it != open_plans_.end();) {
        if (it->second.tag_ == tag) {
          dropped.insert(dropped.end(), it->second.entries_.begin(),
                         it->second.entries_.end());
          LogDoneLocked(it->first);
          it = open_plans_.erase(it);
        } else {
          ++it;
        }
      }
    }
  }
  if (!dropped.empty()) QueueStagedDelete(dropped);
}

void Runtime::ReleaseRestored() {
  std::lock_guard<std::mutex> g(mu_);
  unverified_.clear();
}

bool Runtime::LocalSize(const clio::cte::core::TagId &tag,
                        clio::run::u64 *size) {
  std::lock_guard<std::mutex> g(mu_);
  auto it = streams_.find(tag);
  *size = it == streams_.end() ? 0 : it->second.size_;
  return it != streams_.end();
}

bool Runtime::LocalSizeMax(const clio::cte::core::TagId &tag,
                           clio::run::u64 value, clio::run::u64 *old_size,
                           clio::run::u64 *new_size) {
  if (!ready_.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> g(mu_);
  if (GatedLocked(tag)) return false;
  *new_size = ApplySizeOpLocked(tag, StreamSizeOp::kMax, value, old_size);
  return true;
}

bool Runtime::SizeCovers(const clio::cte::core::TagId &tag,
                         clio::run::u64 end, clio::run::u64 *size) {
  std::lock_guard<std::mutex> g(mu_);
  if (GatedLocked(tag)) return false;
  auto it = streams_.find(tag);
  if (it == streams_.end()) return false;
  *size = it->second.size_;
  return it->second.size_ >= end;
}

clio::run::u64 Runtime::ApplySizeOpLocked(const clio::cte::core::TagId &tag,
                                          StreamSizeOp op,
                                          clio::run::u64 value,
                                          clio::run::u64 *old_size) {
  auto it = streams_.find(tag);
  *old_size = it == streams_.end() ? 0 : it->second.size_;
  if (op == StreamSizeOp::kGet) return *old_size;

  const bool suspect = suspect_.erase(tag) != 0;  // from here on it is live
  if (op == StreamSizeOp::kDrop) {
    if (it != streams_.end()) streams_.erase(it);
    dropped_[tag] = clio::cte::core::GetWallTimeNs();
    LogDropLocked(tag);
    return 0;
  }
  dropped_.erase(tag);  // a size mutation (re)creates the stream
  StreamState &st = streams_[tag];
  const clio::run::u64 before = st.size_;
  if (op == StreamSizeOp::kMax) {
    st.size_ = std::max(st.size_, value);
  } else if (op == StreamSizeOp::kReserve) {
    st.size_ += value;
  } else if (op == StreamSizeOp::kSet) {
    st.size_ = value;
  }
  // A cleared suspicion is logged too: a replay must not suspect it again.
  if (st.size_ != before || it == streams_.end() || suspect) {
    LogSizeLocked(tag, st.size_);
  }
  if (log_.BytesSinceCompact() > kCompactBytes) CompactLocked();
  return st.size_;
}

clio::run::TaskResume Runtime::SyncLogOffWorker(bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // The first sync that starts from here on covers what is logged now.
    const clio::run::u64 want = log_syncs_started_.load() + 1;
    ok = true;
    if (!log_.Unsynced()) CLIO_CO_RETURN;  // nothing new, none under way
    while (ok && log_syncs_done_.load() < want) {
      if (log_sync_busy_.exchange(true)) {
        CLIO_CO_AWAIT(clio::run::yield(kBusyPollUs));
        continue;
      }
      const clio::run::u64 mine = log_syncs_started_.fetch_add(1) + 1;
      auto done = std::make_shared<std::atomic<bool>>(false);
      auto good = std::make_shared<bool>(false);
      log_sync_pool_.Submit([this, done, good] {
        *good = log_.Sync();
        done->store(true, std::memory_order_release);
      });
      while (!done->load(std::memory_order_acquire)) {
        CLIO_CO_AWAIT(clio::run::yield(kBusyPollUs));
      }
      ok = *good;
      if (ok) log_syncs_done_.store(mine);
      log_sync_busy_.store(false);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SizeOp(clio::run::shared_ptr<SizeOpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    bool ready = false;
    CLIO_CO_AWAIT(AwaitReady(ready));
    if (!ready) {
      task->return_code_ = EIO;
      CLIO_CO_RETURN;
    }
  }
  const auto op = static_cast<StreamSizeOp>(task->op_);
  if (op > StreamSizeOp::kSync) {
    task->return_code_ = EINVAL;
    CLIO_CO_RETURN;
  }
  if (op == StreamSizeOp::kSync) {
    // Sizes are logged with write(2) only; an fsync of a file makes every
    // size this home recorded survive power loss.
    bool synced = false;
    CLIO_CO_AWAIT(SyncLogOffWorker(synced));
    task->return_code_ = synced ? 0u : static_cast<clio::run::u32>(EIO);
    CLIO_CO_RETURN;
  }
  for (;;) {
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = streams_.find(task->tag_id_);
      const bool busy = (it != streams_.end() && it->second.busy_) ||
                        GatedLocked(task->tag_id_);
      if (!busy || (!WaitsForMerge(op) && !GatedLocked(task->tag_id_))) {
        task->new_size_ = ApplySizeOpLocked(task->tag_id_, op, task->value_,
                                            &task->old_size_);
        break;
      }
    }
    // Truncate and drop order after an in-flight merge, never inside it.
    CLIO_CO_AWAIT(clio::run::yield(kBusyPollUs));
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Merge
// ===========================================================================

void Runtime::DedupeLocked(std::vector<AppendEntry> *entries) {
  if (merged_names_.size() > kMaxMergedNames) {
    const clio::run::u64 cutoff =
        clio::cte::core::GetWallTimeNs() - kMergedNameTtlNs;
    for (auto it = merged_names_.begin(); it != merged_names_.end();) {
      it = it->second != 0 && it->second < cutoff ? merged_names_.erase(it)
                                                  : std::next(it);
    }
  }
  std::vector<AppendEntry> fresh;
  fresh.reserve(entries->size());
  for (auto &e : *entries) {
    if (merged_names_.emplace(e.staged_name_, 0).second) {
      fresh.push_back(std::move(e));
    }
  }
  entries->swap(fresh);
}

clio::run::TaskResume Runtime::Plan(clio::run::shared_ptr<PlanTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    bool ready = false;
    CLIO_CO_AWAIT(AwaitReady(ready));
    if (!ready) {
      task->return_code_ = EIO;
      CLIO_CO_RETURN;
    }
  }
  const clio::cte::core::TagId tag = task->tag_id_;
  std::vector<AppendEntry> entries(task->entries_.begin(),
                                   task->entries_.end());
  // Only the stream's home merges (decision stream-standin-merge). The
  // stream's end lives in the home's log; a stand-in serving a dead home
  // has no reliable way to know it and merged at its own size -- 0 for a
  // stream it never served -- writing over the stream's first records
  // (append_home_restart: writer 0's record 0 overwritten by another
  // writer's, traced). Refuse: the origin keeps the durably staged appends
  // and retries until the home is back; fsync fails past the deadline.
  if (!entries.empty()) {
    clio::cte::core::TagId stag;
    clio::run::u32 home = container_id_;
    AppendEntry tmp;
    if (ParseStagedName(entries.front().staged_name_, &stag, &home, &tmp) &&
        home != container_id_) {
      HLOG(kDebug, "stream: {}.{} belongs to container {}; not merging it "
           "as a stand-in", tag.major_, tag.minor_, home);
      task->return_code_ = kRcIo;
      CLIO_CO_RETURN;
    }
  }
  bool dropped = false;
  std::vector<StreamPlan> retry;
  for (;;) {  // claim the stream: one merge at a time
    {
      std::lock_guard<std::mutex> g(mu_);
      if (dropped_.count(tag) != 0) {
        dropped = true;
        break;
      }
      StreamState &st = streams_[tag];
      if (!st.busy_ && !GatedLocked(tag)) {
        st.busy_ = true;
        for (auto &kv : open_plans_) {
          if (kv.second.tag_ == tag) retry.push_back(kv.second);
        }
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kBusyPollUs));
  }
  if (dropped) {  // appends that raced an unlink: discard their bytes
    QueueStagedDelete(entries);
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  bool ok = true;
  for (const auto &old : retry) {  // earlier plans whose copy failed
    bool rok = true;
    CLIO_CO_AWAIT(ExecutePlan(old, nullptr, &rok));
    std::lock_guard<std::mutex> g(mu_);
    if (rok) {
      LogDoneLocked(old.id_);
      open_plans_.erase(old.id_);
    }
    ok = ok && rok;
  }
  StreamPlan plan;
  {
    std::lock_guard<std::mutex> g(mu_);
    DedupeLocked(&entries);
    std::sort(entries.begin(), entries.end(),
              [](const AppendEntry &a, const AppendEntry &b) {
                if (a.clock_ != b.clock_) return a.clock_ < b.clock_;
                if (a.origin_ != b.origin_) return a.origin_ < b.origin_;
                return a.counter_ < b.counter_;
              });
    StreamState &st = streams_[tag];
    plan.id_ = next_plan_id_++;
    plan.tag_ = tag;
    plan.base_ = st.size_;
    plan.entries_ = std::move(entries);
    for (const auto &e : plan.entries_) st.size_ += e.size_;
    TracePlan("plan", plan);
    if (!plan.entries_.empty()) {
      open_plans_[plan.id_] = plan;
      LogPlanLocked(plan);
      LogSizeLocked(tag, st.size_);
    }
  }
  if (!plan.entries_.empty()) {
    bool pok = true;
    CLIO_CO_AWAIT(ExecutePlan(plan, &task->payload_, &pok));
    std::lock_guard<std::mutex> g(mu_);
    if (pok) {
      LogDoneLocked(plan.id_);
      open_plans_.erase(plan.id_);
    }
    ok = ok && pok;
  }
  {
    std::lock_guard<std::mutex> g(mu_);
    StreamState &st = streams_[tag];
    st.busy_ = false;
    task->new_size_ = st.size_;
  }
  task->return_code_ = ok ? 0 : kRcIo;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::TracePlan(const char *what, const StreamPlan &plan) const {
  // CLIO_TRACE_STREAM=1: one line per merge plan -- where it lands and
  // which (origin, counter) range of appends it carries -- to see which
  // plan put a writer's records out of order (append_home_restart).
  static const bool on = [] {
    const char *e = std::getenv("CLIO_TRACE_STREAM");
    return e != nullptr && e[0] == '1';
  }();
  if (!on || plan.entries_.empty()) return;
  std::map<clio::run::u32, std::pair<clio::run::u64, clio::run::u64>> by;
  clio::run::u64 bytes = 0;
  for (const auto &e : plan.entries_) {
    auto it = by.find(e.origin_);
    if (it == by.end()) {
      by[e.origin_] = {e.counter_, e.counter_};
    } else {
      it->second.first = std::min(it->second.first, e.counter_);
      it->second.second = std::max(it->second.second, e.counter_);
    }
    bytes += e.size_;
  }
  std::string s;
  for (const auto &kv : by) {
    s += " o" + std::to_string(kv.first) + ":" +
         std::to_string(kv.second.first) + "-" +
         std::to_string(kv.second.second);
  }
  HLOG(kWarning, "[STREAM] {} id {} on node {} tag {}.{} base {} bytes {} "
       "n {}{}", what, plan.id_, node_, plan.tag_.major_, plan.tag_.minor_,
       plan.base_, bytes, plan.entries_.size(), s);
}

clio::run::TaskResume Runtime::ExecutePlan(StreamPlan plan,
                                           const std::string *payload,
                                           bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  size_t i = 0;
  clio::run::u64 off = plan.base_;
  while (i < plan.entries_.size()) {
    size_t j = i;
    clio::run::u64 bytes = 0;
    while (j < plan.entries_.size() &&
           (j == i || bytes + plan.entries_[j].size_ <= kMaxSliceBytes)) {
      bytes += plan.entries_[j].size_;
      ++j;
    }
    bool sok = true;
    CLIO_CO_AWAIT(CopySlice(&plan, payload, i, j, off, &sok));
    *ok = *ok && sok;
    off += bytes;
    i = j;
  }
  // The merged page writes may still be on the RAM tier: dropping the
  // staged copies now left an acknowledged append in RAM only, and a
  // SIGKILL of the home lost it (append_home_restart). Make the merged
  // pages durable first; until then the staged blobs are what
  // RecoverStaged replays.
  if (*ok) {
    auto s = cte_.AsyncSyncTag(plan.tag_);
    CLIO_CO_AWAIT(s);
    if (s->GetReturnCode() != 0) {
      HLOG(kWarning, "stream: making merged appends of {}.{} durable failed "
           "(rc {}); keeping their staged copies", plan.tag_.major_,
           plan.tag_.minor_, s->GetReturnCode());
      *ok = false;
    }
  }
  // Staged bytes are dropped only once every copy landed durably (in the
  // background: merged names are remembered, so a staged blob that outlives
  // a crash is never merged twice); a failed plan keeps them for the retry.
  if (*ok) QueueStagedDelete(plan.entries_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CopySlice(const StreamPlan *plan,
                                         const std::string *payload,
                                         size_t first, size_t last,
                                         clio::run::u64 off, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  auto *ipc = CLIO_IPC;
  clio::run::u64 bytes = 0;
  for (size_t k = first; k < last; ++k) bytes += plan->entries_[k].size_;
  ctp::ipc::FullPtr<char> buf = ipc->AllocateBuffer(bytes);
  if (buf.IsNull()) {
    *ok = false;
    CLIO_CO_RETURN;
  }
  // Read every staged append of the slice; runs of present ones are written
  // page by page. A staged blob that is gone was merged before a crash (this
  // is a replayed plan): its range is already in place and is skipped. One
  // that cannot be read (its node is down) is not gone: the plan is tried
  // again later, and nothing of it is dropped (#1800).
  std::vector<bool> have(last - first, false);
  clio::run::u64 pos = 0;
  for (size_t k = first; k < last; ++k) {
    const AppendEntry &e = plan->entries_[k];
    if (payload != nullptr && e.payload_off_ != kNoPayload &&
        e.payload_off_ + e.size_ <= payload->size()) {
      std::memcpy(buf.ptr_ + pos, payload->data() + e.payload_off_, e.size_);
      have[k - first] = true;  // carried inline by the origin
      pos += e.size_;
      continue;
    }
    auto g = staging_.AsyncGetBlob(staging_tag_, e.staged_name_, 0, e.size_,
                                   0u, buf.ptr_ + pos);
    CLIO_CO_AWAIT(g);
    const clio::run::u32 grc = g->GetReturnCode();
    have[k - first] = grc == 0;
    if (grc != 0 && !clio::cte::core::IsBlobAbsentRc(grc)) {
      HLOG(kWarning, "stream: staged append {} of {}.{} unreadable (rc {}); "
           "merging it later", e.staged_name_, plan->tag_.major_,
           plan->tag_.minor_, grc);
      *ok = false;
      break;
    }
    if (!have[k - first]) {
      HLOG(kWarning, "stream: staged append {} of {}.{} is gone (rc {}); "
           "treating it as merged before a restart", e.staged_name_,
           plan->tag_.major_, plan->tag_.minor_, grc);
    }
    pos += e.size_;
  }
  size_t k = first;
  pos = 0;
  // File data: scored by the filesystem's rule (off = -1, as before).
  const clio::cte::core::PageScorePolicy page_score = PageScore();
  while (k < last && *ok) {
    if (!have[k - first]) {
      pos += plan->entries_[k].size_;
      ++k;
      continue;
    }
    const clio::run::u64 run_pos = pos;
    while (k < last && have[k - first]) pos += plan->entries_[k++].size_;
    clio::run::u64 cur = off + run_pos;
    const clio::run::u64 end = off + pos;
    while (cur < end) {
      const clio::run::u64 page_off = cur % kStreamPageSize;
      const clio::run::u64 n = std::min(kStreamPageSize - page_off, end - cur);
      auto p = cte_.AsyncPutBlob(plan->tag_, StreamPageName(cur), page_off, n,
                                 buf.ptr_ + (cur - off),
                                 page_score.ScoreOf(cur / kStreamPageSize),
                                 clio::cte::core::Context(), 0u);
      CLIO_CO_AWAIT(p);
      if (p->GetReturnCode() != 0) {
        *ok = false;
        break;
      }
      cur += n;
    }
  }
  ipc->FreeBuffer(buf);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::QueueStagedDelete(const std::vector<AppendEntry> &entries) {
  {
    std::lock_guard<std::mutex> g(q_mu_);
    for (const auto &e : entries) to_delete_.push_back(e.staged_name_);
  }
  EnsureSequence();  // the reaper runs on the drain tick
}

clio::run::TaskResume Runtime::ReapStaged() {
  CLIO_TASK_BODY_BEGIN
  constexpr size_t kReapPerTick = 512;
  std::vector<std::string> batch, failed;
  {
    std::lock_guard<std::mutex> g(q_mu_);
    if (std::chrono::steady_clock::now() < reap_after_) CLIO_CO_RETURN;
    const size_t n = std::min(kReapPerTick, to_delete_.size());
    batch.assign(std::make_move_iterator(to_delete_.end() - n),
                 std::make_move_iterator(to_delete_.end()));
    to_delete_.resize(to_delete_.size() - n);
  }
  for (const auto &name : batch) {
    auto d = staging_.AsyncDelBlob(staging_tag_, name);
    CLIO_CO_AWAIT(d);
    const clio::run::u32 rc = d->GetReturnCode();
    if (rc != 0 && !clio::cte::core::IsBlobAbsentRc(rc)) {
      failed.push_back(name);
      continue;
    }
    // Only now may its name be forgotten: a copy that is still there is sent
    // again after a restart of its writer, and would be merged twice.
    std::lock_guard<std::mutex> g(mu_);
    auto it = merged_names_.find(name);
    if (it != merged_names_.end()) {
      it->second = clio::cte::core::GetWallTimeNs();
    }
  }
  if (!failed.empty()) {
    std::lock_guard<std::mutex> g(q_mu_);
    reap_after_ = std::chrono::steady_clock::now() + kReapAgain;
    // Taken from the end: put back in front, the others go first.
    to_delete_.insert(to_delete_.begin(),
                      std::make_move_iterator(failed.begin()),
                      std::make_move_iterator(failed.end()));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::stream
