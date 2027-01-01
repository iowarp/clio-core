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
 * Replication, which of two changes is newer (#1592). While an owner was cut
 * off, a stand-in may have changed its blobs; once back, the owner changes
 * them itself. The stand-in's copy must land unless the owner has changed
 * the blob since, however late it comes and whoever restarted in between.
 *
 * Each stand-in change has an id that is never reused. The owner remembers
 * when it changed a blob and which ids that made void, and, while a stand-in
 * may still hold older changes, logs both before it answers.
 *
 * Owner log (<handoff_log_path>.<container>.owner), RecordLog framing:
 * kOwnerChange = [u64 wall time][u32 n] n*([u64 boot][u64 seq])
 * [written ranges, see PutRanges] [blob key].
 */

#include <clio_cte/replication/replication_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>

namespace clio::cte::replication {

namespace {
/** Questions to a change's maker before an unclear case is decided. */
constexpr int kJudgeAsks = 5;
/** Between two of them (us). */
constexpr double kJudgeWaitUs = 10000.0;
/** Poll interval while peers' lists are awaited (us). */
constexpr double kListPollUs = 2000.0;

/** Body of a kOwnerChange record. */
std::string EncodeOwnerChange(const std::string &key, SteadyNs at,
                              const std::vector<ChangeId> &voided) {
  std::string p;
  PutInt<clio::run::u64>(&p, WallOf(at));
  PutInt<clio::run::u32>(&p, static_cast<clio::run::u32>(voided.size()));
  for (const ChangeId &id : voided) {
    PutInt<clio::run::u64>(&p, id.boot_);
    PutInt<clio::run::u64>(&p, id.seq_);
  }
  PutRanges(&p, {});  // not recorded yet (#1603)
  return p + key;
}
}  // namespace

// ===========================================================================
// The owner's log
// ===========================================================================

void Runtime::OpenOwnerLog() {
  std::lock_guard<std::mutex> g(owed_->mu_);
  // Tests make pruning start early.
  const char *marks = std::getenv("CLIO_TEST_OWNER_MARKS");
  if (marks != nullptr) owed_->blobs_.SetPruneAt(std::atoi(marks));
  if (is_restart_) {
    std::vector<clio::run::u32> peers;
    for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
      if (c != container_id_) peers.push_back(c);
    }
    owed_->blobs_.Unsettle(peers);
    unsettled_.store(true, std::memory_order_release);
  }
  // Tests measure what the log costs.
  if (std::getenv("CLIO_TEST_NO_OWNER_LOG") != nullptr) return;
  if (config_.handoff_log_path_.empty()) return;
  const std::string path = config_.handoff_log_path_ + "." +
                           std::to_string(container_id_) + ".owner";
  if (!owner_log_.Open(path, /*discard=*/!is_restart_)) {
    HLOG(kError, "replication: cannot open {}; after a restart of this node "
         "a stand-in's older copy may land over a newer one", path);
    return;
  }
  if (!is_restart_) {
    owner_log_.Rewrite({});  // a fresh start discards the previous run's
    return;
  }
  const size_t n = owner_log_.Replay(
      [this](clio::run::u32 type, const std::string &p) {
        size_t off = 0;
        clio::run::u64 wall = 0;
        clio::run::u32 ids = 0;
        if (type != kOwnerChange || !GetInt(p, &off, &wall) ||
            !GetInt(p, &off, &ids)) {
          return;
        }
        std::vector<ChangeId> voided;
        for (clio::run::u32 i = 0; i < ids; ++i) {
          ChangeId id;
          if (!GetInt(p, &off, &id.boot_) || !GetInt(p, &off, &id.seq_)) {
            return;
          }
          voided.push_back(id);
        }
        std::vector<WrittenRange> ranges;
        if (!GetRanges(p, &off, &ranges)) return;
        owed_->blobs_.Restore(p.substr(off), SteadyOf(wall), OwnerLogGen(),
                              voided);
      });
  HLOG(kInfo, "replication: replayed {} own changes that stand-ins may hold "
       "older copies for", n);
}

bool Runtime::LogOwnerChange(const std::string &key, SteadyNs at,
                             const std::vector<ChangeId> &voided) {
  if (owner_log_.Append(kOwnerChange, EncodeOwnerChange(key, at, voided))) {
    return true;
  }
  HLOG(kError, "replication: could not log a change of {}: after a restart "
       "a stand-in's older copy could land over it; failing the operation",
       key);
  return false;
}

void Runtime::LogVoided(
    const std::vector<std::pair<std::string, ChangeId>> &voided) {
  for (const auto &v : voided) {
    HLOG(kInfo, "replication: {}: change {}/{} of container {} is older than "
         "this owner's and will not land", v.first, v.second.boot_,
         v.second.seq_, v.second.Container());
    // The owner's own change of the blob is in the log, or was never
    // acknowledged under a log that worked.
    LogOwnerChange(v.first, owed_->blobs_.ChangedAt(v.first), {v.second});
  }
}

void Runtime::NoteUnreachableLocked(
    const std::vector<clio::run::u32> &peers) {
  const clio::run::u64 lapses = CLIO_IPC->LeaseLapses();
  const bool lapsed = lapses != lapses_seen_.load(std::memory_order_acquire);
  std::vector<clio::run::u32> ask;
  for (clio::run::u32 c : peers) {
    if (lapsed || !ContainerAlive(c)) ask.push_back(c);
  }
  if (ask.empty()) return;
  owed_->blobs_.Unsettle(ask);
  // Before the lapse counts as dealt with: Exposed() must not see a gap.
  unsettled_.store(true, std::memory_order_release);
  lapses_seen_.store(lapses, std::memory_order_release);
}

void Runtime::TrimOwnerLogLocked() {
  if (!owner_log_.IsOpen()) return;
  if (!Exposed() && !owed_->blobs_.Unsettled()) {
    if (owner_log_.BytesSinceCompact() == 0 && owner_log_clears_ != 0) return;
    ++owner_log_clears_;
    owner_log_compact_at_ = kHandoffCompactBytes;
    owner_log_.Rewrite({});
    return;
  }
  if (owner_log_.BytesSinceCompact() <= owner_log_compact_at_) return;
  clio::run::u64 bytes = 0;
  std::vector<std::pair<clio::run::u32, std::string>> recs;
  owed_->blobs_.ForEachLogged(
      OwnerLogGen(), [&](const std::string &key, SteadyNs at,
                         const std::vector<ChangeId> &voided) {
        recs.emplace_back(kOwnerChange, EncodeOwnerChange(key, at, voided));
        bytes += recs.back().second.size();
      });
  owner_log_compact_at_ = std::max(kHandoffCompactBytes, bytes);
  if (!owner_log_.Rewrite(recs)) {
    HLOG(kError, "replication: owner log compaction failed");
  }
}

bool Runtime::SyncChangeLogs() {
  bool ok = true;
  if (owner_log_.Unsynced()) ok = owner_log_.Sync();
  if (handoff_log_.Unsynced()) ok = handoff_log_.Sync() && ok;
  ok = missed_.Sync() && ok;
  if (!ok) HLOG(kError, "replication: cannot sync the hand-back logs");
  return ok;
}

Runtime::~Runtime() {
  if (!commit_step_) return;
  // The core may still commit once this is gone.
  if (!SyncChangeLogs()) {
    HLOG(kError, "replication: stopped with lists that are not on disk; after "
         "a power loss, older copies may be taken for current");
  }
  commit_step_->Close();
}

void Runtime::SyncListsWithCommits() {
  if (commit_step_) return;
  commit_step_ = std::make_shared<clio::run::CommitStep>(
      [this] { return SyncChangeLogs(); });
  auto *pm = CLIO_POOL_MANAGER;
  constexpr int kMaxChainHops = 32;
  clio::run::PoolId cur = CorePoolId();
  // Other modules may stand between this one and the core; they ignore it.
  for (int hop = 0; hop < kMaxChainHops && !cur.IsNull(); ++hop) {
    clio::run::DynamicContainer c = pm->GetLocalContainer(cur);
    if (!c) break;
    c.get()->AddCommitStep(commit_step_);
    cur = c.get()->GetNextPool();
  }
}

void Runtime::HoldChange(const TagId &tag, const std::string &name,
                         OwedHold *hold) {
  // Always: a hand-back may come before a slow operation ends, though nobody
  // held this owner dead when it began.
  if (hold->Armed() || OwnerOf(tag, name) != container_id_) return;
  std::lock_guard<std::mutex> g(owed_->mu_);
  hold->ChangeLocked(owed_, BlobKey(tag, name), false);
}

bool Runtime::OwnerChanged(const TagId &tag, const std::string &name,
                           SteadyNs began, OwedHold *hold) {
  bool ok = true;
  {
    const std::string key = BlobKey(tag, name);
    std::lock_guard<std::mutex> g(owed_->mu_);
    // Asked now, after the operation: if no peer holds this owner dead yet,
    // whatever a stand-in takes later is newer, and nothing needs logging.
    const OwedBlobs::Logged log =
        owed_->blobs_.Changed(key, began, Exposed() ? OwnerLogGen() : 0);
    if (log.needed_) {
      ok = LogOwnerChange(key, owed_->blobs_.ChangedAt(key), log.voided_);
    }
  }
  if (hold != nullptr) hold->End();
  return ok;
}

clio::run::TaskResume Runtime::PutSuperseded(std::string key,
                                             SteadyNs written, bool *newer) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  *newer = false;
  while (true) {
    {
      std::lock_guard<std::mutex> g(owed_->mu_);
      const bool round = OwedRound();
      if (round) StepOwedLocked();
      *newer = owed_->blobs_.NewerThan(key, written);
      // Refused next, if this owner can't know what it missed.
      if (*newer || !round || owed_lists_in_ || refusing_.load()) break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kListPollUs));
  }
  if (*newer) {
    HLOG(kWarning, "replication: {} was written {} ms ago and a stand-in "
         "changed it since: the older write is dropped, also where it touched "
         "other bytes (#1603)", key,
         static_cast<double>(SteadyNow() - written) / 1e6);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteDropped(const TagId &tag) {
  std::lock_guard<std::mutex> g(owed_->mu_);
  owed_->drops_.Note(BlobKey(tag, ""), container_id_);
}

clio::run::u64 Runtime::DroppedId(const TagId &tag) {
  std::lock_guard<std::mutex> g(owed_->mu_);
  return owed_->drops_.Latest(BlobKey(tag, ""));
}

// ===========================================================================
// Taking in a hand-back
// ===========================================================================

bool Runtime::TakeAnswer(clio::run::u32 peer, const HandoffPullTask &task,
                         OwedList *list) {
  if (task.GetReturnCode() != 0) return false;
  if (OwedList::Decode(task.owed_.str(), list)) return true;
  HLOG(kError, "replication: container {} answered in a form this build does "
       "not know: every node needs the same build (#1592)", peer);
  return false;
}

clio::run::TaskResume Runtime::AskPeer(clio::run::u32 peer, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  auto *ipc = CLIO_CPU_IPC;
  const SteadyNs asked = SteadyNow();
  auto fut = ipc->Send(ipc->NewTask<HandoffPullTask>(
      clio::run::CreateTaskId(), pool_id_,
      clio::run::PoolQuery::DirectId(peer), container_id_, true));
  CLIO_CO_AWAIT(fut);
  OwedList list;
  if (TakeAnswer(peer, *fut, &list)) {
    const SteadyNs answered = SteadyNow();
    std::lock_guard<std::mutex> g(owed_->mu_);
    LogVoided(owed_->blobs_.Answer(peer, list, asked, answered));
    AdoptOldCopies(list);
    unsettled_.store(owed_->blobs_.Unsettled(), std::memory_order_release);
    *ok = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AdmitHandback(std::string key, ChangeId id,
                                             clio::run::u64 age_plus_one,
                                             SteadyNs received,
                                             OwedHold *hold, Handback *out) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  using Judgement = OwedBlobs::Judgement;
  *out = Handback::kBusy;
  for (int asks = 0;; ++asks) {
    {
      std::lock_guard<std::mutex> g(owed_->mu_);
      SteadyNs lo = 0, hi = 0;
      const Judgement j =
          owed_->blobs_.Judge(key, id, age_plus_one, received, &lo, &hi);
      if (j == Judgement::kStale) {
        *out = Handback::kStale;
        CLIO_CO_RETURN;
      }
      if (owed_->blobs_.Replacing(key)) {
        HLOG(kInfo, "replication: put off a hand-back of {}: an operation "
             "changing it is running", key);
        CLIO_CO_RETURN;
      }
      if (j == Judgement::kLand) {
        if (OwedRound()) hold->LandLocked(owed_, key);
        // Without a list that names it, only the latest time is known.
        const bool listed = lo != std::numeric_limits<SteadyNs>::min();
        owed_->blobs_.NoteLanded(key, listed ? lo : hi);
        *out = Handback::kApply;
        CLIO_CO_RETURN;
      }
      if (asks >= kJudgeAsks) {
        const SteadyNs at = owed_->blobs_.ChangedAt(key);
        HLOG(kWarning, "replication: {} changed on container {} and here at "
             "nearly the same time: there {} to {} ms after the change here. "
             "Keeping this owner's copy", key, id.Container(),
             static_cast<double>(lo - at) / 1e6,
             static_cast<double>(hi - at) / 1e6);
        owed_->blobs_.Void(key, id);
        LogVoided({{key, id}});
        *out = Handback::kStale;
        CLIO_CO_RETURN;
      }
    }
    bool answered = false;
    if (asks > 0) CLIO_CO_AWAIT(clio::run::yield(kJudgeWaitUs));
    CLIO_CO_AWAIT(AskPeer(id.Container(), &answered));
    if (!answered) CLIO_CO_RETURN;  // it sends the change again later
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TestLatePush(std::string op) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  static const char *const path = std::getenv("CLIO_TEST_LATE_PUSH_FILE");
  if (path == nullptr) CLIO_CO_RETURN;
  for (bool first = true;; first = false) {
    {
      std::ifstream in(path);
      const std::string ops{std::istreambuf_iterator<char>(in),
                            std::istreambuf_iterator<char>()};
      if (ops.find(op) == std::string::npos) break;
    }
    if (first) {
      HLOG(kWarning, "replication: test hook holds back a hand-back ({})", op);
    }
    CLIO_CO_AWAIT(clio::run::yield(50000.0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::DropForLateHandbacks() {
  constexpr clio::run::u64 kDropEveryMs = 100;
  if (!late_landed_.load(std::memory_order_acquire)) return;
  const clio::run::u64 now = static_cast<clio::run::u64>(SteadyNow()) / 1000000;
  clio::run::u64 last = late_dropped_ms_.load();
  if (now - last < kDropEveryMs ||
      !late_dropped_ms_.compare_exchange_strong(last, now)) {
    return;
  }
  // Cleared first: a hand-back that lands from here on asks for another drop.
  late_landed_.store(false, std::memory_order_release);
  CLIO_IPC->NoteHandbackLanded();
}

clio::run::TaskResume Runtime::HandoffPush(
    clio::run::shared_ptr<HandoffPushTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->format_ != HandoffPushTask::kFormat) {
    HLOG(kError, "replication: refused a hand-back in format {}, this build "
         "knows {}: every node needs the same build (#1592)", task->format_,
         HandoffPushTask::kFormat);
    task->SetReturnCode(kHandoffBusyRc);
    CLIO_CO_RETURN;
  }
  {
    static const char *const kOps[] = {"write", "delete", "truncate"};
    CLIO_CO_AWAIT(TestLatePush(kOps[std::min<clio::run::u32>(task->op_, 2)]));
  }
  const SteadyNs received = SteadyNow();
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  const std::string key = BlobKey(tag, name);
  // Only what a round listed at its start is dropped from the caches when it
  // ends. This one may land while another round starts and ends.
  const bool late = !OwedRound();
  OwedHold hold;
  Handback hb = Handback::kBusy;
  CLIO_CO_AWAIT(AdmitHandback(key, task->Id(), task->age_plus_one_, received,
                              &hold, &hb));
  if (hb == Handback::kStale) {
    bool kept = false;
    CLIO_CO_AWAIT(KeepRefused(task, &kept));
    if (kept) CLIO_CO_RETURN;
    SteadyNs at = 0;
    {
      std::lock_guard<std::mutex> g(owed_->mu_);
      at = owed_->blobs_.ChangedAt(key);
    }
    const SteadyNs made =
        received - static_cast<SteadyNs>(task->age_plus_one_) + 1;
    LogHandback(tag, name, task->offset_, task->age_plus_one_, true,
                static_cast<clio::run::u64>(std::max<SteadyNs>(0, at - made)));
  }
  if (hb != Handback::kApply) {
    task->SetReturnCode(hb == Handback::kStale ? kHandoffStaleRc
                                               : kHandoffBusyRc);
    CLIO_CO_RETURN;
  }
  // The stand-in's change is newer than any copy that was away.
  CompareStates::Hold no_compare;
  if (NoteCompareChange(tag, name, &no_compare)) {
    CLIO_CO_AWAIT(AwaitFetch(tag, name));
  }
  // A hand-back comes FROM the stand-in, which holds the newer copy. It goes
  // to this node's primary and replicas only: mirrored back, it would
  // overwrite or cut that copy (#1154).
  if (task->op_ == HandoffPushTask::kDelete) {
    auto d = GetCoreClient()->AsyncDelBlob(tag, name,
                                           clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
    const clio::run::u32 rc = d->GetReturnCode();
    task->SetReturnCode(rc == 1 ? 0 : rc);  // 1: there was no such blob
    if (rc <= 1) {
      missed_.Settle(tag, name);
      CLIO_CO_AWAIT(MirrorDelete(tag, name, task->Id().Container()));
    }
  } else if (task->op_ == HandoffPushTask::kTruncate) {
    auto t = GetCoreClient()->AsyncTruncateBlob(
        tag, name, task->new_size_, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(t);
    task->SetReturnCode(t->GetReturnCode());
  } else {
    auto put = task.template Cast<clio::cte::core::PutBlobTask>();
    CLIO_CO_AWAIT(PutBlobLocal(put));
  }
  if (task->GetReturnCode() == 0) {
    if (task->op_ != HandoffPushTask::kDelete) {
      NoteCopiesMissed(tag, name, task->Id().Container());
    }
    CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
    if (task->GetReturnCode() != 0) CLIO_CO_RETURN;  // it is sent again
    LogHandback(tag, name, task->offset_, task->age_plus_one_, false, 0);
    // The end of a round drops what the caches above hold from before it. One
    // that landed later (its stand-in was down when this node returned) must
    // do it itself, or every read keeps seeing the older copy (#1801).
    if (late || !OwedRound()) {
      late_landed_.store(true, std::memory_order_release);
      DropForLateHandbacks();
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
