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
 * Replication, the owner's side of a rejoin (#1564). A node cut off by a
 * partition comes back with its process alive and its blobs older than what
 * a stand-in took meanwhile. Until each such blob has been handed back,
 * reading it here would return bytes from before an fsynced overwrite, and
 * any cache above would keep them. So on a rejoin notice the owner asks its
 * peers what they changed, and holds operations on exactly those blobs.
 */

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/replication/replication_runtime.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace clio::cte::replication {

namespace {
/** How long operations wait for the peers' lists. Longer than a peer takes
 *  to be seen alive again here (its next liveness probe). */
constexpr std::chrono::seconds kOwedListWait{15};
/** How long one operation waits for a blob on its way back. */
constexpr std::chrono::seconds kOwedBlobWait{30};
/** Poll interval of a held operation (us). */
constexpr double kOwedPollUs = 2000.0;
/** Between two questions to one peer: kOwedAskEvery, plus 1 ms per
 *  kOwedPerMs blobs it still owes, so a long list is not resent nonstop. */
constexpr std::chrono::milliseconds kOwedAskEvery{100};
constexpr size_t kOwedPerMs = 100;
}  // namespace

void Runtime::NoteStandIns() {
  std::lock_guard<std::mutex> g(handoff_mu_);
  for (clio::run::u32 o = 0; o < NumContainers(); ++o) {
    if (o == container_id_) continue;
    if (ContainerAlive(o)) {
      absent_.erase(o);
      continue;
    }
    if (absent_.insert(o).second) stood_in_[o].clear();  // a new absence
    const clio::run::u32 by = clio::cte::core::FailoverContainer(pool_id_, o);
    if (by != o) stood_in_[o].insert(by);
  }
}

std::string Runtime::ListOwedTo(clio::run::u32 owner) {
  OwedList list;
  const SteadyNs now = SteadyNow();
  list.holds_dead_ = !ContainerAlive(owner);
  std::lock_guard<std::mutex> g(handoff_mu_);
  auto si = stood_in_.find(owner);
  if (si != stood_in_.end()) list.stood_in_ = si->second;
  auto it = handoff_.find(owner);
  if (it != handoff_.end()) {
    if (!it->second.empty()) list.stood_in_.insert(container_id_);
    for (const auto &e : it->second) {
      const SteadyNs age = std::max<SteadyNs>(0, now - e.second.at_);
      // The filesystem compares versions of its own metadata and asks the
      // stand-in itself; failing it would take whole subtrees down (#1289).
      // Such entries are marked: the owner never holds operations for them.
      list.blobs_[e.first] = {
          e.second.cover_,
          e.second.timed_ ? static_cast<clio::run::u64>(age) + 1 : 0,
          e.second.id_, e.second.meta_};
    }
  }
  return list.Encode();
}

void Runtime::AskPeersLocked(const std::vector<clio::run::u32> &peers,
                             bool round) {
  const auto now = OwedBlobs::Clock::now();
  for (clio::run::u32 c : peers) {
    auto ask = owed_asks_.find(c);
    if (ask != owed_asks_.end() && ask->second.sent_) {
      if (!ask->second.fut_.IsComplete()) continue;
      OwedList list;
      ask->second.next_ = now + kOwedAskEvery;
      if (TakeAnswer(c, *ask->second.fut_, &list)) {
        ask->second.next_ +=
            std::chrono::milliseconds(list.blobs_.size() / kOwedPerMs);
        LogVoided(owed_->blobs_.Answer(c, list, ask->second.sent_at_,
                                       SteadyNow()));
      }
      ask->second.sent_ = false;
    }
    const bool wanted = (round && owed_->blobs_.MustAsk(c)) ||
                        owed_->blobs_.WantAsk(c);
    if (!wanted || !ContainerAlive(c)) continue;
    OwedAsk &a = owed_asks_[c];
    if (now < a.next_) continue;
    auto *ipc = CLIO_CPU_IPC;
    a.sent_at_ = SteadyNow();
    a.fut_ = ipc->Send(ipc->NewTask<HandoffPullTask>(
        clio::run::CreateTaskId(), pool_id_,
        clio::run::PoolQuery::DirectId(c), container_id_, true));
    a.sent_ = true;
  }
}

void Runtime::StepOwedLocked() {
  const auto now = OwedBlobs::Clock::now();
  const clio::run::u64 seq = CLIO_IPC->RejoinNoticeSeq();
  const bool round = OwedRound();
  std::vector<clio::run::u32> peers;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c != container_id_) peers.push_back(c);
  }
  if (round && owed_->blobs_.Seq() != seq) {
    owed_->blobs_.Begin(seq, peers, now,
                owed_done_seq_.load(std::memory_order_acquire) ==
                    owed_->blobs_.Seq());
    owed_asks_.clear();  // an answer sent before this notice may be early
  }
  NoteUnreachableLocked(peers);
  AskPeersLocked(peers, round);
  owed_->blobs_.Prune(peers);
  if (round) SettleRoundLocked(seq, now);
  unsettled_.store(owed_->blobs_.Unsettled(), std::memory_order_release);
  TrimOwnerLogLocked();
}

void Runtime::SettleRoundLocked(clio::run::u64 seq,
                                OwedBlobs::Clock::time_point now) {
  const auto alive = [this](clio::run::u32 c) { return ContainerAlive(c); };
  std::vector<clio::run::u32> missing;
  owed_lists_in_ = owed_->blobs_.ListsIn(alive, &missing);
  if (!owed_lists_in_ && now - owed_->blobs_.Started() >= kOwedListWait) {
    for (clio::run::u32 c : missing) {
      HLOG(kError, "replication: container {} did not say which blobs it "
           "changed while this node was cut off; serving this node's copies, "
           "which may be older (#1566)", c);
      owed_->blobs_.GiveUp(c);
    }
    owed_lists_in_ = true;
  }
  if (owed_lists_in_ && owed_->blobs_.Pending() == 0) {
    // Caches above may have filled from here before the notice. Drop first,
    // then open the fast path.
    CLIO_IPC->NoteHandbackLanded();
    owed_->blobs_.EndRound();
    owed_done_seq_.store(seq, std::memory_order_release);
    HLOG(kInfo, "replication: nothing is owed to this node any more ({} ms "
         "after the rejoin notice)",
         std::chrono::duration<double, std::milli>(
             now - owed_->blobs_.Started())
             .count());
  }
}

clio::run::TaskResume Runtime::AwaitOwed(TagId tag, std::string name,
                                         OwedOp op, OwedHold *hold,
                                         bool *lost) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  *lost = false;
  const std::string key = BlobKey(tag, name);
  const auto t0 = OwedBlobs::Clock::now();
  const auto alive = [this](clio::run::u32 c) { return ContainerAlive(c); };
  while (OwedRound()) {
    OwedBlobs::Verdict v = OwedBlobs::Verdict::kWait;
    {
      std::lock_guard<std::mutex> g(owed_->mu_);
      StepOwedLocked();
      v = owed_->blobs_.Check(key, owed_lists_in_, alive);
      const bool replaces =
          op.whole_ ||
          (v != OwedBlobs::Verdict::kGo && owed_lists_in_ && op.replace_ &&
           owed_->blobs_.Replaces(key, op.off_, op.size_, op.have_));
      if (replaces) {
        // The owed copy is given up only once this operation has succeeded
        // (OwnerChanged); until then pushes of it are put off.
        const bool may = owed_->blobs_.MayReplace(key, op.delete_,
                                                  owed_lists_in_, alive);
        if (may) {
          hold->ChangeLocked(owed_, key, true);
        }
        v = may ? OwedBlobs::Verdict::kGo : OwedBlobs::Verdict::kWait;
      }
    }
    if (v == OwedBlobs::Verdict::kGo) break;
    if (v == OwedBlobs::Verdict::kLost ||
        OwedBlobs::Clock::now() - t0 >= kOwedBlobWait) {
      HLOG(kWarning, "replication: {} changed on a stand-in and has not been "
           "handed back ({}); failing this operation rather than using the "
           "older copy", key,
           v == OwedBlobs::Verdict::kLost ? "its holder is down" : "timeout");
      *lost = true;
      break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kOwedPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AwaitOwedPut(
    clio::run::shared_ptr<clio::cte::core::PutBlobTask> task, OwedHold *hold,
    bool *lost) {
  CLIO_TASK_BODY_BEGIN
  {
    const TagId tag = task->tag_id_;
    const std::string name = task->blob_name_.str();
    OwedOp op;
    // Only one plain range at a fixed offset can be seen to cover the blob.
    op.replace_ = task->segments_.empty() &&
                  (task->flags_ & clio::cte::core::kCtePutAppend) == 0;
    op.off_ = task->offset_;
    op.size_ = task->size_;
    auto sz = GetCoreClient()->AsyncGetBlobSize(
        tag, name, clio::run::PoolQuery::Local(), 0);
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == 0) op.have_ = sz->size_;
    CLIO_CO_AWAIT(AwaitOwed(tag, name, op, hold, lost));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TestReplace(std::string op, bool *fail) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  *fail = false;
  static const char *const path = std::getenv("CLIO_TEST_REPLACE_FILE");
  if (path == nullptr) CLIO_CO_RETURN;
  {
    std::ifstream in(path);
    double ms = 0;
    std::string ops;
    if (!(in >> ms)) CLIO_CO_RETURN;
    in >> ops;
    // Once per kind: a hand-back may itself carry a delete, and holding that
    // too would stop the very pass that has to arrive meanwhile.
    std::error_code ec;
    if (!std::filesystem::create_directory(std::string(path) + "." + op, ec)) {
      CLIO_CO_RETURN;
    }
    *fail = ops.find(op) != std::string::npos;
    HLOG(kWarning, "replication: test hook holds a {} of an owed blob for {} "
         "ms, then {}", op, ms, *fail ? "fails it" : "lets it run");
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 <
           std::chrono::duration<double, std::milli>(ms)) {
      CLIO_CO_AWAIT(clio::run::yield(50000.0));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
