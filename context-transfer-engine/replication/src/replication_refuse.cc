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
 * A returned owner refuses its blobs until it knows what it missed (#1801).
 *
 * A stand-in's changes are on its own disk only. If it is down when the owner
 * comes back, the owner would serve, and change, copies from before them. So
 * a stand-in first leaves a mark on other nodes' disks: "this owner lacks
 * changes, I have them". A returning owner asks every other container. It
 * serves once it has all answers, or all but one and nobody holds a mark that
 * names the missing one. Until then its operations fail with kDataAwayRc.
 * Only the missing node's return ends that, or an operator (`clio-run
 * pool give-up`).
 */

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/replication/replication_runtime.h>
#include <clio_cte/replication/store_ids.h>

#include <algorithm>
#include <sstream>

namespace clio::cte::replication {

namespace {
/** Xattrs of kStoreTag, this node's own notes. */
constexpr const char *kLacksKey = "~lacks.";      ///< + owner: its marks
constexpr const char *kVouchKey = "~vouch";       ///< store it holds for
constexpr const char *kAcceptedKey = "~accepted"; ///< containers given up
/** How long operations wait for the answers before they are refused. Longer
 *  than a peer takes to be seen alive again (its next liveness probe). */
constexpr std::chrono::seconds kKnownWait{15};
/** The same while every container that has not answered counts as down. After a
 *  healed partition those are up, and only the next probe shows it. */
constexpr std::chrono::seconds kPeerBackWait{10};
/** Between two log lines about what a refusing owner waits for. */
constexpr std::chrono::seconds kRefuseLogEvery{60};
constexpr double kMarkPollUs = 1000.0;

/** @return container ids as StandInMarkTask::owners_ */
std::string EncodeOwners(const std::set<clio::run::u32> &owners) {
  std::string s;
  for (clio::run::u32 o : owners) PutInt<clio::run::u32>(&s, o);
  return s;
}

/** @return the container ids in StandInMarkTask::owners_ */
std::set<clio::run::u32> DecodeOwners(const std::string &s) {
  std::set<clio::run::u32> owners;
  size_t off = 0;
  clio::run::u32 o = 0;
  while (off < s.size() && GetInt(s, &off, &o)) owners.insert(o);
  return owners;
}

/** @return a list of nodes for the log */
std::string NodeList(const std::set<clio::run::u32> &containers) {
  std::string s;
  auto *ipc = CLIO_IPC;
  for (clio::run::u32 c : containers) {
    const clio::run::Host *host = ipc->GetHost(c);
    s += (s.empty() ? "node " : ", node ") + std::to_string(c);
    if (host != nullptr) s += " (" + host->ip_address + ")";
  }
  return s;
}
}  // namespace

// ===========================================================================
// This node's own notes
// ===========================================================================

clio::run::TaskResume Runtime::ReadNote(std::string key, std::string *value,
                                        clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  value->clear();
  auto g = GetCoreClient()->AsyncTagGetXattr(kStoreTag, key,
                                             clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(g);
  *rc = g->GetReturnCode();
  if (*rc == 0 && g->found_ != 0) *value = g->value_.str();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteNote(std::string key, std::string value,
                                         clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  auto *cte = GetCoreClient();
  if (value.empty()) {
    auto d = cte->AsyncTagDelXattr(kStoreTag, key, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
    *rc = d->GetReturnCode();
  } else {
    auto s = cte->AsyncTagSetXattr(kStoreTag, key, value, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(s);
    *rc = s->GetReturnCode();
  }
  if (*rc != 0) CLIO_CO_RETURN;
  auto sync = cte->AsyncSyncTag(kStoreTag, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(sync);
  *rc = sync->GetReturnCode();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::OpenMarks(clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  std::vector<clio::run::u32> peers;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c != container_id_) peers.push_back(c);
  }
  if (is_restart_) {
    std::string value;
    for (clio::run::u32 o = 0; o < NumContainers() && *rc == 0; ++o) {
      const std::string key = kLacksKey + std::to_string(o);
      CLIO_CO_AWAIT(ReadNote(key, &value, rc));
      std::istringstream in(value);
      OwedList::Mark m;
      std::lock_guard<std::mutex> g(marks_mu_);
      while (in >> m.holder_ >> m.store_ >> m.token_.boot_ >> m.token_.seq_) {
        marks_[o][{m.holder_, m.store_}] = m;
      }
      CountOldCopiesLocked();
    }
    if (*rc == 0) CLIO_CO_AWAIT(ReadNote(kVouchKey, &value, rc));
    if (*rc == 0 && !value.empty() && value == std::to_string(store_id_)) {
      vouches_.store(true);
    }
    if (*rc == 0) CLIO_CO_AWAIT(ReadNote(kAcceptedKey, &value, rc));
    if (*rc != 0) CLIO_CO_RETURN;
    std::istringstream in(value);
    clio::run::u32 c = 0;
    std::lock_guard<std::mutex> g(owed_->mu_);
    while (in >> c) accepted_.insert(c);
    // Like after a rejoin notice, and before anything is served.
    owed_->blobs_.Begin(CLIO_IPC->RejoinNoticeSeq(), peers,
                        OwedBlobs::Clock::now(), true);
    owed_lists_in_ = false;
    owed_done_seq_.store(~0ull, std::memory_order_release);
  }
  if (!vouches_.load()) {
    std::lock_guard<std::mutex> g(owed_->mu_);
    vouch_left_.insert(peers.begin(), peers.end());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Marks: the stand-in's side
// ===========================================================================

void MarkHold::Take(const std::shared_ptr<MarkState> &state,
                    clio::run::u32 owner) {
  ++state->placed_[owner].users_;
  state_ = state;
  owner_ = owner;
}

MarkHold::~MarkHold() {
  if (!state_) return;
  std::lock_guard<std::mutex> g(state_->mu_);
  --state_->placed_[owner_].users_;
}

clio::run::TaskResume Runtime::EnsureMark(clio::run::u32 owner,
                                          MarkHold *hold, bool *ok,
                                          bool copies) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  const std::shared_ptr<MarkState> placed = copies ? placed_copies_ : placed_;
  auto *ipc = CLIO_CPU_IPC;
  clio::run::u64 epoch = 0;
  ChangeId token;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(placed->mu_);
      // Read under the lock: a node that came or went needs a new mark.
      epoch = ipc->GetMembershipEpoch() + 1;
      MarkState::Placed &p = placed->placed_[owner];
      if (!p.busy_ && p.epoch_ == epoch) {
        hold->Take(placed, owner);
        CLIO_CO_RETURN;
      }
      if (!p.busy_) {
        p.busy_ = true;
        token = NextChangeId();
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kMarkPollUs));
  }
  std::vector<clio::run::Future<StandInMarkTask>> sent;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    // A holder that is back keeps the mark about its copies itself, too.
    if (c == container_id_ || (c == owner && !copies) || !ContainerAlive(c)) {
      continue;
    }
    sent.push_back(SendMark(StandInMarkTask::kSet, c, token, {owner}, copies));
  }
  bool noted = false;
  for (auto &f : sent) {
    CLIO_CO_AWAIT(f);
    noted = noted || f->GetReturnCode() == 0;
  }
  *ok = noted || !MarksNeeded();
  {
    std::lock_guard<std::mutex> g(placed->mu_);
    MarkState::Placed &p = placed->placed_[owner];
    p.busy_ = false;
    p.epoch_ = *ok ? epoch : 0;
    if (*ok) hold->Take(placed, owner);
  }
  if (!noted && LogAwayNow(&no_mark_logged_ms_)) LogNoMark(owner, *ok, copies);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::LogNoMark(clio::run::u32 owner, bool ok, bool copies) {
  const char *what = copies ? "its copies miss changes made here"
                            : "this one changes its blobs";
  if (ok) {
    HLOG(kWarning, "replication: node {} is down, {}, and no other node can "
         "note that. If node {} returns while this one is down, it will "
         "refuse its data", owner, what, owner);
  } else {
    HLOG(kError, "replication: node {} is down, {}, and no other node can "
         "note that. Such changes fail until another node is back "
         "(stand_in_needs_mark)", owner, what);
  }
}

clio::run::Future<StandInMarkTask> Runtime::SendMark(
    StandInMarkTask::Op op, clio::run::u32 to, const ChangeId &token,
    const std::set<clio::run::u32> &owners, bool copies) {
  auto *ipc = CLIO_CPU_IPC;
  return ipc->Send(ipc->NewTask<StandInMarkTask>(
      clio::run::CreateTaskId(), pool_id_, clio::run::PoolQuery::DirectId(to),
      op, container_id_, copies ? OwedList::Mark::kOldCopies : MarkStore(),
      token.boot_, token.seq_, EncodeOwners(owners)));
}

clio::run::u64 Runtime::MarkStore() {
  std::lock_guard<std::mutex> g(handoff_mu_);
  return handoff_log_.IsOpen() ? store_id_ : change_ids_.Next().boot_;
}

ChangeId Runtime::NextChangeId() {
  std::lock_guard<std::mutex> g(handoff_mu_);
  return change_ids_.Next();
}

std::set<clio::run::u32> Runtime::OwnersOwed() {
  std::set<clio::run::u32> owners;
  std::lock_guard<std::mutex> g(handoff_mu_);
  for (const auto &kv : handoff_) {
    if (!kv.second.empty()) owners.insert(kv.first);
  }
  return owners;
}

clio::run::TaskResume Runtime::MarkOn(clio::run::u32 peer, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  for (const bool copies : {false, true}) {
    std::set<clio::run::u32> about = MarkedBy(copies);
    if (!copies) about.erase(peer);
    if (about.empty()) continue;
    const ChangeId token = NextChangeId();
    auto f = SendMark(StandInMarkTask::kSet, peer, token, about, copies);
    CLIO_CO_AWAIT(f);
    *ok = *ok && f->GetReturnCode() == 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::KeepMarks(bool copies, bool *all) {
  CLIO_TASK_BODY_BEGIN
  const std::shared_ptr<MarkState> placed = copies ? placed_copies_ : placed_;
  std::set<clio::run::u32> keep = MarkedBy(copies);
  ChangeId token;
  {
    // A change noted since is held by its user or has a later mark.
    std::lock_guard<std::mutex> g(placed->mu_);
    token = NextChangeId();
    for (auto it = placed->placed_.begin(); it != placed->placed_.end();) {
      if (it->second.users_ != 0 || it->second.busy_) keep.insert(it->first);
      it = keep.count(it->first) == 0 ? placed->placed_.erase(it)
                                      : std::next(it);
    }
  }
  for (clio::run::u32 o : MarkedBy(copies)) keep.insert(o);
  std::vector<clio::run::Future<StandInMarkTask>> sent;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c == container_id_ || !ContainerAlive(c)) continue;
    sent.push_back(SendMark(StandInMarkTask::kKeep, c, token, keep, copies));
  }
  for (auto &f : sent) {
    CLIO_CO_AWAIT(f);
    *all = *all && f->GetReturnCode() == 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepMarks() {
  CLIO_TASK_BODY_BEGIN
  {
    auto *ipc = CLIO_CPU_IPC;
    // Changes that are not settled yet need their mark on the nodes that are
    // up now: one that held it may be gone.
    for (const bool copies : {false, true}) {
      for (clio::run::u32 about : MarkedBy(copies)) {
        MarkHold hold;
        bool ok = false;
        CLIO_CO_AWAIT(EnsureMark(about, &hold, &ok, copies));
      }
    }
    const clio::run::u64 epoch = ipc->GetMembershipEpoch() + 1;
    if (kept_epoch_ != epoch || marks_dirty_.exchange(false)) {
      bool all = true;
      CLIO_CO_AWAIT(KeepMarks(false, &all));
      CLIO_CO_AWAIT(KeepMarks(true, &all));
      kept_epoch_ = epoch;
      if (!all) marks_dirty_.store(true);
    }
  }
  CLIO_CO_AWAIT(StepForget());
  CLIO_CO_AWAIT(StepNotes());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Marks: the node that keeps them
// ===========================================================================

std::vector<OwedList::Mark> Runtime::MarksAbout(clio::run::u32 owner) {
  std::vector<OwedList::Mark> marks;
  std::lock_guard<std::mutex> g(marks_mu_);
  auto it = marks_.find(owner);
  if (it == marks_.end()) return marks;
  for (const auto &m : it->second) marks.push_back(m.second);
  return marks;
}

bool Runtime::ChangeMarkLocked(const StandInMarkTask &task,
                               clio::run::u32 owner, bool named) {
  const ChangeId token{task.boot_, task.seq_};
  auto &marks = marks_[owner];
  const MarkKey key{task.holder_, task.store_};
  auto it = marks.find(key);
  if (task.op_ == StandInMarkTask::kForget) {
    return named && marks.erase(key) != 0;
  }
  if (task.op_ == StandInMarkTask::kKeep && !named && owner == container_id_ &&
      task.store_ == OwedList::Mark::kOldCopies) {
    ChangeId &last = copies_current_[task.holder_];
    if (last.Before(token)) last = token;
  }
  const bool older =
      it == marks.end() || it->second.token_.boot_ < token.boot_ ||
      (it->second.token_.boot_ == token.boot_ &&
       it->second.token_.seq_ < token.seq_);
  if (!older) return false;
  if (task.op_ == StandInMarkTask::kSet) {
    if (!named) return false;
    OwedList::Mark m;
    m.holder_ = task.holder_;
    m.store_ = task.store_;
    m.token_ = token;
    marks[key] = m;
    return true;
  }
  if (named || it == marks.end()) return false;
  marks.erase(it);
  return true;
}

clio::run::TaskResume Runtime::StandInMark(
    clio::run::shared_ptr<StandInMarkTask> &task) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  const std::set<clio::run::u32> named = DecodeOwners(task->owners_.str());
  // One at a time: the notes are written whole, in the order of the changes.
  for (;;) {
    {
      std::lock_guard<std::mutex> g(marks_mu_);
      if (!marks_writing_) {
        marks_writing_ = true;
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kMarkPollUs));
  }
  clio::run::u32 rc = 0;
  for (clio::run::u32 o = 0; o < NumContainers() && rc == 0; ++o) {
    std::ostringstream out;
    {
      std::lock_guard<std::mutex> g(marks_mu_);
      if (!ChangeMarkLocked(*task, o, named.count(o) != 0) &&
          marks_unwritten_.count(o) == 0) {
        continue;
      }
      if (o == container_id_) CountOldCopiesLocked();
      marks_unwritten_.insert(o);
      for (const auto &m : marks_[o]) {
        out << m.second.holder_ << ' ' << m.second.store_ << ' '
            << m.second.token_.boot_ << ' ' << m.second.token_.seq_ << '\n';
      }
    }
    CLIO_CO_AWAIT(WriteNote(kLacksKey + std::to_string(o), out.str(), &rc));
    std::lock_guard<std::mutex> g(marks_mu_);
    if (rc == 0) marks_unwritten_.erase(o);
  }
  {
    std::lock_guard<std::mutex> g(marks_mu_);
    marks_writing_ = false;
  }
  if (rc != 0) {
    HLOG(kError, "replication: could not store the mark that container {} "
         "changes blobs of an absent owner (rc {})", task->holder_, rc);
  }
  task->SetReturnCode(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// The returned owner's side
// ===========================================================================

void Runtime::NoteAnswerLocked(clio::run::u32 peer, const OwedList &list) {
  AdoptOldCopies(list);
  if (vouch_left_.erase(peer) != 0 && vouch_left_.empty()) {
    vouches_.store(true);
    notes_dirty_ = true;
  }
  // While this owner still settles its absence, the answers count together.
  if (!OwedRound()) SettleAcceptedLocked(peer, list);
}

void Runtime::SettleAcceptedLocked(clio::run::u32 peer, const OwedList &list) {
  if (!list.blobs_.empty() || accepted_.erase(peer) == 0) return;
  // Everything it still had is handed back. What it lost was given up.
  notes_dirty_ = true;
  for (const OwedList::Mark &m : owed_->blobs_.NamedMarks()) {
    if (m.holder_ == peer && !m.OldCopies() && m.store_ != list.store_) {
      forget_.insert({m.holder_, m.store_});
    }
  }
}

clio::run::TaskResume Runtime::StepForget() {
  CLIO_TASK_BODY_BEGIN
  std::set<MarkKey> forget;
  {
    std::lock_guard<std::mutex> g(owed_->mu_);
    forget.swap(forget_);
  }
  if (forget.empty()) CLIO_CO_RETURN;
  auto *ipc = CLIO_CPU_IPC;
  std::vector<std::pair<MarkKey, clio::run::Future<StandInMarkTask>>> sent;
  // A node that is down keeps its mark. This one then refuses again after its
  // next start, which is safe, and has to be told again.
  for (const MarkKey &k : forget) {
    for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
      if (c == container_id_ || !ContainerAlive(c)) continue;
      sent.emplace_back(k, ipc->Send(ipc->NewTask<StandInMarkTask>(
          clio::run::CreateTaskId(), pool_id_,
          clio::run::PoolQuery::DirectId(c), StandInMarkTask::kForget, k.first,
          k.second, 0, 0, EncodeOwners({container_id_}))));
    }
  }
  for (auto &f : sent) {
    CLIO_CO_AWAIT(f.second);
    if (f.second->GetReturnCode() == 0) continue;
    std::lock_guard<std::mutex> g(owed_->mu_);
    forget_.insert(f.first);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepNotes() {
  CLIO_TASK_BODY_BEGIN
  std::string accepted;
  {
    std::lock_guard<std::mutex> g(owed_->mu_);
    if (!notes_dirty_) CLIO_CO_RETURN;
    notes_dirty_ = false;
    for (clio::run::u32 c : accepted_) accepted += std::to_string(c) + " ";
  }
  clio::run::u32 rc = 0;
  CLIO_CO_AWAIT(WriteNote(kAcceptedKey, accepted, &rc));
  if (rc == 0 && vouches_.load()) {
    CLIO_CO_AWAIT(WriteNote(kVouchKey, std::to_string(store_id_), &rc));
  }
  if (rc != 0) {
    std::lock_guard<std::mutex> g(owed_->mu_);
    notes_dirty_ = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::StepRefuseLocked(OwedBlobs::Clock::time_point now) {
  const auto alive = [this](clio::run::u32 c) { return ContainerAlive(c); };
  const OwedBlobs::Lists lists =
      owed_->blobs_.Known(alive, MarksNeeded(), accepted_, &missing_);
  owed_lists_in_ = lists == OwedBlobs::Lists::kIn;
  const bool down = std::any_of(
      missing_.begin(), missing_.end(),
      [&alive](clio::run::u32 c) { return !alive(c); });
  const auto waited = now - owed_->blobs_.Started();
  const bool refuse =
      (lists == OwedBlobs::Lists::kRefuse &&
       (!down || waited >= kPeerBackWait)) ||
      (lists == OwedBlobs::Lists::kWait && waited >= kKnownWait);
  if (refuse && !refusing_.exchange(true)) {
    // Caches above may hold copies from before the absence.
    CLIO_IPC->NoteHandbackLanded();
    refuse_logged_ = {};
  } else if (!refuse && owed_lists_in_ && refusing_.exchange(false)) {
    HLOG(kInfo, "replication: this node knows again what it missed; it no "
         "longer refuses its data");
  }
  if (!refuse || now - refuse_logged_ < kRefuseLogEvery) return;
  refuse_logged_ = now;
  HLOG(kError, "replication: this node refuses its data (Host is down). It "
       "was away, and changes made meanwhile may be on {}, which can't be "
       "asked. Start what is down. If it is gone for good, give its changes "
       "up on this node: clio-run pool give-up {} <node>", NodeList(missing_),
       pool_id_.ToString());
}

clio::run::TaskResume Runtime::AwaitKnown(bool *ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  while (OwedRound()) {
    {
      std::lock_guard<std::mutex> g(owed_->mu_);
      StepOwedLocked();
      if (owed_lists_in_) break;
      if (refusing_.load(std::memory_order_acquire)) {
        *ok = false;
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kMarkPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AwaitMayServe(TagId tag, std::string name,
                                             bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  const clio::run::u32 owner = OwnerOf(tag, name);
  // What this node changed itself for an absent owner, it has.
  const bool changed =
      owner != container_id_ && HoldsChangeFor(owner, tag, name);
  if (OwedRound() && !changed) CLIO_CO_AWAIT(AwaitKnown(ok));
  // Not "and the owner is down": a node that just returned takes a dead owner
  // for alive until its first probes fail, while others send it that owner's
  // operations already. Only the hand-back to a live owner reads here.
  const bool hand_back = changed && ContainerAlive(owner);
  if (*ok && !hand_back && RefuseOldCopy(owner)) *ok = false;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MayStandIn(clio::run::u32 owner, TagId tag,
                                          std::string name, MarkHold *hold,
                                          clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  bool ok = true;
  CLIO_CO_AWAIT(AwaitMayServe(tag, name, &ok));
  if (ok) CLIO_CO_AWAIT(EnsureMark(owner, hold, &ok));
  if (!ok) *rc = clio::cte::core::kDataAwayRc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MayChangeForeign(TagId tag, std::string name,
                                                MarkHold *hold,
                                                clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  const clio::run::u32 owner = OwnerOf(tag, name);
  if (owner != container_id_ && !ContainerAlive(owner) &&
      clio::cte::core::FailoverContainer(pool_id_, owner) == container_id_) {
    CLIO_CO_AWAIT(MayStandIn(owner, tag, name, hold, rc));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MayStandInBatch(
    const clio::cte::core::MultiPutBatchView &batch,
    std::unique_ptr<MarkHold[]> *holds, clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  *holds = std::make_unique<MarkHold[]>(batch.size());
  for (size_t d = 0; d < batch.size() && *rc == 0; ++d) {
    if (!batch.RecordValid(d)) continue;
    const auto &desc = batch.descs_[d];
    CLIO_CO_AWAIT(MayStandIn(OwnerOf(desc.tag_id_, desc.blob_name_),
                             desc.tag_id_, desc.blob_name_, &(*holds)[d],
                             rc));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AcceptMissing(std::string container,
                                             std::string *answer) {
  CLIO_TASK_BODY_BEGIN
  std::string accepted;
  clio::run::u32 gone = 0;
  {
    std::istringstream in(container);
    const bool named = static_cast<bool>(in >> gone);
    const bool old = named && !ContainerAlive(gone) && RefuseOldCopy(gone);
    std::lock_guard<std::mutex> g(owed_->mu_);
    if (!named || (!old && (!refusing_.load() || missing_.count(gone) == 0))) {
      *answer = "refused: this node does not wait for node " + container;
      CLIO_CO_RETURN;
    }
    for (clio::run::u32 c : accepted_) accepted += std::to_string(c) + " ";
  }
  accepted += std::to_string(gone) + " ";
  clio::run::u32 rc = 0;
  CLIO_CO_AWAIT(WriteNote(kAcceptedKey, accepted, &rc));
  if (rc != 0) {
    *answer = "failed: could not store it (rc " + std::to_string(rc) + ")";
    CLIO_CO_RETURN;
  }
  *answer = "ok";
  std::lock_guard<std::mutex> g(owed_->mu_);
  accepted_.insert(gone);
  HLOG(kWarning, "replication: an operator gave up what node {} changed "
       "while this node was away. This node serves its older copies. Changes "
       "that no longer fit when node {} returns are kept aside", gone, gone);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::KeepRefused(
    clio::run::shared_ptr<HandoffPushTask> &task, bool *kept) {
  CLIO_TASK_BODY_BEGIN
  *kept = false;
  const ChangeId id = task->Id();
  {
    std::lock_guard<std::mutex> g(owed_->mu_);
    if (accepted_.count(id.Container()) == 0) CLIO_CO_RETURN;
  }
  const std::string key = BlobKey(task->tag_id_, task->blob_name_.str());
  if (task->op_ == HandoffPushTask::kDelete) {
    HLOG(kError, "replication: container {} had deleted {}, but it was "
         "changed here since. It stays", id.Container(), key);
    CLIO_CO_RETURN;
  }
  *kept = true;
  const std::string name =
      key + "@" + std::to_string(id.boot_) + "." + std::to_string(id.seq_);
  auto *cte = GetCoreClient();
  if (task->op_ == HandoffPushTask::kTruncate) {  // the last piece
    auto t = cte->AsyncTruncateBlob(kKeptTag, name, task->new_size_,
                                    clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(t);
    clio::run::u32 rc = t->GetReturnCode();
    if (rc == 0) {
      auto sync =
          cte->AsyncSyncTag(kKeptTag, clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(sync);
      rc = sync->GetReturnCode();
    }
    task->SetReturnCode(rc);
    if (rc != 0) CLIO_CO_RETURN;
    HLOG(kError, "replication: {} was changed both on container {} while "
         "this node was away, and here after its changes were given up. This "
         "node's version counts; the other one is kept as blob {} of tag "
         "{}.{}", key, id.Container(), name, kKeptTag.major_, kKeptTag.minor_);
    CLIO_CO_RETURN;
  }
  auto p = cte->AsyncPutBlob(kKeptTag, name, task->offset_, task->size_,
                             task->blob_data_, config_.replica_score_,
                             clio::cte::core::Context(), 0u,
                             clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(p);
  task->SetReturnCode(p->GetReturnCode());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
