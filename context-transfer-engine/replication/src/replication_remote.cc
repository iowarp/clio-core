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
 * Replication runtime: remote copies and failover. At a blob's owner every
 * change is mirrored to the next remote_copies containers by hash (other
 * nodes), where it is stored as a shadow copy. While the owner's node is
 * dead the core routes the blob to its first live successor, which serves
 * it from the shadow and records what it changed; the changes are handed
 * back when the owner returns (pulled by the owner at restart, pushed by the
 * HandoffSweep otherwise).
 */

#include <clio_cte/replication/replication_runtime.h>
#include <clio_cte/core/blob_placement.h>

#include <algorithm>
#include <cstdlib>

namespace clio::cte::replication {

namespace {
/** Chunk size for copying a shadow back to its owner. */
constexpr clio::run::u64 kHandoffChunk = 4ULL << 20;
/** Poll period while a hand-back pass or the hand-back gate waits (us). */
constexpr double kHandoffWaitUs = 500.0;
/** Conditional-put bits never apply to a mirrored copy. */
constexpr clio::run::u32 kConditionalBits =
    clio::cte::core::Context::kPutIfAbsent |
    clio::cte::core::Context::kPutIfVersion;
}  // namespace

// ===========================================================================
// Placement helpers
// ===========================================================================

clio::run::u32 Runtime::NumContainers() const {
  return clio::cte::core::PoolContainers(pool_id_);
}

clio::run::u32 Runtime::OwnerOf(const TagId &tag,
                                const std::string &name) const {
  const clio::run::u32 n = NumContainers();
  return n == 0 ? container_id_ : clio::cte::core::BlobHash(tag, name) % n;
}

bool Runtime::ContainerAlive(clio::run::u32 container) const {
  return clio::cte::core::ContainerNodeAlive(pool_id_, container);
}

clio::cte::core::Client *Runtime::Self() {
  return self_client_.Ensure(pool_id_);
}

clio::run::TaskResume Runtime::InvalidateCachedEverywhere(TagId tag,
                                                         std::string name) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 c = 0; c < n; ++c) {
    // Container ids are node ids; a dead node's cache died with it.
    if (c == container_id_ || !ContainerAlive(c)) continue;
    auto inval = GetCoreClient()->AsyncDelBlob(
        tag, name, clio::run::PoolQuery::Physical(c),
        clio::cte::core::kDelCacheCopyOnly);
    CLIO_CO_AWAIT(inval);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteHandoff(clio::run::u32 owner, const TagId &tag,
                          const std::string &name, bool deleted, bool meta,
                          clio::run::u64 end) {
  std::lock_guard<std::mutex> g(handoff_mu_);
  const std::string key = std::to_string(tag.major_) + "." +
                          std::to_string(tag.minor_) + "." + name;
  auto &entries = handoff_[owner];
  auto it = entries.find(key);
  // Bytes written here by earlier changes of the same absence count too.
  if (it != entries.end() && !it->second.deleted_ && end != ~0ull) {
    end = std::max(end, it->second.cover_);
  }
  entries[key] = HandoffEntry{tag,         name, deleted, change_ids_.Next(),
                              SteadyNow(), true, meta,    end};
  LogHandoff(kHandoffNote, owner, entries[key]);
}


void Runtime::LogHandback(const TagId &tag, const std::string &name,
                          clio::run::u64 off, clio::run::u64 age_plus_one,
                          bool refused, clio::run::u64 newer_by_ns) {
  // Every one of a short outage, then only doubling counts: a long outage
  // hands back one blob per page written during it.
  constexpr clio::run::u64 kLogFirst = 64;
  std::atomic<clio::run::u64> &count =
      refused ? handbacks_refused_ : handbacks_applied_;
  const clio::run::u64 k = count.fetch_add(1) + 1;
  if (k > kLogFirst && (k & (k - 1)) != 0) return;
  // The change's version is its time: its age as the stand-in measured it.
  const double age_ms =
      age_plus_one == 0 ? -1.0 : static_cast<double>(age_plus_one - 1) / 1e6;
  if (refused) {
    HLOG(kWarning, "replication: REFUSED hand-back of {}.{}/{} at {}: the "
         "stand-in changed it {} ms ago, this owner wrote it {} ms after "
         "that ({} refused so far)", tag.major_, tag.minor_, name, off,
         age_ms, static_cast<double>(newer_by_ns) / 1e6, k);
  } else {
    HLOG(kInfo, "replication: applied hand-back of {}.{}/{} at {}: changed "
         "at the stand-in {} ms ago ({} applied so far)", tag.major_,
         tag.minor_, name, off, age_ms, k);
  }
}

// ===========================================================================
// Writes
// ===========================================================================

clio::run::TaskResume Runtime::TagXattrNewTag(
    clio::run::shared_ptr<clio::cte::core::TagXattrTask> &task, TagId tag,
    std::string key, std::string value) {
  CLIO_TASK_BODY_BEGIN
  std::vector<clio::run::u32> stored, missed;
  clio::run::u32 rc = 0;
  const clio::run::u32 n = NumContainers();
  for (int i = 1;
       i <= config_.remote_copies_ && i < static_cast<int>(n) && rc == 0;
       ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (!ContainerAlive(c)) {
      missed.push_back(c);
      continue;
    }
    auto f = GetCoreClient()->AsyncTagSetXattr(
        tag, key, value, clio::cte::core::kTagXattrNewTag,
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(c)));
    CLIO_CO_AWAIT(f);
    const clio::run::u32 crc = f->GetReturnCode();
    if (crc == 0) {
      stored.push_back(c);
    } else if (clio::cte::core::IsNodeLostRc(crc)) {
      missed.push_back(c);
    } else {
      rc = crc;
    }
  }
  if (rc == 0) {
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kTagXattr,
                                task.template Cast<clio::run::Task>()));
    if (task->GetReturnCode() == 0) {
      missed_.Settle(tag, key, true);
      for (const clio::run::u32 c : missed) missed_.Note(c, tag, key, true);
      CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
      CLIO_CO_RETURN;
    }
  } else {
    task->SetReturnCode(rc);
  }
  // Refused: the copies that took it get back what this owner has, if any.
  for (const clio::run::u32 c : stored) {
    XattrSent sent = XattrSent::kFailed;
    CLIO_CO_AWAIT(ReMirrorXattr(tag, key, c, sent));
    if (sent == XattrSent::kFailed) missed_.Note(c, tag, key, true);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TagXattr(
    clio::run::shared_ptr<clio::cte::core::TagXattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 op = task->op_;
  if (OwedRound()) {
    // Which node's tag it is, is not known here: while this node doesn't know
    // what it missed, none of them can be trusted.
    bool ok = true;
    CLIO_CO_AWAIT(AwaitKnown(&ok));
    if (!ok) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  // Whose tag it is, is not known here either, only that it is another's.
  if ((task->flags_ & clio::cte::core::kTagXattrStandIn) != 0 &&
      RefuseAnyOldCopy()) {
    task->SetReturnCode(clio::cte::core::kDataAwayRc);
    CLIO_CO_RETURN;
  }
  const bool copied = op == clio::cte::core::kTagXattrSet ||
                      op == clio::cte::core::kTagXattrDel;
  // Taken before the core runs on this task object.
  const TagId tag = task->tag_id_;
  const std::string key = task->key_.str();
  const std::string value = copied ? task->value_.str() : std::string();
  if (op == clio::cte::core::kTagXattrSet && config_.remote_copies_ > 0 &&
      (task->flags_ & clio::cte::core::kTagXattrNewTag) != 0) {
    CLIO_CO_AWAIT(TagXattrNewTag(task, tag, key, value));
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kTagXattr,
                              task.template Cast<clio::run::Task>()));
  if (!copied || task->GetReturnCode() != 0 || config_.remote_copies_ <= 0) {
    CLIO_CO_RETURN;
  }
  missed_.Settle(tag, key, true);
  {
    // The copies take the change unconditionally (upsert / absent-is-fine):
    // the create/replace/must-exist checks were the primary's. What a dead
    // holder misses it gets when it is back (CatchUpHolder): standing in
    // for this owner with an older inode record, it would serve an old size,
    // and store it as the newest one with the next change (#1690).
    const clio::run::u32 n = NumContainers();
    for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
         ++i) {
      const clio::run::u32 c = (container_id_ + i) % n;
      if (!ContainerAlive(c)) {
        missed_.Note(c, tag, key, true);
        continue;
      }
      const auto where = clio::run::PoolQuery::DirectId(
          static_cast<clio::run::ContainerId>(c));
      auto f = GetCoreClient()->AsyncTagXattr(
          tag, op, clio::cte::core::kTagXattrCopy, key, value, 0, where);
      CLIO_CO_AWAIT(f);
      const clio::run::u32 crc = f->GetReturnCode();
      if (crc == 0) continue;
      HLOG(kWarning, "replication: copy of xattr {} of {}.{} on container {} "
           "failed (rc {})", key, tag.major_, tag.minor_, c, crc);
      missed_.Note(c, tag, key, true);
      // A holder lost meanwhile is a dead one (above). One that is alive and
      // has no copy is not what the caller was promised.
      if (!clio::cte::core::IsNodeLostRc(crc)) task->SetReturnCode(crc);
    }
  }
  CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}


clio::run::TaskResume Runtime::FindAnyNodeCopy(
    clio::run::shared_ptr<clio::cte::core::GetBlobSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  bool found = false, sure = true;
  {
    std::vector<clio::run::Future<clio::cte::core::GetBlobSizeTask>> asked;
    const clio::run::u32 n = NumContainers();
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c != container_id_ && !ContainerAlive(c)) {
        sure = false;
        continue;
      }
      asked.push_back(GetCoreClient()->AsyncGetBlobSize(
          tag, name,
          clio::run::PoolQuery::DirectId(
              static_cast<clio::run::ContainerId>(c)),
          clio::cte::core::kAnyNodeCopy));
    }
    for (auto &f : asked) {
      CLIO_CO_AWAIT(f);
      found = found || f->GetReturnCode() == 0;
      sure = sure && f->GetReturnCode() == 1 &&
             f->size_ == clio::cte::core::kSurelyNoCopy;
    }
  }
  task->size_ = sure ? clio::cte::core::kSurelyNoCopy : 0;
  task->SetReturnCode(found  ? 0
                      : sure ? 1
                             : clio::cte::core::kGetBlobIoErrorRc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MirrorRange(TagId tag, std::string name,
                                           clio::run::u64 off,
                                           clio::run::u64 size,
                                           ctp::ipc::ShmPtr<> data,
                                           float score,
                                           clio::run::u32 flags) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (!ContainerAlive(c)) {
      // Degraded: one copy fewer for now. Its copy is now stale; when it is
      // back the sweep re-copies the blob (a later owner loss would serve
      // the stale copy as current otherwise).
      NoteRemirror(c, tag, name);
      continue;
    }
    Context ctx;
    ctx.op_flags_ |= Context::kShadowCopy;
    auto p = Self()->AsyncPutBlob(tag, name, off, size, data, score, ctx, flags,
                                  clio::run::PoolQuery::DirectId(c));
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() != 0) {
      HLOG(kWarning, "replication: remote copy of {}.{}/{} on container {} "
           "failed (rc {})", tag.major_, tag.minor_, name, c,
           p->GetReturnCode());
      NoteRemirror(c, tag, name);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::CatchUpDue(clio::run::u32 holder) {
  if (!ContainerAlive(holder)) return false;
  std::lock_guard<std::mutex> g(remirror_mu_);
  auto bo = remirror_backoff_.find(holder);
  return bo == remirror_backoff_.end() ||
         std::chrono::steady_clock::now() >= bo->second.first;
}

clio::run::TaskResume Runtime::CatchUpHolder(const MissedList::Work &work) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 holder = work.holder_;
  const size_t total = work.blobs_.size();
  clio::run::u32 done = 0;
  size_t kept = 0;
  for (size_t at = 0; at < total;) {
    std::vector<MissedList::Blob> good, bad;
    for (const size_t end = std::min(at + kCatchUpBatch, total); at < end;
         ++at) {
      const MissedList::Blob &b = work.blobs_[at];
      bool ok = false;
      if (b.xattr_) {
        XattrSent sent = XattrSent::kFailed;
        CLIO_CO_AWAIT(ReMirrorXattr(b.tag_, b.name_, holder, sent));
        ok = sent == XattrSent::kDone;
        if (sent == XattrSent::kKept) ++kept;
      } else {
        CLIO_CO_AWAIT(ReMirror(b.tag_, b.name_, holder, ok));
      }
      (ok ? good : bad).push_back(b);
    }
    bool stored = false;
    if (!good.empty()) {
      // One commit covers everything the holder's core took before it.
      auto sync = GetCoreClient()->AsyncSyncTag(
          good.back().tag_, clio::run::PoolQuery::DirectId(holder));
      CLIO_CO_AWAIT(sync);
      stored = sync->GetReturnCode() == 0;
    }
    missed_.End(holder, good, stored);
    missed_.End(holder, bad, false);
    if (stored) done += static_cast<clio::run::u32>(good.size());
  }
  NoteRemirrorPass(holder, done, total);
  marks_dirty_.store(true);  // its copies may all be current now
  HLOG(kInfo, "replication: re-copied {} of {} blob(s) and tag xattr(s) to "
       "container {} that missed them while down", done, total, holder);
  if (kept != 0) {
    // They stay listed. The owner takes the holder's record over, or puts
    // its own in place, when it next uses it; that change is mirrored.
    HLOG(kWarning, "replication: container {} changed {} tag xattr(s) itself "
         "while it stood in for this node, and keeps them for now", holder,
         kept);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteRemirrorPass(clio::run::u32 holder, clio::run::u32 done,
                               size_t total) {
  constexpr clio::run::u64 kFirstBackoffMs = 1000;
  constexpr clio::run::u64 kMaxBackoffMs = 60000;
  std::lock_guard<std::mutex> g(remirror_mu_);
  if (done != 0 || total == 0) {
    remirror_backoff_.erase(holder);
    return;
  }
  auto &bo = remirror_backoff_[holder];
  bo.second = bo.second == 0 ? kFirstBackoffMs
                             : std::min(kMaxBackoffMs, bo.second * 2);
  bo.first = std::chrono::steady_clock::now() +
             std::chrono::milliseconds(bo.second);
}

bool Runtime::HoldsChangeFor(clio::run::u32 owner, const TagId &tag,
                             const std::string &name) {
  const std::string key = std::to_string(tag.major_) + "." +
                          std::to_string(tag.minor_) + "." + name;
  std::lock_guard<std::mutex> g(handoff_mu_);
  auto it = handoff_.find(owner);
  return it != handoff_.end() && it->second.count(key) != 0;
}

void Runtime::NoteRemirror(clio::run::u32 holder, const TagId &tag,
                           const std::string &name) {
  constexpr size_t kLogFrom = 1u << 20;
  missed_.Note(holder, tag, name);
  // Counting takes the list's lock: now and then is enough.
  if ((missed_notes_.fetch_add(1, std::memory_order_relaxed) + 1) % kLogFrom !=
      0) {
    return;
  }
  const size_t size = missed_.Size();
  if (size < kLogFrom) return;
  HLOG(kWarning, "replication: {} blobs changed here while the node with "
       "their copies could not take it (container {} and others). Each is "
       "kept in memory until that node is back", size, holder);
}

bool Runtime::CopyMissedChange(const TagId &tag, const std::string &name) {
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    if (missed_.Has((container_id_ + i) % n, tag, name)) return true;
  }
  return false;
}

void Runtime::NoteCopiesMissed(const TagId &tag, const std::string &name,
                               clio::run::u32 except, bool down) {
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (c == except || (down && ContainerAlive(c))) continue;
    NoteRemirror(c, tag, name);
  }
}

std::string Runtime::CopyLists() {
  const size_t missed = missed_.Size();
  const std::string held = WhatIsNotHandedBack();
  return "{\"missed\": " + std::to_string(missed) +
         ", \"unknown\": " + std::to_string(missed_.NumUnknown()) +
         ", \"compared\": " + std::to_string(compare_.Size()) +
         ", \"old_here\": " + std::to_string(old_copies_.load()) +
         (missed == 0 && held.empty() && !OwedRound() && !unsettled_.load()
              ? std::string()
              : WhyNotCaughtUp() + WhatPeersOwe() + held) + "}";
}

std::string Runtime::WhyNotCaughtUp() {
  const clio::run::u64 now = static_cast<clio::run::u64>(SteadyNow()) / 1000000;
  std::string s = std::string(", \"sweep\": \"") + sweep_step_.load() +
                  "\", \"sweep_step_ms\": " +
                  std::to_string(now - sweep_step_ms_.load());
  s += std::string(", \"round\": ") + (OwedRound() ? "1" : "0");
  s += std::string(", \"unsettled\": ") + (unsettled_.load() ? "1" : "0");
  s += std::string(", \"exposed\": ") + (Exposed() ? "1" : "0");
  std::lock_guard<std::mutex> g(remirror_mu_);
  for (const auto &bo : remirror_backoff_) {
    s += ", \"backoff_ms_" + std::to_string(bo.first) +
         "\": " + std::to_string(bo.second.second);
  }
  return s;
}

std::string Runtime::WhatPeersOwe() {
  const SteadyNs now = SteadyNow();
  std::string s;
  std::lock_guard<std::mutex> g(owed_->mu_);
  s += ", \"pending\": " + std::to_string(owed_->blobs_.Pending());
  s += std::string(", \"lists_in\": ") + (owed_lists_in_ ? "1" : "0");
  for (const auto &a : owed_asks_) {
    const std::string c = std::to_string(a.first);
    const clio::run::u64 ms =
        static_cast<clio::run::u64>(now - a.second.sent_at_) / 1000000;
    s += ", \"asked_" + c + "_ms_ago\": " + std::to_string(ms);
    s += ", \"waits_for_" + c + "\": " + (a.second.sent_ ? "1" : "0");
    s += ", \"last_rc_" + c + "\": " + std::to_string(a.second.last_rc_);
    const OwedList *list = owed_->blobs_.AnswerOf(a.first);
    if (list == nullptr) continue;
    s += ", \"owes_" + c + "\": " + std::to_string(list->blobs_.size());
  }
  return s;
}

void Runtime::SweepStep(const char *step) {
  sweep_step_ms_.store(static_cast<clio::run::u64>(SteadyNow()) / 1000000);
  sweep_step_.store(step);
}

clio::run::TaskResume Runtime::DeleteCopy(TagId tag, std::string name,
                                          clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  auto d = Self()->AsyncDelBlob(tag, name,
                                clio::run::PoolQuery::DirectId(holder));
  CLIO_CO_AWAIT(d);
  ok = d->GetReturnCode() == 0 ||
       clio::cte::core::IsBlobAbsentRc(d->GetReturnCode());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SendXattr(TagId tag, std::string key,
                                         clio::run::u32 holder,
                                         XattrSent &out) {
  CLIO_TASK_BODY_BEGIN
  out = XattrSent::kFailed;
  auto *cte = GetCoreClient();
  const auto where = clio::run::PoolQuery::DirectId(
      static_cast<clio::run::ContainerId>(holder));
  std::string sent;
  bool sent_found = false;
  // A change made here meanwhile is mirrored by itself (TagXattr) and may
  // reach the holder before the older value read here: send again until what
  // was sent is still what this owner has.
  for (int round = 0; round < 16; ++round) {
    auto g = cte->AsyncTagGetXattr(tag, key, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) CLIO_CO_RETURN;
    const bool found = g->found_ != 0;
    const std::string value = found ? g->value_.str() : std::string();
    if (round > 0 && found == sent_found && value == sent) {
      out = XattrSent::kDone;
      CLIO_CO_RETURN;
    }
    auto f = cte->AsyncTagXattr(
        tag, clio::cte::core::kTagXattrCatchUp,
        found ? 0u : clio::cte::core::kTagXattrAbsent, key, value, 0, where);
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() == clio::cte::core::kTagXattrChangedHereRc) {
      out = XattrSent::kKept;
      CLIO_CO_RETURN;
    }
    if (f->GetReturnCode() != 0) CLIO_CO_RETURN;
    sent = value;
    sent_found = found;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReMirrorXattr(TagId tag, std::string key,
                                             clio::run::u32 holder,
                                             XattrSent &out) {
  CLIO_TASK_BODY_BEGIN
  CLIO_CO_AWAIT(SendXattr(tag, key, holder, out));
  if (key.empty() && out == XattrSent::kDone) {
    // All were removed at the holder. Those set here since go with them.
    auto l = GetCoreClient()->AsyncTagListXattr(tag, std::string(), 0,
                                                clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(l);
    if (l->GetReturnCode() != 0) out = XattrSent::kFailed;
    const std::vector<std::string> keys = l->keys_;
    for (size_t i = 0; i < keys.size() && out == XattrSent::kDone; ++i) {
      CLIO_CO_AWAIT(SendXattr(tag, keys[i], holder, out));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReMirror(TagId tag, std::string name,
                                        clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  // Under the blob's write token, so no client write lands between reading
  // the primary and writing the copy (its own mirror runs after it unlocks,
  // so it reaches the copy after this one).
  {
    std::vector<std::string> keys{BlobKey(tag, name)};
    CLIO_CO_AWAIT(LockBlobs(keys));
    auto *cte = GetCoreClient();
    clio::run::u64 size = 0;
    bool sure = false;
    CLIO_CO_AWAIT(SizeToMirror(tag, name, &size, &sure));
    if (!sure || size == 0) {
      // Bytes lost here must not be cut off the copy as well, and the copy
      // stays listed: it is older. Deleted or cut to nothing: so must the
      // copy be, or it would be fetched back. Not while a stand-in may have
      // written it anew.
      if (sure && !Exposed()) {
        CLIO_CO_AWAIT(DeleteCopy(tag, name, holder, ok));
      }
      UnlockBlobs(keys);
      CLIO_CO_RETURN;
    }
    bool good = true;
    for (clio::run::u64 off = 0; off < size && good;
         off += kHandoffChunk) {
      const clio::run::u64 len = std::min(kHandoffChunk, size - off);
      auto buf = CLIO_IPC->AllocateBuffer(len);
      if (buf.IsNull()) {
        good = false;
        break;
      }
      ctp::ipc::ShmPtr<> bp = buf.shm_.template Cast<void>();
      auto g = cte->AsyncGetBlob(tag, name, off, len, 0u, bp,
                                 clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(g);
      if (g->GetReturnCode() != 0) {
        CLIO_IPC->FreeBuffer(buf);
        good = false;
        break;
      }
      Context ctx;
      ctx.op_flags_ |= Context::kShadowCopy;
      // The first chunk replaces the copy, so a stale tail (the blob was
      // truncated meanwhile) does not survive.
      auto p = Self()->AsyncPutBlob(
          tag, name, off, len, bp, config_.replica_score_, ctx,
          off == 0 ? clio::cte::core::kCtePutReplace : 0u,
          clio::run::PoolQuery::DirectId(holder));
      CLIO_CO_AWAIT(p);
      CLIO_IPC->FreeBuffer(buf);
      good = p->GetReturnCode() == 0;
    }
    if (good) {
      // A delete or a cut does not take the write token: one that ran while
      // the copy was on its way may have reached the holder before it. Then
      // this copy is behind again.
      auto now = cte->AsyncGetBlobSize(tag, name, clio::run::PoolQuery::Local(),
                                       0);
      CLIO_CO_AWAIT(now);
      good = now->GetReturnCode() == 0 && now->size_ - now->lost_bytes_ >= size;
    }
    UnlockBlobs(keys);
    ok = good;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReadRemoteCopy(
    clio::run::shared_ptr<clio::cte::core::GetBlobTask> &task, bool &served,
    clio::run::u32 *served_by) {
  CLIO_TASK_BODY_BEGIN
  served = false;
  const clio::run::u32 n = NumContainers();
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n) &&
                  !served; ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    // Older than what this owner has: a deleted page would be served again.
    if (!ContainerAlive(c) || missed_.Has(c, tag, name)) continue;
    const clio::run::PoolQuery at = clio::run::PoolQuery::DirectId(c);
    // One scalar read per region: the task's own range, or each segment of
    // a vectored read into that segment's buffer.
    std::vector<clio::cte::core::BlobSegment> regions;
    if (task->segments_.empty()) {
      regions.emplace_back(task->offset_, task->size_, task->blob_data_);
    } else {
      for (size_t k = 0; k < task->segments_.size(); ++k) {
        regions.push_back(task->segments_[k]);
      }
    }
    bool all = true;
    for (size_t k = 0; k < regions.size() && all; ++k) {
      auto g = GetCoreClient()->AsyncGetBlob(tag, name, regions[k].blob_off_,
                                             regions[k].size_, task->flags_,
                                             regions[k].data_, at);
      CLIO_CO_AWAIT(g);
      all = g->GetReturnCode() == 0;
    }
    if (all) {
      HLOG(kWarning, "replication: {}.{}/{} not readable from its owner's "
           "copies (device down, or the primary lost its bytes in a "
           "restart); served from the remote copy on container {}",
           tag.major_, tag.minor_, name, c);
      served = true;
      if (served_by != nullptr) *served_by = c;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/** Resends of a forwarded put whose owner died mid-flight. */
constexpr int kForwardRetries = 10;
/** Wait between those resends (us): the cluster needs a moment to mark the
 *  node dead, after which failover routes to its successor. */
constexpr double kForwardRetryUs = 1000000.0;
}  // namespace

clio::run::TaskResume Runtime::PutBlob(
    clio::run::shared_ptr<clio::cte::core::PutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->context_.replica_ != 0) {
    CLIO_CO_AWAIT(PutBlobLocal(task));
    CLIO_CO_RETURN;
  }
  // A failover write is recorded for hand-back whatever remote_copies_ is
  // (#1130): with no remote copy (replication_factor 1, the default) the
  // stand-in holds the ONLY copy of what was written while the owner was
  // down, and the owner returns without it unless it is handed back.
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  const clio::run::u32 owner = OwnerOf(tag, name);
  if (owner != container_id_) {
    // A copy mirrored from the owner, or -- with no shadow mark -- a client
    // write routed here because the owner is down (failover).
    const bool failover =
        (task->context_.op_flags_ & Context::kShadowCopy) == 0;
    if (!failover && HoldsChangeFor(owner, tag, name)) {
      // The owner re-copies its blob, but this node changed it as the
      // owner's stand-in and has not handed that back yet: the copy is the
      // older bytes. Refused; the owner tries again next sweep (#1592).
      task->SetReturnCode(kHandoffBusyRc);
      CLIO_CO_RETURN;
    }
    if (!failover) {
      // A remote copy is ONE copy on this holder: no local replicas of it
      // (num_replicas protects the owner's devices). Running the write-
      // through here stored every byte 2 x (1 + num_replicas) times (#1460).
      CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kPutBlob,
                                  task.template Cast<clio::run::Task>()));
      CLIO_CO_RETURN;
    }
    MarkHold mark;
    clio::run::u32 refused = 0;
    CLIO_CO_AWAIT(MayStandIn(owner, tag, name, &mark, &refused));
    if (refused != 0) {
      task->SetReturnCode(refused);
      CLIO_CO_RETURN;
    }
    task->context_.op_flags_ |= Context::kShadowCopy;
    CLIO_CO_AWAIT(PutBlobLocal(task));
    if (failover && task->GetReturnCode() == 0) {
      clio::run::u64 lo = 0, end = 0;
      clio::cte::core::BlobRequestRange(*task, &lo, &end);
      NoteHandoff(owner, tag, name, false,
                  (task->context_.op_flags_ & Context::kMetaBlob) != 0, end);
      CLIO_CO_AWAIT(InvalidateCachedEverywhere(tag, name));
    }
    CLIO_CO_RETURN;
  }
  // This container owns the blob: after a restart, the stand-in's copy of
  // it lands first.
  if ((task->context_.op_flags_ & Context::kHandoffPush) != 0) {
    // Only a node from before change ids hands back this way. Its change
    // cannot be ordered against this owner's; it keeps it.
    HLOG(kError, "replication: refused a hand-back of {}.{}/{} from a node "
         "that runs an older version: every node needs the same build "
         "(#1592)", tag.major_, tag.minor_, name);
    task->SetReturnCode(kHandoffBusyRc);
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(AwaitHandback());
  // A cache above flushes bytes it took earlier. Which flush says so, and
  // which counts as a write made now:
  // - A flush of writes this owner's own cache buffered carries the time it
  //   took the OLDEST of them (Context::written_at_ns_). The owner may have
  //   been cut off in between, and then a stand-in took newer writes: the
  //   older bytes must not land over them.
  // - A range another node sends here to land counts from its arrival, as
  //   does every direct write. Close-to-open promises others those bytes
  //   only from that node's fsync, and the fsync is what sends them. Dated
  //   back, a range could be dropped because of a neighbouring range of the
  //   same blob that was fsynced in the meantime (no ranges yet, #1603).
  // A dropped write was acknowledged, so the file's next fsync must fail.
  const SteadyNs written =
      static_cast<SteadyNs>(task->context_.written_at_ns_);
  if (written != 0) {
    bool newer = false;
    CLIO_CO_AWAIT(PutSuperseded(BlobKey(tag, name), written, &newer));
    if (newer) {
      NoteDropped(tag);
      task->SetReturnCode(0);  // the flush is done with these bytes
      CLIO_CO_RETURN;
    }
  }
  OwedHold hold;
  if (OwedRound()) {
    clio::run::u32 lost = 0;
    CLIO_CO_AWAIT(AwaitOwedPut(task, &hold, &lost));
    if (lost != 0) {
      task->SetReturnCode(lost);
      CLIO_CO_RETURN;
    }
  }
  if (hold.Replacing()) {
    bool fail = false;
    CLIO_CO_AWAIT(TestReplace("put", &fail));
    if (fail) {
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
  }
  // A copy that is longer than what replaces it must not keep its tail.
  clio::run::u32 mirror_flags = task->flags_ & clio::cte::core::kCtePutReplace;
  clio::run::u64 lo = 0, end = 0;
  clio::cte::core::BlobRequestRange(*task, &lo, &end);
  // Replacing keeps what is before its first byte.
  const bool whole = mirror_flags != 0 && lo == 0;
  if (!whole) {
    bool unknown = false;
    CLIO_CO_AWAIT(CheckUnknown(tag, name, &unknown));
    if (unknown) {  // what is around these bytes is lost
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
    bool here = true;
    CLIO_CO_AWAIT(BeforeOwnerChange(tag, name, here));
    if (!here) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  bool missing = false;
  CLIO_CO_AWAIT(MissingHere(tag, name, &missing));
  CompareStates::Hold no_compare;
  NoteCompareChange(tag, name, mirror_flags != 0 ? &no_compare : nullptr);
  HoldChange(tag, name, &hold);
  // Before it happens, as for a delete: a crash in between must not leave a
  // copy that looks current and is longer. Not if the old bytes are only in
  // that copy: if this put fails, "missing here, and the copy missed a
  // change" would read as deleted. MirrorRange notes it before the ack.
  if (mirror_flags != 0 && !missing) {
    NoteCopiesMissed(tag, name, container_id_, true);
  }
  const SteadyNs began = written != 0 ? written : SteadyNow();
  CLIO_CO_AWAIT(PutBlobLocal(task));
  if (task->GetReturnCode() != 0) CLIO_CO_RETURN;
  if (whole) missed_.Settle(tag, name);
  if (!OwnerChanged(tag, name, began, &hold)) {
    NoteCopiesMissed(tag, name, container_id_);
    task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
    CLIO_CO_RETURN;
  }
  std::vector<clio::cte::core::BlobRegion> regions;
  clio::cte::core::ForEachBlobRegion(*task,
      [&regions](const clio::cte::core::BlobRegion &r) {
        regions.push_back(r);
        return true;
      });
  for (const auto &r : regions) {
    CLIO_CO_AWAIT(MirrorRange(tag, name, r.blob_off_, r.size_, r.data_,
                              config_.replica_score_, mirror_flags));
    mirror_flags = 0;  // the first range replaces, the others add to it
  }
  CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MultiPutBlob(
    clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  CLIO_CO_AWAIT(AwaitHandback());
  if (task->context_.replica_ != 0) {
    CLIO_CO_AWAIT(MultiPutBlobLocal(task));
    CLIO_CO_RETURN;
  }
  clio::cte::core::MultiPutBatchView batch;
  if (!clio::cte::core::MultiPutBatchView::Attach(*task, &batch)) {
    CLIO_CO_AWAIT(MultiPutBlobLocal(task));
    CLIO_CO_RETURN;
  }
  // A client's write-behind batch mixes blobs of many owners and arrives at
  // the submitting node. Records this container serves take the batched
  // local path; if any belongs elsewhere, every record goes through the
  // replication layer at its owner, so its replicas and remote copies are
  // written (the core alone would forward them to the owner's core).
  bool all_here = true;
  // And the batched path applies one shadow mark to every record, so it is
  // only right when the records are all this container's own or all held
  // for a dead owner. A mixed batch (some pages owned here, some standing
  // in) goes record by record: PutBlob decides ownership per blob. Deciding
  // from the route blob alone left this owner's records unmirrored (its
  // successor later read them as holes -- zeros) or a dead owner's records
  // never handed back.
  int owned = 0, foreign = 0;
  for (size_t d = 0; d < batch.size() && all_here; ++d) {
    if (!batch.RecordValid(d)) continue;
    const auto &desc = batch.descs_[d];
    const clio::run::u32 owner = OwnerOf(desc.tag_id_, desc.blob_name_);
    all_here = clio::cte::core::FailoverContainer(pool_id_, owner) ==
               container_id_;
    (owner == container_id_ ? owned : foreign)++;
  }
  if (owned > 0 && foreign > 0) all_here = false;
  if (owned > 0 && all_here) {
    bool doubt = false;
    CLIO_CO_AWAIT(BatchInDoubt(batch, &doubt));
    all_here = !doubt;
  }
  if (!all_here) {
    task->num_ok_ = 0;
    task->first_rc_ = 0;
    for (size_t d = 0; d < batch.size(); ++d) {
      if (!batch.RecordValid(d)) continue;
      const auto &desc = batch.descs_[d];
      Context ctx = task->context_;
      auto p = Self()->AsyncPutBlob(desc.tag_id_, desc.blob_name_,
                                    desc.offset_, desc.size_,
                                    batch.RecordSlice(d), desc.score_, ctx,
                                    desc.flags_,
                                    clio::run::PoolQuery::Dynamic());
      CLIO_CO_AWAIT(p);
      // The owner died with this put in flight: re-resolve it (failover now
      // names the successor) and write again -- a put is idempotent.
      for (int attempt = 0; attempt < kForwardRetries &&
                            clio::cte::core::IsNodeLostRc(p->GetReturnCode());
           ++attempt) {
        HLOG(kWarning, "replication: owner of {}.{}/{} was lost with the put "
             "in flight; resending (attempt {})", desc.tag_id_.major_,
             desc.tag_id_.minor_, desc.blob_name_, attempt + 1);
        CLIO_CO_AWAIT(clio::run::yield(kForwardRetryUs));
        p = Self()->AsyncPutBlob(desc.tag_id_, desc.blob_name_, desc.offset_,
                                 desc.size_, batch.RecordSlice(d), desc.score_,
                                 ctx,
                                 desc.flags_ & clio::cte::core::kCtePutReplace,
                                 clio::run::PoolQuery::Dynamic());
        CLIO_CO_AWAIT(p);
      }
      if (p->GetReturnCode() == 0) {
        task->num_ok_++;
      } else if (task->first_rc_ == 0) {
        task->first_rc_ = p->GetReturnCode();
      }
    }
    task->SetReturnCode(task->first_rc_);
    CLIO_CO_RETURN;
  }
  // Here every record is owned here, or every record is held for a dead
  // owner (a mixed batch went record by record above).
  std::unique_ptr<MarkHold[]> marks;
  if (foreign > 0) {
    clio::run::u32 refused = 0;
    CLIO_CO_AWAIT(MayStandInBatch(batch, &marks, &refused));
    if (refused != 0) {
      task->num_ok_ = 0;
      task->first_rc_ = refused;
      task->SetReturnCode(refused);
      CLIO_CO_RETURN;
    }
    task->context_.op_flags_ |= Context::kShadowCopy;  // standing in
  }
  std::unique_ptr<OwedHold[]> holds;
  std::unique_ptr<CompareStates::Hold[]> no_compare;
  if (owned > 0) {
    no_compare = NoteBatchChange(batch);
    HoldBatch(batch, &holds);
  }
  const SteadyNs began = SteadyNow();
  CLIO_CO_AWAIT(MultiPutBlobLocal(task));
  if (task->GetReturnCode() != 0) CLIO_CO_RETURN;
  CLIO_CO_AWAIT(FinishBatch(task, batch, began, holds.get()));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::HoldBatch(const clio::cte::core::MultiPutBatchView &batch,
                        std::unique_ptr<OwedHold[]> *holds) {
  *holds = std::make_unique<OwedHold[]>(batch.size());
  std::lock_guard<std::mutex> g(owed_->mu_);
  for (size_t d = 0; d < batch.size(); ++d) {
    if (!batch.RecordValid(d)) continue;
    (*holds)[d].ChangeLocked(owed_, BlobKey(batch.descs_[d].tag_id_,
                                            batch.descs_[d].blob_name_),
                             false);
  }
}

clio::run::TaskResume Runtime::FinishBatch(
    clio::run::shared_ptr<clio::cte::core::MultiPutBlobTask> &task,
    clio::cte::core::MultiPutBatchView &batch, SteadyNs began,
    OwedHold *holds) {
  CLIO_TASK_BODY_BEGIN
  for (size_t d = 0; d < batch.size(); ++d) {
    if (!batch.RecordValid(d)) continue;
    const auto &desc = batch.descs_[d];
    const clio::run::u32 rec_owner = OwnerOf(desc.tag_id_, desc.blob_name_);
    if (rec_owner != container_id_) {
      // Standing in for a dead owner: always hand back (#1130).
      NoteHandoff(rec_owner, desc.tag_id_, desc.blob_name_, false,
                  (task->context_.op_flags_ & Context::kMetaBlob) != 0,
                  desc.offset_ + desc.size_);
      continue;
    }
    if (!OwnerChanged(desc.tag_id_, desc.blob_name_, began,
                      holds != nullptr ? &holds[d] : nullptr)) {
      NoteCopiesMissed(desc.tag_id_, desc.blob_name_, container_id_);
      task->first_rc_ = clio::cte::core::kGetBlobIoErrorRc;
      task->SetReturnCode(task->first_rc_);
      CLIO_CO_RETURN;
    }
    if (config_.remote_copies_ <= 0) continue;
    CLIO_CO_AWAIT(MirrorRange(desc.tag_id_, desc.blob_name_, desc.offset_,
                              desc.size_, batch.RecordSlice(d),
                              config_.replica_score_,
                              desc.flags_ & clio::cte::core::kCtePutReplace));
  }
  CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
  if (task->GetReturnCode() != 0) task->first_rc_ = task->GetReturnCode();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DelBlob(
    clio::run::shared_ptr<clio::cte::core::DelBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  OwedHold hold;
  MarkHold mark;
  CompareStates::Hold no_compare;
  if ((task->del_flags_ & clio::cte::core::kDelCacheCopyOnly) == 0) {
    clio::run::u32 refused = 0;
    CLIO_CO_AWAIT(MayChangeForeign(tag, name, &mark, &refused));
    if (refused != 0) {
      task->SetReturnCode(refused);
      CLIO_CO_RETURN;
    }
  }
  if ((task->del_flags_ & clio::cte::core::kDelCacheCopyOnly) == 0 &&
      OwedRound() && OwnerOf(tag, name) == container_id_) {
    OwedOp op;
    op.whole_ = op.delete_ = true;
    clio::run::u32 lost = 0;
    CLIO_CO_AWAIT(AwaitOwed(tag, name, op, &hold, &lost));
    if (lost != 0) {
      task->SetReturnCode(lost);
      CLIO_CO_RETURN;
    }
  }
  if (hold.Replacing()) {
    bool fail = false;
    CLIO_CO_AWAIT(TestReplace("delete", &fail));
    if (fail) {
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
  }
  if ((task->del_flags_ & clio::cte::core::kDelCacheCopyOnly) == 0) {
    if (NoteCompareChange(tag, name, &no_compare)) {
      CLIO_CO_AWAIT(AwaitFetch(tag, name));
    }
    HoldChange(tag, name, &hold);
    if (OwnerOf(tag, name) == container_id_) {
      NoteCopiesMissed(tag, name, container_id_, true);
    }
  }
  const SteadyNs began = SteadyNow();
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kDelBlob,
                              task.template Cast<clio::run::Task>()));
  // A cache-copy invalidation touches only this node's cache copy.
  if (task->del_flags_ & clio::cte::core::kDelCacheCopyOnly) CLIO_CO_RETURN;
  const clio::run::u32 owner = OwnerOf(tag, name);
  if (owner != container_id_) {
    // Standing in for a dead owner: it must learn of the delete (#1130:
    // whatever remote_copies_ is).
    if (clio::cte::core::FailoverContainer(pool_id_, owner) == container_id_) {
      NoteHandoff(owner, tag, name, true);
      CLIO_CO_AWAIT(InvalidateCachedEverywhere(tag, name));
    }
    CLIO_CO_RETURN;
  }
  if (task->GetReturnCode() != 0) {
    // "Not found" is as good as deleted. If the blob is still here, the
    // delete failed: nothing a stand-in holds may be dropped for it.
    auto sz = GetCoreClient()->AsyncGetBlobSize(
        tag, name, clio::run::PoolQuery::Local(), 0);
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == 0) CLIO_CO_RETURN;
  }
  missed_.Settle(tag, name);
  if (!OwnerChanged(tag, name, began, &hold)) {
    NoteCopiesMissed(tag, name, container_id_);
    task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(MirrorDelete(tag, name, container_id_));
  CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MirrorDelete(TagId tag, std::string name,
                                            clio::run::u32 except) {
  CLIO_TASK_BODY_BEGIN
  if (config_.remote_copies_ <= 0) CLIO_CO_RETURN;
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (c == except) continue;
    // "Not found" is fine: the copy may never have existed.
    bool ok = false;
    if (ContainerAlive(c)) CLIO_CO_AWAIT(DeleteCopy(tag, name, c, ok));
    if (!ok) NoteRemirror(c, tag, name);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TruncateBlob(
    clio::run::shared_ptr<clio::cte::core::TruncateBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const TagId tag = task->tag_id_;
  const std::string name = task->blob_name_.str();
  const clio::run::u64 new_size = task->new_size_;
  OwedHold hold;
  MarkHold mark;
  {
    clio::run::u32 refused = 0;
    CLIO_CO_AWAIT(MayChangeForeign(tag, name, &mark, &refused));
    if (refused != 0) {
      task->SetReturnCode(refused);
      CLIO_CO_RETURN;
    }
  }
  if (OwedRound() && OwnerOf(tag, name) == container_id_) {
    OwedOp op;
    op.whole_ = new_size == 0;
    clio::run::u32 lost = 0;
    CLIO_CO_AWAIT(AwaitOwed(tag, name, op, &hold, &lost));
    if (lost != 0) {
      task->SetReturnCode(lost);
      CLIO_CO_RETURN;
    }
  }
  if (hold.Replacing()) {
    bool fail = false;
    CLIO_CO_AWAIT(TestReplace("truncate", &fail));
    if (fail) {
      task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
      CLIO_CO_RETURN;
    }
  }
  bool unknown = false;
  if (new_size > 0) CLIO_CO_AWAIT(CheckUnknown(tag, name, &unknown));
  if (unknown) {
    task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
    CLIO_CO_RETURN;
  }
  if (new_size > 0) {
    // What stays may be only on the copy. Later it can't be fetched.
    bool here = true;
    CLIO_CO_AWAIT(BeforeOwnerChange(tag, name, here));
    if (!here) {
      task->SetReturnCode(clio::cte::core::kDataAwayRc);
      CLIO_CO_RETURN;
    }
  }
  CompareStates::Hold no_compare;
  if (NoteCompareChange(tag, name, &no_compare)) {
    CLIO_CO_AWAIT(AwaitFetch(tag, name));
  }
  HoldChange(tag, name, &hold);
  if (OwnerOf(tag, name) == container_id_) {
    NoteCopiesMissed(tag, name, container_id_, true);
  }
  const SteadyNs began = SteadyNow();
  CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kTruncateBlob,
                              task.template Cast<clio::run::Task>()));
  const clio::run::u32 owner = OwnerOf(tag, name);
  const bool gone =
      new_size == 0 && (task->GetReturnCode() == 0 ||
                        clio::cte::core::IsBlobAbsentRc(task->GetReturnCode()));
  if (gone && owner == container_id_) missed_.Settle(tag, name);
  // A blob that is missing here is cut to nothing at the copies all the same:
  // one there would come back after this node's next restart.
  if (task->GetReturnCode() != 0 && !(gone && owner == container_id_)) {
    CLIO_CO_RETURN;
  }
  if (owner != container_id_) {
    if (clio::cte::core::FailoverContainer(pool_id_, owner) == container_id_) {
      NoteHandoff(owner, tag, name, false);  // #1130: always
      CLIO_CO_AWAIT(InvalidateCachedEverywhere(tag, name));
    }
    CLIO_CO_RETURN;
  }
  if (!OwnerChanged(tag, name, began, &hold)) {
    NoteCopiesMissed(tag, name, container_id_);
    task->SetReturnCode(clio::cte::core::kGetBlobIoErrorRc);
    CLIO_CO_RETURN;
  }
  if (config_.remote_copies_ <= 0) CLIO_CO_RETURN;
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (!ContainerAlive(c)) {
      NoteRemirror(c, tag, name);
      continue;
    }
    auto t = Self()->AsyncTruncateBlob(tag, name, new_size,
                                       clio::run::PoolQuery::DirectId(c));
    CLIO_CO_AWAIT(t);
    if (t->GetReturnCode() != 0 &&
        !(new_size == 0 &&
          clio::cte::core::IsBlobAbsentRc(t->GetReturnCode()))) {
      NoteRemirror(c, tag, name);
    }
  }
  CLIO_CO_AWAIT(MarkMissedCopies(task.template Cast<clio::run::Task>()));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Handoff
// ===========================================================================

clio::run::Future<HandoffPushTask> Runtime::SendPush(
    const HandoffEntry &e, clio::run::u32 owner, HandoffPushTask::Op op,
    clio::run::u64 off, clio::run::u64 size, ctp::ipc::ShmPtr<> data) {
  // The change's AGE travels, not its time: Ares nodes run up to ~30 s apart,
  // and an owner that compared times dropped valid hand-backs as stale.
  clio::run::u64 age_plus_one = 0;
  if (e.timed_) {
    age_plus_one = static_cast<clio::run::u64>(
                       std::max<SteadyNs>(0, SteadyNow() - e.at_)) + 1;
  }
  auto *ipc = CLIO_CPU_IPC;
  return ipc->Send(ipc->NewTask<HandoffPushTask>(
      clio::run::CreateTaskId(), pool_id_,
      clio::run::PoolQuery::DirectId(owner), e.tag_, e.name_, op, off, size,
      data, config_.cache_score_, e.id_, age_plus_one));
}

void Runtime::NotePush(clio::run::u32 owner, const HandoffEntry &e,
                       const char *step) {
  std::lock_guard<std::mutex> g(handoff_mu_);
  PushState &p = push_states_[owner];
  p.key_ = BlobKey(e.tag_, e.name_);
  p.step_ = step;
  p.at_ = SteadyNow();
  p.waits_ = true;
}

void Runtime::NotePushed(clio::run::u32 owner, clio::run::u32 rc) {
  std::lock_guard<std::mutex> g(handoff_mu_);
  PushState &p = push_states_[owner];
  p.rc_ = rc;
  p.waits_ = false;
}

void Runtime::LogNotPushed(clio::run::u32 owner) {
  if (!LogAwayNow(&not_pushed_logged_ms_)) return;
  PushState p;
  {
    std::lock_guard<std::mutex> g(handoff_mu_);
    p = push_states_[owner];
  }
  HLOG(kWarning, "replication: could not hand {} back to container {} yet "
       "(step: {}, rc {}); it is tried again", p.key_, owner, p.step_, p.rc_);
}

std::string Runtime::WhatIsNotHandedBack() {
  const SteadyNs now = SteadyNow();
  std::string s;
  std::lock_guard<std::mutex> g(handoff_mu_);
  for (const auto &o : handoff_) {
    if (o.second.empty()) continue;
    const std::string c = std::to_string(o.first);
    s += ", \"holds_for_" + c + "\": " + std::to_string(o.second.size());
    s += ", \"first_for_" + c + "\": \"" + o.second.begin()->first + "\"";
    s += ", \"first_age_ms_" + c + "\": " +
         std::to_string((now - o.second.begin()->second.at_) / 1000000);
    s += ", \"passes_" + c + "\": " + std::to_string(pushing_.count(o.first));
    auto it = push_states_.find(o.first);
    if (it == push_states_.end()) continue;
    const PushState &p = it->second;
    s += ", \"push_" + c + "\": \"" + p.key_ + " " + p.step_ +
         (p.waits_ ? " waits" : " rc " + std::to_string(p.rc_)) + " " +
         std::to_string((now - p.at_) / 1000000) + " ms ago\"";
  }
  return s;
}

clio::run::TaskResume Runtime::PushOne(HandoffEntry e, clio::run::u32 owner,
                                       bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  // No blob lock here: the owner's mirror of this push writes back to this
  // container, and the read below may heal the primary under the same lock
  // -- holding it deadlocked the hand-back. A failover put landing while
  // this copy is taken re-notes the blob with a newer seq_, so PushHandoff
  // keeps it and the next pass sends the finished state (#1154).
  // The owner may answer kHandoffStaleRc to any piece: its own copy is the
  // current one, and nothing more of this copy may land.
  if (e.deleted_) {
    auto d = SendPush(e, owner, HandoffPushTask::kDelete);
    NotePush(owner, e, "delete");
    CLIO_CO_AWAIT(d);
    NotePushed(owner, d->GetReturnCode());
    *ok = d->GetReturnCode() == 0 || d->GetReturnCode() == kHandoffStaleRc;
    CLIO_CO_RETURN;
  }
  // Read through THIS container's replication layer, not the raw core: a
  // restart here emptied the RAM-tier primary, and only this layer falls
  // back to the durable replica (the raw read handed back zeros).
  auto sz = Self()->AsyncGetBlobSize(e.tag_, e.name_,
                                     clio::run::PoolQuery::Local(), 0);
  NotePush(owner, e, "size");
  CLIO_CO_AWAIT(sz);
  NotePushed(owner, sz->GetReturnCode());
  if (sz->GetReturnCode() != 0) {
    // Deleted again since, alone or with its whole tag (#1766). Kept, such a
    // change would be owed for ever, and the owner would never bring its
    // copies up to date.
    *ok = clio::cte::core::IsBlobAbsentRc(sz->GetReturnCode());
    CLIO_CO_RETURN;
  }
  const clio::run::u64 size = sz->size_;
  for (clio::run::u64 off = 0; off < size; off += kHandoffChunk) {
    const clio::run::u64 len = std::min(kHandoffChunk, size - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    if (buf.IsNull()) CLIO_CO_RETURN;
    ctp::ipc::ShmPtr<> ptr = buf.shm_.template Cast<void>();
    auto g = Self()->AsyncGetBlob(e.tag_, e.name_, off, len, 0u, ptr,
                                  clio::run::PoolQuery::Local());
    NotePush(owner, e, "read");
    CLIO_CO_AWAIT(g);
    NotePushed(owner, g->GetReturnCode());
    bool good = g->GetReturnCode() == 0;
    if (good) {
      auto p = SendPush(e, owner, HandoffPushTask::kWrite, off, len, ptr);
      NotePush(owner, e, "write");
      CLIO_CO_AWAIT(p);
      NotePushed(owner, p->GetReturnCode());
      if (p->GetReturnCode() == kHandoffStaleRc) {
        CLIO_IPC->FreeBuffer(buf);
        *ok = true;
        CLIO_CO_RETURN;
      }
      good = p->GetReturnCode() == 0;
    }
    CLIO_IPC->FreeBuffer(buf);
    if (!good) CLIO_CO_RETURN;
  }
  {
    // A failover put still extending the blob when its size was taken: the
    // copy is a prefix, and truncating the owner to it would cut the page.
    // Leave the entry for the next pass, which sends the finished state.
    auto sz2 = Self()->AsyncGetBlobSize(e.tag_, e.name_,
                                        clio::run::PoolQuery::Local(), 0);
    NotePush(owner, e, "size again");
    CLIO_CO_AWAIT(sz2);
    NotePushed(owner, sz2->GetReturnCode());
    if (sz2->GetReturnCode() != 0 || sz2->size_ != size) CLIO_CO_RETURN;
  }
  // The owner's stale copy may be longer.
  auto t = SendPush(e, owner, HandoffPushTask::kTruncate, 0, size);
  NotePush(owner, e, "truncate");
  CLIO_CO_AWAIT(t);
  NotePushed(owner, t->GetReturnCode());
  *ok = t->GetReturnCode() == 0 || t->GetReturnCode() == kHandoffStaleRc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TestDelayPush(clio::run::u32 owner) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  static const double delay_ms = [] {
    const char *e = std::getenv("CLIO_TEST_HANDOFF_PUSH_DELAY_MS");
    return e != nullptr ? std::atof(e) : 0.0;
  }();
  if (delay_ms > 0) {
    HLOG(kWarning, "replication: test hook delays the hand-back to container "
         "{} by {} ms", owner, delay_ms);
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - t0 <
           std::chrono::duration<double, std::milli>(delay_ms)) {
      CLIO_CO_AWAIT(clio::run::yield(50000.0));
    }
    HLOG(kWarning, "replication: test hook: handing back to container {} now",
         owner);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PushHandoff(clio::run::u32 owner,
                                           clio::run::u32 *pushed) {
  CLIO_TASK_BODY_BEGIN
  *pushed = 0;
  // One pass per owner at a time: the periodic sweep and the owner's pull
  // pushed the same blobs concurrently, each truncating the other's copy.
  for (;;) {
    {
      std::lock_guard<std::mutex> g(handoff_mu_);
      if (pushing_.insert(owner).second) break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kHandoffWaitUs));
  }
  std::vector<std::pair<std::string, HandoffEntry>> work;
  {
    std::lock_guard<std::mutex> g(handoff_mu_);
    auto it = handoff_.find(owner);
    if (it != handoff_.end()) {
      for (auto &kv : it->second) work.push_back(kv);
    }
  }
  if (!work.empty()) CLIO_CO_AWAIT(TestDelayPush(owner));
  for (const auto &w : work) {
    bool ok = false;
    CLIO_CO_AWAIT(PushOne(w.second, owner, &ok));
    if (!ok) {  // retried by the next sweep
      LogNotPushed(owner);
      continue;
    }
    ++*pushed;
    std::lock_guard<std::mutex> g(handoff_mu_);
    auto it = handoff_.find(owner);
    if (it == handoff_.end()) continue;
    auto e = it->second.find(w.first);
    // A newer failover change to the same blob stays for the next round.
    if (e != it->second.end() && e->second.id_ == w.second.id_) {
      LogHandoff(kHandoffDone, owner, w.second);
      it->second.erase(e);
    }
    if (it->second.empty()) {
      handoff_.erase(it);
      marks_dirty_.store(true);
    }
  }
  {
    std::lock_guard<std::mutex> g(handoff_mu_);
    pushing_.erase(owner);
    if (handoff_log_.BytesSinceCompact() > kHandoffCompactBytes) {
      CompactHandoffLogLocked();
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AwaitHandback() {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (!handed_back_.load(std::memory_order_acquire)) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!handed_back_.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() - t0 <
               std::chrono::milliseconds(kHandbackWaitMs)) {
      CLIO_CO_AWAIT(clio::run::yield(kHandoffWaitUs));
    }
    if (!handed_back_.load(std::memory_order_acquire)) {
      HLOG(kError, "replication: hand-back still running after {} ms; "
           "serving a client request without it", kHandbackWaitMs);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HandoffPull(
    clio::run::shared_ptr<HandoffPullTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->list_only_ != 0) {
    // The owner may rely on this answer to vouch for others' changes.
    bool marked = false;
    CLIO_CO_AWAIT(MarkOn(task->owner_, &marked));
    if (!marked) {
      task->SetReturnCode(kHandoffBusyRc);
      CLIO_CO_RETURN;
    }
    task->owed_ =
        clio::run::priv::string(CTP_MALLOC, ListOwedTo(task->owner_));
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  {
    // Test hook: answer a returning owner's pull this many ms late, so a
    // test can hold a live peer past the owner's bounded wait (#1285).
    static const double delay_ms = [] {
      const char *e = std::getenv("CLIO_TEST_HANDOFF_PULL_DELAY_MS");
      return e != nullptr ? std::atof(e) : 0.0;
    }();
    if (delay_ms > 0) {
      HLOG(kWarning, "replication: test hook delays this hand-back pull "
           "by {} ms", delay_ms);
      const auto t0 = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - t0 <
             std::chrono::duration<double, std::milli>(delay_ms)) {
        CLIO_CO_AWAIT(clio::run::yield(100000.0));
      }
    }
  }
  clio::run::u32 pushed = 0;
  CLIO_CO_AWAIT(PushHandoff(task->owner_, &pushed));
  task->pushed_ = pushed;
  task->owed_ = clio::run::priv::string(CTP_MALLOC, ListOwedTo(task->owner_));
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::SettlePendingPulls() {
  std::lock_guard<std::mutex> g(pull_mu_);
  if (pending_pulls_.empty()) return;
  for (auto it = pending_pulls_.begin(); it != pending_pulls_.end();) {
    if (!it->second.IsComplete()) {
      ++it;
      continue;
    }
    // Complete: outputs are in place. Not Wait()ed -- this may run on a
    // worker other than the Create that sent it; dropping the future only
    // releases our reference (send_map_ owned the in-flight task).
    HLOG(kInfo, "replication: container {} handed back {} blob(s) (rc {})",
         it->first, it->second->pushed_, it->second->GetReturnCode());
    it = pending_pulls_.erase(it);
  }
  if (!pending_pulls_.empty() &&
      std::chrono::steady_clock::now() < pull_deadline_) {
    return;
  }
  for (const auto &p : pending_pulls_) {
    HLOG(kError, "replication: container {} never answered the hand-back "
         "pull within {} ms; serving owned blobs without it (its sweep still "
         "pushes its changes, and older pushes are dropped, #1283)",
         p.first, kHandbackWaitMs);
  }
  pending_pulls_.clear();
  handed_back_.store(true, std::memory_order_release);
}

clio::run::TaskResume Runtime::HandoffSweep(
    clio::run::shared_ptr<HandoffSweepTask> &task) {
  CLIO_TASK_BODY_BEGIN
  DropForLateHandbacks();
  SettlePendingPulls();
  SweepStep("marks");
  CLIO_CO_AWAIT(StepMarks());
  SweepStep("store ids");
  CLIO_CO_AWAIT(StepStoreIds());
  SweepStep("peer stores");
  CLIO_CO_AWAIT(StepPeerStores());
  SweepStep("lists");
  {
    std::lock_guard<std::mutex> g(owed_->mu_);
    StepOwedLocked();
  }
  std::vector<clio::run::u32> owners;
  {
    std::lock_guard<std::mutex> g(handoff_mu_);
    for (const auto &kv : handoff_) owners.push_back(kv.first);
  }
  SweepStep("hand back");
  for (clio::run::u32 owner : owners) {
    if (!ContainerAlive(owner)) continue;
    clio::run::u32 pushed = 0;
    CLIO_CO_AWAIT(PushHandoff(owner, &pushed));
    if (pushed != 0) {
      HLOG(kInfo, "replication: handed {} blob(s) back to container {}",
           pushed, owner);
    }
  }
  SweepStep("catch up");
  {
    // Copy holders that missed mirrors while down, now back: re-copy those
    // blobs from this owner's primary -- once every stand-in's change has
    // been handed back. Earlier, the primary may still be older than the
    // holder's copy of a change it made as stand-in (#1592).
    std::vector<MissedList::Work> todo;
    if (!OwedRound() && !unsettled_.load(std::memory_order_acquire)) {
      todo = missed_.Take([this](clio::run::u32 c) { return CatchUpDue(c); });
    }
    for (const auto &work : todo) CLIO_CO_AWAIT(CatchUpHolder(work));
  }
  SweepStep("idle");
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
