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
 * Replication on a node whose store is not the one it had: its disk was
 * replaced. "This owner has no such blob" then says nothing while the nodes
 * with the copies can't be asked. Other nodes keep the id of every node's
 * store, which is how a node learns that its own is a new one.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace clio::cte::replication {

namespace {
/** Xattr of the store tag: this store replaced another one. */
constexpr const char *kEmptiedKey = "~emptied";
constexpr const char *kUndecidedValue = "undecided";
constexpr const char *kReplacedValue = "replaced";
/** Xattr of the store tag at the other nodes: the id of a node's store. */
constexpr const char *kPeerKey = "~peer.";
/** Wait before a node is asked again after a failure. */
constexpr std::chrono::milliseconds kStoreAskPause{1000};
/** Time between two log lines about blobs that can't be judged. */
constexpr clio::run::u64 kAwayLogMs = 30000;
/** Time between two questions to a peer about its own store. */
constexpr std::chrono::seconds kPeerStorePause{2};
/** Longest wait for another task's comparison of the same blob. */
constexpr std::chrono::seconds kAwayCompareWait{30};
constexpr double kAwayPollUs = 1000.0;
/** With every holder up: how often a comparison without a result is repeated,
 *  and the pause before. More doesn't help if the copy can't be read, or has
 *  no room here. */
constexpr int kAwayRetries = 3;
constexpr double kAwayRetryUs = 50000.0;

/** @return milliseconds on the steady clock */
clio::run::u64 SteadyMillis() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/** Test hook: nobody is asked while this file exists, which keeps a node in
 *  the state it starts in. @return whether to wait */
bool TestHoldStoreIds() {
  static const char *file = std::getenv("CLIO_TEST_HOLD_STORE_IDS_FILE");
  return file != nullptr && std::ifstream(file).good();
}

/**
 * @param c a container, whose id is that of its node
 * @return the node as an operator knows it, e.g. "node 1 (10.0.0.2)"
 */
std::string NodeText(clio::run::u32 c) {
  auto *ipc = CLIO_IPC;
  const clio::run::Host *host = ipc->GetHost(c);
  return "node " + std::to_string(c) +
         (host != nullptr ? " (" + host->ip_address + ")" : "");
}
}  // namespace

clio::run::TaskResume Runtime::LoadEmptied(clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  const std::string key = kEmptiedKey;
  auto g = GetCoreClient()->AsyncTagGetXattr(kStoreTag, key,
                                             clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(g);
  *rc = g->GetReturnCode();
  if (*rc != 0 || g->found_ == 0) CLIO_CO_RETURN;
  const std::string value = g->value_.str();
  emptied_.store(value == kReplacedValue ? Emptied::kReplaced
                                         : Emptied::kUndecided);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::NoteEmptied(Emptied state, clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  auto *cte = GetCoreClient();
  const std::string key = kEmptiedKey;
  if (state == Emptied::kNo) {
    auto d = cte->AsyncTagDelXattr(kStoreTag, key, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
    *rc = d->GetReturnCode();
  } else {
    const std::string value =
        state == Emptied::kReplaced ? kReplacedValue : kUndecidedValue;
    auto s = cte->AsyncTagSetXattr(kStoreTag, key, value, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(s);
    *rc = s->GetReturnCode();
  }
  if (*rc != 0) CLIO_CO_RETURN;
  auto sync = cte->AsyncSyncTag(kStoreTag, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(sync);
  *rc = sync->GetReturnCode();
  if (*rc == 0) emptied_.store(state);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LeaveStoreId(clio::run::u32 peer,
                                            clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  const std::string key = kPeerKey + std::to_string(container_id_);
  const std::string value = std::to_string(store_id_);
  const clio::run::PoolQuery at = clio::run::PoolQuery::DirectId(peer);
  auto s = GetCoreClient()->AsyncTagSetXattr(kStoreTag, key, value, 0, at);
  CLIO_CO_AWAIT(s);
  *rc = s->GetReturnCode();
  if (*rc != 0) CLIO_CO_RETURN;
  auto sync = GetCoreClient()->AsyncSyncTag(kStoreTag, at);
  CLIO_CO_AWAIT(sync);
  *rc = sync->GetReturnCode();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TakeStoreAnswer(clio::run::u32 peer,
                                               StorePeer *p) {
  CLIO_TASK_BODY_BEGIN
  p->next_ = std::chrono::steady_clock::now() + kStoreAskPause;
  clio::run::u64 known = 0;
  clio::run::u32 rc = p->fut_->GetReturnCode();
  if (rc != 0) CLIO_CO_RETURN;  // asked again
  if (p->fut_->found_ != 0) {
    const std::string value = p->fut_->value_.str();
    known = std::strtoull(value.c_str(), nullptr, 10);
  }
  const StoreVerdict v = JudgeStoreId(known, store_id_);
  // Also a store with an id: an old disk put back lacks what was made since.
  // Not after --fresh, which wants nothing back.
  if (v == StoreVerdict::kOther && is_restart_ &&
      emptied_.load() != Emptied::kReplaced) {
    // Durable before the peer forgets the old id: a crash in between must
    // not make this node look new.
    CLIO_CO_AWAIT(NoteEmptied(Emptied::kReplaced, &rc));
    if (rc != 0) CLIO_CO_RETURN;
    HLOG(kError, "replication: this node lost its store (container {} knows "
         "another one). While a node with copies is down, using blobs that "
         "are missing here fails", peer);
  }
  if (v != StoreVerdict::kSame) {
    CLIO_CO_AWAIT(LeaveStoreId(peer, &rc));
    if (rc != 0) CLIO_CO_RETURN;
  }
  p->answered_ = true;
  p->epoch_ = p->asked_epoch_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepStoreIds() {
  CLIO_TASK_BODY_BEGIN
  if (store_id_ == 0 || TestHoldStoreIds()) CLIO_CO_RETURN;
  {
    auto *ipc = CLIO_CPU_IPC;
    const clio::run::u64 epoch = ipc->GetMembershipEpoch();
    std::string silent;
    bool all_asked = true;  // of the nodes that are up
    for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
      if (c == container_id_) continue;
      StorePeer &p = store_peers_[c];
      if (p.sent_ && p.fut_.IsComplete()) {
        p.sent_ = false;
        CLIO_CO_AWAIT(TakeStoreAnswer(c, &p));
      }
      all_asked = all_asked && (p.answered_ || !ContainerAlive(c));
      if (!p.answered_) silent += (silent.empty() ? "" : ", ") + NodeText(c);
      // Asked again whenever a node went or came: it may have lost its own
      // store, and this node's id with it.
      if (p.sent_ || (p.answered_ && p.epoch_ == epoch) ||
          !ContainerAlive(c) || std::chrono::steady_clock::now() < p.next_) {
        continue;
      }
      const std::string key = kPeerKey + std::to_string(container_id_);
      p.fut_ = GetCoreClient()->AsyncTagGetXattr(
          kStoreTag, key, clio::run::PoolQuery::DirectId(c));
      p.asked_epoch_ = epoch;
      p.sent_ = true;
    }
    // However long it takes: until then a blob that is missing here may have
    // been made while another disk was in use.
    if (all_asked) store_asked_.store(true, std::memory_order_release);
    if (emptied_.load() == Emptied::kUndecided) {
      if (silent.empty()) {
        clio::run::u32 rc = 0;
        CLIO_CO_AWAIT(NoteEmptied(Emptied::kNo, &rc));
        if (rc == 0) {
          HLOG(kInfo, "replication: no other node knows an earlier store of "
               "this node: it is new");
        }
      } else if (LogAwayNow(&undecided_logged_ms_)) {
        HLOG(kError, "replication: this node's store is new. Whether it had "
             "another one before is only known once {} answered: start what "
             "is down. Until then, using a blob that is missing here fails if "
             "the nodes with its copies can't be asked", silent);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::HolderAway(clio::run::u32 c) const {
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    const clio::run::u32 h = (c + i) % n;
    if (h == container_id_) continue;
    // One that is down counts as up until its death is noticed: after a start
    // of this node only an answer shows that it is there.
    if (!ContainerAlive(h) || (h < kMaxUnsure && whole_since_[h].load() == 0)) {
      return true;
    }
  }
  return false;
}

clio::run::TaskResume Runtime::TakePeerStore(clio::run::u32 c, PeerStore *p) {
  CLIO_TASK_BODY_BEGIN
  if (p->fut_->GetReturnCode() != 0) {
    p->step_ = PeerStore::kIdle;  // asked again
    CLIO_CO_RETURN;
  }
  const bool found = p->fut_->found_ != 0;
  const std::string value = found ? p->fut_->value_.str() : std::string();
  if (p->step_ == PeerStore::kAskedId) {
    if (p->known_.empty() || value != p->known_) {
      // It has not left its id here yet, so it may still find out that it
      // lost its store.
      p->step_ = PeerStore::kIdle;
      whole_since_[c].store(0);
      CLIO_CO_RETURN;
    }
    const std::string key = kEmptiedKey;
    p->fut_ = GetCoreClient()->AsyncTagGetXattr(
        kStoreTag, key, clio::run::PoolQuery::DirectId(c));
    p->step_ = PeerStore::kAskedEmptied;
    CLIO_CO_RETURN;
  }
  p->step_ = PeerStore::kIdle;
  if (!found) {
    whole_since_[c].store(p->asked_epoch_ + 1);
  } else {
    whole_since_[c].store(value == kReplacedValue ? kNotWhole : 0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepPeerStores() {
  CLIO_TASK_BODY_BEGIN
  if (config_.remote_copies_ <= 0) CLIO_CO_RETURN;
  {
    auto *ipc = CLIO_CPU_IPC;
    const clio::run::u64 epoch = ipc->GetMembershipEpoch();
    const auto now = std::chrono::steady_clock::now();
    for (clio::run::u32 c = 0; c < NumContainers() && c < kMaxUnsure; ++c) {
      if (c == container_id_) continue;
      PeerStore &p = peer_stores_[c];
      if (p.step_ != PeerStore::kIdle && p.fut_.IsComplete()) {
        CLIO_CO_AWAIT(TakePeerStore(c, &p));
      }
      // Again also in the same epoch: a store that isn't whole can become so.
      if (p.step_ != PeerStore::kIdle || !ContainerAlive(c) ||
          whole_since_[c].load() == epoch + 1 ||
          (now < p.next_ && p.asked_epoch_ == epoch)) {
        continue;
      }
      // In this order: the id it left here, its id now, then its note. It
      // makes the note durable before it leaves a new id anywhere, so equal
      // ids and no note mean that this is the store it had.
      const std::string left = kPeerKey + std::to_string(c);
      auto g = GetCoreClient()->AsyncTagGetXattr(
          kStoreTag, left, clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(g);
      p.known_ = g->GetReturnCode() == 0 && g->found_ != 0
                     ? g->value_.str() : std::string();
      const std::string key = kStoreKey;
      p.fut_ = GetCoreClient()->AsyncTagGetXattr(
          kStoreTag, key, clio::run::PoolQuery::DirectId(c));
      p.asked_epoch_ = epoch;
      p.next_ = now + kPeerStorePause;
      p.step_ = PeerStore::kAskedId;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::UnsureContainers() {
  if (config_.remote_copies_ <= 0) return 0;
  auto *ipc = CLIO_CPU_IPC;
  const clio::run::u64 epoch = ipc->GetMembershipEpoch();
  clio::run::u64 unsure = 0;
  for (clio::run::u32 c = 0; c < NumContainers() && c < kMaxUnsure; ++c) {
    bool is_unsure;
    if (c == container_id_) {
      is_unsure = !store_asked_.load(std::memory_order_acquire) ||
                  emptied_.load() == Emptied::kUndecided ||
                  (StoreInDoubt() && HolderAway(c));
    } else {
      // With all copies in reach it compares with them and refuses nothing.
      const clio::run::u64 since = whole_since_[c].load();
      is_unsure = ContainerAlive(c) &&
                  (since == 0 || (since != epoch + 1 && HolderAway(c)));
    }
    if (is_unsure) unsure |= 1ull << c;
  }
  return unsure;
}

bool Runtime::LogAwayNow(std::atomic<clio::run::u64> *last) {
  const clio::run::u64 now = SteadyMillis();
  clio::run::u64 was = last->load();
  if (was != 0 && now - was < kAwayLogMs) return false;
  return last->compare_exchange_strong(was, now);
}

clio::run::TaskResume Runtime::MissingHere(TagId tag, std::string name,
                                           bool *missing) {
  CLIO_TASK_BODY_BEGIN
  *missing = false;
  if (StoreUnsure()) CLIO_CO_AWAIT(AbsentHere(tag, name, missing));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AbsentHere(TagId tag, std::string name,
                                          bool *absent) {
  CLIO_TASK_BODY_BEGIN
  auto s = GetCoreClient()->AsyncGetBlobSize(tag, name,
                                             clio::run::PoolQuery::Local(), 0);
  CLIO_CO_AWAIT(s);
  *absent = s->GetReturnCode() == kBlobNotFoundRc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AwaitStoreAsked(TagId tag, std::string name) {
  CLIO_TASK_BODY_BEGIN
  bool absent = false;
  CLIO_CO_AWAIT(AbsentHere(tag, name, &absent));
  while (absent && !store_asked_.load(std::memory_order_acquire) &&
         emptied_.load() == Emptied::kNo &&
         std::chrono::steady_clock::now() < ask_until_) {
    CLIO_CO_AWAIT(clio::run::yield(kAwayPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::ForgetAfterRejoin() {
  const clio::run::u64 seq = CLIO_IPC->RejoinNoticeSeq();
  if (compare_seq_.load() != seq) {
    compare_.Forget();  // first: nobody may see the number and old answers
    compare_seq_.store(seq);
  }
  return seq;
}

clio::run::TaskResume Runtime::BeforeOwnerChange(TagId tag, std::string name,
                                                 bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  bool healed = false;
  const bool owner = OwnerOf(tag, name) == container_id_;
  if (owner && !store_asked_.load(std::memory_order_acquire) &&
      config_.remote_copies_ > 0) {
    CLIO_CO_AWAIT(AwaitStoreAsked(tag, name));
  }
  // Also if the others have not answered in time: an old disk put back looks
  // like the right one until they do.
  if (!StoreUnsure() || !owner) {
    CLIO_CO_AWAIT(ReconcilePrimaryWithRemote(tag, name, healed));
    CLIO_CO_RETURN;
  }
  const std::string key = BlobKey(tag, name);
  const auto t0 = std::chrono::steady_clock::now();
  int retries = kAwayRetries;
  for (;;) {
    const clio::run::u64 seq = ForgetAfterRejoin();
    CLIO_CO_AWAIT(ReconcilePrimaryWithRemote(tag, name, healed));
    // In this order, and before the look at the store: a comparison that
    // ends in between has brought the blob.
    const bool busy = compare_.Busy(key);
    const bool settled = compare_.IsCompared(key) ||
                         (!missed_.Unknown(tag, name) &&
                          CopyMissedChange(tag, name));
    bool missing = false;
    CLIO_CO_AWAIT(MissingHere(tag, name, &missing));
    if (!missing || settled) CLIO_CO_RETURN;  // here, or known to be nowhere
    // An answer may be forgotten because a node came back in between, by this
    // task or by another one.
    const bool open = busy || seq != CLIO_IPC->RejoinNoticeSeq();
    if (!open && (HolderAway(container_id_) || retries-- == 0)) break;
    if (std::chrono::steady_clock::now() - t0 >= kAwayCompareWait) break;
    CLIO_CO_AWAIT(clio::run::yield(open ? kAwayPollUs : kAwayRetryUs));
  }
  ok = false;
  if (LogAwayNow(&away_logged_ms_)) {
    std::string down;
    const clio::run::u32 n = NumContainers();
    for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
         ++i) {
      const clio::run::u32 c = (container_id_ + i) % n;
      down += (down.empty() ? "" : ", ") + NodeText(c) +
              (ContainerAlive(c) ? ": up, no usable answer" : ": down");
    }
    HLOG(kError, "replication: this node {} and can't tell "
         "whether {}.{}/{} exists: its copies are elsewhere ({}). Such "
         "blobs fail until those nodes answer. Start what is down, or replace "
         "a node that is gone for good",
         StoreInDoubt() ? "lost its store"
                        : "does not know yet whether it has its latest store",
         tag.major_, tag.minor_, name, down);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BatchInDoubt(
    const clio::cte::core::MultiPutBatchView &batch, bool *doubt) {
  CLIO_TASK_BODY_BEGIN
  // Some records may still be owed by a stand-in (#1564).
  *doubt = OwedRound() || missed_.NumUnknown() != 0;
  if (*doubt || !StoreUnsure()) CLIO_CO_RETURN;
  {
    std::vector<clio::run::Future<clio::cte::core::GetBlobSizeTask>> asked;
    for (size_t d = 0; d < batch.size(); ++d) {
      if (!batch.RecordValid(d)) continue;
      asked.push_back(GetCoreClient()->AsyncGetBlobSize(
          batch.descs_[d].tag_id_, batch.descs_[d].blob_name_,
          clio::run::PoolQuery::Local(), 0));
    }
    for (auto &f : asked) {
      CLIO_CO_AWAIT(f);
      *doubt = *doubt || f->GetReturnCode() == kBlobNotFoundRc;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
