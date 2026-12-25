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
 * Refilling a store that came back empty (#1606).
 *
 * A node whose disk was replaced has lost two things: the blobs and records
 * it owns, whose copies its successors hold, and the copies it held for its
 * predecessors. Reads repair the first one blob at a time, and nothing
 * repaired the second, so replacing the next disk lost data for good.
 *
 * Every store has a random id. With it are kept the notes "my originals are
 * all here" and, for each holder, "the store with this id has all my
 * copies". A new store has a new id and no notes, so an owner sees at once
 * that a holder's copies are gone, also when it was down itself meanwhile.
 * A store written before there were ids is gone through once.
 *
 * While the store of a node is new, "not here" does not mean "there is none":
 * each operation asks a holder first, and fails when none answers.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <random>
#include <sstream>

#include "refill_util.h"

namespace clio::cte::replication {

namespace {
/** The tag the notes are kept with, on every container its own: no file
 *  system or client makes up such an id. */
const clio::cte::core::TagId kNoteTag(0x5FFFFFFFu, 2u);
const std::string kStoreKey = "store";
const std::string kOriginalsKey = "originals";
/** Followed by the holder's container id. */
const char kCopiesKey[] = "copies.";
/** Followed by an owner's id, in a holder's store: it has all its copies. */
const char kHasKey[] = "has.";
/** Followed by an owner's id, in every store: its copies were complete. */
const char kWholeKey[] = "whole.";
/** Followed by a holder's id: this store saw kHasKey there. */
const char kFromKey[] = "from.";
/** Set while a store that began empty lacks what this node had. */
const std::string kNewKey = "new";
/** How long an operation waits for a node with the copies (ms). */
constexpr clio::run::u64 kFetchWaitMs = 30000;
/** Between two tries (us). */
constexpr double kFetchRetryUs = 200000;
/** Between two looks at whether another operation is through (us). */
constexpr double kFetchPollUs = 1000;
/** Passes over a holder until one finds no difference. */
constexpr int kMaxPasses = 3;

/** @return a new store's id */
std::string NewStoreId() {
  std::random_device rd;
  std::ostringstream out;
  out << std::hex;
  for (int i = 0; i < 4; ++i) out << rd();
  return out.str();
}
}  // namespace

clio::run::TaskResume Runtime::GetNote(const std::string &key,
                                       std::string &value, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  value.clear();
  auto g = GetCoreClient()->AsyncTagGetXattr(kNoteTag, key,
                                             clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(g);
  ok = g->GetReturnCode() == 0;
  if (ok && g->found_ != 0) value = g->value_.str();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PutNote(const std::string &key,
                                       const std::string &value,
                                       clio::run::u32 c, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  auto *cte = GetCoreClient();
  const auto where = c == container_id_ ? clio::run::PoolQuery::Local()
                                        : clio::run::PoolQuery::DirectId(c);
  auto p = value.empty()
               ? cte->AsyncTagDelXattr(kNoteTag, key, 0, where)
               : cte->AsyncTagSetXattr(kNoteTag, key, value, 0, where);
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() != 0) CLIO_CO_RETURN;
  auto s = cte->AsyncSyncTag(kNoteTag, where);
  CLIO_CO_AWAIT(s);
  ok = s->GetReturnCode() == 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AskStore(clio::run::u32 c, StoreInfo &out) {
  CLIO_TASK_BODY_BEGIN
  out = StoreInfo();
  if (!ContainerAlive(c)) CLIO_CO_RETURN;
  auto f = Self()->AsyncMonitor(clio::run::PoolQuery::DirectId(c),
                                kStoreQuery + std::to_string(container_id_));
  CLIO_CO_AWAIT(f);
  if (f->GetReturnCode() != 0) CLIO_CO_RETURN;
  for (const auto &kv : f->results_) {
    std::istringstream in(kv.second);
    in >> out.id_ >> out.has_ >> out.whole_ >> out.checking_;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AnswerStore(const std::string &owner,
                                           std::string &answer) {
  CLIO_TASK_BODY_BEGIN
  answer.clear();
  std::string id, has, whole;
  bool ok = false;
  {
    // Not before LoadRefillState: it takes back what a restart made doubtful.
    std::lock_guard<std::mutex> g(refill_.mu_);
    id = refill_.store_;
  }
  if (id.empty()) CLIO_CO_RETURN;
  const std::string has_key = kHasKey + owner, whole_key = kWholeKey + owner;
  CLIO_CO_AWAIT(GetNote(has_key, has, ok));
  if (ok) CLIO_CO_AWAIT(GetNote(whole_key, whole, ok));
  if (!ok) CLIO_CO_RETURN;
  std::ostringstream out;
  out << id << " " << !has.empty() << " " << !whole.empty() << " "
      << refill_.checking_.load();
  answer = out.str();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LookAtStore() {
  CLIO_TASK_BODY_BEGIN
  if (!is_restart_ || config_.remote_copies_ <= 0) CLIO_CO_RETURN;
  std::string store, is_new;
  bool ok = false;
  CLIO_CO_AWAIT(GetNote(kStoreKey, store, ok));
  if (ok) CLIO_CO_AWAIT(GetNote(kNewKey, is_new, ok));
  bool empty = true;
  for (clio::run::u32 part = 0; ok && store.empty() && empty &&
                                part <= clio::cte::core::kTagListBlobParts;
       ++part) {
    auto l = GetCoreClient()->AsyncListTags(part,
                                            clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(l);
    ok = l->GetReturnCode() == 0 && l->found_ != 0;
    const std::string tags = l->value_.str();
    for (size_t at = 0; at + 8 <= tags.size(); at += 8) {
      clio::run::u64 packed = 0;
      std::memcpy(&packed, tags.data() + at, sizeof(packed));
      // What this module keeps itself, like the store id of missed_, is
      // written before anything is asked here.
      empty = empty && static_cast<clio::run::u32>(packed >> 32) == kLocalMajor;
    }
  }
  // Not readable: ask the holders, that is never wrong.
  refill_.new_ = !ok || !is_new.empty() || (store.empty() && empty);
  if (refill_.new_ && is_new.empty()) {
    // Before others write to it: after a crash it would look like a store
    // from before there were ids, and "not here" like "there is none".
    const std::string yes = "1";
    CLIO_CO_AWAIT(PutNote(kNewKey, yes, container_id_, ok));
    if (!ok) {
      HLOG(kError, "replication: cannot note that this node's store is new; "
           "it is tried again");
    }
  }
  if (refill_.new_) {
    HLOG(kWarning, "replication: this node's store is new. What the node had "
         "before, if anything, comes from the copies");
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadRefillState(bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = !refill_.store_.empty();
  if (ok) CLIO_CO_RETURN;
  const std::string whole_key = kWholeKey + std::to_string(container_id_);
  const std::string none;
  std::string store, originals, whole;
  CLIO_CO_AWAIT(GetNote(kStoreKey, store, ok));
  if (ok) CLIO_CO_AWAIT(GetNote(kOriginalsKey, originals, ok));
  if (ok) CLIO_CO_AWAIT(GetNote(whole_key, whole, ok));
  if (ok && store.empty()) {
    store = NewStoreId();
    const std::string yes = "1";
    if (refill_.new_) CLIO_CO_AWAIT(PutNote(kNewKey, yes, container_id_, ok));
    if (!ok) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(PutNote(kStoreKey, store, container_id_, ok));
    HLOG(kInfo, "replication: this store has id {} from now on", store);
  }
  if (!ok) CLIO_CO_RETURN;
  const clio::run::u32 n = NumContainers();
  std::unordered_map<clio::run::u32, std::string> complete;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    const std::string copies_key = kCopiesKey + std::to_string(c);
    std::string got;
    CLIO_CO_AWAIT(GetNote(copies_key, got, ok));
    if (!ok) CLIO_CO_RETURN;
    complete[c] = got;
    // While this node was down the copies it keeps may have missed changes.
    // Their owner says so again once it knows that they have not.
    const clio::run::u32 owner = (container_id_ + n - i) % n;
    const std::string has_key = kHasKey + std::to_string(owner);
    CLIO_CO_AWAIT(PutNote(has_key, none, container_id_, ok));
    if (!ok) CLIO_CO_RETURN;
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  refill_.complete_ = complete;
  refill_.whole_once_ = !whole.empty();
  refill_.originals_ = originals == store;
  refill_.store_ = store;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BeginPass(bool pull, clio::run::u32 holder,
                                         bool &ok) {
  CLIO_TASK_BODY_BEGIN
  {
    std::lock_guard<std::mutex> g(refill_.mu_);
    refill_.with_ = holder;
    refill_.pulling_ = pull;
    refill_.pushing_ = !pull;
    refill_.total_ = refill_.done_ = refill_.sent_ = 0;
    refill_.next_read_ = std::chrono::steady_clock::now();
  }
  clio::run::u64 total = 0;
  ok = true;
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    if (pull) {
      CLIO_CO_AWAIT(ListThere(holder, part, list, ok));
    } else {
      CLIO_CO_AWAIT(ListHere(container_id_, part, list, ok));
    }
    total += list.size();
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  refill_.total_ = total;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::EndPass(bool ok) {
  std::lock_guard<std::mutex> g(refill_.mu_);
  HLOG(kInfo, "replication: {} container {}: {} of {} blob(s) and record(s) "
       "gone through, {} copied{}", refill_.pulling_
           ? "restoring what this node lost from"
           : "completing the copies on",
       refill_.with_, refill_.done_, refill_.total_, refill_.sent_,
       ok ? "" : "; not finished, it starts again when it can");
  refill_.pulling_ = refill_.pushing_ = false;
}

clio::run::TaskResume Runtime::Pace(clio::run::u64 bytes) {
  CLIO_TASK_BODY_BEGIN
  const int mb = config_.refill_mb_per_s_;
  if (mb <= 0) CLIO_CO_RETURN;
  const double rate = mb * 1e6 / (refill_.checking_ ? 4 : 1);
  const auto now = std::chrono::steady_clock::now();
  // Time not used is not saved up for a burst.
  refill_.next_read_ = std::max(refill_.next_read_, now) +
      std::chrono::microseconds(static_cast<clio::run::u64>(
          std::max(bytes, kItemBytes) / rate * 1e6));
  const double wait_us = std::chrono::duration<double, std::micro>(
      refill_.next_read_ - now).count();
  constexpr double kSlackUs = 10000;  // not a wake-up per item
  if (wait_us > kSlackUs) CLIO_CO_AWAIT(clio::run::yield(wait_us));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PullBlob(TagId tag, std::string name,
                                        clio::run::u32 holder, bool &ok,
                                        clio::run::u64 *copied) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  // A copy that missed a change is not what this owner had.
  if (missed_.Has(holder, tag, name)) CLIO_CO_RETURN;
  auto *cte = GetCoreClient();
  const auto there = clio::run::PoolQuery::DirectId(holder);
  const auto here = clio::run::PoolQuery::Local();
  std::vector<std::string> keys{BlobKey(tag, name)};
  // No write, cut or delete lands between reading the copy and storing it
  // (BeforeOwnerChange, DelBlob).
  CLIO_CO_AWAIT(LockBlobs(keys));
  clio::run::u64 have = 0, size = 0;
  {
    auto a = cte->AsyncGetBlobSize(tag, name, here, 0);
    auto b = cte->AsyncGetBlobSize(tag, name, there, 0);
    CLIO_CO_AWAIT(a);
    CLIO_CO_AWAIT(b);
    if (a->GetReturnCode() == 0) have = a->size_ - a->lost_bytes_;
    if (b->GetReturnCode() == 0) {
      size = b->size_ - b->lost_bytes_;
    } else {
      ok = b->GetReturnCode() == kBlobNotFoundRc;  // deleted since it was listed
    }
  }
  for (clio::run::u64 off = 0; ok && have < size && off < size;) {
    const clio::run::u64 len = std::min(kChunkBytes, size - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    ok = !buf.IsNull();
    if (!ok) break;
    ctp::ipc::ShmPtr<> bp = buf.shm_.template Cast<void>();
    auto g = cte->AsyncGetBlob(tag, name, off, len, 0u, bp, there);
    CLIO_CO_AWAIT(g);
    ok = g->GetReturnCode() == 0;
    if (ok) {
      Context ctx;
      ctx.min_persistence_level_ = 1;
      auto p = cte->AsyncPutBlob(tag, name, off, len, bp,
                                 config_.replica_score_, ctx, 0u, here);
      CLIO_CO_AWAIT(p);
      ok = p->GetReturnCode() == 0;
    }
    CLIO_IPC->FreeBuffer(buf);
    off += len;
  }
  if (ok && have < size) {
    std::lock_guard<std::mutex> g(refill_.mu_);
    ++refill_.sent_;
  }
  UnlockBlobs(keys);
  if (copied != nullptr) *copied = have < size ? size : 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PullXattr(TagId tag, std::string key,
                                         clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  // A copy that missed a change is not what this owner had.
  if (missed_.Has(holder, tag, key, true)) CLIO_CO_RETURN;
  auto *cte = GetCoreClient();
  const auto there = clio::run::PoolQuery::DirectId(holder);
  const auto here = clio::run::PoolQuery::Local();
  auto g = cte->AsyncTagGetXattr(tag, key, there);
  CLIO_CO_AWAIT(g);
  ok = g->GetReturnCode() == 0;
  if (!ok || g->found_ == 0) CLIO_CO_RETURN;  // gone since it was listed
  auto p = cte->AsyncTagSetXattr(tag, key, g->value_.str(),
                                 clio::cte::core::kTagXattrCreate, here);
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() == clio::cte::core::kTagXattrExistsRc) {
    CLIO_CO_RETURN;  // this owner has one, which is newer
  }
  ok = p->GetReturnCode() == 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::GiveUpFetch() {
  std::lock_guard<std::mutex> g(refill_.mu_);
  const auto now = std::chrono::steady_clock::now();
  if (!refill_.no_answer_) {
    refill_.no_answer_ = true;
    refill_.no_answer_since_ = now;
  }
  // Counted from the first that got no answer, or many operations in a row
  // would each wait that long.
  if (now - refill_.no_answer_since_ <
      std::chrono::milliseconds(kFetchWaitMs)) {
    return false;
  }
  if (now >= refill_.next_refusal_log_) {
    refill_.next_refusal_log_ = now + std::chrono::seconds(60);
    HLOG(kError, "replication: this node's store is new and lacks what the "
         "node had. The node with the copies, container {}, does not answer, "
         "so operations on what may be missing fail until it is back",
         (container_id_ + 1) % NumContainers());
  }
  return true;
}

clio::run::TaskResume Runtime::BeforeOwnerChange(TagId tag, std::string name,
                                                 bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  if (!OriginalsMissing() || tag.major_ == kLocalMajor ||
      OwnerOf(tag, name) != container_id_) {
    CLIO_CO_RETURN;
  }
  const clio::run::u32 n = NumContainers();
  const std::string key = BlobKey(tag, name);
  while (!compare_.Done(key)) {
    const clio::run::u64 round = compare_.Begin(key);
    if (round == 0) {
      // Another operation is fetching it, or removing bytes of it.
      CLIO_CO_AWAIT(clio::run::yield(kFetchPollUs));
      if (!OriginalsMissing()) CLIO_CO_RETURN;
      continue;
    }
    bool answered = false;
    for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
         ++i) {
      const clio::run::u32 c = (container_id_ + i) % n;
      if (!ContainerAlive(c)) continue;
      bool got = false;
      CLIO_CO_AWAIT(PullBlob(tag, name, c, got));
      answered = answered || got;
    }
    compare_.End(key, round, answered);
    if (answered) {
      FetchAnswered();
      CLIO_CO_RETURN;
    }
    ok = !GiveUpFetch();
    if (!ok) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(clio::run::yield(kFetchRetryUs));
    if (!OriginalsMissing()) CLIO_CO_RETURN;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FetchXattrs(TagId tag, std::string key,
                                           clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  std::vector<std::string> keys{key};
  if (key.empty()) {
    auto l = GetCoreClient()->AsyncTagListXattr(
        tag, std::string(), 0, clio::run::PoolQuery::DirectId(holder));
    CLIO_CO_AWAIT(l);
    ok = l->GetReturnCode() == 0;
    keys = l->keys_;
  }
  for (size_t k = 0; k < keys.size() && ok; ++k) {
    CLIO_CO_AWAIT(PullXattr(tag, keys[k], holder, ok));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BeforeOwnerXattr(TagId tag, std::string key,
                                                HeldTokens &held, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  const clio::run::u32 n = NumContainers();
  if (!Restoring() || tag.major_ == kLocalMajor || n == 0 ||
      KeyOwner((static_cast<clio::run::u64>(tag.major_) << 32) | tag.minor_,
               key, n) != container_id_) {
    CLIO_CO_RETURN;
  }
  std::vector<std::string> tokens{XattrToken(tag)};
  CLIO_CO_AWAIT(LockBlobs(tokens));
  held.rt_ = this;
  held.keys_ = tokens;
  while (OriginalsMissing()) {
    bool answered = false;
    for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
         ++i) {
      const clio::run::u32 c = (container_id_ + i) % n;
      if (!ContainerAlive(c)) continue;
      bool got = false;
      CLIO_CO_AWAIT(FetchXattrs(tag, key, c, got));
      answered = answered || got;
    }
    if (answered) {
      FetchAnswered();
      CLIO_CO_RETURN;
    }
    ok = !GiveUpFetch();
    if (!ok) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(clio::run::yield(kFetchRetryUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PullItem(MissedList::Blob item,
                                        clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  if (item.xattr_) {
    HeldTokens held;
    std::vector<std::string> keys{XattrToken(item.tag_)};
    CLIO_CO_AWAIT(LockBlobs(keys));
    held.rt_ = this;
    held.keys_ = keys;
    CLIO_CO_AWAIT(PullXattr(item.tag_, item.name_, holder, ok));
  } else {
    clio::run::u64 copied = 0;
    CLIO_CO_AWAIT(PullBlob(item.tag_, item.name_, holder, ok, &copied));
    CLIO_CO_AWAIT(Pace(copied));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PullOriginals(clio::run::u32 holder,
                                             bool &ok) {
  CLIO_TASK_BODY_BEGIN
  CLIO_CO_AWAIT(BeginPass(/*pull=*/true, holder, ok));
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    CLIO_CO_AWAIT(ListThere(holder, part, list, ok));
    for (size_t i = 0; i < list.size() && ok; ++i) {
      if (i % kPassBatch == 0 && !ContainerAlive(holder)) {
        ok = false;
        break;
      }
      CLIO_CO_AWAIT(PullItem(list[i], holder, ok));
      std::lock_guard<std::mutex> g(refill_.mu_);
      if (ok) ++refill_.done_;
    }
  }
  EndPass(ok);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CompareUntilEqual(clio::run::u32 holder,
                                                 bool pull, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  PassResult res;
  ok = true;
  res.differ_ = 1;
  for (int i = 0; i < kMaxPasses && ok && res.differ_ != 0; ++i) {
    res.patient_ = i != 0;
    CLIO_CO_AWAIT(ComparePass(holder, pull, res, ok));
  }
  if (ok && res.differ_ != 0) {
    ok = false;
    HLOG(kError, "replication: {} blob(s) and record(s) still differ from "
         "their copies on container {}; the copies are not complete. One is {}",
         res.differ_, holder, res.example_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RestoreOriginals() {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  const std::string whole_key = kWholeKey + std::to_string(container_id_);
  bool whole_once = refill_.whole_once_, all_answered = true;
  for (clio::run::u32 c = 0; c < n && !whole_once; ++c) {
    if (c == container_id_) continue;
    StoreInfo there;
    CLIO_CO_AWAIT(AskStore(c, there));
    whole_once = there.whole_;
    all_answered = all_answered && !there.id_.empty();
  }
  bool ok = true;
  if (whole_once && !refill_.whole_once_) {
    CLIO_CO_AWAIT(PutNote(whole_key, refill_.store_, container_id_, ok));
    refill_.whole_once_ = ok;
  }
  bool pulled = ok, covered = false;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    StoreInfo before, after;
    CLIO_CO_AWAIT(AskStore(c, before));
    ok = !before.id_.empty();
    const std::string key = kFromKey + std::to_string(c);
    std::string seen;
    if (ok) CLIO_CO_AWAIT(GetNote(key, seen, ok));
    if (ok && before.has_ && seen != before.id_) {
      // A restart of the holder takes its note back; it had them all.
      seen = before.id_;
      CLIO_CO_AWAIT(PutNote(key, seen, container_id_, ok));
    }
    if (ok && refill_.new_) CLIO_CO_AWAIT(PullOriginals(c, ok));
    if (ok) CLIO_CO_AWAIT(CompareUntilEqual(c, /*pull=*/true, ok));
    if (ok) CLIO_CO_AWAIT(AskStore(c, after));
    ok = ok && after.id_ == before.id_;  // else its disk was replaced too
    if (ok) refill_.equal_[c] = before.id_;
    covered = covered || (ok && seen == before.id_);
    pulled = pulled && ok;
  }
  if (!pulled || (!whole_once && !all_answered)) CLIO_CO_RETURN;
  // Known to be lost: the copies missed the last changes of these.
  if (missed_.NumUnknown() != 0) whole_once = true;
  covered = covered && missed_.NumUnknown() == 0;
  if (whole_once && !covered) {
    if (!refill_.lost_) {
      HLOG(kError, "replication: this node's store was replaced. All that the "
           "nodes with its copies hold is back, but no node can confirm that "
           "they had everything: what changed here while one of them was down, "
           "or had a new store too, may be lost");
    }
    refill_.lost_ = true;
    // What there is has been fetched: operations need not ask any more.
    const std::string gone;
    CLIO_CO_AWAIT(PutNote(kNewKey, gone, container_id_, ok));
    if (ok) refill_.new_ = false;
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(PutNote(kOriginalsKey, refill_.store_, container_id_, ok));
  const std::string none;
  if (ok) CLIO_CO_AWAIT(PutNote(kNewKey, none, container_id_, ok));
  if (!ok) CLIO_CO_RETURN;
  refill_.lost_ = false;
  refill_.originals_ = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TurnToCheck(bool &go) {
  CLIO_TASK_BODY_BEGIN
  // Say so first, then look: of two that start at once, one sees the other.
  refill_.checking_ = true;
  const clio::run::u32 n = NumContainers();
  clio::run::u32 before_me = 0;
  for (clio::run::u32 c = 0; c < container_id_; ++c) {
    StoreInfo there;
    CLIO_CO_AWAIT(AskStore(c, there));
    before_me += there.checking_ ? 1 : 0;
  }
  go = before_me < std::max<clio::run::u32>(1, n / 4);
  if (!go) refill_.checking_ = false;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RestoreCopies(clio::run::u32 holder) {
  CLIO_TASK_BODY_BEGIN
  const std::string has = kHasKey + std::to_string(container_id_);
  StoreInfo before, after;
  CLIO_CO_AWAIT(AskStore(holder, before));
  bool ok = !before.id_.empty();
  if (ok && refill_.complete_[holder] != before.id_) {
    if (refill_.equal_[holder] != before.id_) {
      CLIO_CO_AWAIT(CompareUntilEqual(holder, /*pull=*/false, ok));
    }
    // Its disk may have been replaced once more meanwhile.
    if (ok) CLIO_CO_AWAIT(AskStore(holder, after));
    ok = ok && after.id_ == before.id_;
    if (ok) {
      const std::string copies_key = kCopiesKey + std::to_string(holder);
      CLIO_CO_AWAIT(PutNote(copies_key, before.id_, container_id_, ok));
    }
    if (!ok) CLIO_CO_RETURN;
    std::lock_guard<std::mutex> g(refill_.mu_);
    refill_.complete_[holder] = before.id_;
  }
  // The holder keeps the word that it has everything, for the day this
  // store is lost -- and not while it lacks a change. The commit that comes
  // with it makes durable there what it was found to have already.
  const bool all = ok && refill_.originals_ && missed_.Count(holder) == 0;
  if (ok && all != before.has_) {
    // Named: GCC 11 destroys a conditional temporary in an await twice.
    std::string value;
    if (all) value = refill_.store_;
    CLIO_CO_AWAIT(PutNote(has, value, holder, ok));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TellWhole() {
  CLIO_TASK_BODY_BEGIN
  if (std::chrono::steady_clock::now() < refill_.next_tell_) CLIO_CO_RETURN;
  const clio::run::u32 n = NumContainers();
  const std::string key = kWholeKey + std::to_string(container_id_);
  bool ok = refill_.originals_;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    StoreInfo there;
    CLIO_CO_AWAIT(AskStore((container_id_ + i) % n, there));
    ok = ok && there.has_;
  }
  if (!ok) CLIO_CO_RETURN;
  refill_.next_tell_ = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(kTellWholeMs);
  if (!refill_.whole_once_) {
    CLIO_CO_AWAIT(PutNote(key, refill_.store_, container_id_, ok));
    refill_.whole_once_ = ok;
  }
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (c == container_id_) continue;
    StoreInfo there;
    CLIO_CO_AWAIT(AskStore(c, there));
    if (there.id_.empty() || there.whole_) continue;
    CLIO_CO_AWAIT(PutNote(key, refill_.store_, c, ok));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Refill(
    clio::run::shared_ptr<RefillTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  // Not before this owner has the changes made in its place: they are newer
  // than what it would send or bring back.
  if (std::chrono::steady_clock::now() < refill_.next_ask_ ||
      !handed_back_.load(std::memory_order_acquire) || OwedRound() ||
      unsettled_.load(std::memory_order_acquire)) {
    CLIO_CO_RETURN;
  }
  refill_.next_ask_ = std::chrono::steady_clock::now() +
                      std::chrono::milliseconds(kAskStoreMs);
  bool ok = false;
  CLIO_CO_AWAIT(LoadRefillState(ok));
  if (!ok) CLIO_CO_RETURN;
  if (!refill_.originals_ && !refill_.lost_) {
    // A store from before this version: its node lost nothing it knows of.
    // It is gone through once, slower, and not on all nodes at a time.
    bool go = true;
    if (!refill_.new_) CLIO_CO_AWAIT(TurnToCheck(go));
    if (go) CLIO_CO_AWAIT(RestoreOriginals());
    refill_.checking_ = false;
    if (!refill_.originals_ && !refill_.lost_) CLIO_CO_RETURN;
  }
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    CLIO_CO_AWAIT(RestoreCopies((container_id_ + i) % n));
  }
  CLIO_CO_AWAIT(TellWhole());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::string Runtime::ComparedJson(const PassResult &res) {
  std::ostringstream out;
  out << ",\"different\":" << res.differ_ << ",\"changing\":" << res.changing_
      << ",\"left_over\":" << res.left_over_ << ",\"lost\":" << res.lost_
      << ",\"compared\":{";
  const char *sep = "";
  for (const auto &k : res.kinds_) {
    out << sep << "\"" << k.first << "\":{\"count\":" << k.second.count_
        << ",\"bytes\":" << k.second.bytes_ << ",\"sum\":\"" << std::hex
        << k.second.sum_ << std::dec << "\"}";
    sep = ",";
  }
  out << "}";
  return out.str();
}

clio::run::TaskResume Runtime::CopiesStatus(std::string &out) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  std::vector<StoreInfo> now;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    now.emplace_back();
    CLIO_CO_AWAIT(AskStore((container_id_ + i) % n, now.back()));
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  const clio::run::u64 left =
      refill_.total_ > refill_.done_ ? refill_.total_ - refill_.done_ : 0;
  bool all = !refill_.store_.empty() && refill_.originals_;
  std::ostringstream holders, res;
  for (size_t i = 0; i < now.size(); ++i) {
    const clio::run::u32 c = (container_id_ + 1 + i) % n;
    const size_t missed = missed_.Count(c);
    const bool alive = ContainerAlive(c);
    // has_ is never set for a store that is not confirmed itself.
    const bool whole = alive && (now[i].has_ || refill_.lost_) && missed == 0 &&
                       refill_.complete_[c] == now[i].id_;
    const bool busy = refill_.pushing_ && refill_.with_ == c;
    all = all && whole;
    holders << (i == 0 ? "" : ",") << "{\"node\":" << c << ",\"state\":\""
            << (!alive ? "down" : whole ? "complete"
                : busy ? "copying" : missed != 0 ? "catching up" : "waiting")
            << "\",\"left\":" << missed + (busy ? left : 0)
            << ComparedJson(refill_.last_[c]) << "}";
  }
  res << "{\"complete\":" << (all ? "true" : "false") << ",\"originals\":\""
      << (refill_.originals_ ? "complete" : refill_.lost_ ? "unconfirmed"
          : refill_.pulling_ ? "copying" : "waiting")
      << "\",\"originals_left\":" << (refill_.pulling_ ? left : 0)
      << ",\"copies\":[" << holders.str() << "]}";
  out = res.str();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MonitorRefill(std::string query,
                                             std::string &answer) {
  CLIO_TASK_BODY_BEGIN
  if (query == "copies") {
    CLIO_CO_AWAIT(CopiesStatus(answer));
  } else if (query.rfind(kStoreQuery, 0) == 0) {
    const std::string owner = query.substr(sizeof(kStoreQuery) - 1);
    CLIO_CO_AWAIT(AnswerStore(owner, answer));
  } else if (query.rfind(kListQuery, 0) == 0) {
    const std::string what = query.substr(sizeof(kListQuery) - 1);
    CLIO_CO_AWAIT(AnswerList(what, answer));
  } else if (query.rfind(kSumsQuery, 0) == 0) {
    const std::vector<MissedList::Blob> list =
        DecodeList(query, sizeof(kSumsQuery) - 1);
    std::vector<clio::run::u64> sums;
    CLIO_CO_AWAIT(SumHere(list, sums));
    answer.assign(reinterpret_cast<const char *>(sums.data()),
                  sums.size() * sizeof(clio::run::u64));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
