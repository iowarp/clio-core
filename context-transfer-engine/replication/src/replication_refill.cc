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
 * A store written before there were ids is treated like a new one: it is
 * gone through once.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <cstring>
#include <random>
#include <sstream>

namespace clio::cte::replication {

namespace {
/** The tag the notes are kept with, on every container its own: no file
 *  system or client makes up such an id. */
const clio::cte::core::TagId kNoteTag(0x5FFFFFFFu, 2u);
/** Ids of that major are bookkeeping of one container, never copied. */
constexpr clio::run::u32 kLocalMajor = 0x5FFFFFFFu;
const char kStoreKey[] = "store";
const char kOriginalsKey[] = "originals";
/** Followed by the holder's container id. */
const char kCopiesKey[] = "copies.";
/** Things brought back between two looks at whether to go on. */
constexpr size_t kPullBatch = 256;

/**
 * The container that owns a tag's xattrs: the rule of the file systems, whose
 * ids name their home, and of the core for all other tags.
 * @param packed the packed tag id
 * @param n containers in the pool
 */
clio::run::u32 XattrHome(clio::run::u64 packed, clio::run::u32 n) {
  constexpr clio::run::u32 kHasHome = 0xC0000000u;  // kFsIdFlag, -ClientIdFlag
  constexpr clio::run::u32 kHomeMask = 0xFFFFu;     // kFsHomeMask
  constexpr clio::run::u64 kRoot = (0x3FFFFFFFull << 32) | 1;  // FsRootId
  const auto major = static_cast<clio::run::u32>(packed >> 32);
  if ((major & kHasHome) != 0) return (major & kHomeMask) % n;
  if (packed != kRoot) {
    return static_cast<clio::run::u32>(std::hash<clio::run::u64>{}(packed)) %
           n;
  }
  clio::run::u64 x = packed + 0x9E3779B97F4A7C15ULL;  // FsMix64
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return static_cast<clio::run::u32>(x ^ (x >> 31)) % n;
}

/** @return a new store's id */
std::string NewStoreId() {
  std::random_device rd;
  std::ostringstream out;
  out << std::hex;
  for (int i = 0; i < 4; ++i) out << rd();
  return out.str();
}
}  // namespace

clio::run::TaskResume Runtime::GetNote(std::string key,
                                       clio::run::PoolQuery where,
                                       std::string &value, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  value.clear();
  auto g = GetCoreClient()->AsyncTagGetXattr(kNoteTag, key, where);
  CLIO_CO_AWAIT(g);
  ok = g->GetReturnCode() == 0;
  if (ok && g->found_ != 0) value = g->value_.str();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PutNote(std::string key, std::string value,
                                       bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  auto *cte = GetCoreClient();
  auto p = cte->AsyncTagSetXattr(kNoteTag, key, value, 0,
                                 clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() != 0) CLIO_CO_RETURN;
  auto s = cte->AsyncSyncTag(kNoteTag, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(s);
  ok = s->GetReturnCode() == 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadRefillState(bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = !refill_.store_.empty();
  if (ok) CLIO_CO_RETURN;
  const clio::run::PoolQuery here = clio::run::PoolQuery::Local();
  std::string store, whole;
  CLIO_CO_AWAIT(GetNote(kStoreKey, here, store, ok));
  if (!ok) CLIO_CO_RETURN;
  if (store.empty()) {
    store = NewStoreId();
    CLIO_CO_AWAIT(PutNote(kStoreKey, store, ok));
    if (!ok) CLIO_CO_RETURN;
    HLOG(kInfo, "replication: this store has id {} from now on", store);
  } else {
    CLIO_CO_AWAIT(GetNote(kOriginalsKey, here, whole, ok));
    if (!ok) CLIO_CO_RETURN;
  }
  if (!is_restart_ && whole.empty()) {
    whole = store;  // a new volume: nothing was ever lost
    CLIO_CO_AWAIT(PutNote(kOriginalsKey, whole, ok));
    if (!ok) CLIO_CO_RETURN;
  }
  std::unordered_map<clio::run::u32, std::string> complete;
  for (int i = 1; i <= config_.remote_copies_; ++i) {
    const clio::run::u32 c = (container_id_ + i) % NumContainers();
    std::string has;
    CLIO_CO_AWAIT(GetNote(kCopiesKey + std::to_string(c), here, has, ok));
    if (!ok) CLIO_CO_RETURN;
    complete[c] = has;
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  refill_.complete_ = complete;
  refill_.originals_ = whole == store;
  refill_.store_ = store;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListOwned(clio::run::PoolQuery where,
                                         clio::run::u32 part,
                                         std::vector<MissedList::Blob> &out,
                                         bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  out.clear();
  auto *cte = GetCoreClient();
  auto l = cte->AsyncListTags(part, where);
  CLIO_CO_AWAIT(l);
  if (l->GetReturnCode() != 0) CLIO_CO_RETURN;
  const std::string tags = l->value_.str();
  const bool keys = part + 1 == kOwnedParts;
  const clio::run::u32 n = NumContainers();
  for (size_t at = 0; at + 8 <= tags.size(); at += 8) {
    clio::run::u64 packed = 0;
    std::memcpy(&packed, tags.data() + at, sizeof(packed));
    const TagId tag(static_cast<clio::run::u32>(packed >> 32),
                    static_cast<clio::run::u32>(packed));
    if (tag.major_ == kLocalMajor) continue;
    if (keys && XattrHome(packed, n) != container_id_) continue;
    auto b = keys ? cte->AsyncTagListXattr(tag, std::string(), 0, where)
                  : cte->AsyncListTagBlobs(tag, where);
    CLIO_CO_AWAIT(b);
    if (b->GetReturnCode() != 0) CLIO_CO_RETURN;
    for (const std::string &name : b->keys_) {
      if (keys || OwnerOf(tag, name) == container_id_) {
        out.push_back({tag, name, keys});
      }
    }
  }
  ok = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BeginPass(clio::run::PoolQuery where, bool pull,
                                         clio::run::u32 holder, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  {
    std::lock_guard<std::mutex> g(refill_.mu_);
    refill_.with_ = holder;
    refill_.pulling_ = pull;
    refill_.pushing_ = !pull;
    refill_.total_ = refill_.done_ = refill_.bytes_ = 0;
  }
  clio::run::u64 total = 0;
  ok = true;
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    CLIO_CO_AWAIT(ListOwned(where, part, list, ok));
    total += list.size();
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  refill_.total_ = total;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::EndPass(bool ok) {
  std::lock_guard<std::mutex> g(refill_.mu_);
  const char *what = refill_.pulling_ ? "brought back from" : "sent to";
  if (!ok) {
    HLOG(kWarning, "replication: {} of {} blob(s) and record(s) {} container "
         "{} so far; it goes on when it can", refill_.done_, refill_.total_,
         what, refill_.with_);
  } else if (refill_.done_ != 0) {
    HLOG(kInfo, "replication: {} blob(s) and record(s) {} container {}",
         refill_.done_, what, refill_.with_);
  }
  refill_.pulling_ = refill_.pushing_ = false;
}

clio::run::TaskResume Runtime::PullBlob(TagId tag, std::string name,
                                        clio::run::u32 holder, bool &ok) {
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
      ok = b->GetReturnCode() == kNoSuchBlobRc;  // deleted since it was listed
    }
  }
  for (clio::run::u64 off = 0; ok && have < size && off < size;) {
    const clio::run::u64 len = std::min(kReplicateChunkBytes, size - off);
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
    refill_.bytes_ += size;
  }
  UnlockBlobs(keys);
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

clio::run::TaskResume Runtime::BeforeOwnerChange(TagId tag,
                                                 std::string name) {
  CLIO_TASK_BODY_BEGIN
  if (OriginalsMissing()) {
    bool healed = false;
    CLIO_CO_AWAIT(ReconcilePrimaryWithRemote(tag, name, healed));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BeforeOwnerXattr(TagId tag, std::string key,
                                                HeldTokens &held) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  if (!OriginalsMissing() || tag.major_ == kLocalMajor || n == 0 ||
      XattrHome((static_cast<clio::run::u64>(tag.major_) << 32) | tag.minor_,
                n) != container_id_) {
    CLIO_CO_RETURN;
  }
  std::vector<std::string> tokens{XattrToken(tag)};
  CLIO_CO_AWAIT(LockBlobs(tokens));
  held.rt_ = this;
  held.keys_ = tokens;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (!ContainerAlive(c)) continue;
    std::vector<std::string> keys{key};
    if (key.empty()) {
      auto l = GetCoreClient()->AsyncTagListXattr(
          tag, std::string(), 0, clio::run::PoolQuery::DirectId(c));
      CLIO_CO_AWAIT(l);
      keys = l->keys_;
    }
    for (size_t k = 0; k < keys.size(); ++k) {
      bool ok = false;
      CLIO_CO_AWAIT(PullXattr(tag, keys[k], c, ok));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PullOriginals(clio::run::u32 holder,
                                             bool &ok) {
  CLIO_TASK_BODY_BEGIN
  const auto there = clio::run::PoolQuery::DirectId(holder);
  CLIO_CO_AWAIT(BeginPass(there, /*pull=*/true, holder, ok));
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    CLIO_CO_AWAIT(ListOwned(there, part, list, ok));
    for (size_t i = 0; i < list.size() && ok; ++i) {
      if (i % kPullBatch == 0 && !ContainerAlive(holder)) {
        ok = false;
        break;
      }
      if (list[i].xattr_) {
        HeldTokens held;
        std::vector<std::string> keys{XattrToken(list[i].tag_)};
        CLIO_CO_AWAIT(LockBlobs(keys));
        held.rt_ = this;
        held.keys_ = keys;
        CLIO_CO_AWAIT(PullXattr(list[i].tag_, list[i].name_, holder, ok));
      } else {
        CLIO_CO_AWAIT(PullBlob(list[i].tag_, list[i].name_, holder, ok));
      }
      std::lock_guard<std::mutex> g(refill_.mu_);
      if (ok) ++refill_.done_;
    }
  }
  EndPass(ok);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PushCopies(clio::run::u32 holder,
                                          std::string store, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  const auto here = clio::run::PoolQuery::Local();
  CLIO_CO_AWAIT(BeginPass(here, /*pull=*/false, holder, ok));
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    CLIO_CO_AWAIT(ListOwned(here, part, list, ok));
    for (size_t at = 0; at < list.size() && ok; at += kPullBatch) {
      // What fails is listed as missed, and tried again from there.
      MissedList::Work work;
      work.holder_ = holder;
      work.blobs_.assign(
          list.begin() + at,
          list.begin() + std::min(at + kPullBatch, list.size()));
      CLIO_CO_AWAIT(CatchUpHolder(work));
      ok = ContainerAlive(holder);
      std::lock_guard<std::mutex> g(refill_.mu_);
      refill_.done_ += work.blobs_.size();
    }
  }
  if (ok) {
    // Its disk may have been replaced once more meanwhile.
    std::string now;
    CLIO_CO_AWAIT(GetNote(kStoreKey,
                          clio::run::PoolQuery::DirectId(holder), now, ok));
    ok = ok && now == store;
  }
  EndPass(ok);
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
  const clio::run::u32 n = NumContainers();
  const bool pull = !refill_.originals_;
  bool pulled = pull;
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n);
       ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    std::string store;
    ok = ContainerAlive(c);
    if (ok) {
      CLIO_CO_AWAIT(GetNote(kStoreKey, clio::run::PoolQuery::DirectId(c),
                            store, ok));
    }
    ok = ok && !store.empty();
    std::string has;
    {
      std::lock_guard<std::mutex> g(refill_.mu_);
      refill_.now_[c] = store;
      has = refill_.complete_[c];
    }
    if (ok && pull) CLIO_CO_AWAIT(PullOriginals(c, ok));
    pulled = pulled && ok;
    if (!ok || has == store) continue;
    // Also after a pull: what this owner wrote meanwhile may be there only in
    // part, on top of nothing.
    CLIO_CO_AWAIT(PushCopies(c, store, ok));
    if (ok) {
      CLIO_CO_AWAIT(PutNote(kCopiesKey + std::to_string(c), store, ok));
    }
    if (ok) {
      std::lock_guard<std::mutex> g(refill_.mu_);
      refill_.complete_[c] = store;
    }
  }
  if (pulled) {
    CLIO_CO_AWAIT(PutNote(kOriginalsKey, refill_.store_, ok));
    std::lock_guard<std::mutex> g(refill_.mu_);
    refill_.originals_ = ok;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::string Runtime::CopiesStatus() {
  std::lock_guard<std::mutex> g(refill_.mu_);
  const clio::run::u64 left =
      refill_.total_ > refill_.done_ ? refill_.total_ - refill_.done_ : 0;
  std::ostringstream out;
  bool all = !refill_.store_.empty() && refill_.originals_;
  std::ostringstream holders;
  const char *sep = "";
  for (int i = 1; i <= config_.remote_copies_ &&
                  i < static_cast<int>(NumContainers()); ++i) {
    const clio::run::u32 c = (container_id_ + i) % NumContainers();
    const size_t missed = missed_.Count(c);
    const std::string &now = refill_.now_[c];
    const bool alive = ContainerAlive(c);
    const bool whole = alive && !now.empty() && refill_.complete_[c] == now;
    const bool busy = refill_.pushing_ && refill_.with_ == c;
    all = all && whole && missed == 0;
    holders << sep << "{\"node\":" << c << ",\"state\":\""
            << (!alive ? "down" : now.empty() ? "unknown"
                : whole ? (missed == 0 ? "complete" : "catching up")
                        : (busy ? "copying" : "waiting"))
            << "\",\"left\":" << missed + (busy ? left : 0) << "}";
    sep = ",";
  }
  out << "{\"complete\":" << (all ? "true" : "false") << ",\"originals\":\""
      << (refill_.originals_ ? "complete"
                             : refill_.pulling_ ? "copying" : "waiting")
      << "\",\"originals_left\":" << (refill_.pulling_ ? left : 0)
      << ",\"copies\":[" << holders.str() << "]}";
  return out.str();
}

}  // namespace clio::cte::replication
