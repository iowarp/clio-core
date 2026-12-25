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
 * Comparing what an owner has with what a holder has of it (#1606).
 *
 * "Complete" is only said after such a comparison found no difference. Each
 * side goes through its own store: the holder's list says how long it is, so
 * one that arrives cut or not at all is an error and not "nothing there",
 * and both read what they hold and send its length and checksum.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <sstream>
#include <unordered_set>

#include "refill_util.h"

namespace clio::cte::replication {

namespace {
/** Looks at an item that differs before it counts: a change may be on its
 *  way to the copy. */
constexpr int kCompareTries = 5;
/** Between two of them (us). */
constexpr double kCompareWaitUs = 200000;

/** What an item is, for the sums: data, directory, or the xattr's kind. */
std::string KindOf(const MissedList::Blob &b) {
  if (!b.xattr_) return b.name_.rfind("d.", 0) == 0 ? "directory" : "data";
  if (b.name_.empty() || b.name_[0] != '~') return "xattr";
  return b.name_.substr(0, b.name_.find('.'));
}
}  // namespace

clio::run::TaskResume Runtime::ListHere(clio::run::u32 owner,
                                        clio::run::u32 part,
                                        std::vector<MissedList::Blob> &out,
                                        bool &ok) {
  CLIO_TASK_BODY_BEGIN
  constexpr clio::run::u32 kBlobParts = clio::cte::core::kTagListBlobParts;
  ok = false;
  out.clear();
  auto *cte = GetCoreClient();
  const auto here = clio::run::PoolQuery::Local();
  const bool keys = part >= kBlobParts;
  auto l = cte->AsyncListTags(std::min(part, kBlobParts), here);
  CLIO_CO_AWAIT(l);
  if (l->GetReturnCode() != 0 || l->found_ == 0) CLIO_CO_RETURN;
  const std::string tags = l->value_.str();
  const clio::run::u32 n = NumContainers();
  for (size_t at = 0; at + 8 <= tags.size(); at += 8) {
    clio::run::u64 packed = 0;
    std::memcpy(&packed, tags.data() + at, sizeof(packed));
    const TagId tag(static_cast<clio::run::u32>(packed >> 32),
                    static_cast<clio::run::u32>(packed));
    if (tag.major_ == kLocalMajor) continue;
    if (keys && (Mix(packed) % kListKeyParts != part - kBlobParts ||
                 (XattrHome(packed, n) != owner &&
                  !HasContainerKeys(packed)))) {
      continue;
    }
    auto b = keys ? cte->AsyncTagListXattr(tag, std::string(), 0, here)
                  : cte->AsyncListTagBlobs(tag, here);
    CLIO_CO_AWAIT(b);
    if (b->GetReturnCode() != 0) CLIO_CO_RETURN;
    for (const std::string &name : b->keys_) {
      const clio::run::u32 o =
          keys ? KeyOwner(packed, name, n) : OwnerOf(tag, name);
      if (o == owner) out.push_back({tag, name, keys});
    }
  }
  ok = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AnswerList(const std::string &query,
                                          std::string &answer) {
  CLIO_TASK_BODY_BEGIN
  answer.clear();
  std::istringstream in(query);
  clio::run::u32 owner = 0, part = 0;
  if (!(in >> owner >> part) || part >= kOwnedParts) CLIO_CO_RETURN;
  std::vector<MissedList::Blob> list;
  bool ok = false;
  CLIO_CO_AWAIT(ListHere(owner, part, list, ok));
  if (!ok) CLIO_CO_RETURN;
  const clio::run::u64 count = list.size();
  answer.assign(reinterpret_cast<const char *>(&count), sizeof(count));
  answer += EncodeList(list);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListThere(clio::run::u32 holder,
                                         clio::run::u32 part,
                                         std::vector<MissedList::Blob> &out,
                                         bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  out.clear();
  const std::string query = kListQuery + std::to_string(container_id_) + " " +
                            std::to_string(part);
  auto f = Self()->AsyncMonitor(clio::run::PoolQuery::DirectId(holder), query);
  CLIO_CO_AWAIT(f);
  if (f->GetReturnCode() != 0) CLIO_CO_RETURN;
  std::string answer;
  for (const auto &kv : f->results_) answer = kv.second;
  clio::run::u64 count = 0;
  if (answer.size() >= sizeof(count)) {
    std::memcpy(&count, answer.data(), sizeof(count));
    out = DecodeList(answer, sizeof(count));
    ok = out.size() == count;
  }
  if (!ok) {
    HLOG(kError, "replication: container {} did not answer with a whole list "
         "of what it holds of this node ({} byte(s), {} of {} entries)",
         holder, answer.size(), out.size(), count);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SumBlob(const MissedList::Blob &b,
                                       clio::run::u64 *out) {
  CLIO_TASK_BODY_BEGIN
  auto *cte = GetCoreClient();
  const auto here = clio::run::PoolQuery::Local();
  auto st = cte->AsyncGetBlobSize(b.tag_, b.name_, here, 0);
  CLIO_CO_AWAIT(st);
  // One cut to nothing is as good as none.
  if (st->GetReturnCode() != 0 || st->size_ == 0) CLIO_CO_RETURN;
  out[1] = kSumDamaged;
  const clio::run::u64 size = st->size_;
  if (st->lost_bytes_ != 0) {
    HLOG(kWarning, "replication: blob {}.{}/{} lost {} of {} byte(s) at a "
         "restart", b.tag_.major_, b.tag_.minor_, b.name_, st->lost_bytes_,
         size);
    CLIO_CO_RETURN;
  }
  clio::run::u64 h = 0;
  bool ok = true;
  for (clio::run::u64 off = 0; ok && off < size; off += kChunkBytes) {
    const clio::run::u64 len = std::min(kChunkBytes, size - off);
    auto buf = CLIO_IPC->AllocateBuffer(len);
    ok = !buf.IsNull();
    if (!ok) break;
    auto g = cte->AsyncGetBlob(b.tag_, b.name_, off, len, 0u,
                               buf.shm_.template Cast<void>(), here);
    CLIO_CO_AWAIT(g);
    ok = g->GetReturnCode() == 0;
    if (ok) {
      h = HashBytes(h, buf.ptr_, len);
    } else {
      HLOG(kWarning, "replication: blob {}.{}/{} of {} byte(s) is not "
           "readable here (rc {})", b.tag_.major_, b.tag_.minor_, b.name_,
           size, g->GetReturnCode());
    }
    CLIO_IPC->FreeBuffer(buf);
  }
  if (!ok) CLIO_CO_RETURN;
  out[0] = size;
  out[1] = h;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SumHere(
    const std::vector<MissedList::Blob> &list,
    std::vector<clio::run::u64> &out) {
  CLIO_TASK_BODY_BEGIN
  out.assign(list.size() * 2, kNoSum);
  for (size_t i = 0; i < list.size(); ++i) {
    const MissedList::Blob &b = list[i];
    if (!b.xattr_) {
      CLIO_CO_AWAIT(SumBlob(b, &out[2 * i]));
      continue;
    }
    auto g = GetCoreClient()->AsyncTagGetXattr(
        b.tag_, b.name_, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) out[2 * i + 1] = kSumDamaged;
    if (g->GetReturnCode() != 0 || g->found_ == 0) continue;
    const std::string v = g->value_.str();
    out[2 * i] = v.size();
    out[2 * i + 1] = HashBytes(0, v.data(), v.size());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SumThere(
    clio::run::u32 holder, const std::vector<MissedList::Blob> &list,
    std::vector<clio::run::u64> &out, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  const std::string query = kSumsQuery + EncodeList(list);
  auto f = Self()->AsyncMonitor(clio::run::PoolQuery::DirectId(holder), query);
  CLIO_CO_AWAIT(f);
  std::string sums;
  for (const auto &kv : f->results_) sums = kv.second;
  out.assign(list.size() * 2, kNoSum);
  ok = f->GetReturnCode() == 0 &&
       sums.size() == out.size() * sizeof(clio::run::u64);
  if (ok) std::memcpy(out.data(), sums.data(), sums.size());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListBoth(clio::run::u32 holder,
                                        clio::run::u32 part,
                                        std::vector<MissedList::Blob> &out,
                                        bool &ok) {
  CLIO_TASK_BODY_BEGIN
  std::vector<MissedList::Blob> theirs;
  CLIO_CO_AWAIT(ListHere(container_id_, part, out, ok));
  if (ok) CLIO_CO_AWAIT(ListThere(holder, part, theirs, ok));
  if (!ok) CLIO_CO_RETURN;
  std::unordered_set<std::string> mine;
  for (const MissedList::Blob &b : out) mine.insert(BlobKey(b.tag_, b.name_));
  for (const MissedList::Blob &b : theirs) {
    if (mine.count(BlobKey(b.tag_, b.name_)) == 0) out.push_back(b);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FindDifferent(
    clio::run::u32 holder, std::vector<Compared> &list, PassResult &res,
    bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  for (int tries = 0; ok && !list.empty() && tries < kCompareTries; ++tries) {
    if (tries != 0) CLIO_CO_AWAIT(clio::run::yield(kCompareWaitUs));
    std::vector<MissedList::Blob> items;
    for (const Compared &c : list) items.push_back(c.item_);
    std::vector<clio::run::u64> here, there;
    CLIO_CO_AWAIT(SumThere(holder, items, there, ok));
    if (!ok) break;
    CLIO_CO_AWAIT(SumHere(items, here));
    std::vector<Compared> left;
    clio::run::u64 bytes = 0;
    bool look_again = false;
    for (size_t i = 0; i < list.size(); ++i) {
      Compared c = list[i];
      const Sum mine{here[2 * i], here[2 * i + 1]};
      const Sum theirs{there[2 * i], there[2 * i + 1]};
      if (mine.Readable()) bytes += mine.size_;
      c.changing_ = c.changing_ || (tries != 0 && !(mine == c.here_));
      c.here_ = mine;
      c.there_ = theirs;
      if (mine.Readable() && mine == theirs) {
        KindSum &k = res.kinds_[KindOf(c.item_)];
        ++k.count_;
        k.bytes_ += mine.size_;
        k.sum_ += Mix(mine.hash_ ^ std::hash<std::string>{}(
                          BlobKey(c.item_.tag_, c.item_.name_)));
        continue;
      }
      if (mine.Absent() && theirs.Absent()) continue;  // deleted since
      // The first pass over an empty store finds most of them missing there.
      look_again = look_again || res.patient_ ||
                   (mine.Readable() && theirs.Readable());
      left.push_back(c);
    }
    const clio::run::u64 least = kItemBytes * list.size();
    CLIO_CO_AWAIT(Pace(std::max(bytes, least)));
    list.swap(left);
    if (!look_again) break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CompareBatch(
    clio::run::u32 holder, bool pull,
    const std::vector<MissedList::Blob> &batch, PassResult &res, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  std::vector<Compared> list;
  for (const MissedList::Blob &b : batch) list.push_back(Compared{b});
  CLIO_CO_AWAIT(FindDifferent(holder, list, res, ok));
  if (!ok) CLIO_CO_RETURN;
  MissedList::Work work;
  work.holder_ = holder;
  clio::run::u64 pulled = 0;
  for (size_t i = 0; i < list.size() && ok; ++i) {
    const Compared &c = list[i];
    const bool damaged = !c.here_.Readable() && !c.here_.Absent();
    if (missed_.Unknown(c.item_.tag_, c.item_.name_, c.item_.xattr_) ||
        (damaged && missed_.Has(holder, c.item_.tag_, c.item_.name_,
                                c.item_.xattr_))) {
      // Lost here, and the copy is known to be older: neither side can repair
      // the other. It stays listed, so nothing is called complete.
      ++res.lost_;
      continue;
    }
    if (res.example_.empty()) {
      std::ostringstream what;
      what << (c.item_.xattr_ ? "record " : "blob ") << c.item_.tag_.major_
           << "." << c.item_.tag_.minor_ << "/" << c.item_.name_ << ", here "
           << c.here_.size_ << " bytes (" << std::hex << c.here_.hash_
           << "), there " << std::dec << c.there_.size_ << " bytes ("
           << std::hex << c.there_.hash_ << ")";
      res.example_ = what.str();
    }
    // What this owner lacks it takes from the copy if its store may have lost
    // it. Otherwise it deleted it, and the copy was left behind (#1725).
    // On a store that is not new, a longer copy may just be an older one.
    const bool behind =
        c.here_.Absent() ||
        (refill_.new_ && c.here_.size_ < c.there_.size_);
    if (c.there_.Readable() && (damaged || (pull && behind))) {
      CLIO_CO_AWAIT(PullItem(c.item_, holder, ok));
      ++pulled;
      ++res.differ_;
    } else if (c.here_.Absent() && !c.item_.xattr_) {
      ++res.left_over_;
    } else if (damaged) {
      ++res.differ_;  // and no copy to repair it from
    } else {
      work.blobs_.push_back(c.item_);
      // One being changed all the time was equal at no look, but every change
      // of it reaches the copy, and now the rest of it does.
      ++(c.changing_ ? res.changing_ : res.differ_);
    }
  }
  if (ok && !work.blobs_.empty()) {
    // What fails is listed as missed, and tried again from there.
    CLIO_CO_AWAIT(CatchUpHolder(work));
    ok = ContainerAlive(holder);
  }
  std::lock_guard<std::mutex> g(refill_.mu_);
  refill_.done_ += batch.size();
  refill_.sent_ += work.blobs_.size() + pulled;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ComparePass(clio::run::u32 holder, bool pull,
                                           PassResult &res, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  const bool patient = res.patient_;
  res = PassResult();
  res.patient_ = patient;
  CLIO_CO_AWAIT(BeginPass(pull, holder, ok));
  for (clio::run::u32 part = 0; part < kOwnedParts && ok; ++part) {
    std::vector<MissedList::Blob> list;
    CLIO_CO_AWAIT(ListBoth(holder, part, list, ok));
    for (size_t at = 0; at < list.size() && ok; at += kPassBatch) {
      const size_t end = std::min(at + kPassBatch, list.size());
      const std::vector<MissedList::Blob> batch(list.begin() + at,
                                                list.begin() + end);
      CLIO_CO_AWAIT(CompareBatch(holder, pull, batch, res, ok));
    }
  }
  EndPass(ok);
  std::ostringstream kinds;
  for (const auto &k : res.kinds_) {
    kinds << (kinds.tellp() > 0 ? ", " : "") << k.second.count_ << " "
          << k.first << " (" << k.second.bytes_ << " bytes, sum " << std::hex
          << k.second.sum_ << std::dec << ")";
  }
  HLOG(kInfo, "replication: compared with container {}: equal {}; {} "
       "different, {} being changed, {} left over from deleted files, {} lost "
       "here with only an older copy there", holder, kinds.str(), res.differ_,
       res.changing_, res.left_over_, res.lost_);
  std::lock_guard<std::mutex> g(refill_.mu_);
  if (ok) refill_.last_[holder] = res;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
