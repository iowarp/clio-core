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
 * MissedList: records are [u32 holder][u32 tag major][u32 tag minor][name],
 * kMissed when a copy missed its first change, kCaughtUp when it has it,
 * kUnknown when the owner lost its own state. The first record is kStore,
 * [u64 id of the store the list describes].
 */

#include <clio_cte/replication/change_id.h>
#include <clio_cte/replication/missed_list.h>

#include <algorithm>

namespace clio::cte::replication {

namespace {

using clio::cte::core::TagId;

/** Record types. */
constexpr clio::run::u32 kMissed = 1;
constexpr clio::run::u32 kCaughtUp = 2;
/** The same for a tag xattr. */
constexpr clio::run::u32 kMissedXattr = 3;
constexpr clio::run::u32 kCaughtUpXattr = 4;
/** The owner's store when the file was written. */
constexpr clio::run::u32 kStore = 5;
/** A copy is older, and the owner lost its own state (another store). */
constexpr clio::run::u32 kUnknown = 6;
constexpr clio::run::u32 kUnknownXattr = 7;

/** The log is not rewritten for less than this. */
constexpr clio::run::u64 kMinCompactBytes = 4ull << 20;

/** @return the payload of a record */
std::string Encode(clio::run::u32 holder, const MissedList::Blob &b) {
  std::string p;
  PutInt<clio::run::u32>(&p, holder);
  PutInt<clio::run::u32>(&p, b.tag_.major_);
  PutInt<clio::run::u32>(&p, b.tag_.minor_);
  return p + b.name_;
}

}  // namespace

std::string MissedList::Key(const TagId &tag, const std::string &name,
                            bool xattr) {
  return (xattr ? "x" : "b") + std::to_string(tag.major_) + "." +
         std::to_string(tag.minor_) + "." + name;
}

bool MissedList::In(const ByHolder &list, clio::run::u32 holder,
                    const std::string &key) {
  auto it = list.find(holder);
  return it != list.end() && it->second.count(key) != 0;
}

void MissedList::Erase(ByHolder *list, clio::run::u32 holder,
                       const std::string &key) {
  auto it = list->find(holder);
  if (it == list->end()) return;
  it->second.erase(key);
  if (it->second.empty()) list->erase(it);
}

bool MissedList::Open(const std::string &path, bool keep,
                      clio::run::u64 store) {
  std::lock_guard<std::mutex> g(mu_);
  store_ = store;
  if (!log_.Open(path, /*discard=*/!keep)) return false;
  if (keep) {
    log_.Replay([this](clio::run::u32 type, const std::string &p) {
      ReplayLocked(type, p);
    });
    if (file_store_ != store_) ForgetStoreLocked();
  }
  broken_ = true;  // until the live entries are the whole file
  CompactLocked();
  return !broken_;
}

void MissedList::ForgetStoreLocked() {
  for (auto &h : due_) {
    for (auto &kv : h.second) {
      if (unknown_[h.first].insert(kv).second) ++num_unknown_;
    }
  }
  due_.clear();
}

void MissedList::ReplayLocked(clio::run::u32 type, const std::string &p) {
  size_t off = 0;
  if (type == kStore) {
    GetInt(p, &off, &file_store_);
    return;
  }
  clio::run::u32 holder = 0, major = 0, minor = 0;
  if (!GetInt(p, &off, &holder) || !GetInt(p, &off, &major) ||
      !GetInt(p, &off, &minor)) {
    return;
  }
  const bool xattr = type == kMissedXattr || type == kCaughtUpXattr ||
                     type == kUnknownXattr;
  const Blob b{TagId(major, minor), p.substr(off), xattr};
  const std::string key = Key(b.tag_, b.name_, xattr);
  if (type == kMissed || type == kMissedXattr) {
    if (In(unknown_, holder, key)) {  // settled
      Erase(&unknown_, holder, key);
      --num_unknown_;
    }
    due_[holder][key] = b;
  } else if (type == kUnknown || type == kUnknownXattr) {
    if (unknown_[holder].try_emplace(key, b).second) ++num_unknown_;
  } else if (type == kCaughtUp || type == kCaughtUpXattr) {
    Erase(&due_, holder, key);
  }
}

void MissedList::Note(clio::run::u32 holder, const TagId &tag,
                      const std::string &name, bool xattr) {
  const std::string key = Key(tag, name, xattr);
  std::lock_guard<std::mutex> g(mu_);
  if (In(unknown_, holder, key)) return;
  const Blob b{tag, name, xattr};
  if (!due_[holder].try_emplace(key, b).second) return;
  if (In(busy_, holder, key)) return;
  LogLocked(xattr ? kMissedXattr : kMissed, holder, b);
}

bool MissedList::Has(clio::run::u32 holder, const TagId &tag,
                     const std::string &name, bool xattr) const {
  std::lock_guard<std::mutex> g(mu_);
  if (due_.empty() && busy_.empty() && unknown_.empty()) return false;
  const std::string key = Key(tag, name, xattr);
  return In(due_, holder, key) || In(busy_, holder, key) ||
         In(unknown_, holder, key);
}

bool MissedList::Unknown(const TagId &tag, const std::string &name,
                         bool xattr) const {
  if (NumUnknown() == 0) return false;
  const std::string key = Key(tag, name, xattr);
  std::lock_guard<std::mutex> g(mu_);
  for (const auto &h : unknown_) {
    if (h.second.count(key) != 0) return true;
  }
  return false;
}

void MissedList::Settle(const TagId &tag, const std::string &name,
                        bool xattr) {
  if (NumUnknown() == 0) return;
  const std::string key = Key(tag, name, xattr);
  std::lock_guard<std::mutex> g(mu_);
  std::vector<clio::run::u32> holders;
  for (const auto &h : unknown_) {
    if (h.second.count(key) != 0) holders.push_back(h.first);
  }
  for (const clio::run::u32 holder : holders) {
    const Blob b{tag, name, xattr};
    Erase(&unknown_, holder, key);
    --num_unknown_;
    due_[holder].try_emplace(key, b);
    LogLocked(xattr ? kMissedXattr : kMissed, holder, b);
  }
}

std::vector<MissedList::Work> MissedList::Take(
    const std::function<bool(clio::run::u32)> &due) {
  std::vector<Work> out;
  std::lock_guard<std::mutex> g(mu_);
  for (auto it = due_.begin(); it != due_.end();) {
    if (!due(it->first)) {
      ++it;
      continue;
    }
    Work w;
    w.holder_ = it->first;
    auto &busy = busy_[it->first];
    for (auto &kv : it->second) {
      w.blobs_.push_back(kv.second);
      busy.insert(kv);
    }
    // "All were removed" first: it must not undo what was set after it.
    std::stable_partition(w.blobs_.begin(), w.blobs_.end(), [](const Blob &b) {
      return b.xattr_ && b.name_.empty();
    });
    out.push_back(std::move(w));
    it = due_.erase(it);
  }
  return out;
}

void MissedList::End(clio::run::u32 holder, const std::vector<Blob> &blobs,
                     bool ok) {
  std::lock_guard<std::mutex> g(mu_);
  for (const Blob &b : blobs) {
    const std::string key = Key(b.tag_, b.name_, b.xattr_);
    const bool listed = In(busy_, holder, key);
    Erase(&busy_, holder, key);
    if (!ok) {
      const bool added = due_[holder].try_emplace(key, b).second;
      // From a refill (#1606): it was on no list before.
      if (added && !listed) {
        LogLocked(b.xattr_ ? kMissedXattr : kMissed, holder, b);
      }
    } else if (!In(due_, holder, key)) {
      LogLocked(b.xattr_ ? kCaughtUpXattr : kCaughtUp, holder, b);
    }
  }
  CompactLocked();
}

void MissedList::LogLocked(clio::run::u32 type, clio::run::u32 holder,
                           const Blob &b) {
  if (broken_ || log_.Append(type, Encode(holder, b))) return;
  broken_ = true;
  HLOG(kError, "replication: cannot log that container {} missed a change; "
       "fsync fails until the list can be written", holder);
}

void MissedList::CompactLocked() {
  if (!log_.IsOpen()) return;
  const clio::run::u64 grown = log_.BytesSinceCompact();
  const bool settled = due_.empty() && busy_.empty() &&
                       unknown_.empty() && grown != 0;
  if (!broken_ && !settled && grown <= compact_at_) return;
  std::vector<std::pair<clio::run::u32, std::string>> recs;
  recs.emplace_back(kStore, std::string());
  PutInt<clio::run::u64>(&recs.back().second, store_);
  clio::run::u64 bytes = 0;
  for (const ByHolder *list : {&due_, &busy_, &unknown_}) {
    const bool unknown = list == &unknown_;
    const clio::run::u32 blob = unknown ? kUnknown : kMissed;
    const clio::run::u32 xattr = unknown ? kUnknownXattr : kMissedXattr;
    for (const auto &h : *list) {
      for (const auto &kv : h.second) {
        recs.emplace_back(kv.second.xattr_ ? xattr : blob,
                          Encode(h.first, kv.second));
        bytes += recs.back().second.size();
      }
    }
  }
  if (log_.Rewrite(recs)) {
    broken_ = false;
  } else {
    HLOG(kError, "replication: cannot rewrite the list of missed changes");
  }
  compact_at_ = std::max(kMinCompactBytes, bytes);
}

bool MissedList::Sync() {
  {
    std::lock_guard<std::mutex> g(mu_);
    if (broken_) CompactLocked();
    if (broken_) return false;
  }
  return !log_.Unsynced() || log_.Sync();
}

size_t MissedList::Count(clio::run::u32 holder) const {
  std::lock_guard<std::mutex> g(mu_);
  auto d = due_.find(holder);
  size_t n = d == due_.end() ? 0 : d->second.size();
  auto u = unknown_.find(holder);
  if (u != unknown_.end()) n += u->second.size();
  auto b = busy_.find(holder);
  if (b == busy_.end()) return n;
  for (const auto &kv : b->second) n += In(due_, holder, kv.first) ? 0 : 1;
  return n;
}

size_t MissedList::Size() const {
  std::lock_guard<std::mutex> g(mu_);
  size_t n = NumUnknown();
  for (const auto &h : due_) n += h.second.size();
  for (const auto &h : busy_) {
    for (const auto &kv : h.second) {
      if (!In(due_, h.first, kv.first)) ++n;
    }
  }
  return n;
}

}  // namespace clio::cte::replication
