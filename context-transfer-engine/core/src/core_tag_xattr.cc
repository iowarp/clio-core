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
 * CTE core: each tag's xattr section (TagXattrTask). A key/value map per
 * tag, kept in memory on the container a task reaches and made durable one
 * key at a time: every change appends a kSetTagXattr / kDelTagXattr record
 * to the WAL, and FlushMetadata writes the whole section (snapshot entry 7)
 * before it truncates the WAL.
 */

#include <clio_cte/core/core_runtime.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace clio::cte::core {

namespace {
/** Pack a tag id into the key of tag_xattrs_. */
clio::run::u64 PackTag(const TagId &id) {
  return (static_cast<clio::run::u64>(id.major_) << 32) | id.minor_;
}

/** Keys starting with this mark a change made with kTagXattrStandIn: this
 *  prefix and the key that was changed. Being a key of the same tag, a mark
 *  is logged, kept and lost together with the change. */
const std::string kStandInMark = "\x01standin.";

/** @return whether `key` is a mark and not a caller's key */
bool IsStandInMark(const std::string &key) {
  return key.compare(0, kStandInMark.size(), kStandInMark) == 0;
}
}  // namespace

clio::run::PoolQuery Runtime::TagXattrOwner(const TagId &tag_id) {
  return clio::run::PoolQuery::DirectHash(static_cast<clio::run::u32>(
      std::hash<clio::run::u64>{}(PackTag(tag_id))));
}

clio::run::TaskResume Runtime::TagXattr(
    clio::run::shared_ptr<TagXattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    task->return_code_ = RunTagXattr(*task);
  } catch (const std::exception &e) {
    HLOG(kError, "TagXattr failed: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u32 Runtime::RunTagXattr(TagXattrTask &t) {
  const std::string key = t.key_.str();
  t.found_ = 0;
  if (t.op_ != kTagXattrList &&
      (key.size() > kTagXattrMaxKey || t.value_.size() > kTagXattrMaxValue)) {
    return kTagXattrTooBigRc;
  }
  if (IsStandInMark(key)) return kTagXattrBadOpRc;
  if (t.op_ == kTagXattrListTags) {
    t.value_ = clio::run::priv::string(CLIO_PRIV_ALLOC,
                                       PackedTagsHere(t.max_keys_));
    // Of a remote answer, AggregateOut keeps the value only if this is set.
    t.found_ = 1;
    return 0;
  }
  if (t.op_ == kTagXattrListBlobs) {
    t.keys_ = BlobIndexNames(t.tag_id_);
    return 0;
  }
  std::lock_guard<std::mutex> g(tag_xattr_mu_);
  switch (t.op_) {
    case kTagXattrSet:
      return SetTagXattrLocked(t.tag_id_, key, t.value_.str(), t.flags_);
    case kTagXattrDel:
      return DelTagXattrLocked(t.tag_id_, key, t.flags_);
    case kTagXattrCatchUp:
      return CatchUpTagXattrLocked(t, key);
    case kTagXattrGet: {
      auto it = tag_xattrs_.find(PackTag(t.tag_id_));
      t.keys_.clear();
      if (it == tag_xattrs_.end()) return 0;
      if (StandInMarkedLocked(t.tag_id_, key)) t.keys_.push_back(key);
      auto kit = it->second.find(key);
      if (kit == it->second.end()) return 0;
      t.value_ = clio::run::priv::string(CLIO_PRIV_ALLOC, kit->second);
      t.found_ = 1;
      return 0;
    }
    case kTagXattrList: {
      auto it = tag_xattrs_.find(PackTag(t.tag_id_));
      t.keys_.clear();
      if (it == tag_xattrs_.end()) return 0;
      auto kit = key.empty() ? it->second.begin() : it->second.upper_bound(key);
      for (; kit != it->second.end(); ++kit) {
        if (IsStandInMark(kit->first)) continue;
        if (t.max_keys_ != 0 && t.keys_.size() >= t.max_keys_) {
          t.found_ = 1;  // more remain
          break;
        }
        t.keys_.push_back(kit->first);
      }
      return 0;
    }
    default:
      return kTagXattrBadOpRc;
  }
}

std::string Runtime::PackedTagsHere(clio::run::u32 part) {
  std::string out;
  auto add = [&out](clio::run::u64 packed) {
    out.append(reinterpret_cast<const char *>(&packed), sizeof(packed));
  };
  if (part < kTagListBlobParts) {
    auto &st = blob_index_[part];
    std::lock_guard<std::mutex> g(st.mu_);
    out.reserve(st.tags_.size() * sizeof(clio::run::u64));
    for (const auto &kv : st.tags_) add(PackTag(kv.first));
  } else if (part == kTagListBlobParts) {
    std::lock_guard<std::mutex> g(tag_xattr_mu_);
    out.reserve(tag_xattrs_.size() * sizeof(clio::run::u64));
    for (const auto &kv : tag_xattrs_) add(kv.first);
  }
  return out;
}

bool Runtime::StandInMarkedLocked(const TagId &tag_id,
                                  const std::string &key) const {
  auto it = tag_xattrs_.find(PackTag(tag_id));
  if (it == tag_xattrs_.end()) return false;
  // Every key counts: this one's mark, or that of "all were removed".
  if (!key.empty()) {
    return it->second.count(kStandInMark + key) != 0 ||
           it->second.count(kStandInMark) != 0;
  }
  auto kit = it->second.lower_bound(kStandInMark);
  return kit != it->second.end() && IsStandInMark(kit->first);
}

void Runtime::PutTagXattrLocked(const TagId &tag_id, const std::string &key,
                                const std::string &value) {
  tag_xattrs_[PackTag(tag_id)][key] = value;
  LogTagXattr(TxnType::kSetTagXattr, tag_id, key, value);
}

bool Runtime::DropTagXattrLocked(const TagId &tag_id, const std::string &key) {
  auto it = tag_xattrs_.find(PackTag(tag_id));
  if (it == tag_xattrs_.end()) return false;
  if (key.empty()) {
    tag_xattrs_.erase(it);
  } else {
    if (it->second.erase(key) == 0) return false;
    if (it->second.empty()) tag_xattrs_.erase(it);
  }
  LogTagXattr(TxnType::kDelTagXattr, tag_id, key, std::string());
  return true;
}

clio::run::u32 Runtime::SetTagXattrLocked(const TagId &tag_id,
                                          const std::string &key,
                                          const std::string &value,
                                          clio::run::u32 flags) {
  if (key.empty()) return kTagXattrBadOpRc;
  auto it = tag_xattrs_.find(PackTag(tag_id));
  const bool exists = it != tag_xattrs_.end() && it->second.count(key) != 0;
  if ((flags & kTagXattrCreate) && exists) return kTagXattrExistsRc;
  if ((flags & kTagXattrReplace) && !exists) return kTagXattrMissingRc;
  if ((flags & kTagXattrNewTag) &&
      ((it != tag_xattrs_.end() && !it->second.empty()) ||
       BlobIndexHas(tag_id))) {
    return kTagXattrExistsRc;
  }
  // The mark first: a log cut between the two then has a mark too many, not
  // a change nobody knows of.
  if (flags & kTagXattrStandIn) {
    PutTagXattrLocked(tag_id, kStandInMark + key, std::string());
  }
  if ((flags & kTagXattrCopy) && StandInMarkedLocked(tag_id, key)) {
    // The owner normally sends back what it took over from here. Anything
    // else replaces a change that was made here.
    if (!exists || it->second[key] != value) {
      HLOG(kWarning, "xattr {} of tag {}.{}: the owner's value replaces the "
           "one this container {} while it stood in for it", key,
           tag_id.major_, tag_id.minor_, exists ? "stored" : "removed");
    }
    PutTagXattrLocked(tag_id, key, value);
    DropTagXattrLocked(tag_id, kStandInMark + key);
    DropTagXattrLocked(tag_id, kStandInMark);
    return 0;
  }
  PutTagXattrLocked(tag_id, key, value);
  return 0;
}

clio::run::u32 Runtime::DelTagXattrLocked(const TagId &tag_id,
                                          const std::string &key,
                                          clio::run::u32 flags) {
  const bool dropped = DropTagXattrLocked(tag_id, key);
  if (!dropped && (flags & kTagXattrMustExist)) return kTagXattrMissingRc;
  if (flags & kTagXattrStandIn) {
    PutTagXattrLocked(tag_id, kStandInMark + key, std::string());
  } else if ((flags & kTagXattrCopy) && !key.empty()) {
    DropTagXattrLocked(tag_id, kStandInMark + key);
  }
  return 0;
}

clio::run::u32 Runtime::CatchUpTagXattrLocked(TagXattrTask &t,
                                              const std::string &key) {
  const bool absent = (t.flags_ & kTagXattrAbsent) != 0;
  if (key.empty() && !absent) return kTagXattrBadOpRc;
  if (StandInMarkedLocked(t.tag_id_, key)) return kTagXattrChangedHereRc;
  if (absent) {
    DropTagXattrLocked(t.tag_id_, key);
  } else {
    PutTagXattrLocked(t.tag_id_, key, t.value_.str());
  }
  return 0;
}

void Runtime::LogTagXattr(TxnType type, const TagId &tag_id,
                          const std::string &key, const std::string &value) {
  if (tag_txn_logs_.empty()) return;
  TxnTagXattr txn;
  txn.tag_major_ = tag_id.major_;
  txn.tag_minor_ = tag_id.minor_;
  txn.key_ = key;
  txn.value_ = value;
  auto *worker = CLIO_CUR_WORKER;
  const clio::run::u32 wid =
      worker != nullptr ? worker->GetWorkerStats().worker_id_ : 0;
  tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(type, txn);
}

void Runtime::EraseTagXattrs(const TagId &tag_id) {
  std::lock_guard<std::mutex> g(tag_xattr_mu_);
  tag_xattrs_.erase(PackTag(tag_id));
}

bool Runtime::HasTagXattrs(const TagId &tag_id) {
  std::lock_guard<std::mutex> g(tag_xattr_mu_);
  auto it = tag_xattrs_.find(PackTag(tag_id));
  return it != tag_xattrs_.end() && !it->second.empty();
}

void Runtime::ApplyWalTagXattr(const std::vector<char> &payload, bool del) {
  auto txn = TransactionLog::DeserializeTagXattr(payload);
  const clio::run::u64 packed = PackTag(TagId{txn.tag_major_, txn.tag_minor_});
  std::lock_guard<std::mutex> g(tag_xattr_mu_);
  if (!del) {
    tag_xattrs_[packed][txn.key_] = txn.value_;
    return;
  }
  auto it = tag_xattrs_.find(packed);
  if (it == tag_xattrs_.end()) return;
  if (txn.key_.empty()) {
    tag_xattrs_.erase(it);
    return;
  }
  it->second.erase(txn.key_);
  if (it->second.empty()) tag_xattrs_.erase(it);
}

namespace {
/** Delay (us) of a snapshot's yield: > 0, or nothing wakes the task. */
constexpr double kSnapshotYieldUs = 10.0;

/** A tag's snapshot fields, copied under the map's shared scan. */
struct TagSnapEntry {
  TagId id_;
  std::string name_;
  clio::run::u64 total_size_ = 0;
  std::vector<std::string> aliases_;
};

/**
 * Write one length-prefixed string to a snapshot.
 * @param ofs the snapshot
 * @param s the string
 */
void PutSnapStr(std::ofstream &ofs, const std::string &s) {
  const uint32_t len = static_cast<uint32_t>(s.size());
  ofs.write(reinterpret_cast<const char *>(&len), sizeof(len));
  ofs.write(s.data(), len);
}

/**
 * Write one tag entry (kind 5; see RestoreMetadataFromLog).
 * @param ofs the snapshot
 * @param t the tag
 */
void PutTagEntry(std::ofstream &ofs, const TagSnapEntry &t) {
  const uint8_t entry_type = 5;
  const uint32_t name_len = static_cast<uint32_t>(t.name_.size());
  const uint32_t num_aliases = static_cast<uint32_t>(t.aliases_.size());
  ofs.write(reinterpret_cast<const char *>(&entry_type), sizeof(entry_type));
  ofs.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
  ofs.write(t.name_.data(), name_len);
  ofs.write(reinterpret_cast<const char *>(&t.id_), sizeof(t.id_));
  ofs.write(reinterpret_cast<const char *>(&t.total_size_),
            sizeof(t.total_size_));
  ofs.write(reinterpret_cast<const char *>(&num_aliases), sizeof(num_aliases));
  for (const auto &alias : t.aliases_) PutSnapStr(ofs, alias);
}
}  // namespace

clio::run::TaskResume Runtime::WriteTagXattrSnapshot(std::ofstream &ofs,
                                                     size_t &count) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  count = 0;
  // The section ids first (cheap), then each batch of sections copied under
  // the mutex and written outside it. A section removed meanwhile is gone
  // from the WAL's view too (its removal is logged after snapshot_seq).
  std::vector<clio::run::u64> ids;
  {
    std::lock_guard<std::mutex> g(tag_xattr_mu_);
    ids.reserve(tag_xattrs_.size());
    for (const auto &sec : tag_xattrs_) ids.push_back(sec.first);
  }
  std::vector<std::pair<clio::run::u64, std::map<std::string, std::string>>>
      batch;
  for (size_t i = 0; i < ids.size(); i += kSnapshotCheapYieldEvery) {
    const size_t end = std::min(ids.size(), i + kSnapshotCheapYieldEvery);
    batch.clear();
    {
      std::lock_guard<std::mutex> g(tag_xattr_mu_);
      for (size_t j = i; j < end; ++j) {
        auto it = tag_xattrs_.find(ids[j]);
        if (it != tag_xattrs_.end()) batch.emplace_back(*it);
      }
    }
    for (const auto &sec : batch) {
      const uint8_t entry_type = kSnapTagXattrEntry;
      const TagId id{static_cast<clio::run::u32>(sec.first >> 32),
                     static_cast<clio::run::u32>(sec.first)};
      const uint32_t n = static_cast<uint32_t>(sec.second.size());
      ofs.write(reinterpret_cast<const char *>(&entry_type),
                sizeof(entry_type));
      ofs.write(reinterpret_cast<const char *>(&id), sizeof(id));
      ofs.write(reinterpret_cast<const char *>(&n), sizeof(n));
      for (const auto &kv : sec.second) {
        PutSnapStr(ofs, kv.first);
        PutSnapStr(ofs, kv.second);
      }
    }
    count += batch.size();
    CLIO_CO_AWAIT(clio::run::yield(kSnapshotYieldUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteTagSnapshot(std::ofstream &ofs,
                                                size_t &count) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  count = 0;
  {
    std::vector<TagSnapEntry> tags;
    tags.reserve(tag_id_to_info_.size());
    tag_id_to_info_.for_each(
        [&](const TagId &id, const std::shared_ptr<TagInfo> &info) {
          // Names and aliases are copy-on-write (EditTagInfo swaps the
          // pointer); total_size_ was read unlocked before too.
          if (info == nullptr) return;
          TagSnapEntry e;
          e.id_ = id;
          e.name_ = info->tag_name_.str();
          e.total_size_ = info->total_size_;
          e.aliases_.reserve(info->aliases_.size());
          for (const auto &a : info->aliases_) e.aliases_.push_back(a.str());
          tags.push_back(std::move(e));
        },
        ctp::priv::ForEachLock::kShared);
    for (size_t i = 0; i < tags.size(); ++i) {
      PutTagEntry(ofs, tags[i]);
      if ((i + 1) % kSnapshotCheapYieldEvery == 0) {
        CLIO_CO_AWAIT(clio::run::yield(kSnapshotYieldUs));
      }
    }
    count += tags.size();
  }
  {
    size_t n = 0;
    CLIO_CO_AWAIT(WriteTagXattrSnapshot(ofs, n));
    count += n;
  }
  std::vector<std::pair<std::string, TagId>> names;
  names.reserve(tag_name_to_id_.size());
  tag_name_to_id_.for_each(
      [&](const std::string &name, const TagId &id) {
        names.emplace_back(name, id);
      },
      ctp::priv::ForEachLock::kShared);
  for (size_t i = 0; i < names.size(); ++i) {
    const uint8_t entry_type = kSnapNameBindEntry;
    ofs.write(reinterpret_cast<const char *>(&entry_type), sizeof(entry_type));
    PutSnapStr(ofs, names[i].first);
    ofs.write(reinterpret_cast<const char *>(&names[i].second),
              sizeof(names[i].second));
    if ((i + 1) % kSnapshotCheapYieldEvery == 0) {
      CLIO_CO_AWAIT(clio::run::yield(kSnapshotYieldUs));
    }
  }
  count += names.size();
  // Name versions (#1519): the tombstones and newest versioned changes, so
  // a compacted WAL still orders the changes in flight across a restart.
  std::vector<std::pair<std::string, clio::run::u64>> vers;
  {
    std::lock_guard<std::mutex> g(tag_names_mu_);
    vers.reserve(name_vers_.size());
    for (const auto &kv : name_vers_) vers.emplace_back(kv.first, kv.second.ver_);
  }
  for (size_t i = 0; i < vers.size(); ++i) {
    const uint8_t entry_type = kSnapNameVersionEntry;
    ofs.write(reinterpret_cast<const char *>(&entry_type), sizeof(entry_type));
    PutSnapStr(ofs, vers[i].first);
    ofs.write(reinterpret_cast<const char *>(&vers[i].second),
              sizeof(vers[i].second));
    if ((i + 1) % kSnapshotCheapYieldEvery == 0) {
      CLIO_CO_AWAIT(clio::run::yield(kSnapshotYieldUs));
    }
  }
  count += vers.size();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RestoreTagXattrSection(
    const TagId &tag_id, std::vector<std::pair<std::string, std::string>> kvs) {
  std::lock_guard<std::mutex> g(tag_xattr_mu_);
  auto &sec = tag_xattrs_[PackTag(tag_id)];
  sec.clear();
  for (auto &kv : kvs) sec[std::move(kv.first)] = std::move(kv.second);
  if (sec.empty()) tag_xattrs_.erase(PackTag(tag_id));
}

}  // namespace clio::cte::core
