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
 * Bounded home cache: the directory blocks and inodes a container is home
 * for stay in memory only up to a byte budget (CLIO_HASH_FS_CACHE_MB).
 *
 * An item may leave memory only when its persisted form is complete -- a
 * block's CTE blob holds every change, an inode's record is stored -- and
 * nobody depends on the in-memory copy: no task holds it, no change is in
 * flight or owed to a holder, and every holder's lease has run out (so no
 * copy elsewhere is served without first asking the home again).
 *
 * The sweep runs on the kTableBgImage tick, at most once a second. It sums
 * the estimated bytes of every home item and, when over budget, evicts the
 * least recently used evictable ones down to 90% of it.
 *
 * Reloading an evicted item in the same membership epoch is an ordinary
 * load (EvictMark): it was clean and unheld when it left, so none of the
 * restart steps apply (incarnation jump, resync of unknown holders,
 * stand-in fetch). A rejoin notice or a membership change voids that.
 */
#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_cte/hash_fs/hash_fs_runtime.h>

namespace clio::cte::hash_fs {

clio::run::u64 Runtime::HomeCacheBudget() {
  static const clio::run::u64 v = []() -> clio::run::u64 {
    const char *e = std::getenv("CLIO_HASH_FS_CACHE_MB");
    if (e == nullptr || *e == '\0') return 256ull << 20;
    char *end = nullptr;
    const unsigned long long mb = std::strtoull(e, &end, 10);
    if (end == e) return 256ull << 20;
    return static_cast<clio::run::u64>(mb) << 20;
  }();
  return v;
}

clio::run::u64 Runtime::BlockBytes(const TableBlockSlot &s) {
  // A row is a std::map node: the name, the row, and ~64 bytes of node.
  constexpr clio::run::u64 kRowOverhead = sizeof(InodeRow) + 96;
  return sizeof(TableBlockSlot) + 128 +
         static_cast<clio::run::u64>(s.blk_.rows_.size()) * kRowOverhead +
         static_cast<clio::run::u64>(s.holders_.size()) * 96;
}

clio::run::u64 Runtime::InodeBytes(const InodeState &fi) {
  return sizeof(InodeState) + 96 + fi.symlink_.size() +
         fi.parent_key_.size() + fi.mirror_path_.size() +
         static_cast<clio::run::u64>(fi.holders_.size()) * 96;
}

bool Runtime::NoLiveLease(
    const std::map<clio::run::u32, clio::run::u64> &holders,
    const std::map<clio::run::u32, clio::run::u64> &leases,
    clio::run::u64 now) {
  for (const auto &h : holders) {
    auto lt = leases.find(h.first);
    if (lt == leases.end() || lt->second > now) return false;
  }
  return true;
}

bool Runtime::EvictableBlockLocked(const TableBlockKey &key,
                                   const std::shared_ptr<TableBlockSlot> &sp,
                                   clio::run::u64 now, const char **why) {
  const char *dummy = nullptr;
  const char *&w = why != nullptr ? *why : dummy;
  const TableBlockSlot &s = *sp;
  if (!s.home_) return w = "copy", false;
  if (sp.use_count() != 1) return w = "referenced", false;
  if (now - s.last_use_ms_ < kEvictIdleMs) return w = "recent", false;
  // The blob must hold every change: no image owed (deferred to the
  // background, or after a failed write), nothing unwritten or in flight.
  if (s.committing_ || s.splitting_ || s.blk_.sealed_) {
    return w = "in flight", false;
  }
  if (s.persist_dirty_) return w = "unwritten", false;
  if (s.bg_deferred_) return w = "image deferred", false;
  if (!s.unpushed_.empty() || !s.owed_.empty()) return w = "unpushed", false;
  if (loading_.count(key) != 0 || early_.count(key) != 0 ||
      bg_due_.count(key) != 0) {
    return w = "loading", false;
  }
  // With the journal, a blob kept only in RAM is no persistence at all.
  if (dir_journal_ && inode_volatile_only_) return w = "volatile", false;
  if (!NoLiveLease(s.holders_, s.holder_lease_ms_, now)) {
    return w = "leased", false;
  }
  // A pending or leaving row is an operation in flight that will come back
  // for this block by key.
  for (const auto &kv : s.blk_.rows_) {
    if (kv.second.state_ != kRowLive) return w = "row in flight", false;
  }
  // Checked last: the sweep asks the background writer for this image
  // (a block loaded from the journal and only read since owes one).
  if (s.blob_image_due_) return w = "image owed", false;
  return true;
}

bool Runtime::EvictableInodeLocked(
    clio::run::u64 id, const std::shared_ptr<InodeState> &sp,
    clio::run::u64 now, const std::unordered_set<clio::run::u64> &busy,
    const char **why) {
  const char *dummy = nullptr;
  const char *&w = why != nullptr ? *why : dummy;
  const InodeState &fi = *sp;
  if (id == FsPack(FsRootId())) return w = "root", false;
  if (sp.use_count() != 1) return w = "referenced", false;
  if (now - fi.last_use_ms_ < kEvictIdleMs) return w = "recent", false;
  if (fi.open_count_ != 0 || fi.orphan_) return w = "open", false;
  if (fi.dirty_ || inode_dirty_.count(id) != 0 ||
      inode_storing_.count(id) != 0) {
    return w = "unwritten", false;
  }
  if (dying_.count(id) != 0 || busy.count(id) != 0) return w = "busy", false;
  if (!NoLiveLease(fi.holders_, fi.holder_lease_ms_, now)) {
    return w = "leased", false;
  }
  return true;
}

std::unordered_set<clio::run::u64> Runtime::BusyInodeIds() {
  std::unordered_set<clio::run::u64> busy;
  {
    std::lock_guard<std::mutex> g(xattr_mu_);
    busy.insert(xattr_busy_.begin(), xattr_busy_.end());
  }
  {
    std::lock_guard<std::mutex> g(append_mu_);
    for (const auto &kv : append_ranges_) busy.insert(kv.first);
  }
  return busy;
}

clio::run::u64 Runtime::CollectBlockCands(
    clio::run::u64 now, std::vector<EvictCand> *cands,
    std::map<std::string, size_t> *kept, std::vector<TableBlockKey> *owed) {
  clio::run::u64 total = 0;
  std::lock_guard<std::mutex> g(ns_mu_);
  for (const auto &kv : blocks_) {
    if (!kv.second->home_) continue;
    const clio::run::u64 b = BlockBytes(*kv.second);
    total += b;
    const char *why = nullptr;
    if (!EvictableBlockLocked(kv.first, kv.second, now, &why)) {
      if (why != nullptr) ++(*kept)[why];
      if (owed != nullptr && why != nullptr &&
          std::string(why) == "image owed") {
        owed->push_back(kv.first);
      }
      continue;
    }
    EvictCand c;
    c.last_use_ms_ = kv.second->last_use_ms_;
    c.bytes_ = b;
    c.key_ = kv.first;
    cands->push_back(c);
  }
  // Replayed images not loaded yet count too (they are not evictable).
  for (const auto &kv : journaled_) total += kv.second.size() + 96;
  return total;
}

clio::run::u64 Runtime::CollectInodeCands(
    clio::run::u64 now, const std::unordered_set<clio::run::u64> &busy,
    std::vector<EvictCand> *cands, std::map<std::string, size_t> *kept) {
  clio::run::u64 total = 0;
  std::lock_guard<std::mutex> g(meta_mu_);
  for (const auto &kv : inodes_) {
    const clio::run::u64 b = InodeBytes(*kv.second);
    total += b;
    const char *why = nullptr;
    if (!EvictableInodeLocked(kv.first, kv.second, now, busy, &why)) {
      if (why != nullptr) ++(*kept)[std::string("inode ") + why];
      continue;
    }
    EvictCand c;
    c.last_use_ms_ = kv.second->last_use_ms_;
    c.bytes_ = b;
    c.inode_ = true;
    c.id_ = kv.first;
    cands->push_back(c);
  }
  return total;
}

size_t Runtime::EvictBlocks(const std::vector<TableBlockKey> &keys,
                            clio::run::u64 now) {
  if (keys.empty()) return 0;
  const clio::run::u64 epoch = CLIO_IPC->GetMembershipEpoch();
  const bool multi = NumContainers() > 1;
  size_t n = 0;
  std::lock_guard<std::mutex> g(ns_mu_);
  for (const TableBlockKey &key : keys) {
    auto it = blocks_.find(key);
    if (it == blocks_.end() || !EvictableBlockLocked(key, it->second, now)) {
      continue;  // used or changed since the candidates were collected
    }
    const TableBlockSlot &s = *it->second;
    // The journal needs every evicted key (its compaction keeps them as
    // kBlockOnBlob); otherwise a mark only matters for an ordinary reload
    // on several containers.
    const bool ordinary = !s.holders_unknown_;
    if (dir_journal_ || (multi && ordinary)) {
      EvictMark &m = evicted_blocks_[key];
      m.version_ = s.blk_.version_;
      m.epoch_ = epoch;
      m.ordinary_ = ordinary;
    }
    blocks_.erase(it);
    ++n;
  }
  return n;
}

size_t Runtime::EvictInodes(const std::vector<clio::run::u64> &ids,
                            clio::run::u64 now,
                            const std::unordered_set<clio::run::u64> &busy) {
  if (ids.empty()) return 0;
  const clio::run::u64 epoch = CLIO_IPC->GetMembershipEpoch();
  const bool multi = NumContainers() > 1;
  size_t n = 0;
  std::lock_guard<std::mutex> g(meta_mu_);
  for (clio::run::u64 id : ids) {
    auto it = inodes_.find(id);
    if (it == inodes_.end() ||
        !EvictableInodeLocked(id, it->second, now, busy)) {
      continue;
    }
    const InodeState &fi = *it->second;
    const bool ordinary = !fi.holders_unknown_;
    if ((multi && ordinary) || !fi.mirror_path_.empty()) {
      EvictMark &m = evicted_inodes_[id];
      m.version_ = fi.push_seq_;
      m.epoch_ = epoch;
      m.ordinary_ = multi && ordinary;
      m.mirror_path_ = fi.mirror_path_;
    }
    inodes_.erase(it);
    ++n;
  }
  return n;
}

void Runtime::EvictHomeItems() {
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = evict_sweep_ms_.load(std::memory_order_acquire);
  if (now - last < kEvictSweepMs ||
      !evict_sweep_ms_.compare_exchange_strong(last, now)) {
    return;
  }
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    for (auto ht = handback_.begin(); ht != handback_.end();) {
      ht = (now - ht->second.second > 600000) ? handback_.erase(ht) : ++ht;
    }
  }
  const clio::run::u64 budget = HomeCacheBudget();
  const std::unordered_set<clio::run::u64> busy = BusyInodeIds();
  std::vector<EvictCand> cands;
  std::map<std::string, size_t> kept;
  std::vector<TableBlockKey> owed;
  const clio::run::u64 total =
      CollectBlockCands(now, &cands, &kept, &owed) +
      CollectInodeCands(now, busy, &cands, &kept);
  home_cache_bytes_.store(total, std::memory_order_relaxed);
  if (total <= budget) return;
  if (!owed.empty()) {
    // Clean but for a missing CTE image: let the background writer
    // (kTableBgImage) write it, so the next sweep may evict them.
    std::lock_guard<std::mutex> g(ns_mu_);
    bg_due_.insert(owed.begin(), owed.end());
  }
  std::sort(cands.begin(), cands.end(),
            [](const EvictCand &a, const EvictCand &b) {
              return a.last_use_ms_ < b.last_use_ms_;
            });
  const clio::run::u64 target = budget - budget / 10;
  std::vector<TableBlockKey> keys;
  std::vector<clio::run::u64> ids;
  clio::run::u64 freed = 0;
  for (const EvictCand &c : cands) {
    if (total - freed <= target) break;
    if (c.inode_) {
      ids.push_back(c.id_);
    } else {
      keys.push_back(c.key_);
    }
    freed += c.bytes_;
  }
  const size_t nb = EvictBlocks(keys, now);
  const size_t ni = EvictInodes(ids, now, busy);
  evicted_block_total_.fetch_add(nb, std::memory_order_relaxed);
  evicted_inode_total_.fetch_add(ni, std::memory_order_relaxed);
  static const bool trace = [] {
    const char *e = std::getenv("CLIO_TRACE_DIRBLOCK");
    return e != nullptr && e[0] == '1';
  }();
  if (trace || ((nb != 0 || ni != 0) && (evict_logged_ms_ == 0 ||
                                         now - evict_logged_ms_ >= 30000))) {
    evict_logged_ms_ = now;
    std::string why;
    for (const auto &kv : kept) {
      why += " " + kv.first + "=" + std::to_string(kv.second);
    }
    HLOG(kInfo, "hash_fs: home cache over budget ({} of {} bytes): evicted "
         "{} block(s) and {} inode(s) ({} and {} since start); kept:{}",
         total, budget, nb, ni, evicted_block_total_.load(),
         evicted_inode_total_.load(), why);
  }
}

bool Runtime::OrdinaryBlockReload(const TableBlockKey &key,
                                  clio::run::u64 version, bool *marked) {
  const clio::run::u64 epoch = CLIO_IPC->GetMembershipEpoch();
  std::lock_guard<std::mutex> g(ns_mu_);
  auto it = evicted_blocks_.find(key);
  *marked = it != evicted_blocks_.end();
  return *marked && it->second.ordinary_ && it->second.epoch_ == epoch &&
         it->second.version_ == version;
}

bool Runtime::OrdinaryInodeReload(clio::run::u64 id) {
  const clio::run::u64 epoch = CLIO_IPC->GetMembershipEpoch();
  std::lock_guard<std::mutex> g(meta_mu_);
  auto it = evicted_inodes_.find(id);
  return it != evicted_inodes_.end() && it->second.ordinary_ &&
         it->second.epoch_ == epoch;
}

void Runtime::ApplyInodeMarkLocked(clio::run::u64 id, InodeState *fi) {
  auto it = evicted_inodes_.find(id);
  if (it == evicted_inodes_.end()) return;
  const EvictMark &m = it->second;
  if (fi->mirror_path_.empty() && fi->type_ != kFsTypeDir) {
    fi->mirror_path_ = m.mirror_path_;
  }
  if (m.ordinary_ && m.epoch_ == CLIO_IPC->GetMembershipEpoch()) {
    fi->holders_unknown_ = false;
  }
  // Pushes are ordered by push_seq_: never hand out a number a holder
  // already saw.
  fi->push_seq_ = std::max(fi->push_seq_, m.version_);
  evicted_inodes_.erase(it);
}

void Runtime::DistrustEvictMarks() {
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    for (auto &kv : evicted_blocks_) kv.second.ordinary_ = false;
  }
  std::lock_guard<std::mutex> g(meta_mu_);
  for (auto &kv : evicted_inodes_) kv.second.ordinary_ = false;
}

}  // namespace clio::cte::hash_fs
