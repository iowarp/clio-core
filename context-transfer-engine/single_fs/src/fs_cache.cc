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
 * @file fs_cache.cc
 * The item cache of single_fs: load on miss, LRU, eviction under the
 * memory budget (rule E: only items whose every record is written back).
 */

#include <algorithm>
#include <cerrno>

#include "fs_internal.h"

namespace clio::cte::single_fs {

Fs::InodeEnt *Fs::AddInodeLocked(InodeRec rec, u64 stored_seq, u32 slot) {
  auto e = std::make_unique<InodeEnt>();
  e->rec = std::move(rec);
  e->stored_seq = stored_seq;
  e->slot = slot;
  e->bytes = InodeBytes(e->rec);
  lru_.push_front(LruKey{false, {e->rec.attr.ino, 0}});
  e->lru = lru_.begin();
  cached_bytes_ += e->bytes;
  InodeEnt *raw = e.get();
  inodes_[raw->rec.attr.ino] = std::move(e);
  if (stored_seq == 0 || stored_seq != raw->rec.seq) MarkDirtyLocked(raw);
  return raw;
}

Fs::BlockEnt *Fs::AddBlockLocked(const BlockKey &k, DirBlockRec rec,
                                 u64 stored_seq, u32 slot) {
  auto b = std::make_unique<BlockEnt>();
  b->rec = std::move(rec);
  b->key = k;
  b->stored_seq = stored_seq;
  b->slot = slot;
  b->bytes = BlockBytes(b->rec);
  lru_.push_front(LruKey{true, k});
  b->lru = lru_.begin();
  cached_bytes_ += b->bytes;
  BlockEnt *raw = b.get();
  blocks_[k] = std::move(b);
  if (stored_seq == 0 || stored_seq != raw->rec.seq) MarkDirtyLocked(raw);
  return raw;
}

Fs::InodeEnt *Fs::InodeLocked(u64 ino, int *rc) {
  *rc = 0;
  auto it = inodes_.find(ino);
  if (it != inodes_.end()) {
    TouchLocked(it->second.get());
    return it->second.get();
  }
  if (freeing_.count(ino) != 0) {
    *rc = ENOENT;
    return nullptr;
  }
  if (cached_only_) {
    *rc = kNotCached;
    return nullptr;
  }
  // An inode not in memory is clean: its blob is current.
  InodeRec rec;
  u32 slot = 0;
  *rc = store_.ReadInode(ino, &rec, &slot);
  if (*rc != 0) return nullptr;
  // Written before a crash: puts of the crashed run may lie past its size.
  if (rec.crash_gen < crash_gen_ && rec.attr.type == kTypeFile) {
    rec.hw = kHwUnknown;
  }
  const u64 seq = rec.seq;  // read before the move below
  return AddInodeLocked(std::move(rec), seq, slot);
}

Fs::BlockEnt *Fs::BlockLocked(u64 dir, u64 block, int *rc) {
  *rc = 0;
  const BlockKey k{dir, block};
  auto it = blocks_.find(k);
  if (it != blocks_.end()) {
    TouchLocked(it->second.get(), k);
    return it->second.get();
  }
  if (freeing_.count(dir) != 0) {
    *rc = ENOENT;
    return nullptr;
  }
  if (cached_only_) {
    *rc = kNotCached;
    return nullptr;
  }
  DirBlockRec rec;
  u32 slot = 0;
  *rc = store_.ReadDirBlock(dir, block, &rec, &slot);
  if (*rc != 0) return nullptr;
  const u64 seq = rec.seq;
  return AddBlockLocked(k, std::move(rec), seq, slot);
}

Fs::BlockEnt *Fs::BlockForLocked(u64 dir, const std::string &name, int *rc) {
  *rc = 0;
  const u64 k = BlockForHash(NameHash(name), [&](u64 blk) -> int {
    int lrc = 0;
    BlockEnt *b = BlockLocked(dir, blk, &lrc);
    if (b == nullptr) {
      // A live directory always has its blocks; in replay, a directory
      // freed later in the log may already have lost them.
      *rc = (lrc == ENOENT && !replaying_) ? EIO : lrc;
      return -1;
    }
    return static_cast<int>(b->rec.depth);
  });
  if (k == ~u64(0)) {
    if (*rc == 0) *rc = EIO;
    return nullptr;
  }
  return BlockLocked(dir, k, rc);
}

void Fs::SetEntryLocked(BlockEnt *b, const std::string &name,
                        const Dirent &e) {
  auto [it, inserted] = b->rec.entries.insert_or_assign(name, e);
  (void)it;
  if (inserted) {
    b->bytes += name.size() + 64;
    cached_bytes_ += name.size() + 64;
  }
}

void Fs::EraseEntryLocked(BlockEnt *b, const std::string &name) {
  if (b->rec.entries.erase(name) != 0) {
    b->bytes -= name.size() + 64;
    cached_bytes_ -= name.size() + 64;
  }
}

void Fs::MarkDirtyLocked(InodeEnt *e) {
  e->dirty_gen++;
  dirty_inodes_.insert(e->rec.attr.ino);
}

void Fs::MarkDirtyLocked(BlockEnt *b) {
  b->dirty_gen++;
  dirty_blocks_.insert(b->key);
}

void Fs::TouchLocked(InodeEnt *e) { lru_.splice(lru_.begin(), lru_, e->lru); }

void Fs::TouchLocked(BlockEnt *b, const BlockKey &k) {
  (void)k;
  lru_.splice(lru_.begin(), lru_, b->lru);
}

bool Fs::EvictableLocked(const InodeEnt &e) const {
  const u64 ino = e.rec.attr.ino;
  // A file with unsynced data stays: a failed sync leaves its error on the
  // cached files with unsynced data (one data tag: the sync cannot tell
  // whose bytes it lost), and an evicted file would reload without it.
  return ino != kRootIno && e.lookups == 0 && e.opens == 0 &&
         e.data_seq <= data_synced_.load() &&
         dirty_inodes_.count(ino) == 0 && orphans_.count(ino) == 0;
}

void Fs::EvictLocked() {
  // From the least recently used end; items that cannot go yet are kept
  // (moved to the front so the scan makes progress).
  size_t scanned = 0;
  const size_t limit = lru_.size();
  while (cached_bytes_.load() > opt_.cache_bytes && !lru_.empty() &&
         scanned++ < limit) {
    const LruKey key = lru_.back();
    if (key.is_block) {
      auto it = blocks_.find(key.key);
      BlockEnt *b = it->second.get();
      if (dirty_blocks_.count(key.key) == 0) {
        cached_bytes_ -= b->bytes;
        lru_.pop_back();
        blocks_.erase(it);
        continue;
      }
      lru_.splice(lru_.begin(), lru_, b->lru);
    } else {
      auto it = inodes_.find(key.key.dir);
      InodeEnt *e = it->second.get();
      if (EvictableLocked(*e) && e->size_mu.try_lock()) {
        e->size_mu.unlock();
        cached_bytes_ -= e->bytes;
        lru_.pop_back();
        inodes_.erase(it);
        continue;
      }
      lru_.splice(lru_.begin(), lru_, e->lru);
    }
  }
}

void Fs::DropFreedLocked(u64 ino, u64 seq) {
  frees_seen_++;
  PendingFree pf{seq, ino, {}};
  int lrc = 0;
  (void)InodeLocked(ino, &lrc);  // a directory's blocks are found from it
  auto it = inodes_.find(ino);
  if (it == inodes_.end()) {
    pf.pages_unknown = true;  // never loaded: the data tag scan finds it
  } else {
    InodeEnt *e = it->second.get();
    if (e->rec.attr.type == kTypeFile) {
      // Every stored byte lies below max(size, hw) (single.md I4).
      const InodeRec &in = e->rec;
      if (in.hw == kHwUnknown) {
        pf.pages_unknown = true;
      } else {
        const u64 end = std::max(in.hw, in.attr.size);
        pf.pages = (end + kPageSize - 1) / kPageSize;
      }
    }
    if (e->rec.attr.type == kTypeDir) {
      // Its blocks: block 0 and every split descendant (all empty now).
      std::vector<std::pair<u64, u32>> todo = {{0, 0}};
      while (!todo.empty()) {
        const auto [k, c] = todo.back();
        todo.pop_back();
        int rc = 0;
        BlockEnt *b = BlockLocked(ino, k, &rc);
        if (b == nullptr) continue;
        pf.blocks.push_back(k);
        BlockChildren(k, c, b->rec.depth, &todo);
      }
      for (const u64 k : pf.blocks) {
        auto bit = blocks_.find(BlockKey{ino, k});
        if (bit == blocks_.end()) continue;
        cached_bytes_ -= bit->second->bytes;
        lru_.erase(bit->second->lru);
        dirty_blocks_.erase(bit->first);
        blocks_.erase(bit);
      }
    }
    cached_bytes_ -= e->bytes;
    lru_.erase(e->lru);
    inodes_.erase(it);
  }
  dirty_inodes_.erase(ino);
  written_.Drop(ino);
  freeing_.insert(ino);
  orphans_.erase(ino);
  pending_frees_.push_back(std::move(pf));
}

size_t Fs::CachedItems() {
  std::lock_guard<NsMutex> g(mu_);
  return inodes_.size() + blocks_.size();
}

}  // namespace clio::cte::single_fs
