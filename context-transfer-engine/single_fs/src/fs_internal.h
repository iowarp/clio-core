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
 * @file fs_internal.h
 * Cache entries of single_fs's Fs (private to the library).
 */

#ifndef CLIO_CTE_SINGLE_FS_FS_INTERNAL_H_
#define CLIO_CTE_SINGLE_FS_FS_INTERNAL_H_

#include <chrono>
#include <ctime>
#include <list>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_cte/single_fs/fs.h>

namespace clio::cte::single_fs {

/** An inode in memory. */
struct Fs::InodeEnt {
  InodeRec rec;            ///< durable state; rec.seq = last record applied
  u64 stored_seq = 0;      ///< rec.seq of the version in its blob (0: none)
  u32 slot = 1;            ///< slot of that version (the next write: 1-slot)
  u64 lookups = 0;         ///< kernel references
  u32 opens = 0;           ///< open handles
  u32 shrinks = 0;         ///< size decreases (in memory only, as in v1)
  std::mutex size_mu;      ///< the per-file size lock (single.md 4.3)
  std::list<LruKey>::iterator lru;
  size_t bytes = 0;        ///< what this entry is charged
  u64 dirty_gen = 0;       ///< bumped at each change (write-back commits it)
  /** A flush of this file's acknowledged writes failed (a full store): the
   *  errno every later fsync and close reports, so the loss is never
   *  silent -- the store hands its sticky error out only once (#1447).
   *  Cleared when the file is truncated to empty. */
  int data_err = 0;
  /** Fs::data_ops_ after this file's last write: its data is durable once
   *  a data sync that started at or after it succeeded (data_synced_). */
  u64 data_seq = 0;
  /** Every page this file was ever given is in `pages`: the file was
   *  created by this mount (inode ids are never reused, not even after a
   *  crash), so a page not in the set exists nowhere and its first put may
   *  tell the store so (kCtePutNewBlob, #1550). False for an inode loaded
   *  or replayed from the store, and once the set outgrows kMaxKnownPages.
   *  Guarded by mu_. */
  bool pages_known = false;
  std::unordered_set<u64> pages;  ///< pages put or being put (mu_)
};

/** A file's page set stops being kept past this many pages (64 GiB). */
constexpr size_t kMaxKnownPages = 1u << 16;

/** A directory block in memory. */
struct Fs::BlockEnt {
  DirBlockRec rec;
  BlockKey key;
  u64 stored_seq = 0;
  u32 slot = 1;
  std::list<LruKey>::iterator lru;
  size_t bytes = 0;
  u64 dirty_gen = 0;
};

/**
 * Wall-clock nanoseconds for file timestamps, from the clock the kernel
 * stamps inodes with (CLOCK_REALTIME_COARSE, as current_time() does). With
 * the FUSE writeback cache the kernel sets mtime/ctime itself on a write and
 * sends them back in a SETATTR when it closes the file, but only when its
 * coarse time differs from the inode's. A fine-grained create time always
 * differs, so every written file cost one more request; a coarse one
 * matches within the same tick, as on a native filesystem.
 * @return nanoseconds since the epoch
 */
inline u64 NowNs() {
#ifdef CLOCK_REALTIME_COARSE
  struct timespec t;
  if (clock_gettime(CLOCK_REALTIME_COARSE, &t) == 0) {
    return static_cast<u64>(t.tv_sec) * 1000000000ull +
           static_cast<u64>(t.tv_nsec);
  }
#endif
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

/**
 * The block of a directory that holds a hash. Blocks form a split trie:
 * block k created at depth c (k < 2^c) and now at depth d split once per
 * depth j in [c, d), each split moving the hashes with bit j set to the new
 * block k + 2^j (created at depth j + 1). Block k holds the hashes with
 * hash mod 2^d == k.
 * @param h the name hash
 * @param depth_of returns the current depth of block k (-1: unloadable)
 * @return the block number, or ~0 on failure
 */
template <typename DepthFn>
u64 BlockForHash(u64 h, DepthFn depth_of) {
  u64 k = 0;
  u32 c = 0;
  for (u32 step = 0; step <= kMaxDirDepth + 1; ++step) {
    const int d = depth_of(k);
    if (d < 0) return ~u64(0);
    bool moved = false;
    for (u32 j = c; j < static_cast<u32>(d); ++j) {
      if ((h >> j) & 1u) {
        k += u64(1) << j;
        c = j + 1;
        moved = true;
        break;
      }
    }
    if (!moved) return k;
  }
  return ~u64(0);
}

/**
 * The blocks that split off block k: k + 2^j for j in [c, d).
 * @param k the block
 * @param c its creation depth
 * @param d its current depth
 * @param out receives (child, child's creation depth)
 */
inline void BlockChildren(u64 k, u32 c, u32 d,
                          std::vector<std::pair<u64, u32>> *out) {
  for (u32 j = c; j < d; ++j) out->emplace_back(k + (u64(1) << j), j + 1);
}

/** Bytes an inode entry is charged in the cache budget. */
inline size_t InodeBytes(const InodeRec &r) {
  size_t n = 256 + r.target.size();
  for (const auto &[k, v] : r.xattrs) n += k.size() + v.size() + 64;
  return n;
}

/** Bytes a block entry is charged in the cache budget. */
inline size_t BlockBytes(const DirBlockRec &r) {
  size_t n = 128;
  for (const auto &kv : r.entries) n += kv.first.size() + 64;
  return n;
}

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_FS_INTERNAL_H_
