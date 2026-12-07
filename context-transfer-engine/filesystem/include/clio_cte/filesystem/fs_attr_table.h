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
#ifndef CLIO_CTE_FILESYSTEM_FS_ATTR_TABLE_H_
#define CLIO_CTE_FILESYSTEM_FS_ATTR_TABLE_H_

/**
 * Inode attribute table (multi-node): this node's coherent copies of other
 * nodes' inodes, readable by a client process (the FUSE mount) without a
 * task.
 *
 * The runtime keeps a copy of an inode homed elsewhere once it fetched it or
 * created it (InodeCacheEnt); the home pushes every later change to it, in
 * push-sequence order, before acknowledging the change. Each time the
 * runtime installs or updates such a copy it also WRITES the attributes
 * here, so a client sees the update itself instead of only learning that
 * something changed and asking again. A copy it drops is cleared here.
 *
 * An entry is valid for a client while its lease (steady ms, this node's
 * clock) has not run out -- past it the home no longer pushes here -- and
 * the generation table's global_ still equals the value the entry was
 * written under (a rejoin notice or a dropped copy bumps it).
 *
 * Direct-mapped by inode number; a collision overwrites (an extra fetch).
 * Each entry is a seqlock: ver_ odd while being written. Written by the
 * runtime only, under its inode-cache lock. Lives in the metadata segment,
 * registered under AttrTableKey(pool).
 */

#include <atomic>
#include <cstdint>

namespace clio::cte::filesystem {

/** One inode's attributes as the runtime's copy holds them. */
struct ShmAttrEnt {
  std::atomic<std::uint64_t> ver_;       ///< seqlock; odd while written
  std::atomic<std::uint64_t> ino_;       ///< inode number (0: empty)
  std::atomic<std::uint64_t> seq_;       ///< the home's push sequence
  std::atomic<std::uint64_t> lease_ms_;  ///< valid until (steady ms)
  std::atomic<std::uint64_t> g_global_;  ///< generation global_ at write
  std::atomic<std::uint64_t> size_;
  std::atomic<std::uint64_t> atime_;
  std::atomic<std::uint64_t> mtime_;
  std::atomic<std::uint64_t> ctime_;
  std::atomic<std::uint64_t> mode_type_;  ///< mode << 32 | type
  std::atomic<std::uint64_t> nlink_uid_;  ///< nlink << 32 | uid
  std::atomic<std::uint64_t> gid_;
};

/** A consistent copy of one entry (what a reader gets). */
struct AttrSnap {
  std::uint64_t ino = 0, seq = 0, lease_ms = 0, g_global = 0;
  std::uint64_t size = 0, atime = 0, mtime = 0, ctime = 0;
  std::uint32_t mode = 0, type = 0, nlink = 0, uid = 0, gid = 0;
};

/** Shared-memory root of the inode attribute table. */
struct ShmAttrTableRoot {
  static constexpr std::uint64_t kMagic = 0x4C42544154545241ull;  // "ARTTATBL"
  static constexpr std::uint32_t kVersion = 1;
  static constexpr std::uint32_t kSlots = 1u << 14;

  std::uint64_t magic_;
  std::uint32_t version_;
  std::atomic<std::uint32_t> ready_;
  ShmAttrEnt ent_[kSlots];

  /**
   * The entry an inode lives in.
   * @param ino the inode number
   * @return slot index
   */
  static std::uint32_t SlotOf(std::uint64_t ino) {
    std::uint64_t x = ino * 0x9E3779B97F4A7C15ull;
    return static_cast<std::uint32_t>(x >> 50) & (kSlots - 1);
  }

  /**
   * Write an inode's attributes (runtime only, writers serialized).
   * @param s the attributes, with ino, seq, lease and generation set
   */
  void Write(const AttrSnap &s) {
    ShmAttrEnt &e = ent_[SlotOf(s.ino)];
    const std::uint64_t v = e.ver_.load(std::memory_order_relaxed);
    e.ver_.store(v + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    e.ino_.store(s.ino, std::memory_order_relaxed);
    e.seq_.store(s.seq, std::memory_order_relaxed);
    e.lease_ms_.store(s.lease_ms, std::memory_order_relaxed);
    e.g_global_.store(s.g_global, std::memory_order_relaxed);
    e.size_.store(s.size, std::memory_order_relaxed);
    e.atime_.store(s.atime, std::memory_order_relaxed);
    e.mtime_.store(s.mtime, std::memory_order_relaxed);
    e.ctime_.store(s.ctime, std::memory_order_relaxed);
    e.mode_type_.store((static_cast<std::uint64_t>(s.mode) << 32) | s.type,
                       std::memory_order_relaxed);
    e.nlink_uid_.store((static_cast<std::uint64_t>(s.nlink) << 32) | s.uid,
                       std::memory_order_relaxed);
    e.gid_.store(s.gid, std::memory_order_relaxed);
    e.ver_.store(v + 2, std::memory_order_release);
  }

  /**
   * Clear an inode's entry, if it holds that inode (runtime only).
   * @param ino the inode number
   */
  void Clear(std::uint64_t ino) {
    ShmAttrEnt &e = ent_[SlotOf(ino)];
    if (e.ino_.load(std::memory_order_relaxed) != ino) return;
    const std::uint64_t v = e.ver_.load(std::memory_order_relaxed);
    e.ver_.store(v + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    e.ino_.store(0, std::memory_order_relaxed);
    e.ver_.store(v + 2, std::memory_order_release);
  }

  /**
   * Read an inode's entry consistently (any process).
   * @param ino the inode number
   * @param out receives the attributes
   * @return true when the entry holds this inode and was read whole
   */
  bool Read(std::uint64_t ino, AttrSnap *out) const {
    const ShmAttrEnt &e = ent_[SlotOf(ino)];
    for (int tries = 0; tries < 4; ++tries) {
      const std::uint64_t v1 = e.ver_.load(std::memory_order_acquire);
      if ((v1 & 1u) != 0) continue;
      AttrSnap s;
      s.ino = e.ino_.load(std::memory_order_relaxed);
      s.seq = e.seq_.load(std::memory_order_relaxed);
      s.lease_ms = e.lease_ms_.load(std::memory_order_relaxed);
      s.g_global = e.g_global_.load(std::memory_order_relaxed);
      s.size = e.size_.load(std::memory_order_relaxed);
      s.atime = e.atime_.load(std::memory_order_relaxed);
      s.mtime = e.mtime_.load(std::memory_order_relaxed);
      s.ctime = e.ctime_.load(std::memory_order_relaxed);
      const std::uint64_t mt = e.mode_type_.load(std::memory_order_relaxed);
      const std::uint64_t nu = e.nlink_uid_.load(std::memory_order_relaxed);
      s.gid = static_cast<std::uint32_t>(e.gid_.load(std::memory_order_relaxed));
      std::atomic_thread_fence(std::memory_order_acquire);
      if (e.ver_.load(std::memory_order_relaxed) != v1) continue;
      if (s.ino != ino) return false;
      s.mode = static_cast<std::uint32_t>(mt >> 32);
      s.type = static_cast<std::uint32_t>(mt);
      s.nlink = static_cast<std::uint32_t>(nu >> 32);
      s.uid = static_cast<std::uint32_t>(nu);
      *out = s;
      return true;
    }
    return false;
  }
};

/**
 * MetadataDirectory key of a filesystem pool's attribute table.
 * @param pool_u64 the filesystem pool id (PoolId::ToU64)
 * @return the key (distinct from the generation table's and the others)
 */
inline std::uint64_t AttrTableKey(std::uint64_t pool_u64) {
  return pool_u64 ^ (1ull << 61);
}

}  // namespace clio::cte::filesystem

#endif  // CLIO_CTE_FILESYSTEM_FS_ATTR_TABLE_H_
