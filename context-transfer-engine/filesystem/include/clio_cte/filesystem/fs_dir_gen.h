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
#ifndef CLIO_CTE_FILESYSTEM_FS_DIR_GEN_H_
#define CLIO_CTE_FILESYSTEM_FS_DIR_GEN_H_

/**
 * Directory-attribute generations (multi-node coherent directory stat).
 *
 * The filesystem module's caches of other nodes' directory blocks and inode
 * records are coherent: a block's or inode's home pushes every change to the
 * nodes caching it, and acknowledges the change only once each one took the
 * push or its lease ran out. This table lets a client process (the FUSE
 * mount) reuse a directory's attributes on the same terms, without a task:
 *
 *   - the runtime bumps slot_[SlotOf(dir)] after a change to directory
 *     `dir`'s inode or its table blocks is applied in this node's memory
 *     (a push from its home, or a change made here as its home), before the
 *     change can be acknowledged;
 *   - it bumps global_ when a directory row anywhere changes (a directory
 *     created, removed or renamed alters every path through it), when a
 *     cached copy is dropped, and on a rejoin notice;
 *   - a getattr reports the generations it read BEFORE reading the
 *     attributes, plus the earliest lease of the cached copies it used.
 *
 * A client's cached attributes are valid while both generations still match
 * and the lease has not run out (past it the home no longer pushes to this
 * node). Slots are hashed, so a collision only costs an extra fetch.
 *
 * Written by the runtime only; clients read it. Lives in the metadata
 * segment, registered under DirGenKey(pool).
 */

#include <atomic>
#include <cstdint>

namespace clio::cte::filesystem {

/** Shared-memory root of the directory generation table. */
struct ShmDirGenRoot {
  static constexpr std::uint64_t kMagic = 0x4E4547524944534Cull;  // "LSDIRGEN"
  static constexpr std::uint32_t kVersion = 2;
  static constexpr std::uint32_t kSlots = 1u << 16;

  std::uint64_t magic_;
  std::uint32_t version_;
  std::atomic<std::uint32_t> ready_;
  std::atomic<std::uint64_t> global_;
  /**
   * Steady ms until which every copy this node holds is still registered
   * with, and pushed to by, its home, as lease renewal established
   * (RenewCopies): a client may use an entry past its own lease until then.
   * 0 when renewal is off or has not completed a round.
   */
  std::atomic<std::uint64_t> renew_ok_ms_;
  std::atomic<std::uint64_t> slot_[kSlots];

  /**
   * The slot a directory's generation lives in.
   * @param dir the directory's packed inode id
   * @return slot index
   */
  static std::uint32_t SlotOf(std::uint64_t dir) {
    std::uint64_t x = dir * 0x9E3779B97F4A7C15ull;
    return static_cast<std::uint32_t>(x >> 48) & (kSlots - 1);
  }
};

/**
 * MetadataDirectory key of a filesystem pool's generation table.
 * @param pool_u64 the filesystem pool id (PoolId::ToU64)
 * @return the key (distinct from the pool's cache root and namespace keys)
 */
inline std::uint64_t DirGenKey(std::uint64_t pool_u64) {
  return pool_u64 ^ (1ull << 62);
}

}  // namespace clio::cte::filesystem

#endif  // CLIO_CTE_FILESYSTEM_FS_DIR_GEN_H_
