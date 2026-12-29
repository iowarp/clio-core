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
 * @file written_map.h
 * Which bytes of a file any put may have touched, for the files one mount
 * created. Fs answers a read of a range no put touched with zeros, without
 * asking the store, and tells the core which puts are a page's first. Both
 * need the same direction of error: a range may be reported written when it
 * is not, never unwritten when a put of it was issued. So marks go in before
 * the put, are never taken back (not by a failed put, not by a truncate),
 * and running out of room makes the map vouch for fewer files.
 */

#ifndef CLIO_CTE_SINGLE_FS_WRITTEN_MAP_H_
#define CLIO_CTE_SINGLE_FS_WRITTEN_MAP_H_

#include <array>
#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clio_cte/single_fs/types.h>

namespace clio::cte::single_fs {

/** Not thread-safe: Fs calls it under its namespace lock. */
class WrittenMap {
 public:
  /** A mark covers whole blocks of this many bytes. */
  static constexpr u64 kBlock = 4096;
  /** Pages of one file tracked before the file is dropped (64 GiB). */
  static constexpr size_t kMaxFilePages = size_t{1} << 16;
  /** Pages tracked over all files before every file is dropped. At about
   *  100 bytes a page this bounds the map near 25 MB. */
  static constexpr size_t kMaxPages = size_t{1} << 18;

  /**
   * @param max_file_pages see kMaxFilePages (tests pass less)
   * @param max_pages see kMaxPages (tests pass less)
   */
  explicit WrittenMap(size_t max_file_pages = kMaxFilePages,
                      size_t max_pages = kMaxPages)
      : max_file_pages_(max_file_pages), max_pages_(max_pages) {}

  /**
   * Forget everything and vouch only for files created from here on.
   * @param floor the next inode id to be minted: no put of any inode at or
   *        past it has happened (ids are never reused)
   */
  void Reset(u64 floor);

  /**
   * Record that bytes [off, off + n) are about to be put.
   * @param ino the file
   * @param off first byte
   * @param n bytes (> 0)
   * @param next_ino the next inode id to be minted (the new floor if the map
   *        is full)
   * @param first receives, ascending, the pages of the range that no put has
   *        touched (none for a file the map does not vouch for)
   */
  void Mark(u64 ino, u64 off, u64 n, u64 next_ino, std::vector<u64> *first);

  /**
   * @param ino the file
   * @param off first byte
   * @param n bytes (> 0)
   * @return true only if no put of any byte of [off, off + n) was ever issued
   */
  bool Unwritten(u64 ino, u64 off, u64 n) const;

  /** Forget a freed file. @param ino its inode id (never minted again) */
  void Drop(u64 ino);

  /** Pages tracked now (tests, statistics). */
  size_t Pages() const { return pages_; }

 private:
  static constexpr u64 kBlocksPerPage = kPageSize / kBlock;
  /** One bit per block of a page. A page that is present was put. */
  using PageBits = std::array<u64, kBlocksPerPage / 64>;
  using FilePages = std::unordered_map<u64, PageBits>;

  /** Whether the map knows every put of this file. */
  bool Vouches(u64 ino) const {
    return ino >= floor_ && overflowed_.count(ino) == 0;
  }

  size_t max_file_pages_;
  size_t max_pages_;
  size_t pages_ = 0;
  u64 floor_ = ~0ull;  ///< files below it may have puts the map never saw
  std::unordered_map<u64, FilePages> files_;
  /** Files past the floor that outgrew max_file_pages_. */
  std::unordered_set<u64> overflowed_;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_WRITTEN_MAP_H_
