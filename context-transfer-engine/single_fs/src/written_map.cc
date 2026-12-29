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

/** @file written_map.cc */

#include <clio_cte/single_fs/written_map.h>

#include <algorithm>

namespace clio::cte::single_fs {

namespace {

/**
 * Call `fn(page, first_block, last_block)` for each page of a byte range.
 * @param off first byte
 * @param n bytes (> 0)
 * @param fn returns false to stop
 */
template <typename F>
void ForEachPage(u64 off, u64 n, F fn) {
  const u64 last = off + n - 1;
  for (u64 p = off / kPageSize; p <= last / kPageSize; ++p) {
    const u64 lo = std::max(off, p * kPageSize) - p * kPageSize;
    const u64 hi = std::min(last, p * kPageSize + kPageSize - 1) -
                   p * kPageSize;
    if (!fn(p, lo / WrittenMap::kBlock, hi / WrittenMap::kBlock)) return;
  }
}

}  // namespace

void WrittenMap::Reset(u64 floor) {
  floor_ = floor;
  pages_ = 0;
  files_.clear();
  overflowed_.clear();
}

void WrittenMap::Mark(u64 ino, u64 off, u64 n, u64 next_ino,
                      std::vector<u64> *first) {
  if (!Vouches(ino)) return;
  FilePages &file = files_[ino];
  ForEachPage(off, n, [&](u64 page, u64 lo, u64 hi) {
    auto [it, fresh] = file.try_emplace(page, PageBits{});
    if (fresh) {
      first->push_back(page);
      ++pages_;
    }
    for (u64 b = lo; b <= hi; ++b) it->second[b / 64] |= u64{1} << (b % 64);
    return true;
  });
  // Too much to remember: vouch for less. The pages in `first` were still
  // never put before, so the caller's use of them stays right.
  if (pages_ > max_pages_) {
    Reset(next_ino);
  } else if (file.size() > max_file_pages_) {
    Drop(ino);
    overflowed_.insert(ino);
  }
}

bool WrittenMap::Unwritten(u64 ino, u64 off, u64 n) const {
  if (!Vouches(ino)) return false;
  const auto fit = files_.find(ino);
  if (fit == files_.end()) return true;
  bool clear = true;
  ForEachPage(off, n, [&](u64 page, u64 lo, u64 hi) {
    const auto it = fit->second.find(page);
    if (it == fit->second.end()) return true;
    for (u64 b = lo; b <= hi && clear; ++b) {
      clear = (it->second[b / 64] >> (b % 64) & 1) == 0;
    }
    return clear;
  });
  return clear;
}

void WrittenMap::Drop(u64 ino) {
  overflowed_.erase(ino);
  const auto it = files_.find(ino);
  if (it == files_.end()) return;
  pages_ -= it->second.size();
  files_.erase(it);
}

}  // namespace clio::cte::single_fs
