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

#ifndef CLIO_CTE_REPLICATION_SRC_REFILL_UTIL_H_
#define CLIO_CTE_REPLICATION_SRC_REFILL_UTIL_H_

#include <clio_cte/replication/replication_runtime.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace clio::cte::replication {

/** Ids of that major are bookkeeping of one container, never copied. */
constexpr clio::run::u32 kLocalMajor = 0x5FFFFFFFu;
/** Monitor queries between the containers. */
inline constexpr char kStoreQuery[] = "refill_store ";
inline constexpr char kSumsQuery[] = "refill_sums ";
inline constexpr char kListQuery[] = "refill_list ";
/** Things gone through between two looks at whether to go on. */
constexpr size_t kPassBatch = 32;
/** Read and sent in one piece. */
constexpr clio::run::u64 kChunkBytes = 1 << 20;
/** What one item costs a pass at least (Pace). */
constexpr clio::run::u64 kItemBytes = 16 << 10;

/** One step of a 64-bit hash (FsMix64). */
inline clio::run::u64 Mix(clio::run::u64 x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/** Continue a hash over bytes. @param h the hash so far */
inline clio::run::u64 HashBytes(clio::run::u64 h, const char *p, size_t n) {
  for (; n >= 8; p += 8, n -= 8) {
    clio::run::u64 w = 0;
    std::memcpy(&w, p, 8);
    h = Mix(h ^ w);
  }
  clio::run::u64 w = 0;
  if (n != 0) std::memcpy(&w, p, n);
  return Mix(h ^ w ^ (static_cast<clio::run::u64>(n) << 56));
}

/** A list of blobs and xattrs as the text of a query. */
inline std::string EncodeList(const std::vector<MissedList::Blob> &list) {
  std::string out;
  for (const MissedList::Blob &b : list) {
    const clio::run::u32 head[4] = {b.tag_.major_, b.tag_.minor_,
                                    b.xattr_ ? 1u : 0u,
                                    static_cast<clio::run::u32>(
                                        b.name_.size())};
    out.append(reinterpret_cast<const char *>(head), sizeof(head));
    out += b.name_;
  }
  return out;
}

/** The reverse of EncodeList. @param at where the list starts */
inline std::vector<MissedList::Blob> DecodeList(const std::string &in,
                                                size_t at) {
  std::vector<MissedList::Blob> list;
  clio::run::u32 head[4];
  while (at + sizeof(head) <= in.size()) {
    std::memcpy(head, in.data() + at, sizeof(head));
    at += sizeof(head);
    if (head[3] > in.size() - at) break;
    list.push_back({clio::cte::core::TagId(head[0], head[1]),
                    in.substr(at, head[3]), head[2] != 0});
    at += head[3];
  }
  return list;
}

/**
 * The container that owns a tag's xattrs: the rule of the file systems, whose
 * ids name their home, and of the core for all other tags.
 * @param packed the packed tag id
 * @param n containers in the pool
 */
inline clio::run::u32 XattrHome(clio::run::u64 packed, clio::run::u32 n) {
  constexpr clio::run::u32 kHasHome = 0xC0000000u;  // kFsIdFlag, -ClientIdFlag
  constexpr clio::run::u32 kHomeMask = 0xFFFFu;     // kFsHomeMask
  constexpr clio::run::u64 kRoot = (0x3FFFFFFFull << 32) | 1;  // FsRootId
  const auto major = static_cast<clio::run::u32>(packed >> 32);
  if ((major & kHasHome) != 0) return (major & kHomeMask) % n;
  if (packed != kRoot) {
    return static_cast<clio::run::u32>(std::hash<clio::run::u64>{}(packed)) %
           n;
  }
  return static_cast<clio::run::u32>(Mix(packed)) % n;
}

/** hash_fs's LocalSysTag(): each container keeps records of its own there. */
constexpr clio::run::u64 kLocalSysTag = 0x7FFFFFFFFFFFFFFFull;
/** KeyOwner() of a key that every container has for itself. */
constexpr clio::run::u32 kNoOwner = ~clio::run::u32(0);

/** Whether keys of a tag can be a container's own: never on a file's tag. */
inline bool HasContainerKeys(clio::run::u64 packed) {
  // No kFsIdFlag, -ClientIdFlag.
  return (packed >> 62) == 0 || packed == kLocalSysTag;
}

/**
 * The container that owns one key of a tag. The file systems keep a record
 * per container in their system tags, "~ids.<c>" for example: each
 * container stores its own itself, and has the copy on the ones after it,
 * wherever the tag's home is. The other keys of kLocalSysTag every container
 * writes for itself (hash_fs asks the others for them): nobody's to repair.
 * @param packed the packed tag id
 * @param key the key
 * @param n containers in the pool
 * @return the container, or kNoOwner
 */
inline clio::run::u32 KeyOwner(clio::run::u64 packed, const std::string &key,
                               clio::run::u32 n) {
  if (HasContainerKeys(packed)) {
    for (const std::string prefix : {"~ids.", "~volume.", "~emptied."}) {
      if (key.compare(0, prefix.size(), prefix) != 0) continue;
      const std::string num = key.substr(prefix.size());
      if (!num.empty() && num.size() < 9 &&
          num.find_first_not_of("0123456789") == std::string::npos) {
        return static_cast<clio::run::u32>(std::stoul(num)) % n;
      }
    }
  }
  return packed == kLocalSysTag ? kNoOwner : XattrHome(packed, n);
}

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_SRC_REFILL_UTIL_H_
