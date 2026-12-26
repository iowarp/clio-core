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

#ifndef CLIO_CTE_REPLICATION_STORE_IDS_H_
#define CLIO_CTE_REPLICATION_STORE_IDS_H_

#include <clio_runtime/types.h>

namespace clio::cte::replication {

/** Xattr of the store tag: the id of this node's store. */
inline constexpr const char *kStoreKey = "~store";

/** What a node knows about its own store. */
enum class Emptied : clio::run::u32 {
  kNo = 0,         ///< it always had this one
  kUndecided = 1,  ///< not every node could be asked: treated as replaced
  kReplaced = 2,   ///< another node knows an earlier one
};

/** What another node's answer says about this node's store. */
enum class StoreVerdict : clio::run::u32 {
  kNone,   ///< it never heard of this node
  kSame,   ///< it knows this store
  kOther,  ///< it knows another one
};

/**
 * @param known the id the other node has for this node's store, 0 for none
 * @param mine the id of the store this node has
 * @return what that says
 */
inline StoreVerdict JudgeStoreId(clio::run::u64 known, clio::run::u64 mine) {
  if (known == 0) return StoreVerdict::kNone;
  return known == mine ? StoreVerdict::kSame : StoreVerdict::kOther;
}

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_STORE_IDS_H_
