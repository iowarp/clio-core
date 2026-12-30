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

#ifndef CLIO_CTE_CORE_BIG_SYNC_H_
#define CLIO_CTE_CORE_BIG_SYNC_H_

#include <atomic>

#include "clio_runtime/types.h"

namespace clio::cte::core {

/** Least bytes a file must still have to write for its sync to count as big. */
static constexpr clio::run::u64 kBigSyncBytes = 64ull << 20;

/**
 * How many times as long as its own writing took a big file waits for the
 * others. With 1, files with 280 MiB left gave up while others still had
 * 800 MiB to write, and each one that did started a commit round of seconds.
 */
static constexpr clio::run::u64 kBigSyncPatience = 8;

/**
 * Counts one big file among those a module is writing out for a sync.
 *
 * Big files synced at the same time wait for each other, at most
 * kBigSyncPatience times as long as their own writing took, and then share one
 * flush of the drives: a flush for the first one done would slow down what the
 * others still write.
 */
class BigSync {
 public:
  /** @param n the module's count of such files; null: this file is not big */
  explicit BigSync(std::atomic<clio::run::u32> *n) : n_(n) {
    if (n_ != nullptr) n_->fetch_add(1);
  }
  BigSync(const BigSync &) = delete;
  BigSync &operator=(const BigSync &) = delete;
  ~BigSync() { Done(); }
  /** The file is written, or its sync gave up. */
  void Done() {
    if (n_ != nullptr) n_->fetch_sub(1);
    n_ = nullptr;
  }

 private:
  std::atomic<clio::run::u32> *n_;  ///< null: not a big file, or done
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_BIG_SYNC_H_
