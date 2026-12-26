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

#ifndef CLIO_RUNTIME_COMMIT_STEP_H_
#define CLIO_RUNTIME_COMMIT_STEP_H_

#include <functional>
#include <mutex>
#include <utility>

namespace clio::run {

/**
 * Work that a container wants done before another container of its chain makes
 * changes durable (Container::AddCommitStep). Shared by both, so either may go
 * away first: the owner closes it, and it does nothing from then on.
 */
class CommitStep {
 public:
  /** @param fn the work, called on any thread; returns whether it succeeded */
  explicit CommitStep(std::function<bool()> fn) : fn_(std::move(fn)) {}

  /** Do the work. @return whether it succeeded; true once closed */
  bool Run() {
    std::lock_guard<std::mutex> g(mu_);
    return !fn_ || fn_();
  }

  /** Never call the work again. Waits for a call that is running. */
  void Close() {
    std::lock_guard<std::mutex> g(mu_);
    fn_ = nullptr;
  }

  /** @return whether Close() was called */
  bool Closed() {
    std::lock_guard<std::mutex> g(mu_);
    return !fn_;
  }

 private:
  std::mutex mu_;
  std::function<bool()> fn_;
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_COMMIT_STEP_H_
