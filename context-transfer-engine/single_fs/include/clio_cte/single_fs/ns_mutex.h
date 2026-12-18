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
 * @file ns_mutex.h
 * The namespace lock of single_fs: a std::mutex that spins briefly before
 * it sleeps. Every FUSE request takes it for a few microseconds; with a
 * plain mutex a contended acquire sleeps in the kernel and its wakeup
 * (tens of microseconds) leaves the lock idle while the woken thread is
 * scheduled, so 16 concurrent clients spent most of their time waiting
 * for wakeups rather than for the work under the lock.
 */
#ifndef CLIO_CTE_SINGLE_FS_NS_MUTEX_H_
#define CLIO_CTE_SINGLE_FS_NS_MUTEX_H_

#include <mutex>

#include <clio_ctp/thread/lock/mutex.h>

namespace clio::cte::single_fs {

/** A BasicLockable mutex that spins (bounded) before blocking. */
class NsMutex {
 public:
  /** Acquire: try kSpinTries times with a CPU pause between, then block. */
  void lock() {
    for (int i = 0; i < kSpinTries; ++i) {
      if (m_.try_lock()) return;
      for (int k = 0; k < kPausesPerTry; ++k) ctp::CpuRelax();
    }
    m_.lock();
  }

  /** @return true when acquired without waiting */
  bool try_lock() { return m_.try_lock(); }

  /** Release. */
  void unlock() { m_.unlock(); }

 private:
  /** Acquire attempts before sleeping (~10-20 us of spinning in all). */
  static constexpr int kSpinTries = 64;
  /** CPU pauses between attempts. */
  static constexpr int kPausesPerTry = 4;
  std::mutex m_;  ///< the lock itself
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_NS_MUTEX_H_
