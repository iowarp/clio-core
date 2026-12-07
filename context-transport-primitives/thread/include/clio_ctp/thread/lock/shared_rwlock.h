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

#ifndef CTP_THREAD_SHARED_RWLOCK_H_
#define CTP_THREAD_SHARED_RWLOCK_H_

#include "clio_ctp/thread/lock/mutex.h"
#include "clio_ctp/thread/lock/rwlock.h"

namespace ctp {

/**
 * SharedRwLock -- a reader/writer lock whose readers really run in parallel.
 *
 * ctp::RwLock is exclusive for readers too (issue #927). That is acceptable
 * for short bucket locks, but unordered_map_ll's map-wide lock is taken by
 * EVERY single-key op and held for the whole of a shared for_each scan, so an
 * exclusive reader turned one blob-map scan into a stall of every map op on
 * every worker (issue #1459).
 *
 * CORRECT BY CONSTRUCTION: one word, `state_`, decides admission. Its top bit
 * is "a writer holds the lock"; the rest is the reader count. A reader is
 * admitted only by a CAS from a word without the writer bit, and a writer only
 * by a CAS from 0. The #927 defect (deciding on one variable, then CASing
 * another) cannot happen: there is no other variable.
 *
 * `writer_waiting_` is a fairness HINT only: new readers that ask for writer
 * priority defer to a waiting writer for a bounded number of spins, then take
 * the read lock anyway. Bounded, so a thread that nests a read inside its own
 * read never deadlocks against a waiting writer.
 *
 * RECURSION: a writer may re-enter as writer or reader (depth-tracked by
 * {pid,tid}). A reader may nest reads. A reader must NOT upgrade to write on
 * the same thread (it would wait for its own read); use TryWriteLock where
 * that can happen.
 */
struct SharedRwLock {
  /** Writer bit of state_. */
  static constexpr min_u64 kWriter = 1ULL << 62;
  /** Spins a writer-priority reader defers to a waiting writer. */
  static constexpr u32 kDeferSpins = 4096;

  Mutex wmutex_;                         ///< serializes writers (FIFO)
  ipc::atomic<min_u64> state_;           ///< kWriter | reader count
  ipc::atomic<min_u32> writer_waiting_;  ///< fairness hint only
  ipc::atomic<big_uint> wholder_;        ///< {pid,tid} of the writer; 0 if none
  ipc::atomic<reg_uint> wdepth_;         ///< writer recursion depth

  /** Default constructor: unheld. */
  CTP_CROSS_FUN
  SharedRwLock() : state_(0), writer_waiting_(0), wholder_(0), wdepth_(0) {}

  /** Copy constructor: the copy is a fresh, unheld lock. */
  CTP_CROSS_FUN
  SharedRwLock(const SharedRwLock & /*other*/)
      : state_(0), writer_waiting_(0), wholder_(0), wdepth_(0) {}

  /** Copy assignment: fresh, unheld. */
  CTP_CROSS_FUN
  SharedRwLock &operator=(const SharedRwLock & /*other*/) {
    Init();
    return *this;
  }

  /** Reset to unheld (placement into shared memory). */
  CTP_CROSS_FUN
  void Init() {
    wmutex_.Init();
    state_.store(0);
    writer_waiting_.store(0);
    wholder_.store(0);
    wdepth_.store(0);
  }

  /** Acquire shared.
   *  @param writer_priority defer (boundedly) to a waiting writer */
  CTP_CROSS_FUN
  void ReadLock(uint32_t /*owner*/, bool writer_priority = false) {
    if (HeldByMe()) {
      wdepth_.fetch_add(1);
      return;
    }
    u32 spins = 0;
    Mutex::BackoffState st;
    while (true) {
      min_u64 s = state_.load_device();
      const bool defer = writer_priority && spins < kDeferSpins &&
                         writer_waiting_.load_device() != 0;
      if ((s & kWriter) == 0 && !defer &&
          state_.compare_exchange_weak(s, s + 1)) {
        return;
      }
      Pause(++spins, st);
    }
  }

  /** Release shared. */
  CTP_CROSS_FUN
  void ReadUnlock() {
    if (HeldByMe()) {
      ReleaseWriteLevel();
      return;
    }
    state_.fetch_sub(1);
  }

  /** Acquire exclusive. */
  CTP_CROSS_FUN
  void WriteLock(uint32_t owner) {
    if (HeldByMe()) {
      wdepth_.fetch_add(1);
      return;
    }
    wmutex_.Lock(owner);
    writer_waiting_.store(1);
    u32 spins = 0;
    Mutex::BackoffState st;
    while (true) {
      min_u64 zero = 0;
      if (state_.compare_exchange_weak(zero, kWriter)) break;
      Pause(++spins, st);
    }
    writer_waiting_.store(0);
    StampWriter();
  }

  /** Try to acquire exclusive, waiting a bounded time for readers to drain.
   *  Never waits behind another writer, so it is safe to call while this
   *  thread holds a read lock (it then just fails).
   *  @param owner unused lock owner id
   *  @param max_spins attempts before giving up (0: a single attempt)
   *  @return true if acquired */
  CTP_CROSS_FUN
  bool TryWriteLock(uint32_t owner, u32 max_spins = 0) {
    if (HeldByMe()) {
      wdepth_.fetch_add(1);
      return true;
    }
    if (!wmutex_.TryLock(owner)) return false;
    writer_waiting_.store(1);
    Mutex::BackoffState st;
    for (u32 spins = 0;; ++spins) {
      min_u64 zero = 0;
      if (state_.compare_exchange_strong(zero, kWriter)) break;
      if (spins >= max_spins) {
        writer_waiting_.store(0);
        wmutex_.Unlock();
        return false;
      }
      Pause(spins + 1, st);
    }
    writer_waiting_.store(0);
    StampWriter();
    return true;
  }

  /** Release exclusive. */
  CTP_CROSS_FUN
  void WriteUnlock() { ReleaseWriteLevel(); }

  /** @return true while a writer holds the lock (advisory). */
  CTP_CROSS_FUN
  bool IsWriteLocked() const {
    return (state_.load_device() & kWriter) != 0;
  }

 private:
  /** @return true if the calling thread is the current writer. */
  CTP_INLINE_CROSS_FUN
  bool HeldByMe() const {
    const big_uint me = GetRwLockSelfId();
    return me != 0 && wholder_.load_device() == me;
  }

  /** Record the calling thread as the writer, depth 1. */
  CTP_INLINE_CROSS_FUN
  void StampWriter() {
    wdepth_.store(1);
    wholder_.store(GetRwLockSelfId());
  }

  /** Drop one writer level; release the lock at the outermost level. */
  CTP_INLINE_CROSS_FUN
  void ReleaseWriteLevel() {
    if (wdepth_.load_device() > 1) {
      wdepth_.fetch_sub(1);
      return;
    }
    wholder_.store(0);
    wdepth_.store(0);
    state_.store(0);
    wmutex_.Unlock();
  }

  /** Wait a little: Mutex's host backoff, a bare spin on device. */
  CTP_INLINE_CROSS_FUN
  void Pause(u32 spins, Mutex::BackoffState &st) {
#if !CTP_IS_DEVICE_PASS
    wmutex_.Backoff(spins, 1, st);
#else
    (void)spins;
    (void)st;
#endif
  }
};

}  // namespace ctp

#endif  // CTP_THREAD_SHARED_RWLOCK_H_
