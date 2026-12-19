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

#ifndef CLIO_RUNTIME_PEER_LEASE_H_
#define CLIO_RUNTIME_PEER_LEASE_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <vector>

#if defined(__linux__)
#include <time.h>
#endif

#include "clio_runtime/types.h"

namespace clio::run {

/**
 * Until when no peer can have declared this node dead (#1592). A peer does so
 * only after `silence` without a pong from this node. Every pong it sends
 * itself says how long it has been without one, and which of this node's
 * pings it answers. So when that ping was sent, the peer's clock for this
 * node had run for that long at most. The lease ends half a `silence` after
 * the peer last heard from this node; the other half is margin.
 *
 * All times are this node's own (see Now), and a lease counts from when
 * the ping was sent: a pong that lay in a buffer while this process was
 * stopped extends nothing.
 *
 * One thread renews; any thread may ask.
 */
class PeerLease {
 public:
  /** What a peer reports when it cannot vouch for this node. */
  static constexpr u64 kUnknown = ~0ull;

  /**
   * @return ns on a clock that never goes back. On Linux it goes on while the
   *         machine is suspended, unlike steady_clock: a node that slept must
   *         not trust a lease its peers have long let run out. Only where
   *         time stands still for the whole machine (a paused VM), or on a
   *         system without such a clock, can that go unseen.
   */
  static u64 Now() {
#if defined(__linux__)
    timespec ts;
    if (clock_gettime(CLOCK_BOOTTIME, &ts) == 0) {
      return static_cast<u64>(ts.tv_sec) * 1000000000ull +
             static_cast<u64>(ts.tv_nsec);
    }
#endif
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  /**
   * Forget everything.
   * @param peers how many peers must vouch; 0: the lease never ends
   * @param silence_ns time without a pong after which a peer is declared dead
   */
  void Reset(size_t peers, u64 silence_ns) {
    heard_.assign(peers, 0);
    silence_ns_ = silence_ns;
    until_.store(peers == 0 ? ~0ull : 0, std::memory_order_release);
  }

  /**
   * A peer answered a ping.
   * @param peer its index
   * @param pinged when that ping was sent; 0: the peer did not say
   * @param silent_ns how long the peer was without a pong from this node, or
   *        kUnknown: it never had one, or holds this node dead
   * @param silence_ns the peer's own limit; it must be the same as here
   * @return false if its limit differs, so that it cannot be relied on
   */
  bool Renew(size_t peer, u64 pinged, u64 silent_ns, u64 silence_ns) {
    if (silence_ns != silence_ns_) return false;
    if (silent_ns >= pinged) return true;  // unknown, or before the clock began
    const u64 heard = pinged - silent_ns;
    if (heard <= heard_[peer]) return true;
    // Counted before the lease is extended: who sees the new end sees this.
    if (heard > heard_[peer] + silence_ns_ / 2) {
      lapses_.fetch_add(1, std::memory_order_acq_rel);
    }
    heard_[peer] = heard;
    const u64 oldest = *std::min_element(heard_.begin(), heard_.end());
    if (oldest != 0) {
      until_.store(oldest + silence_ns_ / 2, std::memory_order_release);
    }
    return true;
  }

  /**
   * @param now Now(), read after whatever the answer is needed for
   * @param lapses the count the caller has dealt with; if more have happened
   *        since, the answer is false
   * @return whether no peer can have declared this node dead by `now`
   */
  bool Holds(u64 now, u64 lapses) const {
    return now < until_.load(std::memory_order_acquire) &&
           lapses_.load(std::memory_order_acquire) == lapses;
  }

  /** @return how often the lease of a peer ran out, or began */
  u64 Lapses() const { return lapses_.load(std::memory_order_acquire); }

 private:
  std::vector<u64> heard_;  ///< when each peer surely had a pong from here
  u64 silence_ns_ = 0;
  std::atomic<u64> until_{0};
  std::atomic<u64> lapses_{0};
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_PEER_LEASE_H_
