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

#ifndef CLIO_CTE_REPLICATION_CHANGE_ID_H_
#define CLIO_CTE_REPLICATION_CHANGE_ID_H_

#include <clio_runtime/types.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>

namespace clio::cte::replication {

/**
 * Names one change a stand-in made for an absent owner, so that the owner can
 * refuse exactly that change however late it comes (#1592). Never reused: not
 * by a later change, and not after the stand-in restarted, with or without
 * its log.
 */
struct ChangeId {
  /** Container (upper 16 bits) and start time in ms of the process that made
   *  the change (lower 48 bits). 0: no id. */
  clio::run::u64 boot_ = 0;
  clio::run::u64 seq_ = 0;  ///< counts that process's changes, from 1

  bool operator==(const ChangeId &o) const {
    return boot_ == o.boot_ && seq_ == o.seq_;
  }
  bool IsNull() const { return boot_ == 0; }
  /** @return the container that made the change */
  clio::run::u32 Container() const {
    return static_cast<clio::run::u32>(boot_ >> 48);
  }
};

/** Hash of a ChangeId. */
struct ChangeIdHash {
  size_t operator()(const ChangeId &c) const {
    return std::hash<clio::run::u64>()(c.boot_ * 0x9e3779b97f4a7c15ull ^
                                       c.seq_);
  }
};

/** Hands out one container's ChangeIds. Not thread-safe. */
class ChangeIds {
 public:
  /**
   * Begin a run of the process.
   * @param container this container
   * @param last_boot boot_ of the previous run, from the log; 0 if unknown
   * @param wall_ms wall clock (ms). A clock set back matters only if the log
   *        was lost too.
   */
  void Start(clio::run::u32 container, clio::run::u64 last_boot,
             clio::run::u64 wall_ms) {
    constexpr clio::run::u64 kMask = (1ull << 48) - 1;
    const clio::run::u64 ms = std::max(wall_ms & kMask,
                                       last_boot == 0 ? 1
                                                      : (last_boot & kMask) + 1);
    boot_ = (static_cast<clio::run::u64>(container) << 48) | ms;
    seq_ = 0;
  }
  /** @return an id nobody has used */
  ChangeId Next() { return ChangeId{boot_, ++seq_}; }
  clio::run::u64 Boot() const { return boot_; }

 private:
  clio::run::u64 boot_ = 0;
  clio::run::u64 seq_ = 0;
};

/** Steady clock (ns). Signed: a logged time may lie before this boot. */
using SteadyNs = std::int64_t;

/** @return the steady clock now */
inline SteadyNs SteadyNow() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/** @return the wall clock (ns) at steady time `at`, for a log; never 0 */
inline clio::run::u64 WallOf(SteadyNs at) {
  const SteadyNs wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::system_clock::now()
                                .time_since_epoch()).count();
  return static_cast<clio::run::u64>(
      std::max<SteadyNs>(1, wall - (SteadyNow() - at)));
}

/** @return this process's steady time for a logged wall time (ns). A wall
 *  clock stepped between the two shifts it by the step. Never later than
 *  now: a logged time lies in the past. */
inline SteadyNs SteadyOf(clio::run::u64 wall_ns) {
  const SteadyNs now = SteadyNow();
  const SteadyNs since = static_cast<SteadyNs>(WallOf(now)) -
                         static_cast<SteadyNs>(wall_ns);
  return now - std::max<SteadyNs>(0, since);
}

/**
 * Append an integer to a record or message body.
 * @param out body being built
 * @param v value
 */
template <typename T>
void PutInt(std::string *out, T v) {
  out->append(reinterpret_cast<const char *>(&v), sizeof(v));
}

/**
 * Read an integer from a record or message body.
 * @param s body
 * @param off read position, advanced on success
 * @param v receives the value
 * @return false if the body is too short
 */
template <typename T>
bool GetInt(const std::string &s, size_t *off, T *v) {
  if (s.size() < *off || s.size() - *off < sizeof(T)) return false;
  std::memcpy(v, s.data() + *off, sizeof(T));
  *off += sizeof(T);
  return true;
}

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_CHANGE_ID_H_
