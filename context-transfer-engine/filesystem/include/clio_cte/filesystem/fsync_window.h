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
 * @file fsync_window.h
 * The fsync decision for a file's unsynced-write window (issues #1133,
 * #1494, #1498), kept free of any runtime state so it can be tested alone.
 *
 * With replication_factor 1 the bytes a node holds between two fsyncs (RAM
 * tier, write-back cache) die with it, and failover makes the next SyncTag
 * succeed on the survivors. A file's window opens at its first write after
 * an fsync; fsync must fail with EIO when a peer that may have accepted
 * some of those bytes died since.
 *
 * Every time compared here is on the CLIENT's steady clock. The runtimes
 * report the latest peer death as an AGE (SyncTagTask::liveness_age_ns_,
 * measured on their own clock), which the client places back from the
 * reply's receive time. No other node's clock enters the comparison, so
 * clock skew between nodes can neither hide a death inside the window
 * (missed loss) nor push one that happened before it into it (false EIO).
 * Reply transit can only make the death look later: the rule leans to EIO.
 */

#ifndef CLIO_CTE_FILESYSTEM_FSYNC_WINDOW_H_
#define CLIO_CTE_FILESYSTEM_FSYNC_WINDOW_H_

#include <cstdint>

namespace clio::cte::filesystem {

/** SyncTagTask::liveness_age_ns_ when no peer has ever been declared dead */
constexpr std::uint64_t kNoLivenessAge = ~0ull;

/**
 * Place a runtime-reported peer death on this node's steady clock.
 * @param age_ns how long before it answered the runtime last heard from its
 *        latest declared-dead peer, on the runtime's own clock (the min over
 *        the broadcast's containers); kNoLivenessAge when none died
 * @param recv_steady_ns this node's steady clock when the reply arrived
 * @return the death on this node's steady clock (>= 1), or 0 for none
 */
inline std::uint64_t LivenessAgeToLocalNs(std::uint64_t age_ns,
                                          std::uint64_t recv_steady_ns) {
  if (age_ns == kNoLivenessAge) return 0;
  return recv_steady_ns > age_ns ? recv_steady_ns - age_ns : 1;
}

/**
 * Decide whether an fsync must report EIO for its file's unsynced window.
 * @param unsynced the file had writes since its last fsync
 * @param lost_node the sync still met a node that is down and not yet
 *        declared dead (its bytes are unaccounted for)
 * @param opened_ns when the window opened, on this node's steady clock
 * @param death_ns the latest peer death (LivenessAgeToLocalNs), 0 for none
 * @return true when bytes of the window may have died with a node
 */
inline bool UnsyncedWindowLost(bool unsynced, bool lost_node,
                               std::uint64_t opened_ns,
                               std::uint64_t death_ns) {
  if (!unsynced) return false;
  if (lost_node) return true;
  return death_ns != 0 && death_ns >= opened_ns;
}

}  // namespace clio::cte::filesystem

#endif  // CLIO_CTE_FILESYSTEM_FSYNC_WINDOW_H_
