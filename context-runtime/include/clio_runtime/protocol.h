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

#ifndef CLIO_RUNTIME_PROTOCOL_H_
#define CLIO_RUNTIME_PROTOCOL_H_

#include <cstdlib>

#include "clio_runtime/types.h"

namespace clio::run {

/**
 * The protocol number: what one build must agree on with another to talk to
 * it. It covers the messages between runtimes, those between a client and its
 * runtime, every task struct, and everything clients read or write in shared
 * memory.
 *
 * RAISE IT BY ONE with every change to any of these, also when a field is
 * only added, moved or given another meaning: the reader takes the bytes for
 * what its own build says they are. CI/check_protocol.py fails when a layout
 * changed and the number did not, or when two branches took the same number
 * for different layouts; it says what to do.
 *
 * What must never change, so that every later build can still say who it is:
 * the first two values of a message (the number and a client's port), the
 * number in pings and pongs, and the second line of the pid record.
 *
 * What a build on another number does: a node that is starting stops, two
 * nodes that both serve refuse each other's messages and their clients' file
 * operations (hash_fs), and a client does not attach (see PeerProtocols).
 */
inline constexpr u32 kProtocolVersion = 1;

/** The other half of a message's first word: "CLIO". A build from before the
 *  number reads the word as a list's length, finds it larger than the message
 *  and drops the message. */
inline constexpr u64 kProtocolMagic = 0x434C494Full;

/** @return the number this process is on: kProtocolVersion, or in a test what
 *          CLIO_TEST_PROTOCOL_VERSION says */
inline u32 OwnProtocol() {
  static const u32 number = [] {
    const char *test = std::getenv("CLIO_TEST_PROTOCOL_VERSION");
    return test != nullptr ? static_cast<u32>(std::atoi(test))
                           : kProtocolVersion;
  }();
  return number;
}

/** @return the first word of every message this process sends */
inline u64 ProtocolMark() { return kProtocolMagic << 32 | OwnProtocol(); }

/**
 * @param mark the first word of a message that arrived
 * @return the sender's protocol number, 0 for a build from before it
 */
inline constexpr u32 ProtocolOf(u64 mark) {
  return mark >> 32 == kProtocolMagic ? static_cast<u32>(mark) : 0;
}

}  // namespace clio::run

#endif  // CLIO_RUNTIME_PROTOCOL_H_
