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
 * PeerLease: until when no peer can have declared this node dead (#1592).
 * Times are milliseconds here; the limit is 10 s, so a lease lasts 5 s.
 */

#include "clio_runtime/peer_lease.h"

#include "../simple_test.h"

using clio::run::PeerLease;
using clio::run::u64;

namespace {
constexpr u64 kLimit = 10000;
}  // namespace

TEST_CASE("PeerLease - every peer has to vouch", "[lease]") {
  PeerLease l;
  l.Reset(2, kLimit);
  REQUIRE(!l.Holds(1, l.Lapses()));
  REQUIRE(l.Renew(0, 100000, 0, kLimit));
  REQUIRE(!l.Holds(100001, l.Lapses()));
  REQUIRE(l.Renew(1, 101000, 0, kLimit));
  REQUIRE(l.Holds(104999, l.Lapses()));  // peer 0 is the older one
  REQUIRE(!l.Holds(105000, l.Lapses()));
  l.Reset(0, kLimit);
  REQUIRE(l.Holds(~0ull - 1, l.Lapses()));  // no peers
}

TEST_CASE("PeerLease - it counts from the last pong the peer had",
          "[lease]") {
  // The peer answers every ping, but this node's own pongs are lost.
  PeerLease l;
  l.Reset(1, kLimit);
  l.Renew(0, 100000, 200, kLimit);
  REQUIRE(l.Holds(104799, l.Lapses()));
  for (u64 t = 100500; t < 110000; t += 500) {
    l.Renew(0, t, t - 99800, kLimit);
  }
  REQUIRE(!l.Holds(104800, l.Lapses()));
  // One that never had a pong, or holds this node dead, vouches for nothing.
  l.Renew(0, 120000, PeerLease::kUnknown, kLimit);
  REQUIRE(!l.Holds(120001, l.Lapses()));
}

TEST_CASE("PeerLease - a pause extends nothing", "[lease]") {
  PeerLease l;
  l.Reset(1, kLimit);
  l.Renew(0, 100000, 0, kLimit);
  const u64 seen = l.Lapses();
  // Stopped for 20 s; then the pong of a ping sent before that is read.
  l.Renew(0, 100500, 0, kLimit);
  REQUIRE(!l.Holds(120500, seen));
  // The next ping is answered: the lease holds again, but what happened in
  // between is not forgotten until the caller has dealt with it.
  l.Renew(0, 120500, 0, kLimit);
  REQUIRE(!l.Holds(120600, seen));
  REQUIRE(l.Lapses() == seen + 1);
  REQUIRE(l.Holds(120600, l.Lapses()));
}

TEST_CASE("PeerLease - another limit, or none, cannot be relied on",
          "[lease]") {
  PeerLease l;
  l.Reset(1, kLimit);
  REQUIRE(!l.Renew(0, 100000, 0, kLimit / 2));
  REQUIRE(!l.Renew(0, 0, PeerLease::kUnknown, 0));  // an older build
  REQUIRE(!l.Holds(100001, l.Lapses()));
}

SIMPLE_TEST_MAIN()
