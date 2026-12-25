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
 * The protocol number: what nodes say about it, and that a message from
 * another build is read no further than its first word.
 */

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/peer_protocols.h>
#include <clio_runtime/protocol.h>
#include <clio_runtime/task_archives.h>

#include <string>
#include <vector>

#include "../simple_test.h"

using clio::run::kProtocolVersion;
using clio::run::PeerProtocols;
using clio::run::u32;
using clio::run::u64;

TEST_CASE("Protocol - a ping and a pong carry number and state",
          "[protocol]") {
  const std::string ping = "P3 1234" + PeerProtocols::Encode('p', 7, false);
  PeerProtocols::Peer peer = PeerProtocols::Decode(ping.c_str(), 'p');
  REQUIRE(peer.known);
  REQUIRE(peer.number == 7);
  REQUIRE(!peer.serving);
  const std::string pong =
      "Q3 1234 0 13" + PeerProtocols::Encode('q', 12, true) + "|1 2";
  peer = PeerProtocols::Decode(pong.c_str(), 'q');
  REQUIRE(peer.number == 12);
  REQUIRE(peer.serving);
}

TEST_CASE("Protocol - a build from before the number is told apart",
          "[protocol]") {
  // main's frames, and those of a dev build that sends our ping's text back.
  for (const char *text :
       {"Q3", "Q3 1234 p1,0 0 13|1 2", "Q3 1234 0 13|1 q1"}) {
    const PeerProtocols::Peer peer = PeerProtocols::Decode(text, 'q');
    REQUIRE(peer.number == 0);
    REQUIRE(peer.serving);  // assume the worse
  }
  REQUIRE(PeerProtocols::Decode("P3", 'p').number == 0);
}

TEST_CASE("Protocol - what is known about the nodes", "[protocol]") {
  PeerProtocols nodes(4);
  REQUIRE(!nodes.Get(1).known);
  REQUIRE(!nodes.Foreign(1));  // silent is not foreign
  REQUIRE(!nodes.Note(1, {true, false, kProtocolVersion}));
  REQUIRE(!nodes.Foreign(1));
  REQUIRE(nodes.Note(1, {true, false, kProtocolVersion + 1}));
  REQUIRE(nodes.Foreign(1));
  REQUIRE(!nodes.Note(1, {true, false, kProtocolVersion + 1}));  // no news
  REQUIRE(nodes.Note(2, {true, true, 0}));
  REQUIRE(nodes.Foreign(2));
  REQUIRE(!nodes.Note(1, {true, true, kProtocolVersion}));  // reinstalled
  REQUIRE(!nodes.Foreign(1));
  REQUIRE(!nodes.Note(9, {true, true, 0}));  // no such node
  REQUIRE(!nodes.Foreign(9));
}

TEST_CASE("Protocol - another build that serves is remembered", "[protocol]") {
  PeerProtocols nodes(4);
  REQUIRE(nodes.ForeignServing() == 0);
  nodes.Note(1, {true, true, kProtocolVersion});
  nodes.Note(3, {true, false, kProtocolVersion + 1});  // only starting
  REQUIRE(nodes.ForeignServing() == 0);
  REQUIRE(nodes.Foreign(3));
  REQUIRE_FALSE(nodes.ServesForeign(3));  // may be stood in for
  nodes.Note(3, {true, true, kProtocolVersion + 1});
  REQUIRE(nodes.ServesForeign(3));
  REQUIRE_FALSE(nodes.ServesForeign(1));
  REQUIRE(nodes.ForeignServing() == 4);  // node 3, plus one
  nodes.Note(2, {true, true, 0});  // a build from before the number
  REQUIRE(nodes.ForeignServing() == 3);
  nodes.Note(2, {true, false, kProtocolVersion});  // reinstalled, starting
  REQUIRE(nodes.ForeignServing() == 4);
  nodes.Note(3, {true, true, kProtocolVersion});
  REQUIRE(nodes.ForeignServing() == 0);
}

/** Write `save` as it goes over the wire and read it back into `load`. */
static void Send(clio::run::SaveTaskArchive *save,
                 clio::run::LoadTaskArchive *load) {
  std::vector<char> wire;
  {
    ctp::ipc::GlobalSerialize<std::vector<char>> out(wire);
    out(*save);
    out.Finalize();
  }
  ctp::ipc::GlobalDeserialize<std::vector<char>> in(wire);
  in(*load);
}

TEST_CASE("Protocol - a foreign message is read no further", "[protocol]") {
  for (const bool foreign : {false, true}) {
    clio::run::SaveTaskArchive save(clio::run::MsgType::kSerializeIn);
    save.sender_node_ = 5;
    save.sender_inc_ = 77;
    if (foreign) save.protocol_mark_ += 1;
    clio::run::LoadTaskArchive load;
    Send(&save, &load);
    REQUIRE(load.ForeignProtocol() == foreign);
    REQUIRE(clio::run::ProtocolOf(load.protocol_mark_) ==
            kProtocolVersion + (foreign ? 1 : 0));
    REQUIRE(load.sender_node_ == (foreign ? 0 : 5));
    REQUIRE(load.sender_inc_ == (foreign ? 0 : 77));
  }
  REQUIRE(clio::run::ProtocolOf(3) == 0);  // a list's length: an older build
}

SIMPLE_TEST_MAIN()
