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
#include <clio_runtime/ipc/ipc_run2run.h>
#include <clio_runtime/peer_protocols.h>
#include <clio_runtime/protocol.h>
#include <clio_runtime/task_archives.h>

#include <clio_ctp/lightbeam/socket_transport.h>
#if CTP_ENABLE_ZMQ
#include <clio_ctp/lightbeam/zmq_transport.h>
#endif

#include <cerrno>
#include <chrono>
#include <memory>
#include <set>
#include <string>
#include <thread>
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

TEST_CASE("Protocol - who may start to serve", "[protocol]") {
  using Peer = PeerProtocols::Peer;
  const std::vector<u64> ids = {0, 1, 2, 3};  // node 2 asks
  const u32 own = kProtocolVersion, wrong = kProtocolVersion + 1;
  const Peer silent{}, own_serves{true, true, own}, own_starts{true, false, own};
  const Peer bad_serves{true, true, wrong}, bad_starts{true, false, wrong};
  const Peer old_build{true, true, 0};
  struct Case {
    Peer n0, n1, n3;
    bool final;
    u64 other;  // the node that forbids it, plus one
  };
  const Case cases[] = {
      {own_serves, own_serves, own_serves, true, 0},
      {own_starts, own_starts, own_starts, true, 0},
      {own_serves, silent, own_serves, false, 0},  // may be down: wait a bit
      // A good node restarts next to a wrong one: only the wrong one stops.
      {own_serves, own_serves, bad_starts, true, 0},
      {own_serves, silent, bad_starts, false, 0},
      // Nobody serves yet: neither may start.
      {own_starts, own_starts, bad_starts, false, 4},
      {silent, silent, bad_starts, false, 4},
      // The wrong one serves already.
      {own_serves, own_serves, bad_serves, true, 4},
      {silent, silent, old_build, true, 4},
      {bad_starts, own_starts, bad_serves, true, 4},
  };
  for (const Case &c : cases) {
    PeerProtocols nodes(4);
    if (c.n0.known) nodes.Note(0, c.n0);
    if (c.n1.known) nodes.Note(1, c.n1);
    if (c.n3.known) nodes.Note(3, c.n3);
    u64 other = 99;
    REQUIRE(nodes.MayServe(ids, 2, &other) == c.final);
    REQUIRE(other == c.other);
  }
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

TEST_CASE("Protocol - no two sends share a key", "[protocol]") {
  // An answer finds its task by this key. A key used again would hand the
  // late answer to a task that had given up to another one.
  constexpr size_t kThreads = 4, kEach = 20000;
  std::vector<std::vector<size_t>> got(kThreads);
  std::vector<std::thread> threads;
  for (size_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&got, t] {
      for (size_t i = 0; i < kEach; ++i) {
        got[t].push_back(clio::run::IpcManagerRun2Run::NewSendKey());
      }
    });
  }
  for (std::thread &t : threads) t.join();
  std::set<size_t> all;
  for (const auto &keys : got) all.insert(keys.begin(), keys.end());
  REQUIRE(all.size() == kThreads * kEach);
  REQUIRE(*all.begin() != 0);
  REQUIRE(*all.rbegin() < ~size_t(0) / 2);  // the probe keys are at the top
}

TEST_CASE("Protocol - a foreign message is read no further", "[protocol]") {
  for (const bool foreign : {false, true}) {
    clio::run::SaveTaskArchive save(clio::run::MsgType::kSerializeIn);
    save.sender_node_ = 5;
    save.sender_inc_ = 77;
    save.client_port_ = 4711;
    if (foreign) save.protocol_mark_ += 1;
    clio::run::LoadTaskArchive load;
    Send(&save, &load);
    REQUIRE(load.ForeignProtocol() == foreign);
    REQUIRE(clio::run::ProtocolOf(load.protocol_mark_) ==
            kProtocolVersion + (foreign ? 1 : 0));
    REQUIRE(load.sender_node_ == (foreign ? 0 : 5));
    REQUIRE(load.sender_inc_ == (foreign ? 0 : 77));
    REQUIRE(load.client_port_ == 4711);  // where to send the reason
    REQUIRE(load.client_info_.cut_ == foreign);
  }
  REQUIRE(clio::run::ProtocolOf(3) == 0);  // a list's length: an older build
}

/**
 * Send one message with data.
 * @param client the connection
 * @param parts how many data parts it has
 * @param foreign whether it claims to come from another build
 */
template <typename TransportT>
static void SendParts(TransportT *client, int parts, bool foreign) {
  clio::run::SaveTaskArchive save(clio::run::MsgType::kSerializeIn);
  save.sender_node_ = 5;
  if (foreign) save.protocol_mark_ += 1;
  std::vector<std::string> data(parts, std::string(1000, foreign ? 'f' : 'g'));
  for (std::string &part : data) {
    save.send.push_back(client->Expose(ctp::ipc::FullPtr<char>(part.data()),
                                       part.size(), BULK_XFER));
  }
  save.send_bulks = parts;
  REQUIRE(client->Send(save) == 0);
}

/**
 * Receive the next message.
 * @param server the receiving side
 * @param load out: the message
 * @return Recv()'s code
 */
template <typename TransportT>
static int RecvNext(TransportT *server, clio::run::LoadTaskArchive *load) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (std::chrono::steady_clock::now() < end) {
    const int rc = server->Recv(*load).rc;
    if (rc != EAGAIN) return rc;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return EAGAIN;
}

/**
 * A message from another build is dropped with all its data, and what a node
 * of this build sends after it arrives whole.
 * @param server the receiving side
 * @param bad the other build's connection
 * @param good this build's connection
 * @param parts how many data parts the dropped message has
 */
template <typename TransportT>
static void CheckDropped(TransportT *server, TransportT *bad, TransportT *good,
                         int parts) {
  SendParts(bad, parts, true);
  clio::run::LoadTaskArchive dropped;
  REQUIRE(RecvNext(server, &dropped) == 0);
  REQUIRE(dropped.ForeignProtocol());
  REQUIRE(dropped.recv.size() == 0);
  for (int i = 0; i < 2; ++i) {
    SendParts(good, 2, false);
    clio::run::LoadTaskArchive load;
    REQUIRE(RecvNext(server, &load) == 0);
    REQUIRE(!load.ForeignProtocol());
    REQUIRE(load.sender_node_ == 5);
    REQUIRE(load.recv.size() == 2);
    REQUIRE(std::string(load.recv[1].data.ptr_, load.recv[1].size) ==
            std::string(1000, 'g'));
    server->ClearRecvHandles(load);
  }
}

#if CTP_ENABLE_ZMQ
TEST_CASE("Protocol - ZeroMQ: a dropped message takes no other with it",
          "[protocol]") {
  using ctp::lbm::TransportMode;
  using ctp::lbm::ZeroMqTransport;
  ZeroMqTransport server(TransportMode::kServer, "127.0.0.1", "tcp", 0);
  const int port = server.GetBoundPort();
  ZeroMqTransport bad(TransportMode::kClient, "127.0.0.1", "tcp", port);
  ZeroMqTransport good(TransportMode::kClient, "127.0.0.1", "tcp", port);
  for (int parts = 0; parts < 5; ++parts) {
    CheckDropped(&server, &bad, &good, parts);
  }
  SendParts(&bad, 1, true);
  clio::run::LoadTaskArchive dropped;
  REQUIRE(RecvNext(&server, &dropped) == 0);
  REQUIRE(dropped.client_info_.peer_ == "127.0.0.1");  // for the log
}
#endif

TEST_CASE("Protocol - socket: a dropped message ends its connection only",
          "[protocol]") {
  using ctp::lbm::SocketTransport;
  using ctp::lbm::TransportMode;
  constexpr int kPort = 18731;
  SocketTransport server(TransportMode::kServer, "127.0.0.1", "tcp", kPort);
  SocketTransport good(TransportMode::kClient, "127.0.0.1", "tcp", kPort);
  for (int parts = 0; parts < 3; ++parts) {
    SocketTransport bad(TransportMode::kClient, "127.0.0.1", "tcp", kPort);
    CheckDropped(&server, &bad, &good, parts);
  }
}

SIMPLE_TEST_MAIN()
