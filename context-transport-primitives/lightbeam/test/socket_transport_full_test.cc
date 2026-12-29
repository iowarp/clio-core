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

#include <clio_ctp/lightbeam/socket_transport.h>
#include <clio_ctp/lightbeam/transport_factory_impl.h>

#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "lbm_test_deadline.h"

// These checks use assert(). CI also runs this test in Release builds,
// where NDEBUG would compile every check to nothing and the test could
// only fail by crashing. Re-including <cassert> without NDEBUG (after
// every other header, so no library code changes) keeps assert() live.
#undef NDEBUG
#include <cassert>  // NOLINT(build/include_order)


using namespace ctp::lbm;

class TestMeta : public LbmMeta<> {
 public:
  int request_id = 0;
  std::string operation;

  template <typename Ar>
  void serialize(Ar& ar) {
    LbmMeta<>::serialize(ar);
    ar(request_id, operation);
  }
};

// Helper: recv with retry loop
template <typename MetaT>
ClientInfo RecvWithRetry(Transport* server, MetaT& meta,
                         int max_ms = lbm_test::kRecvDeadlineMs) {
  lbm_test::Deadline deadline(max_ms);
  while (true) {
    auto info = server->Recv(meta);
    if (info.rc == 0) return info;
    if (info.rc != EAGAIN) return info;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (deadline.Expired()) {
      std::cerr << "RecvWithRetry timed out\n";
      return info;
    }
  }
}

void TestTcpBasic() {
  std::cout << "\n==== Testing Socket TCP Basic ====\n";

  std::string addr = "127.0.0.1";
  int port = 9100;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  const char* data1 = "Hello, Socket World!";
  const char* data2 = "Testing Socket Transport";
  size_t size1 = strlen(data1);
  size_t size2 = strlen(data2);

  TestMeta send_meta;
  send_meta.request_id = 42;
  send_meta.operation = "tcp_test";
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data1)), size1, BULK_XFER));
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data2)), size2, BULK_XFER));
  send_meta.send_bulks = 2;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  TestMeta recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.request_id == 42);
  assert(recv_meta.operation == "tcp_test");

  std::string received1(recv_meta.recv[0].data.ptr_,
                         recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  std::string received2(recv_meta.recv[1].data.ptr_,
                         recv_meta.recv[1].data.ptr_ + recv_meta.recv[1].size);
  assert(received1 == data1);
  assert(received2 == data2);

  server->ClearRecvHandles(recv_meta);
  std::cout << "[Socket TCP Basic] Test passed!\n";
}

/**
 * Clients that all have messages waiting are served in turn. One with a long
 * queue used to be received to its end before the others' first message.
 */
void TestClientsTakeTurns() {
  std::cout << "\n==== Testing Socket Clients Take Turns ====\n";
  constexpr int kClients = 3, kEach = 10;
  const std::string addr = "127.0.0.1";
  SocketTransport server(TransportMode::kServer, addr, "tcp", 9130);
  std::vector<std::unique_ptr<SocketTransport>> clients;
  for (int c = 0; c < kClients; ++c) {
    clients.push_back(std::make_unique<SocketTransport>(
        TransportMode::kClient, addr, "tcp", 9130));
    for (int i = 0; i < kEach; ++i) {
      TestMeta m;
      m.request_id = c;
      m.operation = "turn";
      m.send_bulks = 0;
      if (clients.back()->Send(m) != 0) std::abort();
    }
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  int got[kClients] = {0, 0, 0};
  for (int n = 1; n <= kClients * kEach; ++n) {
    TestMeta m;
    auto info = RecvWithRetry(&server, m);
    if (info.rc != 0) std::abort();
    ++got[m.request_id];
    const auto ends = std::minmax_element(got, got + kClients);
    // Accepting the clients may take the first few calls.
    if (*ends.second - *ends.first > 3) {
      std::cerr << "one client was served " << *ends.second
                << " times, another " << *ends.first << "\n";
      std::abort();
    }
  }
  std::cout << "[Socket Clients Take Turns] Test passed!\n";
}

/**
 * A message whose length, metadata and payload arrive apart is received
 * whole. The connection used to be dropped when the length came alone.
 */
void TestFrameInPieces() {
  std::cout << "\n==== Testing Socket Frame In Pieces ====\n";
  const std::string addr = "127.0.0.1";
  std::string payload(5000, 'p');

  // Take the bytes of a real message off a plain socket.
  sock::socket_t lfd = sock::Listen(addr, 9128, "tcp");
  assert(lfd != sock::kInvalidSocket);
  std::vector<char> frame;
  {
    SocketTransport client(TransportMode::kClient, addr, "tcp", 9128);
    sock::socket_t in = sock::Accept(lfd);
    assert(in != sock::kInvalidSocket);
    TestMeta m;
    m.request_id = 7;
    m.operation = "pieces";
    m.send.push_back(client.Expose(ctp::ipc::FullPtr<char>(payload.data()),
                                   payload.size(), BULK_XFER));
    m.send_bulks = 1;
    assert(client.Send(m) == 0);
    uint32_t net_len = 0;
    assert(sock::RecvExact(in, reinterpret_cast<char *>(&net_len), 4) == 0);
    const size_t rest = sock::NetToHost32(net_len) + payload.size();
    frame.resize(4 + rest);
    std::memcpy(frame.data(), &net_len, 4);
    assert(sock::RecvExact(in, frame.data() + 4, rest) == 0);
    sock::Close(in);
  }
  sock::Close(lfd);

  // Send them on in pieces: length, metadata, two halves of the payload.
  SocketTransport server(TransportMode::kServer, addr, "tcp", 9129);
  sock::socket_t out = sock::Connect(addr, 9129, "tcp");
  assert(out != sock::kInvalidSocket);
  std::thread sender([&] {
    const size_t meta_end = frame.size() - payload.size();
    const size_t cuts[] = {0, 4, meta_end, meta_end + 2500, frame.size()};
    for (int i = 0; i < 4; ++i) {
      sock::IoBuffer b;
      b.base = frame.data() + cuts[i];
      b.len = cuts[i + 1] - cuts[i];
      assert(sock::SendV(out, &b, 1) == static_cast<ssize_t>(b.len));
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });
  // The new connection ends a wait at once.
  assert(server.PollRecv(5000) > 0);
  TestMeta got;
  auto info = RecvWithRetry(&server, got);
  sender.join();
  assert(info.rc == 0);
  assert(got.request_id == 7 && got.operation == "pieces");
  assert(got.recv.size() == 1 && got.recv[0].size == payload.size());
  assert(std::memcmp(got.recv[0].data.ptr_, payload.data(),
                     payload.size()) == 0);
  server.ClearRecvHandles(got);
  assert(server.PollRecv(50) == 0);  // nothing to receive: waits
  sock::Close(out);
  assert(server.PollRecv(5000) > 0);  // the peer closed
  std::cout << "[Socket Frame In Pieces] Test passed!\n";
}

void TestMultipleBulks() {
  std::cout << "\n==== Testing Socket Multiple Bulks ====\n";

  std::string addr = "127.0.0.1";
  int port = 9101;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  std::vector<std::string> data_chunks = {"Chunk 1", "Chunk 2 is longer",
                                          "Chunk 3", "Final chunk 4"};

  LbmMeta<> send_meta;
  for (const auto& chunk : data_chunks) {
    send_meta.send.push_back(client->Expose(
        ctp::ipc::FullPtr<char>(const_cast<char*>(chunk.data())),
        chunk.size(), BULK_XFER));
    send_meta.send_bulks++;
  }

  int rc = client->Send(send_meta);
  assert(rc == 0);

  LbmMeta<> recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.send.size() == data_chunks.size());

  for (size_t i = 0; i < data_chunks.size(); ++i) {
    std::string received(recv_meta.recv[i].data.ptr_,
                         recv_meta.recv[i].data.ptr_ + recv_meta.recv[i].size);
    assert(received == data_chunks[i]);
  }

  server->ClearRecvHandles(recv_meta);
  std::cout << "[Socket Multiple Bulks] Test passed!\n";
}

void TestUnixDomain() {
  std::cout << "\n==== Testing Socket Unix Domain ====\n";

  std::string sock_path = "/tmp/lightbeam_full_test.sock";

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, sock_path, "ipc", 0);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, sock_path, "ipc", 0);

  const char* data = "IPC test data over Unix socket";
  size_t size = strlen(data);

  TestMeta send_meta;
  send_meta.request_id = 99;
  send_meta.operation = "ipc_test";
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), size, BULK_XFER));
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  TestMeta recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.request_id == 99);
  assert(recv_meta.operation == "ipc_test");

  std::string received(recv_meta.recv[0].data.ptr_,
                       recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  assert(received == data);

  server->ClearRecvHandles(recv_meta);
  std::cout << "[Socket Unix Domain] Test passed!\n";
}

void TestMetadataOnly() {
  std::cout << "\n==== Testing Socket Metadata Only ====\n";

  std::string addr = "127.0.0.1";
  int port = 9102;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  TestMeta send_meta;
  send_meta.request_id = 7;
  send_meta.operation = "ping";
  send_meta.send_bulks = 0;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  TestMeta recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.request_id == 7);
  assert(recv_meta.operation == "ping");
  assert(recv_meta.send.empty());

  std::cout << "[Socket Metadata Only] Test passed!\n";
}

void TestBulkExpose() {
  std::cout << "\n==== Testing Socket BULK_EXPOSE ====\n";

  std::string addr = "127.0.0.1";
  int port = 9103;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  const char* data = "expose_only_data";
  size_t size = strlen(data);

  LbmMeta<> send_meta;
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), size, BULK_EXPOSE));
  send_meta.send_bulks = 0;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  LbmMeta<> recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.recv.size() == 1);
  // BULK_EXPOSE: no data transferred, pointer should be null
  assert(recv_meta.recv[0].data.IsNull());
  assert(recv_meta.recv[0].size == size);

  std::cout << "[Socket BULK_EXPOSE] Test passed!\n";
}

void TestLargeTransfer() {
  std::cout << "\n==== Testing Socket Large Transfer (1MB) ====\n";

  std::string addr = "127.0.0.1";
  int port = 9104;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  size_t large_size = 1024 * 1024;
  std::vector<char> large_data(large_size);
  for (size_t i = 0; i < large_size; ++i) {
    large_data[i] = static_cast<char>('A' + (i % 26));
  }

  LbmMeta<> send_meta;
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(large_data.data()), large_size, BULK_XFER));
  send_meta.send_bulks = 1;

  // Send in thread to avoid TCP buffer deadlock with large data
  int send_rc = -1;
  std::thread sender([&]() {
    send_rc = client->Send(send_meta);
  });

  LbmMeta<> recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.recv.size() == 1);
  assert(recv_meta.recv[0].size == large_size);

  sender.join();
  assert(send_rc == 0);

  int mismatches = 0;
  for (size_t i = 0; i < large_size; ++i) {
    if (recv_meta.recv[0].data.ptr_[i] != large_data[i]) {
      mismatches++;
    }
  }
  assert(mismatches == 0);

  server->ClearRecvHandles(recv_meta);
  std::cout << "[Socket Large Transfer] Test passed! (" << large_size << " bytes)\n";
}

void TestGetAddress() {
  std::cout << "\n==== Testing Socket GetAddress ====\n";

  std::string addr = "127.0.0.1";
  int port = 9105;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);

  assert(server->GetAddress() == "127.0.0.1");

  std::cout << "[Socket GetAddress] Test passed!\n";
}

void TestClearRecvHandles() {
  std::cout << "\n==== Testing Socket ClearRecvHandles ====\n";

  std::string addr = "127.0.0.1";
  int port = 9107;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  const char* data = "clear_handles_test";
  size_t size = strlen(data);

  LbmMeta<> send_meta;
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), size, BULK_XFER));
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  LbmMeta<> recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);

  // After recv, data pointer should be non-null (malloc'd buffer)
  assert(recv_meta.recv[0].data.ptr_ != nullptr);

  // Clear handles should free the buffers
  server->ClearRecvHandles(recv_meta);
  assert(recv_meta.recv[0].data.ptr_ == nullptr);

  std::cout << "[Socket ClearRecvHandles] Test passed!\n";
}

void TestBidirectional() {
  std::cout << "\n==== Testing Socket Bidirectional ====\n";

  std::string addr = "127.0.0.1";
  int port = 9108;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Client -> Server
  const char* request_data = "client_request";
  TestMeta send_meta;
  send_meta.request_id = 1;
  send_meta.operation = "request";
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(request_data)),
      strlen(request_data), BULK_XFER));
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  TestMeta recv_meta;
  auto info = RecvWithRetry(server.get(), recv_meta);
  assert(info.rc == 0);
  assert(recv_meta.request_id == 1);
  assert(info.fd_ >= 0);

  std::string received(recv_meta.recv[0].data.ptr_,
                       recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  assert(received == request_data);
  server->ClearRecvHandles(recv_meta);

  // Server -> Client (using client_info_.fd_)
  const char* response_data = "server_response";
  TestMeta resp_meta;
  resp_meta.request_id = 2;
  resp_meta.operation = "response";
  resp_meta.client_info_.fd_ = info.fd_;
  resp_meta.send.push_back(server->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(response_data)),
      strlen(response_data), BULK_XFER));
  resp_meta.send_bulks = 1;

  rc = server->Send(resp_meta);
  assert(rc == 0);

  // Client receives
  TestMeta client_recv;
  auto client_info = RecvWithRetry(client.get(), client_recv);
  assert(client_info.rc == 0);
  assert(client_recv.request_id == 2);
  assert(client_recv.operation == "response");

  std::string resp_received(client_recv.recv[0].data.ptr_,
                            client_recv.recv[0].data.ptr_ + client_recv.recv[0].size);
  assert(resp_received == response_data);
  client->ClearRecvHandles(client_recv);

  std::cout << "[Socket Bidirectional] Test passed!\n";
}

void TestMultiClient() {
  std::cout << "\n==== Testing Socket Multi-Client ====\n";

  std::string addr = "127.0.0.1";
  int port = 9109;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);

  // Create 3 clients
  auto client1 = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);
  auto client2 = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);
  auto client3 = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Each client sends with different request_id
  for (int i = 1; i <= 3; ++i) {
    SocketTransport* client = nullptr;
    if (i == 1) client = client1.get();
    else if (i == 2) client = client2.get();
    else client = client3.get();

    std::string payload = "client_" + std::to_string(i);
    TestMeta send_meta;
    send_meta.request_id = i;
    send_meta.operation = "multi";
    send_meta.send.push_back(client->Expose(
        ctp::ipc::FullPtr<char>(const_cast<char*>(payload.data())),
        payload.size(), BULK_XFER));
    send_meta.send_bulks = 1;
    int rc = client->Send(send_meta);
    assert(rc == 0);
  }

  // Server receives all 3
  std::vector<int> received_fds;
  for (int i = 0; i < 3; ++i) {
    TestMeta recv_meta;
    auto info = RecvWithRetry(server.get(), recv_meta);
    assert(info.rc == 0);
    assert(info.fd_ >= 0);
    received_fds.push_back(info.fd_);
    server->ClearRecvHandles(recv_meta);
  }

  // All 3 should have distinct fds
  assert(received_fds.size() == 3);
  for (size_t i = 0; i < received_fds.size(); ++i) {
    for (size_t j = i + 1; j < received_fds.size(); ++j) {
      assert(received_fds[i] != received_fds[j]);
    }
  }

  std::cout << "[Socket Multi-Client] Test passed!\n";
}

void TestMultiClientWithEM() {
  std::cout << "\n==== Testing Socket Multi-Client With EventManager ====\n";

  std::string addr = "127.0.0.1";
  int port = 9110;

  // em must outlive every transport registered to it: ~SocketTransport
  // calls em_->RemoveEvent(), touching the manager's fd_to_reg_ map. Declare
  // it first so reverse-order destruction tears the server down before em.
  // (Otherwise the server's dtor dereferences a freed EventManager -- benign
  // on libstdc++ but a hard crash on libc++/macOS.)
  EventManager em;
  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);

  server->RegisterEventManager(em);

  auto client1 = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);
  auto client2 = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Give server time to accept
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Send from both clients
  for (int i = 1; i <= 2; ++i) {
    SocketTransport* client = (i == 1) ? client1.get() : client2.get();
    std::string payload = "em_client_" + std::to_string(i);
    TestMeta send_meta;
    send_meta.request_id = i;
    send_meta.operation = "em_multi";
    send_meta.send.push_back(client->Expose(
        ctp::ipc::FullPtr<char>(const_cast<char*>(payload.data())),
        payload.size(), BULK_XFER));
    send_meta.send_bulks = 1;
    int rc = client->Send(send_meta);
    assert(rc == 0);
  }

  // Server receives using EventManager-driven loop
  int received_count = 0;
  lbm_test::Deadline deadline;
  while (received_count < 2 && !deadline.Expired()) {
    int nfds = em.Wait(100000);  // 100ms
    if (nfds <= 0) continue;

    TestMeta recv_meta;
    auto info = server->Recv(recv_meta);
    if (info.rc == 0) {
      received_count++;
      server->ClearRecvHandles(recv_meta);
    }
  }
  assert(received_count == 2);

  std::cout << "[Socket Multi-Client With EventManager] Test passed!\n";
}

void TestFactoryTcp() {
  std::cout << "\n==== Testing Socket TransportFactory TCP ====\n";

  auto server = TransportFactory::Get(
      "127.0.0.1", TransportType::kSocket, TransportMode::kServer, "tcp", 9111);
  auto client = TransportFactory::Get(
      "127.0.0.1", TransportType::kSocket, TransportMode::kClient, "tcp", 9111);
  assert(server != nullptr);
  assert(client != nullptr);
  assert(server->IsServer());
  assert(client->IsClient());

  std::cout << "[Socket TransportFactory TCP] Test passed!\n";
}

void TestFactoryIpc() {
  std::cout << "\n==== Testing Socket TransportFactory IPC ====\n";

  std::string sock_path = "/tmp/lightbeam_factory_ipc.sock";
  auto server = TransportFactory::Get(
      sock_path, TransportType::kSocket, TransportMode::kServer, "ipc", 0);
  auto client = TransportFactory::Get(
      sock_path, TransportType::kSocket, TransportMode::kClient, "ipc", 0);
  assert(server != nullptr);
  assert(client != nullptr);

  std::cout << "[Socket TransportFactory IPC] Test passed!\n";
}

void TestFactoryDefault() {
  std::cout << "\n==== Testing Socket TransportFactory Default ====\n";

  // Empty protocol and port=0 should use defaults: "tcp", 8193
  auto server = TransportFactory::Get(
      "127.0.0.1", TransportType::kSocket, TransportMode::kServer);
  assert(server != nullptr);
  assert(server->GetAddress() == "127.0.0.1");

  std::cout << "[Socket TransportFactory Default] Test passed!\n";
}

void TestFactoryWithDomain() {
  std::cout << "\n==== Testing Socket TransportFactory With Domain ====\n";

  auto server = TransportFactory::Get(
      "127.0.0.1", TransportType::kSocket, TransportMode::kServer,
      "tcp", 9113, "test_domain");
  assert(server != nullptr);
  assert(server->GetAddress() == "127.0.0.1");

  std::cout << "[Socket TransportFactory With Domain] Test passed!\n";
}

void TestIsServerIsClient() {
  std::cout << "\n==== Testing Socket IsServer/IsClient ====\n";

  std::string addr = "127.0.0.1";

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", 9114);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", 9114);

  assert(server->IsServer());
  assert(!server->IsClient());
  assert(client->IsClient());
  assert(!client->IsServer());

  std::cout << "[Socket IsServer/IsClient] Test passed!\n";
}

void TestAcceptNewClient() {
  std::cout << "\n==== Testing Socket AcceptNewClient ====\n";

  std::string addr = "127.0.0.1";
  int port = 9120;

  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);

  // Connect a client
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Client sends data
  const char* data = "accept_test";
  TestMeta send_meta;
  send_meta.request_id = 77;
  send_meta.operation = "accept";
  send_meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), strlen(data), BULK_XFER));
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  // First Recv triggers accept internally
  TestMeta recv_meta;
  lbm_test::Deadline deadline;
  ClientInfo info;
  while (true) {
    info = server->Recv(recv_meta);
    if (info.rc == 0) break;
    if (info.rc != EAGAIN) {
      std::cerr << "Recv failed: " << info.rc << "\n";
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (deadline.Expired()) {
      std::cerr << "Recv timed out after " << lbm_test::kRecvDeadlineMs
                << " ms\n";
      break;
    }
  }
  assert(info.rc == 0);
  assert(recv_meta.request_id == 77);
  // The fd should be a valid accepted client fd
  assert(info.fd_ >= 0);

  server->ClearRecvHandles(recv_meta);
  std::cout << "[Socket AcceptNewClient] Test passed!\n";
}

/**
 * A client that disconnects is dropped once, however often its descriptor was
 * reported ready. The number goes to the next socket the process opens, which
 * a left-over event must not close (#1706).
 */
void TestDroppedClientLeavesNothing() {
  std::cout << "\n==== Testing Socket Dropped Client ====\n";
  EventManager em;
  SocketTransport server(TransportMode::kServer, "127.0.0.1", "tcp", 9112);
  server.RegisterEventManager(em);
  auto client = std::make_unique<SocketTransport>(TransportMode::kClient,
                                                  "127.0.0.1", "tcp", 9112);
  TestMeta hello;
  hello.request_id = 1;
  int rc = client->Send(hello);
  assert(rc == 0);
  TestMeta got;
  auto info = RecvWithRetry(&server, got);
  assert(info.rc == 0);

  // The end of the stream stays readable: every wait reports it once more.
  client.reset();
  for (int i = 0; i < 3; ++i) em.Wait(100000);
  auto end = RecvWithRetry(&server, got);
  assert(end.rc != 0 && end.rc != EAGAIN);
  assert(end.fd_ == info.fd_);

  // An answer to it has nowhere to go.
  TestMeta late;
  late.client_info_.fd_ = info.fd_;
  rc = server.Send(late);
  assert(rc != 0);

  // The next sockets take the number, and must survive the server's receive.
  SocketTransport other(TransportMode::kServer, "127.0.0.1", "tcp", 9113);
  SocketTransport peer(TransportMode::kClient, "127.0.0.1", "tcp", 9113);
  for (int i = 0; i < 5; ++i) {
    auto idle = server.Recv(got);
    assert(idle.rc == EAGAIN);
  }
  hello.request_id = 2;
  rc = peer.Send(hello);
  assert(rc == 0);
  info = RecvWithRetry(&other, got);
  assert(info.rc == 0 && got.request_id == 2);
  std::cout << "[Socket Dropped Client] Test passed!\n";
}

/** Send one small message whose only bulk is `data`; returns Send's rc. */
static int SendSmall(SocketTransport* client, int id, const char* data) {
  TestMeta meta;
  meta.request_id = id;
  meta.operation = "redial";
  meta.send.push_back(client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), strlen(data),
      BULK_XFER));
  meta.send_bulks = 1;
  return client->Send(meta);
}

/** Receive until a whole message arrives (failed partial ones are skipped,
 *  as the runtime's net worker does); returns its request_id or -1. */
static int RecvNextId(SocketTransport* server) {
  lbm_test::Deadline deadline;
  while (!deadline.Expired()) {
    TestMeta meta;
    auto info = server->Recv(meta);
    if (info.rc == 0) {
      int id = meta.request_id;
      server->ClearRecvHandles(meta);
      return id;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return -1;
}

void TestRedialAfterServerRestart() {
  std::cout << "\n==== Testing Socket client redial after server restart ====\n";
  std::string addr = "127.0.0.1";
  int port = 9121;
  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);
  assert(SendSmall(client.get(), 1, "before") == 0);
  assert(RecvNextId(server.get()) == 1);

  // The server goes away: a send while it is down fails instead of being
  // written into a dead connection.
  server.reset();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  assert(SendSmall(client.get(), 2, "while down") != 0);

  // It comes back on the same port: the same client object reaches it.
  server = std::make_unique<SocketTransport>(TransportMode::kServer, addr,
                                             "tcp", port);
  assert(SendSmall(client.get(), 3, "after") == 0);
  assert(RecvNextId(server.get()) == 3);
  std::cout << "[Socket client redial after server restart] Test passed!\n";
}

void TestAbandonedSendDoesNotDesync() {
  std::cout << "\n==== Testing Socket abandoned send does not desync ====\n";
  std::string addr = "127.0.0.1";
  int port = 9122;
  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Nobody reads, so messages far larger than the socket buffers cannot all
  // be written in full; a send gives up part way through. Not always the
  // first one: Winsock takes a whole buffer in one non-blocking send while
  // the socket has any room, and only refuses the next.
  constexpr int kBigId = 10;
  constexpr int kNextId = 11;
  std::vector<char> big(256u << 20, 'x');
  int big_rc = 0;
  for (int i = 0; i < 4 && big_rc == 0; ++i) {
    TestMeta meta;
    meta.request_id = kBigId;
    meta.operation = "big";
    meta.send.push_back(client->Expose(ctp::ipc::FullPtr<char>(big.data()),
                                       big.size(), BULK_XFER));
    meta.send_bulks = 1;
    big_rc = client->Send(meta);
  }
  assert(big_rc != 0);

  // The next message goes out on a fresh connection, and the receiver gets
  // it whole: never the tail of the abandoned one read as a new frame. Big
  // messages that were taken whole may arrive before it.
  assert(SendSmall(client.get(), kNextId, "next") == 0);
  int id = RecvNextId(server.get());
  while (id == kBigId) id = RecvNextId(server.get());
  assert(id == kNextId);
  std::cout << "[Socket abandoned send does not desync] Test passed!\n";
}

int main() {
  TestTcpBasic();
  TestFrameInPieces();
  TestClientsTakeTurns();
  TestMultipleBulks();
#ifndef _WIN32
  TestUnixDomain();
#else
  std::cout << "\n[Skipped] Unix Domain (not supported on Windows)\n";
#endif
  TestMetadataOnly();
  TestBulkExpose();
  TestLargeTransfer();
  TestGetAddress();
  TestClearRecvHandles();
  TestBidirectional();
  TestMultiClient();
  TestMultiClientWithEM();
  TestDroppedClientLeavesNothing();
  TestFactoryTcp();
#ifndef _WIN32
  TestFactoryIpc();
#else
  std::cout << "\n[Skipped] Factory IPC (not supported on Windows)\n";
#endif
  TestFactoryDefault();
  TestFactoryWithDomain();
  TestIsServerIsClient();
  TestAcceptNewClient();
  TestRedialAfterServerRestart();
  TestAbandonedSendDoesNotDesync();

  std::cout << "\nAll socket transport full tests passed!" << std::endl;
  return 0;
}
