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

#include <clio_ctp/introspect/system_info.h>
#include <clio_ctp/lightbeam/event_manager.h>
#include <clio_ctp/lightbeam/socket_transport.h>
#include <clio_ctp/lightbeam/transport_factory_impl.h>

#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <thread>
#include <atomic>

#include "lbm_test_deadline.h"

// These checks use assert(). CI also runs this test in Release builds,
// where NDEBUG would compile every check to nothing and the test could
// only fail by crashing. Re-including <cassert> without NDEBUG (after
// every other header, so no library code changes) keeps assert() live.
#undef NDEBUG
#include <cassert>  // NOLINT(build/include_order)

#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

using namespace ctp::lbm;

// Custom metadata class for transport tests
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

// Custom EventAction that records invocations
class RecordAction : public EventAction {
 public:
  std::atomic<int> call_count{0};
  EventInfo last_event{};

  void Run(const EventInfo& event) override {
    last_event = event;
    call_count.fetch_add(1);
  }
};

#ifndef _WIN32
void TestConstruction() {
  std::cout << "\n==== Testing EventManager Construction ====\n";

  EventManager em;
  assert(em.GetEpollFd() >= 0);
  assert(em.GetSignalFd() == -1);

  std::cout << "[EventManager Construction] Test passed!\n";
}

void TestAddEventBasic() {
  std::cout << "\n==== Testing EventManager AddEvent Basic ====\n";

  EventManager em;

  // Create a pipe
  int pipefd[2];
  int rc = pipe(pipefd);
  assert(rc == 0);

  int event_id = em.AddEvent(pipefd[0], kDefaultReadEvent);
  assert(event_id >= 0);

  // Write to pipe to trigger event
  char buf = 'x';
  ssize_t written = write(pipefd[1], &buf, 1);
  assert(written == 1);

  // Wait should return 1 (one event fired)
  int nfds = em.Wait(100000);  // 100ms timeout
  assert(nfds == 1);

  close(pipefd[0]);
  close(pipefd[1]);

  std::cout << "[EventManager AddEvent Basic] Test passed!\n";
}

void TestAddEventWithAction() {
  std::cout << "\n==== Testing EventManager AddEvent With Action ====\n";

  EventManager em;
  RecordAction action;

  int pipefd[2];
  int rc = pipe(pipefd);
  assert(rc == 0);

  int event_id = em.AddEvent(pipefd[0], kDefaultReadEvent, &action);
  assert(event_id >= 0);

  // Write to trigger
  char buf = 'y';
  ssize_t written = write(pipefd[1], &buf, 1);
  assert(written == 1);

  int nfds = em.Wait(100000);
  assert(nfds == 1);
  assert(action.call_count.load() == 1);
  assert(action.last_event.trigger_.fd_ == pipefd[0]);
  assert(action.last_event.trigger_.event_id_ == event_id);
  assert((action.last_event.events_ & kDefaultReadEvent) != 0);

  close(pipefd[0]);
  close(pipefd[1]);

  std::cout << "[EventManager AddEvent With Action] Test passed!\n";
}

void TestAddSignalEvent() {
  std::cout << "\n==== Testing EventManager AddSignalEvent ====\n";

  EventManager em;

  int event_id = em.AddSignalEvent();
  assert(event_id >= 0);
  assert(em.GetSignalFd() >= 0);

  // Signal the current thread
  pid_t pid = getpid();
  pid_t tid = static_cast<pid_t>(ctp::SystemInfo::GetTid());
  int rc = EventManager::Signal(pid, tid);
  assert(rc == 0);

  int nfds = em.Wait(100000);
  assert(nfds == 1);

  std::cout << "[EventManager AddSignalEvent] Test passed!\n";
}

void TestSignalEventWithAction() {
  std::cout << "\n==== Testing EventManager Signal Event With Action ====\n";

  EventManager em;
  RecordAction action;

  int event_id = em.AddSignalEvent(&action);
  assert(event_id >= 0);

  pid_t pid = getpid();
  pid_t tid = static_cast<pid_t>(ctp::SystemInfo::GetTid());
  int rc = EventManager::Signal(pid, tid);
  assert(rc == 0);

  int nfds = em.Wait(100000);
  assert(nfds == 1);
  assert(action.call_count.load() == 1);
  assert(action.last_event.trigger_.fd_ == em.GetSignalFd());

  std::cout << "[EventManager Signal Event With Action] Test passed!\n";
}

/**
 * Wake @p em through @p wake, then check that the wakeup is consumed: the
 * first Wait returns it, the second parks for its whole timeout. A wakeup
 * left pending keeps the manager ready and its thread spins instead of
 * parking (issue #1490: macOS drained the wrong descriptor).
 * @param em   manager with a registered signal event
 * @param wake sends one wakeup to the calling thread
 * @param what label for the log
 */
template <typename WakeFn>
void CheckWakeupConsumed(EventManager &em, WakeFn wake, const char *what) {
  for (int round = 0; round < 3; ++round) {
    int rc = wake();
    assert(rc == 0);
    (void)rc;
    int nfds = em.Wait(1000000);
    assert(nfds >= 1);
    auto start = std::chrono::steady_clock::now();
    nfds = em.Wait(50000);  // 50 ms, nothing pending
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start)
                  .count();
    std::cout << "  " << what << " round " << round << ": idle Wait returned "
              << nfds << " after " << ms << " ms\n";
    assert(nfds == 0);
    assert(ms >= 25);
    (void)ms;
  }
}

/** A consumed wakeup leaves nothing pending, for every wake path. */
void TestWakeupIsConsumed() {
  std::cout << "\n==== Testing EventManager wakeups are consumed ====\n";
  ctp::SystemInfo::EnsureMemfdDir();  // where the wake socket is bound
  EventManager em;
  int event_id = em.AddSignalEvent();
  assert(event_id >= 0);
  (void)event_id;
  pid_t pid = getpid();
  pid_t tid = static_cast<pid_t>(ctp::SystemInfo::GetTid());
  CheckWakeupConsumed(
      em, [&] { return EventManager::Signal(pid, tid); }, "Signal");
#ifdef __APPLE__
  // The cross-process path: a datagram on the thread's wake socket.
  CheckWakeupConsumed(
      em, [&] { return EventManager::SignalRemote(pid, tid); },
      "SignalRemote");
#endif
  std::cout << "[EventManager wakeups are consumed] Test passed!\n";
}

void TestWaitTimeout() {
  std::cout << "\n==== Testing EventManager Wait Timeout ====\n";

  EventManager em;

  int pipefd[2];
  int rc = pipe(pipefd);
  assert(rc == 0);

  em.AddEvent(pipefd[0], kDefaultReadEvent);

  // Don't write anything - should timeout
  auto start = std::chrono::steady_clock::now();
  int nfds = em.Wait(100000);  // 100ms
  auto end = std::chrono::steady_clock::now();

  assert(nfds == 0);

  auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
  // Should have waited at least ~50ms (allowing some slack)
  assert(elapsed_ms >= 50);

  close(pipefd[0]);
  close(pipefd[1]);

  std::cout << "[EventManager Wait Timeout] Test passed!\n";
}

void TestMultipleEvents() {
  std::cout << "\n==== Testing EventManager Multiple Events ====\n";

  EventManager em;

  int pipe1[2] = {}, pipe2[2] = {}, pipe3[2] = {};
  int rc1 = pipe(pipe1);
  int rc2 = pipe(pipe2);
  int rc3 = pipe(pipe3);
  assert(rc1 == 0);
  assert(rc2 == 0);
  assert(rc3 == 0);
  (void)rc1; (void)rc2; (void)rc3;

  em.AddEvent(pipe1[0], kDefaultReadEvent);
  em.AddEvent(pipe2[0], kDefaultReadEvent);
  em.AddEvent(pipe3[0], kDefaultReadEvent);

  // Trigger 2 out of 3 pipes
  char buf = 'a';
  (void)write(pipe1[1], &buf, 1);
  (void)write(pipe3[1], &buf, 1);

  // Give a moment for epoll to see events
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  int nfds = em.Wait(100000);
  assert(nfds == 2);

  close(pipe1[0]); close(pipe1[1]);
  close(pipe2[0]); close(pipe2[1]);
  close(pipe3[0]); close(pipe3[1]);

  std::cout << "[EventManager Multiple Events] Test passed!\n";
}
#endif  // !_WIN32

void TestSocketTransportWithEM() {
  std::cout << "\n==== Testing SocketTransport With EventManager ====\n";

  std::string addr = "127.0.0.1";
  int port = 8400;

  // The EventManager must outlive every transport registered to it:
  // ~SocketTransport calls em_->RemoveEvent(), which touches the manager's
  // fd_to_reg_ map. Declaring em first guarantees it is destroyed last.
  // (Reverse-order destruction otherwise frees em while server still holds
  // em_ -> use-after-free; benign on libstdc++ but a hard crash on libc++.)
  EventManager em;
  auto server = std::make_unique<SocketTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<SocketTransport>(
      TransportMode::kClient, addr, "tcp", port);

  // Register EventManager on server
  server->RegisterEventManager(em);

  // Client sends data
  const char* data = "event_manager_test_data";
  size_t size = strlen(data);

  TestMeta send_meta;
  send_meta.request_id = 55;
  send_meta.operation = "em_test";
  Bulk bulk = client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), size, BULK_XFER);
  send_meta.send.push_back(bulk);
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  // Wait for the event on the server. Wait() returns 0 on its own timeout,
  // which on a loaded runner is not evidence the data will never come.
  lbm_test::Deadline deadline;
  int nfds = 0;
  while (nfds < 1 && !deadline.Expired()) {
    nfds = em.Wait(500000);  // 500ms
  }
  assert(nfds >= 1);

  // Server should now be able to recv
  TestMeta recv_meta;
  while (true) {
    auto info = server->Recv(recv_meta);
    rc = info.rc;
    if (rc == 0) break;
    if (rc != EAGAIN) {
      std::cerr << "Recv failed with error: " << rc << "\n";
      assert(false);
    }
    // Re-wait on the event manager
    nfds = em.Wait(100000);
    if (deadline.Expired()) {
      std::cerr << "Recv timed out after " << lbm_test::kRecvDeadlineMs
                << " ms\n";
      assert(false);
    }
  }

  assert(recv_meta.request_id == 55);
  assert(recv_meta.operation == "em_test");
  std::string received(recv_meta.recv[0].data.ptr_,
                       recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  assert(received == data);

  server->ClearRecvHandles(recv_meta);

  std::cout << "[SocketTransport With EventManager] Test passed!\n";
}

#if CTP_ENABLE_ZMQ
#include <clio_ctp/lightbeam/zmq_transport.h>

void TestZmqTransportWithEM() {
  std::cout << "\n==== Testing ZmqTransport With EventManager ====\n";

  std::string addr = "127.0.0.1";
  int port = 8401;

  auto server = std::make_unique<ZeroMqTransport>(
      TransportMode::kServer, addr, "tcp", port);
  auto client = std::make_unique<ZeroMqTransport>(
      TransportMode::kClient, addr, "tcp", port);

  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  EventManager em;
  server->RegisterEventManager(em);

  const char* data = "zmq_em_test_data";
  size_t size = strlen(data);

  TestMeta send_meta;
  send_meta.request_id = 66;
  send_meta.operation = "zmq_em";
  Bulk bulk = client->Expose(
      ctp::ipc::FullPtr<char>(const_cast<char*>(data)), size, BULK_XFER);
  send_meta.send.push_back(bulk);
  send_meta.send_bulks = 1;

  int rc = client->Send(send_meta);
  assert(rc == 0);

  // Wait for event and recv (ZMQ FD is edge-triggered, so data may not be
  // immediately available after epoll fires — retry with short waits)
  TestMeta recv_meta;
  ClientInfo info;
  for (lbm_test::Deadline deadline; !deadline.Expired();) {
    int nfds = em.Wait(500000);
    (void)nfds;
    info = server->Recv(recv_meta);
    if (info.rc == 0) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  assert(info.rc == 0);
  assert(recv_meta.request_id == 66);
  assert(recv_meta.operation == "zmq_em");

  std::string received(recv_meta.recv[0].data.ptr_,
                       recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  assert(received == data);

  server->ClearRecvHandles(recv_meta);

  std::cout << "[ZmqTransport With EventManager] Test passed!\n";
}
#endif

int main() {
#ifndef _WIN32
  signal(SIGPIPE, SIG_IGN);  // Prevent SIGPIPE from terminating process
  TestConstruction();
  TestAddEventBasic();
  TestAddEventWithAction();
  TestAddSignalEvent();
  TestSignalEventWithAction();
  TestWakeupIsConsumed();
  TestWaitTimeout();
  TestMultipleEvents();
#endif
  TestSocketTransportWithEM();

#if CTP_ENABLE_ZMQ
  TestZmqTransportWithEM();
#else
  std::cout << "\n[Skipped] ZmqTransport With EventManager (ZMQ not enabled)\n";
#endif

  std::cout << "\nAll EventManager tests passed!" << std::endl;
  return 0;
}
