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
 * Client Retry Tests
 *
 * Tests client task retry on server restart and client death handling
 * across all three IPC transport modes (TCP, IPC, SHM).
 */

#include "../simple_test.h"
#include "../runtime_server.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/ipc_manager.h"

#include <clio_runtime/bdev/bdev_client.h>
#include <clio_runtime/bdev/bdev_tasks.h>

using namespace clio::run;

// The runtime server runs out-of-process via clio::run::test::RuntimeServer
// (clio_run start). The previous fork()+execl("/proc/self/exe", "--server-mode")
// approach was Linux-only: macOS has no /proc/self/exe, so execl failed and the
// server never started. clio_run is portable. The client-death test still
// fork()s a client (client mode does not dlopen, so it is macOS-safe).

// ============================================================================
// Helper: Server Restart test logic parameterized by IPC mode
// ============================================================================

void TestServerRestart(const std::string &mode) {
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", "30", 1);

  // 1. Start first server, wait for ready
  clio::run::test::RuntimeServer server1;
  REQUIRE(server1.Start());
  REQUIRE(server1.WaitForReady());

  // 2. Client connects
  setenv("CLIO_IPC_MODE", mode.c_str(), 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);
  REQUIRE(CLIO_IPC != nullptr);
  REQUIRE(CLIO_IPC->IsInitialized());

  // 3. Baseline task: submit + complete a bdev Create
  {
    clio::run::PoolId pool_id1(8000, 0);
    clio::run::bdev::Client client1(pool_id1);
    std::string pool_name1 = "retry_baseline_" + mode;
    auto task = client1.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), pool_name1, pool_id1,
        clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);
    task.Wait();
    REQUIRE(task->return_code_ == 0);
    INFO("Baseline task completed for mode " + mode);
  }

  // 4-5. Stop the server (simulating loss) and let the OS reclaim the port
  server1.Stop();
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  INFO("Server stopped and resources cleaned");

  // 6. Start a new server, wait for ready
  clio::run::test::RuntimeServer server2;
  REQUIRE(server2.Start());
  REQUIRE(server2.WaitForReady(40000));  // More time for restart scenario
  INFO("New server started");

  // 7. ReconnectToOriginalHost to re-attach to new server
  bool reconnected = CLIO_IPC->ReconnectToOriginalHost();
  REQUIRE(reconnected);
  INFO("ReconnectToOriginalHost succeeded for mode " + mode);

  // 8. Submit a second task with different pool name/ID
  {
    clio::run::PoolId pool_id2(8001, 0);
    clio::run::bdev::Client client2(pool_id2);
    std::string pool_name2 = "retry_after_restart_" + mode;
    auto task = client2.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), pool_name2, pool_id2,
        clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);
    task.Wait();
    REQUIRE(task->return_code_ == 0);
    INFO("Post-restart task completed for mode " + mode);
  }
  // server2 stopped by RuntimeServer destructor (RAII)
}

// ============================================================================
// Helper: Client Death test logic parameterized by IPC mode
// ============================================================================

void TestClientDeath(const std::string &mode) {
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", "30", 1);

  // 1. Start server, wait for ready
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  // 2. Fork a client child that submits a task then dies immediately
  pid_t client_child = fork();
  if (client_child == 0) {
    // Child process: connect as client, submit task, exit immediately
    setenv("CLIO_IPC_MODE", mode.c_str(), 1);
    setenv("CLIO_WITH_RUNTIME", "0", 1);
    bool success = CLIO_INIT(RuntimeMode::kClient, false);
    if (!success) {
      _exit(1);
    }

    // Submit a task (no Wait) — response goes to dead process
    clio::run::PoolId pool_id(8100, 0);
    clio::run::bdev::Client client(pool_id);
    std::string pool_name = "client_death_child_" + mode;
    client.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), pool_name, pool_id,
        clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);

    // Exit immediately — response will arrive at dead process
    _exit(0);
  }

  // 3. Parent waits for client child to exit
  REQUIRE(client_child > 0);
  int child_status;
  waitpid(client_child, &child_status, 0);
  REQUIRE(WIFEXITED(child_status));
  REQUIRE(WEXITSTATUS(child_status) == 0);
  INFO("Client child exited");

  // Give server time to process the orphan task
  std::this_thread::sleep_for(std::chrono::seconds(2));

  // 4. Parent connects as a new client (CLIO_INIT static guard is clean
  //    because the child called it in a forked process)
  setenv("CLIO_IPC_MODE", mode.c_str(), 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);
  REQUIRE(CLIO_IPC != nullptr);
  REQUIRE(CLIO_IPC->IsInitialized());

  // 5. Submit + complete parent's own task
  {
    clio::run::PoolId pool_id(8101, 0);
    clio::run::bdev::Client client(pool_id);
    std::string pool_name = "client_death_parent_" + mode;
    auto task = client.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), pool_name, pool_id,
        clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);
    task.Wait();
    REQUIRE(task->return_code_ == 0);
    INFO("Parent task completed — server survived client death for mode " +
         mode);
  }
  // server stopped by RuntimeServer destructor (RAII)
}

// ============================================================================
// Helper: the runtime dies while it writes an answer
// ============================================================================

/**
 * A claimed but never written slot in this client's answer ring, as a runtime
 * killed in the middle of an answer leaves it. The claim belongs to a child
 * that stays until the end of the scope, so the ring's reader can't find out
 * by itself that the rest will never come.
 */
class HalfAnswer {
 public:
  HalfAnswer() {
    const std::string ring = "clio-" + std::to_string(getpid()) + "-shm-out";
    child_ = fork();
    if (child_ == 0) {
      ctp::lbm::ShmMpscTransport t;
      ctp::u64 id = 0;
      if (t.ClientInit(ring) && t.ClaimSlot(id)) raise(SIGSTOP);
      _exit(1);
    }
    int status = 0;
    waitpid(child_, &status, WUNTRACED);
    claimed_ = WIFSTOPPED(status);
  }
  ~HalfAnswer() {
    if (!claimed_) return;
    kill(child_, SIGKILL);
    waitpid(child_, nullptr, 0);
  }
  /** @return true when the slot is claimed */
  bool Claimed() const { return claimed_; }

 private:
  pid_t child_ = -1;
  bool claimed_ = false;
};

/**
 * Create a RAM pool, giving up after a minute.
 * @param major the pool's id
 * @return true when the pool was created in time
 */
bool CreatePoolInTime(clio::run::u32 major) {
  // Not a return code: a request nobody answered ends with -1.
  constexpr int kPending = std::numeric_limits<int>::min();
  auto rc = std::make_shared<std::atomic<int>>(kPending);
  std::thread([rc, major] {
    const clio::run::PoolId id(major, 0);
    clio::run::bdev::Client client(id);
    auto task = client.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), "mid_answer_" + std::to_string(major),
        id, clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);
    task.Wait();
    *rc = static_cast<int>(task->GetReturnCode());
  }).detach();
  for (int i = 0; i < 600 && rc->load() == kPending; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return rc->load() == 0;
}

// ============================================================================
// Server Restart Tests
// ============================================================================

/**
 * Replace the runtime while this client has nothing in flight, then use it.
 * @param half_answer the runtime dies while it writes an answer
 * @param down_ms how long no runtime is there
 */
void TestRuntimeReplaced(bool half_answer, int down_ms) {
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", "30", 1);
  clio::run::test::RuntimeServer first;
  REQUIRE(first.Start());
  REQUIRE(first.WaitForReady());
  setenv("CLIO_IPC_MODE", "SHM", 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CreatePoolInTime(8200));
  std::unique_ptr<HalfAnswer> half;
  if (half_answer) {
    half = std::make_unique<HalfAnswer>();
    REQUIRE(half->Claimed());
  }
  first.Kill();
  std::this_thread::sleep_for(std::chrono::milliseconds(down_ms));
  clio::run::test::RuntimeServer second;
  REQUIRE(second.Start());
  REQUIRE(second.WaitForReady());
  REQUIRE(CreatePoolInTime(8201));
}

TEST_CASE("ClientRetry - Idle While Runtime Replaced SHM",
          "[client_retry][shm]") {
  TestRuntimeReplaced(false, 3000);
}

TEST_CASE("ClientRetry - Runtime Replaced At Once SHM",
          "[client_retry][shm]") {
  TestRuntimeReplaced(false, 0);
}

TEST_CASE("ClientRetry - Runtime Killed In Mid-Answer SHM",
          "[client_retry][shm]") {
  TestRuntimeReplaced(true, 3000);
}

/**
 * Requests made while no runtime is there wait for the next one, also those
 * that go to an inbound ring this client never used: it can't be opened any
 * more. Several at once, since a lone request always takes the first ring.
 */
TEST_CASE("ClientRetry - Requests While Runtime Is Gone SHM",
          "[client_retry][shm]") {
  constexpr int kRequests = 4;
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", "30", 1);
  clio::run::test::RuntimeServer first;
  REQUIRE(first.Start());
  REQUIRE(first.WaitForReady());
  setenv("CLIO_IPC_MODE", "SHM", 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CreatePoolInTime(8300));
  first.Kill();
  std::atomic<int> good{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < kRequests; ++i) {
    threads.emplace_back([&good, i] {
      if (CreatePoolInTime(8301 + i)) ++good;
    });
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(3000));
  clio::run::test::RuntimeServer second;
  const bool up = second.Start() && second.WaitForReady();
  for (auto &t : threads) t.join();
  REQUIRE(up);
  REQUIRE(good.load() == kRequests);
}

/**
 * The retry limit holds for an outage, not for each request made during it: a
 * program that needs several requests hung for minutes (#1843). The next
 * runtime is used all the same.
 */
TEST_CASE("ClientRetry - One Limit Per Outage SHM", "[client_retry][shm]") {
  constexpr int kLimitSec = 15;
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", std::to_string(kLimitSec).c_str(), 1);
  clio::run::test::RuntimeServer first;
  REQUIRE(first.Start());
  REQUIRE(first.WaitForReady());
  setenv("CLIO_IPC_MODE", "SHM", 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CreatePoolInTime(8400));
  first.Kill();
  const auto seconds_since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t)
        .count();
  };
  const auto killed = std::chrono::steady_clock::now();
  REQUIRE_FALSE(CreatePoolInTime(8401));
  const double first_sec = seconds_since(killed);
  INFO("the first request failed after " << first_sec * 1000 << " ms");
  REQUIRE(first_sec >= kLimitSec - 1);
  const auto later = std::chrono::steady_clock::now();
  for (int i = 0; i < 3; ++i) REQUIRE_FALSE(CreatePoolInTime(8402 + i));
  const double later_sec = seconds_since(later);
  INFO("three more failed after " << later_sec * 1000 << " ms");
  REQUIRE(later_sec < 2 * kLimitSec);
  clio::run::test::RuntimeServer second;
  REQUIRE(second.Start());
  REQUIRE(second.WaitForReady());
  REQUIRE(CreatePoolInTime(8410));
}

TEST_CASE("ClientRetry - Server Restart TCP", "[client_retry][tcp]") {
  TestServerRestart("TCP");
}

TEST_CASE("ClientRetry - Server Restart IPC", "[client_retry][ipc]") {
  // The unix socket does not reconnect by itself: ReconnectToOriginalHost
  // connects a new one (RebuildControlTransport).
  TestServerRestart("IPC");
}

TEST_CASE("ClientRetry - Server Restart SHM", "[client_retry][shm]") {
  TestServerRestart("SHM");
}

// ============================================================================
// Paused runtime tests (#1706)
// ============================================================================

/** Threads that allocate one block after another from a RAM device. */
struct Allocators {
  static constexpr clio::run::u64 kBlock = 4096;
  clio::run::PoolId pool{8300, 0};
  std::atomic<bool> stop{false};
  std::atomic<int> running{0};
  std::atomic<clio::run::u64> done{0};
  std::atomic<clio::run::u64> failed{0};

  /**
   * Start the threads. They keep `self` alive: a hung one is left behind.
   * @param self this object
   * @param threads how many
   */
  static void Start(const std::shared_ptr<Allocators> &self, int threads) {
    self->running = threads;
    for (int i = 0; i < threads; ++i) {
      std::thread([self] {
        clio::run::bdev::Client client(self->pool);
        while (!self->stop.load()) {
          auto task = client.AsyncAllocateBlocks(
              clio::run::PoolQuery::Local(), kBlock);
          task.Wait();
          ++(task->GetReturnCode() == 0 ? self->done : self->failed);
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        --self->running;
      }).detach();
    }
  }
};

/** Connections nobody accepts, so that a paused runtime's port is full. */
class PortFlood {
 public:
  /** @param port the port on this host to fill */
  explicit PortFlood(int port) {
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_port = htons(static_cast<uint16_t>(port));
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    for (int i = 0; i < 400; ++i) {
      int fd = socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) break;
      fcntl(fd, F_SETFL, O_NONBLOCK);
      (void)connect(fd, reinterpret_cast<sockaddr *>(&to), sizeof(to));
      fds_.push_back(fd);
    }
  }
  ~PortFlood() {
    for (int fd : fds_) close(fd);
  }

 private:
  std::vector<int> fds_;
};

/**
 * Pause the runtime until this client takes it for dead, and resume it. Every
 * waiting request must be answered, and each must have run once: the space
 * the device handed out is what the clients were given.
 * @param mode the client's transport
 */
void TestRuntimePaused(const std::string &mode) {
  setenv("CLIO_CLIENT_RETRY_TIMEOUT", "120", 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());
  setenv("CLIO_IPC_MODE", mode.c_str(), 1);
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  auto load = std::make_shared<Allocators>();
  clio::run::bdev::Client client(load->pool);
  auto create = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), "paused_" + mode, load->pool,
      clio::run::bdev::BdevType::kRam, 1024ull * 1024 * 1024);
  create.Wait();
  REQUIRE(create->GetReturnCode() == 0);
  auto before = client.AsyncGetStats();
  before.Wait();

  Allocators::Start(load, 8);
  for (int pause = 0; pause < 3; ++pause) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    REQUIRE(kill(server.Pid(), SIGSTOP) == 0);
    bool noticed = false;
    {
      PortFlood tcp(10500), control(10503);
      for (int i = 0; i < 100 && !noticed; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        noticed = !CLIO_IPC->IsServerAliveCache();
      }
      // Long enough for the waits to look, and to start to reconnect.
      std::this_thread::sleep_for(std::chrono::seconds(3));
    }
    std::cout << "pause " << pause << " noticed=" << noticed << std::endl;
    REQUIRE(kill(server.Pid(), SIGCONT) == 0);
    const clio::run::u64 at_resume = load->done;
    for (int i = 0; i < 600 && load->done < at_resume + 100; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    REQUIRE(load->done >= at_resume + 100);
  }
  load->stop = true;
  for (int i = 0; i < 600 && load->running > 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  REQUIRE(load->running == 0);  // no request waits for good
  REQUIRE(load->failed == 0);
  auto after = client.AsyncGetStats();
  after.Wait();
  const clio::run::u64 used = before->remaining_size_ - after->remaining_size_;
  std::cout << "answered " << load->done << ", ran "
            << used / Allocators::kBlock << std::endl;
  REQUIRE(used == load->done * Allocators::kBlock);
}

TEST_CASE("ClientRetry - Runtime Paused SHM", "[client_retry][shm]") {
  TestRuntimePaused("SHM");
}

TEST_CASE("ClientRetry - Runtime Paused TCP", "[client_retry][tcp]") {
  TestRuntimePaused("TCP");
}

TEST_CASE("ClientRetry - Runtime Paused IPC", "[client_retry][ipc]") {
  TestRuntimePaused("IPC");
}

TEST_CASE("ClientRetry - Request Log", "[client_retry][log]") {
  using Verdict = clio::run::ClientRequestLog::Verdict;
  clio::run::ClientRequestLog log;
  auto answer = [] {
    return std::make_shared<clio::run::SaveTaskArchive>(
        clio::run::MsgType::kSerializeOut);
  };
  clio::run::ClientRequestLog::Route first, second, out;
  first.fd = 1;
  second.fd = 2;

  // A repeat of a running request is dropped, and moves its answer.
  REQUIRE(log.Admit(7, 1, false, first) == Verdict::kRun);
  REQUIRE(log.Admit(7, 1, true, second) == Verdict::kDrop);
  REQUIRE(log.Admit(8, 1, false, first) == Verdict::kRun);  // another client
  log.Answered(7, 1, answer(), &out);
  REQUIRE(out.fd == 2);
  REQUIRE(log.TakeResends().empty());

  // A repeat of an answered one gets the answer again, once per repeat.
  REQUIRE(log.Admit(7, 1, true, first) == Verdict::kDrop);
  auto resends = log.TakeResends();
  REQUIRE(resends.size() == 1);
  REQUIRE(resends[0].route.fd == 1);
  REQUIRE(log.TakeResends().empty());

  // The first copy may come after the repeat, and is dropped.
  REQUIRE(log.Admit(7, 2, true, second) == Verdict::kRun);
  REQUIRE(log.Admit(7, 2, false, first) == Verdict::kDrop);
  log.Answered(7, 2, answer(), &out);
  REQUIRE(out.fd == 2);
  REQUIRE(log.Admit(7, 2, false, first) == Verdict::kDrop);
  REQUIRE(log.TakeResends().empty());

  // An answer with data is not kept: the read runs again.
  REQUIRE(log.Admit(7, 3, false, first) == Verdict::kRun);
  auto data = answer();
  data->send.push_back(ctp::lbm::Bulk());
  log.Answered(7, 3, data, &out);
  REQUIRE(log.Admit(7, 3, true, first) == Verdict::kRun);

  // Past the limit the oldest are forgotten, and their repeats must fail.
  for (clio::run::u64 i = 0; i < clio::run::ClientRequestLog::kMaxAnswers;
       ++i) {
    REQUIRE(log.Admit(7, 10 + i, false, first) == Verdict::kRun);
    log.Answered(7, 10 + i, answer(), &out);
  }
  REQUIRE(log.Admit(7, 1, true, first) == Verdict::kForgotten);
  REQUIRE(log.Admit(8, 1, true, first) == Verdict::kDrop);  // still running
}

// ============================================================================
// Client Death Tests
// ============================================================================

TEST_CASE("ClientRetry - Client Death TCP", "[client_retry][tcp]") {
  TestClientDeath("TCP");
}

TEST_CASE("ClientRetry - Client Death IPC", "[client_retry][ipc]") {
  TestClientDeath("IPC");
}

TEST_CASE("ClientRetry - Client Death SHM", "[client_retry][shm]") {
  TestClientDeath("SHM");
}

int main(int argc, char* argv[]) {
  // The runtime server is now launched out-of-process via clio_run
  // (clio::run::test::RuntimeServer), so this binary no longer re-execs itself in a
  // "--server-mode"; it only runs tests.
  std::string filter = "";
  if (argc > 1) {
    filter = argv[1];
  }
  int rc = SimpleTest::run_all_tests(filter);
  clio::run::CLIO_RUNTIME_FINALIZE();
  return rc;
}
