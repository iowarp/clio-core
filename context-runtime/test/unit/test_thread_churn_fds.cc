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
 * Client thread churn must not leak descriptors (#1663).
 *
 * Each client thread that issues a task gets a per-thread IpcManagerTls
 * holding an EventManager (an epoll fd and a signalfd on Linux, a kqueue
 * on macOS). They used to stay open after the thread exited, so a client
 * that retired threads -- libfuse retires idle workers -- reached EMFILE
 * after a few hundred threads and lost its runtime connection. This starts
 * and joins 2000 threads, each issuing one task to an out-of-process
 * runtime (an embedded one takes a path with no per-thread state), and
 * checks the process's descriptor count stays flat. CLIO_X picks the
 * transport (ctest runs TCP and SHM).
 */

#include "../simple_test.h"
#include "../runtime_server.h"

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_runtime/admin.h"
#include "clio_runtime/admin/admin_client.h"
#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/ipc_manager.h"

using namespace clio::run;

namespace {

/** Port of this test's runtime (RESOURCE_LOCK keeps others off it). */
constexpr unsigned kPort = 10507;
/** Threads started and joined. */
constexpr int kThreads = 2000;
/** Threads alive at once. */
constexpr int kBatch = 8;
/** Descriptors the count may grow by (runtime bookkeeping, logs). */
constexpr long kSlack = 64;

/**
 * Count this process's open descriptors.
 * @return the count, or -1 where the platform has no listing
 */
long OpenFdCount() {
#if defined(__linux__) || defined(__APPLE__)
#if defined(__linux__)
  const char *dir = "/proc/self/fd";
#else
  const char *dir = "/dev/fd";
#endif
  std::error_code ec;
  long n = 0;
  for (auto it = std::filesystem::directory_iterator(dir, ec);
       !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
    ++n;
  }
  return ec ? -1 : n;
#else
  return -1;
#endif
}

/**
 * One client thread's work: a real task round trip, so its per-thread
 * state (and signal event) is created exactly as an application's is.
 * @param ok cleared when the task fails
 */
void IssueOneTask(std::atomic<bool> *ok) {
  auto t = CLIO_ADMIN->AsyncListContainers(PoolQuery::Local());
  t.Wait();
  if (t->GetReturnCode() != 0) ok->store(false);
}

/**
 * Start and join `count` threads, kBatch at a time, each issuing one task.
 * @param count threads to churn
 * @return true when every task succeeded
 */
bool Churn(int count) {
  std::atomic<bool> ok{true};
  for (int done = 0; done < count; done += kBatch) {
    std::vector<std::thread> batch;
    for (int i = 0; i < kBatch && done + i < count; ++i) {
      batch.emplace_back(IssueOneTask, &ok);
    }
    for (auto &t : batch) t.join();
  }
  return ok.load();
}

}  // namespace

TEST_CASE("client thread churn keeps the descriptor count flat",
          "[ipc][tls][fd_leak]") {
  // Hermetic: the daemon starts from an empty config of this test's own,
  // never the user's ~/.clio/clio.yaml.
  const std::filesystem::path conf =
      std::filesystem::temp_directory_path() /
      ("clio_thread_churn_" + ctp::SystemInfo::Getenv("USER") + ".yaml");
  std::ofstream(conf.string()) << "compose: []\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "15", 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort));
  REQUIRE(server.WaitForReady());
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CLIO_IPC != nullptr);
  REQUIRE(CLIO_IPC->IsInitialized());

  // Warm up: the first threads create process-wide state (connections,
  // segments) that is not per-thread.
  REQUIRE(Churn(2 * kBatch));
  const long before = OpenFdCount();
  REQUIRE(Churn(kThreads));
  const long after = OpenFdCount();
  INFO("descriptors before " << before << ", after " << kThreads
                             << " threads " << after);
  fprintf(stderr, "thread_churn: fds before %ld, after %ld threads %ld\n",
          before, kThreads, after);
#if defined(__linux__) || defined(__APPLE__)
  // A listing that fails here is itself the leak: opening the directory
  // needs a descriptor, and EMFILE leaves none.
  REQUIRE(before >= 0);
  REQUIRE(after >= 0);
  REQUIRE(after - before <= kSlack);
#endif
  server.Stop();
  std::filesystem::remove(conf);
}

SIMPLE_TEST_MAIN()
