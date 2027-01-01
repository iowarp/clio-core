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
 * IPC Transport Mode Tests
 *
 * Tests that each IPC transport mode (SHM, TCP, IPC) initializes correctly
 * and that the correct transport path is active. Each test case launches the
 * runtime daemon out-of-process (clio::run::test::RuntimeServer -> clio_run start),
 * sets CLIO_IPC_MODE, connects as client, and verifies mode state.
 */

#include "../simple_test.h"
#include "../runtime_server.h"

#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <chrono>

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/ipc_manager.h"

#include <clio_runtime/bdev/bdev_client.h>
#include <clio_runtime/bdev/bdev_tasks.h>
#include <clio_runtime/fed_test/fed_test_client.h>
#include <clio_runtime/ipc/ipc_run2run.h>

using namespace clio::run;

inline clio::run::priv::vector<clio::run::bdev::Block> WrapBlock(
    const clio::run::bdev::Block& block) {
  clio::run::priv::vector<clio::run::bdev::Block> blocks(CTP_MALLOC);
  blocks.push_back(block);
  return blocks;
}

void SubmitTasksForMode(const std::string &mode_name) {
  const clio::run::u64 kRamSize = 16 * 1024 * 1024;  // 16MB pool
  const clio::run::u64 kBlockSize = 4096;             // 4KB block allocation
  const clio::run::u64 kIoSize = 1024 * 1024;         // 1MB I/O transfer size

  // --- Category 1: Create bdev pool (inputs > outputs) ---
  clio::run::PoolId pool_id(9000, 0);
  clio::run::bdev::Client client(pool_id);
  std::string pool_name = "ipc_test_ram_" + mode_name;
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), pool_name, pool_id,
      clio::run::bdev::BdevType::kRam, kRamSize);
  create_task.Wait();
  REQUIRE(create_task->return_code_ == 0);
  client.pool_id_ = create_task->new_pool_id_;

  // --- Category 2: AllocateBlocks (outputs > inputs) ---
  auto alloc_task = client.AsyncAllocateBlocks(
      clio::run::PoolQuery::Local(), kBlockSize);
  alloc_task.Wait();
  REQUIRE(alloc_task->return_code_ == 0);
  REQUIRE(alloc_task->blocks_.size() > 0);
  clio::run::bdev::Block block = alloc_task->blocks_[0];
  REQUIRE(block.size_ >= kBlockSize);

  // --- Category 3: Write + Read I/O round-trip (1MB transfer) ---
  // Generate 1MB test data
  std::vector<ctp::u8> write_data(kIoSize);
  for (size_t i = 0; i < kIoSize; ++i) {
    write_data[i] = static_cast<ctp::u8>((0xAB + i) % 256);
  }

  // Write 1MB
  auto write_buffer = CLIO_IPC->AllocateBuffer(write_data.size());
  REQUIRE_FALSE(write_buffer.IsNull());
  memcpy(write_buffer.ptr_, write_data.data(), write_data.size());
  auto write_task = client.AsyncWrite(
      clio::run::PoolQuery::Local(), WrapBlock(block),
      write_buffer.shm_.template Cast<void>().template Cast<void>(),
      write_data.size());
  write_task.Wait();
  REQUIRE(write_task->return_code_ == 0);
  // Note: bytes_written may be less than kIoSize if block is smaller
  // We're measuring transport overhead, not bdev correctness
  size_t actual_written = write_task->bytes_written_;

  // Read back using actual written size
  auto read_buffer = CLIO_IPC->AllocateBuffer(kIoSize);
  REQUIRE_FALSE(read_buffer.IsNull());
  auto read_task = client.AsyncRead(
      clio::run::PoolQuery::Local(), WrapBlock(block),
      read_buffer.shm_.template Cast<void>().template Cast<void>(),
      kIoSize);
  read_task.Wait();
  REQUIRE(read_task->return_code_ == 0);

  // Verify data up to actual_written
  ctp::ipc::FullPtr<char> data_ptr =
      CLIO_IPC->ToFullPtr(read_task->data_.template Cast<char>());
  REQUIRE_FALSE(data_ptr.IsNull());
  size_t actual_read = read_task->bytes_read_;
  std::vector<ctp::u8> read_data(actual_read);
  memcpy(read_data.data(), data_ptr.ptr_, actual_read);
  size_t verify_size = std::min(actual_written, actual_read);

  for (size_t i = 0; i < verify_size; ++i) {
    REQUIRE(read_data[i] == write_data[i]);
  }

  // Cleanup buffers
  CLIO_IPC->FreeBuffer(write_buffer);
  CLIO_IPC->FreeBuffer(read_buffer);
}

/**
 * Submit a task to a pool the runtime has not created yet, then create that
 * pool, and require the early task to complete (issue #1039).
 *
 * A client may connect while the runtime is still composing its pools (the
 * coherence cluster starts its suite a fixed 5 s after the runtime, and a slow
 * compose overran that). The runtime used to consume such a request off the
 * client transport and drop it -- the SHM ingress silently -- so the client
 * waited forever. The runtime must hold the request until the pool exists.
 *
 * @param mode_name Suffix that keeps the pool name unique per transport mode.
 * @param pool_major Major id of the pool to create late; distinct per mode.
 */
void SubmitBeforePoolExists(const std::string &mode_name,
                            clio::run::u32 pool_major) {
  const clio::run::u64 kRamSize = 16 * 1024 * 1024;
  const clio::run::u64 kBlockSize = 4096;
  clio::run::PoolId pool_id(pool_major, 0);
  clio::run::bdev::Client client(pool_id);

  // The pool does not exist yet: this request reaches the runtime first.
  auto early = client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(),
                                          kBlockSize);
  // Give the runtime ample time to ingest (and, before the fix, drop) it.
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));
  REQUIRE_FALSE(early.IsComplete());

  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), "late_pool_" + mode_name, pool_id,
      clio::run::bdev::BdevType::kRam, kRamSize);
  REQUIRE(create_task.Wait(60));
  REQUIRE(create_task->return_code_ == 0);
  REQUIRE(create_task->new_pool_id_ == pool_id);

  // The early request must now run against the new pool, not hang.
  REQUIRE(early.Wait(30));
  REQUIRE(early->return_code_ == 0);
  REQUIRE(early->blocks_.size() > 0);
}

/**
 * Ask a runtime for a pool that never comes: the request must end with
 * kUnknownPoolRc once the wait is over, not stay without an answer (#1760).
 * The connection must still work afterwards.
 * @param mode_name client transport: SHM, TCP or IPC
 * @param mode the same as the client reports it
 * @param pool_major Major id of the missing pool; distinct per mode.
 */
void RefusedWithoutPool(const std::string &mode_name, IpcMode mode,
                        clio::run::u32 pool_major) {
  constexpr int kWaitMs = 3000;
  const std::string conf = "held_request_" + mode_name + ".yaml";
  std::ofstream(conf) << "runtime:\n  num_threads: 4\n"
                         "  held_request_wait_ms: "
                      << kWaitMs << "\n";
  clio::run::test::SetEnvVar("CLIO_SERVER_CONF", conf.c_str());
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());
  clio::run::test::SetEnvVar("CLIO_IPC_MODE", mode_name.c_str());
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CLIO_IPC->GetIpcMode() == mode);

  clio::run::bdev::Client client(clio::run::PoolId(pool_major, 0));
  const auto t0 = std::chrono::steady_clock::now();
  auto lost = client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), 4096);
  REQUIRE(lost.Wait(30));
  REQUIRE(static_cast<int>(lost->GetReturnCode()) ==
          clio::run::kUnknownPoolRc);
  REQUIRE(std::chrono::steady_clock::now() - t0 >=
          std::chrono::milliseconds(kWaitMs * 9 / 10));
  SubmitTasksForMode("after_refusal_" + mode_name);
}

// The runtime server is launched out-of-process via clio::run::test::RuntimeServer
// (clio_run start), which is portable across Linux, macOS and Windows. The old
// fork()+CLIO_INIT(kServer) helpers were removed: fork-without-exec is
// unsupported on macOS (post-fork dlopen of ChiMods deadlocks) and impossible
// on Windows. See context-runtime/test/runtime_server.h.

// ============================================================================
// IPC Transport Mode Tests
// ============================================================================

TEST_CASE("IpcTransportMode - SHM Client Connection",
          "[ipc_transport][shm]") {
  // Start the runtime daemon out-of-process
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  // Set SHM mode and connect as external client
  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "SHM");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());
  REQUIRE(ipc->GetIpcMode() == IpcMode::kShm);

  // SHM mode attaches to shared queues
  REQUIRE(ipc->GetTaskQueue() != nullptr);

  // Submit real tasks through the transport layer
  SubmitTasksForMode("shm");
}

TEST_CASE("IpcTransportMode - TCP Client Connection",
          "[ipc_transport][tcp]") {
  // Start the runtime daemon out-of-process
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  // Set TCP mode and connect as external client
  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "TCP");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());
  REQUIRE(ipc->GetIpcMode() == IpcMode::kTcp);

  // TCP mode does not attach to shared queues
  REQUIRE(ipc->GetTaskQueue() == nullptr);

  // Submit real tasks through the transport layer
  SubmitTasksForMode("tcp");
}

TEST_CASE("IpcTransportMode - IPC Client Connection",
          "[ipc_transport][ipc]") {
  // Start the runtime daemon out-of-process
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  // Set IPC (Unix Domain Socket) mode and connect as external client
  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "IPC");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());
  REQUIRE(ipc->GetIpcMode() == IpcMode::kIpc);

  // IPC mode does not attach to shared queues
  REQUIRE(ipc->GetTaskQueue() == nullptr);

  // Submit real tasks through the transport layer
  SubmitTasksForMode("ipc");
}

TEST_CASE("IpcTransportMode - Default Auto-Selects SHM When Local",
          "[ipc_transport][default][autoselect]") {
  // With CLIO_IPC_MODE unset and a same-host runtime up, ClientInit auto-
  // selects the fastest available path. The server unconditionally creates its
  // main SHM segment, so the probe finds it and picks SHM -- ~190x faster than
  // the old TCP default (issue #768). An explicit CLIO_IPC_MODE still forces
  // its exact mode; those cases are covered by the SHM/TCP/IPC tests above.
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  clio::run::test::UnsetEnvVar("CLIO_IPC_MODE");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());
  // Same-host server present -> SHM is available and preferred.
  REQUIRE(ipc->GetIpcMode() == IpcMode::kShm);
}

TEST_CASE("IpcTransportMode - SHM Task Before Pool Exists",
          "[ipc_transport][shm][late_pool]") {
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "SHM");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CLIO_IPC->GetIpcMode() == IpcMode::kShm);

  SubmitBeforePoolExists("shm", 9101);
}

TEST_CASE("IpcTransportMode - TCP Task Before Pool Exists",
          "[ipc_transport][tcp][late_pool]") {
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  REQUIRE(server.WaitForReady());

  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "TCP");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  REQUIRE(CLIO_IPC->GetIpcMode() == IpcMode::kTcp);

  SubmitBeforePoolExists("tcp", 9102);
}

TEST_CASE("IpcTransportMode - Slow Compose Is Waited For",
          "[ipc_transport][tcp][missing_pool]") {
  // Two pools that each take twice as long to create as a request is held.
  // The client asks for the second one while the first is being created.
  constexpr int kWaitMs = 2000, kCreateMs = 4000;
  const std::string conf = "held_request_slow.yaml";
  std::ofstream(conf) << "runtime:\n  num_threads: 4\n"
                         "  held_request_wait_ms: "
                      << kWaitMs
                      << "\ncompose:\n"
                         "  - mod_name: clio_fed_test\n"
                         "    pool_name: slow_1\n"
                         "    pool_query: local\n"
                         "    pool_id: \"9121.0\"\n"
                         "  - mod_name: clio_fed_test\n"
                         "    pool_name: slow_2\n"
                         "    pool_query: local\n"
                         "    pool_id: \"9122.0\"\n";
  clio::run::test::SetEnvVar("CLIO_SERVER_CONF", conf.c_str());
  clio::run::test::SetEnvVar("CLIO_TEST_SLOW_CREATE_MS",
                             std::to_string(kCreateMs).c_str());
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start());
  // Up, but still composing: that starts once the admin pool is there. Where a
  // local client uses a Unix socket (macOS), connecting before fails at once.
  REQUIRE(server.WaitForReady());
  clio::run::test::SetEnvVar("CLIO_IPC_MODE", "TCP");
  clio::run::test::SetEnvVar("CLIO_WITH_RUNTIME", "0");
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, false));
  clio::run::fed_test::Client client(clio::run::PoolId(9122, 0));
  const auto t0 = std::chrono::steady_clock::now();
  auto held = client.AsyncEcho(clio::run::PoolQuery::Local(), "early");
  REQUIRE(held.Wait(60));
  REQUIRE(held->GetReturnCode() == 0);
  // Else the pools were there already, and this has shown nothing.
  REQUIRE(std::chrono::steady_clock::now() - t0 >
          std::chrono::milliseconds(kWaitMs + kCreateMs / 2));
}

TEST_CASE("IpcTransportMode - A Refused Request Never Runs",
          "[ipc_transport][missing_pool]") {
  // A client reconnected: two copies of its request are held. The first one
  // is refused, and then the pool appears.
  const std::string conf = "held_request_twice.yaml";
  std::ofstream(conf) << "runtime:\n  num_threads: 4\n";
  clio::run::test::SetEnvVar("CLIO_SERVER_CONF", conf.c_str());
  REQUIRE(CLIO_INIT(RuntimeMode::kClient, true));
  auto *ipc = CLIO_IPC;
  auto *transport = ipc->GetClientTransport(IpcMode::kIpc);
  REQUIRE(transport != nullptr);
  clio::run::LoadTaskArchive first;
  first.client_inc_ = 4242;
  first.request_seq_ = 1;
  first.task_infos_.push_back({clio::run::CreateTaskId(),
                               clio::run::PoolId(9131, 0), 10});
  clio::run::IpcCpu2CpuZmq::Refuse(ipc, IpcMode::kIpc, transport, first,
                                   ctp::lbm::ClientInfo(),
                                   clio::run::kUnknownPoolRc);
  using Verdict = clio::run::ClientRequestLog::Verdict;
  auto &log = ipc->GetClientRequests();
  REQUIRE(log.Admit(4242, 1, true, {}) == Verdict::kDrop);
  REQUIRE(log.Admit(4242, 2, false, {}) == Verdict::kRun);
}

TEST_CASE("IpcTransportMode - SHM Pool Never Appears",
          "[ipc_transport][shm][missing_pool]") {
  RefusedWithoutPool("SHM", IpcMode::kShm, 9111);
}

TEST_CASE("IpcTransportMode - TCP Pool Never Appears",
          "[ipc_transport][tcp][missing_pool]") {
  RefusedWithoutPool("TCP", IpcMode::kTcp, 9112);
}

TEST_CASE("IpcTransportMode - IPC Pool Never Appears",
          "[ipc_transport][ipc][missing_pool]") {
  RefusedWithoutPool("IPC", IpcMode::kIpc, 9113);
}

SIMPLE_TEST_MAIN()
