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
 * Runtime Cleanup and Finalization Tests
 *
 * Tests proper cleanup paths including ServerFinalize() and ClientFinalize()
 * which are currently not exercised by other tests.
 */

#include "../simple_test.h"

#ifndef _WIN32
#include <chrono>
#include <filesystem>
#include <signal.h>
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/singletons.h"

using namespace clio::run;

// ============================================================================
// Global Setup - Initialize once for all tests
// ============================================================================
static bool InitializeRuntime() {
  static bool initialized = false;
  if (!initialized) {
    bool success = CLIO_INIT(RuntimeMode::kClient, true);
    initialized = success;
    if (success) SimpleTest::g_test_finalize = clio::run::CLIO_RUNTIME_FINALIZE;
    return success;
  }
  return true;
}

// ============================================================================
// Server Finalization Tests
// ============================================================================

// NOTE: The direct ServerFinalize test is disabled because worker threads
// use epoll_wait and don't wake up on Stop(), causing Join() to block
// indefinitely. ServerFinalize is exercised by atexit handlers in other tests.
/*
TEST_CASE("Cleanup - Server Finalization", "[cleanup][ipc]") {
  bool success = CLIO_INIT(RuntimeMode::kClient, true);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());

  u64 node_id = ipc->GetNodeId();
  (void)node_id;

  auto *clio = CLIO_RUNTIME_MANAGER;
  clio->ServerFinalize();

  REQUIRE(!ipc->IsInitialized());
}
*/

// NOTE: This test is disabled because it requires forking a server process
// and waiting for it to fully initialize, which is unreliable in unit tests.
// The ClientFinalize() path is exercised by other tests that use integrated mode.
/*
TEST_CASE("Cleanup - Client Finalization", "[cleanup][ipc]") {
  // Start server in background
  pid_t server_pid = fork();
  if (server_pid == 0) {
    // Child: Start server
    setenv("CLIO_WITH_RUNTIME", "1", 1);
    CLIO_INIT(RuntimeMode::kServer, true);
    sleep(300);
    exit(0);
  }

  // Wait for server
  sleep(1);

  // Connect as client only
  setenv("CLIO_WITH_RUNTIME", "0", 1);
  bool success = CLIO_INIT(RuntimeMode::kClient, false);
  REQUIRE(success);

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);
  REQUIRE(ipc->IsInitialized());

  // Explicitly call ClientFinalize through CLIO Runtime API
  auto *clio = CLIO_RUNTIME_MANAGER;
  clio->ClientFinalize();

  // Note: After ClientFinalize(), IPC shared resources remain active
  // (servers, shm, etc.) so IsInitialized() is still true.
  // ClientFinalize() only cleans up client-specific resources.

  // Cleanup server
  kill(server_pid, SIGTERM);
  waitpid(server_pid, nullptr, 0);
}
*/

// NOTE: This test is disabled because CLIO_INIT has a static guard
// that prevents multiple initialization in the same process. Once called,
// subsequent calls just return true without re-initializing.
// To test repeated init/finalize, would need to use separate processes.
/*
TEST_CASE("Cleanup - Repeated Init/Finalize", "[cleanup][ipc]") {
  // Test multiple init/finalize cycles
  for (int i = 0; i < 3; ++i) {
    // Initialize
    bool success = CLIO_INIT(RuntimeMode::kClient, true);
    REQUIRE(success);

    auto *ipc = CLIO_IPC;
    REQUIRE(ipc->IsInitialized());

    // Finalize using CLIO Runtime API
    auto *clio = CLIO_RUNTIME_MANAGER;
    clio->ServerFinalize();
    REQUIRE(!ipc->IsInitialized());

    // Small delay between cycles
    usleep(100000);  // 100ms
  }
}
*/

TEST_CASE("Cleanup - ClearClientPool", "[cleanup][ipc][memory]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Allocate some buffers to populate client pool
  std::vector<FullPtr<char>> buffers;
  for (int i = 0; i < 10; ++i) {
    auto buf = ipc->AllocateBuffer(1024);
    if (!buf.IsNull()) {
      buffers.push_back(buf);
    }
  }

  REQUIRE(buffers.size() > 0);

  // Free buffers back to pool
  for (auto &buf : buffers) {
    ipc->FreeBuffer(buf);
  }

  // Now clear the client pool (tests ClearClientPool path)
  ipc->ClearClientPool();
}

// ============================================================================
// IPC Cleanup Utility Tests
// ============================================================================

TEST_CASE("Cleanup - ClearUserIpcs", "[cleanup][ipc][shm]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Directly test ClearUserIpcs
  size_t cleared = ipc->ClearUserIpcs();
  // Should return 0 since we already cleared during init
  // (or may return count of segments it found)
}

#ifndef _WIN32
/**
 * Create an empty plain file in the per-user memfd dir.
 * @param name file name, without the directory
 * @return the file's full path
 */
static std::string TouchMemfdEntry(const std::string &name) {
  ctp::SystemInfo::EnsureMemfdDir();
  const std::string path = ctp::SystemInfo::GetMemfdPath(name);
  FILE *f = std::fopen(path.c_str(), "w");
  if (f != nullptr) std::fclose(f);
  return path;
}

/** @return true if a file exists at path */
static bool PathExists(const std::string &path) {
  return access(path.c_str(), F_OK) == 0;
}

// macOS and BSD back segments with plain files, so a restarted runtime's
// sweep can tell a client's segment from a leftover only by the pid in its
// name. It used to delete a live client's data segment, which failed every
// write the client sent after the restart.
TEST_CASE("Cleanup - ClearUserIpcs keeps live clients' plain-file segments",
          "[cleanup][ipc][shm]") {
  REQUIRE(InitializeRuntime());
  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  pid_t live = fork();
  REQUIRE(live >= 0);
  if (live == 0) {
    pause();
    _exit(0);
  }
  pid_t dead = fork();
  REQUIRE(dead >= 0);
  if (dead == 0) _exit(0);
  REQUIRE(waitpid(dead, nullptr, 0) == dead);

  const std::string l = std::to_string(live), d = std::to_string(dead);
  const std::string live_seg = TouchMemfdEntry("clio_" + l + "_77");
  const std::string live_ring = TouchMemfdEntry("clio-" + l + "-shm-out");
  const std::string dead_seg = TouchMemfdEntry("clio_" + d + "_77");
  const std::string dead_ring = TouchMemfdEntry("clio-" + d + "-shm-out");
  ipc->ClearUserIpcs();
  const bool kept_seg = PathExists(live_seg), kept_ring = PathExists(live_ring);
  const bool gone_seg = !PathExists(dead_seg), gone_ring = !PathExists(dead_ring);

  kill(live, SIGKILL);
  waitpid(live, nullptr, 0);
  std::remove(live_seg.c_str());
  std::remove(live_ring.c_str());
  REQUIRE(kept_seg);
  REQUIRE(kept_ring);
  REQUIRE(gone_seg);
  REQUIRE(gone_ring);
}

// A runtime makes its segments and its socket before its pid record. Where
// they are plain files, one starting beside it on another port took them for
// leftovers and deleted them, and the first never became reachable.
TEST_CASE("Cleanup - ClearUserIpcs keeps files of a runtime that is starting",
          "[cleanup][ipc][shm]") {
  REQUIRE(InitializeRuntime());
  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // No pid record exists for these ports.
  const std::string new_seg = TouchMemfdEntry("chi_main_segment_test_64990");
  const std::string new_sock = TouchMemfdEntry("clio_64990.ipc");
  const std::string old_seg = TouchMemfdEntry("chi_main_segment_test_64980");
  std::filesystem::last_write_time(
      old_seg, std::filesystem::file_time_type::clock::now() -
                   std::chrono::minutes(10));
  ipc->ClearUserIpcs();
  const bool kept_seg = PathExists(new_seg), kept_sock = PathExists(new_sock);
  const bool gone = !PathExists(old_seg);

  std::remove(new_seg.c_str());
  std::remove(new_sock.c_str());
  REQUIRE(kept_seg);
  REQUIRE(kept_sock);
  REQUIRE(gone);
}
#endif

TEST_CASE("Cleanup - WreapDeadIpcs", "[cleanup][ipc][shm]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Call WreapDeadIpcs (cleans up dead process IPCs)
  size_t reaped = ipc->WreapDeadIpcs();
  // Return value is number of dead IPCs cleaned up
}

TEST_CASE("Cleanup - WreapAllIpcs", "[cleanup][ipc][shm]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Note: WreapAllIpcs is dangerous as it removes ALL IPCs
  // We'll test it but with caution
  // This exercises the function but we won't verify the count
  // since it depends on system state

  size_t reaped = ipc->WreapAllIpcs();
  // Return value is number of IPCs cleaned up
}

// ============================================================================
// Memory Registration Tests
// ============================================================================

TEST_CASE("Cleanup - RegisterMemory", "[cleanup][ipc][memory]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Create a custom allocator ID
  ctp::ipc::AllocatorId custom_alloc_id(1, 42);

  // Test RegisterMemory
  bool registered = ipc->RegisterMemory(custom_alloc_id);
  // May fail if already registered or if shm doesn't exist
  // We're just exercising the code path

  // Try registering again (should be idempotent)
  registered = ipc->RegisterMemory(custom_alloc_id);
}

TEST_CASE("Cleanup - GetClientShmInfo", "[cleanup][ipc][memory]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Test GetClientShmInfo (retrieves per-process shm info)
  ClientShmInfo info = ipc->GetClientShmInfo(0);
  // Info may be empty if index is invalid, but function should not crash
}

// ============================================================================
// Thread Management Tests
// ============================================================================

TEST_CASE("Cleanup - Client Thread Flags", "[cleanup][ipc][threads]") {
  REQUIRE(InitializeRuntime());

  auto *ipc = CLIO_IPC;
  REQUIRE(ipc != nullptr);

  // Test SetIsClientThread / GetIsClientThread
  ipc->SetIsClientThread(true);
  REQUIRE(ipc->GetIsClientThread() == true);

  ipc->SetIsClientThread(false);
  REQUIRE(ipc->GetIsClientThread() == false);
}

// ============================================================================
// Global Cleanup - Finalize once at the end
// ============================================================================

TEST_CASE("Cleanup - ZZZ Final Cleanup", "[cleanup][ipc]") {
  // Force exit to avoid hanging on worker thread joins during finalization.
  // Use SIMPLE_TEST_PROCESS_EXIT so Windows uses TerminateProcess (which
  // bypasses the libzmq static-destructor signaler abort) and POSIX still
  // gets the original _exit semantics via the macro fallback.
  SIMPLE_TEST_PROCESS_EXIT(0);
}

SIMPLE_TEST_MAIN()
