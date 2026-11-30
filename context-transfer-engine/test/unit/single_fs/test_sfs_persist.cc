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
 * single_fs with a live runtime: file data (write, read, holes, short reads,
 * truncate), fsync, and recovery after a restart on the same storage.
 *
 * The runtime runs a core pool (a persistent file tier and its metadata log)
 * and a single_fs pool over it, from a config this test writes. Each phase
 * runs in a CHILD process (this binary, filtered to [sfs_child]) so a client
 * never outlives the runtime it attached to:
 *
 *   write -> stop (graceful, or killed) -> start without --fresh -> verify
 *
 * The write phase makes 3000 entries, which crosses the checkpoint interval
 * (1500 records), so recovery reads a checkpoint and a journal after it.
 *
 * Storage: $SFS_TEST_STORAGE_DIR (default: the temp directory), under a
 * per-process name, removed at the end.
 */

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/core_client.h"
#include "clio_cte/single_fs/single_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
namespace sfs = clio::cte::single_fs;
namespace ns = clio::cte::single_fs::ns;
using clio::run::u64;

namespace {

/** Env var naming the phase a child runs ("write" or "verify"). */
constexpr const char *kPhaseEnv = "CLIO_SFS_PERSIST_PHASE";
/** Env var: "1" when the verify phase must find the torn creates' outcome. */
constexpr const char *kExpectTornEnv = "CLIO_SFS_EXPECT_TORN";
/** Env var: parent directory of the test's storage (optional). */
constexpr const char *kStorageEnv = "SFS_TEST_STORAGE_DIR";
/** Env var: the daemon's port (optional; else derived from the pid). */
constexpr const char *kPortEnv = "SFS_TEST_PORT";
/** Pool ids of the test's core pool and single_fs pool. */
constexpr const char *kCorePoolId = "512.0";
constexpr const char *kSfsPoolId = "580.0";
/** One mebibyte. */
constexpr u64 kMiB = u64(1) << 20;
/** Synced file: three full pages and a partial fourth. */
constexpr size_t kSyncedBytes = 3 * kMiB + 4097;
/** Hole file: a tail written after this many zero bytes. */
constexpr u64 kHoleOff = 2 * kMiB;
constexpr size_t kHoleTail = 100;
/** Truncated file: written to 2 MiB, cut to 1.5 MiB, grown back to 2 MiB. */
constexpr size_t kTruncWritten = 2 * 1024 * 1024;
constexpr size_t kTruncLength = 1536 * 1024;
/** Entries in the big directory (crosses the checkpoint interval). */
constexpr int kManyFiles = 3000;

/**
 * Deterministic contents of one test file.
 * @param n bytes
 * @param seed distinguishes files
 * @return the bytes
 */
std::vector<char> Pattern(size_t n, int seed) {
  std::vector<char> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<char>((i * 31 + static_cast<size_t>(seed) * 7) % 251);
  }
  return v;
}

/**
 * The test's working directory: per process, under the storage parent.
 * @return the directory
 */
fs::path WorkDir() {
  const std::string base = ctp::SystemInfo::Getenv(kStorageEnv);
  const fs::path parent = base.empty() ? fs::temp_directory_path()
                                       : fs::path(base);
  return parent / ("sfs_test_" + std::to_string(getpid()));
}

/**
 * The daemon's port for this test process.
 * @return the port
 */
unsigned Port() {
  const std::string p = ctp::SystemInfo::Getenv(kPortEnv);
  if (!p.empty()) return static_cast<unsigned>(std::stoul(p));
  return 12000u + static_cast<unsigned>(getpid() % 4000);
}

/**
 * Write the runtime config: a persistent core pool and a single_fs pool over
 * it, with small checkpoint intervals so the test crosses them.
 * @param work working directory
 * @return the config path
 */
std::string WriteConfig(const fs::path &work) {
  auto p = [&work](const char *name) {
    return (work / name).generic_string();
  };
  const std::string yaml = p("single_fs.yaml");
  std::ofstream f(yaml);
  f << "compose:\n"
       "  - mod_name: clio_cte_core\n"
       "    pool_name: sfs_core\n"
       "    pool_query: local\n"
       "    pool_id: \"" << kCorePoolId << "\"\n"
       "    durability: persistent\n"
       "    storage:\n"
       "      - path: \"" << p("core_tier.dat") << "\"\n"
       "        bdev_type: file\n"
       "        capacity_limit: 256mb\n"
       "        score: 1.0\n"
       "        persistence_level: long_term\n"
       "    performance:\n"
       "      metadata_log_path: \"" << p("core_meta") << "\"\n"
       "  - mod_name: clio_cte_single_fs\n"
       "    pool_name: sfs_ns\n"
       "    pool_query: local\n"
       "    pool_id: \"" << kSfsPoolId << "\"\n"
       "    core_pool_id: \"" << kCorePoolId << "\"\n"
       "    max_inodes: 65536\n"
       "    max_dentries: 65536\n"
       "    log_bytes: 8388608\n"
       "    checkpoint_records: 1500\n"
       "    checkpoint_ms: 300\n"
       "    journal_sync_ms: 50\n";
  return yaml;
}

/**
 * Run a program to completion.
 * @param exe program
 * @param args arguments
 * @param log file for its output
 * @param timeout_sec bound on the run
 * @return its exit code, -1 if it did not start, -3 on timeout
 */
int RunToCompletion(const std::string &exe,
                    const std::vector<std::string> &args,
                    const std::string &log, int timeout_sec) {
  ctp::SpawnedProcess proc = ctp::SystemInfo::SpawnProcess(exe, args, log);
  if (!proc.valid) return -1;
  int rc = 0;
  if (!ctp::SystemInfo::WaitForChild(proc, timeout_sec * 1000, &rc)) {
    ctp::SystemInfo::TerminateChild(proc);
    return -3;
  }
  return rc;
}

/**
 * Wait (bounded) for a daemon to exit on its own.
 * @param server the daemon
 * @param timeout_ms bound on the wait
 * @return true when it exited within the bound
 */
bool WaitDaemonExit(clio::run::test::RuntimeServer *server, int timeout_ms) {
  for (int waited = 0; waited < timeout_ms; waited += 100) {
    if (!server->IsRunning()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return !server->IsRunning();
}

/**
 * Run one phase in a child process of this binary.
 * @param phase "write" or "verify"
 * @param work working directory (for the child's log)
 * @return the child's exit code (0: every check passed)
 */
int RunPhase(const std::string &phase, const fs::path &work,
             bool expect_exit = true) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  const int rc = RunToCompletion(SFS_PERSIST_TEST_EXE, {"[sfs_child]"}, log,
                                 300);
  ctp::SystemInfo::Unsetenv(kPhaseEnv);
  if (!expect_exit) return 0;  // a die phase is meant to be killed
  if (rc != 0) {
    std::ifstream in(log);
    std::string line;
    while (std::getline(in, line)) INFO("  child| " << line);
  }
  return rc;
}

/**
 * The single_fs pool a client binds (the id the config names).
 * @return the pool id
 */
clio::run::PoolId SfsPool() {
  return clio::run::PoolId::FromString(kSfsPoolId);
}

/**
 * Map the segment, waiting for the runtime to publish it.
 * @param c the client
 * @return the namespace view (null after the wait)
 */
std::shared_ptr<ns::View> WaitAttach(sfs::Client *c) {
  for (int i = 0; i < 300; ++i) {
    if (auto v = c->Attach()) return v;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  return nullptr;
}

/**
 * Create a regular file through the namespace (exclusive).
 * @param v the namespace view
 * @param path the new file
 * @return its inode id
 */
u64 CreateFile(ns::View &v, const std::string &path) {
  ns::Attr a;
  bool created = false;
  REQUIRE(v.Create(path, 0644, 1000, 1000, true, 1, &a, &created) == 0);
  REQUIRE(created);
  return a.id;
}

/**
 * Look a path up and return its id.
 * @param v the namespace view
 * @param path the path
 * @return its attributes (the test requires it exists)
 */
ns::Attr Lookup(ns::View &v, const std::string &path) {
  ns::Attr a;
  REQUIRE(v.Lookup(path, &a) == 0);
  return a;
}

/**
 * Read a file's whole content back and compare it with the expected bytes.
 * @param c the client
 * @param id the file
 * @param want the expected content (its size is the file's size)
 */
void CheckBytes(sfs::Client *c, u64 id, const std::vector<char> &want) {
  std::vector<char> got(want.size(), 0);
  REQUIRE(c->Read(id, 0, got.data(), got.size()) ==
          static_cast<std::int64_t>(want.size()));
  REQUIRE(got == want);
}

/**
 * Child, write phase: the data path, fsync, and a directory that crosses
 * the checkpoint interval.
 * @param c the client (attached)
 * @param v the namespace view
 */
void WritePhase(sfs::Client *c, ns::View &v) {
  // A synced file spanning pages, with a partial last page.
  const u64 sid = CreateFile(v, "/synced.bin");
  const std::vector<char> synced = Pattern(kSyncedBytes, 1);
  REQUIRE(c->Write(sid, 0, synced.data(), synced.size()) ==
          static_cast<std::int64_t>(synced.size()));
  REQUIRE(c->Fsync(sid) == 0);
  CheckBytes(c, sid, synced);
  // Holes: nothing is written below the tail, so those bytes read as zeros.
  const u64 hid = CreateFile(v, "/holey.bin");
  const std::vector<char> tail = Pattern(kHoleTail, 2);
  REQUIRE(c->Write(hid, kHoleOff, tail.data(), tail.size()) ==
          static_cast<std::int64_t>(tail.size()));
  REQUIRE(c->Fsync(hid) == 0);
  std::vector<char> holey(kHoleOff, '\0');
  holey.insert(holey.end(), tail.begin(), tail.end());
  CheckBytes(c, hid, holey);
  // Short reads: a read past the end returns what is there, then nothing.
  char buf[1000];
  REQUIRE(c->Read(hid, kHoleOff + 50, buf, sizeof(buf)) == 50);
  REQUIRE(std::memcmp(buf, tail.data() + 50, 50) == 0);
  REQUIRE(c->Read(hid, kHoleOff + kHoleTail, buf, 10) == 0);
  // Truncate: shrink to 1.5 MiB, then grow back: the cut bytes are zeros.
  const u64 tid = CreateFile(v, "/trunc.bin");
  const std::vector<char> t = Pattern(kTruncWritten, 3);
  REQUIRE(c->Write(tid, 0, t.data(), t.size()) ==
          static_cast<std::int64_t>(t.size()));
  REQUIRE(c->Truncate(tid, kTruncLength) == 0);
  std::vector<char> shrunk(t.begin(), t.begin() + kTruncLength);
  CheckBytes(c, tid, shrunk);
  REQUIRE(c->Truncate(tid, kTruncWritten) == 0);
  shrunk.resize(kTruncWritten, '\0');
  CheckBytes(c, tid, shrunk);
  REQUIRE(c->Fsync(tid) == 0);
  // Namespace: a directory of many entries, with a rename and an unlink.
  REQUIRE(v.Mkdir("/many", 0755, 1000, 1000, 2) == 0);
  for (int i = 0; i < kManyFiles; ++i) {
    (void)CreateFile(v, "/many/f" + std::to_string(i));
  }
  REQUIRE(v.Rename("/many/f5", "/many/f5r", false, 3) == 0);
  REQUIRE(v.Unlink("/many/f7", 4) == 0);
  REQUIRE(c->FsyncDir(Lookup(v, "/many").id) == 0);
  // Not fsynced: a crash may lose it, a graceful stop may not.
  const u64 uid = CreateFile(v, "/unsynced.bin");
  const std::vector<char> u = Pattern(64 * 1024 + 7, 4);
  REQUIRE(c->Write(uid, 0, u.data(), u.size()) ==
          static_cast<std::int64_t>(u.size()));
}

/** Child, verify phase: every fsynced thing is back, byte for byte. */
void VerifyPhase(sfs::Client *c, ns::View &v) {
  const ns::Attr s = Lookup(v, "/synced.bin");
  REQUIRE(s.size == kSyncedBytes);
  CheckBytes(c, s.id, Pattern(kSyncedBytes, 1));
  const ns::Attr h = Lookup(v, "/holey.bin");
  REQUIRE(h.size == kHoleOff + kHoleTail);
  std::vector<char> holey(kHoleOff, '\0');
  const std::vector<char> tail = Pattern(kHoleTail, 2);
  holey.insert(holey.end(), tail.begin(), tail.end());
  CheckBytes(c, h.id, holey);
  const ns::Attr t = Lookup(v, "/trunc.bin");
  REQUIRE(t.size == kTruncWritten);
  std::vector<char> want = Pattern(kTruncWritten, 3);
  std::fill(want.begin() + kTruncLength, want.end(), '\0');
  CheckBytes(c, t.id, want);
  // The directory: 3000 entries, minus the unlinked one; f5 was renamed.
  std::vector<ns::DirEnt> ents;
  REQUIRE(v.Readdir("/many", &ents) == 0);
  REQUIRE(ents.size() == static_cast<size_t>(kManyFiles - 1));
  ns::Attr a;
  REQUIRE(v.Lookup("/many/f5", &a) == ENOENT);
  REQUIRE(v.Lookup("/many/f5r", &a) == 0);
  REQUIRE(v.Lookup("/many/f7", &a) == ENOENT);
  REQUIRE(v.Lookup("/many/f0", &a) == 0);
  REQUIRE(v.Lookup("/many/f" + std::to_string(kManyFiles - 1), &a) == 0);
  if (ctp::SystemInfo::Getenv(kExpectTornEnv) == "1") {
    // A writer killed after its record was written: the change is redone.
    REQUIRE(v.Lookup("/torn_pushed", &a) == 0);
    // A writer killed before its record was written: the change is gone.
    REQUIRE(v.Lookup("/torn_before", &a) == ENOENT);
  }
}

/**
 * Child, die phase: create a file and die inside the create. The point
 * (kNsCpPushed: after the record, kNsCpBeforePush: before it) is set by the
 * driver's phase name. The child takes the writer lock and never releases it.
 * @param c the client (attached)
 * @param v the namespace view
 * @param point the crash point (sfs::ns::detail::kNsCp*)
 * @param path the file the create names
 */
void DiePhase(sfs::Client *c, ns::View &v, int point, const std::string &path) {
  (void)c;
  ns::detail::NsCrash().point_ = point;
  ns::detail::NsCrash().left_ = 1;
  ns::Attr a;
  bool created = false;
  (void)v.Create(path, 0644, 1000, 1000, true, 1, &a, &created);
  // Not reached: the create raised SIGKILL at its crash point.
}

/**
 * Driver: start a fresh runtime, write, stop it, restart it with recovery,
 * verify, stop.
 * @param graceful true: `clio_run stop`; false: kill the runtime
 */
void RunRestartCycle(bool graceful) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  const unsigned port = Port();
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("write", work) == 0);
    if (graceful) {
      const std::string log = (work / "stop.log").string();
      REQUIRE(RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "10000"},
                              log, 120) == 0);
      REQUIRE(WaitDaemonExit(&server, 120000));
    }
    server.Stop();  // the crash case: kill it with everything in flight
  }
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_recovered.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("verify", work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  // SFS_TEST_KEEP=1 keeps the logs and storage for inspection.
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

/**
 * Driver: a live runtime whose clients die holding the writer lock. The
 * runtime repairs the namespace from its journal and ring while it keeps
 * running; the verify phase then runs against the same runtime.
 */
void RunLiveRepairCycle() {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (work / "runtime_live.log").string(), 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(Port()));
  REQUIRE(server.WaitForReady());
  REQUIRE(RunPhase("write", work) == 0);
  // Each writer dies inside a create, holding the lock; the runtime repairs
  // the namespace after each one.
  RunPhase("die_pushed", work, /*expect_exit=*/false);
  RunPhase("die_before", work, /*expect_exit=*/false);
  ctp::SystemInfo::Setenv(kExpectTornEnv, "1", 1);
  REQUIRE(RunPhase("verify", work) == 0);
  ctp::SystemInfo::Unsetenv(kExpectTornEnv);
  const std::string log = (work / "stop.log").string();
  (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"}, log,
                        120);
  (void)WaitDaemonExit(&server, 60000);
  server.Stop();
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

}  // namespace

TEST_CASE("single_fs child phase body (runs in a child process)",
          "[sfs_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;  // only meaningful when spawned by a driver
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  sfs::Client c(SfsPool());
  auto v = WaitAttach(&c);
  REQUIRE(v != nullptr);
  if (phase == "write") {
    WritePhase(&c, *v);
  } else if (phase == "die_pushed") {
    DiePhase(&c, *v, ns::detail::kNsCpPushed, "/torn_pushed");
  } else if (phase == "die_before") {
    DiePhase(&c, *v, ns::detail::kNsCpBeforePush, "/torn_before");
  } else {
    VerifyPhase(&c, *v);
  }
}

TEST_CASE("single_fs: data path, fsync and a graceful restart",
          "[sfs][persist]") {
  RunRestartCycle(/*graceful=*/true);
}

TEST_CASE("single_fs: fsynced state survives a killed runtime",
          "[sfs][persist]") {
  RunRestartCycle(/*graceful=*/false);
}

TEST_CASE("single_fs: writers killed holding the lock are repaired live",
          "[sfs][persist]") {
  RunLiveRepairCycle();
}

SIMPLE_TEST_MAIN()
