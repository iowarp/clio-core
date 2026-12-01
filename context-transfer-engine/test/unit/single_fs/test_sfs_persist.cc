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
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/core_client.h"
#include "clio_runtime/admin/admin_client.h"
#include "clio_cte/hash_fs/sfs_federation.h"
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
/** The driver's id file: phases hand an inode id to the next phase. */
constexpr const char *kIdFileEnv = "CLIO_SFS_ID_FILE";
/** hash_fs tests: the number of single_fs instances the config composes. */
constexpr const char *kHashInstancesEnv = "SFS_TEST_HASH_INSTANCES";
/** Instances in the hash_fs test. */
constexpr int kHashInstances = 3;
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
  // hash_fs tests: more single_fs instances on the same core, instance k at
  // pool 580.k (the first pool is instance 0).
  const std::string nh = ctp::SystemInfo::Getenv(kHashInstancesEnv);
  const int n = nh.empty() ? 1 : std::atoi(nh.c_str());
  for (int k = 1; k < n; ++k) {
    f << "  - mod_name: clio_cte_single_fs\n"
         "    pool_name: sfs_ns_" << k << "\n"
         "    pool_query: local\n"
         "    pool_id: \"580." << k << "\"\n"
         "    core_pool_id: \"" << kCorePoolId << "\"\n"
         "    instance: " << k << "\n"
         "    max_inodes: 16384\n"
         "    max_dentries: 16384\n"
         "    log_bytes: 4194304\n"
         "    checkpoint_records: 1500\n"
         "    checkpoint_ms: 300\n"
         "    journal_sync_ms: 50\n";
  }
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

/**
 * Lookup returning only the errno-style code.
 * @param v the namespace view
 * @param path the path
 * @return the Lookup code
 */
int LookupCode(ns::View &v, const std::string &path) {
  ns::Attr a;
  return v.Lookup(path, &a);
}

/**
 * Whether an inode is still held by the namespace.
 * @param v the namespace view
 * @param id the inode id
 * @return true when held
 */
bool Held(ns::View &v, u64 id) {
  ns::Attr a;
  return v.StatId(id, &a);
}

/**
 * The file that carries an inode id from one phase to the next.
 * @return its path
 */
fs::path IdFile() {
  return fs::path(ctp::SystemInfo::Getenv(kIdFileEnv));
}

/**
 * Record an inode id for the phase that checks it.
 * @param id the inode id
 */
void WriteIdFile(u64 id) {
  std::ofstream f(IdFile());
  f << id << "\n";
}

/**
 * Read the inode id a previous phase recorded.
 * @return the id (the test requires the file is there)
 */
u64 ReadIdFile() {
  std::ifstream f(IdFile());
  u64 id = 0;
  REQUIRE(static_cast<bool>(f >> id));
  return id;
}

/**
 * Child, unlink phase: unlink a file while it is open, keep writing and
 * reading it through the handle, fsync it, then close it. The last close
 * frees the inode. Then rename over an open file and check the displaced
 * one still reads through its handle.
 * @param c the client (attached)
 * @param v the namespace view
 */
void UnlinkCloseChild(sfs::Client *c, ns::View &v) {
  const ns::u32 me = static_cast<ns::u32>(ctp::SystemInfo::GetPid());
  const u64 id = CreateFile(v, "/a.bin");
  const std::vector<char> first = Pattern(kSyncedBytes, 7);
  REQUIRE(c->Write(id, 0, first.data(), first.size()) ==
          static_cast<std::int64_t>(first.size()));
  REQUIRE(v.OpenId(id, me) == 0);
  REQUIRE(v.Unlink("/a.bin", 2) == 0);
  REQUIRE(LookupCode(v, "/a.bin") == ENOENT);
  // The handle still writes past the old end, fsyncs, and reads it all back.
  const std::vector<char> tail = Pattern(kHoleTail, 8);
  REQUIRE(c->Write(id, first.size(), tail.data(), tail.size()) ==
          static_cast<std::int64_t>(tail.size()));
  REQUIRE(c->Fsync(id) == 0);
  std::vector<char> want = first;
  want.insert(want.end(), tail.begin(), tail.end());
  CheckBytes(c, id, want);
  REQUIRE(v.CloseId(id, me, 3) == 0);
  REQUIRE_FALSE(Held(v, id));  // the last close freed it
  REQUIRE(v.CloseId(id, me, 4) == ENOENT);

  // Rename over an open file: the displaced inode keeps its data.
  const u64 r1 = CreateFile(v, "/r1");
  const std::vector<char> r1_bytes = Pattern(kHoleTail, 9);
  REQUIRE(c->Write(r1, 0, r1_bytes.data(), r1_bytes.size()) ==
          static_cast<std::int64_t>(r1_bytes.size()));
  const u64 r2 = CreateFile(v, "/r2");
  const std::vector<char> r2_bytes = Pattern(kHoleTail, 10);
  REQUIRE(c->Write(r2, 0, r2_bytes.data(), r2_bytes.size()) ==
          static_cast<std::int64_t>(r2_bytes.size()));
  REQUIRE(v.OpenId(r2, me) == 0);
  REQUIRE(v.Rename("/r1", "/r2", false, 5) == 0);
  REQUIRE(Lookup(v, "/r2").id == r1);
  CheckBytes(c, r2, r2_bytes);  // the displaced file, through its handle
  REQUIRE(c->Fsync(r2) == 0);
  REQUIRE(v.CloseId(r2, me, 6) == 0);
  REQUIRE_FALSE(Held(v, r2));
}

/**
 * Child, die phase: unlink a file it holds open, fsync it (so the unlink
 * is durable), record its id, and exit without closing the handle. The
 * handle is then a dead client's: the runtime's repair releases it, or a
 * restart frees the orphan because no handle survives it.
 * @param c the client (attached)
 * @param v the namespace view
 */
void UnlinkDieChild(sfs::Client *c, ns::View &v) {
  const ns::u32 me = static_cast<ns::u32>(ctp::SystemInfo::GetPid());
  const u64 id = CreateFile(v, "/c.bin");
  const std::vector<char> bytes = Pattern(kSyncedBytes, 11);
  REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) ==
          static_cast<std::int64_t>(bytes.size()));
  REQUIRE(v.OpenId(id, me) == 0);
  REQUIRE(v.Unlink("/c.bin", 2) == 0);
  REQUIRE(c->Fsync(id) == 0);
  WriteIdFile(id);
}

/**
 * Child, check phase: the file a die phase left unlinked and open is gone
 * from the namespace and holds no inode. Waits (bounded) for the runtime's
 * repair to release a dead client's handle.
 * @param v the namespace view
 */
void UnlinkGoneChild(ns::View &v) {
  const u64 id = ReadIdFile();
  for (int i = 0; i < 100 && Held(v, id); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  REQUIRE_FALSE(Held(v, id));
  REQUIRE(LookupCode(v, "/c.bin") == ENOENT);
  // The namespace stays usable after the orphan was freed.
  REQUIRE(CreateFile(v, "/after_unlink") != 0);
}

/**
 * Driver: a live runtime. Closing, renaming over an open file, and a dead
 * client's open unlinked file are each handled; the dead client's file is
 * gone once the runtime's repair has run.
 */
void RunUnlinkLiveCycle() {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (work / "runtime_unlink.log").string(), 1);
  ctp::SystemInfo::Setenv(kIdFileEnv, (work / "unlink_id.txt").string(), 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(Port()));
  REQUIRE(server.WaitForReady());
  REQUIRE(RunPhase("unlink_close", work) == 0);
  REQUIRE(RunPhase("unlink_die", work) == 0);
  REQUIRE(RunPhase("unlink_gone", work) == 0);
  const std::string log = (work / "stop.log").string();
  (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"}, log,
                        120);
  (void)WaitDaemonExit(&server, 60000);
  server.Stop();
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

/**
 * Driver: the runtime is killed while a dead client's unlinked file is
 * still open. The restart has no handles, so recovery frees the file and
 * its name stays gone.
 */
void RunUnlinkCrashCycle() {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  const unsigned port = Port();
  ctp::SystemInfo::Setenv(kIdFileEnv, (work / "unlink_id.txt").string(), 1);
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_unlink_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("unlink_die", work) == 0);
    server.Stop();  // killed with the unlinked file still open
  }
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_unlink_recovered.log").string(),
                            1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("unlink_gone", work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}


/**
 * Whether a data page exists, probed through the core (the data tag is
 * fetched or created; an absent page reads as a hole).
 * @param tag_name the data tag's name
 * @param blob the page's blob name
 * @return true when the page is stored
 */
bool PageExists(const std::string &tag_name, const std::string &blob) {
  clio::cte::core::Client core(clio::run::PoolId::FromString(kCorePoolId));
  auto f = core.AsyncGetOrCreateTag(tag_name, clio::cte::core::TagId::GetNull(),
                                    clio::run::PoolQuery::Local());
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  clio::run::u64 size = 0;
  return core.GetBlobSize(f->tag_id_, blob, &size,
                          clio::run::PoolQuery::Local()) == 0;
}

/** Files of the destroy-during-drain phases. */
constexpr int kDestroyFiles = 12;

/**
 * Child: write files (not fsynced) while every journal flush is held mid-put
 * by the runtime's test delay, then destroy the single_fs pool while a drain
 * is suspended there. The destroy must wait for it, journal and sync what is
 * left, and the runtime must stay up.
 * @param c the client (attached)
 * @param v the namespace view
 */
void DestroyDrainChild(sfs::Client *c, ns::View &v) {
  REQUIRE(v.Mkdir("/dd", 0755, 0, 0, 1) == 0);
  for (int i = 0; i < kDestroyFiles; ++i) {
    const u64 id = CreateFile(v, "/dd/f" + std::to_string(i));
    const std::vector<char> bytes = Pattern(2000, 200 + i);
    REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) == 2000);
  }
  // The drain picks the records up and is held before its journal put.
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  clio::run::admin::Client admin(clio::run::kAdminPoolId);
  auto d = admin.AsyncDestroyPool(clio::run::PoolQuery::Local(), SfsPool());
  d.Wait();
  REQUIRE(d->GetReturnCode() == 0);
  // The runtime survived the destroy: it still answers.
  clio::cte::core::Client core(clio::run::PoolId::FromString(kCorePoolId));
  auto t = core.AsyncGetOrCreateTag("dd_alive", clio::cte::core::TagId::GetNull(),
                                    clio::run::PoolQuery::Local());
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
}

/**
 * Child, after a restart with recovery: every file written before the
 * destroy is there (the destroy journaled and synced it).
 * @param c the client (attached)
 * @param v the namespace view
 */
void DestroyDrainVerifyChild(sfs::Client *c, ns::View &v) {
  for (int i = 0; i < kDestroyFiles; ++i) {
    ns::Attr a;
    INFO("file " << i);
    REQUIRE(v.Lookup("/dd/f" + std::to_string(i), &a) == 0);
    REQUIRE(a.size == 2000);
    std::vector<char> got(2000, 0);
    REQUIRE(c->Read(a.id, 0, got.data(), got.size()) == 2000);
    REQUIRE(got == Pattern(2000, 200 + i));
  }
  ns::FsckReport rep;
  REQUIRE(v.Fsck(&rep));
}

/** Files of the checkpoint-fallback phases. */
constexpr int kCkptFiles = 40;

/**
 * Write and fsync files /cb/f<from> .. /cb/f<to - 1> (3000 bytes each).
 * @param c the client
 * @param v the view
 * @param from first file number
 * @param to one past the last
 */
void WriteCkptFiles(sfs::Client *c, ns::View &v, int from, int to) {
  for (int i = from; i < to; ++i) {
    const u64 id = CreateFile(v, "/cb/f" + std::to_string(i));
    const std::vector<char> bytes = Pattern(3000, 100 + i);
    REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) == 3000);
    REQUIRE(c->Fsync(id) == 0);
  }
}

/**
 * Child: two batches of files with a checkpoint after each, then the newest
 * checkpoint's first part is deleted on the core (storage losing it). The
 * driver then kills and recovers the runtime: recovery must fall back to the
 * older superblock's checkpoint and the journal kept after it.
 * @param c the client (attached)
 * @param v the namespace view
 */
void CkptBreakChild(sfs::Client *c, ns::View &v) {
  REQUIRE(v.Mkdir("/cb", 0755, 0, 0, 1) == 0);
  WriteCkptFiles(c, v, 0, kCkptFiles / 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // ckpt A
  WriteCkptFiles(c, v, kCkptFiles / 2, kCkptFiles);
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // ckpt B
  // The newest superblock, and the checkpoint it names.
  clio::cte::core::Client core(clio::run::PoolId::FromString(kCorePoolId));
  auto t = core.AsyncGetOrCreateTag(sfs::format::CkptTagName(SfsPool().ToU64()),
                                    clio::cte::core::TagId::GetNull(),
                                    clio::run::PoolQuery::Local());
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  sfs::format::SuperBlock newest;
  int found = 0;
  for (clio::run::u32 slot = 0; slot < 2; ++slot) {
    const std::string name = sfs::format::SuperName(slot);
    clio::run::u64 size = 0;
    if (core.GetBlobSize(t->tag_id_, name, &size,
                         clio::run::PoolQuery::Local()) != 0 || size == 0) {
      continue;
    }
    std::string blob(size, '\0');
    auto g = core.AsyncGetBlob(t->tag_id_, name, 0, size, 0, blob.data(),
                               clio::run::PoolQuery::Local());
    g.Wait();
    sfs::format::SuperBlock sb;
    if (g->GetReturnCode() == 0 && sfs::format::DecodeSuper(blob, &sb)) {
      ++found;
      if (sb.gen_ > newest.gen_) newest = sb;
    }
  }
  REQUIRE(found == 2);  // two checkpoints were written
  REQUIRE(newest.ckpt_seq_ != 0);
  auto d = core.AsyncDelBlob(t->tag_id_,
                             sfs::format::CkptPartName(newest.ckpt_seq_, 0),
                             clio::run::PoolQuery::Local());
  d.Wait();
  REQUIRE(d->GetReturnCode() == 0);
}

/**
 * Child, after the recovery: every file of both batches is intact.
 * @param c the client (attached)
 * @param v the namespace view
 */
void CkptBreakVerifyChild(sfs::Client *c, ns::View &v) {
  for (int i = 0; i < kCkptFiles; ++i) {
    ns::Attr a;
    INFO("file " << i);
    REQUIRE(v.Lookup("/cb/f" + std::to_string(i), &a) == 0);
    REQUIRE(a.size == 3000);
    std::vector<char> got(3000, 0);
    REQUIRE(c->Read(a.id, 0, got.data(), got.size()) == 3000);
    REQUIRE(got == Pattern(3000, 100 + i));
  }
  ns::FsckReport rep;
  REQUIRE(v.Fsck(&rep));
}

/**
 * Child, truncate phase: write 2.5 MiB, fsync, record the id, then shrink to
 * 100 bytes and die inside the shrink, after the shrink is logged and before
 * its pages are dropped. The stale pages stay behind.
 * @param c the client (attached)
 * @param v the namespace view
 */
void TruncDieChild(sfs::Client *c, ns::View &v) {
  const u64 id = CreateFile(v, "/t.bin");
  const std::vector<char> bytes = Pattern(kHoleOff + kHoleTail, 12);
  REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) ==
          static_cast<std::int64_t>(bytes.size()));
  REQUIRE(c->Fsync(id) == 0);
  WriteIdFile(id);
  ns::detail::NsCrash().point_ = ns::detail::kNsCpTruncPages;
  ns::detail::NsCrash().left_ = 1;
  (void)c->Truncate(id, 100);
  _exit(3);  // not reached: the shrink killed this process
}

/**
 * Child, verify phase: the shrink survived (100 bytes). Growing the file
 * exposes only zeros: the stale bytes past 100 never come back.
 * @param c the client (attached)
 * @param v the namespace view
 */
void TruncVerifyChild(sfs::Client *c, ns::View &v) {
  const u64 id = ReadIdFile();
  ns::Attr a;
  REQUIRE(v.StatId(id, &a));
  REQUIRE(a.size == 100);
  const std::vector<char> head = Pattern(kHoleOff + kHoleTail, 12);
  CheckBytes(c, id, std::vector<char>(head.begin(), head.begin() + 100));
  const u64 grown = 3 * kMiB;
  REQUIRE(c->Truncate(id, grown) == 0);
  std::vector<char> want(head.begin(), head.begin() + 100);
  want.resize(grown, '\0');
  CheckBytes(c, id, want);
}

/**
 * Child, gc phase: write a file, fsync it, unlink it, and fsync the root so
 * the unlink is durable. The runtime is armed to die right after the free
 * is durable and before its data is deleted (a leaked data tag).
 * @param c the client (attached)
 * @param v the namespace view
 */
void GcUnlinkChild(sfs::Client *c, ns::View &v) {
  const u64 id = CreateFile(v, "/h.bin");
  const std::vector<char> bytes = Pattern(100, 22);
  REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) ==
          static_cast<std::int64_t>(bytes.size()));
  REQUIRE(c->Fsync(id) == 0);
  WriteIdFile(id);
  REQUIRE(v.Unlink("/h.bin", 2) == 0);
  (void)c->FsyncDir(v.GetRoot()->root_id_);  // the runtime may die here
}

/**
 * Child, verify phase: the unlinked file is gone, and recovery deleted its
 * leaked data tag (its page 0 is absent).
 * @param c the client (attached)
 * @param v the namespace view
 */
void GcVerifyChild(sfs::Client *c, ns::View &v) {
  (void)c;
  const u64 id = ReadIdFile();
  REQUIRE_FALSE(Held(v, id));
  const std::string tag = clio::cte::single_fs::format::DataTagName(
      SfsPool().ToU64(), id);
  REQUIRE_FALSE(PageExists(tag, "0"));
}

/**
 * Child, unlink phase for the crash case: an fsynced file, then unlinked
 * without fsync. The runtime dies at a journal put, before the sync.
 * @param c the client (attached)
 * @param v the namespace view
 */
void UnlinkUnsyncedChild(sfs::Client *c, ns::View &v) {
  const u64 id = CreateFile(v, "/f.bin");
  const std::vector<char> bytes = Pattern(kHoleOff + kHoleTail, 20);
  REQUIRE(c->Write(id, 0, bytes.data(), bytes.size()) ==
          static_cast<std::int64_t>(bytes.size()));
  REQUIRE(c->Fsync(id) == 0);
  WriteIdFile(id);
  REQUIRE(v.Unlink("/f.bin", 2) == 0);
}

/**
 * Child, verify phase after a crash between a journal put and its sync: the
 * file is either still named with its exact bytes, or gone. Never named
 * with its data deleted.
 * @param c the client (attached)
 * @param v the namespace view
 */
void UnlinkCrashVerifyChild(sfs::Client *c, ns::View &v) {
  const u64 id = ReadIdFile();
  ns::Attr a;
  if (v.Lookup("/f.bin", &a) == 0) {
    REQUIRE(a.id == id);
    CheckBytes(c, id, Pattern(kHoleOff + kHoleTail, 20));
  } else {
    REQUIRE_FALSE(Held(v, id));
  }
}


/** Threads of the concurrent extending-writer phase (#1441). */
constexpr int kMtThreads = 16;
/** Writes each thread makes. */
constexpr int kMtRounds = 12;
/** Bytes of one write: not page aligned, so writes straddle pages. */
constexpr size_t kMtChunk = 48 * 1024 + 13;

/**
 * Child, concurrent extending writers (#1441): kMtThreads threads write
 * disjoint chunks of one file, round by round, so almost every write
 * extends the file past bytes another thread has put but not yet sized.
 * Every byte must read back as written.
 * @param c the client (attached)
 * @param v the namespace view
 */
void MtExtendChild(sfs::Client *c, ns::View &v) {
  const u64 id = CreateFile(v, "/mt.bin");
  const size_t total = kMtChunk * kMtThreads * kMtRounds;
  const std::vector<char> want = Pattern(total, 31);
  std::vector<std::thread> threads;
  std::atomic<int> bad{0};
  for (int t = 0; t < kMtThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int k = 0; k < kMtRounds; ++k) {
        const size_t off = (size_t(k) * kMtThreads + size_t(t)) * kMtChunk;
        if (c->Write(id, off, want.data() + off, kMtChunk) !=
            static_cast<std::int64_t>(kMtChunk)) {
          bad.fetch_add(1);
        }
      }
    });
  }
  for (auto &th : threads) th.join();
  REQUIRE(bad.load() == 0);
  ns::Attr a;
  REQUIRE(v.StatId(id, &a));
  REQUIRE(a.size == total);
  std::vector<char> got(total, 0);
  REQUIRE(c->Read(id, 0, got.data(), got.size()) ==
          static_cast<std::int64_t>(total));
  size_t first_bad = total;
  for (size_t i = 0; i < total; ++i) {
    if (got[i] != want[i]) {
      first_bad = i;
      break;
    }
  }
  INFO("first wrong byte at " << first_bad << " of " << total);
  REQUIRE(first_bad == total);
}

/**
 * Run one NsOpTask on this node's instance through the runtime (the path
 * hash_fs takes to another node) and wait for it.
 * @param c the client
 * @param t the filled task
 * @return the task after it completed
 */
clio::run::Future<sfs::NsOpTask> RunNsOp(sfs::Client *c,
                                         clio::run::shared_ptr<sfs::NsOpTask> t) {
  auto f = c->SendNsOp(t);
  f.Wait();
  REQUIRE(f->GetReturnCode() == 0);
  return f;
}

/**
 * Child, the instance primitives as runtime tasks (NsOpTask): every op
 * agrees with the shared-memory view it changes.
 * @param c the client (attached)
 * @param v the namespace view
 */
void NsOpChild(sfs::Client *c, ns::View &v) {
  const auto q = clio::run::PoolQuery::Local();
  const u64 root = ns::RootInodeId(v.Instance());
  auto t = c->NewNsOp(q, sfs::kNsCreateAt);
  t->parent_ = root;
  t->name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, std::string("d"));
  t->type_ = ns::kSfsTypeDir;
  t->mode_ = 0750;
  t->excl_ = 1;
  t->now_ = 5;
  auto f = RunNsOp(c, t);
  REQUIRE(f->err_ == 0);
  REQUIRE(f->created_ == 1);
  const u64 dir = f->attr_.id;
  REQUIRE(f->attr_.type == ns::kSfsTypeDir);
  ns::Attr a;
  REQUIRE(v.Lookup("/d", &a) == 0);
  REQUIRE(a.id == dir);
  REQUIRE(a.mode == 0750);
  // Files under it, then the duplicate.
  const std::vector<std::pair<std::string, clio::run::u32>> creates = {
      {"x", 0}, {"y", 0}, {"x", EEXIST}};
  for (const auto &[n, want] : creates) {
    auto c1 = c->NewNsOp(q, sfs::kNsCreateAt);
    c1->parent_ = dir;
    c1->name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, n);
    c1->type_ = ns::kSfsTypeFile;
    c1->mode_ = 0644;
    c1->excl_ = 1;
    c1->now_ = 6;
    auto g = RunNsOp(c, c1);
    REQUIRE(g->err_ == want);
    REQUIRE(g->created_ == (want == 0 ? 1u : 0u));
  }
  auto get = c->NewNsOp(q, sfs::kNsEntryGet);
  get->parent_ = dir;
  get->name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, std::string("y"));
  auto gy = RunNsOp(c, get);
  REQUIRE(gy->err_ == 0);
  REQUIRE(v.Lookup("/d/y", &a) == 0);
  REQUIRE(gy->child_ == a.id);
  REQUIRE(gy->type_ == ns::kSfsTypeFile);
  auto lst = c->NewNsOp(q, sfs::kNsEntryList);
  lst->parent_ = dir;
  auto gl = RunNsOp(c, lst);
  REQUIRE(gl->err_ == 0);
  std::vector<ns::DirEnt> ents;
  REQUIRE(sfs::DecodeDirEnts(gl->list_.str(), &ents));
  REQUIRE(ents.size() == 2);
  auto ch = c->NewNsOp(q, sfs::kNsChmod);
  ch->id_ = a.id;
  ch->mode_ = 0600;
  ch->now_ = 7;
  REQUIRE(RunNsOp(c, ch)->err_ == 0);
  auto st = c->NewNsOp(q, sfs::kNsStat);
  st->id_ = a.id;
  auto gs = RunNsOp(c, st);
  REQUIRE(gs->err_ == 0);
  REQUIRE(gs->attr_.mode == 0600);
  auto un = c->NewNsOp(q, sfs::kNsUnlinkAt);
  un->parent_ = dir;
  un->name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, std::string("y"));
  un->now_ = 8;
  auto gu = RunNsOp(c, un);
  REQUIRE(gu->err_ == 0);
  REQUIRE(gu->child_ == a.id);
  REQUIRE(v.Lookup("/d/y", &a) == ENOENT);
  auto miss = c->NewNsOp(q, sfs::kNsStat);
  miss->id_ = ns::MakeInodeId(v.Instance(), 999999);
  REQUIRE(RunNsOp(c, miss)->err_ == ENOENT);
  ns::FsckReport rep;
  REQUIRE(v.Fsck(&rep));
}

/**
 * The hash_fs client of the test: kHashInstances instances on this node,
 * all reached through tasks except instance 0 (shared memory).
 * @return the client
 */
clio::cte::hash_fs::SfsFederation HashClient() {
  std::vector<clio::cte::hash_fs::Member> members;
  for (int k = 0; k < kHashInstances; ++k) {
    members.push_back(
        {clio::run::PoolId::FromString("580." + std::to_string(k)),
         clio::run::PoolQuery::Local()});
  }
  return clio::cte::hash_fs::SfsFederation(std::move(members), 0);
}

/** The hash_fs test tree: directories, then files in each, by name. */
const std::vector<std::string> &HashDirs() {
  static const std::vector<std::string> d = {"/a", "/a/b", "/c", "/a/b/deep"};
  return d;
}

/**
 * The names each test directory holds after the build phase (files f0..f29
 * minus every third, plus its subdirectories).
 * @param dir the directory
 * @return its expected entries, sorted
 */
std::vector<std::string> HashExpect(const std::string &dir) {
  std::vector<std::string> out;
  for (int i = 0; i < 30; ++i) {
    if (i % 3 != 0) out.push_back("f" + std::to_string(i));
  }
  for (const std::string &d : HashDirs()) {
    const size_t slash = d.rfind('/');
    const std::string parent = slash == 0 ? "/" : d.substr(0, slash);
    if (parent == dir) out.push_back(d.substr(slash + 1));
  }
  std::sort(out.begin(), out.end());
  return out;
}

/**
 * Check every test directory lists exactly what HashExpect says, every
 * name resolves, and each instance's namespace passes fsck.
 * @param h the hash_fs client
 */
void HashCheckTree(clio::cte::hash_fs::SfsFederation &h) {
  std::vector<std::string> dirs = HashDirs();
  dirs.push_back("/");
  for (const std::string &dir : dirs) {
    std::vector<ns::DirEnt> ents;
    REQUIRE(h.Readdir(dir, &ents) == 0);
    std::vector<std::string> names;
    for (const ns::DirEnt &e : ents) names.push_back(e.name);
    std::sort(names.begin(), names.end());
    INFO("dir " << dir);
    REQUIRE(names == HashExpect(dir));
    for (const ns::DirEnt &e : ents) {
      ns::Attr a;
      const std::string path = (dir == "/" ? "" : dir) + "/" + e.name;
      REQUIRE(h.Lookup(path, &a) == 0);
      REQUIRE(a.id == e.id);
    }
  }
  ns::Attr a;
  REQUIRE(h.Lookup("/a/f1", &a) == 0);
  REQUIRE(a.mode == 0600);  // the chmod of the build phase
  for (int k = 0; k < kHashInstances; ++k) {
    sfs::Client c(clio::run::PoolId::FromString("580." + std::to_string(k)));
    auto v = WaitAttach(&c);
    REQUIRE(v != nullptr);
    REQUIRE(v->Instance() == static_cast<clio::run::u32>(k));
    ns::FsckReport rep;
    INFO("instance " << k);
    REQUIRE(v->Fsck(&rep));
  }
}

/**
 * Child, hash_fs over kHashInstances instances: build a tree, check the
 * entries spread over the instances, and the path operations agree.
 * @param c the client of instance 0 (unused: the hash_fs client binds all)
 * @param v instance 0's view
 */
void HashBuildChild(sfs::Client *c, ns::View &v) {
  (void)c;
  auto h = HashClient();
  REQUIRE(h.Size() == static_cast<clio::run::u32>(kHashInstances));
  for (const std::string &d : HashDirs()) {
    REQUIRE(h.Mkdir(d, 0755, 0, 0, 1) == 0);
  }
  REQUIRE(h.Mkdir("/a", 0755, 0, 0, 1) == EEXIST);
  std::vector<std::string> dirs = HashDirs();
  dirs.push_back("/");
  std::vector<int> per_instance(kHashInstances, 0);
  for (const std::string &dir : dirs) {
    ns::Attr da;
    REQUIRE(h.Lookup(dir, &da) == 0);
    for (int i = 0; i < 30; ++i) {
      const std::string name = "f" + std::to_string(i);
      const std::string path = (dir == "/" ? "" : dir) + "/" + name;
      ns::Attr a;
      bool created = false;
      REQUIRE(h.Create(path, 0644, 0, 0, true, 2, &a, &created) == 0);
      REQUIRE(created);
      // The inode lives with its entry.
      REQUIRE(clio::cte::hash_fs::SfsFederation::InodeInstance(a.id) ==
              h.EntryInstance(da.id, name));
      per_instance[h.EntryInstance(da.id, name)]++;
      ns::Attr again;
      REQUIRE(h.Create(path, 0644, 0, 0, false, 3, &again, &created) == 0);
      REQUIRE_FALSE(created);
      REQUIRE(again.id == a.id);
    }
  }
  for (int k = 0; k < kHashInstances; ++k) {
    INFO("instance " << k << " holds " << per_instance[k]);
    REQUIRE(per_instance[k] > 0);  // the entries spread
  }
  ns::Attr a;
  REQUIRE(h.Lookup("/nope", &a) == ENOENT);
  REQUIRE(h.Lookup("/a/f1/x", &a) == ENOTDIR);
  bool created = false;
  REQUIRE(h.Create("/a/f1/x", 0644, 0, 0, true, 4, &a, &created) == ENOTDIR);
  REQUIRE(h.Unlink("/a", 4) == EISDIR);
  for (const std::string &dir : dirs) {
    for (int i = 0; i < 30; i += 3) {
      const std::string path =
          (dir == "/" ? "" : dir) + "/f" + std::to_string(i);
      REQUIRE(h.Unlink(path, 5) == 0);
      REQUIRE(h.Lookup(path, &a) == ENOENT);
    }
  }
  REQUIRE(h.Chmod("/a/f1", 0600, 6) == 0);
  REQUIRE(h.Chown("/a/f2", 5, ns::kNoChange, 6) == 0);
  REQUIRE(h.Lookup("/a/f2", &a) == 0);
  REQUIRE(a.uid == 5);
  // Wait until every instance's journal holds it all, so the kill that
  // follows tests recovery rather than the unsynced tail.
  for (int k = 0; k < kHashInstances; ++k) {
    sfs::Client ck(clio::run::PoolId::FromString("580." + std::to_string(k)));
    auto vk = WaitAttach(&ck);
    REQUIRE(vk != nullptr);
    auto sync = ck.AsyncSync(vk->PushedSeq(), 60000.0);
    sync.Wait();
    REQUIRE(sync->GetReturnCode() == 0);
  }
  (void)v;
  HashCheckTree(h);
}

/**
 * Child, after the runtime was killed and recovered: the tree is intact on
 * every instance (fragment anchors rebuilt from checkpoints and journals).
 * @param c unused
 * @param v unused
 */
void HashVerifyChild(sfs::Client *c, ns::View &v) {
  (void)c;
  (void)v;
  auto h = HashClient();
  HashCheckTree(h);
}

/**
 * Child, a write racing a truncate (DESIGN.md section 6): the truncate runs
 * between the write's size check and its put, so the put lands after the
 * shrink's cleanup, past the new size. Growing the file again must read
 * zeros there: the write may be ordered before the truncate, never left
 * behind it. Once to size 0, once to mid-page (the tail-zeroing path).
 * @param c the client (attached)
 * @param v the namespace view
 */
void WriteTruncRaceChild(sfs::Client *c, ns::View &v) {
  const u64 page = sfs::kSfsPageSize;
  const u64 full = 3 * page;
  const u64 cuts[] = {0, page + 50};
  int round = 0;
  for (const u64 cut : cuts) {
    const u64 id = CreateFile(v, "/wtr" + std::to_string(round++) + ".bin");
    const std::vector<char> old_bytes = Pattern(full, 41);
    REQUIRE(c->Write(id, 0, old_bytes.data(), full) ==
            static_cast<std::int64_t>(full));
    int trc = -1;
    ns::detail::NsTestHookOnce(ns::detail::kNsCpWritePutBefore, [&]() {
      trc = c->Truncate(id, cut);
    });
    const std::vector<char> late = Pattern(4096, 43);
    REQUIRE(c->Write(id, page + 100, late.data(), late.size()) == 4096);
    REQUIRE(trc == 0);
    ns::Attr a;
    REQUIRE(v.StatId(id, &a));
    REQUIRE(a.size == cut);
    REQUIRE(c->Truncate(id, full) == 0);
    std::vector<char> got(full, 1);
    REQUIRE(c->Read(id, 0, got.data(), full) ==
            static_cast<std::int64_t>(full));
    size_t first_bad = full;
    for (size_t i = 0; i < full; ++i) {
      const char want = i < cut ? old_bytes[i] : 0;
      if (got[i] != want) {
        first_bad = i;
        break;
      }
    }
    INFO("cut " << cut << ": first wrong byte at " << first_bad);
    REQUIRE(first_bad == full);
  }
}

/**
 * Driver: one phase in a live runtime, the runtime killed or armed to die
 * at a named point, a restart with recovery, then a verify phase.
 * @param phase the first child phase
 * @param crash_at CLIO_SFS_CRASH_AT for the first runtime ("" for none)
 * @param verify the child phase run after the restart
 * @param settle_ms time given to the runtime before the kill (0 for none)
 */
void RunCrashRestart(const std::string &phase, const std::string &crash_at,
                     const std::string &verify, int settle_ms) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kIdFileEnv, (work / "unlink_id.txt").string(), 1);
  const unsigned port = Port();
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_crash_first.log").string(), 1);
    if (!crash_at.empty()) {
      ctp::SystemInfo::Setenv("CLIO_SFS_CRASH_AT", crash_at, 1);
    }
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(phase, work, /*expect_exit=*/false) == 0);
    if (settle_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
    }
    if (!crash_at.empty()) {
      REQUIRE(WaitDaemonExit(&server, 20000));  // the armed point killed it
    }
    server.Stop();  // a no-op for a runtime that already died
  }
  ctp::SystemInfo::Unsetenv("CLIO_SFS_CRASH_AT");
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_crash_recovered.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(port, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(verify, work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}


/**
 * Driver: a live runtime runs the given child phases in order; each must
 * pass. The runtime is then stopped gracefully.
 * @param phases the child phases
 */
void RunPhaseCycle(const std::vector<std::string> &phases) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (work / "runtime_phases.log").string(), 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(Port()));
  REQUIRE(server.WaitForReady());
  for (const std::string &p : phases) REQUIRE(RunPhase(p, work) == 0);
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
  } else if (phase == "trunc_die") {
    TruncDieChild(&c, *v);
  } else if (phase == "trunc_verify") {
    TruncVerifyChild(&c, *v);
  } else if (phase == "gc_unlink") {
    GcUnlinkChild(&c, *v);
  } else if (phase == "gc_verify") {
    GcVerifyChild(&c, *v);
  } else if (phase == "unlink_unsynced") {
    UnlinkUnsyncedChild(&c, *v);
  } else if (phase == "unlink_crash_verify") {
    UnlinkCrashVerifyChild(&c, *v);
  } else if (phase == "hash_build") {
    HashBuildChild(&c, *v);
  } else if (phase == "hash_verify") {
    HashVerifyChild(&c, *v);
  } else if (phase == "destroy_drain") {
    DestroyDrainChild(&c, *v);
  } else if (phase == "destroy_drain_verify") {
    DestroyDrainVerifyChild(&c, *v);
  } else if (phase == "ckpt_break") {
    CkptBreakChild(&c, *v);
  } else if (phase == "ckpt_break_verify") {
    CkptBreakVerifyChild(&c, *v);
  } else if (phase == "nsop") {
    NsOpChild(&c, *v);
  } else if (phase == "write_trunc_race") {
    WriteTruncRaceChild(&c, *v);
  } else if (phase == "mt_extend") {
    MtExtendChild(&c, *v);
  } else if (phase == "unlink_close") {
    UnlinkCloseChild(&c, *v);
  } else if (phase == "unlink_die") {
    UnlinkDieChild(&c, *v);
  } else if (phase == "unlink_gone") {
    UnlinkGoneChild(*v);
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

TEST_CASE("single_fs: unlinked open files: last close, rename over, dead client",
          "[sfs][persist]") {
  RunUnlinkLiveCycle();
}

TEST_CASE("single_fs: a shrink killed before its page cleanup: growing reads zeros",
          "[sfs][persist][crash]") {
  RunCrashRestart("trunc_die", "", "trunc_verify", 1500);
}

TEST_CASE("single_fs: recovery garbage-collects the data of a freed file",
          "[sfs][persist][crash]") {
  RunCrashRestart("gc_unlink", "free_pending:1", "gc_verify", 0);
}

TEST_CASE("single_fs: a crash between a journal put and its sync is consistent",
          "[sfs][persist][crash]") {
  RunCrashRestart("unlink_unsynced", "flush_put:1", "unlink_crash_verify", 0);
}

TEST_CASE("single_fs: an unlinked open file is freed by recovery after a kill",
          "[sfs][persist]") {
  RunUnlinkCrashCycle();
}

TEST_CASE("single_fs: concurrent extending writers lose no bytes (#1441)",
          "[sfs][persist][mt]") {
  RunPhaseCycle({"mt_extend"});
}

TEST_CASE("single_fs: destroying the pool while a drain is suspended",
          "[sfs][persist]") {
  // Every journal flush waits 1.5 s between reading the ring and its put.
  ctp::SystemInfo::Setenv("CLIO_SFS_TEST_FLUSH_DELAY_US", "1500000", 1);
  RunCrashRestart("destroy_drain", "", "destroy_drain_verify", 200);
  ctp::SystemInfo::Unsetenv("CLIO_SFS_TEST_FLUSH_DELAY_US");
}

TEST_CASE("single_fs: a lost checkpoint falls back to the older superblock",
          "[sfs][persist][crash]") {
  RunCrashRestart("ckpt_break", "", "ckpt_break_verify", 500);
}

TEST_CASE("single_fs: namespace primitives as runtime tasks",
          "[sfs][persist][prim]") {
  RunPhaseCycle({"nsop"});
}

TEST_CASE("hash_fs: a tree over 3 instances survives a killed runtime",
          "[sfs][persist][hash]") {
  ctp::SystemInfo::Setenv(kHashInstancesEnv, std::to_string(kHashInstances),
                          1);
  RunCrashRestart("hash_build", "", "hash_verify", 1500);
  ctp::SystemInfo::Unsetenv(kHashInstancesEnv);
}

TEST_CASE("single_fs: a write racing a truncate leaves no stale bytes",
          "[sfs][persist][mt]") {
  RunPhaseCycle({"write_trunc_race"});
}

SIMPLE_TEST_MAIN()
