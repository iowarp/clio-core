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
 * @file test_single_fs.cc
 * single_fs (the FUSE daemon's in-process namespace, sfs::Fs) against a
 * live runtime with a persistent CTE core pool. Each phase runs in a child
 * process of this binary, the way the FUSE daemon is a process of its own:
 *   - ns: every namespace operation, remounted between steps;
 *   - dir: a directory past several block splits, readdir by cookie;
 *   - evict: a tiny memory budget, thousands of files, all still reachable;
 *   - holes: random writes by several threads into files that are one hole;
 *     no written byte is ever answered as a hole, and a second mount of the
 *     same name is refused;
 *   - kill: the daemon is SIGKILLed mid-workload; what it fsynced survives;
 *   - runtime kill: the runtime dies after an fsync; restarted with
 *     recovery, the fsynced state is there.
 */

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/single_fs/fs.h"
#include "clio_cte/single_fs/written_map.h"
#include "clio_cte/shm_singlefs/data_cache.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
namespace sfs = clio::cte::single_fs;
using sfs::u32;
using sfs::u64;

namespace {

constexpr const char *kPhaseEnv = "CLIO_SINGLE_FS_TEST_PHASE";
constexpr const char *kStorageEnv = "SFS_TEST_STORAGE_DIR";
constexpr const char *kCorePoolId = "512.0";
/** The shm write-through cache over the core (SFS_TEST_SHM_CACHE=1). */
constexpr const char *kCachePoolId = "568.0";

/** @return true when the tests run single_fs over the shm data cache */
bool UseShmCache() {
  return ctp::SystemInfo::Getenv("SFS_TEST_SHM_CACHE") == "1";
}
/** The kill phase's record of what it fsynced (written after each fsync). */
constexpr const char *kDeferredEnv = "SFS_TEST_DEFERRED_SYNCS";
/** Set: phases mount with Options::convert_old and small batches. */
constexpr const char *kConvertEnv = "SFS_TEST_CONVERT";
/** Set: the conversion's batch in MiB (1 if not set). */
constexpr const char *kBatchEnv = "SFS_TEST_CONVERT_BATCH";
/** Set: the store's name. */
constexpr const char *kNameEnv = "SFS_TEST_NAME";
/** Page that PhaseLosePage adds; no file here is long enough to have it. */
constexpr const char *kLostPage = "987654";
constexpr const char *kWorkEnv = "CLIO_SINGLE_FS_TEST_WORK";
constexpr const char *kLedgerEnv = "CLIO_SINGLE_FS_TEST_LEDGER";
/** Set: write-backs run back to back, see Opts. */
constexpr const char *kRoundsEnv = "SFS_TEST_ROUNDS";
/**
 * Bytes the kill phase may ledger across all of its rounds before it
 * switches to small files. The rounds never delete what they keep and the
 * runtime's tier is 512 MB: unbounded, a runner with cheap fsyncs filled it
 * by the fourth round and fsync rightly answered ENOSPC (#1542).
 */
constexpr u64 kKillDataBudget = 128ull << 20;

/** Deterministic bytes of file `seed`. */
std::string Pattern(size_t n, int seed) {
  std::string v(n, '\0');
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<char>((i * 31 + static_cast<size_t>(seed) * 7) % 251);
  }
  return v;
}

fs::path WorkDir() {
  const std::string base = ctp::SystemInfo::Getenv(kStorageEnv);
  const fs::path parent =
      base.empty() ? fs::temp_directory_path() : fs::path(base);
  return parent / ("single_fs_test_" + std::to_string(getpid()));
}

unsigned Port() { return 14000u + static_cast<unsigned>(getpid() % 4000); }

/** Runtime config: one persistent core pool, plus the shm cache over it
 *  when SFS_TEST_SHM_CACHE=1. */
/** @return whether the test runs the core with fsync_mode "deferred" */
bool DeferredSyncs() {
  return !ctp::SystemInfo::Getenv(kDeferredEnv).empty();
}

std::string WriteConfig(const fs::path &work) {
  auto p = [&work](const char *name) { return (work / name).generic_string(); };
  const std::string yaml = p("single_fs.yaml");
  std::ofstream f(yaml);
  f << "compose:\n"
       "  - mod_name: clio_cte_core\n"
       "    pool_name: single_fs_core\n"
       "    pool_query: local\n"
       "    pool_id: \"" << kCorePoolId << "\"\n"
       "    durability: persistent\n"
       "    storage:\n"
       "      - path: \"" << p("core_tier.dat") << "\"\n"
       "        bdev_type: file\n"
       "        capacity_limit: 512mb\n"
       "        score: 1.0\n"
       "        persistence_level: long_term\n"
       "    performance:\n"
       "      metadata_log_path: \"" << p("core_meta") << "\"\n"
       "      fsync_mode: "
    << (DeferredSyncs() ? "deferred" : "durable") << "\n";
  if (UseShmCache()) {
    f << "  - mod_name: clio_cte_core_shm_cache_writethru\n"
         "    pool_name: single_fs_shm_cache\n"
         "    pool_query: local\n"
         "    pool_id: \"" << kCachePoolId << "\"\n"
         "    next_pool_id: \"" << kCorePoolId << "\"\n"
         "    md_only: false\n"
         "    capacity: \"256M\"\n"
         "    max_blobs: 65536\n";
  }
  return yaml;
}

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

/** Print a child's log into the test output. */
void DumpLog(const std::string &log) {
  std::ifstream in(log);
  std::string line;
  while (std::getline(in, line)) INFO("  child| " << line);
}

/** The runtime the phases run against (set by Runtime::Start). */
clio::run::test::RuntimeServer *g_server = nullptr;

/**
 * Say whether the runtime is still alive and print its threads, its sanitizer
 * report and the end of its log. A phase that fails because the runtime died or
 * hung says so nowhere else (#1574).
 */
void DumpRuntime() {
  if (g_server == nullptr) return;
  INFO("  runtime| " << (g_server->IsRunning() ? "alive"
                                              : g_server->ExitDescription()));
  std::istringstream in(g_server->ThreadReport() +
                        g_server->SanitizerReports() +
                        clio::run::test::RuntimeServer::LogTail(200));
  std::string line;
  while (std::getline(in, line)) INFO("  runtime| " << line);
}

/** How long a phase may take until its ledger has the lines waited for (ms). */
constexpr int kFirstLedgerLineMs = 120000;

/**
 * Wait until a child ledgered some lines, on a slow machine well after its
 * start: a kill before that leaves too little to verify. Ends early if the child
 * does. (WaitForChild is no use here: it kills the child when time is up.)
 * @param proc the child
 * @param ledger path of its ledger
 * @param lines how many it must add
 */
void WaitForLedger(const ctp::SpawnedProcess &proc, const std::string &ledger,
                   long lines) {
  auto count = [&ledger]() -> long {
    std::ifstream in(ledger);
    return std::count(std::istreambuf_iterator<char>(in),
                      std::istreambuf_iterator<char>(), '\n');
  };
  const long want = count() + lines;
  const auto end = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(kFirstLedgerLineMs);
  while (count() < want && std::chrono::steady_clock::now() < end &&
         !ctp::SystemInfo::IsProcessGone(proc.pid)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

/**
 * Run a phase in a child process.
 * @param kill_after_ms > 0: SIGKILL the child after this long
 * @param ledger if given, that time starts once the child has added `lines`
 *  lines to this file
 * @param lines see `ledger`
 * @return its exit code (0 when killed as planned)
 */
int RunPhase(const std::string &phase, const fs::path &work,
             int kill_after_ms = 0, const std::string &ledger = "",
             long lines = 1) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  ctp::SystemInfo::Setenv(kWorkEnv, work.string(), 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  const auto t0 = std::chrono::steady_clock::now();
  int rc = 0;
  if (kill_after_ms > 0) {
    ctp::SpawnedProcess proc =
        ctp::SystemInfo::SpawnProcess(SINGLE_FS_TEST_EXE, {"[single_fs_child]"}, log);
    if (!proc.valid) return -1;
    if (!ledger.empty()) WaitForLedger(proc, ledger, lines);
    if (ctp::SystemInfo::WaitForChild(proc, kill_after_ms, &rc)) {
      rc = rc == 0 ? -4 : rc;  // it was meant to still be running
    } else {
      ctp::SystemInfo::TerminateChild(proc, 0);  // SIGKILL, no grace
      rc = 0;
    }
  } else {
    rc = RunToCompletion(SINGLE_FS_TEST_EXE, {"[single_fs_child]"}, log, 600);
  }
  ctp::SystemInfo::Unsetenv(kPhaseEnv);
  // Printed for passing runs too, so CI logs show where the time went.
  std::cout << "  [timing] phase " << phase << ": "
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count()
            << " ms" << std::endl;
  // A child killed where the test asked for it did not fail. (The dump takes
  // minutes: gdb reads every library's symbols.)
  const bool planned =
      rc == 137 && !ctp::SystemInfo::Getenv("CLIO_TEST_KILL_AT").empty();
  if (rc != 0 && !planned) {
    DumpLog(log);
    DumpRuntime();
  }
  return rc;
}

/** Start a runtime over `work`; recover = reopen the existing storage. */
struct Runtime {
  clio::run::test::RuntimeServer server;
  Runtime() = default;
  ~Runtime() {
    if (g_server == &server) g_server = nullptr;
  }
  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;
  bool Start(const fs::path &work, bool recover, const std::string &tag) {
    ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
    ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
    ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
    ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / ("runtime_" + tag + ".log")).string(), 1);
    ctp::SystemInfo::Setenv("CLIO_ALLOW_PTRACE", "1", 1);  // ThreadReport
    if (!server.Start(Port(), "127.0.0.1", false, false, recover)) return false;
    g_server = &server;
    const bool ready = server.WaitForReady();
    if (!ready) DumpRuntime();
    return ready;
  }
  void Stop(const fs::path &work) {
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "5000"},
                          (work / "stop.log").string(), 120);
    for (int i = 0; i < 300 && server.IsRunning(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    server.Stop();
  }
};

/** Run phases in order against one runtime. */
void RunPhases(const std::vector<std::string> &phases) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  Runtime rt;
  REQUIRE(rt.Start(work, false, "first"));
  for (const auto &p : phases) {
    INFO("phase " << p);
    REQUIRE(RunPhase(p, work) == 0);
  }
  rt.Stop(work);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

// ---------------------------------------------------------------------------
// Child-side helpers.

sfs::Options Opts(size_t cache = 64u << 20) {
  sfs::Options o;
  o.core = clio::run::PoolId::FromString(UseShmCache() ? kCachePoolId
                                                      : kCorePoolId);
  const std::string name = ctp::SystemInfo::Getenv(kNameEnv);
  o.name = name.empty() ? "single_fs_test" : name;
  o.cache_bytes = cache;
  o.flush_ms = 20;
  o.writeback_ms = 200;
  if (!ctp::SystemInfo::Getenv(kRoundsEnv).empty()) {
    // Background write-backs back to back, none cut short by the budget.
    o.cache_bytes = 64u << 20;
    o.flush_ms = o.writeback_ms = 5;
    o.writeback_rest_ms = 0;
  }
  if (!ctp::SystemInfo::Getenv(kConvertEnv).empty()) {
    o.convert_old = true;
    const std::string mib = ctp::SystemInfo::Getenv(kBatchEnv);
    o.convert_batch = (mib.empty() ? 1 : std::stoull(mib)) << 20;
  }
  return o;
}

/** Walk a path from the root (taking and dropping a lookup per step). */
int WalkByLookup(sfs::Fs &f, const std::string &path, sfs::Attr *out) {
  u64 cur = sfs::kRootIno;
  sfs::Attr a;
  int rc = f.GetAttr(cur, &a);
  size_t pos = 1;
  while (rc == 0 && pos < path.size()) {
    size_t next = path.find('/', pos);
    if (next == std::string::npos) next = path.size();
    rc = f.Lookup(cur, path.substr(pos, next - pos), &a);
    if (rc == 0) {
      f.Forget(a.ino, 1);
      cur = a.ino;
    }
    pos = next + 1;
  }
  if (rc == 0) *out = a;
  return rc;
}

/**
 * Resolve a path in one call, and check that a walk of single lookups gives
 * the same answer (the path must not change meanwhile).
 * @return 0, an errno, or -1 when the two disagree
 */
int Resolve(sfs::Fs &f, const std::string &path, sfs::Attr *out) {
  sfs::Attr one, steps;
  const int rc = f.Resolve(path, &one);
  if (WalkByLookup(f, path, &steps) != rc) return -1;
  if (rc != 0) return rc;
  if (one.ino != steps.ino || one.type != steps.type ||
      one.size != steps.size) {
    return -1;
  }
  // All of it is in memory now: the read that never waits agrees.
  sfs::Attr again;
  const int crc = f.Resolve(path, &again, /*cached=*/true);
  if (crc != sfs::Fs::kNotCached && (crc != 0 || again.ino != one.ino)) {
    return -1;
  }
  *out = one;
  return 0;
}

/** Create and keep no kernel reference (as after the kernel's forget). */
u64 Make(sfs::Fs &f, u64 parent, const std::string &name, u32 type,
         const std::string &target = "") {
  sfs::Attr a;
  bool created = false;
  const int rc =
      f.Create(parent, name, type, type == sfs::kTypeDir ? 0755 : 0644, 1000,
               1000, target, true, &a, &created);
  if (rc != 0 || !created) return 0;
  f.Forget(a.ino, 1);
  return a.ino;
}

/** All names of a directory via readdir in batches of `batch`. */
std::map<std::string, u64> List(sfs::Fs &f, u64 dir, size_t batch = 7) {
  std::map<std::string, u64> out;
  u64 after = 0;
  for (;;) {
    std::vector<sfs::DirItem> items;
    if (f.Readdir(dir, after, batch, &items) != 0) return {{"!err", 0}};
    if (items.empty()) break;
    for (const auto &it : items) {
      if (out.count(it.name) != 0) return {{"!dup " + it.name, 0}};
      if (it.cookie <= after) return {{"!order", 0}};
      out[it.name] = it.ino;
      after = it.cookie;
    }
  }
  return out;
}

std::string ReadAll(sfs::Fs &f, u64 ino) {
  sfs::Attr a;
  if (f.GetAttr(ino, &a) != 0) return "!getattr";
  std::string buf(a.size, '\0');
  const auto n = f.Read(ino, 0, buf.size(), buf.data());
  if (n < 0) return "!read";
  buf.resize(static_cast<size_t>(n));
  return buf;
}

#define CHK(cond)                                                    \
  do {                                                               \
    if (!(cond)) {                                                   \
      fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
              #cond);                                                \
      fflush(stderr);                                                \
      _exit(3);                                                      \
    }                                                                \
  } while (0)

/**
 * Mount @p f. Over the shm cache (SFS_TEST_SHM_CACHE=1) this is the
 * shm_singlefs mount: the store is connected to the cache segment first, and
 * the phase fails if it does not connect (the test would otherwise run the
 * task path and prove nothing about the shm data path).
 * @param f the namespace (not yet mounted)
 * @return Mount's result
 */
int MountFs(sfs::Fs &f) {
  if (UseShmCache()) {
    CHK(clio::cte::shm_singlefs::ConnectDataCache(&f));
  }
  return f.Mount();
}

/**
 * open(2) by path: what it creates, finds and refuses, and that a file
 * unlinked while open keeps its data until the handle is released.
 * @param f a mounted filesystem
 */
void CheckOpenPath(sfs::Fs &f) {
  sfs::Attr a;
  sfs::Attr b;
  CHK(f.OpenPath("/op", O_RDWR, 0600, 7, 8, &a) == ENOENT);
  CHK(f.OpenPath("/op", O_RDWR | O_CREAT | O_EXCL, 0640, 7, 8, &a) == 0);
  CHK(a.mode == 0640 && a.uid == 7 && a.gid == 8 && a.size == 0);
  CHK(f.OpenPath("/op", O_RDWR | O_CREAT | O_EXCL, 0600, 7, 8, &b) == EEXIST);
  CHK(f.OpenPath("/op/x", O_RDWR | O_CREAT, 0600, 7, 8, &b) == ENOTDIR);
  CHK(f.OpenPath("/none/x", O_RDWR | O_CREAT, 0600, 7, 8, &b) == ENOENT);
  CHK(f.OpenPath("/", O_RDONLY, 0, 7, 8, &b) == EINVAL);
  CHK(f.Write(a.ino, 0, "hello", 5) == 5);
  CHK(f.OpenPath("/op", O_RDWR | O_CREAT, 0600, 7, 8, &b) == 0);
  CHK(b.ino == a.ino && b.size == 5 && b.mode == 0640);
  f.Release(b.ino);
  CHK(f.OpenPath("/op", O_WRONLY | O_TRUNC, 0, 7, 8, &b) == 0);
  CHK(f.GetAttr(a.ino, &b) == 0 && b.size == 0);
  f.Release(a.ino);
  CHK(f.Write(a.ino, 0, "bye", 3) == 3);
  CHK(f.Unlink(sfs::kRootIno, "op") == 0);
  char buf[3] = {0, 0, 0};
  CHK(f.Read(a.ino, 0, 3, buf) == 3 && std::memcmp(buf, "bye", 3) == 0);
  f.Release(a.ino);
  CHK(f.GetAttr(a.ino, &b) == ENOENT);
}

/** Which pages are asked for ahead of small reads (ReadRuns). */
void CheckReadRuns() {
  clio::cte::core::ReadRuns runs;
  constexpr u64 kRec = 47008;
  u64 from = 0;
  // Reads that stay in one place are no run, however many.
  for (int i = 0; i < 100; ++i) {
    CHK(runs.Take(1, kRec, 5, 1000, 32, &from) == 0);
  }
  CHK(runs.Take(1, kRec, 6, 1000, 32, &from) == 0);
  CHK(runs.Take(1, kRec, 7, 1000, 32, &from) == 32 && from == 8);
  CHK(runs.Take(1, kRec, 7, 1000, 32, &from) == 0);  // asked for already
  CHK(runs.Take(1, kRec, 9, 1000, 32, &from) == 2 && from == 40);
  CHK(runs.Take(1, kRec, 8, 1000, 32, &from) == 0);  // a straggler
  CHK(runs.Take(1, kRec, 500, 1000, 32, &from) == 0);  // elsewhere: a new run
  CHK(runs.Take(2, kRec, 10, 1000, 32, &from) == 0);  // files are kept apart
  for (int i = 0; i < 8; ++i) (void)runs.Take(3, kRec, i, 10, 32, &from);
  CHK(runs.Take(3, kRec, 10, 10, 32, &from) == 0);  // never past the last page
  // Small reads between large ones are the kernel's read-ahead, no run.
  for (int i = 0; i < 64; ++i) {
    CHK(runs.Take(4, i % 4 == 3 ? 1u << 20 : 131072, i, 1000, 32, &from) == 0);
  }
}

/**
 * Small reads that move through a file get its bytes, also once the pages
 * ahead of them are asked for, and a page changed after that is read new.
 * @param f a mounted filesystem
 */
void CheckReadAhead(sfs::Fs &f) {
  constexpr size_t kSize = (12u << 20) + 777;
  constexpr size_t kRecord = 47008;
  std::string data = Pattern(kSize, 9);
  sfs::Attr a;
  CHK(f.OpenPath("/ahead", O_RDWR | O_CREAT, 0600, 7, 8, &a) == 0);
  CHK(f.Write(a.ino, 0, data.data(), kSize) ==
      static_cast<std::int64_t>(kSize));
  CHK(f.Fsync(a.ino) == 0);
  std::string buf(kRecord, 0);
  for (size_t off = 0; off < kSize; off += kRecord) {
    if (off / kRecord == 100) {  // in page 11, asked for by now
      const size_t at = (11u << 20) + 5;
      data.replace(at, 3, "new");
      CHK(f.Write(a.ino, at, "new", 3) == 3);
    }
    const size_t n = std::min(kRecord, kSize - off);
    CHK(f.Read(a.ino, off, kRecord, buf.data()) ==
        static_cast<std::int64_t>(n));
    CHK(std::memcmp(buf.data(), data.data() + off, n) == 0);
  }
  f.Release(a.ino);
  CHK(f.Unlink(sfs::kRootIno, "ahead") == 0);
}

// ---- phase: ns ----

void PhaseNs() {
  const std::string data = Pattern(3 * (1u << 20) + 4097, 1);
  u64 d = 0, f1 = 0, f2 = 0, sl = 0;
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    d = Make(f, sfs::kRootIno, "d", sfs::kTypeDir);
    CHK(d != 0);
    CHK(Make(f, sfs::kRootIno, "d", sfs::kTypeDir) == 0);  // EEXIST
    f1 = Make(f, d, "f1", sfs::kTypeFile);
    sl = Make(f, d, "s", sfs::kTypeSymlink, "/target/path");
    CHK(f1 != 0 && sl != 0);
    CHK(f.Open(f1, O_RDWR) == 0);
    CHK(f.Write(f1, 0, data.data(), data.size()) ==
        static_cast<std::int64_t>(data.size()));
    CHK(f.Append(f1, "tail", 4) == 4);
    CHK(f.Fsync(f1) == 0);
    f.Release(f1);
    sfs::Attr a;
    CHK(f.Link(f1, sfs::kRootIno, "hard", &a) == 0 && a.nlink == 2);
    f.Forget(f1, 1);
    CHK(f.SetXattr(f1, "user.k", std::string(5000, 'x'), 0) == 0);
    CHK(f.SetXattr(f1, "user.k", "v", 1) == EEXIST);
    CHK(f.Rename(d, "f1", d, "f1b", 0) == 0);
    f2 = Make(f, d, "f2", sfs::kTypeFile);
    CHK(f.Rename(d, "f2", d, "f1b", 1) == EEXIST);       // NOREPLACE
    CHK(f.Rename(d, "f2", sfs::kRootIno, "hard", 2) == 0);  // EXCHANGE
    CHK(f.Rmdir(sfs::kRootIno, "d") == ENOTEMPTY);
    f.Unmount();
  }
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    sfs::Attr a;
    CHK(Resolve(f, "/d/f1b", &a) == 0 && a.ino == f1);
    CHK(a.nlink == 2 && a.size == data.size() + 4);
    CHK(ReadAll(f, f1) == data + "tail");
    CHK(Resolve(f, "/d/f2", &a) == 0 && a.ino == f1);   // exchanged
    CHK(Resolve(f, "/hard", &a) == 0 && a.ino == f2);
    std::string t;
    CHK(f.Readlink(sl, &t) == 0 && t == "/target/path");
    std::string xv;
    CHK(f.GetXattr(f1, "user.k", &xv) == 0 && xv == std::string(5000, 'x'));
    auto names = List(f, d);
    CHK(names.size() == 3 && names.count("f1b") && names.count("f2") &&
        names.count("s"));
    // Shrink, then grow: the bytes past the cut read as zeros.
    CHK(f.Open(f1, O_RDWR) == 0);
    sfs::Attr in;
    in.size = 1000;
    CHK(f.SetAttr(f1, sfs::kSetSize, in, &a) == 0 && a.size == 1000);
    in.size = 5000;
    CHK(f.SetAttr(f1, sfs::kSetSize, in, &a) == 0 && a.size == 5000);
    const std::string got = ReadAll(f, f1);
    CHK(got.substr(0, 1000) == data.substr(0, 1000));
    CHK(got.substr(1000) == std::string(4000, '\0'));
    // Unlink while open: readable until release, freed after.
    CHK(f.Unlink(d, "f1b") == 0);
    CHK(f.Unlink(d, "f2") == 0);
    CHK(f.GetAttr(f1, &a) == 0 && a.nlink == 0);
    CHK(ReadAll(f, f1).size() == 5000);
    f.Release(f1);
    CHK(f.GetAttr(f1, &a) == ENOENT);
    CheckOpenPath(f);
    CheckReadRuns();
    CheckReadAhead(f);
    CHK(f.Unlink(d, "s") == 0);
    CHK(f.Rmdir(sfs::kRootIno, "d") == 0);
    CHK(Resolve(f, "/d", &a) == ENOENT);
    f.Unmount();
  }
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    sfs::Attr a;
    CHK(Resolve(f, "/d", &a) == ENOENT);
    CHK(Resolve(f, "/hard", &a) == 0 && a.ino == f2 && a.nlink == 1);
    CHK(List(f, sfs::kRootIno).size() == 1);
    f.Unmount();
  }
}

// ---- phase: dir (splits) ----

constexpr int kDirFiles = 5000;

void PhaseDir() {
  u64 d = 0;
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    d = Make(f, sfs::kRootIno, "big", sfs::kTypeDir);
    for (int i = 0; i < kDirFiles; ++i) {
      CHK(Make(f, d, "n" + std::to_string(i), sfs::kTypeFile) != 0);
    }
    for (int i = 0; i < kDirFiles; i += 3) {
      CHK(f.Unlink(d, "n" + std::to_string(i)) == 0);
    }
    auto names = List(f, d, 100);
    CHK(names.size() == static_cast<size_t>(kDirFiles - (kDirFiles + 2) / 3));
    f.Unmount();
  }
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  auto names = List(f, d, 64);
  CHK(names.size() == static_cast<size_t>(kDirFiles - (kDirFiles + 2) / 3));
  for (int i = 0; i < kDirFiles; ++i) {
    sfs::Attr a;
    const int rc = Resolve(f, "/big/n" + std::to_string(i), &a);
    CHK(rc == (i % 3 == 0 ? ENOENT : 0));
  }
  sfs::Attr a;
  CHK(f.GetAttr(d, &a) == 0 && a.size == names.size());
  f.Unmount();
}

// ---- phase: evict ----

constexpr int kEvictFiles = 4000;

void PhaseEvict() {
  sfs::Fs f(Opts(256u << 10));  // 256 KiB of items
  CHK(MountFs(f) == 0);
  const u64 d = Make(f, sfs::kRootIno, "e", sfs::kTypeDir);
  for (int i = 0; i < kEvictFiles; ++i) {
    const u64 ino = Make(f, d, "x" + std::to_string(i), sfs::kTypeFile);
    CHK(ino != 0);
    if (i % 100 == 0) {
      const std::string v = Pattern(100 + i, i);
      CHK(f.Open(ino, O_RDWR) == 0);
      CHK(f.Write(ino, 0, v.data(), v.size()) ==
          static_cast<std::int64_t>(v.size()));
      f.Release(ino);
    }
  }
  CHK(f.Checkpoint() == 0);
  fprintf(stderr, "evict: cached %zu bytes, %zu items\n", f.CachedBytes(),
          f.CachedItems());
  CHK(f.CachedBytes() <= (256u << 10));
  for (int i = 0; i < kEvictFiles; ++i) {
    sfs::Attr a;
    CHK(Resolve(f, "/e/x" + std::to_string(i), &a) == 0);
    if (i % 100 == 0) CHK(ReadAll(f, a.ino) == Pattern(100 + i, i));
  }
  CHK(f.Checkpoint() == 0);
  CHK(f.CachedBytes() <= (256u << 10));
  f.Unmount();
}

// ---- phase: cut (the daemon dies right after it cut fsynced files) ----

/** One file the cut phase fsyncs and then cuts. */
struct CutCase {
  const char *name;
  u64 size;     ///< bytes written and fsynced
  u64 cut;      ///< size it is cut to
  u64 regrow;   ///< size it is then extended to, or 0
  bool rewrite; ///< new bytes are then written from the start
};

constexpr u64 kCutPage = 1u << 20;
constexpr CutCase kCutCases[] = {
    {"to_zero", 3 * kCutPage + 5, 0, 0, false},
    {"mid_page", 3 * kCutPage + 5, kCutPage + 4321, 0, false},
    {"page_boundary", 3 * kCutPage + 5, 2 * kCutPage, 0, false},
    {"same_page", 70000, 600, 0, false},
    {"cut_regrow", 2 * kCutPage, kCutPage / 2, 3 * kCutPage, false},
    {"cut_rewrite", 2 * kCutPage + 9, 0, 0, true},
};
constexpr u64 kRewriteBytes = kCutPage + 77;

/**
 * Fsync files, cut them and die at once. The background thread flushes the
 * journal only after an hour here, so every record that nothing waited for
 * dies with the process.
 */
void PhaseCutWork() {
  sfs::Options o = Opts();
  o.flush_ms = o.writeback_ms = 3600 * 1000;
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  std::vector<u64> inos;
  for (const CutCase &c : kCutCases) {
    const u64 ino = Make(f, sfs::kRootIno, c.name, sfs::kTypeFile);
    CHK(ino != 0 && f.Open(ino, O_RDWR) == 0);
    const std::string v = Pattern(c.size, static_cast<int>(inos.size()));
    CHK(f.Write(ino, 0, v.data(), v.size()) ==
        static_cast<std::int64_t>(v.size()));
    CHK(f.Fsync(ino) == 0);
    inos.push_back(ino);
  }
  for (size_t i = 0; i < inos.size(); ++i) {
    const CutCase &c = kCutCases[i];
    sfs::Attr in, out;
    in.size = c.cut;
    CHK(f.SetAttr(inos[i], sfs::kSetSize, in, &out) == 0);
    if (c.regrow != 0) {
      in.size = c.regrow;
      CHK(f.SetAttr(inos[i], sfs::kSetSize, in, &out) == 0);
    }
    if (c.rewrite) {
      const std::string v = Pattern(kRewriteBytes, 99);
      CHK(f.Write(inos[i], 0, v.data(), v.size()) ==
          static_cast<std::int64_t>(v.size()));
    }
  }
  _exit(0);  // no unmount, no flush: as a SIGKILL leaves it
}

/**
 * Whether a file is one a kill may leave: all its fsynced bytes, or cut,
 * with zeros (or the rewrite's bytes) after the cut.
 * @param c the case
 * @param old the bytes that were fsynced
 * @param got the bytes the file has now
 * @return true when it is
 */
bool CutOutcomeOk(const CutCase &c, const std::string &old,
                  const std::string &got) {
  if (got == old) return true;
  const std::string next = c.rewrite ? Pattern(kRewriteBytes, 99) : "";
  const u64 end = std::max({c.cut, c.regrow, static_cast<u64>(next.size())});
  if (got.size() < c.cut || got.size() > end) return false;
  if (got.compare(0, c.cut, old, 0, c.cut) != 0) return false;
  for (size_t i = c.cut; i < got.size(); ++i) {
    if (got[i] != 0 && (i >= next.size() || got[i] != next[i])) return false;
  }
  return true;
}

/** Check every cut file, then that bytes past a cut never come back. */
void PhaseCutVerify() {
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  int seed = 0;
  bool ok = true;
  for (const CutCase &c : kCutCases) {
    sfs::Attr a, in, out;
    CHK(Resolve(f, std::string("/") + c.name, &a) == 0);
    const std::string old = Pattern(c.size, seed++);
    std::string got = ReadAll(f, a.ino);
    if (!CutOutcomeOk(c, old, got)) {
      fprintf(stderr, "%s: %zu bytes, neither the old nor the cut file\n",
              c.name, got.size());
      ok = false;
      continue;
    }
    in.size = got.size() + 2 * kCutPage;
    CHK(f.SetAttr(a.ino, sfs::kSetSize, in, &out) == 0);
    got.resize(in.size, '\0');
    CHK(ReadAll(f, a.ino) == got);
  }
  CHK(ok);
  f.Unmount();
}

// ---- phase: span (the first journal chunk begins before the superblock's
// written-back point) ----

constexpr int kSpanFiles = 20;

/**
 * Leave a store as a kill leaves it when a record was logged between a
 * write-back's snapshot and its journal flush: written_back lies inside a
 * chunk, with a later chunk behind it (#1589). The record before that point
 * only sets the root's mode, so skipping it loses nothing.
 */
void PhaseSpanWork() {
  sfs::Options o = Opts();
  o.flush_ms = o.writeback_ms = 3600 * 1000;
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  std::vector<sfs::Super> supers;
  sfs::Attr in, out;
  in.mode = 0755;
  CHK(f.SetAttr(sfs::kRootIno, sfs::kSetMode, in, &out) == 0);
  for (int i = 0; i < kSpanFiles; ++i) {  // each fsync flushes one chunk
    const u64 ino =
        Make(f, sfs::kRootIno, "s" + std::to_string(i), sfs::kTypeFile);
    CHK(ino != 0);
    const std::string v = Pattern(1000 + i, i);
    CHK(f.Write(ino, 0, v.data(), v.size()) ==
        static_cast<std::int64_t>(v.size()));
    CHK(f.Fsync(ino) == 0);
  }
  CHK(f.GetStore()->ReadSupers(&supers) == 0 && !supers.empty());
  sfs::Super s = supers.front();
  s.gen += 1;
  s.written_back += 1;
  CHK(f.GetStore()->WriteSuper(s) == 0 && f.GetStore()->SyncMeta() == 0);
  _exit(0);
}

/** Every file the span phase fsynced is there. */
void PhaseSpanVerify() {
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  for (int i = 0; i < kSpanFiles; ++i) {
    sfs::Attr a;
    CHK(Resolve(f, "/s" + std::to_string(i), &a) == 0);
    CHK(ReadAll(f, a.ino) == Pattern(1000 + i, i));
  }
  f.Unmount();
}

// ---- phase: busy (fsyncs while a write-back runs) ----

/** Create a file and fsync it; a failure ends the child process. */
void MakeSynced(sfs::Fs &f, const std::string &name) {
  const u64 ino = Make(f, sfs::kRootIno, name, sfs::kTypeFile);
  CHK(ino != 0 && f.Fsync(ino) == 0);
}

/** Wait up to 20 s for `flag`. @return whether it came */
bool Await(const std::atomic<bool> &flag) {
  for (int i = 0; i < 4000 && !flag.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return flag.load();
}

/**
 * An fsync returns while a write-back is still storing its items, and a chunk
 * that is under way when the superblock is written is not skipped by replay.
 * Then the daemon dies.
 */
void PhaseBusyWork() {
  sfs::Fs *fp = nullptr;
  std::atomic<bool> hold{false}, fsynced{false}, taken{false}, go_on{false};
  std::thread during, late;
  sfs::Options o = Opts();
  o.flush_ms = o.writeback_ms = 3600 * 1000;
  o.on_step = [&](sfs::Step step) {
    if (!hold.load()) return;
    if (step == sfs::Step::kWriteBackTaken) {
      during = std::thread([&] {
        MakeSynced(*fp, "during");
        fsynced = true;
      });
      CHK(Await(fsynced));  // before this write-back stored anything
      during.join();
    } else if (step == sfs::Step::kWriteBackStored) {
      late = std::thread([&] { MakeSynced(*fp, "late"); });
      CHK(Await(taken));  // its chunk has a number, but is not stored
    } else if (fsynced.load()) {
      taken = true;
      CHK(Await(go_on));
    }
  };
  sfs::Fs f(o);
  fp = &f;
  CHK(MountFs(f) == 0);
  MakeSynced(f, "before");
  hold = true;
  CHK(f.Checkpoint() == 0);
  go_on = true;
  late.join();
  _exit(0);
}

/** Every file the busy phase fsynced is there. */
void PhaseBusyVerify() {
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  for (const char *name : {"before", "during", "late"}) {
    sfs::Attr a;
    if (Resolve(f, std::string("/") + name, &a) != 0) {
      fprintf(stderr, "lost fsynced file %s\n", name);
      CHK(false);
    }
  }
  f.Unmount();
}

// ---- phase: handover (chunks the background thread stored, no fsync) ----

constexpr int kHandOverSynced = 4;   ///< files s0.. made with an fsync
constexpr int kHandOverPlain = 12;   ///< files h0.. made after them without

/** Fsync some files, make others one background chunk each, then die. */
void PhaseHandOverWork() {
  sfs::Options o = Opts();
  o.writeback_ms = 3600 * 1000;  // it would flush the drives
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  for (int i = 0; i < kHandOverSynced; ++i) {
    MakeSynced(f, "s" + std::to_string(i));
  }
  auto count = [&f] {
    std::vector<u64> chunks;
    CHK(f.GetStore()->ListChunks(&chunks) == 0);
    return chunks.size();
  };
  // One more than are checked: its chunk is stored only after the one before
  // was handed over.
  for (int i = 0; i <= kHandOverPlain; ++i) {
    const size_t before = count();
    CHK(Make(f, sfs::kRootIno, "h" + std::to_string(i), sfs::kTypeFile) != 0);
    for (int k = 0; k < 4000 && count() == before; ++k) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHK(count() > before);
  }
  _exit(0);
}

/**
 * The store mounts and every fsynced file is there. After a kill the others
 * are too; after a power loss any number of them, with none missing before one
 * that is there.
 * @param power whether it was a power loss
 */
void PhaseHandOverVerify(bool power) {
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  sfs::Attr a;
  for (int i = 0; i < kHandOverSynced; ++i) {
    CHK(Resolve(f, "/s" + std::to_string(i), &a) == 0);
  }
  int have = 0;
  bool ended = false;
  for (int i = 0; i < kHandOverPlain; ++i) {
    const bool there = Resolve(f, "/h" + std::to_string(i), &a) == 0;
    CHK(!(there && ended));
    ended = ended || !there;
    have += there ? 1 : 0;
  }
  fprintf(stderr, "%d of %d files without an fsync came back\n", have,
          kHandOverPlain);
  CHK(power || have == kHandOverPlain);
  MakeSynced(f, "after");
  f.Unmount();
}

/**
 * A write that only makes a file longer waits growth_ms for its journal chunk;
 * a create does not, and takes the growth before it along.
 */
void PhaseGrowthWaits() {
  sfs::Options o = Opts();
  o.writeback_ms = 3600 * 1000;
  o.growth_ms = 3600 * 1000;
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  MakeSynced(f, "first");
  const u64 ino = Make(f, sfs::kRootIno, "grows", sfs::kTypeFile);
  CHK(ino != 0);
  CHK(f.Open(ino, O_RDWR) == 0);
  auto count = [&f] {
    std::vector<u64> chunks;
    CHK(f.GetStore()->ListChunks(&chunks) == 0);
    return chunks.size();
  };
  auto wait_more = [&count](size_t before, int ms) {
    for (int t = 0; t < ms && count() == before; t += 5) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return count() > before;
  };
  CHK(f.Fsync(ino) == 0);  // nothing but the growth is left from here on
  const size_t before = count();
  const std::string v = Pattern(5000, 1);
  CHK(f.Write(ino, 0, v.data(), v.size()) ==
      static_cast<std::int64_t>(v.size()));
  CHK(!wait_more(before, 1500));
  CHK(Make(f, sfs::kRootIno, "other", sfs::kTypeFile) != 0);
  CHK(wait_more(before, 20000));
  f.Release(ino);
  f.Unmount();
}

// ---- phase: gap (a chunk is missing with others behind it) ----

/** Fsync files into several chunks, then lose a chunk in the middle. */
void PhaseGapWork() {
  sfs::Options o = Opts();
  o.flush_ms = o.writeback_ms = 3600 * 1000;
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  for (int i = 0; i < 5; ++i) {
    const u64 ino =
        Make(f, sfs::kRootIno, "g" + std::to_string(i), sfs::kTypeFile);
    CHK(ino != 0 && f.Fsync(ino) == 0);
  }
  std::vector<u64> chunks;
  CHK(f.GetStore()->ListChunks(&chunks) == 0 && chunks.size() == 5);
  f.GetStore()->DeleteChunk(chunks[2]);
  CHK(f.GetStore()->SyncJournal(true) == 0);
  _exit(0);
}

/**
 * Durable syncs: the mount is refused, every time, and the other chunks stay.
 * Deferred syncs: it comes up with what was before the gap, and the chunks
 * after it have left the journal.
 */
void PhaseGapVerify() {
  for (int i = 0; i < 2; ++i) {
    sfs::Fs f(Opts());
    std::vector<u64> chunks;
    if (!DeferredSyncs()) {
      CHK(f.Mount() == EIO);
      CHK(f.GetStore()->ListChunks(&chunks) == 0 && chunks.size() == 4);
      continue;
    }
    CHK(f.Mount() == 0);
    for (int k = 0; k < 5; ++k) {
      sfs::Attr a;
      CHK(Resolve(f, "/g" + std::to_string(k), &a) == (k < 2 ? 0 : ENOENT));
    }
    const std::string name = "new" + std::to_string(i);
    const u64 ino = Make(f, sfs::kRootIno, name, sfs::kTypeFile);
    CHK(ino != 0 && f.Fsync(ino) == 0);
    f.Unmount();
  }
}

// ---- phase: adopt (the runtime is replaced under a live daemon) ----

constexpr const char *kAdoptReady = "adopt_ready";  ///< + round, phase -> test
constexpr const char *kAdoptUp = "adopt_up";        ///< + round, test -> phase
constexpr const char *kAdoptResult = "adopt_result";
constexpr u64 kAdoptBytes = (3u << 20) + 77;
constexpr int kAdoptDownMs = 3000;  ///< how long the runtime stays dead
constexpr int kAdoptTries = 5;
constexpr int kAdoptRounds = 2;  ///< restarts in a row

/** What each first fsync of a file returned, for the next phase. */
struct AdoptLog {
  std::mutex mu;
  std::ofstream out;
  void Add(const std::string &name, int seed, int rc) {
    std::lock_guard<std::mutex> g(mu);
    fprintf(stderr, "fsync of %s: %d\n", name.c_str(), rc);
    out << name << " " << seed << " " << rc << std::endl;
  }
};

/**
 * Create a file and write Pattern(kAdoptBytes, seed) into it.
 * @param rc out: 0, or the errno of a failed write
 * @return the inode (open)
 */
u64 AdoptPut(sfs::Fs &f, const std::string &name, int seed, int *rc) {
  const u64 ino = Make(f, sfs::kRootIno, name, sfs::kTypeFile);
  CHK(ino != 0 && f.Open(ino, O_RDWR) == 0);
  const std::string v = Pattern(kAdoptBytes, seed);
  const std::int64_t n = f.Write(ino, 0, v.data(), v.size());
  const bool all = n == static_cast<std::int64_t>(v.size());
  *rc = all ? 0 : static_cast<int>(n < 0 ? -n : EIO);
  return ino;
}

/** Which runtime this process talks to, and whose cache segment it maps. */
void PrintSegment(sfs::Fs &f, const char *when) {
  auto *core = f.GetStore()->Core();
  auto *ipc = CLIO_CPU_IPC;
  fprintf(stderr, "%s: segment in use %d, of runtime %u; runtime now %d\n",
          when, core->HasCache() ? 1 : 0, core->CacheKeys().runtime_pid_,
          ipc->GetRuntimePid());
}

/** Two files with unsynced data, each with two open handles. */
struct AdoptUnsynced {
  static constexpr int kFiles = 2;
  u64 ino[kFiles] = {};
  u64 seen[kFiles][2] = {};  ///< the handles' loss counters
  void Put(sfs::Fs &f, int round) {
    for (int k = 0; k < kFiles; ++k) {
      int rc = 0;
      ino[k] = AdoptPut(f, "lost" + std::to_string(round) + std::to_string(k),
                        1, &rc);
      CHK(rc == 0);
      for (u64 &s : seen[k]) s = f.SampleLost(ino[k]);
    }
  }
  /** Every handle hears of the loss exactly once; a later one does not. */
  void Check(sfs::Fs &f) {
    for (int k = 0; k < kFiles; ++k) {
      CHK(f.Flush(ino[k], &seen[k][0]) == EIO);
      CHK(f.Flush(ino[k], &seen[k][0]) == 0);
      CHK(f.Fsync(ino[k], &seen[k][0]) == 0);
      CHK(f.Fsync(ino[k], &seen[k][1]) == EIO);
      CHK(f.Fsync(ino[k], &seen[k][1]) == 0);
      u64 late = f.SampleLost(ino[k]);
      CHK(f.Fsync(ino[k], &late) == 0);
    }
  }
};

/**
 * Keep writing and fsyncing while the test replaces the runtime, twice, then
 * die. An fsync that returns 0 is a promise.
 */
void PhaseAdoptWork() {
  const fs::path work = ctp::SystemInfo::Getenv(kWorkEnv);
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  AdoptLog log;
  log.out.open(work / kAdoptResult);
  int rc = 0;
  const u64 before = AdoptPut(f, "before", 1, &rc);
  CHK(rc == 0 && f.Fsync(before) == 0);
  log.Add("before", 1, 0);
  for (int round = 0; round < kAdoptRounds; ++round) {
    const std::string r = std::to_string(round);
    AdoptUnsynced lost;
    lost.Put(f, round);
    PrintSegment(f, "before");
    std::ofstream(work / (kAdoptReady + r)) << "ok\n";
    if (round == 0) {
      while (!fs::exists(work / (kAdoptUp + r))) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      // Another file's fsync meets the new runtime first.
      bool ok = false;
      for (int i = 0; i < kAdoptTries; ++i) {
        const std::string name = "after" + std::to_string(i);
        const u64 ino = AdoptPut(f, name, 10 + i, &rc);
        if (rc == 0) rc = f.Fsync(ino);
        log.Add(name, 10 + i, rc);
        ok = rc == 0;
      }
      CHK(ok);  // a loss is reported, then syncs work again
    } else {
      // No request in between: the close itself must find the runtime dead.
      while (sfs::Store::RuntimeAlive()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    lost.Check(f);
    PrintSegment(f, "after");
    CHK(ReadAll(f, before) == Pattern(kAdoptBytes, 1));
  }
  log.out.flush();
  _exit(0);
}

/** Write and fsync files without a pause while the runtime is replaced. */
void PhaseAdoptRace() {
  const fs::path work = ctp::SystemInfo::Getenv(kWorkEnv);
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  AdoptLog log;
  log.out.open(work / kAdoptResult);
  std::atomic<bool> stop{false};
  std::vector<std::thread> writers;
  for (int t = 0; t < 4; ++t) {
    writers.emplace_back([&f, &log, &stop, t] {
      for (int i = 0; !stop.load(); ++i) {
        const int seed = t * 10000 + i;
        const std::string name = "race" + std::to_string(seed);
        int rc = 0;
        const u64 ino = AdoptPut(f, name, seed, &rc);
        if (rc == 0) rc = f.Fsync(ino);
        log.Add(name, seed, rc);
        f.Release(ino);
        CHK(f.Unlink(sfs::kRootIno, "race" + std::to_string(seed - 8)) == 0 ||
            i < 8);
      }
    });
  }
  for (int round = 0; round < kAdoptRounds; ++round) {
    const std::string r = std::to_string(round);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    std::ofstream(work / (kAdoptReady + r)) << "ok\n";
    while (!fs::exists(work / (kAdoptUp + r))) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  }
  stop = true;
  for (auto &w : writers) w.join();
  _exit(0);
}

/** Every file whose fsync returned 0 has all its bytes. */
void PhaseAdoptVerify() {
  const fs::path work = ctp::SystemInfo::Getenv(kWorkEnv);
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  std::ifstream in(work / kAdoptResult);
  std::string name;
  int seed = 0, rc = 0, kept = 0;
  bool ok = true;
  while (in >> name >> seed >> rc) {
    sfs::Attr a;
    const int found = Resolve(f, "/" + name, &a);
    // The race phase removes its older files as it goes.
    if (found == ENOENT && name.rfind("race", 0) == 0) continue;
    kept += rc == 0 ? 1 : 0;
    const std::string got = found == 0 ? ReadAll(f, a.ino) : "";
    const bool same = got == Pattern(kAdoptBytes, seed);
    fprintf(stderr, "%s: fsync %d, lookup %d, %zu bytes, %s\n", name.c_str(),
            rc, found, got.size(), same ? "right" : "WRONG");
    ok = ok && (rc != 0 || same);
  }
  CHK(kept >= 2);
  CHK(ok);
  f.Unmount();
}

// ---- phase: super (what Mount does about an unusable superblock) ----

/** Raw access to a filesystem's metadata blobs, past the store. */
class RawMeta {
 public:
  /** @param fs_name filesystem name; @param part its tag ("/meta",
   *  "/journal" or "/data"). */
  explicit RawMeta(const std::string &fs_name,
                   const std::string &part = "/meta")
      : core_(Opts().core) {
    auto f = core_.AsyncGetOrCreateTag(fs_name + part,
                                       clio::cte::core::TagId::GetNull(),
                                       clio::run::PoolQuery::Local());
    f.Wait();
    CHK(f->GetReturnCode() == 0);
    tag_ = f->tag_id_;
  }
  /** Every blob of the tag: name -> bytes. */
  std::map<std::string, std::string> All() {
    auto f = core_.AsyncGetContainedBlobs(tag_, clio::run::PoolQuery::Local());
    f.Wait();
    CHK(f->GetReturnCode() == 0);
    std::map<std::string, std::string> out;
    for (const std::string &name : f->blob_names_) {
      u64 size = 0;
      CHK(core_.GetBlobSize(tag_, name, &size,
                            clio::run::PoolQuery::Local()) == 0);
      std::string b(size, '\0');
      CHK(core_.GetBlob(tag_, name, 0, size, b.data(), 0, nullptr,
                        clio::run::PoolQuery::Local()) == 0);
      out[name] = b;
    }
    return out;
  }
  /** Replace superblock copy `slot`. */
  void PutSuper(u32 slot, const std::string &b) {
    CHK(core_.PutBlob(tag_, SuperName(slot), 0, b.size(), b.data(), -1.0f,
                      nullptr, clio::cte::core::kCtePutReplace,
                      clio::run::PoolQuery::Local()) == 0);
  }
  /** Delete superblock copy `slot`. */
  void DropSuper(u32 slot) {
    auto f = core_.AsyncDelBlob(tag_, SuperName(slot),
                                clio::run::PoolQuery::Local());
    f.Wait();
    CHK(f->GetReturnCode() == 0);
  }
  /** Delete every blob of the tag whose name is not in `keep`. */
  void DropAllBut(const std::set<std::string> &keep) {
    for (const auto &[name, bytes] : All()) {
      if (keep.count(name) != 0) continue;
      auto f = core_.AsyncDelBlob(tag_, name, clio::run::PoolQuery::Local());
      f.Wait();
      CHK(f->GetReturnCode() == 0);
    }
  }
  static std::string SuperName(u32 slot) {
    return "super." + std::to_string(slot);
  }

 private:
  clio::cte::core::Client core_;
  clio::cte::core::TagId tag_;
};

/** The superblock `b` as a version with one more field would write it. */
std::string WithUnknownField(const std::string &b) {
  namespace fmt = sfs::format;
  fmt::Reader r(b.data(), b.size());
  u32 magic = 0, n = 0;
  const char *p = nullptr;
  CHK(r.U32(&magic) && r.U32(&n) && r.Bytes(n, &p));
  const std::string body = std::string(p, n) + std::string(12, '\7');
  std::string out;
  fmt::Writer w(&out);
  w.U32(magic);
  w.U32(static_cast<u32>(body.size()));
  w.Bytes(body.data(), body.size());
  w.U64(fmt::Checksum(body.data(), body.size()));
  return out;
}

/** Mount refuses with `want`, twice, and changes no metadata blob. */
void CheckRefused(RawMeta &raw, int want) {
  const auto before = raw.All();
  for (int i = 0; i < 2; ++i) {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == want);
  }
  CHK(raw.All() == before);
}

/** Mount works and the file made first is whole. */
void CheckMounts() {
  sfs::Fs f(Opts());
  sfs::Attr a;
  CHK(MountFs(f) == 0);
  CHK(Resolve(f, "/kept", &a) == 0);
  CHK(ReadAll(f, a.ino) == Pattern(300000, 5));
  f.Unmount();
}

/** Write one file into a new filesystem. */
void MakeKept() {
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  const u64 ino = Make(f, sfs::kRootIno, "kept", sfs::kTypeFile);
  const std::string v = Pattern(300000, 5);
  CHK(ino != 0 && f.Write(ino, 0, v.data(), v.size()) ==
                      static_cast<std::int64_t>(v.size()));
  CHK(f.Fsync(ino) == 0);
  f.Unmount();
}

/** Only a blank store is formatted; any other without a usable superblock is
 *  refused and left as it is (#1609). */
void PhaseSuper() {
  MakeKept();
  RawMeta raw(Opts().name);
  const auto supers = [&raw](std::string *s) {
    auto all = raw.All();
    for (u32 i = 0; i < 2; ++i) s[i] = all.at(RawMeta::SuperName(i));
  };
  const auto damaged = [](std::string b) {
    b[b.size() / 2] ^= 0x40;
    return b;
  };
  std::string s[2];
  for (u32 slot = 0; slot < 2; ++slot) {  // one damaged: the other serves
    supers(s);
    raw.PutSuper(slot, damaged(s[slot]));
    CheckMounts();
  }
  supers(s);
  for (u32 i = 0; i < 2; ++i) raw.PutSuper(i, damaged(s[i]));
  CheckRefused(raw, EIO);
  for (u32 i = 0; i < 2; ++i) raw.PutSuper(i, WithUnknownField(s[i]));
  CheckRefused(raw, EPROTO);
  for (u32 i = 0; i < 2; ++i) raw.DropSuper(i);
  CheckRefused(raw, EIO);

  sfs::Super sup[2];
  for (u32 i = 0; i < 2; ++i) {
    CHK(sfs::DecodeSuper(s[i], &sup[i]) == sfs::SuperState::kValid);
    raw.PutSuper(i, s[i]);
  }
  const u32 newest = sup[0].gen > sup[1].gen ? 0 : 1;
  // A layout newer than this build knows is refused.
  sup[newest].layout = sfs::kLayoutSharedDataWal4 + 1;
  std::string b;
  sfs::EncodeSuper(sup[newest], &b);
  raw.PutSuper(newest, b);
  CheckRefused(raw, EPROTO);
  // Layout 1 (written before WAL4) still mounts: the mount upgrades it.
  sup[newest].layout = sfs::kLayoutSharedData;
  sfs::EncodeSuper(sup[newest], &b);
  raw.PutSuper(newest, b);
  CheckMounts();
  supers(s);
  for (u32 i = 0; i < 2; ++i) {
    CHK(sfs::DecodeSuper(s[i], &sup[i]) == sfs::SuperState::kValid);
    CHK(sup[i].layout == sfs::kLayoutSharedDataWal4);
  }
  const u32 latest = sup[0].gen > sup[1].gen ? 0 : 1;
  raw.PutSuper(latest, WithUnknownField(s[latest]));
  CheckRefused(raw, EPROTO);  // the older copy must not be used instead
  raw.PutSuper(latest, s[latest]);
  CheckMounts();
}

/** After a mount, both superblock copies say layout 2 (#1615). */
void PhaseSuperLayout() {
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    f.Unmount();
  }
  RawMeta raw(Opts().name);
  const auto all = raw.All();
  for (u32 i = 0; i < 2; ++i) {
    sfs::Super sup;
    CHK(sfs::DecodeSuper(all.at(RawMeta::SuperName(i)), &sup) ==
        sfs::SuperState::kValid);
    CHK(sup.layout == sfs::kLayoutSharedDataWal4);
  }
}

/** @return the inodes that have a data tag of their own */
std::vector<u64> OldDataInodes() {
  sfs::Store st(Opts().core, Opts().name);
  CHK(st.Open() == 0);
  std::vector<sfs::Store::OldFile> files;
  CHK(st.ListOldData(&files) == 0);
  std::vector<u64> out;
  for (const auto &file : files) out.push_back(file.ino);
  return out;
}

/** Turn the unmounted store into one with a data tag per file, as the first
 *  single_fs builds wrote it. Its journal stays as the kill left it. */
void PhaseOldLayout() {
  clio::cte::core::Client core(Opts().core);
  const auto here = clio::run::PoolQuery::Local();
  RawMeta data(Opts().name, "/data");
  int pages = 0;
  for (const auto &[name, bytes] : data.All()) {
    const size_t dot = name.find('.');
    CHK(dot != std::string::npos);
    auto t = core.AsyncGetOrCreateTag(Opts().name + "/d/" + name.substr(0, dot),
                                      clio::cte::core::TagId::GetNull(), here);
    t.Wait();
    CHK(t->GetReturnCode() == 0);
    CHK(core.PutBlob(t->tag_id_, name.substr(dot + 1), 0, bytes.size(),
                     bytes.data(), -1.0f, nullptr, 0, here) == 0);
    auto sy = core.AsyncSyncTag(t->tag_id_, here);
    sy.Wait();
    CHK(sy->GetReturnCode() == 0);
    ++pages;
  }
  CHK(pages > 20);  // several batches of ConvertOpts
  data.DropAllBut({});
  RawMeta meta(Opts().name);
  const auto all = meta.All();
  for (u32 i = 0; i < 2; ++i) {
    sfs::Super sup;
    CHK(sfs::DecodeSuper(all.at(RawMeta::SuperName(i)), &sup) ==
        sfs::SuperState::kValid);
    sup.layout = sfs::kLayoutTagPerFile;
    std::string b;
    sfs::EncodeSuper(sup, &b);
    meta.PutSuper(i, b);
  }
  sfs::Store st(Opts().core, Opts().name);
  CHK(st.Open() == 0);
  CHK(st.SyncMeta() == 0);
  CHK(st.SnapshotCore() == 0);
}

/** Without the setting an old or half-converted store is refused, and
 *  neither its metadata nor its file data changes. */
void PhaseConvertRefused() {
  CHK(!Opts().convert_old);
  RawMeta raw(Opts().name);
  const auto old_data = OldDataInodes();
  CheckRefused(raw, EPROTO);
  CHK(OldDataInodes() == old_data);
}

/** An old build formatted a newer store again: its pages are still in the
 *  shared tag. That store is not converted. */
void PhaseConvertStrays() {
  CHK(Opts().convert_old);
  clio::cte::core::Client core(Opts().core);
  const auto here = clio::run::PoolQuery::Local();
  auto t = core.AsyncGetOrCreateTag(Opts().name + "/data",
                                    clio::cte::core::TagId::GetNull(), here);
  t.Wait();
  CHK(t->GetReturnCode() == 0);
  CHK(core.PutBlob(t->tag_id_, "7.0", 0, 5, "stray", -1.0f, nullptr, 0,
                   here) == 0);
  RawMeta raw(Opts().name);
  const auto old_data = OldDataInodes();
  CheckRefused(raw, EPROTO);
  CHK(OldDataInodes() == old_data);
  RawMeta(Opts().name, "/data").DropAllBut({});
}

/** A mount with the setting converts; nothing is left in the old place. */
void PhaseConvert() {
  CHK(Opts().convert_old);
  {
    sfs::Fs f(Opts());
    CHK(MountFs(f) == 0);
    f.Unmount();
  }
  CHK(OldDataInodes().empty());
}

/** Go on with a conversion that was killed with all its pages copied and none
 *  deleted, on a store with less room than a batch needs: the space is in the
 *  copies. */
void PhaseConvertTight() {
  sfs::Options o = Opts();
  CHK(o.convert_old);
  u64 twice = 0, room = 0;
  {
    RawMeta data(o.name, "/data");
    for (const auto &[name, bytes] : data.All()) twice += bytes.size();
    sfs::Store st(o.core, o.name);
    CHK(st.Open() == 0);
    CHK(st.FreeBytes(&room) == 0);
  }
  CHK(!OldDataInodes().empty());
  CHK(twice > (1u << 20));
  // What a batch needs is its size and three pages.
  o.convert_batch = room + twice / 2 - 3 * sfs::kPageSize;
  sfs::Fs f(o);
  CHK(MountFs(f) == 0);
  f.Unmount();
  CHK(OldDataInodes().empty());
}

/** What a crash inside the deletion of an old tag leaves: the name is still
 *  there, but the tag no longer knows it. */
void PhaseForgetName() {
  namespace core = clio::cte::core;
  sfs::Store st(Opts().core, Opts().name);
  CHK(st.Open() == 0);
  std::vector<sfs::Store::OldFile> files;
  CHK(st.ListOldData(&files) == 0);
  CHK(!files.empty());
  const size_t before = files.size();
  std::string step;
  core::EncodeTagNameOp(&step, core::TagNameOp::kHomeDrop, files[0].tag, 0, "");
  auto f = st.Core()->AsyncUpdateTagNames(step,
                                          clio::run::PoolQuery::Local());
  f.Wait();
  CHK(f->GetReturnCode() == 0);
  std::vector<core::TagNameOpRec> got;
  const std::string rb = f->results_.str();
  core::DecodeTagNameOps(rb.data(), rb.size(), &got);
  CHK(got.size() == 1);
  CHK(!got[0].name_.empty());  // the tag knew its name until now
  CHK(st.ListOldData(&files) == 0);
  CHK(files.size() == before);
}

/** Add a page to an old file, for the restart after this to lose. */
void PhaseLosePage() {
  sfs::Store st(Opts().core, Opts().name);
  CHK(st.Open() == 0);
  std::vector<sfs::Store::OldFile> files;
  CHK(st.ListOldData(&files) == 0);
  CHK(!files.empty());
  const std::string bytes(100000, 'x');
  CHK(st.Core()->PutBlob(files[0].tag, kLostPage, 0, bytes.size(), bytes.data(),
                         1.0f, nullptr, 0,
                         clio::run::PoolQuery::Local()) == 0);
  auto sy = st.Core()->AsyncSyncTag(files[0].tag, clio::run::PoolQuery::Local());
  sy.Wait();
  CHK(sy->GetReturnCode() == 0);
  CHK(st.SnapshotCore() == 0);
}

/** A page that can't be read: the conversion does not start, and it does once
 *  that page is deleted. */
void PhaseConvertLost() {
  CHK(Opts().convert_old);
  sfs::Store st(Opts().core, Opts().name);
  CHK(st.Open() == 0);
  std::vector<sfs::Store::OldFile> files;
  CHK(st.ListOldData(&files) == 0);
  u64 bad = 0;
  sfs::Store::OldPage page;
  CHK(st.CountBadPages(files, &bad, &page) == 0);
  CHK(bad == 1);
  CHK(page.ino == files[0].ino);
  CHK(std::to_string(page.page) == kLostPage);
  RawMeta raw(Opts().name);
  const auto old_data = OldDataInodes();
  CheckRefused(raw, EIO);
  CHK(OldDataInodes() == old_data);
  CHK(st.DeleteOldPages({page}) == 0);
}

/** A store without room for one batch is refused before the first change. */
void PhaseConvertNoRoom() {
  sfs::Options o = Opts();
  o.convert_old = true;
  o.convert_batch = u64(1) << 50;
  RawMeta raw(o.name);
  const auto before = raw.All();
  const auto old_data = OldDataInodes();
  sfs::Fs f(o);
  CHK(MountFs(f) == ENOSPC);
  CHK(raw.All() == before);
  CHK(OldDataInodes() == old_data);
}

/** A blank store is formatted, and so is one whose first format was cut
 *  short before the superblock. */
void PhaseBlank() {
  sfs::Options o = Opts();
  o.name = "single_fs_blank";
  for (int i = 0; i < 2; ++i) {
    sfs::Fs f(o);
    CHK(MountFs(f) == 0);
    CHK(List(f, sfs::kRootIno).empty());
    f.Unmount();
    // Leave what a format cut short before its superblock leaves: the
    // root's first inode and directory block copies, nothing else.
    RawMeta(o.name).DropAllBut({"i1.0", "d1.0.0"});
    RawMeta(o.name, "/journal").DropAllBut({});
    RawMeta(o.name, "/data").DropAllBut({});
  }
}

// ---- phase: holes (reads of ranges no write touched) ----

constexpr u64 kHoleFile = 4u << 20;   ///< bytes of each file
constexpr int kHoleThreads = 6;
constexpr u64 kHoleRegion = 16u << 10;  ///< bytes one region lock covers

/** One file under concurrent writers, and what it must read back as. */
struct HoleFile {
  u64 ino = 0;
  std::vector<char> model = std::vector<char>(kHoleFile, 0);
  std::vector<std::mutex> regions =
      std::vector<std::mutex>(kHoleFile / kHoleRegion + 1);
};

/**
 * Random unaligned writes and checked reads of one thread. Even `round`s:
 * ranges inside strips only this thread writes (5000 bytes, so threads share
 * 4 KiB blocks), with no lock. Odd ones: ranges anywhere, under region locks,
 * so threads overwrite each other.
 * @param f the namespace
 * @param h the file
 * @param t this thread
 * @param round picks the mode and the random sequence
 */
void HoleWorker(sfs::Fs &f, HoleFile *h, int t, int round) {
  constexpr u64 kStrip = 5000;
  std::mt19937_64 rng(static_cast<u64>(round) * 1000 + t);
  std::vector<char> buf;
  for (int k = 0; k < 120; ++k) {
    u64 off = rng() % kHoleFile;
    u64 n = std::min(1 + rng() % 70000, kHoleFile - off);
    if (round % 2 == 0) {
      const u64 strips = kHoleFile / kStrip / kHoleThreads;
      const u64 lo = rng() % kStrip;
      off = (rng() % strips * kHoleThreads + t) * kStrip + lo;
      n = 1 + rng() % (kStrip - lo);
    }
    std::vector<std::unique_lock<std::mutex>> held;
    for (u64 r = off / kHoleRegion;
         round % 2 == 1 && r <= (off + n - 1) / kHoleRegion; ++r) {
      held.emplace_back(h->regions[r]);
    }
    buf.resize(n);
    if (rng() % 2 == 0) {
      for (char &c : buf) c = static_cast<char>(1 + rng() % 255);
      std::copy(buf.begin(), buf.end(), h->model.begin() + off);
      CHK(f.Write(h->ino, off, buf.data(), n) == static_cast<std::int64_t>(n));
    } else {
      CHK(f.Read(h->ino, off, n, buf.data()) == static_cast<std::int64_t>(n));
      CHK(std::equal(buf.begin(), buf.end(), h->model.begin() + off));
    }
  }
}

/** Run every HoleWorker of a round, then compare the whole file. */
void HoleRound(sfs::Fs &f, HoleFile *h, int round) {
  std::vector<std::thread> ts;
  for (int t = 0; t < kHoleThreads; ++t) {
    ts.emplace_back([&f, h, t, round] { HoleWorker(f, h, t, round); });
  }
  for (auto &t : ts) t.join();
  CHK(ReadAll(f, h->ino) == std::string(h->model.begin(), h->model.end()));
}

/** Set a file's size, and the model to match. */
void HoleResize(sfs::Fs &f, HoleFile *h, u64 size) {
  sfs::Attr in, out;
  in.size = size;
  CHK(f.SetAttr(h->ino, sfs::kSetSize, in, &out) == 0);
  CHK(out.size == size);
  std::fill(h->model.begin() + size, h->model.end(), 0);
}

/**
 * Check how many reads were answered without the store. Only a mount that is
 * known to be the only one answers any, and only Linux has that lock.
 * @param f the filesystem
 * @param want the count on Linux
 */
void CheckUnwrittenReads(const sfs::Fs &f, u64 want) {
#ifndef __linux__
  want = 0;
#endif
  CHK(f.UnwrittenReads() == want);
}

/** Short reads at and past the end of a file that is all hole. */
void HoleEofReads(sfs::Fs &f) {
  const u64 ino = Make(f, sfs::kRootIno, "eof", sfs::kTypeFile);
  CHK(f.Allocate(ino, 10000) == 0);
  std::vector<char> b(20000, 'x');
  const u64 before = f.UnwrittenReads();
  CHK(f.Read(ino, 0, b.size(), b.data()) == 10000);
  CHK(std::all_of(b.begin(), b.begin() + 10000, [](char c) { return !c; }));
  CHK(b[10000] == 'x');
  CHK(f.Read(ino, 9999, 100, b.data()) == 1);
  CheckUnwrittenReads(f, before + 2);
  CHK(f.Read(ino, 10000, 100, b.data()) == 0);
  CHK(f.Read(ino, 99999, 1, b.data()) == 0);
  // One written byte: only its own block goes to the store.
  CHK(f.Write(ino, 5000, "Z", 1) == 1);
  CHK(f.Read(ino, 4096, 1, b.data()) == 1 && b[0] == 0);
  CHK(f.Read(ino, 0, 5001, b.data()) == 5001 && b[5000] == 'Z');
  CheckUnwrittenReads(f, before + 2);
  CHK(f.Read(ino, 0, 4096, b.data()) == 4096 && b[0] == 0);
  CheckUnwrittenReads(f, before + 3);
  CHK(f.Unlink(sfs::kRootIno, "eof") == 0);
}

void PhaseHoles() {
  HoleFile kept;
  {
    sfs::Fs f(Opts(256u << 10));
    CHK(MountFs(f) == 0);
    HoleEofReads(f);
    for (int i = 0; i < 12; ++i) {
      HoleFile h;
      const std::string name = "h" + std::to_string(i);
      h.ino = Make(f, sfs::kRootIno, name, sfs::kTypeFile);
      CHK(h.ino != 0 && f.Open(h.ino, O_RDWR) == 0);
      HoleResize(f, &h, kHoleFile);
      HoleRound(f, &h, i);
      HoleResize(f, &h, i % 3 == 0 ? 0 : 1 + i * 333333);  // cut, regrow
      CHK(f.Allocate(h.ino, kHoleFile) == 0);
      CHK(f.Checkpoint() == 0);  // evict down to the budget
      HoleRound(f, &h, i + 100);
      f.Release(h.ino);
      if (i == 11) {
        std::swap(kept, h);
      } else {
        CHK(f.Unlink(sfs::kRootIno, name) == 0);
      }
    }
    fprintf(stderr, "holes: %llu reads answered without the store\n",
            static_cast<unsigned long long>(f.UnwrittenReads()));
#ifdef __linux__
    CHK(f.UnwrittenReads() > 100);
#endif
    // A second daemon would write behind this one's back: refused.
    sfs::Fs other(Opts());
#ifdef __linux__
    CHK(MountFs(other) == EBUSY);
#endif
    f.Unmount();
  }
  // Another mount wrote this file: nothing is known about its holes.
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  CHK(ReadAll(f, kept.ino) ==
      std::string(kept.model.begin(), kept.model.end()));
  HoleResize(f, &kept, 0);
  HoleResize(f, &kept, kHoleFile);
  HoleRound(f, &kept, 200);
  CHK(f.UnwrittenReads() == 0);
  f.Unmount();
}

// ---- phase: kill (the daemon dies mid-workload) ----

/**
 * Sum the sizes of every file the ledger recorded as fsynced (an upper bound
 * on what the kill rounds keep in the store; renames and unlinks ignored).
 * @param ledger path of the ledger
 * @return bytes ledgered
 */
u64 LedgerBytes(const std::string &ledger) {
  std::ifstream in(ledger);
  std::string line;
  u64 total = 0;
  while (std::getline(in, line)) {
    if (line.compare(0, 2, "w ") != 0) continue;
    total += std::stoull(line.substr(line.rfind(' ') + 1));
  }
  return total;
}

/**
 * Loop forever: create files, write them, fsync, and append the name to the
 * ledger only after the fsync returned. Some files are renamed and unlinked
 * (also ledgered after an fsync of the directory). Past kKillDataBudget
 * the files are small: the pace of creates, fsyncs, renames and unlinks
 * stays, the data the store must hold stops growing.
 */
void PhaseKillWork() {
  const std::string ledger = ctp::SystemInfo::Getenv(kLedgerEnv);
  sfs::Options o = Opts(1u << 20);
  sfs::Fs *fp = nullptr;
  std::atomic<int> rounds{0};
  o.on_step = [&](sfs::Step step) {
    if (step != sfs::Step::kWriteBackStored) return;
    // No superblock before the items it stands for are on the drives.
    CHK(fp->GetStore()->AllFlushed());
    if (++rounds == 5) fprintf(stderr, "5 write-backs done\n");
  };
  sfs::Fs f(o);
  fp = &f;
  CHK(MountFs(f) == 0);
  sfs::Attr a;
  u64 d = 0;
  if (Resolve(f, "/k", &a) == 0) {
    d = a.ino;
  } else {
    d = Make(f, sfs::kRootIno, "k", sfs::kTypeDir);
  }
  CHK(d != 0);
  // Names are unique per run (a later round must not collide).
  const std::string pre = "f" + std::to_string(getpid()) + "_";
  u64 written = LedgerBytes(ledger);  // by this child and earlier rounds
  for (int i = 0;; ++i) {
    const std::string name = pre + std::to_string(i);
    const u64 ino = Make(f, d, name, sfs::kTypeFile);
    CHK(ino != 0);
    const size_t spread = written < kKillDataBudget ? 300000 : 4000;
    const std::string v = Pattern(1000 + (i * 7919) % spread, i);
    CHK(f.Open(ino, O_RDWR) == 0);
    CHK(f.Write(ino, 0, v.data(), v.size()) ==
        static_cast<std::int64_t>(v.size()));
    {
      const int frc = f.Fsync(ino);
      if (frc != 0) {
        fprintf(stderr, "kill work: fsync of %s (%zu bytes, file %d, %llu "
                "bytes ledgered so far) failed: %d (%s)\n",
                name.c_str(), v.size(), i,
                static_cast<unsigned long long>(written), frc,
                strerror(frc));
      }
      CHK(frc == 0);
    }
    written += v.size();
    f.Release(ino);
    std::ofstream(ledger, std::ios::app)
        << "w " << name << " " << i << " " << v.size() << "\n"
        << std::flush;
    if (i % 5 == 4) {
      const std::string prev = pre + std::to_string(i - 1);
      const std::string gone = pre + std::to_string(i - 2);
      // The intent first: a kill between the operations and their record
      // leaves either outcome, and the verifier accepts both.
      std::ofstream(ledger, std::ios::app)
          << "p " << prev << " " << gone << "\n" << std::flush;
      CHK(f.Rename(d, prev, d, prev + "r", 0) == 0);
      CHK(f.Unlink(d, gone) == 0);
      CHK(f.Fsync(d) == 0);
      std::ofstream(ledger, std::ios::app)
          << "r " << prev << "\nu " << gone << "\n" << std::flush;
    }
  }
}

/** Mount after the kill and check the ledger against the namespace. */
void PhaseKillVerify() {
  const std::string ledger = ctp::SystemInfo::Getenv(kLedgerEnv);
  std::map<std::string, std::pair<int, size_t>> want;  // name -> seed, size
  // An intent with no completion yet, per writer ("f<pid>"): two work
  // phases with no verify between them each leave one, and the second
  // writer's must not hide the first's.
  std::map<std::string, std::pair<std::string, std::string>> pend;
  auto writer = [](const std::string &n) { return n.substr(0, n.find('_')); };
  std::ifstream in(ledger);
  std::string op, name;
  while (in >> op >> name) {
    if (op == "w") {
      int seed = 0;
      size_t size = 0;
      in >> seed >> size;
      want[name] = {seed, size};
    } else if (op == "p") {
      std::string gone;
      in >> gone;
      pend[writer(name)] = {name, gone};
    } else if (op == "r") {
      want[name + "r"] = want[name];
      want.erase(name);
    } else if (op == "u") {
      want.erase(name);
      pend.erase(writer(name));
    } else if (op == "c") {  // an intent a verify found had not happened
      pend.erase(writer(name));
    }
  }
  fprintf(stderr, "kill verify: %zu ledgered files\n", want.size());
  CHK(!want.empty());
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  for (const auto &[n, sv] : want) {
    sfs::Attr a;
    int rc = Resolve(f, "/k/" + n, &a);
    auto p = pend.find(writer(n));
    if (p != pend.end()) {
      if (rc == ENOENT && n == p->second.second) continue;  // unlinked
      if (rc == ENOENT && n == p->second.first) {
        rc = Resolve(f, "/k/" + n + "r", &a);  // its rename went through
      }
    }
    if (rc != 0) {
      fprintf(stderr, "missing %s: %d\n", n.c_str(), rc);
      CHK(false);
    }
    CHK(a.size == sv.second);
    CHK(ReadAll(f, a.ino) == Pattern(sv.second, sv.first));
  }
  // An intent the kill cut short: record the outcome this mount found, so
  // later rounds expect exactly it (it is durable from here on).
  for (const auto &[w, intent] : pend) {
    (void)w;
    sfs::Attr a;
    std::ofstream led(ledger, std::ios::app);
    if (Resolve(f, "/k/" + intent.first, &a) == ENOENT) {
      led << "r " << intent.first << "\n";
    }
    if (Resolve(f, "/k/" + intent.second, &a) == ENOENT) {
      led << "u " << intent.second << "\n";
    } else {
      led << "c " << intent.second << "\n";
    }
    led << std::flush;
  }
  // Every name present resolves to a live inode (no dangling entries).
  sfs::Attr kd;
  CHK(Resolve(f, "/k", &kd) == 0);
  for (const auto &[n, ino] : List(f, kd.ino, 50)) {
    sfs::Attr a;
    CHK(f.GetAttr(ino, &a) == 0);
    CHK(n[0] == 'f');
  }
  f.Unmount();
}

/**
 * The checker's control: unlink, durably, the oldest ledgered file that no
 * intent names, so kill_verify must report it missing.
 */
void PhaseDropOne() {
  const std::string ledger = ctp::SystemInfo::Getenv(kLedgerEnv);
  std::vector<std::string> written;
  std::set<std::string> named;  // by a p, r, u or c line
  std::ifstream in(ledger);
  std::string op, name;
  while (in >> op >> name) {
    if (op == "w") {
      int seed = 0;
      size_t size = 0;
      in >> seed >> size;
      written.push_back(name);
    } else {
      named.insert(name);
      if (op == "p") {
        std::string gone;
        in >> gone;
        named.insert(gone);
      }
    }
  }
  std::string victim;
  for (const auto &n : written) {
    if (named.count(n) == 0) {
      victim = n;
      break;
    }
  }
  CHK(!victim.empty());
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  sfs::Attr kd;
  CHK(Resolve(f, "/k", &kd) == 0);
  CHK(f.Unlink(kd.ino, victim) == 0);
  CHK(f.Fsync(kd.ino) == 0);
  fprintf(stderr, "drop one: unlinked %s\n", victim.c_str());
  f.Unmount();
}

/** Blobs of other users of the core that fill its tier. */
struct Ballast {
  clio::cte::core::Client core{clio::run::PoolId::FromString(kCorePoolId)};
  clio::cte::core::TagId tag;
  std::vector<std::string> names;

  /** Get the tag of the blobs. */
  void Open() {
    auto t = core.AsyncGetOrCreateTag("ballast",
                                      clio::cte::core::TagId::GetNull(),
                                      clio::run::PoolQuery::Local());
    t.Wait();
    CHK(t->GetReturnCode() == 0);
    tag = t->tag_id_;
  }

  /** Put blobs until nothing fits any more, not even 4 KiB. */
  void Fill() {
    Open();
    for (size_t size = 1u << 20; size >= 4096; size /= 4) {
      const std::string bytes(size, 'b');
      for (;;) {
        const std::string name = "b" + std::to_string(names.size());
        const u32 rc = core.PutBlob(tag, name, 0, size, bytes.data(), -1.0f,
                                    nullptr, 0, clio::run::PoolQuery::Local());
        if (rc != 0) break;
        names.push_back(name);
      }
    }
  }

  /**
   * Fill until a pass finds no more room for two seconds: the core gives back
   * blocks of earlier replaces only with its next metadata flush.
   */
  void FillForGood() {
    size_t before = 0;
    do {
      before = names.size();
      Fill();
      std::this_thread::sleep_for(std::chrono::seconds(2));
      Fill();
    } while (names.size() != before);
  }

  /** @return free bytes of the core's tiers, as it counts them right now */
  u64 Free() {
    auto c = core.AsyncGetCapacity(clio::run::PoolQuery::Local());
    c.Wait();
    CHK(c->GetReturnCode() == 0);
    return c->remaining_capacity_;
  }

  /** Delete all of them. */
  void Drop() {
    for (const std::string &name : names) {
      auto d = core.AsyncDelBlob(tag, name, clio::run::PoolQuery::Local());
      d.Wait();
      CHK(d->GetReturnCode() == 0);
    }
    names.clear();
  }
};

/**
 * A truncate that fails on a full store leaves the file as it was: at once,
 * after space is freed and everything is written back, and after a remount
 * (#1693). It used to stay in the journal's buffer, and the next commit that
 * found space made it durable.
 */
void PhaseTruncFull() {
  constexpr int kFiles = 4;
  constexpr size_t kSize = (1u << 20) + 5000;
  const u64 to[kFiles] = {0, 100, 1u << 20, kSize - 1};
  sfs::Fs f(Opts());
  CHK(f.Mount() == 0);
  u64 ino[kFiles];
  Ballast ballast;
  // Prints what a wrong answer needs to be explained: a truncate may only
  // succeed on the full store if space came free (free bytes before/after).
  auto cut = [&](int i) {
    sfs::Attr in, out, now;
    in.size = to[i];
    const u64 before = ballast.Free();
    const int rc = f.SetAttr(ino[i], sfs::kSetSize, in, &out);
    const u64 after = ballast.Free();
    const int arc = f.GetAttr(ino[i], &now);
    fprintf(stderr,
            "truncate file %d to %llu: returned %d (%s), free bytes %llu -> "
            "%llu, size now %llu (getattr %d)\n",
            i, static_cast<unsigned long long>(to[i]), rc, strerror(rc),
            static_cast<unsigned long long>(before),
            static_cast<unsigned long long>(after),
            static_cast<unsigned long long>(now.size), arc);
    return rc;
  };
  auto intact = [&](sfs::Fs &x, int i) {
    sfs::Attr a;
    std::string got(kSize, '\0');
    return x.GetAttr(ino[i], &a) == 0 && a.size == kSize &&
           x.Read(ino[i], 0, kSize, got.data()) ==
               static_cast<std::int64_t>(kSize) &&
           got == Pattern(kSize, i);
  };
  for (int i = 0; i < kFiles; ++i) {
    ino[i] = Make(f, sfs::kRootIno, "t" + std::to_string(i), sfs::kTypeFile);
    CHK(ino[i] != 0);
    CHK(f.Open(ino[i], O_RDWR) == 0);  // keeps it across the checks
    const std::string bytes = Pattern(kSize, i);
    CHK(f.Write(ino[i], 0, bytes.data(), kSize) ==
            static_cast<std::int64_t>(kSize));
    CHK(f.Fsync(ino[i]) == 0);
  }
  CHK(f.Checkpoint() == 0);
  ballast.FillForGood();
  for (int i = 0; i < kFiles; ++i) {
    ballast.Fill();  // what the truncate before gave back
    CHK(cut(i) == ENOSPC);
    CHK(intact(f, i));
  }
  ballast.Drop();
  CHK(f.Checkpoint() == 0);
  for (int i = 0; i < kFiles; ++i) CHK(intact(f, i));
  // With room again it works.
  CHK(cut(1) == 0);
  f.Unmount();
  sfs::Fs g(Opts());
  CHK(g.Mount() == 0);
  for (int i = 0; i < kFiles; ++i) {
    INFO("after a remount, file " << i);
    if (i != 1) CHK(intact(g, i));
  }
  sfs::Attr a;
  CHK(g.GetAttr(ino[1], &a) == 0);
  CHK(a.size == to[1]);
  g.Unmount();
}

/**
 * Delete files x0.. and check that their space can be used again.
 * @param f the filesystem, on a full store
 * @param files how many
 */
void EmptyAndReuse(sfs::Fs &f, int files) {
  Ballast space;  // only for its Free()
  for (int i = 0; i < files; ++i) {
    CHK(f.Unlink(sfs::kRootIno, "x" + std::to_string(i)) == 0);
  }
  CHK(f.Checkpoint() == 0);
  const u64 before = space.Free();
  const u64 ino = Make(f, sfs::kRootIno, "again", sfs::kTypeFile);
  CHK(ino != 0);
  const std::string bytes = Pattern(1u << 20, 7);
  const std::int64_t rc = f.Write(ino, 0, bytes.data(), bytes.size());
  fprintf(stderr,
          "after %d deletes: 1 MiB write returned %lld, free bytes %llu before "
          "and %llu after it\n",
          files, static_cast<long long>(rc),
          static_cast<unsigned long long>(before),
          static_cast<unsigned long long>(space.Free()));
  CHK(rc == static_cast<std::int64_t>(bytes.size()));
  CHK(f.Fsync(ino) == 0);
}

/**
 * Attributes of many files change on a store without a free block (#1686).
 * Each of their inodes would go to a slot that does not exist yet, which is
 * eight times the reserve: the write-back failed for good, and with it every
 * later commit, also those of deletes.
 */
void PhaseFullAttrs() {
  constexpr int kFiles = 2000;
  sfs::Fs f(Opts());
  CHK(f.Mount() == 0);
  std::vector<u64> inos;
  const std::string bytes = Pattern(4096, 1);
  for (int i = 0; i < kFiles; ++i) {
    inos.push_back(Make(f, sfs::kRootIno, "x" + std::to_string(i),
                        sfs::kTypeFile));
    CHK(inos.back() != 0);
    CHK(f.Write(inos.back(), 0, bytes.data(), bytes.size()) == 4096);
  }
  CHK(f.Checkpoint() == 0);
  Ballast ballast;
  ballast.Fill();
  for (const u32 mode : {0600u, 0640u}) {
    for (const u64 ino : inos) {
      sfs::Attr in, out;
      in.mode = mode;
      CHK(f.SetAttr(ino, sfs::kSetMode, in, &out) == 0);
    }
    CHK(f.Checkpoint() == 0);
  }
  f.Unmount();
  sfs::Fs g(Opts());
  CHK(g.Mount() == 0);
  for (const u64 ino : inos) {
    sfs::Attr a;
    CHK(g.GetAttr(ino, &a) == 0);
    CHK((a.mode & 0777) == 0640);
    std::string got(4096, '\0');
    CHK(g.Read(ino, 0, 4096, got.data()) == 4096);
    CHK(got == bytes);
  }
  EmptyAndReuse(g, kFiles);
  g.Unmount();
}

/**
 * Data must leave room for the names made before it (#1686): they reach the
 * device only with the next write-back. File data that took their space made
 * that write-back fail for good.
 */
void PhaseFullNames() {
  constexpr int kFiles = 2000;
  sfs::Options o = Opts();
  o.writeback_ms = 3600 * 1000;  // only when somebody asks for it
  sfs::Fs f(o);
  CHK(f.Mount() == 0);
  const u64 big = Make(f, sfs::kRootIno, "big", sfs::kTypeFile);
  CHK(big != 0);
  for (int i = 0; i < kFiles; ++i) {
    CHK(Make(f, sfs::kRootIno, "x" + std::to_string(i), sfs::kTypeFile) != 0);
  }
  const std::string bytes = Pattern(1u << 20, 2);
  std::int64_t rc = 0;
  u64 at = 0;
  while ((rc = f.Write(big, at, bytes.data(), bytes.size())) > 0) {
    at += static_cast<u64>(rc);
  }
  CHK(rc == -ENOSPC);
  CHK(at > (256u << 20));  // it did fill the store
  CHK(f.Checkpoint() == 0);
  EmptyAndReuse(f, kFiles);
  f.Unmount();
}

/**
 * The space of deleted small blobs counts as free before the next commit. The
 * core holds it until then, and the device counted it by the blobs' sizes and
 * not the 4 KiB each takes: a full store went on refusing data that fits.
 */
void PhaseHeldSpace() {
  constexpr size_t kSmall = 4096;  // 16 MiB on the device
  sfs::Options o = Opts();
  o.writeback_ms = 3600 * 1000;  // no commit but those a write asks for
  sfs::Fs f(o);
  CHK(f.Mount() == 0);
  const u64 ino = Make(f, sfs::kRootIno, "f", sfs::kTypeFile);
  CHK(ino != 0);
  CHK(f.Checkpoint() == 0);
  Ballast ballast;
  ballast.Open();
  const std::string small(112, 's');
  for (size_t i = 0; i < kSmall; ++i) {
    CHK(ballast.core.PutBlob(ballast.tag, "s" + std::to_string(i), 0,
                             small.size(), small.data(), -1.0f, nullptr, 0,
                             clio::run::PoolQuery::Local()) == 0);
  }
  ballast.FillForGood();
  const std::string bytes = Pattern(1u << 20, 3);
  std::int64_t rc = 0;
  u64 at = 0;
  while ((rc = f.Write(ino, at, bytes.data(), bytes.size())) > 0) {
    at += static_cast<u64>(rc);
  }
  CHK(rc == -ENOSPC);  // from here on the filesystem goes by the count
  // It asks for the count once a second if nothing of its own was deleted.
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  for (size_t i = 0; i < kSmall; ++i) {
    auto d = ballast.core.AsyncDelBlob(ballast.tag, "s" + std::to_string(i),
                                       clio::run::PoolQuery::Local());
    d.Wait();
    CHK(d->GetReturnCode() == 0);
  }
  auto refresh = ballast.core.AsyncStatTargets(clio::run::PoolQuery::Local());
  refresh.Wait();
  CHK(refresh->GetReturnCode() == 0);
  const u64 before = ballast.Free();
  rc = f.Write(ino, at, bytes.data(), bytes.size());
  fprintf(stderr, "%zu small blobs deleted, free bytes %llu, 1 MiB write "
          "returned %lld\n", kSmall, static_cast<unsigned long long>(before),
          static_cast<long long>(rc));
  CHK(rc == static_cast<std::int64_t>(bytes.size()));
  // A little may have gone to refill the reserve; none may count twice.
  CHK(before >= 15u << 20);
  CHK(before <= 18u << 20);
  f.Unmount();
}

}  // namespace

TEST_CASE("single_fs child phase body (runs in a child process)",
          "[single_fs_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  if (phase == "ns") {
    PhaseNs();
  } else if (phase == "dir") {
    PhaseDir();
  } else if (phase == "evict") {
    PhaseEvict();
  } else if (phase == "cut_work") {
    PhaseCutWork();
  } else if (phase == "cut_verify") {
    PhaseCutVerify();
  } else if (phase == "span_work") {
    PhaseSpanWork();
  } else if (phase == "span_verify") {
    PhaseSpanVerify();
  } else if (phase == "busy_work") {
    PhaseBusyWork();
  } else if (phase == "busy_verify") {
    PhaseBusyVerify();
  } else if (phase == "handover_work") {
    PhaseHandOverWork();
  } else if (phase == "growth_waits") {
    PhaseGrowthWaits();
  } else if (phase == "handover_killed") {
    PhaseHandOverVerify(false);
  } else if (phase == "handover_power") {
    PhaseHandOverVerify(true);
  } else if (phase == "gap_work") {
    PhaseGapWork();
  } else if (phase == "gap_verify") {
    PhaseGapVerify();
  } else if (phase == "adopt_work") {
    PhaseAdoptWork();
  } else if (phase == "adopt_race") {
    PhaseAdoptRace();
  } else if (phase == "adopt_verify") {
    PhaseAdoptVerify();
  } else if (phase == "super") {
    PhaseSuper();
  } else if (phase == "blank") {
    PhaseBlank();
  } else if (phase == "holes") {
    PhaseHoles();
  } else if (phase == "kill_work") {
    PhaseKillWork();
  } else if (phase == "kill_verify") {
    PhaseKillVerify();
  } else if (phase == "drop_one") {
    PhaseDropOne();
  } else if (phase == "trunc_full") {
    PhaseTruncFull();
  } else if (phase == "full_attrs") {
    PhaseFullAttrs();
  } else if (phase == "full_names") {
    PhaseFullNames();
  } else if (phase == "held_space") {
    PhaseHeldSpace();
  } else if (phase == "super_layout") {
    PhaseSuperLayout();
  } else if (phase == "old_layout") {
    PhaseOldLayout();
  } else if (phase == "convert_refused") {
    PhaseConvertRefused();
  } else if (phase == "convert") {
    PhaseConvert();
  } else if (phase == "convert_no_room") {
    PhaseConvertNoRoom();
  } else if (phase == "convert_tight") {
    PhaseConvertTight();
  } else if (phase == "forget_name") {
    PhaseForgetName();
  } else if (phase == "lose_page") {
    PhaseLosePage();
  } else if (phase == "convert_lost") {
    PhaseConvertLost();
  } else if (phase == "convert_strays") {
    PhaseConvertStrays();
  } else {
    FAIL("unknown phase " << phase);
  }
  fflush(stderr);
  _exit(0);  // skip client teardown: a phase is done when it returns
}

TEST_CASE("single_fs: namespace operations across remounts", "[single_fs]") {
  RunPhases({"ns"});
}

TEST_CASE("single_fs: a directory across block splits", "[single_fs]") {
  RunPhases({"dir"});
}

TEST_CASE("single_fs: a tiny cache budget evicts and reloads", "[single_fs]") {
  RunPhases({"evict"});
}

TEST_CASE("single_fs: a written range is never read as a hole",
          "[single_fs]") {
  RunPhases({"holes"});
}

TEST_CASE("single_fs: the written map against a byte model", "[single_fs]") {
  // Small limits, so files overflow and the whole map resets now and then.
  sfs::WrittenMap map(/*max_file_pages=*/6, /*max_pages=*/12);
  std::mt19937_64 rng(7);
  constexpr u64 kBytes = 9 * sfs::kPageSize;
  u64 next = 100;
  map.Reset(next);
  std::map<u64, std::vector<std::pair<u64, u64>>> puts;
  size_t hits = 0;
  for (int i = 0; i < 20000; ++i) {
    if (i % 50 == 0) {
      puts[next++];
      if (puts.size() > 5) {
        const u64 gone = std::next(puts.begin(), rng() % 4)->first;
        puts.erase(gone);
        map.Drop(gone);
      }
    }
    const u64 ino = std::next(puts.begin(), rng() % puts.size())->first;
    const u64 off = rng() % kBytes;
    const u64 n = 1 + rng() % (rng() % 2 == 0 ? 5000 : 2 * sfs::kPageSize);
    auto overlaps = [&](u64 lo, u64 hi) {
      return std::any_of(puts[ino].begin(), puts[ino].end(), [&](auto &p) {
        return p.first < hi && lo < p.second;
      });
    };
    if (map.Unwritten(ino, off, n)) {
      ++hits;
      REQUIRE(!overlaps(off, off + n));
    }
    if (rng() % 4 == 0) {
      std::vector<u64> first;
      map.Mark(ino, off, n, next, &first);
      for (const u64 p : first) {
        REQUIRE(!overlaps(p * sfs::kPageSize, (p + 1) * sfs::kPageSize));
      }
      puts[ino].push_back({off, off + n});
      REQUIRE(!map.Unwritten(ino, off + n / 2, 1));
    }
    REQUIRE(map.Pages() <= 12);
    REQUIRE(!map.Unwritten(99, off, n));  // older than this mount
  }
  INFO("unwritten answers " << hits);
  REQUIRE(hits > 500);
}

TEST_CASE("single_fs: a daemon killed after a truncate loses no fsynced data",
          "[single_fs][crash]") {
  RunPhases({"cut_work", "cut_verify"});
}

TEST_CASE("single_fs: a truncate that fails on a full store changes nothing",
          "[single_fs]") {
  // The core would let the truncate use its reserve for full stores.
  ctp::SystemInfo::Setenv("CLIO_TEST_NO_RESERVE", "1", 1);
  RunPhases({"trunc_full"});
  ctp::SystemInfo::Unsetenv("CLIO_TEST_NO_RESERVE");
}

/** Run phases on a store whose reserve is 1 MiB, as on a 64 MiB one. */
void RunWithSmallReserve(const std::vector<std::string> &phases) {
  ctp::SystemInfo::Setenv("CLIO_TEST_RESERVE_BYTES", "1048576", 1);
  RunPhases(phases);
  ctp::SystemInfo::Unsetenv("CLIO_TEST_RESERVE_BYTES");
}

TEST_CASE("single_fs: attribute changes on a full store can be written back",
          "[single_fs]") {
  RunWithSmallReserve({"full_attrs"});
}

TEST_CASE("single_fs: file data leaves room for the names made before it",
          "[single_fs]") {
  RunWithSmallReserve({"full_names"});
}

TEST_CASE("single_fs: freed space counts as free before the next commit",
          "[single_fs]") {
  RunWithSmallReserve({"held_space"});
}

TEST_CASE("single_fs: a count of the free space without a full write-back "
          "is as good", "[single_fs]") {
  // What a store does while it has plenty of space, on small ones.
  ctp::SystemInfo::Setenv("CLIO_TEST_ROOMY_BYTES", "1", 1);
  RunWithSmallReserve({"full_attrs"});
  RunWithSmallReserve({"full_names"});
  RunWithSmallReserve({"held_space"});
  ctp::SystemInfo::Unsetenv("CLIO_TEST_ROOMY_BYTES");
}

TEST_CASE("single_fs: a write-back waits for a stream of data, not forever",
          "[single_fs]") {
  const sfs::Options o;
  const u64 stream = 64u << 20;
  REQUIRE(sfs::WriteBackWaits(stream, o.writeback_ms, o));
  REQUIRE(sfs::WriteBackWaits(stream, o.writeback_rest_ms - 1, o));
  REQUIRE_FALSE(sfs::WriteBackWaits(stream, o.writeback_rest_ms, o));
  REQUIRE_FALSE(sfs::WriteBackWaits(0, o.writeback_ms, o));
  REQUIRE_FALSE(sfs::WriteBackWaits(4096, o.writeback_ms, o));
}

TEST_CASE("single_fs: replay takes a journal chunk that spans the write-back",
          "[single_fs][crash]") {
  RunPhases({"span_work", "span_verify"});
}

TEST_CASE("single_fs: fsync does not wait for a write-back",
          "[single_fs][crash]") {
  RunPhases({"busy_work", "busy_verify"});
}

TEST_CASE("single_fs: a journal with a gap is not mounted",
          "[single_fs][crash]") {
  RunPhases({"gap_work", "gap_verify"});
}

TEST_CASE("single_fs: a gap left by deferred syncs is mounted up to it",
          "[single_fs][crash]") {
  ctp::SystemInfo::Setenv(kDeferredEnv, "1", 1);
  RunPhases({"gap_work", "gap_verify"});
  ctp::SystemInfo::Unsetenv(kDeferredEnv);
}

/**
 * Replace the runtime kAdoptRounds times under a live phase, then mount
 * again and compare the files whose fsync returned 0.
 * @param phase_name the phase that keeps the filesystem mounted
 */
void RunRuntimeReplaced(const std::string &phase_name) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "first"));
  std::atomic<int> rc{-1};
  std::atomic<bool> done{false};
  std::thread phase([&] {
    rc = RunPhase(phase_name, work);
    done = true;
  });
  bool ok = true;
  for (int round = 0; round < kAdoptRounds && ok; ++round) {
    const std::string r = std::to_string(round);
    while (!fs::exists(work / (kAdoptReady + r)) && !done.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    rt->server.Kill();
    // A client probes its runtime once a second; one back before the probe is
    // taken for the old one and the client waits forever (#1583).
    std::this_thread::sleep_for(std::chrono::milliseconds(kAdoptDownMs));
    rt = std::make_unique<Runtime>();
    ok = rt->Start(work, true, "again" + r);
    std::ofstream(work / (kAdoptUp + r)) << "up\n";
  }
  phase.join();
  REQUIRE(ok);
  REQUIRE(rc == 0);
  REQUIRE(RunPhase("adopt_verify", work) == 0);
  rt->Stop(work);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: fsync keeps its promise when the runtime is replaced",
          "[single_fs][crash]") {
  RunRuntimeReplaced("adopt_work");
}

TEST_CASE("single_fs: fsync keeps its promise for writes racing a restart",
          "[single_fs][crash]") {
  RunRuntimeReplaced("adopt_race");
}

TEST_CASE("single_fs: a store without a usable superblock is not formatted",
          "[single_fs][crash]") {
  RunPhases({"super"});
}

TEST_CASE("single_fs: a blank store is formatted", "[single_fs]") {
  RunPhases({"blank"});
}

/**
 * Run the endless kill_work phase and kill it.
 * @param work the test's storage root
 * @param ms how long after its first fsynced file
 * @return 0 when killed as planned
 */
int RunKillWork(const fs::path &work, int ms) {
  return RunPhase("kill_work", work, ms,
                  ctp::SystemInfo::Getenv(kLedgerEnv));
}

/** What happens to the runtime after the daemon is killed. */
enum class RuntimeFate { kLives, kKilled, kStopped, kPowerLoss };

/**
 * Kill the daemon `rounds` times mid-workload; verify after each.
 * @param rounds how many times
 * @param fate the runtime lives on, is SIGKILLed too, or is stopped in order;
 *  a power loss is a kill after which the next runtime believes the machine
 *  was restarted, and drops the log records no commit covers
 */
void RunDaemonKills(int rounds, RuntimeFate fate) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  auto boot = [](const std::string &id) {
    ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID", id, 1);
  };
  if (fate == RuntimeFate::kPowerLoss) boot("first");
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "first"));
  for (int r = 0; r < rounds; ++r) {
    INFO("round " << r);
    REQUIRE(RunKillWork(work, 1500 + 700 * r) == 0);
    if (fate != RuntimeFate::kLives) {
      if (fate != RuntimeFate::kStopped) {
        rt->server.Kill();  // with the daemon's puts in flight
      } else {
        rt->server.Stop();
      }
      if (fate == RuntimeFate::kPowerLoss) boot("boot" + std::to_string(r));
      rt = std::make_unique<Runtime>();
      REQUIRE(rt->Start(work, true, "r" + std::to_string(r)));
    }
    REQUIRE(RunPhase("kill_verify", work) == 0);
  }
  if (fate == RuntimeFate::kPowerLoss) {
    ctp::SystemInfo::Unsetenv("CLIO_TEST_BOOT_ID");
  }
  rt->Stop(work);
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

/**
 * The format magic of every core WAL shard under `work`.
 * @param work the test's storage root
 * @return magic per shard file ("core_meta.tag.0" ...)
 */
std::map<std::string, uint32_t> WalMagics(const fs::path &work) {
  std::map<std::string, uint32_t> out;
  for (const auto &e : fs::directory_iterator(work)) {
    const std::string n = e.path().filename().string();
    const bool shard = n.rfind("core_meta.tag.", 0) == 0 ||
                       n.rfind("core_meta.blob.", 0) == 0;
    if (!shard || n.find(".bad.") != std::string::npos ||
        n.find("tmp") != std::string::npos) {
      continue;
    }
    std::ifstream in(e.path(), std::ios::binary);
    uint32_t magic = 0;
    in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    out[n] = magic;
  }
  return out;
}

constexpr uint32_t kWal3Magic = 0x57414C33u;  // "WAL3"
constexpr uint32_t kWal4Magic = 0x57414C34u;  // "WAL4"

/**
 * Upgrade a store an older build wrote (WAL3 shards, layout 1) and kill
 * everything at `point` of the upgrade (#1615). The next start, on this
 * build, must mount it with every fsynced file, and a mount must finish the
 * upgrade: layout 2 and only WAL4 shards.
 * @param point CLIO_TEST_KILL_AT value, or empty for an upgrade not killed
 * @param in_runtime the point is in the runtime (else in the daemon)
 */
void RunUpgradeKill(const std::string &point, bool in_runtime) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  // 1. The older build's store: fsynced files, then a kill of everything.
  ctp::SystemInfo::Setenv("CLIO_TEST_OLD_FORMAT", "1", 1);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "old"));
  REQUIRE(RunKillWork(work, 3000) == 0);
  rt->server.Kill();
  ctp::SystemInfo::Unsetenv("CLIO_TEST_OLD_FORMAT");
  {
    const auto magics = WalMagics(work);
    REQUIRE_FALSE(magics.empty());
    for (const auto &m : magics) {
      INFO(m.first);
      REQUIRE(m.second == kWal3Magic);
    }
  }
  // 2. This build, killed at `point` of the upgrade: the mount at the start
  // of kill_work writes layout 2 and has the core snapshot.
  if (in_runtime) ctp::SystemInfo::Setenv("CLIO_TEST_KILL_AT", point, 1);
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "upgrade"));
  if (!in_runtime && !point.empty()) {
    ctp::SystemInfo::Setenv("CLIO_TEST_KILL_AT", point, 1);
  }
  // The daemon exits by itself at a daemon point; at a runtime point it
  // fails or hangs once the runtime is gone. Either way what counts is what
  // the store holds afterwards.
  const int rc = RunPhase("kill_work", work, 4000);
  INFO("upgrade phase rc " << rc);
  ctp::SystemInfo::Unsetenv("CLIO_TEST_KILL_AT");
  if (in_runtime && !point.empty()) {
    for (int i = 0; i < 100 && rt->server.IsRunning(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    REQUIRE_FALSE(rt->server.IsRunning());  // it reached the point
  }
  rt->server.Kill();
  // 3. Restart and verify: every fsynced file, and the upgrade done.
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "after"));
  REQUIRE(RunPhase("kill_verify", work) == 0);
  REQUIRE(RunPhase("super_layout", work) == 0);
  rt->Stop(work);
  for (const auto &m : WalMagics(work)) {
    INFO(m.first);
    REQUIRE(m.second == kWal4Magic);
  }
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: an older build's store is upgraded", "[single_fs][crash]") {
  RunUpgradeKill("", false);
}

TEST_CASE("single_fs: an upgrade killed after the layout write",
          "[single_fs][crash]") {
  RunUpgradeKill("sfs_layout_written", false);
}

TEST_CASE("single_fs: an upgrade killed mid-snapshot", "[single_fs][crash]") {
  RunUpgradeKill("core_snapshot_unpublished", true);
}

TEST_CASE("single_fs: an upgrade killed before the WAL3 shards are rewritten",
          "[single_fs][crash]") {
  RunUpgradeKill("core_snapshot_published", true);
}

/**
 * Write the files of a store to be converted, and kill the daemon while it
 * writes. They must fill several batches, however slow the machine is: 60
 * ledger lines are at least 30 files that stay.
 * @param work the test's storage root
 * @return 0 when killed as planned
 */
int RunOldWork(const fs::path &work) {
  return RunPhase("kill_work", work, 500, (work / "ledger.txt").string(), 60);
}

/**
 * Convert a store with one data tag per file, killing the daemon and the
 * runtime at `point`; the mount after that finishes it. Every fsynced file
 * must be there with its bytes.
 * @param point CLIO_TEST_KILL_AT value, or empty for no kill
 */
void RunConvertKill(const std::string &point) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "old"));
  REQUIRE(RunOldWork(work) == 0);
  REQUIRE(RunPhase("old_layout", work) == 0);
  REQUIRE(RunPhase("convert_refused", work) == 0);
  REQUIRE(RunPhase("convert_no_room", work) == 0);
  ctp::SystemInfo::Setenv(kConvertEnv, "1", 1);
  REQUIRE(RunPhase("convert_strays", work) == 0);
  if (!point.empty()) {
    ctp::SystemInfo::Setenv("CLIO_TEST_KILL_AT", point, 1);
    REQUIRE(RunPhase("convert", work) == 137);  // it reached the point
    ctp::SystemInfo::Unsetenv("CLIO_TEST_KILL_AT");
    rt->server.Kill();
    rt = std::make_unique<Runtime>();
    REQUIRE(rt->Start(work, true, "after"));
    ctp::SystemInfo::Unsetenv(kConvertEnv);
    REQUIRE(RunPhase("convert_refused", work) == 0);
    ctp::SystemInfo::Setenv(kConvertEnv, "1", 1);
  }
  REQUIRE(RunPhase("convert", work) == 0);
  ctp::SystemInfo::Unsetenv(kConvertEnv);
  rt->server.Kill();
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "done"));
  REQUIRE(RunPhase("kill_verify", work) == 0);  // without the setting
  REQUIRE(RunPhase("super_layout", work) == 0);
  rt->Stop(work);
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: a store with a data tag per file is converted",
          "[single_fs_convert]") {
  RunConvertKill("");
}

TEST_CASE("single_fs: a conversion killed at any step is finished",
          "[single_fs_convert_kill]") {
  for (const char *point :
       {"sfs_convert_marked", "sfs_convert_copied:3", "sfs_convert_synced:2",
        "sfs_convert_deleted:2", "sfs_convert_done"}) {
    INFO(point);
    RunConvertKill(point);
  }
}

/** Set an environment variable for one scope. */
struct EnvGuard {
  EnvGuard(const char *name, const std::string &value) : name_(name) {
    ctp::SystemInfo::Setenv(name, value, 1);
  }
  ~EnvGuard() { ctp::SystemInfo::Unsetenv(name_); }
  const char *name_;
};

TEST_CASE("single_fs: a store whose name is a pattern is converted",
          "[single_fs_convert]") {
  EnvGuard name(kNameEnv, "fs+1 (a.b)");
  RunConvertKill("");
}

/**
 * Make a store with a data tag per file.
 * @param work the test's storage root
 * @return its runtime, or null
 */
std::unique_ptr<Runtime> StartOldStore(const fs::path &work) {
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  auto rt = std::make_unique<Runtime>();
  if (!rt->Start(work, false, "old") ||
      RunOldWork(work) != 0 ||
      RunPhase("old_layout", work) != 0) {
    return nullptr;
  }
  return rt;
}

/** Verify a converted store and remove it. */
void EndConverted(const fs::path &work, Runtime *rt) {
  REQUIRE(RunPhase("kill_verify", work) == 0);
  REQUIRE(RunPhase("super_layout", work) == 0);
  rt->Stop(work);
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: a killed conversion goes on when its copies fill the store",
          "[single_fs_convert]") {
  const fs::path work = WorkDir();
  auto rt = StartOldStore(work);
  REQUIRE(rt != nullptr);
  EnvGuard convert(kConvertEnv, "1");
  {
    EnvGuard batch(kBatchEnv, "160");  // all in one batch
    EnvGuard kill("CLIO_TEST_KILL_AT", "sfs_convert_synced");
    REQUIRE(RunPhase("convert", work) == 137);
  }
  rt->server.Kill();
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "after"));
  REQUIRE(RunPhase("convert_tight", work) == 0);
  EndConverted(work, rt.get());
}

TEST_CASE("single_fs: a tag whose deletion was cut short is deleted again",
          "[single_fs_convert]") {
  const fs::path work = WorkDir();
  auto rt = StartOldStore(work);
  REQUIRE(rt != nullptr);
  EnvGuard convert(kConvertEnv, "1");
  {
    EnvGuard kill("CLIO_TEST_KILL_AT", "sfs_convert_deleted");
    REQUIRE(RunPhase("convert", work) == 137);
  }
  REQUIRE(RunPhase("forget_name", work) == 0);
  {
    EnvGuard kill("CLIO_TEST_KILL_AT", "sfs_convert_done");
    REQUIRE(RunPhase("convert", work) == 137);
  }
  REQUIRE(RunPhase("convert", work) == 0);
  EndConverted(work, rt.get());
}

TEST_CASE("single_fs: a store with an unreadable page is not converted",
          "[single_fs_convert]") {
  const fs::path work = WorkDir();
  auto rt = StartOldStore(work);
  REQUIRE(rt != nullptr);
  REQUIRE(RunPhase("lose_page", work) == 0);
  rt->server.Kill();
  EnvGuard lose("CLIO_TEST_RESTORE_LOSES", kLostPage);
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "after"));
  EnvGuard convert(kConvertEnv, "1");
  REQUIRE(RunPhase("convert_lost", work) == 0);
  REQUIRE(RunPhase("convert", work) == 0);
  EndConverted(work, rt.get());
}

/**
 * Files made without an fsync, then the daemon and the runtime are killed.
 * @param power the next runtime believes the machine was restarted, and drops
 *  the log records that no drive flush covered
 */
void RunHandOver(bool power) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  EnvGuard boot("CLIO_TEST_BOOT_ID", "before");
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "work"));
  REQUIRE(RunPhase("handover_work", work) == 0);
  rt->server.Kill();
  if (power) ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID", "after", 1);
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "verify"));
  REQUIRE(RunPhase(power ? "handover_power" : "handover_killed", work) == 0);
  rt->Stop(work);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: a kill takes nothing the journal thread stored",
          "[single_fs][crash]") {
  RunHandOver(false);
}

TEST_CASE("single_fs: only the growth of files waits for the journal",
          "[single_fs]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "growth"));
  REQUIRE(RunPhase("growth_waits", work) == 0);
  rt->Stop(work);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: a power loss takes only the end of what was not fsynced",
          "[single_fs][crash]") {
  RunHandOver(true);
}

/**
 * Two work phases, each ended by killing the daemon and runtime, with no
 * verify between them: the first writer's last intent is still open when
 * the second writes its own. kill_verify must track both.
 * @param drop unlink a ledgered file first (the checker's control)
 * @return kill_verify's exit code
 */
int RunTwoWorkPhases(bool drop) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "one"));
  REQUIRE(RunKillWork(work, 3000) == 0);
  rt->server.Kill();
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "two"));
  REQUIRE(RunKillWork(work, 4000) == 0);
  rt->server.Kill();
  rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, true, "verify"));
  if (drop) REQUIRE(RunPhase("drop_one", work) == 0);
  const int rc = RunPhase("kill_verify", work);
  rt->Stop(work);
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
  return rc;
}

TEST_CASE("single_fs: two killed work phases keep what was fsynced",
          "[single_fs][crash]") {
  REQUIRE(RunTwoWorkPhases(false) == 0);
}

TEST_CASE("single_fs: the kill checker sees a file lost across two phases",
          "[single_fs][crash]") {
  // The control: a ledgered file removed on purpose must be reported, so
  // tracking each writer's open intent does not hide a real loss.
  REQUIRE(RunTwoWorkPhases(true) != 0);
}

TEST_CASE("single_fs: the daemon killed mid-workload keeps what it fsynced",
          "[single_fs][crash]") {
  RunDaemonKills(4, RuntimeFate::kLives);
}

TEST_CASE("single_fs: kills among back-to-back write-backs keep the fsyncs",
          "[single_fs][crash]") {
  EnvGuard rounds(kRoundsEnv, "1");
  RunDaemonKills(3, RuntimeFate::kKilled);
}

TEST_CASE("single_fs: power losses among back-to-back write-backs do too",
          "[single_fs][crash]") {
  EnvGuard rounds(kRoundsEnv, "1");
  RunDaemonKills(4, RuntimeFate::kPowerLoss);
}

TEST_CASE("single_fs: daemon and runtime killed keep what was fsynced",
          "[single_fs][crash]") {
  RunDaemonKills(3, RuntimeFate::kKilled);
}

TEST_CASE("single_fs: daemon killed and runtime stopped keep what was fsynced",
          "[single_fs][crash]") {
  RunDaemonKills(2, RuntimeFate::kStopped);
}

SIMPLE_TEST_MAIN()
