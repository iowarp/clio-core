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
#include <map>
#include <mutex>
#include <random>
#include <set>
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
constexpr const char *kLedgerEnv = "CLIO_SINGLE_FS_TEST_LEDGER";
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
       "      metadata_log_path: \"" << p("core_meta") << "\"\n";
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

/**
 * Run a phase in a child process.
 * @param kill_after_ms > 0: SIGKILL the child after this long
 * @return its exit code (0 when killed as planned)
 */
int RunPhase(const std::string &phase, const fs::path &work,
             int kill_after_ms = 0) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  const auto t0 = std::chrono::steady_clock::now();
  int rc = 0;
  if (kill_after_ms > 0) {
    ctp::SpawnedProcess proc =
        ctp::SystemInfo::SpawnProcess(SINGLE_FS_TEST_EXE, {"[single_fs_child]"}, log);
    if (!proc.valid) return -1;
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
  if (rc != 0) DumpLog(log);
  return rc;
}

/** Start a runtime over `work`; recover = reopen the existing storage. */
struct Runtime {
  clio::run::test::RuntimeServer server;
  bool Start(const fs::path &work, bool recover, const std::string &tag) {
    ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
    ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
    ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
    ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / ("runtime_" + tag + ".log")).string(), 1);
    if (!server.Start(Port(), "127.0.0.1", false, false, recover)) return false;
    return server.WaitForReady();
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
  o.name = "single_fs_test";
  o.cache_bytes = cache;
  o.flush_ms = 20;
  o.writeback_ms = 200;
  return o;
}

/** Walk a path from the root (taking and dropping a lookup per step). */
int Resolve(sfs::Fs &f, const std::string &path, sfs::Attr *out) {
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
  CHK(f.UnwrittenReads() == before + 2);
  CHK(f.Read(ino, 10000, 100, b.data()) == 0);
  CHK(f.Read(ino, 99999, 1, b.data()) == 0);
  // One written byte: only its own block goes to the store.
  CHK(f.Write(ino, 5000, "Z", 1) == 1);
  CHK(f.Read(ino, 4096, 1, b.data()) == 1 && b[0] == 0);
  CHK(f.Read(ino, 0, 5001, b.data()) == 5001 && b[5000] == 'Z');
  CHK(f.UnwrittenReads() == before + 2);
  CHK(f.Read(ino, 0, 4096, b.data()) == 4096 && b[0] == 0);
  CHK(f.UnwrittenReads() == before + 3);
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
    CHK(f.UnwrittenReads() > 100);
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
  sfs::Fs f(Opts(1u << 20));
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
  std::string pend_prev, pend_gone;  // an intent with no completion yet
  std::ifstream in(ledger);
  std::string op, name;
  while (in >> op >> name) {
    if (op == "w") {
      int seed = 0;
      size_t size = 0;
      in >> seed >> size;
      want[name] = {seed, size};
    } else if (op == "p") {
      pend_prev = name;
      in >> pend_gone;
    } else if (op == "r") {
      want[name + "r"] = want[name];
      want.erase(name);
    } else if (op == "u") {
      want.erase(name);
      pend_prev.clear();
      pend_gone.clear();
    } else if (op == "c") {  // an intent a verify found had not happened
      pend_prev.clear();
      pend_gone.clear();
    }
  }
  fprintf(stderr, "kill verify: %zu ledgered files\n", want.size());
  CHK(!want.empty());
  sfs::Fs f(Opts());
  CHK(MountFs(f) == 0);
  for (const auto &[n, sv] : want) {
    sfs::Attr a;
    int rc = Resolve(f, "/k/" + n, &a);
    if (rc == ENOENT && n == pend_gone) continue;  // its unlink went through
    if (rc == ENOENT && n == pend_prev) {
      rc = Resolve(f, "/k/" + n + "r", &a);  // its rename went through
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
  if (!pend_prev.empty()) {
    sfs::Attr a;
    std::ofstream led(ledger, std::ios::app);
    if (Resolve(f, "/k/" + pend_prev, &a) == ENOENT) {
      led << "r " << pend_prev << "\n";
    }
    if (Resolve(f, "/k/" + pend_gone, &a) == ENOENT) {
      led << "u " << pend_gone << "\n";
    } else {
      led << "c " << pend_gone << "\n";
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
  } else if (phase == "holes") {
    PhaseHoles();
  } else if (phase == "kill_work") {
    PhaseKillWork();
  } else if (phase == "kill_verify") {
    PhaseKillVerify();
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

/** Kill the daemon `rounds` times mid-workload; verify after each. */
void RunDaemonKills(int rounds, bool kill_runtime) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv(kLedgerEnv, (work / "ledger.txt").string(), 1);
  auto rt = std::make_unique<Runtime>();
  REQUIRE(rt->Start(work, false, "first"));
  for (int r = 0; r < rounds; ++r) {
    INFO("round " << r);
    REQUIRE(RunPhase("kill_work", work, 1500 + 700 * r) == 0);
    if (kill_runtime) {
      rt->server.Stop();  // SIGKILL with the daemon's puts in flight
      rt = std::make_unique<Runtime>();
      REQUIRE(rt->Start(work, true, "r" + std::to_string(r)));
    }
    REQUIRE(RunPhase("kill_verify", work) == 0);
  }
  rt->Stop(work);
  ctp::SystemInfo::Unsetenv(kLedgerEnv);
  if (ctp::SystemInfo::Getenv("SFS_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("single_fs: the daemon killed mid-workload keeps what it fsynced",
          "[single_fs][crash]") {
  RunDaemonKills(4, false);
}

TEST_CASE("single_fs: daemon and runtime killed keep what was fsynced",
          "[single_fs][crash]") {
  RunDaemonKills(3, true);
}

SIMPLE_TEST_MAIN()
