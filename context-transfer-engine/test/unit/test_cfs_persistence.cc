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
 * A persistent clio-fs (the configuration of the "persistent local
 * filesystem" tutorial) keeps files across a runtime restart.
 *
 * The runtime runs the full chain a mount uses -- shm cache over the
 * write-back cache, a volatile core, replication and a persistent core
 * with a long_term file tier, stream with a size log, filesystem with a
 * namespace log -- from one config file, so every start composes it the
 * same way. Each phase runs in a CHILD process (this
 * binary, filtered to the [persist_child] case) so a client never outlives
 * the runtime it attached to:
 *
 *   write  -> stop (graceful, or killed) -> start without --fresh -> verify
 *
 * Covered: file pages (several 1 MiB pages, through the shm cache), logical
 * size (a partial last page and a shrinking truncate), the namespace (a
 * rename), and a file never fsynced, which only a graceful stop must keep.
 */

#include <fcntl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/core_client.h"
#include "clio_cte/filesystem/filesystem_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::filesystem::FsOff;
using clio::cte::filesystem::FsSsize;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10633;
/** Synced file: three full pages and a partial fourth. */
constexpr size_t kSyncedBytes = 3 * 1024 * 1024 + 4097;
/** Truncated file: written at 2 MiB, truncated to 1.5 MiB. */
constexpr size_t kTruncWritten = 2 * 1024 * 1024;
constexpr size_t kTruncLength = 1536 * 1024;
/** Renamed and unsynced files. */
constexpr size_t kSmallBytes = 64 * 1024 + 7;

constexpr const char *kSynced = "clio::/persist_synced.bin";
constexpr const char *kTrunc = "clio::/persist_trunc.bin";
constexpr const char *kRenameSrc = "clio::/persist_rename_src.bin";
constexpr const char *kRenameDst = "clio::/persist_renamed.bin";
constexpr const char *kUnsynced = "clio::/persist_unsynced.bin";
constexpr const char *kVisible = "clio::/persist_visible.bin";

/** Env var naming the phase a child runs ("write" or "verify"). */
constexpr const char *kPhaseEnv = "CLIO_PERSIST_PHASE";
/** Env var: "1" when the verify phase must also find the unsynced file. */
constexpr const char *kExpectUnsyncedEnv = "CLIO_PERSIST_EXPECT_UNSYNCED";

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
 * The test's working directory (config, devices, logs).
 * @return a per-user path under the temp directory
 */
fs::path WorkDir() {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = ctp::SystemInfo::Getenv("USERNAME");
  if (user.empty()) user = "user";
  return fs::temp_directory_path() / ("clio_cfs_persistence_" + user);
}

/**
 * Write the runtime config: the persistent-filesystem chain.
 * @param work working directory
 * @param stream_pool list a stream pool for the filesystem to use; false: the
 *        filesystem creates its own
 * @return the config path
 */
std::string WriteConfig(const fs::path &work, bool stream_pool = true) {
  auto p = [&work](const char *name) {
    return (work / name).generic_string();
  };
  const std::string yaml = p("persistent.yaml");
  std::ofstream f(yaml);
  f << "compose:\n"
       // Persistent core: the durable copy of every file lives here.
       "  - mod_name: clio_cte_core\n"
       "    pool_name: cte_main\n"
       "    pool_query: local\n"
       "    pool_id: \"512.0\"\n"
       "    durability: persistent\n"
       "    storage:\n"
       "      - path: \"" << p("durable_tier.dat") << "\"\n"
       "        bdev_type: file\n"
       "        capacity_limit: 256mb\n"
       "        score: 0.2\n"
       "        persistence_level: long_term\n"
       "    performance:\n"
       "      metadata_log_path: \"" << p("cte_metadata_log") << "\"\n"
       // Volatile core: where the write-back cache lands writes first.
       "  - mod_name: clio_cte_core\n"
       "    pool_name: cte_volatile\n"
       "    pool_query: local\n"
       "    pool_id: \"540.0\"\n"
       "    durability: volatile\n"
       "    storage:\n"
       "      - path: \"ram::persist_ram\"\n"
       "        bdev_type: ram\n"
       "        capacity_limit: 128mb\n"
       "        score: 1.0\n"
       "  - mod_name: clio_cte_replication\n"
       "    pool_name: clio_cte_replication\n"
       "    pool_query: local\n"
       "    pool_id: \"561.0\"\n"
       "    next_pool_id: \"512.0\"\n"
       "    replication_factor: 1\n"
       "    replica_score: 0.2\n"
       // No periodic flush within the test: only fsync and the flush a
       // graceful stop runs can make bytes durable, so each is what is tested.
       "  - mod_name: clio_cte_core_persist_write_back\n"
       "    pool_name: clio_cte_core_persist_write_back\n"
       "    pool_query: local\n"
       "    pool_id: \"567.0\"\n"
       "    next_volatile: \"540.0\"\n"
       "    next_persistent: \"561.0\"\n"
       "    flush_period_ms: 600000\n"
       "    flush_pool: \"568.0\"\n"
       "    fallback_to_persistent: true\n"
       "  - mod_name: clio_cte_core_shm_cache_writethru\n"
       "    pool_name: clio_cte_core_shm_cache_writethru\n"
       "    pool_query: local\n"
       "    pool_id: \"568.0\"\n"
       "    next_pool_id: \"567.0\"\n"
       "    md_only: false\n"
       "    invalidate_on_flush: true\n"
       "    capacity: \"64M\"\n";
  if (stream_pool) {
    f << "  - mod_name: clio_cte_stream\n"
         "    pool_name: clio_cte_stream\n"
         "    pool_query: local\n"
         "    pool_id: \"565.0\"\n"
         "    next_pool_id: \"568.0\"\n"
         "    staging_pool_id: \"561.0\"\n"
         "    log_path: \"" << p("cte_stream_log") << "\"\n";
  }
  f << "  - mod_name: clio_cte_filesystem\n"
       "    pool_name: clio_cte_filesystem\n"
       "    pool_query: local\n"
       "    pool_id: \"560.0\"\n"
       "    next_pool_id: \"568.0\"\n"
       "    metadata_log_path: \"" << p("cfs_namespace_log") << "\"\n";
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
int RunPhase(const std::string &phase, const fs::path &work) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  const int rc = RunToCompletion(CFS_PERSIST_TEST_EXE, {"[persist_child]"},
                                 log, 180);
  ctp::SystemInfo::Unsetenv(kPhaseEnv);
  if (rc != 0) {
    std::ifstream in(log);
    std::string line;
    while (std::getline(in, line)) INFO("  child| " << line);
  }
  return rc;
}

/**
 * Write a whole file, optionally fsync it, and close it.
 * @param cfs filesystem client
 * @param path clio:: path
 * @param data contents
 * @param sync fsync before close
 */
void WriteFile(clio::cte::filesystem::Client *cfs, const std::string &path,
               const std::vector<char> &data, bool sync) {
  int fd = cfs->OpenFd(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
  REQUIRE(fd >= 0);
  REQUIRE(cfs->WriteFd(fd, data.data(), data.size()) ==
          static_cast<FsSsize>(data.size()));
  if (sync) REQUIRE(cfs->SyncFd(fd) == 0);
  REQUIRE(cfs->CloseFd(fd) == 0);
}

/**
 * Size of a file as the filesystem reports it.
 * @param cfs filesystem client
 * @param path clio:: path
 * @param exists set to whether the path names a file
 * @return its logical size (0 when absent)
 */
clio::run::u64 SizeOf(clio::cte::filesystem::Client *cfs,
                      const std::string &path, bool *exists) {
  clio::run::u64 size = 0;
  *exists = false;
  // A missing path may also report failure; *exists stays false either way.
  (void)cfs->GetAttr(path.substr(sizeof("clio::") - 1), exists, &size);
  return size;
}

/**
 * Check one file's size and contents.
 * @param cfs filesystem client
 * @param path clio:: path
 * @param want expected contents
 */
void CheckFile(clio::cte::filesystem::Client *cfs, const std::string &path,
               const std::vector<char> &want) {
  INFO("checking " << path);
  bool exists = false;
  const clio::run::u64 got = SizeOf(cfs, path, &exists);
  if (got != want.size()) {
    // #1658: say which size won (the write's, the truncate's, or another).
    fprintf(stderr, "%s: size %llu, want %zu (exists %d)\n", path.c_str(),
            static_cast<unsigned long long>(got), want.size(),
            exists ? 1 : 0);
  }
  INFO("size read " << got << ", want " << want.size());
  REQUIRE(got == want.size());
  REQUIRE(exists);
  int fd = cfs->OpenFd(path, O_RDONLY, 0);
  REQUIRE(fd >= 0);
  std::vector<char> back(want.size(), 0);
  REQUIRE(cfs->PreadFd(fd, back.data(), back.size(), 0) ==
          static_cast<FsSsize>(back.size()));
  REQUIRE(back == want);
  REQUIRE(cfs->CloseFd(fd) == 0);
}

/** Child: write every file. Synced files are fsynced; one is not. */
void WritePhase(clio::cte::filesystem::Client *cfs) {
  // Native writes take the shared-memory page path: every page slice is a
  // copy into the CTE shm cache (its put counter moves by at least one per
  // page), not a Write task.
  const clio::cte::core::wtc::Stats *st = cfs->Cte()->CacheStats();
  REQUIRE(st != nullptr);
  const clio::run::u64 puts0 = st->puts_.load();
  WriteFile(cfs, kSynced, Pattern(kSyncedBytes, 1), true);
  const clio::run::u64 pages =
      (kSyncedBytes + clio::cte::filesystem::kFsPageSize - 1) /
      clio::cte::filesystem::kFsPageSize;
  INFO("shm cache puts: " << st->puts_.load() - puts0 << " for " << pages
                          << " pages");
  REQUIRE(st->puts_.load() - puts0 >= pages);

  // A size raised by page writes is visible before close, to stat and to a
  // second descriptor, with no size task (it is pending in shared memory).
  {
    const std::vector<char> v = Pattern(kSmallBytes, 5);
    int wfd = cfs->OpenFd(kVisible, O_CREAT | O_RDWR | O_TRUNC, 0644);
    REQUIRE(wfd >= 0);
    REQUIRE(cfs->WriteFd(wfd, v.data(), v.size()) ==
            static_cast<FsSsize>(v.size()));
    bool exists = false;
    REQUIRE(SizeOf(cfs, kVisible, &exists) == v.size());
    int rfd = cfs->OpenFd(kVisible, O_RDONLY, 0);
    REQUIRE(rfd >= 0);
    REQUIRE(cfs->SizeFd(rfd) == static_cast<FsOff>(v.size()));
    std::vector<char> back(v.size(), 0);
    REQUIRE(cfs->PreadFd(rfd, back.data(), back.size(), 0) ==
            static_cast<FsSsize>(back.size()));
    REQUIRE(back == v);
    REQUIRE(cfs->CloseFd(rfd) == 0);
    REQUIRE(cfs->CloseFd(wfd) == 0);
  }

  int fd = cfs->OpenFd(kTrunc, O_CREAT | O_RDWR | O_TRUNC, 0644);
  REQUIRE(fd >= 0);
  const std::vector<char> t = Pattern(kTruncWritten, 2);
  REQUIRE(cfs->WriteFd(fd, t.data(), t.size()) ==
          static_cast<FsSsize>(t.size()));
  REQUIRE(cfs->FtruncateFd(fd, kTruncLength) == 0);
  REQUIRE(cfs->SyncFd(fd) == 0);
  REQUIRE(cfs->CloseFd(fd) == 0);

  WriteFile(cfs, kRenameSrc, Pattern(kSmallBytes, 3), true);
  REQUIRE(cfs->RenamePath(kRenameSrc, kRenameDst) == 0);
  fd = cfs->OpenFd(kRenameDst, O_RDWR, 0);
  REQUIRE(fd >= 0);
  REQUIRE(cfs->SyncFd(fd) == 0);  // makes the new name durable
  REQUIRE(cfs->CloseFd(fd) == 0);

  WriteFile(cfs, kUnsynced, Pattern(kSmallBytes, 4), false);
}

/** Child: every fsynced file is back, byte for byte. */
void VerifyPhase(clio::cte::filesystem::Client *cfs) {
  CheckFile(cfs, kSynced, Pattern(kSyncedBytes, 1));
  std::vector<char> t = Pattern(kTruncWritten, 2);
  t.resize(kTruncLength);
  CheckFile(cfs, kTrunc, t);
  CheckFile(cfs, kRenameDst, Pattern(kSmallBytes, 3));
  bool exists = true;
  (void)SizeOf(cfs, kRenameSrc, &exists);
  REQUIRE_FALSE(exists);
  if (ctp::SystemInfo::Getenv(kExpectUnsyncedEnv) == "1") {
    CheckFile(cfs, kUnsynced, Pattern(kSmallBytes, 4));
  }
}

/** Files the truncate stress writes (env CFS_TRUNC_STRESS_N, default 32:
 *  the test tiers hold 256 MB). */
int TruncStressFiles() {
  const std::string n = ctp::SystemInfo::Getenv("CFS_TRUNC_STRESS_N");
  return n.empty() ? 32 : std::max(1, std::atoi(n.c_str()));
}

/** @param i file index @return the truncate stress's i-th path */
std::string TruncStressPath(int i) {
  return "clio::/trunc_stress_" + std::to_string(i) + ".bin";
}

/**
 * Count the stress files whose size is not the truncated length.
 * @param cfs filesystem client
 * @param when label for the printed mismatches
 * @return files at the wrong size
 */
int TruncStressMismatches(clio::cte::filesystem::Client *cfs,
                          const char *when) {
  int bad = 0;
  for (int i = 0; i < TruncStressFiles(); ++i) {
    bool exists = false;
    const clio::run::u64 got = SizeOf(cfs, TruncStressPath(i), &exists);
    if (got != kTruncLength) {
      ++bad;
      fprintf(stderr, "trunc_stress %s: %s size %llu, want %zu\n", when,
              TruncStressPath(i).c_str(),
              static_cast<unsigned long long>(got), kTruncLength);
    }
  }
  return bad;
}

/**
 * Child (#1658 stress): write 2 MiB, ftruncate to 1.5 MiB, fsync and close,
 * over many files; then check each size at once and again after the
 * background size drains had time to land.
 */
void TruncStressWritePhase(clio::cte::filesystem::Client *cfs) {
  // As WritePhase: binds the CTE shm cache the page path writes through.
  REQUIRE(cfs->Cte()->CacheStats() != nullptr);
  const std::vector<char> t = Pattern(kTruncWritten, 2);
  for (int i = 0; i < TruncStressFiles(); ++i) {
    const std::string path = TruncStressPath(i);
    int fd = cfs->OpenFd(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    REQUIRE(fd >= 0);
    REQUIRE(cfs->WriteFd(fd, t.data(), t.size()) ==
            static_cast<FsSsize>(t.size()));
    REQUIRE(cfs->FtruncateFd(fd, kTruncLength) == 0);
    INFO("file " << i);
    REQUIRE(cfs->SyncFd(fd) == 0);
    REQUIRE(cfs->CloseFd(fd) == 0);
  }
  const int now = TruncStressMismatches(cfs, "at once");
  std::this_thread::sleep_for(std::chrono::seconds(3));
  const int later = TruncStressMismatches(cfs, "after 3 s");
  fprintf(stderr, "trunc_stress write: %d files, %d wrong at once, %d wrong "
          "after 3 s\n", TruncStressFiles(), now, later);
  REQUIRE(now == 0);
  REQUIRE(later == 0);
}

/** Child (#1658 stress): after the restart every file is 1.5 MiB. */
void TruncStressVerifyPhase(clio::cte::filesystem::Client *cfs) {
  const int bad = TruncStressMismatches(cfs, "after restart");
  fprintf(stderr, "trunc_stress verify: %d files, %d wrong\n",
          TruncStressFiles(), bad);
  REQUIRE(bad == 0);
}

/** Files of the private stream pool cycle, and their size. */
constexpr int kSyncedFiles = 4;
constexpr size_t kPrivateBytes = 256 * 1024;

/**
 * Child: write (or check) files that are fsynced one by one, so no later
 * commit covers the last one's inode record.
 * @param cfs the bound client
 * @param verify check them instead of writing them
 */
void SyncedPhase(clio::cte::filesystem::Client *cfs, bool verify) {
  // As WritePhase: binds the CTE shm cache the page path writes through.
  REQUIRE(cfs->Cte()->CacheStats() != nullptr);
  for (int i = 0; i < kSyncedFiles; ++i) {
    const std::string path =
        "clio::/persist_synced_" + std::to_string(i) + ".bin";
    if (verify) {
      CheckFile(cfs, path, Pattern(kPrivateBytes, 30 + i));
    } else {
      WriteFile(cfs, path, Pattern(kPrivateBytes, 30 + i), true);
    }
  }
}

/**
 * Driver: this config names no stream pool, so the filesystem creates its
 * own. Its size log must come back with the filesystem (#1698): fsync files,
 * kill the runtime and start it as after a reboot (a new boot id), when the
 * core drops what no commit covers and the log is the only record of a size.
 */
void RunPrivateStreamCycle() {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF",
                          WriteConfig(work, /*stream_pool=*/false), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  for (const bool verify : {false, true}) {
    ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID", verify ? "boot-2" : "boot-1",
                            1);
    ctp::SystemInfo::Setenv(
        "CLIO_TEST_SERVER_LOG",
        (work / (verify ? "runtime_2.log" : "runtime_1.log")).string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE((verify ? server.Start(kPort, "127.0.0.1", false, false,
                                   /*recover=*/true)
                    : server.Start(kPort)));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(verify ? "synced_verify" : "synced_write", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  ctp::SystemInfo::Unsetenv("CLIO_TEST_BOOT_ID");
  fs::remove_all(work);
}

/**
 * Child: the first thing a fresh client does is open, write and fsync
 * (#1660, a duplicate of #1661: the full-tier EIO). Nothing else touches
 * the filesystem or CTE clients first, as an application that opens and
 * fsyncs at once.
 */
void FirstFsyncPhase(clio::cte::filesystem::Client *cfs) {
  const std::string path =
      "clio::/first_fsync_" + ctp::SystemInfo::Getenv("CFS_FIRST_FSYNC_N") +
      ".bin";
  // Odd clients truncate between the write and the fsync, as the #1658
  // stress phase did when its first fsync failed.
  const bool trunc =
      std::atoi(ctp::SystemInfo::Getenv("CFS_FIRST_FSYNC_N").c_str()) % 2 == 1;
  const std::vector<char> data = Pattern(kTruncWritten, 6);
  int fd = cfs->OpenFd(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
  REQUIRE(fd >= 0);
  REQUIRE(cfs->WriteFd(fd, data.data(), data.size()) ==
          static_cast<FsSsize>(data.size()));
  if (trunc) REQUIRE(cfs->FtruncateFd(fd, kTruncLength) == 0);
  const int rc = cfs->SyncFd(fd);
  INFO("first fsync rc " << rc << " errno " << errno);
  REQUIRE(rc == 0);
  REQUIRE(cfs->CloseFd(fd) == 0);
}

/**
 * Child: fill the persistent tier with fsynced 2 MiB files until an fsync
 * fails; it must say the store is full (ENOSPC), not EIO (#1661). The
 * write-back cache answers a flush that found no room without reaching the
 * cores, and the client used to read that as a dropped sync.
 */
void FullTierPhase(clio::cte::filesystem::Client *cfs) {
  // The durable tier holds 256 MB; twice that is certain to fill it.
  constexpr int kMaxFiles = 256;
  int failed_at = -1;
  int err = 0;
  for (int i = 0; i < kMaxFiles && failed_at < 0; ++i) {
    const std::string path = "clio::/full_" + std::to_string(i) + ".bin";
    const std::vector<char> data = Pattern(kTruncWritten, 10 + i);
    int fd = cfs->OpenFd(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) {
      failed_at = i;
      err = errno;
      break;
    }
    const FsSsize n = cfs->WriteFd(fd, data.data(), data.size());
    if (n != static_cast<FsSsize>(data.size())) {
      failed_at = i;
      err = errno;
    } else if (cfs->SyncFd(fd) != 0) {
      failed_at = i;
      err = errno;
    }
    (void)cfs->CloseFd(fd);
  }
  fprintf(stderr, "full_tier: first failure at file %d, errno %d\n",
          failed_at, err);
  INFO("first failure at file " << failed_at << ", errno " << err);
  REQUIRE(failed_at > 0);  // the tier took some files first
  REQUIRE(err == ENOSPC);
}

/**
 * Driver: start a fresh runtime, write, stop it, restart it with recovery,
 * verify, stop.
 * @param graceful true: `clio_run stop`; false: kill the runtime
 * @param write_phase the child phase that writes
 * @param verify_phase the child phase that checks after the restart
 */
void RunRestartCycle(bool graceful, const std::string &write_phase = "write",
                     const std::string &verify_phase = "verify") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kExpectUnsyncedEnv, graceful ? "1" : "0", 1);

  {
    // Each start keeps its own log in the work dir (left behind on failure).
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(write_phase, work) == 0);
    if (graceful) {
      const std::string log = (work / "stop.log").string();
      REQUIRE(RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "10000"},
                              log, 120) == 0);
      REQUIRE(WaitDaemonExit(&server, 120000));
    }
    server.Kill();  // the crash case: with everything in flight
  }
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_recovered.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(verify_phase, work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

}  // namespace

TEST_CASE("cfs persistent config: phase body (runs in a child process)",
          "[persist_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;  // only meaningful when spawned by a driver
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  // Binds the filesystem pool (the fd calls do it lazily; GetAttr does not).
  REQUIRE(clio::cte::filesystem::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_CFS_CLIENT;
  REQUIRE(cfs != nullptr);
  if (phase == "write") {
    WritePhase(cfs);
  } else if (phase == "synced_write") {
    SyncedPhase(cfs, false);
  } else if (phase == "synced_verify") {
    SyncedPhase(cfs, true);
  } else if (phase == "trunc_write") {
    TruncStressWritePhase(cfs);
  } else if (phase == "trunc_verify") {
    TruncStressVerifyPhase(cfs);
  } else if (phase == "first_fsync") {
    FirstFsyncPhase(cfs);
  } else if (phase == "full_tier") {
    FullTierPhase(cfs);
  } else {
    VerifyPhase(cfs);
  }
}

TEST_CASE("cfs persistent config: a private stream pool keeps its size log",
          "[cfs][persist][private]") {
  RunPrivateStreamCycle();
}

TEST_CASE("cfs persistent config: files survive a graceful stop",
          "[cfs][persist]") {
  RunRestartCycle(/*graceful=*/true);
}

// #1658 stress, not in ctest: write -> ftruncate -> fsync over many files,
// graceful stop, verify; CFS_TRUNC_STRESS_ROUNDS rounds (default 1).
TEST_CASE("cfs persistent config: truncated files keep their size (stress)",
          "[cfs][trunc_stress]") {
  const std::string r = ctp::SystemInfo::Getenv("CFS_TRUNC_STRESS_ROUNDS");
  const int rounds = r.empty() ? 1 : std::max(1, std::atoi(r.c_str()));
  for (int i = 0; i < rounds; ++i) {
    fprintf(stderr, "trunc_stress round %d/%d\n", i + 1, rounds);
    RunRestartCycle(/*graceful=*/true, "trunc_write", "trunc_verify");
  }
}

TEST_CASE("cfs persistent config: fsynced files survive a runtime crash",
          "[cfs][persist]") {
  RunRestartCycle(/*graceful=*/false);
}

TEST_CASE("cfs persistent config: a fresh client's first fsync succeeds",
          "[cfs][persist]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (work / "runtime_first_fsync.log").string(), 1);
  {
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    // Each child is a fresh client; the first starts as soon as the runtime
    // answers, as an application launched with it would.
    for (int i = 0; i < 4; ++i) {
      INFO("client " << i);
      ctp::SystemInfo::Setenv("CFS_FIRST_FSYNC_N", std::to_string(i), 1);
      REQUIRE(RunPhase("first_fsync", work) == 0);
    }
    const std::string log = (work / "stop.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

TEST_CASE("cfs persistent config: fsync on a full tier fails with ENOSPC",
          "[cfs][persist]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (work / "runtime_full_tier.log").string(), 1);
  {
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("full_tier", work) == 0);
    const std::string log = (work / "stop.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
