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
 * rename), a file never fsynced, which only a graceful stop must keep, and a
 * file cut and grown past a hole just before a kill or a power loss (#1692).
 */

#include <fcntl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/core_client.h"
#include "clio_cte/core/record_log.h"
#include "clio_cte/hash_fs/fs_inode.h"
#include "clio_cte/hash_fs/fs_purge.h"
#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::hash_fs::FsOff;
using clio::cte::hash_fs::FsSsize;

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

/** Cut files: fsynced at kCutWritten bytes, then cut to kCutKept and grown by
 *  a write of kCutKept bytes at kCutTail, without an fsync. */
constexpr int kCutFiles = 4;
constexpr size_t kCutWritten = 256 * 1024;
constexpr size_t kCutKept = 16 * 1024;
constexpr size_t kCutTail = 320 * 1024;
/** Env var: "1" when the cut files come back after a reboot, not a kill. */
constexpr const char *kRebootEnv = "CLIO_PERSIST_REBOOT";

/** Eviction cycle: directories and files per directory. */
constexpr int kEvictDirs = 3;
constexpr int kEvictFiles = 60;
/** Long enough for an idle item to pass kEvictIdleMs and be swept. */
constexpr int kEvictWaitMs = 9000;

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
 * @param separate_meta keep directory blocks and inodes in the persistent
 *        core directly, as a mount does, rather than in the data chain
 * @return the config path
 */
std::string WriteConfig(const fs::path &work, bool stream_pool = true,
                        bool separate_meta = false) {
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
  f << "  - mod_name: clio_cte_hash_fs\n"
       "    pool_name: clio_cte_hash_fs\n"
       "    pool_query: local\n"
       "    pool_id: \"560.0\"\n"
       "    next_pool_id: \"568.0\"\n"
    << (stream_pool ? "    stream_pool_id: \"565.0\"\n" : "")
    << "    metadata_log_path: \"" << p("cfs_namespace_log") << "\"\n";
  if (separate_meta) f << "    meta_pool_id: \"512.0\"\n";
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
  const int rc = RunToCompletion(HFS_PERSIST_TEST_EXE, {"[persist_child]"},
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
void WriteFile(clio::cte::hash_fs::Client *cfs, const std::string &path,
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
clio::run::u64 SizeOf(clio::cte::hash_fs::Client *cfs,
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
void CheckFile(clio::cte::hash_fs::Client *cfs, const std::string &path,
               const std::vector<char> &want) {
  INFO("checking " << path);
  bool exists = false;
  REQUIRE(SizeOf(cfs, path, &exists) == want.size());
  REQUIRE(exists);
  int fd = cfs->OpenFd(path, O_RDONLY, 0);
  REQUIRE(fd >= 0);
  std::vector<char> back(want.size(), 0);
  REQUIRE(cfs->PreadFd(fd, back.data(), back.size(), 0) ==
          static_cast<FsSsize>(back.size()));
  REQUIRE(back == want);
  REQUIRE(cfs->CloseFd(fd) == 0);
}

/**
 * Path of one file of the eviction cycle.
 * @param d directory number
 * @param name file name
 * @return clio:: path
 */
std::string EvictPath(int d, const std::string &name) {
  return "clio::/ev/d" + std::to_string(d) + "/" + name;
}

/**
 * The names the eviction cycle leaves in directory `d`: f0..f59 minus the
 * unlinked f0..f9, minus f10..f19 moved to d0 as m<dir>_<i> (in d0), plus
 * n0..n9, plus "last" in d0.
 * @param d directory number
 * @return expected names
 */
std::set<std::string> EvictExpected(int d) {
  std::set<std::string> want;
  for (int i = 20; i < kEvictFiles; ++i) want.insert("f" + std::to_string(i));
  for (int i = 0; i < 10; ++i) want.insert("n" + std::to_string(i));
  if (d == 0) {
    for (int s = 0; s < kEvictDirs; ++s) {
      for (int i = 10; i < 20; ++i) {
        want.insert("m" + std::to_string(s) + "_" + std::to_string(i));
      }
    }
    want.insert("last");
  }
  return want;
}

/**
 * The names a directory lists, as bare names ("." and ".." left out).
 * @param cfs filesystem client
 * @param path clio:: path
 * @return names
 */
std::set<std::string> ListNames(clio::cte::hash_fs::Client *cfs,
                                const std::string &path) {
  std::vector<std::string> v;
  REQUIRE(cfs->ReaddirPath(path, &v) == 0);
  std::set<std::string> out;
  for (const std::string &e : v) {
    // Entries come back as full paths: keep the last component.
    const size_t slash = e.find_last_of('/');
    const std::string n = slash == std::string::npos ? e : e.substr(slash + 1);
    if (!n.empty() && n != "." && n != "..") out.insert(n);
  }
  return out;
}

/**
 * Require a directory to list exactly `want`, naming what differs.
 * @param cfs filesystem client
 * @param path clio:: path
 * @param want expected names
 */
void RequireListing(clio::cte::hash_fs::Client *cfs, const std::string &path,
                    const std::set<std::string> &want) {
  const std::set<std::string> got = ListNames(cfs, path);
  std::string missing, extra;
  for (const std::string &n : want) {
    if (got.count(n) == 0) missing += " " + n;
  }
  for (const std::string &n : got) {
    if (want.count(n) == 0) extra += " " + n;
  }
  INFO(path << ": " << got.size() << " listed, " << want.size()
            << " expected; missing:" << missing << "; extra:" << extra);
  REQUIRE(got == want);
}

/**
 * Create a directory through the namespace task.
 * @param cfs filesystem client
 * @param path bare path
 */
void MkdirTask(clio::cte::hash_fs::Client *cfs, const std::string &path) {
  auto t = cfs->AsyncMkdir(path);
  t.Wait();
  INFO("mkdir " << path << " rc " << t->GetReturnCode());
  REQUIRE(t->GetReturnCode() == 0);
}

/** Every directory of the eviction cycle lists what it should. */
void CheckEvictTree(clio::cte::hash_fs::Client *cfs) {
  for (int d = 0; d < kEvictDirs; ++d) {
    INFO("listing d" << d);
    RequireListing(cfs, "clio::/ev/d" + std::to_string(d), EvictExpected(d));
  }
  CheckFile(cfs, EvictPath(0, "f42"), Pattern(100, 42));
  CheckFile(cfs, EvictPath(0, "m1_15"), Pattern(100, 15));
  CheckFile(cfs, EvictPath(2, "n3"), Pattern(100, 3));
}

/**
 * Child: build a tree, let the home cache (budget 0) evict it, then
 * change it so every block and inode is reloaded, let it be evicted
 * again (the last create).
 */
void EvictWritePhase(clio::cte::hash_fs::Client *cfs) {
  MkdirTask(cfs, "/ev");
  for (int d = 0; d < kEvictDirs; ++d) {
    MkdirTask(cfs, "/ev/d" + std::to_string(d));
    for (int i = 0; i < kEvictFiles; ++i) {
      WriteFile(cfs, EvictPath(d, "f" + std::to_string(i)), Pattern(100, i),
                true);
    }
  }
  REQUIRE(cfs->SyncMetaDurable() == 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(kEvictWaitMs));
  for (int d = 0; d < kEvictDirs; ++d) {
    std::set<std::string> all;
    for (int i = 0; i < kEvictFiles; ++i) all.insert("f" + std::to_string(i));
    RequireListing(cfs, "clio::/ev/d" + std::to_string(d), all);
    for (int i = 0; i < 10; ++i) {
      REQUIRE(cfs->RemovePath(EvictPath(d, "f" + std::to_string(i))) == 0);
    }
    for (int i = 10; i < 20; ++i) {
      REQUIRE(cfs->RenamePath(
                  EvictPath(d, "f" + std::to_string(i)),
                  EvictPath(0, "m" + std::to_string(d) + "_" +
                                   std::to_string(i))) == 0);
    }
    for (int i = 0; i < 10; ++i) {
      WriteFile(cfs, EvictPath(d, "n" + std::to_string(i)), Pattern(100, i),
                true);
    }
  }
  REQUIRE(cfs->SyncMetaDurable() == 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(kEvictWaitMs));
  WriteFile(cfs, EvictPath(0, "last"), Pattern(100, 7), true);
  REQUIRE(cfs->SyncMetaDurable() == 0);
  CheckEvictTree(cfs);
}

/** Child: write every file. Synced files are fsynced; one is not. */
void WritePhase(clio::cte::hash_fs::Client *cfs) {
  WriteFile(cfs, kSynced, Pattern(kSyncedBytes, 1), true);

  // A size raised by writes is visible before close, to stat and to a
  // second descriptor.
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
void VerifyPhase(clio::cte::hash_fs::Client *cfs) {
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

/** Files of the private stream pool cycle, and their size. */
constexpr int kSyncedFiles = 4;
constexpr size_t kPrivateBytes = 256 * 1024;

/**
 * Child: write (or check) files that are fsynced one by one, so no later
 * commit covers the last one's inode record.
 * @param cfs the bound client
 * @param verify check them instead of writing them
 */
void SyncedPhase(clio::cte::hash_fs::Client *cfs, bool verify) {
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
 * Path of one cut file.
 * @param i file number
 * @return clio:: path
 */
std::string CutPath(int i) {
  return "clio::/persist_cut_" + std::to_string(i) + ".bin";
}

/** Child: write and fsync every file, then cut and grow every file. */
void CutPhase(clio::cte::hash_fs::Client *cfs) {
  for (int i = 0; i < kCutFiles; ++i) {
    WriteFile(cfs, CutPath(i), Pattern(kCutWritten, 10 + i), true);
  }
  for (int i = 0; i < kCutFiles; ++i) {
    const int fd = cfs->OpenFd(CutPath(i), O_RDWR, 0);
    REQUIRE(fd >= 0);
    REQUIRE(cfs->FtruncateFd(fd, kCutKept) == 0);
    const std::vector<char> tail = Pattern(kCutKept, 20 + i);
    REQUIRE(cfs->PwriteFd(fd, tail.data(), tail.size(), kCutTail) ==
            static_cast<FsSsize>(tail.size()));
    REQUIRE(cfs->CloseFd(fd) == 0);
  }
}

/**
 * Child: no file shows what was cut. After a kill every size is the last one;
 * after a reboot a file may also be back at its fsynced state, whole.
 */
void CutVerifyPhase(clio::cte::hash_fs::Client *cfs) {
  const bool reboot = ctp::SystemInfo::Getenv(kRebootEnv) == "1";
  int undone = 0;
  for (int i = 0; i < kCutFiles; ++i) {
    bool exists = false;
    const clio::run::u64 size = SizeOf(cfs, CutPath(i), &exists);
    std::cout << "  cut file " << i << ": " << size << " bytes" << std::endl;
    REQUIRE(exists);
    if (reboot && size == kCutWritten) {
      CheckFile(cfs, CutPath(i), Pattern(kCutWritten, 10 + i));
      ++undone;
      continue;
    }
    REQUIRE(size == kCutTail + kCutKept);
    const int fd = cfs->OpenFd(CutPath(i), O_RDONLY, 0);
    REQUIRE(fd >= 0);
    std::vector<char> hole(kCutTail - kCutKept, 1);
    REQUIRE(cfs->PreadFd(fd, hole.data(), hole.size(), kCutKept) ==
            static_cast<FsSsize>(hole.size()));
    REQUIRE(std::all_of(hole.begin(), hole.end(),
                        [](char c) { return c == 0; }));
    REQUIRE(cfs->CloseFd(fd) == 0);
  }
  std::cout << "  " << undone << " cut(s) undone" << std::endl;
}

/** What removes the name in a power-loss cycle. */
const std::vector<std::string> kPowerKinds = {"unlink", "open", "rename",
                                              "rmdir"};
/** Environment variable telling a power phase its kind. */
constexpr const char *kPowerKindEnv = "HFS_POWER_KIND";

/**
 * Child: remove one name, with no fsync afterwards, and give the purge time
 * to run (#1657). The file is the last thing fsynced: what is stored about it
 * after that fsync (the size in its record) is not committed either, so only
 * the purge's own order protects it.
 */
void PowerWritePhase(clio::cte::hash_fs::Client *cfs) {
  const std::string kind = ctp::SystemInfo::Getenv(kPowerKindEnv);
  MkdirTask(cfs, "/pw");
  MkdirTask(cfs, "/pw/dir");
  WriteFile(cfs, "clio::/pw/src", Pattern(kSmallBytes, 40), true);
  WriteFile(cfs, "clio::/pw/victim", Pattern(kSmallBytes, 30), true);
  if (kind == "unlink") {
    REQUIRE(cfs->RemovePath("clio::/pw/victim") == 0);
  } else if (kind == "open") {
    // Unlinked while open: the last close starts the purge.
    int fd = cfs->OpenFd("clio::/pw/victim", O_RDWR, 0);
    REQUIRE(fd >= 0);
    REQUIRE(cfs->RemovePath("clio::/pw/victim") == 0);
    REQUIRE(cfs->CloseFd(fd) == 0);
  } else if (kind == "rename") {
    REQUIRE(cfs->RenamePath("clio::/pw/src", "clio::/pw/victim") == 0);
  } else {
    auto rm = cfs->AsyncRmdir("/pw/dir");
    rm.Wait();
    REQUIRE(rm->GetReturnCode() == 0);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
}

/**
 * Whether a path names a file with exactly these contents.
 * @param cfs filesystem client
 * @param path clio:: path
 * @param want expected contents
 * @param exists set to whether the path names anything
 */
bool Holds(clio::cte::hash_fs::Client *cfs, const std::string &path,
           const std::vector<char> &want, bool *exists) {
  if (SizeOf(cfs, path, exists) != want.size() || !*exists) return false;
  int fd = cfs->OpenFd(path, O_RDONLY, 0);
  if (fd < 0) return false;
  std::vector<char> back(want.size(), 0);
  const FsSsize n = cfs->PreadFd(fd, back.data(), back.size(), 0);
  (void)cfs->CloseFd(fd);
  return n == static_cast<FsSsize>(want.size()) && back == want;
}

/** Child: a removal the power loss undid left the file as it was fsynced; a
 *  name is never back on an emptied inode. */
void PowerVerifyPhase(clio::cte::hash_fs::Client *cfs) {
  const std::string kind = ctp::SystemInfo::Getenv(kPowerKindEnv);
  const std::string victim = "clio::/pw/victim";
  bool exists = false;
  const bool as_synced = Holds(cfs, victim, Pattern(kSmallBytes, 30), &exists);
  bool good = as_synced;
  if (kind == "unlink" || kind == "open") {
    good = as_synced || !exists;
  } else if (kind == "rename") {
    // It happened, or it did not and both files are as they were.
    bool src = false;
    const bool src_there =
        Holds(cfs, "clio::/pw/src", Pattern(kSmallBytes, 40), &src);
    const bool moved = Holds(cfs, victim, Pattern(kSmallBytes, 40), &exists);
    good = (as_synced && src_there) || (moved && !src);
  } else {
    // A directory that is back can be used.
    bool dir = false;
    std::vector<std::string> names;
    (void)SizeOf(cfs, "clio::/pw/dir", &dir);
    if (dir) good = good && cfs->ReaddirPath("clio::/pw/dir", &names) == 0;
  }
  bool there = false;
  const clio::run::u64 size = SizeOf(cfs, victim, &there);
  std::cout << (good ? "POWER-OK " : "POWER-BAD ") << kind << ": victim "
            << (there ? "there" : "gone") << ", size " << size << std::endl;
  REQUIRE(good);
}

/** Child: leave an orphan record that lists a file whose name is there, as a
 *  power loss does when it keeps the record and undoes the unlink: they are
 *  committed by different nodes. */
void OrphanWritePhase(clio::cte::hash_fs::Client *cfs) {
  MkdirTask(cfs, "/pw");
  WriteFile(cfs, "clio::/pw/keep", Pattern(kSmallBytes, 60), true);
  auto file = cfs->AsyncGetattr("/pw/keep");
  auto dir = cfs->AsyncGetattr("/pw");
  file.Wait();
  dir.Wait();
  REQUIRE(file->ino_ != 0);
  REQUIRE(dir->ino_ != 0);
  std::string rec;
  clio::cte::hash_fs::EncodeOrphans(
      {{file->ino_, {{dir->ino_, "keep"}}}}, &rec);
  clio::cte::core::Client chain(clio::run::PoolId(568, 0));
  auto tag = chain.AsyncGetOrCreateTag("_clio_hfs_sys");
  tag.Wait();
  REQUIRE(tag->GetReturnCode() == 0);
  clio::cte::core::Context ctx;
  ctx.op_flags_ |= clio::cte::core::Context::kMetaBlob;
  ctx.min_persistence_level_ = 1;
  auto put = chain.AsyncPutBlob(tag->tag_id_, "orphans.0", 0, rec.size(),
                                rec.data(), -1.0f, ctx);
  put.Wait();
  REQUIRE(put->GetReturnCode() == 0);
  auto sync = chain.AsyncSyncTag(tag->tag_id_,
                                 clio::run::PoolQuery::Broadcast());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

/** Child: the file the orphan record listed is intact, with one link. */
void OrphanVerifyPhase(clio::cte::hash_fs::Client *cfs) {
  std::this_thread::sleep_for(std::chrono::milliseconds(2000));
  CheckFile(cfs, "clio::/pw/keep", Pattern(kSmallBytes, 60));
  auto st = cfs->AsyncGetattr("/pw/keep");
  st.Wait();
  REQUIRE(st->nlink_ == 1);
}

/** Child: give a file that has its name the record of an unlinked open file,
 *  listed nowhere: a power loss undid the unlink, and the orphan record missed
 *  it (an earlier build's has no names; a full held list drops some). */
void NamelessWritePhase(clio::cte::hash_fs::Client *cfs) {
  MkdirTask(cfs, "/pw");
  WriteFile(cfs, "clio::/pw/keep", Pattern(kSmallBytes, 60), true);
  auto file = cfs->AsyncGetattr("/pw/keep");
  file.Wait();
  REQUIRE(file->ino_ != 0);
  clio::cte::hash_fs::Inode ino;
  ino.tag_id_ = clio::cte::hash_fs::FsUnpack(file->ino_);
  ino.nlink_ = 0;
  ino.orphan_ = true;
  ino.atime_ = ino.mtime_ = ino.ctime_ = file->mtime_;
  clio::cte::core::Client chain(clio::run::PoolId(568, 0));
  auto set = chain.AsyncTagSetXattr(
      ino.tag_id_, "~i",
      clio::cte::hash_fs::EncodeInodeRecord(ino, kSmallBytes, 0, false), 0,
      clio::run::PoolQuery::Local());
  set.Wait();
  REQUIRE(set->GetReturnCode() == 0);
  auto sync = chain.AsyncSyncTag(ino.tag_id_,
                                 clio::run::PoolQuery::Broadcast());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

/** Child: opening and closing that file does not destroy it. */
void NamelessVerifyPhase(clio::cte::hash_fs::Client *cfs) {
  int fd = cfs->OpenFd("clio::/pw/keep", O_RDONLY, 0);
  REQUIRE(fd >= 0);
  REQUIRE(cfs->CloseFd(fd) == 0);  // the last close drops an orphan
  OrphanVerifyPhase(cfs);
}

/** The phases a power-loss cycle runs before and after the kill. */
struct PowerPhases {
  const char *write_ = "power_write";
  const char *verify_ = "power_verify";
};

/**
 * Driver: remove names, SIGKILL the runtime and restart it as after a power
 * loss: a new boot id, so only committed WAL records are kept (#1657).
 * @param separate_meta see WriteConfig
 * @param control CLIO_TEST_NO_PURGE_COMMIT for the daemon ("": none)
 * @param log set to the verify phase's output
 * @param phases what to run before and after the kill
 * @return the verify phase's exit code
 */
int RunPowerCycle(bool separate_meta, const std::string &control,
                  std::string *log, const PowerPhases &phases = {}) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work, true, separate_meta);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  if (!control.empty()) {
    ctp::SystemInfo::Setenv("CLIO_TEST_NO_PURGE_COMMIT", control, 1);
  }
  int rc = -1;
  for (const bool recover : {false, true}) {
    ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID",
                            recover ? "after-power-loss" : "before-power-loss",
                            1);
    ctp::SystemInfo::Setenv(
        "CLIO_TEST_SERVER_LOG",
        (work / (recover ? "recovered.log" : "first.log")).string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort, "127.0.0.1", false, false, recover));
    REQUIRE(server.WaitForReady());
    rc = RunPhase(recover ? phases.verify_ : phases.write_, work);
    server.Kill();
    if (!recover) REQUIRE(rc == 0);
  }
  std::ifstream in(work /
                   (std::string("phase_") + phases.verify_ + ".log"));
  log->assign(std::istreambuf_iterator<char>(in),
              std::istreambuf_iterator<char>());
  for (const char *v : {"CLIO_TEST_SERVER_LOG", "CLIO_TEST_BOOT_ID",
                        "CLIO_TEST_NO_PURGE_COMMIT"}) {
    ctp::SystemInfo::Unsetenv(v);
  }
  fs::remove_all(work);
  return rc;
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
  ctp::SystemInfo::Setenv(kExpectUnsyncedEnv, graceful ? "1" : "0", 1);

  {
    // Each start keeps its own log in the work dir (left behind on failure).
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("write", work) == 0);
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
    REQUIRE(RunPhase("verify", work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

/** Phase: record a volume version this build does not know, durably. */
void NewerVolumePhase() {
  clio::cte::core::Client core(clio::run::PoolId(512, 0));
  auto tag = core.AsyncGetOrCreateTag("_clio_hfs_sys");
  tag.Wait();
  REQUIRE(tag->GetReturnCode() == 0);
  const clio::run::u32 version = clio::cte::hash_fs::kHfsVolumeVersion + 1;
  auto set = core.AsyncTagSetXattr(
      tag->tag_id_, "~volume.0",
      std::string(reinterpret_cast<const char *>(&version), sizeof(version)),
      0, clio::run::PoolQuery::Local());
  set.Wait();
  REQUIRE(set->GetReturnCode() == 0);
  auto sync = core.AsyncSyncTag(tag->tag_id_, clio::run::PoolQuery::Local());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

constexpr const char *kListedPath = "clio::/persist_listed.bin";
const std::string kOrphanBlob = "orphans.0";

/** Phase: a file with a name is on the stored list of the files that were
 *  deleted while open, as after an outage in which another node linked it. */
void ListedWritePhase(clio::cte::hash_fs::Client *cfs) {
  WriteFile(cfs, kListedPath, Pattern(100000, 5), true);
  auto stat = cfs->AsyncGetattr("/persist_listed.bin");
  stat.Wait();
  REQUIRE(stat->GetReturnCode() == 0);
  REQUIRE(stat->ino_ != 0);
  std::string list;
  clio::cte::hash_fs::FsEnc e(&list);
  e.U32(1);
  e.U64(stat->ino_);
  clio::cte::core::Client core(clio::run::PoolId(512, 0));
  auto tag = core.AsyncGetOrCreateTag("_clio_hfs_sys");
  tag.Wait();
  REQUIRE(tag->GetReturnCode() == 0);
  auto put = core.AsyncPutBlob(tag->tag_id_, kOrphanBlob, 0, list.size(),
                               list.data());
  put.Wait();
  REQUIRE(put->GetReturnCode() == 0);
  auto sync = core.AsyncSyncTag(tag->tag_id_, clio::run::PoolQuery::Local());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

/** Phase: the filesystem has read that list, and the file is still there. */
void ListedVerifyPhase(clio::cte::hash_fs::Client *cfs) {
  clio::cte::core::Client core(clio::run::PoolId(512, 0));
  auto tag = core.AsyncGetOrCreateTag("_clio_hfs_sys");
  tag.Wait();
  REQUIRE(tag->GetReturnCode() == 0);
  clio::run::u32 listed = 1;
  for (int i = 0; i < 300 && listed != 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto get = core.AsyncGetBlob(tag->tag_id_, kOrphanBlob, 0, sizeof(listed),
                                 0u, reinterpret_cast<char *>(&listed));
    get.Wait();
    REQUIRE(get->GetReturnCode() == 0);
  }
  REQUIRE(listed == 0);
  std::this_thread::sleep_for(std::chrono::seconds(2));  // a purge's time
  CheckFile(cfs, kListedPath, Pattern(100000, 5));
}

}  // namespace

TEST_CASE("cfs persistent config: phase body (runs in a child process)",
          "[persist_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;  // only meaningful when spawned by a driver
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  // Binds the filesystem pool (the fd calls do it lazily; GetAttr does not).
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_HFS_CLIENT;
  REQUIRE(cfs != nullptr);
  if (phase == "write") {
    WritePhase(cfs);
  } else if (phase == "synced_write") {
    SyncedPhase(cfs, false);
  } else if (phase == "synced_verify") {
    SyncedPhase(cfs, true);
  } else if (phase == "cut") {
    CutPhase(cfs);
  } else if (phase == "cut_verify") {
    CutVerifyPhase(cfs);
  } else if (phase == "evict_write") {
    EvictWritePhase(cfs);
  } else if (phase == "newer_volume") {
    NewerVolumePhase();
  } else if (phase == "listed_write") {
    ListedWritePhase(cfs);
  } else if (phase == "listed_verify") {
    ListedVerifyPhase(cfs);
  } else if (phase == "power_write") {
    PowerWritePhase(cfs);
  } else if (phase == "power_verify") {
    PowerVerifyPhase(cfs);
  } else if (phase == "orphan_write") {
    OrphanWritePhase(cfs);
  } else if (phase == "orphan_verify") {
    OrphanVerifyPhase(cfs);
  } else if (phase == "nameless_write") {
    NamelessWritePhase(cfs);
  } else if (phase == "nameless_verify") {
    NamelessVerifyPhase(cfs);
  } else if (phase == "evict_verify") {
    CheckEvictTree(cfs);
  } else {
    VerifyPhase(cfs);
  }
}

/**
 * Whether a log file contains a line.
 * @param path log file
 * @param needle text to find
 * @return true when found
 */
bool LogHas(const fs::path &path, const std::string &needle) {
  std::ifstream in(path);
  std::string line;
  bool found = false;
  while (std::getline(in, line)) {
    if (line.find(needle) == std::string::npos) continue;
    std::cout << "  log| " << line << std::endl;  // the evidence, for a reader
    found = true;
  }
  return found;
}

/**
 * The largest "(B and I since start)" eviction totals the runtime logged.
 * @param path runtime log
 * @param blocks receives the block total
 * @param inodes receives the inode total
 */
void EvictTotals(const fs::path &path, unsigned long *blocks,
                 unsigned long *inodes) {
  *blocks = *inodes = 0;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.find("home cache over budget") == std::string::npos) continue;
    const size_t end = line.find(" since start)");
    const size_t open = line.rfind('(', end);
    if (end == std::string::npos || open == std::string::npos) continue;
    unsigned long b = 0, i = 0;
    if (std::sscanf(line.c_str() + open, "(%lu and %lu", &b, &i) == 2) {
      *blocks = std::max(*blocks, b);
      *inodes = std::max(*inodes, i);
    }
  }
}

/**
 * Driver: run the eviction cycle on a home cache with no budget (every
 * clean, idle block and inode leaves memory), kill the runtime, restart it
 * and check the tree. The namespace is served by tasks (no shared-memory
 * namespace), so every lookup goes through the home's blocks and inodes.
 */
void RunEvictCycle() {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string conf = WriteConfig(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_HASH_FS_CACHE_MB", "0", 1);
  ctp::SystemInfo::Setenv("CLIO_TRACE_DIRBLOCK", "1", 1);
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("evict_write", work) == 0);
    server.Kill();  // the block and inode blobs must hold the tree
  }
  INFO("runtime log: " << (work / "runtime_first.log").string());
  {
    // Every directory block (/, /ev, /ev/d*) and every file left memory at
    // least once (the runtime traces each sweep under CLIO_TRACE_DIRBLOCK).
    unsigned long blocks = 0, inodes = 0;
    EvictTotals(work / "runtime_first.log", &blocks, &inodes);
    std::cout << "  evicted " << blocks << " block(s), " << inodes
              << " inode(s)" << std::endl;
    REQUIRE(blocks >= static_cast<unsigned long>(kEvictDirs + 2));
    REQUIRE(inodes >= static_cast<unsigned long>(kEvictDirs * kEvictFiles));
  }
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_recovered.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("evict_verify", work) == 0);
    const std::string log = (work / "stop2.log").string();
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          log, 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  for (const char *v : {"CLIO_TEST_SERVER_LOG", "CLIO_HASH_FS_CACHE_MB",
                        "CLIO_TRACE_DIRBLOCK"}) {
    ctp::SystemInfo::Unsetenv(v);
  }
  fs::remove_all(work);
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

TEST_CASE("cfs persistent config: a private stream pool keeps its size log",
          "[cfs][persist][private]") {
  RunPrivateStreamCycle();
}

/**
 * Driver: files are cut and grown past a hole without an fsync, the runtime
 * is killed and restarted, twice in a row.
 * @param reboot restart as after a reboot (a new boot id): the core then
 *        drops what no commit covers
 */
void RunCutCycle(bool reboot) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kRebootEnv, reboot ? "1" : "0", 1);
  // Starts 1 and 2 verify; 2 is on the same boot as 1, whose choice of the
  // sizes must have been logged.
  for (int start = 0; start < 3; ++start) {
    if (start < 2) {
      ctp::SystemInfo::Setenv(
          "CLIO_TEST_BOOT_ID", reboot && start == 1 ? "boot-2" : "boot-1", 1);
    }
    ctp::SystemInfo::Setenv(
        "CLIO_TEST_SERVER_LOG",
        (work / ("runtime_" + std::to_string(start) + ".log")).string(), 1);
    clio::run::test::RuntimeServer server;
    if (start == 0) {
      REQUIRE(server.Start(kPort));
    } else {
      REQUIRE(server.Start(kPort, "127.0.0.1", false, false,
                           /*recover=*/true));
    }
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(start == 0 ? "cut" : "cut_verify", work) == 0);
    server.Kill();
  }
  for (const char *v :
       {"CLIO_TEST_SERVER_LOG", "CLIO_TEST_BOOT_ID", kRebootEnv}) {
    ctp::SystemInfo::Unsetenv(v);
  }
  fs::remove_all(work);
}

TEST_CASE("cfs persistent config: files survive a graceful stop",
          "[cfs][persist]") {
  RunRestartCycle(/*graceful=*/true);
}

TEST_CASE("cfs persistent config: fsynced files survive a runtime crash",
          "[cfs][persist]") {
  RunRestartCycle(/*graceful=*/false);
}

TEST_CASE("cfs persistent config: a cut and grown file after a runtime crash",
          "[cfs][persist][cut]") {
  RunCutCycle(/*reboot=*/false);
}

TEST_CASE("cfs persistent config: a cut and grown file after a reboot",
          "[cfs][persist][cut]") {
  RunCutCycle(/*reboot=*/true);
}

TEST_CASE("hash_fs power loss: a removed name is not back on an emptied file",
          "[cfs][persist][power]") {
  for (const std::string &kind : kPowerKinds) {
    for (const bool separate_meta : {true, false}) {
      INFO("kind " << kind << ", separate metadata " << separate_meta);
      ctp::SystemInfo::Setenv(kPowerKindEnv, kind, 1);
      std::string log;
      REQUIRE(RunPowerCycle(separate_meta, "", &log) == 0);
    }
  }
}

TEST_CASE("hash_fs power loss: a listed orphan that has a name is kept",
          "[cfs][persist][power]") {
  const PowerPhases orphan{"orphan_write", "orphan_verify"};
  std::string log;
  REQUIRE(RunPowerCycle(/*separate_meta=*/true, "", &log, orphan) == 0);
  // The control purges what the record lists without asking.
  REQUIRE(RunPowerCycle(/*separate_meta=*/true, "2", &log, orphan) != 0);
}

TEST_CASE("hash_fs power loss: an orphan with no known names is kept",
          "[cfs][persist][power]") {
  const PowerPhases nameless{"nameless_write", "nameless_verify"};
  std::string log;
  REQUIRE(RunPowerCycle(/*separate_meta=*/true, "", &log, nameless) == 0);
  // The control drops it at its next close.
  REQUIRE(RunPowerCycle(/*separate_meta=*/true, "2", &log, nameless) != 0);
}

TEST_CASE("hash_fs power loss: one node is safe even if purges do not wait",
          "[cfs][persist][power]") {
  // Purges run ahead of the commit of the change that removed the name
  // (#1657). On one node a single commit covers the name, the pages and the
  // inode record, and after a reboot the record gives the size, not the size
  // log (#1692): a name that is back has its file. Nodes commit apart, so
  // there the wait is needed: unlink_then_node_power_loss in clio_fs_suite.
  for (const char *kind : {"unlink", "open", "rename"}) {
    INFO("kind " << kind);
    ctp::SystemInfo::Setenv(kPowerKindEnv, kind, 1);
    std::string log;
    REQUIRE(RunPowerCycle(/*separate_meta=*/true, "1", &log) == 0);
    REQUIRE(log.find("POWER-OK") != std::string::npos);
  }
}

TEST_CASE("hash_fs home cache: evicted blocks and inodes reload and survive a crash",
          "[cfs][persist][evict]") {
  RunEvictCycle();
}

namespace {
/** A file's bytes ("" if it is not there). */
std::string Bytes(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

/** Replace a file's bytes. */
void PutBytes(const fs::path &path, const std::string &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << bytes;
}

/**
 * Start the runtime with recovery and wait for a line in its log, or for
 * readiness if there is none to wait for; then kill it.
 * @param work working directory
 * @param name names the runtime's log
 * @param refusal text the runtime must log; empty: it must start, and the
 *        given phase must pass
 * @param phase phase to run when it starts
 */
void RestartOnce(const fs::path &work, const std::string &name,
                 const std::string &refusal, const std::string &phase) {
  const fs::path log = work / ("runtime_" + name + ".log");
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG", log.string(), 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort, "127.0.0.1", false, false, /*recover=*/true));
  if (refusal.empty()) {
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase(phase, work) == 0);
  } else {
    bool found = false;
    for (int i = 0; i < 300 && !found; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      found = Bytes(log).find(refusal) != std::string::npos;
    }
    INFO(name << ": expecting \"" << refusal << "\"");
    REQUIRE(found);
    // Whatever would write to the file afterwards gets the time to do so.
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  server.Kill();
}
}  // namespace

/**
 * A file on the stored list of files deleted while open that has a name (again)
 * is not deleted at a restart (#1676).
 */
TEST_CASE("cfs persistent config: a listed orphan with a name is kept",
          "[cfs][persist][orphan]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("listed_write", work) == 0);
    server.Kill();
  }
  RestartOnce(work, "listed", "", "listed_verify");
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

/**
 * What a newer build wrote is refused and left as it is; the same header
 * damaged, as a crash can leave it, still recovers.
 */
TEST_CASE("cfs persistent config: a newer format is refused, not overwritten",
          "[cfs][persist][version]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kExpectUnsyncedEnv, "0", 1);
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    REQUIRE(RunPhase("write", work) == 0);
    server.Kill();
  }
  // The core's snapshot: [type 11][u32 version][u32 ~version] first.
  const fs::path snap = work / "cte_metadata_log";
  const std::string snap_was = Bytes(snap);
  std::string head(1, static_cast<char>(11));
  const clio::run::u32 version[2] = {2, ~clio::run::u32(2)};
  head.append(reinterpret_cast<const char *>(version), sizeof(version));
  PutBytes(snap, head + snap_was);
  const std::string wal = Bytes(work / "cte_metadata_log.blob.0");
  RestartOnce(work, "snapshot_newer", "was written by a newer build", "");
  REQUIRE(Bytes(snap) == head + snap_was);
  REQUIRE(Bytes(work / "cte_metadata_log.blob.0") == wal);
  head[8] = static_cast<char>(head[8] ^ 1);  // damaged: not a version
  PutBytes(snap, head + snap_was);
  RestartOnce(work, "snapshot_damaged", "", "verify");

  // The stream module's record log.
  const fs::path slog = work / "cte_stream_log.0";
  const std::string slog_was = Bytes(slog);
  REQUIRE_FALSE(slog_was.empty());
  {
    fs::remove(slog);
    clio::cte::core::RecordLog log;
    REQUIRE(log.Open(slog.string()));
    REQUIRE(log.Append(clio::cte::core::RecordLog::kFormatRecord,
                       std::string(reinterpret_cast<const char *>(version),
                                   sizeof(version[0]))));
  }
  const std::string slog_new = Bytes(slog) + slog_was;
  PutBytes(slog, slog_new);
  RestartOnce(work, "stream_newer", "was written by a newer build", "");
  REQUIRE(Bytes(slog) == slog_new);
  PutBytes(slog, slog_was + slog_new.substr(0, 9));  // torn at the end
  RestartOnce(work, "stream_torn", "", "verify");

  // hash_fs's volume version, in the core.
  RestartOnce(work, "volume_set", "", "newer_volume");
  RestartOnce(work, "volume_newer", "newer build (volume version 2", "");
  RestartOnce(work, "volume_still_newer", "newer build (volume version 2", "");
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

/**
 * What a kill or a power loss leaves behind a log's last good record is not
 * damage: it must not leave the note that makes hash_fs distrust this store
 * (#1745). A snapshot that ends inside an entry must.
 */
TEST_CASE("cfs persistent config: a torn last record is not noted as damage",
          "[cfs][persist][damaged]") {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kExpectUnsyncedEnv, "0", 1);
  const fs::path note = work / "cte_metadata_log.damaged";
  RestartOnce(work, "torn_first", "", "write");
  REQUIRE_FALSE(fs::exists(note));
  // Behind the last record of every shard: zeros, half a record, garbage.
  const std::string tails[] = {std::string(64, '\0'), std::string(),
                               std::string(100, '\x5a')};
  for (const std::string &tail : tails) {
    size_t shards = 0;
    for (const char *kind : {".blob.", ".tag."}) {
      for (int i = 0;; ++i) {
        const fs::path wal =
            work / ("cte_metadata_log" + std::string(kind) + std::to_string(i));
        if (!fs::exists(wal)) break;
        const std::string was = Bytes(wal);
        ++shards;
        // Without a tail: the first 11 bytes of a record (type, part of seq).
        PutBytes(wal, was + (tail.empty() ? was.substr(4, 11) : tail));
      }
    }
    REQUIRE(shards > 0);
    RestartOnce(work, "torn_tail", "", "verify");
    REQUIRE_FALSE(fs::exists(note));
  }
  const fs::path snap = work / "cte_metadata_log";
  // Type 5 (a tag) with a name longer than the file.
  PutBytes(snap, Bytes(snap) + std::string("\x05\xff\xff\xff\x7f", 5));
  RestartOnce(work, "snapshot_cut", "", "verify");
  REQUIRE(fs::exists(note));
  RestartOnce(work, "noted_before", "", "verify");
  REQUIRE(fs::exists(note));  // the next snapshot does not make up for it
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
