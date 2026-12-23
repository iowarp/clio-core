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
 * A directory-block write that fails in the middle of a rename or a split
 * must not cost data (#1671).
 *
 * The change is made with CLIO_TEST_COMMIT_FAIL_FILE failing one kind of
 * block write; then the runtime is killed, so a second one recovers from
 * what was written. The rules, whatever the operation reported:
 *
 *   - a file that was fsynced and never unlinked is still there, intact;
 *   - it is under a name the user could expect (the old or the new one);
 *   - removing one of two names leaves the file under the other;
 *   - a removed name does not come back on an emptied file.
 */

#include <fcntl.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/hash_fs/fs_inode_table.h"
#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::hash_fs::FsSsize;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10647;
/** Bytes of each file. */
constexpr size_t kBytes = 20000;
/** Rows a directory block holds before it splits (the least hash_fs takes). */
constexpr int kSplitRows = 16;
/** Env var naming the phase a child runs. */
constexpr const char *kPhaseEnv = "CLIO_BLOCK_FAIL_PHASE";
/** Env var: the file that arms the failing writes. */
constexpr const char *kFailEnv = "CLIO_TEST_COMMIT_FAIL_FILE";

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
 * Fail block writes of one kind for the life of the object.
 */
class FailWrites {
 public:
  /** @param kind the CommitKind to fail */
  explicit FailWrites(const std::string &kind)
      : path_(ctp::SystemInfo::Getenv(kFailEnv)) {
    const std::string tmp = path_ + ".tmp";
    std::ofstream(tmp) << kind << "\n";
    fs::rename(tmp, path_);
  }
  ~FailWrites() { fs::remove(path_); }

 private:
  std::string path_;
};

/** @return whether `path` (clio::) names a file */
bool Exists(clio::cte::hash_fs::Client *cfs, const std::string &path) {
  bool exists = false;
  (void)SizeOf(cfs, path, &exists);
  return exists;
}

/** Create a directory through the namespace task. */
void Mkdir(clio::cte::hash_fs::Client *cfs, const std::string &path) {
  auto t = cfs->AsyncMkdir(path);
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
}

/**
 * Names whose rows all go to one half of a splitting directory.
 * @param odd true: the half that moves to the new block
 * @param n how many
 * @param stem start of each name
 */
std::vector<std::string> HalfNames(bool odd, size_t n,
                                   const std::string &stem) {
  std::vector<std::string> out;
  for (int i = 0; out.size() < n; ++i) {
    const std::string name = stem + std::to_string(i);
    if (((clio::cte::hash_fs::TableHash(name) & 1) != 0) == odd) {
      out.push_back(name);
    }
  }
  return out;
}

/** The files of the split scenario. */
struct SplitNames {
  std::vector<std::string> even = HalfNames(false, kSplitRows / 2 + 1, "e");
  std::vector<std::string> odd = HalfNames(true, kSplitRows / 2, "o");
  std::vector<std::string> later = HalfNames(true, 3, "later");
};

/** Child: a rename whose source row's removal is not written. */
void ChangeSrc(clio::cte::hash_fs::Client *cfs) {
  Mkdir(cfs, "/src_fail");
  WriteFile(cfs, "clio::/src_fail/a", Pattern(kBytes, 1), true);
  FailWrites f("remove");
  const int rc = cfs->RenamePath("clio::/src_fail/a", "clio::/src_fail/b");
  std::cout << "rename, source removal failing: rc " << rc << "; live: a "
            << Exists(cfs, "clio::/src_fail/a") << " b "
            << Exists(cfs, "clio::/src_fail/b") << "\n";
}

/** Child: a rename whose destination row is not written. */
void ChangeDst(clio::cte::hash_fs::Client *cfs) {
  Mkdir(cfs, "/dst_fail");
  WriteFile(cfs, "clio::/dst_fail/a", Pattern(kBytes, 2), true);
  int rc = 0;
  {
    FailWrites f("insert");
    rc = cfs->RenamePath("clio::/dst_fail/a", "clio::/dst_fail/b");
  }
  const bool has_b = Exists(cfs, "clio::/dst_fail/b");
  std::cout << "rename, destination insert failing: rc " << rc << "; live: a "
            << Exists(cfs, "clio::/dst_fail/a") << " b " << has_b << "\n";
  REQUIRE(rc != 0);
  // Clean up what the failed rename may have left: the source must live.
  if (has_b) {
    REQUIRE(cfs->RemovePath("clio::/dst_fail/b") == 0);
    std::this_thread::sleep_for(std::chrono::seconds(1));  // the purge
  }
  CheckFile(cfs, "clio::/dst_fail/a", Pattern(kBytes, 2));
  REQUIRE(!has_b);
}

/** Child: a rename over a file whose destination row is not written. */
void ChangeVictim(clio::cte::hash_fs::Client *cfs) {
  Mkdir(cfs, "/victim");
  WriteFile(cfs, "clio::/victim/a", Pattern(kBytes, 3), true);
  WriteFile(cfs, "clio::/victim/b", Pattern(kBytes, 4), true);
  int rc = 0;
  {
    FailWrites f("insert");
    rc = cfs->RenamePath("clio::/victim/a", "clio::/victim/b");
  }
  std::cout << "rename over a file, insert failing: rc " << rc << "\n";
  REQUIRE(rc != 0);
  // A failed rename changed nothing: both files are what they were.
  CheckFile(cfs, "clio::/victim/a", Pattern(kBytes, 3));
  CheckFile(cfs, "clio::/victim/b", Pattern(kBytes, 4));
}

/**
 * Child: a split whose parent image is not written. The files fsynced after
 * it go to the new block, whose own writes succeed.
 */
void ChangeSplit(clio::cte::hash_fs::Client *cfs) {
  Mkdir(cfs, "/split");
  const SplitNames n;
  for (const auto &x : n.odd) {
    WriteFile(cfs, "clio::/split/" + x, Pattern(kBytes, 5), true);
  }
  for (size_t i = 0; i + 1 < n.even.size(); ++i) {
    WriteFile(cfs, "clio::/split/" + n.even[i], Pattern(kBytes, 5), true);
  }
  {
    FailWrites f("split");
    WriteFile(cfs, "clio::/split/" + n.even.back(), Pattern(kBytes, 5), true);
  }
  for (const auto &x : n.later) {
    WriteFile(cfs, "clio::/split/" + x, Pattern(kBytes, 6), true);
  }
  REQUIRE(cfs->RemovePath("clio::/split/" + n.odd[0]) == 0);
  std::this_thread::sleep_for(std::chrono::seconds(1));  // the purge
}

/** Child, after the restart: a rename kept its file. */
void VerifyRename(clio::cte::hash_fs::Client *cfs, const std::string &dir,
                  int seed) {
  const std::string a = dir + "/a", b = dir + "/b";
  const bool has_a = Exists(cfs, a), has_b = Exists(cfs, b);
  std::cout << dir << " after restart: a " << has_a << " b " << has_b << "\n";
  REQUIRE((has_a || has_b));
  if (has_a) CheckFile(cfs, a, Pattern(kBytes, seed));
  if (has_b) CheckFile(cfs, b, Pattern(kBytes, seed));
  if (has_a && has_b) {  // removing one name keeps the other
    REQUIRE(cfs->RemovePath(b) == 0);
    std::this_thread::sleep_for(std::chrono::seconds(1));  // the purge
    CheckFile(cfs, a, Pattern(kBytes, seed));
  }
}

/** Child, after the restart: the split directory. */
void VerifySplit(clio::cte::hash_fs::Client *cfs) {
  const SplitNames n;
  std::set<std::string> want(n.even.begin(), n.even.end());
  want.insert(n.odd.begin() + 1, n.odd.end());
  want.insert(n.later.begin(), n.later.end());
  const std::set<std::string> got = ListNames(cfs, "clio::/split");
  size_t lost = 0;
  for (const auto &x : want) {
    if (got.count(x) == 0) {
      std::cout << "split: fsynced file " << x << " is gone\n";
      ++lost;
    }
  }
  if (got.count(n.odd[0]) != 0) {
    std::cout << "split: removed name " << n.odd[0] << " is back\n";
  }
  REQUIRE(lost == 0);
  REQUIRE(got == want);
  for (const auto &x : n.later) {
    CheckFile(cfs, "clio::/split/" + x, Pattern(kBytes, 6));
  }
}

/** One child phase, by name. */
void RunBody(clio::cte::hash_fs::Client *cfs, const std::string &phase) {
  if (phase == "change_src") {
    ChangeSrc(cfs);
  } else if (phase == "change_dst") {
    ChangeDst(cfs);
  } else if (phase == "change_victim") {
    ChangeVictim(cfs);
  } else if (phase == "change_split") {
    ChangeSplit(cfs);
  } else if (phase == "src") {
    VerifyRename(cfs, "clio::/src_fail", 1);
  } else if (phase == "dst") {
    VerifyRename(cfs, "clio::/dst_fail", 2);
  } else if (phase == "victim") {
    CheckFile(cfs, "clio::/victim/a", Pattern(kBytes, 3));
    CheckFile(cfs, "clio::/victim/b", Pattern(kBytes, 4));
  } else {
    VerifySplit(cfs);
  }
}

/**
 * Run one phase in a child process and show its output.
 * @param phase the phase
 * @param work directory for its log
 * @return the child's exit code (0: every check passed)
 */
int RunPhase(const std::string &phase, const fs::path &work) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  const int rc = RunToCompletion(HFS_BLOCK_FAIL_TEST_EXE, {"[block_child]"},
                                 log, 120);
  ctp::SystemInfo::Unsetenv(kPhaseEnv);
  std::ifstream in(log);
  std::string line;
  while (std::getline(in, line)) std::cout << "  " << phase << "| " << line
                                           << "\n";
  std::cout << "phase " << phase << ": rc " << rc << std::endl;
  return rc;
}

/** Write the runtime config: a persistent core and hash_fs over it. */
std::string WriteConfig(const fs::path &work) {
  auto p = [&work](const char *name) { return (work / name).generic_string(); };
  const std::string yaml = p("block_fail.yaml");
  std::ofstream(yaml)
      << "compose:\n"
         "  - mod_name: clio_cte_core\n"
         "    pool_name: cte_main\n"
         "    pool_query: local\n"
         "    pool_id: \"512.0\"\n"
         "    durability: persistent\n"
         "    storage:\n"
         "      - path: \"" << p("tier.dat") << "\"\n"
         "        bdev_type: file\n"
         "        capacity_limit: 128mb\n"
         "        score: 0.2\n"
         "        persistence_level: long_term\n"
         "    performance:\n"
         "      metadata_log_path: \"" << p("cte_log") << "\"\n"
         "  - mod_name: clio_cte_stream\n"
         "    pool_name: clio_cte_stream\n"
         "    pool_query: local\n"
         "    pool_id: \"565.0\"\n"
         "    next_pool_id: \"512.0\"\n"
         "    staging_pool_id: \"512.0\"\n"
         "    log_path: \"" << p("stream_log") << "\"\n"
         "  - mod_name: clio_cte_hash_fs\n"
         "    pool_name: clio_cte_hash_fs\n"
         "    pool_query: local\n"
         "    pool_id: \"560.0\"\n"
         "    next_pool_id: \"512.0\"\n"
         "    dir_split_entries: " << kSplitRows << "\n"
         "    metadata_log_path: \"" << p("ns_log") << "\"\n";
  return yaml;
}

}  // namespace

TEST_CASE("failed block writes: phase body (runs in a child process)",
          "[block_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;  // only meaningful when spawned by the driver
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_HFS_CLIENT;
  REQUIRE(cfs != nullptr);
  RunBody(cfs, phase);
}

TEST_CASE("a failed directory-block write in a rename or a split loses no file",
          "[block_fail]") {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  const fs::path work =
      fs::temp_directory_path() / ("clio_hfs_block_fail_" + user);
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kFailEnv, (work / "fail").string(), 1);
  int bad = 0;
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_first.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort));
    REQUIRE(server.WaitForReady());
    for (const char *phase :
         {"change_src", "change_dst", "change_victim", "change_split"}) {
      bad += RunPhase(phase, work) != 0;
    }
    server.Kill();
  }
  {
    // Every kind really was failed: a scenario whose hook never matched
    // would pass having tested nothing.
    std::ifstream in((work / "runtime_first.log").string());
    const std::string log((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
    for (const char *kind : {"remove", "insert", "split"}) {
      const bool fired =
          log.find(std::string("the ") + kind + " write of") !=
          std::string::npos;
      std::cout << "hook fired for " << kind << ": " << fired << std::endl;
      bad += !fired;
    }
  }
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                            (work / "runtime_recovered.log").string(), 1);
    clio::run::test::RuntimeServer server;
    REQUIRE(server.Start(kPort, "127.0.0.1", false, false, /*recover=*/true));
    REQUIRE(server.WaitForReady());
    for (const char *phase : {"src", "dst", "victim", "split"}) {
      bad += RunPhase(phase, work) != 0;
    }
    (void)RunToCompletion(CLIO_RUN_EXE, {"stop", "--grace-period", "2000"},
                          (work / "stop.log").string(), 120);
    (void)WaitDaemonExit(&server, 60000);
    server.Stop();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SERVER_LOG");
  REQUIRE(bad == 0);
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
