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
 * Concurrent changes to one directory share a commit. When its write fails,
 * every operation in it must fail, not only the one that ran the commit
 * (#1588). CLIO_TEST_COMMIT_FAIL_FILE holds each commit for 300 ms and then
 * fails it, so of operations sent together the first commits alone and the
 * others share the next one.
 */

#include <fcntl.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10642;
/** Files created, and files removed, by one round of operations. */
constexpr int kCreates = 12;
constexpr int kRemoves = 4;

/**
 * Run `clio_run <args>` to completion.
 * @param args CLI arguments
 * @param timeout_sec bound on the run
 * @return its exit code, -1 if it did not start, -3 on timeout
 */
int RunCli(const std::vector<std::string> &args, int timeout_sec) {
  const std::string log =
      (fs::temp_directory_path() / "hfs_commit_failure_cli.log").string();
  ctp::SpawnedProcess proc =
      ctp::SystemInfo::SpawnProcess(CLIO_RUN_EXE, args, log);
  if (!proc.valid) return -1;
  int rc = 0;
  if (!ctp::SystemInfo::WaitForChild(proc, timeout_sec * 1000, &rc)) {
    return -3;
  }
  return rc;
}

/** Write the compose file: one core on a file tier, and hash_fs over it. */
void WriteCompose(const std::string &yaml, const std::string &file_dev) {
  std::ofstream(yaml)
      << "compose:\n"
         "  - mod_name: clio_cte_core\n"
         "    pool_name: \"hfs_commit_failure_core\"\n"
         "    pool_query: local\n"
         "    pool_id: \"512.0\"\n"
         "    storage:\n"
         "      - path: \"" << file_dev << "\"\n"
         "        bdev_type: file\n"
         "        capacity_limit: 64mb\n"
         "        score: 0.0\n"
         "        persistence_level: long_term\n"
         "  - mod_name: clio_cte_hash_fs\n"
         "    pool_name: \"clio_cte_hash_fs\"\n"
         "    pool_query: local\n"
         "    pool_id: \"560.0\"\n"
         "    next_pool_id: \"512.0\"\n";
}

/**
 * Create kCreates files and remove kRemoves others, all at once.
 * @param cfs the client
 * @param stem names of the files to create
 * @param doomed names of the files to remove
 * @return how many of them reported success
 */
int RunTogether(clio::cte::hash_fs::Client *cfs, const std::string &stem,
                const std::string &doomed) {
  std::vector<clio::run::Future<clio::cte::hash_fs::OpenTask>> opens;
  std::vector<clio::run::Future<clio::cte::hash_fs::UnlinkTask>> unlinks;
  for (int i = 0; i < kCreates; ++i) {
    opens.push_back(cfs->AsyncOpen(stem + std::to_string(i),
                                   O_CREAT | O_EXCL | O_WRONLY));
  }
  for (int i = 0; i < kRemoves; ++i) {
    unlinks.push_back(cfs->AsyncUnlink(doomed + std::to_string(i)));
  }
  int ok = 0;
  for (auto &t : opens) {
    t.Wait();
    if (t->GetReturnCode() != 0 || t->handle_ == 0) continue;
    ++ok;
    cfs->AsyncClose(t->handle_).Wait();
  }
  for (auto &t : unlinks) {
    t.Wait();
    if (t->GetReturnCode() == 0) ++ok;
  }
  return ok;
}

/**
 * A truncate whose new size cannot be stored fails and changes nothing: not
 * the size, not a byte (#1693). It used to cut the pages all the same.
 * @param cfs the client
 * @param fail while this file exists, no inode record is stored
 */
void CheckFailedTruncate(clio::cte::hash_fs::Client *cfs,
                         const std::string &fail) {
  constexpr size_t kSize = (2u << 20) + 5000;  // three pages, the last partial
  const std::string path = "/cut";
  std::string want(kSize, '\0');
  for (size_t i = 0; i < kSize; ++i) {
    want[i] = static_cast<char>('a' + i / 4096 % 23);
  }
  auto o = cfs->AsyncOpen(path, O_CREAT | O_EXCL | O_RDWR);
  o.Wait();
  REQUIRE(o->GetReturnCode() == 0);
  const clio::run::u64 h = o->handle_;
  REQUIRE(static_cast<size_t>(cfs->Write(h, path, 0, want.data(), kSize)) ==
          kSize);
  auto size = [&] {
    auto g = cfs->AsyncGetattr(path);
    g.Wait();
    REQUIRE(g->GetReturnCode() == 0);
    return static_cast<size_t>(g->size_);
  };
  auto truncate = [&](size_t to) {
    auto t = cfs->AsyncTruncate(path, to);
    t.Wait();
    return t->GetReturnCode();
  };
  REQUIRE(size() == kSize);
  for (const size_t to : {kSize - 1, size_t{100}, size_t{0}}) {
    std::ofstream(fail) << "\n";
    const clio::run::u32 rc = truncate(to);
    fs::remove(fail);
    INFO("truncate to " << to << " with no record stored: rc " << rc
         << ", size after it " << size());
    REQUIRE(rc != 0);
    REQUIRE(size() == kSize);
    std::string got(kSize, '\0');
    REQUIRE(static_cast<size_t>(cfs->Read(h, path, 0, got.data(), kSize)) ==
            kSize);
    REQUIRE(got == want);
  }
  REQUIRE(truncate(100) == 0);
  REQUIRE(size() == 100);
  cfs->AsyncClose(h).Wait();
}

}  // namespace

TEST_CASE("Every operation in a failed directory commit fails",
          "[hash_fs][commit]") {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  const fs::path work =
      fs::temp_directory_path() / ("clio_hfs_commit_failure_" + user);
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string yaml = (work / "compose.yaml").string();
  const std::string fail = (work / "fail_commits").string();
  WriteCompose(yaml, (work / "file_dev.dat").string());
  // Hermetic: never the user's ~/.clio/clio.yaml.
  const std::string server_conf = (work / "server.yaml").string();
  std::ofstream(server_conf) << "compose: []\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", server_conf, 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "15", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_COMMIT_FAIL_FILE", fail, 1);
  const std::string fail_store = (work / "fail_inode_store").string();
  ctp::SystemInfo::Setenv("CLIO_TEST_INODE_STORE_FAIL_FILE", fail_store, 1);

  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort));
  REQUIRE(server.WaitForReady());
  REQUIRE(RunCli({"compose", "start", yaml}, 60) == 0);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_HFS_CLIENT;
  REQUIRE(cfs != nullptr);

  // With nothing failing, all succeed: the files to remove exist.
  REQUIRE(RunTogether(cfs, "/doomed", "/none") == kCreates);

  std::ofstream(fail) << "\n";
  const int acked = RunTogether(cfs, "/shared", "/doomed");
  fs::remove(fail);
  INFO("operations reported successful though every commit failed: " << acked
       << " of " << kCreates + kRemoves);
  REQUIRE(acked == 0);

  // The next commit writes the block whole again.
  REQUIRE(RunTogether(cfs, "/after", "/none") == kCreates);

  CheckFailedTruncate(cfs, fail_store);

  REQUIRE(RunCli({"stop", "--grace-period", "2000"}, 90) == 0);
  for (int i = 0; i < 600 && server.IsRunning(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  server.Stop();
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
