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
 * Daemon leases and revoke-before-ack (filesystem/hash.md §8.2, fs_lease.h)
 * on one runtime with two lease holders:
 *  - leases are granted;
 *  - a change made by another client is revoked at the holder through its
 *    long poll, and acknowledged to the maker only after the holder's
 *    callback returned (attribute and entry revokes);
 *  - a holder that never polls delays a change only until its lease ends;
 *  - a released lease is not waited for.
 */

#include <atomic>
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/hash_fs/fs_lease_holder.h"
#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::hash_fs::LeaseHolder;
using clio::cte::hash_fs::LeaseRevoke;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10641;
/** How long holder A's callback takes: the maker must wait this out. */
constexpr int kCallbackMs = 300;

/** Steady milliseconds. */
long long NowMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/** What holder A's callback saw. */
struct Seen {
  std::mutex mu;
  std::vector<LeaseRevoke> revs;     ///< every revoke applied
  std::vector<long long> done_ms;    ///< when each batch's callback returned
};

/**
 * Whether A applied a revoke covering (kind, id, name), and when.
 * @param s what A saw
 * @param kind RevokeKind
 * @param id inode / directory id
 * @param name entry name (kRevokeEntry)
 * @param done_ms out: when the batch holding it finished applying
 * @return true if found
 */
bool Applied(Seen &s, clio::run::u32 kind, clio::run::u64 id,
             const std::string &name, long long *done_ms) {
  std::lock_guard<std::mutex> g(s.mu);
  for (size_t i = 0; i < s.revs.size(); ++i) {
    const LeaseRevoke &r = s.revs[i];
    const bool match = r.kind_ == clio::cte::hash_fs::kRevokeAll ||
                       (r.kind_ == kind && r.id_ == id && r.name_ == name);
    if (match) {
      *done_ms = s.done_ms[i];
      return true;
    }
  }
  return false;
}

/**
 * Run a mutation and return how long it took to be acknowledged.
 * @param fn the mutation (returns its rc)
 * @param end_ms out: when it was acknowledged
 * @return its duration in ms
 */
template <typename Fn>
long long Timed(Fn fn, long long *end_ms) {
  const long long t0 = NowMs();
  REQUIRE(fn() == 0);
  *end_ms = NowMs();
  return *end_ms - t0;
}

/**
 * Inode id of a path (Getattr's ino_).
 * @param cfs the client
 * @param path the path
 * @return the id (0 if missing)
 */
clio::run::u64 InoOf(clio::cte::hash_fs::Client *cfs, const std::string &path) {
  auto t = cfs->AsyncGetattr(path);
  t.Wait();
  if (t->GetReturnCode() != 0 || t->exists_ == 0) return 0;
  return t->ino_;
}

/**
 * Start a runtime with a RAM core and hash_fs over it (hermetic config).
 * @param work the test's directory
 * @param server the runtime
 */
void StartRuntime(const fs::path &work, clio::run::test::RuntimeServer *server) {
  const std::string yaml = (work / "compose.yaml").string();
  std::ofstream(yaml) <<
      "compose:\n"
      "  - mod_name: clio_cte_core\n"
      "    pool_name: \"hfs_lease_core\"\n"
      "    pool_query: local\n"
      "    pool_id: \"512.0\"\n"
      "    storage:\n"
      "      - path: \"ram::hfs_lease_ram\"\n"
      "        bdev_type: ram\n"
      "        capacity_limit: 64mb\n"
      "        score: 1.0\n"
      "    dpe:\n"
      "      dpe_type: max_bw\n"
      "  - mod_name: clio_cte_hash_fs\n"
      "    pool_name: \"clio_cte_hash_fs\"\n"
      "    pool_query: local\n"
      "    pool_id: \"560.0\"\n"
      "    next_pool_id: \"512.0\"\n";
  const std::string server_conf = (work / "server.yaml").string();
  std::ofstream(server_conf) << "compose: []\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", server_conf, 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "15", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  // The lease holders share this process with the client making changes:
  // the runtime must wait for them as for another daemon's.
  ctp::SystemInfo::Setenv("CLIO_HASH_FS_LEASE_SKIP_ORIGIN", "0", 1);
  REQUIRE(server->Start(kPort));
  REQUIRE(server->WaitForReady());
  const std::string log = (work / "cli.log").string();
  ctp::SpawnedProcess proc = ctp::SystemInfo::SpawnProcess(
      CLIO_RUN_EXE, {"compose", "start", yaml}, log);
  REQUIRE(proc.valid);
  int rc = -1;
  REQUIRE(ctp::SystemInfo::WaitForChild(proc, 60000, &rc));
  REQUIRE(rc == 0);
}

}  // namespace

TEST_CASE("hash_fs daemon leases: grant, revoke before ack, expiry",
          "[hash_fs][lease]") {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  const std::string base = ctp::SystemInfo::Getenv("CLIO_HFS_TEST_DIR");
  const fs::path work = (base.empty() ? fs::temp_directory_path()
                                      : fs::path(base)) /
                        ("clio_hfs_lease_" + user);
  fs::remove_all(work);
  fs::create_directories(work);
  clio::run::test::RuntimeServer server;
  StartRuntime(work, &server);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_HFS_CLIENT;
  REQUIRE(cfs != nullptr);

  auto mkdir = [&](const std::string &p) {
    auto t = cfs->AsyncMkdir(p);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  };
  auto chmod = [&](const std::string &p, clio::run::u32 mode) {
    auto t = cfs->AsyncChmod(p, mode);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  };
  REQUIRE(mkdir("/ld") == 0);
  REQUIRE(mkdir("/ld/a") == 0);
  const clio::run::u64 dir = InoOf(cfs, "/ld");
  const clio::run::u64 a = InoOf(cfs, "/ld/a");
  REQUIRE(dir != 0);
  REQUIRE(a != 0);

  Seen seen;
  LeaseHolder holder_a(*cfs, [&](const std::vector<LeaseRevoke> &revs) {
    // A slow daemon: the maker of the change must wait for this.
    std::this_thread::sleep_for(std::chrono::milliseconds(kCallbackMs));
    std::lock_guard<std::mutex> g(seen.mu);
    for (const LeaseRevoke &r : revs) {
      seen.revs.push_back(r);
      seen.done_ms.push_back(NowMs());
    }
  });
  holder_a.Start(200);

  INFO("leases are granted, capped at the maximum");
  REQUIRE(holder_a.Lease(clio::cte::hash_fs::kLeaseAttr, {a}, 5000) == 5000);
  REQUIRE(holder_a.Lease(clio::cte::hash_fs::kLeaseEntries, {dir}, 5000) ==
          5000);
  REQUIRE(holder_a.Lease(clio::cte::hash_fs::kLeaseAttr, {dir}, 999999) ==
          clio::cte::hash_fs::kMaxDaemonLeaseMs);

  INFO("an attribute change is revoked at A before it is acknowledged");
  long long end_ms = 0, done_ms = 0;
  long long took = Timed([&] { return chmod("/ld/a", 0700); }, &end_ms);
  REQUIRE(Applied(seen, clio::cte::hash_fs::kRevokeAttr, a, "", &done_ms));
  REQUIRE(done_ms <= end_ms);
  REQUIRE(took >= kCallbackMs);
  std::printf("lease: chmod with a leased holder took %lld ms\n", took);

  INFO("a new name is revoked at A (entry and directory attributes)");
  took = Timed([&] { return mkdir("/ld/b"); }, &end_ms);
  REQUIRE(Applied(seen, clio::cte::hash_fs::kRevokeEntry, dir, "b", &done_ms));
  REQUIRE(done_ms <= end_ms);
  REQUIRE(took >= kCallbackMs);
  std::printf("lease: mkdir with a leased holder took %lld ms\n", took);

  INFO("a released lease is not waited for");
  holder_a.Release(clio::cte::hash_fs::kLeaseEntries, {dir});
  REQUIRE(holder_a.Lease(clio::cte::hash_fs::kLeaseAttr, {a}, 5000) == 5000);
  holder_a.Release(clio::cte::hash_fs::kLeaseAttr, {a});
  took = Timed([&] { return chmod("/ld/a", 0750); }, &end_ms);
  REQUIRE(took < kCallbackMs);
  std::printf("lease: chmod after release took %lld ms\n", took);

  INFO("a name lease is revoked by a change to that name only");
  holder_a.Release(clio::cte::hash_fs::kLeaseAttr, {dir});
  REQUIRE(holder_a.LeaseName(dir, "x", 5000) == 5000);
  took = Timed([&] { return mkdir("/ld/y"); }, &end_ms);
  REQUIRE(took < kCallbackMs);  // another name of the directory: no wait
  std::printf("lease: mkdir of another name took %lld ms\n", took);
  took = Timed([&] { return mkdir("/ld/x"); }, &end_ms);
  REQUIRE(Applied(seen, clio::cte::hash_fs::kRevokeEntry, dir, "x", &done_ms));
  REQUIRE(done_ms <= end_ms);
  REQUIRE(took >= kCallbackMs);
  std::printf("lease: mkdir of the leased name took %lld ms\n", took);
  took = Timed([&] { return chmod("/ld/x", 0700); }, &end_ms);
  REQUIRE(took < kCallbackMs);  // revoked: the lease is gone until retaken
  std::printf("lease: change after the name's revoke took %lld ms\n", took);

  INFO("a holder that never polls delays a change only until its lease ends");
  LeaseHolder holder_c(*cfs, nullptr);  // never started: never acks
  const long long leased_at = NowMs();
  REQUIRE(holder_c.Lease(clio::cte::hash_fs::kLeaseAttr, {a}, 1000) == 1000);
  took = Timed([&] { return chmod("/ld/a", 0755); }, &end_ms);
  INFO("chmod took " << took << " ms");
  REQUIRE(end_ms >= leased_at + 900);  // it did wait for C's lease
  REQUIRE(took < 3000);                // and not past it
  std::printf("lease: chmod with a silent holder took %lld ms\n", took);

  holder_a.Stop();
  holder_c.Stop();
  server.Stop();
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
