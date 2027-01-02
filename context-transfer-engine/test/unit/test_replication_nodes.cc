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
 * Replication with nodes that die and come back (#1801, #1691): three daemons
 * of one cluster on this host, told apart by port. A node that may have missed
 * changes refuses its data until it knows what it missed; it never returns the
 * older bytes as current. The clio_fs_suite covers the same on real nodes,
 * with the filesystem on top.
 */

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core/core_client.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

constexpr int kNodes = 3;  // with two, nobody is left to note a stand-in
constexpr unsigned kFirstPort = 10850;
constexpr unsigned kPortStep = 10;  // a runtime uses a few ports after its own
constexpr int kWaitSec = 120;       // for a node to be seen dead or back
constexpr int kBlobBytes = 4096;
constexpr int kRefusedRc = static_cast<int>(clio::cte::core::kDataAwayRc);
const clio::cte::core::TagId kTag(77, 1);
const char *const kPool = "561.0";

/** What one run of cte_blob_op printed. */
struct OpResult {
  int rc_ = -1;       ///< the operation's return code; -1: none printed
  std::string data_;  ///< hex of the bytes read
};

/** @return the contents of a file, empty if there is none */
std::string ReadAll(const fs::path &path) {
  std::ifstream in(path);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

/**
 * Run a program to its end.
 * @param exe the program
 * @param args its arguments
 * @param out file for its output
 * @return its exit code, or -1 if it did not end in a minute
 */
int RunTool(const std::string &exe, const std::vector<std::string> &args,
            const fs::path &out) {
  ctp::SpawnedProcess proc =
      ctp::SystemInfo::SpawnProcess(exe, args, out.string());
  int rc = -1;
  if (!proc.valid) return -1;
  if (!ctp::SystemInfo::WaitForChild(proc, 60000, &rc)) {
    ctp::SystemInfo::TerminateChild(proc, 0);
    return -1;
  }
  return rc;
}

/** Three nodes with a persistent core (512.0) and replication (561.0). */
class Cluster {
 public:
  /** Write the configs and start every node empty. @param name its directory */
  explicit Cluster(const std::string &name)
      : work_(fs::temp_directory_path() / name) {
    fs::remove_all(work_);
    fs::create_directories(work_);
    clio::run::test::SetEnvVar("CLIO_WAIT_SERVER", "20");
    clio::run::test::SetEnvVar("CLIO_PROBE_SILENCE_S", "5");
    std::ofstream hosts(work_ / "hostfile");
    for (int n = 0; n < kNodes; ++n) hosts << "127.0.0.1:" << Port(n) << "\n";
    hosts.close();
    for (int n = 0; n < kNodes; ++n) WriteConfig(n);
    for (int n = 0; n < kNodes; ++n) Start(n, false);
    for (int n = 0; n < kNodes; ++n) {
      UseNode(n);
      REQUIRE(nodes_[n].WaitForReady());
    }
  }

  /** Shut every node down in order, all at once: a killed one would leave no
   *  coverage data, and here each may wait for the others. */
  ~Cluster() {
    std::array<std::thread, kNodes> stops;
    for (int n = 0; n < kNodes; ++n) {
      stops[n] = std::thread([this, n] { nodes_[n].Stop(); });
    }
    for (auto &stop : stops) stop.join();
  }

  /** Start a node. @param n the node @param recover with what it stored */
  void Start(int n, bool recover = true) {
    UseNode(n);
    REQUIRE(nodes_[n].Start(Port(n), "0.0.0.0", false, false, recover));
  }

  /** Kill a node without a chance to clean up. @param n the node */
  void Kill(int n) { nodes_[n].Kill(); }

  /**
   * One operation on the blob at a node's replication pool.
   * @param n the node
   * @param op cte_blob_op's arguments after the blob's name
   * @return what it printed
   */
  OpResult Op(int n, const std::vector<std::string> &op) {
    UseNode(n);
    std::vector<std::string> args = {
        kPool, std::to_string(kTag.major_) + "." + std::to_string(kTag.minor_),
        blob_};
    args.insert(args.end(), op.begin(), op.end());
    const fs::path out = work_ / "op.txt";
    RunTool(CTE_BLOB_OP_EXE, args, out);
    const std::string text = ReadAll(out);
    OpResult r;
    const size_t rc = text.rfind("rc=");
    if (rc != std::string::npos) r.rc_ = std::atoi(text.c_str() + rc + 3);
    const size_t data = text.find("data=");
    if (data != std::string::npos) {
      r.data_ = text.substr(data + 5, text.find('\n', data) - data - 5);
    }
    return r;
  }

  /** Replace the blob at a node, once that one may. @param n the node
   *  @param fill byte it then consists of */
  void Replace(int n, int fill) {
    OpResult r;
    REQUIRE(Until([&] {
      r = Op(n, {"replace", std::to_string(kBlobBytes), std::to_string(fill)});
      return r.rc_ == 0;
    }));
  }

  /** Read the blob at a node until it is served. @param n the node
   *  @param fill what it must consist of, from the first answer on */
  void MustRead(int n, int fill) {
    OpResult r;
    REQUIRE(Until([&] {
      r = Op(n, {"get", "1", "0"});
      return r.rc_ == 0;
    }));
    INFO("node " << n << " read " << r.data_);
    REQUIRE(r.data_ == Hex(fill));
  }

  /** Read the blob at a node until it is refused. No read before that may
   *  succeed. @param n the node */
  void MustRefuse(int n) {
    OpResult r;
    const bool ended = Until([&] {
      r = Op(n, {"get", "1", "0"});
      return r.rc_ == 0 || r.rc_ == kRefusedRc;
    });
    INFO("node " << n << ": rc " << r.rc_ << ", read " << r.data_);
    REQUIRE(ended);
    REQUIRE(r.rc_ == kRefusedRc);
  }

  /** `clio_run pool give-up`. @param n the node told @param gone the node it
   *  no longer waits for @return the exit code */
  int GiveUp(int n, int gone) {
    UseNode(n);
    return RunTool(CLIO_RUN_EXE,
                   {"pool", "give-up", kPool, std::to_string(gone)},
                   work_ / "give_up.txt");
  }

  /** Wait for a line in a node's log. @param n the node @param text part of
   *  the line @return whether it came */
  bool Logged(int n, const std::string &text) {
    return Until(
        [&] { return ReadAll(Log(n)).find(text) != std::string::npos; });
  }

 private:
  /** @return the port of a node */
  static unsigned Port(int n) { return kFirstPort + kPortStep * n; }

  /** @return a byte as cte_blob_op prints it */
  static std::string Hex(int byte) {
    char s[3];
    std::snprintf(s, sizeof(s), "%02x", byte);
    return s;
  }

  /** @return a node's directory */
  fs::path Dir(int n) const { return work_ / ("node" + std::to_string(n)); }

  /** @return a node's log */
  fs::path Log(int n) const { return Dir(n) / "log.txt"; }

  /** Let what is started next use a node. @param n the node */
  void UseNode(int n) {
    clio::run::test::SetEnvVar("CLIO_PORT", std::to_string(Port(n)));
    clio::run::test::SetEnvVar("CLIO_SERVER_CONF",
                               (Dir(n) / "conf.yaml").string());
    clio::run::test::SetEnvVar("CLIO_TEST_SERVER_LOG", Log(n).string());
  }

  /** Repeat until it holds. @param f the condition @return whether it did */
  template <typename F>
  static bool Until(F f) {
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::seconds(kWaitSec);
    while (!f()) {
      if (std::chrono::steady_clock::now() >= end) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    return true;
  }

  /** Write a node's config and make its directories. @param n the node */
  void WriteConfig(int n) {
    const std::string dir = Dir(n).string();
    fs::create_directories(Dir(n) / "data");
    fs::create_directories(Dir(n) / "conf");
    std::ofstream(Dir(n) / "conf.yaml")
        << "networking:\n  port: " << Port(n) << "\n  hostfile: \""
        << (work_ / "hostfile").string()
        << "\"\n  wait_for_restart: 60\n"
           "viz:\n  enabled: false\n"  // its port is fixed
           "runtime:\n  num_threads: 4\n  conf_dir: \"" << dir << "/conf\"\n"
           "compose:\n"
           "  - mod_name: clio_cte_core\n    pool_name: cte_main\n"
           "    pool_query: local\n    pool_id: \"512.0\"\n"
           "    durability: persistent\n    storage:\n"
           "      - path: \"" << dir << "/data/disk.dat\"\n"
           "        bdev_type: \"file\"\n        capacity_limit: \"64MB\"\n"
           "        score: 0.2\n        persistence_level: \"temporary\"\n"
           "    performance:\n      metadata_log_path: \"" << dir
        << "/data/metadata_log\"\n"
           "    targets:\n      neighborhood: 1\n"
           "      failover_to_successor: true\n"
           "  - mod_name: clio_cte_replication\n"
           "    pool_name: clio_cte_replication\n"
           "    pool_query: local\n    pool_id: \"" << kPool << "\"\n"
           "    next_pool_id: \"512.0\"\n    num_replicas: 0\n"
           "    replicate_period_ms: 0\n    remote_copies: 1\n";
  }

  /** @return the name of a blob that node 0 owns */
  static std::string OwnedByNode0() {
    int i = 0;
    while (clio::cte::core::BlobHash(kTag, "b" + std::to_string(i)) % kNodes !=
           0) {
      ++i;
    }
    return "b" + std::to_string(i);
  }

  fs::path work_;
  std::string blob_ = OwnedByNode0();  ///< node 1 has its copy, and stands in
  std::array<clio::run::test::RuntimeServer, kNodes> nodes_;
};

/** Node 1 changes node 0's blob while that is down, then dies itself, and
 *  node 0 comes back. @param c the cluster */
void ChangeThroughStandIn(Cluster &c) {
  c.Replace(0, 1);
  c.Kill(0);
  c.Replace(1, 2);
  c.Kill(1);
  c.Start(0);
}

}  // namespace

TEST_CASE("Replication - a returned owner waits for its stand-in's changes",
          "[nodes][stand_in]") {
  Cluster c("repl_nodes_stand_in");
  ChangeThroughStandIn(c);
  c.MustRefuse(0);
  c.Start(1);
  c.MustRead(0, 2);
}

TEST_CASE("Replication - an operator gives a lost stand-in up",
          "[nodes][give_up]") {
  Cluster c("repl_nodes_give_up");
  ChangeThroughStandIn(c);
  c.MustRefuse(0);
  REQUIRE(c.GiveUp(0, 2) != 0);  // nothing waits for that one
  REQUIRE(c.GiveUp(0, 1) == 0);
  c.MustRead(0, 1);
  // It returns after all: what was written here since counts, and its own
  // change is kept aside.
  c.Replace(0, 3);
  c.Start(1);
  REQUIRE(c.Logged(0, "is kept as blob"));
  c.MustRead(0, 3);
}

TEST_CASE("Replication - copies that missed changes are not served",
          "[nodes][old_copies]") {
  Cluster c("repl_nodes_old_copies");
  c.Replace(0, 1);
  c.Kill(1);
  c.Replace(0, 2);
  c.Kill(0);
  c.Start(1);
  // Also before node 1 sees that node 0 is down: others may know already, and
  // send it what they would ask node 0.
  c.MustRefuse(1);
  c.Start(0);
  c.MustRead(0, 2);
}

SIMPLE_TEST_MAIN()
