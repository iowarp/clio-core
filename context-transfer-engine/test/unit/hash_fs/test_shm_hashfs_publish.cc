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
 * shm_hashfs: a publish racing a truncate of the same file (#1658).
 *
 * The FUSE adapter publishes a file's unpublished end before it truncates
 * (DataPath::Publish, then Truncate, then Truncated). Other threads of the
 * same daemon publish the same file at fsync and release. A publish copies
 * the pending end and sends the size advance with no lock held, so another
 * thread's advance of the old end could still be on its way when the
 * truncate landed: applied after it, the advance (a max) grew the file back.
 * Each round here writes 2 MiB through the data path, races publisher
 * threads against publish + truncate to 1.5 MiB, and checks the size the
 * home reports. CLIO_SHM_HFS_PUBLISH_ROUNDS rounds (default 200; ctest
 * runs 40) of a timing race. A last round keeps a writer publishing the
 * file in a loop for the whole truncate: the truncate's publish waits only
 * for publishes started before it, so it must still return.
 *
 * Also: a write to a file that another node writes, too, must be at the page's
 * owner when it returns, whatever the kernel's page cache does (#1815); and a
 * file that ranks of a job on one node share skips the page cache in hash_fs,
 * and keeps it (and this node's cache) in shm_hashfs.
 */

#include <fcntl.h>
#ifdef __linux__
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_cte/shm_hashfs/data_path.h"
#include "clio_cte/shm_hashfs/shm_hashfs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10641;
/** Bytes each round writes, and the size it truncates to. */
constexpr size_t kWritten = 2 * 1024 * 1024;
constexpr clio::run::u64 kCut = 1536 * 1024;
/** Threads publishing the file while the main thread truncates it. */
constexpr int kPublishers = 3;

/**
 * Run `clio_run <args>` to completion.
 * @param args CLI arguments
 * @param log the command's log
 * @param timeout_sec bound on the run
 * @return its exit code, -1 if it did not start, -3 on timeout
 */
int RunCli(const std::vector<std::string> &args, const std::string &log,
           int timeout_sec) {
  ctp::SpawnedProcess proc = ctp::SystemInfo::SpawnProcess(CLIO_RUN_EXE, args,
                                                           log);
  if (!proc.valid) return -1;
  int rc = 0;
  if (!ctp::SystemInfo::WaitForChild(proc, timeout_sec * 1000, &rc)) {
    return -3;
  }
  return rc;
}

/**
 * Write the compose: hash_fs over the shm write-through cache over a
 * persistent core.
 * @param work the test's work directory
 * @return the compose file's path
 */
std::string WriteCompose(const fs::path &work) {
  const std::string yaml = (work / "compose.yaml").string();
  std::ofstream f(yaml);
  f << "compose:\n"
       "  - mod_name: clio_cte_core\n"
       "    pool_name: \"shm_hfs_core\"\n"
       "    pool_query: local\n"
       "    pool_id: \"512.0\"\n"
       "    durability: persistent\n"
       "    storage:\n"
       "      - path: \"" << (work / "core.dat").string() << "\"\n"
       "        bdev_type: file\n"
       "        capacity_limit: 512mb\n"
       "        score: 1.0\n"
       "        persistence_level: long_term\n"
       "  - mod_name: clio_cte_core_shm_cache_writethru\n"
       "    pool_name: \"shm_hfs_cache\"\n"
       "    pool_query: local\n"
       "    pool_id: \"568.0\"\n"
       "    next_pool_id: \"512.0\"\n"
       "    md_only: false\n"
       "    capacity: \"256M\"\n"
       "    max_blobs: 65536\n"
       "  - mod_name: clio_cte_hash_fs\n"
       "    pool_name: \"clio_cte_hash_fs\"\n"
       "    pool_query: local\n"
       "    pool_id: \"560.0\"\n"
       "    next_pool_id: \"568.0\"\n";
  return yaml;
}

/** @return rounds to run (CLIO_SHM_HFS_PUBLISH_ROUNDS, default 200) */
int Rounds() {
  const std::string r = ctp::SystemInfo::Getenv("CLIO_SHM_HFS_PUBLISH_ROUNDS");
  return r.empty() ? 200 : std::max(1, std::atoi(r.c_str()));
}

/**
 * Publisher threads kept for the whole test and released once per round.
 * Each client thread holds runtime state for its lifetime (#1663), so
 * threads are reused rather than started per round.
 */
class PublisherPool {
 public:
  /** @param dp the data path the publishers publish through */
  explicit PublisherPool(clio::cte::shm_hashfs::DataPath *dp) : dp_(dp) {
    for (int i = 0; i < kPublishers; ++i) {
      threads_.emplace_back([this] { Loop(); });
    }
  }

  ~PublisherPool() {
    {
      std::lock_guard<std::mutex> g(mu_);
      quit_ = true;
    }
    cv_.notify_all();
    for (auto &t : threads_) t.join();
  }

  /**
   * Release every publisher to publish `id` once; they spin until `Go`.
   * @param id the file's packed id
   */
  void Arm(clio::run::u64 id) {
    std::lock_guard<std::mutex> g(mu_);
    id_ = id;
    go_.store(false, std::memory_order_relaxed);
    done_ = 0;
    ready_ = 0;
    ++round_;
    cv_.notify_all();
  }

  /** Once every publisher is spinning, start the armed round's publishes. */
  void Go() {
    std::unique_lock<std::mutex> g(mu_);
    cv_.wait(g, [this] { return ready_ == kPublishers; });
    go_.store(true, std::memory_order_release);
  }

  /** Wait until every publisher finished the armed round. */
  void Join() {
    std::unique_lock<std::mutex> g(mu_);
    cv_.wait(g, [this] { return done_ == kPublishers; });
  }

 private:
  /** A publisher: wait for a round, spin until released, publish once. */
  void Loop() {
    clio::run::u64 seen = 0;
    for (;;) {
      clio::run::u64 id = 0;
      {
        std::unique_lock<std::mutex> g(mu_);
        cv_.wait(g, [&] { return quit_ || round_ != seen; });
        if (quit_) return;
        seen = round_;
        id = id_;
        ++ready_;
      }
      cv_.notify_all();
      while (!go_.load(std::memory_order_acquire)) std::this_thread::yield();
      (void)dp_->Publish(id);
      {
        std::lock_guard<std::mutex> g(mu_);
        ++done_;
      }
      cv_.notify_all();
    }
  }

  clio::cte::shm_hashfs::DataPath *dp_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::thread> threads_;
  std::atomic<bool> go_{false};
  clio::run::u64 id_ = 0;
  clio::run::u64 round_ = 0;
  int done_ = 0;
  int ready_ = 0;
  bool quit_ = false;
};

/**
 * One round: write, race the publishers against publish + truncate, remove.
 * @param cfs hash_fs client
 * @param dp the data path
 * @param pool the publishers
 * @param path the file's path
 * @param data kWritten bytes
 * @return the size the home reports after the truncate
 */
clio::run::u64 RaceOnce(clio::cte::hash_fs::Client *cfs,
                        clio::cte::shm_hashfs::DataPath *dp,
                        PublisherPool *pool,
                        const std::string &path,
                        const std::vector<char> &data) {
  auto o = cfs->AsyncOpen(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
  o.Wait();
  REQUIRE(o->GetReturnCode() == 0);
  const clio::run::u64 handle = o->handle_;
  const clio::run::u64 id = o->tag_packed_;
  REQUIRE(id != 0);
  clio::run::u64 n = 0;
  REQUIRE(dp->Write(id, 0, data.data(), data.size(), &n) == 0);
  REQUIRE(n == data.size());

  pool->Arm(id);
  pool->Go();
  // As the FUSE adapter's truncate: publish, truncate, forget.
  REQUIRE(dp->Publish(id) == 0);
  auto t = cfs->AsyncTruncate(path, kCut, id, 0);
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  dp->Truncated(id);
  pool->Join();

  bool exists = false;
  clio::run::u64 size = 0;
  REQUIRE(cfs->GetAttr(path, &exists, &size));
  REQUIRE(exists);
  auto c = cfs->AsyncClose(handle);
  c.Wait();
  auto u = cfs->AsyncUnlink(path);
  u.Wait();
  return size;
}

/**
 * Liveness: a thread writes and publishes the file in a loop while the main
 * thread publishes and truncates it. The truncate's publish must not wait
 * for publishes that start after it, or it never returns.
 * @param cfs hash_fs client
 * @param dp the data path
 * @param path the file's path
 * @param data kWritten bytes
 * @return true when publish + truncate returned within 60 s
 */
bool PublishUnderLoad(clio::cte::hash_fs::Client *cfs,
                      clio::cte::shm_hashfs::DataPath *dp,
                      const std::string &path,
                      const std::vector<char> &data) {
  auto o = cfs->AsyncOpen(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
  o.Wait();
  REQUIRE(o->GetReturnCode() == 0);
  const clio::run::u64 id = o->tag_packed_;
  clio::run::u64 n = 0;
  REQUIRE(dp->Write(id, 0, data.data(), data.size(), &n) == 0);
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    clio::run::u64 wn = 0;
    while (!stop.load(std::memory_order_acquire)) {
      (void)dp->Write(id, 0, data.data(), 4096, &wn);
      (void)dp->Publish(id);
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  auto done = std::async(std::launch::async, [&] {
    const int prc = dp->Publish(id);
    auto t = cfs->AsyncTruncate(path, kCut, id, 0);
    t.Wait();
    dp->Truncated(id);
    return prc == 0 && t->GetReturnCode() == 0;
  });
  const bool live =
      done.wait_for(std::chrono::seconds(60)) == std::future_status::ready;
  if (!live) {
    fprintf(stderr, "publish_race: publish + truncate starved by a writer\n");
    fflush(stderr);
    std::_Exit(1);  // the stuck task holds references to this frame
  }
  stop.store(true, std::memory_order_release);
  writer.join();
  const bool ok = done.get();
  auto u = cfs->AsyncUnlink(path);
  u.Wait();
  return ok;
}

/** An shm_hashfs client that can pretend another node writes a file, too. */
class SharedFileClient : public clio::cte::shm_hashfs::Client {
 public:
  /**
   * Write 8 KiB through a new read-write descriptor, as the FUSE mount does.
   * @param path the file, created here
   * @param shared the file's home reports a second writing node at open
   * @param buffered out: whether the write only reached this node's cache
   * @return true when every call succeeded and the kernel's page cache is
   *         kept, which a program that maps the file needs (#1818)
   */
  bool WriteAs(const std::string &path, bool shared, bool *buffered) {
    const int fd = OpenFd(path, O_CREAT | O_RDWR, 0644);
    if (fd < 0) return false;
    clio::cte::core::TagId tag;
    {
      std::lock_guard<std::mutex> g(fd_mu_);
      fds_[fd].multi_writer = shared;
      tag = fds_[fd].tag;
    }
    // Pid 0 is no process, so it is no rank of a parallel job either.
    const bool cached = !OpenHints(fd, /*pid=*/0).direct_io;
    const std::vector<char> data(8192, 'x');
    const auto n = PwriteFd(fd, data.data(), data.size(), 0);
    *buffered = HasUnpublished(clio::cte::hash_fs::FsPack(tag));
    const bool closed = CloseFd(fd) == 0;
    return cached && closed && n == static_cast<decltype(n)>(data.size());
  }

  /**
   * Open a file for writing twice, as two processes do, and write through the
   * second descriptor.
   * @param path the file, created here
   * @param pid the process the second open is for
   * @param direct out: whether the second one skips the kernel's page cache
   * @param hash_direct out: the same if this were hash_fs
   * @param buffered out: whether the write only reached this node's cache
   * @return true when every call succeeded
   */
  bool WriteAsSecond(const std::string &path, int pid, bool *direct,
                     bool *hash_direct, bool *buffered) {
    const int first = OpenFd(path, O_CREAT | O_RDWR, 0644);
    const int fd = OpenFd(path, O_RDWR, 0644);
    if (first < 0 || fd < 0) return false;
    clio::cte::core::TagId tag;
    {
      std::lock_guard<std::mutex> g(fd_mu_);
      tag = fds_[fd].tag;
    }
    *hash_direct = clio::cte::hash_fs::Client::OpenHints(fd, pid).direct_io;
    *direct = OpenHints(fd, pid).direct_io;
    const std::vector<char> data(8192, 'x');
    const auto n = PwriteFd(fd, data.data(), data.size(), 0);
    *buffered = HasUnpublished(clio::cte::hash_fs::FsPack(tag));
    const bool closed = CloseFd(fd) == 0 && CloseFd(first) == 0;
    return closed && n == static_cast<decltype(n)>(data.size());
  }
};

#ifdef __linux__
/** A process whose environment is that of one of two ranks on one node. */
class RankProcess {
 public:
  RankProcess() {
    char arg0[] = "sleep", arg1[] = "600";
    char size[] = "OMPI_COMM_WORLD_SIZE=2";
    char local[] = "OMPI_COMM_WORLD_LOCAL_SIZE=2";
    char *argv[] = {arg0, arg1, nullptr};
    char *env[] = {size, local, nullptr};
    if (posix_spawnp(&pid_, arg0, nullptr, nullptr, argv, env) != 0) pid_ = 0;
  }
  ~RankProcess() {
    if (pid_ <= 0) return;
    kill(pid_, SIGKILL);
    waitpid(pid_, nullptr, 0);
  }
  /** @return its process id; 0 if it could not be started */
  int Pid() const { return pid_; }

 private:
  pid_t pid_ = 0;
};
#endif

}  // namespace

TEST_CASE("shm_hashfs: a publish racing a truncate does not regrow the file",
          "[shm_hashfs][publish_race]") {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  const fs::path work =
      fs::temp_directory_path() / ("clio_shm_hfs_publish_" + user);
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string yaml = WriteCompose(work);
  // Hermetic: never the user's ~/.clio/clio.yaml; the pools come from the
  // compose above.
  const std::string server_conf = (work / "server.yaml").string();
  std::ofstream(server_conf) << "compose: []\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", server_conf, 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "15", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);

  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort));
  REQUIRE(server.WaitForReady());
  REQUIRE(RunCli({"compose", "start", yaml}, (work / "compose.log").string(),
                 60) == 0);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *cfs = CLIO_HFS_CLIENT;
  REQUIRE(cfs != nullptr);
  clio::cte::shm_hashfs::DataPath dp;
  clio::run::u32 self = 0;
  clio::run::u32 count = 0;
  REQUIRE(cfs->PoolShape(&self, &count));
  REQUIRE(count == 1);
  const bool cached = dp.Bind(cfs, self, count);
  fprintf(stderr, "publish_race: data path %s\n",
          cached ? "through the shm cache segment" : "on the task path");

  std::vector<char> data(kWritten);
  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = static_cast<char>((i * 7 + 3) % 251);
  }
  const int rounds = Rounds();
  int wrong = 0;
  PublisherPool pool(&dp);
  for (int r = 0; r < rounds; ++r) {
    const std::string path = "/publish_race_" + std::to_string(r) + ".bin";
    const clio::run::u64 size = RaceOnce(cfs, &dp, &pool, path, data);
    if (size != kCut) {
      ++wrong;
      fprintf(stderr, "publish_race: round %d: size %llu, want %llu\n", r,
              static_cast<unsigned long long>(size),
              static_cast<unsigned long long>(kCut));
    }
  }
  fprintf(stderr, "publish_race: %d rounds, %d at the wrong size\n", rounds,
          wrong);
  REQUIRE(wrong == 0);
  REQUIRE(PublishUnderLoad(cfs, &dp, "/publish_race_load.bin", data));

  SharedFileClient client;
  REQUIRE(client.Create("clio_cte_hash_fs"));
  bool buffered = false;
  REQUIRE(client.WriteAs("clio::/own.bin", /*shared=*/false, &buffered));
  REQUIRE(buffered);  // the write is seen where the next check looks for it
  REQUIRE(client.WriteAs("clio::/shared.bin", /*shared=*/true, &buffered));
  REQUIRE_FALSE(buffered);
#ifdef __linux__
  bool direct = true;
  bool hash_direct = true;
  REQUIRE(client.WriteAsSecond("clio::/two.bin", /*pid=*/0, &direct,
                               &hash_direct, &buffered));
  REQUIRE_FALSE(direct);  // no job: either process may map the file
  REQUIRE_FALSE(hash_direct);
  REQUIRE(buffered);
  RankProcess rank;
  REQUIRE(rank.Pid() > 0);
  REQUIRE(client.WriteAsSecond("clio::/ranks.bin", rank.Pid(), &direct,
                               &hash_direct, &buffered));
  REQUIRE_FALSE(direct);
  REQUIRE(hash_direct);
  REQUIRE(buffered);
#endif

  (void)RunCli({"stop", "--grace-period", "2000"},
               (work / "stop.log").string(), 90);
  for (int i = 0; i < 600 && server.IsRunning(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  server.Stop();
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
