/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * Small writes of a hash_fs mount are joined before they are sent
 * (WriteBuffer). Everything that looks at the file through the same client
 * must see them all the same, what is ordered after them must stay after
 * them, other clients must see them soon without a close, and one that
 * fails must be reported.
 */

#include <fcntl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/hash_fs/fs_write_buffer.h"
#include "clio_cte/hash_fs/hash_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::hash_fs::FsSsize;
using clio::cte::hash_fs::WriteBuffer;
using clio::run::u64;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10659;
constexpr size_t kPiece = 4096;

/** Run `clio_run <args>`. @return its exit code, below 0 if it did not end */
int RunCli(const std::vector<std::string> &args, const std::string &log) {
  ctp::SpawnedProcess proc =
      ctp::SystemInfo::SpawnProcess(CLIO_RUN_EXE, args, log);
  if (!proc.valid) return -1;
  int rc = 0;
  return ctp::SystemInfo::WaitForChild(proc, 60000, &rc) ? rc : -3;
}

/** @return the compose file: hash_fs over a persistent core */
std::string WriteCompose(const fs::path &work) {
  const std::string yaml = (work / "compose.yaml").string();
  std::ofstream(yaml) << "compose:\n"
                         "  - mod_name: clio_cte_core\n"
                         "    pool_name: \"wbuf_core\"\n"
                         "    pool_query: local\n"
                         "    pool_id: \"512.0\"\n"
                         "    durability: persistent\n"
                         "    storage:\n"
                         "      - path: \""
                      << (work / "core.dat").string()
                      << "\"\n"
                         "        bdev_type: file\n"
                         "        capacity_limit: 512mb\n"
                         "        score: 1.0\n"
                         "        persistence_level: long_term\n"
                         "  - mod_name: clio_cte_hash_fs\n"
                         "    pool_name: \"clio_cte_hash_fs\"\n"
                         "    pool_query: local\n"
                         "    pool_id: \"560.0\"\n"
                         "    next_pool_id: \"512.0\"\n";
  return yaml;
}

/** @return n bytes that depend on their place and the seed */
std::vector<char> Bytes(size_t n, int seed) {
  std::vector<char> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = static_cast<char>((i * 31 + static_cast<size_t>(seed) * 17) % 251);
  }
  return v;
}

/** Write data at off in pieces of kPiece. */
void WritePieces(clio::cte::hash_fs::Client *c, int fd, u64 off,
                 const std::vector<char> &data) {
  for (size_t at = 0; at < data.size(); at += kPiece) {
    const size_t n = std::min(kPiece, data.size() - at);
    REQUIRE(c->PwriteFd(fd, data.data() + at, n,
                        static_cast<clio::cte::hash_fs::FsOff>(off + at)) ==
            static_cast<FsSsize>(n));
  }
}

/** @return the size the file's home knows, past everything the client holds */
u64 HomeSize(clio::cte::hash_fs::Client *c, const std::string &path) {
  bool exists = false;
  u64 size = 0;
  REQUIRE(c->GetAttr(path, &exists, &size));
  REQUIRE(exists);
  return size;
}

/** Writes are held, go out by themselves, and at close. */
void CheckHeldAndSent(clio::cte::hash_fs::Client *c) {
  const std::vector<char> data = Bytes(10 * kPiece, 1);
  const int fd = c->OpenFd("/held", O_CREAT | O_RDWR, 0644);
  REQUIRE(fd >= 0);
  WritePieces(c, fd, 0, data);
  REQUIRE(HomeSize(c, "/held") < data.size());  // else this tests nothing
  std::this_thread::sleep_for(std::chrono::milliseconds(2500));
  REQUIRE(HomeSize(c, "/held") == data.size());
  WritePieces(c, fd, data.size(), data);
  REQUIRE(c->CloseFd(fd) == 0);
  REQUIRE(HomeSize(c, "/held") == 2 * data.size());
}

/** Another descriptor and every kind of stat see held writes. */
void CheckSeen(clio::cte::hash_fs::Client *c) {
  const std::vector<char> data = Bytes(5 * kPiece + 123, 2);
  const int fd = c->OpenFd("/seen", O_CREAT | O_RDWR, 0644);
  const int fd2 = c->OpenFd("/seen", O_RDONLY, 0);
  REQUIRE(fd >= 0);
  REQUIRE(fd2 >= 0);
  std::vector<char> back(data.size());
  WritePieces(c, fd, 0, data);
  REQUIRE(c->PreadFd(fd2, back.data(), back.size(), 0) ==
          static_cast<FsSsize>(back.size()));
  REQUIRE(back == data);
  clio::cte::fs::FsStat st;
  WritePieces(c, fd, data.size(), data);
  REQUIRE(c->StatPathInfo("/seen", &st) == 0);
  REQUIRE(static_cast<size_t>(st.st_size) == 2 * data.size());
  WritePieces(c, fd, 2 * data.size(), data);
  REQUIRE(c->StatFdInfo(fd2, &st) == 0);
  REQUIRE(static_cast<size_t>(st.st_size) == 3 * data.size());
  WritePieces(c, fd, 3 * data.size(), data);
  REQUIRE(static_cast<size_t>(c->SizeFd(fd2)) == 4 * data.size());
  REQUIRE(c->CloseFd(fd) == 0);
  REQUIRE(c->CloseFd(fd2) == 0);
}

/** A truncate, an emptying open and a set mtime come after held writes. */
void CheckOrder(clio::cte::hash_fs::Client *c) {
  const std::vector<char> data = Bytes(8 * kPiece, 3);
  const int fd = c->OpenFd("/order", O_CREAT | O_RDWR, 0644);
  REQUIRE(fd >= 0);
  WritePieces(c, fd, 0, data);
  REQUIRE(c->TruncatePath("/order", 100) == 0);
  WritePieces(c, fd, 100, data);
  REQUIRE(c->FtruncateFd(fd, 200) == 0);
  REQUIRE(c->SyncFd(fd) == 0);
  REQUIRE(HomeSize(c, "/order") == 200);
  WritePieces(c, fd, 0, data);
  const int fd2 = c->OpenFd("/order", O_RDWR | O_TRUNC, 0);
  REQUIRE(fd2 >= 0);
  REQUIRE(c->SyncFd(fd) == 0);
  REQUIRE(HomeSize(c, "/order") == 0);
  WritePieces(c, fd, 0, data);
  const int64_t when = 1000000000LL * 1000000000LL;
  REQUIRE(c->UtimensPath("/order", when, when) == 0);
  REQUIRE(c->CloseFd(fd) == 0);
  REQUIRE(c->CloseFd(fd2) == 0);
  clio::cte::fs::FsStat st;
  REQUIRE(c->StatPathInfo("/order", &st) == 0);
  REQUIRE(st.st_mtime_ns == when);
  REQUIRE(static_cast<size_t>(st.st_size) == data.size());
}

/** Random operations through two descriptors, against a copy in memory. */
void CheckModel(clio::cte::hash_fs::Client *c, unsigned seed) {
  std::mt19937 rng(seed);
  const std::string path = "/model" + std::to_string(seed);
  int fd[2];
  for (int &f : fd) f = c->OpenFd(path, O_CREAT | O_RDWR, 0644);
  REQUIRE(fd[0] >= 0);
  REQUIRE(fd[1] >= 0);
  std::vector<char> model;
  u64 next = 0;  // most writes follow the last one
  for (int op = 0; op < 1500; ++op) {
    const int f = fd[rng() % 2];
    const unsigned what = rng() % 100;
    if (what < 80) {
      const u64 off = rng() % 8 != 0 ? next : rng() % (2u << 20);
      const size_t n = 1 + rng() % (what < 5 ? 200000 : 9000);
      const std::vector<char> b = Bytes(n, op);
      REQUIRE(c->PwriteFd(f, b.data(), n,
                          static_cast<clio::cte::hash_fs::FsOff>(off)) ==
              static_cast<FsSsize>(n));
      if (model.size() < off + n) model.resize(off + n, 0);
      std::memcpy(model.data() + off, b.data(), n);
      next = off + n;
    } else if (what < 92) {
      const u64 off = rng() % (model.size() + 1);
      std::vector<char> b(100000);
      const size_t want = std::min<size_t>(b.size(), model.size() - off);
      REQUIRE(c->PreadFd(f, b.data(), b.size(),
                         static_cast<clio::cte::hash_fs::FsOff>(off)) ==
              static_cast<FsSsize>(want));
      // An empty model has no data to point at.
      REQUIRE((want == 0 ||
               std::memcmp(b.data(), model.data() + off, want) == 0));
    } else if (what < 97) {
      clio::cte::fs::FsStat st;
      REQUIRE(c->StatPathInfo(path, &st) == 0);
      REQUIRE(static_cast<size_t>(st.st_size) == model.size());
    } else {
      const u64 len = rng() % (model.size() + 5000);
      REQUIRE(c->FtruncateFd(
                  f, static_cast<clio::cte::hash_fs::FsOff>(len)) == 0);
      model.resize(len, 0);
    }
  }
  REQUIRE(c->CloseFd(fd[0]) == 0);
  REQUIRE(c->CloseFd(fd[1]) == 0);
  REQUIRE(HomeSize(c, path) == model.size());
}

}  // namespace

TEST_CASE("hash_fs: a held write that fails is reported",
          "[hash_fs][write_buffer]") {
  int fail = 0, lost = 0;
  std::string got;
  WriteBuffer b(
      [&](u64, u64, u64, const char *p, size_t n) {
        if (fail != 0) return fail;
        got.append(p, n);
        return 0;
      },
      [&](u64, int err) { lost = err; });
  REQUIRE(b.Write(7, 1, 0, "abc", 3) == 0);
  REQUIRE(b.Write(7, 1, 3, "def", 3) == 0);
  REQUIRE(got.empty());
  REQUIRE(b.Has(7));
  REQUIRE(b.Flush(7) == 0);
  REQUIRE(got == "abcdef");
  REQUIRE_FALSE(b.Has(7));
  fail = ENOSPC;
  REQUIRE(b.Write(7, 1, 6, "ghi", 3) == 0);
  REQUIRE(b.Flush(7) == ENOSPC);
  REQUIRE(lost == ENOSPC);
  lost = 0;
  REQUIRE(b.Write(7, 1, 6, "ghi", 3) == 0);
  REQUIRE(b.Write(7, 1, 100, "x", 1) == ENOSPC);  // writes the run before it
  REQUIRE(lost == ENOSPC);
  REQUIRE(b.Flush(7) == 0);  // the refused byte is not held
  REQUIRE(got == "abcdef");
}

TEST_CASE("hash_fs: small writes of a mount are joined and never missed",
          "[hash_fs][write_buffer]") {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  const fs::path work = fs::temp_directory_path() / ("clio_hfs_wbuf_" + user);
  fs::remove_all(work);
  fs::create_directories(work);
  const std::string yaml = WriteCompose(work);
  const std::string conf = (work / "server.yaml").string();
  std::ofstream(conf) << "compose: []\n";  // never the user's own file
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf, 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "15", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  clio::run::test::RuntimeServer server;
  REQUIRE(server.Start(kPort));
  REQUIRE(server.WaitForReady());
  REQUIRE(RunCli({"compose", "start", yaml},
                 (work / "compose.log").string()) == 0);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::hash_fs::CLIO_CFS_CLIENT_INIT());
  auto *c = CLIO_HFS_CLIENT;
  REQUIRE(c != nullptr);
  c->MountStarted([](uint64_t) {});
  CheckHeldAndSent(c);
  CheckSeen(c);
  CheckOrder(c);
  for (unsigned seed = 1; seed <= 4; ++seed) CheckModel(c, seed);
  c->MountStopped();
  (void)RunCli({"stop", "--grace-period", "2000"},
               (work / "stop.log").string());
  server.Stop();
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
