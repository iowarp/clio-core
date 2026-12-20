/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

// Unit tests for the named MPSC SHM transport (issue #642).
//  - single-thread 16KB and 1MB transfers
//  - multiple producer threads each transferring 1MB into one Recv consumer

#include <catch2/catch_all.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "clio_ctp/lightbeam/shm_mpsc_transport.h"

#if defined(__linux__)
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <fstream>
#include <functional>
#endif

using ctp::lbm::ShmMpscTransport;

namespace {

// Build a self-describing buffer: the first 4 bytes encode `idx`, the rest is a
// deterministic pattern derived from the byte index and idx. This lets the
// consumer verify a received message without knowing which producer sent it.
std::vector<char> MakePattern(size_t n, uint32_t idx) {
  std::vector<char> v(n);
  if (n >= 4) std::memcpy(v.data(), &idx, 4);
  for (size_t i = 4; i < n; ++i) {
    v[i] = static_cast<char>((i + idx) & 0xFF);
  }
  return v;
}

bool CheckPattern(const std::vector<char>& v, size_t n) {
  if (v.size() != n) return false;
  uint32_t idx = 0;
  if (n >= 4) std::memcpy(&idx, v.data(), 4);
  for (size_t i = 4; i < n; ++i) {
    if (static_cast<uint8_t>(v[i]) != static_cast<uint8_t>((i + idx) & 0xFF)) {
      return false;
    }
  }
  return true;
}

// Run one producer (its own connection) sending `size` bytes with pattern idx.
void RunProducer(const std::string& name, size_t size, uint32_t idx,
                 std::atomic<int>* ok) {
  std::vector<char> data = MakePattern(size, idx);
  ShmMpscTransport cli;
  if (!cli.ClientInit(name)) return;
  if (cli.SendBytes(data.data(), data.size()) == 0) ok->fetch_add(1);
  cli.Shutdown();
}

// Run one producer over a connection SHARED with other threads. SendBytes must
// serialize per connection so the messages don't interleave under one conn_id.
void RunProducerShared(ShmMpscTransport* cli, size_t size, uint32_t idx,
                       std::atomic<int>* ok) {
  std::vector<char> data = MakePattern(size, idx);
  if (cli->SendBytes(data.data(), data.size()) == 0) ok->fetch_add(1);
}

// Drain `count` complete messages from `srv`, asserting each decodes a distinct
// producer index in [0,count) and matches that producer's pattern.
void DrainAndVerify(ShmMpscTransport* srv, int count, size_t size) {
  std::vector<bool> seen(count, false);
  for (int i = 0; i < count; ++i) {
    std::vector<char> out;
    ctp::u64 conn = 0;
    REQUIRE(srv->RecvBytes(out, &conn, 0) == 0);
    REQUIRE(out.size() == size);
    uint32_t idx = 0;
    std::memcpy(&idx, out.data(), 4);
    REQUIRE(idx < static_cast<uint32_t>(count));
    REQUIRE(!seen[idx]);
    seen[idx] = true;
    REQUIRE(CheckPattern(out, size));
  }
}

// Like DrainAndVerify but each producer index carries its OWN message size
// (sizes[idx]). This is the shape the runtime response path actually produces:
// SerializeOut of a ReaddirTask yields a variable-length archive whose size
// depends on how many directory entries it holds, and many such responses race
// through one client's MPSC server. The consumer must size each message from
// its own header, not from the first message it happened to reassemble.
void DrainAndVerifyVariable(ShmMpscTransport* srv, int count,
                            const std::vector<size_t>& sizes) {
  std::vector<bool> seen(count, false);
  for (int i = 0; i < count; ++i) {
    std::vector<char> out;
    ctp::u64 conn = 0;
    REQUIRE(srv->RecvBytes(out, &conn, 0) == 0);
    uint32_t idx = 0;
    REQUIRE(out.size() >= 4);
    std::memcpy(&idx, out.data(), 4);
    REQUIRE(idx < static_cast<uint32_t>(count));
    REQUIRE(!seen[idx]);
    seen[idx] = true;
    // The crux: the delivered length must equal THIS producer's size, and the
    // bytes must be its pattern -- not truncated to some other message's size.
    REQUIRE(out.size() == sizes[idx]);
    REQUIRE(CheckPattern(out, sizes[idx]));
  }
}

// One producer over a SHARED connection, sending its own variable-size message.
void RunProducerSharedVariable(ShmMpscTransport* cli, size_t size, uint32_t idx,
                               std::atomic<int>* ok) {
  std::vector<char> data = MakePattern(size, idx);
  if (cli->SendBytes(data.data(), data.size()) == 0) ok->fetch_add(1);
}

}  // namespace

TEST_CASE("ShmMpsc - single thread 16KB", "[shm_mpsc][single]") {
  const std::string name = "clio-mpsc-utest-16k";
  const size_t kSize = 16 * 1024;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));

  std::atomic<int> ok{0};
  std::thread prod(RunProducer, name, kSize, 7u, &ok);

  std::vector<char> out;
  ctp::u64 conn = 0;
  REQUIRE(srv.RecvBytes(out, &conn, 0) == 0);
  REQUIRE(CheckPattern(out, kSize));

  prod.join();
  REQUIRE(ok.load() == 1);
  srv.Shutdown();
}

TEST_CASE("ShmMpsc - single thread 1MB", "[shm_mpsc][single][large]") {
  const std::string name = "clio-mpsc-utest-1m";
  const size_t kSize = 1024 * 1024;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));  // 1MB streamed through the default 128KB ring

  std::atomic<int> ok{0};
  std::thread prod(RunProducer, name, kSize, 42u, &ok);

  std::vector<char> out;
  ctp::u64 conn = 0;
  REQUIRE(srv.RecvBytes(out, &conn, 0) == 0);
  REQUIRE(CheckPattern(out, kSize));

  prod.join();
  REQUIRE(ok.load() == 1);
  srv.Shutdown();
}

// Concurrency stress, scenario A: many threads, each with its OWN SHM client,
// all sending into one server. Small ring (default 128KB) vs 512KB messages
// forces heavy wraparound and slot contention across independent connections.
TEST_CASE("ShmMpsc - concurrent per-thread clients", "[shm_mpsc][concurrent]") {
  const std::string name = "clio-mpsc-utest-conc-own";
  const int kProducers = 8;
  const size_t kSize = 512 * 1024;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));  // default 128KB ring

  std::atomic<int> ok{0};
  std::vector<std::thread> prods;
  prods.reserve(kProducers);
  for (int t = 0; t < kProducers; ++t) {
    prods.emplace_back(RunProducer, name, kSize, static_cast<uint32_t>(t), &ok);
  }

  DrainAndVerify(&srv, kProducers, kSize);

  for (auto& p : prods) p.join();
  REQUIRE(ok.load() == kProducers);
  srv.Shutdown();
}

// Concurrency stress, scenario B: many threads SHARING a single SHM client
// (mirrors IpcManager::GetOrCreateShmConn caching one conn per destination and
// many workers sending through it). All share one conn_id, so SendBytes must
// serialize each message; otherwise interleaved chunks corrupt the consumer's
// per-conn reassembly.
TEST_CASE("ShmMpsc - concurrent shared client", "[shm_mpsc][concurrent]") {
  const std::string name = "clio-mpsc-utest-conc-shared";
  const int kProducers = 8;
  const size_t kSize = 512 * 1024;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));  // default 128KB ring

  ShmMpscTransport cli;
  REQUIRE(cli.ClientInit(name));  // ONE client, shared by every producer thread

  std::atomic<int> ok{0};
  std::vector<std::thread> prods;
  prods.reserve(kProducers);
  for (int t = 0; t < kProducers; ++t) {
    prods.emplace_back(RunProducerShared, &cli, kSize, static_cast<uint32_t>(t),
                       &ok);
  }

  DrainAndVerify(&srv, kProducers, kSize);

  for (auto& p : prods) p.join();
  REQUIRE(ok.load() == kProducers);
  cli.Shutdown();
  srv.Shutdown();
}

TEST_CASE("ShmMpsc - multi producer 1MB", "[shm_mpsc][multi]") {
  const std::string name = "clio-mpsc-utest-multi";
  const int kProducers = 4;
  const size_t kSize = 1024 * 1024;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name, 256 * 1024));

  std::atomic<int> ok{0};
  std::vector<std::thread> prods;
  prods.reserve(kProducers);
  for (int t = 0; t < kProducers; ++t) {
    prods.emplace_back(RunProducer, name, kSize, static_cast<uint32_t>(t), &ok);
  }

  // The single consumer drains kProducers complete messages; each must decode a
  // distinct producer index and match that producer's pattern.
  std::vector<bool> seen(kProducers, false);
  for (int i = 0; i < kProducers; ++i) {
    std::vector<char> out;
    ctp::u64 conn = 0;
    REQUIRE(srv.RecvBytes(out, &conn, 0) == 0);
    REQUIRE(out.size() == kSize);
    uint32_t idx = 0;
    std::memcpy(&idx, out.data(), 4);
    REQUIRE(idx < static_cast<uint32_t>(kProducers));
    REQUIRE(!seen[idx]);
    seen[idx] = true;
    REQUIRE(CheckPattern(out, kSize));
  }

  for (auto& p : prods) p.join();
  REQUIRE(ok.load() == kProducers);
  srv.Shutdown();
}

// Regression for the CFS SHM Readdir corruption (issue #768 / PR #769):
// concurrent, VARIABLE-SIZE messages racing through one client's MPSC server.
// This mirrors many AsyncReaddir responses returning to a single waiting
// client thread, each SerializeOut'd to a different length. The consumer
// de-muxes by conn id and sizes the reassembly buffer from the first chunk it
// sees for that conn; if a second message for the same/short buffer interleaves
// it truncates -> the client's GlobalDeserialize reads past end of data.
//
// Distinct message SIZES per producer are what the earlier uniform-size
// "concurrent shared client" test could not exercise: with every buffer the
// same length, a mis-sized reassembly still happens to be the right length.
TEST_CASE("ShmMpsc - concurrent shared client, variable sizes",
          "[shm_mpsc][concurrent][regression]") {
  const std::string name = "clio-mpsc-utest-conc-var";
  const int kProducers = 16;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));

  ShmMpscTransport cli;
  REQUIRE(cli.ClientInit(name));  // ONE shared client, as the runtime caches

  // A spread of sizes straddling the 32KB chunk boundary: single-chunk small,
  // multi-chunk large, and non-multiples so the tail chunk is partial.
  std::vector<size_t> sizes(kProducers);
  for (int t = 0; t < kProducers; ++t) {
    sizes[t] = 1024 + static_cast<size_t>(t) * 37 * 1024 + (t * 111);
  }

  std::atomic<int> ok{0};
  std::vector<std::thread> prods;
  prods.reserve(kProducers);
  for (int t = 0; t < kProducers; ++t) {
    prods.emplace_back(RunProducerSharedVariable, &cli, sizes[t],
                       static_cast<uint32_t>(t), &ok);
  }

  DrainAndVerifyVariable(&srv, kProducers, sizes);

  for (auto& p : prods) p.join();
  REQUIRE(ok.load() == kProducers);
  cli.Shutdown();
  srv.Shutdown();
}

// Tighter variant: the SAME connection sends many back-to-back messages of
// alternating small/large size from one thread (serial, not raced), while a
// second thread on the same conn also sends. Exercises conn-id reuse across
// messages -- st.total must reset per message, never carry over.
TEST_CASE("ShmMpsc - repeated messages reuse conn id",
          "[shm_mpsc][regression]") {
  const std::string name = "clio-mpsc-utest-reuse";
  const int kMsgs = 32;
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));

  ShmMpscTransport cli;
  REQUIRE(cli.ClientInit(name));

  std::atomic<int> ok{0};
  // Alternating tiny (single-chunk) and large (multi-chunk) messages from one
  // thread, so consecutive messages under the same conn id differ in size.
  std::thread prod([&] {
    for (int i = 0; i < kMsgs; ++i) {
      size_t sz = (i % 2 == 0) ? 200 : (200u * 1024u + i);
      std::vector<char> data = MakePattern(sz, static_cast<uint32_t>(i));
      if (cli.SendBytes(data.data(), data.size()) == 0) ok.fetch_add(1);
    }
  });

  std::vector<bool> seen(kMsgs, false);
  for (int i = 0; i < kMsgs; ++i) {
    std::vector<char> out;
    ctp::u64 conn = 0;
    REQUIRE(srv.RecvBytes(out, &conn, 0) == 0);
    REQUIRE(out.size() >= 4);
    uint32_t idx = 0;
    std::memcpy(&idx, out.data(), 4);
    REQUIRE(idx < static_cast<uint32_t>(kMsgs));
    REQUIRE(!seen[idx]);
    seen[idx] = true;
    size_t expect = (idx % 2 == 0) ? 200 : (200u * 1024u + idx);
    REQUIRE(out.size() == expect);
    REQUIRE(CheckPattern(out, expect));
  }

  prod.join();
  REQUIRE(ok.load() == kMsgs);
  cli.Shutdown();
  srv.Shutdown();
}

TEST_CASE("ShmMpsc - high-level Send/Recv (metadata + bulk)", "[shm_mpsc][meta]") {
  const std::string name = "clio-mpsc-utest-meta";
  const std::string magic = "hello-mpsc-high-level-Send-Recv-payload-0123456789";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));

  std::atomic<int> ok{0};
  std::thread prod([&] {
    ShmMpscTransport cli;
    if (!cli.ClientInit(name)) return;
    // Expose `magic` as a private-memory BULK_XFER (alloc_id null => bytes are
    // copied into the message).
    ctp::ipc::FullPtr<char> ptr;
    ptr.ptr_ = const_cast<char*>(magic.data());
    ptr.shm_.alloc_id_ = ctp::ipc::AllocatorId::GetNull();
    ptr.shm_.off_ = reinterpret_cast<size_t>(magic.data());
    ctp::lbm::LbmMeta<> send_meta;
    send_meta.send.push_back(cli.Expose(ptr, magic.size(), BULK_XFER));
    if (cli.Send(send_meta) == 0) ok.fetch_add(1);
    cli.Shutdown();
  });

  ctp::lbm::LbmMeta<> recv_meta;
  ctp::lbm::ClientInfo info = srv.Recv(recv_meta);
  REQUIRE(info.rc == 0);
  REQUIRE(recv_meta.recv.size() == 1);
  REQUIRE(recv_meta.recv[0].size == magic.size());
  std::string got(recv_meta.recv[0].data.ptr_,
                  recv_meta.recv[0].data.ptr_ + recv_meta.recv[0].size);
  REQUIRE(got == magic);

  prod.join();
  REQUIRE(ok.load() == 1);
  srv.Shutdown();
}

#if defined(__linux__)
// Processes that end at a chosen point of a transfer (#1574). The consumer used
// to wait forever for a slot claimed by a process that died before it said who
// it was, and a runtime worker did that waiting.
namespace {

/** A forked child; killed and reaped at the end of the scope. */
struct Child {
  pid_t pid;
  /** Run `fn` in a child that never returns into the test framework. */
  explicit Child(const std::function<void()>& fn) : pid(fork()) {
    if (pid == 0) {
      fn();
      _exit(0);
    }
  }
  ~Child() {
    Kill();
    waitpid(pid, nullptr, 0);
  }
  void Kill() const { kill(pid, SIGKILL); }
  /** Wait until it has ended, leaving it a zombie as a busy parent would. */
  void AwaitZombie() const {
    siginfo_t si;
    waitid(P_PID, static_cast<id_t>(pid), &si, WEXITED | WNOWAIT);
  }
};

/** Milliseconds `fn` takes. */
double MsOf(const std::function<void()>& fn) {
  const auto t0 = std::chrono::steady_clock::now();
  fn();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

/** Attach to `name`, retrying while the server is still creating it. */
bool Attach(ShmMpscTransport* t, const std::string& name) {
  for (int i = 0; i < 200; ++i) {
    if (t->ClientInit(name)) return true;
    usleep(10000);
  }
  return false;
}

/**
 * After a client died in the ring: every non-blocking receive must return at
 * once, and a message another client sends now must arrive promptly and whole.
 */
void RequireRingServesOthers(ShmMpscTransport* srv, const std::string& name,
                             size_t size) {
  std::atomic<int> ok{0};
  std::thread prod(RunProducer, name, size, 9u, &ok);
  std::vector<char> out;
  double worst = 0;
  int rc = -EAGAIN;
  const double total = MsOf([&] {
    for (int i = 0; i < 200000 && rc != 0; ++i) {
      worst = std::max(worst, MsOf([&] {
        rc = srv->RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT);
      }));
      usleep(50);
    }
  });
  INFO("arrived after " << total << " ms, longest receive " << worst << " ms");
  REQUIRE(rc == 0);
  prod.join();
  REQUIRE(ok.load() == 1);
  REQUIRE(CheckPattern(out, size));
  REQUIRE(total < 2000);
  REQUIRE(worst < 500);
  // Nothing of the dead client is left to keep the drainer awake.
  REQUIRE(srv->RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT) == -EAGAIN);
  REQUIRE(srv->IsEmpty());
}

/**
 * Fill and publish the claimed transfer `id` with `msg`, as the first chunk of
 * a message of `total` bytes (0: the chunk is the whole message).
 */
void PublishChunk(ShmMpscTransport* cli, ctp::u64 id,
                  const std::vector<char>& msg, size_t total = 0) {
  const size_t pos = (id % cli->num_slots_) * ctp::lbm::kShmMpscChunkSize;
  std::memcpy(cli->ring_ + pos, msg.data(), msg.size());
  auto& slot = cli->hdr_->xfers_[id % ctp::lbm::kShmMpscMaxXfers];
  slot.conn_id_ = cli->conn_id_;
  slot.xfer_off_ = static_cast<ctp::u32>(pos);
  slot.xfer_size_ = static_cast<ctp::u32>(msg.size());
  slot.rem_size_ = static_cast<ctp::u32>(total == 0 ? msg.size() : total);
  slot.rem_off_ = 0;
  slot.ready_.store(true);
}

/** Use every slot of the ring once, from this process, which stays alive. */
void UseEverySlot(ShmMpscTransport* srv, const std::string& name) {
  ShmMpscTransport cli;
  REQUIRE(cli.ClientInit(name));
  const std::vector<char> msg = MakePattern(64, 1);
  std::vector<char> out;
  for (size_t i = 0; i < ctp::lbm::kShmMpscMaxXfers; ++i) {
    REQUIRE(cli.SendBytes(msg.data(), msg.size()) == 0);
    REQUIRE(srv->RecvBytes(out, nullptr) == 0);
  }
}

/** Kill the stuck producer `c`; one whole message then frees the reader. */
void FreeReader(const Child& c, const std::string& name) {
  c.Kill();
  c.AwaitZombie();
  std::atomic<int> ok{0};
  RunProducer(name, 100, 9u, &ok);
}

}  // namespace

TEST_CASE("ShmMpsc - client killed right after its claim", "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-kill-claim";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  SECTION("in a slot nobody used before") {}
  SECTION("in a slot last used by a live process") { UseEverySlot(&srv, name); }
  Child c([&] {
    ShmMpscTransport cli;
    ctp::u64 id = 0;
    if (cli.ClientInit(name) && cli.ClaimSlot(id)) raise(SIGKILL);
  });
  c.AwaitZombie();
  REQUIRE(!srv.IsEmpty());
  RequireRingServesOthers(&srv, name, 100);
}

TEST_CASE("ShmMpsc - client killed before its claim shows in the tail",
          "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-kill-tail";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  Child c([&] {
    ShmMpscTransport cli;
    if (!cli.ClientInit(name)) return;
    cli.hdr_->xfers_[0].owner_.store((1ull << 32) |
                                     static_cast<ctp::u64>(getpid()));
    raise(SIGKILL);
  });
  c.AwaitZombie();
  RequireRingServesOthers(&srv, name, 100);
}

TEST_CASE("ShmMpsc - client killed after the copy", "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-kill-copy";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  Child c([&] {
    ShmMpscTransport cli;
    ctp::u64 id = 0;
    if (!cli.ClientInit(name) || !cli.ClaimSlot(id)) return;
    std::memset(cli.ring_, 1, 100);
    raise(SIGKILL);
  });
  c.AwaitZombie();
  RequireRingServesOthers(&srv, name, 100);
}

TEST_CASE("ShmMpsc - clients killed while waiting on a full ring",
          "[shm_mpsc][kill]") {
  // 4 MB through a 1 MB ring nobody drains: each child stops between two chunks
  // of its message, waiting for room.
  const std::string name = "clio-mpsc-utest-kill-full";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  auto send = [&] {
    std::vector<char> big = MakePattern(4 << 20, 3);
    ShmMpscTransport cli;
    if (cli.ClientInit(name)) cli.SendBytes(big.data(), big.size());
  };
  Child a(send), b(send);
  while (srv.hdr_->xfer_id_tail_.load() < srv.max_inflight_) usleep(1000);
  usleep(100000);
  a.Kill();
  b.Kill();
  a.AwaitZombie();
  b.AwaitZombie();
  SECTION("a short message next") { RequireRingServesOthers(&srv, name, 100); }
  SECTION("a long one next") {
    RequireRingServesOthers(&srv, name, 2 << 20);
  }
}

TEST_CASE("ShmMpsc - a slow client's message is never skipped",
          "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-slow";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  UseEverySlot(&srv, name);
  Child c([&] {
    ShmMpscTransport cli;
    ctp::u64 id = 0;
    if (!cli.ClientInit(name) || !cli.ClaimSlot(id)) return;
    usleep(1500000);  // longer than the 1 s after which it used to be skipped
    const std::vector<char> msg = MakePattern(100, 5);
    PublishChunk(&cli, id, msg);
  });
  while (srv.IsEmpty()) usleep(1000);
  std::vector<char> out;
  double worst = 0;
  int rc = -EAGAIN;
  for (int i = 0; i < 100000 && rc != 0; ++i) {
    worst = std::max(worst, MsOf([&] {
      rc = srv.RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT);
    }));
    usleep(50);
  }
  REQUIRE(rc == 0);
  REQUIRE(CheckPattern(out, 100));
  REQUIRE(worst < 500);  // it did not wait for the slow client
}

TEST_CASE("ShmMpsc - a client stopped after its claim", "[shm_mpsc][kill]") {
  // A live client is never given up, however long it is stopped: its slot is
  // not handed on, so it can't write into somebody else's when it goes on.
  const std::string name = "clio-mpsc-utest-stopped";
  bool in_tail = true;
  SECTION("before the claim shows in the tail") { in_tail = false; }
  SECTION("before it publishes") {}
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  Child c([&] {
    ShmMpscTransport cli;
    ctp::u64 id = 0;
    if (!cli.ClientInit(name)) return;
    if (in_tail) {
      if (!cli.ClaimSlot(id)) return;
    } else {
      cli.hdr_->xfers_[0].owner_.store((1ull << 32) |
                                       static_cast<ctp::u64>(getpid()));
    }
    raise(SIGSTOP);
    if (!in_tail) {  // too late: the next client moved the tail for it
      ctp::u64 tail = id;
      cli.hdr_->xfer_id_tail_.compare_exchange_strong(tail, id + 1);
    }
    PublishChunk(&cli, id, MakePattern(100, 0));
  });
  int status = 0;
  REQUIRE(waitpid(c.pid, &status, WUNTRACED) == c.pid);
  REQUIRE(WIFSTOPPED(status));
  std::atomic<int> ok{0};
  for (uint32_t i = 1; i < 20; ++i) RunProducer(name, 100, i, &ok);
  REQUIRE(ok.load() == 19);
  std::vector<char> out;
  const double waited = MsOf([&] {
    // Past many checks of its owner, until it is reported.
    for (int i = 0; i < 2500 || (!srv.stall_.reported && i < 20000); ++i) {
      REQUIRE(srv.RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT) ==
              -EAGAIN);
      usleep(1000);
    }
  });
  REQUIRE(waited > ctp::lbm::kShmMpscReportUs / 1000);
  REQUIRE(srv.stall_.reported);
  REQUIRE(srv.hdr_->xfer_id_head_.load() == 0);  // nothing was skipped
  kill(c.pid, SIGCONT);
  DrainAndVerify(&srv, 20, 100);
  REQUIRE(srv.IsEmpty());
}

TEST_CASE("ShmMpsc - a client stopped again and again while it sends",
          "[shm_mpsc][kill]") {
  // Stops land anywhere in a send, also just before the claim, where the other
  // client takes the slot meanwhile and the stopped one must notice.
  const std::string name = "clio-mpsc-utest-stops";
  constexpr uint32_t kMsgs = 20000;
  const auto size_of = [](uint32_t i) { return 8 + (i * 7919u) % 40000u; };
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  const auto send_all = [&](uint32_t who) {
    ShmMpscTransport cli;
    if (!cli.ClientInit(name)) return;
    for (uint32_t i = 0; i < kMsgs; ++i) {
      const std::vector<char> msg = MakePattern(size_of(i), who * kMsgs + i);
      if (cli.SendBytes(msg.data(), msg.size()) != 0) return;
    }
    pause();
  };
  Child stopped([&] { send_all(0); });
  Child other([&] { send_all(1); });
  std::atomic<bool> done{false};
  std::atomic<int> stops{0};
  std::thread stopper([&] {
    for (int i = 0; !done.load(); ++i) {
      kill(stopped.pid, SIGSTOP);
      // Now and then for longer than the owner checks are apart.
      usleep(i % 300 == 50 ? 1200000 : 200 + (i * 37) % 900);
      kill(stopped.pid, SIGCONT);
      usleep(100 + (i * 61) % 700);
      ++stops;
    }
  });
  uint32_t next[2] = {0, 0};
  bool intact = true;
  std::vector<char> out;
  const auto t0 = std::chrono::steady_clock::now();
  while (intact && next[0] + next[1] < 2 * kMsgs &&
         std::chrono::steady_clock::now() - t0 < std::chrono::seconds(120)) {
    if (srv.RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT) != 0) continue;
    uint32_t idx = 0;
    std::memcpy(&idx, out.data(), 4);
    const uint32_t who = idx / kMsgs;
    intact = who < 2 && idx % kMsgs == next[who] &&
             CheckPattern(out, size_of(next[who]));
    if (intact) ++next[who];
  }
  done.store(true);
  stopper.join();
  INFO("client 0: " << next[0] << ", client 1: " << next[1] << " messages, "
                    << stops.load() << " stops");
  REQUIRE(intact);
  REQUIRE(next[0] == kMsgs);
  REQUIRE(next[1] == kMsgs);
  REQUIRE(stops.load() > 50);
  REQUIRE(srv.IsEmpty());
}

TEST_CASE("ShmMpsc - StopConsumer ends a receive in mid-message",
          "[shm_mpsc][kill]") {
  // The producer is alive but never finishes, so only the stop can end it.
  const std::string name = "clio-mpsc-utest-stop";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  Child c([&] {
    ShmMpscTransport cli;
    ctp::u64 id = 0;
    if (cli.ClientInit(name) && cli.ClaimSlot(id)) pause();
  });
  while (srv.IsEmpty()) usleep(1000);
  std::atomic<int> rc{1};
  std::vector<char> out;
  std::thread reader([&] { rc = srv.RecvBytes(out, nullptr); });
  usleep(100000);
  REQUIRE(rc.load() == 1);  // it waits for the rest
  srv.StopConsumer();
  for (int i = 0; i < 1000 && rc.load() == 1; ++i) usleep(1000);
  const bool stopped = rc.load() == -EAGAIN;
  if (!stopped) {  // let the thread go, so that the failure is reported
    FreeReader(c, name);
  }
  reader.join();
  REQUIRE(stopped);
}

TEST_CASE("ShmMpsc - a new ring forgets the old one's half message",
          "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-reinit";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  const std::vector<char> msg = MakePattern(100, 7);
  std::vector<char> out;
  {
    Child c([&] {
      ShmMpscTransport cli;
      ctp::u64 id = 0;
      if (!cli.ClientInit(name) || !cli.ClaimSlot(id)) return;
      PublishChunk(&cli, id, msg, 200);
      pause();
    });
    while (srv.IsEmpty()) usleep(1000);
    while (srv.recv_conns_.empty()) {
      REQUIRE(srv.RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT) ==
              -EAGAIN);
    }
  }
  srv.Shutdown();
  REQUIRE(srv.ServerInit(name));
  // The first connection id again, as the old producer had.
  ShmMpscTransport cli;
  REQUIRE(cli.ClientInit(name));
  REQUIRE(cli.SendBytes(msg.data(), msg.size()) == 0);
  REQUIRE(srv.RecvBytes(out, nullptr, ctp::lbm::SHM_MPSC_DONTWAIT) == 0);
  REQUIRE(CheckPattern(out, 100));
}

TEST_CASE("ShmMpsc - the consumer killed under a waiting producer",
          "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-kill-consumer";
  Child c([&] {
    ShmMpscTransport srv;
    if (srv.ServerInit(name)) pause();
  });
  ShmMpscTransport cli;
  REQUIRE(Attach(&cli, name));
  c.Kill();
  c.AwaitZombie();
  const std::vector<char> big = MakePattern(4 << 20, 3);
  int rc = 0;
  const double ms = MsOf([&] { rc = cli.SendBytes(big.data(), big.size()); });
  REQUIRE(rc == -EPIPE);
  REQUIRE(ms < 1000);
}

TEST_CASE("SystemInfo - IsProcessGone", "[shm_mpsc][kill]") {
  REQUIRE(!ctp::SystemInfo::IsProcessGone(getpid()));
  REQUIRE(!ctp::SystemInfo::IsProcessGone(getpid(),
                                          ctp::SystemInfo::GetBootTicks()));
  // This process started after tick 1, so whoever had the pid then is gone.
  REQUIRE(ctp::SystemInfo::IsProcessGone(getpid(), 1));
  Child c([] {});
  c.AwaitZombie();
  // Why IsProcessAlive is not enough:
  REQUIRE(ctp::SystemInfo::IsProcessAlive(c.pid));
  REQUIRE(ctp::SystemInfo::IsProcessGone(c.pid));
}

TEST_CASE("ShmMpsc - a client whose main thread ended still sends",
          "[shm_mpsc][kill]") {
  const std::string name = "clio-mpsc-utest-main-exit";
  ShmMpscTransport srv;
  REQUIRE(srv.ServerInit(name));
  Child c([&] {
    std::thread([name] {
      ShmMpscTransport cli;
      ctp::u64 id = 0;
      if (!cli.ClientInit(name) || !cli.ClaimSlot(id)) _exit(1);
      usleep(500000);  // the server looks at this claim several times
      const std::vector<char> msg = MakePattern(100, 5);
      PublishChunk(&cli, id, msg);
      for (int i = 0; i < 3; ++i) cli.SendBytes(msg.data(), msg.size());
      pause();
    }).detach();
    // What pthread_exit ends in, without unwinding into the test framework.
    syscall(SYS_exit, 0);
  });
  while (srv.IsEmpty()) usleep(1000);
  // /proc reports the main thread's state, a zombie's, for the whole process.
  std::string stat;
  for (int i = 0; i < 100 && stat.find(") Z ") == std::string::npos; ++i) {
    usleep(1000);
    std::getline(std::ifstream("/proc/" + std::to_string(c.pid) + "/stat"),
                 stat);
  }
  REQUIRE(stat.find(") Z ") != std::string::npos);
  REQUIRE(!ctp::SystemInfo::IsProcessGone(c.pid));
  for (int i = 0; i < 4; ++i) {
    std::vector<char> out;
    REQUIRE(srv.RecvBytes(out, nullptr) == 0);
    REQUIRE(CheckPattern(out, 100));
  }
  c.Kill();
  c.AwaitZombie();
  REQUIRE(ctp::SystemInfo::IsProcessGone(c.pid));
}
#endif  // __linux__
