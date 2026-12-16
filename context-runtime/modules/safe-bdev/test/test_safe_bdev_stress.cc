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
 * safe_bdev stress: an array that starts on ONE file bdev and is grown to
 * two and then four data members (file bdevs standing in for disks of one
 * type), with members unplugged -- singly and two at once, data and parity
 * -- and recovered onto fresh bdevs. Every byte ever written is verified
 * after every membership change. A second case keeps I/O running on several
 * threads while the membership changes underneath it.
 *
 * Backing files go under $CLIO_SAFE_STRESS_DIR (default: the temp dir).
 */

#include "safe_bdev_stress_util.h"

using namespace sbstress;
using namespace std::chrono_literals;


TEST_CASE("safe_bdev_stress_grow_unplug_recover", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_grow", 90000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d0, d1, d2, d3, p0, p1;

  // One disk, then a mirror (parity) of it.
  REQUIRE(a.NewDisk(&d0));
  REQUIRE(a.Create(d0, /*max_failures=*/2) == 0);
  WriteMany(a, &seed, 20);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("1 data + 1 parity") == 0);

  // Upgrade to two data disks.
  REQUIRE(a.NewDisk(&d1));
  REQUIRE(a.Add(d1, false) == 0);
  WriteMany(a, &seed, 30);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("2 data") == 0);

  // Unplug the original disk; everything must still read (degraded), then
  // rebuild it onto a new disk.
  REQUIRE(a.Unplug(d0) == 0);
  REQUIRE(a.VerifyAll("2 data, d0 unplugged") == 0);
  Disk d0b;
  REQUIRE(a.NewDisk(&d0b));
  REQUIRE(a.Recover(d0, d0b) == 0);
  REQUIRE(a.VerifyAll("d0 recovered") == 0);

  // Upgrade to four data disks and a second parity disk.
  REQUIRE(a.NewDisk(&d2));
  REQUIRE(a.Add(d2, false) == 0);
  REQUIRE(a.NewDisk(&d3));
  REQUIRE(a.Add(d3, false) == 0);
  REQUIRE(a.NewDisk(&p1));
  REQUIRE(a.Add(p1, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("4 data + 2 parity") == 0);

  // Two disks unplugged at once (the array's full failure budget).
  REQUIRE(a.Unplug(d1) == 0);
  REQUIRE(a.Unplug(d3) == 0);
  REQUIRE(a.VerifyAll("d1 + d3 unplugged") == 0);
  Disk d1b, d3b;
  REQUIRE(a.NewDisk(&d1b));
  REQUIRE(a.NewDisk(&d3b));
  REQUIRE(a.Recover(d1, d1b) == 0);
  REQUIRE(a.Recover(d3, d3b) == 0);
  REQUIRE(a.VerifyAll("d1 + d3 recovered") == 0);

  // A parity disk fails, and a data disk with it.
  REQUIRE(a.Unplug(p0) == 0);
  REQUIRE(a.Unplug(d2) == 0);
  REQUIRE(a.VerifyAll("p0 + d2 unplugged") == 0);
  Disk p0b, d2b;
  REQUIRE(a.NewDisk(&p0b));
  REQUIRE(a.NewDisk(&d2b));
  REQUIRE(a.Recover(d2, d2b) == 0);
  REQUIRE(a.Recover(p0, p0b) == 0);
  WriteMany(a, &seed, 20);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("final") == 0);
}

/**
 * Lose one data disk and the FIRST parity disk, so every degraded read
 * depends on the second parity alone.
 * @param a array with >= 2 data disks and 2 parity disks, parity current
 * @param data a data disk to unplug
 * @param p0 the first parity disk
 * @return blocks that read wrong or failed
 */
size_t VerifyOnSecondParity(Array &a, const Disk &data, const Disk &p0) {
  REQUIRE(a.Unplug(data) == 0);
  REQUIRE(a.Unplug(p0) == 0);
  return a.VerifyAll("data + p0 unplugged (second parity only)");
}

TEST_CASE("safe_bdev_stress_second_parity_static", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_p2s",
          92000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d[4], p0, p1;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 2) == 0);
  for (int i = 1; i < 4; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  REQUIRE(a.NewDisk(&p1));
  REQUIRE(a.Add(p1, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(VerifyOnSecondParity(a, d[1], p0) == 0);
}

TEST_CASE("safe_bdev_stress_second_parity_grown", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_p2g",
          93000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d[4], p0, p1;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 2) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  WriteMany(a, &seed, 20);
  REQUIRE(a.BuildParity() == 0);
  for (int i = 1; i < 4; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p1));
  REQUIRE(a.Add(p1, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(VerifyOnSecondParity(a, d[1], p0) == 0);
}

TEST_CASE("safe_bdev_stress_two_data_lost", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_2d",
          94000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d[4], p0, p1;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 2) == 0);
  for (int i = 1; i < 4; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  REQUIRE(a.NewDisk(&p1));
  REQUIRE(a.Add(p1, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.Unplug(d[1]) == 0);
  REQUIRE(a.Unplug(d[3]) == 0);
  REQUIRE(a.VerifyAll("two data disks lost") == 0);
}

TEST_CASE("safe_bdev_stress_restart_after_growth", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_rst",
          96000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d[4], p0, p1;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 2) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  WriteMany(a, &seed, 20);
  for (int i = 1; i < 4; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p1));
  REQUIRE(a.Add(p1, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  // One disk replaced, another left unplugged when the array stops.
  REQUIRE(a.Unplug(d[1]) == 0);
  Disk d1b;
  REQUIRE(a.NewDisk(&d1b));
  REQUIRE(a.Recover(d[1], d1b) == 0);
  REQUIRE(a.Unplug(d[2]) == 0);
  REQUIRE(a.VerifyAll("before restart") == 0);

  REQUIRE(a.Restart() == 0);
  REQUIRE(a.VerifyAll("after restart (d2 still out)") == 0);
  Disk d2b;
  REQUIRE(a.NewDisk(&d2b));
  REQUIRE(a.Recover(d[2], d2b) == 0);
  WriteMany(a, &seed, 20);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("after restart + recovery") == 0);
}

TEST_CASE("safe_bdev_stress_overwrite_while_degraded", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_ovw",
          97000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  clio::run::u32 seed = 1;
  Disk d[4], p0;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 1) == 0);
  for (int i = 1; i < 4; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  WriteMany(a, &seed, 40);
  REQUIRE(a.BuildParity() == 0);
  // A disk dies; the pages on it are rewritten while it is gone. The new
  // bytes must live in the parity (nothing else holds them).
  REQUIRE(a.Unplug(d[1]) == 0);
  REQUIRE(a.OverwriteAll(5000) == 0);
  REQUIRE(a.VerifyAll("overwritten while d1 down") == 0);
  Disk d1b;
  REQUIRE(a.NewDisk(&d1b));
  REQUIRE(a.Recover(d[1], d1b) == 0);
  REQUIRE(a.VerifyAll("d1 recovered after overwrites") == 0);
}

TEST_CASE("safe_bdev_stress_io_during_membership", "[safe_bdev][stress]") {
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_live",
          91000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk d0, p0;
  REQUIRE(a.NewDisk(&d0));
  REQUIRE(a.Create(d0, 1) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);

  // Writers keep adding blocks; readers keep checking what is recorded.
  std::atomic<bool> stop{false};
  std::atomic<clio::run::u32> seed{1000};
  std::atomic<size_t> write_fail{0};
  std::vector<std::thread> io;
  for (int t = 0; t < 4; ++t) {
    io.emplace_back([&] {
      while (!stop.load()) {
        if (a.Written() >= kLiveCap) {
          std::this_thread::sleep_for(5ms);
          continue;
        }
        if (!a.WriteOne(seed.fetch_add(1))) {
          ++write_fail;  // full until the next disk arrives: back off
          std::this_thread::sleep_for(20ms);
        }
      }
    });
  }
  // Membership churn under load: grow 1 -> 2 -> 4 data disks, with parity
  // brought current before each unplug (the array's recovery precondition).
  std::vector<Disk> data{d0};
  for (int k = 1; k < 4; ++k) {
    std::this_thread::sleep_for(300ms);
    Disk d;
    REQUIRE(a.NewDisk(&d));
    REQUIRE(a.Add(d, false) == 0);
    data.push_back(d);
  }
  for (int round = 0; round < 3; ++round) {
    std::this_thread::sleep_for(300ms);
    stop.store(true);  // quiesce writers so every slot gets parity
    for (auto &th : io) th.join();
    io.clear();
    REQUIRE(a.BuildParity() == 0);
    const Disk victim = data[(round + 1) % data.size()];
    REQUIRE(a.Unplug(victim) == 0);
    stop.store(false);
    for (int t = 0; t < 4; ++t) {
      io.emplace_back([&] {
        while (!stop.load()) {
          if (a.Written() < kLiveCap && !a.WriteOne(seed.fetch_add(1))) {
            ++write_fail;
          }
          std::this_thread::sleep_for(2ms);
        }
      });
    }
    Disk fresh;
    REQUIRE(a.NewDisk(&fresh));
    REQUIRE(a.Recover(victim, fresh) == 0);
    data[(round + 1) % data.size()] = fresh;
  }
  stop.store(true);
  for (auto &th : io) th.join();
  REQUIRE(a.BuildParity() == 0);
  HLOG(kInfo, "safe_bdev stress live: {} writes recorded, {} refused",
       a.Written(), write_fail.load());
  REQUIRE(a.VerifyAll("after live churn") == 0);
}

/**
 * One allocator-only client loop: allocate a single chunk or a packed
 * sub-chunk piece and free it again at once, until told to stop.
 * @param safe the array
 * @param stop set when the loop should end
 * @param rng_seed seed for the size choice
 * @param allocs receives allocations that succeeded
 * @param bad receives frees the array refused (a block it never handed out,
 *        or on a member it no longer has)
 */
void AllocFreeLoop(sb::Client &safe, const std::atomic<bool> &stop,
                   clio::run::u32 rng_seed, std::atomic<size_t> &allocs,
                   std::atomic<size_t> &bad) {
  clio::run::u32 x = rng_seed;
  while (!stop.load()) {
    x = x * 1103515245u + 12345u;
    // Below a chunk: AllocatePacked; one chunk: the round-robin path. Both
    // pick a slot with MemberAlloc::PickSpread.
    const clio::run::u64 len = (x >> 16) % 2 == 0 ? 4096 : 65536;
    auto a = safe.AsyncAllocateBlocks(clio::run::PoolQuery::Dynamic(), len);
    a.Wait();
    if (a->GetReturnCode() != 0 || a->blocks_.empty()) continue;
    ++allocs;
    auto f = safe.AsyncFreeBlocks(clio::run::PoolQuery::Dynamic(), a->blocks_);
    f.Wait();
    if (f->GetReturnCode() != 0) ++bad;
  }
}

TEST_CASE("safe_bdev_stress_add_during_allocations", "[safe_bdev][stress]") {
  // CI ASan (dev, 2026-12-11): SEGV in std::_Rb_tree_decrement under
  // MemberAlloc::PickSpread, from AllocateBlocks, while
  // safe_bdev_stress_io_during_membership added data disks under load.
  // AddBdev seated the new column in data_members_ before its MemberAlloc
  // existed in data_alloc_ (and outside alloc_mu_), so an allocation on
  // another worker walked an unconstructed std::set. Allocate and free as
  // fast as possible from several clients while data disks keep arriving.
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_addalloc",
          98000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk d0, p0;
  REQUIRE(a.NewDisk(&d0));
  REQUIRE(a.Create(d0, 1) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  std::atomic<bool> stop{false};
  std::atomic<size_t> allocs{0};
  std::atomic<size_t> bad{0};
  std::vector<std::thread> clients;
  for (clio::run::u32 t = 0; t < 8; ++t) {
    clients.emplace_back([&, t] {
      AllocFreeLoop(a.safe(), stop, 77u + t, allocs, bad);
    });
  }
  for (int k = 0; k < 24; ++k) {
    Disk d;
    REQUIRE(a.NewDisk(&d));
    REQUIRE(a.Add(d, false) == 0);
    std::this_thread::sleep_for(10ms);
  }
  stop.store(true);
  for (auto &th : clients) th.join();
  HLOG(kInfo, "safe_bdev stress add-during-allocations: {} allocations, {} "
       "refused frees", allocs.load(), bad.load());
  REQUIRE(allocs.load() > 0);
  REQUIRE(bad.load() == 0);
}

TEST_CASE("safe_bdev_stress_write_lands_during_rebuild",
          "[safe_bdev][stress]") {
  // #1432: a write that took its rebuild note before a redo pass swapped the
  // redo set, but its stripe locks only after that pass rebuilt the stripe,
  // landed degraded (in parity only) and was never redone: the rebuilt
  // member kept the stripe's old bytes and served them once active. The
  // test delay holds one overwrite between its intent and its stripe locks
  // for longer than the whole rebuild's first pass takes.
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_wlr",
          99000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk d0, d1, p0;
  REQUIRE(a.NewDisk(&d0));
  REQUIRE(a.Create(d0, 1) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  REQUIRE(a.NewDisk(&d1));
  REQUIRE(a.Add(d1, false) == 0);
  for (clio::run::u32 i = 0; i < 40; ++i) REQUIRE(a.WriteOne(5000u + i));
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.Unplug(d1) == 0);
  Disk fresh;
  REQUIRE(a.NewDisk(&fresh));
  // Overwrite every block while the rebuild runs, each held back by the
  // test delay: whichever rebuild pass they straddle, they land on stripes
  // the rebuild already passed.
  ctp::SystemInfo::Setenv("CLIO_SAFE_BDEV_TEST_PRELOCK_DELAY_MS", "1500", 1);
  std::atomic<size_t> refused{0};
  std::vector<std::thread> writers;
  for (size_t i = 0; i < 40; ++i) {
    writers.emplace_back([&, i] {
      if (!a.OverwriteOne(i, 9000u + static_cast<clio::run::u32>(i))) {
        ++refused;
      }
    });
  }
  std::this_thread::sleep_for(100ms);  // every overwrite is in its delay
  const clio::run::u32 rc = a.Recover(d1, fresh);
  for (auto &th : writers) th.join();
  ctp::SystemInfo::Unsetenv("CLIO_SAFE_BDEV_TEST_PRELOCK_DELAY_MS");
  REQUIRE(rc == 0);
  REQUIRE(refused.load() == 0);
  REQUIRE(a.VerifyAll("after writes that straddled a rebuild") == 0);
}

/**
 * Background I/O for the membership-change cases: writers append new
 * blocks (up to kLiveCap) and one reader re-verifies every recorded block
 * in a loop. Blocks are recorded only once acked and never rewritten here,
 * so any mismatch the reader sees is a wrong read.
 */
class BackgroundIo {
 public:
  /**
   * Start the I/O.
   * @param a the array
   * @param seed_base first pattern seed
   * @param writers writer threads
   */
  BackgroundIo(Array &a, clio::run::u32 seed_base, int writers)
      : a_(a), seed_(seed_base) {
    for (int t = 0; t < writers; ++t) {
      threads_.emplace_back([this] {
        while (!stop_.load()) {
          if (a_.Written() >= kLiveCap || !a_.WriteOne(seed_.fetch_add(1))) {
            std::this_thread::sleep_for(5ms);
          }
        }
      });
    }
    threads_.emplace_back([this] {
      while (!stop_.load()) {
        bad_reads_ += a_.VerifyAll("background reader");
        std::this_thread::sleep_for(20ms);
      }
    });
  }
  BackgroundIo(const BackgroundIo &) = delete;
  BackgroundIo &operator=(const BackgroundIo &) = delete;
  ~BackgroundIo() { Stop(); }

  /** Stop and join every thread. @return wrong reads the reader saw. */
  size_t Stop() {
    stop_.store(true);
    for (auto &th : threads_) th.join();
    threads_.clear();
    return bad_reads_.load();
  }

 private:
  Array &a_;
  std::atomic<clio::run::u32> seed_;
  std::atomic<bool> stop_{false};
  std::atomic<size_t> bad_reads_{0};
  std::vector<std::thread> threads_;
};

TEST_CASE("safe_bdev_stress_concurrent_add", "[safe_bdev][stress]") {
  // #1537: AddDataMember picked its column (data_members_.size()) and used
  // data_clients_.back() across the superblock co_awaits, so two AddBdevs
  // at once could seat the same column index and stamp each other's disk.
  // Add many data disks at once under I/O, then restart the array from its
  // logs (members come back by column index) and verify everything.
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_cadd",
          100000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk d0, p0;
  REQUIRE(a.NewDisk(&d0));
  REQUIRE(a.Create(d0, 1) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  std::vector<Disk> fresh(6);
  for (auto &d : fresh) REQUIRE(a.NewDisk(&d));
  BackgroundIo io(a, 20000, 3);
  std::atomic<size_t> add_fail{0};
  std::vector<std::thread> adders;
  for (const Disk &d : fresh) {
    adders.emplace_back([&a, &add_fail, d] {
      if (a.Add(d, false) != 0) ++add_fail;
    });
  }
  for (auto &th : adders) th.join();
  std::this_thread::sleep_for(300ms);
  const size_t bad_reads = io.Stop();
  REQUIRE(add_fail.load() == 0);
  REQUIRE(bad_reads == 0);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("after concurrent adds") == 0);
  REQUIRE(a.Restart() == 0);
  REQUIRE(a.VerifyAll("after concurrent adds + restart") == 0);
}

TEST_CASE("safe_bdev_stress_recover_during_io", "[safe_bdev][stress]") {
  // #1537: RecoverBdev swapped the member's client with no lock while I/O
  // tasks read it, and could interleave with another membership change.
  // Rebuild members one after another while writers and a reader run, with
  // a concurrent AddBdev racing each rebuild.
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_rio",
          101000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk p0;
  std::vector<Disk> data(3);
  REQUIRE(a.NewDisk(&data[0]));
  REQUIRE(a.Create(data[0], 1) == 0);
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  for (size_t i = 1; i < data.size(); ++i) {
    REQUIRE(a.NewDisk(&data[i]));
    REQUIRE(a.Add(data[i], false) == 0);
  }
  for (clio::run::u32 i = 0; i < 30; ++i) REQUIRE(a.WriteOne(30000u + i));
  size_t bad_reads = 0;
  for (int round = 0; round < 3; ++round) {
    const size_t v = 1 + static_cast<size_t>(round) % (data.size() - 1);
    REQUIRE(a.BuildParity() == 0);
    REQUIRE(a.Unplug(data[v]) == 0);
    Disk repl, extra;
    REQUIRE(a.NewDisk(&repl));
    REQUIRE(a.NewDisk(&extra));
    BackgroundIo io(a, 40000u + static_cast<clio::run::u32>(round) * 1000u, 3);
    std::atomic<clio::run::u32> add_rc{0};
    std::thread adder([&a, &add_rc, extra] { add_rc = a.Add(extra, false); });
    REQUIRE(a.Recover(data[v], repl) == 0);
    adder.join();
    bad_reads += io.Stop();
    REQUIRE(add_rc.load() == 0);
    data[v] = repl;
    data.push_back(extra);
  }
  REQUIRE(bad_reads == 0);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.VerifyAll("after rebuilds during I/O") == 0);
}

TEST_CASE("safe_bdev_stress_parity_add_during_io", "[safe_bdev][stress]") {
  // #1537: the parity AddBdev path pushed parity_members_ and raised
  // parity_level_ with no lock while encoders on other workers walked them.
  // Add the second parity row under I/O, then lose two data disks: every
  // block must decode through both parity rows.
  EnsureInit();
  REQUIRE(g_initialized);
  Array a("sbs_pio",
          102000u + static_cast<clio::run::u32>(ctp::SystemInfo::GetPid() & 0xFFF) * 64);
  Disk d[3], p0, p1;
  REQUIRE(a.NewDisk(&d[0]));
  REQUIRE(a.Create(d[0], 2) == 0);
  for (int i = 1; i < 3; ++i) {
    REQUIRE(a.NewDisk(&d[i]));
    REQUIRE(a.Add(d[i], false) == 0);
  }
  REQUIRE(a.NewDisk(&p0));
  REQUIRE(a.Add(p0, true) == 0);
  REQUIRE(a.NewDisk(&p1));
  for (clio::run::u32 i = 0; i < 30; ++i) REQUIRE(a.WriteOne(50000u + i));
  size_t bad_reads = 0;
  {
    BackgroundIo io(a, 60000, 4);
    std::this_thread::sleep_for(200ms);
    REQUIRE(a.Add(p1, true) == 0);
    std::this_thread::sleep_for(300ms);
    bad_reads = io.Stop();
  }
  REQUIRE(bad_reads == 0);
  REQUIRE(a.BuildParity() == 0);
  REQUIRE(a.Unplug(d[1]) == 0);
  REQUIRE(a.Unplug(d[2]) == 0);
  REQUIRE(a.VerifyAll("two data disks lost after a parity add under I/O") ==
          0);
}

SIMPLE_TEST_MAIN()
