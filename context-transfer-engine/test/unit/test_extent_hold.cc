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
 * A freed extent is reused only once the WAL record that drops its old owner
 * is durable (#1605). One persistent core with a small file tier and no
 * periodic WAL sync, run as a separate daemon so that it can be killed. Each
 * phase runs in a child of this binary (the [hold_child] case).
 *
 *  - lost record: delete a synced blob, kill the daemon, cut the WAL back to
 *    what had been synced (what a power loss may leave), restart, fill the
 *    tier. The blob is back, and intact.
 *  - kept record: the same without cutting the WAL. The blob is gone and its
 *    space can be used.
 *  - lost allocation: put and sync blobs, kill, cut the allocator log back to
 *    before the puts (its sync may lag the WAL's), restart, fill the tier.
 *    The blobs are intact.
 *  - churn: far more than the tier's capacity is written and deleted from
 *    concurrent puts. Only allocations that find no space sync the WAL.
 *  - commit cut (#1615): blobs put after the last commit round, then a power
 *    loss that kept their WAL records but not their data. After the reboot
 *    no blob may read bytes other than its own: the records no commit record
 *    covers are cut. The controls (no cut, and the WAL3 format, which has no
 *    commit file) must show the foreign bytes, so the check can see the bug.
 */

#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/commit_log.h"
#include "clio_cte/core/core_client.h"
#include "clio_cte/core/known_failures.h"
#include "clio_cte/core/transaction_log.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

/** Own port (RESOURCE_LOCK keeps other daemon tests off it). */
constexpr unsigned kPort = 10641;
constexpr clio::run::u64 kMiB = 1024 * 1024;
/** Tier capacity, the size of every blob, and how many the first phase puts. */
constexpr clio::run::u64 kTierBytes = 64 * kMiB;
constexpr clio::run::u64 kBlobBytes = kMiB;
constexpr int kOldBlobs = 16;
/** Env var naming the phase a child runs. */
constexpr const char *kPhaseEnv = "CLIO_HOLD_PHASE";
constexpr const char *kTag = "extent_hold";

/** The test's working directory (config, device, logs). */
fs::path WorkDir() {
  std::string user = ctp::SystemInfo::Getenv("USER");
  if (user.empty()) user = "user";
  return fs::temp_directory_path() / ("clio_extent_hold_" + user);
}

/**
 * Write the runtime config.
 * @param work working directory
 * @param wal give the core a WAL (metadata_log_path)
 * @param period_ms the periodic metadata flush; 0: none, so that only an
 *        explicit sync, or an allocation without space, syncs the WAL
 * @return the config path
 */
std::string WriteConfig(const fs::path &work, bool wal = true,
                        int period_ms = 0) {
  const std::string yaml = (work / "hold.yaml").generic_string();
  std::ofstream f(yaml);
  f << "compose:\n"
       "  - mod_name: clio_cte_core\n"
       "    pool_name: cte_main\n"
       "    pool_query: local\n"
       "    pool_id: \"512.0\"\n"
       "    durability: persistent\n"
       "    storage:\n"
       "      - path: \"" << (work / "tier.dat").generic_string() << "\"\n"
       "        bdev_type: file\n"
       "        capacity_limit: 64mb\n"
       "        score: 1.0\n"
       "        persistence_level: long_term\n"
       "    performance:\n";
  if (wal) {
    f << "      metadata_log_path: \"" << (work / "wal").generic_string()
      << "\"\n";
  }
  f << "      flush_metadata_period_ms: " << period_ms << "\n";
  return yaml;
}

/** Names and puts/gets blobs whose bytes depend on their name and round. */
class BlobIo {
 public:
  BlobIo() : tag_(kTag), buf_(CLIO_IPC->AllocateBuffer(kBlobBytes)) {
    REQUIRE(!buf_.IsNull());
  }
  ~BlobIo() { CLIO_IPC->FreeBuffer(buf_); }

  /** @return the tag's id */
  clio::cte::core::TagId Id() { return tag_.GetTagId(); }

  /** Put one blob filled with a byte; @return the put's return code */
  clio::run::u32 Put(const std::string &name, int fill) {
    std::memset(buf_.ptr_, fill, kBlobBytes);
    auto f = tag_.AsyncPutBlob(name, buf_.shm_.template Cast<void>(),
                               kBlobBytes, 0, 1.0f);
    f.Wait();
    return f->GetReturnCode();
  }

  /** @return whether the blob exists and every byte of it is `fill` */
  bool Holds(const std::string &name, int fill) {
    auto *cte = CLIO_CTE_CLIENT;
    std::memset(buf_.ptr_, 0x7F, kBlobBytes);
    auto f = cte->AsyncGetBlob(Id(), name, 0, kBlobBytes, 0,
                               buf_.shm_.template Cast<void>());
    f.Wait();
    if (f->GetReturnCode() != 0) return false;
    for (size_t i = 0; i < kBlobBytes; ++i) {
      if (buf_.ptr_[i] != static_cast<char>(fill)) return false;
    }
    return true;
  }

  /** Delete a blob; it must exist. */
  void Del(const std::string &name) {
    auto *cte = CLIO_CTE_CLIENT;
    auto f = cte->AsyncDelBlob(Id(), name);
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  }

  /** @return whether the core still knows the blob */
  bool Exists(const std::string &name) {
    auto *cte = CLIO_CTE_CLIENT;
    auto f = cte->AsyncGetBlobSize(Id(), name);
    f.Wait();
    return f->GetReturnCode() == 0 && f->size_ == kBlobBytes;
  }

 private:
  clio::cte::core::Tag tag_;
  ctp::ipc::FullPtr<char> buf_;
};

/** @return free bytes as the core reports them */
clio::run::u64 FreeBytes() {
  auto *cte = CLIO_CTE_CLIENT;
  auto f = cte->AsyncGetCapacity();
  f.Wait();
  return f->remaining_capacity_;
}

/** Name of one of the blobs the first phase puts. */
std::string OldName(int i) { return "old_" + std::to_string(i); }

/** Put blobs until the tier is full; @return how many fitted */
int Fill(BlobIo *io) {
  int n = 0;
  while (n < 2 * static_cast<int>(kTierBytes / kBlobBytes) &&
         io->Put("new_" + std::to_string(n), 0x22) == 0) {
    ++n;
  }
  return n;
}

/** Child: put the old blobs and make them durable. */
void PhaseWrite() {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE(io.Put(OldName(i), 0x11) == 0);
  auto *cte = CLIO_CTE_CLIENT;
  auto sync = cte->AsyncSyncTag(io.Id());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

/** Child: delete the old blobs. Nothing syncs the WAL; the space reads as
 *  free all the same. */
void PhaseDelete() {
  BlobIo io;
  const clio::run::u64 before = FreeBytes();
  for (int i = 0; i < kOldBlobs; ++i) io.Del(OldName(i));
  REQUIRE(FreeBytes() >= before + kOldBlobs * kBlobBytes);
}

/** Child: delete the old blobs, then put as many new ones as fit beside
 *  them. Nothing syncs the WAL: none of them may take the old blobs' space. */
void PhaseReuse() {
  PhaseDelete();
  BlobIo io;
  const int n = static_cast<int>(kTierBytes / kBlobBytes) - kOldBlobs - 8;
  for (int i = 0; i < n; ++i) {
    REQUIRE(io.Put("new_" + std::to_string(i), 0x22) == 0);
  }
}

/**
 * Child: the deletes were lost. Fill the tier; the old blobs are intact.
 * @param check_room also require that only the old blobs' space is missing.
 *        Not after puts whose blob records were lost with the deletes: their
 *        allocations may have reached the device, and no blob uses them now.
 */
void PhaseLost(bool check_room) {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE(io.Holds(OldName(i), 0x11));
  const int fitted = Fill(&io);
  INFO("blobs put: " << fitted);
  if (check_room) {
    REQUIRE(fitted >=
            static_cast<int>(kTierBytes / kBlobBytes) - kOldBlobs - 4);
  }
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE(io.Holds(OldName(i), 0x11));
  for (int i = 0; i < fitted; ++i) {
    REQUIRE(io.Holds("new_" + std::to_string(i), 0x22));
  }
}

/** Child: the deletes were kept. Their space is usable again. */
void PhaseKept() {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE_FALSE(io.Exists(OldName(i)));
  const int fitted = Fill(&io);
  INFO("blobs put: " << fitted);
  REQUIRE(fitted >= static_cast<int>(kTierBytes / kBlobBytes) - 4);
}

/** Child: replace each old blob with half as many bytes of 0x55
 *  (kCtePutReplace, the way hash_fs rewrites an inode-table block). Nothing
 *  syncs the WAL. */
void PhaseReplace() {
  BlobIo io;
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(kBlobBytes / 2);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x55, kBlobBytes / 2);
  for (int i = 0; i < kOldBlobs; ++i) {
    auto f = cte->AsyncPutBlob(io.Id(), OldName(i).c_str(), 0, kBlobBytes / 2,
                               buf.shm_.template Cast<void>(), 1.0f,
                               clio::cte::core::Context(),
                               clio::cte::core::kCtePutReplace);
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  }
  ipc->FreeBuffer(buf);
}

/** Child: the replaces' records were lost, their data kept. Each old blob
 *  must still read as its synced bytes, all 0x11, not the new bytes under
 *  the old layout (#1619). */
void PhaseReplaceLost() {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) {
    INFO("blob " << OldName(i));
    REQUIRE(io.Holds(OldName(i), 0x11));
  }
}

/** Child: fill the tier, then replace each old blob with a full blob of
 *  0x66. A copy-on-write replace needs room for the new bytes: with none it
 *  must fail cleanly and leave the old bytes, never corrupt them. */
void PhaseReplaceFull() {
  BlobIo io;
  const int fitted = Fill(&io);
  INFO("blobs put: " << fitted);
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  int ok = 0;
  for (int i = 0; i < kOldBlobs; ++i) {
    std::memset(buf.ptr_, 0x66, kBlobBytes);
    auto f = cte->AsyncPutBlob(io.Id(), OldName(i).c_str(), 0, kBlobBytes,
                               buf.shm_.template Cast<void>(), 1.0f,
                               clio::cte::core::Context(),
                               clio::cte::core::kCtePutReplace);
    f.Wait();
    INFO("blob " << OldName(i) << " rc " << f->GetReturnCode());
    const bool replaced = f->GetReturnCode() == 0;
    ok += replaced ? 1 : 0;
    REQUIRE(io.Holds(OldName(i), replaced ? 0x66 : 0x11));
  }
  std::printf("REPLACE-FULL replaced=%d of %d fitted=%d\n", ok, kOldBlobs,
              fitted);
  for (int i = 0; i < fitted; ++i) {
    REQUIRE(io.Holds("new_" + std::to_string(i), 0x22));
  }
  ipc->FreeBuffer(buf);
}

/** Child: fill the tier until not even 4 KiB fits, then replace each old blob
 *  with as many bytes of 0x77 in place (kCtePutInPlace, as single_fs does).
 *  That needs no free space, so every replace must succeed, and no other
 *  blob may change. A put that lost the flag on its way is refused here. */
void PhaseReplaceFullInPlace() {
  BlobIo io;
  const int fitted = Fill(&io);
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x77, kBlobBytes);
  auto put = [&](const std::string &name, clio::run::u64 size,
                 clio::run::u32 flags) {
    auto f = cte->AsyncPutBlob(io.Id(), name.c_str(), 0, size,
                               buf.shm_.template Cast<void>(), 1.0f,
                               clio::cte::core::Context(), flags);
    f.Wait();
    return f->GetReturnCode();
  };
  int small = 0;
  while (small < kOldBlobs * 1024 &&
         put("small_" + std::to_string(small), 4096, 0) == 0) {
    ++small;
  }
  // The control: without the flag there is no room for the new bytes.
  REQUIRE(put(OldName(0), kBlobBytes, clio::cte::core::kCtePutReplace) != 0);
  REQUIRE(io.Holds(OldName(0), 0x11));
  for (int i = 0; i < kOldBlobs; ++i) {
    INFO("blob " << OldName(i));
    REQUIRE(put(OldName(i), kBlobBytes,
                clio::cte::core::kCtePutReplace |
                    clio::cte::core::kCtePutInPlace) == 0);
    REQUIRE(io.Holds(OldName(i), 0x77));
  }
  std::printf("REPLACE-FULL-IN-PLACE fitted=%d small=%d\n", fitted, small);
  for (int i = 0; i < fitted; ++i) {
    REQUIRE(io.Holds("new_" + std::to_string(i), 0x22));
  }
  ipc->FreeBuffer(buf);
}

/**
 * Child: fill the tier until not even 4 KiB fits, then replace all the old
 * blobs at once, several times over: 16 times the reserve per round. Each
 * replace gives back as much as it takes, so every one must succeed (#1684).
 * What would grow the store is still refused, and the reserve is not reported
 * as free.
 * @param expect_reserve false for the control: the first replace is refused
 */
void PhaseReserve(bool expect_reserve) {
  BlobIo io;
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  auto put = [&](const std::string &name, clio::run::u64 size,
                 clio::run::u32 flags) {
    return cte->AsyncPutBlob(io.Id(), name.c_str(), 0, size,
                             buf.shm_.template Cast<void>(), 1.0f,
                             clio::cte::core::Context(), flags);
  };
  auto rc_of = [](auto f) {
    f.Wait();
    return f->GetReturnCode();
  };
  constexpr clio::run::u32 kReplace = clio::cte::core::kCtePutReplace;
  std::memset(buf.ptr_, 0x22, kBlobBytes);
  // One small blob first: the 1 MiB blobs would fill the tier exactly, and
  // the 4 KiB ones below need a gap (and a blob that can try to grow).
  REQUIRE(rc_of(put("small_0", 4096, 0)) == 0);
  const int fitted = Fill(&io);
  int small = 1;
  while (small < 64 * 1024 &&
         rc_of(put("small_" + std::to_string(small), 4096, 0)) == 0) {
    ++small;
  }
  REQUIRE(small > 1);
  REQUIRE(FreeBytes() < 4096);
  if (!expect_reserve) {
    REQUIRE(rc_of(put(OldName(0), kBlobBytes, kReplace)) != 0);
    REQUIRE(io.Holds(OldName(0), 0x11));
    ipc->FreeBuffer(buf);
    return;
  }
  int fill = 0x11;
  for (int round = 0; round < 4; ++round) {
    fill = 0x31 + round;
    std::memset(buf.ptr_, fill, kBlobBytes);
    std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> puts;
    int failed = 0;
    for (int i = 0; i < kOldBlobs; ++i) {
      puts.push_back(put(OldName(i), kBlobBytes, kReplace));
    }
    for (int i = 0; i < kOldBlobs; ++i) {
      const clio::run::u32 rc = rc_of(std::move(puts[i]));
      if (rc != 0) std::printf("RESERVE round %d blob %d rc %u\n", round, i, rc);
      failed += rc != 0;
    }
    REQUIRE(failed == 0);
    // Nothing that grows the store gets in, whatever the replaces freed.
    REQUIRE(rc_of(put("small_0", 8192, kReplace)) != 0);
    REQUIRE(rc_of(put("one_more", 4096, 0)) != 0);
    REQUIRE(FreeBytes() < 4096);
  }
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE(io.Holds(OldName(i), fill));
  for (int i = 0; i < fitted; ++i) {
    REQUIRE(io.Holds("new_" + std::to_string(i), 0x22));
  }
  std::printf("RESERVE fitted=%d small=%d\n", fitted, small);
  ipc->FreeBuffer(buf);
}

/**
 * Child: the free space the core reports falls by what small blobs occupy on
 * the device, whole 4 KiB units, and comes back when they are deleted. Counted
 * by their 112 bytes, a store full of them still showed room for 97% more.
 */
void PhaseSmallCount() {
  constexpr int kSmall = 256;
  constexpr clio::run::u64 kUnit = 4096;
  BlobIo io;
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(kUnit);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x22, kUnit);
  const clio::run::u64 before = FreeBytes();
  for (int i = 0; i < kSmall; ++i) {
    auto f = cte->AsyncPutBlob(io.Id(), ("tiny_" + std::to_string(i)).c_str(),
                               0, 112, buf.shm_.template Cast<void>(), 1.0f,
                               clio::cte::core::Context(), 0);
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  }
  const clio::run::u64 full = FreeBytes();
  for (int i = 0; i < kSmall; ++i) {
    auto f = cte->AsyncDelBlob(io.Id(), "tiny_" + std::to_string(i));
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
  }
  // The refresh takes the device's own count, which has a deleted extent as
  // free although it is held until a commit: a put that finds no space gets
  // it. Counted by its 112 bytes, a full store of small blobs looked full
  // after they were deleted, and a filesystem on it refused writes.
  auto refresh = [&]() {
    auto f = cte->AsyncStatTargets(clio::run::PoolQuery::Local());
    f.Wait();
    REQUIRE(f->GetReturnCode() == 0);
    return FreeBytes();
  };
  const clio::run::u64 held = refresh();
  auto sync = cte->AsyncSyncTag(io.Id());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
  const clio::run::u64 after = refresh();
  std::printf("SMALL-COUNT free %llu, with %d small blobs %llu, deleted %llu, "
              "after a commit %llu\n",
              static_cast<unsigned long long>(before), kSmall,
              static_cast<unsigned long long>(full),
              static_cast<unsigned long long>(held),
              static_cast<unsigned long long>(after));
  REQUIRE(before - full == kSmall * kUnit);
  REQUIRE(held == before);
  REQUIRE(after == before);
  ipc->FreeBuffer(buf);
}

/** Put a blob whose bytes are all `fill`; @return the put's return code */
clio::run::u32 PutAs(BlobIo *io, const std::string &name, clio::run::u64 size,
                     int fill, clio::run::u32 flags) {
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  auto buf = ipc->AllocateBuffer(size);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, fill, size);
  auto f = cte->AsyncPutBlob(io->Id(), name.c_str(), 0, size,
                             buf.shm_.template Cast<void>(), 1.0f,
                             clio::cte::core::Context(), flags);
  f.Wait();
  const clio::run::u32 rc = f->GetReturnCode();
  ipc->FreeBuffer(buf);
  return rc;
}

/** Child, on a core without a reserve: fill the tier to the last 4 KiB. */
void PhaseFillAll() {
  BlobIo io;
  const int fitted = Fill(&io);
  int small = 0;
  while (PutAs(&io, "small_" + std::to_string(small), 4096, 0x22, 0) == 0) {
    ++small;
  }
  std::printf("FILLED fitted=%d small=%d\n", fitted, small);
  REQUIRE(FreeBytes() < 4096);
}

constexpr int kGrownReplaces = 4;  ///< blobs PhaseGrown replaces

/** Child: a tier found full lets replaces through, and nothing else. */
void PhaseGrown() {
  BlobIo io;
  REQUIRE(FreeBytes() < 4096);
  REQUIRE(PutAs(&io, "one_more", 4096, 0x22, 0) != 0);
  for (int i = 0; i < kGrownReplaces; ++i) {
    REQUIRE(PutAs(&io, OldName(i), kBlobBytes, 0x41,
                  clio::cte::core::kCtePutReplace) == 0);
  }
  REQUIRE(PutAs(&io, "one_more", 4096, 0x22, 0) != 0);
  auto *cte = CLIO_CTE_CLIENT;
  auto sync = cte->AsyncSyncTag(io.Id());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
}

/** Child, after a crash while the tier was extended: every blob is right, the
 *  same rules hold, and emptying the tier ends the extension. */
void PhaseGrownCheck() {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) {
    REQUIRE(io.Holds(OldName(i), i < kGrownReplaces ? 0x41 : 0x11));
  }
  int fitted = 0;
  while (io.Exists("new_" + std::to_string(fitted))) {
    REQUIRE(io.Holds("new_" + std::to_string(fitted), 0x22));
    ++fitted;
  }
  REQUIRE(fitted > 8);
  REQUIRE(PutAs(&io, "one_more", 4096, 0x22, 0) != 0);
  REQUIRE(PutAs(&io, OldName(0), kBlobBytes, 0x42,
                clio::cte::core::kCtePutReplace) == 0);
  for (int i = 0; i < 8; ++i) io.Del("new_" + std::to_string(i));
  auto *cte = CLIO_CTE_CLIENT;
  auto sync = cte->AsyncSyncTag(io.Id());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
  REQUIRE(PutAs(&io, "one_more", 4096, 0x22, 0) == 0);
  REQUIRE(io.Holds(OldName(0), 0x42));
  // Empty: the extension must not have become capacity.
  auto del = cte->AsyncDelTag(io.Id());
  del.Wait();
  REQUIRE(del->GetReturnCode() == 0);
  const clio::run::u64 free = FreeBytes();
  std::printf("GROWN free after deleting all: %llu\n",
              static_cast<unsigned long long>(free));
  REQUIRE(free <= kTierBytes);
}

/** Child: write and delete many times the tier's capacity, several puts in
 *  flight, with no WAL sync but those the allocations ask for. */
void PhaseChurn() {
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  clio::cte::core::Tag tag(kTag);
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x33, kBlobBytes);
  constexpr int kInFlight = 8;
  const int rounds = 8 * static_cast<int>(kTierBytes / kBlobBytes) / kInFlight;
  for (int r = 0; r < rounds; ++r) {
    std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> puts;
    for (int i = 0; i < kInFlight; ++i) {
      puts.push_back(tag.AsyncPutBlob("churn_" + std::to_string(i),
                                      buf.shm_.template Cast<void>(),
                                      kBlobBytes, 0, 1.0f));
    }
    for (auto &p : puts) {
      p.Wait();
      INFO("round " << r << " of " << rounds);
      REQUIRE(p->GetReturnCode() == 0);
    }
    for (int i = 0; i < kInFlight; ++i) {
      auto d = cte->AsyncDelBlob(tag.GetTagId(), "churn_" + std::to_string(i));
      d.Wait();
      REQUIRE(d->GetReturnCode() == 0);
    }
  }
  ipc->FreeBuffer(buf);
}

/**
 * Child: fill the tier, delete it all (held), then put 8 blobs at once.
 * The daemon runs with CLIO_TEST_RECLAIM_RACE: the first put to find no
 * space reclaims slowly, and the others fail inside that reclaim and look
 * again only once it has freed everything, when nothing is held. Each must
 * still retry and succeed.
 */
void PhaseReclaimRace() {
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  clio::cte::core::Tag tag(kTag);
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x44, kBlobBytes);
  auto put = [&](const std::string &name) {
    return tag.AsyncPutBlob(name, buf.shm_.template Cast<void>(), kBlobBytes,
                            0, 1.0f);
  };
  int filled = 0;
  while (filled < 2 * static_cast<int>(kTierBytes / kBlobBytes)) {
    auto p = put("fill_" + std::to_string(filled));
    p.Wait();
    if (p->GetReturnCode() != 0) break;
    ++filled;
  }
  constexpr int kInFlight = 8;
  REQUIRE(filled >= kInFlight);
  for (int i = 0; i < filled; ++i) {
    auto d = cte->AsyncDelBlob(tag.GetTagId(), "fill_" + std::to_string(i));
    d.Wait();
    REQUIRE(d->GetReturnCode() == 0);
  }
  std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> puts;
  for (int i = 0; i < kInFlight; ++i) {
    puts.push_back(put("race_" + std::to_string(i)));
  }
  int failed = 0;
  for (auto &p : puts) {
    p.Wait();
    if (p->GetReturnCode() != 0) ++failed;
  }
  std::printf("RECLAIM-RACE filled=%d failed=%d of %d\n", filled, failed,
              kInFlight);
  ipc->FreeBuffer(buf);
  REQUIRE(failed == 0);
}

/** Blobs the shard-count phases put, then delete. */
constexpr int kShardBlobs = 16;

/** Child: put blobs from many requests at once, so several workers -- and
 *  so several WAL shards -- log them, and sync them. */
void PhaseShardPut() {
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  clio::cte::core::Tag tag(kTag);
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x31, kBlobBytes);
  std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> puts;
  for (int i = 0; i < kShardBlobs; ++i) {
    puts.push_back(tag.AsyncPutBlob("shard_" + std::to_string(i),
                                    buf.shm_.template Cast<void>(),
                                    kBlobBytes, 0, 1.0f));
  }
  for (auto &p : puts) {
    p.Wait();
    REQUIRE(p->GetReturnCode() == 0);
  }
  auto sync = cte->AsyncSyncTag(tag.GetTagId());
  sync.Wait();
  REQUIRE(sync->GetReturnCode() == 0);
  ipc->FreeBuffer(buf);
}

/** Child: delete the blobs, then snapshot, which truncates every shard the
 *  core has open. */
void PhaseShardDelete() {
  BlobIo io;
  for (int i = 0; i < kShardBlobs; ++i) io.Del("shard_" + std::to_string(i));
  auto *cte = CLIO_CTE_CLIENT;
  auto flush = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  flush.Wait();
  REQUIRE(flush->GetReturnCode() == 0);
}

/** Child: no deleted blob came back. */
void PhaseShardCheck() {
  BlobIo io;
  int back = 0;
  for (int i = 0; i < kShardBlobs; ++i) {
    if (io.Exists("shard_" + std::to_string(i))) ++back;
  }
  std::printf("SHARD-CHECK deleted blobs back: %d of %d\n", back, kShardBlobs);
  REQUIRE(back == 0);
}

/** Blobs each of the snapshot-race phases puts before each snapshot. */
constexpr int kSnapRaceBlobs = 8;

/** Child: start a snapshot that the daemon holds open (its first one,
 *  CLIO_TEST_SNAPSHOT_PAUSE_MS), put more blobs, and snapshot again while
 *  the first is still writing (#1666). */
void PhaseSnapRace() {
  auto *cte = CLIO_CTE_CLIENT;
  BlobIo io;
  for (int i = 0; i < kSnapRaceBlobs; ++i) {
    REQUIRE(io.Put("snap_a_" + std::to_string(i), 0x41) == 0);
  }
  auto first = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  for (int i = 0; i < kSnapRaceBlobs; ++i) {
    REQUIRE(io.Put("snap_b_" + std::to_string(i), 0x42) == 0);
  }
  auto second = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  second.Wait();
  first.Wait();
  const clio::run::u32 rc1 = first->GetReturnCode();
  const clio::run::u32 rc2 = second->GetReturnCode();
  std::printf("SNAP-RACE first rc=%u second rc=%u\n", rc1, rc2);
  const bool guarded =
      ctp::SystemInfo::Getenv("CLIO_TEST_NO_SNAPSHOT_GUARD").empty();
#ifdef _WIN32
  if (!guarded) {
    // The control: Windows does not rename a file another snapshot has open.
    REQUIRE(rc2 != 0);
    return;
  }
#endif
  REQUIRE(rc2 == 0);
  // With the guard the second waits for the first, so both succeed.
  if (guarded) REQUIRE(rc1 == 0);
}

/** The blob whose replica is held mid-write, and its two copies' bytes. */
constexpr const char *kBusyBlob = "busy";
constexpr int kBusyPrimary = 0x51;
constexpr int kBusyReplica = 0x52;

/** @return a context that addresses replica 1 */
clio::cte::core::Context ReplicaOne() {
  clio::cte::core::Context ctx;
  ctx.replica_ = 1;
  return ctx;
}

/**
 * Child: a blob's replica is recorded only in a published snapshot; then,
 * while the daemon holds a new write of that replica
 * (CLIO_TEST_REPLICA_WRITE_PAUSE), ask for another snapshot (#1673).
 */
void PhaseSnapBusy() {
  auto *cte = CLIO_CTE_CLIENT;
  BlobIo io;
  REQUIRE(io.Put(kBusyBlob, kBusyPrimary) == 0);
  auto buf = CLIO_IPC->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, kBusyReplica, kBlobBytes);
  auto write_replica = [&] {
    return cte->AsyncPutBlob(io.Id(), kBusyBlob, 0, kBlobBytes,
                             buf.shm_.template Cast<void>(), 1.0f,
                             ReplicaOne());
  };
  auto first = write_replica();
  first.Wait();
  REQUIRE(first->GetReturnCode() == 0);
  auto good = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  good.Wait();
  REQUIRE(good->GetReturnCode() == 0);

  auto held = write_replica();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  auto snap = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  snap.Wait();
  const clio::run::u32 rc = snap->GetReturnCode();
  std::printf("SNAP-BUSY flush rc=%u write done=%d\n", rc,
              static_cast<int>(held.IsComplete()));
  std::fflush(stdout);
  REQUIRE_FALSE(held.IsComplete());
  const bool control =
      !ctp::SystemInfo::Getenv("CLIO_TEST_SNAPSHOT_TAKES_BUSY").empty();
  REQUIRE((rc == 0) == control);
  std::_Exit(0);  // the held write is never waited for
}

/** Child: both copies of that blob are back. */
void PhaseSnapBusyCheck() {
  auto *cte = CLIO_CTE_CLIENT;
  BlobIo io;
  REQUIRE(io.Holds(kBusyBlob, kBusyPrimary));
  auto buf = CLIO_IPC->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x7F, kBlobBytes);
  auto get = cte->AsyncGetBlob(io.Id(), kBusyBlob, 0, kBlobBytes, 0,
                               buf.shm_.template Cast<void>(),
                               clio::run::PoolQuery::Dynamic(), ReplicaOne());
  get.Wait();
  size_t bad = 0;
  for (size_t i = 0; i < kBlobBytes; ++i) {
    if (buf.ptr_[i] != static_cast<char>(kBusyReplica)) ++bad;
  }
  std::printf("SNAP-BUSY-CHECK replica rc=%u bad bytes=%zu\n",
              get->GetReturnCode(), bad);
  REQUIRE(get->GetReturnCode() == 0);
  REQUIRE(bad == 0);
}

/** Where the WAL of the full-volume test lives: a small file system. */
constexpr const char *kSmallWalEnv = "HOLD_TEST_SMALL_WAL";

/** Name of the i-th blob of the full-volume test. */
std::string FullName(int i) { return "full_" + std::to_string(i); }

/** Fill what is left of a file system; @return the file that does */
fs::path WriteBallast(const fs::path &dir) {
  const fs::path path = dir / "ballast";
  std::ofstream out(path, std::ios::binary);
  const std::string page(4096, 'b');
  while (out.write(page.data(), page.size()) && out.flush()) {
  }
  return path;
}

/**
 * Child: put and sync blobs, fill the WAL's volume, go on until a sync
 * fails, and check that none succeeds afterwards, even with room again.
 * Keeps the number of blobs a successful sync covered in <work>/acked.
 * @param work the test's directory
 */
void PhaseWalFull(const fs::path &work) {
  auto *cte = CLIO_CTE_CLIENT;
  BlobIo io;
  auto sync = [&] {
    auto f = cte->AsyncSyncTag(io.Id());
    f.Wait();
    return f->GetReturnCode();
  };
  constexpr int kBefore = 8;
  constexpr int kMost = 40;
  int n = 0;
  for (; n < kBefore; ++n) {
    REQUIRE(io.Put(FullName(n), 0x60 + n) == 0);
    REQUIRE(sync() == 0);
  }
  const fs::path ballast =
      WriteBallast(ctp::SystemInfo::Getenv(kSmallWalEnv));
  int acked = n;
  clio::run::u32 rc = 0;
  // The files' last pages still take some records, so rewrite blobs until
  // one does not fit.
  for (int round = 0; round < 2000 && rc == 0; ++round) {
    if (n < kMost) {
      REQUIRE(io.Put(FullName(n), 0x60 + n) == 0);
      ++n;
    } else {
      const std::string name = "churn_" + std::to_string(round);
      REQUIRE(io.Put(name, 0x11) == 0);
      io.Del(name);
    }
    rc = sync();
    if (rc == 0) acked = n;
  }
  std::printf("WAL-FULL acked=%d put=%d sync rc=%u\n", acked, n, rc);
  std::ofstream(work / "acked") << acked << " " << n;
  REQUIRE(rc != 0);
  auto snap = cte->AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
  snap.Wait();
  REQUIRE(snap->GetReturnCode() != 0);
  fs::remove(ballast);
  REQUIRE(io.Put("late", 0x12) == 0);
  REQUIRE(sync() != 0);  // earlier records are lost: no sync may succeed
}

/** Child: every blob a successful sync covered is intact; the others are
 *  intact or gone. @param work the test's directory */
void PhaseWalFullCheck(const fs::path &work) {
  BlobIo io;
  int acked = 0, n = 0;
  std::ifstream(work / "acked") >> acked >> n;
  REQUIRE(acked > 0);
  for (int i = 0; i < n; ++i) {
    INFO("blob " << i << " of " << acked << " acknowledged, " << n << " put");
    if (i < acked || io.Exists(FullName(i))) {
      REQUIRE(io.Holds(FullName(i), 0x60 + i));
    }
  }
  REQUIRE(io.Put("after", 0x13) == 0);
}

/** Child: every blob the race phase put is back, with its bytes. */
void PhaseSnapCheck() {
  BlobIo io;
  int missing = 0;
  for (int i = 0; i < kSnapRaceBlobs; ++i) {
    if (!io.Holds("snap_a_" + std::to_string(i), 0x41)) ++missing;
    if (!io.Holds("snap_b_" + std::to_string(i), 0x42)) ++missing;
  }
  std::printf("SNAP-CHECK missing blobs: %d of %d\n", missing,
              2 * kSnapRaceBlobs);
  REQUIRE(missing == 0);
}

/** Name of one of the blobs put after the last commit round. */
std::string FreshName(int i) { return "fresh_" + std::to_string(i); }

/** Child: put blobs of 0x33, commit them, delete them and commit again, so
 *  that the tier holds their bytes in space that is free. */
void PhaseScratch() {
  BlobIo io;
  auto *cte = CLIO_CTE_CLIENT;
  for (int i = 0; i < kOldBlobs; ++i) {
    REQUIRE(io.Put("scratch_" + std::to_string(i), 0x33) == 0);
  }
  auto s1 = cte->AsyncSyncTag(io.Id());
  s1.Wait();
  REQUIRE(s1->GetReturnCode() == 0);
  for (int i = 0; i < kOldBlobs; ++i) io.Del("scratch_" + std::to_string(i));
  auto s2 = cte->AsyncSyncTag(io.Id());
  s2.Wait();
  REQUIRE(s2->GetReturnCode() == 0);
}

/** Child: put blobs of 0x22 after the last commit round; nothing syncs. */
void PhaseFresh() {
  BlobIo io;
  for (int i = 0; i < kOldBlobs; ++i) REQUIRE(io.Put(FreshName(i), 0x22) == 0);
}

/** Child: after the power loss, every fresh blob the core still knows must
 *  read as its own bytes. Prints how many came back and how many did not
 *  read as their own (FOREIGN). */
void PhaseFreshCheck() {
  BlobIo io;
  int present = 0;
  int foreign = 0;
  for (int i = 0; i < kOldBlobs; ++i) {
    if (!io.Exists(FreshName(i))) continue;
    ++present;
    if (!io.Holds(FreshName(i), 0x22)) ++foreign;
  }
  std::printf("COMMIT-CUT present=%d foreign=%d of %d\n", present, foreign,
              kOldBlobs);
  REQUIRE(foreign == 0);
}

/** Child: concurrent fsyncs while every device sync fails (the daemon's
 *  CLIO_TEST_FAIL_DEVICE_SYNC flag file exists), then one after it is gone.
 *  Every fsync a failed round covered must fail; none may report success. */
void PhaseSyncFail() {
  BlobIo io;
  REQUIRE(io.Put(FreshName(0), 0x22) == 0);
  auto *cte = CLIO_CTE_CLIENT;
  const std::string flag = ctp::SystemInfo::Getenv("CLIO_TEST_FAIL_DEVICE_SYNC");
  REQUIRE(!flag.empty());
  // The commit file (#1615) must gain no record from a round whose device
  // sync failed: a commit record is written only after the data is durable.
  const std::string commit_file =
      (fs::path(flag).parent_path() / "wal.commit").string();
  clio::run::u64 cut_before = 0;
  clio::cte::core::CommitLog::ReadLast(commit_file, cut_before);
  { std::ofstream(flag) << "1"; }
  // Rounds run one at a time and each failing one takes 300 ms: most of
  // these wait behind another's round, and share one.
  std::vector<clio::run::Future<clio::cte::core::SyncTagTask>> syncs;
  for (int i = 0; i < 6; ++i) syncs.push_back(cte->AsyncSyncTag(io.Id()));
  int failed = 0;
  for (auto &s : syncs) {
    s.Wait();
    if (s->GetReturnCode() != 0) ++failed;
  }
  clio::run::u64 cut_failed = 0;
  clio::cte::core::CommitLog::ReadLast(commit_file, cut_failed);
  std::printf("SYNC-FAIL failed=%d of 6 commit_cut before=%llu after=%llu\n",
              failed, static_cast<unsigned long long>(cut_before),
              static_cast<unsigned long long>(cut_failed));
  REQUIRE(failed == 6);
  REQUIRE(cut_failed == cut_before);
  fs::remove(flag);
  // The next fsync starts a fresh round, and it succeeds and commits.
  auto ok = cte->AsyncSyncTag(io.Id());
  ok.Wait();
  REQUIRE(ok->GetReturnCode() == 0);
  clio::run::u64 cut_after = 0;
  clio::cte::core::CommitLog::ReadLast(commit_file, cut_after);
  REQUIRE(cut_after > cut_before);
}

/**
 * A core with no WAL (#1639): a commit round still syncs the devices, and
 * a failed device sync still fails the fsync. Only the commit record is
 * skipped, since there is no WAL record for it to cover. Frees are not
 * held with no WAL (HoldsFrees), so the round has no extents to release.
 */
void PhaseSyncFailNoWal() {
  BlobIo io;
  REQUIRE(io.Put(FreshName(0), 0x23) == 0);
  auto *cte = CLIO_CTE_CLIENT;
  const std::string flag = ctp::SystemInfo::Getenv("CLIO_TEST_FAIL_DEVICE_SYNC");
  REQUIRE(!flag.empty());
  const fs::path dir = fs::path(flag).parent_path();
  // Without a WAL an fsync is a device sync and nothing else: it succeeds.
  auto first = cte->AsyncSyncTag(io.Id());
  first.Wait();
  REQUIRE(first->GetReturnCode() == 0);
  // The round still runs the device sync: when it fails, the fsync fails.
  { std::ofstream(flag) << "1"; }
  auto bad = cte->AsyncSyncTag(io.Id());
  bad.Wait();
  std::printf("SYNC-FAIL-NOWAL rc=%u\n", bad->GetReturnCode());
  REQUIRE(bad->GetReturnCode() != 0);
  fs::remove(flag);
  auto ok = cte->AsyncSyncTag(io.Id());
  ok.Wait();
  REQUIRE(ok->GetReturnCode() == 0);
  REQUIRE(!fs::exists(dir / "wal.commit"));
}

/**
 * Run `n` operations with 32 in flight and print their rate.
 * @param what label
 * @param n operations
 * @param issue starts operation i and returns its future
 */
template <typename IssueT>
void TimeOps(const char *what, int n, IssueT issue) {
  const auto t0 = std::chrono::steady_clock::now();
  std::deque<decltype(issue(0))> flight;
  for (int i = 0; i < n || !flight.empty();) {
    if (i < n && flight.size() < 32) {
      flight.push_back(issue(i++));
      continue;
    }
    flight.front().Wait();
    REQUIRE(flight.front()->GetReturnCode() == 0);
    flight.pop_front();
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  std::printf("RATE %s ops=%d ms=%.1f ops_per_ms=%.2f\n", what, n, ms, n / ms);
}

/** Child: rates of put, overwrite and delete, for small and large blobs. */
void PhaseRate() {
  auto *cte = CLIO_CTE_CLIENT;
  auto *ipc = CLIO_IPC;
  clio::cte::core::Tag tag(kTag);
  const clio::cte::core::TagId id = tag.GetTagId();
  auto buf = ipc->AllocateBuffer(kBlobBytes);
  REQUIRE(!buf.IsNull());
  std::memset(buf.ptr_, 0x44, kBlobBytes);
  for (const clio::run::u64 size : {clio::run::u64(4096), kBlobBytes}) {
    const bool small = size == 4096;
    const int n = small ? 8000 : 32;
    const std::string kind = small ? "4K" : "1M";
    auto put = [&](int i) {
      return tag.AsyncPutBlob("rate_" + std::to_string(i),
                              buf.shm_.template Cast<void>(), size, 0, 1.0f);
    };
    auto del = [&](int i) {
      return cte->AsyncDelBlob(id, "rate_" + std::to_string(i));
    };
    for (int round = 0; round < (small ? 3 : 20); ++round) {
      TimeOps((kind + " put").c_str(), n, put);
      TimeOps((kind + " overwrite").c_str(), n, put);
      TimeOps((kind + " delete").c_str(), n, del);
    }
  }
  ipc->FreeBuffer(buf);
}

/**
 * Run one phase in a child process of this binary.
 * @param phase its name
 * @param work working directory (for the child's log)
 * @return the child's exit code (0: every check passed)
 */
int RunPhase(const std::string &phase, const fs::path &work) {
  ctp::SystemInfo::Setenv(kPhaseEnv, phase, 1);
  const std::string log = (work / ("phase_" + phase + ".log")).string();
  ctp::SpawnedProcess proc = ctp::SystemInfo::SpawnProcess(
      EXTENT_HOLD_TEST_EXE, {"[hold_child]"}, log);
  int rc = -1;
  if (proc.valid && !ctp::SystemInfo::WaitForChild(proc, 180 * 1000, &rc)) {
    ctp::SystemInfo::TerminateChild(proc);
    rc = -3;
  }
  ctp::SystemInfo::Unsetenv(kPhaseEnv);
  if (rc != 0) {
    std::ifstream in(log);
    std::string line;
    while (std::getline(in, line)) INFO("  child| " << line);
  }
  return rc;
}

/**
 * @param path a WAL file of the core
 * @return where its records end: a killed daemon's file goes on with zeros
 *         written ahead of them
 */
std::uintmax_t WalEnd(const fs::path &path) {
  clio::cte::core::TransactionLog log;
  log.Configure(path.string(), 0);
  return log.LoadChecked().valid_end;
}

/** @return where the records of every WAL file of the core end */
std::map<fs::path, std::uintmax_t> WalSizes(const fs::path &work) {
  std::map<fs::path, std::uintmax_t> out;
  for (const auto &e : fs::directory_iterator(work)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("wal.blob.", 0) == 0 || name.rfind("wal.tag.", 0) == 0) {
      out[e.path()] = WalEnd(e.path());
    }
  }
  return out;
}

/** @return the tier's allocator log (its name carries the node's number) */
fs::path AllocLog(const fs::path &work) {
  for (const auto &e : fs::directory_iterator(work)) {
    if (e.path().extension() == ".alloc_log") return e.path();
  }
  FAIL("no allocator log in " << work.string());
  return fs::path();
}

/** @return the tier's data file (its name carries the node's number) */
fs::path TierFile(const fs::path &work) {
  for (const auto &e : fs::directory_iterator(work)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("tier.dat", 0) == 0 && e.path().extension() != ".alloc_log") {
      return e.path();
    }
  }
  FAIL("no tier file in " << work.string());
  return fs::path();
}

/** Start a daemon on the work directory's storage. */
void StartDaemon(clio::run::test::RuntimeServer *server, const fs::path &work,
                 bool recover) {
  ctp::SystemInfo::Setenv(
      "CLIO_TEST_SERVER_LOG",
      (work / (recover ? "recovered.log" : "first.log")).string(), 1);
  REQUIRE(server->Start(kPort, "127.0.0.1", false, false, recover));
  REQUIRE(server->WaitForReady());
}

/**
 * Create an empty work directory and point the daemon's environment at it.
 * @param wal give the core a WAL
 * @return the work directory
 */
fs::path Prepare(bool wal = true) {
  const fs::path work = WorkDir();
  fs::remove_all(work);
  fs::create_directories(work);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(work, wal), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", work.generic_string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  return work;
}

/**
 * Delete synced blobs, kill the daemon, restart it and check.
 * @param phase the child phase that deletes ("delete" or "reuse")
 * @param lose cut the WAL back to what was synced before the deletes
 */
void RunDeleteAndCrash(const std::string &phase, bool lose) {
  const fs::path work = Prepare();
  std::map<fs::path, std::uintmax_t> synced;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    synced = WalSizes(work);
    REQUIRE_FALSE(synced.empty());
    REQUIRE(RunPhase(phase, work) == 0);
    server.Kill();
  }
  std::uintmax_t cut = 0;
  for (const auto &f : WalSizes(work)) {
    cut += f.second - synced[f.first];
    if (lose) fs::resize_file(f.first, synced[f.first]);
  }
  REQUIRE(cut > 0);  // the deletes were in the WAL, past the last sync
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    const std::string lost = phase == "reuse"     ? "lost_reuse"
                             : phase == "replace" ? "replace_lost"
                                                  : "lost";
    REQUIRE(RunPhase(lose ? lost : "kept", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

/** Put synced blobs, kill the daemon, lose their allocation records, restart
 *  it and fill the tier. */
void RunLostAllocation() {
  const fs::path work = Prepare();
  fs::path alloc_log;
  std::uintmax_t before = 0;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    alloc_log = AllocLog(work);
    before = fs::file_size(alloc_log);
    REQUIRE(RunPhase("write", work) == 0);
    server.Kill();
  }
  REQUIRE(fs::file_size(alloc_log) > before);
  fs::resize_file(alloc_log, before);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    REQUIRE(RunPhase("lost", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

/**
 * Blobs put after the last commit round; a power loss keeps their WAL records
 * (the OS may write back any unsynced page) but not their data: the tier file
 * goes back to what the last commit round made durable. The daemon restarts
 * as after a reboot (a new boot id).
 * @param env extra daemon environment for both runs (a control), or empty
 * @return the check phase's exit code (0: no blob read foreign bytes)
 */
int RunCommitCut(const std::string &env) {
  const fs::path work = Prepare();
  if (!env.empty()) ctp::SystemInfo::Setenv(env.c_str(), "1", 1);
  const fs::path durable = work / "tier.durable";
  fs::path tier;
  ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID", "before-power-loss", 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("scratch", work) == 0);
    tier = TierFile(work);
    // The commit round synced the tier: this is what is on the device.
    fs::copy_file(tier, durable, fs::copy_options::overwrite_existing);
    REQUIRE(RunPhase("fresh", work) == 0);
    server.Kill();
  }
  // The power loss: the fresh blobs' data never reached the device.
  fs::copy_file(durable, tier, fs::copy_options::overwrite_existing);
  ctp::SystemInfo::Setenv("CLIO_TEST_BOOT_ID", "after-power-loss", 1);
  int rc = -1;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    rc = RunPhase("fresh_check", work);
    server.Kill();
  }
  {
    // Closed before the remove below: Windows does not delete an open file.
    std::ifstream in(work / "phase_fresh_check.log");
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("COMMIT-CUT", 0) == 0) {
        std::printf("%s (%s)\n", line.c_str(),
                    env.empty() ? "WAL4" : env.c_str());
      }
    }
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_BOOT_ID");
  if (!env.empty()) ctp::SystemInfo::Unsetenv(env.c_str());
  fs::remove_all(work);
  return rc;
}

}  // namespace

TEST_CASE("extent hold: phase body (runs in a child process)",
          "[hold_child]") {
  const std::string phase = ctp::SystemInfo::Getenv(kPhaseEnv);
  if (phase.empty()) return;  // only meaningful when spawned by a driver
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
  if (phase == "write") PhaseWrite();
  if (phase == "delete") PhaseDelete();
  if (phase == "reuse") PhaseReuse();
  if (phase == "lost") PhaseLost(true);
  if (phase == "lost_reuse") PhaseLost(false);
  if (phase == "kept") PhaseKept();
  if (phase == "churn") PhaseChurn();
  if (phase == "reclaim_race") PhaseReclaimRace();
  if (phase == "shard_put") PhaseShardPut();
  if (phase == "shard_delete") PhaseShardDelete();
  if (phase == "shard_check") PhaseShardCheck();
  if (phase == "rate") PhaseRate();
  if (phase == "replace") PhaseReplace();
  if (phase == "replace_lost") PhaseReplaceLost();
  if (phase == "replace_full") PhaseReplaceFull();
  if (phase == "replace_full_in_place") PhaseReplaceFullInPlace();
  if (phase == "reserve") PhaseReserve(true);
  if (phase == "no_reserve") PhaseReserve(false);
  if (phase == "small_count") PhaseSmallCount();
  if (phase == "fill_all") PhaseFillAll();
  if (phase == "grown") PhaseGrown();
  if (phase == "grown_check") PhaseGrownCheck();
  if (phase == "scratch") PhaseScratch();
  if (phase == "fresh") PhaseFresh();
  if (phase == "fresh_check") PhaseFreshCheck();
  if (phase == "sync_fail") PhaseSyncFail();
  if (phase == "sync_fail_nowal") PhaseSyncFailNoWal();
  if (phase == "snap_race") PhaseSnapRace();
  if (phase == "snap_check") PhaseSnapCheck();
  if (phase == "snap_busy") PhaseSnapBusy();
  if (phase == "snap_busy_check") PhaseSnapBusyCheck();
  if (phase == "wal_full") PhaseWalFull(WorkDir());
  if (phase == "wal_full_check") PhaseWalFullCheck(WorkDir());
}

TEST_CASE("extent hold: a blob whose delete was lost is not overwritten",
          "[extent_hold]") {
  RunDeleteAndCrash("delete", /*lose=*/true);
}

TEST_CASE("extent hold: space of a lost delete is not reused before the crash",
          "[extent_hold]") {
  RunDeleteAndCrash("reuse", /*lose=*/true);
}

TEST_CASE("extent hold: blobs whose allocation record was lost are kept",
          "[extent_hold]") {
  RunLostAllocation();
}

TEST_CASE("extent hold: a replace whose record was lost leaves the old bytes",
          "[extent_hold]") {
  RunDeleteAndCrash("replace", /*lose=*/true);
}

TEST_CASE("extent hold: a replace on a full tier fails cleanly or succeeds",
          "[extent_hold]") {
  const fs::path work = Prepare();
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("replace_full", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

TEST_CASE("extent hold: free space counts the device units of small blobs",
          "[extent_hold]") {
  const fs::path work = Prepare();
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("small_count", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

TEST_CASE("extent hold: replaces that do not grow work on a full tier",
          "[extent_hold]") {
  const fs::path work = Prepare();
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("reserve", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

TEST_CASE("extent hold: a tier found full is extended until it has room",
          "[extent_hold]") {
  const fs::path work = Prepare();
  {
    ctp::SystemInfo::Setenv("CLIO_TEST_NO_RESERVE", "1", 1);
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("fill_all", work) == 0);
    server.Stop();
    ctp::SystemInfo::Unsetenv("CLIO_TEST_NO_RESERVE");
  }
  REQUIRE(fs::file_size(TierFile(work)) == kTierBytes);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    REQUIRE(RunPhase("grown", work) == 0);
    server.Kill();
  }
  // By the reserve of a 64 MiB tier, 1/64 of it.
  const std::uintmax_t grown = fs::file_size(TierFile(work));
  INFO("file size while extended: " << grown);
  REQUIRE(grown > kTierBytes);
  REQUIRE(grown <= kTierBytes + kTierBytes / 64);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    REQUIRE(RunPhase("grown_check", work) == 0);
    server.Stop();
  }
#ifndef _WIN32  // there Stop() ends the process at once, like Kill()
  const std::uintmax_t after = fs::file_size(TierFile(work));
  INFO("file size after a clean stop: " << after);
  REQUIRE(after == kTierBytes);
#endif
  fs::remove_all(work);
}

TEST_CASE("extent hold: without the reserve a full tier refuses replaces",
          "[extent_hold]") {
  const fs::path work = Prepare();
  ctp::SystemInfo::Setenv("CLIO_TEST_NO_RESERVE", "1", 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("no_reserve", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_NO_RESERVE");
  fs::remove_all(work);
}

TEST_CASE("extent hold: an in-place replace works on a full tier",
          "[extent_hold]") {
  const fs::path work = Prepare();
  // No reserve: a put that lost the in-place flag on its way must fail.
  ctp::SystemInfo::Setenv("CLIO_TEST_NO_RESERVE", "1", 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("write", work) == 0);
    REQUIRE(RunPhase("replace_full_in_place", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_NO_RESERVE");
  fs::remove_all(work);
}

TEST_CASE("extent hold: space freed before a crash is usable after it",
          "[extent_hold]") {
  RunDeleteAndCrash("delete", /*lose=*/false);
}

TEST_CASE("extent hold: after a reboot no blob reads bytes it never had",
          "[extent_hold]") {
  // #1615: records no commit record covers are cut after a reboot.
  REQUIRE(RunCommitCut("") == 0);
}

TEST_CASE("extent hold: the commit-cut check sees foreign bytes without it",
          "[extent_hold]") {
  // The controls. Without the cut, and in the WAL3 format (no commit file, as
  // before #1615), the records outlive their data and the blobs read the
  // deleted blobs' bytes: the check above must be able to see that.
  REQUIRE(RunCommitCut("CLIO_TEST_NO_COMMIT_CUT") != 0);
  REQUIRE(RunCommitCut("CLIO_TEST_OLD_FORMAT") != 0);
}

/**
 * Run a daemon with a 100 ms metadata flush for a while and count what its
 * periodic flushes did, from CLIO_TEST_PERIODIC_SYNC_FILE.
 * @param old_format write the WAL as an older build did (WAL3)
 * @param synced receives how many synced the logs
 * @param skipped receives how many did not
 */
static void CountPeriodicSyncs(bool old_format, int *synced, int *skipped) {
  const fs::path work = Prepare();
  WriteConfig(work, /*wal=*/true, /*period_ms=*/100);
  const std::string notes = (work / "periodic").generic_string();
  ctp::SystemInfo::Setenv("CLIO_TEST_PERIODIC_SYNC_FILE", notes.c_str(), 1);
  if (old_format) ctp::SystemInfo::Setenv("CLIO_TEST_OLD_FORMAT", "1", 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("fresh", work) == 0);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    server.Kill();
  }
  if (old_format) ctp::SystemInfo::Unsetenv("CLIO_TEST_OLD_FORMAT");
  ctp::SystemInfo::Unsetenv("CLIO_TEST_PERIODIC_SYNC_FILE");
  *synced = *skipped = 0;
  {
    std::ifstream in(notes);
    std::string line;
    while (std::getline(in, line)) ++*(line == "sync" ? synced : skipped);
  }
  fs::remove_all(work);
}

TEST_CASE("extent hold: the periodic flush syncs only an older build's WAL",
          "[extent_hold]") {
  int synced = 0;
  int skipped = 0;
  CountPeriodicSyncs(/*old_format=*/false, &synced, &skipped);
  INFO("WAL4: synced " << synced << " skipped " << skipped);
  REQUIRE(synced == 0);
  REQUIRE(skipped > 0);
  CountPeriodicSyncs(/*old_format=*/true, &synced, &skipped);
  INFO("WAL3: synced " << synced << " skipped " << skipped);
  REQUIRE(synced > 0);
  REQUIRE(skipped == 0);
}

TEST_CASE("extent hold: fsyncs that share a failed commit round all fail",
          "[extent_hold]") {
  const fs::path work = Prepare();
  ctp::SystemInfo::Setenv("CLIO_TEST_FAIL_DEVICE_SYNC",
                          (work / "fail_sync").string().c_str(), 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("sync_fail", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_FAIL_DEVICE_SYNC");
  fs::remove_all(work);
}

TEST_CASE("extent hold: with no WAL an fsync still syncs the devices",
          "[extent_hold]") {
  const fs::path work = Prepare(/*wal=*/false);
  ctp::SystemInfo::Setenv("CLIO_TEST_FAIL_DEVICE_SYNC",
                          (work / "fail_sync").string().c_str(), 1);
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("sync_fail_nowal", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_FAIL_DEVICE_SYNC");
  fs::remove_all(work);
}

TEST_CASE("extent hold: allocations release held space on demand",
          "[extent_hold]") {
  const fs::path work = Prepare();
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("churn", work) == 0);
    server.Kill();
  }
  fs::remove_all(work);
}

/**
 * Count (and print) the daemon's log lines that report a snapshot it could
 * not put in place.
 * @param log the daemon's log
 * @return how many there are
 */
int CountUnplacedSnapshots(const fs::path &log) {
  std::ifstream in(log);
  std::string line;
  int n = 0;
  while (std::getline(in, line)) {
    if (line.find("could not write snapshot") == std::string::npos) continue;
    std::printf("SNAP-RACE daemon: %s\n", line.c_str());
    ++n;
  }
  std::fflush(stdout);
  return n;
}

/**
 * Two snapshots at once, then a SIGKILL and a restart (#1666).
 * @param control let the snapshots overlap, as before the guard
 * @return the check phase's exit code
 */
int RunSnapRace(bool control) {
  const fs::path work = Prepare();
  // Tiny, so each snapshot compacts the WAL: a blob only a lost snapshot
  // recorded is then gone for good.
  std::ofstream(ctp::SystemInfo::Getenv("CLIO_SERVER_CONF"), std::ios::app)
      << "      transaction_log_capacity: 64b\n";
  ctp::SystemInfo::Setenv("CLIO_TEST_SNAPSHOT_PAUSE_MS", "3000", 1);
  if (control) ctp::SystemInfo::Setenv("CLIO_TEST_NO_SNAPSHOT_GUARD", "1", 1);
  int rc = -1;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("snap_race", work) == 0);
    server.Kill();
  }
  // Overlapping, one of the two finds its file gone (POSIX) or cannot rename
  // it (Windows); with the guard neither does.
  REQUIRE((CountUnplacedSnapshots(work / "first.log") > 0) == control);
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SNAPSHOT_PAUSE_MS");
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    rc = RunPhase("snap_check", work);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_NO_SNAPSHOT_GUARD");
  if (ctp::SystemInfo::Getenv("HOLD_TEST_KEEP").empty()) fs::remove_all(work);
  return rc;
}

/**
 * A snapshot during a held replica write, then a SIGKILL before that write
 * is logged, and a restart (#1673).
 * @param control publish the snapshot although the blob is busy, as before
 * @return the check phase's exit code
 */
int RunSnapBusy(bool control) {
  const fs::path work = Prepare();
  // Tiny, so the first snapshot compacts the WAL: then only that snapshot
  // records the replica.
  std::ofstream(ctp::SystemInfo::Getenv("CLIO_SERVER_CONF"), std::ios::app)
      << "      transaction_log_capacity: 64b\n";
  ctp::SystemInfo::Setenv("CLIO_TEST_REPLICA_WRITE_PAUSE",
                          std::string(kBusyBlob) + ":30000", 1);
  ctp::SystemInfo::Setenv("CLIO_TEST_SNAPSHOT_TOKEN_WAIT_MS", "2000", 1);
  if (control) {
    ctp::SystemInfo::Setenv("CLIO_TEST_SNAPSHOT_TAKES_BUSY", "1", 1);
  }
  int rc = -1;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("snap_busy", work) == 0);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_REPLICA_WRITE_PAUSE");
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    rc = RunPhase("snap_busy_check", work);
    server.Kill();
  }
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SNAPSHOT_TOKEN_WAIT_MS");
  ctp::SystemInfo::Unsetenv("CLIO_TEST_SNAPSHOT_TAKES_BUSY");
  if (ctp::SystemInfo::Getenv("HOLD_TEST_KEEP").empty()) fs::remove_all(work);
  return rc;
}

TEST_CASE("extent hold: a snapshot never records a layout in mid-change",
          "[extent_hold]") {
  REQUIRE(RunSnapBusy(false) == 0);
}

TEST_CASE("extent hold: a snapshot of a busy blob loses its replica",
          "[extent_hold]") {
  REQUIRE(RunSnapBusy(true) != 0);  // the control
}

/**
 * The WAL's volume fills up. Not in ctest: it needs a small file system, e.g.
 *   unshare -rm sh -c 'mount -t tmpfs -o size=1m none $D &&
 *     HOLD_TEST_SMALL_WAL=$D test_extent_hold "[wal_full]"'
 */
TEST_CASE("extent hold: a full WAL volume fails syncs and loses nothing",
          "[wal_full]") {
  const std::string small = ctp::SystemInfo::Getenv(kSmallWalEnv);
  if (small.empty()) return;
  const fs::path work = Prepare();
  const std::string conf = ctp::SystemInfo::Getenv("CLIO_SERVER_CONF");
  std::stringstream text;
  text << std::ifstream(conf).rdbuf();
  std::string yaml = text.str();
  const std::string from = (work / "wal").generic_string();
  yaml.replace(yaml.find(from), from.size(), small + "/wal");
  std::ofstream(conf, std::ios::trunc) << yaml;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("wal_full", work) == 0);
    server.Kill();
  }
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    REQUIRE(RunPhase("wal_full_check", work) == 0);
    server.Kill();
  }
  if (ctp::SystemInfo::Getenv("HOLD_TEST_KEEP").empty()) fs::remove_all(work);
}

TEST_CASE("extent hold: snapshots taken at once both land, none lost",
          "[extent_hold]") {
  REQUIRE(RunSnapRace(false) == 0);
}

TEST_CASE("extent hold: overlapping snapshots lose blobs without the guard",
          "[extent_hold]") {
  // The control: both snapshots build in the same temp file; the second
  // truncates it under the first, the first's close writes its bytes over
  // the second's published snapshot, and the WAL the second compacted no
  // longer holds the blobs that only the second recorded.
  const int rc = RunSnapRace(true);
#ifdef _WIN32
  // Windows refuses the second's rename, and RunSnapRace checked that it
  // did: that snapshot is lost, but it need not cost a blob.
  std::printf("SNAP-RACE control: check phase rc=%d\n", rc);
#else
  REQUIRE(rc != 0);
#endif
}

/**
 * Run the reclaim race phase on a fresh daemon.
 * @param control the hook that restores the old retry rule, or empty
 * @return the phase's exit code
 */
int RunReclaimRace(const char *control) {
  const fs::path work = Prepare();
  ctp::SystemInfo::Setenv("CLIO_TEST_RECLAIM_RACE", "1", 1);
  if (control != nullptr) ctp::SystemInfo::Setenv(control, "1", 1);
  int rc = -1;
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    rc = RunPhase("reclaim_race", work);
    server.Kill();
  }
  if (control != nullptr) ctp::SystemInfo::Unsetenv(control);
  ctp::SystemInfo::Unsetenv("CLIO_TEST_RECLAIM_RACE");
  fs::remove_all(work);
  return rc;
}

TEST_CASE("extent hold: an allocation that failed during a reclaim retries",
          "[extent_hold]") {
  REQUIRE(RunReclaimRace(nullptr) == 0);
}

TEST_CASE("extent hold: the reclaim race check fails without the retry",
          "[extent_hold]") {
  // The control: retrying only while bytes are held (as before) leaves the
  // puts that failed inside the reclaim with no space.
  REQUIRE(RunReclaimRace("CLIO_TEST_NO_ALLOC_RETRY") != 0);
}

/**
 * Three daemons on one store: 8 WAL shards (records in several), then 1
 * shard (deletes, a snapshot that truncates), then the default. A shard
 * the second run did not open must not replay its records over the
 * snapshot.
 * @param hooks test hooks to set for all three runs
 * @return the check phase's exit code
 */
int RunShardCount(const std::vector<const char *> &hooks) {
  const fs::path work = Prepare();
  // Tiny, so the snapshot truncates the shards whatever they hold.
  std::ofstream(ctp::SystemInfo::Getenv("CLIO_SERVER_CONF"), std::ios::app)
      << "      transaction_log_capacity: 64b\n";
  for (const char *h : hooks) ctp::SystemInfo::Setenv(h, "1", 1);
  int rc = -1;
  {
    clio::run::test::RuntimeServer server;
    ctp::SystemInfo::Setenv("CLIO_TEST_WAL_SHARDS", "8", 1);
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("shard_put", work) == 0);
    server.Kill();
  }
  // Records past shard 0, or the check proves nothing. Which worker logs a
  // put is up to the scheduler; if only shard 0 got any, swap it with shard
  // 1 -- the same store, had the workers been numbered the other way.
  {
    const fs::path s0 = work / "wal.blob.0", s1 = work / "wal.blob.1";
    const fs::path tmp = work / "wal.blob.swap";
    if (WalEnd(s1) <= 64 && WalEnd(s0) > 64) {
      fs::rename(s0, tmp);
      fs::rename(s1, s0);
      fs::rename(tmp, s1);
    }
  }
  int later = 0;
  for (int i = 1; i < 8; ++i) {
    const fs::path p = work / ("wal.blob." + std::to_string(i));
    if (fs::exists(p) && WalEnd(p) > 64) ++later;
  }
  INFO("blob shards past 0 holding records: " << later);
  REQUIRE(later > 0);
  {
    // Fewer than the store has, through the setting a user would change.
    ctp::SystemInfo::Unsetenv("CLIO_TEST_WAL_SHARDS");
    std::ofstream(ctp::SystemInfo::Getenv("CLIO_SERVER_CONF"), std::ios::app)
        << "      metadata_log_shards: 1\n";
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    REQUIRE(RunPhase("shard_delete", work) == 0);
    server.Kill();
  }
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/true);
    rc = RunPhase("shard_check", work);
    server.Kill();
  }
  for (const char *h : hooks) ctp::SystemInfo::Unsetenv(h);
  if (ctp::SystemInfo::Getenv("HOLD_TEST_KEEP").empty()) fs::remove_all(work);
  return rc;
}

TEST_CASE("extent hold: a WAL shard a later run did not open stays covered",
          "[extent_hold]") {
  REQUIRE(RunShardCount({}) == 0);
}

TEST_CASE("extent hold: the shard-count check fails when shards are dropped",
          "[extent_hold]") {
  // The control: opening only as many shards as workers, as before, leaves
  // the first run's records in shards the snapshot never truncates, and
  // without the snapshot's covered seq the deleted blobs come back.
  REQUIRE(RunShardCount({"CLIO_TEST_WAL_WORKER_SHARDS_ONLY",
                         "CLIO_TEST_NO_COVERED_SEQ"}) != 0);
}

TEST_CASE("extent hold: replay skips what the snapshot covers on a shard "
          "left unopened", "[extent_hold]") {
  // A shard goes unopened (the old count), but the snapshot records the seq
  // it covers and replay skips the shard's older records (#1646).
  REQUIRE(RunShardCount({"CLIO_TEST_WAL_WORKER_SHARDS_ONLY"}) == 0);
}

TEST_CASE("sync result: a lost node does not hide a failed write (#1722)",
          "[sync_rc]") {
  using clio::cte::core::kSyncIoRc;
  using clio::cte::core::kSyncNoSpaceRc;
  using clio::cte::core::SyncTagTask;
  const auto lost =
      static_cast<clio::run::u32>(clio::run::kRun2RunNetworkTimeoutRC);
  // A broadcast's result, merged from its nodes' answers in this order.
  const auto merged = [](const std::vector<clio::run::u32> &answers) {
    SyncTagTask origin;
    for (const clio::run::u32 rc : answers) {
      SyncTagTask replica;
      replica.SetReturnCode(rc);
      origin.AggregateOut(ctp::ipc::FullPtr<clio::run::Task>(
          static_cast<clio::run::Task *>(&replica)));
    }
    return origin.ResultRc();
  };
  REQUIRE(merged({0, 0}) == 0);
  REQUIRE(merged({0, lost}) == lost);
  REQUIRE(merged({kSyncIoRc, lost}) == kSyncIoRc);
  REQUIRE(merged({lost, kSyncIoRc}) == kSyncIoRc);
  REQUIRE(merged({kSyncNoSpaceRc, lost}) == kSyncNoSpaceRc);
  REQUIRE(merged({kSyncIoRc, kSyncNoSpaceRc}) == kSyncIoRc);
  // A node found dead later writes its code over the merged one.
  SyncTagTask origin, failed;
  failed.SetReturnCode(kSyncIoRc);
  origin.AggregateOut(ctp::ipc::FullPtr<clio::run::Task>(
      static_cast<clio::run::Task *>(&failed)));
  origin.SetReturnCode(lost);
  REQUIRE(origin.ResultRc() == kSyncIoRc);
}

TEST_CASE("sync result: every client reports a failed write once (#1732)",
          "[sync_rc]") {
  using clio::cte::core::KnownFailures;
  using clio::cte::core::SyncTagTask;
  const clio::cte::core::TagId tag(1, 2), other(1, 3);
  const clio::run::u64 a1 = (1ull << 48) | 10, a2 = (1ull << 48) | 11;
  const clio::run::u64 b1 = (2ull << 48) | 10;
  KnownFailures one, two;
  REQUIRE(one.Of(tag).empty());
  REQUIRE(one.Add(tag, a1));
  REQUIRE(!one.Add(tag, a1));
  REQUIRE(two.Add(tag, a1));  // the other client has not reported it
  REQUIRE(one.Add(tag, b1));
  REQUIRE(one.Of(tag).size() == 2);
  REQUIRE(one.Add(tag, a2));  // a node's next failure replaces its last
  REQUIRE(one.Of(tag).size() == 2);
  REQUIRE(!one.Add(tag, a2));
  // One without a loss is kept next to the node's loss, not in its place.
  const clio::run::u64 a3 = clio::cte::core::kFailureNoLoss | (1ull << 48) | 12;
  REQUIRE(one.Add(tag, a3));
  REQUIRE(one.Of(tag).size() == 3);
  REQUIRE(!one.Add(tag, a2));
  REQUIRE(!one.Add(tag, a3));
  REQUIRE(one.Of(other).empty());
  // A broadcast hands the caller the failures of all nodes.
  SyncTagTask origin;
  for (const clio::run::u64 id : {a1, b1}) {
    SyncTagTask replica;
    replica.failures_.push_back(id);
    origin.AggregateOut(ctp::ipc::FullPtr<clio::run::Task>(
        static_cast<clio::run::Task *>(&replica)));
  }
  REQUIRE(origin.failures_ == std::vector<clio::run::u64>({a1, b1}));
}

// Not part of the ctest run: prints rates (CLIO_TEST_NO_EXTENT_HOLD=1 in the
// environment gives the numbers without the hold).
TEST_CASE("extent hold: put, overwrite and delete rates", "[hold_rate]") {
  const fs::path work = Prepare();
  {
    clio::run::test::RuntimeServer server;
    StartDaemon(&server, work, /*recover=*/false);
    REQUIRE(RunPhase("rate", work) == 0);
    server.Kill();
  }
  {
    // Closed before the remove below: Windows does not delete an open file.
    std::ifstream in(work / "phase_rate.log");
    std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("RATE", 0) == 0) std::printf("%s\n", line.c_str());
    }
  }
  fs::remove_all(work);
}

SIMPLE_TEST_MAIN()
