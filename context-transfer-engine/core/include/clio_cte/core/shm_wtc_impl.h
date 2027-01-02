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
 * @file shm_wtc_impl.h
 * Inline definitions for shm_wtc.h. Included only from there.
 */

#ifndef CLIO_CTE_CORE_SHM_WTC_IMPL_H_
#define CLIO_CTE_CORE_SHM_WTC_IMPL_H_

#include <algorithm>
#include <bit>
#include <cmath>

#include <csignal>
#include <cstdlib>
#include <mutex>
#include <set>

#include <clio_ctp/introspect/system_info.h>
#include <clio_ctp/lightbeam/event_manager.h>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <clio_ctp/util/config_parse.h>
#include <clio_runtime/bdev/transports/mem_bdev_transport.h>

namespace clio::cte::core::wtc {

/** Sleep between polls of a contended lock or a full queue (us). Slept with
 *  SystemInfo::SleepForUs, not std::this_thread::sleep_for, which on
 *  Windows rounds up to the 15.6 ms timer tick (300x the intent). */
inline constexpr size_t kWaitPollUs = 50;

/** RAII stripe/tag/data lock (View::LockStripe). */
class Guard {
 public:
  Guard(View *v, ctp::TimedMutex &m) : m_(m), id_(v->LockStripe(m)) {}
  ~Guard() { m_.Unlock(id_); }
  Guard(const Guard &) = delete;
  Guard &operator=(const Guard &) = delete;

 private:
  ctp::TimedMutex &m_;
  u64 id_;
};

namespace detail {

/** Fault injection (CLIO_WTC_CRASH_AT=<point>[:<n>]): SIGKILL the calling
 *  process the n-th time (default 1st) it reaches <point>, to test crash
 *  repair. Read once per process; costs one branch when unset. */
enum CrashPoint : int {
  kCpNone = 0,
  kCpPutLocked,     /**< TryPut: entry journaled, nothing committed */
  kCpPutCommitted,  /**< TryPut: wbegin_ raised, lock still held */
  kCpPutCopy,       /**< TryPut: lock released, half the bytes copied */
  kCpPutCopied,     /**< TryPut: bytes copied, seqlock closed, unpublished */
  kCpPutPublished,  /**< TryPut: published, journal not yet idle */
  kCpGetPinned,     /**< TryGet: pinned, lock held */
  kCpGetCopy,       /**< TryGet: copying out */
  kCpGrow,          /**< growth: runs leased, zero-fill not done */
  kCpAlloc,         /**< AllocRunsLocked: data lock held, runs half-taken */
};

struct CrashCfg {
  int point_ = kCpNone;
  std::atomic<u64> left_{0};
};

inline CrashCfg &Crash() {
  static CrashCfg *cfg = []() {
    auto *c = new CrashCfg();
    const char *env = std::getenv("CLIO_WTC_CRASH_AT");
    if (env == nullptr || *env == '\0') return c;
    static const char *kNames[] = {"",          "put_locked", "put_committed",
                                   "put_copy",  "put_copied", "put_published",
                                   "get_pinned", "get_copy",  "grow", "alloc"};
    std::string v(env);
    const size_t colon = v.find(':');
    const std::string name = v.substr(0, colon);
    for (int i = 1; i < static_cast<int>(sizeof(kNames) / sizeof(kNames[0]));
         ++i) {
      if (name == kNames[i]) c->point_ = i;
    }
    c->left_.store(colon == std::string::npos
                       ? 1
                       : std::strtoull(v.c_str() + colon + 1, nullptr, 10));
    return c;
  }();
  return *cfg;
}

/** Die here if CLIO_WTC_CRASH_AT names this point and its count runs out. */
inline void CrashPointHit(int point) {
  CrashCfg &c = Crash();
  if (c.point_ != point) return;
  if (c.left_.fetch_sub(1) == 1) {
    // Die with no cleanup, as a crashed client does.
#if defined(SIGKILL)
    ::raise(SIGKILL);
#else
    std::_Exit(137);  // no SIGKILL (Windows)
#endif
  }
}

/** Segments mapped in this process (by root address): a thread retiring
 *  its slots at exit touches only segments still mapped.
 *
 *  Guards Mapped(). Leaked on purpose, like the set it guards: it is locked
 *  by View::Detach and ~SlotCache, which run from the runtime's atexit
 *  finalize (the cache container's View) and from thread exits -- both
 *  after a function-local static mutex constructed later than that atexit
 *  registration has already been destroyed. glibc tolerates locking a
 *  destroyed pthread mutex; macOS libc++ throws system_error (EINVAL).
 *  @return the process-wide mutex over Mapped() (never destroyed) */
inline std::mutex &MappedMu() {
  static std::mutex *mu = new std::mutex();
  return *mu;
}
inline std::set<const Root *> &Mapped() {
  static std::set<const Root *> *roots = new std::set<const Root *>();
  return *roots;  // leaked: thread exits may follow static destruction
}

/** This thread's slot in each segment it wrote to (a few at most). */
struct SlotCache {
  struct Entry {
    const Root *root_ = nullptr;
    u64 format_id_ = 0;
    ThreadSlot *slot_ = nullptr;
    unsigned gen_ = 0;
  };
  static constexpr int kEntries = 4;
  Entry e_[kEntries];
  /** Retire this thread's slots: the runtime frees each once drained. */
  ~SlotCache() {
    std::lock_guard<std::mutex> g(MappedMu());
    const unsigned gen = ctp::detail::ProcIdentityGen();
    for (Entry &x : e_) {
      if (x.slot_ != nullptr && x.gen_ == gen && Mapped().count(x.root_) &&
          x.root_->format_id_ == x.format_id_) {
        u32 owned = kThreadOwned;
        x.slot_->state_.compare_exchange_strong(owned, kThreadRetiring);
      }
    }
  }
};

inline SlotCache &MySlotCache() {
  static thread_local SlotCache cache;
  return cache;
}

/** The journal of the operation this thread has in progress (or null). */
inline ThreadSlot *&CurJournal() {
  static thread_local ThreadSlot *cur = nullptr;
  return cur;
}

/** Kernel thread id of the caller (0 where unavailable). */
inline u64 ThreadId() {
#if defined(__linux__)
  return static_cast<u64>(::syscall(SYS_gettid));
#else
  return 0;
#endif
}

}  // namespace detail

/**
 * Journal one operation of the calling thread for its whole scope: opens it
 * (fields cleared, then op_ published) and closes it (op_ idle) on exit.
 * A null slot (the runtime without one) journals nothing.
 */
class JournalScope {
 public:
  JournalScope(ThreadSlot *t, u32 kind, u32 op, u32 stripe) : t_(t) {
    if (t_ == nullptr) return;
    t_->jslot_.store(kJNone, std::memory_order_relaxed);
    t_->jvictim_.store(kJNone, std::memory_order_relaxed);
    t_->jkind_.store(kind, std::memory_order_relaxed);
    t_->jstripe_.store(stripe, std::memory_order_relaxed);
    t_->op_.store(op, std::memory_order_release);
    detail::CurJournal() = t_;
  }
  ~JournalScope() {
    if (t_ == nullptr) return;
    t_->op_.store(kJIdle, std::memory_order_release);
    detail::CurJournal() = nullptr;
  }
  JournalScope(const JournalScope &) = delete;
  JournalScope &operator=(const JournalScope &) = delete;

 private:
  ThreadSlot *t_;
};

/**
 * Journal the entry an operation is about to change or pin (its stripe lock
 * held): its wbegin_ first, then the slot, so a recorded slot always has
 * its "before" value.
 */
inline void JotSlot(const BlobEntry *e, u32 slot) {
  ThreadSlot *t = detail::CurJournal();
  if (t == nullptr) return;
  t->jwbegin_.store(e->wbegin_.load(std::memory_order_acquire),
                    std::memory_order_relaxed);
  t->jslot_.store(slot, std::memory_order_release);
}

/** Journal the entry an eviction is about to release (its lock held). */
inline void JotVictim(u32 slot) {
  ThreadSlot *t = detail::CurJournal();
  if (t != nullptr) t->jvictim_.store(slot, std::memory_order_release);
}

inline bool View::Format(const std::string &name,
                         const ctp::ipc::MemoryBackendId &backend_id,
                         const Limits &lim, u32 node_id) {
  seg_size_ = lim.seg_size_;
  if (!backend_.shm_init(backend_id, seg_size_, name)) {
    return false;
  }
  // Map every page of the segment now (MADV_POPULATE_WRITE: maps, never
  // alters contents): otherwise each first write to a 4 KiB page faults in
  // the writing client, ~256 faults per MiB absorbed.
  ctp::SystemInfo::BulkFaultParallel(backend_.data_, backend_.data_capacity_);
  owner_ = true;
  mapped_ = true;
  alloc_ = backend_.MakeAlloc<WtcAlloc>();
  if (alloc_ == nullptr) {
    return false;
  }
  base_ = alloc_->GetBackendData();
  auto root_o = alloc_->AllocateOffset(sizeof(Root));
  if (root_o.IsNull()) {
    return false;
  }
  root_off_ = root_o.load();
  root_ = reinterpret_cast<Root *>(Ptr(root_off_));
  std::memset(static_cast<void *>(root_), 0, sizeof(Root));
  root_->tag_lock_.Init();
  for (u32 i = 0; i < kStripes; ++i) {
    root_->stripes_[i].Init();
  }
  u32 sps = lim.max_blobs_ / kStripes;
  root_->slots_per_stripe_ = sps == 0 ? 1 : sps;
  root_->max_tags_ = lim.max_tags_ == 0 ? 1 : lim.max_tags_;
  root_->evict_sample_ = lim.evict_sample_ == 0 ? 1 : lim.evict_sample_;
  root_->max_fill_ = lim.max_fill_;
  root_->half_life_ns_ = lim.half_life_ns_ == 0 ? 1 : lim.half_life_ns_;
  root_->node_id_ = node_id;
  root_->md_only_ = lim.md_only_ ? 1u : 0u;

  size_t blob_bytes = sizeof(BlobEntry) * NumSlots();
  auto b = alloc_->AllocateOffset(blob_bytes);
  size_t tag_bytes = sizeof(TagEntry) * root_->max_tags_;
  auto t = alloc_->AllocateOffset(tag_bytes);
  size_t name_bytes = sizeof(NameSlot) * root_->max_tags_ * 2;
  auto nm = alloc_->AllocateOffset(name_bytes);
  // Queues take at most 1/8 of the segment: fewer, shallower ones in a
  // small cache (a full queue only sends that thread's puts to the task
  // path until the flusher drains it).
  u32 nthreads = lim.threads_ == 0 ? 1 : lim.threads_;
  u32 qdepth = std::max<u32>(kMinQueueDepth, lim.log_depth_ / nthreads);
  const u64 qbudget = seg_size_ / 8;
  while (static_cast<u64>(nthreads) * qdepth * sizeof(DirtyRange) > qbudget &&
         (qdepth > kFloorQueueDepth || nthreads > kFloorThreads)) {
    if (qdepth > kFloorQueueDepth) {
      qdepth /= 2;
    } else {
      nthreads /= 2;
    }
  }
  auto l = alloc_->AllocateOffset(sizeof(ThreadSlot) * nthreads);
  if (b.IsNull() || t.IsNull() || l.IsNull() || nm.IsNull()) {
    return false;
  }
  root_->names_off_ = nm.load();
  names_ = reinterpret_cast<NameSlot *>(Ptr(root_->names_off_));
  std::memset(static_cast<void *>(names_), 0, name_bytes);
  root_->blobs_off_ = b.load();
  root_->tags_off_ = t.load();
  root_->threads_off_ = l.load();
  root_->threads_ = nthreads;
  root_->qdepth_ = qdepth;
  blobs_ = reinterpret_cast<BlobEntry *>(Ptr(root_->blobs_off_));
  tags_ = reinterpret_cast<TagEntry *>(Ptr(root_->tags_off_));
  std::memset(static_cast<void *>(blobs_), 0, blob_bytes);
  std::memset(static_cast<void *>(tags_), 0, tag_bytes);
  std::memset(static_cast<void *>(Slots()), 0, sizeof(ThreadSlot) * nthreads);
  // One allocation for every ring: many small ones would each come from
  // the allocator's small-page arenas, which carve the heap in large steps.
  auto rings = alloc_->AllocateOffset(sizeof(DirtyRange) * qdepth * nthreads);
  if (rings.IsNull()) return false;
  for (u32 i = 0; i < nthreads; ++i) {
    Slots()[i].ring_off_ =
        rings.load() + static_cast<u64>(i) * qdepth * sizeof(DirtyRange);
  }
  if (!lim.md_only_ && !FormatGranules(lim)) {
    return false;
  }
  root_->magic_ = Root::kMagic;
  root_->version_ = Root::kVersion;
  root_->format_id_ = NowNs() ^ (static_cast<u64>(backend_id.minor_) << 32);
  root_->ready_.store(1, std::memory_order_release);
  NoteMapped();
  return true;
}

inline bool View::FormatGranules(const Limits &lim) {
  // Granules come from leased RAM-bdev extents, or (no data pool) from the
  // rest of this segment, carved once here by the runtime. Either way a
  // client never calls the segment allocator: its free lists could not be
  // repaired after a client died inside it, where the granule bitmap can be
  // rebuilt from the entries' runs.
  const bool self = lim.extents_.empty();
  u64 gmax = 0;
  if (self) {
    gmax = seg_size_ / kGranule;  // bound: the region is smaller
  } else {
    for (const auto &x : lim.extents_) gmax += x.second / kGranule;
  }
  if (gmax == 0 || gmax > 0xFFFFFFFFull) return false;
  const u64 words = (gmax + 63) / 64;
  auto go = alloc_->AllocateOffset(sizeof(u64) * gmax);
  auto fb = alloc_->AllocateOffset(sizeof(u64) * words);
  auto bb = alloc_->AllocateOffset(sizeof(u64) * words);
  auto rs = alloc_->AllocateOffset(sizeof(RunSet) * NumSlots());
  auto ow = alloc_->AllocateOffset(sizeof(std::atomic<u32>) * gmax);
  if (go.IsNull() || fb.IsNull() || bb.IsNull() || rs.IsNull() ||
      ow.IsNull()) {
    return false;
  }
  std::vector<std::pair<u64, u64>> extents = lim.extents_;
  if (self) {
    // The largest region the heap still holds (large allocations are
    // carved in order, so what is left starts past the last table),
    // granule aligned.
    const u64 used = ow.load() + sizeof(std::atomic<u32>) * gmax;
    const u64 slack = std::min<u64>(kSelfSlack, seg_size_ / 64);
    u64 want = seg_size_ > used + slack ? seg_size_ - used - slack : 0;
    ctp::ipc::OffsetPtr<> region = ctp::ipc::OffsetPtr<>::GetNull();
    while (want >= 2 * kGranule) {
      region = alloc_->AllocateOffset(want);
      if (!region.IsNull()) break;
      want -= std::max<u64>(want / 64, kGranule);
    }
    if (region.IsNull()) return false;
    const u64 first = (region.load() + kGranule - 1) / kGranule * kGranule;
    const u64 bytes = (region.load() + want - first) / kGranule * kGranule;
    if (bytes / kGranule > gmax) return false;
    extents.assign(1, {first, bytes});
    root_->data_mode_ = kDataSelf;
  } else {
    root_->data_pid_ = lim.data_pid_;
    root_->data_pool_major_ = lim.data_pool_major_;
    root_->data_pool_minor_ = lim.data_pool_minor_;
    root_->data_mode_ = kDataBdev;
  }
  u64 gcount = 0;
  for (const auto &x : extents) gcount += x.second / kGranule;
  if (gcount == 0) return false;
  root_->gran_owner_off_ = ow.load();
  gran_owner_ = reinterpret_cast<std::atomic<u32> *>(Ptr(root_->gran_owner_off_));
  std::memset(static_cast<void *>(gran_owner_), 0,
              sizeof(std::atomic<u32>) * gcount);
  root_->runsets_off_ = rs.load();
  runsets_ = reinterpret_cast<RunSet *>(Ptr(root_->runsets_off_));
  std::memset(static_cast<void *>(runsets_), 0, sizeof(RunSet) * NumSlots());
  root_->gran_off_off_ = go.load();
  root_->free_bits_off_ = fb.load();
  root_->brk_bits_off_ = bb.load();
  gran_off_ = reinterpret_cast<u64 *>(Ptr(root_->gran_off_off_));
  free_bits_ = reinterpret_cast<u64 *>(Ptr(root_->free_bits_off_));
  brk_bits_ = reinterpret_cast<u64 *>(Ptr(root_->brk_bits_off_));
  std::memset(free_bits_, 0, sizeof(u64) * words);
  std::memset(brk_bits_, 0, sizeof(u64) * words);
  // Index every granule in order, and mark where one block ends and a
  // non-adjacent one begins (a run never crosses it, so its bytes are
  // contiguous).
  u64 g = 0;
  for (const auto &x : extents) {
    for (u64 k = 0; k < x.second / kGranule; ++k, ++g) {
      gran_off_[g] = x.first + k * kGranule;
      free_bits_[g / 64] |= 1ull << (g % 64);
      if (g == 0 || gran_off_[g] != gran_off_[g - 1] + kGranule) {
        brk_bits_[g / 64] |= 1ull << (g % 64);
      }
    }
  }
  root_->granules_ = gcount;
  root_->free_granules_.store(gcount);
  root_->data_cursor_ = 0;
  root_->data_lock_.Init();
  return AttachData();
}

inline bool View::Attach(const std::string &name, u64 root_off) {
  if (!backend_.shm_attach(name)) {
    return false;
  }
  mapped_ = true;
  alloc_ = backend_.AttachAlloc<WtcAlloc>();
  if (alloc_ == nullptr) {
    Detach();
    return false;
  }
  base_ = alloc_->GetBackendData();
  root_off_ = root_off;
  root_ = reinterpret_cast<Root *>(Ptr(root_off));
  if (root_->magic_ != Root::kMagic || root_->version_ != Root::kVersion ||
      root_->ready_.load(std::memory_order_acquire) != 1) {
    Detach();
    return false;
  }
  blobs_ = reinterpret_cast<BlobEntry *>(Ptr(root_->blobs_off_));
  tags_ = reinterpret_cast<TagEntry *>(Ptr(root_->tags_off_));
  names_ = reinterpret_cast<NameSlot *>(Ptr(root_->names_off_));
  if (root_->data_mode_ != 0) {
    gran_off_ = reinterpret_cast<u64 *>(Ptr(root_->gran_off_off_));
    free_bits_ = reinterpret_cast<u64 *>(Ptr(root_->free_bits_off_));
    brk_bits_ = reinterpret_cast<u64 *>(Ptr(root_->brk_bits_off_));
    runsets_ = reinterpret_cast<RunSet *>(Ptr(root_->runsets_off_));
    gran_owner_ =
        reinterpret_cast<std::atomic<u32> *>(Ptr(root_->gran_owner_off_));
    if (!AttachData()) {
      Detach();  // no bytes reachable: do not use this cache at all
      return false;
    }
    PrefaultData();
  }
  NoteMapped();
  return true;
}

inline void View::PrefaultData() {
  const char *env = std::getenv("CLIO_PREFAULT");
  if (env == nullptr || *env == '\0') {
    return;
  }
  u64 budget = std::string(env) == "0"
                   ? ~0ull
                   : static_cast<u64>(ctp::ConfigParse::ParseSize(env));
  MapExtents(budget);
}

inline void View::StartPrefault() {
  if (!Ready() || root_->data_mode_ == 0 || prefault_.joinable()) return;
  prefault_stop_.store(false);
  prefault_ = std::thread([this] { MapExtents(~0ull); });
}

inline void View::MapExtents(u64 budget) {
  // One BulkFault (MADV_POPULATE_WRITE: maps, never alters contents) per
  // stretch of granules that is contiguous in the device, in pieces so that
  // Detach never waits long.
  constexpr u64 kPiece = 64ull << 20;
  const u64 n = root_->granules_;
  u64 g = 0;
  while (g < n && budget > 0 && !prefault_stop_.load()) {
    u64 e = g + 1;
    while (e < n && (e - g) * kGranule < kPiece &&
           !((brk_bits_[e / 64] >> (e % 64)) & 1ull)) {
      ++e;
    }
    const u64 bytes = std::min((e - g) * kGranule, budget);
    ctp::SystemInfo::BulkFault(GranPtr(static_cast<u32>(g)),
                               static_cast<size_t>(bytes));
    budget -= bytes;
    g = e;
  }
}

inline bool View::AttachData() {
  if (data_mapped_) return true;
  if (root_->data_mode_ == kDataSelf) {
    data_base_ = base_;  // granules are offsets into this segment
    return true;
  }
  const clio::run::PoolId pool(root_->data_pool_major_, root_->data_pool_minor_);
  const std::string name = clio::run::bdev::MemBdevTransport::ShmSegmentName(
      root_->data_pid_, pool);
  if (!data_backend_.shm_attach(name)) return false;
  data_mapped_ = true;
  char *raw = reinterpret_cast<char *>(data_backend_.data_);
  auto *hdr =
      reinterpret_cast<clio::run::bdev::MemBdevTransport::ShmRamHeader *>(raw);
  if (raw == nullptr ||
      hdr->version_ != clio::run::bdev::MemBdevTransport::ShmRamHeader::kVersion ||
      hdr->ready_ != 1) {
    data_backend_.shm_detach();
    data_mapped_ = false;
    return false;
  }
  data_base_ = raw + hdr->data_off_;
  return true;
}

inline void View::NoteMapped() {
  std::lock_guard<std::mutex> g(detail::MappedMu());
  detail::Mapped().insert(root_);
}

inline void View::Detach() {
  if (!mapped_) {
    return;
  }
  if (prefault_.joinable()) {
    prefault_stop_.store(true);
    prefault_.join();
  }
  if (root_ != nullptr) {
    std::lock_guard<std::mutex> g(detail::MappedMu());
    detail::Mapped().erase(root_);
  }
  if (owner_) {
    if (root_ != nullptr) {
      root_->ready_.store(0, std::memory_order_release);
    }
    backend_.shm_destroy();
  } else {
    backend_.shm_detach();
  }
  if (data_mapped_) {
    data_backend_.shm_detach();  // the RAM bdev owns it: never destroyed here
    data_mapped_ = false;
  }
  data_base_ = nullptr;
  gran_off_ = nullptr;
  free_bits_ = nullptr;
  brk_bits_ = nullptr;
  runsets_ = nullptr;
  gran_owner_ = nullptr;
  mapped_ = false;
  owner_ = false;
  alloc_ = nullptr;
  base_ = nullptr;
  root_ = nullptr;
  blobs_ = nullptr;
  tags_ = nullptr;
  names_ = nullptr;
}

inline bool View::ReleaseIfUnpinnedLocked(BlobEntry *e) {
  // Pins are only ever added under the entry's stripe lock (TryPut, TryGet,
  // ReadRange, PinRange), which the caller holds: zero here stays zero.
  if (Pinned(e)) {
    return false;
  }
  ReleaseBufferLocked(e);
  return true;
}

inline void View::DropUnpendingLocked(BlobEntry *e) {
  if (ReleaseIfUnpinnedLocked(e)) {
    // Lock order stripe -> tag (the caller holds the stripe lock).
    ForgetTagCreated(e->tag_major_, e->tag_minor_);  // #1442
    e->state_ = kSlotTomb;
    return;
  }
  // A reader still copies out of the buffer: the slot cannot be reused yet.
  // Keep it live but empty (nothing served, no size known); eviction
  // reclaims it once the pin drops.
  e->flags_ &= ~(kComplete | kSizeKnown);
  e->size_ = 0;
}

inline void View::NoteAccess(BlobEntry *e) {
  const u64 now = NowNs();
  u64 last = e->last_access_ns_.load(std::memory_order_relaxed);
  if (e->hits_.load(std::memory_order_relaxed) != 0 &&
      now < last + kOneAccessNs) {
    return;
  }
  if (e->last_access_ns_.compare_exchange_strong(last, now,
                                                 std::memory_order_relaxed)) {
    e->hits_.fetch_add(1, std::memory_order_relaxed);
  }
}

inline double View::Frecency(const BlobEntry *e, u64 now) const {
  u64 last = e->last_access_ns_.load(std::memory_order_relaxed);
  double age = now > last ? static_cast<double>(now - last) : 0.0;
  double hits = static_cast<double>(e->hits_.load(std::memory_order_relaxed));
  return hits * std::exp2(-age / static_cast<double>(root_->half_life_ns_));
}

inline long View::FindLocked(u64 h, u32 major, u32 minor, const char *name,
                             size_t len) {
  u32 sps = root_->slots_per_stripe_;
  u32 stripe = StripeOf(h);
  u32 start = static_cast<u32>((h / kStripes) % sps);
  u32 probes = sps < kMaxProbe ? sps : kMaxProbe;
  for (u32 i = 0; i < probes; ++i) {
    u32 slot = stripe * sps + (start + i) % sps;
    BlobEntry *e = Slot(slot);
    if (e->state_ == kSlotEmpty) {
      return -1;
    }
    if (e->state_ == kSlotLive && e->hash_ == h && e->tag_major_ == major &&
        e->tag_minor_ == minor && e->name_len_ == len &&
        std::memcmp(e->name_, name, len) == 0) {
      return static_cast<long>(slot);
    }
  }
  return -1;
}

inline long View::FindOrInsertLocked(u64 h, u32 major, u32 minor,
                                     const char *name, size_t len,
                                     bool *inserted) {
  *inserted = false;
  long found = FindLocked(h, major, minor, name, len);
  if (found >= 0) {
    JotSlot(Slot(static_cast<u32>(found)), static_cast<u32>(found));
    return found;
  }
  u32 sps = root_->slots_per_stripe_;
  u32 stripe = StripeOf(h);
  u32 start = static_cast<u32>((h / kStripes) % sps);
  u32 probes = sps < kMaxProbe ? sps : kMaxProbe;
  for (u32 i = 0; i < probes; ++i) {
    u32 slot = stripe * sps + (start + i) % sps;
    BlobEntry *e = Slot(slot);
    if (e->state_ == kSlotLive) {
      continue;
    }
    JotSlot(e, slot);
    // Live LAST: an insert cut short is never findable.
    e->flags_ = 0;
    e->tag_major_ = major;
    e->tag_minor_ = minor;
    e->name_len_ = static_cast<u32>(len);
    e->put_flags_ = 0;
    e->hash_ = h;
    e->cap_ = 0;
    if (Extents()) RS(e)->n_ = 0;
    e->size_ = 0;
    e->valid_lo_ = e->valid_hi_ = 0;
    std::memcpy(e->name_, name, len);
    // Generations start from the clock so a dropped-and-reinserted key can
    // never match a fill snapshot taken against the old entry (ABA).
    u64 now = NowNs();
    e->write_gen_.store(now, std::memory_order_relaxed);
    e->inval_epoch_.store(now, std::memory_order_relaxed);
    e->hits_.store(0, std::memory_order_relaxed);
    e->last_access_ns_.store(now, std::memory_order_relaxed);
    e->state_ = kSlotLive;
    *inserted = true;
    return static_cast<long>(slot);
  }
  return -1;
}

inline void View::ReleaseBufferLocked(BlobEntry *e) {
  if (Extents()) FreeRuns(e);
  e->flags_ &= ~(kResident | kComplete);
  e->cap_ = 0;
  e->valid_lo_ = e->valid_hi_ = 0;
}

inline bool View::ReclaimSlotLocked(u32 stripe) {
  u32 sps = root_->slots_per_stripe_;
  u64 now = NowNs();
  BlobEntry *best = nullptr;
  double best_f = 0.0;
  for (u32 i = 0; i < sps; ++i) {
    BlobEntry *e = Slot(stripe * sps + i);
    if (e->state_ != kSlotLive || PendingOf(e) != 0 || Pinned(e)) {
      continue;
    }
    double f = Frecency(e, now);
    if (best == nullptr || f < best_f) {
      best = e;
      best_f = f;
    }
  }
  if (best == nullptr) {
    return false;
  }
  JotVictim(static_cast<u32>(best - blobs_));
  ReleaseBufferLocked(best);
  // The lower pool still holds this blob: a put that re-inserts it is not a
  // brand-new blob (#1442). Lock order stripe -> tag.
  ForgetTagCreated(best->tag_major_, best->tag_minor_);
  best->state_ = kSlotTomb;
  return true;
}

inline long View::PickVictim(u64 want_bytes) {
  const u64 n = root_->granules_;
  if (n == 0) return -1;
  const u32 want = root_->evict_sample_;
  const u64 now = NowNs();
  const u64 scan = std::min<u64>(n, kEvictScanGranules);
  // Advance by the whole window, so a stretch with nothing clean is not
  // re-walked by the next attempts.
  const u64 cursor = root_->evict_cursor_.fetch_add(scan) % n;
  long best = -1;
  double best_f = 0.0;
  long fit = -1;  // best candidate whose buffer alone can hold want_bytes
  double fit_f = 0.0;
  u32 seen = 0;
  u32 owners = 0;
  u32 last = 0;  // owners are slot + 1; 0 = free
  // Approximate frecency: sample clean entries from a rotating cursor (reads
  // here are unlocked hints, re-verified under the lock). The walk is over
  // the data granules' owners, not the entry table: every owner holds bytes,
  // while most of a large table's slots hold none, and touching those cost a
  // cache miss each. Bounded: with few clean entries an unbounded walk visits
  // every owner on each allocation attempt (holding a stripe lock).
  // When the sample holds no buffer that alone fits the request, keep
  // walking (same bound) for one: evicting it frees room at once, where a
  // small victim needs a window eviction and a merge, which can fail.
  for (u64 k = 0;
       k < scan && owners < kEvictScanMax && (seen < want || fit < 0); ++k) {
    const u32 o = gran_owner_[(cursor + k) % n].load(std::memory_order_relaxed);
    if (o == 0 || o == last || o > NumSlots()) continue;
    last = o;
    ++owners;
    const long slot = static_cast<long>(o) - 1;
    BlobEntry *e = Slot(o - 1);
    if (e->state_ != kSlotLive || !(e->flags_ & kResident) ||
        PendingOf(e) != 0 || Pinned(e)) {
      continue;
    }
    const double f = Frecency(e, now);
    if (seen < want) {
      ++seen;
      if (best < 0 || f < best_f) {
        best = slot;
        best_f = f;
      }
    }
    if (e->cap_ >= want_bytes && (fit < 0 || f < fit_f)) {
      fit = slot;
      fit_f = f;
    }
  }
  return fit >= 0 ? fit : best;
}

inline bool View::EvictSlot(u32 held_stripe, u32 slot) {
  u32 stripe = slot / root_->slots_per_stripe_;
  ctp::TimedMutex &m = root_->stripes_[stripe];
  bool own = stripe == held_stripe;
  // Journaled before locking: a victim stripe a dead thread holds is found
  // by its lock, and this names the entry inside it.
  JotVictim(slot);
  const u64 id = own ? 0 : m.TryLock();
  if (!own && id == 0) {
    return false;  // contended: no progress
  }
  BlobEntry *e = Slot(slot);
  bool evicted = false;
  if (e->state_ == kSlotLive && (e->flags_ & kResident) &&
      PendingOf(e) == 0 && !Pinned(e)) {
    ReleaseBufferLocked(e);
    root_->stats_.evictions_.fetch_add(1, std::memory_order_relaxed);
    evicted = true;
  }
  if (!own) {
    m.Unlock(id);
  }
  return evicted;
}

inline Status View::EnsureCapacityLocked(BlobEntry *e, u64 need,
                                         u32 stripe) {
  if ((e->flags_ & kResident) && e->cap_ >= need) {
    return Status::kOk;
  }
  // Never wait for the pin here: the flusher's zero-copy pin is released
  // only after the blob's home acks, and the home acks only after an
  // Invalidate on this node takes this stripe lock (a distributed
  // deadlock). Refuse untouched; the caller retries without the lock.
  if (Pinned(e)) {
    return Status::kBusy;
  }
  if (!Extents()) {
    return Status::kNoSpace;  // metadata only: no bytes are held
  }
  // Grow by appending runs: the bytes already held never move.
  if (!(e->flags_ & kResident)) {
    if (RS(e)->n_ != 0) FreeRuns(e);  // leftovers: never leak them
    RS(e)->n_ = 0;
    e->cap_ = 0;
  }
  const u64 have = e->cap_;
  u64 want = need - have;
  if (have != 0 && want < have / 2) want = have / 2;  // amortize appends
  const u64 add = (want + kGranule - 1) / kGranule;
  // Pinned so an eviction in this stripe never picks the entry itself.
  e->pins_.fetch_add(1, std::memory_order_acq_rel);
  const bool ok = AllocRunsEvicting(e, add, stripe);
  e->pins_.fetch_sub(1, std::memory_order_acq_rel);
  if (!ok) {
    return Status::kNoSpace;
  }
  detail::CrashPointHit(detail::kCpGrow);
  // The new granules are not zeroed here: a put that starts deep inside a
  // blob would otherwise zero (and fault in) every byte before it. Bytes
  // never written are never served (reads stay inside the written range,
  // or inside size_ of a kComplete blob, whose gaps TryPut zeroes).
  e->flags_ |= kResident;
  return Status::kOk;
}

inline void View::KeepCompleteLocked(BlobEntry *e, u64 off) {
  if (!(e->flags_ & kComplete) || off <= e->size_) return;
  // A complete blob answers any read inside size_, so the bytes between its
  // end and this write must read as zeros: zero a short gap, else stop
  // answering whole-blob reads (they take the chain, which has the zeros).
  if (off - e->size_ <= kZeroGapMax) {
    ZeroRange(e, e->size_, off);
  } else {
    e->flags_ &= ~kComplete;
  }
}

inline u64 View::NextFreeLocked(u64 from) const {
  const u64 n = root_->granules_;
  u64 step = 0;
  while (step < n) {
    const u64 g = (from + step) % n;
    const u64 bits = free_bits_[g / 64] >> (g % 64);
    if (bits == 0) {
      step += 64 - g % 64;  // rest of this word is used
      continue;
    }
    const u64 hit = g + static_cast<u64>(std::countr_zero(bits));  // MSVC too
    if (hit < n) return hit;
    step += n - g;  // past the end: wrap to granule 0
  }
  return n;
}

inline bool View::AllocRunsLocked(BlobEntry *e, u64 add) {
  const u64 n = root_->granules_;
  auto is_free = [this](u64 g) {
    return (free_bits_[g / 64] >> (g % 64)) & 1ull;
  };
  auto is_brk = [this](u64 g) { return (brk_bits_[g / 64] >> (g % 64)) & 1ull; };
  const u32 owner = static_cast<u32>(e - blobs_) + 1;
  auto mark = [this, owner](u64 g, u64 len, bool free) {
    for (u64 k = 0; k < len; ++k) {
      const u64 x = g + k;
      if (free) {
        free_bits_[x / 64] |= 1ull << (x % 64);
        gran_owner_[x].store(0, std::memory_order_relaxed);
      } else {
        free_bits_[x / 64] &= ~(1ull << (x % 64));
        gran_owner_[x].store(owner, std::memory_order_relaxed);
      }
    }
  };
  if (add == 0) return true;
  if (add > root_->free_granules_.load()) return false;
  // Saved so a failed call leaves the entry exactly as it was.
  const u32 runs0 = RS(e)->n_;
  const Run tail0 = runs0 > 0 ? RS(e)->r_[runs0 - 1] : Run{0, 0};
  std::pair<u64, u64> taken[kInlineRuns + 1];
  u32 ntaken = 0;
  u64 need = add;
  u64 cursor = root_->data_cursor_;
  u64 scanned = 0;
  while (need > 0 && scanned < n && ntaken <= kInlineRuns) {
    const u64 g = NextFreeLocked(cursor);
    if (g >= n) break;
    scanned += (g >= cursor ? g - cursor : n - cursor + g) + 1;
    u64 len = 1;
    while (len < need && g + len < n && is_free(g + len) && !is_brk(g + len)) {
      ++len;
    }
    // Extend the last run when this span continues it in the bdev.
    Run *tail = RS(e)->n_ > 0 ? &RS(e)->r_[RS(e)->n_ - 1] : nullptr;
    if (tail != nullptr && tail->g_ + tail->n_ == g && !is_brk(g)) {
      tail->n_ += static_cast<u32>(len);
    } else if (RS(e)->n_ < kInlineRuns) {
      RS(e)->r_[RS(e)->n_++] = Run{static_cast<u32>(g), static_cast<u32>(len)};
    } else {
      break;  // out of run slots
    }
    mark(g, len, false);
    detail::CrashPointHit(detail::kCpAlloc);
    taken[ntaken++] = {g, len};
    need -= len;
    cursor = (g + len) % n;
  }
  if (need > 0) {
    for (u32 i = 0; i < ntaken; ++i) mark(taken[i].first, taken[i].second, true);
    RS(e)->n_ = runs0;
    if (runs0 > 0) RS(e)->r_[runs0 - 1] = tail0;
    return false;
  }
  root_->data_cursor_ = cursor;
  root_->free_granules_.fetch_sub(add);
  e->cap_ += add * kGranule;
  return true;
}

inline bool View::AllocRunsEvicting(BlobEntry *e, u64 add, u32 stripe) {
  const u64 want = add * kGranule;
  for (u32 round = 0; round < kAllocRounds; ++round) {
    {
      Guard g(this, root_->data_lock_);
      if (AllocRunsLocked(e, add)) return true;
    }
    // The entry itself is pinned, so it is never its own victim.
    long v = PickVictim(want);
    if (v < 0) return false;  // nothing clean: the put writes around
    if (Slot(static_cast<u32>(v))->cap_ >= want) {
      // Its runs alone hold the request (at most kInlineRuns of them).
      EvictSlot(stripe, static_cast<u32>(v));
      continue;
    }
    EvictGranWindow(stripe, add);
  }
  return false;
}

inline void View::EvictGranWindow(u32 held_stripe, u64 span) {
  const u64 n = root_->granules_;
  if (span > n) span = n;
  u64 start = root_->evict_gcursor_.fetch_add(span) % n;
  if (start + span > n) start = n - span;
  u32 last = 0;  // owners are slot + 1; 0 = free
  for (u64 k = 0; k < span; ++k) {
    const u64 g = start + k;
    if (k > 0 && ((brk_bits_[g / 64] >> (g % 64)) & 1ull)) break;  // new block
    const u32 o = gran_owner_[g].load(std::memory_order_relaxed);
    if (o == 0 || o == last) continue;
    last = o;
    EvictSlot(held_stripe, o - 1);  // re-verified under its lock
  }
  Guard g(this, root_->data_lock_);
  root_->data_cursor_ = start;  // next fit starts at the freed window
}

inline void View::FreeRuns(BlobEntry *e) {
  if (RS(e)->n_ != 0) {
    Guard g(this, root_->data_lock_);
    u64 freed = 0;
    for (u32 r = 0; r < RS(e)->n_; ++r) {
      for (u64 k = 0; k < RS(e)->r_[r].n_; ++k) {
        const u64 gr = RS(e)->r_[r].g_ + k;
        free_bits_[gr / 64] |= 1ull << (gr % 64);
        gran_owner_[gr].store(0, std::memory_order_relaxed);
      }
      freed += RS(e)->r_[r].n_;
    }
    root_->free_granules_.fetch_add(freed);
  }
  RS(e)->n_ = 0;
  e->cap_ = 0;
}

inline void View::CopyIn(BlobEntry *e, u64 off, const char *src, u64 n) {
  u64 pos = 0;
  for (u32 r = 0; r < RS(e)->n_ && n > 0; ++r) {
    const u64 rb = static_cast<u64>(RS(e)->r_[r].n_) * kGranule;
    if (off < pos + rb) {
      const u64 intra = off - pos;
      const u64 chunk = std::min(rb - intra, n);
      std::memcpy(GranPtr(RS(e)->r_[r].g_) + intra, src, chunk);
      src += chunk;
      off += chunk;
      n -= chunk;
    }
    pos += rb;
  }
}

inline void View::CopyOut(const BlobEntry *e, u64 off, char *dst, u64 n) const {
  u64 pos = 0;
  for (u32 r = 0; r < RS(e)->n_ && n > 0; ++r) {
    const u64 rb = static_cast<u64>(RS(e)->r_[r].n_) * kGranule;
    if (off < pos + rb) {
      const u64 intra = off - pos;
      const u64 chunk = std::min(rb - intra, n);
      std::memcpy(dst, GranPtr(RS(e)->r_[r].g_) + intra, chunk);
      dst += chunk;
      off += chunk;
      n -= chunk;
    }
    pos += rb;
  }
}

inline void View::ZeroRange(BlobEntry *e, u64 from, u64 to) {
  if (to <= from) return;
  u64 pos = 0;
  for (u32 r = 0; r < RS(e)->n_ && from < to; ++r) {
    const u64 rb = static_cast<u64>(RS(e)->r_[r].n_) * kGranule;
    if (from < pos + rb) {
      const u64 intra = from - pos;
      const u64 chunk = std::min(rb - intra, to - from);
      std::memset(GranPtr(RS(e)->r_[r].g_) + intra, 0, chunk);
      from += chunk;
    }
    pos += rb;
  }
}

inline bool View::HomeDown(u32 tag_major, u32 tag_minor, const char *name,
                           size_t name_len) const {
  if (root_ == nullptr) return false;
  const u64 dead = root_->dead_homes_.load(std::memory_order_acquire);
  if (dead == 0) return false;
  const u32 n = root_->num_homes_.load(std::memory_order_acquire);
  if (n <= 1) return false;
  // The core's owner hash (BlobHash) over the pool's containers.
  std::hash<std::string> sh;
  std::hash<u32> uh;
  u32 h = static_cast<u32>(uh(tag_major));
  h ^= static_cast<u32>(uh(tag_minor)) + 0x9e3779b9 + (h << 6) + (h >> 2);
  h ^= static_cast<u32>(sh(std::string(name, name_len))) + 0x9e3779b9 +
       (h << 6) + (h >> 2);
  const u32 home = h % n;
  return home < 64 && ((dead >> home) & 1u) != 0;
}

inline void View::SetDeadHomes(u32 num_homes, u64 dead_mask) {
  if (root_ == nullptr) return;
  const u64 was = root_->dead_homes_.load(std::memory_order_acquire);
  root_->num_homes_.store(num_homes, std::memory_order_release);
  root_->dead_homes_.store(dead_mask, std::memory_order_release);
  const u64 newly = dead_mask & ~was;
  if (newly == 0 || MdOnly()) return;
  const u32 sps = root_->slots_per_stripe_;
  for (u32 stripe = 0; stripe < kStripes; ++stripe) {
    Guard g(this, root_->stripes_[stripe]);
    for (u32 i = 0; i < sps; ++i) {
      BlobEntry *e = Slot(stripe * sps + i);
      if (e->state_ != kSlotLive ||
          !HomeDown(e->tag_major_, e->tag_minor_, e->name_, e->name_len_)) {
        continue;
      }
      e->flags_ &= ~(kComplete | kSizeKnown);
      e->valid_lo_ = e->valid_hi_ = 0;  // pending bytes still flush
      e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
      if (PendingOf(e) == 0) ReleaseIfUnpinnedLocked(e);
      root_->stats_.invalidations_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

inline void View::InvalidateAll() {
  if (root_ == nullptr) return;
  {
    Guard g(this, root_->tag_lock_);
    root_->tag_inval_seq_.fetch_add(1, std::memory_order_acq_rel);
    for (u32 i = 0; i < root_->max_tags_; ++i) {
      TagEntry *t = tags_ + i;
      if (t->state_ != kSlotLive) continue;
      UnindexNameLocked(t);
      t->flags_ &= ~kTagAttrValid;
    }
  }
  const u32 sps = root_->slots_per_stripe_;
  for (u32 stripe = 0; stripe < kStripes; ++stripe) {
    Guard g(this, root_->stripes_[stripe]);
    for (u32 i = 0; i < sps; ++i) {
      BlobEntry *e = Slot(stripe * sps + i);
      if (e->state_ != kSlotLive) continue;
      e->flags_ &= ~(kComplete | kSizeKnown);
      e->valid_lo_ = e->valid_hi_ = 0;  // pending bytes still flush
      e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
      if (PendingOf(e) == 0) ReleaseIfUnpinnedLocked(e);
    }
  }
  root_->stats_.invalidations_.fetch_add(1, std::memory_order_relaxed);
}

inline Status View::TryPut(u32 tag_major, u32 tag_minor, const char *name,
                           size_t name_len, u64 off, u64 size,
                           const char *src, u32 put_flags, bool may_block) {
  if (name_len > kMaxBlobName) {
    return Status::kTooLong;
  }
  const bool new_blob = (put_flags & kPutNewBlobHint) != 0;
  put_flags &= ~kPutNewBlobHint;
  if (MdOnly() || (put_flags & ~kPerBlobPutFlags) != 0 || TierFull() ||
      HomeDown(tag_major, tag_minor, name, name_len)) {
    root_->stats_.put_miss_.fetch_add(1, std::memory_order_relaxed);
    return Status::kMiss;  // not expressible here: take the task path
  }
  ThreadSlot *me = MySlot();
  if (me == nullptr) {
    root_->stats_.put_miss_.fetch_add(1, std::memory_order_relaxed);
    return Status::kMiss;  // every thread slot taken: the task path
  }
  // Only this thread publishes into its queue, so room checked now is room
  // at the publish below.
  while (me->tail_.load(std::memory_order_relaxed) -
             me->head_.load(std::memory_order_acquire) >=
         root_->qdepth_) {
    if (!may_block) {
      root_->stats_.put_full_log_.fetch_add(1, std::memory_order_relaxed);
      return Status::kNoSpace;  // nothing touched; caller yields and retries
    }
    ctp::SystemInfo::SleepForUs(kWaitPollUs);
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  u32 stripe = StripeOf(h);
  u32 slot = 0;
  BlobEntry *dst_e = nullptr;
  u64 gen = 0;
  JournalScope js(me, kJKPut, kJStripe, stripe);
  {
    Guard g(this, root_->stripes_[stripe]);
    bool inserted = false;
    long s = FindOrInsertLocked(h, tag_major, tag_minor, name, name_len,
                                &inserted);
    if (s < 0 && ReclaimSlotLocked(stripe)) {
      s = FindOrInsertLocked(h, tag_major, tag_minor, name, name_len,
                             &inserted);
    }
    if (s < 0) {
      root_->stats_.put_full_slot_.fetch_add(1, std::memory_order_relaxed);
      return Status::kNoSpace;
    }
    slot = static_cast<u32>(s);
    BlobEntry *e = Slot(slot);
    detail::CrashPointHit(detail::kCpPutLocked);
    if (inserted) {
      e->put_flags_ = put_flags;
    } else if (e->put_flags_ != put_flags) {
      if (PendingOf(e) != 0 || (e->flags_ & kResident)) {
        return Status::kMiss;  // let the chain judge the conflicting flags
      }
      e->put_flags_ = put_flags;  // metadata-only entry: adopt
    }
    u64 need = off + size;
    const Status cap_st = EnsureCapacityLocked(e, need, stripe);
    if (cap_st == Status::kBusy) {
      root_->stats_.put_busy_.fetch_add(1, std::memory_order_relaxed);
      return Status::kBusy;  // pinned: nothing touched, retry unlocked
    }
    if (cap_st != Status::kOk) {
      root_->stats_.put_full_buf_.fetch_add(1, std::memory_order_relaxed);
      return Status::kNoSpace;
    }
    // Lock order is always stripe -> tag; nothing takes them the other way.
    // A brand-new blob: of a brand-new tag, or one the caller vouches for
    // (kPutNewBlobHint). Per blob, so a shared tag keeps it (#1550).
    if (inserted && (new_blob || TagCreated(tag_major, tag_minor))) {
      e->flags_ |= kComplete;
    }
    KeepCompleteLocked(e, off);
    if (need > e->size_) {
      e->size_ = need;
    }
    // This write's bytes are now the blob's: grow the valid range when they
    // touch it, else (disjoint) track the newest write.
    if (e->valid_hi_ > e->valid_lo_ && off <= e->valid_hi_ &&
        need >= e->valid_lo_) {
      e->valid_lo_ = std::min(e->valid_lo_, off);
      e->valid_hi_ = std::max(e->valid_hi_, need);
    } else {
      e->valid_lo_ = off;
      e->valid_hi_ = need;
    }
    gen = e->write_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    // The commit: one atomic step makes this write pending (wbegin_ -
    // retired_) and opens the seqlock. Crash repair compares it with the
    // journal's jwbegin_ to know whether it happened.
    e->wbegin_.fetch_add(1, std::memory_order_acq_rel);
    detail::CrashPointHit(detail::kCpPutCommitted);
    NoteAccess(e);
    dst_e = e;
    // Still under the lock: from here a crash is a write in copy.
    me->jtail_.store(me->tail_.load(std::memory_order_relaxed),
                     std::memory_order_relaxed);
    me->op_.store(kJCopyIn, std::memory_order_release);
  }
  // No pin: the write is pending (wbegin_ - retired_), which already keeps
  // the entry from release and eviction, and its runs never move.
  if (detail::Crash().point_ == detail::kCpPutCopy) {
    CopyIn(dst_e, off, src, size / 2);
    detail::CrashPointHit(detail::kCpPutCopy);
    CopyIn(dst_e, off + size / 2, src + size / 2, size - size / 2);
  } else {
    CopyIn(dst_e, off, src, size);
  }
  Slot(slot)->wend_.fetch_add(1, std::memory_order_release);
  detail::CrashPointHit(detail::kCpPutCopied);
  NoteLocalWrite();
  Publish(me, DirtyRange{slot, static_cast<u32>(gen), off, size});
  detail::CrashPointHit(detail::kCpPutPublished);
  root_->stats_.puts_.fetch_add(1, std::memory_order_relaxed);
  root_->stats_.put_bytes_.fetch_add(size, std::memory_order_relaxed);
  return Status::kOk;
}

inline Status View::TryGet(u32 tag_major, u32 tag_minor, const char *name,
                           size_t name_len, u64 off, u64 size, char *dst) {
  if (MdOnly()) {
    return Status::kMiss;  // no bytes cached in metadata-only mode
  }
  if (name_len > kMaxBlobName || dst == nullptr ||
      HomeDown(tag_major, tag_minor, name, name_len)) {
    return Status::kMiss;
  }
  ThreadSlot *me = MySlot();
  if (me == nullptr && !owner_) {
    return Status::kMiss;  // no journal: a client must not pin unrecorded
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  u32 stripe = StripeOf(h);
  std::atomic<u64> *why = &root_->stats_.miss_busy_;
  for (u32 attempt = 0; attempt < kTornRetries; ++attempt) {
    const BlobEntry *src = nullptr;
    BlobEntry *e = nullptr;
    u64 seq = 0;
    u64 have = 0;  // bytes of the range the buffer holds; the rest is zeros
    bool busy = false;
    JournalScope js(me, kJKRead, kJStripe, stripe);
    {
      Guard g(this, root_->stripes_[stripe]);
      long s = FindLocked(h, tag_major, tag_minor, name, name_len);
      why = &root_->stats_.miss_absent_;
      if (s >= 0) {
        e = Slot(static_cast<u32>(s));
        why = !(e->flags_ & kResident) ? &root_->stats_.miss_nonres_
                                       : &root_->stats_.miss_range_;
        // A complete blob also answers past its end: those bytes read as
        // zeros, as the core's short read returns them (#1550).
        const bool whole = (e->flags_ & kComplete) != 0;
        const bool written = off >= e->valid_lo_ && off + size <= e->valid_hi_;
        if ((e->flags_ & kResident) != 0 && (whole || written)) {
          have = written ? size
                         : (off >= e->size_ ? 0 : std::min(size, e->size_ - off));
          // wbegin_ only moves under this lock, so seq is stable here.
          seq = e->wbegin_.load(std::memory_order_acquire);
          busy = e->wend_.load(std::memory_order_acquire) != seq;
          if (!busy) {
            JotSlot(e, static_cast<u32>(s));
            e->pins_.fetch_add(1, std::memory_order_acq_rel);
            detail::CrashPointHit(detail::kCpGetPinned);
            if (me != nullptr) {
              me->op_.store(kJCopyOut, std::memory_order_release);
            }
            NoteAccess(e);
            src = e;
          }
        }
      }
    }
    if (busy) {
      why = &root_->stats_.miss_busy_;
      ctp::CpuRelax();
      continue;  // a writer is mid-copy into this buffer
    }
    if (src == nullptr) {
      break;
    }
    CopyOut(src, off, dst, have);
    if (have < size) std::memset(dst + have, 0, size - have);
    detail::CrashPointHit(detail::kCpGetCopy);
    std::atomic_thread_fence(std::memory_order_acquire);
    const bool torn = e->wbegin_.load(std::memory_order_relaxed) != seq;
    e->pins_.fetch_sub(1, std::memory_order_acq_rel);
    if (!torn) {
      root_->stats_.get_hits_.fetch_add(1, std::memory_order_relaxed);
      return Status::kOk;
    }
  }
  root_->stats_.get_misses_.fetch_add(1, std::memory_order_relaxed);
  why->fetch_add(1, std::memory_order_relaxed);
  return Status::kMiss;
}

inline Status View::TryGetSize(u32 tag_major, u32 tag_minor, const char *name,
                               size_t name_len, u64 *out_size) {
  if (name_len > kMaxBlobName ||
      HomeDown(tag_major, tag_minor, name, name_len)) {
    return Status::kMiss;
  }
  ThreadSlot *me = MySlot();
  if (me == nullptr && !owner_) {
    return Status::kMiss;  // no journal: a client takes no lock unrecorded
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  JournalScope js(me, kJKRead, kJStripe, StripeOf(h));
  Guard g(this, root_->stripes_[StripeOf(h)]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  if (s < 0) {
    return Status::kMiss;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  if (!(e->flags_ & (kComplete | kSizeKnown))) {
    return Status::kMiss;
  }
  *out_size = e->size_;
  return Status::kOk;
}

inline void View::KickFlusher() const {
  if (root_ == nullptr) return;
  const i32 tid = root_->flusher_tid_.load(std::memory_order_acquire);
  const i32 pid = root_->flusher_pid_.load(std::memory_order_relaxed);
  if (tid <= 0 || pid <= 0) return;
  // The worker's event loop wakeup, wherever the runtime runs: tgkill +
  // signalfd on Linux, the thread's wake socket on macOS, its named event on
  // Windows. A thread that already exited makes this fail, which is harmless.
  (void)ctp::lbm::EventManager::Signal(pid, tid);
}

inline u32 View::BlobPending(u32 tag_major, u32 tag_minor, const char *name,
                             size_t name_len) {
  if (name_len > kMaxBlobName) {
    return 0;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  Guard g(this, root_->stripes_[StripeOf(h)]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  return s < 0 ? 0 : PendingOf(Slot(static_cast<u32>(s)));
}

inline TagEntry *View::FindTagLocked(u32 major, u32 minor, bool insert) {
  u32 n = root_->max_tags_;
  u64 h = KeyHash(major, minor, "", 0);
  TagEntry *free_slot = nullptr;
  for (u32 i = 0; i < n && i < kMaxProbe; ++i) {
    TagEntry *t = tags_ + (h + i) % n;
    if (t->state_ == kSlotLive && t->major_ == major && t->minor_ == minor) {
      return t;
    }
    if (t->state_ != kSlotLive && free_slot == nullptr) {
      free_slot = t;
    }
    if (t->state_ == kSlotEmpty) {
      break;
    }
  }
  if (!insert || free_slot == nullptr) {
    return nullptr;
  }
  free_slot->state_ = kSlotLive;
  free_slot->flags_ = 0;
  free_slot->major_ = major;
  free_slot->minor_ = minor;
  free_slot->sticky_rc_.store(0, std::memory_order_relaxed);
  free_slot->fail_id_ = 0;
  free_slot->owed_id_ = 0;
  free_slot->fail_rc_ = 0;
  free_slot->name_len_ = 0;
  free_slot->name_hash_ = 0;
  free_slot->attr_write_seq_ = 0;
  return free_slot;
}

inline void View::NoteTagCreated(u32 major, u32 minor) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, true);
  if (t != nullptr) {
    t->flags_ |= kTagCreated;
  }
}

inline void View::ForgetTagCreated(u32 major, u32 minor) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t != nullptr) {
    t->flags_ &= ~kTagCreated;
  }
}

inline bool View::TagCreated(u32 major, u32 minor) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  return t != nullptr && (t->flags_ & kTagCreated);
}

inline void View::SetTagError(u32 major, u32 minor, u32 rc, u64 id) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, true);
  std::atomic<u32> &slot = t != nullptr ? t->sticky_rc_ : root_->global_rc_;
  u32 expected = 0;
  if (!slot.compare_exchange_strong(expected, rc) && expected == kRcDropOwed) {
    slot.store(rc);
  }
  if (t == nullptr) return;
  if (rc == kRcDropOwed) {
    t->owed_id_ = id;
  } else {
    t->fail_id_ = id;
    t->fail_rc_ = rc;
  }
}

inline u32 View::TagFailure(u32 major, u32 minor,
                            const std::vector<u64> &known, u64 *id) {
  *id = 0;
  if (root_ == nullptr) return 0;
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t == nullptr) return 0;
  const auto fresh = [&known](u64 f) {
    return f != 0 && std::find(known.begin(), known.end(), f) == known.end();
  };
  if (fresh(t->fail_id_)) {
    *id = t->fail_id_;
    return t->fail_rc_;
  }
  if (!fresh(t->owed_id_)) return 0;
  *id = t->owed_id_;
  return kRcDropOwed;
}

inline u32 View::TakeTagError(u32 major, u32 minor) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  u32 rc = t != nullptr ? t->sticky_rc_.exchange(0) : 0;
  if (rc == 0) {
    rc = root_->global_rc_.exchange(0);
  }
  return rc;
}

inline u32 View::PeekTagError(u32 major, u32 minor) {
  if (root_ == nullptr) return 0;
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  return t != nullptr ? t->sticky_rc_.load() : 0;
}

inline void View::DropTag(u32 major, u32 minor) {
  if (root_ == nullptr) return;  // no segment: nothing cached
  Guard g(this, root_->tag_lock_);
  root_->tag_inval_seq_.fetch_add(1, std::memory_order_acq_rel);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t != nullptr) {
    UnindexNameLocked(t);
    t->state_ = kSlotTomb;
    t->flags_ = 0;
  }
}

inline NameSlot *View::FindNameLocked(u64 h, const char *name, size_t len,
                                      bool insert) {
  const u32 n = root_->max_tags_ * 2;
  NameSlot *free_slot = nullptr;
  for (u32 i = 0; i < n && i < kMaxProbe; ++i) {
    NameSlot *ns = names_ + (h + i) % n;
    if (ns->state_ == kSlotLive && ns->hash_ == h) {
      // Verify against the tag's stored name (hashes can collide).
      TagEntry *t = FindTagLocked(ns->major_, ns->minor_, false);
      if (t != nullptr && (t->flags_ & kTagNameValid) && t->name_len_ == len &&
          std::memcmp(t->name_, name, len) == 0) {
        return ns;
      }
    }
    if (ns->state_ != kSlotLive && free_slot == nullptr) {
      free_slot = ns;
    }
    if (ns->state_ == kSlotEmpty) {
      break;
    }
  }
  if (!insert || free_slot == nullptr) {
    return nullptr;
  }
  free_slot->state_ = kSlotLive;
  free_slot->hash_ = h;
  return free_slot;
}

inline void View::UnindexNameLocked(TagEntry *t) {
  if (!(t->flags_ & kTagNameValid)) {
    return;
  }
  const u32 n = root_->max_tags_ * 2;
  for (u32 i = 0; i < n && i < kMaxProbe; ++i) {
    NameSlot *ns = names_ + (t->name_hash_ + i) % n;
    if (ns->state_ == kSlotLive && ns->major_ == t->major_ &&
        ns->minor_ == t->minor_) {
      ns->state_ = kSlotTomb;
      break;
    }
    if (ns->state_ == kSlotEmpty) {
      break;
    }
  }
  t->flags_ &= ~kTagNameValid;
  t->name_len_ = 0;
}

inline bool View::FillTagName(u32 major, u32 minor, const char *name,
                              size_t len, u64 seq) {
  if (len == 0 || len > kMaxTagName) {
    return false;
  }
  Guard g(this, root_->tag_lock_);
  if (root_->tag_inval_seq_.load(std::memory_order_acquire) != seq) {
    return false;  // a drop raced the fetch: the name may be stale
  }
  const u64 h = KeyHash(0, 0, name, len);
  // A different tag cached under this name lost it (renamed away).
  NameSlot *old = FindNameLocked(h, name, len, false);
  if (old != nullptr && (old->major_ != major || old->minor_ != minor)) {
    TagEntry *ot = FindTagLocked(old->major_, old->minor_, false);
    if (ot != nullptr) UnindexNameLocked(ot);
  }
  TagEntry *t = FindTagLocked(major, minor, true);
  if (t == nullptr) {
    return false;
  }
  UnindexNameLocked(t);
  std::memcpy(t->name_, name, len);
  t->name_[len] = '\0';
  t->name_len_ = static_cast<u32>(len);
  t->name_hash_ = h;
  t->flags_ |= kTagNameValid;
  NameSlot *ns = FindNameLocked(h, name, len, true);
  if (ns == nullptr) {
    UnindexNameLocked(t);  // index full: keep the table consistent
    return false;
  }
  ns->major_ = major;
  ns->minor_ = minor;
  return true;
}

inline bool View::LookupTagByName(const char *name, size_t len, u32 *major,
                                  u32 *minor) {
  if (len == 0 || len > kMaxTagName) {
    return false;
  }
  Guard g(this, root_->tag_lock_);
  NameSlot *ns = FindNameLocked(KeyHash(0, 0, name, len), name, len, false);
  if (ns == nullptr) {
    return false;
  }
  *major = ns->major_;
  *minor = ns->minor_;
  root_->stats_.tag_hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline bool View::LookupTagName(u32 major, u32 minor, std::string *name) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t == nullptr || !(t->flags_ & kTagNameValid)) {
    return false;
  }
  name->assign(t->name_, t->name_len_);
  root_->stats_.tag_hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline void View::DropTagMeta(u32 major, u32 minor) {
  if (root_ == nullptr) return;  // no segment: nothing cached
  Guard g(this, root_->tag_lock_);
  root_->tag_inval_seq_.fetch_add(1, std::memory_order_acq_rel);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t != nullptr) {
    UnindexNameLocked(t);
    t->flags_ &= ~kTagAttrValid;
  }
}

inline bool View::FillTagAttrs(u32 major, u32 minor, const TagAttrs &a,
                               u64 seq, u64 write_seq) {
  Guard g(this, root_->tag_lock_);
  if (root_->tag_inval_seq_.load(std::memory_order_acquire) != seq ||
      root_->local_write_seq_.load(std::memory_order_acquire) != write_seq) {
    return false;  // a drop or a local write raced the fetch
  }
  TagEntry *t = FindTagLocked(major, minor, true);
  if (t == nullptr) {
    return false;
  }
  t->size_ = a.size_;
  t->ctime_ = a.ctime_;
  t->mtime_ = a.mtime_;
  t->atime_ = a.atime_;
  t->attr_write_seq_ = write_seq;
  t->flags_ |= kTagAttrValid;
  root_->stats_.md_fills_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline bool View::LookupTagAttrs(u32 major, u32 minor, TagAttrs *a) {
  Guard g(this, root_->tag_lock_);
  TagEntry *t = FindTagLocked(major, minor, false);
  if (t == nullptr || !(t->flags_ & kTagAttrValid)) {
    return false;
  }
  if (t->attr_write_seq_ !=
      root_->local_write_seq_.load(std::memory_order_acquire)) {
    t->flags_ &= ~kTagAttrValid;  // a local write since the fill
    return false;
  }
  a->size_ = t->size_;
  a->ctime_ = t->ctime_;
  a->mtime_ = t->mtime_;
  a->atime_ = t->atime_;
  root_->stats_.tag_hits_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline bool View::SnapshotGens(u32 tag_major, u32 tag_minor, const char *name,
                               size_t name_len, u64 *write_gen,
                               u64 *inval_epoch) {
  if (name_len > kMaxBlobName) {
    return false;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  u32 stripe = StripeOf(h);
  Guard g(this, root_->stripes_[stripe]);
  bool inserted = false;
  long s = FindOrInsertLocked(h, tag_major, tag_minor, name, name_len,
                              &inserted);
  if (s < 0 && ReclaimSlotLocked(stripe)) {
    s = FindOrInsertLocked(h, tag_major, tag_minor, name, name_len, &inserted);
  }
  if (s < 0) {
    return false;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  *write_gen = e->write_gen_.load();
  *inval_epoch = e->inval_epoch_.load();
  return true;
}

inline bool View::Fill(u32 tag_major, u32 tag_minor, const char *name,
                       size_t name_len, const char *data, u64 size,
                       u64 write_gen, u64 inval_epoch) {
  if (name_len > kMaxBlobName || size > root_->max_fill_) {
    return false;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  u32 stripe = StripeOf(h);
  Guard g(this, root_->stripes_[stripe]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  if (s < 0) {
    return false;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  if (e->write_gen_.load() != write_gen ||
      e->inval_epoch_.load() != inval_epoch || PendingOf(e) != 0) {
    return false;  // a local write or an invalidation raced the fetch
  }
  if (Pinned(e)) {
    return false;  // a reader is mid-copy: skip this optional fill, never
                   // wait for a pin under the stripe lock
  }
  e->flags_ &= ~kComplete;
  e->valid_lo_ = e->valid_hi_ = 0;
  e->size_ = 0;
  if (EnsureCapacityLocked(e, size == 0 ? 1 : size, stripe) != Status::kOk) {
    // Nothing of the blob is held now, not even its size: a size kept
    // known here would answer TryGetSize with 0 (#1442).
    e->flags_ &= ~kSizeKnown;
    return false;
  }
  CopyIn(e, 0, data, size);
  ZeroRange(e, size, e->cap_);
  e->size_ = size;
  e->flags_ |= kComplete;
  e->valid_lo_ = 0;
  e->valid_hi_ = size;
  NoteAccess(e);
  root_->stats_.fills_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline bool View::FillSize(u32 tag_major, u32 tag_minor, const char *name,
                           size_t name_len, u64 size, u64 write_gen,
                           u64 inval_epoch) {
  if (name_len > kMaxBlobName) {
    return false;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  Guard g(this, root_->stripes_[StripeOf(h)]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  if (s < 0) {
    return false;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  if (e->write_gen_.load() != write_gen ||
      e->inval_epoch_.load() != inval_epoch || PendingOf(e) != 0) {
    return false;  // a local write or an invalidation raced the fetch
  }
  if (!(e->flags_ & kComplete)) {
    e->size_ = size;
  }
  e->flags_ |= kSizeKnown;
  root_->stats_.md_fills_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline void View::Invalidate(u32 tag_major, u32 tag_minor, const char *name,
                             size_t name_len) {
  if (root_ == nullptr) return;  // no segment: nothing cached
  if (name_len == kTagMetaNameLen &&
      std::memcmp(name, kTagMetaName, kTagMetaNameLen) == 0) {
    DropTagMeta(tag_major, tag_minor);
    return;
  }
  if (name_len > kMaxBlobName) {
    return;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  Guard g(this, root_->stripes_[StripeOf(h)]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  if (s < 0) {
    return;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  e->flags_ &= ~(kComplete | kSizeKnown);
  e->valid_lo_ = e->valid_hi_ = 0;  // pending bytes still flush, never serve
  e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
  if (PendingOf(e) == 0) {
    // A pinned buffer is left to eviction: it is unservable already, and
    // waiting for the pin under this lock is what deadlocks.
    ReleaseIfUnpinnedLocked(e);
  }
  root_->stats_.invalidations_.fetch_add(1, std::memory_order_relaxed);
}

inline void View::DropBlob(u32 tag_major, u32 tag_minor, const char *name,
                           size_t name_len) {
  if (root_ == nullptr) return;  // no segment: nothing cached
  if (name_len > kMaxBlobName) {
    return;
  }
  u64 h = KeyHash(tag_major, tag_minor, name, name_len);
  Guard g(this, root_->stripes_[StripeOf(h)]);
  long s = FindLocked(h, tag_major, tag_minor, name, name_len);
  if (s < 0) {
    return;
  }
  BlobEntry *e = Slot(static_cast<u32>(s));
  e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
  e->flags_ &= ~kComplete;
  e->valid_lo_ = e->valid_hi_ = 0;
  if (PendingOf(e) != 0) {
    return;  // a racing write logged after the caller's barrier keeps it
  }
  DropUnpendingLocked(e);
}

inline void View::DropTagBlobs(u32 major, u32 minor) {
  if (root_ == nullptr) return;  // no segment: nothing cached
  const std::vector<u64> keys{(static_cast<u64>(major) << 32) | minor};
  for (u32 stripe = 0; stripe < kStripes; ++stripe) {
    DropTagsBlobsStripe(stripe, keys);
  }
}

inline void View::DropTagsBlobsStripe(u32 stripe,
                                      const std::vector<u64> &tag_keys) {
  if (root_ == nullptr || tag_keys.empty()) return;
  u32 sps = root_->slots_per_stripe_;
  {
    Guard g(this, root_->stripes_[stripe]);
    for (u32 i = 0; i < sps; ++i) {
      BlobEntry *e = Slot(stripe * sps + i);
      if (e->state_ != kSlotLive ||
          !std::binary_search(
              tag_keys.begin(), tag_keys.end(),
              (static_cast<u64>(e->tag_major_) << 32) | e->tag_minor_)) {
        continue;
      }
      e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
      e->flags_ &= ~kComplete;
      e->valid_lo_ = e->valid_hi_ = 0;
      if (PendingOf(e) != 0) {
        continue;
      }
      DropUnpendingLocked(e);
    }
  }
}

inline bool View::ReadRange(u32 slot, u64 off, u64 *size, char *dst,
                            u32 *tag_major, u32 *tag_minor,
                            std::string *name, u32 *put_flags,
                            u64 *copied_gen) {
  if (slot >= NumSlots()) {
    return false;
  }
  u32 stripe = slot / root_->slots_per_stripe_;
  BlobEntry *e = Slot(slot);
  {
    Guard g(this, root_->stripes_[stripe]);
    if (e->state_ != kSlotLive || !(e->flags_ & kResident)) {
      return false;
    }
    u64 end = off + *size;
    if (end > e->cap_) {
      end = e->cap_;
    }
    *size = end > off ? end - off : 0;
    *tag_major = e->tag_major_;
    *tag_minor = e->tag_minor_;
    *put_flags = e->put_flags_;
    name->assign(e->name_, e->name_len_);
    if (copied_gen != nullptr) {
      // Generations are assigned under this lock, before the data copy;
      // wend_ catching up with wbegin_ means every assigned one finished.
      bool quiet = e->wbegin_.load(std::memory_order_acquire) ==
                   e->wend_.load(std::memory_order_acquire);
      *copied_gen = quiet ? e->write_gen_.load(std::memory_order_acquire) : 0;
    }
    e->rt_pins_.fetch_add(1, std::memory_order_acq_rel);
  }
  if (*size > 0) {
    CopyOut(e, off, dst, *size);
  }
  e->rt_pins_.fetch_sub(1, std::memory_order_acq_rel);
  return true;
}

inline const char *View::PinRange(u32 slot, u64 off, u64 *size,
                                  u64 *copied_gen) {
  if (!Extents() || slot >= NumSlots()) {
    return nullptr;
  }
  u32 stripe = slot / root_->slots_per_stripe_;
  BlobEntry *e = Slot(slot);
  Guard g(this, root_->stripes_[stripe]);
  if (e->state_ != kSlotLive || !(e->flags_ & kResident)) {
    return nullptr;
  }
  u64 end = off + *size;
  if (end > e->cap_) {
    end = e->cap_;
  }
  *size = end > off ? end - off : 0;
  const char *p = RunPtr(e, off, *size);
  if (p == nullptr) {
    return nullptr;  // spans two runs: the caller copies it out instead
  }
  bool quiet = e->wbegin_.load(std::memory_order_acquire) ==
               e->wend_.load(std::memory_order_acquire);
  *copied_gen = quiet ? e->write_gen_.load(std::memory_order_acquire) : 0;
  e->rt_pins_.fetch_add(1, std::memory_order_acq_rel);
  return p;
}

inline const char *View::RunPtr(const BlobEntry *e, u64 off, u64 n) const {
  u64 pos = 0;
  for (u32 r = 0; r < RS(e)->n_; ++r) {
    const u64 rb = static_cast<u64>(RS(e)->r_[r].n_) * kGranule;
    if (off < pos + rb) {
      return off + n <= pos + rb ? GranPtr(RS(e)->r_[r].g_) + (off - pos)
                                 : nullptr;
    }
    pos += rb;
  }
  return nullptr;
}

inline void View::UnpinRange(u32 slot) {
  Slot(slot)->rt_pins_.fetch_sub(1, std::memory_order_acq_rel);
}

inline bool View::SlotTag(u32 slot, u32 *major, u32 *minor) const {
  if (root_ == nullptr || slot >= NumSlots()) return false;
  const BlobEntry *e = Slot(slot);
  if (e->state_ != kSlotLive) return false;
  *major = e->tag_major_;
  *minor = e->tag_minor_;
  return true;
}

inline u64 View::RangeGen(const DirtyRange &r) const {
  if (r.slot_ >= NumSlots()) {
    return 0;
  }
  u64 cur = Slot(r.slot_)->write_gen_.load(std::memory_order_acquire);
  // The range's write happened at or before `cur`, within 2^32 writes.
  return cur - static_cast<u32>(static_cast<u32>(cur) - r.gen_);
}

inline void View::CompleteRanges(u32 slot, u32 n) {
  if (slot < NumSlots()) {
    Slot(slot)->retired_.fetch_add(n, std::memory_order_acq_rel);
  }
}

inline ThreadSlot *View::MySlot() {
  detail::SlotCache &c = detail::MySlotCache();
  const unsigned gen = ctp::detail::ProcIdentityGen();
  detail::SlotCache::Entry *spare = nullptr;
  for (detail::SlotCache::Entry &x : c.e_) {
    if (x.root_ == root_ && x.format_id_ == root_->format_id_ &&
        x.gen_ == gen && x.slot_ != nullptr) {
      return x.slot_;
    }
    if (spare == nullptr && (x.root_ == nullptr || x.gen_ != gen)) spare = &x;
  }
  ThreadSlot *t = ClaimSlot();
  if (t == nullptr) return nullptr;
  if (spare == nullptr) spare = &c.e_[0];  // evicts an entry; it stays owned
  spare->root_ = root_;
  spare->format_id_ = root_->format_id_;
  spare->slot_ = t;
  spare->gen_ = gen;
  return t;
}

inline ThreadSlot *View::ClaimSlot() {
  const u32 pid = static_cast<u32>(ctp::SystemInfo::GetPid());
  const u64 start = ctp::TimedMutex::GetProcessStartTime(pid);
  const u64 tid = detail::ThreadId();
  ThreadSlot *slots = Slots();
  for (u32 i = 0; i < root_->threads_; ++i) {
    ThreadSlot *t = &slots[i];
    u32 expect = kThreadFree;
    if (!t->state_.compare_exchange_strong(expect, kThreadClaiming)) continue;
    t->pid_ = pid;
    t->start_ = start;
    t->tid_ = tid;
    t->state_.store(kThreadOwned, std::memory_order_release);
    u32 hw = root_->threads_hw_.load();
    while (hw < i + 1 && !root_->threads_hw_.compare_exchange_weak(hw, i + 1)) {
    }
    return t;
  }
  return nullptr;
}

inline void View::Publish(ThreadSlot *t, const DirtyRange &r) {
  const u64 tail = t->tail_.load(std::memory_order_relaxed);
  Ring(t)[tail % root_->qdepth_] = r;
  t->tail_.store(tail + 1, std::memory_order_release);  // the publish
  root_->published_.fetch_add(1, std::memory_order_acq_rel);
}

inline size_t View::Drain(std::vector<DirtyRange> *out, size_t max,
                          bool force) {
  if (!force && QueuesEmpty()) return 0;  // nothing new: skip the scan
  const u32 hw = root_->threads_hw_.load(std::memory_order_acquire);
  ThreadSlot *slots = Slots();
  size_t taken = 0;
  // Rotate the starting slot so one busy thread cannot starve the others.
  const u32 first = hw == 0 ? 0 : drain_cursor_++ % hw;
  for (u32 k = 0; k < hw && taken < max; ++k) {
    ThreadSlot *t = &slots[(first + k) % hw];
    u64 head = t->head_.load(std::memory_order_relaxed);
    const u64 tail = t->tail_.load(std::memory_order_acquire);
    while (head < tail && taken < max) {
      out->push_back(Ring(t)[head % root_->qdepth_]);
      ++head;
      ++taken;
    }
    t->head_.store(head, std::memory_order_release);
    if (head == tail && t->state_.load() == kThreadRetiring) {
      u32 expect = kThreadRetiring;
      t->state_.compare_exchange_strong(expect, kThreadFree);
    }
  }
  drained_ += taken;
  return taken;
}

inline u32 View::ReapDeadSlots() { return RepairDead(0); }


inline bool View::VerifyGranules() const {
  if (!Extents()) return true;
  const u64 n = root_->granules_;
  std::vector<u32> owner(n, 0);
  u64 used = 0;
  for (u32 slot = 0; slot < NumSlots(); ++slot) {
    const BlobEntry *e = Slot(slot);
    const RunSet *rs = RS(e);
    if (e->state_ != kSlotLive || rs->n_ == 0) continue;
    u64 have = 0;
    for (u32 r = 0; r < rs->n_; ++r) {
      for (u64 g = rs->r_[r].g_; g < static_cast<u64>(rs->r_[r].g_) + rs->r_[r].n_;
           ++g) {
        if (g >= n || owner[g] != 0) return false;  // out of range / shared
        owner[g] = slot + 1;
        ++have;
      }
    }
    if (have * kGranule != e->cap_) return false;
    used += have;
  }
  for (u64 g = 0; g < n; ++g) {
    const bool is_free = (free_bits_[g / 64] >> (g % 64)) & 1ull;
    if (is_free != (owner[g] == 0)) return false;
    if (gran_owner_[g].load() != owner[g]) return false;
  }
  return root_->free_granules_.load() == n - used;
}

inline u64 View::LockStripe(ctp::TimedMutex &m) {
  static thread_local bool in_repair = false;
  for (u32 spin = 0;; ++spin) {
    const u64 id = m.TryLock();
    if (id != 0) return id;
    if (spin < 64) {
      ctp::CpuRelax();
      continue;
    }
    if (spin < 1024) {
      std::this_thread::yield();
      continue;
    }
    ctp::SystemInfo::SleepForUs(kWaitPollUs);
    // The runtime (never a client) repairs what a dead holder left: a
    // runtime thread blocked here would otherwise wait for the background
    // sweep, which may need this very thread's worker.
    if (!owner_ || in_repair || spin % kRepairCheckSpins != 0) continue;
    const u64 held = m.State();
    const u32 pid = ctp::TimedMutex::IdPid(held);
    if (pid == 0 || ctp::TimedMutex::IsProcessAlive(pid, m.OwnerStart())) {
      continue;
    }
    in_repair = true;
    RepairDead(pid);
    in_repair = false;
  }
}

inline bool View::HolderDead(const ctp::TimedMutex &m,
                             const std::set<u32> &dead, u64 *id) const {
  *id = m.State();
  return *id != 0 && dead.count(ctp::TimedMutex::IdPid(*id)) != 0;
}

inline u32 View::RepairDead(u32 suspect_pid) {
  std::unique_lock<std::mutex> g(repair_mu_, std::try_to_lock);
  if (!g.owns_lock()) return 0;  // another thread is repairing
  std::set<u32> dead;
  std::vector<ThreadSlot *> dslots;
  CollectDead(suspect_pid, &dead, &dslots);
  if (dead.empty()) return 0;
  // Order: what live threads may be waiting on first (a live stripe holder
  // can wait on the data or tag lock, never the other way round).
  RepairDataLock(dead);
  u64 tid = 0;
  if (HolderDead(root_->tag_lock_, dead, &tid)) {
    root_->tag_lock_.Unlock(tid);  // clients only read under it
  }
  // Each stripe once: stolen ones first (live threads may wait on them),
  // then those only a dead thread's copy touched.
  bool done[kStripes] = {};
  for (u32 stripe = 0; stripe < kStripes; ++stripe) {
    u64 id = 0;
    if (HolderDead(root_->stripes_[stripe], dead, &id)) {
      RepairStripe(stripe, id, dead, dslots);
      done[stripe] = true;
    }
  }
  for (u32 stripe = 0; stripe < kStripes; ++stripe) {
    if (!done[stripe] && HasCopyRecord(stripe, dslots)) {
      RepairStripe(stripe, 0, dead, dslots);
    }
  }
  for (ThreadSlot *t : dslots) {
    t->op_.store(kJIdle, std::memory_order_release);
    u32 owned = kThreadOwned;
    t->state_.compare_exchange_strong(owned, kThreadRetiring);
  }
  root_->stats_.repairs_.fetch_add(1, std::memory_order_relaxed);
  return static_cast<u32>(dslots.size());
}

inline void View::CollectDead(u32 suspect_pid, std::set<u32> *dead,
                              std::vector<ThreadSlot *> *dslots) {
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  std::set<u32> alive;
  auto is_dead = [&](u32 pid, u64 start) {
    if (pid == 0 || pid == self || alive.count(pid)) return false;
    if (dead->count(pid)) return true;
    if (ctp::TimedMutex::IsProcessAlive(pid, start)) {
      alive.insert(pid);
      return false;
    }
    dead->insert(pid);
    return true;
  };
  if (suspect_pid != 0) is_dead(suspect_pid, 0);
  const u32 hw = root_->threads_hw_.load(std::memory_order_acquire);
  for (u32 i = 0; i < hw; ++i) {
    ThreadSlot *t = &Slots()[i];
    if (t->state_.load(std::memory_order_acquire) == kThreadOwned &&
        is_dead(t->pid_, t->start_)) {
      dslots->push_back(t);
    }
  }
}

inline bool View::HasCopyRecord(u32 stripe,
                                const std::vector<ThreadSlot *> &dslots) const {
  for (const ThreadSlot *t : dslots) {
    const u32 op = t->op_.load(std::memory_order_acquire);
    const u32 x = t->jslot_.load(std::memory_order_acquire);
    if ((op == kJCopyIn || op == kJCopyOut) && x != kJNone &&
        x / root_->slots_per_stripe_ == stripe) {
      return true;
    }
  }
  return false;
}

inline void View::RepairDataLock(const std::set<u32> &dead) {
  u64 id = 0;
  if (!Extents() || !HolderDead(root_->data_lock_, dead, &id)) return;
  // Held by a dead thread: nothing else changes runs or the bitmap until
  // this releases it. Rebuild both from the entries' runs.
  const u64 n = root_->granules_;
  const u64 words = (n + 63) / 64;
  for (u64 w = 0; w < words; ++w) free_bits_[w] = ~0ull;
  if (n % 64 != 0) free_bits_[words - 1] = (1ull << (n % 64)) - 1;
  for (u64 g = 0; g < n; ++g) gran_owner_[g].store(0, std::memory_order_relaxed);
  u64 used = 0;
  for (u32 slot = 0; slot < NumSlots(); ++slot) {
    used += ClaimRunsLocked(Slot(slot));
  }
  root_->free_granules_.store(n - used);
  root_->data_lock_.Unlock(id);
}

inline u64 View::ClaimRunsLocked(BlobEntry *e) {
  RunSet *rs = RS(e);
  if (rs->n_ == 0) return 0;
  if (e->state_ != kSlotLive || rs->n_ > kInlineRuns) {
    rs->n_ = 0;  // runs of a freed slot: given back
    e->cap_ = 0;
    return 0;
  }
  // Trim runs past cap_: a growth cut short appended them before raising it.
  const u64 n = root_->granules_;
  const u64 want = e->cap_ / kGranule;
  u64 have = 0;
  u32 k = 0;
  for (; k < rs->n_ && have < want; ++k) {
    Run &r = rs->r_[k];
    if (static_cast<u64>(r.g_) + r.n_ > n) break;  // corrupt: stop here
    if (have + r.n_ > want) r.n_ = static_cast<u32>(want - have);
    have += r.n_;
  }
  rs->n_ = k;
  e->cap_ = have * kGranule;
  const u32 owner = static_cast<u32>(e - blobs_) + 1;
  for (u32 r = 0; r < rs->n_; ++r) {
    for (u64 x = rs->r_[r].g_; x < static_cast<u64>(rs->r_[r].g_) + rs->r_[r].n_;
         ++x) {
      free_bits_[x / 64] &= ~(1ull << (x % 64));
      gran_owner_[x].store(owner, std::memory_order_relaxed);
    }
  }
  return have;
}

inline void View::RepairStripe(u32 stripe, u64 stolen,
                               const std::set<u32> &dead,
                               const std::vector<ThreadSlot *> &dslots) {
  const u32 holder = ctp::TimedMutex::IdPid(stolen);
  // Entries the dead touched in this stripe, and what each record means.
  std::vector<std::pair<u32, const ThreadSlot *>> recs;
  auto in_stripe = [&](u32 x) {
    return x != kJNone && x / root_->slots_per_stripe_ == stripe;
  };
  for (const ThreadSlot *t : dslots) {
    const u32 op = t->op_.load(std::memory_order_acquire);
    const u32 x = t->jslot_.load(std::memory_order_acquire);
    const u32 v = t->jvictim_.load(std::memory_order_acquire);
    const bool held = stolen != 0 && t->pid_ == holder;
    if (op == kJStripe && held && t->jstripe_.load() == stripe && in_stripe(x)) {
      recs.emplace_back(x, t);
    } else if ((op == kJCopyIn || op == kJCopyOut) && in_stripe(x)) {
      recs.emplace_back(x, t);
    }
    if (held && in_stripe(v)) recs.emplace_back(v, nullptr);  // a victim
  }
  const u64 id = stolen != 0 ? stolen : LockStripe(root_->stripes_[stripe]);
  std::set<u32> touched;
  for (const auto &r : recs) touched.insert(r.first);
  WaitLiveCopies(touched, dead);
  for (const auto &r : recs) {
    if (r.second != nullptr) RollBack(Slot(r.first), *r.second);
  }
  for (u32 x : touched) {
    BlobEntry *e = Slot(x);
    // Every live copier of e finished, and every dead one is accounted:
    // close the seqlock and drop pins nobody holds any more.
    e->wend_.store(e->wbegin_.load(std::memory_order_acquire),
                   std::memory_order_release);
    e->pins_.store(0, std::memory_order_release);
    SanitizeLocked(e);
  }
  root_->stripes_[stripe].Unlock(id);
}

inline void View::WaitLiveCopies(const std::set<u32> &touched,
                                 const std::set<u32> &dead) {
  if (touched.empty()) return;
  const u32 hw = root_->threads_hw_.load(std::memory_order_acquire);
  for (;;) {
    bool busy = false;
    for (u32 i = 0; i < hw && !busy; ++i) {
      const ThreadSlot *t = &Slots()[i];
      if (t->state_.load(std::memory_order_acquire) != kThreadOwned ||
          dead.count(t->pid_)) {
        continue;
      }
      const u32 op = t->op_.load(std::memory_order_acquire);
      busy = (op == kJCopyIn || op == kJCopyOut) &&
             touched.count(t->jslot_.load(std::memory_order_acquire)) != 0;
    }
    if (!busy) return;
    ctp::SystemInfo::SleepForUs(kWaitPollUs);
  }
}

inline void View::RollBack(BlobEntry *e, const ThreadSlot &t) {
  if (t.jkind_.load() != kJKPut) return;  // a reader: its pin is dropped
  const u32 op = t.op_.load(std::memory_order_acquire);
  bool committed = false;  // the write raised wbegin_ (it is pending)
  if (op == kJStripe) {
    committed = e->wbegin_.load() != t.jwbegin_.load();
  } else if (op == kJCopyIn) {
    // Published: the flusher retires it, and its bytes were all copied.
    if (t.tail_.load(std::memory_order_acquire) > t.jtail_.load()) return;
    committed = true;
  }
  if (committed) {
    // Never published, so never landed: retire it here.
    e->retired_.fetch_add(1, std::memory_order_acq_rel);
  }
  // Its bytes (or metadata) may be half-written: serve none of the entry's
  // cached bytes again. Other writes' pending bytes still flush.
  e->flags_ &= ~(kComplete | kSizeKnown);
  e->valid_lo_ = e->valid_hi_ = 0;
  e->inval_epoch_.fetch_add(1, std::memory_order_acq_rel);
  root_->stats_.invalidations_.fetch_add(1, std::memory_order_relaxed);
}

inline void View::SanitizeLocked(BlobEntry *e) {
  if (!Extents()) return;
  const bool live = e->state_ == kSlotLive;
  const bool resident = live && (e->flags_ & kResident) != 0;
  if (resident && (RS(e)->n_ == 0 || e->cap_ == 0)) {
    // Released part-way: its runs are gone, so it holds no bytes.
    e->flags_ &= ~(kResident | kComplete);
    e->valid_lo_ = e->valid_hi_ = 0;
    e->cap_ = 0;
    RS(e)->n_ = 0;
  } else if (!resident && RS(e)->n_ != 0 && PendingOf(e) == 0) {
    FreeRuns(e);  // runs leased by a growth cut short, or a release
  }
}

}  // namespace clio::cte::core::wtc

#endif  // CLIO_CTE_CORE_SHM_WTC_IMPL_H_
