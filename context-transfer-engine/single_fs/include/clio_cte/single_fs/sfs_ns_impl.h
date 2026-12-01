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
 * Implementation of sfs_ns.h (included at its end): the lock, the tables,
 * the op ring, the redo function ApplyLocked, and the client operations.
 * Repair, rebuild and checkpoints are in sfs_ns_repair_impl.h.
 */
#ifndef CLIO_CTE_SINGLE_FS_SFS_NS_IMPL_H_
#define CLIO_CTE_SINGLE_FS_SFS_NS_IMPL_H_

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#if !defined(_WIN32)
#include <unistd.h>  // getuid, getgid: the root directory's owner
#endif

namespace clio::cte::single_fs::ns {

namespace detail {
/**
 * Round up to a power of two (at least 64).
 * @param n the minimum size
 * @return the power of two
 */
inline u32 Pow2(u32 n) {
  u32 p = 64;
  while (p < n) p <<= 1;
  return p;
}
/**
 * Round up to a multiple of 64.
 * @param n the size
 * @return the rounded size
 */
inline u64 Align64(u64 n) { return (n + 63) & ~u64(63); }
/**
 * Mix a 64-bit key (splitmix-style finalizer).
 * @param x the key
 * @return the mixed key
 */
inline u64 Mix(u64 x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}
constexpr u64 kFreedId = ~0ull;
}  // namespace detail

// ---------------------------------------------------------------------------
// NsLock
// ---------------------------------------------------------------------------

namespace detail {

/**
 * Back off while waiting on the namespace lock (spin, yield, then sleep).
 * @param spin how many times the caller has already waited
 */
inline void NsBackoff(u32 spin) {
  if (spin < 64) {
    ctp::CpuRelax();
  } else if (spin < 1024) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

/**
 * Locks mapped in this process (by address): a thread unregisters at exit
 * only from locks still mapped.
 * @return the mutex guarding the set
 */
inline std::mutex &NsMappedMu() {
  static std::mutex mu;
  return mu;
}
/**
 * The set of namespace locks mapped in this process.
 * @return the set (leaked: thread exits may follow static destruction)
 */
inline std::set<const NsLock *> &NsMapped() {
  static auto *s = new std::set<const NsLock *>();
  return *s;
}

/** This thread's registration in each namespace lock it used. */
struct NsThreadCache {
  struct Entry {
    const NsLock *lock_ = nullptr;
    u64 format_id_ = 0;
    NsThread *t_ = nullptr;
    unsigned gen_ = 0;
  };
  Entry e_[4];
  ~NsThreadCache() {
    std::lock_guard<std::mutex> g(NsMappedMu());
    const unsigned gen = ctp::detail::ProcIdentityGen();
    for (Entry &x : e_) {
      if (x.t_ != nullptr && x.gen_ == gen && NsMapped().count(x.lock_) &&
          x.lock_->format_id_ == x.format_id_ && x.t_->nest_ == 0) {
        x.t_->pid_.store(0, std::memory_order_release);  // free
      }
    }
  }
};

/**
 * This thread's registration cache.
 * @return the thread-local cache
 */
inline NsThreadCache &MyNsThreads() {
  static thread_local NsThreadCache cache;
  return cache;
}

}  // namespace detail

inline void NsLock::Init(u64 format_id) {
  writer_.store(0);
  wcount_.store(0);
  format_id_ = format_id;
  hw_.store(0);
  for (auto &w : readers_) w.store(0);
  std::memset(static_cast<void *>(threads_), 0, sizeof(threads_));
}

inline NsThread *NsLock::Me() {
  detail::NsThreadCache &c = detail::MyNsThreads();
  const unsigned gen = ctp::detail::ProcIdentityGen();
  detail::NsThreadCache::Entry *spare = nullptr;
  for (auto &x : c.e_) {
    if (x.lock_ == this && x.format_id_ == format_id_ && x.gen_ == gen &&
        x.t_ != nullptr) {
      return x.t_;
    }
    if (spare == nullptr && (x.t_ == nullptr || x.gen_ != gen)) spare = &x;
  }
  NsThread *t = Claim();
  if (t == nullptr) return nullptr;
  if (spare == nullptr) spare = &c.e_[0];
  *spare = {this, format_id_, t, gen};
  return t;
}

inline NsThread *NsLock::Claim() {
  const u32 pid = static_cast<u32>(ctp::SystemInfo::GetPid());
  const u64 start = ctp::TimedMutex::GetProcessStartTime(pid);
  for (u32 i = 0; i < kThreads; ++i) {
    u32 expect = 0;
    if (!threads_[i].pid_.compare_exchange_strong(expect, pid)) continue;
    threads_[i].start_ = start;
    threads_[i].nest_ = 0;
    u32 hw = hw_.load();
    while (hw < i + 1 && !hw_.compare_exchange_weak(hw, i + 1)) {
    }
    return &threads_[i];
  }
  return nullptr;
}

inline void NsLock::ReadLock() {
  NsThread *t = nullptr;
  for (u32 spin = 0; (t = Me()) == nullptr; ++spin) {
    detail::NsBackoff(spin);  // every thread slot taken: wait for one
  }
  if (t->nest_++ > 0) return;
  const u32 i = static_cast<u32>(t - threads_);
  const u64 bit = 1ull << (i % 64);
  std::atomic<u64> &w = readers_[i / 64];
  for (u32 spin = 0;; ++spin) {
    w.fetch_or(bit, std::memory_order_seq_cst);
    if (writer_.load(std::memory_order_seq_cst) == 0) return;
    w.fetch_and(~bit, std::memory_order_seq_cst);  // a writer: step aside
    while (writer_.load(std::memory_order_acquire) != 0) {
      detail::NsBackoff(spin++);
    }
  }
}

inline bool NsLock::TryReadLock(double timeout_ms) {
  NsThread *t = Me();
  if (t == nullptr) return false;
  if (t->nest_++ > 0) return true;
  const u32 i = static_cast<u32>(t - threads_);
  const u64 bit = 1ull << (i % 64);
  std::atomic<u64> &w = readers_[i / 64];
  const auto t0 = std::chrono::steady_clock::now();
  for (u32 spin = 0;; ++spin) {
    w.fetch_or(bit, std::memory_order_seq_cst);
    if (writer_.load(std::memory_order_seq_cst) == 0) return true;
    w.fetch_and(~bit, std::memory_order_seq_cst);  // a writer: step aside
    while (writer_.load(std::memory_order_acquire) != 0) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      if (ms >= timeout_ms) {
        t->nest_--;  // not held
        return false;
      }
      detail::NsBackoff(spin++);
    }
  }
}

inline void NsLock::ReadUnlock() {
  NsThread *t = Me();
  if (t == nullptr || t->nest_ == 0 || --t->nest_ > 0) return;
  const u32 i = static_cast<u32>(t - threads_);
  readers_[i / 64].fetch_and(~(1ull << (i % 64)), std::memory_order_release);
}

inline void NsLock::WaitReaders(const std::function<void()> &stalled) {
  for (u32 spin = 0;; ++spin) {
    bool any = false;
    for (u32 w = 0; w < kWords && !any; ++w) {
      any = readers_[w].load(std::memory_order_seq_cst) != 0;
    }
    if (!any) return;
    detail::NsBackoff(spin);
    if (stalled && spin % kStallSpins == kStallSpins - 1) stalled();
  }
}

inline u64 NsLock::NewWriterId() {
  return (static_cast<u64>(ctp::TimedMutex::MyPid()) << 32) |
         ((wcount_.fetch_add(1) + 1) & 0x7FFFFFFFull);
}

inline void NsLock::WriteLock() {
  const u64 me = NewWriterId();
  for (u32 spin = 0;; ++spin) {
    u64 expect = 0;
    if (writer_.compare_exchange_weak(expect, me, std::memory_order_seq_cst)) {
      break;
    }
    detail::NsBackoff(spin);
  }
  WaitReaders();  // new readers step aside once the writer word is set
}

inline void NsLock::WriteUnlock() {
  writer_.store(0, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Segment
// ---------------------------------------------------------------------------

inline bool View::Format(const std::string &name, const Limits &lim,
                         u32 instance) {
  const u32 ni = detail::Pow2(lim.max_inodes_);
  const u32 nd = detail::Pow2(lim.max_dentries_);
  const u32 nt = std::max<u32>(lim.max_targets_, 16);
  const u64 lb = std::max<u64>((lim.log_bytes_ + 7) & ~u64(7), 1u << 20);
  const u64 root_b = detail::Align64(sizeof(Root));
  const u64 ino_off = root_b;
  const u64 den_off = detail::Align64(ino_off + u64(ni) * sizeof(Inode));
  const u64 tgt_off = detail::Align64(den_off + u64(nd) * sizeof(Dentry));
  const u32 na = detail::Pow2(lim.max_append_files_);
  const u64 app_off = detail::Align64(tgt_off + u64(nt) * sizeof(Target));
  const u32 nx = detail::Pow2(lim.max_xattrs_);
  const u64 xat_off = detail::Align64(app_off + u64(na) * sizeof(AppendSlot));
  const u32 no = detail::Pow2(lim.max_open_files_);
  const u64 opn_off = detail::Align64(xat_off + u64(nx) * sizeof(XattrSlot));
  const u32 nr = detail::Pow2(lim.max_records_);
  const u64 rec_off = detail::Align64(opn_off + u64(no) * sizeof(OpenSlot));
  const u64 log_off = detail::Align64(rec_off + u64(nr) * sizeof(RecSlot));
  const u64 total = log_off + lb + 4096;
  const ctp::ipc::MemoryBackendId bid(0x4653u,
                                      static_cast<u32>(detail::Mix(
                                          std::hash<std::string>{}(name))));
  if (!backend_.shm_init(bid, total + ctp::ipc::kBackendHeaderSize, name)) {
    return false;
  }
  mapped_ = true;
  owner_ = true;
  base_ = backend_.data_;
  std::memset(base_, 0, total);  // tables start empty (id 0, kDentEmpty)
  root_ = reinterpret_cast<Root *>(base_);
  root_->magic_ = Root::kMagic;
  root_->version_ = Root::kVersion;
  root_->instance_ = instance;
  root_->lock_.Init(static_cast<u64>(
      std::chrono::steady_clock::now().time_since_epoch().count()));
  root_->root_id_ = RootInodeId(instance);
  root_->id_next_.store(2);  // counter 1 is the root directory
  root_->n_inodes_ = ni;
  root_->n_dentries_ = nd;
  root_->n_targets_ = nt;
  root_->inodes_off_ = ino_off;
  root_->dentries_off_ = den_off;
  root_->targets_off_ = tgt_off;
  root_->appends_off_ = app_off;
  root_->xattrs_off_ = xat_off;
  root_->n_xattrs_ = nx;
  root_->n_appends_ = na;
  root_->opens_off_ = opn_off;
  root_->n_opens_ = no;
  root_->records_off_ = rec_off;
  root_->n_records_ = nr;
  root_->log_off_ = log_off;
  root_->log_bytes_ = lb;
  InitRootInodeLocked();
  NoteMapped();
  root_->ready_.store(1, std::memory_order_release);
  return true;
}

inline void View::InitRootInodeLocked() {
  Inode *r = InsertInodeLocked(root_->root_id_);
  r->type_ = kSfsTypeDir;
  r->mode_ = 0755;
  // Owned by the user running the runtime (the mounting user in every
  // deployment). Left at 0 (root), a fresh volume refused every mkdir/create
  // at its top to a non-root user (EACCES).
#if !defined(_WIN32)
  r->uid_ = static_cast<u32>(getuid());
  r->gid_ = static_cast<u32>(getgid());
#endif
  r->nlink_ = 2;
  r->first_child_ = kNoSlot;
  r->target_ = kNoSlot;
}

inline void View::NoteMapped() {
  std::lock_guard<std::mutex> g(detail::NsMappedMu());
  detail::NsMapped().insert(&root_->lock_);
}

inline bool View::Attach(const std::string &name) {
  if (mapped_) return Ready();
  // A client arms its crash point (CLIO_SFS_CRASH_AT) on its first mapping.
  detail::NsCrashArmFromEnv(detail::kNsOwnClient);
  if (!backend_.shm_attach(name)) return false;
  mapped_ = true;
  base_ = backend_.data_;
  root_ = reinterpret_cast<Root *>(base_);
  if (root_->magic_ != Root::kMagic || root_->version_ != Root::kVersion ||
      root_->ready_.load(std::memory_order_acquire) != 1) {
    Detach();
    return false;
  }
  NoteMapped();
  return true;
}

inline void View::Detach() {
  if (!mapped_) return;
  if (root_ != nullptr) {
    std::lock_guard<std::mutex> g(detail::NsMappedMu());
    detail::NsMapped().erase(&root_->lock_);
  }
  if (owner_) {
    backend_.shm_destroy();
  } else {
    backend_.shm_detach();
  }
  mapped_ = false;
  owner_ = false;
  base_ = nullptr;
  root_ = nullptr;
}

// ---------------------------------------------------------------------------
// Tables (lock held)
// ---------------------------------------------------------------------------

inline u64 View::NameHash(u64 parent, const std::string &name) {
  u64 h = 1469598103934665603ull ^ detail::Mix(parent);
  for (unsigned char c : name) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h == 0 ? 1 : h;
}

inline Inode *View::FindInodeLocked(u64 id) {
  Inode *ino = FindAnyInodeLocked(id);
  return ino != nullptr && ino->type_ == kSfsTypeFrag ? nullptr : ino;
}

inline Inode *View::FindAnyInodeLocked(u64 id) {
  const u32 mask = root_->n_inodes_ - 1;
  Inode *t = Inodes();
  u32 i = static_cast<u32>(detail::Mix(id)) & mask;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    if (t[i].id_ == id) return &t[i];
    if (t[i].id_ == 0) return nullptr;
  }
  return nullptr;
}

inline Inode *View::InsertInodeLocked(u64 id) {
  if (Inode *hit = FindAnyInodeLocked(id)) return hit;
  const u32 mask = root_->n_inodes_ - 1;
  Inode *t = Inodes();
  u32 i = static_cast<u32>(detail::Mix(id)) & mask;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    if (t[i].id_ == 0 || t[i].id_ == detail::kFreedId) {
      std::memset(&t[i], 0, sizeof(Inode));
      t[i].id_ = id;
      t[i].first_child_ = kNoSlot;
      t[i].target_ = kNoSlot;
      root_->used_inodes_.fetch_add(1, std::memory_order_relaxed);
      return &t[i];
    }
  }
  return nullptr;
}

inline void View::FreeInodeLocked(Inode *ino) {
  if (ino->nxattr_ != 0) FreeXattrsLocked(ino);
  if (ino->target_ != kNoSlot) {
    Targets()[ino->target_].id_ = 0;
  }
  ino->id_ = detail::kFreedId;
  root_->used_inodes_.fetch_sub(1, std::memory_order_relaxed);
}

inline void View::FreeRemovedLocked(Inode *ino) {
  // A removed directory's negative entries can never be consulted again.
  if (ino->type_ == kSfsTypeDir) {
    Dentry *t = Dentries();
    for (u32 s = ino->first_child_; s != kNoSlot;) {
      Dentry &c = t[s];
      s = c.next_;
      if (c.state_ != kDentTomb) {
        c.state_ = kDentTomb;
        root_->used_dentries_.fetch_sub(1, std::memory_order_relaxed);
      }
    }
    ino->first_child_ = kNoSlot;
  }
  FreeInodeLocked(ino);
}

inline Dentry *View::FindDentLocked(u64 parent, const std::string &name,
                                    u64 *hash) {
  const u64 h = NameHash(parent, name);
  if (hash != nullptr) *hash = h;
  const u32 mask = root_->n_dentries_ - 1;
  Dentry *t = Dentries();
  u32 i = static_cast<u32>(h) & mask;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    Dentry &d = t[i];
    if (d.state_ == kDentEmpty) return nullptr;
    if (d.state_ == kDentTomb || d.parent_ != parent || d.hash_ != h) continue;
    if (d.len_ == name.size() &&
        std::memcmp(d.name_, name.data(), name.size()) == 0) {
      return &d;
    }
  }
  return nullptr;
}

inline Dentry *View::InsertDentLocked(u64 parent, u64 hash,
                                      const std::string &name) {
  if (name.size() > kMaxName) return nullptr;
  const u32 mask = root_->n_dentries_ - 1;
  // Keep a free eighth: open addressing degrades as it fills.
  const u64 high = u64(root_->n_dentries_) * 7 / 8;
  if (root_->used_dentries_.load(std::memory_order_relaxed) >= high) {
    ReapNegLocked();
    if (root_->used_dentries_.load(std::memory_order_relaxed) >= high) {
      return nullptr;
    }
  }
  Dentry *t = Dentries();
  u32 i = static_cast<u32>(hash) & mask;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    if (t[i].state_ == kDentEmpty || t[i].state_ == kDentTomb) {
      Dentry &d = t[i];
      d.parent_ = parent;
      d.hash_ = hash;
      d.child_ = 0;
      d.seq_ = 0;
      d.type_ = 0;
      d.state_ = kDentNeg;
      d.next_ = kNoSlot;
      d.prev_ = kNoSlot;
      d.len_ = static_cast<u16>(name.size());
      std::memcpy(d.name_, name.data(), name.size());
      d.name_[name.size()] = '\0';
      root_->used_dentries_.fetch_add(1, std::memory_order_relaxed);
      return &d;
    }
  }
  return nullptr;
}

inline void View::LinkDentLocked(Inode *dir, Dentry *d) {
  const u32 slot = SlotOf(d);
  d->prev_ = kNoSlot;
  d->next_ = dir->first_child_;
  if (dir->first_child_ != kNoSlot) {
    Dentries()[dir->first_child_].prev_ = slot;
  }
  dir->first_child_ = slot;
}

inline void View::UnlinkDentLocked(Inode *dir, Dentry *d) {
  Dentry *t = Dentries();
  if (d->prev_ != kNoSlot) {
    t[d->prev_].next_ = d->next_;
  } else if (dir != nullptr) {
    dir->first_child_ = d->next_;
  }
  if (d->next_ != kNoSlot) t[d->next_].prev_ = d->prev_;
  d->next_ = d->prev_ = kNoSlot;
}

inline void View::ReapNegLocked() {
  // Negative entries whose removal the runtime has applied carry nothing
  // the runtime lacks: free them.
  const u64 applied = root_->applied_seq_.load(std::memory_order_acquire);
  Dentry *t = Dentries();
  for (u32 i = 0; i < root_->n_dentries_; ++i) {
    Dentry &d = t[i];
    if (d.state_ != kDentNeg || d.seq_ > applied) continue;
    Inode *dir = FindDirOrAnchorLocked(d.parent_, false);
    UnlinkDentLocked(dir, &d);
    d.state_ = kDentTomb;
    root_->used_dentries_.fetch_sub(1, std::memory_order_relaxed);
    if (dir != nullptr) MaybeFreeAnchorLocked(dir);
  }
}

inline bool View::HasInodeRoomLocked() const {
  return root_->used_inodes_.load(std::memory_order_relaxed) < root_->n_inodes_;
}

inline bool View::HasEntryRoomLocked(const Dentry *existing) {
  if (existing != nullptr) return true;  // reuses its slot
  const u64 high = u64(root_->n_dentries_) * 7 / 8;
  if (root_->used_dentries_.load(std::memory_order_relaxed) < high) return true;
  ReapNegLocked();
  return root_->used_dentries_.load(std::memory_order_relaxed) < high;
}

inline u32 View::FreeTargetLocked() {
  Target *tg = Targets();
  for (u32 i = 0; i < root_->n_targets_; ++i) {
    if (tg[i].id_ == 0) return i;
  }
  return kNoSlot;
}

inline Dentry *View::EnsureEntryLocked(u64 parent, const std::string &name,
                                       u64 child, u32 type, u64 seq) {
  u64 h = 0;
  Dentry *d = FindDentLocked(parent, name, &h);
  if (d == nullptr) {
    Inode *dir = FindDirOrAnchorLocked(parent, true);
    if (dir == nullptr) return nullptr;
    d = InsertDentLocked(parent, h, name);
    if (d == nullptr) return nullptr;
    LinkDentLocked(dir, d);
  }
  d->child_ = child;
  d->type_ = type;
  d->state_ = kDentLive;
  d->seq_ = seq;
  return d;
}

inline void View::RemoveEntryLocked(u64 parent, const std::string &name,
                                    u64 child, u64 seq) {
  Dentry *d = FindDentLocked(parent, name, nullptr);
  if (d != nullptr && d->state_ == kDentLive && d->child_ == child) {
    d->state_ = kDentNeg;
    d->child_ = 0;
    d->seq_ = seq;
  }
}

inline void View::NoteIdLocked(u64 id) {
  if ((id >> kInstanceShift) != root_->instance_) return;
  const u64 next = (id & kCounterMask) + 1;
  if (next > root_->id_next_.load(std::memory_order_relaxed)) {
    root_->id_next_.store(next, std::memory_order_relaxed);
  }
}

// ---------------------------------------------------------------------------
// Resolution (lock held)
// ---------------------------------------------------------------------------

inline int View::ResolveDirLocked(const std::vector<std::string> &comps,
                                  size_t n, Inode **dir) {
  Inode *cur = FindInodeLocked(root_->root_id_);
  if (cur == nullptr) return EIO;
  for (size_t i = 0; i < n; ++i) {
    Dentry *d = FindDentLocked(cur->id_, comps[i], nullptr);
    if (d == nullptr || d->state_ != kDentLive) return ENOENT;
    if (d->type_ != kSfsTypeDir) return ENOTDIR;
    cur = FindInodeLocked(d->child_);
    if (cur == nullptr) return EIO;  // a live entry without its inode
  }
  *dir = cur;
  return 0;
}

inline int View::ResolveLeafLocked(const std::string &path, Inode **parent,
                                   Dentry **d, u64 *hash, std::string *leaf) {
  const std::vector<std::string> comps = SplitPath(path);
  if (comps.empty()) return EINVAL;  // the root has no parent entry
  const int rc = ResolveDirLocked(comps, comps.size() - 1, parent);
  if (rc != 0) return rc;
  *leaf = comps.back();
  *d = FindDentLocked((*parent)->id_, *leaf, hash);
  return 0;
}

inline int View::ResolveAnyLocked(const std::string &path, Inode **ino) {
  const std::vector<std::string> comps = SplitPath(path);
  if (comps.empty()) {
    *ino = FindInodeLocked(root_->root_id_);
    return *ino == nullptr ? EIO : 0;
  }
  Inode *parent = nullptr;
  const int rc = ResolveDirLocked(comps, comps.size() - 1, &parent);
  if (rc != 0) return rc;
  Dentry *d = FindDentLocked(parent->id_, comps.back(), nullptr);
  if (d == nullptr || d->state_ != kDentLive) return ENOENT;
  *ino = FindInodeLocked(d->child_);
  return *ino == nullptr ? EIO : 0;
}

inline void View::FillAttr(const Inode &ino, Attr *out) {
  out->id = ino.id_;
  out->type = ino.type_;
  out->mode = ino.mode_;
  out->uid = ino.uid_;
  out->gid = ino.gid_;
  out->nlink = ino.nlink_;
  out->size = ino.size_;
  out->atime = ino.atime_;
  out->mtime = ino.mtime_;
  out->ctime = ino.ctime_;
  out->shrinks = ino.shrinks_;
}

// ---------------------------------------------------------------------------
// Op ring (the log the runtime drains)
// ---------------------------------------------------------------------------

inline bool View::HasLogRoomLocked(size_t plen, size_t p2len) {
  const u64 cap = root_->log_bytes_;
  const u64 rec = OpRecBytes(plen, p2len);
  const u64 head = root_->log_head_.load(std::memory_order_acquire);
  const u64 tail = root_->log_tail_.load(std::memory_order_relaxed);
  const u64 pos = tail % cap;
  const u64 need = (pos + rec > cap) ? (cap - pos) + rec : rec;
  return cap - (tail - head) >= need;
}

inline OpRec View::NewRecLocked(u32 type, u64 id, u64 now) {
  OpRec r{};
  r.type_ = type;
  r.id_ = id;
  r.t1_ = now;
  r.t2_ = now;
  r.t3_ = now;
  return r;
}

inline u64 View::PushOpLocked(OpRec *r, const std::string &path,
                              const std::string &path2) {
  const u64 cap = root_->log_bytes_;
  const u32 bytes = OpRecBytes(path.size(), path2.size());
  u64 tail = root_->log_tail_.load(std::memory_order_relaxed);
  u64 pos = tail % cap;
  if (pos + bytes > cap) {
    // Not enough room before the end: a filler record, then wrap.
    OpRec *wrap = reinterpret_cast<OpRec *>(Log() + pos);
    wrap->len_ = static_cast<u32>(cap - pos);
    wrap->type_ = kOpWrap;
    tail += cap - pos;
    pos = 0;
  }
  const u64 seq = root_->pushed_seq_.load(std::memory_order_relaxed) + 1;
  r->len_ = bytes;
  r->seq_ = seq;
  r->plen_ = static_cast<u16>(path.size());
  r->p2len_ = static_cast<u16>(path2.size() & 0xFFFFu);
  r->p2hi_ = static_cast<u32>(path2.size() >> 16);
  OpRec *dst = reinterpret_cast<OpRec *>(Log() + pos);
  std::memcpy(static_cast<void *>(dst), r, sizeof(OpRec));
  char *p = reinterpret_cast<char *>(dst + 1);
  std::memcpy(p, path.data(), path.size());
  std::memcpy(p + path.size(), path2.data(), path2.size());
  // Tail first: a writer that dies between the two stores leaves a record the
  // ring holds, which the rebuild replays (no seq is burnt with no record).
  root_->log_tail_.store(tail + bytes, std::memory_order_release);
  root_->pushed_seq_.store(seq, std::memory_order_release);
  return seq;
}

inline bool View::PushApplyLocked(OpRec *r, const std::string &path,
                                  const std::string &path2) {
  detail::NsCrashHit(detail::kNsCpBeforePush);
  PushOpLocked(r, path, path2);
  detail::NsCrashHit(detail::kNsCpPushed);
  const bool ok = ApplyLocked(*r, path, path2);
  detail::NsCrashHit(detail::kNsCpApplied);
  return ok;
}

inline u32 View::PeekRing(u64 max_bytes, std::string *bytes, u64 *first_seq,
                          u64 *last_seq, u64 *next_head) {
  const u64 cap = root_->log_bytes_;
  u64 head = root_->log_head_.load(std::memory_order_acquire);
  const u64 tail = root_->log_tail_.load(std::memory_order_acquire);
  bytes->clear();
  *first_seq = 0;
  *last_seq = 0;
  u32 n = 0;
  while (head != tail) {
    const OpRec *r = reinterpret_cast<const OpRec *>(Log() + head % cap);
    if (r->type_ == kOpWrap) {
      head += r->len_;
      continue;
    }
    if (n > 0 && bytes->size() + r->len_ > max_bytes) break;
    bytes->append(reinterpret_cast<const char *>(r), r->len_);
    if (n == 0) *first_seq = r->seq_;
    *last_seq = r->seq_;
    head += r->len_;
    ++n;
  }
  *next_head = head;
  return n;
}

inline void View::ConsumeRingTo(u64 next_head) {
  root_->log_head_.store(next_head, std::memory_order_release);
}

inline void View::MarkApplied(u64 seq) {
  root_->applied_seq_.store(seq, std::memory_order_release);
}

inline int View::Mutate(size_t plen, size_t p2len,
                        const std::function<int()> &fn, size_t p2max) {
  if (plen > kMaxPath || p2len > p2max) return ENAMETOOLONG;
  for (;;) {
    root_->lock_.WriteLock();
    if (HasLogRoomLocked(plen, p2len)) {
      const int rc = fn();
      root_->lock_.WriteUnlock();
      return rc;
    }
    root_->lock_.WriteUnlock();
    if (NoWait()) {
      NoRoom() = true;
      return EAGAIN;  // nothing ran: the caller retries after a yield
    }
    // The runtime drains the log continuously; room follows.
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// ---------------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------------

inline bool View::MintIdLocked(u64 *id) {
  const u64 n = root_->id_next_.load(std::memory_order_relaxed);
  if (n > kCounterMask) return false;  // the 48-bit counter is exhausted
  root_->id_next_.store(n + 1, std::memory_order_relaxed);
  *id = MakeInodeId(root_->instance_, n);
  return true;
}

// ---------------------------------------------------------------------------
// Redo: ApplyLocked (single_fs/DESIGN.md, 2.2). Live ops and replay share it.
// ---------------------------------------------------------------------------

inline bool View::ApplyLocked(const OpRec &r, const std::string &path,
                              const std::string &path2) {
  NoteIdLocked(r.id_);
  switch (r.type_) {
    case kOpCreate:
    case kOpMkdir:
      return ApplyEntryNewLocked(r, path);
    case kOpSymlink:
      return ApplySymlinkLocked(r, path, path2);
    case kOpUnlink:
    case kOpRmdir:
      return ApplyRemoveLocked(r, path);
    case kOpLink:
      return ApplyLinkLocked(r, path2);
    case kOpRename:
      return ApplyRenameLocked(r, path, path2);
    case kOpChmod:
    case kOpChown:
    case kOpUtimens:
      return ApplyAttrLocked(r);
    case kOpTruncate:
    case kOpSize:
      return ApplySizeLocked(r);
    case kOpSetxattr:
      return ApplyXattrLocked(r, path2);
    case kOpRemovexattr:
      return ApplyRemoveXattrLocked(r, path2);
    case kOpRelease:
      return ApplyReleaseLocked(r);
    case kOpTrim:
      return ApplyTrimLocked(r);
    case kOpRecPut:
    case kOpRecDel:
      return ApplyRecLocked(r, path, path2);
    default:
      return false;
  }
}

inline void View::TouchDirLocked(u64 dir_id, const OpRec &r) {
  if (Inode *d = FindInodeLocked(dir_id)) {
    d->mtime_ = r.t1_;
    d->ctime_ = r.t1_;
    d->seq_ = r.seq_;
  }
}

inline bool View::ApplyEntryNewLocked(const OpRec &r,
                                      const std::string &path) {
  if (FindDirOrAnchorLocked(r.pid_, true) == nullptr) return false;
  if (FindInodeLocked(r.id_) == nullptr) {
    // A new inode: insert it before its entry, so a full table fails clean.
    Inode *ino = InsertInodeLocked(r.id_);
    if (ino == nullptr) return false;
    ino->type_ = r.etype_;
    ino->mode_ = r.mode_;
    ino->uid_ = r.uid_;
    ino->gid_ = r.gid_;
    ino->nlink_ = r.etype_ == kSfsTypeDir ? 2 : 1;
    ino->atime_ = r.t2_;
    ino->mtime_ = r.t3_;
    ino->ctime_ = r.t1_;
  }
  if (EnsureEntryLocked(r.pid_, LeafOf(path), r.id_, r.etype_, r.seq_) ==
      nullptr) {
    return false;
  }
  FindInodeLocked(r.id_)->seq_ = r.seq_;
  TouchDirLocked(r.pid_, r);
  return true;
}

inline bool View::ApplySymlinkLocked(const OpRec &r, const std::string &path,
                                     const std::string &target) {
  if (FindDirOrAnchorLocked(r.pid_, true) == nullptr ||
      target.size() > kMaxTarget) {
    return false;
  }
  if (FindInodeLocked(r.id_) == nullptr) {
    const u32 slot = FreeTargetLocked();
    if (slot == kNoSlot) return false;
    Inode *ino = InsertInodeLocked(r.id_);
    if (ino == nullptr) return false;
    Target &tg = Targets()[slot];
    tg.id_ = r.id_;
    tg.len_ = static_cast<u16>(target.size());
    std::memcpy(tg.s_, target.data(), target.size());
    tg.s_[target.size()] = '\0';
    ino->type_ = kSfsTypeSymlink;
    ino->mode_ = r.mode_;
    ino->uid_ = r.uid_;
    ino->gid_ = r.gid_;
    ino->nlink_ = 1;
    ino->size_ = r.size_;
    ino->target_ = slot;
    ino->atime_ = r.t2_;
    ino->mtime_ = r.t3_;
    ino->ctime_ = r.t1_;
  }
  if (EnsureEntryLocked(r.pid_, LeafOf(path), r.id_, kSfsTypeSymlink, r.seq_) ==
      nullptr) {
    return false;
  }
  FindInodeLocked(r.id_)->seq_ = r.seq_;
  TouchDirLocked(r.pid_, r);
  return true;
}

inline bool View::ApplyRemoveLocked(const OpRec &r, const std::string &path) {
  RemoveEntryLocked(r.pid_, LeafOf(path), r.id_, r.seq_);
  if (Inode *ino = FindInodeLocked(r.id_)) {
    if (r.flags_ & kOpFlagFreed) {
      FreeRemovedLocked(ino);
    } else {
      ino->nlink_ = r.nlink_;
      ino->ctime_ = r.t1_;
      ino->seq_ = r.seq_;
    }
  }
  TouchDirLocked(r.pid_, r);
  return true;
}

inline bool View::ApplyLinkLocked(const OpRec &r, const std::string &dst) {
  Inode *ino = FindInodeLocked(r.id_);
  if (ino == nullptr) return false;
  if (EnsureEntryLocked(r.pid_, LeafOf(dst), r.id_, r.etype_, r.seq_) ==
      nullptr) {
    return false;
  }
  ino->nlink_ = r.nlink_;
  ino->ctime_ = r.t1_;
  ino->seq_ = r.seq_;
  TouchDirLocked(r.pid_, r);
  return true;
}

inline bool View::ApplyRenameLocked(const OpRec &r, const std::string &src,
                                    const std::string &dst) {
  RemoveEntryLocked(r.pid_, LeafOf(src), r.id_, r.seq_);
  if (r.id2_ != 0) {
    if (Inode *dino = FindInodeLocked(r.id2_)) {
      if (r.flags_ & kOpFlagFreed2) {
        FreeRemovedLocked(dino);
      } else {
        dino->nlink_ = r.nlink2_;
        dino->ctime_ = r.t1_;
        dino->seq_ = r.seq_;
      }
    }
  }
  if (EnsureEntryLocked(r.pid2_, LeafOf(dst), r.id_, r.etype_, r.seq_) ==
      nullptr) {
    return false;
  }
  if (Inode *moved = FindInodeLocked(r.id_)) {
    moved->ctime_ = r.t1_;
    moved->seq_ = r.seq_;
  }
  TouchDirLocked(r.pid_, r);
  TouchDirLocked(r.pid2_, r);
  return true;
}

inline bool View::ApplyAttrLocked(const OpRec &r) {
  Inode *ino = FindInodeLocked(r.id_);
  if (ino == nullptr) return false;
  switch (r.type_) {
    case kOpChmod:
      ino->mode_ = r.mode_;
      break;
    case kOpChown:
      ino->uid_ = r.uid_;
      ino->gid_ = r.gid_;
      break;
    default:  // kOpUtimens: resulting atime and mtime
      ino->atime_ = r.t2_;
      ino->mtime_ = r.t3_;
      break;
  }
  ino->ctime_ = r.t1_;
  ino->seq_ = r.seq_;
  return true;
}

inline bool View::ApplySizeLocked(const OpRec &r) {
  Inode *ino = FindInodeLocked(r.id_);
  if (ino == nullptr) return false;
  if (r.size_ < ino->size_) ino->shrinks_ += 1;  // see Inode::shrinks_
  ino->size_ = r.size_;
  // A growth raises the stale-extent bound; a shrink keeps it (the bytes
  // past the new size are a pending trim until kOpTrim).
  if (ino->hw_ != kHwUnknown) ino->hw_ = std::max(ino->hw_, r.size_);
  ino->ctime_ = r.t1_;
  ino->mtime_ = r.t3_;
  ino->seq_ = r.seq_;
  return true;
}

inline bool View::ApplyTrimLocked(const OpRec &r) {
  Inode *ino = FindInodeLocked(r.id_);
  if (ino == nullptr) return false;
  ino->hw_ = std::max(ino->size_, r.size_);
  ino->seq_ = r.seq_;
  return true;
}

inline bool View::ApplyXattrLocked(const OpRec &r, const std::string &path2) {
  Inode *ino = FindInodeLocked(r.id_);
  const size_t nul = path2.find('\0');
  if (ino == nullptr || nul == std::string::npos) return false;
  const std::string name = path2.substr(0, nul);
  const std::string value = path2.substr(nul + 1);
  if (value.size() > kMaxXattrValue) return false;
  XattrSlot *x = XattrSlotLocked(r.id_, name, false);
  if (x == nullptr) {
    x = XattrSlotLocked(r.id_, name, true);
    if (x == nullptr) return false;
    ino->nxattr_++;
  }
  if (!XattrStoreLocked(x, value)) return false;
  ino->ctime_ = r.t1_;
  ino->seq_ = r.seq_;
  return true;
}

inline bool View::ApplyRemoveXattrLocked(const OpRec &r,
                                         const std::string &name) {
  Inode *ino = FindInodeLocked(r.id_);
  if (ino == nullptr) return false;
  if (XattrSlot *x = XattrSlotLocked(r.id_, name, false)) {
    XattrDropValueLocked(x);
    x->id_ = detail::kFreedId;
    ino->nxattr_--;
  }
  ino->ctime_ = r.t1_;
  ino->seq_ = r.seq_;
  return true;
}

// ---------------------------------------------------------------------------
// Client operations: validate, reserve, push, apply (all under the lock)
// ---------------------------------------------------------------------------

inline int View::Lookup(const std::string &path, Attr *out) {
  root_->lock_.ReadLock();
  int rc = 0;
  if (SplitPath(path).empty()) {
    Inode *r = FindInodeLocked(root_->root_id_);
    if (r == nullptr) {
      rc = EIO;
    } else {
      FillAttr(*r, out);
    }
  } else {
    Inode *parent = nullptr;
    Dentry *d = nullptr;
    std::string leaf;
    rc = ResolveLeafLocked(path, &parent, &d, nullptr, &leaf);
    if (rc == 0) {
      if (d == nullptr || d->state_ != kDentLive) {
        rc = ENOENT;
      } else if (Inode *ino = FindInodeLocked(d->child_)) {
        FillAttr(*ino, out);
      } else {
        rc = EIO;  // a live entry without its inode
      }
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

inline int View::Create(const std::string &path, u32 mode, u32 uid, u32 gid,
                        bool excl, u64 now, Attr *out, bool *created) {
  *created = false;
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *parent = nullptr;
    Dentry *d = nullptr;
    u64 h = 0;
    std::string leaf;
    int rc = ResolveLeafLocked(path, &parent, &d, &h, &leaf);
    if (rc != 0) return rc;
    if (d != nullptr && d->state_ == kDentLive) {
      if (excl) return EEXIST;
      Inode *ino = FindInodeLocked(d->child_);
      if (ino == nullptr) return EIO;
      if (ino->type_ == kSfsTypeDir) return EISDIR;
      FillAttr(*ino, out);
      return 0;
    }
    if (leaf.size() > kMaxName) return ENAMETOOLONG;
    if (!HasInodeRoomLocked() || !HasEntryRoomLocked(d)) return ENOSPC;
    u64 id = 0;
    if (!MintIdLocked(&id)) return EAGAIN;
    OpRec r = NewRecLocked(kOpCreate, id, now);
    r.pid_ = parent->id_;
    r.etype_ = kSfsTypeFile;
    r.mode_ = mode & 07777u;
    r.uid_ = uid;
    r.gid_ = gid;
    r.nlink_ = 1;
    if (!PushApplyLocked(&r, path, std::string())) return EIO;
    FillAttr(*FindInodeLocked(id), out);
    *created = true;
    return 0;
  });
}

inline int View::Mkdir(const std::string &path, u32 mode, u32 uid, u32 gid,
                       u64 now) {
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *parent = nullptr;
    Dentry *d = nullptr;
    u64 h = 0;
    std::string leaf;
    int rc = ResolveLeafLocked(path, &parent, &d, &h, &leaf);
    if (rc != 0) return rc;
    if (d != nullptr && d->state_ == kDentLive) return EEXIST;
    if (leaf.size() > kMaxName) return ENAMETOOLONG;
    if (!HasInodeRoomLocked() || !HasEntryRoomLocked(d)) return ENOSPC;
    u64 id = 0;
    if (!MintIdLocked(&id)) return EAGAIN;
    OpRec r = NewRecLocked(kOpMkdir, id, now);
    r.pid_ = parent->id_;
    r.etype_ = kSfsTypeDir;
    r.mode_ = mode & 07777u;
    r.uid_ = uid;
    r.gid_ = gid;
    return PushApplyLocked(&r, path, std::string()) ? 0 : EIO;
  });
}

inline int View::Symlink(const std::string &target, const std::string &path,
                         u32 uid, u32 gid, u64 now) {
  if (target.size() > kMaxTarget) return ENAMETOOLONG;
  return Mutate(path.size(), target.size(), [&]() -> int {
    Inode *parent = nullptr;
    Dentry *d = nullptr;
    u64 h = 0;
    std::string leaf;
    int rc = ResolveLeafLocked(path, &parent, &d, &h, &leaf);
    if (rc != 0) return rc;
    if (d != nullptr && d->state_ == kDentLive) return EEXIST;
    if (leaf.size() > kMaxName) return ENAMETOOLONG;
    if (!HasInodeRoomLocked() || !HasEntryRoomLocked(d)) return ENOSPC;
    if (FreeTargetLocked() == kNoSlot) return ENOSPC;
    u64 id = 0;
    if (!MintIdLocked(&id)) return EAGAIN;
    OpRec r = NewRecLocked(kOpSymlink, id, now);
    r.pid_ = parent->id_;
    r.etype_ = kSfsTypeSymlink;
    r.mode_ = 0777;
    r.uid_ = uid;
    r.gid_ = gid;
    r.nlink_ = 1;
    r.size_ = target.size();
    return PushApplyLocked(&r, path, target) ? 0 : EIO;
  });
}

inline int View::Readlink(const std::string &path, std::string *target) {
  root_->lock_.ReadLock();
  Inode *parent = nullptr;
  Dentry *d = nullptr;
  std::string leaf;
  int rc = ResolveLeafLocked(path, &parent, &d, nullptr, &leaf);
  if (rc == 0) {
    Inode *ino = (d != nullptr && d->state_ == kDentLive)
                     ? FindInodeLocked(d->child_)
                     : nullptr;
    if (d == nullptr || d->state_ != kDentLive) {
      rc = ENOENT;
    } else if (ino == nullptr || (ino->type_ == kSfsTypeSymlink &&
                                  ino->target_ == kNoSlot)) {
      rc = EIO;  // a live entry without its inode or target
    } else if (ino->type_ != kSfsTypeSymlink) {
      rc = EINVAL;
    } else {
      const Target &t = Targets()[ino->target_];
      target->assign(t.s_, t.len_);
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

/**
 * Whether a directory has no live entries (lock held).
 * @param table the dentry table
 * @param dir the directory's inode
 * @return true when none of its entries is live
 */
inline bool DirEmptyLocked(Dentry *table, const Inode *dir) {
  for (u32 s = dir->first_child_; s != kNoSlot; s = table[s].next_) {
    if (table[s].state_ == kDentLive) return false;
  }
  return true;
}

inline int View::RemoveLocked(const std::string &path, bool dir, u64 now) {
  Inode *parent = nullptr;
  Dentry *d = nullptr;
  std::string leaf;
  int rc = ResolveLeafLocked(path, &parent, &d, nullptr, &leaf);
  if (rc != 0) return rc;
  if (d == nullptr || d->state_ != kDentLive) return ENOENT;
  Inode *ino = FindInodeLocked(d->child_);
  if (ino == nullptr) return EIO;
  OpRec r = NewRecLocked(dir ? kOpRmdir : kOpUnlink, ino->id_, now);
  r.pid_ = parent->id_;
  r.etype_ = ino->type_;
  if (dir) {
    if (ino->type_ != kSfsTypeDir) return ENOTDIR;
    if (!DirEmptyLocked(Dentries(), ino)) return ENOTEMPTY;
    r.flags_ |= kOpFlagFreed;
  } else {
    if (ino->type_ == kSfsTypeDir) return EISDIR;
    if (ino->nlink_ > 1) {
      r.nlink_ = ino->nlink_ - 1;
    } else if (ino->opens_ == 0) {
      r.flags_ |= kOpFlagFreed;
    } else {
      r.nlink_ = 0;  // unlinked while open: kept until the last close
    }
  }
  return PushApplyLocked(&r, path, std::string()) ? 0 : EIO;
}

inline int View::Unlink(const std::string &path, u64 now) {
  return Mutate(path.size(), 0,
                [&]() -> int { return RemoveLocked(path, false, now); });
}

inline int View::Rmdir(const std::string &path, u64 now) {
  return Mutate(path.size(), 0,
                [&]() -> int { return RemoveLocked(path, true, now); });
}

inline int View::Rename(const std::string &src, const std::string &dst,
                        bool noreplace, u64 now) {
  return Mutate(src.size(), dst.size(), [&]() -> int {
    Inode *sp = nullptr;
    Inode *dp = nullptr;
    Dentry *sd = nullptr;
    Dentry *dd = nullptr;
    u64 dh = 0;
    std::string sleaf;
    std::string dleaf;
    int rc = ResolveLeafLocked(src, &sp, &sd, nullptr, &sleaf);
    if (rc != 0) return rc;
    if (sd == nullptr || sd->state_ != kDentLive) return ENOENT;
    Inode *sino = FindInodeLocked(sd->child_);
    if (sino == nullptr) return EIO;
    // The destination's parent chain must not pass through the source
    // directory (moving a directory under itself).
    const std::vector<std::string> dcomps = SplitPath(dst);
    if (dcomps.empty()) return EBUSY;
    {
      Inode *cur = FindInodeLocked(root_->root_id_);
      for (size_t i = 0; cur != nullptr && i + 1 < dcomps.size(); ++i) {
        if (cur->id_ == sino->id_) return EINVAL;
        Dentry *c = FindDentLocked(cur->id_, dcomps[i], nullptr);
        if (c == nullptr || c->state_ != kDentLive) break;
        cur = FindInodeLocked(c->child_);
      }
      if (cur != nullptr && cur->id_ == sino->id_) return EINVAL;
    }
    rc = ResolveLeafLocked(dst, &dp, &dd, &dh, &dleaf);
    if (rc != 0) return rc;
    if (dleaf.size() > kMaxName) return ENAMETOOLONG;
    if (dd == sd) return noreplace ? EEXIST : 0;  // the same entry
    OpRec r = NewRecLocked(kOpRename, sino->id_, now);
    r.pid_ = sp->id_;
    r.pid2_ = dp->id_;
    r.etype_ = sino->type_;
    r.flags_ = noreplace ? static_cast<u32>(kOpFlagNoReplace) : 0u;
    if (dd != nullptr && dd->state_ == kDentLive) {
      if (noreplace) return EEXIST;
      if (dd->child_ == sd->child_) return 0;  // two names of one file
      Inode *dino = FindInodeLocked(dd->child_);
      if (dino == nullptr) return EIO;
      if (sino->type_ == kSfsTypeDir && dino->type_ != kSfsTypeDir) {
        return ENOTDIR;
      }
      if (sino->type_ != kSfsTypeDir && dino->type_ == kSfsTypeDir) {
        return EISDIR;
      }
      r.id2_ = dino->id_;
      r.etype2_ = dino->type_;
      if (dino->type_ == kSfsTypeDir) {
        if (!DirEmptyLocked(Dentries(), dino)) return ENOTEMPTY;
        r.flags_ |= kOpFlagFreed2;
      } else if (dino->nlink_ > 1) {
        r.nlink2_ = dino->nlink_ - 1;
      } else if (dino->opens_ == 0) {
        r.flags_ |= kOpFlagFreed2;
      } else {
        r.nlink2_ = 0;  // replaced while open: kept until the last close
      }
    }
    if (!HasEntryRoomLocked(dd)) return ENOSPC;
    return PushApplyLocked(&r, src, dst) ? 0 : EIO;
  });
}

inline int View::Link(const std::string &src, const std::string &dst,
                      u64 now) {
  return Mutate(src.size(), dst.size(), [&]() -> int {
    Inode *sp = nullptr;
    Inode *dp = nullptr;
    Dentry *sd = nullptr;
    Dentry *dd = nullptr;
    u64 dh = 0;
    std::string sleaf;
    std::string dleaf;
    int rc = ResolveLeafLocked(src, &sp, &sd, nullptr, &sleaf);
    if (rc != 0) return rc;
    if (sd == nullptr || sd->state_ != kDentLive) return ENOENT;
    Inode *sino = FindInodeLocked(sd->child_);
    if (sino == nullptr) return EIO;
    if (sino->type_ == kSfsTypeDir) return EPERM;
    rc = ResolveLeafLocked(dst, &dp, &dd, &dh, &dleaf);
    if (rc != 0) return rc;
    if (dd != nullptr && dd->state_ == kDentLive) return EEXIST;
    if (dleaf.size() > kMaxName) return ENAMETOOLONG;
    if (!HasEntryRoomLocked(dd)) return ENOSPC;
    OpRec r = NewRecLocked(kOpLink, sino->id_, now);
    r.pid_ = dp->id_;
    r.etype_ = sino->type_;
    r.nlink_ = sino->nlink_ + 1;
    return PushApplyLocked(&r, src, dst) ? 0 : EIO;
  });
}

inline int View::Chmod(const std::string &path, u32 mode, u64 now) {
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *ino = nullptr;
    const int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    OpRec r = NewRecLocked(kOpChmod, ino->id_, now);
    r.mode_ = mode & 07777u;
    return PushApplyLocked(&r, path, std::string()) ? 0 : EIO;
  });
}

inline int View::Chown(const std::string &path, u32 uid, u32 gid, u64 now) {
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *ino = nullptr;
    const int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    OpRec r = NewRecLocked(kOpChown, ino->id_, now);
    r.uid_ = (uid == kNoChange ? ino->uid_ : uid);  // resulting values
    r.gid_ = (gid == kNoChange ? ino->gid_ : gid);
    return PushApplyLocked(&r, path, std::string()) ? 0 : EIO;
  });
}

inline int View::Utimens(const std::string &path, u64 atime, u64 mtime,
                         u64 now) {
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *ino = nullptr;
    const int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    OpRec r = NewRecLocked(kOpUtimens, ino->id_, now);
    r.t2_ = (atime != 0 ? atime : ino->atime_);  // resulting values
    r.t3_ = (mtime != 0 ? mtime : ino->mtime_);
    return PushApplyLocked(&r, path, std::string()) ? 0 : EIO;
  });
}

inline bool View::WaitApplied(u64 seq, double timeout_ms) {
  if (root_->applied_seq_.load(std::memory_order_acquire) >= seq) return true;
  Urge();
  const auto t0 = std::chrono::steady_clock::now();
  bool ok = true;
  while (root_->applied_seq_.load(std::memory_order_acquire) < seq) {
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (ms >= timeout_ms) {
      ok = false;
      break;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  Unurge();
  return ok;
}

inline int View::Truncate(const std::string &path, u64 size, u64 now, u64 *id,
                          u64 *old_size, u64 *seq) {
  return Mutate(path.size(), 0, [&]() -> int {
    Inode *ino = nullptr;
    int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    if (ino->type_ == kSfsTypeDir) return EISDIR;
    if (ino->type_ != kSfsTypeFile) return EINVAL;
    *old_size = ino->size_;
    *id = ino->id_;
    OpRec r = NewRecLocked(kOpTruncate, ino->id_, now);
    r.size_ = size;
    if (!PushApplyLocked(&r, path, std::string())) return EIO;
    *seq = r.seq_;
    return 0;
  });
}

inline int View::TruncateId(u64 id, u64 size, u64 now, u64 *old_size,
                            u64 *seq) {
  return Mutate(0, 0, [&]() -> int {
    Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return ENOENT;  // unlinked and freed while open
    if (ino->type_ == kSfsTypeDir) return EISDIR;
    if (ino->type_ != kSfsTypeFile) return EINVAL;
    *old_size = ino->size_;
    OpRec r = NewRecLocked(kOpTruncate, id, now);
    r.size_ = size;
    if (!PushApplyLocked(&r, std::string(), std::string())) return EIO;
    *seq = r.seq_;
    return 0;
  });
}

inline void View::RaiseSize(u64 id, u64 end, u64 mtime) {
  (void)Mutate(0, 0, [&]() -> int {
    Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return 0;
    const u64 size = std::max(ino->size_, end);
    const u64 m = std::max(ino->mtime_, mtime);
    const u64 c = std::max(ino->ctime_, mtime);
    if (size == ino->size_ && m == ino->mtime_ && c == ino->ctime_) return 0;
    OpRec r = NewRecLocked(kOpSize, id, c);
    r.size_ = size;
    r.t3_ = m;
    (void)PushApplyLocked(&r, std::string(), std::string());
    return 0;
  });
}

inline int View::ReserveSize(u64 id, u64 end, u64 now) {
  return Mutate(0, 0, [&]() -> int {
    Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return ENOENT;
    OpRec r = NewRecLocked(kOpSize, id, std::max(ino->ctime_, now));
    r.size_ = std::max(ino->size_, end);
    r.t3_ = std::max(ino->mtime_, now);
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

inline bool View::LowerSize(u64 id, u64 expect, u64 to, u64 now) {
  bool lowered = false;
  (void)Mutate(0, 0, [&]() -> int {
    Inode *ino = FindInodeLocked(id);
    if (ino == nullptr || ino->size_ != expect || to >= expect) return 0;
    OpRec r = NewRecLocked(kOpTruncate, id, std::max(ino->ctime_, now));
    r.size_ = to;
    r.t3_ = ino->mtime_;
    lowered = PushApplyLocked(&r, std::string(), std::string());
    return 0;
  });
  return lowered;
}

inline int View::MarkTrimmed(u64 id, u64 size) {
  return Mutate(0, 0, [&]() -> int {
    Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return ENOENT;
    OpRec r = NewRecLocked(kOpTrim, id, ino->ctime_);
    r.size_ = size;
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

inline bool View::SizeAndHw(u64 id, u64 *size, u64 *hw, u32 *type) {
  root_->lock_.ReadLock();
  Inode *ino = FindInodeLocked(id);
  if (ino != nullptr) {
    *size = ino->size_;
    *hw = ino->hw_;
    if (type != nullptr) *type = ino->type_;
  }
  root_->lock_.ReadUnlock();
  return ino != nullptr;
}

inline std::vector<std::tuple<u64, u64, u64>> View::PendingTrims() {
  std::vector<std::tuple<u64, u64, u64>> out;
  root_->lock_.ReadLock();
  const Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    const Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ != kSfsTypeFile || ino.hw_ == kHwUnknown) continue;
    if (ino.hw_ > ino.size_) out.emplace_back(ino.id_, ino.size_, ino.hw_);
  }
  root_->lock_.ReadUnlock();
  return out;
}

inline void View::MarkAllHwUnknown() {
  root_->lock_.WriteLock();
  Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFile) ino.hw_ = kHwUnknown;
  }
  root_->lock_.WriteUnlock();
}

inline void View::CoverWrite(u64 id, u64 end) {
  root_->lock_.WriteLock();
  Inode *ino = FindInodeLocked(id);
  if (ino != nullptr && ino->type_ == kSfsTypeFile && ino->hw_ != kHwUnknown &&
      end > ino->size_) {
    ino->hw_ = std::max(ino->hw_, end);
  }
  root_->lock_.WriteUnlock();
}

inline void View::MarkHwUnknown(u64 id) {
  root_->lock_.WriteLock();
  Inode *ino = FindInodeLocked(id);
  if (ino != nullptr && ino->type_ == kSfsTypeFile) ino->hw_ = kHwUnknown;
  root_->lock_.WriteUnlock();
}

inline bool View::StatId(u64 id, Attr *out) {
  root_->lock_.ReadLock();
  Inode *ino = FindInodeLocked(id);
  if (ino != nullptr) FillAttr(*ino, out);
  root_->lock_.ReadUnlock();
  return ino != nullptr;
}

inline bool View::InodeSeq(u64 id, u64 *seq) {
  root_->lock_.ReadLock();
  Inode *ino = FindInodeLocked(id);
  if (ino != nullptr) *seq = ino->seq_;
  root_->lock_.ReadUnlock();
  return ino != nullptr;
}

inline int View::Readdir(const std::string &path, std::vector<DirEnt> *out) {
  root_->lock_.ReadLock();
  Inode *dir = nullptr;
  int rc = ResolveAnyLocked(path, &dir);
  if (rc == 0) {
    if (dir->type_ != kSfsTypeDir) {
      rc = ENOTDIR;
    } else {
      for (u32 s = dir->first_child_; s != kNoSlot;
           s = Dentries()[s].next_) {
        const Dentry &d = Dentries()[s];
        if (d.state_ != kDentLive) continue;
        DirEnt e;
        e.name.assign(d.name_, d.len_);
        e.id = d.child_;
        e.type = d.type_;
        out->push_back(std::move(e));
      }
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

// ---------------------------------------------------------------------------
// Extended attributes
// ---------------------------------------------------------------------------

inline XattrSlot *View::XattrSlotLocked(u64 id, const std::string &name,
                                        bool insert) {
  const u32 mask = root_->n_xattrs_ - 1;
  XattrSlot *t = Xattrs();
  u64 h = detail::Mix(id);
  for (unsigned char c : name) {
    h ^= c;
    h *= 1099511628211ull;
  }
  u32 i = static_cast<u32>(h) & mask;
  XattrSlot *free_slot = nullptr;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    XattrSlot &x = t[i];
    if (x.id_ == 0) {
      if (free_slot == nullptr) free_slot = &x;
      break;
    }
    if (x.id_ == detail::kFreedId) {
      if (free_slot == nullptr) free_slot = &x;
      continue;
    }
    if (x.id_ == id && x.hash_ == h && x.name_len_ == name.size() &&
        std::memcmp(x.name_, name.data(), name.size()) == 0) {
      return &x;
    }
  }
  if (!insert || free_slot == nullptr) return nullptr;
  free_slot->id_ = id;
  free_slot->hash_ = h;
  free_slot->name_len_ = static_cast<u16>(name.size());
  std::memcpy(free_slot->name_, name.data(), name.size());
  free_slot->name_[name.size()] = '\0';
  free_slot->val_len_ = 0;
  return free_slot;
}

inline bool View::HasXattrRoomLocked(u64 id, const std::string &name) {
  if (XattrSlotLocked(id, name, false) != nullptr) return true;
  const XattrSlot *t = Xattrs();
  for (u32 i = 0; i < root_->n_xattrs_; ++i) {
    if (t[i].id_ == 0 || t[i].id_ == detail::kFreedId) return true;
  }
  return false;
}

inline bool View::XattrStoreLocked(XattrSlot *x, const std::string &value) {
  XattrDropValueLocked(x);
  if (value.size() > kXattrInline) {
    if (!RecStoreLocked(XattrRecId(x), value)) return false;
  } else {
    std::memcpy(x->val_, value.data(), value.size());
  }
  x->val_len_ = static_cast<u32>(value.size());
  return true;
}

inline void View::XattrValueLocked(XattrSlot *x, std::string *out) {
  if (x->val_len_ <= kXattrInline) {
    out->assign(x->val_, x->val_len_);
  } else if (!RecReadLocked(XattrRecId(x), out)) {
    out->clear();  // fsck reports the missing chunk
  }
}

inline void View::XattrDropValueLocked(XattrSlot *x) {
  if (x->val_len_ > kXattrInline) RecDropLocked(XattrRecId(x));
  x->val_len_ = 0;
}

inline void View::FreeXattrsLocked(Inode *ino) {
  XattrSlot *t = Xattrs();
  for (u32 i = 0; i < root_->n_xattrs_ && ino->nxattr_ != 0; ++i) {
    if (t[i].id_ == ino->id_) {
      XattrDropValueLocked(&t[i]);
      t[i].id_ = detail::kFreedId;
      ino->nxattr_--;
    }
  }
  ino->nxattr_ = 0;
}

inline int View::Setxattr(const std::string &path, const std::string &name,
                          const std::string &value, u32 flags, u64 now) {
  if (name.empty() || name.size() > kMaxName) return ERANGE;
  if (value.size() > kMaxXattrValue) return E2BIG;
  std::string rec2 = name;
  rec2.push_back('\0');
  rec2.append(value);
  return Mutate(path.size(), rec2.size(), [&]() -> int {
    Inode *ino = nullptr;
    int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    XattrSlot *x = XattrSlotLocked(ino->id_, name, false);
    if (x != nullptr && (flags & 1u)) return EEXIST;   // XATTR_CREATE
    if (x == nullptr && (flags & 2u)) return ENODATA;  // XATTR_REPLACE
    if (x == nullptr && !HasXattrRoomLocked(ino->id_, name)) return ENOSPC;
    if (value.size() > kXattrInline) {
      // The spilled value's chunks, less the ones its old value frees.
      u32 old = 0;
      if (x != nullptr && x->val_len_ > kXattrInline) {
        old = RecChunks(x->val_len_);
      }
      const u64 high = u64(root_->n_records_) * 7 / 8;
      const u64 used = root_->used_records_.load(std::memory_order_relaxed);
      if (used - old + RecChunks(value.size()) > high) return ENOSPC;
    }
    OpRec r = NewRecLocked(kOpSetxattr, ino->id_, now);
    r.flags_ = flags;
    return PushApplyLocked(&r, path, rec2) ? 0 : EIO;
  }, kMaxOpPath2);
}

inline int View::Getxattr(const std::string &path, const std::string &name,
                          std::string *value) {
  root_->lock_.ReadLock();
  Inode *ino = nullptr;
  int rc = ResolveAnyLocked(path, &ino);
  if (rc == 0) {
    if (XattrSlot *x = XattrSlotLocked(ino->id_, name, false)) {
      XattrValueLocked(x, value);
    } else {
      rc = ENODATA;
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

inline int View::Listxattr(const std::string &path, std::string *names) {
  root_->lock_.ReadLock();
  Inode *ino = nullptr;
  int rc = ResolveAnyLocked(path, &ino);
  if (rc == 0) {
    names->clear();
    const XattrSlot *t = Xattrs();
    u32 left = ino->nxattr_;
    for (u32 i = 0; i < root_->n_xattrs_ && left != 0; ++i) {
      if (t[i].id_ != ino->id_) continue;
      names->append(t[i].name_, t[i].name_len_);
      names->push_back('\0');
      --left;
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

inline int View::Removexattr(const std::string &path, const std::string &name,
                             u64 now) {
  return Mutate(path.size(), name.size(), [&]() -> int {
    Inode *ino = nullptr;
    int rc = ResolveAnyLocked(path, &ino);
    if (rc != 0) return rc;
    if (XattrSlotLocked(ino->id_, name, false) == nullptr) return ENODATA;
    OpRec r = NewRecLocked(kOpRemovexattr, ino->id_, now);
    return PushApplyLocked(&r, path, name) ? 0 : EIO;
  });
}

// ---------------------------------------------------------------------------
// Append locks
// ---------------------------------------------------------------------------

inline AppendSlot *View::AppendSlotLocked(u64 id, bool insert) {
  const u32 mask = root_->n_appends_ - 1;
  AppendSlot *t = Appends();
  u32 i = static_cast<u32>(detail::Mix(id)) & mask;
  AppendSlot *free_slot = nullptr;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    if (t[i].id_ == id) return &t[i];
    if (t[i].id_ == detail::kFreedId) {
      if (free_slot == nullptr) free_slot = &t[i];
      continue;
    }
    if (t[i].id_ == 0) {
      if (free_slot == nullptr) free_slot = &t[i];
      break;
    }
  }
  if (!insert || free_slot == nullptr) return nullptr;
  std::memset(free_slot, 0, sizeof(AppendSlot));
  free_slot->id_ = id;
  return free_slot;
}

inline int View::SizeLock(u64 id) {
  const u32 me = static_cast<u32>(ctp::TimedMutex::MyPid());
  for (u32 spin = 0;; ++spin) {
    root_->lock_.WriteLock();
    AppendSlot *a = AppendSlotLocked(id, true);
    if (a == nullptr) {
      root_->lock_.WriteUnlock();
      return ENOSPC;
    }
    if (a->locked_ == 0) {
      // The holder's pid: the runtime frees it if the holder dies.
      a->locked_ = me;
      root_->lock_.WriteUnlock();
      detail::NsCrashHit(detail::kNsCpSizeLocked);
      return 0;
    }
    root_->lock_.WriteUnlock();
    detail::NsBackoff(spin);
  }
}

inline bool View::TrySizeLock(u64 id) {
  root_->lock_.WriteLock();
  AppendSlot *a = AppendSlotLocked(id, true);
  const bool got = a != nullptr && a->locked_ == 0;
  if (got) a->locked_ = static_cast<u32>(ctp::TimedMutex::MyPid());
  root_->lock_.WriteUnlock();
  return got;
}

inline void View::SizeUnlock(u64 id) {
  root_->lock_.WriteLock();
  if (AppendSlot *a = AppendSlotLocked(id, false)) {
    a->locked_ = 0;
    a->id_ = detail::kFreedId;
  }
  root_->lock_.WriteUnlock();
}

// ---------------------------------------------------------------------------
// Open handles. Each open is its own OpenSlot (so a pid's opens of one inode
// are counted separately); the inode's opens_ is the number of its slots.
// Opening adds no record: the open count is runtime state, rebuilt from the
// slots (RecountOpensLocked). Only a last close of an unlinked inode logs
// (kOpRelease), because it frees the inode and its data.
// ---------------------------------------------------------------------------

inline OpenSlot *View::OpenSlotLocked(u64 id, u32 pid, bool insert) {
  const u32 mask = root_->n_opens_ - 1;
  OpenSlot *t = OpenSlots();
  u32 i = static_cast<u32>(detail::Mix(id ^ (u64(pid) << 40))) & mask;
  OpenSlot *spare = nullptr;  // first freed or empty slot on the probe path
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    OpenSlot &s = t[i];
    if (!insert && s.id_ == id && s.pid_ == pid) return &s;
    if (s.id_ == 0 || s.id_ == detail::kFreedId) {
      if (spare == nullptr) spare = &s;
      if (s.id_ == 0) break;  // the probe chain ends here
    }
  }
  if (!insert || spare == nullptr) return nullptr;
  spare->id_ = id;
  spare->pid_ = pid;
  spare->pad_ = 0;
  return spare;
}

inline int View::OpenId(u64 id, u32 pid) {
  root_->lock_.WriteLock();
  int rc = 0;
  Inode *ino = FindInodeLocked(id);
  if (ino == nullptr) {
    rc = ENOENT;
  } else if (OpenSlotLocked(id, pid, true) == nullptr) {
    rc = ENOSPC;
  } else {
    ino->opens_ += 1;
  }
  root_->lock_.WriteUnlock();
  return rc;
}

inline int View::CloseId(u64 id, u32 pid, u64 now) {
  return Mutate(0, 0,
                [&]() -> int { return ReleaseOpenLocked(id, pid, now); });
}

inline int View::ReleaseOpenLocked(u64 id, u32 pid, u64 now) {
  OpenSlot *s = OpenSlotLocked(id, pid, false);
  if (s == nullptr) return ENOENT;
  s->id_ = detail::kFreedId;
  s->pid_ = 0;
  Inode *ino = FindInodeLocked(id);
  if (ino == nullptr) return 0;
  if (ino->opens_ > 0) ino->opens_ -= 1;
  if (ino->opens_ != 0 || ino->nlink_ != 0) return 0;
  // The last handle on an unlinked inode: free it, and let the drain delete
  // its data (CollectFreedFiles reads kOpFlagFreed).
  OpRec r = NewRecLocked(kOpRelease, id, now);
  r.etype_ = ino->type_;
  r.flags_ = kOpFlagFreed;
  return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
}

inline bool View::ApplyReleaseLocked(const OpRec &r) {
  if ((r.flags_ & kOpFlagFreed) == 0) return true;
  if (Inode *ino = FindInodeLocked(r.id_)) FreeRemovedLocked(ino);
  return true;  // already freed: replaying the release changes nothing
}

inline std::vector<u64> View::TakeOrphans() {
  std::lock_guard<std::mutex> g(orphan_mu_);
  std::vector<u64> out;
  out.swap(orphans_);
  return out;
}

// ---------------------------------------------------------------------------
// Repair helpers that do not rebuild (sfs_ns_repair_impl.h has the rest)
// ---------------------------------------------------------------------------

inline View::RepairGuard::RepairGuard(View *v) : v_(v) {
  NsLock &l = v_->root_->lock_;
  const u64 me = l.NewWriterId();
  for (u32 spin = 0;; ++spin) {
    u64 expect = 0;
    if (l.writer_.compare_exchange_weak(expect, me,
                                        std::memory_order_seq_cst)) {
      // A dead reader's bit would hold this thread: clear dead holds inline.
      l.WaitReaders([this] { v_->ReapAndFreeze(); });
      write_ = true;
      return;
    }
    if (expect & NsLock::kFrozen) {
      frozen_ = std::unique_lock<std::mutex>(v_->frozen_mu_);
      return;
    }
    detail::NsBackoff(spin);
    if (spin % NsLock::kStallSpins == NsLock::kStallSpins - 1) {
      v_->ReapAndFreeze();  // a dead writer is frozen out
    }
  }
}

inline View::RepairGuard::~RepairGuard() {
  if (write_) v_->root_->lock_.WriteUnlock();
}

inline void View::ReapAndFreeze() {
  // Called while a lock wait spins: takes no mutex (the caller may hold
  // repair_mu_ on this same thread).
  std::set<u32> dead;
  ReapDeadThreads(&dead);
  u32 frozen_pid = 0;
  FreezeDeadWriter(dead, &frozen_pid);
}

inline bool View::FreezeDeadWriter(const std::set<u32> &dead,
                                   u32 *frozen_pid) {
  *frozen_pid = 0;
  NsLock &l = root_->lock_;
  const u64 w = l.writer_.load(std::memory_order_acquire);
  const u32 wpid = static_cast<u32>(w >> 32);
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  if (w == 0 || (w & NsLock::kFrozen) != 0 || wpid == self ||
      (!dead.count(wpid) && ctp::TimedMutex::IsProcessAlive(wpid, 0))) {
    return false;
  }
  // A writer died mid-change: its table edits may be half-done. Lock clients
  // out (frozen) until the tables are rebuilt from the durable image.
  const u64 frozen = (static_cast<u64>(self) << 32) | NsLock::kFrozen;
  u64 expect = w;
  if (!l.writer_.compare_exchange_strong(expect, frozen)) return false;
  *frozen_pid = wpid;
  return true;
}

inline u32 View::ReapDeadThreads(std::set<u32> *dead) {
  NsLock &l = root_->lock_;
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  const u32 hw = l.hw_.load(std::memory_order_acquire);
  std::set<u32> alive;
  u32 freed = 0;
  for (u32 i = 0; i < hw; ++i) {
    NsThread &t = l.threads_[i];
    const u32 pid = t.pid_.load(std::memory_order_acquire);
    if (pid == 0 || pid == self || alive.count(pid)) continue;
    if (!dead->count(pid)) {
      if (ctp::TimedMutex::IsProcessAlive(pid, t.start_)) {
        alive.insert(pid);
        continue;
      }
      dead->insert(pid);
    }
    // Its read hold (exactly its bit) goes; then the slot is free.
    l.readers_[i / 64].fetch_and(~(1ull << (i % 64)), std::memory_order_acq_rel);
    t.nest_ = 0;
    t.pid_.store(0, std::memory_order_release);
    ++freed;
  }
  return freed;
}

inline void View::FreeDeadAppendLocks(const std::set<u32> &dead) {
  // The holder of an append lock need not be a registered thread (writers
  // are not): check each holder's liveness, once per pid.
  AppendSlot *a = Appends();
  std::set<u32> gone(dead);
  std::set<u32> alive;
  bool any = false;
  for (u32 i = 0; i < root_->n_appends_; ++i) {
    const u32 h = a[i].locked_;
    if (h == 0 || a[i].id_ == 0 || a[i].id_ == detail::kFreedId ||
        alive.count(h) || gone.count(h)) {
      any = any || gone.count(h) != 0;
      continue;
    }
    if (ctp::TimedMutex::IsProcessAlive(h, 0)) {
      alive.insert(h);
    } else {
      gone.insert(h);
      any = true;
    }
  }
  if (!any) return;
  RepairGuard g(this);
  for (u32 i = 0; i < root_->n_appends_; ++i) {
    if (a[i].id_ != 0 && a[i].id_ != detail::kFreedId && a[i].locked_ != 0 &&
        gone.count(a[i].locked_)) {
      a[i].locked_ = 0;
      a[i].id_ = detail::kFreedId;
    }
  }
  released_size_locks_.store(true, std::memory_order_release);
}

}  // namespace clio::cte::single_fs::ns

#endif  // CLIO_CTE_SINGLE_FS_SFS_NS_IMPL_H_
