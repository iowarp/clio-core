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
 * Implementation of sfs_ns.h (included at its end): checkpoints, rebuild
 * from the durable image, and dead-writer repair (single_fs/DESIGN.md,
 * 2.2.1). The tables are never repaired piecemeal: they are rebuilt from
 * the last checkpoint, the journal after it, and the ring, so a change
 * whose record was written is redone and one whose record was not is gone.
 */
#ifndef CLIO_CTE_SINGLE_FS_SFS_NS_REPAIR_IMPL_H_
#define CLIO_CTE_SINGLE_FS_SFS_NS_REPAIR_IMPL_H_

#include <chrono>
#include <mutex>

namespace clio::cte::single_fs::ns {

inline bool View::DeadWriterPending() const {
  const u64 w = root_->lock_.writer_.load(std::memory_order_acquire);
  if (w == 0) return false;
  if ((w & NsLock::kFrozen) != 0) return true;
  const u32 wpid = static_cast<u32>(w >> 32);
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  if (wpid == self) return false;
  return !ctp::TimedMutex::IsProcessAlive(wpid, 0);
}

inline u32 View::RepairDead(const DurableImage *img) {
  std::lock_guard<std::mutex> g(repair_mu_);
  std::set<u32> dead;
  const u32 freed = ReapDeadThreads(&dead);
  NsLock &l = root_->lock_;
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  if (img != nullptr) {
    u32 frozen_pid = 0;
    if (FreezeDeadWriter(dead, &frozen_pid)) dead.insert(frozen_pid);
    // Frozen by this process and not yet rebuilt: finish the rebuild.
    if (l.Frozen() && static_cast<u32>(l.writer_.load() >> 32) == self) {
      RebuildAfterWriterDeath(*img);
    }
  }
  FreeDeadAppendLocks(dead);
  if (!DeadWriterPending()) ReleaseDeadOpens();
  return freed;
}

inline void View::RebuildAfterWriterDeath(const DurableImage &img) {
  std::lock_guard<std::mutex> g(frozen_mu_);  // runtime threads stay out
  // Live readers may still be inside a read section of the torn tables:
  // wait for them (dead ones are cleared by the stall callback).
  root_->lock_.WaitReaders([this] {
    std::set<u32> dead;
    ReapDeadThreads(&dead);
  });
  bool ckpt_ok = true;
  (void)RebuildLocked(img, &ckpt_ok);
  if (!ckpt_ok) {
    HLOG(kError, "single_fs: the checkpoint is malformed; the rebuilt "
         "namespace holds only the journal and the ring");
  }
  root_->lock_.writer_.store(0, std::memory_order_release);
}

inline bool View::RecoverFrom(const DurableImage &img, u64 *cursor) {
  root_->lock_.WriteLock();
  bool ckpt_ok = true;
  *cursor = RebuildLocked(img, &ckpt_ok);
  root_->lock_.WriteUnlock();
  return ckpt_ok;
}

inline u32 View::RedoRecords(const std::string &payload) {
  root_->lock_.WriteLock();
  u32 failed = 0;
  (void)ForEachOpRecord(payload.data(), payload.size(),
                        [&](const OpRec &r, const std::string &p,
                            const std::string &p2) {
                          if (!ApplyLocked(r, p, p2)) ++failed;
                          return true;
                        });
  root_->lock_.WriteUnlock();
  return failed;
}

inline u64 View::RebuildLocked(const DurableImage &img, bool *ckpt_ok) {
  WipeTablesLocked();
  u64 cursor = 0;
  *ckpt_ok = ReplayImageLocked(img, &cursor);
  // The ring holds what the journal does not yet: replay it too.
  std::string bytes;
  u64 first = 0;
  u64 last = 0;
  u64 next = 0;
  if (PeekRing(~0ull, &bytes, &first, &last, &next) != 0) {
    (void)ForEachOpRecord(bytes.data(), bytes.size(),
                          [&](const OpRec &r, const std::string &p,
                              const std::string &p2) {
                            return ReplayRecordLocked(r, p, p2, &cursor);
                          });
  }
  if (cursor > PushedSeq()) {
    root_->pushed_seq_.store(cursor, std::memory_order_release);
  }
  // The open counts were wiped with the inodes: take them back from the
  // open slots (which clients own and the rebuild does not touch), then
  // free the unlinked inodes that no handle keeps.
  RecountOpensLocked();
  ReapOrphansLocked();
  // A write in flight may have widened an open file's bound without a log
  // record (View::CoverWrite): the rebuilt bound of an open file is not
  // trusted.
  Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFile && ino.opens_ != 0) ino.hw_ = kHwUnknown;
  }
  return cursor;
}

inline void View::RecountOpensLocked() {
  Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    if (t[i].id_ != 0 && t[i].id_ != detail::kFreedId) t[i].opens_ = 0;
  }
  OpenSlot *s = OpenSlots();
  for (u32 i = 0; i < root_->n_opens_; ++i) {
    if (s[i].id_ == 0 || s[i].id_ == detail::kFreedId) continue;
    if (Inode *ino = FindInodeLocked(s[i].id_)) {
      ino->opens_ += 1;
    } else {  // its inode is gone: the handle names nothing
      s[i].id_ = detail::kFreedId;
      s[i].pid_ = 0;
    }
  }
}

inline void View::ReapOrphansLocked() {
  Inode *t = Inodes();
  std::lock_guard<std::mutex> g(orphan_mu_);
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFrag) continue;  // an anchor has no links
    if (ino.nlink_ != 0 || ino.opens_ != 0) continue;
    if (ino.type_ == kSfsTypeFile) orphans_.push_back(ino.id_);
    FreeRemovedLocked(&ino);
  }
}

inline void View::ReleaseDeadOpens() {
  OpenSlot *s = OpenSlots();
  const u32 self = static_cast<u32>(ctp::SystemInfo::GetPid());
  std::set<u32> alive;
  std::set<u32> gone;
  for (u32 i = 0; i < root_->n_opens_; ++i) {
    if (s[i].id_ == 0 || s[i].id_ == detail::kFreedId) continue;
    const u32 pid = s[i].pid_;
    if (pid == self || alive.count(pid) || gone.count(pid)) continue;
    if (ctp::TimedMutex::IsProcessAlive(pid, 0)) {
      alive.insert(pid);
    } else {
      gone.insert(pid);
    }
  }
  const u64 now = static_cast<u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  for (u32 i = 0; i < root_->n_opens_; ++i) {
    // Each close removes one slot of this (id, pid); repeat until slot i is
    // free (duplicates of its pair may be the ones removed).
    if (s[i].id_ != 0 && s[i].id_ != detail::kFreedId &&
        gone.count(s[i].pid_) != 0) {
      // The dead holder may have died between a put and its CoverWrite:
      // its puts may lie anywhere past the size.
      MarkHwUnknown(s[i].id_);
    }
    while (s[i].id_ != 0 && s[i].id_ != detail::kFreedId &&
           gone.count(s[i].pid_) != 0) {
      if (CloseId(s[i].id_, s[i].pid_, now) != 0) break;
    }
  }
}

inline void View::WipeTablesLocked() {
  std::memset(static_cast<void *>(Inodes()), 0,
              u64(root_->n_inodes_) * sizeof(Inode));
  std::memset(static_cast<void *>(Dentries()), 0,
              u64(root_->n_dentries_) * sizeof(Dentry));
  std::memset(static_cast<void *>(Targets()), 0,
              u64(root_->n_targets_) * sizeof(Target));
  std::memset(static_cast<void *>(Xattrs()), 0,
              u64(root_->n_xattrs_) * sizeof(XattrSlot));
  std::memset(static_cast<void *>(Records()), 0,
              u64(root_->n_records_) * sizeof(RecSlot));
  root_->used_records_.store(0);
  root_->used_inodes_.store(0);
  root_->used_dentries_.store(0);
  InitRootInodeLocked();
}

inline bool View::ReplayImageLocked(const DurableImage &img, u64 *cursor) {
  if (!img.checkpoint_.empty()) {
    u64 seq = 0;
    if (!LoadCheckpointLocked(img.checkpoint_, &seq)) return false;
    *cursor = seq;
  }
  for (const std::string &chunk : img.chunks_) {
    (void)ForEachOpRecord(chunk.data(), chunk.size(),
                          [&](const OpRec &r, const std::string &p,
                              const std::string &p2) {
                            return ReplayRecordLocked(r, p, p2, cursor);
                          });
  }
  return true;
}

inline bool View::ReplayRecordLocked(const OpRec &r, const std::string &path,
                                     const std::string &path2, u64 *cursor) {
  if (r.seq_ <= *cursor) return true;  // already reflected (checkpoint, or
                                       // a record the journal also holds)
  if (r.seq_ != *cursor + 1) {
    HLOG(kWarning, "single_fs: journal gap: record {} follows {}", r.seq_,
         *cursor);
  }
  *cursor = r.seq_;
  if (!ApplyLocked(r, path, path2)) {
    HLOG(kError, "single_fs: record {} (type {}) could not be applied",
         r.seq_, r.type_);
  }
  return true;
}

namespace detail {
/**
 * Report why a checkpoint could not be loaded (which validation failed).
 * @param check the number of the failed check in LoadCheckpointLocked
 * @return false, for the caller to return
 */
inline bool CkptLoadFail(int check) {
  HLOG(kError, "single_fs: checkpoint load failed (check {})", check);
  return false;
}
}  // namespace detail

inline bool View::LoadCheckpointLocked(const std::string &blob, u64 *seq) {
  format::CkptHeader h;
  const char *body = nullptr;
  if (!format::DecodeCkpt(blob, &h, &body)) {
    return detail::CkptLoadFail(1);
  }
  if (h.instance_ != root_->instance_) {
    return detail::CkptLoadFail(2);
  }
  if (h.id_next_ > root_->id_next_.load(std::memory_order_relaxed)) {
    root_->id_next_.store(h.id_next_, std::memory_order_relaxed);
  }
  format::Reader r(body, static_cast<size_t>(h.body_bytes_));
  u32 n = 0;
  if (!r.U32(&n)) {
    return detail::CkptLoadFail(3);
  }
  for (u32 i = 0; i < n; ++i) {
    u64 id = 0, size = 0, atime = 0, mtime = 0, ctime = 0, seq_i = 0, hw = 0;
    u32 type = 0, mode = 0, uid = 0, gid = 0, nlink = 0;
    if (!r.U64(&id) || !r.U32(&type) || !r.U32(&mode) || !r.U32(&uid) ||
        !r.U32(&gid) || !r.U32(&nlink) || !r.U64(&size) || !r.U64(&atime) ||
        !r.U64(&mtime) || !r.U64(&ctime) || !r.U64(&seq_i) || !r.U64(&hw)) {
      return false;
    }
    Inode *ino = InsertInodeLocked(id);
    if (ino == nullptr) {
      return detail::CkptLoadFail(4);
    }
    ino->type_ = type;
    ino->mode_ = mode;
    ino->uid_ = uid;
    ino->gid_ = gid;
    ino->nlink_ = nlink;
    ino->size_ = size;
    ino->atime_ = atime;
    ino->mtime_ = mtime;
    ino->ctime_ = ctime;
    ino->seq_ = seq_i;
    ino->hw_ = hw;
  }
  if (!r.U32(&n)) {
    return detail::CkptLoadFail(5);
  }
  for (u32 i = 0; i < n; ++i) {
    u64 parent = 0, child = 0, seq_d = 0;
    u32 type = 0;
    u16 len = 0;
    const char *name = nullptr;
    if (!r.U64(&parent) || !r.U64(&child) || !r.U32(&type) || !r.U64(&seq_d) ||
        !r.U16(&len) || !r.Bytes(len, &name)) {
      return false;
    }
    const std::string leaf(name, len);
    Inode *dir = FindDirOrAnchorLocked(parent, true);
    if (dir == nullptr || len > kMaxName) {
      return detail::CkptLoadFail(6);
    }
    Dentry *d = InsertDentLocked(parent, NameHash(parent, leaf), leaf);
    if (d == nullptr) {
      return detail::CkptLoadFail(7);
    }
    LinkDentLocked(dir, d);
    d->child_ = child;
    d->type_ = type;
    d->state_ = kDentLive;
    d->seq_ = seq_d;
  }
  if (!r.U32(&n)) {
    return detail::CkptLoadFail(8);
  }
  for (u32 i = 0; i < n; ++i) {
    u64 id = 0;
    u16 len = 0;
    const char *s = nullptr;
    if (!r.U64(&id) || !r.U16(&len) || !r.Bytes(len, &s)) {
      return detail::CkptLoadFail(9);
    }
    const u32 slot = FreeTargetLocked();
    if (slot == kNoSlot || len > kMaxTarget) {
      return detail::CkptLoadFail(10);
    }
    Target &tg = Targets()[slot];
    tg.id_ = id;
    tg.len_ = len;
    std::memcpy(tg.s_, s, len);
    tg.s_[len] = '\0';
    if (Inode *ino = FindInodeLocked(id)) ino->target_ = slot;
  }
  if (!r.U32(&n)) {
    return detail::CkptLoadFail(11);
  }
  for (u32 i = 0; i < n; ++i) {
    u64 id = 0;
    u16 nlen = 0;
    u32 vlen = 0;
    const char *name = nullptr;
    const char *val = nullptr;
    if (!r.U64(&id) || !r.U16(&nlen) || !r.U32(&vlen) ||
        !r.Bytes(nlen, &name) || !r.Bytes(vlen, &val)) {
      return false;
    }
    if (vlen > kMaxXattrValue || nlen > kMaxName) {
      return detail::CkptLoadFail(12);
    }
    const std::string xname(name, nlen);
    XattrSlot *x = XattrSlotLocked(id, xname, true);
    Inode *ino = FindInodeLocked(id);
    if (x == nullptr || ino == nullptr ||
        !XattrStoreLocked(x, std::string(val, vlen))) {
      return detail::CkptLoadFail(13);
    }
    ino->nxattr_++;
  }
  // Records (absent in a checkpoint written before the record table).
  if (r.Left() != 0) {
    if (!r.U32(&n)) return detail::CkptLoadFail(14);
    for (u32 i = 0; i < n; ++i) {
      u64 id = 0;
      u32 len = 0;
      const char *b = nullptr;
      if (!r.U64(&id) || !r.U32(&len) || len > kMaxRecord ||
          !r.Bytes(len, &b) || !RecStoreLocked(id, std::string(b, len))) {
        return detail::CkptLoadFail(15);
      }
    }
  }
  *seq = h.seq_;
  return r.Left() == 0;
}

inline void View::EncodeBodyLocked(std::string *out) {
  format::Writer w(out);
  const Inode *tab = Inodes();
  u32 n = 0;
  // Fragment anchors are not written: loading an entry under a foreign
  // parent makes its anchor again.
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    if (tab[i].id_ != 0 && tab[i].id_ != detail::kFreedId &&
        tab[i].type_ != kSfsTypeFrag) {
      ++n;
    }
  }
  w.U32(n);
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    const Inode &ino = tab[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFrag) continue;
    w.U64(ino.id_);
    w.U32(ino.type_);
    w.U32(ino.mode_);
    w.U32(ino.uid_);
    w.U32(ino.gid_);
    w.U32(ino.nlink_);
    w.U64(ino.size_);
    w.U64(ino.atime_);
    w.U64(ino.mtime_);
    w.U64(ino.ctime_);
    w.U64(ino.seq_);
    w.U64(ino.hw_);
  }
  // Live entries only: a negative entry names nothing a lookup can return.
  const Dentry *dt = Dentries();
  n = 0;
  for (u32 i = 0; i < root_->n_dentries_; ++i) {
    if (dt[i].state_ == kDentLive) ++n;
  }
  w.U32(n);
  for (u32 i = 0; i < root_->n_dentries_; ++i) {
    const Dentry &d = dt[i];
    if (d.state_ != kDentLive) continue;
    w.U64(d.parent_);
    w.U64(d.child_);
    w.U32(d.type_);
    w.U64(d.seq_);
    w.U16(d.len_);
    w.Bytes(d.name_, d.len_);
  }
  const Target *tg = Targets();
  n = 0;
  for (u32 i = 0; i < root_->n_targets_; ++i) {
    if (tg[i].id_ != 0) ++n;
  }
  w.U32(n);
  for (u32 i = 0; i < root_->n_targets_; ++i) {
    if (tg[i].id_ == 0) continue;
    w.U64(tg[i].id_);
    w.U16(tg[i].len_);
    w.Bytes(tg[i].s_, tg[i].len_);
  }
  const XattrSlot *xt = Xattrs();
  n = 0;
  for (u32 i = 0; i < root_->n_xattrs_; ++i) {
    if (xt[i].id_ != 0 && xt[i].id_ != detail::kFreedId) ++n;
  }
  w.U32(n);
  for (u32 i = 0; i < root_->n_xattrs_; ++i) {
    XattrSlot &x = Xattrs()[i];
    if (x.id_ == 0 || x.id_ == detail::kFreedId) continue;
    std::string val;
    XattrValueLocked(&x, &val);  // inline, or spilled into the records
    w.U64(x.id_);
    w.U16(x.name_len_);
    w.U32(static_cast<u32>(val.size()));
    w.Bytes(x.name_, x.name_len_);
    w.Bytes(val.data(), val.size());
  }
  // Records, one entry per record (chunk 0 names its chunk count).
  const RecSlot *rt = Records();
  n = 0;
  for (u32 i = 0; i < root_->n_records_; ++i) {
    // Spilled xattr values (internal ids) are written with their xattrs.
    if (rt[i].id_ != 0 && rt[i].id_ < kInternalRecBase && rt[i].chunk_ == 0) {
      ++n;
    }
  }
  w.U32(n);
  for (u32 i = 0; i < root_->n_records_; ++i) {
    if (rt[i].id_ == 0 || rt[i].id_ >= kInternalRecBase || rt[i].chunk_ != 0) {
      continue;
    }
    std::string rec;
    (void)RecReadLocked(rt[i].id_, &rec);
    w.U64(rt[i].id_);
    w.U32(static_cast<u32>(rec.size()));
    w.Bytes(rec.data(), rec.size());
  }
}

inline bool View::SerializeCheckpoint(std::string *out, u64 *seq,
                                      double *pause_ms, double timeout_ms) {
  NsLock &l = root_->lock_;
  const auto t0 = std::chrono::steady_clock::now();
  if (!l.TryReadLock(timeout_ms)) return false;
  const u64 s = PushedSeq();
  std::string body;
  EncodeBodyLocked(&body);
  const u64 id_next = root_->id_next_.load(std::memory_order_relaxed);
  l.ReadUnlock();
  *pause_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
  format::CkptHeader h;
  h.seq_ = s;
  h.id_next_ = id_next;
  h.instance_ = root_->instance_;
  h.body_bytes_ = body.size();
  h.body_checksum_ = format::Checksum(body.data(), body.size());
  std::string head;
  format::EncodeCkptHeader(h, &head);
  out->assign(head);
  out->append(body);
  *seq = s;
  return true;
}

inline void View::FsckEntriesLocked(FsckReport *rep,
                                    std::unordered_map<u64, u32> *links,
                                    std::set<u64> *reached) {
  const Dentry *dt = Dentries();
  for (u32 i = 0; i < root_->n_dentries_; ++i) {
    const Dentry &d = dt[i];
    if (d.state_ != kDentLive) continue;
    rep->entries_++;
    const std::string where = std::to_string(d.parent_) + "/" +
                              std::string(d.name_, d.len_);
    Inode *dir = FindDirOrAnchorLocked(d.parent_, false);
    if (dir == nullptr ||
        (dir->type_ != kSfsTypeDir && dir->type_ != kSfsTypeFrag)) {
      rep->dangling_.push_back(where + " (no parent directory)");
    }
    // A child another instance holds cannot be checked here.
    if (!IsLocalId(d.child_)) continue;
    Inode *child = FindInodeLocked(d.child_);
    if (child == nullptr) {
      rep->dangling_.push_back(where + " -> " + std::to_string(d.child_));
      continue;
    }
    if (child->type_ != d.type_) rep->other_.push_back(where + " type");
    (*links)[d.child_] += 1;
    reached->insert(d.child_);
  }
  // Each directory's sibling list holds exactly its own entries.
  const Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    const Inode &dir = t[i];
    if (dir.id_ == 0 || dir.id_ == detail::kFreedId) continue;
    if (dir.type_ != kSfsTypeDir && dir.type_ != kSfsTypeFrag) continue;
    u32 steps = 0;
    for (u32 s = dir.first_child_; s != kNoSlot; s = dt[s].next_) {
      if (s >= root_->n_dentries_ || dt[s].parent_ != dir.id_ ||
          ++steps > root_->n_dentries_) {
        rep->other_.push_back("bad entry list of " + std::to_string(dir.id_));
        break;
      }
    }
  }
}

inline bool View::Fsck(FsckReport *rep) {
  root_->lock_.ReadLock();
  std::unordered_map<u64, u32> links;
  std::set<u64> reached;
  FsckEntriesLocked(rep, &links, &reached);
  // Every record has all of its chunks.
  const RecSlot *rt = Records();
  for (u32 i = 0; i < root_->n_records_; ++i) {
    const RecSlot &c = rt[i];
    if (c.id_ == 0 || c.id_ == detail::kFreedId) continue;
    std::string rec;
    if (!RecReadLocked(c.id_, &rec)) {
      rep->other_.push_back("record " + std::to_string(c.id_) +
                            " is missing a chunk");
    }
    // A spilled xattr value belongs to a live slot that says it spilled.
    if (c.id_ >= kInternalRecBase && c.chunk_ == 0) {
      const u64 slot = c.id_ - kInternalRecBase;
      const XattrSlot *x =
          slot < root_->n_xattrs_ ? &Xattrs()[slot] : nullptr;
      if (x == nullptr || x->id_ == 0 || x->id_ == detail::kFreedId ||
          x->val_len_ <= kXattrInline) {
        rep->other_.push_back("spilled xattr value of slot " +
                              std::to_string(slot) + " has no owner");
      }
    }
  }
  const Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    const Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFrag) continue;  // checked with its entries
    rep->inodes_++;
    const std::string id = std::to_string(ino.id_);
    if (ino.id_ == root_->root_id_) continue;
    const u32 n = links.count(ino.id_) ? links[ino.id_] : 0;
    if (ino.type_ != kSfsTypeDir && n != ino.nlink_ && ino.nlink_ != 0) {
      rep->bad_nlink_.push_back(id + ": nlink " + std::to_string(ino.nlink_) +
                                ", entries " + std::to_string(n));
    }
    if (ino.type_ == kSfsTypeDir && n != 1) {
      rep->bad_nlink_.push_back(id + ": directory with " + std::to_string(n) +
                                " entries");
    }
    if (!reached.count(ino.id_) && ino.opens_ == 0) {
      rep->unreachable_.push_back(id + " (nlink " + std::to_string(ino.nlink_) +
                                  ")");
    }
    if (ino.nlink_ == 0 && n != 0) {
      rep->bad_nlink_.push_back(id + ": nlink 0 but named");
    }
    if (ino.type_ == kSfsTypeFile && ino.hw_ != kHwUnknown &&
        ino.hw_ < ino.size_) {
      rep->bad_hw_.push_back(id + ": hw " + std::to_string(ino.hw_) +
                             " < size " + std::to_string(ino.size_));
    }
  }
  root_->lock_.ReadUnlock();
  return rep->Ok();
}

inline std::vector<std::tuple<u64, u64, u64>> View::Files() {
  std::vector<std::tuple<u64, u64, u64>> out;
  root_->lock_.ReadLock();
  const Inode *t = Inodes();
  for (u32 i = 0; i < root_->n_inodes_; ++i) {
    const Inode &ino = t[i];
    if (ino.id_ == 0 || ino.id_ == detail::kFreedId) continue;
    if (ino.type_ == kSfsTypeFile) out.emplace_back(ino.id_, ino.size_, ino.hw_);
  }
  root_->lock_.ReadUnlock();
  return out;
}

}  // namespace clio::cte::single_fs::ns

#endif  // CLIO_CTE_SINGLE_FS_SFS_NS_REPAIR_IMPL_H_
