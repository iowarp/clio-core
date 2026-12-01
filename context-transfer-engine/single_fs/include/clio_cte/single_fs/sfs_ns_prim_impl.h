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
 * @file sfs_ns_prim_impl.h
 * The instance primitives of the single_fs namespace (DESIGN.md 2.4): the
 * operations keyed by inode id and (parent id, name) that hash_fs composes
 * across instances. On one node they are the path operations without the
 * path walk. A parent held by another instance gets a fragment anchor here
 * (kSfsTypeFrag), which holds this instance's entries under it.
 */

#ifndef CLIO_CTE_SINGLE_FS_SFS_NS_PRIM_IMPL_H_
#define CLIO_CTE_SINGLE_FS_SFS_NS_PRIM_IMPL_H_

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

namespace clio::cte::single_fs::ns {

inline u32 View::Instance() const { return root_->instance_; }

inline bool View::IsLocalId(u64 id) const {
  return (id >> kInstanceShift) == root_->instance_;
}

inline int View::CheckName(const std::string &name) {
  if (name.empty() || name == "." || name == ".." ||
      name.find('/') != std::string::npos) {
    return EINVAL;
  }
  return name.size() > kMaxName ? ENAMETOOLONG : 0;
}

inline Inode *View::FindDirOrAnchorLocked(u64 id, bool create) {
  Inode *ino = FindAnyInodeLocked(id);
  if (ino != nullptr || IsLocalId(id) || !create) return ino;
  if (!HasInodeRoomLocked()) return nullptr;
  ino = InsertInodeLocked(id);
  if (ino == nullptr) return nullptr;
  ino->type_ = kSfsTypeFrag;
  ino->hw_ = kHwUnknown;
  return ino;
}

inline void View::MaybeFreeAnchorLocked(Inode *ino) {
  if (ino->type_ == kSfsTypeFrag && ino->first_child_ == kNoSlot) {
    FreeInodeLocked(ino);
  }
}

inline int View::EntryGet(u64 parent, const std::string &name, u64 *child,
                          u32 *type) {
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  root_->lock_.ReadLock();
  const Dentry *d = FindDentLocked(parent, name, nullptr);
  int rc = ENOENT;
  if (d != nullptr && d->state_ == kDentLive) {
    *child = d->child_;
    *type = d->type_;
    rc = 0;
  }
  root_->lock_.ReadUnlock();
  return rc;
}

inline int View::CreateAt(u64 parent, const std::string &name, u32 type,
                          u32 mode, u32 uid, u32 gid, bool excl, u64 now,
                          Attr *out, bool *created) {
  *created = false;
  if (type != kSfsTypeFile && type != kSfsTypeDir) return EINVAL;
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  return Mutate(name.size(), 0, [&]() -> int {
    if (IsLocalId(parent)) {
      Inode *dir = FindInodeLocked(parent);
      if (dir == nullptr) return ENOENT;
      if (dir->type_ != kSfsTypeDir) return ENOTDIR;
    }
    Dentry *d = FindDentLocked(parent, name, nullptr);
    if (d != nullptr && d->state_ == kDentLive) {
      if (excl || type == kSfsTypeDir) return EEXIST;
      if (d->type_ == kSfsTypeDir) return EISDIR;
      Inode *ino = FindInodeLocked(d->child_);
      if (ino != nullptr) {
        FillAttr(*ino, out);
      } else if (!IsLocalId(d->child_)) {
        *out = Attr();  // the caller stats it at its own instance
        out->id = d->child_;
        out->type = d->type_;
      } else {
        return EIO;  // a live entry without its inode
      }
      return 0;
    }
    // The anchor is made before the record is pushed, so the apply after
    // the push cannot fail for want of it; a failure below frees it again.
    const bool had_dir = FindDirOrAnchorLocked(parent, false) != nullptr;
    if (!HasInodeRoomLocked() || !HasEntryRoomLocked(d)) return ENOSPC;
    Inode *dir = FindDirOrAnchorLocked(parent, true);
    if (dir == nullptr) return ENOSPC;
    u64 id = 0;
    const bool room = HasInodeRoomLocked();  // the anchor may have taken it
    if (!room || !MintIdLocked(&id)) {
      if (!had_dir) MaybeFreeAnchorLocked(dir);
      return room ? EAGAIN : ENOSPC;
    }
    OpRec r = NewRecLocked(type == kSfsTypeDir ? kOpMkdir : kOpCreate, id, now);
    r.pid_ = parent;
    r.etype_ = type;
    r.mode_ = mode & 07777u;
    r.uid_ = uid;
    r.gid_ = gid;
    r.nlink_ = 1;
    if (!PushApplyLocked(&r, name, std::string())) return EIO;
    FillAttr(*FindInodeLocked(id), out);
    *created = true;
    return 0;
  });
}

inline int View::UnlinkAt(u64 parent, const std::string &name, u64 now,
                          u64 *child) {
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  return Mutate(name.size(), 0, [&]() -> int {
    Dentry *d = FindDentLocked(parent, name, nullptr);
    if (d == nullptr || d->state_ != kDentLive) return ENOENT;
    *child = d->child_;
    if (d->type_ == kSfsTypeDir) return EISDIR;
    Inode *ino = FindInodeLocked(d->child_);
    if (ino == nullptr) return IsLocalId(d->child_) ? EIO : EREMOTE;
    OpRec r = NewRecLocked(kOpUnlink, ino->id_, now);
    r.pid_ = parent;
    r.etype_ = ino->type_;
    if (ino->nlink_ > 1) {
      r.nlink_ = ino->nlink_ - 1;
    } else if (ino->opens_ == 0) {
      r.flags_ |= kOpFlagFreed;
    } else {
      r.nlink_ = 0;  // unlinked while open: kept until the last close
    }
    return PushApplyLocked(&r, name, std::string()) ? 0 : EIO;
  });
}

inline int View::EntryList(u64 parent, std::vector<DirEnt> *out) {
  root_->lock_.ReadLock();
  int rc = 0;
  const Inode *dir = FindDirOrAnchorLocked(parent, false);
  if (dir == nullptr) {
    rc = IsLocalId(parent) ? ENOENT : 0;  // no anchor: an empty fragment
  } else if (dir->type_ != kSfsTypeDir && dir->type_ != kSfsTypeFrag) {
    rc = ENOTDIR;
  } else {
    const Dentry *t = Dentries();
    for (u32 s = dir->first_child_; s != kNoSlot; s = t[s].next_) {
      if (t[s].state_ != kDentLive) continue;
      DirEnt e;
      e.name.assign(t[s].name_, t[s].len_);
      e.id = t[s].child_;
      e.type = t[s].type_;
      out->push_back(std::move(e));
    }
  }
  root_->lock_.ReadUnlock();
  return rc;
}

inline int View::ChmodId(u64 id, u32 mode, u64 now) {
  return Mutate(0, 0, [&]() -> int {
    if (FindInodeLocked(id) == nullptr) return ENOENT;
    OpRec r = NewRecLocked(kOpChmod, id, now);
    r.mode_ = mode & 07777u;
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

inline int View::ChownId(u64 id, u32 uid, u32 gid, u64 now) {
  return Mutate(0, 0, [&]() -> int {
    const Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return ENOENT;
    OpRec r = NewRecLocked(kOpChown, id, now);
    r.uid_ = (uid == kNoChange ? ino->uid_ : uid);  // resulting values
    r.gid_ = (gid == kNoChange ? ino->gid_ : gid);
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

inline int View::UtimensId(u64 id, u64 atime, u64 mtime, u64 now) {
  return Mutate(0, 0, [&]() -> int {
    const Inode *ino = FindInodeLocked(id);
    if (ino == nullptr) return ENOENT;
    OpRec r = NewRecLocked(kOpUtimens, id, now);
    r.t2_ = (atime != 0 ? atime : ino->atime_);  // resulting values
    r.t3_ = (mtime != 0 ? mtime : ino->mtime_);
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

// ---------------------------------------------------------------------------
// Opaque records
// ---------------------------------------------------------------------------

inline RecSlot *View::RecSlotLocked(u64 id, u32 chunk, bool insert) {
  const u32 mask = root_->n_records_ - 1;
  RecSlot *t = Records();
  const u64 h = detail::Mix(id ^ (u64(chunk) * 0x9E3779B97F4A7C15ull));
  u32 i = static_cast<u32>(h) & mask;
  RecSlot *free_slot = nullptr;
  for (u32 probes = 0; probes <= mask; ++probes, i = (i + 1) & mask) {
    RecSlot &s = t[i];
    if (s.id_ == id && s.chunk_ == chunk) return &s;
    if (s.id_ == detail::kFreedId && free_slot == nullptr) free_slot = &s;
    if (s.id_ == 0) {
      if (free_slot == nullptr) free_slot = &s;
      break;
    }
  }
  if (!insert || free_slot == nullptr) return nullptr;
  std::memset(static_cast<void *>(free_slot), 0, sizeof(RecSlot));
  free_slot->id_ = id;
  free_slot->chunk_ = chunk;
  root_->used_records_.fetch_add(1, std::memory_order_relaxed);
  return free_slot;
}

inline void View::RecDropLocked(u64 id) {
  RecSlot *c0 = RecSlotLocked(id, 0, false);
  if (c0 == nullptr) return;
  const u32 n = c0->chunks_;
  for (u32 c = 0; c < n; ++c) {
    if (RecSlot *s = RecSlotLocked(id, c, false)) {
      s->id_ = detail::kFreedId;
      root_->used_records_.fetch_sub(1, std::memory_order_relaxed);
    }
  }
}

inline bool View::RecStoreLocked(u64 id, const std::string &bytes) {
  RecDropLocked(id);
  const u32 n = RecChunks(bytes.size());
  for (u32 c = 0; c < n; ++c) {
    RecSlot *s = RecSlotLocked(id, c, true);
    if (s == nullptr) {
      RecDropLocked(id);  // never leave a part of a record
      return false;
    }
    const size_t off = size_t(c) * kRecChunk;
    const size_t len = std::min<size_t>(kRecChunk, bytes.size() - off);
    s->chunks_ = static_cast<u16>(n);
    s->len_ = static_cast<u16>(len);
    std::memcpy(s->data_, bytes.data() + off, len);
  }
  return true;
}

inline bool View::RecReadLocked(u64 id, std::string *out) {
  out->clear();
  const RecSlot *c0 = RecSlotLocked(id, 0, false);
  if (c0 == nullptr) return false;
  const u32 n = c0->chunks_;
  for (u32 c = 0; c < n; ++c) {
    const RecSlot *s = RecSlotLocked(id, c, false);
    if (s == nullptr || s->chunks_ != n) return false;
    out->append(s->data_, s->len_);
  }
  return true;
}

inline bool View::ApplyRecLocked(const OpRec &r, const std::string &path,
                                 const std::string &path2) {
  if (r.type_ == kOpRecDel) {
    RecDropLocked(r.id_);
    return true;
  }
  return RecStoreLocked(r.id_, path + path2);
}

inline int View::RecPut(u64 id, const std::string &bytes) {
  if (id == 0 || id >= kInternalRecBase) return EINVAL;  // ~0 included
  if (bytes.size() > kMaxRecord) return E2BIG;
  const size_t split = std::min<size_t>(bytes.size(), kMaxPath);
  const std::string p1 = bytes.substr(0, split);
  const std::string p2 = bytes.substr(split);
  return Mutate(p1.size(), p2.size(), [&]() -> int {
    // Room: the new chunks, less the ones the old record frees, within the
    // table's usable seven eighths (open addressing needs the slack).
    u32 old = 0;
    if (const RecSlot *c0 = RecSlotLocked(id, 0, false)) old = c0->chunks_;
    const u64 high = u64(root_->n_records_) * 7 / 8;
    const u64 used = root_->used_records_.load(std::memory_order_relaxed);
    if (used - old + RecChunks(bytes.size()) > high) return ENOSPC;
    OpRec r = NewRecLocked(kOpRecPut, id, 0);
    return PushApplyLocked(&r, p1, p2) ? 0 : EIO;
  });
}

inline int View::RecGet(u64 id, std::string *out) {
  root_->lock_.ReadLock();
  const bool ok = RecReadLocked(id, out);
  root_->lock_.ReadUnlock();
  return ok ? 0 : ENOENT;
}

inline int View::RecDel(u64 id) {
  if (id == 0 || id >= kInternalRecBase) return EINVAL;
  return Mutate(0, 0, [&]() -> int {
    if (RecSlotLocked(id, 0, false) == nullptr) return 0;  // nothing to log
    OpRec r = NewRecLocked(kOpRecDel, id, 0);
    return PushApplyLocked(&r, std::string(), std::string()) ? 0 : EIO;
  });
}

inline u64 View::RecCount() {
  root_->lock_.ReadLock();
  u64 n = 0;
  const RecSlot *t = Records();
  for (u32 i = 0; i < root_->n_records_; ++i) {
    if (t[i].id_ != 0 && t[i].id_ < kInternalRecBase && t[i].chunk_ == 0) ++n;
  }
  root_->lock_.ReadUnlock();
  return n;
}

}  // namespace clio::cte::single_fs::ns

#endif  // CLIO_CTE_SINGLE_FS_SFS_NS_PRIM_IMPL_H_
