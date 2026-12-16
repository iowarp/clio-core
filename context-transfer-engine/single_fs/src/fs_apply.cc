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
 * @file fs_apply.cc
 * Redo records of single_fs: logging and applying them. The same apply
 * runs for live operations and for replay at Mount. Each item carries the
 * seq of the last record applied to it, and a record changes only items
 * whose seq is below its own -- so replaying a record onto an item whose
 * blob already has it (written back after W) changes nothing. Every record
 * is self-contained (a split carries the entries it moves), so any subset
 * of its items being current never loses state.
 */

#include <cerrno>
#include <cstdint>

#include "fs_internal.h"

namespace clio::cte::single_fs {

namespace {

/** Encode a split's moved entries into a record's name2. */
std::string EncodeMoved(const std::vector<std::pair<std::string, Dirent>> &v) {
  std::string out;
  Writer w(&out);
  w.U32(static_cast<u32>(v.size()));
  for (const auto &[name, e] : v) {
    w.U32(static_cast<u32>(name.size()));
    w.Bytes(name.data(), name.size());
    w.U64(e.ino);
    w.U32(e.type);
  }
  return out;
}

/** Decode EncodeMoved. */
bool DecodeMoved(const std::string &in,
                 std::vector<std::pair<std::string, Dirent>> *v) {
  Reader r(in.data(), in.size());
  u32 n = 0;
  if (!r.U32(&n)) return false;
  for (u32 i = 0; i < n; ++i) {
    u32 len = 0;
    const char *p = nullptr;
    Dirent e;
    if (!r.U32(&len) || !r.Bytes(len, &p) || !r.U64(&e.ino) ||
        !r.U32(&e.type)) {
      return false;
    }
    v->emplace_back(std::string(p, len), e);
  }
  return true;
}

}  // namespace

int Fs::LogApplyLocked(Rec *r) {
  r->seq = next_seq_++;
  EncodeRec(*r, &jbuf_);  // log before effect (single.md I1)
  if (jbuf_first_ == 0) jbuf_first_ = r->seq;
  jbuf_last_ = r->seq;
  return ApplyLocked(*r);
}

int Fs::ApplyLocked(const Rec &r) {
  switch (r.type) {
    case kRecCreate:
      return ApplyCreate(r);
    case kRecLink:
    case kRecUnlink:
      return ApplyEntryChange(r);
    case kRecRename:
      return ApplyRename(r);
    case kRecSplit:
      return ApplySplit(r);
    default:
      return ApplyInodeOnly(r);
  }
}

/**
 * Stamp a directory for an entry change (if the record is newer than it):
 * mtime/ctime, and its entry count (a directory's st_size) by `delta`.
 */
static bool TouchDir(InodeRec *d, const Rec &r, int delta) {
  if (d->seq >= r.seq) return false;
  d->attr.mtime = d->attr.ctime = r.attr.ctime;
  d->attr.size = static_cast<u64>(static_cast<std::int64_t>(d->attr.size) +
                                  delta);
  d->seq = r.seq;
  return true;
}

bool Fs::GoneLocked(int rc) const { return replaying_ && rc == ENOENT; }

void Fs::DirChangedLocked(u64 dir, const Rec &r, int delta) {
  int rc = 0;
  InodeEnt *pe = InodeLocked(dir, &rc);
  if (pe != nullptr && TouchDir(&pe->rec, r, delta)) MarkDirtyLocked(pe);
}

int Fs::ApplyCreate(const Rec &r) {
  int rc = ENOENT;
  // A live create mints a fresh id: nothing to probe. Replay probes, since
  // the blob may already hold the record.
  InodeEnt *e = replaying_ ? InodeLocked(r.ino, &rc) : nullptr;
  if (e == nullptr && rc != ENOENT) return rc;
  if (e == nullptr) {  // not in memory and no blob: make it
    InodeRec in;
    in.attr = r.attr;
    // A new file stores nothing yet -- unless this is replay after a crash,
    // when puts of the crashed run may have landed past its size.
    in.hw = (replaying_ && unclean_) ? kHwUnknown : 0;
    if (r.attr.type == kTypeSymlink) in.target = r.name2;
    in.seq = r.seq;
    InodeEnt *ne = AddInodeLocked(std::move(in), 0, 1);
    // A live create mints a fresh id: no page of it exists anywhere.
    ne->pages_known = !replaying_ && r.attr.type == kTypeFile;
  }
  if (r.attr.type == kTypeDir) {
    rc = ENOENT;
    BlockEnt *b0 = replaying_ ? BlockLocked(r.ino, 0, &rc) : nullptr;
    if (b0 == nullptr && rc != ENOENT) return rc;
    if (b0 == nullptr) {
      DirBlockRec blk;
      blk.seq = r.seq;
      AddBlockLocked(BlockKey{r.ino, 0}, DirBlockRec(blk), 0, 1);
    }
  }
  if (r.ino >= next_ino_) next_ino_ = r.ino + 1;
  BlockEnt *pb = BlockForLocked(r.parent, r.name, &rc);
  if (pb == nullptr) return GoneLocked(rc) ? 0 : rc;  // parent freed later
  if (pb->rec.seq < r.seq) {
    SetEntryLocked(pb, r.name, Dirent{r.ino, r.attr.type});
    pb->rec.seq = r.seq;
    MarkDirtyLocked(pb);
  }
  DirChangedLocked(r.parent, r, +1);
  return 0;
}

int Fs::ApplyEntryChange(const Rec &r) {
  int rc = 0;
  BlockEnt *pb = BlockForLocked(r.parent, r.name, &rc);
  if (pb == nullptr && !GoneLocked(rc)) return rc;
  if (pb != nullptr && pb->rec.seq < r.seq) {
    if (r.type == kRecLink) {
      SetEntryLocked(pb, r.name, Dirent{r.ino, r.attr.type});
    } else {
      auto it = pb->rec.entries.find(r.name);
      if (it != pb->rec.entries.end() && it->second.ino == r.ino) {
        EraseEntryLocked(pb, r.name);
      }
    }
    pb->rec.seq = r.seq;
    MarkDirtyLocked(pb);
  }
  if (pb != nullptr) {
    DirChangedLocked(r.parent, r, r.type == kRecLink ? +1 : -1);
  }
  if (r.flags & kRecFlagFreed) {
    DropFreedLocked(r.ino, r.seq);  // also when its blob is already gone
    return 0;
  }
  InodeEnt *e = InodeLocked(r.ino, &rc);
  if (e == nullptr) return rc == ENOENT ? 0 : rc;  // freed later in the log
  if (e->rec.seq < r.seq) {
    e->rec.attr.nlink = r.attr.nlink;
    e->rec.attr.ctime = r.attr.ctime;
    e->rec.seq = r.seq;
    MarkDirtyLocked(e);
  }
  if (e->rec.attr.nlink == 0) orphans_.insert(r.ino);
  return 0;
}

int Fs::ApplyRename(const Rec &r) {
  int rc = 0;
  // Either directory may be gone in replay (freed later in the log); the
  // record still applies to the other one and to the inodes.
  BlockEnt *sb = BlockForLocked(r.parent, r.name, &rc);
  if (sb == nullptr && !GoneLocked(rc)) return rc;
  BlockEnt *db = BlockForLocked(r.parent2, r.name2, &rc);
  if (db == nullptr && !GoneLocked(rc)) return rc;
  const bool exchange = (r.flags & kRecFlagExchange) != 0;
  // Freshness first: source and destination may be one block.
  const bool s_fresh = sb != nullptr && sb->rec.seq < r.seq;
  const bool d_fresh = db != nullptr && db->rec.seq < r.seq;
  if (s_fresh) {
    if (exchange) {
      SetEntryLocked(sb, r.name, Dirent{r.ino2, static_cast<u32>(r.value)});
    } else {
      auto it = sb->rec.entries.find(r.name);
      if (it != sb->rec.entries.end() && it->second.ino == r.ino) {
        EraseEntryLocked(sb, r.name);
      }
    }
    sb->rec.seq = r.seq;
    MarkDirtyLocked(sb);
  }
  if (d_fresh) {
    SetEntryLocked(db, r.name2, Dirent{r.ino, r.attr.type});
    db->rec.seq = r.seq;
    MarkDirtyLocked(db);
  }
  // Entry counts: the source loses one, the destination gains one unless
  // it replaced (or exchanged) an entry.
  const bool replaced = exchange || r.ino2 != 0;
  const int src_delta = exchange ? 0 : -1;
  const int dst_delta = replaced ? 0 : +1;
  if (r.parent == r.parent2) {
    if (sb != nullptr) DirChangedLocked(r.parent, r, src_delta + dst_delta);
  } else {
    if (sb != nullptr) DirChangedLocked(r.parent, r, src_delta);
    if (db != nullptr) DirChangedLocked(r.parent2, r, dst_delta);
  }
  InodeEnt *e = InodeLocked(r.ino, &rc);
  if (e != nullptr && e->rec.seq < r.seq) {
    e->rec.attr.ctime = r.attr.ctime;
    e->rec.seq = r.seq;
    MarkDirtyLocked(e);
  }
  if (r.ino2 == 0 || exchange) return 0;
  if (r.flags & kRecFlagFreed) {
    DropFreedLocked(r.ino2, r.seq);
    return 0;
  }
  InodeEnt *d = InodeLocked(r.ino2, &rc);
  if (d == nullptr) return rc == ENOENT ? 0 : rc;
  if (d->rec.seq < r.seq) {
    d->rec.attr.nlink = r.nlink2;
    d->rec.attr.ctime = r.attr.ctime;
    d->rec.seq = r.seq;
    MarkDirtyLocked(d);
  }
  if (d->rec.attr.nlink == 0) orphans_.insert(r.ino2);
  return 0;
}

int Fs::ApplyInodeOnly(const Rec &r) {
  if (r.type == kRecRelease) {
    DropFreedLocked(r.ino, r.seq);
    return 0;
  }
  int rc = 0;
  InodeEnt *e = InodeLocked(r.ino, &rc);
  if (e == nullptr) return rc == ENOENT ? 0 : rc;  // freed later in the log
  InodeRec &in = e->rec;
  if (in.seq >= r.seq) return 0;
  switch (r.type) {
    case kRecSetAttr:
      in.attr.mode = r.attr.mode;
      in.attr.uid = r.attr.uid;
      in.attr.gid = r.attr.gid;
      in.attr.atime = r.attr.atime;
      in.attr.mtime = r.attr.mtime;
      in.attr.ctime = r.attr.ctime;
      break;
    case kRecSize:
      if (r.attr.size < in.attr.size) e->shrinks++;
      in.attr.size = r.attr.size;
      in.attr.mtime = r.attr.mtime;
      in.attr.ctime = r.attr.ctime;
      // A growth raises the stale-extent bound; a shrink keeps it (the
      // bytes past the new size are a pending trim until kRecTrim).
      if (in.hw != kHwUnknown && in.hw < in.attr.size) in.hw = in.attr.size;
      break;
    case kRecTrim:
      in.hw = r.value > in.attr.size ? r.value : in.attr.size;
      break;
    case kRecSetXattr:
      in.xattrs[r.name] = r.name2;
      in.attr.ctime = r.attr.ctime;
      break;
    case kRecRmXattr:
      in.xattrs.erase(r.name);
      in.attr.ctime = r.attr.ctime;
      break;
    default:
      return EINVAL;
  }
  in.seq = r.seq;
  MarkDirtyLocked(e);
  cached_bytes_ -= e->bytes;
  e->bytes = InodeBytes(in);
  cached_bytes_ += e->bytes;
  return 0;
}

int Fs::ApplySplit(const Rec &r) {
  std::vector<std::pair<std::string, Dirent>> moved;
  if (!DecodeMoved(r.name2, &moved)) return EINVAL;
  int rc = 0;
  BlockEnt *b = BlockLocked(r.ino, r.value, &rc);
  if (b == nullptr) return rc;
  const u32 d = static_cast<u32>(r.attr.size);  // the depth before the split
  const u64 child = r.value + (u64(1) << d);
  if (b->rec.seq < r.seq) {
    for (const auto &kv : moved) EraseEntryLocked(b, kv.first);
    b->rec.depth = d + 1;
    b->rec.seq = r.seq;
    MarkDirtyLocked(b);
  }
  rc = ENOENT;  // live: blocks never merge, so the child is new
  BlockEnt *c = replaying_ ? BlockLocked(r.ino, child, &rc) : nullptr;
  if (c == nullptr && rc != ENOENT) return rc;
  if (c == nullptr) {
    DirBlockRec blk;
    blk.depth = d + 1;
    for (auto &kv : moved) blk.entries.emplace(kv.first, kv.second);
    blk.seq = r.seq;
    AddBlockLocked(BlockKey{r.ino, child}, std::move(blk), 0, 1);
  }
  return 0;
}

int Fs::MaybeSplitLocked(u64 dir, const std::string &name) {
  int rc = 0;
  const u64 k = BlockForHash(NameHash(name), [&](u64 blk) -> int {
    BlockEnt *b = BlockLocked(dir, blk, &rc);
    return b == nullptr ? -1 : static_cast<int>(b->rec.depth);
  });
  if (k == ~u64(0)) return rc == 0 ? EIO : rc;
  BlockEnt *b = BlockLocked(dir, k, &rc);
  if (b == nullptr) return rc;
  if (b->rec.entries.size() <= kSplitEntries || b->rec.depth >= kMaxDirDepth) {
    return 0;
  }
  const u32 d = b->rec.depth;
  std::vector<std::pair<std::string, Dirent>> moved;
  for (const auto &kv : b->rec.entries) {
    if ((NameHash(kv.first) >> d) & 1u) moved.push_back(kv);
  }
  Rec r;
  r.type = kRecSplit;
  r.ino = dir;
  r.value = k;
  r.attr.size = d;
  r.name2 = EncodeMoved(moved);
  return LogApplyLocked(&r);
}

}  // namespace clio::cte::single_fs
