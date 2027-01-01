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
 * @file fs_ops.cc
 * Namespace operations of single_fs, by inode number (FUSE low-level).
 * Each validates against the cached items under mu_, then logs and applies
 * one record (single.md 3, I1): no state is visible that a record does not
 * explain.
 */

#include <algorithm>
#include <cerrno>
#include <cstring>

#include <fcntl.h>

#include "fs_internal.h"

namespace clio::cte::single_fs {

namespace {

/** Check a name component. @return 0, EINVAL or ENAMETOOLONG */
int CheckName(const std::string &name) {
  if (name.empty() || name == "." || name == ".." ||
      name.find('/') != std::string::npos ||
      name.find('\0') != std::string::npos) {
    return EINVAL;
  }
  return name.size() > kMaxName ? ENAMETOOLONG : 0;
}

/** RENAME_* flags of renameat2. */
constexpr u32 kRenameNoReplace = 1;
constexpr u32 kRenameExchange = 2;

}  // namespace

Fs::InodeEnt *Fs::FindLocked(u64 parent, const std::string &name, int *rc) {
  *rc = CheckName(name);
  if (*rc != 0) return nullptr;
  InodeEnt *pe = InodeLocked(parent, rc);
  if (pe == nullptr) return nullptr;
  if (pe->rec.attr.type != kTypeDir) {
    *rc = ENOTDIR;
    return nullptr;
  }
  BlockEnt *b = BlockForLocked(parent, name, rc);
  if (b == nullptr) return nullptr;
  auto it = b->rec.entries.find(name);
  if (it == b->rec.entries.end()) {
    *rc = ENOENT;
    return nullptr;
  }
  InodeEnt *e = InodeLocked(it->second.ino, rc);
  if (e == nullptr && *rc == ENOENT) *rc = EIO;  // a name without inode
  return e;
}

Fs::InodeEnt *Fs::ResolveLocked(const std::string &path, int *rc) {
  InodeEnt *e = InodeLocked(kRootIno, rc);
  for (size_t at = 0; e != nullptr && at < path.size();) {
    const size_t end = std::min(path.find('/', at), path.size());
    if (end > at) {
      e = FindLocked(e->rec.attr.ino, path.substr(at, end - at), rc);
    }
    at = end + 1;
  }
  return e;
}

int Fs::Lookup(u64 parent, const std::string &name, Attr *out, bool cached) {
  return ReadLocked(cached, [&] {
    int rc = 0;
    InodeEnt *e = FindLocked(parent, name, &rc);
    if (e == nullptr) return rc;
    e->lookups++;
    *out = e->rec.attr;
    return 0;
  });
}

int Fs::Resolve(const std::string &path, Attr *out, bool cached) {
  return ReadLocked(cached, [&] {
    int rc = 0;
    InodeEnt *e = ResolveLocked(path, &rc);
    if (e != nullptr) *out = e->rec.attr;
    return rc;
  });
}

void Fs::Forget(u64 ino, u64 n) {
  std::lock_guard<NsMutex> g(mu_);
  auto it = inodes_.find(ino);
  if (it == inodes_.end()) return;
  InodeEnt *e = it->second.get();
  e->lookups = e->lookups > n ? e->lookups - n : 0;
  if (e->lookups == 0 && e->opens == 0 && e->rec.attr.nlink == 0) {
    Rec r;
    r.type = kRecRelease;
    r.ino = ino;
    (void)LogApplyLocked(&r);
  }
}

int Fs::GetAttr(u64 ino, Attr *out, bool cached) {
  return ReadLocked(cached, [&] {
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e != nullptr) *out = e->rec.attr;
    return rc;
  });
}

int Fs::TryCreate(u64 parent, const std::string &name, u32 type, u32 mode,
                  u32 uid, u32 gid, const std::string &target, bool excl,
                  Attr *out, bool *created) {
  *created = false;
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  if (type == kTypeSymlink && target.size() > kMaxTarget) return ENAMETOOLONG;
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *pe = InodeLocked(parent, &rc);
  if (pe == nullptr) return rc;
  if (pe->rec.attr.type != kTypeDir) return ENOTDIR;
  if (pe->rec.attr.nlink == 0) return ENOENT;  // a removed directory
  BlockEnt *b = BlockForLocked(parent, name, &rc);
  if (b == nullptr) return rc;
  auto it = b->rec.entries.find(name);
  if (it != b->rec.entries.end()) {
    if (excl || type != kTypeFile) return EEXIST;
    InodeEnt *e = InodeLocked(it->second.ino, &rc);
    if (e == nullptr) return rc == ENOENT ? EIO : rc;
    if (e->rec.attr.type == kTypeDir) return EISDIR;
    e->lookups++;
    *out = e->rec.attr;
    return 0;
  }
  const u64 room = kCreateRoom + NameRoom(name) + 2 * target.size() +
                   (type == kTypeDir ? kDirRoom : 0);
  if (!AdmitLocked(room)) return kNoRoom;
  u64 ino = 0;
  rc = MintInoLocked(&ino);
  if (rc != 0) return rc;
  Rec r;
  r.type = kRecCreate;
  r.ino = ino;
  r.parent = parent;
  r.name = name;
  r.name2 = target;
  const u64 now = NowNs();
  r.attr.ino = ino;
  r.attr.type = type;
  r.attr.mode = mode & 07777u;
  r.attr.uid = uid;
  r.attr.gid = gid;
  r.attr.nlink = type == kTypeDir ? 2 : 1;
  r.attr.size = type == kTypeSymlink ? target.size() : 0;
  r.attr.atime = r.attr.mtime = r.attr.ctime = now;
  rc = LogApplyLocked(&r);
  if (rc != 0) return rc;
  rc = MaybeSplitLocked(parent, name);
  if (rc != 0) return rc;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return EIO;
  e->lookups++;
  *out = e->rec.attr;
  *created = true;
  return 0;
}

int Fs::TryLink(u64 ino, u64 parent, const std::string &name, Attr *out) {
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  if (e->rec.attr.type == kTypeDir) return EPERM;
  InodeEnt *pe = InodeLocked(parent, &rc);
  if (pe == nullptr) return rc;
  if (pe->rec.attr.type != kTypeDir) return ENOTDIR;
  BlockEnt *b = BlockForLocked(parent, name, &rc);
  if (b == nullptr) return rc;
  if (b->rec.entries.count(name) != 0) return EEXIST;
  if (!AdmitLocked(kCreateRoom + NameRoom(name))) return kNoRoom;
  Rec r;
  r.type = kRecLink;
  r.ino = ino;
  r.parent = parent;
  r.name = name;
  r.attr = e->rec.attr;
  r.attr.nlink = e->rec.attr.nlink + 1;
  r.attr.ctime = NowNs();
  rc = LogApplyLocked(&r);
  if (rc != 0) return rc;
  rc = MaybeSplitLocked(parent, name);
  if (rc != 0) return rc;
  e = InodeLocked(ino, &rc);
  if (e == nullptr) return EIO;
  e->lookups++;
  *out = e->rec.attr;
  return 0;
}

int Fs::Unlink(u64 parent, const std::string &name) {
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  BlockEnt *b = BlockForLocked(parent, name, &rc);
  if (b == nullptr) return rc;
  auto it = b->rec.entries.find(name);
  if (it == b->rec.entries.end()) return ENOENT;
  if (it->second.type == kTypeDir) return EISDIR;
  InodeEnt *e = InodeLocked(it->second.ino, &rc);
  if (e == nullptr) return rc == ENOENT ? EIO : rc;
  Rec r;
  r.type = kRecUnlink;
  r.ino = e->rec.attr.ino;
  r.parent = parent;
  r.name = name;
  r.attr.nlink = e->rec.attr.nlink - 1;
  r.attr.ctime = NowNs();
  // Freed now only if nothing references it; else at the last forget or
  // release (it is an orphan until then).
  if (r.attr.nlink == 0 && e->lookups == 0 && e->opens == 0) {
    r.flags |= kRecFlagFreed;
  }
  return LogApplyLocked(&r);
}

int Fs::Rmdir(u64 parent, const std::string &name) {
  const int nrc = CheckName(name);
  if (nrc != 0) return nrc;
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  BlockEnt *b = BlockForLocked(parent, name, &rc);
  if (b == nullptr) return rc;
  auto it = b->rec.entries.find(name);
  if (it == b->rec.entries.end()) return ENOENT;
  if (it->second.type != kTypeDir) return ENOTDIR;
  InodeEnt *e = InodeLocked(it->second.ino, &rc);
  if (e == nullptr) return rc == ENOENT ? EIO : rc;
  if (e->rec.attr.size != 0) return ENOTEMPTY;  // a directory's entry count
  Rec r;
  r.type = kRecUnlink;
  r.ino = e->rec.attr.ino;
  r.parent = parent;
  r.name = name;
  r.attr.nlink = 0;
  r.attr.ctime = NowNs();
  if (e->lookups == 0 && e->opens == 0) r.flags |= kRecFlagFreed;
  return LogApplyLocked(&r);
}

int Fs::Rename(u64 parent, const std::string &name, u64 parent2,
               const std::string &name2, u32 flags) {
  int rc = CheckName(name);
  if (rc == 0) rc = CheckName(name2);
  if (rc != 0) return rc;
  if ((flags & kRenameNoReplace) && (flags & kRenameExchange)) return EINVAL;
  std::lock_guard<NsMutex> g(mu_);
  InodeEnt *pd = InodeLocked(parent2, &rc);
  if (pd == nullptr) return rc;
  if (pd->rec.attr.type != kTypeDir) return ENOTDIR;
  BlockEnt *sb = BlockForLocked(parent, name, &rc);
  if (sb == nullptr) return rc;
  auto sit = sb->rec.entries.find(name);
  if (sit == sb->rec.entries.end()) return ENOENT;
  const Dirent src = sit->second;
  BlockEnt *db = BlockForLocked(parent2, name2, &rc);
  if (db == nullptr) return rc;
  auto dit = db->rec.entries.find(name2);
  const bool dst_exists = dit != db->rec.entries.end();
  if ((flags & kRenameNoReplace) && dst_exists) return EEXIST;
  if ((flags & kRenameExchange) && !dst_exists) return ENOENT;
  Rec r;
  r.type = kRecRename;
  r.ino = src.ino;
  r.parent = parent;
  r.name = name;
  r.parent2 = parent2;
  r.name2 = name2;
  r.attr.type = src.type;
  r.attr.ctime = NowNs();
  if (dst_exists) {
    const Dirent dst = dit->second;
    if (dst.ino == src.ino) return 0;  // two names of one file
    r.ino2 = dst.ino;
    if (flags & kRenameExchange) {
      r.flags |= kRecFlagExchange;
      r.value = dst.type;
    } else {
      InodeEnt *de = InodeLocked(dst.ino, &rc);
      if (de == nullptr) return rc == ENOENT ? EIO : rc;
      if (src.type == kTypeDir && dst.type != kTypeDir) return ENOTDIR;
      if (src.type != kTypeDir && dst.type == kTypeDir) return EISDIR;
      if (dst.type == kTypeDir && de->rec.attr.size != 0) return ENOTEMPTY;
      r.nlink2 = dst.type == kTypeDir ? 0 : de->rec.attr.nlink - 1;
      if (r.nlink2 == 0 && de->lookups == 0 && de->opens == 0) {
        r.flags |= kRecFlagFreed;
      }
    }
  }
  rc = LogApplyLocked(&r);
  if (rc != 0) return rc;
  return MaybeSplitLocked(parent2, name2);
}

int Fs::SetAttr(u64 ino, u32 mask, const Attr &in, Attr *out) {
  if (mask & kSetSize) {
    const int trc = TruncateFile(ino, in.size);
    if (trc != 0) return trc;
  }
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  if (mask & ~kSetSize) {
    Rec r;
    r.type = kRecSetAttr;
    r.ino = ino;
    r.attr = e->rec.attr;  // resulting values: start from the current ones
    if (mask & kSetMode) r.attr.mode = in.mode & 07777u;
    if (mask & kSetUid) r.attr.uid = in.uid;
    if (mask & kSetGid) r.attr.gid = in.gid;
    if (mask & kSetAtime) r.attr.atime = in.atime;
    if (mask & kSetMtime) r.attr.mtime = in.mtime;
    r.attr.ctime = NowNs();
    rc = LogApplyLocked(&r);
    if (rc != 0) return rc;
  }
  *out = e->rec.attr;
  return 0;
}

int Fs::Readlink(u64 ino, std::string *target) {
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  if (e->rec.attr.type != kTypeSymlink) return EINVAL;
  *target = e->rec.target;
  return 0;
}

namespace {

/** Reverse the bits of a 64-bit value (cookie <-> hash). */
u64 BitReverse(u64 v) {
  u64 r = 0;
  for (int i = 0; i < 64; ++i) {
    r = (r << 1) | (v & 1u);
    v >>= 1;
  }
  return r;
}

}  // namespace

int Fs::Readdir(u64 dir, u64 after, size_t max, std::vector<DirItem> *out) {
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(dir, &rc);
  if (e == nullptr) return rc;
  if (e->rec.attr.type != kTypeDir) return ENOTDIR;
  // Cookies are bit-reversed name hashes shifted into 63 bits, so block k
  // at depth d covers the cookies whose top d bits (below bit 63) are k's
  // low d bits reversed: one contiguous range. Walk the ranges in order
  // from the first cookie after `after`.
  constexpr u64 kCookieEnd = u64(1) << 63;
  u64 start = after + 1;
  bool more = start < kCookieEnd;
  while (more && out->size() < max) {
    const u64 k = BlockForHash(BitReverse(start << 1), [&](u64 blk) -> int {
      BlockEnt *b = BlockLocked(dir, blk, &rc);
      return b == nullptr ? -1 : static_cast<int>(b->rec.depth);
    });
    if (k == ~u64(0)) return rc == 0 ? EIO : rc;
    BlockEnt *b = BlockLocked(dir, k, &rc);
    if (b == nullptr) return rc;
    std::vector<DirItem> items;
    for (const auto &[name, de] : b->rec.entries) {
      const u64 c = DirCookie(name);
      if (c > after && c >= start) items.push_back({name, de.ino, de.type, c});
    }
    std::sort(items.begin(), items.end(),
              [](const DirItem &a, const DirItem &b2) {
                return a.cookie < b2.cookie;
              });
    for (auto &it : items) {
      if (out->size() >= max) return 0;
      out->push_back(std::move(it));
    }
    // The next range starts where this block's ends.
    const u32 d = b->rec.depth;
    const u64 lo = BitReverse(k) >> 1;  // k's low d bits, under bit 63
    const u64 span = d == 0 ? kCookieEnd : (u64(1) << (63 - d));
    if (lo + span >= kCookieEnd) {
      more = false;  // this block covered the rest of the cookie space
    } else {
      start = lo + span;
    }
  }
  return 0;
}

int Fs::TrySetXattr(u64 ino, const std::string &name,
                    const std::string &value, int flags) {
  if (name.empty() || name.size() > kMaxName) return ERANGE;
  if (value.size() > kMaxXattrValue) return E2BIG;
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  const bool exists = e->rec.xattrs.count(name) != 0;
  if (exists && (flags & 1)) return EEXIST;    // XATTR_CREATE
  if (!exists && (flags & 2)) return ENODATA;  // XATTR_REPLACE
  if (!AdmitLocked(kCreateRoom + 2 * value.size())) return kNoRoom;
  Rec r;
  r.type = kRecSetXattr;
  r.ino = ino;
  r.name = name;
  r.name2 = value;
  r.attr.ctime = NowNs();
  return LogApplyLocked(&r);
}

namespace {
/** @return 0 with *value set, or ENODATA */
int FindXattr(const InodeRec &rec, const std::string &name,
              std::string *value) {
  auto it = rec.xattrs.find(name);
  if (it == rec.xattrs.end()) return ENODATA;
  *value = it->second;
  return 0;
}
}  // namespace

int Fs::GetXattr(u64 ino, const std::string &name, std::string *value,
                 bool cached) {
  return ReadLocked(cached, [&] {
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    return e != nullptr ? FindXattr(e->rec, name, value) : rc;
  });
}

int Fs::GetXattrAt(const std::string &path, const std::string &name,
                   std::string *value, bool cached) {
  return ReadLocked(cached, [&] {
    int rc = 0;
    InodeEnt *e = ResolveLocked(path, &rc);
    return e != nullptr ? FindXattr(e->rec, name, value) : rc;
  });
}

int Fs::ListXattr(u64 ino, std::string *names) {
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  names->clear();
  for (const auto &kv : e->rec.xattrs) {
    names->append(kv.first);
    names->push_back('\0');
  }
  return 0;
}

int Fs::RemoveXattr(u64 ino, const std::string &name) {
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  if (e->rec.xattrs.count(name) == 0) return ENODATA;
  Rec r;
  r.type = kRecRmXattr;
  r.ino = ino;
  r.name = name;
  r.attr.ctime = NowNs();
  return LogApplyLocked(&r);
}

int Fs::Open(u64 ino, int flags) {
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    e->opens++;
  }
  if ((flags & O_TRUNC) != 0) {
    const int trc = TruncateFile(ino, 0);
    if (trc != 0) {
      Release(ino);
      return trc;
    }
  }
  return 0;
}

int Fs::OpenPath(const std::string &path, int flags, u32 mode, u32 uid,
                 u32 gid, Attr *out) {
  const size_t cut = path.rfind('/');
  if (cut == std::string::npos || cut + 1 == path.size()) return EINVAL;
  const std::string name = path.substr(cut + 1);
  Attr dir;
  int rc = Resolve(path.substr(0, cut), &dir);
  if (rc != 0) return rc;
  if (dir.type != kTypeDir) return ENOTDIR;
  if ((flags & O_CREAT) != 0) {
    bool created = false;
    rc = Create(dir.ino, name, kTypeFile, mode, uid, gid, std::string(),
                (flags & O_EXCL) != 0, out, &created);
  } else {
    rc = Lookup(dir.ino, name, out);
  }
  if (rc != 0) return rc;
  rc = Open(out->ino, flags);
  Forget(out->ino, 1);  // the handle holds it now
  return rc;
}

void Fs::Release(u64 ino) {
  std::lock_guard<NsMutex> g(mu_);
  auto it = inodes_.find(ino);
  if (it == inodes_.end()) return;
  InodeEnt *e = it->second.get();
  if (e->opens > 0) e->opens--;
  if (e->lookups == 0 && e->opens == 0 && e->rec.attr.nlink == 0) {
    Rec r;
    r.type = kRecRelease;
    r.ino = ino;
    (void)LogApplyLocked(&r);
  }
}

}  // namespace clio::cte::single_fs
