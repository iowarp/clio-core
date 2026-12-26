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
 * Inode records: the attributes of one inode.
 *
 * Every inode -- file, symlink or directory -- has exactly one record, held
 * by its home container (the one its id names) and stored as one key of the
 * xattr section of the inode's own CTE tag. Names are not part of it: those
 * are rows of the inode table (fs_inode_table.h). The one exception is a
 * directory's back-pointer to the row that names it (a directory has exactly
 * one name), which rename uses to refuse moving a directory into its own
 * subtree.
 */
#ifndef CLIO_CTE_HASH_FS_FS_INODE_H_
#define CLIO_CTE_HASH_FS_FS_INODE_H_

#include <algorithm>
#include <string>
#include <vector>

#include <clio_cte/hash_fs/fs_shard.h>
#include <clio_cte/hash_fs/posix_compat.h>

namespace clio::cte::hash_fs {

/**
 * The errno of a failed read or change of a blob. EHOSTDOWN is an answer: the
 * blob's owner is up, but what it had is only on a node that is down.
 * @param rc the core's return code, not 0
 * @return EHOSTDOWN or EIO
 */
inline int ReadErrno(clio::run::u32 rc) {
  return rc == clio::cte::core::kDataAwayRc ? EHOSTDOWN : EIO;
}

/** Volume flag (root record): names are compared case-insensitively. */
GLOBAL_CROSS_CONST clio::run::u32 kVolumeCaseInsensitive = 1u;

/** Volume version a container records in its system tag (#1615).
 *  1: the CTE core's metadata WAL may be WAL4. Builds before the record
 *  existed do not read it; a later build refuses a volume whose version is
 *  newer than the one it knows. */
GLOBAL_CROSS_CONST clio::run::u32 kHfsVolumeVersion = 1u;

/** The names one container gave to an inode and took from it, in all. */
struct LinkChanges {
  clio::run::u32 container_ = 0;
  clio::run::u64 made_ = 0;
  clio::run::u64 removed_ = 0;
};

/** Inode::links_from_ of a record that does not count link changes. */
GLOBAL_CROSS_CONST clio::run::u64 kLinksUncounted = ~0ull;

/** The persisted attributes of one inode. */
struct Inode {
  clio::cte::core::TagId tag_id_;          ///< the inode's id (its tag)
  clio::run::u32 type_ = kFsTypeFile;      ///< kFsType*
  clio::run::u32 nlink_ = 1;               ///< names it has (rows)
  clio::run::u32 mode_ = 0xFFFFFFFFu;      ///< all-ones = adapter default
  clio::run::u32 uid_ = 0xFFFFFFFFu;       ///< all-ones = adapter default
  clio::run::u32 gid_ = 0xFFFFFFFFu;       ///< all-ones = adapter default
  clio::run::u64 atime_ = 0, mtime_ = 0, ctime_ = 0;  ///< ns
  std::string symlink_;                    ///< symlink target (symlinks)
  bool orphan_ = false;     ///< last name gone while open: purge at close
  bool has_xattr_ = false;  ///< an xattr blob may exist
  clio::run::u64 parent_ = 0;    ///< directories: the directory holding it
  std::string parent_key_;       ///< directories: its canonical name there
  clio::run::u32 volume_flags_ = 0;  ///< root only: kVolume* bits
  clio::run::u32 fold_version_ = 0;  ///< root only: fold table of the volume
  /** Home: sequence of the attribute pushes built for this inode. Holders
   *  order pushes and fetches by it, never by ctime (ctimes come from
   *  different nodes' clocks: a truncate stamped by a home whose clock
   *  trailed the writer's was dropped as "older" and the old size stayed
   *  cached). Persisted in the record, so a restarted home or a stand-in
   *  continues the sequence: restarting it at 0 made every push after a
   *  home restart look older than the copies its holders kept, and they
   *  ignored it (dirs_cache_after_home_restart). */
  clio::run::u64 push_seq_ = 0;
  /** How often the inode passed to a container standing in for its home: such
   *  a container adds one before its first change. Orders the records of the
   *  two without comparing their clocks (RecordNewer). */
  clio::run::u64 term_ = 0;
  /** push_seq_ of the record the present term began with. */
  clio::run::u64 term_seq_ = 0;
  /** Home: the largest size a completed push delivered to every holder.
   *  A write ending at or below it needs no push before its ack (#1452:
   *  every copy already reports at least that size). In memory only; 0
   *  after a load, so the first growing write pushes. */
  clio::run::u64 pushed_size_ = 0;
  /** Home: the push sequence pushed_size_ came with (a later completed
   *  push replaces it, an earlier one finishing late does not). */
  clio::run::u64 pushed_seq_ = 0;
  /** When its creator made it up (ns, the creator's clock). Tells the same
   *  create sent twice from two files under one id (#1727); 0 in records of
   *  earlier builds. */
  clio::run::u64 birth_ = 0;
  /** What each container added to and took from nlink_, by which MergeLinks
   *  sees whether two records knew of each other's changes (#1676). Only
   *  those that changed it are listed. */
  std::vector<LinkChanges> links_;
  /** What links_ counts from: 0 the create, else the ctime of the record of
   *  an earlier build it was begun with. kLinksUncounted: such a record. */
  clio::run::u64 links_from_ = 0;
};

/** Record format tag ("CFI2"). Records of the earlier format ("CFI1") are
 *  refused, as are the directory blocks written with them. */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecMagic = 0x32494643u;
/** Record flag: the inode is an orphan (unlinked while open). */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecOrphan = 1u;
/** Record flag: an xattr blob may exist. */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecXattr = 2u;
/** Record flag: written at create, before any access (no container caches
 *  the inode yet and no stream exists). */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecFresh = 4u;
/** Record flag: the link changes are counted (Inode::links_). They follow only
 *  if there are any. Records of earlier builds do not have it. */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecLinks = 8u;
/** Record flag: the record ends with its term (Inode::term_), after the link
 *  changes, which are then written even if there are none. */
GLOBAL_CROSS_CONST clio::run::u32 kInodeRecTerm = 16u;
/** DecodeInodeRecord's writer for a record that does not name one. */
GLOBAL_CROSS_CONST clio::run::u32 kNoRecWriter = 0xFFFFFFFFu;

/**
 * Encode an inode record.
 * @param ino the attributes
 * @param size logical size to record (files; 0 otherwise)
 * @param writer the container storing the record
 * @param fresh written at create by the minter (kInodeRecFresh)
 * @return record bytes
 */
inline std::string EncodeInodeRecord(const Inode &ino, clio::run::u64 size,
                                     clio::run::u32 writer, bool fresh) {
  std::string p;
  FsEnc e(&p);
  e.U32(kInodeRecMagic);
  e.U32(ino.type_);
  e.U64(size);
  e.U32(ino.nlink_);
  e.U32(ino.mode_);
  e.U32(ino.uid_);
  e.U32(ino.gid_);
  e.U64(ino.atime_);
  e.U64(ino.mtime_);
  e.U64(ino.ctime_);
  e.U32((ino.orphan_ ? kInodeRecOrphan : 0u) |
        (ino.has_xattr_ ? kInodeRecXattr : 0u) |
        (fresh ? kInodeRecFresh : 0u) |
        (ino.links_from_ != kLinksUncounted ? kInodeRecLinks : 0u) |
        (ino.term_ != 0 || ino.term_seq_ != 0 ? kInodeRecTerm : 0u));
  e.Str(ino.symlink_);
  e.U32(writer);
  e.U64(ino.parent_);
  e.Str(ino.parent_key_);
  e.U32(ino.volume_flags_);
  e.U32(ino.fold_version_);
  // Optional on decode: older records end before one of these, and older
  // builds ignore what follows.
  e.U64(ino.push_seq_);
  e.U64(ino.birth_);
  const bool termed = ino.term_ != 0 || ino.term_seq_ != 0;
  const bool counted = ino.links_from_ != kLinksUncounted;
  if (counted && (termed || ino.links_from_ != 0 || !ino.links_.empty())) {
    e.U64(ino.links_from_);
    e.U32(static_cast<clio::run::u32>(ino.links_.size()));
    for (const LinkChanges &c : ino.links_) {
      e.U32(c.container_);
      e.U64(c.made_);
      e.U64(c.removed_);
    }
  }
  if (termed) {
    e.U64(ino.term_);
    e.U64(ino.term_seq_);
  }
  return p;
}

/**
 * Decode the link changes of an inode record, if there are any.
 * @param d the decoder, after birth_
 * @param counted the record has kInodeRecLinks
 * @param ino receives links_ and links_from_
 * @return false if malformed
 */
inline bool DecodeLinkChanges(FsDec *d, bool counted, Inode *ino) {
  ino->links_.clear();
  ino->links_from_ = counted ? 0 : kLinksUncounted;
  if (!counted || d->Done()) return true;
  clio::run::u32 n = 0;
  if (!d->U64(&ino->links_from_) || !d->U32(&n)) return false;
  for (clio::run::u32 i = 0; i < n; ++i) {
    LinkChanges c;
    if (!d->U32(&c.container_) || !d->U64(&c.made_) || !d->U64(&c.removed_)) {
      return false;
    }
    ino->links_.push_back(c);
  }
  return true;
}

/**
 * Decode an inode record (tag_id_ is left to the caller).
 * @param rec record bytes
 * @param ino receives the attributes
 * @param size receives the recorded size
 * @param writer receives the container that stored it
 * @param fresh receives the kInodeRecFresh flag (may be null)
 * @return false if malformed or of another format
 */
inline bool DecodeInodeRecord(const std::string &rec, Inode *ino,
                              clio::run::u64 *size, clio::run::u32 *writer,
                              bool *fresh) {
  FsDec d(rec.data(), rec.size());
  clio::run::u32 magic = 0, flags = 0;
  if (!d.U32(&magic) || magic != kInodeRecMagic || !d.U32(&ino->type_) ||
      !d.U64(size) || !d.U32(&ino->nlink_) || !d.U32(&ino->mode_) ||
      !d.U32(&ino->uid_) || !d.U32(&ino->gid_) || !d.U64(&ino->atime_) ||
      !d.U64(&ino->mtime_) || !d.U64(&ino->ctime_) || !d.U32(&flags) ||
      !d.Str(&ino->symlink_) || !d.U32(writer) || !d.U64(&ino->parent_) ||
      !d.Str(&ino->parent_key_) || !d.U32(&ino->volume_flags_) ||
      !d.U32(&ino->fold_version_)) {
    return false;
  }
  ino->push_seq_ = 0;
  if (!d.Done() && !d.U64(&ino->push_seq_)) return false;
  ino->birth_ = 0;
  if (!d.Done() && !d.U64(&ino->birth_)) return false;
  if (!DecodeLinkChanges(&d, (flags & kInodeRecLinks) != 0, ino)) return false;
  ino->term_ = ino->term_seq_ = 0;
  if ((flags & kInodeRecTerm) != 0 &&
      (!d.U64(&ino->term_) || !d.U64(&ino->term_seq_))) {
    return false;
  }
  ino->orphan_ = (flags & kInodeRecOrphan) != 0;
  ino->has_xattr_ = (flags & kInodeRecXattr) != 0;
  if (fresh != nullptr) *fresh = (flags & kInodeRecFresh) != 0;
  return true;
}

/**
 * Whether one state of an inode is newer than another. By term first, then by
 * the number of changes: the two may come from nodes whose clocks differ.
 * Within one term one container at a time serves the inode, and counts. Only
 * if both are equal by ctime, which every change moves forward (an mtime can
 * be set to anything).
 * @param a the inode or its record
 * @param b another of the same inode
 * @return true if a is the newer one
 */
inline bool InodeNewer(const Inode &a, const Inode &b) {
  if (a.term_ != b.term_) return a.term_ > b.term_;
  if (a.push_seq_ != b.push_seq_) return a.push_seq_ > b.push_seq_;
  return a.ctime_ > b.ctime_;
}

/** @return whether the inode was changed in its present term
 *  @param ino the inode as it is in memory */
inline bool TermUsed(const Inode &ino) {
  return ino.push_seq_ > ino.term_seq_;
}

/**
 * InodeNewer for a record and the inode in memory. A term begun there in which
 * nothing was changed does not make the inode newer than the record.
 * @param now the record
 * @param resident the inode in memory
 */
inline bool NewerThanResident(const Inode &now, const Inode &resident) {
  if (resident.term_ != now.term_ + 1 || TermUsed(resident)) {
    return InodeNewer(now, resident);
  }
  Inode before = resident;
  before.term_ = now.term_;
  return InodeNewer(now, before);
}

/**
 * Whether an inode record is newer than another (InodeNewer).
 * @param a a record
 * @param b another record of the same inode; unreadable, it loses
 * @param root it is the inode of "/": one as first created loses to one that
 *        was changed since
 * @return true if a is the newer one
 */
inline bool RecordNewer(const std::string &a, const std::string &b,
                        bool root) {
  Inode ia, ib;
  clio::run::u64 sa = 0, sb = 0;
  clio::run::u32 wa = 0, wb = 0;
  bool fa = false, fb = false;
  if (!DecodeInodeRecord(a, &ia, &sa, &wa, &fa)) return false;
  if (!DecodeInodeRecord(b, &ib, &sb, &wb, &fb)) return true;
  // "/" made anew while the nodes with its real record were down is not
  // newer than that record, whatever its time says.
  if (root && fa != fb) return fb;
  return InodeNewer(ia, ib);
}

/**
 * Whether the home changed an inode after the state its stand-in began with,
 * so that both changed it.
 * @param own the home's record
 * @param standin the stand-in's record
 */
inline bool ChangedOnBothSides(const std::string &own,
                               const std::string &standin) {
  Inode io, is;
  clio::run::u64 size = 0;
  clio::run::u32 writer = 0;
  return DecodeInodeRecord(own, &io, &size, &writer, nullptr) &&
         DecodeInodeRecord(standin, &is, &size, &writer, nullptr) &&
         is.term_ > io.term_ && io.push_seq_ > is.term_seq_;
}

/**
 * Change an inode's link count.
 * @param ino the inode
 * @param container who changes it
 * @param delta names made (> 0) or removed (< 0)
 * @param take_back delta < 0 undoes a link counted ahead of a name that did
 *        not come about, or that a rename held: no name was removed. A copy
 *        of the record from in between can only make MergeLinks count too many
 */
inline void ChangeLinks(Inode *ino, clio::run::u32 container,
                        clio::run::i64 delta, bool take_back = false) {
  const clio::run::i64 n = static_cast<clio::run::i64>(ino->nlink_) + delta;
  ino->nlink_ = n > 0 ? static_cast<clio::run::u32>(n) : 0u;
  auto it = std::find_if(
      ino->links_.begin(), ino->links_.end(),
      [&](const LinkChanges &c) { return c.container_ == container; });
  if (it == ino->links_.end()) {
    it = ino->links_.insert(it, LinkChanges{container, 0, 0});
  }
  const auto names = static_cast<clio::run::u64>(delta > 0 ? delta : -delta);
  if (delta > 0) {
    it->made_ += names;
  } else if (take_back && it->made_ >= names) {
    it->made_ -= names;
  } else {
    it->removed_ += names;
  }
  if (it->made_ == 0 && it->removed_ == 0) ino->links_.erase(it);
}

/** What one record's link changes have that another's lack. */
struct LinksAhead {
  bool any_ = false;
  clio::run::u64 made_ = 0;
};

/**
 * @param a an inode or its record
 * @param b another of the same inode
 * @return the link changes in a that b does not have
 */
inline LinksAhead LinksAheadOf(const Inode &a, const Inode &b) {
  LinksAhead out;
  for (const LinkChanges &c : a.links_) {
    LinkChanges o;
    for (const LinkChanges &x : b.links_) {
      if (x.container_ == c.container_) o = x;
    }
    if (c.made_ > o.made_) out.made_ += c.made_ - o.made_;
    out.any_ = out.any_ || c.made_ > o.made_ || c.removed_ > o.removed_;
  }
  return out;
}

/** @return whether the link counts of two records can be compared by their
 *  changes: the same file, counted from the same point */
inline bool LinksComparable(const Inode &a, const Inode &b) {
  return a.birth_ == b.birth_ && a.links_from_ == b.links_from_ &&
         a.links_from_ != kLinksUncounted;
}

/**
 * Bring an inode's link count up to date with another record of it. The one
 * that knows of all the other's changes has the right count. If neither
 * does, the two sides of a cut both changed it, and which of their names
 * lasted is not known: every name made counts, but no removal that only one
 * side knows. Too high a count leaks the file, too low a one destroys it.
 * @param mine the inode
 * @param other the other record
 * @return whether mine changed; never if they are not LinksComparable
 */
inline bool MergeLinks(Inode *mine, const Inode &other) {
  if (!LinksComparable(*mine, other)) return false;
  const LinksAhead theirs = LinksAheadOf(other, *mine);
  const LinksAhead ours = LinksAheadOf(*mine, other);
  if (!theirs.any_ && (ours.any_ || other.nlink_ <= mine->nlink_)) {
    return false;
  }
  if (!ours.any_) {
    mine->nlink_ = other.nlink_;
  } else {
    mine->nlink_ = static_cast<clio::run::u32>(
        std::max(mine->nlink_ + theirs.made_, other.nlink_ + ours.made_));
  }
  for (const LinkChanges &c : other.links_) {
    auto it = std::find_if(
        mine->links_.begin(), mine->links_.end(),
        [&](const LinkChanges &m) { return m.container_ == c.container_; });
    if (it == mine->links_.end()) {
      mine->links_.push_back(c);
      continue;
    }
    it->made_ = std::max(it->made_, c.made_);
    it->removed_ = std::max(it->removed_, c.removed_);
  }
  // A record with no links left is that of a file unlinked while open.
  mine->orphan_ = mine->nlink_ == 0;
  return true;
}

/**
 * Bring a record up to date with another of the same inode: the newer one
 * (RecordNewer) counts, except for the links (MergeLinks).
 * @param rec the record; empty: none yet
 * @param other the other record
 * @param root see RecordNewer
 * @param taken receives whether `other` was the newer one
 * @return whether *rec changed
 */
inline bool MergeRecord(std::string *rec, const std::string &other, bool root,
                        bool *taken) {
  *taken = rec->empty() || RecordNewer(other, *rec, root);
  const std::string older = *taken ? *rec : other;
  if (*taken) *rec = other;
  Inode now, old;
  clio::run::u64 size = 0, old_size = 0;
  clio::run::u32 writer = kNoRecWriter, old_writer = kNoRecWriter;
  bool fresh = false;
  if (root || !DecodeInodeRecord(*rec, &now, &size, &writer, &fresh) ||
      !DecodeInodeRecord(older, &old, &old_size, &old_writer, nullptr) ||
      !MergeLinks(&now, old)) {
    return *taken;
  }
  *rec = EncodeInodeRecord(now, size, writer, fresh);
  return true;
}

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_INODE_H_
