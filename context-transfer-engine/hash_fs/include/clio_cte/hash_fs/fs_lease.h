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
#ifndef CLIO_CTE_HASH_FS_FS_LEASE_H_
#define CLIO_CTE_HASH_FS_FS_LEASE_H_

/**
 * Daemon leases and revocation (filesystem/hash.md §8.2, step 2 of §8.5).
 *
 * A FUSE daemon caches namespace items in its kernel (dentries, attributes,
 * listings). Before it lets the kernel keep one, it takes a lease on it at
 * its node's hash_fs container:
 *
 * - kLeaseAttr on an inode id: its attributes (for a directory, also its
 *   listing);
 * - kLeaseEntries on a directory's inode id: the names in it, positive or
 *   negative (one node, where negative dentries are cached);
 * - kLeaseName on one name of a directory: that positive dentry (several
 *   nodes). Only a change to that name revokes it, so creates by other
 *   nodes in a shared directory wait for no daemon that does not hold the
 *   name.
 *
 * The container is the node's cache of every item the daemon can see: it
 * homes some, and holds pushed copies of the rest. Wherever a change reaches
 * it (a home's commit, a push applied to a copy, a dropped copy), it queues a
 * revoke for every daemon holding a lease on what changed. The change is not
 * acknowledged -- not to the client that made it, not to the home that
 * pushed it -- until each such daemon acked the revoke or the lease it
 * revoked ran out (revoke-before-ack). A dead daemon therefore delays a
 * change by at most its lease.
 *
 * The runtime cannot call into a client, so each daemon keeps one long-poll
 * task (kLeasePoll) outstanding at its container. The poll completes with
 * the batch of revokes queued for it; the daemon applies them (the FUSE
 * backend: fuse_lowlevel_notify_inval_inode/_entry) and acks the batch with
 * its next poll.
 *
 * Inode ids are packed ids (Getattr's ino_).
 */

#include <clio_cte/hash_fs/fs_shard.h>

#include <string>
#include <vector>

namespace clio::cte::hash_fs {

/** What a lease covers. */
enum LeaseKind : clio::run::u32 {
  kLeaseAttr = 1,     ///< an inode's attributes (a directory's listing too)
  kLeaseEntries = 2,  ///< the names in a directory
  /** One positive name in a directory (ids_ = EncodeLeaseName). Only a
   *  change to that name revokes it, so a daemon caching some names of a
   *  shared directory is not asked to ack every create there. */
  kLeaseName = 3,
  /** The pages of an open file (ids_: inode ids). Unlike the others it
   *  outlives a revoke, and only a change to the file's data by another
   *  client revokes it (DataMark). */
  kLeasePages = 4,
};

/** What a LeaseTask does. */
enum LeaseOp : clio::run::u32 {
  kLeaseGrant = 0,       ///< take or extend leases on ids_
  kLeaseRelease = 1,     ///< give up leases on ids_ (the kernel forgot them)
  kLeaseReleaseAll = 2,  ///< give up every lease (unmount)
};

/** What a revoke invalidates. */
enum RevokeKind : clio::run::u32 {
  kRevokeAttr = 1,   ///< id_'s attributes (and listing); its lease is gone
  kRevokeEntry = 2,  ///< the name name_ in directory id_; the lease stays
  /** Everything this daemon caches; every lease is gone. With kRevokePages as
   *  the id, also the pages of files that are open. */
  kRevokeAll = 3,
  /** Every name in directory id_ and its attributes; both leases are gone
   *  (this node's copy of it was dropped, or the directory was removed). */
  kRevokeDir = 4,
  /** Another client changed the data of file id_: drop its cached pages. The
   *  lease stays. */
  kRevokePagesOf = 5,
  /** File id_'s size, times or mode changed, but it still has no extended
   *  attributes: that answer stays under the lease, everything else about the
   *  file is dropped. Later changes of the same kind revoke nothing more, so
   *  a file that keeps growing costs its writers one revoke, not one each. */
  kRevokeStat = 6,
};
/** LeaseRevoke::id_ of a kRevokeAll that also drops all file pages. */
constexpr clio::run::u64 kRevokePages = 1;

/** Longest lease a daemon is granted (the hash_fs cache lease). */
constexpr clio::run::u32 kMaxDaemonLeaseMs = 10000;
/** Longest a kLeasePoll waits for revokes before it returns empty. */
constexpr clio::run::u32 kMaxLeasePollMs = 5000;

/** One revoke delivered to a daemon. */
struct LeaseRevoke {
  clio::run::u64 seq_ = 0;          ///< order; the daemon acks up to it
  clio::run::u32 kind_ = 0;         ///< RevokeKind
  clio::run::u64 id_ = 0;           ///< inode / directory id
  std::string name_;                ///< kRevokeEntry: the name (canonical)
  clio::run::u64 until_ms_ = 0;     ///< runtime only: the revoked lease's end
  /** 1: the change behind it came from the daemon it is sent to (an echo of
   *  that daemon's own operation, whose reply already told its kernel). */
  clio::run::u32 own_ = 0;
};

/**
 * Leases a change grants back to the daemon that made it (OpenTask with
 * O_CREAT, UnlinkTask), taken at its container after the change's own
 * revokes were queued, and the parent directory's attributes read after
 * that. A lease granted at revoke sequence seq_ is ended only by a revoke
 * numbered above seq_: the container queues every revoke after the change
 * behind it is in its memory, so a revoke at or below seq_ reports a change
 * the reads that followed the grant already saw.
 */
struct LeaseGrants {
  clio::run::u64 seq_ = 0;      ///< the container's revoke sequence at grant
  clio::run::u32 name_ms_ = 0;  ///< lease on the name changed (0: none)
  clio::run::u32 attr_ms_ = 0;  ///< lease on the named inode's attributes
  clio::run::u32 dir_ms_ = 0;   ///< lease on the parent's attributes
  /** The parent's attributes (valid when dir_ms_ != 0). */
  clio::run::u64 dir_id_ = 0;   ///< packed id
  clio::run::u64 dir_ino_ = 0;  ///< inode number reported (GetattrTask::ino_)
  clio::run::u64 dir_size_ = 0;
  clio::run::u64 dir_atime_ = 0, dir_mtime_ = 0, dir_ctime_ = 0;  ///< ns
  clio::run::u32 dir_uid_ = 0xFFFFFFFFu, dir_gid_ = 0xFFFFFFFFu;
  clio::run::u32 dir_mode_ = 0xFFFFFFFFu, dir_nlink_ = 2;
  clio::run::u32 dir_has_xattr_ = 1;
  /** Whether the named inode has xattrs (valid when attr_ms_ != 0). */
  clio::run::u32 file_has_xattr_ = 1;
  /** Inode number of the file whose name the change removed (0: none). */
  clio::run::u64 old_ino_ = 0;
};

/**
 * Encode LeaseGrants (OpenTask::grants_, UnlinkTask::grants_).
 * @param g the grants
 * @return bytes
 */
inline std::string EncodeLeaseGrants(const LeaseGrants &g) {
  std::string out;
  FsEnc e(&out);
  e.U64(g.seq_);
  e.U32(g.name_ms_);
  e.U32(g.attr_ms_);
  e.U32(g.dir_ms_);
  e.U64(g.dir_id_);
  e.U64(g.dir_ino_);
  e.U64(g.dir_size_);
  e.U64(g.dir_atime_);
  e.U64(g.dir_mtime_);
  e.U64(g.dir_ctime_);
  e.U32(g.dir_uid_);
  e.U32(g.dir_gid_);
  e.U32(g.dir_mode_);
  e.U32(g.dir_nlink_);
  e.U32(g.dir_has_xattr_);
  e.U32(g.file_has_xattr_);
  e.U64(g.old_ino_);
  return out;
}

/**
 * Decode EncodeLeaseGrants' output.
 * @param s bytes (empty: no grants)
 * @param g out: the grants (all zero when `s` is empty)
 * @return false if malformed
 */
inline bool DecodeLeaseGrants(const std::string &s, LeaseGrants *g) {
  *g = LeaseGrants();
  if (s.empty()) return true;
  FsDec d(s.data(), s.size());
  return d.U64(&g->seq_) && d.U32(&g->name_ms_) && d.U32(&g->attr_ms_) &&
         d.U32(&g->dir_ms_) && d.U64(&g->dir_id_) && d.U64(&g->dir_ino_) &&
         d.U64(&g->dir_size_) && d.U64(&g->dir_atime_) &&
         d.U64(&g->dir_mtime_) && d.U64(&g->dir_ctime_) &&
         d.U32(&g->dir_uid_) && d.U32(&g->dir_gid_) && d.U32(&g->dir_mode_) &&
         d.U32(&g->dir_nlink_) && d.U32(&g->dir_has_xattr_) &&
         d.U32(&g->file_has_xattr_) && d.U64(&g->old_ino_);
}

/**
 * Encode a list of ids (LeaseTask::ids_).
 * @param ids inode or directory ids
 * @return bytes
 */
inline std::string EncodeLeaseIds(const std::vector<clio::run::u64> &ids) {
  std::string out;
  FsEnc e(&out);
  e.U32(static_cast<clio::run::u32>(ids.size()));
  for (clio::run::u64 id : ids) e.U64(id);
  return out;
}

/**
 * Decode EncodeLeaseIds' output.
 * @param s bytes
 * @param ids out: the ids
 * @return false if malformed
 */
inline bool DecodeLeaseIds(const std::string &s,
                           std::vector<clio::run::u64> *ids) {
  FsDec d(s.data(), s.size());
  clio::run::u32 n = 0;
  if (!d.U32(&n) || n > s.size() / 8) return false;
  ids->resize(n);
  for (clio::run::u32 i = 0; i < n; ++i) {
    if (!d.U64(&(*ids)[i])) return false;
  }
  return true;
}

/**
 * Encode one name of a directory (LeaseTask::ids_ for kLeaseName).
 * @param dir the directory's packed id
 * @param name the name as spelled (the container canonicalizes it)
 * @return bytes
 */
inline std::string EncodeLeaseName(clio::run::u64 dir,
                                   const std::string &name) {
  std::string out;
  FsEnc e(&out);
  e.U64(dir);
  e.Str(name);
  return out;
}

/**
 * Decode EncodeLeaseName's output.
 * @param s bytes
 * @param dir out: the directory
 * @param name out: the name
 * @return false if malformed
 */
inline bool DecodeLeaseName(const std::string &s, clio::run::u64 *dir,
                            std::string *name) {
  FsDec d(s.data(), s.size());
  return d.U64(dir) && d.Str(name);
}

/**
 * Encode a batch of revokes (LeasePollTask::batch_).
 * @param revs the revokes, in seq order
 * @return bytes
 */
inline std::string EncodeRevokes(const std::vector<LeaseRevoke> &revs) {
  std::string out;
  FsEnc e(&out);
  e.U32(static_cast<clio::run::u32>(revs.size()));
  for (const LeaseRevoke &r : revs) {
    e.U64(r.seq_);
    e.U32(r.kind_);
    e.U64(r.id_);
    e.Str(r.name_);
    e.U32(r.own_);
  }
  return out;
}

/**
 * Decode EncodeRevokes' output.
 * @param s bytes (empty: no revokes)
 * @param revs out: the revokes
 * @return false if malformed
 */
inline bool DecodeRevokes(const std::string &s,
                          std::vector<LeaseRevoke> *revs) {
  revs->clear();
  if (s.empty()) return true;
  FsDec d(s.data(), s.size());
  clio::run::u32 n = 0;
  if (!d.U32(&n) || n > s.size() / 20) return false;
  revs->resize(n);
  for (LeaseRevoke &r : *revs) {
    if (!d.U64(&r.seq_) || !d.U32(&r.kind_) || !d.U64(&r.id_) ||
        !d.Str(&r.name_) || !d.U32(&r.own_)) {
      return false;
    }
  }
  return true;
}

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_LEASE_H_
