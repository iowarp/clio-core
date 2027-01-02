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

#ifndef CLIO_CTE_HASH_FS_FS_PURGE_H_
#define CLIO_CTE_HASH_FS_FS_PURGE_H_

/**
 * @file fs_purge.h
 * When an unlinked inode's data may be destroyed (#1657): the pure parts,
 * testable without a runtime. fs_purge.cc holds the rest.
 *
 * THE RULE: an inode is purged only once the removal of its names is known
 * to be durable. The name lives in a directory block on one node, the data
 * on others, and each node commits on its own. A purge that is committed
 * while the removal is lost leaves the name, after a reboot, on an emptied
 * file. When in doubt the inode is kept and asked about again later: a
 * temporary leak is acceptable, an emptied file is not.
 */
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/core/core_tasks.h>
#include <clio_cte/hash_fs/fs_shard.h>

namespace clio::cte::hash_fs {

/** A directory entry that was removed. */
struct GoneName {
  clio::run::u64 dir_ = 0;  ///< packed id of the directory
  std::string leaf_;        ///< the entry's name
  /** When it was removed (the inode home's steady ms). Not persisted: 0
   *  after a restart, which reads as "long ago", so every death counts. */
  clio::run::u64 at_ms_ = 0;
};

/**
 * Note a removed name, once: the same name removed again keeps the later
 * time. Past a bound the oldest is dropped (a file renamed for ever).
 * @param names the inode's removed names
 * @param gone the name
 */
inline void NoteGoneName(std::vector<GoneName> *names, GoneName gone) {
  constexpr size_t kMaxGoneNames = 64;
  names->erase(std::remove_if(names->begin(), names->end(),
                              [&gone](const GoneName &n) {
                                return n.dir_ == gone.dir_ &&
                                       n.leaf_ == gone.leaf_;
                              }),
               names->end());
  names->push_back(std::move(gone));
  if (names->size() > kMaxGoneNames) names->erase(names->begin());
}

/**
 * Strike a name off the removed ones: it is there again.
 * @param names the inode's removed names
 * @param dir its directory, packed (0: no name, nothing is struck)
 * @param leaf the entry's name
 * @return whether it was among them
 */
inline bool TakeGoneName(std::vector<GoneName> *names, clio::run::u64 dir,
                         const std::string &leaf) {
  const auto it = std::find_if(
      names->begin(), names->end(), [&](const GoneName &n) {
        return dir != 0 && n.dir_ == dir && n.leaf_ == leaf;
      });
  if (it == names->end()) return false;
  names->erase(it);
  return true;
}

/**
 * Since when an inode's names have been gone, as far as a node loss is
 * concerned: the EARLIEST removal. An unlinked file may stay open, or keep
 * another link, long after a removal was lost with its node.
 * @param names the removed names (not empty)
 */
inline clio::run::u64 EarliestGone(const std::vector<GoneName> &names) {
  clio::run::u64 t = ~0ull;
  for (const GoneName &n : names) t = std::min(t, n.at_ms_);
  return t;
}

/** Held inodes at which the first "keeps growing" line is logged; the next
 *  one comes at twice the size. */
constexpr size_t kHeldPurgeReport = 1024;
/** Most inodes held (or waiting for a commit). More are leaked, not purged. */
constexpr size_t kHeldPurgeMax = 1u << 17;
/**
 * A peer is dated dead to when it was last heard from, which may be some
 * probe rounds before its real end: a removal made this long or less after
 * that date may still have been lost with it. An idle node probes one peer
 * every 2 s, so a pair may go 2 s per node without contact; twice that.
 * @param nodes cluster size
 */
inline constexpr clio::run::u64 PurgeDeathMarginMs(clio::run::u32 nodes) {
  return std::max<clio::run::u64>(60000, 4000ull * nodes);
}

/** What a commit round over the metadata containers answered. */
struct PurgeCommit {
  bool ran_ = false;               ///< a round was sent
  clio::run::u32 rc_ = 0;          ///< its return code (one container's)
  clio::run::u32 containers_ = 0;  ///< containers that ran it
  /** The worst failure of a container that is alive (SyncTagTask::data_rc_),
   *  0 if none: rc_ may name a lost node only. */
  clio::run::u32 data_rc_ = 0;
  /** Youngest peer death any of them knows, as an age; ~0: none. */
  clio::run::u64 liveness_age_ns_ = ~0ull;
};

/** What to do with one unlinked inode after a commit round. */
enum class PurgeVerdict {
  kPurge,  ///< its names are durably gone
  kRetry,  ///< a live container could not commit: wait for a round that does
  kProbe,  ///< a node was lost: ask the names' homes before deciding
};

/**
 * Whether a commit round failed on a container that is alive. One lost node
 * must not hide it: a broadcast reports a single return code, so the worst
 * failure of the others decides.
 * @param c the round
 */
inline bool PurgeCommitFailed(const PurgeCommit &c) {
  return !c.ran_ || c.data_rc_ != 0 || c.containers_ == 0 ||
         (c.rc_ != 0 && !clio::cte::core::IsNodeLostRc(c.rc_));
}

/**
 * Decide about one inode after a commit round.
 * @param c the round, sent after the names were known to be gone
 * @param checked_ms when they were removed, or a probe last found them gone
 *        (steady ms)
 * @param confirm true when that was before a restart, so proves nothing
 * @param now_ms when the round's reply was received (steady ms)
 * @param margin_ms PurgeDeathMarginMs
 */
inline PurgeVerdict JudgePurge(const PurgeCommit &c, clio::run::u64 checked_ms,
                               bool confirm, clio::run::u64 now_ms,
                               clio::run::u64 margin_ms) {
  if (PurgeCommitFailed(c)) return PurgeVerdict::kRetry;
  if (confirm || c.rc_ != 0) return PurgeVerdict::kProbe;
  if (c.liveness_age_ns_ == ~0ull) return PurgeVerdict::kPurge;
  // Subtraction-free: the death may predate this node's steady epoch.
  const clio::run::u64 age_ms = c.liveness_age_ns_ / 1000000;
  return now_ms + margin_ms >= checked_ms + age_ms
             ? PurgeVerdict::kProbe
             : PurgeVerdict::kPurge;
}

/** Exponential retry delay, 20 ms to 2 s. Not thread safe. */
class PurgeBackoff {
 public:
  /** @return true when an attempt is due at `now_ms` */
  bool Due(clio::run::u64 now_ms) const { return now_ms >= next_ms_; }
  /**
   * Note a failed attempt.
   * @return true for the first failure of a streak (log that one)
   */
  bool Fail(clio::run::u64 now_ms) {
    const bool first = delay_ms_ == 0;
    delay_ms_ = first ? 20 : std::min<clio::run::u64>(delay_ms_ * 2, 2000);
    next_ms_ = now_ms + delay_ms_;
    return first;
  }
  /** Note a successful attempt. @return true if it ended a streak */
  bool Succeed() {
    const bool ended = delay_ms_ != 0;
    delay_ms_ = next_ms_ = 0;
    return ended;
  }

 private:
  clio::run::u64 delay_ms_ = 0;
  clio::run::u64 next_ms_ = 0;
};

/** One inode of the orphan record. */
struct OrphanNames {
  clio::run::u64 id_ = 0;        ///< packed inode id
  std::vector<GoneName> names_;  ///< its removed names (empty: unknown)
};

/**
 * Encode the orphan record: [n][id]*n as earlier builds wrote and read it,
 * then the names of each ([count]([dir][leaf])*count)*n.
 * @param v the orphans
 * @param out receives the record
 */
inline void EncodeOrphans(const std::vector<OrphanNames> &v,
                          std::string *out) {
  out->clear();
  FsEnc e(out);
  e.U32(static_cast<clio::run::u32>(v.size()));
  for (const OrphanNames &o : v) e.U64(o.id_);
  for (const OrphanNames &o : v) {
    e.U32(static_cast<clio::run::u32>(o.names_.size()));
    for (const GoneName &n : o.names_) {
      e.U64(n.dir_);
      e.Str(n.leaf_);
    }
  }
}

/**
 * Decode an orphan record. The blob is overwritten in place, so bytes of a
 * longer earlier record may follow it.
 * @param rec the record
 * @param out receives the orphans; one whose names cannot be read (an
 *        earlier build's record) has none
 */
inline void DecodeOrphans(const std::string &rec,
                          std::vector<OrphanNames> *out) {
  out->clear();
  FsDec d(rec.data(), rec.size());
  clio::run::u32 n = 0;
  if (!d.U32(&n)) return;
  for (clio::run::u32 i = 0; i < n; ++i) {
    OrphanNames o;
    if (!d.U64(&o.id_)) return;
    out->push_back(std::move(o));
  }
  for (OrphanNames &o : *out) {
    clio::run::u32 count = 0;
    if (!d.U32(&count)) return;
    std::vector<GoneName> names;
    for (clio::run::u32 i = 0; i < count; ++i) {
      GoneName g;
      if (!d.U64(&g.dir_) || !d.Str(&g.leaf_)) return;
      names.push_back(std::move(g));
    }
    o.names_ = std::move(names);
  }
}

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_PURGE_H_
