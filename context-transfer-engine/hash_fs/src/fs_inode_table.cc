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
 * Inode-table blocks: homes, caches and the push protocol (see fs_inode_table.h
 * for the layout).
 *
 * The CTE stores every block; clio-fs caches them. Each block has one HOME
 * (the container owning its CTE blob) that applies every change, writes the
 * blob and pushes the change to each HOLDER (a container that fetched the
 * block) before it acknowledges the change. Holders therefore answer
 * lookups, stats and listings from memory, with no CTE access, and never
 * see a change later than the caller that made it.
 *
 * - Group commit: changes that arrive while a commit is in flight are
 *   written and pushed together by the next one, so a burst of creates in
 *   one directory costs a few blob writes and pushes, not one each.
 * - Liveness: a home waits only for holders whose nodes are alive; a node
 *   that dies is dropped from every holder set, and a restarted node starts
 *   with an empty cache.
 * - Failover: a block's home is the CTE's placement of its blob, including
 *   the successor that serves a dead owner's blobs. A cached copy remembers
 *   its home and is refetched when that changes.
 */
#include <cerrno>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>
#include <clio_runtime/evlat.h>

namespace clio::cte::hash_fs {

namespace ev = clio::run::evlat;

namespace {

/** Wall-clock nanoseconds (the timestamps stat reports). */
inline clio::run::u64 NowNs() { return clio::cte::core::GetWallTimeNs(); }

/** Wait between checks while another task commits the same block (us). */
constexpr double kCommitPollUs = 10.0;
/** Wait between checks while another task loads the same block (us). */
constexpr double kLoadPollUs = 20.0;
/**
 * Most directory entries one block-loading subtask covers when a directory
 * scan fans out. A level of the split tree whose blocks could hold more than
 * this many entries is loaded by concurrent subtasks, each covering at most
 * this many (see Runtime::ScanBlocksPerTask).
 */
constexpr clio::run::u64 kScanTaskEntries = 8192;
/** Version jump when a home loads a block from its blob: more changes
 *  than one incarnation of a home can make to one block. */
constexpr clio::run::u64 kIncarnationStride = 1ull << 32;
/** A block load, wait or commit slower than this is reported (seconds). */
constexpr double kSlowBlockOpS = 10.0;
/** How long a load keeps asking a block home that did not answer, waiting
 *  for failover to name its stand-in (s): node death is declared within
 *  ~10 s. Past it the load fails EIO. */
constexpr int kHomeFailoverWaitS = 15;
/** Pause between those attempts (us). */
constexpr double kHomeFailoverPollUs = 250000.0;

/** Encode a list of block indices. */
std::string EncIndices(const std::vector<clio::run::u32> &v) {
  std::string out;
  FsEnc e(&out);
  e.U32(static_cast<clio::run::u32>(v.size()));
  for (clio::run::u32 k : v) e.U32(k);
  return out;
}

/** Decode a list of block indices. */
std::vector<clio::run::u32> DecIndices(const std::string &s) {
  std::vector<clio::run::u32> out;
  FsDec d(s.data(), s.size());
  clio::run::u32 n = 0, k = 0;
  if (!d.U32(&n)) return out;
  for (clio::run::u32 i = 0; i < n && d.U32(&k); ++i) out.push_back(k);
  return out;
}

/** Context for writing a clio-fs metadata blob. */
clio::cte::core::Context MetaCtx(bool volatile_only) {
  clio::cte::core::Context ctx;
  // Storing the record is not a change to any file (no ctime bump), and it
  // belongs on a tier that survives a restart when there is one.
  ctx.op_flags_ |= clio::cte::core::Context::kMetaBlob;
  ctx.min_persistence_level_ = volatile_only ? 0 : 1;
  return ctx;
}

}  // namespace

// ===========================================================================
// Homes and blob I/O
// ===========================================================================

clio::run::u32 Runtime::NaturalBlockOwner(clio::run::u64 dir,
                                          clio::run::u32 k) {
  const clio::run::u32 n = NumContainers();
  if (n <= 1) return 0;
  return clio::cte::core::BlobHash(FsUnpack(dir), TableBlockName(k)) % n;
}

clio::run::u32 Runtime::BlockHome(clio::run::u64 dir, clio::run::u32 k) {
  const clio::run::u32 n = NumContainers();
  if (n <= 1) return 0;
  const clio::run::u32 owner =
      clio::cte::core::BlobHash(FsUnpack(dir), TableBlockName(k)) % n;
  return clio::cte::core::FailoverContainer(pool_id_, owner);
}

static bool TraceDirBlock();

clio::run::TaskResume Runtime::ReadBlockBlob(clio::run::u64 dir,
                                             clio::run::u32 k, InodeTableBlock *out,
                                             int &rc, BlockLogInfo *log) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  auto *ipc = CLIO_IPC;
  const clio::run::u64 epoch = ipc->GetMembershipEpoch();
  CLIO_CO_AWAIT(ReadBlockCte(dir, k, out, rc, log));
  // issue #1322: a stand-in may have changed the block while this home was
  // away, and the CTE copy holds those changes only once the replication
  // hand-back has delivered them. Until the stand-in window closes, ask the
  // stand-in directly and take the newer copy. Answering ENOENT instead made
  // the home recreate the block empty and lose every entry. A stand-in asks
  // too: with several nodes down, another one may have served before it. And
  // "/" is not created anew while another node may have it (a home that lost
  // its store). EHOSTDOWN stays: the CTE has looked at the owner's copies on
  // the nodes that are up, and what another node has from an earlier outage
  // may lack names that the copy on the node that is down has.
  const bool root_missing =
      rc == ENOENT && k == 0 && dir == FsPack(FsRootId());
  const bool root_lost = root_missing && NumContainers() > 1 &&
                         NaturalBlockOwner(dir, k) == container_id_;
  if (root_lost && !AllNodesUp()) {
    // The same if this home does not know that it lost its store: it always
    // had this table, unless the volume is new (#1745).
    rc = EHOSTDOWN;
    CLIO_CO_RETURN;
  }
  if ((rc == 0 || rc == ENOENT) && NumContainers() > 1 &&
      BlockHome(dir, k) == container_id_ &&
      (NaturalBlockOwner(dir, k) != container_id_ ||
       SteadyMs() < standin_until_ms_.load(std::memory_order_acquire) ||
       root_missing)) {
    auto si_copy = std::make_shared<InodeTableBlock>();
    int si_rc = 0;
    CLIO_CO_AWAIT(ReadBlockStandIn(dir, k, si_copy.get(), si_rc));
    if (root_lost &&
        (!AllNodesUp() || epoch != ipc->GetMembershipEpoch())) {
      // One that went down meanwhile was left out, even if it is back: the
      // copy found may be older than the one it has.
      rc = EHOSTDOWN;
    } else if (si_rc == 0 &&
               (rc == ENOENT || si_copy->version_ > out->version_)) {
      HLOG(kWarning, "filesystem: block {}/{} took the stand-in's copy "
           "(version {}; CTE rc {})", dir, k, si_copy->version_, rc);
      *out = std::move(*si_copy);
      rc = 0;
      if (log != nullptr) *log = BlockLogInfo();  // the blob is not this copy
    } else if (si_rc == EIO) {
      // Our copy may lack names: not served, and not written over. A missing
      // "/" is looked for again.
      rc = root_missing ? EHOSTDOWN : EIO;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReadOwnBlockCopy(clio::run::u64 dir,
                                                clio::run::u32 k,
                                                std::string *image, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = EIO;
  bool ready = false;
  CLIO_CO_AWAIT(AwaitCteReady(ready));
  if (!ready) CLIO_CO_RETURN;
  {
    if (cut_off_.Get(pool_id_)) CLIO_CO_RETURN;  // it may be an old one
    const auto q = clio::run::PoolQuery::DirectId(
        static_cast<clio::run::ContainerId>(container_id_));
    const clio::cte::core::TagId tag = FsUnpack(dir);
    auto sz = meta_.AsyncGetBlobSize(tag, TableBlockName(k), q);
    CLIO_CO_AWAIT(sz);
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] own copy {}/{} on container {}: size rc {} "
           "size {}", dir, k, container_id_, sz->GetReturnCode(), sz->size_);
    }
    // "Its owner is down" is what a container without a copy answers then, but
    // also one with a copy that most nodes don't reach any more.
    if (sz->GetReturnCode() == clio::cte::core::kBlobOwnerDownRc &&
        cut_off_.Get(pool_id_)) {
      CLIO_CO_RETURN;
    }
    if (sz->GetReturnCode() == kCteBlobNotFoundRc ||
        sz->GetReturnCode() == clio::cte::core::kBlobOwnerDownRc ||
        // Its owner without one, which can't say if there is one elsewhere.
        sz->GetReturnCode() == clio::cte::core::kDataAwayRc ||
        (sz->GetReturnCode() == 0 && sz->size_ == 0)) {
      rc = ENOENT;
      CLIO_CO_RETURN;
    }
    if (sz->GetReturnCode() != 0) CLIO_CO_RETURN;
    std::string bytes(sz->size_, '\0');
    auto g = meta_.AsyncGetBlob(tag, TableBlockName(k), 0, bytes.size(), 0u,
                                bytes.data(), q);
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) CLIO_CO_RETURN;
    InodeTableBlock blk;
    if (DecodeBlockLog(bytes.data(), bytes.size(), &blk, nullptr) &&
        blk.dir_ == dir && blk.index_ == k) {
      *image = EncodeTableBlock(blk, false);
      rc = 0;
    } else {
      // An unusable copy is no copy: another container has a whole one.
      HLOG(kError, "filesystem: inode-table block {}/{}: the copy on "
           "container {} is unreadable ({} bytes); it is left out of the "
           "search for the newest one", dir, k, container_id_, bytes.size());
      rc = ENOENT;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AskBlockCopies(
    clio::run::u64 dir, clio::run::u32 k, std::vector<clio::run::u32> *peers,
    InodeTableBlock *out, int &rc) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 t0 = SteadyMs();
  FsReq fr;
  fr.dir_id_ = dir;
  fr.block_ = k;
  std::vector<clio::run::Future<ShardOpTask>> asked;
  std::vector<clio::run::u64> until;
  for (clio::run::u32 c : *peers) {
    until.push_back(PeerDeadlineMs(c, kPeerAnswerWaitMs));
    asked.push_back(SendShard(c, kTableStandInFetch, fr));
  }
  std::vector<clio::run::u32> silent;
  for (size_t i = 0; i < asked.size(); ++i) {
    const clio::run::u32 c = (*peers)[i];
    CLIO_CO_AWAIT(AwaitPeer([&asked, i] { return asked[i].IsComplete(); }, c,
                            until[i]));
    if (!asked[i].IsComplete()) {
      ParkPush(std::move(asked[i]));
      NotePeerAnswer(c, t0, false);
      silent.push_back(c);
      continue;
    }
    CLIO_CO_AWAIT(asked[i]);
    FsResp resp;
    auto copy = std::make_shared<InodeTableBlock>();
    int crc = EIO;
    if (ReadShardResp(asked[i], &resp)) {
      if (resp.rc_ == ENOENT) {
        crc = ENOENT;
      } else if (resp.rc_ == 0 &&
                 DecodeTableBlock(resp.str_.data(), resp.str_.size(),
                                  copy.get()) &&
                 copy->dir_ == dir && copy->index_ == k) {
        crc = 0;
      }
    }
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] stand-in fetch {}/{} on container {} -> "
           "{}: rc {} version {}", dir, k, container_id_, c, crc,
           crc == 0 ? copy->version_ : 0);
    }
    NotePeerAnswer(c, t0, crc != EIO);
    if (crc == EIO) silent.push_back(c);
    if (crc == 0 && (rc != 0 || copy->version_ > out->version_)) {
      *out = std::move(*copy);
      rc = 0;
    }
  }
  peers->swap(silent);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReadBlockStandIn(clio::run::u64 dir,
                                                clio::run::u32 k,
                                                InodeTableBlock *out,
                                                int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = ENOENT;
  {
    bool ready = false;
    CLIO_CO_AWAIT(AwaitCteReady(ready));
    if (!ready) {
      rc = EIO;
      CLIO_CO_RETURN;
    }
  }
  std::vector<clio::run::u32> peers = OtherContainers();
  for (;;) {
    DropDeadContainers(&peers);
    if (peers.empty()) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(AskBlockCopies(dir, k, &peers, out, rc));
    DropDeadContainers(&peers);
    if (peers.empty()) CLIO_CO_RETURN;
    if (!MayAskAgain(peers, kPeerAnswerWaitMs)) break;
    CLIO_CO_AWAIT(clio::run::yield(kPeerAskAgainUs));
  }
  rc = EIO;
  HLOG(kError, "filesystem: inode-table block {}/{}: container {} ({} in all) "
       "is up but does not say whether it holds a newer copy", dir, k,
       peers.front(), peers.size());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::BlockIdleLocked(const TableBlockSlot &s) {
  return !s.committing_ && !s.splitting_ && !s.persist_dirty_ &&
         !s.blob_image_due_ && s.unpushed_.empty();
}

bool Runtime::StaleStandInBlockLocked(const TableBlockKey &key,
                                      TableBlockSlot *s) {
  const clio::run::u64 loss = PeerLossStamp();
  if (s->peer_loss_ == loss) return false;
  if (NaturalBlockOwner(key.dir_, key.index_) == container_id_) {
    s->peer_loss_ = loss;  // its own: only a rejoin notice voids it
    return false;
  }
  return BlockIdleLocked(*s);
}

int Runtime::BlockReadErrno(clio::run::u64 dir, clio::run::u32 k,
                            clio::run::u32 cte_rc) {
  return BlobReadErrno(NaturalBlockOwner(dir, k), cte_rc);
}

int Runtime::BlobReadErrno(clio::run::u32 owner, clio::run::u32 cte_rc) {
  if (cte_rc != clio::cte::core::kBlobOwnerDownRc) return ReadErrno(cte_rc);
  auto *ipc = CLIO_IPC;
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::u64 node = pm->GetContainerNodeId(pool_id_, owner);
  // EIO is asked again. That may help while the owner is up or about to be,
  // and also shortly after it went down: its stand-in answers the same until
  // it has noticed that too, though it holds the copy (#1280).
  if (ipc->DeadForSec(node) < kHomeFailoverWaitS || ipc->ComingBack(node)) {
    return EIO;
  }
  return EHOSTDOWN;
}

clio::run::TaskResume Runtime::ReadBlockCte(clio::run::u64 dir,
                                            clio::run::u32 k,
                                            InodeTableBlock *out, int &rc,
                                            BlockLogInfo *log) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  bool ready = false;
  CLIO_CO_AWAIT(AwaitCteReady(ready));
  if (!ready) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  const clio::cte::core::TagId tag = FsUnpack(dir);
  const int before = MissingRecordErrno(0);
  auto sz = meta_.AsyncGetBlobSize(tag, TableBlockName(k));
  CLIO_CO_AWAIT(sz);
  // Only "no such blob" means the block does not exist. Any other failure
  // (a lost node, a timeout, an unroutable request) must not read as an
  // empty directory: a create would then write a fresh block over the real
  // one.
  if (sz->GetReturnCode() != 0 && sz->GetReturnCode() != kCteBlobNotFoundRc) {
    rc = BlockReadErrno(dir, k, sz->GetReturnCode());
    CLIO_CO_RETURN;
  }
  if (sz->GetReturnCode() != 0 || sz->size_ == 0) {
    rc = MissingRecordErrno(before);
    CLIO_CO_RETURN;
  }
  std::string bytes(sz->size_, '\0');
  auto g = meta_.AsyncGetBlob(tag, TableBlockName(k), 0, bytes.size(), 0u,
                              bytes.data());
  CLIO_CO_AWAIT(g);
  if (g->GetReturnCode() != 0) {
    // Deleted between the two calls (an rmdir dropped it): it is gone.
    auto again = meta_.AsyncGetBlobSize(tag, TableBlockName(k));
    CLIO_CO_AWAIT(again);
    if (again->GetReturnCode() == kCteBlobNotFoundRc ||
        (again->GetReturnCode() == 0 && again->size_ == 0)) {
      rc = MissingRecordErrno(before);
      CLIO_CO_RETURN;
    }
    // The owner may have gone down between the calls: either may say so.
    const clio::run::u32 again_rc = again->GetReturnCode();
    rc = BlockReadErrno(dir, k, again_rc == clio::cte::core::kBlobOwnerDownRc
                                    ? again_rc : g->GetReturnCode());
    if (rc == EHOSTDOWN) CLIO_CO_RETURN;
  }
  // The blob is an image frame, possibly followed by delta frames (see
  // fs_block_log.h); a bare image from an earlier clio-fs is read as before.
  BlockLogInfo scan;
  if (g->GetReturnCode() != 0 ||
      !DecodeBlockLog(bytes.data(), bytes.size(), out, &scan) ||
      out->dir_ != dir || out->index_ != k) {
    if (g->GetReturnCode() == 0 && IsOldDirBlock(bytes.data(), bytes.size())) {
      HLOG(kError, "filesystem: directory {} was written by an older clio-fs "
           "(directory format CDB1); this volume must be recreated", dir);
    } else {
      HLOG(kError, "filesystem: inode-table block {}/{} unreadable", dir, k);
    }
    rc = EIO;
  } else if (log != nullptr) {
    *log = scan;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteBlockBlob(clio::run::u64 dir,
                                              clio::run::u32 k,
                                              BlockBlobWrite &blob, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  while (!dir_ready_.load(std::memory_order_acquire)) {
    CLIO_CO_AWAIT(clio::run::yield(1000.0));
  }
  CLIO_CO_AWAIT(PutBlockCte(dir, k, blob, rc));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PutBlockCte(clio::run::u64 dir,
                                           clio::run::u32 k,
                                           BlockBlobWrite &blob, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  bool ready = false;
  CLIO_CO_AWAIT(AwaitCteReady(ready));
  if (!ready) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  const clio::cte::core::TagId tag = FsUnpack(dir);
  // An image replaces the blob, so a log that shrank leaves no stale bytes.
  // A frame is appended at the blob's current end, which must be where this
  // home left the log (checked below). Images used to be padded to a power of
  // two (>= 4 KiB) so a blob rewritten slightly larger each commit did not
  // gain a small extent per write. That padding is gone: frames must be
  // contiguous, and the compaction threshold (dir_log_compact_bytes) now
  // bounds how many extents a log accumulates between images.
  clio::run::u32 flags = blob.append_ ? clio::cte::core::kCtePutAppend
                                      : clio::cte::core::kCtePutReplace;
  // A delete must work on a full store (#1684). Its image can be larger than
  // the old one: creates that failed left rows in memory.
  if (!blob.append_) flags |= blob.reserve_flags_;
  // The level THIS put asked for decides whether it retries. Reading
  // inode_volatile_only_ again after the await let another task's
  // successful fallback (which sets it) cancel this task's retry: its
  // refused non-volatile put then surfaced as a failed mkdir/create (rc 12;
  // IO500 mdtest at 64 and 256 nodes).
  const bool asked_volatile = inode_volatile_only_;
  auto p = meta_.AsyncPutBlob(tag, TableBlockName(k), 0, blob.bytes_.size(),
                              blob.bytes_.data(), -1.0f,
                              MetaCtx(asked_volatile), flags,
                              clio::run::PoolQuery::Dynamic());
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() != 0 && !asked_volatile && !persistent_volume_) {
    // A volume configured volatile: keep it in RAM (lost on restart, as the
    // whole namespace is). Not on a persistent volume (a namespace log or a
    // metadata pool of its own): a block acknowledged from RAM is lost on
    // restart and no fsync covers it, so the change fails ENOSPC there, as
    // on ext4 (#1622).
    p = meta_.AsyncPutBlob(tag, TableBlockName(k), 0, blob.bytes_.size(),
                           blob.bytes_.data(), -1.0f, MetaCtx(true), flags,
                           clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() == 0) {
      HLOG(kWarning, "filesystem: no non-volatile CTE tier accepts metadata; "
           "directories do not survive a restart");
      inode_volatile_only_ = true;
    }
  }
  if (p->GetReturnCode() == 0 && blob.append_ &&
      p->offset_ != blob.expect_end_) {
    // Someone else wrote to the blob since this home last did: the frame is
    // at the wrong place, so the commit fails and the next one writes an image.
    HLOG(kError, "filesystem: inode-table block {}/{} log append landed at {} "
         "but this home left it at {}", dir, k, p->offset_, blob.expect_end_);
    rc = EIO;
    CLIO_CO_RETURN;
  }
  if (p->GetReturnCode() != 0) {
    HLOG(kError, "filesystem: writing inode-table block {}/{} failed (rc {})",
         dir, k, p->GetReturnCode());
    // A full store is ENOSPC, so a create or mkdir on a full filesystem says
    // so (as on ext4); anything else is an I/O error.
    const clio::run::u32 prc = p->GetReturnCode();
    rc = clio::cte::core::PutRcIsNoSpace(prc) ? ENOSPC : EIO;
    // 11 to 13: the allocation failed, before any byte was written. The other
    // no-space codes come from a device or a replica, after some were.
    blob.refused_ = prc >= 11 && prc <= clio::cte::core::kPutNoSpaceRc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Loading and caching
// ===========================================================================

void Runtime::DropBlocksIfHeldDead() {
  if (NumContainers() <= 1) return;
  const clio::run::u64 hd = CLIO_IPC->HeldDeadSeq();
  clio::run::u64 seen = seen_held_dead_seq_.load(std::memory_order_acquire);
  if (hd != seen && seen_held_dead_seq_.compare_exchange_strong(seen, hd)) {
    DropHomeBlocksAfterFailover();
  }
}

clio::run::TaskResume Runtime::RenewExpiredBlock(
    TableBlockKey key, clio::run::u32 home,
    std::shared_ptr<TableBlockSlot> expired, bool may_wait, bool *again,
    int &rc) {
  CLIO_TASK_BODY_BEGIN
  *again = false;
  // Ask the home before serving it again: a change it could not push
  // here (a partition) must not be answered from the old copy.
  CLIO_CO_AWAIT(RevalidateBlock(expired, key.dir_, key.index_, home, rc));
  if (rc == 0) CLIO_CO_RETURN;
  if (rc != kFsRedirect) {
    // Unreachable: never serve the old copy. But a home that just died
    // is not yet declared dead (~10 s); wait for failover to name its
    // stand-in, which serves the block from its replicated CTE copy
    // (#1263), rather than fail a lookup the cluster can answer.
    if (may_wait && !clio::cte::core::Unreachable(pool_id_, home)) {
      rc = 0;
      *again = true;
      CLIO_CO_AWAIT(clio::run::yield(kHomeFailoverPollUs));
    }
    CLIO_CO_RETURN;
  }
  rc = 0;
  *again = true;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(key);
    if (it != blocks_.end() && it->second == expired &&
        !expired->committing_) {
      blocks_.erase(it);  // the home moved: load it from the new one
      BumpDirGenGlobal();
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

Runtime::BlockClaim Runtime::ClaimBlockLoad(
    const TableBlockKey &key, clio::run::u32 home,
    std::shared_ptr<TableBlockSlot> *out) {
  const bool mine = home == container_id_;
  BlockClaim c;
  std::lock_guard<std::mutex> g(ns_mu_);
  auto it = blocks_.find(key);
  if (it != blocks_.end()) {
    TableBlockSlot &s = *it->second;
    const bool stale = mine && s.home_ && StaleStandInBlockLocked(key, &s);
    if (s.home_ == mine && (mine || s.home_id_ == home) && !stale) {
      *out = it->second;
      return c;
    }
    // Its home moved (failover or return): this copy is not current.
    if (s.committing_ || stale || (s.home_ && !s.unpushed_.empty())) {
      // (stale: in use, see FindCachedBlock; unpushed: changed, and its
      // commit is about to start: that must finish first)
      c.busy_ = c.commit_ = true;
      c.stale_ = stale;
      return c;
    }
    if (s.home_ && !mine) {
      // We stood in for the home that is back now: keep our newer
      // image until it fetches it (#1322).
      handback_[key] = {EncodeTableBlock(s.blk_, false), SteadyMs()};
      KeepLeases(&left_block_leases_, key, s.holder_lease_ms_);
    }
    blocks_.erase(it);
    BumpDirGenGlobal();
  }
  auto lit = loading_.find(key);
  c.busy_ = lit != loading_.end();
  if (c.busy_) {
    c.stage_ = lit->second;
  } else {
    loading_.emplace(key, mine ? "home load" : "fetch from home");
  }
  return c;
}

clio::run::TaskResume Runtime::ReadClaimedBlock(
    TableBlockKey key, clio::run::u32 home,
    std::shared_ptr<TableBlockSlot> slot, int &rc) {
  CLIO_TASK_BODY_BEGIN
  const bool mine = home == container_id_;
  const auto t0 = std::chrono::steady_clock::now();
  if (mine) {
    CLIO_CO_AWAIT(LoadHomeBlock(key.dir_, key.index_, slot, rc));
  } else {
    CLIO_CO_AWAIT(FetchBlock(key.dir_, key.index_, home, slot, rc));
  }
  {
    const double took = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    if (took > kSlowBlockOpS) {
      HLOG(kWarning, "filesystem: loading inode-table block {}/{} from {} "
           "took {} ms (rc {})", key.dir_, key.index_,
           mine ? "its blob" : "its home",
           static_cast<clio::run::u64>(took * 1000.0), rc);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/**
 * Say why a directory block could not be loaded: the caller sees only EIO.
 * @param why the step that gave up
 * @param key the block
 * @param home the container it was asked of
 * @param rc the step's code
 * @param t0 when the load began
 */
template <typename KeyT>  // Runtime::TableBlockKey, which is private
void LogLoadBlockEio(const char *why, const KeyT &key,
                     clio::run::u32 home, int rc,
                     std::chrono::steady_clock::time_point t0) {
  HLOG_EVERY_N(kError, 32, "filesystem: loading inode-table block {}/{} of "
               "container {} fails: {} (rc {}, after {} ms)", key.dir_,
               key.index_, home, why, rc,
               std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0).count());
}
}  // namespace

clio::run::TaskResume Runtime::LoadBlock(clio::run::u64 dir, clio::run::u32 k,
                                         std::shared_ptr<TableBlockSlot> &out,
                                         int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  out.reset();
  auto wait_t0 = std::chrono::steady_clock::now();
  HomeMovedWait moved;
  double next_report_s = kSlowBlockOpS;
  int moves = 0;  // times the home moved while it was asked
  DropBlocksIfHeldDead();
  for (int attempt = 0;; ++attempt) {
    const TableBlockKey key{dir, k};
    const clio::run::u32 home = BlockHome(dir, k);
    const bool mine = home == container_id_;
    if (mine && NumContainers() > 1 &&
        clio::cte::core::InMinority(pool_id_)) {
      // Split brain, home side: this node sees most of the pool dead, so it
      // is (probably) the one cut off, and the majority has a stand-in
      // serving -- and changing -- this block. Answering from our copy
      // reported a file created over there as ENOENT. Fail instead.
      rc = EIO;
      LogLoadBlockEio("this node is in the minority", key, home, rc, wait_t0);
      CLIO_CO_RETURN;
    }
    std::shared_ptr<TableBlockSlot> expired;  // a copy whose lease ran out
    if (FindCachedBlock(key, home, &out, &expired)) CLIO_CO_RETURN;
    if (expired != nullptr) {
      const bool may_wait = std::chrono::steady_clock::now() - wait_t0 <
                            std::chrono::seconds(kHomeFailoverWaitS);
      bool again = false;
      CLIO_CO_AWAIT(RenewExpiredBlock(key, home, expired, may_wait, &again, rc));
      if (!again) {
        if (rc == 0) out = expired;
        if (rc == EIO) {
          LogLoadBlockEio("the lease was not renewed", key, home, rc, wait_t0);
        }
        CLIO_CO_RETURN;
      }
      continue;
    }
    const BlockClaim claim = ClaimBlockLoad(key, home, &out);
    if (out != nullptr) CLIO_CO_RETURN;  // revalidated by another task
    if (claim.busy_) {
      const double waited = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - wait_t0).count();
      if (waited > next_report_s) {
        HLOG(kWarning, "filesystem: waiting {} ms for inode-table block "
             "{}/{} (home {}, mine {}): {}{}",
             static_cast<clio::run::u64>(waited * 1000.0), dir, k, home, mine,
             claim.commit_ ? "a moved copy is still committing"
                           : "another task is loading it, at: ",
             claim.commit_ ? "" : claim.stage_);
        next_report_s += kSlowBlockOpS;
      }
      if (claim.stale_ && waited * 1000.0 > kPeerAnswerWaitMs) {
        rc = EIO;  // whoever holds it does not let go: fail, do not hang
        LogLoadBlockEio("an old copy stayed in use", key, home, rc, wait_t0);
        CLIO_CO_RETURN;
      }
      CLIO_CO_AWAIT(clio::run::yield(kLoadPollUs));
      continue;
    }
    auto slot = std::make_shared<TableBlockSlot>();
    int lrc = 0;
    CLIO_CO_AWAIT(ReadClaimedBlock(key, home, slot, lrc));
    InstallLoadedBlock(key, slot, lrc, &out);
    if (lrc == 0 && out == nullptr) continue;  // outdated on arrival: again
    if (lrc == kFsRedirect && moved.AskAgain("directory", dir)) {
      // The home and this node disagree about membership: each node notices
      // a returned one by its own probe, seconds apart (#1683).
      CLIO_CO_AWAIT(clio::run::yield(attempt < 50 ? 1000.0
                                                  : kHomeMovedPollUs));
      continue;
    }
    if ((lrc == EIO || (mine && lrc == EHOSTDOWN)) &&
        BlockHome(dir, k) != home && ++moves <= 3) {
      // The home died while it was asked, and failover has since moved the
      // block to its successor, which holds its replica: ask there instead
      // of failing a lookup the cluster can still answer. Or this node stood
      // in for the home and lost that right while it read the block, since
      // other nodes hear the home again: ask the home (#1839). That one gets
      // the whole wait: what the last one used up says nothing about it.
      wait_t0 = std::chrono::steady_clock::now();
      next_report_s = kSlowBlockOpS;
      continue;
    }
    if (!mine && lrc == EIO &&
        !clio::cte::core::Unreachable(pool_id_, home) &&
        std::chrono::steady_clock::now() - wait_t0 <
            std::chrono::seconds(kHomeFailoverWaitS)) {
      // The home did not answer but is not yet declared dead (~10 s): wait
      // for failover to move the block rather than fail now (#1263). Once it
      // is, and nobody may stand in for it, there is nothing to wait for.
      CLIO_CO_AWAIT(clio::run::yield(kHomeFailoverPollUs));
      continue;
    }
    rc = lrc == kFsRedirect ? EIO : lrc;
    if (rc == EIO) {
      LogLoadBlockEio(clio::cte::core::Unreachable(pool_id_, home)
                          ? "its home is out of reach"
                          : "its home refused or did not answer",
                      key, home, lrc, wait_t0);
    }
    if (rc == 0 && slot->home_ &&
        (slot->persist_dirty_ || slot->holders_unknown_)) {
      int wrc = 0;
      CLIO_CO_AWAIT(CommitBlock(slot, slot->blk_.version_, wrc));
    }
    CLIO_CO_RETURN;
  }
  CLIO_TASK_BODY_END
}

void Runtime::DropHomeBlocksAfterFailover() {
  // Rejoin notice (decision stale_home_dir): a peer held this node dead,
  // so a stand-in may have served and changed blocks homed here (a one-way
  // partition never restarts this node, and a home trusts its copy with no
  // lease: a file created over there stayed invisible here forever). Drop
  // every CLEAN home block; the next use reloads it exactly as a restart
  // does -- the handed-back CTE copy or the stand-in's, newest wins --
  // and resyncs its holders. Blocks with unwritten changes or work in
  // flight are kept: dropping them would lose acknowledged changes.
  standin_until_ms_.store(SteadyMs() + 600000, std::memory_order_release);
  // Evicted items reload as after a restart too.
  DistrustEvictMarks();
  size_t dropped = 0, kept = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    for (auto it = blocks_.begin(); it != blocks_.end();) {
      const TableBlockSlot &s = *it->second;
      if (!s.home_) {
        ++it;
        continue;
      }
      if (!BlockIdleLocked(s)) {
        ++kept;
        ++it;
        continue;
      }
      KeepLeases(&left_block_leases_, it->first, s.holder_lease_ms_);
      it = blocks_.erase(it);
      BumpDirGenGlobal();
      ++dropped;
    }
  }
  size_t ino_kept = 0;
  const size_t ino_dropped = DropCleanInodes(&ino_kept);
  HLOG(kWarning, "filesystem: a peer held this node dead (rejoin notice); "
       "dropped {} home directory block(s) and {} inode(s) to reload them, "
       "kept {} block(s) and {} inode(s) with changes in flight or open",
       dropped, ino_dropped, kept, ino_kept);
}

size_t Runtime::DropCleanInodes(size_t *kept) {
  // A stand-in served the inodes homed here and stored their records (a
  // chmod during a partition), while this copy kept the old mode forever
  // (clio_fs_suite partitioned_cache_not_stale on 3 nodes). The next use
  // reloads the record and takes a stand-in's newer one (LoadNewestRecord).
  const clio::run::u64 root = FsPack(FsRootId());
  size_t dropped = 0;
  std::lock_guard<std::mutex> g(meta_mu_);
  for (auto it = inodes_.begin(); it != inodes_.end();) {
    const InodeState &fi = *it->second;
    if (it->first == root || fi.open_count_ != 0 || fi.dirty_ ||
        it->second.use_count() != 1 || inode_dirty_.count(it->first) != 0) {
      // Stays (a handle, a change or an operation under way needs it: what
      // is changed in an inode no longer listed is lost), but takes over
      // what the stand-in changed before it is used again
      // (RefreshStandInInode).
      it->second->peer_loss_ = kUnverified;
      ++*kept;
      ++it;
      continue;
    }
    KeepLeases(&left_inode_leases_, it->first, fi.holder_lease_ms_);
    it = inodes_.erase(it);
    ++dropped;
  }
  return dropped;
}

void Runtime::WatchRejoinNotices(bool members_changed) {
  if (NumContainers() <= 1) return;
  const clio::run::u64 seq = CLIO_IPC->RejoinNoticeSeq();
  const bool notice = seq != seen_rejoin_seq_;
  seen_rejoin_seq_ = seq;
  // Any one peer is enough here, unlike for directory blocks: a reload takes
  // a stand-in's record only when that one changed it. The peer may still
  // count as dead on this side, and would not be asked: once more when that
  // changes.
  if (!notice && !(rejoin_recheck_ && members_changed)) return;
  rejoin_recheck_ = false;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    rejoin_recheck_ = rejoin_recheck_ ||
                      !clio::cte::core::ContainerNodeAlive(pool_id_, c);
  }
  DistrustEvictMarks();
  size_t kept = 0;
  const size_t dropped = DropCleanInodes(&kept);
  BumpDirGenGlobal();
  HLOG(kInfo, "filesystem: a peer held this node dead; {} inode(s) are "
       "loaded again when used, {} are open or being stored", dropped, kept);
}

bool Runtime::FindCachedBlock(const TableBlockKey &key, clio::run::u32 home,
                              std::shared_ptr<TableBlockSlot> *out,
                              std::shared_ptr<TableBlockSlot> *expired) {
  const bool mine = home == container_id_;
  std::lock_guard<std::mutex> g(ns_mu_);
  auto it = blocks_.find(key);
  if (it == blocks_.end()) return false;
  TableBlockSlot &s = *it->second;
  if (s.home_ != mine || (!mine && s.home_id_ != home)) return false;
  if (mine && StaleStandInBlockLocked(key, &s)) {
    // The caller loads it again. Not while an operation holds it: a change
    // made to a slot that is no longer listed would be lost.
    if (it->second.use_count() == 1) {
      KeepLeases(&left_block_leases_, key, s.holder_lease_ms_);
      blocks_.erase(it);
      BumpDirGenGlobal();
    }
    return false;
  }
  const clio::run::u64 now = SteadyMs();
  if (mine || now < s.lease_until_ms_) {
    if (mine) s.last_use_ms_ = now;  // the home cache's LRU
    if (!mine) s.used_since_renew_ = true;
    *out = it->second;
    return true;
  }
  *expired = it->second;
  return false;
}

void Runtime::DropGoneHolders(
    const std::vector<clio::run::u32> &gone,
    const std::map<clio::run::u32, clio::run::u64> &pushed,
    std::map<clio::run::u32, clio::run::u64> *holders,
    std::map<clio::run::u32, clio::run::u64> *leases) {
  const clio::run::u64 now = SteadyMs();
  for (clio::run::u32 h : gone) {
    // Only the registration this push went to: a holder that dropped its
    // copy and fetched again meanwhile stays registered.
    auto it = holders->find(h);
    auto pt = pushed.find(h);
    if (it == holders->end() || pt == pushed.end() ||
        it->second != pt->second) {
      continue;
    }
    holders->erase(it);
    auto lt = leases->find(h);
    if (lt != leases->end() && lt->second <= now) leases->erase(lt);
  }
}

void Runtime::InstallLoadedBlock(const TableBlockKey &key,
                                 std::shared_ptr<TableBlockSlot> slot, int lrc,
                                 std::shared_ptr<TableBlockSlot> *out) {
  std::lock_guard<std::mutex> g(ns_mu_);
  loading_.erase(key);
  auto ev = early_.find(key);
  bool current = true;
  if (lrc == 0 && ev != early_.end()) {
    // Pushes that arrived while the copy was in flight.
    for (const TableDelta &x : ev->second) {
      if (!slot->home_) {
        current = current && ApplyEarlyDelta(&slot->blk_, x);
      } else if (x.kind_ == TableDeltaKind::kOps &&
                 x.new_version_ > slot->blk_.version_) {
        ApplyTableOps(&slot->blk_, x);
      }
    }
  }
  if (lrc == 0 && current) {
    slot->last_use_ms_ = SteadyMs();
    blocks_[key] = slot;
    *out = slot;
    if (slot->home_) {
      evicted_blocks_.erase(key);
      TakeLeases(&left_block_leases_, key, &slot->holder_lease_ms_);
    }
  }
  if (ev != early_.end()) early_.erase(ev);
}

/** CLIO_TRACE_DIRBLOCK=1: log every home directory-block load and commit
 *  (version, row count), to find where acknowledged entries disappear. */
static bool TraceDirBlock() {
  static const bool on = [] {
    const char *e = std::getenv("CLIO_TRACE_DIRBLOCK");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

clio::run::TaskResume Runtime::LoadHomeBlock(clio::run::u64 dir,
                                             clio::run::u32 k,
                                             std::shared_ptr<TableBlockSlot> slot,
                                             int &lrc) {
  CLIO_TASK_BODY_BEGIN
  lrc = 0;
  const TableBlockKey key{dir, k};
  SetLoadStage(key, "home load: reading the block blob (GetBlobSize/GetBlob)");
  BlockLogInfo log;
  // From before the read: a peer lost during it makes the copy stale.
  slot->peer_loss_ = PeerLossStamp();
  CLIO_CO_AWAIT(TestHoldStandIn("load", NaturalBlockOwner(dir, k)));
  const clio::run::u64 hl_t0 = SteadyMs();
  CLIO_CO_AWAIT(ReadBlockBlob(dir, k, &slot->blk_, lrc, &log));
  if (SteadyMs() - hl_t0 >= 2000) {
    HLOG(kWarning, "filesystem: home load of block {}/{} spent {} ms reading "
         "it (rc {}, natural owner {}, home {})", dir, k, SteadyMs() - hl_t0,
         lrc, NaturalBlockOwner(dir, k), BlockHome(dir, k));
  }
  if (TraceDirBlock()) {
    HLOG(kWarning, "[DIRBLOCK] home load {}/{} on container {}: rc {} "
         "version {} rows {}", dir, k, container_id_, lrc,
         slot->blk_.version_, slot->blk_.rows_.size());
  }
  // A block this home evicted cleanly in this membership epoch, read back
  // at the version it left at, reloads as an ordinary load (no restart
  // steps below).
  bool evict_marked = false;
  const bool ordinary =
      lrc == 0 && OrdinaryBlockReload(key, slot->blk_.version_, &evict_marked);
  // The first commit writes a full image instead of a frame when the blob
  // cannot simply be extended: the load failed, or the blob holds more than
  // one frame or an old bare image. That commit compacts it; the load
  // itself writes nothing.
  slot->blob_image_due_ = lrc != 0 || log.NeedsImage();
  slot->blob_log_bytes_ = log.DeltaBytes();
  slot->blob_log_frames_ =
      log.frames_ > 1 ? static_cast<clio::run::u32>(log.frames_ - 1) : 0;
  slot->blob_end_ = log.valid_bytes_;
  bool root_made = false;  // empty although the volume is not new
  if (lrc == ENOENT && dir == FsPack(FsRootId()) && k == 0) {
    // "/" exists by definition: its home materializes its table on first
    // use (its inode record is materialized by its own home, EnsureInode),
    // but only once every node says that it has no copy of one (#1745).
    bool mine = false;
    CLIO_CO_AWAIT(BeginAsk(dir, &mine, lrc));
    if (mine) {
      CLIO_CO_AWAIT(ConfirmAbsent(dir, false, lrc));
      EndAsk(dir, lrc);
    }
    if (lrc == 0 && BlockHome(dir, k) != container_id_) {
      lrc = kFsRedirect;  // as in MakeTable (#1683)
    }
    if (lrc == 0) {
      slot->blk_.dir_ = dir;
      slot->blk_.version_ = 1;
      slot->blk_.mtime_ = NowNs();
      slot->persist_dirty_ = true;
      root_made = came_back_empty_.load();
    }
  }
  slot->home_ = true;
  slot->durable_version_ = slot->persist_dirty_ ? 0 : slot->blk_.version_;
  if (lrc == 0 && NumContainers() > 1 && !ordinary) {
    // Copies cached elsewhere registered with an earlier incarnation of
    // this home and may be ahead of the blob (non-durable changes bump
    // the version too): resync them before anyone reads through us.
    slot->holders_unknown_ = true;
    slot->durable_version_ = 0;
    // Versions this incarnation hands out must exceed every version an
    // earlier one did, or a cached copy that is ahead of the blob would
    // look current to a revalidation. Persist the jump before serving,
    // so the next incarnation starts past it too.
    slot->blk_.version_ += kIncarnationStride;
    int wrc = 0;
    SetLoadStage(key, "home load: persisting the incarnation jump (PutBlob)");
    BlockBlobWrite image = MakeImageWrite(slot->blk_);
    const clio::run::u64 ij_t0 = SteadyMs();
    CLIO_CO_AWAIT(WriteBlockBlob(dir, k, image, wrc));
    if (SteadyMs() - ij_t0 >= 2000) {
      HLOG(kWarning, "filesystem: home load of block {}/{} spent {} ms "
           "persisting the incarnation jump (rc {}, natural owner {})", dir,
           k, SteadyMs() - ij_t0, wrc, NaturalBlockOwner(dir, k));
    }
    // The jump is an image, so it also compacts whatever log the blob held.
    SettleBlobWriteLocked(*slot, image, wrc);
  }
  if (root_made) CLIO_CO_AWAIT(NoteMadeEmpty(dir));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FetchBlock(clio::run::u64 dir,
                                          clio::run::u32 k,
                                          clio::run::u32 home,
                                          std::shared_ptr<TableBlockSlot> slot,
                                          int &lrc) {
  CLIO_TASK_BODY_BEGIN
  FsReq fr;
  fr.dir_id_ = dir;
  fr.block_ = k;
  fr.a_ = container_id_;
  FsResp resp;
  const clio::run::u64 asked_ms = SteadyMs();
  CLIO_CO_AWAIT(CallShard(home, kTableFetch, fr, resp));
  lrc = static_cast<int>(resp.rc_);
  if (lrc == 0 && !DecodeTableBlock(resp.str_.data(), resp.str_.size(),
                                  &slot->blk_)) {
    lrc = EIO;
  }
  slot->home_id_ = home;
  slot->reg_ = resp.reg_;
  // The lease runs from when we asked: the home granted it later.
  slot->lease_until_ms_ = asked_ms + kCacheLeaseMs;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RevalidateBlock(
    std::shared_ptr<TableBlockSlot> slot, clio::run::u64 dir, clio::run::u32 k,
    clio::run::u32 home, int &rc) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 have = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    have = slot->blk_.version_;
  }
  FsReq fr;
  fr.dir_id_ = dir;
  fr.block_ = k;
  fr.a_ = container_id_;
  fr.b_ = have;  // "unchanged" if the home is still at this version
  FsResp resp;
  const clio::run::u64 asked_ms = SteadyMs();
  CLIO_CO_AWAIT(CallShard(home, kTableFetch, fr, resp));
  rc = static_cast<int>(resp.rc_);
  if (rc != 0) CLIO_CO_RETURN;
  InodeTableBlock nb;
  const bool changed = resp.id_ != kFetchUnchanged;
  if (changed && !DecodeTableBlock(resp.str_.data(), resp.str_.size(), &nb)) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  std::lock_guard<std::mutex> g(ns_mu_);
  // A push may have landed a newer version while we asked: keep it.
  if (changed && nb.version_ > slot->blk_.version_) {
    slot->blk_ = std::move(nb);
  }
  slot->reg_ = resp.reg_;  // the home registered this copy anew
  slot->lease_until_ms_ = asked_ms + kCacheLeaseMs;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ServeBlockFetch(const FsReq &req,
                                               FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, req.block_) != container_id_) {
    SuspectHome(BlockHome(req.dir_id_, req.block_));
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  std::shared_ptr<TableBlockSlot> slot;
  int rc = 0;
  CLIO_CO_AWAIT(LoadBlock(req.dir_id_, req.block_, slot, rc));
  if (rc != 0) {
    resp.rc_ = static_cast<clio::run::u32>(rc);
    CLIO_CO_RETURN;
  }
  std::lock_guard<std::mutex> g(ns_mu_);
  if (!ServedHereLocked(*slot)) {
    resp.rc_ = kFsRedirect;  // the home moved while the block was loading
    CLIO_CO_RETURN;
  }
  const clio::run::u32 holder = static_cast<clio::run::u32>(req.a_);
  if (holder != container_id_) {
    resp.reg_ = slot->holders_[holder] = reg_seq_++;
    slot->holder_lease_ms_[holder] =
        SteadyMs() + kCacheLeaseMs + kCacheLeaseSlackMs;
    // What it is given here (or already has, if unchanged) is the block as
    // it stands, every change it was owed included.
    slot->owed_.erase(holder);
  }
  resp.rc_ = 0;
  // The block as it is written, without the changes whose write can still
  // fail (#1671): they reach the holder, registered above, in the push that
  // follows their write, which has a higher version.
  const bool written = slot->undo_.empty();
  const clio::run::u64 version =
      written ? slot->blk_.version_ : slot->undo_.front().version_ - 1;
  if (written) {
    slot->behind_.erase(holder);
  } else if (holder != container_id_) {
    slot->behind_[holder] = slot->blk_.version_;
  }
  if (req.b_ != 0 && req.b_ == version) {
    resp.id_ = kFetchUnchanged;  // a lease renewal: the copy is current
    CLIO_CO_RETURN;
  }
  if (written) {
    resp.str_ = EncodeTableBlock(slot->blk_, false);
  } else {
    InodeTableBlock b = slot->blk_;
    for (auto u = slot->undo_.rbegin(); u != slot->undo_.rend(); ++u) {
      ApplyUndo(*u, &b);
    }
    b.version_ = version;
    resp.str_ = EncodeTableBlock(b, false);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::SuspectHome(clio::run::u32 home) {
  if (home == container_id_ || NumContainers() <= 1) return;
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::u32 node = pm->GetContainerNodeId(pool_id_, home);
  // A peer sent this container work that `home` serves in this node's view:
  // the peer holds `home` dead and this container as its stand-in. Nothing
  // else may make this node look: if `home` sent nothing here since this
  // node started, the idle probes skip it, and this container would answer
  // kFsRedirect for as long as it stays down (#1642). Report it unreachable
  // so the next idle-probe pass probes it; a live home just answers.
  CLIO_IPC->NoteSendFailure(node);
}

void Runtime::WatchMembership() {
  // Most nodes are out of reach and may change files this node's kernel holds
  // pages of: they go, also those of files that are open.
  const bool cut_off = cut_off_.Get(pool_id_);
  if (cut_off && !was_cut_off_) RevokeAllPages();
  was_cut_off_ = cut_off;
  const clio::run::u64 e = CLIO_IPC->GetMembershipEpoch();
  WatchRejoinNotices(e != seen_member_epoch_);
  if (e == seen_member_epoch_) return;
  seen_member_epoch_ = e;
  // A node died or came back: homes moved, so copies fetched from a
  // previous home are no longer current: revoke every daemon lease.
  BumpDirGenGlobal();
}

clio::run::TaskResume Runtime::ServeStandInFetch(const FsReq &req,
                                                 FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  // issue #1322: a returning home asks the container that served its block
  // while it was away. The newest copy is that container's in-memory home
  // slot (or the image it kept when the home returned); its CTE copy may
  // lag until the replication hand-back lands.
  const TableBlockKey key{req.dir_id_, req.block_};
  std::string img;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    const clio::run::u64 now = SteadyMs();
    for (auto ht = handback_.begin(); ht != handback_.end();) {
      ht = (now - ht->second.second > 600000) ? handback_.erase(ht) : ++ht;
    }
    auto hb = handback_.find(key);
    auto it = blocks_.find(key);
    if (hb != handback_.end() &&
        (it == blocks_.end() || !it->second->home_)) {
      img = hb->second.first;
    } else if (it != blocks_.end() && it->second->home_) {
      img = EncodeTableBlock(it->second->blk_, false);
    }
  }
  int rc = 0;
  if (img.empty()) {
    // Read here, not by the asker: one answer covers memory and CTE, and
    // the asker's time limit covers both.
    CLIO_CO_AWAIT(ReadOwnBlockCopy(req.dir_id_, req.block_, &img, rc));
  }
  if (rc == 0) resp.str_ = std::move(img);
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int Runtime::ApplyTablePush(const FsReq &req) {
  std::vector<TableDelta> deltas;
  if (!DecodeTableDeltas(req.str_, &deltas)) return EINVAL;
  bool missing = false;
  std::lock_guard<std::mutex> g(ns_mu_);
  for (const TableDelta &x : deltas) {
    const TableBlockKey key{x.dir_, x.index_};
    if (loading_.count(key) != 0) {
      early_[key].push_back(x);  // applied once the fetched copy lands
      continue;
    }
    auto it = blocks_.find(key);
    if (it == blocks_.end() || it->second->home_) {
      if (x.kind_ != TableDeltaKind::kDrop) missing = true;
      continue;
    }
    InodeTableBlock &b = it->second->blk_;
    // A change this copy already has (its version covers it) is no change
    // here: a home replays a holder's own changes, which reached the copy in
    // that holder's replies, in the next push that mixes in another node's
    // (WithOwedDeltas). Revoking for it again took the daemon's fresh lease
    // on a name it had just created, and the revoke's ack waited for the
    // kernel's directory lock, held by the node's next create, which waited
    // for this very commit: up to kInvalWaitMs per create (#1480).
    if (x.kind_ == TableDeltaKind::kOps && x.new_version_ <= b.version_) {
      continue;
    }
    // Client copies of this directory (and, for a directory row, of every
    // path through it) are stale once the push is applied.
    // Every change invalidates its own name (row generation). A directory
    // row going away also ends what daemons cache of that directory, and a
    // copy dropped (or one that missed a change) ends what they cache of
    // this one (BumpDirGone: those two directories, not every lease).
    std::vector<clio::run::u64> gone;
    if (x.kind_ == TableDeltaKind::kDrop) gone.push_back(x.dir_);
    for (const TableDeltaOp &op : x.ops_) {
      BumpRowGen(x.dir_, op.key_);
      if (!op.present_) {
        auto old = b.rows_.find(op.key_);
        if (old != b.rows_.end() && old->second.type_ == kFsTypeDir) {
          gone.push_back(old->second.id_);
        } else if (op.row_.type_ == kFsTypeDir) {
          gone.push_back(op.row_.id_);
        }
      }
    }
    if (x.kind_ == TableDeltaKind::kDrop) {
      blocks_.erase(it);
    } else if (x.kind_ == TableDeltaKind::kSnapshot) {
      InodeTableBlock nb;
      if (DecodeTableBlock(x.snapshot_.data(), x.snapshot_.size(), &nb)) {
        // Every name that differs is a change: removed, added or replaced.
        for (const auto &kv : b.rows_) {
          auto nt = nb.rows_.find(kv.first);
          if (nt == nb.rows_.end() || nt->second.id_ != kv.second.id_ ||
              nt->second.state_ != kv.second.state_) {
            BumpRowGen(x.dir_, kv.first);
            if (kv.second.type_ == kFsTypeDir) gone.push_back(kv.second.id_);
          }
        }
        for (const auto &kv : nb.rows_) {
          if (b.rows_.count(kv.first) == 0) BumpRowGen(x.dir_, kv.first);
        }
        b = std::move(nb);
      } else {
        blocks_.erase(it);
        gone.push_back(x.dir_);
      }
    } else if (x.new_version_ > b.version_ && !ApplyTableOps(&b, x)) {
      blocks_.erase(it);  // missed a change: refetch on next use
      gone.push_back(x.dir_);
    }
    BumpDirEntriesChanged(x.dir_);
    for (clio::run::u64 d : gone) {
      if (d == 0) {
        BumpDirGenGlobal();  // a removed directory row without its id
      } else {
        BumpDirGone(d);
      }
    }
  }
  return missing ? ENOENT : 0;
}

// ===========================================================================
// Commit: write + push
// ===========================================================================

namespace {
/**
 * A delta carrying the whole block (holders replace their copy with it).
 * @param b the block, as the home holds it
 * @return the snapshot delta
 */
TableDelta SnapshotDelta(const InodeTableBlock &b) {
  TableDelta x;
  x.kind_ = TableDeltaKind::kSnapshot;
  x.dir_ = b.dir_;
  x.index_ = b.index_;
  x.base_version_ = b.version_;
  x.new_version_ = b.version_;
  x.depth_ = b.depth_;
  x.mtime_ = b.mtime_;
  x.sealed_ = b.sealed_;
  x.snapshot_ = EncodeTableBlock(b, false);
  return x;
}
}  // namespace

void Runtime::BumpForChange(const TableDelta &delta) {
  // Client copies of this directory's attributes (without waiting:
  // BumpDirEntriesChanged), and of every path through a changed directory
  // row, go stale before the change can be acknowledged.
  BumpDirEntriesChanged(delta.dir_);
  for (const TableDeltaOp &op : delta.ops_) {
    BumpRowGen(delta.dir_, op.key_);
    // A removed directory row ends what daemons cache of that directory.
    // Removals carry the removed row's type; a split's moves carry none.
    if (!op.present_ && op.row_.type_ == kFsTypeDir) {
      if (op.row_.id_ == 0) {
        BumpDirGenGlobal();
      } else {
        BumpDirGone(op.row_.id_);
      }
    }
  }
}

clio::run::u64 Runtime::RecordChangeLocked(TableBlockSlot &slot, TableDelta delta,
                                           bool persisted) {
  // Applied here already (the caller changed the block).
  InodeTableBlock &b = slot.blk_;
  delta.dir_ = b.dir_;
  BumpForChange(delta);
  delta.kind_ = TableDeltaKind::kOps;
  delta.index_ = b.index_;
  delta.base_version_ = b.version_;
  delta.new_version_ = ++b.version_;
  delta.depth_ = b.depth_;
  delta.mtime_ = b.mtime_;
  delta.sealed_ = b.sealed_;
  slot.batch_from_ = MergeBatchSource(slot.unpushed_.empty(),
                                      slot.batch_from_, slot.mutator_);
  slot.unpushed_.push_back(std::move(delta));
  if (persisted) slot.persist_dirty_ = true;
  return b.version_;
}

clio::run::TaskResume Runtime::PushToHolders(
    clio::run::u32 op, const FsReq &req,
    const std::vector<clio::run::u32> &holders,
    const std::vector<clio::run::u64> &leases,
    std::vector<clio::run::u32> *gone,
    const std::map<clio::run::u32, std::string> *own) {
  CLIO_TASK_BODY_BEGIN
  // (holder, lease end) still owed this push
  std::vector<std::pair<clio::run::u32, clio::run::u64>> todo;
  for (size_t i = 0; i < holders.size(); ++i) {
    todo.emplace_back(holders[i], i < leases.size() ? leases[i] : 0);
  }
  const auto start = std::chrono::steady_clock::now();
  bool warned = false;
  while (!todo.empty()) {
    const clio::run::u64 now = SteadyMs();
    std::vector<std::pair<clio::run::u32, clio::run::u64>> wait;
    std::vector<std::pair<size_t, clio::run::Future<ShardOpTask>>> fs;
    for (size_t i = 0; i < todo.size(); ++i) {
      if (now >= todo[i].second) {
        // Its lease ran out: it asks the home before using its copy again,
        // so the change reaches it whenever it comes back.
        gone->push_back(todo[i].first);
      } else if (!clio::cte::core::ContainerNodeAlive(pool_id_,
                                                      todo[i].first)) {
        wait.push_back(todo[i]);  // may only be cut off: wait out the lease
      } else if (own != nullptr && own->count(todo[i].first) != 0) {
        FsReq mine = req;  // this holder's own payload
        mine.str_ = own->at(todo[i].first);
        fs.emplace_back(i, SendShard(todo[i].first, op, mine));
      } else {
        fs.emplace_back(i, SendShard(todo[i].first, op, req));
      }
    }
    for (auto &xf : fs) {
      const auto &h = todo[xf.first];
      // Wait for the push only while the holder's lease lasts. A peer whose
      // own filesystem pool is not composed yet (it restarted too, so it
      // caches nothing) holds the push in its deferred queue for up to
      // 120 s before dropping it; awaiting that blocked every commit -- and
      // so the restarted home's compose -- for ~128 s on a cluster-wide
      // crash restart (stress_crash_under_pressure). Past the lease the
      // holder must ask the home before using its copy, so it is gone.
      // Backoff starts at 25 us: a flat 20 ms poll put a 20 ms floor under
      // every commit (atime updates included), and a 28,800-file tree walk
      // went from ~5 ms to ~30 ms a file (dirs_crash_restart timed out).
      //
      // The interval is an eighth of the time this holder has been waited
      // for, clamped to [25 us, 20 ms]. Doubling it on every poll overshot a
      // reply by up to its own latency: with replies arriving after ~0.5 ms
      // a push to 4 holders took 2.2 ms of a 2.6 ms create (8 nodes, mdtest;
      // CLIO_EVLAT fs_row_push). A proportional interval notices the reply
      // within 1/8 of its latency and still reaches 20 ms for a holder that
      // is not answering.
      const auto poll_t0 = std::chrono::steady_clock::now();
      while (!xf.second.IsComplete() && SteadyMs() < h.second) {
        const double waited_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - poll_t0).count();
        CLIO_CO_AWAIT(clio::run::yield(
            std::clamp(waited_us / 8.0, 25.0, 20000.0)));
      }
      if (!xf.second.IsComplete()) {
        gone->push_back(h.first);
        ParkPush(std::move(xf.second));
        continue;
      }
      CLIO_CO_AWAIT(xf.second);
      FsResp resp;
      if (!ReadShardResp(xf.second, &resp)) {
        wait.push_back(h);  // unreachable: retry until it gets it or expires
      } else if (resp.rc_ == ENOENT) {
        gone->push_back(h.first);  // it no longer caches the block
      }
    }
    todo.swap(wait);
    if (todo.empty()) break;
    const double waited = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    if (!warned && waited > kSlowBlockOpS) {
      warned = true;
      HLOG(kWarning, "filesystem: {} cache holder(s) unreachable "
           "for {} ms; waiting for their leases to run out", todo.size(),
           static_cast<clio::run::u64>(waited * 1000.0));
    }
    CLIO_CO_AWAIT(clio::run::yield(100000.0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::ParkPush(clio::run::Future<ShardOpTask> &&f) {
  // Keep an abandoned in-flight push alive until it settles, then drop it;
  // never destroy a future whose task is still out on the network.
  std::lock_guard<std::mutex> g(parked_mu_);
  auto &v = parked_pushes_;
  v.erase(std::remove_if(v.begin(), v.end(),
                         [](const clio::run::Future<ShardOpTask> &p) {
                           return p.IsComplete();
                         }),
          v.end());
  v.push_back(std::move(f));
}

void Runtime::PushTargetsLocked(const TableBlockSlot &slot, bool resync,
                                std::vector<clio::run::u32> *holders,
                                std::vector<clio::run::u64> *leases) {
  if (!resync) {
    for (const auto &hv : slot.holders_) {
      holders->push_back(hv.first);
      auto lt = slot.holder_lease_ms_.find(hv.first);
      leases->push_back(lt == slot.holder_lease_ms_.end() ? 0 : lt->second);
    }
    return;
  }
  // Whoever cached it from an earlier incarnation of this home holds a
  // lease that ends by this horizon at the latest.
  const clio::run::u64 horizon =
      started_ms_ + kCacheLeaseMs + kCacheLeaseSlackMs;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c == container_id_) continue;
    holders->push_back(c);
    auto lt = slot.holder_lease_ms_.find(c);
    leases->push_back(lt == slot.holder_lease_ms_.end()
                          ? horizon
                          : std::max(horizon, lt->second));
  }
}

namespace {
/** How long a commit the test hook fails is held first (us). */
constexpr double kCommitFailHoldUs = 300000.0;

/**
 * What a commit writes, for the test hook below.
 * @param deltas the commit's changes
 * @return "split" (rows moved to a new block), "remove", "insert" (a live
 *         row added or replaced) or "mark" (anything else); of several kinds
 *         the first in that order
 */
const char *CommitKind(const std::vector<TableDelta> &deltas) {
  bool remove = false, insert = false;
  for (const TableDelta &d : deltas) {
    for (const TableDeltaOp &op : d.ops_) {
      if (!op.present_ && op.row_.id_ == 0) return "split";  // see SplitBlock
      remove = remove || !op.present_;
      insert = insert || (op.present_ && op.row_.state_ == kRowLive);
    }
  }
  return remove ? "remove" : insert ? "insert" : "mark";
}

/**
 * Test hook (#1588, #1671): while the file named by CLIO_TEST_COMMIT_FAIL_FILE
 * exists, a block commit is held for kCommitFailHoldUs, so that later changes
 * share the next one, and then fails with EIO, its blob not written. A word in
 * the file limits this to one kind of commit (CommitKind), and "once" after it
 * to one commit: the file is then removed. With "hold" instead, every such
 * commit is held and then written. Unset: one cached getenv.
 * @param deltas the commit's changes
 * @param fail receives whether a commit that is held must fail
 * @return true if this commit is held
 */
bool CommitFailArmed(const std::vector<TableDelta> &deltas, bool *fail) {
  static const char *path = [] {
    const char *e = std::getenv("CLIO_TEST_COMMIT_FAIL_FILE");
    return (e != nullptr && *e != '\0') ? e : nullptr;
  }();
  if (path == nullptr) return false;
  std::ifstream in(path);
  if (!in.is_open()) return false;
  std::string kind, how;
  in >> kind >> how;
  if (!kind.empty() && kind != CommitKind(deltas)) return false;
  if (how == "once") std::remove(path);
  *fail = how != "hold";
  return true;
}

/**
 * Log a block commit that took longer than kSlowBlockOpS.
 * @param dir packed directory id
 * @param k block index
 * @param t0 when the commit's writes started
 * @param holders number of containers the commit pushed to
 * @param resync true if the commit pushed a snapshot to every container
 */
void WarnIfSlowCommit(clio::run::u64 dir, clio::run::u32 k,
                      std::chrono::steady_clock::time_point t0, size_t holders,
                      bool resync) {
  const double took = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - t0).count();
  if (took > kSlowBlockOpS) {
    HLOG(kWarning, "filesystem: committing inode-table block {}/{} took "
         "{} ms ({} holders{})", dir, k,
         static_cast<clio::run::u64>(took * 1000.0), holders,
         resync ? ", resync" : "");
  }
}
}  // namespace

clio::run::TaskResume Runtime::WriteCommitRecords(
    clio::run::u64 dir, clio::run::u32 k, BlockBlobWrite &blob,
    const std::vector<TableDelta> &deltas, int &wrc, bool ev_timed) {
  CLIO_TASK_BODY_BEGIN
  wrc = 0;
  // The block's CTE blob is its only persistence: a commit is acknowledged
  // once its frame (or image) is in the blob. Redundancy is whatever the
  // chain below gives the blob (the replication chimod, when composed).
  bool fail = false;
  if (!blob.bytes_.empty() && CommitFailArmed(deltas, &fail)) {
    if (fail) {
      HLOG(kWarning, "filesystem: test hook: the {} write of inode-table "
           "block {}/{} fails", CommitKind(deltas), dir, k);
    }
    CLIO_CO_AWAIT(clio::run::yield(kCommitFailHoldUs));
    if (fail) {
      wrc = EIO;
      CLIO_CO_RETURN;
    }
  }
  if (!blob.bytes_.empty()) {
    const unsigned long long ev_b0 = ev_timed ? ev::Now() : 0;
    CLIO_CO_AWAIT(WriteBlockBlob(dir, k, blob, wrc));
    ev::Span(ev::kFsRowBlob, ev_b0, ev::Now());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::PlanCommitPushLocked(TableBlockSlot &slot, bool resync,
                                   clio::run::u32 from,
                                   const std::vector<TableDelta> &deltas,
                                   CommitPush *push) {
  PushTargetsLocked(slot, resync, &push->holders_, &push->leases_);
  if (deltas.empty()) return;  // nothing is pushed: owed changes stay owed
  // Changes queued since this commit began are not in it, not even in a
  // snapshot: whoever's fetch left those out stays behind.
  const auto catch_up = [&slot, reached = deltas.back().new_version_]() {
    for (auto it = slot.behind_.begin(); it != slot.behind_.end();) {
      it = it->second <= reached ? slot.behind_.erase(it) : ++it;
    }
  };
  if (resync) {
    slot.owed_.clear();  // the snapshot is the whole block
    catch_up();
    return;
  }
  const clio::run::u64 now = SteadyMs();
  for (size_t i = 0; i < push->holders_.size();) {
    const clio::run::u32 h = push->holders_[i];
    // Every change of this commit is its own, and its lease is running: it
    // gets them in its replies (RowMutation), unless it fetched the block
    // without them since it sent them. Past the lease it is pushed,
    // which deregisters it, as ever.
    if (from != kBatchLocal && from != kBatchMixed && h + 1 == from &&
        now < push->leases_[i] && slot.behind_.count(h) == 0) {
      std::vector<TableDelta> &owed = slot.owed_[h];
      owed.insert(owed.end(), deltas.begin(), deltas.end());
      push->holders_.erase(push->holders_.begin() +
                           static_cast<std::ptrdiff_t>(i));
      push->leases_.erase(push->leases_.begin() +
                          static_cast<std::ptrdiff_t>(i));
      continue;
    }
    auto ot = slot.owed_.find(h);
    if (ot != slot.owed_.end() && !ot->second.empty()) {
      push->own_[h] = EncodeTableDeltas(WithOwedDeltas(ot->second, deltas));
    }
    ++i;
  }
  catch_up();
}

void Runtime::SettleOwedLocked(TableBlockSlot &slot, const CommitPush &push,
                               bool pushed) {
  if (pushed) {
    // The push carried what each was owed; one that did not take it is
    // deregistered below or has fetched the block again since.
    for (clio::run::u32 h : push.holders_) slot.owed_.erase(h);
  }
  for (auto it = slot.owed_.begin(); it != slot.owed_.end();) {
    it = slot.holders_.count(it->first) == 0 ? slot.owed_.erase(it) : ++it;
  }
}

clio::run::u32 Runtime::MutationSourceLocked(TableBlockSlot &slot,
                                             const FsReq &req) {
  if (req.from_ == 0 || req.from_ == kBatchMixed || req.reg_ == 0) {
    return kBatchLocal;
  }
  const clio::run::u32 who = req.from_ - 1;
  if (who == container_id_) return kBatchLocal;
  // Only the copy this home has registered: one fetched again since the
  // request was sent (it gave up on an earlier reply, or renewed its lease)
  // is pushed like any other holder.
  auto ht = slot.holders_.find(who);
  if (ht == slot.holders_.end() || ht->second != req.reg_) return kBatchLocal;
  auto ot = slot.owed_.find(who);
  if (ot != slot.owed_.end()) {
    TrimOwedDeltas(&ot->second, req.have_);
    if (ot->second.empty()) slot.owed_.erase(ot);
  }
  return req.from_;
}

void Runtime::AttachOwedLocked(const TableBlockSlot &slot, const FsReq &req,
                               FsResp &resp) {
  if (req.from_ == 0 || req.reg_ == 0) return;
  const clio::run::u32 who = req.from_ - 1;
  auto ht = slot.holders_.find(who);
  if (ht == slot.holders_.end() || ht->second != req.reg_) return;
  auto ot = slot.owed_.find(who);
  if (ot == slot.owed_.end() || ot->second.empty()) return;
  resp.deltas_ = EncodeTableDeltas(ot->second);
}

void Runtime::SettleMutationReply(const FsReq &req, FsResp &resp, bool lost) {
  if (req.from_ == 0) return;
  // No reply (or one that says the home could not finish): this copy may
  // lack its own change, and nothing will push it.
  bool drop = lost || resp.rc_ == EIO;
  if (!resp.deltas_.empty()) {
    FsReq pr;
    pr.str_.swap(resp.deltas_);
    // ENOENT (the copy is gone meanwhile) is as for a push to a non-holder.
    if (ApplyTablePush(pr) == EINVAL) drop = true;
  }
  if (!drop) return;
  std::lock_guard<std::mutex> g(ns_mu_);
  auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
  if (it != blocks_.end() && !it->second->home_) {
    blocks_.erase(it);
    BumpDirGone(req.dir_id_);  // the copy may lack a change
  }
}

void Runtime::RegisterResyncedLocked(TableBlockSlot &slot,
                                     const CommitPush &push,
                                     const std::vector<clio::run::u32> &gone) {
  // Everyone who took the snapshot caches the block: register them, with
  // the lease the resync assumed (a copy from before this home's restart may
  // be trusted until that horizon). Without one they counted as expired: the
  // next change skipped them while they still served their copy without
  // asking.
  for (size_t i = 0; i < push.holders_.size(); ++i) {
    const clio::run::u32 h = push.holders_[i];
    if (std::find(gone.begin(), gone.end(), h) != gone.end()) continue;
    if (slot.holders_.count(h) == 0) slot.holders_[h] = reg_seq_++;
    clio::run::u64 &lease = slot.holder_lease_ms_[h];
    lease = std::max(lease, push.leases_[i]);
  }
}

namespace {
/**
 * How much of a full store's reserve a commit may use. One that removes at
 * least as many rows as it writes gets all of it: such commits cannot make the
 * table grow. One with fewer removals (creates that share a commit with an
 * unlink) gets all but the last quarter, so that however many creates come,
 * the deletes after them still find space. One without removals gets none.
 * @param deltas the changes of the commit
 * @return put flags
 */
clio::run::u32 ReserveFlags(const std::vector<TableDelta> &deltas) {
  size_t removed = 0, written = 0;
  for (const TableDelta &d : deltas) {
    for (const TableDeltaOp &op : d.ops_) ++(op.present_ ? written : removed);
  }
  if (removed == 0) return 0;
  return clio::cte::core::kCtePutReserve |
         (removed >= written ? clio::cte::core::kCtePutReserveLast : 0u);
}
}  // namespace

Runtime::RowUndo Runtime::UndoOf(const InodeTableBlock &b,
                                 const std::string &key) {
  RowUndo u;
  u.key_ = key;
  u.mtime_ = b.mtime_;
  auto it = b.rows_.find(key);
  u.had_ = it != b.rows_.end();
  if (u.had_) u.prev_ = it->second;
  return u;
}

void Runtime::KeepUndoLocked(TableBlockSlot &slot, clio::run::u64 version,
                             RowUndo undo) {
  undo.version_ = version;
  slot.undo_.push_back(std::move(undo));
}

void Runtime::DropUndoLocked(TableBlockSlot &slot, clio::run::u64 version) {
  auto keep = slot.undo_.begin();
  while (keep != slot.undo_.end() && keep->version_ <= version) ++keep;
  slot.undo_.erase(slot.undo_.begin(), keep);
}

void Runtime::ApplyUndo(const RowUndo &u, InodeTableBlock *b) {
  b->mtime_ = u.mtime_;
  if (u.seal_) {
    b->sealed_ = false;
  } else if (u.had_) {
    b->rows_[u.key_] = u.prev_;
  } else {
    b->rows_.erase(u.key_);
  }
}

void Runtime::UndoChangesLocked(TableBlockSlot &slot) {
  InodeTableBlock &b = slot.blk_;
  std::map<std::string, InodeRow> touched;  // key -> the newest row it had
  while (!slot.undo_.empty()) {
    const RowUndo u = std::move(slot.undo_.back());
    slot.undo_.pop_back();
    if (!u.seal_) {
      auto it = b.rows_.find(u.key_);
      touched.emplace(u.key_, it != b.rows_.end() ? it->second : u.prev_);
    }
    ApplyUndo(u, &b);
  }
  TableDelta dl;
  for (const auto &kv : touched) {
    auto it = b.rows_.find(kv.first);
    const bool present = it != b.rows_.end();
    dl.ops_.push_back({kv.first, present, present ? it->second : kv.second});
  }
  // Even with nothing to take back: the version of a failed commit is never
  // the one a later commit asks for.
  RecordChangeLocked(slot, dl, true);
}

const Runtime::FailedChanges *Runtime::FailedLocked(const TableBlockSlot &slot,
                                                    clio::run::u64 version) {
  for (auto it = slot.failed_.rbegin(); it != slot.failed_.rend(); ++it) {
    if (version >= it->from_ && version <= it->to_) return &*it;
  }
  return nullptr;
}

void Runtime::BeginCommitLocked(TableBlockSlot &slot, BlockCommit *c) {
  slot.committing_ = true;
  c->dir_ = slot.blk_.dir_;
  c->index_ = slot.blk_.index_;
  c->version_ = slot.blk_.version_;
  if (TraceDirBlock()) {
    HLOG(kWarning, "[DIRBLOCK] commit {}/{} on container {}: version {} rows "
         "{} deltas {} home {}", c->dir_, c->index_, container_id_,
         c->version_, slot.blk_.rows_.size(), slot.unpushed_.size(),
         slot.home_);
  }
  c->deltas_.swap(slot.unpushed_);
  c->from_ = slot.batch_from_;
  slot.batch_from_ = kBatchLocal;
  TakePersistLocked(slot, c->deltas_, &c->blob_);
  c->blob_.reserve_flags_ = ReserveFlags(c->deltas_);
  if (slot.holders_unknown_) {
    c->resync_ = true;
    slot.holders_unknown_ = false;
    c->deltas_.assign(1, SnapshotDelta(slot.blk_));
  }
}

clio::run::TaskResume Runtime::CommitAsImage(
    std::shared_ptr<TableBlockSlot> slot, BlockCommit &c) {
  CLIO_TASK_BODY_BEGIN
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    // The image holds the block as it is now, so what was queued since this
    // commit began is part of it.
    clio::run::u32 reserve_flags = c.blob_.reserve_flags_;
    if (!slot->unpushed_.empty()) {
      c.deltas_.insert(c.deltas_.end(), slot->unpushed_.begin(),
                       slot->unpushed_.end());
      if (!c.resync_) reserve_flags = ReserveFlags(c.deltas_);
      slot->unpushed_.clear();
      c.from_ = MergeBatchSource(false, c.from_, slot->batch_from_);
      slot->batch_from_ = kBatchLocal;
      if (c.resync_) c.deltas_.assign(1, SnapshotDelta(slot->blk_));
    }
    c.version_ = slot->blk_.version_;
    c.blob_ = MakeImageWrite(slot->blk_);
    c.blob_.reserve_flags_ = reserve_flags;
  }
  CLIO_CO_AWAIT(WriteCommitRecords(c.dir_, c.index_, c.blob_, c.deltas_,
                                   c.rc_));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::UndoCommit(std::shared_ptr<TableBlockSlot> slot,
                                          BlockCommit &c) {
  CLIO_TASK_BODY_BEGIN
  BlockBlobWrite image;
  std::vector<TableDelta> undone;  // the undo alone, for the test hook
  bool listed = false;  // else its image must not replace the block (#1683)
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    SettleBlobWriteLocked(*slot, c.blob_, c.rc_);
    c.failed_to_ = slot->blk_.version_;
    UndoChangesLocked(*slot);
    undone.assign(1, slot->unpushed_.back());
    // The holders get the changes that failed and the undo after them, so
    // their copies follow the version chain and end where this block is.
    c.version_ = slot->blk_.version_;
    c.deltas_.insert(c.deltas_.end(), slot->unpushed_.begin(),
                     slot->unpushed_.end());
    slot->unpushed_.clear();
    slot->batch_from_ = kBatchLocal;
    c.from_ = kBatchMixed;
    if (c.resync_) c.deltas_.assign(1, SnapshotDelta(slot->blk_));
    listed = ListedHomeLocked(*slot);
    if (!c.blob_.refused_ && listed) {
      slot->persist_dirty_ = false;
      image = MakeImageWrite(slot->blk_);
      // The block as it was before: it does not make the table grow.
      image.reserve_flags_ = clio::cte::core::kCtePutReserve |
                             clio::cte::core::kCtePutReserveLast;
    }
  }
  if (!c.blob_.refused_ && listed) {
    // The write may have reached the disk, all or in part.
    int urc = 0;
    CLIO_CO_AWAIT(WriteCommitRecords(c.dir_, c.index_, image, undone, urc));
    std::lock_guard<std::mutex> g(ns_mu_);
    SettleBlobWriteLocked(*slot, image, urc);
    c.undone_ = urc == 0;
    c.unsure_ = urc != 0;
  }
  HLOG(kError, "filesystem: writing directory block {}/{} failed (rc {}); its "
       "changes were taken back{}", c.dir_, c.index_, c.rc_,
       c.unsure_ ? ", but may be on disk: the block is written again in the "
                   "background" : "");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::StartCommitPush(TableBlockSlot &slot, BlockCommit *c,
                              FsReq *req) {
  std::lock_guard<std::mutex> g(ns_mu_);
  c->reg_ = slot.holders_;
  PlanCommitPushLocked(slot, c->resync_, c->from_, c->deltas_, &c->push_);
  c->pushed_ = !c->deltas_.empty() && !c->push_.holders_.empty();
  if (c->pushed_) req->str_ = EncodeTableDeltas(c->deltas_);
  return c->pushed_;
}

void Runtime::SettleCommit(TableBlockSlot &slot, const BlockCommit &c,
                           const std::vector<clio::run::u32> &gone) {
  std::lock_guard<std::mutex> g(ns_mu_);
  if (c.resync_) RegisterResyncedLocked(slot, c.push_, gone);
  DropGoneHolders(gone, c.reg_, &slot.holders_, &slot.holder_lease_ms_);
  SettleOwedLocked(slot, c.push_, c.pushed_);
  if (c.rc_ != 0) {
    // Their operations are waiting: each finds its version here.
    constexpr size_t kMaxFailedRanges = 64;
    const clio::run::u64 from =
        std::max(slot.durable_version_,
                 slot.failed_.empty() ? 0 : slot.failed_.back().to_) + 1;
    if (from <= c.failed_to_) {
      slot.failed_.push_back({from, c.failed_to_, c.rc_, c.unsure_});
    }
    if (slot.failed_.size() > kMaxFailedRanges) {
      slot.failed_.erase(slot.failed_.begin());
    }
  }
  if (c.rc_ == 0 || c.undone_) {
    slot.durable_version_ = c.version_;
  }
  slot.committing_ = false;
}

clio::run::TaskResume Runtime::CommitBlock(std::shared_ptr<TableBlockSlot> slot,
                                           clio::run::u64 version, int &rc,
                                           RowEvlat *ev, bool *unsure) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  // fs_row_wait: from here until this task's own commit starts, or until it
  // finds its version made durable by another task's commit (group commit).
  const unsigned long long ev_w0 = ev != nullptr ? clio::run::CycleNow() : 0;
  bool ev_waiting = ev != nullptr;
  for (;;) {
    BlockCommit c;
    bool go = false;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      // Asked first: once the undo is durable, durable_version_ is past the
      // changes it took back.
      const FailedChanges *f = FailedLocked(*slot, version);
      if (f != nullptr) {
        rc = f->rc_;  // the commit this change was in failed
        if (unsure != nullptr) *unsure = f->unsure_;
        break;
      }
      if (slot->durable_version_ >= version) break;
      if (!ListedHomeLocked(*slot)) {
        // Never written from a copy that is no longer the one in use, cached
        // or dropped: the block on disk has moved on (#1683).
        HLOG(kError, "filesystem: a change of inode-table block {}/{} was "
             "made to a copy no longer in use; it fails", slot->blk_.dir_,
             slot->blk_.index_);
        rc = EIO;
        break;
      }
      go = !slot->committing_;
      if (go) BeginCommitLocked(*slot, &c);
    }
    if (!go) {
      CLIO_CO_AWAIT(clio::run::yield(kCommitPollUs));
      continue;
    }
    if (ev_waiting) {
      ev->wait_cyc_ += clio::run::CycleNow() - ev_w0;
      ev_waiting = false;
    }
    const auto commit_t0 = std::chrono::steady_clock::now();
    CLIO_CO_AWAIT(WriteCommitRecords(c.dir_, c.index_, c.blob_, c.deltas_,
                                     c.rc_, ev != nullptr));
    // No room to append: the whole block may still fit where its log is. A
    // removal always does, so a full store lets go of names (#1671).
    if (c.rc_ != 0 && c.blob_.refused_ && c.blob_.append_) {
      CLIO_CO_AWAIT(CommitAsImage(slot, c));
    }
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] commit {}/{} wrote {} of {} bytes (rc {})",
           c.dir_, c.index_,
           c.blob_.bytes_.empty() ? "no blob"
           : (c.blob_.append_ ? "a delta frame (appended)"
                              : "an image (replaced blob)"),
           c.blob_.bytes_.size(), c.rc_);
    }
    if (c.rc_ == 0) {
      std::lock_guard<std::mutex> g(ns_mu_);
      SettleBlobWriteLocked(*slot, c.blob_, 0);
      // Before the push: lookups wait for the write alone (LookupRow).
      DropUndoLocked(*slot, c.version_);
    } else {
      CLIO_CO_AWAIT(UndoCommit(slot, c));
    }
    while (CreateHeld("untold") &&
           std::string(CommitKind(c.deltas_)) == "insert") {
      CLIO_CO_AWAIT(clio::run::yield(50000.0));
    }
    FsReq pr;
    std::vector<clio::run::u32> gone;
    const unsigned long long ev_p0 = ev != nullptr ? ev::Now() : 0;
    if (StartCommitPush(*slot, &c, &pr)) {
      CLIO_CO_AWAIT(PushToHolders(kTablePush, pr, c.push_.holders_,
                                  c.push_.leases_, &gone, &c.push_.own_));
      ev::Span(ev::kFsRowPush, ev_p0, ev::Now());
    }
    // Fan-out of this commit: 0 when nothing was pushed.
    if (ev != nullptr) {
      ev::Count(ev::kFsRowHolders, c.pushed_ ? c.push_.holders_.size() : 0);
    }
    WarnIfSlowCommit(c.dir_, c.index_, commit_t0, c.push_.holders_.size(),
                     c.resync_);
    SettleCommit(*slot, c, gone);
    if (c.rc_ != 0) {
      rc = c.rc_;  // ENOSPC or EIO (WriteBlockBlob)
      if (unsure != nullptr) *unsure = c.unsure_;
      break;
    }
  }
  if (ev_waiting) ev->wait_cyc_ += clio::run::CycleNow() - ev_w0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushOwedBlocks() {
  CLIO_TASK_BODY_BEGIN
  std::vector<std::shared_ptr<TableBlockSlot>> due;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (flush_owed_.empty() || SteadyMs() < flush_pause_ms_) CLIO_CO_RETURN;
    for (const TableBlockKey &key : flush_owed_) {
      auto it = blocks_.find(key);
      if (it != blocks_.end() && it->second->home_) due.push_back(it->second);
    }
    flush_owed_.clear();  // a write that fails puts its block back
  }
  for (const auto &slot : due) {
    clio::run::u64 v = 0;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      // Written since, by a change to it.
      if (!slot->persist_dirty_) continue;
      v = slot->blk_.version_;
    }
    int rc = 0;
    CLIO_CO_AWAIT(CommitBlock(slot, v, rc));
    if (rc != 0) {
      // The store still refuses: try the rest later, not one error each.
      constexpr clio::run::u64 kFlushPauseMs = 5000;
      std::lock_guard<std::mutex> g(ns_mu_);
      flush_pause_ms_ = SteadyMs() + kFlushPauseMs;
      for (const auto &s : due) {
        if (s->persist_dirty_) {
          flush_owed_.insert(TableBlockKey{s->blk_.dir_, s->blk_.index_});
        }
      }
      break;
    }
    HLOG(kWarning, "filesystem: directory block {}/{} is written again",
         slot->blk_.dir_, slot->blk_.index_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Row mutations (on the block's home)
// ===========================================================================

int Runtime::InsertRowLocked(TableBlockSlot &slot, const FsReq &req,
                             FsResp &resp) {
  const clio::run::u32 f = req.flags_;
  InodeTableBlock &b = slot.blk_;
  if (b.sealed_) return ENOENT;  // an rmdir is removing the directory
  if (req.id_ == 0) return EINVAL;  // the caller names the inode
  const std::string key = KeyOf(req.leaf_);
  const std::string tn = FsTagName(req.leaf_, req.id_);
  auto it = b.rows_.find(key);
  if ((f & kInsSwap) != 0 && (it == b.rows_.end() || it->second.id_ != req.a_)) {
    return ENOENT;
  }
  RowUndo undo = UndoOf(b, key);
  TableDelta dl;
  if ((f & kInsCommit) != 0) {
    if (it == b.rows_.end()) {
      // The reservation is gone: pending rows are never durable, so a home
      // that restarted or failed over (and back) lost it. The name is still
      // free, so take it now -- the check is as atomic here as the
      // reservation was.
      InodeRow e;
      e.id_ = req.id_;
      e.type_ = req.type_;
      e.spelling_ = RowSpelling(key, req.leaf_);
      e.state_ = kRowPending;
      it = b.rows_.emplace(key, e).first;
    } else if (it->second.id_ != req.id_) {
      return EEXIST;  // someone else took the name after we lost it
    } else if (it->second.state_ == kRowLive) {
      return 0;  // already committed (a retried commit)
    } else if (it->second.state_ != kRowPending) {
      return ENOENT;
    }
    it->second.state_ = kRowLive;
    b.mtime_ = NowNs();
    dl.ops_.push_back({key, true, it->second});
    // Undone, the reservation goes too: the mkdir ends here either way.
    undo.had_ = false;
    KeepUndoLocked(slot, RecordChangeLocked(slot, dl, true), std::move(undo));
    // A new inode's first name: no change of it can precede this one.
    PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(req.id_),
                FsTagName(RowName(key, it->second), req.id_), std::string(),
                clio::cte::core::kNameVerFirst);
    return 0;
  }
  if (it != b.rows_.end()) {
    InodeRow &e = it->second;
    if (e.state_ != kRowLive) return (f & kInsFailBusy) ? EBUSY : kFsRetry;
    resp.id_ = e.id_;
    resp.type_ = e.type_;
    if ((f & kInsNewInode) != 0 && e.id_ == req.id_) {
      // This very create, sent again: it made the row before its home died.
      resp.created_ = 1;
      resp.attr_.id_ = b.dir_;
      return 0;
    }
    if ((f & kInsExcl) != 0) return EEXIST;
    if ((f & (kInsReplace | kInsReplaceDir)) == 0) return 0;  // open existing
    if (e.id_ == req.id_) {  // rename onto another link of itself
      resp.old_id_ = req.id_;
      return 0;
    }
    if (e.type_ == kFsTypeDir && req.type_ != kFsTypeDir) return EISDIR;
    if (e.type_ != kFsTypeDir && req.type_ == kFsTypeDir) return ENOTDIR;
    if (e.type_ == kFsTypeDir && (f & kInsReplaceDir) == 0) return ENOTEMPTY;
    resp.old_id_ = e.id_;
    resp.old_type_ = e.type_;
    resp.str_ = RowName(key, e);  // the replaced name, as it was spelled
    const clio::run::u64 victim = e.id_;
    e.id_ = req.id_;
    e.type_ = req.type_;
    e.spelling_ = RowSpelling(key, req.leaf_);
    b.mtime_ = NowNs();
    dl.ops_.push_back({key, true, e});
    KeepUndoLocked(slot, RecordChangeLocked(slot, dl, true), std::move(undo));
    if ((f & kInsNoTagName) == 0) {
      PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(victim),
                  FsTagName(resp.str_, victim), std::string(),
                  clio::cte::core::kNameVerFirst);
      PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(e.id_), tn,
                  std::string(), clio::cte::core::kNameVerFirst);
    }
    resp.id_ = req.id_;
    resp.type_ = req.type_;
    resp.attr_.id_ = b.dir_;
    return 0;
  }
  InodeRow e;
  e.id_ = req.id_;
  e.type_ = req.type_;
  e.spelling_ = RowSpelling(key, req.leaf_);
  e.state_ = (f & kInsPending) ? kRowPending : kRowLive;
  b.rows_[key] = e;
  const bool live = e.state_ == kRowLive;
  if (live) b.mtime_ = NowNs();
  dl.ops_.push_back({key, true, e});
  KeepUndoLocked(slot, RecordChangeLocked(slot, dl, live), std::move(undo));
  if (live && (f & kInsNoTagName) == 0) {
    // A new inode's first name (a link of an existing inode is inserted
    // kInsNoTagName and published by Link with its own version).
    PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(e.id_), tn,
                std::string(), clio::cte::core::kNameVerFirst);
  }
  resp.id_ = e.id_;
  resp.type_ = e.type_;
  resp.created_ = 1;
  resp.attr_.id_ = b.dir_;
  return 0;
}

/** Whether a row operation is a probe that must tell "no such name" from "no
 *  block" (kNoTableBlock). */
static bool IsCarefulProbe(clio::run::u32 op, const Runtime::FsReq &req) {
  constexpr clio::run::u32 kCareful = kRmProbe | kRmFailBusy;
  return op == kTableRemove && (req.flags_ & kCareful) == kCareful;
}

int Runtime::RemoveRowLocked(TableBlockSlot &slot, const FsReq &req,
                             FsResp &resp) {
  const clio::run::u32 f = req.flags_;
  InodeTableBlock &b = slot.blk_;
  const std::string key = KeyOf(req.leaf_);
  auto it = b.rows_.find(key);
  if (it == b.rows_.end()) return ENOENT;
  InodeRow &e = it->second;
  const bool mine = req.id_ != 0 && e.id_ == req.id_;
  if ((f & kRmProbe) != 0) {
    if ((f & kRmFailBusy) != 0 && mine && e.state_ != kRowLive) return EBUSY;
    return (e.state_ == kRowLive && (req.id_ == 0 || mine)) ? 0 : ENOENT;
  }
  TableDelta dl;
  if ((f & kRmRestore) != 0) {
    if (mine && e.state_ == kRowLeaving) {
      e.state_ = kRowLive;
      dl.ops_.push_back({key, true, e});
      RecordChangeLocked(slot, dl, false);
    }
    return 0;
  }
  if (req.id_ != 0 && !mine) return ENOENT;  // replaced underneath us
  if (e.state_ == kRowPending && mine) {  // abort a reservation
    InodeRow gone_row;
    gone_row.type_ = e.type_;  // holders bump generations by the type
    gone_row.id_ = e.id_;      // and revoke a removed directory's leases
    b.rows_.erase(it);
    dl.ops_.push_back({key, false, gone_row});
    RecordChangeLocked(slot, dl, false);
    return 0;
  }
  // A leaving row may only be finished by the operation that marked it
  // (which names the id); everyone else waits for the outcome.
  if (e.state_ != kRowLive && !(e.state_ == kRowLeaving && mine &&
                                (f & kRmMarkLeaving) == 0)) {
    return (f & kRmFailBusy) ? EBUSY : kFsRetry;
  }
  if ((f & kRmNonDir) != 0 && e.type_ == kFsTypeDir) return EISDIR;
  if ((f & kRmDirOnly) != 0 && e.type_ != kFsTypeDir) return ENOTDIR;
  resp.old_id_ = e.id_;
  resp.old_type_ = e.type_;
  resp.attr_.id_ = b.dir_;
  resp.str_ = RowName(key, e);  // the removed name, as it was spelled
  RowUndo undo = UndoOf(b, key);
  if ((f & kRmMarkLeaving) != 0) {
    e.state_ = kRowLeaving;
    dl.ops_.push_back({key, true, e});
    KeepUndoLocked(slot, RecordChangeLocked(slot, dl, false), std::move(undo));
    return 0;
  }
  // Undone, a leaving row is live again: nobody else would restore it.
  undo.prev_.state_ = kRowLive;
  const clio::run::u64 gone = e.id_;
  InodeRow gone_row;
  gone_row.type_ = e.type_;  // holders bump generations by the type
  gone_row.id_ = e.id_;      // and revoke a removed directory's leases
  b.rows_.erase(it);
  b.mtime_ = NowNs();
  dl.ops_.push_back({key, false, gone_row});
  KeepUndoLocked(slot, RecordChangeLocked(slot, dl, true), std::move(undo));
  if ((f & kRmNoTagName) == 0) {
    // Unlink and rmdir remove kRmNoTagName and publish with the version
    // their inode-owner call gives them; this is for any other caller.
    PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(gone),
                FsTagName(resp.str_, gone), std::string(),
                clio::cte::core::kNameVerFirst);
  }
  return 0;
}

int Runtime::RespellRowLocked(TableBlockSlot &slot, const FsReq &req,
                              FsResp &resp) {
  InodeTableBlock &b = slot.blk_;
  const std::string key = KeyOf(req.leaf_);
  auto it = b.rows_.find(key);
  if (it == b.rows_.end()) return ENOENT;
  InodeRow &e = it->second;
  if (req.id_ != 0 && e.id_ != req.id_) return ENOENT;  // replaced meanwhile
  if (e.state_ != kRowLive) {
    return (req.flags_ & kInsFailBusy) ? EBUSY : kFsRetry;
  }
  resp.id_ = e.id_;
  resp.type_ = e.type_;
  resp.attr_.id_ = b.dir_;
  resp.str_ = RowName(key, e);  // the spelling it had
  const std::string spelling = RowSpelling(key, req.leaf_);
  if (spelling == e.spelling_) return 0;  // already spelled so
  RowUndo undo = UndoOf(b, key);
  e.spelling_ = spelling;
  b.mtime_ = NowNs();
  TableDelta dl;
  dl.ops_.push_back({key, true, e});
  KeepUndoLocked(slot, RecordChangeLocked(slot, dl, true), std::move(undo));
  return 0;
}

clio::run::TaskResume Runtime::RowMutation(clio::run::u32 op,
                                           const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, req.block_) != container_id_) {
    SuspectHome(BlockHome(req.dir_id_, req.block_));
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  // kInsCreateOpen: create and open the new file inode here first (its
  // record stored and mirrored before its name exists, as in the two-step
  // create). Only this container's own ids: anything else is the sender's
  // to do in two steps, with nothing stored here.
  FsResp opened;
  bool kept = false;  // the record is an earlier attempt's
  const bool create_open =
      op == kTableInsert && (req.flags_ & kInsCreateOpen) != 0;
  if (create_open) {
    if (req.id_ == 0 || InodeOwner(req.id_) != container_id_) {
      resp.rc_ = static_cast<clio::run::u32>(kFsNoCombine);
      CLIO_CO_RETURN;
    }
    FsReq c;
    c.id_ = req.id_;
    c.mode_ = req.mode_;
    c.dir_ = FsJoin(req.dir_, req.leaf_);
    c.writer_ = req.writer_;  // the creator's handle, when it writes
    c.birth_ = req.birth_;
    int orc = 0;
    CLIO_CO_AWAIT(InodeCreateOpen(c, opened, orc, &kept));
    if (orc != 0) {
      resp.unsure_ = kept ? 1 : 0;  // that attempt may have named it
      resp.rc_ = static_cast<clio::run::u32>(
          orc == kFsRedirect ? kFsNoCombine : orc);
      CLIO_CO_RETURN;
    }
  }
  CLIO_CO_AWAIT(RowMutationBody(op, req, resp));
  if (create_open && resp.rc_ == EIO) {
    HLOG(kWarning, "filesystem: naming new inode {} in directory {} block {} "
         "fails (the block's home is container {})", req.id_, req.dir_id_,
         req.block_, NaturalBlockOwner(req.dir_id_, req.block_));
  }
  while (create_open && CreateHeld("named")) {
    CLIO_CO_AWAIT(clio::run::yield(50000.0));
  }
  if (create_open) {
    if (resp.rc_ == 0 && resp.created_ != 0 && resp.id_ == req.id_) {
      RegisterCreatorCopy(req, &opened);
      resp.opened_ = EncodeResp(opened);
    } else {
      // The name went elsewhere (or the insert failed): the inode was never
      // published; take it back so the sender's retry starts clean. An
      // earlier attempt's stays, as its name may be on disk: a leak at worst.
      FsReq d;
      d.id_ = req.id_;
      d.a_ = opened.handle_;
      if (resp.unsure_ != 0 || kept) d.flags_ = kDiscardKeepRecord;
      CLIO_CO_AWAIT(InodeDiscard(d));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RegisterCreatorCopy(const FsReq &req, FsResp *opened) {
  opened->reg_ = 0;
  if (req.b_ == 0) return;  // the creator keeps no copy
  const clio::run::u32 who = static_cast<clio::run::u32>(req.b_ - 1);
  if (who == container_id_) return;
  auto fi = FindInode(req.id_);
  if (fi == nullptr) return;
  std::lock_guard<std::mutex> g(meta_mu_);
  // As a stat that caches (kShardInodeStat): every later change reaches the
  // creator's copy before it is acknowledged.
  fi->holders_[who] = reg_seq_++;
  fi->holder_lease_ms_[who] = SteadyMs() + kCacheLeaseMs + kCacheLeaseSlackMs;
  InodeAttrLocked(*fi, &opened->attr_);
  opened->reg_ = fi->push_seq_ + 1;  // + 1: 0 means "not registered"
}

bool Runtime::ListedHomeLocked(const TableBlockSlot &slot) {
  if (!slot.home_) return false;
  auto it = blocks_.find(TableBlockKey{slot.blk_.dir_, slot.blk_.index_});
  return it != blocks_.end() && it->second.get() == &slot;
}

bool Runtime::ServedHereLocked(const TableBlockSlot &slot) {
  return ListedHomeLocked(slot) &&
         BlockHome(slot.blk_.dir_, slot.blk_.index_) == container_id_;
}

bool Runtime::TestPoint(const char *point) {
  static const char *const path = std::getenv("CLIO_TEST_STANDIN_FILE");
  if (path == nullptr || *path == '\0') return false;
  std::ifstream in(path);
  std::string named;
  return in >> named && named == point;
}

clio::run::TaskResume Runtime::TestHoldStandIn(const char *point,
                                               clio::run::u32 natural) {
  CLIO_TASK_BODY_BEGIN
  if (natural != container_id_) {
    const clio::run::u64 t0 = SteadyMs();
    const bool until_home = std::string(point) == "row";
    // Bounded, in case the file is forgotten.
    while (SteadyMs() - t0 < 90000 && TestPoint(point) &&
           !(until_home &&
             clio::cte::core::ContainerNodeAlive(pool_id_, natural))) {
      CLIO_CO_AWAIT(clio::run::yield(20000.0));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CallBlockHome(clio::run::u64 dir,
                                             clio::run::u32 k,
                                             clio::run::u32 op,
                                             const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  HomeMovedWait moved;
  for (;;) {
    bool not_owner = false;
    CLIO_CO_AWAIT(
        CallShard(BlockHome(dir, k), op, req, resp, nullptr, &not_owner));
    if (!not_owner &&
        resp.rc_ != static_cast<clio::run::u32>(kFsRedirect)) {
      CLIO_CO_RETURN;
    }
    if (!moved.AskAgain("directory", dir)) break;
    CLIO_CO_AWAIT(clio::run::yield(kHomeMovedPollUs));
  }
  resp.rc_ = EIO;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int Runtime::ChangeRowLocked(clio::run::u32 op, TableBlockSlot &slot,
                             const FsReq &req, FsResp &resp) {
  int rc = 0;
  // A requester that caches this block takes its change in the reply.
  slot.mutator_ = MutationSourceLocked(slot, req);
  if (op == kTableInsert) {
    rc = InsertRowLocked(slot, req, resp);
  } else if (op == kTableRemove) {
    rc = RemoveRowLocked(slot, req, resp);
  } else {
    rc = RespellRowLocked(slot, req, resp);
  }
  slot.mutator_ = kBatchLocal;
  return rc;
}

clio::run::TaskResume Runtime::RowMutationBody(clio::run::u32 op,
                                               const FsReq &req,
                                               FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  // CLIO_EVLAT: this container is the block's home. fs_row_exec is the whole
  // mutation from here; row_ev collects its waits (fs_row_wait).
  ev::ScopedSpan ev_exec(ev::kFsRowExec);
  RowEvlat row_ev;
  RowEvlat *const evp = ev::On() ? &row_ev : nullptr;
  std::shared_ptr<TableBlockSlot> slot;
  int rc = 0;
  CLIO_CO_AWAIT(TestHoldStandIn(
      "row", NaturalBlockOwner(req.dir_id_, req.block_)));
  const unsigned long long ev_l0 = ev::Now();
  CLIO_CO_AWAIT(LoadBlock(req.dir_id_, req.block_, slot, rc));
  ev::Span(ev::kFsRowLoad, ev_l0, ev::Now());
  if (rc != 0) {
    if (rc == ENOENT && IsCarefulProbe(op, req)) rc = kNoTableBlock;
    resp.rc_ = static_cast<clio::run::u32>(rc);
    CLIO_CO_RETURN;
  }
  while (req.leaf_.rfind("held_", 0) == 0 && CreateHeld("located")) {
    CLIO_CO_AWAIT(clio::run::yield(50000.0));
  }
  const clio::run::u64 h = TableHash(KeyOf(req.leaf_));
  clio::run::u64 before = 0, after = 0;
  bool unsettled = false;  // an insert, and changes of the block are under way
  for (;;) {
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      before = slot->blk_.version_;
      if (!ServedHereLocked(*slot)) {
        // During a wait above the home came back, or this home dropped the
        // block to load it again. A change made to this copy would be
        // acknowledged and lost (#1683).
        HLOG(kWarning, "filesystem: directory {} block {} was dropped here "
             "while a change waited; the change goes to its home, container "
             "{}", req.dir_id_, req.block_,
             BlockHome(req.dir_id_, req.block_));
        rc = kFsRedirect;
      } else if (!BlockOwnsKey(slot->blk_, h)) {
        rc = kFsRedirect;  // it split: the caller re-walks
      } else if (slot->splitting_) {
        rc = kFsRetry;
      } else {
        rc = ChangeRowLocked(op, *slot, req, resp);
      }
      after = slot->blk_.version_;
      unsettled = op == kTableInsert && slot->durable_version_ < after;
    }
    if (rc != kFsRetry) break;
    const unsigned long long ev_y0 = ev::Now();
    CLIO_CO_AWAIT(clio::run::yield(50));
    if (ev_y0 != 0) row_ev.wait_cyc_ += clio::run::CycleNow() - ev_y0;
  }
  // An insert that found the name taken answers for a row that may not be
  // written yet: it waits for that row's commit, which can still fail. And for
  // its push: the requester's own copy may still lack the row, and an open
  // that had just succeeded there was followed by a stat that found no file.
  if (after != before || (unsettled && (rc == 0 || rc == EEXIST))) {
    int crc = 0;
    bool unsure = false;
    CLIO_CO_AWAIT(CommitBlock(slot, after, crc, evp, &unsure));
    if (crc != 0) {
      rc = crc;
      resp.unsure_ = unsure ? 1 : 0;
    }
  }
  if (rc == 0 && after != before && op == kTableRespell) {
    // req.b_: the version RespellName stamped at the inode's owner; none
    // (unordered) when the owner could not be reached.
    PublishName(clio::cte::core::TagNameOp::kRename, FsUnpack(resp.id_),
                FsTagName(resp.str_, resp.id_),
                FsTagName(req.leaf_, resp.id_),
                req.b_ >= 2 ? req.b_ : clio::cte::core::kNameVerNone);
  }
  // One sample per mutation that reached its block, 0 included.
  ev::Add(ev::kFsRowWait, row_ev.wait_cyc_);
  resp.rc_ = static_cast<clio::run::u32>(rc);
  // The row's CTE tag name changes before the operation returns, so a later
  // operation on the inode always follows it.
  // Sent in the background, in order (KickNameFlush): the CTE's tag-name
  // index trails the namespace by about one round trip. POSIX access never
  // reads it; CTE-API name lookups may briefly miss a just-created name.
  KickNameFlush();
  if (rc == 0 && op == kTableInsert) {
    const unsigned long long ev_s0 = ev::Now();
    CLIO_CO_AWAIT(SplitBlock(slot));
    ev::Span(ev::kFsRowSplit, ev_s0, ev::Now());
  }
  {
    // Whatever the requester's copy was not pushed -- this change, and any
    // earlier one whose reply may not have arrived -- goes back with this.
    std::lock_guard<std::mutex> g(ns_mu_);
    AttachOwedLocked(*slot, req, resp);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Splits
// ===========================================================================

bool Runtime::SplitDueLocked(const TableBlockSlot &slot) {
  const InodeTableBlock &b = slot.blk_;
  return slot.home_ && !slot.splitting_ && !b.sealed_ &&
         b.rows_.size() > split_entries_ && b.depth_ < kTableMaxDepth &&
         SteadyMs() >= slot.split_retry_ms_;
}

bool Runtime::PlanSplitLocked(const TableBlockSlot &slot,
                              InodeTableBlock *child, BlockCommit *c) {
  const InodeTableBlock &b = slot.blk_;
  const clio::run::u32 d = b.depth_;
  TableDelta dl;
  for (const auto &kv : b.rows_) {
    if (((TableHash(kv.first) >> d) & 1ULL) == 0) continue;
    // An operation in flight on this name finishes here first.
    if (kv.second.state_ != kRowLive) return false;
    child->rows_[kv.first] = kv.second;
    dl.ops_.push_back({kv.first, false, InodeRow()});
  }
  child->dir_ = b.dir_;
  child->index_ = b.index_ + (1u << d);
  child->born_ = child->depth_ = d + 1;
  // Counts on from this block's: the new half of a later split of it is newer
  // than that of an earlier one, whoever made them (PlaceNewBlock, #1768).
  child->version_ = b.version_ + 1;
  child->mtime_ = b.mtime_;
  dl.dir_ = b.dir_;
  dl.index_ = b.index_;
  dl.base_version_ = b.version_;
  dl.new_version_ = b.version_ + 1;
  dl.depth_ = d + 1;
  dl.mtime_ = b.mtime_;
  dl.sealed_ = b.sealed_;
  InodeTableBlock after = b;
  ApplyTableOps(&after, dl);
  c->dir_ = b.dir_;
  c->index_ = b.index_;
  c->version_ = dl.new_version_;
  c->blob_ = MakeImageWrite(after);  // a split rewrites the block whole
  c->deltas_.push_back(std::move(dl));
  return true;
}

clio::run::TaskResume Runtime::SplitBlock(std::shared_ptr<TableBlockSlot> slot) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 v = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (!SplitDueLocked(*slot)) CLIO_CO_RETURN;
    slot->splitting_ = true;  // row changes wait from here on
    v = slot->blk_.version_;
  }
  // Only rows that are on disk move: one whose write fails is taken back
  // here, and must not live on in the new block.
  int rc = 0;
  CLIO_CO_AWAIT(CommitBlock(slot, v, rc));
  InodeTableBlock child;
  BlockCommit c;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (rc != 0 || slot->committing_ || slot->persist_dirty_ ||
        !slot->unpushed_.empty() || !PlanSplitLocked(*slot, &child, &c)) {
      slot->splitting_ = false;
      CLIO_CO_RETURN;
    }
    slot->committing_ = true;
  }
  // The new block is written by its own home before the old one lets go:
  // until the old block's depth changes nobody routes to the new one, so a
  // crash in between leaves an unreachable orphan, never a lost row.
  FsReq ir;
  ir.dir_id_ = child.dir_;
  ir.block_ = child.index_;
  ir.str_ = EncodeTableBlock(child, false);
  FsResp irr;
  CLIO_CO_AWAIT(TestHoldStandIn("install",
                                NaturalBlockOwner(c.dir_, c.index_)));
  CLIO_CO_AWAIT(CallShard(BlockHome(child.dir_, child.index_),
                          kTableInstall, ir, irr));
  CLIO_CO_AWAIT(TestHoldStandIn("split", NaturalBlockOwner(c.dir_, c.index_)));
  rc = static_cast<int>(irr.rc_);
  if (rc == 0) {
    // The home came back during the install and may have changed the block:
    // written from here, our image would undo that (#1683).
    std::lock_guard<std::mutex> g(ns_mu_);
    if (!ServedHereLocked(*slot)) rc = kFsRedirect;
  }
  // Then the old block's new image, before this home acts on it: a name
  // created in the new block is reachable only through that image (#1671).
  const bool installed = rc == 0;
  if (installed) {
    CLIO_CO_AWAIT(WriteCommitRecords(c.dir_, c.index_, c.blob_, c.deltas_, rc));
  }
  if (rc == 0) {
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      ApplyTableOps(&slot->blk_, c.deltas_[0]);
      BumpForChange(c.deltas_[0]);
      SettleBlobWriteLocked(*slot, c.blob_, 0);
      slot->splitting_ = false;
    }
    FsReq pr;
    std::vector<clio::run::u32> gone;
    if (StartCommitPush(*slot, &c, &pr)) {
      CLIO_CO_AWAIT(PushToHolders(kTablePush, pr, c.push_.holders_,
                                  c.push_.leases_, &gone, &c.push_.own_));
    }
    SettleCommit(*slot, c, gone);
    CLIO_CO_RETURN;
  }
  HLOG(kWarning, "filesystem: splitting inode-table block {}/{} failed "
       "(rc {}); it stays whole", c.dir_, c.index_, rc);
  v = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    constexpr clio::run::u64 kSplitRetryMs = 1000;
    slot->split_retry_ms_ = SteadyMs() + kSplitRetryMs;
    if (installed && !c.blob_.refused_) {
      // The new image may be on disk. Both images name every row, but the
      // next change goes to this block: write it whole again first.
      SettleBlobWriteLocked(*slot, c.blob_, rc);
      v = RecordChangeLocked(*slot, TableDelta(), true);
    }
    slot->committing_ = false;
    slot->splitting_ = false;
  }
  if (v != 0) CLIO_CO_AWAIT(CommitBlock(slot, v, rc));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::ForgetNewBlock(const std::shared_ptr<TableBlockSlot> &slot) {
  std::lock_guard<std::mutex> g(ns_mu_);
  const TableBlockKey key{slot->blk_.dir_, slot->blk_.index_};
  auto it = blocks_.find(key);
  if (it != blocks_.end() && it->second == slot) blocks_.erase(it);
  flush_owed_.erase(key);
}

clio::run::TaskResume Runtime::PlaceNewBlock(
    std::shared_ptr<TableBlockSlot> slot, const InodeTableBlock *stored,
    int &rc) {
  CLIO_TASK_BODY_BEGIN
  const TableBlockKey key{slot->blk_.dir_, slot->blk_.index_};
  slot->home_ = true;
  slot->persist_dirty_ = true;
  slot->blob_image_due_ = true;
  for (;;) {
    bool busy = false;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      if (BlockHome(key.dir_, key.index_) != container_id_) {
        // Moved during a wait: whoever serves it now may have changed it.
        rc = kFsRedirect;
        CLIO_CO_RETURN;
      }
      auto it = blocks_.find(key);
      if (it != blocks_.end()) busy = it->second->committing_;
      if ((stored != nullptr && !MayReplaceBlock(*stored, slot->blk_)) ||
          (it != blocks_.end() &&
           !MayReplaceBlock(it->second->blk_, slot->blk_))) {
        rc = EEXIST;
        CLIO_CO_RETURN;
      }
      if (!busy) blocks_[key] = slot;
    }
    if (!busy) break;
    // An older one is being written: ours must reach the disk after it.
    CLIO_CO_AWAIT(clio::run::yield(kLoadPollUs));
  }
  CLIO_CO_AWAIT(CommitBlock(slot, slot->blk_.version_, rc));
  if (rc != 0) ForgetNewBlock(slot);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InstallBlock(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  auto slot = std::make_shared<TableBlockSlot>();
  if (!DecodeTableBlock(req.str_.data(), req.str_.size(), &slot->blk_)) {
    resp.rc_ = EINVAL;
    CLIO_CO_RETURN;
  }
  if (BlockHome(slot->blk_.dir_, slot->blk_.index_) != container_id_) {
    SuspectHome(BlockHome(slot->blk_.dir_, slot->blk_.index_));
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  // Evicted, or not loaded since a restart: only the disk knows it.
  InodeTableBlock stored;
  int rc = 0;
  CLIO_CO_AWAIT(ReadBlockBlob(slot->blk_.dir_, slot->blk_.index_, &stored, rc,
                              nullptr));
  const bool on_disk = rc == 0;
  if (rc == ENOENT) rc = 0;
  if (rc == 0) {
    CLIO_CO_AWAIT(PlaceNewBlock(slot, on_disk ? &stored : nullptr, rc));
  }
  if (rc == EEXIST) {
    HLOG(kWarning, "filesystem: a late split of directory {} would replace "
         "block {} with one that is not newer (version {}): refused",
         slot->blk_.dir_, slot->blk_.index_, slot->blk_.version_);
  }
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Directory lifecycle: mkdir, rmdir, attributes
// ===========================================================================

clio::run::TaskResume Runtime::CreateTable(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, 0) != container_id_) {
    SuspectHome(BlockHome(req.dir_id_, 0));
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  if ((req.flags_ & kCreateRepair) != 0) {
    // Only when truly missing (a crash between rmdir's halves left the
    // parent's row but not the table).
    CLIO_CO_AWAIT(RepairTable(req, resp));
    CLIO_CO_RETURN;
  }
  int rc = 0;
  CLIO_CO_AWAIT(MakeTable(req.dir_id_, rc));
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MakeTable(clio::run::u64 dir, int &rc) {
  CLIO_TASK_BODY_BEGIN
  auto slot = std::make_shared<TableBlockSlot>();
  InodeTableBlock &b = slot->blk_;
  b.dir_ = dir;
  b.version_ = 1;
  b.mtime_ = NowNs();
  rc = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(TableBlockKey{b.dir_, 0});
    if (it != blocks_.end() && it->second->home_ &&
        BlockHome(b.dir_, 0) == container_id_) {
      // Made meanwhile, by another repair or this message's first copy: it
      // may hold names already, and an empty one would replace it (#1768).
      CLIO_CO_RETURN;
    }
  }
  // kFsRedirect: the home came back during the load and may have made the
  // table, with names in it (#1683).
  CLIO_CO_AWAIT(PlaceNewBlock(slot, nullptr, rc));
  if (rc == EEXIST) rc = 0;  // made meanwhile, and changed since
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SealBlock(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, req.block_) != container_id_) {
    SuspectHome(BlockHome(req.dir_id_, req.block_));
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  std::shared_ptr<TableBlockSlot> slot;
  int rc = 0;
  CLIO_CO_AWAIT(LoadBlock(req.dir_id_, req.block_, slot, rc));
  if (rc != 0) {
    resp.rc_ = static_cast<clio::run::u32>(rc);
    CLIO_CO_RETURN;
  }
  clio::run::u64 v = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (!ServedHereLocked(*slot)) {
      resp.rc_ = kFsRedirect;  // as in RowMutationBody
      CLIO_CO_RETURN;
    }
    InodeTableBlock &b = slot->blk_;
    resp.str_ = EncIndices(ChildBlocks(b));
    const bool seal = req.a_ != 0;
    if (seal && (!b.rows_.empty() || slot->splitting_)) {
      rc = ENOTEMPTY;  // pending rows (a mkdir inside) count too
      // #1029: rows a listing does NOT show (pending reservations,
      // leaving halves of a rename) or a split in flight make an rmdir fail
      // after rm -r removed everything it was shown. Name them.
      size_t hidden = 0;
      std::string names;
      for (const auto &kv : b.rows_) {
        if (kv.second.state_ == kRowLive &&
            kv.first.rfind(".fuse_hidden", 0) != 0) {
          continue;
        }
        ++hidden;
        if (names.size() < 512) {
          names += kv.first + "(state " +
                   std::to_string(static_cast<int>(kv.second.state_)) + ") ";
        }
      }
      if (hidden != 0 || slot->splitting_) {
        HLOG(kError, "filesystem: rmdir of dir {} block {} refused for "
             "{} unlisted entr(ies), splitting={}: {}", req.dir_id_,
             req.block_, hidden, slot->splitting_, names);
      }
    } else if (b.sealed_ != seal) {
      RowUndo undo = UndoOf(b, std::string());
      undo.seal_ = true;
      b.sealed_ = seal;
      slot->blob_image_due_ = true;  // seal/unseal rewrites the block whole
      v = RecordChangeLocked(*slot, TableDelta(), false);
      // An unseal stays: the rmdir that sealed the block is over.
      if (seal) KeepUndoLocked(*slot, v, std::move(undo));
    }
  }
  if (v != 0) CLIO_CO_AWAIT(CommitBlock(slot, v, rc));
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DropBlock(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  std::vector<clio::run::u32> holders;
  std::vector<clio::run::u64> leases;
  std::shared_ptr<TableBlockSlot> sealed;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
    if (it != blocks_.end() && it->second->home_) {
      if (!it->second->blk_.sealed_) {
        resp.rc_ = EBUSY;
        CLIO_CO_RETURN;
      }
      PushTargetsLocked(*it->second, false, &holders, &leases);
      sealed = it->second;
    }
  }
  // The sealed block stays cached until its blob is gone: a racing create
  // finds it sealed (ENOENT), and no load can bring back the blob's
  // unsealed image in the meantime.
  {
    auto d = meta_.AsyncDelBlob(FsUnpack(req.dir_id_),
                                TableBlockName(req.block_),
                                clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(d);
  }
  if (sealed != nullptr) {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
    if (it != blocks_.end() && it->second == sealed) {
      blocks_.erase(it);
      BumpDirGone(req.dir_id_);
    }
  }
  if (!holders.empty()) {
    TableDelta x;
    x.kind_ = TableDeltaKind::kDrop;
    x.dir_ = req.dir_id_;
    x.index_ = req.block_;
    std::vector<TableDelta> one;
    one.push_back(x);
    FsReq pr;
    pr.str_ = EncodeTableDeltas(one);
    std::vector<clio::run::u32> gone;
    CLIO_CO_AWAIT(PushToHolders(kTablePush, pr, holders, leases, &gone));
  }
  resp.rc_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SealTable(clio::run::u64 dir, bool seal,
                                         int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  std::vector<clio::run::u32> todo{0}, sealed;
  while (!todo.empty()) {
    const clio::run::u32 k = todo.back();
    todo.pop_back();
    FsReq r;
    r.dir_id_ = dir;
    r.block_ = k;
    r.a_ = seal ? 1 : 0;
    FsResp resp;
    CLIO_CO_AWAIT(CallBlockHome(dir, k, kTableSeal, r, resp));
    if (resp.rc_ == ENOENT && seal && k == 0) {
      // The caller has its name, so the directory exists and lost its table.
      // Make that again, or say why not: never "no such file" (#1745).
      FsReq t;
      t.dir_id_ = dir;
      t.flags_ = kCreateRepair;
      FsResp tr;
      CLIO_CO_AWAIT(CallBlockHome(dir, 0, kTableCreate, t, tr));
      resp = tr;
      if (tr.rc_ == 0) {
        FsResp again;
        CLIO_CO_AWAIT(CallBlockHome(dir, 0, kTableSeal, r, again));
        resp = again;
      }
    }
    if (resp.rc_ != 0 && seal) {
      rc = static_cast<int>(resp.rc_);
      break;
    }
    sealed.push_back(k);
    for (clio::run::u32 c : DecIndices(resp.str_)) todo.push_back(c);
  }
  if (rc != 0) {
    // Not empty (or unreachable): undo the seals that took.
    for (clio::run::u32 k : sealed) {
      FsReq r;
      r.dir_id_ = dir;
      r.block_ = k;
      r.a_ = 0;
      FsResp resp;
      CLIO_CO_AWAIT(CallBlockHome(dir, k, kTableSeal, r, resp));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DropTable(clio::run::u64 dir) {
  CLIO_TASK_BODY_BEGIN
  std::vector<clio::run::u32> blocks;
  int rc = 0;
  CLIO_CO_AWAIT(TableBlocks(dir, &blocks, rc));
  for (clio::run::u32 k : blocks) {
    FsReq r;
    r.dir_id_ = dir;
    r.block_ = k;
    FsResp resp;
    CLIO_CO_AWAIT(CallBlockHome(dir, k, kTableDrop, r, resp));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Reads through the cache
// ===========================================================================

clio::run::TaskResume Runtime::TableBlocks(clio::run::u64 dir,
                                           std::vector<clio::run::u32> *out,
                                           int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  out->clear();
  std::vector<clio::run::u32> todo{0};
  std::unordered_set<clio::run::u32> seen;
  std::string shape;  // index:born-depth of every block, for the error below
  while (!todo.empty()) {
    const clio::run::u32 k = todo.back();
    todo.pop_back();
    if (!seen.insert(k).second) {
      // Each block has exactly one parent in the split tree; reaching one
      // twice means two blocks disagree about who owns which names.
      HLOG(kError, "filesystem: directory {} has a corrupt split tree "
           "(block {} reached twice): {}", dir, k, shape);
      rc = EIO;
      CLIO_CO_RETURN;
    }
    std::shared_ptr<TableBlockSlot> slot;
    CLIO_CO_AWAIT(LoadBlock(dir, k, slot, rc));
    if (rc != 0) CLIO_CO_RETURN;
    out->push_back(k);
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      const InodeTableBlock &b = slot->blk_;
      shape += std::to_string(b.index_) + ":" + std::to_string(b.born_) + "-" +
               std::to_string(b.depth_) + " ";
      for (clio::run::u32 c : ChildBlocks(b)) todo.push_back(c);
    }
    // Cached blocks load without suspending: let a large listing share the
    // worker.
    if (out->size() % 64 == 0) CLIO_CO_AWAIT(clio::run::yield(1.0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

size_t Runtime::ScanBlocksPerTask(clio::run::u32 split_entries) {
  const size_t split = std::max<clio::run::u32>(split_entries, 1);
  return std::max<size_t>(1, static_cast<size_t>(kScanTaskEntries) / split);
}

clio::run::TaskResume Runtime::CollectBlocks(
    clio::run::u64 dir, std::vector<clio::run::u32> *out, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  out->clear();
  // A block's children are known only once it is loaded, so the tree is
  // walked one level at a time. A level's blocks hold at most
  // split_entries_ rows each: a level that could exceed kScanTaskEntries is
  // loaded by subtasks first, and the walk below then finds every block cached.
  std::vector<clio::run::u32> level{0};
  std::unordered_set<clio::run::u32> seen;
  std::string shape;  // index:born-depth of every block, for the error below
  while (!level.empty()) {
    if (static_cast<clio::run::u64>(level.size()) * split_entries_ >
        kScanTaskEntries) {
      CLIO_CO_AWAIT(LoadBlocksConcurrently(dir, level, rc));
      if (rc != 0) CLIO_CO_RETURN;
    }
    std::vector<clio::run::u32> next;
    for (clio::run::u32 k : level) {
      if (!seen.insert(k).second) {
        // Each block has exactly one parent in the split tree; reaching one
        // twice means two blocks disagree about who owns which names.
        HLOG(kError, "filesystem: directory {} has a corrupt split tree "
             "(block {} reached twice): {}", dir, k, shape);
        rc = EIO;
        CLIO_CO_RETURN;
      }
      std::shared_ptr<TableBlockSlot> slot;
      CLIO_CO_AWAIT(LoadBlock(dir, k, slot, rc));
      if (rc != 0) CLIO_CO_RETURN;
      out->push_back(k);
      {
        std::lock_guard<std::mutex> g(ns_mu_);
        const InodeTableBlock &b = slot->blk_;
        shape += std::to_string(b.index_) + ":" + std::to_string(b.born_) +
                 "-" + std::to_string(b.depth_) + " ";
        for (clio::run::u32 c : ChildBlocks(b)) next.push_back(c);
      }
      if (out->size() % 64 == 0) CLIO_CO_AWAIT(clio::run::yield(1.0));
    }
    level = std::move(next);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadBlocksConcurrently(
    clio::run::u64 dir, const std::vector<clio::run::u32> &blocks, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  const size_t per_task = ScanBlocksPerTask(split_entries_);
  // Every subtask is sent before any reply is awaited, so they run on
  // whichever workers are free.
  std::vector<clio::run::Future<ShardOpTask>> inflight;
  for (size_t i = 0; i < blocks.size(); i += per_task) {
    const size_t end = std::min(blocks.size(), i + per_task);
    FsReq req;
    req.dir_id_ = dir;
    req.str_ = EncIndices(std::vector<clio::run::u32>(
        blocks.begin() + static_cast<std::ptrdiff_t>(i),
        blocks.begin() + static_cast<std::ptrdiff_t>(end)));
    inflight.push_back(SendShard(container_id_, kTableLoadBlocks, req));
  }
  for (auto &f : inflight) {
    CLIO_CO_AWAIT(f);
    FsResp resp;
    const bool ok = ReadShardResp(f, &resp);
    if (rc == 0) rc = ok ? static_cast<int>(resp.rc_) : EIO;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadBlockGroup(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  resp.rc_ = 0;
  for (clio::run::u32 k : DecIndices(req.str_)) {
    std::shared_ptr<TableBlockSlot> slot;
    int rc = 0;
    CLIO_CO_AWAIT(LoadBlock(req.dir_id_, k, slot, rc));
    if (rc != 0) {
      resp.rc_ = static_cast<clio::run::u32>(rc);
      break;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CollectDir(
    clio::run::u64 dir, std::vector<std::pair<std::string, InodeRow>> *out,
    clio::run::u64 *newest, int &rc) {
  CLIO_TASK_BODY_BEGIN
  // A listing is one snapshot of this node's copies of every block, taken
  // under one lock. Every change reaches the copies before its operation is
  // acknowledged, so at any instant they hold a prefix of each rename's
  // steps (mark leaving -> insert new -> remove old): a file then shows under
  // its old name, its new name, or both -- never neither -- and SnapshotDir
  // drops the leaving duplicate. Reading block by block instead let a
  // concurrent rename vanish from, or double in, a listing.
  for (int attempt = 0;; ++attempt) {
    out->clear();
    *newest = 0;
    std::vector<clio::run::u32> blocks;
    CLIO_CO_AWAIT(CollectBlocks(dir, &blocks, rc));
    if (rc != 0) CLIO_CO_RETURN;
    std::vector<std::shared_ptr<TableBlockSlot>> slots;
    for (clio::run::u32 k : blocks) {
      std::shared_ptr<TableBlockSlot> slot;
      CLIO_CO_AWAIT(LoadBlock(dir, k, slot, rc));
      if (rc != 0) CLIO_CO_RETURN;
      slots.push_back(std::move(slot));
    }
    if (SnapshotDir(dir, blocks, slots, out, newest)) break;
    if (attempt >= 8) {
      // Not "empty": an empty answer here made rm -r skip every child.
      HLOG(kError, "filesystem: listing directory {} kept racing block "
           "refetches; failing it EAGAIN", dir);
      out->clear();
      rc = EAGAIN;
      break;
    }
    // A copy was dropped for a refetch while we loaded the others: again.
    CLIO_CO_AWAIT(clio::run::yield(kLoadPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::SnapshotDir(
    clio::run::u64 dir, const std::vector<clio::run::u32> &blocks,
    const std::vector<std::shared_ptr<TableBlockSlot>> &slots,
    std::vector<std::pair<std::string, InodeRow>> *out,
    clio::run::u64 *newest) {
  std::lock_guard<std::mutex> g(ns_mu_);
  // Every copy must still be the cached one: a copy that missed a change is
  // dropped (and refetched) and no longer receives pushes.
  for (size_t i = 0; i < blocks.size(); ++i) {
    auto it = blocks_.find(TableBlockKey{dir, blocks[i]});
    if (it == blocks_.end() || it->second != slots[i]) return false;
  }
  std::map<std::string, InodeRow> names;  // a name split across blocks: once
  std::unordered_set<clio::run::u64> live_ids;
  for (const auto &slot : slots) {
    *newest = std::max(*newest, slot->blk_.mtime_);
    for (const auto &kv : slot->blk_.rows_) {
      if (kv.second.state_ == kRowPending) continue;
      names.emplace(kv.first, kv.second);
      if (kv.second.state_ == kRowLive) live_ids.insert(kv.second.id_);
    }
  }
  for (const auto &kv : names) {
    // A leaving name whose inode is already live under another name is a
    // rename caught mid-way: list the file once, under its new name.
    if (kv.second.state_ == kRowLeaving &&
        live_ids.count(kv.second.id_) != 0) {
      continue;
    }
    out->emplace_back(RowName(kv.first, kv.second), kv.second);
  }
  return true;
}

clio::run::TaskResume Runtime::CollectDirRange(
    clio::run::u64 dir, clio::run::u64 start_off, clio::run::u32 max_entries,
    std::vector<DirRangeEntry> *out, clio::run::u64 *next_off, int &rc) {
  CLIO_TASK_BODY_BEGIN
  out->clear();
  *next_off = kDirOffEnd;
  // Small or large is read off the root block: it has split root.depth_
  // times, so with an even hash the directory has about 2^depth_ blocks of at
  // most split_entries_ rows. Up to one scan task's worth of entries is
  // listed whole; a lopsided tree only makes that one reply larger.
  std::shared_ptr<TableBlockSlot> root;
  CLIO_CO_AWAIT(LoadBlock(dir, 0, root, rc));
  if (rc != 0) CLIO_CO_RETURN;
  clio::run::u32 root_depth = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    root_depth = root->blk_.depth_;
  }
  root.reset();  // CollectDir loads it again (see LoadBlock)
  const bool small = (1ULL << root_depth) * split_entries_ <= kScanTaskEntries;
  if (!small) {
    CLIO_CO_AWAIT(
        ScanDirRange(dir, start_off, max_entries, out, next_off, rc));
    CLIO_CO_RETURN;
  }
  // One snapshot of the whole directory, exactly what Readdir lists (a
  // rename in progress shows once), returned from start_off to the end.
  std::vector<std::pair<std::string, InodeRow>> listing;
  clio::run::u64 newest = 0;
  CLIO_CO_AWAIT(CollectDir(dir, &listing, &newest, rc));
  if (rc != 0) CLIO_CO_RETURN;
  out->reserve(listing.size());
  for (auto &kv : listing) {
    // The offset is the key's: every spelling of a name has one.
    const clio::run::u64 off = DirEntryOff(KeyOf(kv.first));
    if (off < start_off) continue;
    out->push_back(DirRangeEntry{off, std::move(kv.first), kv.second.id_,
                                 kv.second.type_});
  }
  SortDirRange(out);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ScanDirRange(
    clio::run::u64 dir, clio::run::u64 start_off, clio::run::u32 max_entries,
    std::vector<DirRangeEntry> *out, clio::run::u64 *next_off, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  // Whole blocks in offset order, each read under ns_mu_ on its own: unlike
  // CollectDir this is not one snapshot of the directory, so a rename caught
  // mid-way is not de-duplicated across blocks (see DirRangeScan).
  DirRangeScan scan(start_off, std::max<clio::run::u32>(max_entries, 1));
  TableSubtree sub;
  size_t loaded = 0;
  while (scan.Next(&sub)) {
    std::shared_ptr<TableBlockSlot> slot;
    CLIO_CO_AWAIT(LoadBlock(dir, sub.index_, slot, rc));
    if (rc != 0) CLIO_CO_RETURN;
    bool ok = false;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      ok = scan.Take(sub, slot->blk_);
    }
    if (!ok) {
      HLOG(kError, "filesystem: directory {} has a corrupt split tree "
           "(block {} is not the one born at depth {})", dir, sub.index_,
           sub.born_);
      rc = EIO;
      CLIO_CO_RETURN;
    }
    // Cached blocks load without suspending: let a long scan share the
    // worker.
    if (++loaded % 64 == 0) CLIO_CO_AWAIT(clio::run::yield(1.0));
  }
  scan.Finish();
  *out = std::move(scan.entries());
  *next_off = scan.next_off();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StatDir(clio::run::u64 dir, FsResp &resp,
                                       clio::run::u64 *lease) {
  CLIO_TASK_BODY_BEGIN
  std::vector<clio::run::u32> blocks;
  int rc = 0;
  // A step of a directory stat that took seconds, and which (rate-limited).
  auto slow_step = [&](const char *what, clio::run::u64 t0, int src) {
    const clio::run::u64 ms = SteadyMs() - t0;
    if (ms < 2000) return;
    static std::atomic<clio::run::u64> logged{0};
    if (logged.fetch_add(1) < 64) {
      HLOG(kWarning, "filesystem: stat of dir {} spent {} ms in {} (rc {})",
           dir, ms, what, src);
    }
  };
  const clio::run::u64 sd_t0 = SteadyMs();
  CLIO_CO_AWAIT(TableBlocks(dir, &blocks, rc));
  slow_step("TableBlocks", sd_t0, rc);
  clio::run::u64 newest = 0;
  for (size_t i = 0; rc == 0 && i < blocks.size(); ++i) {
    std::shared_ptr<TableBlockSlot> slot;
    const clio::run::u64 lb_t0 = SteadyMs();
    CLIO_CO_AWAIT(LoadBlock(dir, blocks[i], slot, rc));
    slow_step("LoadBlock", lb_t0, rc);
    if (rc != 0) break;
    std::lock_guard<std::mutex> g(ns_mu_);
    newest = std::max(newest, slot->blk_.mtime_);
    LowerLease(*slot, lease);
  }
  if (rc != 0) {
    resp = FsResp();
    resp.rc_ = static_cast<clio::run::u32>(rc);
    CLIO_CO_RETURN;
  }
  {
    const clio::run::u64 si_t0 = SteadyMs();
    CLIO_CO_AWAIT(StatInode(dir, resp, lease));
    slow_step("StatInode", si_t0, static_cast<int>(resp.rc_));
  }
  if (resp.rc_ != 0) CLIO_CO_RETURN;
  // Creates and removes change the table, not the record (writing the
  // record on every create would serialize a directory's creates on its
  // inode home): a row change after the last attribute change is the
  // directory's mtime and ctime.
  FsAttr &a = resp.attr_;
  if (newest > a.ctime_) a.mtime_ = a.ctime_ = newest;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WalkToBlock(clio::run::u64 dir,
                                           const std::string &key,
                                           std::shared_ptr<TableBlockSlot> &slot,
                                           int &rc, clio::run::u64 *lease) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 h = TableHash(key);
  clio::run::u32 k = 0;
  for (clio::run::u32 step = 0; step <= kTableMaxDepth + 1; ++step) {
    CLIO_CO_AWAIT(LoadBlock(dir, k, slot, rc));
    if (rc != 0) CLIO_CO_RETURN;
    clio::run::u32 next = 0;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      next = NextTableBlock(slot->blk_, h);
      LowerLease(*slot, lease);
    }
    if (next == k) CLIO_CO_RETURN;
    k = next;
  }
  rc = EIO;  // a split tree deeper than possible: corrupt block
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LookupRow(clio::run::u64 dir,
                                         const std::string &name,
                                         InodeRow &out, int &rc,
                                         clio::run::u64 *lease) {
  CLIO_TASK_BODY_BEGIN
  const std::string key = KeyOf(name);
  // At the home, a change of this name whose write can still fail must not be
  // acted on: a file created in a directory whose own name is then taken back
  // would be lost (#1671). Wait for the changes that are there now, but only
  // for their write: their push can wait for a daemon that waits for this
  // lookup. Later changes are not waited for: the row before them is given.
  clio::run::u64 wait_for = 0;  // the newest version to wait for
  for (;;) {
    std::shared_ptr<TableBlockSlot> slot;
    CLIO_CO_AWAIT(WalkToBlock(dir, key, slot, rc, lease));
    if (rc != 0) CLIO_CO_RETURN;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      const RowUndo *next = nullptr;  // the oldest unwritten change of it
      clio::run::u64 newest = 0;
      for (const RowUndo &u : slot->undo_) {
        if (u.seal_ || u.key_ != key) continue;
        if (next == nullptr) next = &u;
        newest = u.version_;
      }
      if (wait_for == 0) wait_for = newest;
      if (next == nullptr || next->version_ > wait_for) {
        auto it = slot->blk_.rows_.find(key);
        const InodeRow *row = nullptr;
        if (next != nullptr) {
          row = next->had_ ? &next->prev_ : nullptr;
        } else if (it != slot->blk_.rows_.end()) {
          row = &it->second;
        }
        if (row == nullptr || row->state_ == kRowPending) {
          rc = ENOENT;
        } else {
          out = *row;
        }
        CLIO_CO_RETURN;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kCommitPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ResolvePath(const std::string &path,
                                           InodeRow &ent,
                                           clio::run::u64 &parent, int &rc,
                                           clio::run::u64 *lease) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  parent = 0;
  ent = InodeRow();
  ent.id_ = FsPack(FsRootId());
  ent.type_ = kFsTypeDir;
  if (path == "/") CLIO_CO_RETURN;
  if (path.rfind(kFsIdStatPrefix, 0) == 0) {
    // An open file named by its inode (FsIdStatPath): it may have no name
    // left at all. Ops on it act on the inode; there is no parent row.
    ent.id_ = std::strtoull(path.c_str() + sizeof(kFsIdStatPrefix) - 1,
                            nullptr, 10);
    ent.type_ = kFsTypeFile;
    ent.state_ = kRowLive;
    CLIO_CO_RETURN;
  }
  size_t pos = 1;
  if (path.rfind(kFsDirIdPrefix, 0) == 0) {
    // FsDirIdPath: start at the named directory, not at "/". Its own
    // parent is not known here (0); the components after it walk as usual.
    const size_t id_at = sizeof(kFsDirIdPrefix) - 1;
    const size_t slash = path.find('/', id_at);
    ent.id_ = std::strtoull(path.c_str() + id_at, nullptr, 10);
    ent.state_ = kRowLive;
    if (ent.id_ == 0) {
      rc = ENOENT;
      CLIO_CO_RETURN;
    }
    if (slash == std::string::npos) CLIO_CO_RETURN;
    pos = slash + 1;
  }
  while (pos <= path.size()) {
    size_t slash = path.find('/', pos);
    if (slash == std::string::npos) slash = path.size();
    const std::string comp = path.substr(pos, slash - pos);
    pos = slash + 1;
    if (comp.empty()) continue;
    if (ent.type_ != kFsTypeDir) {
      rc = ENOTDIR;
      CLIO_CO_RETURN;
    }
    parent = ent.id_;
    InodeRow next;
    CLIO_CO_AWAIT(LookupRow(parent, comp, next, rc, lease));
    if (rc != 0) CLIO_CO_RETURN;
    ent = next;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TableOp(clio::run::u32 op, FsReq req,
                                       FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  // The change was sent to a home that was lost: it may have been made, so
  // whatever a later attempt finds or reports is not the whole story.
  bool sent_before = false;
  HomeMovedWait moved;
  for (int attempt = 0, lost_calls = 0; lost_calls < 200; ++attempt) {
    std::shared_ptr<TableBlockSlot> slot;
    int rc = 0;
    CLIO_CO_AWAIT(WalkToBlock(req.dir_id_, KeyOf(req.leaf_), slot, rc));
    if (rc != 0) {
      if (rc == ENOENT && IsCarefulProbe(op, req)) rc = kNoTableBlock;
      resp = FsResp();
      resp.rc_ = static_cast<clio::run::u32>(rc);
      resp.unsure_ = sent_before ? 1 : 0;
      CLIO_CO_RETURN;
    }
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      req.block_ = slot->blk_.index_;
    }
    const clio::run::u32 home = BlockHome(req.dir_id_, req.block_);
    {
      // We cache a copy registered with that home: ask for the change in
      // the reply instead of a push we would have to wait for as well.
      std::lock_guard<std::mutex> g(ns_mu_);
      const bool copy = !slot->home_ && home != container_id_ &&
                        slot->home_id_ == home && slot->reg_ != 0;
      req.from_ = copy ? container_id_ + 1 : 0;
      req.have_ = copy ? slot->blk_.version_ : 0;
      req.reg_ = copy ? slot->reg_ : 0;
    }
    // Not held across the call: when this node is the home, the call loads
    // the block again, and a stale one is replaced only once nobody holds it.
    slot.reset();
    bool lost = false;
    CLIO_CO_AWAIT(CallShard(home, op, req, resp, &lost));
    // Our own change is in our copy before our caller hears of it.
    SettleMutationReply(req, resp, lost);
    if (sent_before || lost) resp.unsure_ = 1;
    sent_before = sent_before || lost;
    // The block's home died with the call in flight: once it is declared
    // dead BlockHome names its stand-in, which serves the block from its
    // replicated CTE copy (#1263). Walk again rather than fail the lookup
    // in the ~10 s before the death is declared; bounded by this loop.
    if (lost) {
      ++lost_calls;
      CLIO_CO_AWAIT(clio::run::yield(std::min(500000.0, 50000.0 * (attempt + 1))));
      continue;
    }
    if (resp.rc_ != static_cast<clio::run::u32>(kFsRedirect)) CLIO_CO_RETURN;
    if (!moved.AskAgain("directory", req.dir_id_)) break;
    {
      // Our copy said the name was here and the home says it is not: drop
      // the copy (a push may still be on its way) and walk again.
      std::lock_guard<std::mutex> g(ns_mu_);
      auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
      if (it != blocks_.end() && !it->second->home_ &&
          !it->second->committing_) {
        blocks_.erase(it);
        BumpDirGone(req.dir_id_);
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(std::min(20000.0, 100.0 * (attempt + 1))));
  }
  resp.rc_ = EIO;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckMoveTarget(clio::run::u64 moving,
                                               clio::run::u64 dst_parent,
                                               int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  const clio::run::u64 root = FsPack(FsRootId());
  clio::run::u64 cur = dst_parent;
  for (int step = 0; step < 65536; ++step) {
    if (cur == moving) {
      rc = EINVAL;  // into its own subtree
      CLIO_CO_RETURN;
    }
    if (cur == root) CLIO_CO_RETURN;
    // The directory's record points back at the row that names it.
    FsResp sr;
    CLIO_CO_AWAIT(StatInode(cur, sr));
    if (sr.rc_ != 0) {
      rc = static_cast<int>(sr.rc_);
      CLIO_CO_RETURN;
    }
    const clio::run::u64 up_dir = sr.attr_.parent_;
    InodeRow up;
    CLIO_CO_AWAIT(LookupRow(up_dir, sr.attr_.parent_key_, up, rc));
    // An ancestor that is itself being moved (or removed) could close a
    // cycle with this move: back off and let it finish.
    if (rc != 0 || up.id_ != cur || up.state_ == kRowLeaving) {
      rc = EBUSY;
      CLIO_CO_RETURN;
    }
    cur = up_dir;
  }
  rc = EBUSY;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RepublishHomeNames() {
  CLIO_TASK_BODY_BEGIN
  std::vector<TableBlockKey> keys;
  {
    auto list = cte_.AsyncListLocalBlobs("d\\.[0-9]+",
                                         clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(list);
    for (size_t i = 0; i < list->tag_ids_.size(); ++i) {
      keys.push_back(TableBlockKey{
          list->tag_ids_[i],
          static_cast<clio::run::u32>(
              std::strtoul(list->blob_names_[i].c_str() + 2, nullptr, 10))});
    }
  }
  constexpr size_t kBatchRows = 4096;
  size_t queued = 0, total = 0;
  for (const TableBlockKey &key : keys) {
    if (BlockHome(key.dir_, key.index_) != container_id_) continue;
    std::shared_ptr<TableBlockSlot> slot;
    int rc = 0;
    CLIO_CO_AWAIT(LoadBlock(key.dir_, key.index_, slot, rc));
    if (rc != 0) continue;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      for (const auto &kv : slot->blk_.rows_) {
        if (kv.second.state_ == kRowPending) continue;
        // Re-published as a first change: dropped wherever a newer change
        // of the name (a rename or unlink racing this restart) landed.
        PublishName(clio::cte::core::TagNameOp::kAddName,
                    FsUnpack(kv.second.id_),
                    FsTagName(RowName(kv.first, kv.second), kv.second.id_),
                    std::string(), clio::cte::core::kNameVerFirst);
        ++queued;
      }
    }
    if (queued >= kBatchRows) {
      total += queued;
      queued = 0;
      CLIO_CO_AWAIT(FlushNames());
    }
  }
  total += queued;
  CLIO_CO_AWAIT(FlushNames());
  HLOG(kInfo, "filesystem: re-named {} link(s) of {} homed block(s) in the "
       "CTE", total, keys.size());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Lease renewal (kShardRenew / kShardRenewTick)
// ===========================================================================

namespace {

void PutU64(std::string *s, clio::run::u64 v) {
  s->append(reinterpret_cast<const char *>(&v), sizeof(v));
}

bool GetU64(const std::string &s, size_t *at, clio::run::u64 *v) {
  if (*at + sizeof(*v) > s.size()) return false;
  std::memcpy(v, s.data() + *at, sizeof(*v));
  *at += sizeof(*v);
  return true;
}

std::string EncodeRenewItems(const std::vector<RenewItem> &items) {
  std::string s;
  s.reserve(items.size() * 32);
  for (const RenewItem &it : items) {
    PutU64(&s, (static_cast<clio::run::u64>(it.kind) << 32) | it.index);
    PutU64(&s, it.id);
    PutU64(&s, it.version);
    PutU64(&s, it.reg);
  }
  return s;
}

bool DecodeRenewItems(const std::string &s, std::vector<RenewItem> *items) {
  size_t at = 0;
  while (at < s.size()) {
    RenewItem it;
    clio::run::u64 ki = 0;
    if (!GetU64(s, &at, &ki) || !GetU64(s, &at, &it.id) ||
        !GetU64(s, &at, &it.version) || !GetU64(s, &at, &it.reg)) {
      return false;
    }
    it.kind = static_cast<clio::run::u32>(ki >> 32);
    it.index = static_cast<clio::run::u32>(ki);
    items->push_back(it);
  }
  return true;
}

}  // namespace

void Runtime::ApplyRenewReply(clio::run::u32 home,
                              const std::vector<RenewItem> &items,
                              const FsResp &resp, clio::run::u64 sent_ms) {
  (void)home;
  if (resp.rc_ != 0 || resp.str_.size() != items.size()) return;
  const clio::run::u64 until = sent_ms + kCacheLeaseMs;
  {
    std::lock_guard<std::mutex> g(icache_mu_);
    for (size_t i = 0; i < items.size(); ++i) {
      if (resp.str_[i] == 0 || items[i].kind != 1) continue;
      auto it = icache_.find(items[i].id);
      // Only the copy that was named: a push applied since carries a newer
      // sequence, and its home renewed nothing for it.
      if (it == icache_.end() || it->second.home_ != home ||
          it->second.seq_ != items[i].version) {
        continue;
      }
      if (until > it->second.lease_until_ms_) {
        it->second.lease_until_ms_ = until;
      }
    }
  }
  std::lock_guard<std::mutex> g(ns_mu_);
  for (size_t i = 0; i < items.size(); ++i) {
    if (resp.str_[i] == 0 || items[i].kind != 0) continue;
    auto bit = blocks_.find(TableBlockKey{items[i].id, items[i].index});
    if (bit == blocks_.end()) continue;
    TableBlockSlot &s = *bit->second;
    if (s.home_ || s.home_id_ != home || s.reg_ != items[i].reg ||
        s.blk_.version_ != items[i].version) {
      continue;
    }
    s.lease_until_ms_ = std::max(s.lease_until_ms_, until);
  }
}

void Runtime::ServeRenew(const FsReq &req, FsResp &resp) {
  std::vector<RenewItem> items;
  if (!DecodeRenewItems(req.str_, &items)) {
    resp.rc_ = EINVAL;
    return;
  }
  const clio::run::u32 who = static_cast<clio::run::u32>(req.a_);
  std::string ok(items.size(), '\0');
  const clio::run::u64 until = SteadyMs() + kCacheLeaseMs + kCacheLeaseSlackMs;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    for (size_t i = 0; i < items.size(); ++i) {
      const RenewItem &it = items[i];
      if (it.kind != 0) continue;
      // Only the block's CURRENT home: a stand-in whose home came back (or
      // a home that failed over) still holds its old state, and renewing a
      // copy from it kept that copy served while the real home pushed its
      // changes elsewhere (dirs_cache_after_home_failover_restart).
      if (BlockHome(it.id, it.index) != container_id_) continue;
      auto bit = blocks_.find(TableBlockKey{it.id, it.index});
      if (bit == blocks_.end() || !bit->second->home_) continue;
      TableBlockSlot &slot = *bit->second;
      auto ht = slot.holders_.find(who);
      if (ht == slot.holders_.end() || ht->second != it.reg ||
          slot.blk_.version_ != it.version || slot.blk_.sealed_ ||
          slot.holders_unknown_) {
        continue;  // not registered, or the copy is behind: no renewal
      }
      auto ot = slot.owed_.find(who);
      if (ot != slot.owed_.end() && !ot->second.empty()) continue;
      clio::run::u64 &lease = slot.holder_lease_ms_[who];
      lease = std::max(lease, until);
      ok[i] = 1;
    }
  }
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    for (size_t i = 0; i < items.size(); ++i) {
      const RenewItem &it = items[i];
      if (it.kind != 1) continue;
      if (InodeOwner(it.id) != container_id_) continue;  // see blocks above
      auto fit = inodes_.find(it.id);
      if (fit == inodes_.end()) continue;
      InodeState &fi = *fit->second;
      if (fi.holders_.count(who) == 0 || fi.push_seq_ != it.version ||
          fi.holders_unknown_ || inode_dirty_.count(it.id) != 0) {
        continue;
      }
      // The size may have moved with no push (the stream merged a staged
      // append): a copy holding another size is not current
      // (truncate_during_failover).
      if (fi.type_ == kFsTypeFile && FileSize(fi) != it.reg) continue;
      clio::run::u64 &lease = fi.holder_lease_ms_[who];
      lease = std::max(lease, until);
      ok[i] = 1;
    }
  }
  resp.str_ = std::move(ok);
}

void Runtime::CollectInodeRenewals(
    clio::run::u64 now,
    std::map<clio::run::u32, std::vector<RenewItem>> *by_home) {
  const clio::run::u64 soon = now + kRenewAheadMs;
  std::lock_guard<std::mutex> g(icache_mu_);
  // A copy whose lease ran out without a renewal (its home was down,
  // refused, or the copy was behind) is dropped, and its clients'
  // entries with it: the round's bound covers only copies this node can
  // still vouch for, and a client entry built on an expired copy would
  // otherwise stay valid under the bound forever while its home, which
  // no longer counts this node a holder, pushed changes elsewhere
  // (dirs_cache_after_home_failover_restart).
  for (auto it = icache_.begin(); it != icache_.end();) {
    if (it->second.home_ != container_id_ &&
        it->second.lease_until_ms_ <= now &&
        iloading_.count(it->first) == 0) {
      BumpDirGen(it->first);
      // Still in use when it lapsed: a writer here fetches it again
      // (RefetchLostCopy) instead of paying the home round trip on every
      // write until the file is opened anew.
      if (it->second.used_since_renew_) {
        // A hint only: past the cap forget the older ones (their writers,
        // if any, fall back to the size round trip, as before).
        if (copy_lapsed_.size() >= kCopyLapsedMax) copy_lapsed_.clear();
        copy_lapsed_.insert(it->first);
      }
      it = icache_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto &kv : icache_) {
    InodeCacheEnt &e = kv.second;
    if (e.home_ == container_id_ || e.lease_until_ms_ <= now) continue;
    // Its home moved (failover or handback): not renewable.
    if (e.home_ != InodeOwner(kv.first)) continue;
    if (e.lease_until_ms_ > soon) continue;
    // Unused for a lease period: let it expire (dropped above next round).
    if (!e.used_since_renew_) continue;
    RenewItem it;
    it.kind = 1;
    it.id = kv.first;
    it.version = e.seq_;
    it.reg = e.attr_.size_;
    (*by_home)[e.home_].push_back(it);
    e.used_since_renew_ = false;  // renewed again only if read meanwhile
  }
}

void Runtime::CollectBlockRenewals(
    clio::run::u64 now,
    std::map<clio::run::u32, std::vector<RenewItem>> *by_home) {
  const clio::run::u64 soon = now + kRenewAheadMs;
  std::lock_guard<std::mutex> g(ns_mu_);
  // An expired block copy: no more pushes reach it, so what daemons cache
  // of that directory ends (see the inodes above).
  for (auto it = blocks_.begin(); it != blocks_.end();) {
    const TableBlockSlot &s = *it->second;
    if (!s.home_ && s.lease_until_ms_ <= now && !s.committing_ &&
        !s.splitting_) {
      const clio::run::u64 dir = it->first.dir_;
      it = blocks_.erase(it);
      BumpDirGone(dir);
    } else {
      ++it;
    }
  }
  for (const auto &kv : blocks_) {
    TableBlockSlot &s = *kv.second;
    if (s.home_ || s.lease_until_ms_ <= now) continue;
    if (s.home_id_ != BlockHome(kv.first.dir_, kv.first.index_)) continue;
    if (s.committing_ || s.lease_until_ms_ > soon || s.reg_ == 0) continue;
    // Unused for a lease period: let it expire (dropped above next round).
    if (!s.used_since_renew_) continue;
    RenewItem it;
    it.kind = 0;
    it.id = kv.first.dir_;
    it.index = kv.first.index_;
    it.version = s.blk_.version_;
    it.reg = s.reg_;
    (*by_home)[s.home_id_].push_back(it);
    s.used_since_renew_ = false;  // renewed again only if read meanwhile
  }
}

clio::run::TaskResume Runtime::RenewCopies() {
  CLIO_TASK_BODY_BEGIN
  if (NumContainers() <= 1) CLIO_CO_RETURN;
  std::map<clio::run::u32, std::vector<RenewItem>> by_home;
  renew_tick_ms_ = SteadyMs();
  CollectInodeRenewals(renew_tick_ms_, &by_home);
  CollectBlockRenewals(renew_tick_ms_, &by_home);
  // One renewal per home, all sent at once and taken as they answer: in
  // turn, one home that had just died (not yet declared dead) held every
  // later home's renewal behind its ~10 s timeout, and their copies expired
  // (dirs_cache_after_home_failover_restart). A home that has not answered
  // within kRenewWaitMs renews nothing this round.
  {
    struct Pending {
      clio::run::u32 home;
      std::vector<RenewItem> *items;
      clio::run::Future<ShardOpTask> f;
      bool done = false;
    };
    std::vector<Pending> pend;
    const clio::run::u64 sent_ms = SteadyMs();
    for (auto &hv : by_home) {
      const clio::run::u32 home = hv.first;
      if (home == container_id_ ||
          !clio::cte::core::ContainerNodeAlive(pool_id_, home)) {
        continue;  // a dead home renews nothing
      }
      FsReq r;
      r.a_ = container_id_;
      r.str_ = EncodeRenewItems(hv.second);
      pend.push_back(Pending{home, &hv.second, SendShard(home, kShardRenew, r)});
    }
    size_t left = pend.size();
    while (left > 0 && SteadyMs() < sent_ms + kRenewWaitMs) {
      for (Pending &pd : pend) {
        if (pd.done || !pd.f.IsComplete()) continue;
        CLIO_CO_AWAIT(pd.f);
        pd.done = true;
        --left;
        FsResp resp;
        if (!ReadShardResp(pd.f, &resp)) resp.rc_ = EIO;
        ApplyRenewReply(pd.home, *pd.items, resp, sent_ms);
      }
      if (left > 0) CLIO_CO_AWAIT(clio::run::yield(200.0));
    }
    for (Pending &pd : pend) {
      if (pd.done) continue;
      ParkPush(std::move(pd.f));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
