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
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/filesystem/filesystem_runtime.h>
#include <clio_runtime/evlat.h>

namespace clio::cte::filesystem {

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
  // Before the journal is replayed, "not in the journal" means nothing.
  while (!dir_ready_.load(std::memory_order_acquire)) {
    CLIO_CO_AWAIT(clio::run::yield(1000.0));
  }
  if (dir_journal_) {
    rc = TakeJournaledBlock(dir, k, out);
    if (rc == ENOENT) {
      // Nothing in this journal: either a stand-in for a dead home (the
      // block is in that node's journal and in its replicated CTE mirror,
      // #1263) or a block that does not exist. The CTE read tells them
      // apart: only "no such blob" is ENOENT. The home's RAM mirror here
      // (kTableMirrorRam) may be newer than the CTE image, which it writes
      // in the background: take the newer.
      {
        const clio::run::u64 rc_t0 = SteadyMs();
        CLIO_CO_AWAIT(ReadBlockCte(dir, k, out, rc));
        if (SteadyMs() - rc_t0 >= 2000) {
          HLOG(kWarning, "filesystem: CTE read of block {}/{} took {} ms "
               "(rc {}, home {}, natural owner {})", dir, k,
               SteadyMs() - rc_t0, rc, BlockHome(dir, k),
               NaturalBlockOwner(dir, k));
        }
      }
      if (TraceDirBlock()) {
        HLOG(kWarning, "[DIRBLOCK] unjournaled load {}/{} on container {}: "
             "CTE rc {} version {}", dir, k, container_id_, rc,
             rc == 0 ? out->version_ : 0);
      }
      if (TakeRamMirror(dir, k, rc == 0 ? out->version_ : 0, out)) {
        rc = 0;
        if (TraceDirBlock()) {
          HLOG(kWarning, "[DIRBLOCK] unjournaled load {}/{} on container {}: "
               "took the RAM mirror (version {})", dir, k, container_id_,
               out->version_);
        }
      }
      // The home reloading after a rejoin notice: the journal index only
      // holds blocks from the startup replay, so a block this incarnation
      // already loaded (and dropped on the notice) lands here too. Its
      // stand-in's copy may be the newest, and the CTE copy may be missing
      // while the replication hand-back is still running: ask the stand-in,
      // as the journaled path does (#1322). Answering ENOENT there made the
      // home recreate the block empty and lose every entry
      // (partitioned_cache_not_stale).
      if ((rc == 0 || rc == ENOENT) && NumContainers() > 1 &&
          NaturalBlockOwner(dir, k) == container_id_ &&
          BlockHome(dir, k) == container_id_ &&
          SteadyMs() < standin_until_ms_.load(std::memory_order_acquire)) {
        auto si_copy = std::make_shared<InodeTableBlock>();
        int si_rc = 0;
        CLIO_CO_AWAIT(ReadBlockStandIn(dir, k, si_copy.get(), si_rc));
        if (si_rc == 0 && (rc == ENOENT || si_copy->version_ > out->version_)) {
          HLOG(kWarning, "filesystem: block {}/{} took the stand-in's copy "
               "(version {}; the journal index had none, CTE rc {})", dir, k,
               si_copy->version_, rc);
          *out = std::move(*si_copy);
          rc = 0;
        }
      }
      CLIO_CO_RETURN;
    }
    if (rc != 0) CLIO_CO_RETURN;
    // A stand-in may have changed the block while this node was down; the
    // CTE hand-back delivered its copy. Take whichever is newer. A failed
    // CTE read never fails a read the journal answered.
    {
      auto cte_copy = std::make_shared<InodeTableBlock>();
      int cte_rc = 0;
      CLIO_CO_AWAIT(ReadBlockCte(dir, k, cte_copy.get(), cte_rc));
      if (cte_rc == 0 && cte_copy->version_ > out->version_) {
        *out = std::move(*cte_copy);
      }
    }
    // issue #1322: the CTE copy reflects the stand-in's changes only once the
    // replication hand-back has delivered them. A home that loads the block
    // before that adopted its stale journal copy and then committed over the
    // stand-in's newer entries (fsynced creates lost cluster-wide). Ask the
    // stand-in directly, as EnsureInode does for inode records.
    if (NumContainers() > 1 && BlockHome(dir, k) == container_id_ &&
        SteadyMs() < standin_until_ms_.load(std::memory_order_acquire)) {
      auto si_copy = std::make_shared<InodeTableBlock>();
      int si_rc = 0;
      CLIO_CO_AWAIT(ReadBlockStandIn(dir, k, si_copy.get(), si_rc));
      if (si_rc == 0 && si_copy->version_ > out->version_) {
        HLOG(kWarning, "filesystem: block {}/{} took the stand-in's copy "
             "(version {} over {})", dir, k, si_copy->version_,
             out->version_);
        *out = std::move(*si_copy);
      }
    }
    rc = 0;
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(ReadBlockCte(dir, k, out, rc, log));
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
    if (!ready) CLIO_CO_RETURN;
  }
  {
    const clio::run::u32 n = NumContainers();
    // The stand-in is the first live container after the home (the CTE's
    // FailoverContainer rule), as in FetchStandInRecord.
    clio::run::u32 c = container_id_;
    for (clio::run::u32 i = 1; i < n; ++i) {
      const clio::run::u32 cand = (container_id_ + i) % n;
      if (clio::cte::core::ContainerNodeAlive(pool_id_, cand)) {
        c = cand;
        break;
      }
    }
    if (c == container_id_) CLIO_CO_RETURN;
    {
      FsReq fr;
      fr.dir_id_ = dir;
      fr.block_ = k;
      FsResp fresp;
      CLIO_CO_AWAIT(CallShard(c, kTableStandInFetch, fr, fresp));
      const bool ok = fresp.rc_ == 0 &&
                      DecodeTableBlock(fresp.str_.data(), fresp.str_.size(),
                                       out) &&
                      out->dir_ == dir && out->index_ == k;
      if (TraceDirBlock()) {
        HLOG(kWarning, "[DIRBLOCK] stand-in fetch {}/{} on container {} -> "
             "{}: rc {} version {}", dir, k, container_id_, c, fresp.rc_,
             ok ? out->version_ : 0);
      }
      if (ok) {
        rc = 0;
        CLIO_CO_RETURN;
      }
    }
    const auto q = clio::run::PoolQuery::DirectId(
        static_cast<clio::run::ContainerId>(c));
    const clio::cte::core::TagId tag = FsUnpack(dir);
    auto sz = cte_.AsyncGetBlobSize(tag, TableBlockName(k), q);
    CLIO_CO_AWAIT(sz);
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] stand-in probe {}/{} on container {} -> {}: "
           "size rc {} size {}", dir, k, container_id_, c,
           sz->GetReturnCode(), sz->size_);
    }
    if (sz->GetReturnCode() != 0 || sz->size_ == 0) CLIO_CO_RETURN;
    std::string bytes(sz->size_, '\0');
    auto g = cte_.AsyncGetBlob(tag, TableBlockName(k), 0, bytes.size(), 0u,
                               bytes.data(), q);
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) CLIO_CO_RETURN;
    if (!DecodeBlockLog(bytes.data(), bytes.size(), out, nullptr) ||
        out->dir_ != dir || out->index_ != k) {
      CLIO_CO_RETURN;
    }
    rc = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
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
  auto sz = cte_.AsyncGetBlobSize(tag, TableBlockName(k));
  CLIO_CO_AWAIT(sz);
  // Only "no such blob" means the block does not exist. Any other failure
  // (a lost node, a timeout, an unroutable request) must not read as an
  // empty directory: a create would then write a fresh block over the real
  // one.
  if (sz->GetReturnCode() != 0 && sz->GetReturnCode() != kCteBlobNotFoundRc) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  if (sz->GetReturnCode() != 0 || sz->size_ == 0) {
    rc = ENOENT;
    CLIO_CO_RETURN;
  }
  std::string bytes(sz->size_, '\0');
  auto g = cte_.AsyncGetBlob(tag, TableBlockName(k), 0, bytes.size(), 0u,
                             bytes.data());
  CLIO_CO_AWAIT(g);
  if (g->GetReturnCode() != 0) {
    // Deleted between the two calls (an rmdir dropped it): it is gone.
    auto again = cte_.AsyncGetBlobSize(tag, TableBlockName(k));
    CLIO_CO_AWAIT(again);
    if (again->GetReturnCode() == kCteBlobNotFoundRc ||
        (again->GetReturnCode() == 0 && again->size_ == 0)) {
      rc = ENOENT;
      CLIO_CO_RETURN;
    }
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
  const clio::run::u32 flags = blob.append_ ? clio::cte::core::kCtePutAppend
                                            : clio::cte::core::kCtePutReplace;
  // The level THIS put asked for decides whether it retries. Reading
  // inode_volatile_only_ again after the await let another task's
  // successful fallback (which sets it) cancel this task's retry: its
  // refused non-volatile put then surfaced as a failed mkdir/create (rc 12;
  // IO500 mdtest at 64 and 256 nodes).
  const bool asked_volatile = inode_volatile_only_;
  auto p = cte_.AsyncPutBlob(tag, TableBlockName(k), 0, blob.bytes_.size(),
                             blob.bytes_.data(), -1.0f,
                             MetaCtx(asked_volatile), flags,
                             clio::run::PoolQuery::Dynamic());
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() != 0 && !asked_volatile && !persistent_volume_) {
    // A volume configured volatile: keep it in RAM (lost on restart, as the
    // whole namespace is). Not on a persistent volume: a block acknowledged
    // from RAM is lost on restart and no fsync covers it, so the change
    // fails ENOSPC there, as on ext4 (#1622).
    p = cte_.AsyncPutBlob(tag, TableBlockName(k), 0, blob.bytes_.size(),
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
    rc = clio::cte::core::PutRcIsNoSpace(p->GetReturnCode()) ? ENOSPC : EIO;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Loading and caching
// ===========================================================================

clio::run::TaskResume Runtime::LoadBlock(clio::run::u64 dir, clio::run::u32 k,
                                         std::shared_ptr<TableBlockSlot> &out,
                                         int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  out.reset();
  auto wait_t0 = std::chrono::steady_clock::now();
  double next_report_s = kSlowBlockOpS;
  if (NumContainers() > 1) {
    const clio::run::u64 hd = CLIO_IPC->HeldDeadSeq();
    clio::run::u64 seen = seen_held_dead_seq_.load(std::memory_order_acquire);
    if (hd != seen &&
        seen_held_dead_seq_.compare_exchange_strong(seen, hd)) {
      DropHomeBlocksAfterFailover();
    }
  }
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
      CLIO_CO_RETURN;
    }
    bool busy = false;
    bool busy_commit = false;
    const char *busy_stage = "";
    std::shared_ptr<TableBlockSlot> expired;  // a copy whose lease ran out
    if (FindCachedBlock(key, home, &out, &expired)) CLIO_CO_RETURN;
    if (expired != nullptr) {
      // Ask the home before serving it again: a change it could not push
      // here (a partition) must not be answered from the old copy.
      CLIO_CO_AWAIT(RevalidateBlock(expired, dir, k, home, rc));
      if (rc == 0) {
        out = expired;
        CLIO_CO_RETURN;
      }
      if (rc != kFsRedirect) {
        // Unreachable: never serve the old copy. But a home that just died
        // is not yet declared dead (~10 s); wait for failover to name its
        // stand-in, which serves the block from its replicated CTE copy
        // (#1263), rather than fail a lookup the cluster can answer.
        if (!clio::cte::core::Unreachable(pool_id_, home) &&
            std::chrono::steady_clock::now() - wait_t0 <
                std::chrono::seconds(kHomeFailoverWaitS)) {
          rc = 0;
          CLIO_CO_AWAIT(clio::run::yield(kHomeFailoverPollUs));
          continue;
        }
        CLIO_CO_RETURN;
      }
      rc = 0;
      std::lock_guard<std::mutex> g(ns_mu_);
      auto it = blocks_.find(key);
      if (it != blocks_.end() && it->second == expired &&
          !expired->committing_) {
        blocks_.erase(it);  // the home moved: load it from the new one
        BumpDirGenGlobal();
      }
      continue;
    }
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      auto it = blocks_.find(key);
      if (it != blocks_.end()) {
        TableBlockSlot &s = *it->second;
        if (s.home_ == mine && (mine || s.home_id_ == home)) {
          out = it->second;  // revalidated by another task meanwhile
          CLIO_CO_RETURN;
        }
        // Its home moved (failover or return): this copy is not current.
        if (s.committing_) {
          busy = busy_commit = true;
        } else {
          if (s.home_ && !mine) {
            // We stood in for the home that is back now: keep our newer
            // image until it fetches it (#1322).
            handback_[key] = {EncodeTableBlock(s.blk_, false), SteadyMs()};
          }
          blocks_.erase(it);
          BumpDirGenGlobal();
        }
      }
      const char *stage = "";
      if (!busy) {
        auto lit = loading_.find(key);
        busy = lit != loading_.end();
        if (busy) {
          stage = lit->second;
        } else {
          loading_.emplace(key, mine ? "home load" : "fetch from home");
        }
      }
      busy_stage = stage;
    }
    if (busy) {
      const double waited = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - wait_t0).count();
      if (waited > next_report_s) {
        HLOG(kWarning, "filesystem: waiting {} ms for inode-table block "
             "{}/{} (home {}, mine {}): {}{}",
             static_cast<clio::run::u64>(waited * 1000.0), dir, k, home, mine,
             busy_commit ? "a moved copy is still committing"
                         : "another task is loading it, at: ",
             busy_commit ? "" : busy_stage);
        next_report_s += kSlowBlockOpS;
      }
      CLIO_CO_AWAIT(clio::run::yield(kLoadPollUs));
      continue;
    }
    const auto load_t0 = std::chrono::steady_clock::now();
    auto slot = std::make_shared<TableBlockSlot>();
    int lrc = 0;
    if (mine) {
      CLIO_CO_AWAIT(LoadHomeBlock(dir, k, slot, lrc));
    } else {
      CLIO_CO_AWAIT(FetchBlock(dir, k, home, slot, lrc));
    }
    {
      const double took = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - load_t0).count();
      if (took > kSlowBlockOpS) {
        HLOG(kWarning, "filesystem: loading inode-table block {}/{} from {} "
             "took {} ms (rc {})", dir, k, mine ? "its blob" : "its home",
             static_cast<clio::run::u64>(took * 1000.0), lrc);
      }
    }
    InstallLoadedBlock(key, slot, lrc, &out);
    if (lrc == kFsRedirect &&
        std::chrono::steady_clock::now() - wait_t0 <
            std::chrono::seconds(kHomeFailoverWaitS)) {
      // The home and this node disagree about membership: one has declared
      // a node dead (or back) and the other not yet. Two failure detectors
      // agree within ~10 s, not within the 50 ms this used to wait (#1506:
      // a listing during an outage failed EIO while the stand-in had not yet
      // seen the death this node had).
      CLIO_CO_AWAIT(clio::run::yield(attempt < 50 ? 1000.0
                                                  : kHomeFailoverPollUs));
      continue;
    }
    if (!mine && lrc == EIO && BlockHome(dir, k) != home && attempt < 3) {
      // The home died while it was asked, and failover has since moved the
      // block to its successor, which holds its replica: ask there instead
      // of failing a lookup the cluster can still answer.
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
  // does -- journal and the handed-back CTE copy, newest version wins --
  // and resyncs its holders. Blocks with unwritten changes or work in
  // flight are kept: dropping them would lose acknowledged changes.
  standin_until_ms_.store(SteadyMs() + 600000, std::memory_order_release);
  size_t dropped = 0, kept = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    for (auto it = blocks_.begin(); it != blocks_.end();) {
      const TableBlockSlot &s = *it->second;
      if (!s.home_) {
        ++it;
        continue;
      }
      // An image owed only because a commit deferred it is no unwritten
      // change: the journal holds it, and the stand-in started from its RAM
      // copy. Keeping such a block lost every entry the stand-in made
      // (failover_reload_keeps_entries).
      const bool image_owed = s.blob_image_due_ && !s.bg_deferred_;
      if (s.committing_ || s.splitting_ || s.persist_dirty_ || image_owed ||
          !s.unpushed_.empty()) {
        ++kept;
        ++it;
        continue;
      }
      it = blocks_.erase(it);
      BumpDirGenGlobal();
      ++dropped;
    }
  }
  // Inode attributes likewise: a stand-in served the inodes homed here and
  // stored their records (a chmod during a partition), while this copy
  // kept the old mode forever (clio_fs_suite partitioned_cache_not_stale on
  // 3 nodes). Drop every clean, unopened one; the next use reloads its
  // record, which LoadInode already reconciles with a stand-in's writes.
  size_t ino_dropped = 0, ino_kept = 0;
  {
    const clio::run::u64 root = FsPack(FsRootId());
    std::lock_guard<std::mutex> g(meta_mu_);
    for (auto it = inodes_.begin(); it != inodes_.end();) {
      const InodeState &fi = *it->second;
      if (it->first == root || fi.open_count_ != 0 || fi.dirty_ ||
          inode_dirty_.count(it->first) != 0) {
        ++ino_kept;
        ++it;
        continue;
      }
      it = inodes_.erase(it);
      ++ino_dropped;
    }
  }
  HLOG(kWarning, "filesystem: a peer held this node dead (rejoin notice); "
       "dropped {} home directory block(s) and {} inode(s) to reload them, "
       "kept {} block(s) and {} inode(s) with changes in flight or open",
       dropped, ino_dropped, kept, ino_kept);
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
  if (mine || SteadyMs() < s.lease_until_ms_) {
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
  if (lrc == 0) {
    if (ev != early_.end()) {
      // Pushes that arrived while the copy was in flight.
      for (const TableDelta &x : ev->second) {
        if (x.kind_ == TableDeltaKind::kOps &&
            x.new_version_ > slot->blk_.version_) {
          ApplyTableOps(&slot->blk_, x);
        }
      }
    }
    blocks_[key] = slot;
    *out = slot;
    // A home block now lives in blocks_; compaction takes it from there.
    if (slot->home_) journaled_.erase(key);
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
  // Loaded from the journal: its deltas build on the image there.
  slot->journal_image_ = lrc != 0;
  // The first commit writes a full image instead of a frame when the blob
  // cannot simply be extended: the journal is authoritative and the blob may
  // lag it, the load failed, or the blob holds more than one frame or an old
  // bare image. That commit compacts it; the load itself writes nothing.
  slot->blob_image_due_ = dir_journal_ || lrc != 0 || log.NeedsImage();
  slot->blob_log_bytes_ = log.DeltaBytes();
  slot->blob_end_ = log.valid_bytes_;
  if (lrc == ENOENT && dir == FsPack(FsRootId()) && k == 0) {
    // "/" exists by definition: its home materializes its table on first
    // use (its inode record is materialized by its own home, EnsureInode).
    slot->blk_.dir_ = dir;
    slot->blk_.version_ = 1;
    slot->blk_.mtime_ = NowNs();
    slot->persist_dirty_ = true;
    lrc = 0;
  }
  slot->home_ = true;
  slot->durable_version_ = slot->persist_dirty_ ? 0 : slot->blk_.version_;
  if (lrc == 0 && NumContainers() > 1) {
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
    if (dir_journal_) {
      wrc = JournalAppend(FsLogRec::kBlockImage,
                          EncodeTableBlock(slot->blk_, true));
    }
    const clio::run::u64 ij_t0 = SteadyMs();
    if (wrc == 0) CLIO_CO_AWAIT(WriteBlockBlob(dir, k, image, wrc));
    if (SteadyMs() - ij_t0 >= 2000) {
      HLOG(kWarning, "filesystem: home load of block {}/{} spent {} ms "
           "persisting the incarnation jump (rc {}, natural owner {})", dir,
           k, SteadyMs() - ij_t0, wrc, NaturalBlockOwner(dir, k));
    }
    // The jump is an image, so it also compacts whatever log the blob held.
    SettleBlobWriteLocked(*slot, image, wrc, false);
  }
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
  if (req.b_ != 0 && req.b_ == slot->blk_.version_) {
    resp.id_ = kFetchUnchanged;  // a lease renewal: the copy is current
    CLIO_CO_RETURN;
  }
  // The in-memory state, uncommitted changes included: every later change
  // reaches the holder as a push with a higher version.
  resp.str_ = EncodeTableBlock(slot->blk_, false);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u32 Runtime::LiveSuccessor() {
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 i = 1; i < n; ++i) {
    const clio::run::u32 cand = (container_id_ + i) % n;
    if (clio::cte::core::ContainerNodeAlive(pool_id_, cand)) return cand;
  }
  return container_id_;
}

int Runtime::ApplyRamMirror(const FsReq &req) {
  const TableBlockKey key{req.dir_id_, req.block_};
  std::lock_guard<std::mutex> g(ns_mu_);
  auto &m = ram_mirror_[key];
  if (req.b_ >= m.first) m = {req.b_, req.str_};
  return 0;
}

bool Runtime::TakeRamMirror(clio::run::u64 dir, clio::run::u32 k,
                            clio::run::u64 have_version, InodeTableBlock *out) {
  std::string img;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = ram_mirror_.find(TableBlockKey{dir, k});
    if (it == ram_mirror_.end() || it->second.first <= have_version) {
      return false;
    }
    img = it->second.second;
  }
  InodeTableBlock b;
  if (!DecodeTableBlock(img.data(), img.size(), &b) || b.dir_ != dir ||
      b.index_ != k) {
    return false;
  }
  *out = std::move(b);
  return true;
}

bool Runtime::DeferredWritesSafe() {
  // A rejoin notice not yet acted on: a peer held this node dead, so a stand-in
  // may have written newer images of its blocks (the reload sorts it out).
  if (CLIO_IPC->HeldDeadSeq() !=
      seen_held_dead_seq_.load(std::memory_order_acquire)) {
    return false;
  }
  // A peer this node cannot see: this node may be the one cut off, and its
  // blocks already failed over.
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c != container_id_ &&
        !clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
      return false;
    }
  }
  return true;
}

void Runtime::WatchMembership() {
  const clio::run::u64 e = CLIO_IPC->GetMembershipEpoch();
  if (e == seen_member_epoch_) return;
  seen_member_epoch_ = e;
  // A node died or came back: homes moved, so copies fetched from a
  // previous home are no longer current, and every client entry built on
  // one must be asked again. Withdraw the renewal bound and bump global_.
  if (dir_gen_ != nullptr) {
    dir_gen_->renew_ok_ms_.store(0, std::memory_order_release);
  }
  BumpDirGenGlobal();
}

clio::run::TaskResume Runtime::WriteDeferredImages() {
  CLIO_TASK_BODY_BEGIN
  WatchMembership();
  {
    // Membership unsettled: write nothing and keep what is due. A home that
    // was cut off must never write its image over one a stand-in wrote while
    // it was failed over (failover_reload_keeps_entries lost every entry the
    // stand-in made); its blocks are reloaded on the rejoin notice.
    if (TraceDirBlock()) {
      static std::atomic<clio::run::u64> last_ms{0};
      size_t n_due = 0;
      {
        std::lock_guard<std::mutex> g(ns_mu_);
        n_due = bg_due_.size();
      }
      const clio::run::u64 now = SteadyMs();
      if (n_due != 0 && now - last_ms.load() >= 1000) {
        last_ms.store(now);
        HLOG(kWarning, "[DIRBLOCK] bg sweep on container {}: {} due, safe {} "
             "(held-dead seq {} seen {})", container_id_, n_due,
             DeferredWritesSafe(), CLIO_IPC->HeldDeadSeq(),
             seen_held_dead_seq_.load());
      }
    }
    if (!DeferredWritesSafe()) CLIO_CO_RETURN;
    std::vector<TableBlockKey> due;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      due.assign(bg_due_.begin(), bg_due_.end());
      bg_due_.clear();
    }
    for (const TableBlockKey &key : due) {
      CLIO_CO_AWAIT(WriteOneDeferredImage(key));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteOneDeferredImage(TableBlockKey key) {
  CLIO_TASK_BODY_BEGIN
  BlockBlobWrite image;
  clio::run::u64 ver = 0;
  std::shared_ptr<TableBlockSlot> slot;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(key);
    if (it == blocks_.end() || !it->second->home_) CLIO_CO_RETURN;
    if (it->second->blk_.sealed_) {
      // An rmdir holds it: its blob is about to go with the directory. If
      // the rmdir fails it unseals, and the image is still owed.
      bg_due_.insert(key);
      CLIO_CO_RETURN;
    }
    slot = it->second;
    slot->bg_writing_ = true;
    image = MakeImageWrite(slot->blk_);
    ver = slot->blk_.version_;
  }
  CLIO_CO_AWAIT(FenceAndWriteImage(key, slot, image, ver));
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    slot->bg_writing_ = false;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FenceAndWriteImage(
    TableBlockKey key, std::shared_ptr<TableBlockSlot> slot,
    BlockBlobWrite image, clio::run::u64 ver) {
  CLIO_TASK_BODY_BEGIN
  // Fence: the stored image must not be newer than ours (written by a
  // stand-in this node never heard of); then it is the truth, not ours.
  {
    InodeTableBlock stored;
    int rrc = 0;
    CLIO_CO_AWAIT(ReadBlockCte(key.dir_, key.index_, &stored, rrc));
    if (rrc == 0 && stored.version_ > ver) {
      HLOG(kWarning, "filesystem: block {}/{} stored at version {} is newer "
           "than this home's {}: not overwriting it", key.dir_, key.index_,
           stored.version_, ver);
      CLIO_CO_RETURN;
    }
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] bg fence {}/{} on container {}: stored rc {} "
           "version {}, ours {}", key.dir_, key.index_, container_id_, rrc,
           rrc == 0 ? stored.version_ : 0, ver);
    }
    if (rrc != 0 && rrc != ENOENT) {
      std::lock_guard<std::mutex> g(ns_mu_);
      bg_due_.insert(key);  // could not check: next sweep
      CLIO_CO_RETURN;
    }
  }
  {
    // Sealed (an rmdir) or dropped while fencing: no image may land now.
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(key);
    if (it == blocks_.end() || it->second != slot) CLIO_CO_RETURN;
    if (slot->blk_.sealed_ || !DeferredWritesSafe()) {
      bg_due_.insert(key);
      CLIO_CO_RETURN;
    }
  }
  int rc = 0;
  CLIO_CO_AWAIT(WriteBlockBlob(key.dir_, key.index_, image, rc));
  if (TraceDirBlock()) {
    HLOG(kWarning, "[DIRBLOCK] bg image {}/{} on container {}: version {} "
         "rc {}", key.dir_, key.index_, container_id_, ver, rc);
  }
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (rc == 0 && slot->blk_.version_ == ver) {
      SettleBlobWriteLocked(*slot, image, 0, false);  // the CTE caught up
      slot->bg_deferred_ = false;
    } else {
      bg_due_.insert(key);  // changed meanwhile, or failed: next sweep
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int Runtime::ServeStandInFetch(const FsReq &req, FsResp &resp) {
  // issue #1322: a returning home asks the container that served its block
  // while it was away. The newest copy is that container's in-memory home
  // slot (or, once evicted, its journal image); its CTE copy may lag.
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
    } else {
      auto jt = journaled_.find(key);
      if (jt != journaled_.end()) img = jt->second;
    }
  }
  if (img.empty()) {
    resp.rc_ = ENOENT;
    return ENOENT;
  }
  resp.str_ = std::move(img);
  resp.rc_ = 0;
  return 0;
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
    // Client copies of this directory (and, for a directory row, of every
    // path through it) are stale once the push is applied (fs_dir_gen.h).
    // Only a directory row going away changes paths through it (global);
    // every other change invalidates just its own name (row generation).
    bool dir_row = x.kind_ == TableDeltaKind::kDrop;
    for (const TableDeltaOp &op : x.ops_) {
      BumpRowGen(x.dir_, op.key_);
      if (!op.present_) {
        auto old = b.rows_.find(op.key_);
        dir_row = dir_row || op.row_.type_ == kFsTypeDir ||
                  (old != b.rows_.end() && old->second.type_ == kFsTypeDir);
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
            if (kv.second.type_ == kFsTypeDir) dir_row = true;
          }
        }
        for (const auto &kv : nb.rows_) {
          if (b.rows_.count(kv.first) == 0) BumpRowGen(x.dir_, kv.first);
        }
        b = std::move(nb);
      } else {
        blocks_.erase(it);
        dir_row = true;
      }
    } else if (x.new_version_ > b.version_ && !ApplyTableOps(&b, x)) {
      blocks_.erase(it);  // missed a change: refetch on next use
      dir_row = true;
    }
    BumpDirGen(x.dir_);
    if (dir_row) BumpDirGenGlobal();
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

clio::run::u64 Runtime::RecordChangeLocked(TableBlockSlot &slot, TableDelta delta,
                                           bool persisted) {
  InodeTableBlock &b = slot.blk_;
  // Applied here already (the caller changed the block): client copies of
  // this directory's attributes, and of every path through a changed
  // directory row, go stale before the change can be acknowledged.
  BumpDirGen(b.dir_);
  bool dir_gone = false;
  for (const TableDeltaOp &op : delta.ops_) {
    BumpRowGen(b.dir_, op.key_);
    // A removed directory row changes every path through it. Removals carry
    // the removed row's type; a split's moves carry none (paths unchanged).
    dir_gone = dir_gone || (!op.present_ && op.row_.type_ == kFsTypeDir);
  }
  if (dir_gone) BumpDirGenGlobal();
  delta.kind_ = TableDeltaKind::kOps;
  delta.dir_ = b.dir_;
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
    clio::run::u64 dir, clio::run::u32 k, BlockBlobWrite &blob, FsLogRec jtype,
    const std::string &jrec, int &wrc, bool &mirror_failed, bool ev_timed,
    const std::string &ram_img, clio::run::u64 ram_version, bool *deferred) {
  CLIO_TASK_BODY_BEGIN
  wrc = 0;
  mirror_failed = false;
  if (deferred != nullptr) *deferred = false;
  if (!dir_journal_) {
    // The blob is the only persistence.
    if (!blob.bytes_.empty()) {
      const unsigned long long ev_b0 = ev_timed ? ev::Now() : 0;
      CLIO_CO_AWAIT(WriteBlockBlob(dir, k, blob, wrc));
      ev::Span(ev::kFsRowBlob, ev_b0, ev::Now());
    }
    CLIO_CO_RETURN;
  }
  // With the journal, the record is journaled first and the blob is the
  // replicated mirror a stand-in reads while this node is down (#1263); the
  // change is acknowledged only once both are written.
  if (!jrec.empty()) {
    const unsigned long long ev_j0 = ev_timed ? ev::Now() : 0;
    wrc = JournalAppend(jtype, jrec);
    ev::Span(ev::kFsRowJournal, ev_j0, ev::Now());
  }
  if (wrc == 0 && !blob.bytes_.empty() && !ram_img.empty() &&
      deferred != nullptr) {
    // Replicated in RAM: the image goes to the failover successor (the
    // stand-in if this node dies) and the CTE image follows in the
    // background (kTableBgImage). The change is acknowledged once it is in
    // the journal and in that copy: a single-node failure loses nothing.
    const clio::run::u32 succ = LiveSuccessor();
    if (succ != container_id_) {
      FsReq mr;
      mr.dir_id_ = dir;
      mr.block_ = k;
      mr.b_ = ram_version;
      mr.str_ = ram_img;
      FsResp mresp;
      const unsigned long long ev_m0 = ev_timed ? ev::Now() : 0;
      CLIO_CO_AWAIT(CallShard(succ, kTableMirrorRam, mr, mresp));
      ev::Span(ev::kFsRowBlob, ev_m0, ev::Now());
      if (mresp.rc_ == 0) {
        *deferred = true;
        CLIO_CO_RETURN;
      }
    }
    // No successor answered: the CTE image is the only replica; write it.
  }
  if (wrc == 0 && !blob.bytes_.empty()) {
    int mrc = 0;
    const unsigned long long ev_b0 = ev_timed ? ev::Now() : 0;
    CLIO_CO_AWAIT(WriteBlockBlob(dir, k, blob, mrc));
    ev::Span(ev::kFsRowBlob, ev_b0, ev::Now());
    if (mrc == ENOSPC) {
      // The change is durable in this node's journal; only the replicated
      // mirror a stand-in would read is behind. Failing the operation for
      // that made unlink/rmdir on a full store fail ENOSPC -- the one way
      // to free space. Succeed, and write the mirror at the next commit
      // (a full image, see SettleBlobWriteLocked). The cost: a stand-in
      // serving this block before that sees it without this change.
      mirror_failed = true;
      HLOG(kWarning, "filesystem: inode-table block {}/{} change is "
           "journaled but its replicated mirror could not be written "
           "(store full); retried at the next commit", dir, k);
    } else {
      wrc = mrc;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::PlanCommitPushLocked(TableBlockSlot &slot, bool resync,
                                   const std::vector<TableDelta> &deltas,
                                   CommitPush *push) {
  const clio::run::u32 from = slot.batch_from_;
  slot.batch_from_ = kBatchLocal;
  PushTargetsLocked(slot, resync, &push->holders_, &push->leases_);
  if (resync) {
    slot.owed_.clear();  // the snapshot is the whole block
    return;
  }
  if (deltas.empty()) return;  // nothing is pushed: owed changes stay owed
  const clio::run::u64 now = SteadyMs();
  for (size_t i = 0; i < push->holders_.size();) {
    const clio::run::u32 h = push->holders_[i];
    // Every change of this commit is its own, and its lease is running: it
    // gets them in its replies (RowMutation). Past the lease it is pushed,
    // which deregisters it, as ever.
    if (from != kBatchLocal && from != kBatchMixed && h + 1 == from &&
        now < push->leases_[i]) {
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
    BumpDirGenGlobal();  // the copy may lack a change
  }
}

clio::run::TaskResume Runtime::CommitBlock(std::shared_ptr<TableBlockSlot> slot,
                                           clio::run::u64 version, int &rc,
                                           RowEvlat *ev) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  // fs_row_wait: from here until this task's own commit starts, or until it
  // finds its version made durable by another task's commit (group commit).
  const unsigned long long ev_w0 = ev != nullptr ? clio::run::CycleNow() : 0;
  bool ev_waiting = ev != nullptr;
  for (;;) {
    std::vector<TableDelta> deltas;
    BlockBlobWrite blob;  // what the blob gets: an image or an appended frame
    std::string jrec;
    std::string ram_img;  // replicated-in-RAM image (multi-node, journaled)
    bool deferred = false;  // the CTE image was left to kTableBgImage
    FsLogRec jtype = FsLogRec::kBlockDeltas;
    CommitPush push;  // who is pushed, and what
    std::map<clio::run::u32, clio::run::u64> reg;  // registrations pushed to
    clio::run::u64 v = 0, dir = 0;
    clio::run::u32 k = 0;
    bool go = false, resync = false;
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      if (slot->durable_version_ >= version) break;
      if (!slot->committing_) {
        slot->committing_ = go = true;
        v = slot->blk_.version_;
        dir = slot->blk_.dir_;
        k = slot->blk_.index_;
        if (TraceDirBlock()) {
          HLOG(kWarning, "[DIRBLOCK] commit {}/{} on container {}: version "
               "{} rows {} deltas {} home {}", dir, k, container_id_, v,
               slot->blk_.rows_.size(), slot->unpushed_.size(),
               slot->home_);
        }
        deltas.swap(slot->unpushed_);
        TakePersistLocked(*slot, deltas, &blob, &jtype, &jrec);
        // Only the block's natural home defers the CTE image: its own journal
        // holds the change for its reload. A stand-in (the home failed over
        // to this node) writes the image before acking: the healed home
        // reloads from its journal and the CTE, never from this node's.
        if (dir_journal_ && NumContainers() > 1 && !blob.bytes_.empty() &&
            NaturalBlockOwner(dir, k) == container_id_ &&
            DeferredWritesSafe()) {
          ram_img = EncodeTableBlock(slot->blk_, true);  // this version's image
        }
        reg = slot->holders_;
        if (slot->holders_unknown_) {
          resync = true;
          slot->holders_unknown_ = false;
          deltas.assign(1, SnapshotDelta(slot->blk_));
        }
        PlanCommitPushLocked(*slot, resync, deltas, &push);
      }
    }
    if (!go) {
      CLIO_CO_AWAIT(clio::run::yield(kCommitPollUs));
      continue;
    }
    if (ev_waiting) {
      ev->wait_cyc_ += clio::run::CycleNow() - ev_w0;
      ev_waiting = false;
    }
    int wrc = 0;
    bool mirror_failed = false;
    const auto commit_t0 = std::chrono::steady_clock::now();
    CLIO_CO_AWAIT(WriteCommitRecords(dir, k, blob, jtype, jrec, wrc,
                                     mirror_failed, ev != nullptr, ram_img, v,
                                     &deferred));
    if (TraceDirBlock()) {
      HLOG(kWarning, "[DIRBLOCK] commit {}/{} wrote {} of {} bytes (rc {})",
           dir, k,
           blob.bytes_.empty() ? "no blob"
           : deferred          ? "a RAM mirror (CTE image deferred)"
           : (blob.append_ ? "a delta frame (appended)"
                           : "an image (replaced blob)"),
           blob.bytes_.size(), wrc);
    }
    std::vector<clio::run::u32> gone;
    const bool pushed = !deltas.empty() && !push.holders_.empty();
    if (pushed) {
      FsReq pr;
      pr.str_ = EncodeTableDeltas(deltas);
      const unsigned long long ev_p0 = ev != nullptr ? ev::Now() : 0;
      CLIO_CO_AWAIT(PushToHolders(kTablePush, pr, push.holders_, push.leases_,
                                  &gone, &push.own_));
      ev::Span(ev::kFsRowPush, ev_p0, ev::Now());
    }
    // Fan-out of this commit: 0 when nothing was pushed.
    if (ev != nullptr) {
      ev::Count(ev::kFsRowHolders, pushed ? push.holders_.size() : 0);
    }
    WarnIfSlowCommit(dir, k, commit_t0, push.holders_.size(), resync);
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      if (resync) {
        // Everyone who took the snapshot caches the block: register them,
        // with the lease the resync assumed (a copy from before this home's
        // restart may be trusted until that horizon). Without one they
        // counted as expired: the next change skipped them while they still
        // served their copy without asking.
        for (size_t i = 0; i < push.holders_.size(); ++i) {
          const clio::run::u32 h = push.holders_[i];
          if (std::find(gone.begin(), gone.end(), h) != gone.end()) continue;
          if (slot->holders_.count(h) == 0) slot->holders_[h] = reg_seq_++;
          clio::run::u64 &lease = slot->holder_lease_ms_[h];
          lease = std::max(lease, push.leases_[i]);
        }
      }
      DropGoneHolders(gone, reg, &slot->holders_, &slot->holder_lease_ms_);
      SettleOwedLocked(*slot, push, pushed);
      if (deferred) {
        // The blob was not written: its next write is a full image, made by
        // the background sweep (or by a commit that cannot mirror in RAM).
        slot->blob_image_due_ = true;
        slot->bg_deferred_ = true;
        bg_due_.insert(TableBlockKey{dir, k});
      } else {
        SettleBlobWriteLocked(*slot, blob, wrc, mirror_failed);
        slot->bg_deferred_ = slot->bg_deferred_ && slot->blob_image_due_;
      }
      slot->durable_version_ = v;
      slot->committing_ = false;
    }
    if (wrc != 0) {
      rc = wrc;  // ENOSPC or EIO (WriteBlockBlob)
      break;
    }
  }
  if (ev_waiting) ev->wait_cyc_ += clio::run::CycleNow() - ev_w0;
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
    RecordChangeLocked(slot, dl, true);
    PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(req.id_),
                FsTagName(RowName(key, it->second), req.id_));
    return 0;
  }
  if (it != b.rows_.end()) {
    InodeRow &e = it->second;
    if (e.state_ != kRowLive) return (f & kInsFailBusy) ? EBUSY : kFsRetry;
    resp.id_ = e.id_;
    resp.type_ = e.type_;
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
    RecordChangeLocked(slot, dl, true);
    if ((f & kInsNoTagName) == 0) {
      PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(victim),
                  FsTagName(resp.str_, victim));
      PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(e.id_), tn);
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
  RecordChangeLocked(slot, dl, live);
  if (live && (f & kInsNoTagName) == 0) {
    PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(e.id_), tn);
  }
  resp.id_ = e.id_;
  resp.type_ = e.type_;
  resp.created_ = 1;
  resp.attr_.id_ = b.dir_;
  return 0;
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
  if ((f & kRmMarkLeaving) != 0) {
    e.state_ = kRowLeaving;
    dl.ops_.push_back({key, true, e});
    RecordChangeLocked(slot, dl, false);
    return 0;
  }
  const clio::run::u64 gone = e.id_;
  InodeRow gone_row;
  gone_row.type_ = e.type_;  // holders bump generations by the type
  b.rows_.erase(it);
  b.mtime_ = NowNs();
  dl.ops_.push_back({key, false, gone_row});
  RecordChangeLocked(slot, dl, true);
  if ((f & kRmNoTagName) == 0) {
    PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(gone),
                FsTagName(resp.str_, gone));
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
  e.spelling_ = spelling;
  b.mtime_ = NowNs();
  TableDelta dl;
  dl.ops_.push_back({key, true, e});
  RecordChangeLocked(slot, dl, true);
  PublishName(clio::cte::core::TagNameOp::kRename, FsUnpack(e.id_),
              FsTagName(resp.str_, e.id_), FsTagName(req.leaf_, e.id_));
  return 0;
}

clio::run::TaskResume Runtime::RowMutation(clio::run::u32 op,
                                           const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, req.block_) != container_id_) {
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  // kInsCreateOpen: create and open the new file inode here first (its
  // record stored and mirrored before its name exists, as in the two-step
  // create). Only this container's own ids: anything else is the sender's
  // to do in two steps, with nothing stored here.
  FsResp opened;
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
    int orc = 0;
    CLIO_CO_AWAIT(InodeCreateOpen(c, opened, orc));
    if (orc != 0) {
      resp.rc_ = static_cast<clio::run::u32>(
          orc == kFsRedirect ? kFsNoCombine : orc);
      CLIO_CO_RETURN;
    }
  }
  CLIO_CO_AWAIT(RowMutationBody(op, req, resp));
  if (create_open) {
    if (resp.rc_ == 0 && resp.created_ != 0 && resp.id_ == req.id_) {
      RegisterCreatorCopy(req, &opened);
      resp.opened_ = EncodeResp(opened);
    } else {
      // The name went elsewhere (or the insert failed): the inode was never
      // published; take it back so the sender's retry starts clean.
      FsReq d;
      d.id_ = req.id_;
      d.a_ = opened.handle_;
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
  const unsigned long long ev_l0 = ev::Now();
  CLIO_CO_AWAIT(LoadBlock(req.dir_id_, req.block_, slot, rc));
  ev::Span(ev::kFsRowLoad, ev_l0, ev::Now());
  if (rc != 0) {
    resp.rc_ = static_cast<clio::run::u32>(rc);
    CLIO_CO_RETURN;
  }
  const clio::run::u64 h = TableHash(KeyOf(req.leaf_));
  clio::run::u64 before = 0, after = 0;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      before = slot->blk_.version_;
      if (!BlockOwnsKey(slot->blk_, h)) {
        rc = kFsRedirect;  // it split: the caller re-walks
      } else if (slot->splitting_) {
        rc = kFsRetry;
      } else {
        // A requester that caches this block takes its change in the reply.
        slot->mutator_ = MutationSourceLocked(*slot, req);
        if (op == kTableInsert) {
          rc = InsertRowLocked(*slot, req, resp);
        } else if (op == kTableRemove) {
          rc = RemoveRowLocked(*slot, req, resp);
        } else {
          rc = RespellRowLocked(*slot, req, resp);
        }
        slot->mutator_ = kBatchLocal;
      }
      after = slot->blk_.version_;
    }
    if (rc != kFsRetry) break;
    const unsigned long long ev_y0 = ev::Now();
    CLIO_CO_AWAIT(clio::run::yield(50));
    if (ev_y0 != 0) row_ev.wait_cyc_ += clio::run::CycleNow() - ev_y0;
  }
  if (after != before) {
    int crc = 0;
    CLIO_CO_AWAIT(CommitBlock(slot, after, crc, evp));
    if (crc != 0 && rc == 0) rc = crc;
  } else if (rc == 0 && op == kTableInsert) {
    // The name was already there (an O_CREAT open of a file another node
    // is creating at this moment): its creator's change may not be
    // committed and pushed yet. Answering now handed out a row this
    // requester's own copy did not have, so the getattr libfuse makes right
    // after the create answered ENOENT and open(O_CREAT) failed (#1506 --
    // and a row that is not yet durable must not be revealed anyway). Wait
    // for the version that holds it, as its creator does.
    int crc = 0;
    CLIO_CO_AWAIT(CommitBlock(slot, after, crc, evp));
    if (crc != 0) rc = crc;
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

clio::run::TaskResume Runtime::SplitBlock(std::shared_ptr<TableBlockSlot> slot) {
  CLIO_TASK_BODY_BEGIN
  InodeTableBlock child;
  std::vector<std::string> moved;
  clio::run::u32 d = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    InodeTableBlock &b = slot->blk_;
    if (!slot->home_ || slot->splitting_ || b.sealed_ ||
        b.rows_.size() <= split_entries_ || b.depth_ >= kTableMaxDepth) {
      CLIO_CO_RETURN;
    }
    d = b.depth_;
    for (const auto &kv : b.rows_) {
      if (((TableHash(kv.first) >> d) & 1ULL) == 0) continue;
      // An operation in flight on this name finishes here first.
      if (kv.second.state_ != kRowLive) CLIO_CO_RETURN;
      moved.push_back(kv.first);
    }
    slot->splitting_ = true;
    child.dir_ = b.dir_;
    child.index_ = b.index_ + (1u << d);
    child.born_ = child.depth_ = d + 1;
    child.version_ = 1;
    child.mtime_ = b.mtime_;
    for (const std::string &leaf : moved) child.rows_[leaf] = b.rows_[leaf];
  }
  // The new block is written by its own home before the old one lets go:
  // until the old block's depth changes nobody routes to the new one, so a
  // crash in between leaves an unreachable orphan, never a lost row.
  FsReq ir;
  ir.dir_id_ = child.dir_;
  ir.block_ = child.index_;
  ir.str_ = EncodeTableBlock(child, false);
  FsResp irr;
  CLIO_CO_AWAIT(CallShard(BlockHome(child.dir_, child.index_),
                          kTableInstall, ir, irr));
  clio::run::u64 v = 0;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    if (irr.rc_ == 0) {
      InodeTableBlock &b = slot->blk_;
      TableDelta dl;
      for (const std::string &leaf : moved) {
        b.rows_.erase(leaf);
        dl.ops_.push_back({leaf, false, InodeRow()});
      }
      b.depth_ = d + 1;
      slot->blob_image_due_ = true;  // a split rewrites the block whole
      v = RecordChangeLocked(*slot, dl, true);
    }
    slot->splitting_ = false;
  }
  if (v != 0) {
    int crc = 0;
    CLIO_CO_AWAIT(CommitBlock(slot, v, crc));
  } else {
    HLOG(kWarning, "filesystem: splitting inode-table block {}/{} failed "
         "(rc {}); it stays whole", child.dir_, child.index_ - (1u << d),
         irr.rc_);
  }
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
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  slot->home_ = true;
  slot->persist_dirty_ = true;
  slot->blob_image_due_ = true;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    // A leftover from an earlier failed split of the same block is replaced.
    blocks_[TableBlockKey{slot->blk_.dir_, slot->blk_.index_}] = slot;
  }
  int rc = 0;
  CLIO_CO_AWAIT(CommitBlock(slot, slot->blk_.version_, rc));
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
    resp.rc_ = kFsRedirect;
    CLIO_CO_RETURN;
  }
  if ((req.flags_ & kCreateRepair) != 0) {
    // Only when truly missing (a crash between rmdir's halves left the
    // parent's row but not the table).
    std::shared_ptr<TableBlockSlot> have;
    int lrc = 0;
    CLIO_CO_AWAIT(LoadBlock(req.dir_id_, 0, have, lrc));
    if (lrc != ENOENT) {
      resp.rc_ = static_cast<clio::run::u32>(lrc);
      CLIO_CO_RETURN;
    }
  }
  auto slot = std::make_shared<TableBlockSlot>();
  InodeTableBlock &b = slot->blk_;
  b.dir_ = req.dir_id_;
  b.version_ = 1;
  b.mtime_ = NowNs();
  slot->home_ = true;
  slot->persist_dirty_ = true;
  slot->blob_image_due_ = true;
  {
    std::lock_guard<std::mutex> g(ns_mu_);
    blocks_[TableBlockKey{b.dir_, 0}] = slot;
  }
  int rc = 0;
  CLIO_CO_AWAIT(CommitBlock(slot, b.version_, rc));
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SealBlock(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (BlockHome(req.dir_id_, req.block_) != container_id_) {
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
      b.sealed_ = seal;
      slot->blob_image_due_ = true;  // seal/unseal rewrites the block whole
      v = RecordChangeLocked(*slot, TableDelta(), false);
    }
  }
  if (v != 0) {
    int crc = 0;
    CLIO_CO_AWAIT(CommitBlock(slot, v, crc));
  }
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
  // unsealed image in the meantime. An image the background writer took
  // before the seal must land (or be abandoned) first: written after the
  // drop, it would bring the removed directory's blob back (#1506).
  while (sealed != nullptr) {
    {
      std::lock_guard<std::mutex> g(ns_mu_);
      if (!sealed->bg_writing_) break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kCommitPollUs));
  }
  if (dir_journal_) {
    JournalDropBlock(req.dir_id_, req.block_);
  } else {
    auto d = cte_.AsyncDelBlob(FsUnpack(req.dir_id_),
                               TableBlockName(req.block_),
                               clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(d);
  }
  if (sealed != nullptr) {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
    if (it != blocks_.end() && it->second == sealed) {
      blocks_.erase(it);
      BumpDirGenGlobal();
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
    CLIO_CO_AWAIT(CallShard(BlockHome(dir, k), kTableSeal, r, resp));
    if (resp.rc_ != 0 && seal) {
      rc = resp.rc_ == kFsRedirect ? EBUSY : static_cast<int>(resp.rc_);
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
      CLIO_CO_AWAIT(CallShard(BlockHome(dir, k), kTableSeal, r, resp));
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
    CLIO_CO_AWAIT(CallShard(BlockHome(dir, k), kTableDrop, r, resp));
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
  std::shared_ptr<TableBlockSlot> slot;
  CLIO_CO_AWAIT(WalkToBlock(dir, key, slot, rc, lease));
  if (rc != 0) CLIO_CO_RETURN;
  std::lock_guard<std::mutex> g(ns_mu_);
  auto it = slot->blk_.rows_.find(key);
  if (it == slot->blk_.rows_.end() || it->second.state_ == kRowPending) {
    rc = ENOENT;
  } else {
    out = it->second;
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
  const auto t0 = std::chrono::steady_clock::now();
  // At least 200 attempts, and for as long as two nodes' views of a death
  // may disagree (the home redirects until it has seen it, #1506).
  for (int attempt = 0;
       attempt < 200 || std::chrono::steady_clock::now() - t0 <
                            std::chrono::seconds(kHomeFailoverWaitS);
       ++attempt) {
    std::shared_ptr<TableBlockSlot> slot;
    int rc = 0;
    CLIO_CO_AWAIT(WalkToBlock(req.dir_id_, KeyOf(req.leaf_), slot, rc));
    if (rc != 0) {
      resp = FsResp();
      resp.rc_ = static_cast<clio::run::u32>(rc);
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
    bool lost = false;
    CLIO_CO_AWAIT(CallShard(home, op, req, resp, &lost));
    // Our own change is in our copy before our caller hears of it.
    SettleMutationReply(req, resp, lost);
    // The block's home died with the call in flight: once it is declared
    // dead BlockHome names its stand-in, which serves the block from its
    // replicated CTE copy (#1263). Walk again rather than fail the lookup
    // in the ~10 s before the death is declared; bounded by this loop.
    if (lost) {
      CLIO_CO_AWAIT(clio::run::yield(std::min(500000.0, 50000.0 * (attempt + 1))));
      continue;
    }
    if (resp.rc_ != static_cast<clio::run::u32>(kFsRedirect)) CLIO_CO_RETURN;
    {
      // Our copy said the name was here and the home says it is not: drop
      // the copy (a push may still be on its way) and walk again.
      std::lock_guard<std::mutex> g(ns_mu_);
      auto it = blocks_.find(TableBlockKey{req.dir_id_, req.block_});
      if (it != blocks_.end() && !it->second->home_ &&
          !it->second->committing_) {
        blocks_.erase(it);
        BumpDirGenGlobal();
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
  if (dir_journal_) {
    JournaledHomeKeys(&keys);
  } else {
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
        PublishName(clio::cte::core::TagNameOp::kAddName,
                    FsUnpack(kv.second.id_),
                    FsTagName(RowName(kv.first, kv.second), kv.second.id_));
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

void Runtime::LowerRenewOk(const std::vector<RenewItem> &items) {
  for (const RenewItem &it : items) {
    clio::run::u64 lease = 0;
    if (it.kind == 1) {
      std::lock_guard<std::mutex> g(icache_mu_);
      auto ci = icache_.find(it.id);
      if (ci != icache_.end()) lease = ci->second.lease_until_ms_;
    } else {
      std::lock_guard<std::mutex> g(ns_mu_);
      auto bi = blocks_.find(TableBlockKey{it.id, it.index});
      if (bi != blocks_.end()) lease = bi->second->lease_until_ms_;
    }
    renew_ok_ = std::min(renew_ok_, lease);
  }
}

void Runtime::ApplyRenewReply(clio::run::u32 home,
                              const std::vector<RenewItem> &items,
                              const FsResp &resp, clio::run::u64 sent_ms) {
  if (resp.rc_ != 0 || resp.str_.size() != items.size()) {
    LowerRenewOk(items);
    return;
  }
  {
    std::vector<RenewItem> refused;
    for (size_t i = 0; i < items.size(); ++i) {
      if (resp.str_[i] == 0) refused.push_back(items[i]);
    }
    LowerRenewOk(refused);
  }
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
        PublishInodeCopyLocked(items[i].id, it->second);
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
    std::map<clio::run::u32, std::vector<RenewItem>> *by_home,
    clio::run::u64 *floor) {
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
      ClearInodeCopyLocked(it->first);
      BumpDirGen(it->first);
      it = icache_.erase(it);
    } else {
      ++it;
    }
  }
  for (const auto &kv : icache_) {
    const InodeCacheEnt &e = kv.second;
    if (e.home_ == container_id_ || e.lease_until_ms_ <= now) continue;
    if (e.home_ != InodeOwner(kv.first)) {
      // Its home moved (failover or handback): not renewable, and the
      // round's bound may not exceed its own lease.
      *floor = std::min(*floor, e.lease_until_ms_);
      continue;
    }
    if (e.lease_until_ms_ > soon) continue;
    RenewItem it;
    it.kind = 1;
    it.id = kv.first;
    it.version = e.seq_;
    it.reg = e.attr_.size_;
    (*by_home)[e.home_].push_back(it);
  }
}

void Runtime::CollectBlockRenewals(
    clio::run::u64 now,
    std::map<clio::run::u32, std::vector<RenewItem>> *by_home,
    clio::run::u64 *floor) {
  const clio::run::u64 soon = now + kRenewAheadMs;
  std::lock_guard<std::mutex> g(ns_mu_);
  bool dropped = false;  // an expired block copy (see the inodes above)
  for (auto it = blocks_.begin(); it != blocks_.end();) {
    const TableBlockSlot &s = *it->second;
    if (!s.home_ && s.lease_until_ms_ <= now && !s.committing_ &&
        !s.splitting_) {
      it = blocks_.erase(it);
      dropped = true;
    } else {
      ++it;
    }
  }
  if (dropped) BumpDirGenGlobal();
  for (const auto &kv : blocks_) {
    const TableBlockSlot &s = *kv.second;
    if (s.home_ || s.lease_until_ms_ <= now) continue;
    if (s.home_id_ != BlockHome(kv.first.dir_, kv.first.index_)) {
      *floor = std::min(*floor, s.lease_until_ms_);
      continue;
    }
    if (s.committing_ || s.lease_until_ms_ > soon || s.reg_ == 0) continue;
    RenewItem it;
    it.kind = 0;
    it.id = kv.first.dir_;
    it.index = kv.first.index_;
    it.version = s.blk_.version_;
    it.reg = s.reg_;
    (*by_home)[s.home_id_].push_back(it);
  }
}

clio::run::TaskResume Runtime::RenewCopies() {
  CLIO_TASK_BODY_BEGIN
  if (NumContainers() <= 1) CLIO_CO_RETURN;
  std::map<clio::run::u32, std::vector<RenewItem>> by_home;
  const clio::run::u64 epoch0 = CLIO_IPC->GetMembershipEpoch();
  // The round's start is read BEFORE the copies are classified: a copy not
  // due then has a lease past start + kRenewAheadMs, which the bound uses.
  renew_tick_ms_ = SteadyMs();
  clio::run::u64 renew_ok_floor = ~0ull;  // copies whose home moved
  CollectInodeRenewals(renew_tick_ms_, &by_home, &renew_ok_floor);
  CollectBlockRenewals(renew_tick_ms_, &by_home, &renew_ok_floor);
  // Every copy stays valid until renew_ok: those not due were already
  // valid past tick + kRenewAheadMs; those due were renewed past it, or
  // lower it to their own lease (refused, behind, or their home down).
  renew_ok_ = std::min(renew_tick_ms_ + kRenewAheadMs, renew_ok_floor);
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
        LowerRenewOk(hv.second);  // a dead home renews nothing
        continue;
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
      LowerRenewOk(*pd.items);
      ParkPush(std::move(pd.f));
    }
  }
  // A membership change during the round may have moved homes after the
  // copies were classified: publish nothing then (the watch below resets).
  if (dir_gen_ != nullptr && CLIO_IPC->GetMembershipEpoch() == epoch0) {
    dir_gen_->renew_ok_ms_.store(renew_ok_, std::memory_order_release);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::filesystem
