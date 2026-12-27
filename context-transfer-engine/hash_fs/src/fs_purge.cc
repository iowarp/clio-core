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
 * Purges wait for durable name removals (#1657; the rule is in fs_purge.h).
 *
 * PurgeDrain commits every metadata container before it purges a batch. A
 * live container that fails to commit makes the whole batch wait. After a
 * node loss a commit proves nothing: the lost node may have taken the
 * removal with it and bring the name back. Those inodes are held, and
 * HeldPurgeTick asks the names' homes (the stand-in, or the restarted node)
 * before anything is destroyed: a name that is back keeps its file.
 */
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>

namespace clio::cte::hash_fs {

namespace {
/** Inodes probed per tick. */
constexpr size_t kHeldPurgePass = 4096;

/** The #1657 controls, for tests that must fail without the wait. */
enum PurgeControl {
  kFullWait = 0,
  kNoCommit = 1,  ///< CLIO_TEST_NO_PURGE_COMMIT=1: purge at once
  /** CLIO_TEST_NO_PURGE_COMMIT=2: commit, but never probe; what the orphan
   *  record lists is purged whatever its inode says. */
  kNoProbe = 2,
};

/** @return the control CLIO_TEST_NO_PURGE_COMMIT asks for */
PurgeControl Control() {
  static const PurgeControl v = [] {
    const char *e = std::getenv("CLIO_TEST_NO_PURGE_COMMIT");
    if (e == nullptr) return kFullWait;
    return e[0] == '1' ? kNoCommit : e[0] == '2' ? kNoProbe : kFullWait;
  }();
  return v;
}
}  // namespace

bool Runtime::PurgeStopped() {
  static const std::string path = [] {
    const char *e = std::getenv("CLIO_TEST_PURGE_STOP_FILE");
    return std::string(e != nullptr ? e : "");
  }();
  return !path.empty() && std::ifstream(path).good();
}

void Runtime::NotePurgeFailures(const std::vector<clio::run::u64> &ids) {
  constexpr size_t kMaxKnown = 1024;
  std::lock_guard<std::mutex> g(purge_mu_);
  auto &known = purge_known_failures_;
  known.insert(known.end(), ids.begin(), ids.end());
  if (known.size() > kMaxKnown) {
    known.erase(known.begin(), known.end() - kMaxKnown);
  }
}

clio::run::TaskResume Runtime::CommitNameRemovals(
    const std::vector<PurgeItem> &work, PurgeCommit &out) {
  CLIO_TASK_BODY_BEGIN
  // Directory blocks go straight to the cores when the metadata pool is
  // separate: one commit round on each covers every block change made so
  // far, whichever tag it names. Through the data chain each directory's
  // tag is synced, so a cache above the cores writes its blocks down first.
  std::set<clio::run::u64> dirs;
  if (!meta_separate_) {
    for (const PurgeItem &item : work) {
      for (const GoneName &n : item.names_) dirs.insert(n.dir_);
    }
  }
  // Always at least one round: names removed before this process loaded
  // the inode are not listed.
  if (dirs.empty()) dirs.insert(FsPack(FsRootId()));
  // (fsync_mode "deferred" makes a round a no-op: durability is given up
  // there by configuration, for names as for data.)
  for (auto it = dirs.begin(); it != dirs.end(); ++it) {
    // A failed write stays recorded for the fsync that must report it; this
    // sync fails for it once, so that the batch waits for another round.
    std::vector<clio::run::u64> known;
    {
      std::lock_guard<std::mutex> g(purge_mu_);
      known = purge_known_failures_;
    }
    auto st = meta_.AsyncSyncTag(
        FsUnpack(*it), clio::run::PoolQuery::Broadcast(), -1, &known);
    CLIO_CO_AWAIT(st);
    NotePurgeFailures(st->failures_);
    PurgeCommit one;
    one.ran_ = true;
    one.rc_ = st->GetReturnCode();
    one.containers_ = st->containers_;
    one.data_rc_ = st->data_rc_;
    one.liveness_age_ns_ = st->liveness_age_ns_;
    if (out.ran_) {
      if (one.rc_ == 0) one.rc_ = out.rc_;
      one.data_rc_ = clio::cte::core::WorseSyncRc(one.data_rc_, out.data_rc_);
      one.liveness_age_ns_ =
          std::min(one.liveness_age_ns_, out.liveness_age_ns_);
    }
    out = one;
    if (PurgeCommitFailed(out)) break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SelectDurableRemovals(
    std::vector<PurgeItem> &work, bool held, std::vector<PurgeItem> &ready) {
  CLIO_TASK_BODY_BEGIN
  if (work.empty()) CLIO_CO_RETURN;
  if (Control() == kNoCommit) {
    ready.swap(work);
    CLIO_CO_RETURN;
  }
  PurgeCommit commit;
  CLIO_CO_AWAIT(CommitNameRemovals(work, commit));
  const clio::run::u64 now = SteadyMs();
  const clio::run::u64 margin = PurgeDeathMarginMs(NumContainers());
  std::vector<PurgeItem> hold, retry;
  for (PurgeItem &item : work) {
    PurgeVerdict v =
        JudgePurge(commit, item.checked_ms_, item.confirm_, now, margin);
    if (v == PurgeVerdict::kProbe && Control() == kNoProbe) {
      v = PurgeVerdict::kPurge;
    }
    switch (v) {
      case PurgeVerdict::kPurge:
        ready.push_back(std::move(item));
        break;
      case PurgeVerdict::kRetry:
        (held ? hold : retry).push_back(std::move(item));
        break;
      case PurgeVerdict::kProbe:
        hold.push_back(std::move(item));
        break;
    }
  }
  if (!held) {
    if (!PurgeCommitFailed(commit)) {
      if (purge_retry_.Succeed()) {
        HLOG(kInfo, "filesystem: commits work again; purging the unlinked "
             "files that waited");
      }
    } else if (purge_retry_.Fail(SteadyMs())) {
      HLOG(kWarning, "filesystem: a commit failed (rc {}, worst {}); "
           "{} unlinked file(s) keep their space until one succeeds",
           commit.rc_, commit.data_rc_, retry.size());
    }
  }
  std::lock_guard<std::mutex> g(purge_mu_);
  if (!hold.empty()) HoldPurgesLocked(std::move(hold));
  if (purge_pending_.size() + retry.size() > kHeldPurgeMax) {
    HLOG(kError, "filesystem: {} unlinked files wait for a commit; the space "
         "of {} of them is leaked", purge_pending_.size() + retry.size(),
         retry.size());
    CLIO_CO_RETURN;
  }
  purge_pending_.insert(purge_pending_.begin(), retry.begin(), retry.end());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::HoldPurgesLocked(std::vector<PurgeItem> items) {
  size_t leaked = 0;
  for (PurgeItem &item : items) {
    if (purge_held_.size() >= kHeldPurgeMax) {
      ++leaked;
      continue;
    }
    item.confirm_ = true;
    purge_held_.push_back(std::move(item));
  }
  orphans_dirty_ = true;  // a restart must not forget them
  if (leaked != 0) {
    HLOG(kError, "filesystem: {} unlinked files already wait for a lost "
         "node's directory; the space of {} more is leaked",
         purge_held_.size(), leaked);
  }
  if (purge_held_.size() >= held_report_) {
    HLOG(kWarning, "filesystem: {} unlinked files keep their space until "
         "the homes of their names confirm the removal (a node was lost)",
         purge_held_.size());
    held_report_ = purge_held_.size() * 2;
  }
}

clio::run::u64 Runtime::AllNodesUpEpoch() {
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (!clio::cte::core::ContainerNodeAlive(pool_id_, c)) return 0;
  }
  auto *ipc = CLIO_IPC;
  return 1 + ipc->LastLivenessChangeNs() + ipc->HeldDeadSeq();
}

clio::run::TaskResume Runtime::ProbeGoneNames(const PurgeItem &item,
                                              std::set<clio::run::u64> &silent,
                                              std::vector<GoneName> &gone,
                                              clio::run::u32 &back,
                                              bool &known) {
  CLIO_TASK_BODY_BEGIN
  back = 0;
  known = true;
  for (size_t i = 0; i < item.names_.size(); ++i) {
    const GoneName &n = item.names_[i];
    if (silent.count(n.dir_) != 0) {
      known = false;
      continue;
    }
    const clio::run::u64 epoch = AllNodesUpEpoch();
    // The authoritative answer, from the block's home.
    FsReq probe;
    probe.dir_id_ = n.dir_;
    probe.leaf_ = n.leaf_;
    probe.id_ = FsPack(item.id_);
    probe.flags_ = kRmProbe | kRmFailBusy;
    FsResp pr;
    CLIO_CO_AWAIT(TableOp(kTableRemove, probe, pr));
    const int rc = static_cast<int>(pr.rc_);
    if (rc == 0) {
      ++back;
    } else if (rc == ENOENT) {
      gone.push_back(n);  // no such name, or another file's
    } else if (rc == kNoTableBlock && epoch != 0 &&
               epoch == AllNodesUpEpoch()) {
      // No block. A stand-in that cannot see the lost node's copy says the
      // same, but every node was up all along: the directory is gone.
      gone.push_back(n);
    } else {
      silent.insert(n.dir_);
      known = false;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::SetLinksLocked(clio::run::u32 links, InodeState *fi) {
  const auto delta = static_cast<clio::run::i64>(links) -
                     static_cast<clio::run::i64>(fi->nlink_);
  if (delta != 0) ChangeLinks(fi, container_id_, delta);
}

bool Runtime::KeepNamelessLocked(InodeState &fi) {
  if (!fi.gone_names_.empty() || Control() != kFullWait) return false;
  SetLinksLocked(1, &fi);
  fi.orphan_ = false;
  LogInode(fi);
  HLOG(kWarning, "filesystem: inode {} has no links, but which names it had "
       "is not known; it is kept, since one may still point at it",
       FsPack(fi.tag_id_));
  return true;
}

clio::run::TaskResume Runtime::KeepRevivedInode(
    const PurgeItem &item, clio::run::u32 links,
    const std::vector<GoneName> &gone, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = false;
  const clio::run::u64 packed = FsPack(item.id_);
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    dying_.erase(packed);  // EnsureInode may load it again
  }
  int err = 0;
  CLIO_CO_AWAIT(EnsureInode(packed, &err));
  std::shared_ptr<InodeState> fi = FindInode(packed);
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    if (fi == nullptr) {
      dying_.insert(packed);
    } else {
      SetLinksLocked(links, fi.get());
      fi->orphan_ = false;
      fi->gone_names_ = gone;
      LogInode(*fi);
      ok = true;
    }
  }
  if (!ok) {
    HLOG(kError, "filesystem: inode {} has a name again after a node loss, "
         "but its record cannot be loaded (rc {}); it will be retried",
         packed, err);
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(FlushInodes());
  HLOG(kWarning, "filesystem: inode {} was unlinked, but a node loss or a "
       "restart undid it: the file is kept with {} link(s)", packed, links);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HeldPurgeTick() {
  CLIO_TASK_BODY_BEGIN
  if (!held_retry_.Due(SteadyMs()) || PurgeStopped()) CLIO_CO_RETURN;
  std::vector<PurgeItem> work;
  {
    std::lock_guard<std::mutex> g(purge_mu_);
    // The previous pass still runs (it may wait out a failover).
    if (!purge_checking_.empty() || purge_held_.empty()) CLIO_CO_RETURN;
    const size_t n = std::min(purge_held_.size(), kHeldPurgePass);
    work.assign(purge_held_.begin(), purge_held_.begin() + n);
    purge_held_.erase(purge_held_.begin(), purge_held_.begin() + n);
    purge_checking_ = work;  // still in the orphan record
  }
  std::vector<PurgeItem> gone, unknown;
  std::set<clio::run::u64> silent;  // directories whose home did not answer
  size_t kept = 0;
  for (size_t i = 0; i < work.size(); ++i) {
    // From before the probe: a death after this voids its answer.
    const clio::run::u64 asked = SteadyMs();
    clio::run::u32 back = 0;
    bool known = true;
    std::vector<GoneName> still_gone;
    if (Control() == kFullWait) {
      CLIO_CO_AWAIT(
          ProbeGoneNames(work[i], silent, still_gone, back, known));
    }
    if (back != 0) {
      // One name is enough to keep the file. Those not heard about may be
      // back too and count as links: too many leaks the file once it is
      // unlinked, too few would empty it.
      const auto links = static_cast<clio::run::u32>(work[i].names_.size() -
                                                     still_gone.size());
      bool ok = false;
      CLIO_CO_AWAIT(KeepRevivedInode(work[i], links, still_gone, ok));
      if (!ok) {
        unknown.push_back(work[i]);
        continue;
      }
      ++kept;
    } else if (!known) {
      unknown.push_back(work[i]);
    } else {
      gone.push_back(work[i]);
      gone.back().checked_ms_ = asked;
      gone.back().confirm_ = false;
    }
  }
  std::vector<PurgeItem> ready;
  CLIO_CO_AWAIT(SelectDurableRemovals(gone, /*held=*/true, ready));
  CLIO_CO_AWAIT(PurgeItems(ready));
  {
    std::lock_guard<std::mutex> g(purge_mu_);
    purge_checking_.clear();
    if (!unknown.empty()) HoldPurgesLocked(std::move(unknown));
    if (purge_held_.empty()) held_report_ = kHeldPurgeReport;
    orphans_dirty_ = true;  // the next drain tick rewrites the record
  }
  if (kept != 0 || !ready.empty()) {
    held_retry_.Succeed();
  } else {
    held_retry_.Fail(SteadyMs());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HoldRecoveredOrphans(
    const std::vector<OrphanNames> &orphans) {
  CLIO_TASK_BODY_BEGIN
  std::vector<PurgeItem> items;
  size_t nameless = 0;
  for (const OrphanNames &o : orphans) {
    CLIO_CO_AWAIT(EnsureInode(o.id_));
    std::lock_guard<std::mutex> g(meta_mu_);
    PurgeItem item;
    item.id_ = FsUnpack(o.id_);
    item.data_ = true;
    item.xattr_ = true;  // unknown: deleting none is harmless
    auto it = inodes_.find(o.id_);
    if (it != inodes_.end()) {
      InodeState &fi = *it->second;
      // With a link, another node gave it a name in an outage, which this one
      // learned of just now: it is a file again (#1676). Open again since this
      // container started (this can run long after the start), it stays an
      // orphan until that handle closes.
      fi.orphan_ = fi.nlink_ == 0;
      if (fi.gone_names_.empty()) fi.gone_names_ = o.names_;
      const bool linked = fi.nlink_ != 0 && Control() != kNoProbe;
      if (linked || fi.open_count_ > 0) continue;
      // Its stream may not be restored yet: the size is not trusted.
      item = MakePurgeItem(fi, /*size_trusted=*/false);
    }
    if (o.names_.empty()) {
      ++nameless;
      continue;
    }
    // Not loadable until decided: an open in between would find a record
    // that says no links.
    inodes_.erase(o.id_);
    evicted_inodes_.erase(o.id_);
    reconciled_recs_.erase(o.id_);
    dying_.insert(o.id_);
    item.names_ = o.names_;
    item.orphan_ = true;
    items.push_back(std::move(item));
  }
  if (nameless != 0) {
    HLOG(kWarning, "filesystem: the orphan record of an earlier build lists "
         "{} file(s) without their names; they are kept, since a name may "
         "still point at them", nameless);
  }
  std::lock_guard<std::mutex> g(purge_mu_);
  if (!items.empty()) HoldPurgesLocked(std::move(items));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
