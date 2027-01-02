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
 * Transport between filesystem containers (ShardOp), inodes, the deferred
 * data purge, the CTE tag-name publisher and the small per-container system
 * records (id reservations, orphans). The inode table lives in
 * fs_inode_table.cc.
 *
 * Multi-step operations (mkdir, rmdir, rename, link) keep consistency with
 * per-entry states instead of locks held across network round trips: a
 * PENDING entry is reserved but invisible, a LEAVING entry is still visible
 * but cannot be mutated by anyone else. Operations that must wait on such an
 * entry yield and retry; two-party operations (rename, link) fail EBUSY
 * instead and back off, which is what keeps two crossing renames from
 * deadlocking or building a directory cycle.
 */
#include <cerrno>
#include <fcntl.h>
#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <clio_ctp/util/config_parse.h>
#include <clio_runtime/pool_manager.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>
#include <clio_runtime/evlat.h>

namespace clio::cte::hash_fs {

namespace ev = clio::run::evlat;

namespace {

/** Poll interval of a truncate waiting out fenced size raises (us). */
constexpr double kTruncateWaitUs = 1000.0;

/** Wall-clock nanoseconds (the timestamps stat reports). */
inline clio::run::u64 NowNs() { return clio::cte::core::GetWallTimeNs(); }

// ---- ShardOp request / response codec ----

/** Encode a request. */
void EncReq(const Runtime::FsReq &r, std::string *out) {
  FsEnc e(out);
  e.Str(r.dir_);
  e.Str(r.leaf_);
  e.Str(r.str_);
  e.Str(r.str2_);
  e.U64(r.id_);
  e.U64(r.a_);
  e.U64(r.b_);
  e.U32(r.type_);
  e.U32(r.flags_);
  e.U32(r.mode_);
  e.U32(r.uid_);
  e.U32(r.gid_);
  e.U64(r.dir_id_);
  e.U32(r.block_);
  e.U32(r.from_);
  e.U64(r.have_);
  e.U64(r.reg_);
  e.U32(r.writer_);
  e.U64(r.birth_);
}

/** Decode a request. @return false on a malformed buffer */
bool DecReq(const std::string &s, Runtime::FsReq *r) {
  FsDec d(s.data(), s.size());
  return d.Str(&r->dir_) && d.Str(&r->leaf_) && d.Str(&r->str_) &&
         d.Str(&r->str2_) && d.U64(&r->id_) && d.U64(&r->a_) &&
         d.U64(&r->b_) && d.U32(&r->type_) && d.U32(&r->flags_) &&
         d.U32(&r->mode_) && d.U32(&r->uid_) && d.U32(&r->gid_) &&
         d.U64(&r->dir_id_) && d.U32(&r->block_) && d.U32(&r->from_) &&
         d.U64(&r->have_) && d.U64(&r->reg_) && d.U32(&r->writer_) &&
         d.U64(&r->birth_);
}

/** Encode a response. */
void EncResp(const Runtime::FsResp &r, std::string *out) {
  FsEnc e(out);
  e.U32(r.rc_);
  e.U64(r.id_);
  e.U32(r.type_);
  e.U64(r.old_id_);
  e.U32(r.old_type_);
  e.U32(r.created_);
  e.U64(r.handle_);
  Runtime::EncodeAttr(e, r.attr_);
  e.Str(r.str_);
  e.U64(r.reg_);
  e.Str(r.deltas_);
  e.Str(r.opened_);
  e.U32(r.multi_writer_);
  e.U32(r.unsure_);
}

/** Decode a response. @return false on a malformed buffer */
bool DecResp(const std::string &s, Runtime::FsResp *r) {
  FsDec d(s.data(), s.size());
  return d.U32(&r->rc_) && d.U64(&r->id_) && d.U32(&r->type_) &&
         d.U64(&r->old_id_) && d.U32(&r->old_type_) && d.U32(&r->created_) &&
         d.U64(&r->handle_) && Runtime::DecodeAttr(d, &r->attr_) && d.Str(&r->str_) &&
         d.U64(&r->reg_) && d.Str(&r->deltas_) && d.Str(&r->opened_) &&
         d.U32(&r->multi_writer_) && d.U32(&r->unsure_);
}

}  // namespace

bool Runtime::DecodeReq(const std::string &s, FsReq *r) {
  return DecReq(s, r);
}

std::string Runtime::EncodeResp(const FsResp &r) {
  std::string out;
  EncResp(r, &out);
  return out;
}

bool Runtime::DecodeResp(const std::string &s, FsResp *r) {
  return DecResp(s, r);
}

void Runtime::EncodeAttr(FsEnc &e, const FsAttr &a) {
  e.U64(a.id_);
  e.U32(a.type_);
  e.U64(a.size_);
  e.U32(a.nlink_);
  e.U32(a.mode_);
  e.U32(a.uid_);
  e.U32(a.gid_);
  e.U64(a.atime_);
  e.U64(a.mtime_);
  e.U64(a.ctime_);
  e.U64(a.parent_);
  e.Str(a.parent_key_);
  e.U32(a.volume_flags_);
  e.U32(a.has_xattr_);
  e.U64(a.mark_.writer_);
  e.U64(a.mark_.last_);
  e.U64(a.mark_.other_);
}

bool Runtime::DecodeAttr(FsDec &d, FsAttr *a) {
  return d.U64(&a->id_) && d.U32(&a->type_) && d.U64(&a->size_) &&
         d.U32(&a->nlink_) && d.U32(&a->mode_) && d.U32(&a->uid_) &&
         d.U32(&a->gid_) && d.U64(&a->atime_) && d.U64(&a->mtime_) &&
         d.U64(&a->ctime_) && d.U64(&a->parent_) && d.Str(&a->parent_key_) &&
         d.U32(&a->volume_flags_) && d.U32(&a->has_xattr_) &&
         d.U64(&a->mark_.writer_) && d.U64(&a->mark_.last_) &&
         d.U64(&a->mark_.other_);
}

// ===========================================================================
// Ownership and transport
// ===========================================================================

clio::run::u32 Runtime::NumContainers() {
  if (num_containers_ != 0) return num_containers_;
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::PoolInfo *pi =
      pm != nullptr ? pm->GetPoolInfo(pool_id_) : nullptr;
  if (pi != nullptr && pi->num_containers_ != 0) {
    num_containers_ = pi->num_containers_;
    return num_containers_;
  }
  // Pool not registered yet (still inside Create): the pool has one
  // container per node, so the host count is the same number.
  auto *ipc = CLIO_IPC;
  const size_t n = ipc != nullptr ? ipc->GetNumHosts() : 1;
  return n == 0 ? 1u : static_cast<clio::run::u32>(n);
}

clio::run::u32 Runtime::InodeHome(clio::run::u64 packed) {
  return FsIdHasHome(packed)
             ? FsIdHome(packed)
             : static_cast<clio::run::u32>(FsMix64(packed)) % NumContainers();
}

clio::run::u32 Runtime::InodeOwner(clio::run::u64 packed) {
  const clio::run::u32 home = InodeHome(packed);
  // While the home's node is dead its successor serves the inode, loaded
  // from its CTE record (which replication keeps reachable) -- the same
  // rule the CTE uses for the dead node's blobs.
  return clio::cte::core::FailoverContainer(pool_id_, home);
}

clio::run::TaskResume Runtime::CallShard(clio::run::u32 target,
                                         clio::run::u32 op, const FsReq &req,
                                         FsResp &resp, bool *node_lost,
                                         bool *not_owner) {
  CLIO_TASK_BODY_BEGIN
  if (node_lost != nullptr) *node_lost = false;
  if (not_owner != nullptr) *not_owner = false;
  if (target == container_id_) {
    CLIO_CO_AWAIT(ExecShardOp(op, req, resp));
    if (resp.rc_ == static_cast<clio::run::u32>(kFsNotOwnerYet)) {
      // Membership moved the inode away between the caller's choice and now.
      if (not_owner != nullptr) *not_owner = true;
      if (node_lost != nullptr) *node_lost = true;
      resp = FsResp();
      resp.rc_ = EIO;
    }
    CLIO_CO_RETURN;
  }
  if (clio::run::Run2RunFailFastDead() &&
      !clio::cte::core::ContainerNodeAlive(pool_id_, target) &&
      !clio::cte::core::Unreachable(pool_id_, target)) {
    // Its node is held dead here, but someone will serve this in a moment: a
    // stand-in, or the node itself, which others hear again (#1757). Not
    // sent, so asking again is safe for every operation. (Without the
    // fail-fast setting the runtime keeps the request and waits itself.)
    if (not_owner != nullptr) *not_owner = true;
    if (node_lost != nullptr) *node_lost = true;
    resp = FsResp();
    resp.rc_ = EIO;
    CLIO_CO_RETURN;
  }
  std::string enc;
  EncReq(req, &enc);
  const auto shard_t0 = std::chrono::steady_clock::now();
  auto t = self_.AsyncShardOp(
      op, enc,
      clio::run::PoolQuery::DirectId(
          static_cast<clio::run::ContainerId>(target)));
  CLIO_CO_AWAIT(t);
  resp = FsResp();
  const bool answered =
      t->GetReturnCode() == 0 && DecResp(t->resp_.str(), &resp);
  if (answered && resp.rc_ == static_cast<clio::run::u32>(kFsNotOwnerYet)) {
    // The target does not own it yet (it has not declared the home dead):
    // as unreachable as the home, for this call.
    if (not_owner != nullptr) *not_owner = true;
    if (node_lost != nullptr) *node_lost = true;
    resp = FsResp();
    resp.rc_ = EIO;
  } else if (!answered) {
    // The owner is unreachable (dead node, network timeout): the state it
    // owns is unavailable, which POSIX can only express as an I/O error.
    if (node_lost != nullptr &&
        clio::cte::core::IsNodeLostRc(
            static_cast<clio::run::u32>(t->GetReturnCode()))) {
      *node_lost = true;
    }
    resp = FsResp();
    resp.rc_ = EIO;
    resp.unsure_ = 1;
  }
  {
    // A shard call that took seconds, and where it went (#1169: a stat
    // took 274 s with two nodes down). Rate-limited.
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - shard_t0)
                          .count();
    if (ms > 2000.0) {
      static std::atomic<clio::run::u64> logged{0};
      const clio::run::u64 k = logged.fetch_add(1, std::memory_order_relaxed);
      if (k < 16 || k % 256 == 0) {
        auto *pm = CLIO_POOL_MANAGER;
        HLOG(kWarning, "filesystem: shard op {} to container {} (node {}, "
             "alive {}) took {} ms; task rc {}, resp rc {} ({} such calls)",
             op, target, pm->GetContainerNodeId(pool_id_, target),
             clio::cte::core::ContainerNodeAlive(pool_id_, target), ms,
             t->GetReturnCode(), resp.rc_, k + 1);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::HomeMovedWait::AskAgain(const char *what, clio::run::u64 id) {
  const clio::run::u64 now = SteadyMs();
  if (since_ms_ == 0) {
    since_ms_ = now;
    what_ = what;
    id_ = id;
  }
  return now - since_ms_ < kHomeMovedWaitMs;
}

Runtime::HomeMovedWait::~HomeMovedWait() {
  if (since_ms_ == 0) return;
  const clio::run::u64 ms = SteadyMs() - since_ms_;
  if (ms < kHomeMovedLogMs) return;
  HLOG(kWarning, "filesystem: an operation on {} {} looked for the node that "
       "serves it for {} ms{}", what_, id_, ms,
       ms >= kHomeMovedWaitMs ? "; the operation fails" : "");
}

clio::run::TaskResume Runtime::CallInodeOwner(clio::run::u32 op,
                                              const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  HomeMovedWait moved;
  for (;;) {
    bool not_owner = false;
    CLIO_CO_AWAIT(CallShard(InodeOwner(req.id_), op, req, resp, nullptr,
                            &not_owner));
    if (!not_owner || !moved.AskAgain("inode", req.id_)) break;
    CLIO_CO_AWAIT(clio::run::yield(kHomeMovedPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ShardOp(clio::run::shared_ptr<ShardOpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  FsReq req;
  FsResp resp;
  if (task->op_ == kShardRenewTick) {
    CLIO_CO_AWAIT(RenewCopies());
  } else if (task->op_ == kShardPurgeDrain) {
    CLIO_CO_AWAIT(ExpireAppendRanges());
    CLIO_CO_AWAIT(PurgeDrain());
  } else if (task->op_ == kShardSysTags) {
    CLIO_CO_AWAIT(StepSysTags());
  } else if (task->op_ == kShardPurgeHeld) {
    CLIO_CO_AWAIT(HeldPurgeTick());
  } else if (task->op_ == kTableBgImage) {
    // Periodic housekeeping, scheduled with an empty request like the ops
    // above: membership changes and the home cache's budget.
    WatchMembership();
    EvictHomeItems();  // the home cache's budget (at most once a second)
  } else if (task->op_ == kTableBgFlush) {
    CLIO_CO_AWAIT(FlushOwedBlocks());
  } else if (!DecReq(task->req_.str(), &req)) {
    resp.rc_ = EINVAL;
  } else {
    CLIO_CO_AWAIT(ExecShardOp(task->op_, req, resp));
  }
  std::string enc;
  EncResp(resp, &enc);
  task->resp_ = clio::run::priv::string(CTP_MALLOC, enc);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::Future<ShardOpTask> Runtime::SendShard(clio::run::u32 target,
                                                  clio::run::u32 op,
                                                  const FsReq &req) {
  std::string enc;
  EncReq(req, &enc);
  return self_.AsyncShardOp(
      op, enc,
      clio::run::PoolQuery::DirectId(
          static_cast<clio::run::ContainerId>(target)));
}

bool Runtime::ReadShardResp(clio::run::Future<ShardOpTask> &f, FsResp *resp) {
  *resp = FsResp();
  if (f->GetReturnCode() != 0 || !DecResp(f->resp_.str(), resp)) {
    *resp = FsResp();
    resp->rc_ = EIO;
    return false;
  }
  return true;
}

clio::run::TaskResume Runtime::ExecShardOp(clio::run::u32 op, const FsReq &req,
                                           FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  int rc = 0;
  // Records dirtied from here on are this op's: only their failure fails it.
  const clio::run::u64 since = DirtySeq();
  switch (op) {
    case kTableInsert:
    case kTableRemove:
    case kTableRespell:
      CLIO_CO_AWAIT(RowMutation(op, req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTableCreate:
      CLIO_CO_AWAIT(CreateTable(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTableSeal:
      CLIO_CO_AWAIT(SealBlock(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTableFetch:
      CLIO_CO_AWAIT(ServeBlockFetch(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTablePush: rc = ApplyTablePush(req); break;
    case kShardRenew: ServeRenew(req, resp); break;
    case kTableStandInFetch:
      CLIO_CO_AWAIT(ServeStandInFetch(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kShardTrust: ServeTrust(resp); break;
    case kTableTnFlush: CLIO_CO_AWAIT(FlushNames()); break;
    case kTableLoadBlocks:
      CLIO_CO_AWAIT(LoadBlockGroup(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTableInstall:
      CLIO_CO_AWAIT(InstallBlock(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kTableDrop:
      CLIO_CO_AWAIT(DropBlock(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kShardInodePush: rc = ApplyInodePush(req); break;
    case kShardPurgeLocal:
      CLIO_CO_AWAIT(PurgeLocal(req));
      break;
    case kShardInodeCreate:
      CLIO_CO_AWAIT(InodeCreateOpen(req, resp, rc));
      break;
    case kShardInodeDiscard:
      CLIO_CO_AWAIT(InodeDiscard(req));
      break;
    default:
      if (op >= kShardInodeStat && op <= kShardInodeXattr) {
        CLIO_CO_AWAIT(ExecInodeOp(op, req, resp, rc));
      } else {
        rc = EINVAL;
      }
      break;
  }
  // Inode changes are durable (in CTE) and pushed before the caller hears.
  // Not for cache traffic (pushes, fetches): those change no inode, and a
  // push handler that waited for this node's own inode stores -- which push
  // back to the sender, whose handler waits the same way -- deadlocked two
  // nodes storing inodes cached on each other.
  if (op != kTablePush && op != kShardInodePush &&
      op != kTableFetch && op != kTableStandInFetch &&
      op != kTableLoadBlocks && op != kShardTrust) {
    int ferr = 0;
    const unsigned long long ev_f0 = ev::Now();
    CLIO_CO_AWAIT(FlushInodes(&ferr, since));
    ev::Span(ev::kFsOpFlush, ev_f0, ev::Now());
    // The change could not be made durable (a full store): say so rather
    // than acknowledge it.
    if (rc == 0 && ferr != 0) {
      rc = ferr;
      resp.unsure_ = 1;  // the operation itself was done
    }
  }
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ExecInodeOp(clio::run::u32 op, const FsReq &req,
                                           FsResp &resp, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  int load_err = 0;
  // Lazily loaded after a restart. Held until the operation ends, so that
  // what looks it up below finds it.
  std::shared_ptr<InodeState> held;
  CLIO_CO_AWAIT(EnsureInode(
      req.id_, &load_err, op != kShardInodeStat && op != kShardInodeOpen,
      &held));
  if (InodeOwner(req.id_) != container_id_) {
    // Not ours to answer yet (kFsNotOwnerYet): EnsureInode loads only what
    // this container owns, so "no such inode" here would be a guess. Nor
    // any longer: an inode still resident from an outage must not be changed
    // once its home is back, which would not see the change (#1683). The
    // sender may hold the owner dead: have this node look too (#1642).
    SuspectHome(InodeOwner(req.id_));
    rc = kFsNotOwnerYet;
    CLIO_CO_RETURN;
  }
  if (load_err != 0) {
    // The record is unreadable (its owner down with no copy here, #1166):
    // nothing below may answer "no such inode" for it, or change a copy of
    // it from an earlier outage.
    rc = load_err;
    CLIO_CO_RETURN;
  }
  switch (op) {
    case kShardInodeStat: {
      auto fi = FindInode(req.id_);
      if (fi == nullptr) { rc = ENOENT; break; }
      std::lock_guard<std::mutex> g(meta_mu_);
      InodeAttrLocked(*fi, &resp.attr_);
      resp.str_ = fi->symlink_;
      resp.reg_ = fi->push_seq_;  // orders this copy against later pushes
      // A stat from another container caches the result: register it, so
      // every later change reaches it before being acknowledged.
      const clio::run::u32 who = static_cast<clio::run::u32>(req.a_);
      if (req.b_ != 0 && who != container_id_) {
        fi->holders_[who] = reg_seq_++;
        fi->holder_lease_ms_[who] =
            SteadyMs() + kCacheLeaseMs + kCacheLeaseSlackMs;
      }
      break;
    }
    case kShardInodeOpen:
      if ((req.flags_ & O_TRUNC) != 0 && FindInode(req.id_) != nullptr) {
        FsReq tr;
        tr.id_ = req.id_;
        tr.a_ = 0;
        FsResp tresp;
        CLIO_CO_AWAIT(InodeTruncate(tr, tresp));
        if (tresp.rc_ != 0) {
          rc = static_cast<int>(tresp.rc_);  // the file still has its bytes
          break;
        }
      }
      rc = InodeOpenLocal(req, resp);
      break;
    case kShardInodeNlink: rc = InodeNlink(req, resp); break;
    case kShardInodeSetAttr: rc = InodeSetAttr(req, resp); break;
    case kShardInodeTruncate:
      CLIO_CO_AWAIT(InodeTruncate(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    case kShardInodeXattr:
      CLIO_CO_AWAIT(InodeXattr(req, resp));
      rc = static_cast<int>(resp.rc_);
      break;
    default:
      rc = EINVAL;
      break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Inodes
// ===========================================================================

clio::cte::core::TagId Runtime::MintIdFor(clio::run::u32 home) {
  std::lock_guard<std::mutex> g(meta_mu_);
  // Only ids covered by the durable reservation are handed out, so a
  // restart can never mint one that is still in use (EnsureIdReserve keeps
  // the reservation ahead; null asks the caller to wait for it).
  if (next_minor_ >= minted_hi_) return clio::cte::core::TagId::GetNull();
  const clio::run::u32 major =
      kFsIdFlag | kFsIdMinterFlag |
      ((container_id_ & kFsIdMinterMask) << kFsIdMinterShift) |
      (home & kFsHomeMask);
  return clio::cte::core::TagId(major, next_minor_++);
}

bool Runtime::SkipTakenIds(clio::run::u64 packed, int attempt) {
  const clio::run::u64 step = clio::run::u64(4096) << attempt;
  const clio::run::u64 next = FsUnpack(packed).minor_ + step;
  if (next >= 0xFFFF0000ull) return false;
  std::lock_guard<std::mutex> g(meta_mu_);
  next_minor_ = std::max(next_minor_, static_cast<clio::run::u32>(next));
  return true;
}

clio::run::TaskResume Runtime::MintIdReady(clio::run::u32 home,
                                           clio::cte::core::TagId &id,
                                           int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  for (;;) {
    id = MintIdFor(home);
    if (!id.IsNull()) break;
    bool ok = false;
    CLIO_CO_AWAIT(EnsureIdReserve(1024, ok));
    if (!ok) {
      rc = EIO;  // never mint past a reservation that is not recorded
      break;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::shared_ptr<Runtime::InodeState> Runtime::FindInode(clio::run::u64 packed) {
  std::lock_guard<std::mutex> g(meta_mu_);
  auto it = inodes_.find(packed);
  if (it == inodes_.end()) return nullptr;
  it->second->last_use_ms_ = SteadyMs();  // the home cache's LRU
  return it->second;
}

void Runtime::InodeAttrLocked(const InodeState &fi, FsAttr *attr) {
  const bool dir = fi.type_ == kFsTypeDir;
  attr->id_ = FsPack(fi.tag_id_);
  attr->type_ = fi.type_;
  attr->size_ = dir ? 0 : FileSize(fi);
  // A directory has one name, but "." and its own row: POSIX counts 2 (and
  // no subdirectory links, which tools treat as "unknown", as on btrfs).
  attr->nlink_ = dir ? 2u : fi.nlink_;
  attr->mode_ = fi.mode_;
  attr->uid_ = fi.uid_;
  attr->gid_ = fi.gid_;
  attr->atime_ = fi.atime_;
  attr->mtime_ = fi.mtime_;
  attr->ctime_ = fi.ctime_;
  attr->parent_ = fi.parent_;
  attr->parent_key_ = fi.parent_key_;
  attr->volume_flags_ = fi.volume_flags_;
  attr->has_xattr_ = fi.has_xattr_ ? 1u : 0u;
  if (!dir) {
    fi.mark_.Init(mark_floor_.load());
    attr->mark_ = fi.mark_;
  }
}

int Runtime::InodeOpenLocal(const FsReq &req, FsResp &resp) {
  auto fi = FindInode(req.id_);
  if (fi == nullptr) return ENOENT;
  const clio::run::u64 h =
      FsMakeHandle(container_id_, next_handle_.fetch_add(1));
  std::lock_guard<std::mutex> g(meta_mu_);
  fi->open_count_++;
  handles_[h] = fi;
  resp.handle_ = h;
  // A write handle: counted per container, so the writers of a second node
  // (and every writer after them) can be told.
  if (req.writer_ != 0) {
    const clio::run::u32 who = req.writer_ - 1;
    // The first write handle starts a new write session.
    if (fi->write_nodes_.empty()) fi->shared_history_ = false;
    for (const auto &kv : fi->write_nodes_) {
      if (kv.first != who && kv.second != 0) fi->shared_writes_ = true;
    }
    if (fi->shared_writes_) {
      resp.multi_writer_ = 1;
      fi->shared_history_ = true;
    }
    fi->write_nodes_[who]++;
    handle_writer_[h] = req.writer_;
  } else if (fi->shared_writes_ || fi->shared_history_) {
    // A read open of a shared-file output (written from several nodes).
    resp.multi_writer_ = 1;
  }
  InodeAttrLocked(*fi, &resp.attr_);
  return 0;
}

void Runtime::ReleaseWriteHandleLocked(clio::run::u64 h, InodeState &fi) {
  auto w = handle_writer_.find(h);
  if (w == handle_writer_.end()) return;
  const clio::run::u32 who = w->second - 1;
  handle_writer_.erase(w);
  auto it = fi.write_nodes_.find(who);
  if (it == fi.write_nodes_.end()) return;
  if (it->second > 1) {
    it->second--;
  } else {
    fi.write_nodes_.erase(it);
  }
  if (fi.write_nodes_.empty()) fi.shared_writes_ = false;
}

void Runtime::DropInodeLocked(const std::shared_ptr<InodeState> &fi,
                              bool size_trusted) {
  if (fi->open_count_ > 0) {
    // POSIX: an unlinked file lives until its last descriptor closes.
    fi->orphan_ = true;
    LogInode(*fi);
    return;
  }
  if (KeepNamelessLocked(*fi)) return;
  const clio::run::u64 packed = FsPack(fi->tag_id_);
  inodes_.erase(packed);
  evicted_inodes_.erase(packed);
  reconciled_recs_.erase(packed);
  // Its record still reads nlink 1 until the purge deletes it: an open
  // racing the rename that dropped it must not load it back (#1150).
  dying_.insert(packed);
  QueuePurge(MakePurgeItem(*fi, size_trusted));
}

Runtime::PurgeItem Runtime::MakePurgeItem(const InodeState &fi,
                                          bool size_trusted) {
  PurgeItem item;
  item.id_ = fi.tag_id_;
  item.data_ = true;  // pages and the inode record (symlinks have one too)
  item.xattr_ = fi.has_xattr_;
  item.names_ = fi.gone_names_;
  item.orphan_ = fi.orphan_;
  item.mark_ = fi.type_ == kFsTypeFile &&
               InodeHome(FsPack(fi.tag_id_)) != container_id_;
  item.birth_ = fi.birth_;
  // A stand-in's idea of the size may be off, and every node needs the mark.
  RecordPurgeExtent(fi, size_trusted && !item.mark_, &item);
  return item;
}

void Runtime::RecordPurgeExtent(const InodeState &fi, bool size_trusted,
                                PurgeItem *item) {
  // The size is the stream's, read from the co-located stream: that exists
  // only where this container is the inode's home. A stand-in (failover)
  // holds no stream, and reading one would report a false zero.
  if (!size_trusted || fi.type_ != kFsTypeFile || stream_hold_ == nullptr) {
    return;  // extent unknown
  }
  item->size_ = FileSize(fi);
  item->extent_known_ = true;
}

int Runtime::InodeNlink(const FsReq &req, FsResp &resp) {
  const auto delta = static_cast<clio::run::i64>(req.a_);
  std::lock_guard<std::mutex> g(meta_mu_);
  auto it = inodes_.find(req.id_);
  if (it == inodes_.end()) return ENOENT;
  std::shared_ptr<InodeState> fi = it->second;
  // ctime is now a name version (#1519): nothing may move it back.
  fi->name_stamped_ = true;
  if (delta == 0) {
    // A name change stamp (NameStamp): ctime moves, the links do not.
    fi->ctime_ = LaterStamp(fi->ctime_, NowNs());
    LogInode(*fi);
    InodeAttrLocked(*fi, &resp.attr_);
    return 0;
  }
  // A name the count no longer had: it came back with a lost node (#1677).
  const bool back = TakeGoneName(&fi->gone_names_, req.dir_id_, req.leaf_);
  if (delta < 0 && req.dir_id_ != 0) {
    NoteGoneName(&fi->gone_names_,
                 {req.dir_id_, req.leaf_, SteadyMs()});  // (#1657)
  }
  if (delta > 0) {
    TakeGoneName(&fi->gone_names_, req.b_, req.str2_);
    if (back) ChangeLinks(fi.get(), container_id_, 1);
  }
  if (delta > 0 || !back) {
    ChangeLinks(fi.get(), container_id_, delta,
                (req.flags_ & kNlinkTakeBack) != 0);
  }
  if (fi->nlink_ != 0 && fi->orphan_) {
    fi->orphan_ = false;  // it has a name: the last close must not purge it
    std::lock_guard<std::mutex> lk(purge_mu_);
    orphans_dirty_ = true;
  }
  fi->ctime_ = LaterStamp(fi->ctime_, NowNs());
  InodeAttrLocked(*fi, &resp.attr_);
  if (fi->nlink_ == 0) {
    DropInodeLocked(fi, /*size_trusted=*/true);
  } else {
    LogInode(*fi);
  }
  return 0;
}

int Runtime::InodeSetAttr(const FsReq &req, FsResp &resp) {
  const clio::run::u32 f = req.flags_;
  std::lock_guard<std::mutex> g(meta_mu_);
  auto it = inodes_.find(req.id_);
  if (it == inodes_.end()) return ENOENT;
  InodeState &fi = *it->second;
  const clio::run::u64 now = NowNs();
  const bool dir = fi.type_ == kFsTypeDir;
  if ((f & kAccessTouch) && dir) {
    // Directory reads (listings) do not track atime.
    InodeAttrLocked(fi, &resp.attr_);
    return 0;
  }
  if (f & kAccessTouch) {
    // relatime (the Linux default): a read moves atime only when it is not
    // newer than the last change or is a day old. A read is not a change,
    // so ctime stays.
    constexpr clio::run::u64 kDayNs = 86400ull * 1000000000ull;
    if ((f & kAccessStrict) || fi.atime_ <= fi.mtime_ ||
        fi.atime_ <= fi.ctime_ || now - fi.atime_ >= kDayNs) {
      fi.atime_ = now;
      LogInode(fi);
    }
    InodeAttrLocked(fi, &resp.attr_);
    return 0;
  }
  if (f & kSetAtimeNow) fi.atime_ = now;
  else if (f & kSetAtime) fi.atime_ = req.a_;
  if (f & kSetMtimeNow) fi.mtime_ = now;
  else if (f & kSetMtime) fi.mtime_ = req.b_;
  if (f & (kSetMtimeNow | kSetMtime)) fi.mtime_set_ns_ = now;
  if (f & kSetUid) fi.uid_ = req.uid_;
  if (f & kSetGid) fi.gid_ = req.gid_;
  if (f & kSetMode) fi.mode_ = req.mode_ & 07777u;
  if ((f & kSetParent) && dir) {
    fi.parent_ = req.b_;
    fi.parent_key_ = req.str_;
  }
  fi.ctime_ = LaterStamp(fi.ctime_, now);
  LogInode(fi);
  InodeAttrLocked(fi, &resp.attr_);
  return 0;
}

/**
 * Context for a page write the module itself makes (a truncate's zero fill,
 * an append merge). It bypasses this node's shared-memory write-through
 * cache: absorbed there, it would land on the store asynchronously, AFTER a
 * client's later write of the same page from another node had landed, and
 * overwrite it (a 1-byte file rewritten with O_TRUNC then read 0x00 on every
 * node: the truncate's zero fill of the old tail landed last). Bypassed, the
 * cache drains its buffered ranges of the page, drops its copy and the write
 * is on the chain below before the module answers.
 * @return a default context with Context::kBypassShmCache set
 */
static clio::cte::core::Context ModuleWriteContext() {
  clio::cte::core::Context ctx;
  ctx.op_flags_ |= clio::cte::core::Context::kBypassShmCache;
  return ctx;
}

clio::run::TaskResume Runtime::UndoShrink(std::shared_ptr<InodeState> fi,
                                          clio::run::u64 id,
                                          clio::run::u64 size, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kWarning, "filesystem: the new size of inode {} could not be stored, or "
       "not all of its pages cut; the truncate fails, the size is {}", id,
       size);
  constexpr int kTries = 5;
  constexpr double kRetryUs = 1000.0;
  clio::run::u32 rc = 0;
  for (int i = 0; i < kTries; ++i) {
    // kMax: a write that landed meanwhile may have moved the end further.
    CLIO_CO_AWAIT(FileSizeOp(fi->tag_id_,
                             clio::cte::stream::StreamSizeOp::kMax, size,
                             nullptr, nullptr, &rc));
    if (rc == 0) break;
    CLIO_CO_AWAIT(clio::run::yield(kRetryUs));
  }
  if (rc != 0) {
    HLOG(kError, "filesystem: inode {} keeps the short size of a truncate "
         "that failed: its size log does not answer (rc={}); its data up to "
         "{} is still stored", id, rc, size);
  }
  const clio::run::u64 since = DirtySeq();
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    LogInode(*fi);
    InodeAttrLocked(*fi, &resp.attr_);
  }
  // Mostly for the push: every copy has the shrunk size by now. If the store
  // fails again the record stays dirty and is retried.
  int ignored = 0;
  CLIO_CO_AWAIT(FlushInodes(&ignored, since, id));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FenceTruncate(std::shared_ptr<InodeState> fi,
                                             int *rc) {
  CLIO_TASK_BODY_BEGIN
  // Fenced raises already past their check finish first.
  std::vector<clio::run::u32> writers;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (fi->advancing_ == 0) {
        for (const auto &kv : fi->write_nodes_) writers.push_back(kv.first);
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kTruncateWaitUs));
  }
  // The nodes writing it land the page writes they buffered, so none
  // written before this truncate lands after the cut (and survives it).
  CLIO_CO_AWAIT(LandBufferedEverywhere(fi->tag_id_, writers, rc));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InodeTruncate(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  constexpr double kTurnPollUs = 50.0;
  resp.rc_ = 0;
  std::shared_ptr<InodeState> fi;
  for (;;) {
    fi = FindInode(req.id_);
    if (fi == nullptr) {
      resp.rc_ = ENOENT;
      CLIO_CO_RETURN;
    }
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (!fi->truncating_) {
        fi->truncating_ = true;
        // A size raise published later by a writer that has not seen this
        // truncate is checked against the pages that survive it (#1662).
        fi->shrink_gen_ = NextShrinkGen();
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kTurnPollUs));
  }
  // Released on every way out, the coroutine's destruction included.
  std::shared_ptr<InodeState> turn(fi.get(), [this, fi](InodeState *s) {
    std::lock_guard<std::mutex> g(meta_mu_);
    s->truncating_ = false;
  });
  CLIO_CO_AWAIT(TruncateHeld(fi, req, resp));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckCutPage(std::shared_ptr<InodeState> fi,
                                            clio::run::u64 new_size,
                                            FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (new_size % kFsPageSize == 0) CLIO_CO_RETURN;  // no page is cut in two
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    FsAttr attr;
    InodeAttrLocked(*fi, &attr);
    if (new_size >= attr.size_) CLIO_CO_RETURN;
  }
  const clio::cte::core::TagId tag = fi->tag_id_;
  const clio::run::u64 page = new_size / kFsPageSize;
  clio::run::u64 size = 0;
  clio::run::u32 rc = 0;
  CLIO_CO_AWAIT(PageSizeAt(tag, page, &size, &rc));
  resp.rc_ = rc == clio::cte::core::kDataAwayRc ? EHOSTDOWN
                                                : CutErrno(tag, page, rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int Runtime::CutErrno(const clio::cte::core::TagId &tag, clio::run::u64 page,
                      clio::run::u32 cte_rc) {
  if (!clio::cte::core::IsBlobOwnerAwayRc(cte_rc)) return 0;
  const clio::run::u32 n =
      clio::cte::core::PoolContainers(clio::cte::core::kCtePoolId);
  const std::string name = std::to_string(page);
  return BlobReadErrno(
      n <= 1 ? 0 : clio::cte::core::BlobHash(tag, name) % n, cte_rc);
}

clio::run::TaskResume Runtime::PageSizeAt(clio::cte::core::TagId tag,
                                          clio::run::u64 page,
                                          clio::run::u64 *size,
                                          clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  const std::string name = std::to_string(page);
  for (int i = 0;; ++i) {
    auto s = cte_.AsyncGetBlobSize(tag, name, PageQuery(tag, name));
    CLIO_CO_AWAIT(s);
    *rc = s->GetReturnCode();
    *size = *rc == 0 ? s->size_ : 0;
    if (i >= kPageReadRetries || !clio::cte::core::IsNodeLostRc(*rc)) break;
    CLIO_CO_AWAIT(clio::run::yield(kPageReadRetryUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CutPage(clio::cte::core::TagId tag,
                                       clio::run::u64 page, clio::run::u64 keep,
                                       clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  const std::string name = std::to_string(page);
  for (int i = 0;; ++i) {
    if (keep == kDeletePage) {
      auto d = cte_.AsyncDelBlob(tag, name, PageQuery(tag, name));
      CLIO_CO_AWAIT(d);
      *rc = d->GetReturnCode();
    } else {
      auto t = cte_.AsyncTruncateBlob(tag, name, keep, PageQuery(tag, name));
      CLIO_CO_AWAIT(t);
      *rc = t->GetReturnCode();
    }
    if (i >= kPageReadRetries || !clio::cte::core::IsNodeLostRc(*rc)) break;
    CLIO_CO_AWAIT(clio::run::yield(kPageReadRetryUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CutPages(clio::cte::core::TagId tag,
                                        clio::run::u64 new_size,
                                        clio::run::u64 old_size, PageCut *out) {
  CLIO_TASK_BODY_BEGIN
  // The pages are the truth, not the size: a client pushes a file's size
  // lazily (at close), so the recorded size can trail bytes already stored.
  const clio::run::u64 first = new_size / kFsPageSize;
  const clio::run::u64 keep = new_size % kFsPageSize;
  clio::run::u64 bytes = 0;
  clio::run::u32 brc = 0;
  CLIO_CO_AWAIT(PageSizeAt(tag, first, &bytes, &brc));
  out->gone_ = brc == clio::cte::core::kBlobGoneRc;
  // Not there: a hole. "Owner lost" is another code.
  out->cut_ = clio::cte::core::IsBlobAbsentRc(brc) ||
              (brc == 0 && bytes <= keep);
  const bool past = brc == 0 && bytes > keep;
  out->end_ = past ? std::max(old_size, first * kFsPageSize + bytes) : old_size;
  out->kept_ = out->end_;
  if (new_size >= out->end_) CLIO_CO_RETURN;
  out->rc_ = CutErrno(tag, first, brc);
  if (out->rc_ != 0) CLIO_CO_RETURN;  // nothing is cut yet
  // Pages up to the recorded end, then on while they exist (the recorded end
  // may trail stored pages). Bounded probe past the end.
  constexpr clio::run::u64 kMaxProbePages = 64;
  const clio::run::u64 last = (out->end_ - 1) / kFsPageSize;
  clio::run::u64 end = last + 1;
  while (end <= last + kMaxProbePages) {
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(PageSizeAt(tag, end, &bytes, &rc));
    if (rc != 0) break;  // past the data
    out->end_ = out->kept_ = end * kFsPageSize + bytes;
    ++end;
  }
  for (; end > first + 1; --end) {
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(CutPage(tag, end - 1, kDeletePage, &rc));
    out->rc_ = CutErrno(tag, end - 1, rc);
    if (out->rc_ != 0) CLIO_CO_RETURN;
    out->kept_ = std::min(out->kept_, (end - 1) * kFsPageSize);
  }
  // The page may exist on a node that is down. All of it goes.
  const bool away = brc == clio::cte::core::kDataAwayRc && keep == 0;
  if (past || away) {
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(CutPage(tag, first, keep, &rc));
    out->cut_ = rc == 0 || (away && clio::cte::core::IsBlobAbsentRc(rc));
    out->rc_ = CutErrno(tag, first, rc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ZeroPageTail(clio::run::u64 id,
                                            clio::cte::core::TagId tag,
                                            clio::run::u64 from,
                                            clio::run::u64 to,
                                            clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  constexpr clio::run::u64 kZChunk = 64 * 1024;
  auto *ipc = CLIO_IPC;
  const clio::run::u64 page = from / kFsPageSize;
  const std::string name = std::to_string(page);
  const clio::run::u64 end = to - page * kFsPageSize;
  for (clio::run::u64 zoff = from % kFsPageSize; zoff < end;) {
    const clio::run::u64 zlen = std::min(kZChunk, end - zoff);
    ctp::ipc::FullPtr<char> zbuf = ipc->AllocateBuffer(zlen);
    if (zbuf.IsNull()) {
      *rc = EIO;
      CLIO_CO_RETURN;
    }
    std::memset(zbuf.ptr_, 0, zlen);
    auto zp = cte_.AsyncPutBlob(tag, name, zoff, zlen,
                                zbuf.shm_.template Cast<void>(),
                                page_score_.ScoreOf(page),
                                ModuleWriteContext(), 0u, PageQuery(tag, name));
    CLIO_CO_AWAIT(zp);
    ipc->FreeBuffer(zbuf);
    if (zp->GetReturnCode() != 0) {
      HLOG(kWarning, "filesystem: zeroing truncated tail of {} page {} "
           "[{}, +{}) failed rc={}", id, page, zoff, zlen,
           zp->GetReturnCode());
      *rc = ReadErrno(zp->GetReturnCode());
      CLIO_CO_RETURN;
    }
    zoff += zlen;
  }
  // The zeros stay in the page's storage; its length goes back to the cut. A
  // blob reaching past it then holds bytes written after this truncate, which
  // is how a late size raise is judged (SurvivingEnd, #1662).
  clio::run::u32 crc = 0;
  CLIO_CO_AWAIT(CutPage(tag, page, from % kFsPageSize, &crc));
  if (crc != 0 && !clio::cte::core::IsBlobAbsentRc(crc)) {
    HLOG(kWarning, "filesystem: cutting page {} of {} back to {} failed rc={}",
         page, id, from % kFsPageSize, crc);
    *rc = ReadErrno(crc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TruncateHeld(std::shared_ptr<InodeState> fi,
                                            const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  const clio::cte::core::TagId tag = fi->tag_id_;
  const clio::run::u64 new_size = req.a_;
  clio::run::u64 old_size = 0;
  int frc = 0;
  CLIO_CO_AWAIT(FenceTruncate(fi, &frc));
  if (frc != 0) {
    resp.rc_ = static_cast<clio::run::u32>(frc);  // nothing is changed yet
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(CheckCutPage(fi, new_size, resp));
  if (resp.rc_ != 0) CLIO_CO_RETURN;  // nothing is changed yet
  std::shared_ptr<InodeState> size_hold;
  CLIO_CO_AWAIT(HoldSize(fi, &size_hold));
  {
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(FileSizeOp(tag, clio::cte::stream::StreamSizeOp::kSet,
                             new_size, &old_size, nullptr, &rc));
    if (rc != 0) {
      resp.rc_ = EIO;
      CLIO_CO_RETURN;
    }
  }
  while (CreateHeld("resized")) CLIO_CO_AWAIT(clio::run::yield(50000.0));
  CLIO_CO_AWAIT(TestHoldStandIn("size", InodeHome(req.id_)));
  if (InodeOwner(req.id_) != container_id_) {
    resp.rc_ = kFsNotOwnerYet;  // the home is back: it does the whole of it
    CLIO_CO_RETURN;
  }
  old_size = std::max<clio::run::u64>(old_size, req.b_);
  const clio::run::u64 since = DirtySeq();
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    const clio::run::u64 now = NowNs();
    fi->mtime_ = LaterStamp(fi->mtime_, now);
    fi->ctime_ = LaterStamp(fi->ctime_, now);
    NoteDataLocked(fi.get(), clio::run::GetCurrentTask()->task_id_);
    LogInode(*fi);
    InodeAttrLocked(*fi, &resp.attr_);
  }
  size_hold.reset();
  if (new_size < old_size) {
    // A shrink reaches every copy of the inode before any page is cut. A
    // writer whose pages land inside its copy's size acks without a size
    // update (CopyCovers); pages landing after the cut below must find the
    // copy already shrunk, or they would sit past the end and reappear in
    // the hole a later extension opens. And no page is cut until the size is
    // stored: if that fails the file stays as it was (#1693).
    int ferr = 0;
    CLIO_CO_AWAIT(FlushInodes(&ferr, since, req.id_));
    if (ferr != 0) {
      CLIO_CO_AWAIT(UndoShrink(fi, req.id_, old_size, resp));
      resp.rc_ = static_cast<clio::run::u32>(ferr);
      CLIO_CO_RETURN;
    }
  }
  PageCut cut;
  CLIO_CO_AWAIT(CutPages(tag, new_size, old_size, &cut));
  if (cut.rc_ != 0) {
    CLIO_CO_AWAIT(UndoShrink(fi, req.id_, cut.kept_, resp));
    resp.rc_ = static_cast<clio::run::u32>(cut.rc_);
    CLIO_CO_RETURN;
  }
  // A page that was cut ends where the file does, and the core zeroes the gap
  // when a later write lands past that end. Writing zeros as well would put
  // them over the old bytes on the device before the truncate is committed: a
  // power loss then brings back the old size without the fsynced data (#1692).
  if (new_size >= cut.end_ || cut.gone_ || cut.cut_) CLIO_CO_RETURN;
  // Not cut: zero the tail, or the old bytes reappear in the hole a later
  // write past the end opens.
  const clio::run::u64 page_end = (new_size / kFsPageSize + 1) * kFsPageSize;
  clio::run::u32 zrc = 0;
  CLIO_CO_AWAIT(ZeroPageTail(req.id_, tag, new_size,
                             std::min(page_end, cut.end_), &zrc));
  if (zrc != 0) resp.rc_ = zrc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::QueuePurge(const PurgeItem &item) {
  if (!item.data_ && !item.xattr_) return;
  std::lock_guard<std::mutex> g(purge_mu_);
  purge_pending_.push_back(item);
  // Since the removals, not since now: a node may have died in between.
  purge_pending_.back().checked_ms_ =
      item.names_.empty() ? SteadyMs() : EarliestGone(item.names_);
}

// ===========================================================================
// Appends: IdentifyRange / CommitRange at the owner, the merge at the origin
//
// ===========================================================================

namespace {
/** A reserved range whose origin never commits becomes a hole after this. */
constexpr clio::run::u64 kAppendCommitTimeoutMs = 30000;
/** Bytes of a staged generation moved per read/write slice. */
constexpr clio::run::u64 kAppendSliceBytes = 16ull << 20;
/** Poll interval while appends still copy into a sealed generation (us). */
constexpr double kAppendInflightPollUs = 50.0;

/** @return the staging blob of generation `gen` of node `node` */
std::string AppendBlobName(clio::run::u32 node, clio::run::u32 gen) {
  return "app." + std::to_string(node) + "." + std::to_string(gen);
}
}  // namespace

bool Runtime::AdvanceAppendFrontierLocked(AppendRanges &r,
                                          clio::run::u64 now_ms,
                                          clio::run::u64 *frontier) {
  bool advanced = false;
  while (!r.ranges_.empty()) {
    auto it = r.ranges_.begin();
    const bool expired = now_ms - it->second.reserved_ms_ >=
                         kAppendCommitTimeoutMs;
    if (!it->second.committed_ && !expired) break;
    if (!it->second.committed_) {
      HLOG(kWarning, "filesystem: append range [{}, +{}) was never "
           "committed; publishing it as a hole", it->first,
           it->second.len_);
    }
    *frontier = it->first + it->second.len_;
    r.ranges_.erase(it);
    advanced = true;
  }
  return advanced;
}

clio::run::TaskResume Runtime::PublishAppendSize(clio::run::u64 tag_packed,
                                                 clio::run::u64 size,
                                                 clio::run::u64 mtime_ns,
                                                 clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  {
    // This container is the file's home: the ordinary size advance there
    // (stream size, inode record, mirror).
    auto f = self_.AsyncAdvanceSizeAt(
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(container_id_)),
        tag_packed, size, 0u, mtime_ns);
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() != 0) {
      HLOG(kWarning, "filesystem: publishing appended size {} of inode {} "
           "failed (rc={})", size, tag_packed, f->GetReturnCode());
    }
    if (rc != nullptr) *rc = f->GetReturnCode();
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::IdentifyRange(
    clio::run::shared_ptr<IdentifyRangeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const clio::run::u64 tag = task->tag_packed_;
    std::string members = task->members_.str();
    if (members.empty()) {
      PutRangeRec(&members, task->node_, task->gen_, task->len_);
    }
    // ManyToOne runs the aggregate on the neighborhood leader, not on the
    // container it names (IpcManager::RouteManyToOne). The reservation and
    // the size it later publishes belong to the file's owner: on any other
    // container they landed in a table nobody reads, and on a multi-node
    // volume every append to a file homed off the leader stayed invisible
    // (stat 0 after both O_APPEND writers closed). Hand the batch to the
    // owner.
    const clio::run::u32 owner = FsIdHome(tag);
    if (owner != container_id_) {
      auto *ipc = CLIO_IPC;
      auto fwd = ipc->NewTask<IdentifyRangeTask>(
          clio::run::CreateTaskId(), pool_id_,
          clio::run::PoolQuery::DirectId(owner), tag, task->node_,
          task->gen_, task->len_);
      fwd->members_ = clio::run::priv::string(CTP_MALLOC, members);
      auto f = ipc->Send(fwd);
      CLIO_CO_AWAIT(f);
      task->base_ = f->base_;
      task->offsets_ = f->offsets_;
      task->return_code_ = f->GetReturnCode();
      CLIO_CO_RETURN;
    }
    // The file's size, when no reservation of it is open: reservations
    // start at the end every node can already see.
    bool need_size = false;
    {
      std::lock_guard<std::mutex> g(append_mu_);
      need_size = append_ranges_[tag].ranges_.empty();
    }
    clio::run::u64 cur = 0;
    if (need_size) {
      clio::run::u32 rc = 0;
      CLIO_CO_AWAIT(FileSizeOp(FsUnpack(tag),
                               clio::cte::stream::StreamSizeOp::kGet, 0,
                               nullptr, &cur, &rc));
      if (rc != 0) {
        task->return_code_ = EIO;
        CLIO_CO_RETURN;
      }
    }
    std::string offsets;
    {
      std::lock_guard<std::mutex> g(append_mu_);
      AppendRanges &r = append_ranges_[tag];
      if (need_size && r.ranges_.empty()) r.end_ = cur;
      const clio::run::u64 now_ms = SteadyMs();
      task->base_ = r.end_;
      clio::run::u32 node = 0;
      clio::run::u32 gen = 0;
      clio::run::u64 len = 0;
      for (size_t i = 0; GetRangeRec(members, i, &node, &gen, &len); ++i) {
        if (len == 0) continue;
        AppendRange &ar = r.ranges_[r.end_];
        ar.len_ = len;
        ar.committed_ = false;
        ar.reserved_ms_ = now_ms;
        PutRangeRec(&offsets, node, gen, r.end_);
        r.end_ += len;
      }
    }
    task->offsets_ = clio::run::priv::string(CTP_MALLOC, offsets);
    task->return_code_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CommitRange(
    clio::run::shared_ptr<CommitRangeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    clio::run::u64 frontier = 0;
    bool advanced = false;
    {
      std::lock_guard<std::mutex> g(append_mu_);
      auto it = append_ranges_.find(task->tag_packed_);
      if (it != append_ranges_.end()) {
        auto rit = it->second.ranges_.find(task->offset_);
        if (rit != it->second.ranges_.end()) rit->second.committed_ = true;
        advanced =
            AdvanceAppendFrontierLocked(it->second, SteadyMs(), &frontier);
      }
    }
    clio::run::u32 rc = 0;
    if (advanced) {
      CLIO_CO_AWAIT(PublishAppendSize(task->tag_packed_, frontier,
                                      task->mtime_ns_, &rc));
    }
    task->return_code_ = rc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ExpireAppendRanges() {
  CLIO_TASK_BODY_BEGIN
  {
    std::vector<std::pair<clio::run::u64, clio::run::u64>> publish;
    {
      std::lock_guard<std::mutex> g(append_mu_);
      const clio::run::u64 now_ms = SteadyMs();
      for (auto it = append_ranges_.begin(); it != append_ranges_.end();) {
        clio::run::u64 frontier = 0;
        if (AdvanceAppendFrontierLocked(it->second, now_ms, &frontier)) {
          publish.emplace_back(it->first, frontier);
        }
        it = it->second.ranges_.empty() ? append_ranges_.erase(it)
                                        : std::next(it);
      }
    }
    for (size_t i = 0; i < publish.size(); ++i) {
      CLIO_CO_AWAIT(PublishAppendSize(publish[i].first, publish[i].second,
                                      0));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PurgeDrain() {
  CLIO_TASK_BODY_BEGIN
  // Anything a failed flush re-queued.
  CLIO_CO_AWAIT(FlushNames());
  CLIO_CO_AWAIT(FlushInodes());  // anything a handler left dirty
  std::vector<PurgeItem> work;
  if (purge_retry_.Due(SteadyMs()) && !PurgeStopped()) {
    std::lock_guard<std::mutex> g(purge_mu_);
    work.swap(purge_pending_);
  }
  std::vector<PurgeItem> ready;
  CLIO_CO_AWAIT(SelectDurableRemovals(work, /*held=*/false, ready));
  CLIO_CO_AWAIT(PurgeItems(ready));
  for (const PurgeItem &item : ready) {
    if (!item.orphan_) continue;
    std::lock_guard<std::mutex> g(purge_mu_);
    orphans_dirty_ = true;  // it leaves the orphan record
    break;
  }
  CLIO_CO_AWAIT(StoreOrphans());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PurgeItems(const std::vector<PurgeItem> &work) {
  CLIO_TASK_BODY_BEGIN
  // Pages are hash-spread over the containers. Each container gets ONE
  // request per batch of dead ids, listing only the ids whose pages it may
  // hold (see PurgeOwners), and deletes its own pages locally.
  constexpr size_t kPurgeBatch = 512;
  for (size_t i = 0; i < work.size(); i += kPurgeBatch) {
    const size_t end = std::min(work.size(), i + kPurgeBatch);
    for (size_t j = i; j < end; ++j) {
      if (!work[j].data_) continue;
      // Forget the stream first: a deferred append still in flight is then
      // discarded instead of re-creating pages after the purge below.
      clio::run::u32 rc = 0;
      CLIO_CO_AWAIT(FileSizeOp(work[j].id_,
                               clio::cte::stream::StreamSizeOp::kDrop, 0,
                               nullptr, nullptr, &rc));
    }
    std::vector<FsReq> requests = BuildPurgeRequests(work, i, end);
    CLIO_CO_AWAIT(SendPurgeRequests(requests));
    for (size_t j = i; j < end; ++j) {
      // The inode record: a key on this home's CTE container, which the
      // per-node page purge above does not reach when no page lives here.
      if (work[j].mark_) {  // the mark stays
        CLIO_CO_AWAIT(RecDelAt(FsPack(work[j].id_),
                               clio::run::PoolQuery::Local()));
        continue;
      }
      const auto here = clio::run::PoolQuery::Local();
      auto r = cte_.AsyncTagDelXattr(
          work[j].id_, std::string(),
          InodeRecFlags(FsPack(work[j].id_), here), here);
      CLIO_CO_AWAIT(r);
    }
    {
      // The records are gone: EnsureInode finds nothing to load now.
      std::lock_guard<std::mutex> g(meta_mu_);
      for (size_t j = i; j < end; ++j) dying_.erase(FsPack(work[j].id_));
    }
    for (size_t j = i; j < end; ++j) {
      const clio::cte::core::TagId xtag = SysTagId(&xattr_tag_id_);
      if (!work[j].xattr_ || xtag.IsNull()) continue;
      auto x = cte_.AsyncDelBlob(xtag,
                                 std::to_string(FsPack(work[j].id_)),
                                 clio::run::PoolQuery::Dynamic());
      CLIO_CO_AWAIT(x);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/**
 * Test hook (#1766): while the file CLIO_TEST_GONE_BIRTH_FILE names exists,
 * deleted files are marked with another birth stamp, as if their ids had been
 * given out again since. Unset: one cached getenv.
 * @return whether to change the stamp
 */
bool MarkOtherBirth() {
  static const char *const path = std::getenv("CLIO_TEST_GONE_BIRTH_FILE");
  return path != nullptr && *path != '\0' && std::ifstream(path).is_open();
}
}  // namespace

clio::run::TaskResume Runtime::PurgeLocal(const FsReq &req) {
  CLIO_TASK_BODY_BEGIN
  FsDec dec(req.str_.data(), req.str_.size());
  clio::run::u64 packed = 0;
  std::vector<clio::cte::core::TagId> tags;
  while (dec.U64(&packed)) tags.push_back(FsUnpack(packed));
  // The marks first: no page may be missing without one.
  FsDec marks(req.str2_.data(), req.str2_.size());
  clio::run::u64 birth = 0;
  while (marks.U64(&packed) && marks.U64(&birth)) {
    std::string value;
    FsEnc(&value).U64(MarkOtherBirth() ? birth + 1 : birth);
    auto m = cte_.AsyncTagSetXattr(FsUnpack(packed),
                                   clio::cte::core::kTagGoneKey, value, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(m);
    if (m->GetReturnCode() == 0) continue;
    // Better pages nobody can reach than pages that read as zeros.
    HLOG(kError, "filesystem: inode {}: its deletion could not be marked "
         "(rc {}); its pages here are kept", packed, m->GetReturnCode());
    tags.erase(std::remove(tags.begin(), tags.end(), FsUnpack(packed)),
               tags.end());
  }
  if (!tags.empty()) {
    // Local: this container's share (accounting and page blobs) of each
    // file, in one call; a file with no pages here costs nothing.
    auto d = cte_.AsyncMultiDelTag(tags, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::vector<clio::run::u32> Runtime::PurgeOwners(const PurgeItem &item) {
  const clio::run::u32 n = NumContainers();
  // Page placement is the CTE core's (DirectHash of BlobHash, failover to a
  // successor), so the owner count is the core pool's, not this pool's.
  const clio::run::u32 core_n =
      clio::cte::core::PoolContainers(clio::cte::core::kCtePoolId);
  if (!item.extent_known_ || core_n != n || core_n == 0) {
    std::vector<clio::run::u32> all(n);
    for (clio::run::u32 c = 0; c < n; ++c) all[c] = c;
    return all;
  }
  const clio::run::u64 pages = (item.size_ + kFsPageSize - 1) / kFsPageSize;
  if (pages > n) {
    std::vector<clio::run::u32> all(n);
    for (clio::run::u32 c = 0; c < n; ++c) all[c] = c;
    return all;
  }
  std::vector<bool> hit(n, false);
  for (clio::run::u64 pg = 0; pg < pages; ++pg) {
    const clio::run::u32 owner =
        clio::cte::core::BlobHash(item.id_, PageName(pg * kFsPageSize)) %
        core_n;
    hit[clio::cte::core::FailoverContainer(clio::cte::core::kCtePoolId,
                                           owner)] = true;
  }
  std::vector<clio::run::u32> owners;
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (hit[c]) owners.push_back(c);
  }
  return owners;
}

std::vector<Runtime::FsReq> Runtime::BuildPurgeRequests(
    const std::vector<PurgeItem> &work, size_t begin, size_t end) {
  std::vector<FsReq> requests(NumContainers());
  for (size_t j = begin; j < end; ++j) {
    if (!work[j].data_) continue;
    const clio::run::u64 packed = FsPack(work[j].id_);
    if (work[j].mark_) {
      // Every container: which pages the file has is not known here.
      for (FsReq &r : requests) {
        FsEnc e(&r.str2_);
        e.U64(packed);
        e.U64(work[j].birth_);
      }
    }
    // This container always purges too (no network): it is the inode's
    // home and may hold the tag's local share even when no page hashes here.
    bool home_listed = false;
    for (clio::run::u32 c : PurgeOwners(work[j])) {
      FsEnc(&requests[c].str_).U64(packed);
      home_listed = home_listed || c == container_id_;
    }
    if (!home_listed && container_id_ < requests.size()) {
      FsEnc(&requests[container_id_].str_).U64(packed);
    }
  }
  return requests;
}

clio::run::TaskResume Runtime::SendPurgeRequests(const std::vector<FsReq> &reqs) {
  CLIO_TASK_BODY_BEGIN
  // Every remote request is in flight before any reply is awaited, so the
  // containers purge in parallel. A purge that fails or times out leaves its
  // pages in place (a leak), as before: the reply is not needed.
  std::vector<clio::run::Future<ShardOpTask>> inflight;
  for (clio::run::u32 c = 0; c < reqs.size(); ++c) {
    if (reqs[c].str_.empty()) continue;
    if (c == container_id_) {
      FsResp ignored;
      CLIO_CO_AWAIT(ExecShardOp(kShardPurgeLocal, reqs[c], ignored));
      continue;
    }
    inflight.push_back(SendShard(c, kShardPurgeLocal, reqs[c]));
  }
  for (auto &f : inflight) {
    CLIO_CO_AWAIT(f);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// CTE tag-name publisher
// ===========================================================================

namespace {

/**
 * Test hook (#1519): how long FlushNames holds a batch that adds a name
 * starting with the armed prefix, before sending it -- the window in which
 * another container's later change of the same name lands first. Armed
 * while the file named by CLIO_TEST_NAME_ADD_DELAY_FILE exists; its first
 * line is "<name prefix> <milliseconds>". The file is read at most every
 * 500 ms. Unset: one cached getenv.
 * @param batch the EncodeTagNameOp records about to be sent
 * @return the delay in microseconds (0 = none)
 */
double NameAddDelayUs(const std::string &batch) {
  static const char *path = [] {
    const char *e = std::getenv("CLIO_TEST_NAME_ADD_DELAY_FILE");
    return (e != nullptr && *e != '\0') ? e : nullptr;
  }();
  if (path == nullptr) return 0.0;
  static std::mutex mu;
  static std::chrono::steady_clock::time_point read_at;
  static bool read_once = false;
  static std::string armed_prefix;
  static double armed_us = 0.0;
  std::string prefix;
  double us = 0.0;
  {
    std::lock_guard<std::mutex> g(mu);
    const auto now = std::chrono::steady_clock::now();
    if (!read_once || now - read_at >= std::chrono::milliseconds(500)) {
      read_once = true;
      read_at = now;
      armed_prefix.clear();
      armed_us = 0.0;
      std::ifstream in(path);
      std::string p;
      double ms = 0.0;
      if (in.is_open() && (in >> p >> ms) && ms > 0.0) {
        armed_prefix = p;
        armed_us = ms * 1000.0;
      }
    }
    prefix = armed_prefix;
    us = armed_us;
  }
  if (us <= 0.0) return 0.0;
  std::vector<clio::cte::core::TagNameOpRec> ops;
  clio::cte::core::DecodeTagNameOps(batch.data(), batch.size(), &ops);
  for (const auto &r : ops) {
    if (r.op_ == clio::cte::core::TagNameOp::kAddName &&
        r.name_.compare(0, prefix.size(), prefix) == 0) {
      return us;
    }
  }
  return 0.0;
}

}  // namespace

void Runtime::PublishName(clio::cte::core::TagNameOp op,
                          const clio::cte::core::TagId &id,
                          const std::string &name, const std::string &name2,
                          clio::run::u64 ver) {
  std::lock_guard<std::mutex> g(tn_mu_);
  clio::cte::core::EncodeTagNameOp(&tn_batch_, op, id, 0, name, name2, ver);
}

clio::run::u64 Runtime::NameVersionOf(const FsResp &r) {
  // A real version is >= 2 (0 and 1 are reserved); a ctime always is. With
  // no answer from the owner there is no version: this node's clock could
  // sit below a recorded one (the change dropped) or above the owner's next
  // stamps (later changes dropped), so the change goes unordered instead.
  if (r.rc_ == 0 && r.attr_.ctime_ >= 2) return r.attr_.ctime_;
  return clio::cte::core::kNameVerNone;
}

clio::run::TaskResume Runtime::NameVersionOr(clio::run::u64 packed,
                                             const FsResp &r,
                                             clio::run::u64 &ver) {
  CLIO_TASK_BODY_BEGIN
  ver = NameVersionOf(r);
  // The owner call failed (its node died, say): ask once more, which reaches
  // the owner's successor. It continues from the durable record's stamp, as
  // every acknowledged stamp was stored before its reply (ExecShardOp).
  if (ver == clio::cte::core::kNameVerNone &&
      r.rc_ != static_cast<clio::run::u32>(ENOENT)) {
    CLIO_CO_AWAIT(NameStamp(packed, ver));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::PublishRename(clio::run::u64 id, const std::string &from_leaf,
                            const std::string &to_leaf, clio::run::u64 ver) {
  const std::string from = FsTagName(from_leaf, id);
  const std::string to = FsTagName(to_leaf, id);
  if (from == to) return;
  PublishName(clio::cte::core::TagNameOp::kRename, FsUnpack(id), from, to,
              ver);
}

clio::run::TaskResume Runtime::NameStamp(clio::run::u64 packed,
                                         clio::run::u64 &ver) {
  CLIO_TASK_BODY_BEGIN
  FsReq r;
  r.id_ = packed;
  r.a_ = 0;  // no link change: the owner only moves the change stamp
  FsResp resp;
  CLIO_CO_AWAIT(CallInodeOwner(kShardInodeNlink, r, resp));
  ver = NameVersionOf(resp);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::KickNameFlush() {
  if (tn_flushing_.load(std::memory_order_acquire)) return;  // it will see ours
  {
    std::lock_guard<std::mutex> g(tn_mu_);
    if (tn_batch_.empty()) return;
  }
  ParkPush(SendShard(container_id_, kTableTnFlush, FsReq()));
}

clio::run::TaskResume Runtime::FlushNames() {
  CLIO_TASK_BODY_BEGIN
  // One sender at a time: two batches in flight could land out of order (an
  // add after the remove that followed it). The sender loops until the queue
  // is empty, so a publisher that finds it busy needs to do nothing.
  if (tn_flushing_.exchange(true, std::memory_order_acq_rel)) CLIO_CO_RETURN;
  for (;;) {
  std::string batch;
  {
    std::lock_guard<std::mutex> g(tn_mu_);
    batch.swap(tn_batch_);
  }
  if (batch.empty()) {
    tn_flushing_.store(false, std::memory_order_release);
    // A publish between the swap and the store saw us sending: take it.
    {
      std::lock_guard<std::mutex> g(tn_mu_);
      if (tn_batch_.empty()) break;
    }
    if (tn_flushing_.exchange(true, std::memory_order_acq_rel)) break;
    continue;
  }
  {
    // One batched core call; the local CTE sends each step to the container
    // holding that name or tag. A call that fails outright is retried by the
    // next flush (#1182); every step is idempotent, so re-sending is harmless.
    const double hold_us = NameAddDelayUs(batch);
    if (hold_us > 0.0) CLIO_CO_AWAIT(clio::run::yield(hold_us));
    auto u = cte_.AsyncUpdateTagNames(batch, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(u);
    // Re-send what did not land: the whole batch when the call failed, else
    // each op a down container could not apply (kTnUnreached). The drain
    // flushes again every tick, so a name lands once its holder is back.
    std::string again;
    if (u->GetReturnCode() != 0) {
      again = batch;
    } else {
      std::vector<clio::cte::core::TagNameOpRec> ops, res;
      const std::string rb = u->results_.str();
      clio::cte::core::DecodeTagNameOps(batch.data(), batch.size(), &ops);
      clio::cte::core::DecodeTagNameOps(rb.data(), rb.size(), &res);
      for (size_t i = 0; i < ops.size(); ++i) {
        const bool unreached =
            i >= res.size() || static_cast<clio::run::u32>(res[i].op_) ==
                                   clio::cte::core::kTnUnreached;
        if (!unreached) continue;
        const auto &r = ops[i];
        clio::cte::core::EncodeTagNameOp(&again, r.op_, r.tag_, r.flags_,
                                         r.name_, r.name2_, r.ver_);
      }
    }
    if (again.empty()) {
      tn_flush_failures_ = 0;
    } else {
      ++tn_flush_failures_;
      if (tn_flush_failures_ <= 3 ||
          (tn_flush_failures_ & (tn_flush_failures_ - 1)) == 0) {
        HLOG(kWarning, "filesystem: {} byte(s) of tag-name ops did not land "
             "(rc {}); re-queued, {} attempt(s) so far", again.size(),
             u->GetReturnCode(), tn_flush_failures_);
      }
      std::lock_guard<std::mutex> g(tn_mu_);
      tn_batch_.insert(0, again);  // ahead of what was published since
    }
    if (!again.empty()) {
      // Not all landed: stop here (no busy retry); the periodic drain
      // resends it, still ahead of anything published since.
      tn_flushing_.store(false, std::memory_order_release);
      break;
    }
  }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::LogInode(const InodeState &fi) {
  // The inode's record lives in CTE (FlushInodes stores and pushes it before
  // the change is acknowledged). Orphans are also listed in this container's
  // orphan record, so a restart can destroy them.
  MarkInodeDirtyLocked(fi);
  if (fi.orphan_) {
    std::lock_guard<std::mutex> g(purge_mu_);
    orphans_dirty_ = true;
  }
}

}  // namespace clio::cte::hash_fs
