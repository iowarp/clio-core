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
 * Filesystem runtime: inode records in CTE. Each inode's persistent
 * attributes are one key (kInodeKey) of the xattr section of the file's own
 * tag, held by the CTE container on the inode's home node: the home writes
 * it before it acknowledges a change and reads it back after a restart.
 * Other containers get attributes from the home (stat, pushes), never from
 * the record.
 */

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <mutex>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>
#include <clio_runtime/evlat.h>

namespace clio::cte::hash_fs {

namespace ev = clio::run::evlat;

namespace {
/** Xattr key of an inode's record in the file's tag section. */
constexpr const char *kInodeKey = "~i";
/** Key of a record that lost to a stand-in's: this and the lost record's
 *  term and change count (KeepLostRecord). */
constexpr const char *kLostInodeKey = "~i.lost.";
/** Format tag of inode records written before directories had records
 *  ("CFI1"): recognized only to say why such a volume is refused. */
constexpr clio::run::u32 kOldInodeRecMagic = 0x31494643u;
/** Wait between checks while another task stores the same inode (us). */
constexpr double kStoreBusyPollUs = 20.0;
/** How often a task looks whether another one's load of an inode ended. */
constexpr double kInodeTurnPollUs = 20.0;
/** An inode load that has not ended yet (otherwise: its result). */
constexpr int kInodeTurnBusy = -1;
/** kPeerAnswerWaitMs for a read of "/", which is then served as recorded
 *  here. */
constexpr clio::run::u64 kRootRecordWaitMs = 1000;
/** A container that has been silent for longer than that gets this long to
 *  answer each further question (ms), so that not every inode waits. */
constexpr clio::run::u64 kSilentPeerTryMs = 50;
/** A silence not confirmed for this long is forgotten (ms). */
constexpr clio::run::u64 kSilenceForgetMs = 60000;

/**
 * Test hook: while the file named by CLIO_TEST_PEER_RECORD_FAIL_FILE exists,
 * no other container answers this one's question for a newer inode record.
 * Unset: one cached getenv.
 * @return true if armed
 */
bool PeerRecordFailArmed() {
  static const char *const path =
      std::getenv("CLIO_TEST_PEER_RECORD_FAIL_FILE");
  return path != nullptr && *path != '\0' && std::ifstream(path).is_open();
}

/**
 * Test hook (#1514): how long FlushInodes holds inode `packed` at the two
 * points where a third task's store could slip past a waiting caller --
 * before each store of its record, and, in a caller waiting on someone
 * else's store of it, between the scan of the dirty set and the check of
 * the stores the caller owes. Armed while the file named by
 * CLIO_TEST_INODE_FLUSH_DELAY_FILE exists; its first line is
 * "<packed inode> <microseconds>". The file is read at most every 500 ms,
 * so an armed hook takes effect within that. Unset: one cached getenv.
 * A negative number makes every store of the record fail instead (#1690).
 * @param packed the inode
 * @return the delay in microseconds (0 = none, < 0 = fail the store)
 */
double InodeFlushDelayUs(clio::run::u64 packed) {
  static const char *path = [] {
    const char *e = std::getenv("CLIO_TEST_INODE_FLUSH_DELAY_FILE");
    return (e != nullptr && *e != '\0') ? e : nullptr;
  }();
  if (path == nullptr) return 0.0;
  static std::mutex mu;
  static std::chrono::steady_clock::time_point read_at;
  static bool read_once = false;
  static clio::run::u64 armed_ino = 0;
  static double armed_us = 0.0;
  std::lock_guard<std::mutex> g(mu);
  const auto now = std::chrono::steady_clock::now();
  if (!read_once || now - read_at >= std::chrono::milliseconds(500)) {
    read_once = true;
    read_at = now;
    armed_ino = 0;
    armed_us = 0.0;
    std::ifstream in(path);
    unsigned long long ino = 0;
    double us = 0.0;
    if (in.is_open() && (in >> ino >> us) && us != 0.0) {
      armed_ino = static_cast<clio::run::u64>(ino);
      armed_us = us;
    }
  }
  return armed_ino == packed ? armed_us : 0.0;
}

/**
 * Test hook (#1678): while the file named by CLIO_TEST_RECONCILE_DELAY_FILE
 * exists, a task about to set a file's size from another container's record
 * waits that many microseconds first (the file's content).
 * Unset: one cached getenv.
 * @return the delay in microseconds (0 = none)
 */
double ReconcileDelayUs() {
  static const char *const path = std::getenv("CLIO_TEST_RECONCILE_DELAY_FILE");
  if (path == nullptr || *path == '\0') return 0.0;
  double us = 0.0;
  std::ifstream in(path);
  return in.is_open() && (in >> us) ? us : 0.0;
}

/** @return the inode an owed-set entry names */
inline clio::run::u64 OwedInode(clio::run::u64 packed) { return packed; }
/** @return the inode an owed-map entry names */
inline clio::run::u64 OwedInode(
    const std::pair<const clio::run::u64, clio::run::u64> &e) {
  return e.first;
}

/**
 * Test hook (#1514): the InodeFlushDelayUs of the first armed inode among
 * those a FlushInodes caller owes.
 * @param owed the caller's owed inodes (a set, or a map keyed by inode)
 * @param armed receives the armed inode, when there is one
 * @return its delay in microseconds (0 = none owed is armed)
 */
template <typename OwedT>
double ArmedOwedDelayUs(const OwedT &owed, clio::run::u64 *armed) {
  for (const auto &e : owed) {
    const double us = InodeFlushDelayUs(OwedInode(e));
    if (us > 0.0) {
      *armed = OwedInode(e);
      return us;
    }
  }
  return 0.0;
}
}  // namespace

clio::run::u32 Runtime::InodeRecFlags(clio::run::u64 packed,
                                      const clio::run::PoolQuery &where) {
  // From where the record goes, not from who is alive: that may have changed
  // since the caller looked.
  const clio::run::u32 at =
      where.IsLocalMode() ? container_id_
                          : static_cast<clio::run::u32>(where.GetContainerId());
  return at == InodeHome(packed) ? 0u : clio::cte::core::kTagXattrStandIn;
}

clio::run::PoolQuery Runtime::InodeRecQuery(clio::run::u64 packed) {
  const clio::run::u32 owner = InodeOwner(packed);
  return owner == container_id_
             ? clio::run::PoolQuery::Local()
             : clio::run::PoolQuery::DirectId(
                   static_cast<clio::run::ContainerId>(owner));
}

clio::run::TaskResume Runtime::RecStoreAt(clio::run::u64 packed,
                                          const std::string &rec,
                                          clio::run::PoolQuery where, int &rc,
                                          clio::run::u32 flags) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  auto p = cte_.AsyncTagSetXattr(FsUnpack(packed), kInodeKey, rec,
                                 flags | InodeRecFlags(packed, where), where);
  CLIO_CO_AWAIT(p);
  rc = static_cast<int>(p->GetReturnCode());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RecLoadAt(clio::run::u64 packed,
                                         clio::run::PoolQuery where,
                                         std::string *rec, bool *found,
                                         int &rc, bool *standin) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  rec->clear();
  *found = false;
  // The flag lets a stand-in refuse a record that missed changes (#1691).
  auto g = cte_.AsyncTagXattr(FsUnpack(packed), clio::cte::core::kTagXattrGet,
                              InodeRecFlags(packed, where), kInodeKey,
                              std::string(), 0, where);
  CLIO_CO_AWAIT(g);
  rc = static_cast<int>(g->GetReturnCode());
  if (standin != nullptr) *standin = rc == 0 && !g->keys_.empty();
  if (rc == 0 && g->found_) {
    *rec = g->value_.str();
    *found = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RecDelAt(clio::run::u64 packed,
                                        clio::run::PoolQuery where) {
  CLIO_TASK_BODY_BEGIN
  auto d = cte_.AsyncTagDelXattr(FsUnpack(packed), kInodeKey,
                                 InodeRecFlags(packed, where), where);
  CLIO_CO_AWAIT(d);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::CreateHeld(const char *at) {
  static const char *path = std::getenv("CLIO_TEST_CREATE_HOLD_FILE");
  if (path == nullptr || *path == '\0') return false;
  std::ifstream in(path);
  std::string point;
  return (in >> point) && point == at;
}

clio::run::TaskResume Runtime::HoldRootForTest(const char *at) {
  CLIO_TASK_BODY_BEGIN
  static const char *path = std::getenv("CLIO_TEST_ROOT_HOLD_FILE");
  if (path == nullptr || *path == '\0') CLIO_CO_RETURN;
  for (bool said = false;; said = true) {
    {
      std::ifstream in(path);
      std::string point;
      if (!(in >> point) || point != at) CLIO_CO_RETURN;
    }
    if (!said) {
      HLOG(kWarning, "test hook: the search for \"/\" is held at '{}'", at);
    }
    CLIO_CO_AWAIT(clio::run::yield(50000.0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckSameCreate(const Inode &ino,
                                               std::string *rec, int &rc) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 packed = FsPack(ino.tag_id_);
  rc = kFsIdTaken;
  bool found = false;
  int lrc = 0;
  CLIO_CO_AWAIT(RecLoadAt(packed, InodeRecQuery(packed), rec, &found, lrc));
  if (lrc != 0) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  bool here = found;
  if (!found && InodeOwner(packed) == container_id_) {
    // A copy refused it: this home has no record, another container does.
    clio::run::u32 from = 0;
    bool ok = true, marked = false;
    CLIO_CO_AWAIT(FetchPeerRecord(packed, kPeerAnswerWaitMs, rec, &from,
                                  &marked, ok));
    if (!ok) {
      rc = EIO;  // not known whose it is
      CLIO_CO_RETURN;
    }
    found = !rec->empty();
  }
  Inode old;
  clio::run::u64 size = 0;
  clio::run::u32 writer = kNoRecWriter;
  if (found && ino.birth_ != 0 &&
      DecodeInodeRecord(*rec, &old, &size, &writer, nullptr) &&
      old.birth_ == ino.birth_) {
    rc = 0;
    HLOG(kWarning, "filesystem: the create of inode {} was sent again: its "
         "record is kept", packed);
    // Once more, for its copies: the home may have died before they were
    // made. Not when it is resident: then it may be newer than what was read.
    if (!here ||
        (InodeOwner(packed) == container_id_ && FindInode(packed) == nullptr)) {
      CLIO_CO_AWAIT(StoreInodeRec(packed, *rec, rc));
    }
    CLIO_CO_RETURN;
  }
  HLOG(kError, "filesystem: a new file was given id {}, which {} here: not "
       "created under it; its creator takes another", packed,
       found ? "a living file has" : "still has data");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CreateInodeRecord(Inode ino, int &rc,
                                                 bool *kept) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  if (kept != nullptr) *kept = false;
  auto fi = std::make_shared<InodeState>();
  static_cast<Inode &>(*fi) = ino;
  if (fi->mode_ != 0xFFFFFFFFu) fi->mode_ &= 07777u;
  fi->nlink_ = 1;
  const clio::run::u64 now = clio::cte::core::GetWallTimeNs();
  fi->atime_ = fi->mtime_ = fi->ctime_ = now;
  const std::string rec =
      EncodeInodeRecord(*fi, 0, container_id_, /*fresh=*/true);
  const clio::run::u64 packed = FsPack(fi->tag_id_);
  // No birth: "/" (its home stores the record when it finds none) or an id
  // a client made up, which may have been written to already.
  CLIO_CO_AWAIT(StoreInodeRec(
      packed, rec, rc,
      ino.birth_ == 0 ? 0 : clio::cte::core::kTagXattrNewTag));
  if (rc == static_cast<int>(clio::cte::core::kTagXattrExistsRc)) {
    std::string old;
    CLIO_CO_AWAIT(CheckSameCreate(ino, &old, rc));
    if (rc == 0 && kept != nullptr) *kept = true;
    if (rc == 0 && InodeOwner(packed) == container_id_) {
      // Resident as it is stored, not as this attempt would have it.
      int err = 0;
      CLIO_CO_AWAIT(EnsureInode(packed, &err));
      rc = err;
    }
    CLIO_CO_RETURN;
  }
  if (rc != 0) {
    const int store_rc = rc;
    rc = clio::cte::core::PutRcIsNoSpace(static_cast<clio::run::u32>(rc))
             ? ENOSPC
             : EIO;
    if (rc == EIO) {
      HLOG(kWarning, "filesystem: storing the record of new inode {} fails "
           "(rc {}, home {}, served by {})", packed, store_rc,
           InodeHome(packed), InodeOwner(packed));
    }
    CLIO_CO_RETURN;
  }
  if (InodeOwner(packed) == container_id_) {
    // Homed here: resident at once. The record is stored, nothing is dirty.
    std::lock_guard<std::mutex> g(meta_mu_);
    fi->last_use_ms_ = SteadyMs();
    fi->peer_loss_ = PeerLossStamp();
    if (inodes_.count(packed) == 0) inodes_[packed] = fi;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DiscardInodeRecord(
    const clio::cte::core::TagId &id) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 packed = FsPack(id);
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    inodes_.erase(packed);
    inode_dirty_.erase(packed);
    inode_dirty_seq_.erase(packed);
    inode_stored_seq_.erase(packed);
  }
  // Best effort: a leftover record names nothing.
  // (The replication chimod drops its successor copies with it.)
  CLIO_CO_AWAIT(RecDelAt(packed, InodeRecQuery(packed)));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::CombinedCreateOk(clio::run::u64 packed) {
  return InodeOwner(packed) != container_id_;
}

clio::run::TaskResume Runtime::InodeCreateOpen(const FsReq &req, FsResp &resp,
                                               int &rc, bool *kept) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  bool again = false;
  if (kept != nullptr) *kept = false;
  if (req.id_ == 0 || InodeOwner(req.id_) != container_id_) {
    // The sender's view of who serves this id differs from ours (a node
    // just died or rejoined): a record stored here would not stay resident
    // and could not be opened. Nothing is stored; the sender falls back.
    rc = kFsRedirect;
    CLIO_CO_RETURN;
  }
  // CLIO_EVLAT fs_ino_exec: the handler from here (this container owns the
  // id) to its return; the FlushInodes ExecShardOp runs after is fs_op_flush.
  ev::ScopedSpan ev_exec(ev::kFsInoExec);
  Inode ino;
  ino.tag_id_ = FsUnpack(req.id_);
  ino.type_ = kFsTypeFile;
  ino.mode_ = req.mode_;
  ino.birth_ = req.birth_;
  // Stored here (and copied to the successor by the replication chimod,
  // when one is configured) before anything is answered; this container
  // owns the id, so the inode is resident afterwards.
  CLIO_CO_AWAIT(CreateInodeRecord(ino, rc, &again));
  if (kept != nullptr) *kept = again;
  if (rc != 0) CLIO_CO_RETURN;
  FsReq o;
  o.id_ = req.id_;
  o.writer_ = req.writer_;
  while (CreateHeld("stored")) CLIO_CO_AWAIT(clio::run::yield(50000.0));
  rc = InodeOpenLocal(o, resp);
  if (rc != 0) {
    // Not resident after all (ownership moved while the record was being
    // stored): take the record back, so "nothing was stored" holds, and
    // let the sender use the two-step form. Not one that was there already:
    // it may have its name.
    resp = FsResp();
    if (!again) CLIO_CO_AWAIT(DiscardInodeRecord(ino.tag_id_));
    rc = kFsRedirect;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InodeDiscard(const FsReq &req) {
  CLIO_TASK_BODY_BEGIN
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = handles_.find(req.a_);
    // Only the handle of this very inode: a wrong or replayed request must
    // not close someone else's file.
    if (it != handles_.end() && FsPack(it->second->tag_id_) == req.id_) {
      if (it->second->open_count_ > 0) it->second->open_count_--;
      ReleaseWriteHandleLocked(req.a_, *it->second);
      handles_.erase(it);
    }
  }
  if ((req.flags_ & kDiscardKeepRecord) == 0) {
    CLIO_CO_AWAIT(DiscardInodeRecord(FsUnpack(req.id_)));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::MarkInodeDirtyLocked(const InodeState &fi) {
  const clio::run::u64 packed = FsPack(fi.tag_id_);
  inode_dirty_.insert(packed);
  inode_dirty_seq_[packed] = ++dirty_seq_;
}

bool Runtime::StoreBackingOff(clio::run::u64 packed, clio::run::u64 since) {
  auto fit = inode_store_failed_ms_.find(packed);
  if (fit == inode_store_failed_ms_.end()) return false;
  auto sit = inode_dirty_seq_.find(packed);
  if (sit != inode_dirty_seq_.end() && sit->second > since) return false;
  return SteadyMs() < fit->second + kInodeStoreRetryMs;
}

bool Runtime::DirtiedAfterLocked(clio::run::u64 packed, clio::run::u64 since) {
  auto sit = inode_dirty_seq_.find(packed);
  return sit != inode_dirty_seq_.end() && sit->second > since;
}

bool Runtime::IsDying(clio::run::u64 packed) {
  std::lock_guard<std::mutex> g(meta_mu_);
  return dying_.count(packed) != 0;
}

clio::run::u64 Runtime::DirtySeq() {
  std::lock_guard<std::mutex> g(meta_mu_);
  return dirty_seq_;
}

namespace {
/** Encode the attributes an inode push carries (attrs + symlink target). */
std::string EncInodePush(const Runtime::FsAttr &a, const std::string &link,
                         clio::run::u64 seq) {
  std::string out;
  FsEnc e(&out);
  Runtime::EncodeAttr(e, a);
  e.Str(link);
  e.U64(seq);
  return out;
}

/** Decode what EncInodePush wrote. @return false if malformed */
bool DecInodePush(const std::string &s, Runtime::FsAttr *a, std::string *link,
                  clio::run::u64 *seq) {
  FsDec d(s.data(), s.size());
  return Runtime::DecodeAttr(d, a) && d.Str(link) && d.U64(seq);
}

}  // namespace

/** CLIO_TRACE_INODE=1: log every inode record stored and loaded (size,
 *  writer, container), to find where an fsynced file's size is lost. */
static bool TraceInode() {
  static const bool on = [] {
    const char *e = std::getenv("CLIO_TRACE_INODE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

static void TraceInodeRec(const char *what, clio::run::u64 packed,
                          const std::string &rec, clio::run::u32 at) {
  if (!TraceInode()) return;
  Inode ino;
  clio::run::u64 size = 0;
  clio::run::u32 writer = 0;
  const bool ok = DecodeInodeRecord(rec, &ino, &size, &writer, nullptr);
  HLOG(kWarning, "[INODE] {} {} on container {}: size {} writer {} "
       "mtime {} ctime {} mode {:o} seq {}{}", what, packed, at, size, writer,
       ino.mtime_, ino.ctime_, ino.mode_, ino.push_seq_,
       ok ? "" : " (undecodable)");
}

/** Test hook (#1693): while the file named by CLIO_TEST_INODE_STORE_FAIL_FILE
 *  exists, no inode record is stored. Unset: one cached getenv.
 *  @return true if armed */
static bool InodeStoreFailArmed() {
  static const char *path = std::getenv("CLIO_TEST_INODE_STORE_FAIL_FILE");
  return path != nullptr && *path != '\0' && std::ifstream(path).is_open();
}

clio::run::TaskResume Runtime::StoreInodeRecPrimary(clio::run::u64 packed,
                                                    const std::string &rec,
                                                    int &rc,
                                                    clio::run::u32 flags) {
  CLIO_TASK_BODY_BEGIN
  TraceInodeRec("store", packed, rec, container_id_);
  if (InodeStoreFailArmed()) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  {
    bool ready = false;
    CLIO_CO_AWAIT(AwaitCteReady(ready));
    if (!ready) {
      rc = EIO;
      CLIO_CO_RETURN;
    }
  }
  // The owner's own CTE container holds the record: one in-memory update and
  // a WAL append there, no blob placement or device write. Only the owner
  // reads it (EnsureInode, Local), so a record stored by another container --
  // a create's name inserter is usually not the inode's home -- is sent
  // there; stored Local it was invisible to the home (a dead home's records
  // are on its own node, #1263).
  CLIO_CO_AWAIT(RecStoreAt(packed, rec, InodeRecQuery(packed), rc, flags));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StoreInodeRec(clio::run::u64 packed,
                                             const std::string &rec, int &rc,
                                             clio::run::u32 flags) {
  CLIO_TASK_BODY_BEGIN
  const unsigned long long ev_s0 = ev::Now();
  // A copy for failover, when one is configured, is the replication
  // chimod's job (it mirrors tag xattrs to the owner's successors).
  CLIO_CO_AWAIT(StoreInodeRecPrimary(packed, rec, rc, flags));
  ev::Span(ev::kFsInoStore, ev_s0, ev::Now());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StoreAndPushInode(
    clio::run::u64 packed, const std::string &rec, const std::string &push,
    const std::map<clio::run::u32, clio::run::u64> &holders,
    const std::map<clio::run::u32, clio::run::u64> &leases, int &src,
    std::vector<clio::run::u32> *gone) {
  CLIO_TASK_BODY_BEGIN
  src = 0;
  // The change is in memory here: the daemons' leases on it are revoked
  // now, before the store and pushes that precede the ack.
  BumpDirGen(packed);
  const clio::run::u64 t_store = SteadyMs();
  CLIO_CO_AWAIT(StoreInodeRecPrimary(packed, rec, src));
  const clio::run::u64 t_push = SteadyMs();
  // The record is stored here. The holders' pushes go out now.
  if (TraceInode()) {
    std::string hs;
    for (const auto &hv : holders) {
      auto lt = leases.find(hv.first);
      hs += std::to_string(hv.first) + "(lease " +
            std::to_string(lt == leases.end() ? 0 : lt->second) + ") ";
    }
    HLOG(kWarning, "[INODE] push {} from container {} now {} to: {}", packed,
         container_id_, SteadyMs(), hs);
  }
  if (!holders.empty()) {
    FsReq r;
    r.id_ = packed;
    r.str_ = push;
    std::vector<clio::run::u32> hs;
    std::vector<clio::run::u64> ls;
    for (const auto &hv : holders) {
      hs.push_back(hv.first);
      auto lt = leases.find(hv.first);
      ls.push_back(lt == leases.end() ? 0 : lt->second);
    }
    CLIO_CO_AWAIT(PushToHolders(kShardInodePush, r, hs, ls, gone));
  }
  const clio::run::u64 t_done = SteadyMs();
  if (t_done - t_store >= kSlowCloseMs) {
    HLOG(kWarning, "filesystem: inode {} record took {} ms to store (rc {}) "
         "and {} ms to push to {} holder(s)", packed,
         t_push - t_store, src, t_done - t_push, holders.size());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NotePushedLocked(InodeState *fi, clio::run::u64 seq,
                               clio::run::u64 size) {
  if (seq <= fi->pushed_seq_) return;  // a later push already completed
  fi->pushed_seq_ = seq;
  fi->pushed_size_ = size;
}

clio::run::TaskResume Runtime::PushInodeAttrs(clio::run::u64 packed,
                                              clio::run::u32 skip,
                                              std::string *self_push) {
  CLIO_TASK_BODY_BEGIN
  FsReq r;
  r.id_ = packed;
  std::map<clio::run::u32, clio::run::u64> holders, leases;
  clio::run::u64 seq = 0, size = 0;
  FsAttr a;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto fit = inodes_.find(packed);
    if (fit == inodes_.end()) CLIO_CO_RETURN;
    InodeState &fi = *fit->second;
    seq = ++fi.push_seq_;
    size = FileSize(fi);
    InodeAttrLocked(fi, &a);
    r.str_ = EncInodePush(a, fi.symlink_, seq);
    holders = fi.holders_;
    leases = fi.holder_lease_ms_;
  }
  // The change is in memory here: the daemons' leases on it are revoked
  // now, before the pushes that precede the ack (as StoreAndPushInode).
  BumpInodeStat(packed, a);
  std::vector<clio::run::u32> gone;
  if (self_push != nullptr && holders.count(skip) != 0) {
    *self_push = r.str_;  // the forwarder applies it before it replies
  }
  {
    std::vector<clio::run::u32> hs;
    std::vector<clio::run::u64> ls;
    for (const auto &hv : holders) {
      if (self_push != nullptr && hv.first == skip) continue;
      hs.push_back(hv.first);
      auto lt = leases.find(hv.first);
      ls.push_back(lt == leases.end() ? 0 : lt->second);
    }
    if (!hs.empty()) {
      CLIO_CO_AWAIT(PushToHolders(kShardInodePush, r, hs, ls, &gone));
    }
  }
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto fit = inodes_.find(packed);
    if (fit != inodes_.end()) {
      DropGoneHolders(gone, holders, &fit->second->holders_,
                      &fit->second->holder_lease_ms_);
      // A push handed back for the forwarder is not delivered yet (it lands
      // when the forwarder takes the reply): until a push completes to
      // every holder, a later raise -- even a smaller one, acked first --
      // must carry the size to the forwarder again.
      if (self_push == nullptr || self_push->empty()) {
        NotePushedLocked(fit->second.get(), seq, size);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteOwedLocked(
    clio::run::u64 packed, clio::run::u64 upto,
    std::unordered_map<clio::run::u64, clio::run::u64> *owed) {
  if (owed->count(packed) != 0) return;
  auto sit = inode_dirty_seq_.find(packed);
  if (sit == inode_dirty_seq_.end()) return;  // nothing left to store
  (*owed)[packed] = std::min(sit->second, upto);
}

void Runtime::CaptureStoringLocked(
    clio::run::u64 since, clio::run::u64 upto,
    std::unordered_map<clio::run::u64, clio::run::u64> *owed) {
  for (clio::run::u64 packed : inode_storing_) {
    if (since == 0 || DirtiedAfterLocked(packed, since)) {
      NoteOwedLocked(packed, upto, owed);
    }
  }
}

size_t Runtime::OwedPendingLocked(
    const std::unordered_set<clio::run::u64> &failed,
    std::unordered_map<clio::run::u64, clio::run::u64> *owed) {
  for (auto it = owed->begin(); it != owed->end();) {
    const clio::run::u64 packed = it->first;
    auto st = inode_stored_seq_.find(packed);
    // Not merely "no longer being stored": the record may have been
    // re-dirtied and be about to go out with a third task's store (#1514).
    // A record neither dirty nor being stored has no store left to wait for
    // (taking it out of inode_dirty_ marks it storing under the same lock).
    const bool covered =
        failed.count(packed) != 0 || inode_dirty_seq_.count(packed) == 0 ||
        (st != inode_stored_seq_.end() && st->second >= it->second) ||
        (inode_storing_.count(packed) == 0 &&
         inode_dirty_.count(packed) == 0);
    it = covered ? owed->erase(it) : std::next(it);
  }
  return owed->size();
}

bool Runtime::TakeInodeWorkLocked(clio::run::u64 packed, FsInodeWork *w) {
  auto fit = inodes_.find(packed);
  if (fit == inodes_.end()) {
    if (TraceInode()) {
      // Suspected loss path: a dirty inode no longer in memory has its
      // unstored change discarded while the flush reports success.
      HLOG(kWarning, "[INODE] DROP dirty {} on container {}: not in "
           "memory, its pending record is discarded", packed, container_id_);
    }
    inode_dirty_seq_.erase(packed);
    inode_stored_seq_.erase(packed);
    inode_store_failed_ms_.erase(packed);
    return false;
  }
  const InodeState &fi = *fit->second;
  inode_storing_.insert(packed);
  w->packed = packed;
  auto sit = inode_dirty_seq_.find(packed);
  w->seq = sit == inode_dirty_seq_.end() ? 0 : sit->second;
  // The sequence first: the stored record carries the sequence of the push
  // it precedes, so whoever loads it next continues above.
  const clio::run::u64 seq = ++fit->second->push_seq_;
  w->push_seq = seq;
  w->size = FileSize(fi);
  w->rec = EncodeInodeRecord(fi, w->size, container_id_, false);
  FsAttr a;
  InodeAttrLocked(fi, &a);
  w->push = EncInodePush(a, fi.symlink_, seq);
  w->holders = fi.holders_;
  w->leases = fi.holder_lease_ms_;
  if (fi.holders_unknown_) {
    fit->second->holders_unknown_ = false;
    w->resync = true;
    // Caches from an earlier incarnation expire by this horizon.
    const clio::run::u64 horizon =
        started_ms_ + kCacheLeaseMs + kCacheLeaseSlackMs;
    for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
      if (c == container_id_) continue;
      w->holders.emplace(c, 0);
      w->leases[c] = std::max(w->leases[c], horizon);
    }
  }
  return true;
}

void Runtime::FinishInodeWorkLocked(const FsInodeWork &w, int src,
                                    const std::vector<clio::run::u32> &gone,
                                    clio::run::u64 since, int *err,
                                    std::unordered_set<clio::run::u64> *failed) {
  inode_storing_.erase(w.packed);
  auto fit = inodes_.find(w.packed);
  if (fit != inodes_.end()) {
    if (w.resync) {
      // Everyone who took the push caches it: register them, with the
      // lease the resync assumed (see CommitBlock).
      for (const auto &hv : w.holders) {
        if (std::find(gone.begin(), gone.end(), hv.first) != gone.end()) {
          continue;
        }
        if (fit->second->holders_.count(hv.first) == 0) {
          fit->second->holders_[hv.first] = reg_seq_++;
        }
        auto lt = w.leases.find(hv.first);
        if (lt != w.leases.end()) {
          clio::run::u64 &lease = fit->second->holder_lease_ms_[hv.first];
          lease = std::max(lease, lt->second);
        }
      }
    }
    DropGoneHolders(gone, w.holders, &fit->second->holders_,
                    &fit->second->holder_lease_ms_);
    // Every holder left now reports this size (records of one inode are
    // stored one at a time, in order). A store that failed leaves it.
    if (src == 0) NotePushedLocked(fit->second.get(), w.push_seq, w.size);
  }
  if (src == 0) {
    inode_store_failed_ms_.erase(w.packed);
    // The record is now this container's: a reload has nothing of
    // another's to reconcile.
    reconciled_recs_.erase(w.packed);
    auto sit = inode_dirty_seq_.find(w.packed);
    if (inode_dirty_.count(w.packed) == 0 && sit != inode_dirty_seq_.end() &&
        sit->second == w.seq) {
      inode_dirty_seq_.erase(sit);
      inode_stored_seq_.erase(w.packed);
    } else if (sit != inode_dirty_seq_.end()) {
      // Changed again meanwhile: what is stored now reaches w.seq.
      clio::run::u64 &done = inode_stored_seq_[w.packed];
      done = std::max(done, w.seq);
    }
    return;
  }
  HLOG(kWarning, "filesystem: storing inode {} failed (rc {}); will retry",
       w.packed, src);
  if (fit != inodes_.end()) inode_dirty_.insert(w.packed);
  inode_store_failed_ms_[w.packed] = SteadyMs();
  failed->insert(w.packed);
  if (err != nullptr && *err == 0 && w.seq > since) {
    *err = clio::cte::core::PutRcIsNoSpace(static_cast<clio::run::u32>(src))
               ? ENOSPC
               : EIO;
  }
}

clio::run::TaskResume Runtime::FlushInodes(int *err, clio::run::u64 since,
                                           clio::run::u64 only) {
  CLIO_TASK_BODY_BEGIN
  if (err != nullptr) *err = 0;
  std::unordered_set<clio::run::u64> failed;  // tried this call; stay dirty
  // Records other tasks store that may carry this caller's change, with the
  // dirty sequence a finished store of each must reach.
  std::unordered_map<clio::run::u64, clio::run::u64> owed;
  clio::run::u64 upto = 0;  // DirtySeq() as this call starts
  bool first_scan = true;
  // Store what is dirty now, then push it to every container caching the
  // inode. An inode another task is storing stays owed until a store that
  // carries this task's change finishes: the store in flight may predate the
  // change, and the change must be durable and pushed before this task
  // replies -- whichever task ends up storing it (#1514: a third task took
  // the re-dirtied record after the first store ended, and the caller,
  // seeing it neither dirty nor owed, acked before that store's push).
  for (;;) {
    std::vector<FsInodeWork> work;
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (first_scan) {
        upto = dirty_seq_;
        CaptureStoringLocked(since, upto, &owed);  // before this takes any
        if (only != 0) {
          std::erase_if(owed,
                        [only](const auto &o) { return o.first != only; });
        }
        first_scan = false;
      }
      for (auto it = inode_dirty_.begin(); it != inode_dirty_.end();) {
        const clio::run::u64 packed = *it;
        if (failed.count(packed) != 0 || (only != 0 && packed != only)) {
          ++it;  // a later flush stores it
          continue;
        }
        if (since != 0 && !DirtiedAfterLocked(packed, since)) {
          // Another operation's change: that operation stores it (or the
          // periodic drain does). Storing or waiting on it here made every
          // Close on this container queue behind one slow store (#1149).
          ++it;
          continue;
        }
        if (inode_storing_.count(packed) != 0) {
          NoteOwedLocked(packed, upto, &owed);
          ++it;
          continue;
        }
        if (StoreBackingOff(packed, since)) {
          ++it;  // failed moments ago and not this caller's change
          continue;
        }
        FsInodeWork w;
        if (TakeInodeWorkLocked(packed, &w)) work.push_back(std::move(w));
        it = inode_dirty_.erase(it);  // dropped inodes need no record
      }
    }
    for (const FsInodeWork &w : work) {
      int src = 0;
      std::vector<clio::run::u32> gone;
      const double store_delay_us = InodeFlushDelayUs(w.packed);
      if (store_delay_us > 0.0) {
        CLIO_CO_AWAIT(clio::run::yield(store_delay_us));  // test hook
      }
      if (store_delay_us < 0.0) {
        src = EIO;  // test hook
      } else {
        CLIO_CO_AWAIT(StoreAndPushInode(w.packed, w.rec, w.push, w.holders,
                                        w.leases, src, &gone));
      }
      std::lock_guard<std::mutex> g(meta_mu_);
      FinishInodeWorkLocked(w, src, gone, since, err, &failed);
    }
    if (!work.empty()) continue;  // anything dirtied meanwhile goes too
    clio::run::u64 armed = 0;
    const double hold_us = ArmedOwedDelayUs(owed, &armed);
    for (double waited = 0.0; waited < hold_us; waited += kStoreBusyPollUs) {
      // Test hook (#1514): the store in flight finishes before the check.
      {
        std::lock_guard<std::mutex> g(meta_mu_);
        if (inode_storing_.count(armed) == 0) break;
      }
      CLIO_CO_AWAIT(clio::run::yield(kStoreBusyPollUs));
    }
    size_t busy = 0;
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      busy = OwedPendingLocked(failed, &owed);
    }
    if (busy == 0) break;
    // Test hook (#1514): a third task may take the record meanwhile.
    CLIO_CO_AWAIT(clio::run::yield(hold_us > 0.0 ? hold_us / 3.0
                                                 : kStoreBusyPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StatInode(clio::run::u64 packed,
                                         FsResp &resp, clio::run::u64 *lease) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 t0 = SteadyMs();
  for (int attempt = 0;; ++attempt) {
    const clio::run::u32 asked = InodeOwner(packed);
    bool lost = false;
    CLIO_CO_AWAIT(StatInodeOnce(packed, resp, lease, &lost));
    if (!lost) {
      if (attempt > 0) {
        HLOG(kWarning, "filesystem: stat of inode {}: its home was lost; "
             "answered by container {} after {} ms (rc {})", packed,
             InodeOwner(packed), SteadyMs() - t0, resp.rc_);
      }
      break;
    }
    // The home died with the fetch in flight. Once its death is declared
    // InodeOwner names the stand-in, which loads the inode from its
    // replicated CTE record (as BlockHome does for table blocks, #1263):
    // ask again as soon as it is named, or after kStatLostRecallMs in case
    // the home was only slow and answers now.
    const clio::run::u64 w0 = SteadyMs();
    while (InodeOwner(packed) == asked &&
           !clio::cte::core::Unreachable(pool_id_, asked) &&
           SteadyMs() - w0 < kStatLostRecallMs &&
           SteadyMs() - t0 < kStatLostRetryMs) {
      CLIO_CO_AWAIT(clio::run::yield(kStatLostPollUs));
    }
    if (SteadyMs() - t0 >= kStatLostRetryMs) break;
    // Nobody will be named: only this node cannot reach the home.
    if (clio::cte::core::Unreachable(pool_id_, asked)) break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StatInodeOnce(clio::run::u64 packed,
                                             FsResp &resp,
                                             clio::run::u64 *lease,
                                             bool *lost) {
  CLIO_TASK_BODY_BEGIN
  *lost = false;
  resp = FsResp();
  const clio::run::u32 home = InodeOwner(packed);
  if (home == container_id_) {
    int load_err = 0;
    const clio::run::u64 ei_t0 = SteadyMs();
    std::shared_ptr<InodeState> fi;
    CLIO_CO_AWAIT(EnsureInode(packed, &load_err, /*change=*/false, &fi));
    if (SteadyMs() - ei_t0 >= 2000) {
      HLOG(kWarning, "filesystem: loading inode {} here (its {} home {}) took "
           "{} ms (rc {})", packed,
           InodeHome(packed) == container_id_ ? "natural" : "stand-in for",
           InodeHome(packed), SteadyMs() - ei_t0, load_err);
    }
    if (fi == nullptr || load_err != 0) {
      // A record that could not be read is not a missing inode (#1166).
      resp.rc_ = load_err != 0 ? static_cast<clio::run::u32>(load_err) : ENOENT;
      CLIO_CO_RETURN;
    }
    std::lock_guard<std::mutex> g(meta_mu_);
    InodeAttrLocked(*fi, &resp.attr_);
    resp.str_ = fi->symlink_;
    CLIO_CO_RETURN;
  }
  bool fetch = false, cached = false;
  {
    std::lock_guard<std::mutex> g(icache_mu_);
    auto it = icache_.find(packed);
    // Past its lease the copy may have missed a push (a partition): ask.
    if (it != icache_.end() && it->second.home_ == home &&
        SteadyMs() < it->second.lease_until_ms_) {
      resp.attr_ = it->second.attr_;
      resp.str_ = it->second.symlink_;
      it->second.used_since_renew_ = true;
      cached = true;
      if (lease != nullptr) {
        *lease = std::min(*lease, it->second.lease_until_ms_);
      }
    } else if (iloading_.count(packed) == 0) {
      InodeCacheEnt none;
      none.home_ = ~0u;
      iloading_[packed] = none;
      fetch = true;
    }
  }
  if (cached) {
    // The pushed size is current for every change a close, truncate or
    // append flush acknowledged: each ends with the inode stored and pushed
    // here (FlushInodes). CLIO_FS_STAT_STREAM_SIZE=1 asks the stream anyway.
    static const bool ask_stream = [] {
      const char *e = std::getenv("CLIO_FS_STAT_STREAM_SIZE");
      return e != nullptr && e[0] == '1';
    }();
    if (ask_stream && resp.attr_.type_ == kFsTypeFile) {
      auto f = stream_.AsyncSizeOp(FsUnpack(packed), home,
                                   clio::cte::stream::StreamSizeOp::kGet);
      CLIO_CO_AWAIT(f);
      if (f->GetReturnCode() == 0) resp.attr_.size_ = f->new_size_;
    }
    CLIO_CO_RETURN;
  }
  FsReq r;
  r.id_ = packed;
  r.a_ = container_id_;
  r.b_ = fetch ? 1u : 0u;  // register for pushes only when we will cache it
  const clio::run::u64 asked_ms = SteadyMs();
  CLIO_CO_AWAIT(CallShard(home, kShardInodeStat, r, resp, lost));
  // Fetched now (registered with the lease from asked_ms) or not cached at
  // all: a client may keep it no longer than that lease, and not at all
  // when this node did not register.
  if (lease != nullptr) *lease = fetch ? std::min(*lease, asked_ms + kCacheLeaseMs) : 0;
  if (!fetch) CLIO_CO_RETURN;
  std::lock_guard<std::mutex> g(icache_mu_);
  auto lit = iloading_.find(packed);
  if (resp.rc_ == 0) {
    InodeCacheEnt ent;
    ent.attr_ = resp.attr_;
    ent.symlink_ = resp.str_;
    ent.seq_ = resp.reg_;  // the home's push_seq_ at the stat
    // A push that raced the fetch replaces it when it is newer.
    if (lit != iloading_.end() && lit->second.home_ != ~0u &&
        lit->second.seq_ > ent.seq_) {
      if (lit->second.seq_ == ~0ull) {
        // This node changed the inode while fetching: do not cache.
        iloading_.erase(lit);
        if (lease != nullptr) *lease = 0;
        CLIO_CO_RETURN;
      }
      ent = lit->second;
    }
    ent.home_ = home;
    ent.lease_until_ms_ = asked_ms + kCacheLeaseMs;
    icache_[packed] = ent;
  }
  if (lit != iloading_.end()) iloading_.erase(lit);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::BeginCreatorCopy(clio::run::u64 packed) {
  std::lock_guard<std::mutex> g(icache_mu_);
  if (iloading_.count(packed) != 0) return false;
  InodeCacheEnt none;
  none.home_ = ~0u;
  iloading_[packed] = none;
  return true;
}

void Runtime::EndCreatorCopy(clio::run::u64 packed, const FsResp *opened,
                             clio::run::u64 asked_ms) {
  std::lock_guard<std::mutex> g(icache_mu_);
  auto lit = iloading_.find(packed);
  if (opened != nullptr && opened->reg_ != 0) {
    InodeCacheEnt ent;
    ent.attr_ = opened->attr_;
    ent.seq_ = opened->reg_ - 1;
    bool keep = true;
    if (lit != iloading_.end() && lit->second.home_ != ~0u &&
        lit->second.seq_ > ent.seq_) {
      if (lit->second.seq_ == ~0ull) {
        keep = false;  // this node changed it meanwhile (as in StatInode)
      } else {
        ent = lit->second;  // a newer push won the race with the reply
      }
    }
    if (keep) {
      ent.home_ = InodeOwner(packed);
      ent.lease_until_ms_ = asked_ms + kCacheLeaseMs;
      icache_[packed] = ent;
    }
  }
  if (lit != iloading_.end()) iloading_.erase(lit);
}

bool Runtime::SameAttr(const FsAttr &a, const FsAttr &b) {
  return a.id_ == b.id_ && a.type_ == b.type_ && a.size_ == b.size_ &&
         a.nlink_ == b.nlink_ && a.mode_ == b.mode_ && a.uid_ == b.uid_ &&
         a.gid_ == b.gid_ && a.atime_ == b.atime_ && a.mtime_ == b.mtime_ &&
         a.ctime_ == b.ctime_ && a.parent_ == b.parent_ &&
         a.parent_key_ == b.parent_key_ && a.mark_ == b.mark_;
}

void Runtime::RefreshCachedInode(clio::run::u64 packed, const FsAttr &attr) {
  // This node's own change, answered by the home. A registered copy took
  // the change as a push before the home answered: when it holds exactly
  // the answered attributes it is current, and is kept. Otherwise drop it
  // (the next stat fetches, with the home's sequence) rather than patch it
  // with attributes that carry no order.
  std::lock_guard<std::mutex> g(icache_mu_);
  auto cit = icache_.find(packed);
  if (cit != icache_.end() && SameAttr(cit->second.attr_, attr) &&
      iloading_.count(packed) == 0) {
    BumpInodeStat(packed, attr);  // the daemons re-read it
    return;
  }
  if (cit != icache_.end()) icache_.erase(cit);
  BumpInodeStat(packed, attr);
  auto lit = iloading_.find(packed);
  if (lit != iloading_.end()) {
    lit->second.attr_ = attr;
    lit->second.seq_ = ~0ull;  // the fetch in flight may predate the change
    lit->second.home_ = 0;
  }
}

int Runtime::ApplyInodePush(const FsReq &req) {
  InodeCacheEnt ent;
  if (!DecInodePush(req.str_, &ent.attr_, &ent.symlink_, &ent.seq_)) {
    return EINVAL;
  }
  std::lock_guard<std::mutex> g(icache_mu_);
  // Bumped on every exit: the push is applied (or superseded) once this
  // returns, and the home acks the change after that.
  struct Bump {
    Runtime *rt;
    clio::run::u64 id;
    FsAttr attr;
    ~Bump() { rt->BumpInodeStat(id, attr); }
  } bump{this, req.id_, ent.attr_};
  CheckPageWatch(req.id_, ent.attr_.mark_);
  if (TraceInode()) {
    auto ci = icache_.find(req.id_);
    HLOG(kWarning, "[INODE] apply {} on container {}: seq {} mode {:o}; "
         "copy {} (seq {} mode {:o} home {} lease {} now {}); loading {}",
         req.id_, container_id_, ent.seq_, ent.attr_.mode_,
         ci != icache_.end() ? "present" : "absent",
         ci != icache_.end() ? ci->second.seq_ : 0,
         ci != icache_.end() ? ci->second.attr_.mode_ : 0,
         ci != icache_.end() ? ci->second.home_ : 0,
         ci != icache_.end() ? ci->second.lease_until_ms_ : 0, SteadyMs(),
         iloading_.count(req.id_));
  }
  auto lit = iloading_.find(req.id_);
  if (lit != iloading_.end()) {
    if (lit->second.home_ != ~0u && ent.seq_ <= lit->second.seq_) {
      return 0;  // older than what already arrived
    }
    ent.home_ = 0;  // any value but ~0u: "a push arrived"
    lit->second = ent;
    return 0;
  }
  auto it = icache_.find(req.id_);
  if (it == icache_.end()) return ENOENT;
  // Ordered by the home's push sequence: a push that lost a race with a
  // newer one (or with a fetch that saw newer state) must not roll the copy
  // back -- a chmod read back as the mode before it (#1127).
  if (ent.seq_ <= it->second.seq_) {
    if (TraceInode()) {
      HLOG(kWarning, "[INODE] push {} on container {} ignored: seq {} <= "
           "copy's {} (push mode {:o}, copy mode {:o})", req.id_,
           container_id_, ent.seq_, it->second.seq_, ent.attr_.mode_,
           it->second.attr_.mode_);
    }
    return 0;
  }
  ent.home_ = it->second.home_;
  ent.lease_until_ms_ = it->second.lease_until_ms_;  // a push is no renewal
  it->second = ent;
  return 0;
}

clio::run::u64 Runtime::PeerDeadlineMs(clio::run::u32 c,
                                       clio::run::u64 limit_ms) {
  const clio::run::u64 now = SteadyMs();
  std::lock_guard<std::mutex> g(meta_mu_);
  auto it = silent_peers_.find(c);
  if (it != silent_peers_.end() &&
      now - it->second.last_ms_ > kSilenceForgetMs) {
    silent_peers_.erase(it);
    it = silent_peers_.end();
  }
  const clio::run::u64 since =
      it != silent_peers_.end() ? it->second.since_ms_ : now;
  return std::max(now + kSilentPeerTryMs, since + limit_ms);
}

void Runtime::NotePeerAnswer(clio::run::u32 c, clio::run::u64 asked_ms,
                             bool answered) {
  std::lock_guard<std::mutex> g(meta_mu_);
  if (answered) {
    silent_peers_.erase(c);
    return;
  }
  auto it = silent_peers_.emplace(c, PeerSilence{asked_ms, asked_ms}).first;
  it->second.last_ms_ = SteadyMs();
}

void Runtime::ParkAsk(clio::run::Future<clio::cte::core::TagXattrTask> &&f) {
  using Ask = clio::run::Future<clio::cte::core::TagXattrTask>;
  std::lock_guard<std::mutex> g(parked_mu_);
  auto &v = parked_asks_;
  v.erase(std::remove_if(v.begin(), v.end(),
                         [](const Ask &p) { return p.IsComplete(); }),
          v.end());
  v.push_back(std::move(f));
}

clio::run::TaskResume Runtime::AwaitPeer(std::function<bool()> done,
                                         clio::run::u32 c,
                                         clio::run::u64 until_ms) {
  CLIO_TASK_BODY_BEGIN
  // As in PushToHolders: poll at an eighth of the time waited so far.
  const auto t0 = std::chrono::steady_clock::now();
  while (!done() && SteadyMs() < until_ms &&
         clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
    const double waited_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    CLIO_CO_AWAIT(clio::run::yield(
        std::clamp(waited_us / 8.0, 25.0, 20000.0)));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::vector<clio::run::u32> Runtime::OtherContainers() {
  std::vector<clio::run::u32> out;
  for (clio::run::u32 c = 0; c < NumContainers(); ++c) {
    if (c != container_id_) out.push_back(c);
  }
  return out;
}

void Runtime::DropDeadContainers(std::vector<clio::run::u32> *peers) {
  std::lock_guard<std::mutex> g(meta_mu_);
  peers->erase(std::remove_if(peers->begin(), peers->end(),
                              [this](clio::run::u32 c) {
                                if (clio::cte::core::ContainerNodeAlive(
                                        pool_id_, c)) {
                                  return false;
                                }
                                // Back later, it gets the full wait again.
                                silent_peers_.erase(c);
                                return true;
                              }),
               peers->end());
}

bool Runtime::MayAskAgain(const std::vector<clio::run::u32> &silent,
                          clio::run::u64 limit_ms) {
  clio::run::u64 until = 0;
  for (clio::run::u32 c : silent) {
    until = std::max(until, PeerDeadlineMs(c, limit_ms));
  }
  return until > SteadyMs() + kSilentPeerTryMs;
}

clio::run::TaskResume Runtime::AskPeerRecords(
    clio::run::u64 packed, clio::run::u64 limit_ms,
    std::vector<clio::run::u32> *peers, std::string *rec,
    clio::run::u32 *from, bool *marked) {
  CLIO_TASK_BODY_BEGIN
  // All asked before any reply is awaited: one round trip, not one each.
  const clio::run::u64 t0 = SteadyMs();
  std::vector<clio::run::Future<clio::cte::core::TagXattrTask>> asked;
  std::vector<clio::run::u64> until;
  for (clio::run::u32 c : *peers) {
    until.push_back(PeerDeadlineMs(c, limit_ms));
    asked.push_back(cte_.AsyncTagGetXattr(
        FsUnpack(packed), kInodeKey,
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(c))));
  }
  const bool fail = PeerRecordFailArmed();
  std::vector<clio::run::u32> silent;
  for (size_t i = 0; i < asked.size(); ++i) {
    const clio::run::u32 c = (*peers)[i];
    CLIO_CO_AWAIT(AwaitPeer([&asked, i] { return asked[i].IsComplete(); }, c,
                            until[i]));
    if (!asked[i].IsComplete()) {
      ParkAsk(std::move(asked[i]));
      NotePeerAnswer(c, t0, false);
      silent.push_back(c);
      continue;
    }
    CLIO_CO_AWAIT(asked[i]);
    const bool answered = !fail && asked[i]->GetReturnCode() == 0;
    NotePeerAnswer(c, t0, answered);
    if (!answered) {
      silent.push_back(c);
      continue;
    }
    *marked = *marked || !asked[i]->keys_.empty();
    if (!asked[i]->found_) continue;
    const std::string theirs = asked[i]->value_.str();
    bool taken = false;
    MergeRecord(rec, theirs, packed == FsPack(FsRootId()), &taken);
    if (taken) *from = c;
  }
  peers->swap(silent);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::KeepLostRecord(clio::run::u64 packed,
                                              const std::string &own,
                                              const std::string &standin,
                                              clio::run::u32 from, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  Inode io, is;
  clio::run::u64 own_size = 0, size = 0;
  clio::run::u32 w = 0;
  if (!DecodeInodeRecord(own, &io, &own_size, &w, nullptr) ||
      !DecodeInodeRecord(standin, &is, &size, &w, nullptr)) {
    CLIO_CO_RETURN;
  }
  const std::string key = kLostInodeKey + std::to_string(io.term_) + "." +
                          std::to_string(io.push_seq_);
  auto p = cte_.AsyncTagSetXattr(FsUnpack(packed), key, own, 0,
                                 clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(p);
  rc = static_cast<int>(p->GetReturnCode());
  if (rc != 0) CLIO_CO_RETURN;
  HLOG(kError, "filesystem: inode {} was changed here as well, unknown to "
       "container {} which then stood in and whose record is used: size {} "
       "instead of {}, mode {:o} instead of {:o}. This home's record is kept "
       "under the key {} of tag {}", packed, from, size, own_size,
       is.mode_, io.mode_, key, packed);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FetchPeerRecord(clio::run::u64 packed,
                                               clio::run::u64 limit_ms,
                                               std::string *rec,
                                               clio::run::u32 *from,
                                               bool *marked, bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  rec->clear();
  std::vector<clio::run::u32> peers = OtherContainers();
  const clio::run::u64 t0 = SteadyMs();
  for (;;) {
    // One declared dead is not waited for: what it stored is on its
    // successor too, which is asked as well.
    DropDeadContainers(&peers);
    if (peers.empty()) break;
    CLIO_CO_AWAIT(AskPeerRecords(packed, limit_ms, &peers, rec, from,
                                 marked));
    DropDeadContainers(&peers);
    if (peers.empty()) break;
    if (!MayAskAgain(peers, limit_ms)) {
      ok = false;
      break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kPeerAskAgainUs));
  }
  const clio::run::u64 waited = SteadyMs() - t0;
  if (!ok) {
    HLOG(kError, "filesystem: inode {}: container {} ({} in all) is up but "
         "does not say whether it holds a newer record (waited {} ms)",
         packed, peers.front(), peers.size(), waited);
  } else if (waited >= 1000) {
    HLOG(kWarning, "filesystem: inode {}: waited {} ms for the other "
         "containers' records", packed, waited);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckCopyHolder(clio::run::u64 packed,
                                               std::string *rec,
                                               clio::run::u32 *from,
                                               bool *current) {
  CLIO_TASK_BODY_BEGIN
  *current = false;
  {
    const clio::run::u32 next = (InodeHome(packed) + 1) % NumContainers();
    if (next == container_id_ ||
        !clio::cte::core::ContainerNodeAlive(pool_id_, next)) {
      CLIO_CO_RETURN;
    }
    std::string theirs;
    bool found = false;
    int rc = 0;
    CLIO_CO_AWAIT(RecLoadAt(
        packed,
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(next)),
        &theirs, &found, rc));
    if (rc != 0 || !found) CLIO_CO_RETURN;
    // It may have come up only now, so it was not asked before.
    bool taken = false;
    MergeRecord(rec, theirs, packed == FsPack(FsRootId()), &taken);
    if (taken) *from = next;
    *current = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SettleRecord(
    clio::run::u64 packed, const std::string &theirs, clio::run::u32 from,
    bool marked, std::string *rec, bool *found, bool *taken, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  *taken = false;
  const bool home = InodeHome(packed) == container_id_;
  const std::string own = *found ? *rec : std::string();
  std::string merged = own;
  const bool changed =
      !theirs.empty() &&
      MergeRecord(&merged, theirs, packed == FsPack(FsRootId()), taken);
  // Not changed: this home took a stand-in's change over already and that one
  // does not know. Storing the record again puts it in place there too.
  if (!changed && !(home && marked && !own.empty())) CLIO_CO_RETURN;
  if (*taken && home && ChangedOnBothSides(own, theirs)) {
    // The stand-in lacked this home's last changes: it had been away (#1691),
    // or this home went on alone behind a broken link (#1704).
    CLIO_CO_AWAIT(KeepLostRecord(packed, own, theirs, from, rc));
  }
  if (rc == 0) CLIO_CO_AWAIT(StoreInodeRec(packed, merged, rc));
  if (rc != 0) {
    rc = EIO;  // not kept here: serve nothing rather than the older record
    CLIO_CO_RETURN;
  }
  if (changed) {
    HLOG(kWarning, "filesystem: inode {} took the newer {} that container {} "
         "holds", packed, *taken ? "record" : "link count", from);
  }
  *rec = merged;
  *found = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::BeginTerm(clio::run::u64 packed, bool own_term,
                        clio::run::u64 term, Inode *fi) {
  if (InodeHome(packed) == container_id_ || own_term) return;
  fi->term_ = term + 1;
  fi->term_seq_ = fi->push_seq_;
}

clio::run::TaskResume Runtime::LoadNewestRecord(clio::run::u64 packed,
                                                bool change, std::string *rec,
                                                bool *found, bool *verified,
                                                bool *own_term, int &rc) {
  CLIO_TASK_BODY_BEGIN
  *verified = true;
  const int before = MissingRecordErrno(0);
  auto *ipc = CLIO_IPC;
  const clio::run::u64 epoch = ipc->GetMembershipEpoch();
  *own_term = false;
  bool standin = false;
  CLIO_CO_AWAIT(RecLoadAt(packed, clio::run::PoolQuery::Local(), rec, found, rc,
                          &standin));
  if (rc != 0) {
    rc = EIO;
    CLIO_CO_RETURN;
  }
  {
    // Not by the mark alone: a record that only took over a link count is
    // still the other container's.
    Inode ino;
    clio::run::u64 size = 0;
    clio::run::u32 writer = kNoRecWriter;
    *own_term = standin && *found &&
                DecodeInodeRecord(*rec, &ino, &size, &writer, nullptr) &&
                writer == container_id_;
  }
  // An inode this container evicted cleanly in this membership epoch: no
  // other container served it since.
  if (NumContainers() <= 1 || OrdinaryInodeReload(packed)) CLIO_CO_RETURN;
  const bool root = packed == FsPack(FsRootId());
  if (root && !*found && !create_done_.load()) {
    // Other nodes may not have this pool yet: asked once Create is done.
    rc = EHOSTDOWN;
    CLIO_CO_RETURN;
  }
  // While this node was down (or cut off) another served the inode and
  // stored every record it wrote -- creates included -- in ITS core:
  // replication copies tag xattrs to successors but never hands them back.
  // Left there, a file created during the outage vanishes once this
  // container serves again, and a change made there is undone; a link made
  // there is lost from the count, and removing the other name then empties
  // the file. Which container it was is not known here (with two nodes down
  // it is not the first one after the home), so all of them are asked.
  {
    std::string theirs;
    clio::run::u32 from = 0;
    bool ok = true, marked = false, taken = false;
    // "/" is read from what this container has when others are silent: a
    // mount must not depend on every node having started. Only until they
    // answer (kUnverified), and never as the base of a change.
    // Nor is "/" created anew before all of them said they have none.
    const bool root_read = root && !change && *found;
    // One that is missing is looked for again, so each try can be short.
    const clio::run::u64 limit_ms =
        root_read || (root && !*found) ? kRootRecordWaitMs : kPeerAnswerWaitMs;
    if (root && !*found) CLIO_CO_AWAIT(HoldRootForTest("ask"));
    CLIO_CO_AWAIT(FetchPeerRecord(packed, limit_ms, &theirs, &from, &marked,
                                  ok));
    if (root && !*found) CLIO_CO_AWAIT(HoldRootForTest("answer"));
    if (!ok && root_read) {
      *verified = false;
    } else if (!ok) {
      // A missing "/" is looked for again (CheckVolumeFlags); EIO would have
      // the volume refused until this container is restarted.
      rc = root && !*found ? EHOSTDOWN : EIO;
      CLIO_CO_RETURN;
    }
    // The home of "/" always had its record, unless the volume is new: it lost
    // its store even if it does not know (#1745). A node that was down at any
    // time since the epoch was read may not have been asked, even if it is
    // back.
    const bool lost = came_back_empty_.load() ||
                      (root && InodeHome(packed) == container_id_);
    const bool some_down =
        !AllNodesUp() || epoch != ipc->GetMembershipEpoch();
    if (!theirs.empty() && !*found &&
        ((lost && some_down) || MissingRecordErrno(before) != ENOENT)) {
      // This store may have been lost, and a node is down. What another node
      // has from an earlier outage may be older than what the one that is
      // down has, and must not be served or changed as if it were the newest.
      bool current = false;
      CLIO_CO_AWAIT(CheckCopyHolder(packed, &theirs, &from, &current));
      if (!current) {
        rc = EHOSTDOWN;
        CLIO_CO_RETURN;
      }
    }
    CLIO_CO_AWAIT(SettleRecord(packed, theirs, from, marked, rec, found, &taken,
                               rc));
    *own_term = *own_term && !taken;
    // The other copy stays: it is the replication chimod's copy for the
    // next outage.
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::TestPeerLossShift() {
  static const char *const path = std::getenv("CLIO_TEST_PEER_LOSS_FILE");
  if (path == nullptr || *path == '\0') return 0;
  static std::atomic<clio::run::u64> looks{0}, checked_ms{0};
  static std::atomic<bool> armed{false};
  const clio::run::u64 now = SteadyMs();
  if (now - checked_ms.load(std::memory_order_relaxed) > 100) {
    checked_ms.store(now, std::memory_order_relaxed);
    armed.store(std::ifstream(path).is_open(), std::memory_order_relaxed);
  }
  // What was added stays when the hook is disarmed: a stamp never goes back.
  if (armed.load(std::memory_order_relaxed)) {
    looks.fetch_add(1, std::memory_order_relaxed);
  }
  return looks.load(std::memory_order_relaxed) / kTestPeerLossEvery;
}

bool Runtime::StaleStandInLocked(clio::run::u64 packed,
                                 const InodeState &fi) {
  if (fi.peer_loss_ == kUnverified) return true;
  return InodeHome(packed) != container_id_ &&
         fi.peer_loss_ != PeerLossStamp();
}

clio::run::TaskResume Runtime::RefreshStandInInode(clio::run::u64 packed,
                                                   bool change, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  const clio::run::u64 loss = PeerLossStamp();
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = inodes_.find(packed);
    if (it == inodes_.end() || !StaleStandInLocked(packed, *it->second)) {
      CLIO_CO_RETURN;
    }
    const InodeState &fi = *it->second;
    if (it->second.use_count() == 1 && fi.open_count_ == 0 && !fi.dirty_ &&
        inode_dirty_.count(packed) == 0 && inode_storing_.count(packed) == 0) {
      KeepLeases(&left_inode_leases_, packed, fi.holder_lease_ms_);
      inodes_.erase(it);  // the caller loads it again
      CLIO_CO_RETURN;
    }
  }
  // Open here (a handle of the earlier outage) or in use: it stays, and
  // takes over what the home changed since.
  std::string rec;
  bool found = false, verified = true, own_term = false;
  CLIO_CO_AWAIT(LoadNewestRecord(packed, change, &rec, &found, &verified,
                                 &own_term, rc));
  if (rc != 0) CLIO_CO_RETURN;
  Inode now;
  clio::run::u64 size = 0;
  clio::run::u32 writer = kNoRecWriter;
  bool fresh = false, unwritten = false;
  std::shared_ptr<InodeState> held;
  const bool read =
      found && DecodeInodeRecord(rec, &now, &size, &writer, &fresh);
  bool newer = read;
  now.tag_id_ = FsUnpack(packed);  // not in the record
  for (;;) {
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      auto it = inodes_.find(packed);
      if (it == inodes_.end() || !StaleStandInLocked(packed, *it->second)) {
        CLIO_CO_RETURN;  // another task did it
      }
      held = it->second;
      if (held->size_changes_ == 0) {
        newer = newer && NewerThanResident(now, *held);
        unwritten = held->dirty_ || inode_dirty_.count(packed) != 0;
        held->size_replacing_ = newer;
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kInodeTurnPollUs));  // see HoldSize
  }
  if (newer) {
    // Before the attributes: until then the inode still counts as stale, so
    // nobody is answered with the old size. Changes made here that no record
    // holds yet may have made the file longer: never cut those off.
    const bool foreign = IsForeignRecord(packed, rec, writer);
    CLIO_CO_AWAIT(
        ReconcileStreamSize(now, size, foreign && !unwritten, fresh, rc));
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      held->size_replacing_ = false;
    }
    if (rc != 0) CLIO_CO_RETURN;  // still stale: the next use tries again
    if (foreign) NoteReconciled(packed, rec);
  }
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = inodes_.find(packed);
    if (it == inodes_.end() || !StaleStandInLocked(packed, *it->second)) {
      CLIO_CO_RETURN;
    }
    InodeState &fi = *it->second;
    const bool listed = fi.orphan_;
    if (newer && NewerThanResident(now, fi)) TakeNewerAttrsLocked(now, &fi);
    // Unless a change made here is stored only later: its term is newer.
    if (read && !(fi.term_ > now.term_ && TermUsed(fi))) {
      BeginTerm(packed, own_term, now.term_, &fi);
    }
    if (read && MergeLinks(&fi, now)) {
      fi.holders_unknown_ = true;
      LogInode(fi);  // a store under way may still write the old count
    }
    if (listed != fi.orphan_) {
      std::lock_guard<std::mutex> lk(purge_mu_);
      orphans_dirty_ = true;
    }
    fi.peer_loss_ = verified ? loss : kUnverified;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HoldSize(std::shared_ptr<InodeState> fi,
                                        std::shared_ptr<InodeState> *hold) {
  CLIO_TASK_BODY_BEGIN
  for (;;) {
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (!fi->size_replacing_) {
        fi->size_changes_++;
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kInodeTurnPollUs));
  }
  // Released on every way out, the coroutine's destruction included.
  hold->reset(fi.get(), [this, fi](InodeState *s) {
    std::lock_guard<std::mutex> g(meta_mu_);
    s->size_changes_--;
  });
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::TakeNewerAttrsLocked(const Inode &now, InodeState *fi) {
  if (!LinksComparable(*fi, now)) {
    // Else MergeLinks says. The count comes with what it is made of.
    fi->nlink_ = now.nlink_;
    fi->orphan_ = now.orphan_;
    fi->links_ = now.links_;
    fi->links_from_ =
        now.links_from_ == kLinksUncounted ? now.ctime_ : now.links_from_;
  }
  fi->mode_ = now.mode_;
  fi->uid_ = now.uid_;
  fi->gid_ = now.gid_;
  fi->atime_ = std::max(fi->atime_, now.atime_);
  // Not the later of the two: utimens can set it back. A write made here that
  // no record holds yet is later than anything in `now`.
  if (fi->mtime_ != now.mtime_) {
    const clio::run::u64 at = clio::cte::core::GetWallTimeNs();
    fi->mark_.Init(at);
    fi->mark_.Note(0, at);  // written elsewhere
  }
  fi->mtime_ = fi->dirty_ ? std::max(fi->mtime_, now.mtime_) : now.mtime_;
  fi->ctime_ = now.ctime_;
  fi->has_xattr_ = fi->has_xattr_ || now.has_xattr_;
  fi->term_ = now.term_;
  fi->term_seq_ = now.term_seq_;
  fi->push_seq_ = std::max(fi->push_seq_, now.push_seq_);
  // Copies registered with the home meanwhile: the next change tells all.
  fi->holders_unknown_ = true;
}

clio::run::TaskResume Runtime::ReconcileLoadedInode(
    clio::run::u64 packed, std::shared_ptr<InodeState> fi,
    const std::string &rec, clio::run::u64 size, clio::run::u32 writer,
    bool fresh, int &rc) {
  CLIO_TASK_BODY_BEGIN
  // Containers caching its attrs registered with an earlier incarnation of
  // this home: the next change goes to every container. A record written at
  // create (fresh) was never cached anywhere and has no stream to reconcile.
  fi->holders_unknown_ = NumContainers() > 1 && !fresh;
  const bool foreign = IsForeignRecord(packed, rec, writer);
  CLIO_CO_AWAIT(ReconcileStreamSize(*fi, size, foreign, fresh, rc));
  if (rc == 0 && foreign) NoteReconciled(packed, rec);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::IsForeignRecord(clio::run::u64 packed, const std::string &rec,
                              clio::run::u32 writer) {
  // A record another container wrote is reconciled with this container's
  // stream ONCE (kSet). A later reload of the same record (a rejoin notice
  // drops clean inodes) must not set the size again: appends merged here
  // since then would be cut off (clio_fs_suite truncate_during_failover).
  if (writer == kNoRecWriter || writer == container_id_) return false;
  std::lock_guard<std::mutex> lk(meta_mu_);
  auto it = reconciled_recs_.find(packed);
  return it == reconciled_recs_.end() ||
         it->second != std::hash<std::string>{}(rec);
}

void Runtime::NoteReconciled(clio::run::u64 packed, const std::string &rec) {
  std::lock_guard<std::mutex> lk(meta_mu_);
  reconciled_recs_[packed] = std::hash<std::string>{}(rec);
}

clio::run::TaskResume Runtime::ReconcileStreamSize(const Inode &ino,
                                                   clio::run::u64 size,
                                                   bool served_elsewhere,
                                                   bool fresh, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  if (served_elsewhere) {
    const double hold_us = ReconcileDelayUs();
    if (hold_us > 0.0) CLIO_CO_AWAIT(clio::run::yield(hold_us));
  }
  const clio::cte::core::TagId tag = ino.tag_id_;
  if (ino.type_ == kFsTypeFile && !fresh) {
    // Another container stored the latest record: it served the inode while
    // this one was away (a failover), so this container's stream state is
    // older than the record -- a truncate there must not be undone by the
    // larger size this stream still remembers. The record is never behind a
    // size a stand-in acknowledged or an fsync covered, so it is the size.
    // Otherwise the record is a floor: this container's stream may hold sizes
    // from after the record was written (kMax never lowers a size the stream
    // already has) -- unless the node rebooted since: then those may be newer
    // than the data, and the record is the size again (#1690).
    const auto op = served_elsewhere ? clio::cte::stream::StreamSizeOp::kSet
                                     : clio::cte::stream::StreamSizeOp::kMax;
    if (stream_hold_) {
      // The stream is co-located (this container is the inode's home, so it
      // homes the stream too). Reconciling in-process also releases the
      // stream if it was restored and held since the restart.
      auto &stream = static_cast<clio::cte::stream::Runtime &>(*stream_hold_);
      stream.ReconcileRestored(tag, op, size, /*in_wal=*/true);
    } else if (size != 0 || served_elsewhere) {
      clio::run::u32 src = 0;
      CLIO_CO_AWAIT(FileSizeOp(tag, op, size, nullptr, nullptr, &src));
      if (src != 0) rc = EIO;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::EnsureInode(clio::run::u64 packed, int *err,
                                           bool change,
                                           std::shared_ptr<InodeState> *held) {
  CLIO_TASK_BODY_BEGIN
  if (err != nullptr) *err = 0;
  std::shared_ptr<InodeState> unused;
  if (held == nullptr) held = &unused;
  held->reset();
  if (packed == 0 || InodeOwner(packed) != container_id_ || IsDying(packed)) {
    *held = FindInode(packed);  // not loaded, but it may still be here
    CLIO_CO_RETURN;
  }
  bool stale = false;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = inodes_.find(packed);
    if (it != inodes_.end()) {
      stale = StaleStandInLocked(packed, *it->second);
      it->second->last_use_ms_ = SteadyMs();  // the home cache's LRU
      if (!stale) {
        *held = it->second;
        CLIO_CO_RETURN;
      }
    }
  }
  // One task at a time refreshes or loads an inode. A second one could count
  // the record's size as taken over while the first has yet to apply it, and
  // have a write acknowledged that the first then cuts off again. Not for
  // "/": it has no size, and a read of it must not wait behind a change that
  // waits for silent nodes.
  int lrc = 0;
  std::shared_ptr<std::atomic<int>> turn;
  if (packed != FsPack(FsRootId())) {
    CLIO_CO_AWAIT(TakeInodeTurn(packed, &turn, held, lrc));
    if (turn == nullptr) {
      if (err != nullptr) *err = lrc;
      CLIO_CO_RETURN;
    }
  }
  CLIO_CO_AWAIT(LoadOrRefreshInode(packed, &lrc, change, held));
  if (turn != nullptr) {
    std::lock_guard<std::mutex> g(meta_mu_);
    inode_turns_.erase(packed);
    turn->store(lrc);
  }
  if (err != nullptr) *err = lrc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TakeInodeTurn(
    clio::run::u64 packed, std::shared_ptr<std::atomic<int>> *turn,
    std::shared_ptr<InodeState> *held, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  while (true) {
    std::shared_ptr<std::atomic<int>> other;
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      auto it = inodes_.find(packed);
      if (it != inodes_.end() && !StaleStandInLocked(packed, *it->second)) {
        *held = it->second;
        CLIO_CO_RETURN;  // another task loaded it meanwhile
      }
      auto [tit, mine] = inode_turns_.try_emplace(packed);
      if (mine) {
        tit->second = std::make_shared<std::atomic<int>>(kInodeTurnBusy);
        *turn = tit->second;
        CLIO_CO_RETURN;
      }
      other = tit->second;
    }
    while (other->load() == kInodeTurnBusy) {
      CLIO_CO_AWAIT(clio::run::yield(kInodeTurnPollUs));
    }
    // It failed: so would this one, after waiting for the same nodes again.
    rc = other->load();
    if (rc != 0) CLIO_CO_RETURN;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadOrRefreshInode(
    clio::run::u64 packed, int *err, bool change,
    std::shared_ptr<InodeState> *held) {
  CLIO_TASK_BODY_BEGIN
  bool stale = false;
  {
    // Again, now that no other task is loading it.
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = inodes_.find(packed);
    if (it != inodes_.end()) {
      stale = StaleStandInLocked(packed, *it->second);
      if (!stale) {
        *held = it->second;
        CLIO_CO_RETURN;
      }
    }
  }
  if (stale) {
    // Served here in an earlier outage: its home may have changed it since.
    int rrc = 0;
    CLIO_CO_AWAIT(RefreshStandInInode(packed, change, rrc));
    if (rrc != 0 && err != nullptr) *err = rrc;
    if (rrc != 0) CLIO_CO_RETURN;
    *held = FindInode(packed);
    if (*held != nullptr) CLIO_CO_RETURN;
  }
  {
    bool ready = false;
    CLIO_CO_AWAIT(AwaitCteReady(ready));
    if (!ready) {
      if (err != nullptr) *err = EIO;  // not looked for: not "no such inode"
      CLIO_CO_RETURN;
    }
  }
  const clio::cte::core::TagId tag = FsUnpack(packed);
  // From before the read: a peer lost during it makes the copy stale.
  const clio::run::u64 loss = PeerLossStamp();
  std::string rec;
  bool found = false, verified = true, own_term = false;
  const int before = MissingRecordErrno(0);
  {
    int lrc = 0;
    CLIO_CO_AWAIT(LoadNewestRecord(packed, change, &rec, &found, &verified,
                                   &own_term, lrc));
    if (lrc != 0) {
      if (err != nullptr) *err = lrc;
      CLIO_CO_RETURN;
    }
  }
  if (!found) {
    const int missing = MissingRecordErrno(before);
    if (missing != ENOENT) {
      // This store may have been lost: neither "no such inode" nor a new "/".
      if (err != nullptr) *err = missing;
      CLIO_CO_RETURN;
    }
    if (packed == FsPack(FsRootId()) && InodeHome(packed) == container_id_) {
      // "/" exists by definition: its home creates its record on first use,
      // and with it the volume's flags.
      int mrc = 0;
      CLIO_CO_AWAIT(MakeRootRecord(mrc));
      if (mrc != 0 && err != nullptr) *err = mrc;
      if (mrc == 0) *held = FindInode(packed);
      CLIO_CO_RETURN;
    }
    // Serving a dead home's inode: its record is in that node's CTE, not
    // here (#1263). Not "no such file", which would let a create replace it.
    if (NumContainers() > 1 && InodeHome(packed) != container_id_ &&
        err != nullptr) {
      *err = EIO;
    }
    CLIO_CO_RETURN;
  }
  TraceInodeRec("load", packed, rec, container_id_);
  auto fi = std::make_shared<InodeState>();
  clio::run::u64 size = 0;
  clio::run::u32 writer = kNoRecWriter;
  bool fresh = false;
  if (!DecodeInodeRecord(rec, fi.get(), &size, &writer, &fresh)) {
    FsDec md(rec.data(), rec.size());
    clio::run::u32 magic = 0;
    if (md.U32(&magic) && magic == kOldInodeRecMagic) {
      HLOG(kError, "filesystem: inode {} was written by an older clio-fs "
           "(record format CFI1); this volume must be recreated", packed);
    } else {
      HLOG(kError, "filesystem: inode record {} unreadable", packed);
    }
    if (err != nullptr) *err = EIO;
    CLIO_CO_RETURN;
  }
  // A record of an earlier build: its link changes are counted from here.
  if (fi->links_from_ == kLinksUncounted) fi->links_from_ = fi->ctime_;
  fi->tag_id_ = tag;
  BeginTerm(packed, own_term, fi->term_, fi.get());
  // Truncates before this load are not known here: a fenced raise from a
  // writer of the record's era is checked against the stored pages.
  fi->shrink_gen_ = fresh ? 0 : UnknownShrinkGen();
  {
    int src = 0;
    CLIO_CO_AWAIT(
        ReconcileLoadedInode(packed, fi, rec, size, writer, fresh, src));
    if (src != 0) {
      if (err != nullptr) *err = src;  // not with a size that may be wrong
      CLIO_CO_RETURN;
    }
  }
  std::lock_guard<std::mutex> lk(meta_mu_);
  // Dropped while the record was being read: it stays gone (#1150).
  if (dying_.count(packed) != 0) CLIO_CO_RETURN;
  ApplyInodeMarkLocked(packed, fi.get());
  fi->last_use_ms_ = SteadyMs();
  fi->peer_loss_ = verified ? loss : kUnverified;
  TakeLeases(&left_inode_leases_, packed, &fi->holder_lease_ms_);
  // A racing loader may have won: keep its copy.
  *held = inodes_.emplace(packed, fi).first->second;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MaterializeRoot(int &rc) {
  CLIO_TASK_BODY_BEGIN
  Inode root;
  root.tag_id_ = FsRootId();
  root.type_ = kFsTypeDir;
  root.volume_flags_ = case_insensitive_ ? kVolumeCaseInsensitive : 0u;
  root.fold_version_ = case_insensitive_ ? kFsFoldTableVersion : 0u;
  CLIO_CO_AWAIT(CreateInodeRecord(root, rc));
  if (rc == 0) {
    HLOG(kInfo, "filesystem: new volume, names compared case-{}",
         case_insensitive_ ? "insensitively" : "sensitively");
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckVolumeFlags(bool &ok, bool &later) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  later = false;
  const clio::run::u64 root = FsPack(FsRootId());
  if (InodeHome(root) != container_id_) CLIO_CO_RETURN;
  int err = 0;
  std::shared_ptr<InodeState> fi;
  CLIO_CO_AWAIT(EnsureInode(root, &err, /*change=*/false, &fi));
  if (fi == nullptr && err == EHOSTDOWN) {
    later = true;
    CLIO_CO_RETURN;
  }
  if (fi == nullptr) {
    // Unreadable (it says why): a volume that cannot be checked is not
    // served, since its names may be keyed differently.
    ok = false;
    CLIO_CO_RETURN;
  }
  bool ci = false;
  clio::run::u32 fold = 0;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    ci = (fi->volume_flags_ & kVolumeCaseInsensitive) != 0;
    fold = fi->fold_version_;
  }
  if (ci != case_insensitive_) {
    HLOG(kError, "filesystem: this volume was created case-{} but the "
         "configuration says case_insensitive: {}; a volume keeps the "
         "setting it was created with (recreate it to change it)",
         ci ? "insensitive" : "sensitive",
         case_insensitive_ ? "true" : "false");
    ok = false;
  } else if (ci && fold != kFsFoldTableVersion) {
    HLOG(kError, "filesystem: this volume folds names with Unicode table "
         "{} but this build has {}; its names would be keyed "
         "differently", fold, kFsFoldTableVersion);
    ok = false;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
