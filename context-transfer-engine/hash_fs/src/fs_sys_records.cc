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
 * A container's system records: which inode ids it has reserved, and the
 * inodes unlinked while open.
 *
 * The id reservation is a key of LocalSysTag(), a tag with a fixed id whose
 * keys live on this container's own CTE container, so a restart needs no
 * other node to hand out ids. The ids of the two named tags clio-fs uses
 * (kSysTagName, kXattrTagName) are kept there as well: finding them by name
 * needs the node the name hashes to, and it may be down (#1595).
 */
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>

#include "clio_ctp/util/logging.h"

namespace clio::cte::hash_fs {

namespace {
/** Named tag of clio-fs's own records (orphan lists; older id records). */
constexpr const char *kSysTagName = "_clio_hfs_sys";
/** Named tag of the files' extended attributes. */
constexpr const char *kXattrTagName = "_clio_hfs_xattr_store";
/** Keys of LocalSysTag() holding the two tags' ids. */
constexpr const char *kSysTagKey = "~tag.sys";
constexpr const char *kXattrTagKey = "~tag.xattr";
/** A failed lookup is repeated no sooner than this (ms). */
constexpr clio::run::u64 kSysRetryMs = 1000;
/** Refusals and failures are logged at most this often (ms). */
constexpr clio::run::u64 kSysLogMs = 5000;

/** Key holding container `c`'s id reservation. */
std::string IdsKey(clio::run::u32 c) { return "~ids." + std::to_string(c); }
/** Key saying that container `c` lost its store once (CheckEmptied). With its
 *  number: the next node gets a copy, and must not take it for its own. */
std::string EmptiedKey(clio::run::u32 c) {
  return "~emptied." + std::to_string(c);
}
/** Blob that held the id reservation before it moved to IdsKey (read only,
 *  so a reservation stored by an earlier build is still honoured). */
std::string IdsBlob(clio::run::u32 c) { return "ids." + std::to_string(c); }
/** Blob holding container `c`'s orphan list. */
std::string OrphansBlob(clio::run::u32 c) {
  return "orphans." + std::to_string(c);
}
/** Context for a clio-fs system record (non-volatile tier when possible). */
clio::cte::core::Context SysCtx(bool volatile_only) {
  clio::cte::core::Context ctx;
  ctx.op_flags_ |= clio::cte::core::Context::kMetaBlob;
  ctx.min_persistence_level_ = volatile_only ? 0 : 1;
  return ctx;
}

/**
 * Test hook: the first CLIO_TEST_FAIL_LOCAL_SYS_READS reads of a key of this
 * container's records fail, as with an I/O error.
 * @return true when this read is to fail
 */
bool FailLocalReadForTest() {
  static std::atomic<int> left{[] {
    const char *e = std::getenv("CLIO_TEST_FAIL_LOCAL_SYS_READS");
    return e != nullptr ? std::atoi(e) : 0;
  }()};
  return left.load() > 0 && left.fetch_sub(1) > 0;
}
}  // namespace

clio::cte::core::TagId Runtime::LocalSysTag() {
  return clio::cte::core::TagId(
      kFsIdFlag | kFsIdMinterFlag | (kFsIdMinterMask << kFsIdMinterShift) |
          kFsHomeMask,
      0xFFFFFFFFu);
}

clio::cte::core::TagId Runtime::SysTagId(const clio::cte::core::TagId *tag) {
  std::lock_guard<std::mutex> g(sys_mu_);
  return *tag;
}

void Runtime::RaiseReserved(clio::run::u32 hi) {
  // Everything reserved before the restart may be in use: start past it.
  std::lock_guard<std::mutex> g(meta_mu_);
  next_minor_ = std::max(next_minor_, std::max<clio::run::u32>(hi, 1));
  minted_hi_ = std::max(minted_hi_, next_minor_);
}

clio::run::TaskResume Runtime::ReadLocalKey(clio::cte::core::TagId tag,
                                            std::string key, std::string *value,
                                            int *rc) {
  CLIO_TASK_BODY_BEGIN
  value->clear();
  {
    auto x = cte_.AsyncTagGetXattr(tag, key, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(x);
    if (x->GetReturnCode() != 0 || FailLocalReadForTest()) {
      HLOG(kError, "filesystem: reading the system record {} failed (rc {})",
           key, x->GetReturnCode());
      *rc = EIO;
    } else if (x->found_) {
      *value = x->value_.str();
      *rc = 0;
    } else {
      *rc = ENOENT;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadLocalSysTags() {
  CLIO_TASK_BODY_BEGIN
  if (IgnoreLocalSysForTest()) {
    local_read_.store(true);
    CLIO_CO_RETURN;
  }
  {
    std::string rec;
    int rc = 0;
    clio::cte::core::TagId *const tags[] = {&sys_tag_id_, &xattr_tag_id_};
    const char *const keys[] = {kSysTagKey, kXattrTagKey};
    const char *const names[] = {kSysTagName, kXattrTagName};
    // Anything but a value or "no such key" leaves local_read_ false, and
    // ResolveSysTags reads again: going on without the record could repeat
    // ids or replace a tag's id.
    for (int i = 0; i < 2; ++i) {
      CLIO_CO_AWAIT(ReadLocalKey(LocalSysTag(), keys[i], &rec, &rc));
      FsDec d(rec.data(), rec.size());
      clio::run::u64 id = 0;
      if (rc == ENOENT) continue;
      if (rc != 0 || !d.U64(&id)) CLIO_CO_RETURN;
      NoteSysTagId(names[i], FsUnpack(id));
      std::lock_guard<std::mutex> g(sys_mu_);
      *tags[i] = FsUnpack(id);
    }
    CLIO_CO_AWAIT(
        ReadLocalKey(LocalSysTag(), EmptiedKey(container_id_), &rec, &rc));
    if (rc != 0 && rc != ENOENT) CLIO_CO_RETURN;
    if (rc == 0) came_back_empty_.store(true);
    if (!local_read_.load()) CLIO_CO_AWAIT(LoadMadeEmpty());
    CLIO_CO_AWAIT(
        ReadLocalKey(LocalSysTag(), IdsKey(container_id_), &rec, &rc));
    FsDec d(rec.data(), rec.size());
    clio::run::u32 hi = 0;
    const bool found = rc != ENOENT;
    if (found && (rc != 0 || !d.U32(&hi))) CLIO_CO_RETURN;
    if (found) RaiseReserved(hi);
    local_ids_found_.store(found);
    local_read_.store(true);
    // Under the named tag too: an older build that ran in between wrote only
    // there. Without that tag's id LookUpSysTag has to find it first.
    const clio::cte::core::TagId sys = SysTagId(&sys_tag_id_);
    if (!found || sys.IsNull()) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(ReadLocalKey(sys, IdsKey(container_id_), &rec, &rc));
    FsDec sd(rec.data(), rec.size());
    if (rc == ENOENT) {
      ids_loaded_.store(true);
    } else if (rc == 0 && sd.U32(&hi)) {
      RaiseReserved(hi);
      ids_loaded_.store(true);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckEmptied(clio::cte::core::TagId sys,
                                            bool *had, bool *all) {
  CLIO_TASK_BODY_BEGIN
  *had = false;
  *all = false;
  bool known = false;  // another node has this one's volume version
  {
    // Both records: a node that never created anything has no reservation
    // (#1745). Its version is only a sign if this store does not have it: on
    // a first start this container may have written it a moment ago.
    bool own = false, read = false;
    CLIO_CO_AWAIT(HasOwnVersion(sys, &own, &read));
    if (!own && !read) CLIO_CO_RETURN;  // not all: it is tried again
    std::vector<clio::run::Future<clio::cte::core::TagXattrTask>> ids, vers;
    const clio::run::u32 n = NumContainers();
    const std::string ids_key = IdsKey(container_id_);
    const std::string ver_key = VolumeKey(container_id_);
    const std::string seen_key = SeenKey(container_id_);
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c == container_id_ ||
          !clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
        continue;
      }
      const auto where = clio::run::PoolQuery::DirectId(
          static_cast<clio::run::ContainerId>(c));
      ids.push_back(cte_.AsyncTagGetXattr(LocalSysTag(), ids_key, where));
      if (own || IgnorePeerSysForTest()) continue;
      vers.push_back(cte_.AsyncTagGetXattr(LocalSysTag(), seen_key, where));
      vers.push_back(cte_.AsyncTagGetXattr(LocalSysTag(), ver_key, where));
      // Earlier builds kept it under the named tag only.
      vers.push_back(cte_.AsyncTagGetXattr(sys, ver_key, where));
    }
    bool answered = ids.size() + 1 >= n;
    for (auto &x : ids) {
      CLIO_CO_AWAIT(x);
      answered = answered && x->GetReturnCode() == 0;
      if (x->GetReturnCode() != 0 || !x->found_) continue;
      const std::string rec = x->value_.str();
      FsDec d(rec.data(), rec.size());
      clio::run::u32 hi = 0;
      if (!d.U32(&hi)) continue;
      RaiseReserved(hi);
      *had = true;
    }
    for (auto &x : vers) {
      CLIO_CO_AWAIT(x);
      answered = answered && x->GetReturnCode() == 0;
      known = known || (x->GetReturnCode() == 0 && x->found_ != 0);
    }
    *all = answered;
  }
  if ((*had || known) && !came_back_empty_.load() &&
      !IgnoreEmptiedForTest()) {
    CLIO_CO_AWAIT(MarkEmptied());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MarkEmptied() {
  CLIO_TASK_BODY_BEGIN
  came_back_empty_.store(true);
  {
    const std::string key = EmptiedKey(container_id_), mark = "1";
    auto p = cte_.AsyncTagSetXattr(LocalSysTag(), key, mark, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() != 0) {
      NoteSysFailure("a place for the note that this node lost its store",
                     static_cast<int>(p->GetReturnCode()));
    }
  }
  HLOG(kError, "filesystem: container {} came back with an empty store, but "
       "was part of this volume before. The copies it held of other nodes' "
       "data are gone and are only made again as that data is written: until "
       "then, losing another node can lose data (#1606). Of its own data, "
       "what no other node has a copy of is lost: once all nodes are up, such "
       "files give \"No such file\"; remove their names and restore them "
       "from elsewhere{}",
       container_id_,
       is_restart_ ? "" : ". It was started with --fresh, so its own data is "
                          "not fetched back from its copies either; start it "
                          "without --fresh");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadSharedReservation(
    clio::cte::core::TagId sys, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  bool found = false;
  if (!local_ids_found_.load()) {
    bool all = false;
    CLIO_CO_AWAIT(CheckEmptied(sys, &found, &all));
    VersionRead own = VersionRead::kNone;
    if (!found && !own_version_found_.load()) {
      CLIO_CO_AWAIT(ReadOwnVersion(sys, &own));  // an earlier build's record
    }
    if (!found && !own_version_found_.load()) {
      // No record of this node anywhere: it is new here, or it lost its store
      // and the node with the copy of its reservation is down. Taking the
      // second for the first would repeat ids and call files missing that
      // still have a copy (#1745).
      if (!all || own == VersionRead::kFailed) CLIO_CO_RETURN;
      if (peers_know_volume_.load() && !came_back_empty_.load()) {
        HLOG(kWarning, "filesystem: container {} has an empty store, but the "
             "volume exists. If this is not its first start, it lost its "
             "disk, and what no other node has a copy of is lost: such files "
             "give \"No such file\"; remove their names and restore them "
             "from elsewhere", container_id_);
      }
    }
  }
  {
    std::string rec;
    int rc = 0;
    CLIO_CO_AWAIT(ReadLocalKey(sys, IdsKey(container_id_), &rec, &rc));
    if (rc != 0 && rc != ENOENT) CLIO_CO_RETURN;
    clio::run::u32 hi = 0;
    FsDec d(rec.data(), rec.size());
    if (rc == 0) {
      if (!d.U32(&hi)) CLIO_CO_RETURN;
      RaiseReserved(hi);
      found = true;
    }
    if (found) {
      *ok = true;  // newer than any blob: no need for the blob's owner
      CLIO_CO_RETURN;
    }
    // A reservation an earlier build stored as a blob. Only "no such blob"
    // means there is none: taking a lost node for that would repeat ids.
    auto sz = cte_.AsyncGetBlobSize(sys, IdsBlob(container_id_));
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() != 0 &&
        sz->GetReturnCode() != kCteBlobNotFoundRc) {
      CLIO_CO_RETURN;
    }
    if (sz->GetReturnCode() == 0 && sz->size_ >= 4) {
      rec.assign(sz->size_, '\0');
      auto g = cte_.AsyncGetBlob(sys, IdsBlob(container_id_), 0, rec.size(),
                                 0u, rec.data());
      CLIO_CO_AWAIT(g);
      FsDec bd(rec.data(), rec.size());
      if (g->GetReturnCode() != 0 || !bd.U32(&hi)) CLIO_CO_RETURN;
      RaiseReserved(hi);
    }
    *ok = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LearnTagId(const char *name,
                                          const char *key,
                                          clio::cte::core::TagId *id,
                                          bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *id = clio::cte::core::TagId::GetNull();
  *ok = false;
  {
    bool all = true;
    const clio::run::u32 n = NumContainers();
    std::vector<clio::run::Future<clio::cte::core::TagXattrTask>> asked;
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c == container_id_) continue;
      if (!clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
        all = false;  // it may have one
        continue;
      }
      asked.push_back(cte_.AsyncTagGetXattr(
          LocalSysTag(), key,
          clio::run::PoolQuery::DirectId(
              static_cast<clio::run::ContainerId>(c))));
    }
    for (auto &x : asked) {
      CLIO_CO_AWAIT(x);
      if (x->GetReturnCode() != 0) {
        all = false;
        continue;
      }
      const std::string rec = x->value_.str();
      FsDec d(rec.data(), rec.size());
      clio::run::u64 packed = 0;
      if (!x->found_ || IgnorePeerSysForTest()) continue;
      if (!d.U64(&packed)) {
        all = false;
      } else if (id->IsNull()) {
        *id = FsUnpack(packed);
      }
    }
    *ok = !id->IsNull() || all;
    if (!*ok) {
      // Not everyone answered. An owner that still has the name is as good:
      // its tag is the one in use.
      auto q = cte_.AsyncTagQuery(
          std::string("^") + name + "$", 1,
          clio::run::PoolQuery::DirectHash(clio::cte::core::NameHash(name)));
      CLIO_CO_AWAIT(q);
      *ok = q->GetReturnCode() == 0 && !q->results_.empty();
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LookUpSysTag(const char *name, const char *key,
                                            clio::cte::core::TagId *tag,
                                            bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  {
    const clio::cte::core::TagId had = SysTagId(tag);
    clio::cte::core::TagId id = had;
    if (id.IsNull()) {
      // This node may be the name's owner with an emptied store: asking for
      // the name alone would then make a new tag, and hide all that is
      // stored under the old one.
      bool asked = false;
      CLIO_CO_AWAIT(LearnTagId(name, key, &id, &asked));
      if (!asked) {
        NoteSysFailure(name, EIO);
        CLIO_CO_RETURN;
      }
    }
    // The core gives a name it does not know the id passed here, so an owner
    // that lost its store gets the name back with its old id.
    auto t = cte_.AsyncGetOrCreateTag(name, id,
                                      clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(t);
    const bool answered = t->GetReturnCode() == 0 && !t->tag_id_.IsNull();
    if (!answered) {
      NoteSysFailure(name, static_cast<int>(t->GetReturnCode()));
      // An id from a log is as good without the name's owner, which is only
      // told the binding again later.
      if (id.IsNull()) CLIO_CO_RETURN;
    } else if (id.IsNull()) {
      id = t->tag_id_;
    } else if (FsPack(id) != FsPack(t->tag_id_)) {
      // The id in the nodes' logs wins: what they stored is under it, and
      // reads and writes of an xattr use only the id, never the name.
      HLOG(kError, "filesystem: the name {} now belongs to tag {}.{}, but the "
           "nodes' logs say {}.{}; staying with the latter", name,
           t->tag_id_.major_, t->tag_id_.minor_, id.major_, id.minor_);
    }
    if (tag == &sys_tag_id_ && !ids_loaded_.load()) {
      bool loaded = false;
      CLIO_CO_AWAIT(LoadSharedReservation(id, &loaded));
      if (!loaded) {
        NoteSysFailure("the id reservation", EIO);
        CLIO_CO_RETURN;
      }
    }
    if (had.IsNull()) {
      std::string rec;
      FsEnc(&rec).U64(FsPack(id));
      auto p = cte_.AsyncTagSetXattr(LocalSysTag(), key, rec, 0,
                                     clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(p);
      if (p->GetReturnCode() != 0) {
        NoteSysFailure("a place for the tag's id in this node's log",
                       static_cast<int>(p->GetReturnCode()));
        CLIO_CO_RETURN;
      }
      NoteSysTagId(name, id);
      std::lock_guard<std::mutex> g(sys_mu_);
      *tag = id;
    }
    if (tag == &sys_tag_id_) ids_loaded_.store(true);
    *ok = answered;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteSysTagId(const char *name,
                           const clio::cte::core::TagId &id) const {
  HLOG(kInfo, "filesystem: container {} uses tag {}.{} for {}", container_id_,
       id.major_, id.minor_, name);
}

void Runtime::NoteSysFailure(const char *what, int rc) {
  const clio::run::u64 n = sys_failures_.fetch_add(1) + 1;
  const clio::run::u64 now = SteadyMs();
  sys_retry_ms_.store(now + kSysRetryMs);
  clio::run::u64 last = sys_logged_ms_.load();
  if (n > 1 && now - last < kSysLogMs) return;
  if (!sys_logged_ms_.compare_exchange_strong(last, now)) return;
  HLOG(kError, "filesystem: could not look up {} (rc {}), {} failure(s) so "
       "far; trying again every {} ms. Ids {}", what, rc, n, kSysRetryMs,
       ids_loaded_.load() ? "can be handed out meanwhile"
                          : "are not handed out until it is found: creates "
                            "on this node fail with EIO");
}

clio::run::TaskResume Runtime::ResolveSysTags() {
  CLIO_TASK_BODY_BEGIN
  if (sys_resolving_.exchange(true)) {
    // Someone is at it: wait for the outcome.
    while (sys_resolving_.load()) {
      CLIO_CO_AWAIT(clio::run::yield(1000.0));
    }
    CLIO_CO_RETURN;
  }
  if (SteadyMs() >= sys_retry_ms_.load()) {
    bool ok = true;
    if (!local_read_.load()) {
      CLIO_CO_AWAIT(LoadLocalSysTags());
      ok = local_read_.load();
      if (!ok) NoteSysFailure("this node's own system records", EIO);
    }
    if (ok && !sys_checked_.load()) {
      CLIO_CO_AWAIT(LookUpSysTag(kSysTagName, kSysTagKey, &sys_tag_id_, &ok));
      sys_checked_.store(ok);
    }
    if (local_read_.load() && !xattr_checked_.load()) {
      bool xok = false;
      CLIO_CO_AWAIT(
          LookUpSysTag(kXattrTagName, kXattrTagKey, &xattr_tag_id_, &xok));
      xattr_checked_.store(xok);
      ok = ok && xok;
    }
    if (ok && sys_failures_.load() != 0) {
      HLOG(kWarning, "filesystem: found the system tags after {} failure(s); "
           "this node creates files and serves xattrs again",
           sys_failures_.exchange(0));
    }
  }
  sys_resolving_.store(false);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepSysTags() {
  CLIO_TASK_BODY_BEGIN
  if (!sys_checked_.load() || !xattr_checked_.load()) {
    CLIO_CO_AWAIT(ResolveSysTags());
  }
  CLIO_CO_AWAIT(StepVolume());
  if (!orphans_loaded_.load()) CLIO_CO_AWAIT(LoadOrphans());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadSysRecords() {
  CLIO_TASK_BODY_BEGIN
  // With everything in this node's log the names are only compared, later
  // (StepSysTags): asking now would wait for a name's owner that is down.
  if (!ids_loaded_.load() || SysTagId(&sys_tag_id_).IsNull() ||
      SysTagId(&xattr_tag_id_).IsNull()) {
    CLIO_CO_AWAIT(ResolveSysTags());
  }
  CLIO_CO_AWAIT(LoadOrphans());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteIdRefusal(const char *why) {
  const clio::run::u64 n = id_refusals_.fetch_add(1) + 1;
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = id_refusal_logged_ms_.load();
  if (n > 1 && now - last < kSysLogMs) return;
  if (!id_refusal_logged_ms_.compare_exchange_strong(last, now)) return;
  HLOG(kError, "filesystem: container {} gives out no inode id: {}; creates "
       "on this node fail with EIO ({} refusal(s) so far)", container_id_, why,
       n);
}

clio::run::TaskResume Runtime::StoreReservation(clio::run::u32 want,
                                                bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  {
    std::string rec;
    FsEnc(&rec).U32(want);
    auto p = cte_.AsyncTagSetXattr(LocalSysTag(), IdsKey(container_id_), rec,
                                   0, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() != 0) {
      HLOG(kError, "filesystem: storing the id reservation failed (rc {})",
           p->GetReturnCode());
      CLIO_CO_RETURN;
    }
    // Where earlier builds look for it, so going back to one is safe.
    const clio::cte::core::TagId sys = SysTagId(&sys_tag_id_);
    if (!sys.IsNull()) {
      auto o = cte_.AsyncTagSetXattr(sys, IdsKey(container_id_), rec, 0,
                                     clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(o);
      if (o->GetReturnCode() != 0) CLIO_CO_RETURN;
    }
    *ok = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::EnsureIdReserve(clio::run::u32 margin,
                                               bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = true;
  if (!ids_loaded_.load()) {
    CLIO_CO_AWAIT(ResolveSysTags());
    if (!ids_loaded_.load()) {
      NoteIdRefusal("its earlier reservation could not be read");
      ok = false;
      CLIO_CO_RETURN;
    }
  }
  for (;;) {
    clio::run::u32 want = 0;
    bool go = false;
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (minted_hi_ >= next_minor_ + margin) break;
      if (!reserving_) {
        reserving_ = go = true;
        want = next_minor_ + margin + 4096;
      }
    }
    if (!go) {
      CLIO_CO_AWAIT(clio::run::yield(20.0));
      continue;
    }
    // An in-memory update made durable by the CTE WAL, like the inode
    // records. It used to be a blob that had to land on a non-volatile tier;
    // with none configured every store failed, the counter restarted at 1
    // after each restart, and new directories took the ids of live ones.
    CLIO_CO_AWAIT(StoreReservation(want, &ok));
    if (!ok) NoteIdRefusal("the new reservation could not be stored");
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      reserving_ = false;
      if (ok) minted_hi_ = std::max(minted_hi_, want);
    }
    break;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StoreOrphans() {
  CLIO_TASK_BODY_BEGIN
  const clio::cte::core::TagId tag = SysTagId(&sys_tag_id_);
  {
    std::lock_guard<std::mutex> g(purge_mu_);
    // Not before the stored list was read: this would overwrite it.
    if (!orphans_dirty_ || tag.IsNull() || !orphans_loaded_) CLIO_CO_RETURN;
    orphans_dirty_ = false;
  }
  std::string rec;
  {
    FsEnc e(&rec);
    std::lock_guard<std::mutex> g(meta_mu_);
    std::vector<clio::run::u64> ids;
    for (const auto &kv : inodes_) {
      if (kv.second->orphan_) ids.push_back(kv.first);
    }
    e.U32(static_cast<clio::run::u32>(ids.size()));
    for (clio::run::u64 id : ids) e.U64(id);
  }
  auto p = cte_.AsyncPutBlob(tag, OrphansBlob(container_id_), 0,
                             rec.size(), rec.data(), -1.0f,
                             SysCtx(inode_volatile_only_), 0u,
                             clio::run::PoolQuery::Dynamic());
  CLIO_CO_AWAIT(p);
  if (p->GetReturnCode() != 0) {
    std::lock_guard<std::mutex> g(purge_mu_);
    orphans_dirty_ = true;  // retried by the next drain tick
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReadOrphans(
    clio::cte::core::TagId tag, std::vector<clio::run::u64> *orphans,
    bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  {
    auto sz = cte_.AsyncGetBlobSize(tag, OrphansBlob(container_id_));
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == kCteBlobNotFoundRc ||
        (sz->GetReturnCode() == 0 && sz->size_ < 4)) {
      *ok = true;  // no list
      CLIO_CO_RETURN;
    }
    if (sz->GetReturnCode() != 0) CLIO_CO_RETURN;
    std::string rec(sz->size_, '\0');
    auto g = cte_.AsyncGetBlob(tag, OrphansBlob(container_id_), 0, rec.size(),
                               0u, rec.data());
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) CLIO_CO_RETURN;
    FsDec d(rec.data(), rec.size());
    clio::run::u32 n = 0;
    clio::run::u64 id = 0;
    if (d.U32(&n)) {
      for (clio::run::u32 i = 0; i < n && d.U64(&id); ++i) {
        orphans->push_back(id);
      }
    }
    *ok = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadOrphans() {
  CLIO_TASK_BODY_BEGIN
  {
    const clio::cte::core::TagId tag = SysTagId(&sys_tag_id_);
    // Destroying orphans changes the volume: not before its version is known.
    if (tag.IsNull() || !volume_ok_.load()) CLIO_CO_RETURN;  // StepSysTags
                                                             // comes back
    std::vector<clio::run::u64> orphans;
    bool ok = false;
    CLIO_CO_AWAIT(ReadOrphans(tag, &orphans, &ok));
    if (!ok) CLIO_CO_RETURN;
    // Handles do not survive a restart: an inode unlinked while open can go.
    for (clio::run::u64 id : orphans) {
      CLIO_CO_AWAIT(EnsureInode(id));
      std::lock_guard<std::mutex> g(meta_mu_);
      auto it = inodes_.find(id);
      if (it == inodes_.end()) continue;
      std::shared_ptr<InodeState> fi = it->second;
      if (fi->nlink_ != 0) {
        // Another node gave it a name in an outage, which this one learned
        // of just now: it is a file again (#1676).
        fi->orphan_ = false;
        continue;
      }
      if (fi->open_count_ > 0) {
        // Opened again since this container started (this can run long after
        // the start): it stays an orphan until that handle closes.
        fi->orphan_ = true;
        continue;
      }
      fi->orphan_ = false;
      // Recovered after a restart: its stream may not be restored yet, so
      // its size is not trusted and its purge reaches every container.
      DropInodeLocked(fi, /*size_trusted=*/false);
    }
    orphans_loaded_.store(true);
    if (!orphans.empty()) {
      {
        std::lock_guard<std::mutex> g(purge_mu_);
        orphans_dirty_ = true;
      }
      CLIO_CO_AWAIT(StoreOrphans());
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
