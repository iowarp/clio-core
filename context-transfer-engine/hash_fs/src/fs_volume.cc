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
 * Whether this build may serve the volume (#1602, #1615).
 *
 * Every container keeps the version of the volume's format in LocalSysTag()
 * of its own CTE container. One that finds its record starts at once and
 * needs no other node. One that finds none is either on a new volume, or
 * runs on data of an earlier build, or lost its store. It asks the other
 * containers, and the named tag where earlier builds kept the record. As long
 * as that is not answered it serves what it has, refuses every change, and
 * says "Host is down", never "no such file", for what it does not have.
 *
 * In the background every container compares with all others: when one runs a
 * newer format this one stops serving, since it may misread the data.
 */
#include <fcntl.h>

#include <cerrno>
#include <cstdlib>
#include <string>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>

#include "clio_ctp/util/logging.h"

namespace clio::cte::hash_fs {

namespace {
/** The other containers are asked for their version this often (ms): one can
 *  be restarted with another build before anybody saw it dead. */
constexpr clio::run::u64 kPeerAskMs = 5000;
/** Refused operations are logged at most this often (ms). */
constexpr clio::run::u64 kRefusalLogMs = 5000;

/**
 * The volume version this build writes, and the newest it reads. Test hook:
 * CLIO_TEST_VOLUME_VERSION makes this node one of another build.
 * @return the version
 */
clio::run::u32 BuildVersion() {
  static const clio::run::u32 v = [] {
    const char *e = std::getenv("CLIO_TEST_VOLUME_VERSION");
    return e != nullptr && *e != '\0'
               ? static_cast<clio::run::u32>(std::strtoul(e, nullptr, 10))
               : kHfsVolumeVersion;
  }();
  return v;
}

/**
 * Decode a version record.
 * @param rec the stored value
 * @return the version; one that can't be decoded counts as newer than any
 */
clio::run::u32 DecodeVersion(const std::string &rec) {
  FsDec d(rec.data(), rec.size());
  clio::run::u32 v = 0;
  return d.U32(&v) ? v : ~0u;
}

/**
 * Whether open flags ask for more than reading.
 * @param flags open(2) flags
 * @return true for a write, a create or a truncation
 */
bool OpensForChange(clio::run::u32 flags) {
  return (flags & static_cast<clio::run::u32>(O_WRONLY | O_RDWR | O_CREAT |
                                              O_TRUNC)) != 0;
}
}  // namespace

bool Runtime::IgnoreLocalSysForTest() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_TEST_IGNORE_LOCAL_SYS_TAGS");
    return e != nullptr && (*e == '1' || *e == '2');
  }();
  return v;
}

bool Runtime::IgnorePeerSysForTest() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_TEST_IGNORE_LOCAL_SYS_TAGS");
    return e != nullptr && *e == '1';
  }();
  return v;
}

bool Runtime::IgnoreEmptiedForTest() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_TEST_IGNORE_EMPTIED");
    return e != nullptr && *e == '1';
  }();
  return v;
}

std::string Runtime::VolumeKey(clio::run::u32 c) {
  return "~volume." + std::to_string(c);
}

std::string Runtime::SeenKey(clio::run::u32 c) {
  return "~seen." + std::to_string(c);
}

int Runtime::MissingErrno() const {
  return volume_ok_.load(std::memory_order_acquire) ? ENOENT : EHOSTDOWN;
}

int Runtime::MissingRecordErrno(int before) {
  if (!volume_ok_.load(std::memory_order_acquire)) return EHOSTDOWN;
  if (before != EHOSTDOWN && !MayBeElsewhere()) return ENOENT;
  if (before != 0) NoteMayBeElsewhere();
  return EHOSTDOWN;
}

bool Runtime::MayBeElsewhere() {
  if (!came_back_empty_.load()) return false;
  // A node counts as up before its store can be read.
  if (!peers_answered_.load()) return true;
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (clio::cte::core::ContainerNodeAlive(pool_id_, c)) continue;
    peers_answered_.store(false);  // it has to answer again once it is back
    return true;
  }
  return false;
}

std::string Runtime::DownNodes() {
  std::string down;
  auto *ipc = CLIO_IPC;
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (c == container_id_ ||
        clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
      continue;
    }
    // A container has its node's id.
    const clio::run::Host *host = ipc->GetHost(c);
    down += (down.empty() ? "" : ", ") + std::to_string(c);
    if (host != nullptr) down += " (" + host->ip_address + ")";
  }
  return down.empty() ? "none" : down;
}

void Runtime::NoteMayBeElsewhere() {
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = elsewhere_logged_ms_.load();
  if (last != 0 && now - last < kRefusalLogMs) return;
  if (!elsewhere_logged_ms_.compare_exchange_strong(last, now)) return;
  HLOG(kError, "filesystem: container {} lost its store and does not have a "
       "directory or file it was asked for. A node that is down may have it, "
       "so the answer is an error (Host is down), not that it does not exist. "
       "Nodes that are down: {}. Start them again, it then goes on by itself; "
       "one whose data is lost too can be started with an empty store",
       container_id_, DownNodes());
}

void Runtime::RefuseVolume(clio::run::u32 container, clio::run::u32 version) {
  if (volume_refused_.exchange(true)) return;
  volume_ok_.store(false);
  HLOG(kError, "filesystem: container {} was written by a newer build "
       "(volume version {}, this build knows up to {}); container {} stops "
       "serving the volume. Update this node", container, version,
       BuildVersion(), container_id_);
  // Whatever clients of this node still hold was granted by this build.
  RevokeAllLeases();
  BumpDirGenGlobal();
}

clio::run::TaskResume Runtime::ReadOwnVersion(clio::cte::core::TagId tag,
                                              VersionRead *out) {
  CLIO_TASK_BODY_BEGIN
  *out = VersionRead::kNone;
  if (tag.IsNull()) CLIO_CO_RETURN;
  {
    std::string rec;
    const std::string key = VolumeKey(container_id_);
    int rc = 0;
    CLIO_CO_AWAIT(ReadLocalKey(tag, key, &rec, &rc));
    if (rc == ENOENT) CLIO_CO_RETURN;
    if (rc != 0) {
      *out = VersionRead::kFailed;
      CLIO_CO_RETURN;
    }
    const clio::run::u32 v = DecodeVersion(rec);
    if (v > BuildVersion()) {
      RefuseVolume(container_id_, v);
      *out = VersionRead::kNewer;
      CLIO_CO_RETURN;
    }
    *out = VersionRead::kKnown;
    own_version_found_.store(true);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HasOwnVersion(clio::cte::core::TagId sys,
                                             bool *has, bool *read) {
  CLIO_TASK_BODY_BEGIN
  *has = own_version_found_.load();
  *read = true;
  const clio::cte::core::TagId tags[] = {LocalSysTag(), sys};
  const std::string key = VolumeKey(container_id_);
  for (const clio::cte::core::TagId &tag : tags) {
    if (*has || tag.IsNull()) continue;
    std::string rec;
    int rc = 0;
    CLIO_CO_AWAIT(ReadLocalKey(tag, key, &rec, &rc));
    *has = rc == 0;
    *read = *read && (rc == 0 || rc == ENOENT);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::KeepPeerVersion(clio::run::u32 c,
                                               const std::string &rec) {
  CLIO_TASK_BODY_BEGIN
  if (kept_versions_.count(c) != 0) CLIO_CO_RETURN;
  {
    const std::string key = SeenKey(c);
    auto p = cte_.AsyncTagSetXattr(LocalSysTag(), key, rec, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() == 0) kept_versions_.insert(c);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteOwnVersion(bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = true;
  {
    std::string rec;
    FsEnc(&rec).U32(BuildVersion());
    const std::string key = VolumeKey(container_id_);
    // The named tag too: that is where earlier builds look.
    const clio::cte::core::TagId tags[] = {LocalSysTag(),
                                           SysTagId(&sys_tag_id_)};
    for (const clio::cte::core::TagId &tag : tags) {
      if (tag.IsNull()) continue;
      auto p = cte_.AsyncTagSetXattr(tag, key, rec, 0,
                                     clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(p);
      if (p->GetReturnCode() != 0) {
        HLOG(kError, "filesystem: storing the volume version failed (rc {})",
             p->GetReturnCode());
        *ok = false;
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ComparePeerVersions() {
  CLIO_TASK_BODY_BEGIN
  if (SteadyMs() < peers_ask_ms_) CLIO_CO_RETURN;
  peers_ask_ms_ = SteadyMs() + kPeerAskMs;
  {
    const clio::run::u32 n = NumContainers();
    std::vector<clio::run::u32> who;
    std::vector<clio::run::Future<clio::cte::core::TagXattrTask>> asked;
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c == container_id_ ||
          !clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
        continue;
      }
      const std::string key = VolumeKey(c);
      who.push_back(c);
      asked.push_back(cte_.AsyncTagGetXattr(
          LocalSysTag(), key,
          clio::run::PoolQuery::DirectId(
              static_cast<clio::run::ContainerId>(c))));
    }
    bool all = asked.size() + 1 >= n;
    for (size_t i = 0; i < asked.size(); ++i) {
      CLIO_CO_AWAIT(asked[i]);
      all = all && asked[i]->GetReturnCode() == 0;
      if (asked[i]->GetReturnCode() != 0 || !asked[i]->found_ ||
          IgnorePeerSysForTest()) {
        continue;
      }
      peers_know_volume_.store(true);
      const std::string rec = asked[i]->value_.str();
      const clio::run::u32 v = DecodeVersion(rec);
      if (v > BuildVersion()) {
        RefuseVolume(who[i], v);
      } else if (volume_ok_.load()) {
        CLIO_CO_AWAIT(KeepPeerVersion(who[i], rec));
      }
    }
    peers_answered_.store(all);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckVolumeVersion(bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = !volume_refused_.load();
  if (!ok || volume_ok_.load()) CLIO_CO_RETURN;
  {
    VersionRead own = VersionRead::kNone;
    if (!IgnoreLocalSysForTest()) {
      CLIO_CO_AWAIT(ReadOwnVersion(LocalSysTag(), &own));
    }
    if (own == VersionRead::kNone) {
      // Before anything is looked up by name, which may create a tag.
      peers_ask_ms_ = 0;  // now: an answer of a while ago won't do
      CLIO_CO_AWAIT(ComparePeerVersions());
      if (!volume_refused_.load() && SysTagId(&sys_tag_id_).IsNull()) {
        CLIO_CO_AWAIT(ResolveSysTags());
      }
    }
    // An earlier build that ran in between wrote only the named tag's.
    const clio::cte::core::TagId sys = SysTagId(&sys_tag_id_);
    VersionRead named = VersionRead::kNone;
    if (!volume_refused_.load() && own != VersionRead::kFailed) {
      CLIO_CO_AWAIT(ReadOwnVersion(sys, &named));
    }
    ok = !volume_refused_.load();
    if (!ok || own == VersionRead::kFailed || named == VersionRead::kFailed) {
      CLIO_CO_RETURN;  // unread is not "there is none": ours isn't written
    }
    if (own == VersionRead::kNone && sys.IsNull()) CLIO_CO_RETURN;
    bool stored = false;
    CLIO_CO_AWAIT(WriteOwnVersion(&stored));
    if (stored) volume_ok_.store(true, std::memory_order_release);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FinishStart(bool &ok) {
  CLIO_TASK_BODY_BEGIN
  // The root's home holds the volume's flags (created with the volume): a
  // configuration that disagrees would key names differently.
  ok = true;
  bool later = false;
  CLIO_CO_AWAIT(CheckVolumeFlags(ok, later));
  if (later) CLIO_CO_RETURN;  // StepVolume tries again
  // On a restart, name every link this container homes in the CTE again:
  // idempotent, and it names the files of a volume written before links
  // had flat CTE tag names (the core drops those old names itself).
  if (ok && is_restart_) {
    if (NumContainers() > 1) {
      // Once the pool is open (StepVolume). This loads every block homed here,
      // and after a restart a loaded block is pushed to all containers, which
      // may have cached it. When all nodes restart at once each waited here
      // for the others, and none could answer before its own Create was done:
      // only the end of the leases, 12 s later, let them go on.
      names_owed_ = true;
    } else {
      CLIO_CO_AWAIT(RepublishHomeNames());
    }
  }
  start_finished_ = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StepVolume() {
  CLIO_TASK_BODY_BEGIN
  if (volume_refused_.load()) CLIO_CO_RETURN;
  {
    bool ok = true;
    const bool refused_changes = !volume_ok_.load();
    if (refused_changes) CLIO_CO_AWAIT(CheckVolumeVersion(ok));
    if (volume_ok_.load() && !start_finished_) {
      CLIO_CO_AWAIT(FinishStart(ok));
      if (!ok) {
        volume_refused_.store(true);
        volume_ok_.store(false);
        HLOG(kError, "filesystem: container {} stops serving the volume "
             "(see the error before)", container_id_);
        CLIO_CO_RETURN;
      }
      if (start_finished_ && refused_changes) {
        HLOG(kWarning, "filesystem: container {} knows the volume's version "
             "now, and takes changes", container_id_);
      }
    }
    if (volume_ok_.load()) CLIO_CO_AWAIT(ComparePeerVersions());
    if (volume_ok_.load() && !root_table_made_) CLIO_CO_AWAIT(MakeRootTable());
    if (volume_ok_.load() && names_owed_) {
      names_owed_ = false;
      // A name that was changed meanwhile keeps its newer state.
      CLIO_CO_AWAIT(RepublishHomeNames());
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Both name what only reads, so an operation added later counts as a change
// until someone decides otherwise.
bool Runtime::ShardOpChanges(clio::run::u32 op, const std::string &enc) {
  FsReq req;
  switch (op) {
    case kTableFetch:
    case kTablePush:
    case kTableStandInFetch:
    case kTableLoadBlocks:
    case kShardInodeStat:
    case kShardInodePush:
    case kShardRenew:
    case kShardTrust:
    case kShardPurgeDrain:  // these wait quietly instead (AwaitVolume)
    case kShardPurgeHeld:
      return false;
    case kShardInodeOpen:
      return !DecodeReq(enc, &req) || OpensForChange(req.flags_);
    case kShardInodeXattr:
      return !DecodeReq(enc, &req) ||
             (req.type_ != kXattrGet && req.type_ != kXattrList);
    default:
      return true;
  }
}

bool Runtime::TaskChanges(clio::run::u32 method,
                          clio::run::shared_ptr<clio::run::Task> &task) {
  switch (method) {
    case Method::kOpen:
      return OpensForChange(task.template Cast<OpenTask>()->flags_);
    case Method::kShardOp: {
      auto &op = task.template Cast<ShardOpTask>();
      return ShardOpChanges(op->op_, op->req_.str());
    }
    case Method::kRead:
    case Method::kGetattr:
    case Method::kReaddir:
    case Method::kReaddirRange:
    case Method::kStatSize:
    case Method::kReadlink:
    case Method::kGetxattr:
    case Method::kListxattr:
    case Method::kLease:
      return false;
    default:
      return true;
  }
}

bool Runtime::RunsUnchecked(clio::run::u32 method,
                            clio::run::shared_ptr<clio::run::Task> &task) {
  switch (method) {
    case Method::kCreate:
    case Method::kDestroy:
    case Method::kMonitor:
    case Method::kClose:
    case Method::kLeasePoll:
    case Method::kSyncMeta:
      return true;
    case Method::kShardOp: {
      const clio::run::u32 op = task.template Cast<ShardOpTask>()->op_;
      return op == kShardSysTags || op == kTableBgImage ||
             op == kTableBgFlush || op == kTableTnFlush ||
             op == kShardRenewTick;
    }
    default:
      return false;
  }
}

clio::run::TaskResume Runtime::AwaitVolume(
    clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &task,
    int &err) {
  CLIO_TASK_BODY_BEGIN
  err = 0;
  if (RunsUnchecked(method, task)) CLIO_CO_RETURN;
  {
    // While Create is still at it the answer is only a moment away.
    const clio::run::u64 t0 = SteadyMs();
    while (!volume_ok_.load() && !volume_refused_.load() &&
           !create_done_.load() && SteadyMs() - t0 < kCteReadyWaitMs) {
      CLIO_CO_AWAIT(clio::run::yield(kCteReadyPollUs));
    }
  }
  if (OtherBuildServes()) {
    // Neither build can know what the other one does to a file. An older one
    // may still change some, so what is cached here can be out of date: no
    // reads either. Nodes on this number still get what they ask each other.
    if (method != Method::kShardOp || TaskChanges(method, task)) err = EPROTO;
  }
  if (volume_ok_.load()) {
    if (err != 0) NoteVolumeRefusal(err);
    CLIO_CO_RETURN;
  }
  if (volume_refused_.load()) {
    err = EPROTO;
  } else if (TaskChanges(method, task)) {
    err = EHOSTDOWN;
  } else if (method == Method::kShardOp &&
             (task.template Cast<ShardOpTask>()->op_ == kShardPurgeDrain ||
              task.template Cast<ShardOpTask>()->op_ == kShardPurgeHeld)) {
    err = EHOSTDOWN;  // nothing is deleted yet
    CLIO_CO_RETURN;
  }
  if (err != 0) NoteVolumeRefusal(err);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteVolumeRefusal(int err) {
  const clio::run::u64 n = volume_refusals_.fetch_add(1) + 1;
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = volume_logged_ms_.load();
  if (n > 1 && now - last < kRefusalLogMs) return;
  if (!volume_logged_ms_.compare_exchange_strong(last, now)) return;
  if (OtherBuildServes()) {
    auto *ipc = CLIO_IPC;
    const clio::run::u64 other = ipc->ForeignServing();
    if (other == 0) return;  // it has just gone
    HLOG(kError, "filesystem: container {} refused an operation: node {} serves "
         "this volume with another build (its protocol number is {}, this "
         "node's is {}). Stop that node; this one then goes on by itself. "
         "Install the same build there before starting it again ({} refusal(s) "
         "so far)", container_id_, other - 1, ipc->ProtocolNumberOf(other - 1),
         clio::run::OwnProtocol(), n);
    return;
  }
  if (err == EPROTO) {
    HLOG(kError, "filesystem: container {} refused an operation, the volume "
         "is not served by this build ({} so far)", container_id_, n);
    return;
  }
  HLOG(kError, "filesystem: container {} refused a change (Host is down): it "
       "has no record of the volume's version and found none yet. It asks "
       "again every second and goes on by itself. Nodes that are down: {}. "
       "Start them ({} refusal(s) so far)", container_id_, DownNodes(), n);
}

void Runtime::FailTask(clio::run::u32 method,
                       clio::run::shared_ptr<clio::run::Task> &task,
                       int err) {
  if (method != Method::kShardOp) {
    task->SetReturnCode(static_cast<clio::run::u32>(err));
    return;
  }
  // A shard op's error is in its reply (ReadShardResp).
  FsResp resp;
  resp.rc_ = err;
  const std::string enc = EncodeResp(resp);
  auto &op = task.template Cast<ShardOpTask>();
  op->resp_ = clio::run::priv::string(CTP_MALLOC, enc);
  op->return_code_ = 0;
}

}  // namespace clio::cte::hash_fs
