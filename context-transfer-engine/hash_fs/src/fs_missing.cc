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
 * Making something because it was not found (#1745).
 *
 * "/" has no table and no record on a new volume, and a crash inside rmdir can
 * leave a name whose table is gone. Both are made again, empty. A node that
 * lost its store finds nothing either, though, and while the node with its
 * copies is down the empty one would be written over the good copy as soon as
 * that node returns. A node cannot always tell that it lost its store, so
 * nothing here relies on that. Every other node must be up and
 * - say that its "no" can be trusted: it knows the volume, and did not lose
 *   its own store (kShardTrust), and
 * - have no copy, in a store that was read completely (core::kAnyNodeCopy).
 * Whatever else comes back, or nothing, means "not known", and nothing is
 * made. The first question is asked again after the second: a node that
 * restarted in between, or any change of membership, starts it all over.
 */
#include <cerrno>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>

#include "clio_ctp/util/logging.h"

namespace clio::cte::hash_fs {

namespace {
/** Refusals are logged at most this often (ms). */
constexpr clio::run::u64 kUnsureLogMs = 5000;
/** After "not known" the nodes are not asked about that table for (ms). */
constexpr clio::run::u64 kAskPauseMs = 1000;
/** Waiters look this often whether the one asking is done (us). */
constexpr double kAskPollUs = 1000.0;
/** Asked again this often when nodes go or come meanwhile. */
constexpr int kAskRounds = 3;
/** Refused tables remembered before the old ones are dropped. */
constexpr size_t kMaxAsked = 1024;
/** FsResp::id_ of a node whose "no" can be trusted. Not 0 or 1, which a
 *  build that does not know the question could send. */
constexpr clio::run::u64 kTrusted = 0x5452555354454431ull;

/** asked_ key of the record of "/": no directory has this id. */
constexpr clio::run::u64 kRootRecordKey = ~clio::run::u64(0);

/** Key holding how many tables container `c` made empty. */
std::string MadeEmptyKey(clio::run::u32 c) {
  return "~made_empty." + std::to_string(c);
}
}  // namespace

bool Runtime::AllNodesUp() {
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (c != container_id_ &&
        !clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
      return false;
    }
  }
  return true;
}

void Runtime::NoteUnsure(const std::string &what, const std::string &doubt) {
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = unsure_logged_ms_.load();
  if (last != 0 && now - last < kUnsureLogMs) return;
  if (!unsure_logged_ms_.compare_exchange_strong(last, now)) return;
  HLOG(kError, "filesystem: container {} does not have {}. It is not made "
       "anew, and using it fails, since a copy may exist: {}. It is looked "
       "for again whenever it is used", container_id_, what, doubt);
}

void Runtime::ServeTrust(FsResp &resp) {
  resp.reg_ = start_token_;
  if (came_back_empty_.load()) {
    resp.created_ = 1;  // waiting does not help
    resp.str_ =
        "lost its own store once, so that it has no copy proves nothing. If "
        "its old disk still exists, start it with that one; nothing else "
        "ends this yet (#1606)";
  } else if (!volume_ok_.load() || !ids_loaded_.load()) {
    resp.str_ = "has not finished its start";
  } else {
    resp.id_ = kTrusted;
  }
}

clio::run::TaskResume Runtime::AskTrust(std::vector<clio::run::u64> *tokens,
                                        std::string *doubt, int *rc) {
  CLIO_TASK_BODY_BEGIN
  tokens->clear();
  *rc = EHOSTDOWN;  // of a doubt: a node is down, or still starting
  if (!AllNodesUp()) {
    *doubt = "nodes are down: " + DownNodes();
    CLIO_CO_RETURN;
  }
  {
    std::vector<std::pair<clio::run::u32, clio::run::Future<ShardOpTask>>> fs;
    const clio::run::u32 n = NumContainers();
    FsReq req;
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c == container_id_) continue;
      fs.emplace_back(c, SendShard(c, kShardTrust, req));
    }
    for (auto &f : fs) {
      CLIO_CO_AWAIT(f.second);
      FsResp resp;
      const bool answered = ReadShardResp(f.second, &resp);
      tokens->push_back(resp.reg_);
      if (answered && resp.rc_ == 0 && resp.id_ == kTrusted) continue;
      if (resp.created_ != 0) *rc = EIO;
      *doubt += (doubt->empty() ? "container " : "; container ") +
                std::to_string(f.first) + " ";
      if (!resp.str_.empty()) {
        *doubt += resp.str_;
      } else {
        *doubt += "gave no usable answer (it may run an older build)";
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AskStores(clio::run::u64 dir,
                                         const std::string &blob,
                                         std::string *doubt) {
  CLIO_TASK_BODY_BEGIN
  {
    auto sz = meta_.AsyncGetBlobSize(FsUnpack(dir), blob,
                                     clio::run::PoolQuery::Dynamic(),
                                     clio::cte::core::kAnyNodeCopy);
    CLIO_CO_AWAIT(sz);
    const clio::run::u32 rc = sz->GetReturnCode();
    if (rc == 0) {
      *doubt = "a node has one";
    } else if (rc != kCteBlobNotFoundRc ||
               sz->size_ != clio::cte::core::kSurelyNoCopy) {
      *doubt = "a node did not answer, or could not read all of its metadata "
               "at a restart (its log says so)";
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AskRootRecord(std::string *doubt) {
  CLIO_TASK_BODY_BEGIN
  {
    // One after the other: this happens once in a volume's life.
    const clio::run::u32 n = NumContainers();
    for (clio::run::u32 c = 0; c < n && doubt->empty(); ++c) {
      if (c == container_id_) continue;
      std::string rec;
      bool found = false;
      int rc = 0;
      CLIO_CO_AWAIT(RecLoadAt(FsPack(FsRootId()),
                              clio::run::PoolQuery::DirectId(
                                  static_cast<clio::run::ContainerId>(c)),
                              &rec, &found, rc));
      if (found) {
        *doubt = "container " + std::to_string(c) + " has one";
      } else if (rc != 0) {
        *doubt = "container " + std::to_string(c) + " did not answer";
      }
    }
    // No blob has this name: the answer only says that every store was read
    // completely, which the records do not.
    const std::string none = "~none";
    if (doubt->empty()) {
      CLIO_CO_AWAIT(AskStores(FsPack(FsRootId()), none, doubt));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ConfirmAbsent(clio::run::u64 dir, bool record,
                                             int &rc) {
  CLIO_TASK_BODY_BEGIN
  int why = 0;
  {
    std::string doubt;
    const std::string table = TableBlockName(0);
    auto *ipc = CLIO_IPC;
    for (int round = 0; round < kAskRounds; ++round) {
      doubt.clear();
      const clio::run::u64 epoch = ipc->GetMembershipEpoch();
      std::vector<clio::run::u64> before, after;
      CLIO_CO_AWAIT(AskTrust(&before, &doubt, &why));
      if (!doubt.empty()) break;
      why = EIO;  // everyone is up, and one may have it
      if (record) {
        CLIO_CO_AWAIT(AskRootRecord(&doubt));
      } else {
        CLIO_CO_AWAIT(AskStores(dir, table, &doubt));
      }
      if (!doubt.empty()) break;
      CLIO_CO_AWAIT(AskTrust(&after, &doubt, &why));
      if (!doubt.empty()) break;
      // Nothing is awaited between here and the caller's write.
      if (before == after && epoch == ipc->GetMembershipEpoch()) {
        rc = 0;
        CLIO_CO_RETURN;
      }
      doubt = "nodes went down or came back while they were asked";
    }
    NoteUnsure(record ? std::string("the record of \"/\"")
                      : "the table of directory " + std::to_string(dir),
               doubt);
    rc = record || !AllNodesUp() ? EHOSTDOWN : why;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BeginAsk(clio::run::u64 dir, bool *mine,
                                        int &rc) {
  CLIO_TASK_BODY_BEGIN
  *mine = false;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(ask_mu_);
      const clio::run::u64 now = SteadyMs();
      if (asked_.size() > kMaxAsked) {
        for (auto it = asked_.begin(); it != asked_.end();) {
          const bool old = !it->second.busy_ && it->second.again_ms_ <= now;
          it = old ? asked_.erase(it) : ++it;
        }
      }
      AskedTable &a = asked_[dir];
      if (!a.busy_ && now < a.again_ms_) {
        rc = a.rc_;
        CLIO_CO_RETURN;
      }
      if (!a.busy_) {
        a.busy_ = *mine = true;
        rc = 0;
        CLIO_CO_RETURN;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kAskPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::EndAsk(clio::run::u64 dir, int rc) {
  std::lock_guard<std::mutex> g(ask_mu_);
  if (rc == 0 || rc == kFsRedirect) {  // the home moved: says nothing about it
    asked_.erase(dir);
    return;
  }
  AskedTable &a = asked_[dir];
  a.busy_ = false;
  a.rc_ = rc;
  a.again_ms_ = SteadyMs() + kAskPauseMs;
}

clio::run::TaskResume Runtime::MakeRootRecord(int &rc) {
  CLIO_TASK_BODY_BEGIN
  // During Create other nodes may not have this pool yet. StepVolume, or the
  // first use of "/", asks as soon as Create is done.
  rc = EHOSTDOWN;
  if (NumContainers() > 1 && !create_done_.load()) CLIO_CO_RETURN;
  bool mine = false;
  CLIO_CO_AWAIT(BeginAsk(kRootRecordKey, &mine, rc));
  if (mine) {
    const clio::run::u64 root = FsPack(FsRootId());
    if (FindInode(root) == nullptr) {
      CLIO_CO_AWAIT(ConfirmAbsent(root, true, rc));
      if (rc == 0) CLIO_CO_AWAIT(MaterializeRoot(rc));
    }
    EndAsk(kRootRecordKey, rc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MakeRootTable() {
  CLIO_TASK_BODY_BEGIN
  if (own_version_found_.load() || BlockHome(FsPack(FsRootId()), 0) !=
                                       container_id_) {
    root_table_made_ = true;  // not a first start, or not ours to make
    CLIO_CO_RETURN;
  }
  if (!AllNodesUp()) CLIO_CO_RETURN;  // a home for now only, or not certain
  std::shared_ptr<TableBlockSlot> slot;
  int rc = 0;
  CLIO_CO_AWAIT(LoadBlock(FsPack(FsRootId()), 0, slot, rc));
  root_table_made_ = rc == 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::NoteMadeEmpty(clio::run::u64 dir) {
  CLIO_TASK_BODY_BEGIN
  {
    const clio::run::u32 made = made_empty_.fetch_add(1) + 1;
    HLOG(kError, "filesystem: container {} did not have the table of "
         "directory {}, and no node has a copy: it is an empty directory now. "
         "{} ({} such director(ies) on this container so far)", container_id_,
         dir,
         came_back_empty_.load()
             ? "This node lost its store before, so the names in it are lost"
             : "Unless an rmdir of it was interrupted, the names in it are "
               "lost",
         made);
    std::string rec;
    FsEnc(&rec).U32(made);
    const std::string key = MadeEmptyKey(container_id_);
    auto p = cte_.AsyncTagSetXattr(LocalSysTag(), key, rec, 0,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(p);
    if (p->GetReturnCode() != 0) {
      HLOG(kWarning, "filesystem: the number of directories made empty could "
           "not be stored (rc {})", p->GetReturnCode());
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadMadeEmpty() {
  CLIO_TASK_BODY_BEGIN
  {
    std::string rec;
    int rc = 0;
    const std::string key = MadeEmptyKey(container_id_);
    CLIO_CO_AWAIT(ReadLocalKey(LocalSysTag(), key, &rec, &rc));
    FsDec d(rec.data(), rec.size());
    clio::run::u32 made = 0;
    if (rc == 0 && d.U32(&made)) made_empty_.fetch_add(made);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RepairTable(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 dir = req.dir_id_;
  int rc = 0;
  bool mine = false;
  if (dir == FsPack(FsRootId())) {
    // Loading it makes it if need be, and asks by itself.
    std::shared_ptr<TableBlockSlot> root;
    CLIO_CO_AWAIT(LoadBlock(dir, 0, root, rc));
  } else {
    CLIO_CO_AWAIT(BeginAsk(dir, &mine, rc));
  }
  if (mine) {
    std::shared_ptr<TableBlockSlot> have;
    // Held until the table is made: a second one would replace the first,
    // and what was created in it.
    CLIO_CO_AWAIT(LoadBlock(dir, 0, have, rc));
    if (rc == ENOENT) {
      CLIO_CO_AWAIT(ConfirmAbsent(dir, false, rc));
      if (rc == 0) {
        CLIO_CO_AWAIT(MakeTable(dir, rc));
        if (rc == 0) CLIO_CO_AWAIT(NoteMadeEmpty(dir));
      }
    }
    EndAsk(dir, rc);
  }
  resp.rc_ = static_cast<clio::run::u32>(rc);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
