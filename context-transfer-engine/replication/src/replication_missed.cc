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
 * Replication, what an owner may conclude from its list of copies that missed
 * a change (missed_list.h). "The owner has no such blob" means deleted only
 * as long as the owner still has the store the list was made for, and has
 * lost no bytes of it.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <cstdlib>
#include <random>
#include <string>

namespace clio::cte::replication {

namespace {
/** Tag of this node's own core with the store's id; never copied. */
const TagId kStoreTag(0x5FFFFFFFu, 3u);
/** Its xattr with the id, a decimal number. */
constexpr const char *kStoreKey = "~store";
}  // namespace

clio::run::TaskResume Runtime::ReadStoreId(clio::run::u64 *id,
                                           clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *id = 0;
  auto *cte = GetCoreClient();
  const std::string key = kStoreKey;
  {
    auto g = cte->AsyncTagGetXattr(kStoreTag, key,
                                   clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(g);
    *rc = g->GetReturnCode();
    if (*rc != 0) CLIO_CO_RETURN;
    if (g->found_ != 0) {
      const std::string value = g->value_.str();
      *id = std::strtoull(value.c_str(), nullptr, 10);
    }
  }
  if (*id != 0) CLIO_CO_RETURN;
  std::random_device rd;
  *id = (static_cast<clio::run::u64>(rd()) << 32) | rd() | 1u;
  const std::string value = std::to_string(*id);
  auto s = cte->AsyncTagSetXattr(kStoreTag, key, value, 0,
                                 clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(s);
  *rc = s->GetReturnCode();
  if (*rc != 0) CLIO_CO_RETURN;
  // On disk before a list names it: a store that forgot its id in a power
  // loss would look like another one.
  auto sync = cte->AsyncSyncTag(kStoreTag, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(sync);
  *rc = sync->GetReturnCode();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::OpenMissedLog(clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  if (config_.handoff_log_path_.empty()) CLIO_CO_RETURN;
  clio::run::u64 store = 0;
  CLIO_CO_AWAIT(ReadStoreId(&store, rc));
  if (*rc != 0) {
    HLOG(kError, "replication: cannot read or store the id of this node's "
         "store (rc {}); without it, blobs that are lost look deleted", *rc);
    CLIO_CO_RETURN;
  }
  const std::string path = config_.handoff_log_path_ + "." +
                           std::to_string(container_id_) + ".missed";
  if (!missed_.Open(path, is_restart_, store)) {
    HLOG(kError, "replication: cannot use {}; after a restart of this node "
         "deleted data may come back from a copy that missed the delete",
         path);
  }
  if (is_restart_) {
    HLOG(kInfo, "replication: {} blob(s) and tag xattr(s) have copies that "
         "missed a change", missed_.Size());
  }
  if (missed_.NumUnknown() != 0) {
    HLOG(kError, "replication: this node lost its store, and {} blob(s) and "
         "tag xattr(s) that were in it have only older copies on other nodes. "
         "Reading such a blob fails until it is replaced or deleted. To "
         "accept the older copies, stop this node, remove {} and start it "
         "again",
         missed_.NumUnknown(), path);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckUnknown(const TagId &tag,
                                            const std::string &name,
                                            bool *unknown) {
  CLIO_TASK_BODY_BEGIN
  *unknown = missed_.Unknown(tag, name) && OwnerOf(tag, name) == container_id_;
  if (!*unknown) CLIO_CO_RETURN;
  bool healed = false;
  CLIO_CO_AWAIT(ReconcilePrimaryWithRemote(tag, name, healed));
  if (healed) missed_.Settle(tag, name);
  *unknown = missed_.Unknown(tag, name);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SizeToMirror(const TagId &tag,
                                            const std::string &name,
                                            clio::run::u64 *size, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *size = 0;
  *ok = false;
  auto *cte = GetCoreClient();
  clio::run::u64 lost = 0;
  {
    auto st = cte->AsyncGetBlobSize(tag, name, clio::run::PoolQuery::Local(),
                                    0);
    CLIO_CO_AWAIT(st);
    *ok = st->GetReturnCode() == 0 || st->GetReturnCode() == kBlobNotFoundRc;
    if (st->GetReturnCode() != 0) CLIO_CO_RETURN;
    *size = st->size_;
    lost = st->lost_bytes_;
  }
  if (*size != 0 && lost == 0) CLIO_CO_RETURN;
  // Dropped from memory, cut to nothing, or bytes lost: the replicas here
  // say which.
  for (int r = 1; r <= config_.num_replicas_; ++r) {
    auto rs = cte->AsyncGetBlobSize(tag, name, clio::run::PoolQuery::Local(),
                                    r);
    CLIO_CO_AWAIT(rs);
    if (rs->GetReturnCode() != 0 || rs->lost_bytes_ != 0 || rs->size_ == 0 ||
        rs->size_ < *size) {
      continue;
    }
    clio::run::u64 copied = 0;
    CLIO_CO_AWAIT(RecachePrimary(tag, name, r, rs->size_, copied));
    *size = rs->size_;
    *ok = copied >= rs->size_;
    CLIO_CO_RETURN;
  }
  *ok = lost == 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::replication
