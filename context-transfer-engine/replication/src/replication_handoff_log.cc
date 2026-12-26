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
 * Replication handoff log: the changes a container made on behalf of a dead
 * owner (see replication_remote.cc) outlive a restart of that container.
 * Without it a successor that restarted before its owner returned forgot
 * what to hand back, and the owner came back serving its stale copies.
 *
 * Records (RecordLog framing): kHandoffNote / kHandoffDone, each
 * [u32 owner][u8 flags][u32 tag major][u32 tag minor]([u64 wall time]
 * [u64 cover])([u64 boot][u64 seq][written ranges])[blob name]. The first
 * parenthesized part is there when kTimed is set, the second (the ChangeId,
 * and PutRanges, empty so far) when kNamed is: records from before #1592 lack
 * it and get an id here. kHandoffBoot: [u64
 * boot], the last one used.
 */

#include <clio_cte/replication/replication_runtime.h>

#include <cstdint>
#include <cstring>

namespace clio::cte::replication {

namespace {

/** Record flags. */
constexpr std::uint8_t kDeleted = 1;  ///< a delete, not a write/truncate
constexpr std::uint8_t kMeta = 2;     ///< HandoffEntry::meta_
constexpr std::uint8_t kTimed = 4;    ///< time and cover_ follow the tag
constexpr std::uint8_t kNamed = 8;    ///< then comes id_

/**
 * Encode one handoff record.
 * @param owner owner container
 * @param e a HandoffEntry
 * @return payload
 */
template <typename EntryT>
std::string Encode(clio::run::u32 owner, const EntryT &e) {
  std::string p;
  PutInt<clio::run::u32>(&p, owner);
  PutInt<std::uint8_t>(&p, (e.deleted_ ? kDeleted : 0) | (e.meta_ ? kMeta : 0) |
                               kTimed | kNamed);
  PutInt<clio::run::u32>(&p, e.tag_.major_);
  PutInt<clio::run::u32>(&p, e.tag_.minor_);
  // Other processes cannot read this one's steady clock.
  PutInt<clio::run::u64>(&p, e.timed_ ? WallOf(e.at_) : 0);
  PutInt<clio::run::u64>(&p, e.cover_);
  PutInt<clio::run::u64>(&p, e.id_.boot_);
  PutInt<clio::run::u64>(&p, e.id_.seq_);
  PutRanges(&p, {});  // not recorded yet (#1603)
  p += e.name_;
  return p;
}

}  // namespace

clio::run::TaskResume Runtime::DefaultLogPath() {
  CLIO_TASK_BODY_BEGIN
  if (config_.handoff_log_path_ == "none") {
    config_.handoff_log_path_.clear();
    HLOG(kWarning, "replication: handoff_log_path is \"none\": this node "
         "forgets in a restart which changes other nodes missed");
    CLIO_CO_RETURN;
  }
  if (!config_.handoff_log_path_.empty()) CLIO_CO_RETURN;
  auto m = GetCoreClient()->AsyncMonitor(clio::run::PoolQuery::Local(),
                                         "metadata_log_path");
  CLIO_CO_AWAIT(m);
  std::string base;
  for (const auto &r : m->results_) base = r.second;
  if (m->GetReturnCode() == 0 && !base.empty()) {
    config_.handoff_log_path_ = base + ".handoff_" + pool_id_.ToString();
    HLOG(kInfo, "replication: handoff_log_path is not set, using {}",
         config_.handoff_log_path_);
    CLIO_CO_RETURN;
  }
  HLOG(kWarning, "replication: handoff_log_path is not set and the pool below "
       "has no metadata_log_path. If this node restarts while another one is "
       "down, the other one never gets the changes made here in its place");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::OpenHandoffLog() {
  const clio::run::u64 wall_ms = clio::cte::core::GetWallTimeNs() / 1000000;
  std::lock_guard<std::mutex> g(handoff_mu_);
  if (config_.handoff_log_path_.empty()) {
    change_ids_.Start(container_id_, 0, wall_ms);
    return;
  }
  const std::string path =
      config_.handoff_log_path_ + "." + std::to_string(container_id_);
  if (!handoff_log_.Open(path, /*discard=*/!is_restart_)) {
    change_ids_.Start(container_id_, 0, wall_ms);
    HLOG(kError, "replication: cannot open handoff log {}. If this node "
         "restarts while another one is down, the other one never gets the "
         "changes made here in its place", path);
    return;
  }
  clio::run::u64 last_boot = 0;
  const size_t n = handoff_log_.Replay(
      [this, &last_boot](clio::run::u32 type, const std::string &p) {
        size_t off = 0;
        if (type == kHandoffBoot) {
          GetInt(p, &off, &last_boot);
        } else if (is_restart_) {  // a fresh start discards the changes
          ReplayHandoffLocked(type, p);
        }
      });
  change_ids_.Start(container_id_, last_boot, wall_ms);
  size_t pending = 0;
  for (auto &kv : handoff_) {
    for (auto &ent : kv.second) {
      if (ent.second.id_.IsNull()) ent.second.id_ = change_ids_.Next();
      ++pending;
    }
  }
  HLOG(kInfo, "replication: replayed {} handoff records, {} change(s) still "
       "to hand back", n, pending);
  CompactHandoffLogLocked();
}

void Runtime::ReplayHandoffLocked(clio::run::u32 type, const std::string &p) {
  size_t off = 0;
  clio::run::u32 owner = 0, major = 0, minor = 0;
  clio::run::u64 wall_ns = 0;
  std::uint8_t flags = 0;
  std::vector<WrittenRange> ranges;
  HandoffEntry e;
  if (!GetInt(p, &off, &owner) || !GetInt(p, &off, &flags) ||
      !GetInt(p, &off, &major) || !GetInt(p, &off, &minor)) {
    return;
  }
  if ((flags & kTimed) != 0 &&
      (!GetInt(p, &off, &wall_ns) || !GetInt(p, &off, &e.cover_))) {
    return;
  }
  if ((flags & kNamed) != 0 &&
      (!GetInt(p, &off, &e.id_.boot_) || !GetInt(p, &off, &e.id_.seq_) ||
       !GetRanges(p, &off, &ranges))) {
    return;
  }
  e.timed_ = wall_ns != 0;
  if (e.timed_) e.at_ = SteadyOf(wall_ns);
  e.tag_ = TagId(major, minor);
  e.name_ = p.substr(off);
  e.deleted_ = (flags & kDeleted) != 0;
  e.meta_ = (flags & kMeta) != 0;
  const std::string key = BlobKey(e.tag_, e.name_);
  if (type == kHandoffNote) {
    handoff_[owner][key] = e;
    return;
  }
  auto it = handoff_.find(owner);
  if (it == handoff_.end()) return;
  auto ent = it->second.find(key);
  if (ent != it->second.end() && ent->second.deleted_ == e.deleted_ &&
      ent->second.id_ == e.id_) {
    it->second.erase(ent);
  }
  if (it->second.empty()) handoff_.erase(it);
}

void Runtime::LogHandoff(clio::run::u32 type, clio::run::u32 owner,
                         const HandoffEntry &e) {
  if (!handoff_log_.IsOpen()) return;
  handoff_log_.Append(type, Encode(owner, e));
}

void Runtime::CompactHandoffLogLocked() {
  if (!handoff_log_.IsOpen()) return;
  std::vector<std::pair<clio::run::u32, std::string>> recs(1);
  recs[0].first = kHandoffBoot;
  PutInt<clio::run::u64>(&recs[0].second, change_ids_.Boot());
  for (const auto &kv : handoff_) {
    for (const auto &ent : kv.second) {
      recs.emplace_back(kHandoffNote, Encode(kv.first, ent.second));
    }
  }
  if (!handoff_log_.Rewrite(recs)) {
    HLOG(kError, "replication: handoff log compaction failed");
  }
}

}  // namespace clio::cte::replication
