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
 * Daemon leases at a hash_fs container (fs_lease.h): the lease tables, the
 * revokes queued by the Bump hooks, the long poll that delivers them, and
 * the revoke-before-ack wait every task runs before it completes.
 */
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/hash_fs/hash_fs_runtime.h>

namespace clio::cte::hash_fs {

namespace {
/**
 * Whether a change skips waiting for the ack of the daemon it came from
 * (default yes). CLIO_HASH_FS_LEASE_SKIP_ORIGIN=0 makes it wait too: for a
 * test whose lease holder shares a process with the client making changes.
 * @return true to skip the origin daemon
 */
bool SkipOriginAck() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_HASH_FS_LEASE_SKIP_ORIGIN");
    return e == nullptr || std::string(e) != "0";
  }();
  return v;
}
/** A daemon silent this long, holding no lease, is forgotten. */
constexpr clio::run::u64 kDaemonIdleMs = 3ull * kMaxDaemonLeaseMs;
/** A revoke-before-ack wait longer than this is logged. */
constexpr clio::run::u64 kSlowRevokeMs = 2000;
}  // namespace

namespace {
/** Revokes queued, by [kind][owed][own] (CLIO_HASH_FS_STATS_S). */
std::atomic<clio::run::u64> g_revoke_counts[7][2][2];
}  // namespace

std::string RevokeCountsLine() {
  std::string line;
  for (int k = 1; k < 7; ++k) {
    for (int o = 0; o < 2; ++o) {
      for (int w = 0; w < 2; ++w) {
        const clio::run::u64 n = g_revoke_counts[k][o][w].exchange(0);
        if (n == 0) continue;
        line += " k" + std::to_string(k) + (o ? "owed" : "free") +
                (w ? "own" : "other") + "=" + std::to_string(n);
      }
    }
  }
  return line;
}

void Runtime::QueueRevokeLocked(clio::run::u64 daemon, clio::run::u32 kind,
                                clio::run::u64 id, const std::string &name,
                                clio::run::u64 until, bool owe) {
  auto it = daemons_.find(daemon);
  if (it == daemons_.end()) return;  // it left: nothing to tell
  LeaseRevoke r;
  r.seq_ = revoke_seq_.load(std::memory_order_relaxed) + 1;
  r.kind_ = kind;
  r.id_ = id;
  r.name_ = name;
  r.until_ms_ = until;
  // Owed by the task whose change this is: it waits for the ack (Run).
  const clio::run::Task *cur = clio::run::GetCurrentTask().get();
  // Subtasks keep the root's TaskId: a change from this very daemon.
  const DaemonLeases &d = it->second;
  r.own_ = (cur != nullptr && d.pid_ != 0 && cur->task_id_.pid_ == d.pid_ &&
            cur->task_id_.node_id_ == d.node_) ? 1u : 0u;
  const clio::run::u64 seq = r.seq_;
  if (kind < 7) {
    g_revoke_counts[kind][owe && cur != nullptr ? 1 : 0][r.own_ ? 1 : 0]
        .fetch_add(1, std::memory_order_relaxed);
  }
  it->second.queue_.push_back(std::move(r));
  // Published after the record is queued: a task that sees the new mark
  // finds the record when it takes lease_mu_.
  revoke_seq_.store(seq, std::memory_order_release);
  if (cur != nullptr && owe) task_revokes_[cur].push_back(seq);
}

std::vector<clio::run::u64> Runtime::TakeTaskRevokes(
    const clio::run::Task *task) {
  std::lock_guard<std::mutex> g(lease_mu_);
  auto it = task_revokes_.find(task);
  if (it == task_revokes_.end()) return {};
  std::vector<clio::run::u64> out = std::move(it->second);
  task_revokes_.erase(it);
  // Sorted for RevokesPendingLocked's binary search (an earlier unwaited
  // revoke may be owed after newer ones).
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

void Runtime::OwePendingAttrRevokesLocked(clio::run::u64 id) {
  const clio::run::Task *cur = clio::run::GetCurrentTask().get();
  if (cur == nullptr) return;
  for (auto &[daemon, d] : daemons_) {
    for (const LeaseRevoke &r : d.queue_) {
      if ((r.kind_ == kRevokeAttr || r.kind_ == kRevokeStat) && r.id_ == id &&
          r.seq_ > d.acked_) {
        task_revokes_[cur].push_back(r.seq_);
      }
    }
  }
}

void Runtime::RevokeAttrLeases(clio::run::u64 id, bool owe) {
  std::lock_guard<std::mutex> g(lease_mu_);
  // A change that waits also waits for an earlier unwaited revoke of the
  // same attributes not yet acked: that daemon's lease is already gone from
  // the table, but its kernel may still hold what the revoke drops.
  if (owe) OwePendingAttrRevokesLocked(id);
  const clio::run::u64 now = SteadyMs();
  for (auto *table : {&attr_leases_, &xattr_leases_}) {
    auto it = table->find(id);
    if (it == table->end()) continue;
    for (const auto &[daemon, until] : it->second) {
      if (until > now) {
        QueueRevokeLocked(daemon, kRevokeAttr, id, "", until, owe);
      }
    }
    table->erase(it);  // revoked: the daemon leases it again to cache it
  }
}

void Runtime::RevokeStatLeases(clio::run::u64 id) {
  std::lock_guard<std::mutex> g(lease_mu_);
  OwePendingAttrRevokesLocked(id);  // as RevokeAttrLeases
  auto it = attr_leases_.find(id);
  if (it == attr_leases_.end()) return;
  const clio::run::u64 now = SteadyMs();
  LeaseHolders &left = xattr_leases_[id];
  for (const auto &[daemon, until] : it->second) {
    if (until <= now) continue;
    QueueRevokeLocked(daemon, kRevokeStat, id, "", until);
    left[daemon] = until;
  }
  if (left.empty()) xattr_leases_.erase(id);
  attr_leases_.erase(it);
}

void Runtime::GrantAttrLeaseLocked(clio::run::u64 id, clio::run::u64 daemon,
                                   clio::run::u64 until) {
  attr_leases_[id][daemon] = until;
  auto it = xattr_leases_.find(id);
  if (it == xattr_leases_.end()) return;
  it->second.erase(daemon);  // the new lease covers that answer too
  if (it->second.empty()) xattr_leases_.erase(it);
}

void Runtime::CheckPageWatch(clio::run::u64 id,
                             const clio::cte::fs::DataMark &mark) {
  if (!page_watch_live_.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> g(lease_mu_);
  auto it = page_watch_.find(id);
  if (it == page_watch_.end()) return;
  const clio::run::u64 now = SteadyMs();
  for (auto &[daemon, w] : it->second) {
    const clio::run::u64 foreign = mark.ForeignTo(w.client_);
    if (foreign <= w.seen_) continue;
    w.seen_ = foreign;
    if (w.until_ > now) {
      QueueRevokeLocked(daemon, kRevokePagesOf, id, "", w.until_);
    }
  }
}

void Runtime::PrunePageWatchLocked(clio::run::u64 now) {
  for (auto it = page_watch_.begin(); it != page_watch_.end();) {
    for (auto w = it->second.begin(); w != it->second.end();) {
      w = w->second.until_ <= now ? it->second.erase(w) : std::next(w);
    }
    it = it->second.empty() ? page_watch_.erase(it) : std::next(it);
  }
}

clio::run::TaskResume Runtime::WatchPages(clio::run::u64 daemon,
                                          clio::run::u64 client,
                                          std::vector<clio::run::u64> ids,
                                          clio::run::u64 seen) {
  CLIO_TASK_BODY_BEGIN
  {
    std::lock_guard<std::mutex> g(lease_mu_);
    const clio::run::u64 now = SteadyMs();
    if (seen == ~0ull) PrunePageWatchLocked(now);
    daemons_[daemon].last_seen_ms_ = now;
    for (clio::run::u64 id : ids) {
      PageWatch &w = page_watch_[id][daemon];
      // A lease that still runs keeps what its pages reflect: the file is
      // open already, and an open keeps its pages. One that ran out proves
      // nothing: 0 has the check below report any change by others.
      if (w.until_ <= now) w.seen_ = seen == ~0ull ? 0 : seen;
      w.client_ = client;
      w.until_ = now + kMaxDaemonLeaseMs;
    }
    page_watch_live_.store(true, std::memory_order_release);
  }
  // A change made since the caller learned `seen`, or one this container was
  // not told of. The stat also keeps it registered with the file's home,
  // which sends it the changes made on other nodes.
  for (clio::run::u64 id : ids) {
    FsResp sr;
    CLIO_CO_AWAIT(StatInode(id, sr));
    if (sr.rc_ == 0) {
      CheckPageWatch(id, sr.attr_.mark_);
    } else if (sr.rc_ != ENOENT) {
      // Nobody can say: a read must ask, and fail if it has to.
      std::lock_guard<std::mutex> g(lease_mu_);
      QueueRevokeLocked(daemon, kRevokePagesOf, id, "",
                        SteadyMs() + kMaxDaemonLeaseMs, /*owe=*/false);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RevokeNameLeaseLocked(clio::run::u64 dir,
                                    const std::string &key,
                                    clio::run::u64 now) {
  auto d = name_leases_.find(dir);
  if (d == name_leases_.end()) return;
  auto n = d->second.find(key);
  if (n == d->second.end()) return;
  for (const auto &[daemon, until] : n->second) {
    if (until > now) QueueRevokeLocked(daemon, kRevokeEntry, dir, key, until);
  }
  d->second.erase(n);  // revoked: the daemon leases it again to cache it
  if (d->second.empty()) name_leases_.erase(d);
}

void Runtime::RevokeEntryLeases(clio::run::u64 dir, const std::string &key) {
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  RevokeNameLeaseLocked(dir, key, now);
  auto it = entry_leases_.find(dir);
  if (it == entry_leases_.end()) return;
  for (auto h = it->second.begin(); h != it->second.end();) {
    if (h->second <= now) {
      h = it->second.erase(h);
      continue;
    }
    QueueRevokeLocked(h->first, kRevokeEntry, dir, key, h->second);
    ++h;
  }
  if (it->second.empty()) entry_leases_.erase(it);
}

void Runtime::RevokeDirLeases(clio::run::u64 dir) {
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  // Each holder of either lease gets one kRevokeDir, owed until the later
  // of its two leases ends.
  std::unordered_map<clio::run::u64, clio::run::u64> owed;
  for (auto *table : {&attr_leases_, &xattr_leases_, &entry_leases_}) {
    auto it = table->find(dir);
    if (it == table->end()) continue;
    for (const auto &[daemon, until] : it->second) {
      if (until > now) owed[daemon] = std::max(owed[daemon], until);
    }
    table->erase(it);
  }
  auto names = name_leases_.find(dir);
  if (names != name_leases_.end()) {
    for (const auto &[key, holders] : names->second) {
      for (const auto &[daemon, until] : holders) {
        if (until > now) owed[daemon] = std::max(owed[daemon], until);
      }
    }
    name_leases_.erase(names);
  }
  for (const auto &[daemon, until] : owed) {
    QueueRevokeLocked(daemon, kRevokeDir, dir, "", until);
  }
}

void Runtime::RevokeAllPages() {
  RevokeAllLeases();
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 until = SteadyMs() + kMaxDaemonLeaseMs;
  std::vector<clio::run::u64> ids;
  for (const auto &d : daemons_) ids.push_back(d.first);
  for (clio::run::u64 id : ids) {
    QueueRevokeLocked(id, kRevokeAll, kRevokePages, "", until, false);
  }
}

void Runtime::RevokeAllLeases() {
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  // Each daemon's latest live lease: its kRevokeAll is owed until then.
  std::unordered_map<clio::run::u64, clio::run::u64> latest;
  // The kLeasePages stay: their holders renew them at once, which checks the
  // files against their homes.
  for (const auto &[id, watchers] : page_watch_) {
    for (const auto &[daemon, w] : watchers) {
      if (w.until_ > now) latest[daemon] = std::max(latest[daemon], w.until_);
    }
  }
  for (auto *table : {&attr_leases_, &xattr_leases_, &entry_leases_}) {
    for (const auto &[id, holders] : *table) {
      for (const auto &[daemon, until] : holders) {
        if (until > now) latest[daemon] = std::max(latest[daemon], until);
      }
    }
    table->clear();
  }
  for (const auto &[dir, names] : name_leases_) {
    for (const auto &[key, holders] : names) {
      for (const auto &[daemon, until] : holders) {
        if (until > now) latest[daemon] = std::max(latest[daemon], until);
      }
    }
  }
  name_leases_.clear();
  name_lease_ends_.clear();
  for (const auto &[daemon, until] : latest) {
    QueueRevokeLocked(daemon, kRevokeAll, 0, "", until);
  }
}

void Runtime::PruneRevokesLocked(DaemonLeases &d, clio::run::u64 now) {
  auto &q = d.queue_;
  q.erase(std::remove_if(q.begin(), q.end(),
                         [&](const LeaseRevoke &r) {
                           return r.seq_ <= d.acked_ || r.until_ms_ <= now;
                         }),
          q.end());
}

bool Runtime::RevokesPendingLocked(const std::vector<clio::run::u64> &seqs,
                                   clio::run::u32 pid, clio::run::u32 node) {
  const clio::run::u64 now = SteadyMs();
  bool pending = false;
  for (auto &[daemon, d] : daemons_) {
    PruneRevokesLocked(d, now);
    if (pid != 0 && d.pid_ == pid && d.node_ == node && SkipOriginAck()) {
      continue;  // the change came from this daemon
    }
    for (const LeaseRevoke &r : d.queue_) {
      if (std::binary_search(seqs.begin(), seqs.end(), r.seq_)) {
        pending = true;
        break;
      }
    }
  }
  return pending;
}

clio::run::TaskResume Runtime::AwaitRevokes(std::vector<clio::run::u64> seqs,
                                            clio::run::u32 pid,
                                            clio::run::u32 node) {
  CLIO_TASK_BODY_BEGIN
  const auto t0 = std::chrono::steady_clock::now();
  bool warned = false;
  while (true) {
    {
      std::lock_guard<std::mutex> g(lease_mu_);
      if (!RevokesPendingLocked(seqs, pid, node)) break;
    }
    // Poll like PushToHolders: an eighth of the time waited so far,
    // clamped to [25 us, 20 ms], notices a prompt ack within 1/8 of its
    // latency and backs off from a daemon that is not answering.
    const double waited_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    if (!warned && waited_us > kSlowRevokeMs * 1000.0) {
      warned = true;
      HLOG(kWarning, "hash_fs: a change waited {} ms for daemons to ack "
           "lease revokes (bounded by their leases)",
           static_cast<clio::run::u64>(waited_us / 1000.0));
    }
    CLIO_CO_AWAIT(clio::run::yield(std::clamp(waited_us / 8.0, 25.0,
                                              20000.0)));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::AcksAfterRevokes(clio::run::u32 method,
                               clio::run::shared_ptr<clio::run::Task> &task) {
  switch (method) {
    case Method::kLease:
    case Method::kLeasePoll:
    case Method::kMonitor:
    case Method::kGetattr:
    case Method::kRead:
    case Method::kReaddir:
    case Method::kReaddirRange:
    case Method::kStatSize:
    case Method::kReadlink:
    case Method::kGetxattr:
    case Method::kListxattr:
      return false;
    case Method::kShardOp: {
      const clio::run::u32 op = task.template Cast<ShardOpTask>()->op_;
      return op != kTableFetch && op != kShardInodeStat &&
             op != kTableBgImage && op != kTableBgFlush &&
             op != kShardRenew && op != kShardRenewTick &&
             op != kShardPurgeDrain && op != kShardPurgeHeld &&
             op != kShardSysTags;
    }
    default:
      return true;
  }
}

void Runtime::DropDaemonLocked(clio::run::u64 daemon) {
  for (auto *table : {&attr_leases_, &xattr_leases_, &entry_leases_}) {
    for (auto it = table->begin(); it != table->end();) {
      it->second.erase(daemon);
      it = it->second.empty() ? table->erase(it) : std::next(it);
    }
  }
  for (auto d = name_leases_.begin(); d != name_leases_.end();) {
    for (auto n = d->second.begin(); n != d->second.end();) {
      n->second.erase(daemon);
      n = n->second.empty() ? d->second.erase(n) : std::next(n);
    }
    d = d->second.empty() ? name_leases_.erase(d) : std::next(d);
  }
  for (auto &[id, watchers] : page_watch_) watchers.erase(daemon);
  daemons_.erase(daemon);
}

void Runtime::PruneNameLeasesLocked(clio::run::u64 now) {
  while (!name_lease_ends_.empty() && name_lease_ends_.front().until_ <= now) {
    const NameLeaseEnd &e = name_lease_ends_.front();
    auto d = name_leases_.find(e.dir_);
    if (d != name_leases_.end()) {
      auto n = d->second.find(e.key_);
      if (n != d->second.end()) {
        auto h = n->second.find(e.daemon_);
        // Extended since: a later grant's end is further back in the queue.
        if (h != n->second.end() && h->second <= now) n->second.erase(h);
        if (n->second.empty()) d->second.erase(n);
      }
      if (d->second.empty()) name_leases_.erase(d);
    }
    name_lease_ends_.pop_front();
  }
}

clio::run::u32 Runtime::NameLeaseLocked(LeaseTask *task, clio::run::u64 now) {
  clio::run::u64 dir = 0;
  std::string name;
  if (!DecodeLeaseName(task->ids_.str(), &dir, &name)) return EINVAL;
  const std::string key = FsCanonicalName(name, case_insensitive_);
  if (task->op_ == kLeaseRelease) {
    auto d = name_leases_.find(dir);
    if (d == name_leases_.end()) return 0;
    auto n = d->second.find(key);
    if (n != d->second.end()) {
      n->second.erase(task->daemon_);
      if (n->second.empty()) d->second.erase(n);
    }
    if (d->second.empty()) name_leases_.erase(d);
    return 0;
  }
  task->granted_ms_ =
      GrantNameLeaseLocked(task->daemon_, dir, name, task->ms_, now);
  return 0;
}

void Runtime::GrantGetattrLease(GetattrTask *task, clio::run::u64 id) {
  if (task->lease_daemon_ == 0 ||
      (task->lease_flags_ & kGetattrLeaseAttr) == 0) {
    return;
  }
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  daemons_[task->lease_daemon_].last_seen_ms_ = now;
  const clio::run::u32 ms =
      std::clamp<clio::run::u32>(task->lease_ms_, 1u, kMaxDaemonLeaseMs);
  GrantAttrLeaseLocked(id, task->lease_daemon_, now + ms);
  task->attr_ms_ = ms;
  // The earliest grant of the task: its name lease, when it took one first
  // (GrantGetattrNameLease runs before the name is read).
  if (task->name_ms_ == 0) {
    task->grant_seq_ = revoke_seq_.load(std::memory_order_relaxed);
  }
  leases_live_.store(true, std::memory_order_release);
}

clio::run::u32 Runtime::GrantNameLeaseLocked(clio::run::u64 daemon,
                                             clio::run::u64 dir,
                                             const std::string &name,
                                             clio::run::u32 ms,
                                             clio::run::u64 now) {
  ms = std::clamp<clio::run::u32>(ms, 1u, kMaxDaemonLeaseMs);
  const std::string key = FsCanonicalName(name, case_insensitive_);
  name_leases_[dir][key][daemon] = now + ms;
  name_lease_ends_.push_back({now + ms, dir, daemon, key});
  leases_live_.store(true, std::memory_order_release);
  return ms;
}

void Runtime::GrantGetattrNameLease(GetattrTask *task) {
  if (task->lease_daemon_ == 0 ||
      (task->lease_flags_ & kGetattrLeaseName) == 0) {
    return;
  }
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  daemons_[task->lease_daemon_].last_seen_ms_ = now;
  PruneNameLeasesLocked(now);
  task->name_ms_ = GrantNameLeaseLocked(task->lease_daemon_, task->lease_dir_,
                                        task->lease_name_.str(),
                                        task->lease_ms_, now);
  task->grant_seq_ = revoke_seq_.load(std::memory_order_relaxed);
}

void Runtime::GrantChangeLeases(clio::run::u64 daemon, clio::run::u32 ms,
                                clio::run::u64 dir, const std::string &leaf,
                                clio::run::u64 file, LeaseGrants *out) {
  std::lock_guard<std::mutex> g(lease_mu_);
  const clio::run::u64 now = SteadyMs();
  daemons_[daemon].last_seen_ms_ = now;
  PruneNameLeasesLocked(now);
  // Every revoke the change queued (this task's, and any applied to this
  // container's copies before it) is numbered at or below this: the reads
  // that follow the grant see those changes.
  out->seq_ = revoke_seq_.load(std::memory_order_relaxed);
  // A removed name gets none: the kernel drops the dentry's timeout after
  // an unlink (fuse_invalidate_entry_cache), so it could not use one.
  if (file != 0) {
    out->name_ms_ = GrantNameLeaseLocked(daemon, dir, leaf, ms, now);
  }
  const clio::run::u32 lms =
      std::clamp<clio::run::u32>(ms, 1u, kMaxDaemonLeaseMs);
  GrantAttrLeaseLocked(dir, daemon, now + lms);
  out->dir_ms_ = lms;
  if (file != 0) {
    GrantAttrLeaseLocked(file, daemon, now + lms);
    out->attr_ms_ = lms;
  }
  leases_live_.store(true, std::memory_order_release);
}

clio::run::TaskResume Runtime::Lease(clio::run::shared_ptr<LeaseTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->granted_ms_ = 0;
  if (task->kind_ == kLeaseName && task->op_ != kLeaseReleaseAll) {
    std::lock_guard<std::mutex> g(lease_mu_);
    const clio::run::u64 now = SteadyMs();
    daemons_[task->daemon_].last_seen_ms_ = now;
    PruneNameLeasesLocked(now);
    const clio::run::u32 rc = NameLeaseLocked(task.get(), now);
    if (rc != 0) task->SetReturnCode(rc);
    CLIO_CO_RETURN;
  }
  std::vector<clio::run::u64> ids;
  if (!DecodeLeaseIds(task->ids_.str(), &ids) ||
      (task->kind_ != kLeaseAttr && task->kind_ != kLeaseEntries &&
       task->kind_ != kLeasePages)) {
    task->SetReturnCode(EINVAL);
    CLIO_CO_RETURN;
  }
  if (task->kind_ == kLeasePages) {
    if (task->op_ != kLeaseGrant) {  // they run out by themselves
      task->SetReturnCode(EINVAL);
      CLIO_CO_RETURN;
    }
    CLIO_CO_AWAIT(WatchPages(
        task->daemon_,
        clio::cte::fs::ClientOf(task->task_id_.pid_, task->task_id_.node_id_),
        ids, ~0ull));
    task->granted_ms_ = kMaxDaemonLeaseMs;
    CLIO_CO_RETURN;
  }
  {
    std::lock_guard<std::mutex> g(lease_mu_);
    const clio::run::u64 now = SteadyMs();
    if (task->op_ == kLeaseReleaseAll) {
      DropDaemonLocked(task->daemon_);
      CLIO_CO_RETURN;
    }
    daemons_[task->daemon_].last_seen_ms_ = now;
    auto &table = task->kind_ == kLeaseAttr ? attr_leases_ : entry_leases_;
    if (task->op_ == kLeaseRelease) {
      for (clio::run::u64 id : ids) {
        for (auto *t : {&table, &xattr_leases_}) {
          if (t == &xattr_leases_ && task->kind_ != kLeaseAttr) continue;
          auto it = t->find(id);
          if (it == t->end()) continue;
          it->second.erase(task->daemon_);
          if (it->second.empty()) t->erase(it);
        }
      }
      CLIO_CO_RETURN;
    }
    const clio::run::u32 ms =
        std::clamp<clio::run::u32>(task->ms_, 1u, kMaxDaemonLeaseMs);
    for (clio::run::u64 id : ids) {
      if (task->kind_ == kLeaseAttr) {
        GrantAttrLeaseLocked(id, task->daemon_, now + ms);
      } else {
        table[id][task->daemon_] = now + ms;
      }
    }
    task->granted_ms_ = ms;
    leases_live_.store(true, std::memory_order_release);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::CollectRevokesLocked(clio::run::u64 daemon, clio::run::u64 ack,
                                   std::vector<LeaseRevoke> *out) {
  const clio::run::u64 now = SteadyMs();
  DaemonLeases &d = daemons_[daemon];
  d.last_seen_ms_ = now;
  d.acked_ = std::max(d.acked_, ack);
  PruneRevokesLocked(d, now);
  out->assign(d.queue_.begin(), d.queue_.end());
  // Forget daemons that went silent and hold nothing (their leases ended).
  for (auto it = daemons_.begin(); it != daemons_.end();) {
    if (it->first != daemon && it->second.queue_.empty() &&
        now > it->second.last_seen_ms_ + kDaemonIdleMs) {
      const clio::run::u64 gone = it->first;
      ++it;
      DropDaemonLocked(gone);
    } else {
      ++it;
    }
  }
}

clio::run::TaskResume Runtime::LeasePoll(
    clio::run::shared_ptr<LeasePollTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const auto t0 = std::chrono::steady_clock::now();
    const double wait_us =
        std::min<clio::run::u32>(task->wait_ms_, kMaxLeasePollMs) * 1000.0;
    clio::run::u64 ack = task->ack_seq_;
    std::vector<LeaseRevoke> revs;
    while (true) {
      {
        std::lock_guard<std::mutex> g(lease_mu_);
        CollectRevokesLocked(task->daemon_, ack, &revs);
        DaemonLeases &d = daemons_[task->daemon_];
        d.pid_ = task->task_id_.pid_;
        d.node_ = task->task_id_.node_id_;
      }
      ack = 0;  // taken once
      const double waited_us = std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now() - t0).count();
      if (!revs.empty() || waited_us >= wait_us) break;
      // A revoke waits on this poll, so look often: every 50 us at first,
      // backing off to 1 ms while nothing comes.
      CLIO_CO_AWAIT(clio::run::yield(std::clamp(waited_us / 8.0, 50.0,
                                                1000.0)));
    }
    task->batch_ = clio::run::priv::string(CTP_MALLOC, EncodeRevokes(revs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
