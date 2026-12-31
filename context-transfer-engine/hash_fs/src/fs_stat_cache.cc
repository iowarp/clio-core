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
#include <clio_cte/hash_fs/fs_canonical.h>
#include <clio_cte/hash_fs/fs_stat_cache.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <functional>
#include <mutex>
#include <utility>

namespace clio::cte::hash_fs {

namespace {
using clio::run::u32;
using clio::run::u64;

/** @return this process's steady clock in ms */
u64 NowMs() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now()
                                  .time_since_epoch()).count());
}
}  // namespace

StatCache::StatCache(Client *client, KeepFn keep,
                     clio::cte::fs::DropPagesFn drop_pages,
                     std::function<std::vector<u64>()> open_files)
    : client_(client), keep_(std::move(keep)),
      drop_pages_(std::move(drop_pages)), open_files_(std::move(open_files)),
      holder_(*client,
              [this](const std::vector<LeaseRevoke> &r) { OnRevokes(r); }) {
  holder_.Start();
  renewer_ = std::thread([this] { RenewLoop(); });
}

void StatCache::Stop() {
  {
    std::lock_guard<std::mutex> g(renew_mu_);
    renew_stop_ = true;
  }
  renew_cv_.notify_all();
  if (renewer_.joinable()) renewer_.join();
  holder_.Stop();
  std::unique_lock<std::shared_mutex> g(mu_);
  DropAllLocked({++own_seq_, 0, 0});
}

void StatCache::RenewLoop() {
  // Three tries within a lease.
  constexpr auto kPeriod = std::chrono::milliseconds(kMaxDaemonLeaseMs / 4);
  constexpr size_t kBatch = 1024;
  while (true) {
    {
      std::unique_lock<std::mutex> l(renew_mu_);
      renew_cv_.wait_for(l, kPeriod,
                         [this] { return renew_now_ || renew_stop_; });
      if (renew_stop_) return;
      renew_now_ = false;
    }
    const std::vector<u64> ids = open_files_();
    for (size_t i = 0; i < ids.size(); i += kBatch) {
      const size_t end = std::min(ids.size(), i + kBatch);
      holder_.Lease(kLeasePages, {ids.begin() + i, ids.begin() + end});
    }
  }
}

std::string StatCache::Key(u64 dir, const std::string &name) {
  // Folded: a revoke names the canonical spelling, whatever was looked up.
  std::string k(reinterpret_cast<const char *>(&dir), sizeof(dir));
  return k + FsFold(name);
}

bool StatCache::Split(const std::string &path, std::vector<std::string> *out) {
  if (path.empty() || path[0] != '/') return false;
  for (size_t i = 0; i < path.size();) {
    size_t end = path.find('/', i);
    if (end == std::string::npos) end = path.size();
    if (end > i) {
      out->push_back(path.substr(i, end - i));
      if (out->back() == "." || out->back() == "..") return false;
    }
    i = end + 1;
  }
  return true;
}

StatCache::Begun StatCache::Begin() {
  std::shared_lock<std::shared_mutex> g(mu_);
  return {own_seq_, NowMs()};
}

bool StatCache::ChangedLocked(const Mark &m, const Begun &b, u64 seq) const {
  if (m.own > b.own) return true;
  // A revoke older than a lease cannot concern a lease still running; it is
  // ignored so a restarted runtime's sequence, which begins again, does not
  // look older than it forever.
  return m.revoke > seq && NowMs() < m.revoke_ms + kMaxDaemonLeaseMs;
}

bool StatCache::StatRevokedLocked(const Mark &m, u64 seq) const {
  return m.stat > seq && NowMs() < m.stat_ms + kMaxDaemonLeaseMs;
}

bool StatCache::FindName(u64 dir, const std::string &name, Name *out) {
  std::shared_lock<std::shared_mutex> g(mu_);
  auto it = names_.find(Key(dir, name));
  if (it == names_.end() || it->second.name != name ||
      it->second.until_ms <= NowMs()) {
    return false;
  }
  *out = it->second;
  return true;
}

bool StatCache::FindAttr(u64 id, Item *out) {
  std::shared_lock<std::shared_mutex> g(mu_);
  auto it = attrs_.find(id);
  if (it == attrs_.end() || !it->second.sized ||
      it->second.until_ms <= NowMs()) {
    return false;
  }
  *out = it->second.item;
  return true;
}

void StatCache::TrimLocked() {
  if (names_.size() < kMaxItems && attrs_.size() < kMaxItems) return;
  const u64 now = NowMs();
  for (auto it = names_.begin(); it != names_.end();) {
    it = it->second.until_ms <= now ? names_.erase(it) : std::next(it);
  }
  for (auto it = attrs_.begin(); it != attrs_.end();) {
    it = it->second.until_ms <= now ? attrs_.erase(it) : std::next(it);
  }
  // Still nearly full: start over rather than scan again at every insert.
  if (names_.size() > kMaxItems / 4 * 3) names_.clear();
  if (attrs_.size() > kMaxItems / 4 * 3) attrs_.clear();
}

void StatCache::Keep(const Begun &b, const GetattrTask &t, u64 dir,
                     const std::string &name, const Item &item, bool sized) {
  std::unique_lock<std::shared_mutex> g(mu_);
  if (ChangedLocked(all_mark_, b, t.grant_seq_)) return;
  TrimLocked();
  if (dir != 0 && t.name_ms_ != 0) {
    const std::string key = Key(dir, name);
    const Mark &m = name_marks_[std::hash<std::string>()(key) % kBuckets];
    if (!ChangedLocked(m, b, t.grant_seq_)) {
      names_[key] = Name{name, item.id, item.is_dir, item.is_symlink,
                         b.at_ms + t.name_ms_};
    }
  }
  if (item.id == 0 || t.attr_ms_ == 0) return;
  const Mark &m = attr_marks_[std::hash<u64>()(item.id) % kBuckets];
  if (!ChangedLocked(m, b, t.grant_seq_)) {
    attrs_[item.id] = Attr{item, sized && !StatRevokedLocked(m, t.grant_seq_),
                           b.at_ms + t.attr_ms_};
  }
}

int StatCache::FetchName(u64 dir, const std::string &name, Item *out) {
  const Begun b = Begin();
  auto t = client_->AsyncGetattrLeased(
      FsDirIdPath(dir, name), holder_.Id(),
      kGetattrLeaseAttr | kGetattrLeaseName, kMaxDaemonLeaseMs, dir, name);
  t.Wait();
  if (t->GetReturnCode() != 0) return Client::ErrnoOf(t->GetReturnCode());
  if (t->exists_ == 0) {
    Keep(b, *t, dir, name, Item(), false);
    return ENOENT;
  }
  Client::FillItem(*t, out);
  // Without an inode number there is nothing to key the attributes by.
  if (out->id != 0) Keep(b, *t, dir, name, *out, keep_(out->id));
  return 0;
}

int StatCache::StatId(u64 id, bool is_dir, Item *out) {
  if (FindAttr(id, out)) return 0;
  const Begun b = Begin();
  auto t = client_->AsyncGetattrLeased(
      is_dir ? FsDirIdPath(id) : FsIdStatPath(id), holder_.Id(),
      kGetattrLeaseAttr, kMaxDaemonLeaseMs);
  t.Wait();
  if (t->GetReturnCode() != 0) return Client::ErrnoOf(t->GetReturnCode());
  if (t->exists_ == 0) return ENOENT;
  Client::FillItem(*t, out);
  if (out->id == id) Keep(b, *t, 0, std::string(), *out, keep_(id));
  return 0;
}

StatCache::u64 StatCache::RootId(int *rc) {
  *rc = 0;
  {
    std::shared_lock<std::shared_mutex> g(mu_);
    if (root_id_ != 0) return root_id_;
  }
  auto t = client_->AsyncGetattr("/");
  t.Wait();
  *rc = t->GetReturnCode() != 0 ? Client::ErrnoOf(t->GetReturnCode())
        : t->exists_ == 0       ? ENOENT
                                : 0;
  if (*rc != 0) return 0;
  std::unique_lock<std::shared_mutex> g(mu_);
  root_id_ = t->ino_;  // the root is never replaced
  return root_id_;
}

int StatCache::Stat(const std::string &path, Item *out) {
  std::vector<std::string> parts;
  if (!Split(path, &parts)) return -1;
  int rc = 0;
  u64 dir = RootId(&rc);
  if (rc != 0) return rc;
  if (dir == 0) return -1;
  if (parts.empty()) return StatId(dir, true, out);
  for (size_t i = 0; i < parts.size(); ++i) {
    const bool last = i + 1 == parts.size();
    Name n;
    if (!FindName(dir, parts[i], &n)) {
      rc = FetchName(dir, parts[i], out);
      if (rc != 0 || last) return rc;
      n.id = out->id;
      n.is_dir = out->is_dir;
      n.is_symlink = out->is_symlink;
      if (n.id == 0) return -1;
    } else if (n.id == 0) {
      return ENOENT;
    } else if (last) {
      rc = StatId(n.id, n.is_dir, out);
      // Its inode is gone: the name was removed or replaced a moment ago.
      return rc == ENOENT ? FetchName(dir, parts[i], out) : rc;
    }
    if (n.is_symlink) return -1;
    if (!n.is_dir) return ENOTDIR;
    dir = n.id;
  }
  return -1;
}

bool StatCache::NoXattrs(const std::string &path) {
  std::vector<std::string> parts;
  if (!Split(path, &parts)) return false;
  std::shared_lock<std::shared_mutex> g(mu_);
  const u64 now = NowMs();
  u64 id = root_id_;
  for (const std::string &p : parts) {
    auto it = names_.find(Key(id, p));
    if (it == names_.end() || it->second.name != p ||
        it->second.until_ms <= now) {
      return false;
    }
    id = it->second.id;
  }
  auto a = attrs_.find(id);
  return id != 0 && a != attrs_.end() && a->second.until_ms > now &&
         !a->second.item.has_xattr;
}

void StatCache::DropAllLocked(Mark now) {
  names_.clear();
  attrs_.clear();
  all_mark_.own = std::max(all_mark_.own, now.own);
  if (now.revoke != 0) {
    all_mark_.revoke = now.revoke;
    all_mark_.revoke_ms = now.revoke_ms;
  }
}

void StatCache::OwnInodeLocked(u64 id) {
  attr_marks_[std::hash<u64>()(id) % kBuckets].own = own_seq_;
  attrs_.erase(id);
}

void StatCache::OwnInode(u64 id) {
  std::unique_lock<std::shared_mutex> g(mu_);
  ++own_seq_;
  OwnInodeLocked(id);
}

void StatCache::OwnWrite(u64 id) {
  std::unique_lock<std::shared_mutex> g(mu_);
  attr_marks_[std::hash<u64>()(id) % kBuckets].own = ++own_seq_;
  auto it = attrs_.find(id);
  if (it != attrs_.end()) it->second.sized = false;
}

void StatCache::OwnPath(const Begun &b, const std::string &path,
                        bool name_changed, bool name_new,
                        const LeaseGrants &grants,
                        const Item *file) {
  // Asked before mu_ is taken: it takes the client's descriptor lock.
  bool sized = file != nullptr && keep_(file->id);
  std::vector<std::string> parts;
  const bool plain = Split(path, &parts) && !parts.empty();
  std::unique_lock<std::shared_mutex> g(mu_);
  u64 dir = 0, id = root_id_;
  std::string key;
  bool known = plain && id != 0;
  for (size_t i = 0; known && i < parts.size(); ++i) {
    dir = id;
    key = Key(dir, parts[i]);
    auto it = names_.find(key);
    known = it != names_.end() && it->second.until_ms > NowMs();
    if (known) id = it->second.id;  // 0: it did not exist before
    if (i + 1 == parts.size() && (name_new || grants.old_ino_ != 0)) {
      // The reply says which inode had the name, if any. The entry kept here
      // is mostly gone by now: its revoke comes before the reply.
      known = true;
      id = name_new ? 0 : grants.old_ino_;
    }
  }
  if (!known) {
    // Which inodes changed is not known here: keep nothing read before now.
    DropAllLocked({++own_seq_, 0, 0});
    return;
  }
  // What the grants cover is kept only if nothing else changed it since the
  // change was sent: judged by the marks from before this change's own.
  const auto unchanged = [&](const Mark &m) {
    return !ChangedLocked(m, b, grants.seq_);
  };
  const bool all_ok = unchanged(all_mark_);
  LeaseGrants keep = grants;
  if (!all_ok || !unchanged(attr_marks_[std::hash<u64>()(dir) % kBuckets])) {
    keep.dir_ms_ = 0;
  }
  Mark &nm = name_marks_[std::hash<std::string>()(key) % kBuckets];
  if (!all_ok || !unchanged(nm)) keep.name_ms_ = 0;
  if (!all_ok || file == nullptr ||
      !unchanged(attr_marks_[std::hash<u64>()(file->id) % kBuckets])) {
    keep.attr_ms_ = 0;
  }
  if (file != nullptr) {
    const Mark &m = attr_marks_[std::hash<u64>()(file->id) % kBuckets];
    sized = sized && !StatRevokedLocked(m, grants.seq_);
  }
  ++own_seq_;
  if (id != 0) OwnInodeLocked(id);
  if (!name_changed) return;
  OwnInodeLocked(dir);
  nm.own = own_seq_;
  names_.erase(key);
  KeepGrantsLocked(b, key, parts.back(), dir, keep, file, sized);
}

void StatCache::KeepGrantsLocked(const Begun &b, const std::string &key,
                                 const std::string &name, u64 dir,
                                 const LeaseGrants &g, const Item *file,
                                 bool sized) {
  TrimLocked();
  if (file != nullptr && file->id != 0) {
    if (g.name_ms_ != 0) {
      names_[key] = Name{name, file->id, file->is_dir, file->is_symlink,
                         b.at_ms + g.name_ms_};
    }
    if (g.attr_ms_ != 0) {
      Attr a{*file, sized, b.at_ms + g.attr_ms_};
      a.item.has_xattr = g.file_has_xattr_ != 0;
      attrs_[file->id] = a;
    }
  }
  if (g.dir_ms_ == 0 || g.dir_ino_ != dir) return;
  Client::NodeAttr d;
  d.is_dir = true;
  d.ino = g.dir_ino_;
  d.size = g.dir_size_;
  d.atime = g.dir_atime_;
  d.mtime = g.dir_mtime_;
  d.ctime = g.dir_ctime_;
  d.uid = g.dir_uid_;
  d.gid = g.dir_gid_;
  d.mode = g.dir_mode_;
  d.nlink = g.dir_nlink_;
  d.has_xattr = g.dir_has_xattr_ != 0;
  Attr a;
  Client::FillItem(d, &a.item);
  a.sized = true;
  a.until_ms = b.at_ms + g.dir_ms_;
  attrs_[dir] = a;
}

void StatCache::OnRevokes(const std::vector<LeaseRevoke> &revs) {
  const bool pages = std::any_of(
      revs.begin(), revs.end(), [](const LeaseRevoke &r) {
        return r.kind_ == kRevokeAll && r.id_ == kRevokePages;
      });
  if (pages && drop_pages_) drop_pages_(0);
  bool lost = false;
  for (const LeaseRevoke &r : revs) {
    if (r.kind_ == kRevokePagesOf && drop_pages_) drop_pages_(r.id_);
    lost = lost || r.kind_ == kRevokeAll;
  }
  if (lost) {
    std::lock_guard<std::mutex> l(renew_mu_);
    renew_now_ = true;
    renew_cv_.notify_all();
  }
  std::unique_lock<std::shared_mutex> g(mu_);
  const u64 now = NowMs();
  for (const LeaseRevoke &r : revs) {
    if (r.kind_ == kRevokeAttr) {
      Mark &m = attr_marks_[std::hash<u64>()(r.id_) % kBuckets];
      m.revoke = r.seq_;
      m.revoke_ms = now;
      attrs_.erase(r.id_);
    } else if (r.kind_ == kRevokeStat) {
      Mark &m = attr_marks_[std::hash<u64>()(r.id_) % kBuckets];
      m.stat = r.seq_;
      m.stat_ms = now;
      auto it = attrs_.find(r.id_);
      if (it != attrs_.end()) it->second.sized = false;
    } else if (r.kind_ == kRevokeEntry) {
      const std::string key = Key(r.id_, r.name_);
      Mark &m = name_marks_[std::hash<std::string>()(key) % kBuckets];
      m.revoke = r.seq_;
      m.revoke_ms = now;
      names_.erase(key);
    } else if (r.kind_ != kRevokePagesOf) {
      DropAllLocked({0, r.seq_, now});  // everything, or a whole directory
    }
  }
}

}  // namespace clio::cte::hash_fs
