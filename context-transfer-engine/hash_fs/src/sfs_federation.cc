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

#include <clio_cte/hash_fs/sfs_federation.h>

#include <cerrno>

namespace clio::cte::hash_fs {

namespace sfs = clio::cte::single_fs;

namespace {

/**
 * FNV-1a over a parent id and a name: the placement hash. It must be the
 * same on every node and in every process, so it is spelled out here.
 * @param parent the parent directory's id
 * @param name one path component
 * @return the hash
 */
u64 PlacementHash(u64 parent, const std::string &name) {
  u64 h = 1469598103934665603ull;
  for (int i = 0; i < 8; ++i) {
    h ^= (parent >> (8 * i)) & 0xffu;
    h *= 1099511628211ull;
  }
  for (unsigned char c : name) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

/**
 * Copy a priv::string field's value in.
 * @param s the task field
 * @param v the value
 */
void SetName(clio::run::priv::string *s, const std::string &v) {
  *s = clio::run::priv::string(CLIO_PRIV_ALLOC, v);
}

}  // namespace

SfsFederation::SfsFederation(std::vector<Member> members, u32 local)
    : members_(std::move(members)), local_(local) {
  clients_.reserve(members_.size());
  for (const Member &m : members_) clients_.emplace_back(m.pool_);
}

SfsFederation SfsFederation::ForCluster(const clio::run::PoolId &pool, u32 n_nodes,
                          u32 this_node) {
  std::vector<Member> members;
  for (u32 k = 0; k < n_nodes; ++k) {
    members.push_back({pool, clio::run::PoolQuery::Physical(k)});
  }
  return SfsFederation(std::move(members), this_node < n_nodes ? this_node : kNoLocal);
}

u32 SfsFederation::EntryInstance(u64 parent, const std::string &name) const {
  return static_cast<u32>(PlacementHash(parent, name) % members_.size());
}

std::shared_ptr<ns::View> SfsFederation::LocalView(u32 inst) {
  if (inst != local_) return nullptr;
  if (local_view_ == nullptr) local_view_ = clients_[inst].Attach();
  return local_view_;
}

clio::run::shared_ptr<sfs::NsOpTask> SfsFederation::NewOp(u32 inst, u32 op) {
  return clients_[inst].NewNsOp(members_[inst].query_, op);
}

clio::run::Future<sfs::NsOpTask> SfsFederation::RunRemote(
    u32 inst, clio::run::shared_ptr<sfs::NsOpTask> task, int *err) {
  auto f = clients_[inst].SendNsOp(task);
  f.Wait();
  *err = f->GetReturnCode() != 0 ? EIO : static_cast<int>(f->err_);
  return f;
}

int SfsFederation::EntryGet(u64 parent, const std::string &name, u64 *child,
                     u32 *type) {
  const u32 inst = EntryInstance(parent, name);
  if (auto v = LocalView(inst)) return v->EntryGet(parent, name, child, type);
  auto t = NewOp(inst, sfs::kNsEntryGet);
  t->parent_ = parent;
  SetName(&t->name_, name);
  int err = 0;
  auto f = RunRemote(inst, t, &err);
  if (err == 0) {
    *child = f->child_;
    *type = f->type_;
  }
  return err;
}

int SfsFederation::StatId(u64 id, ns::Attr *out) {
  const u32 inst = InodeInstance(id);
  if (inst >= Size()) return EIO;  // an id no member minted
  if (auto v = LocalView(inst)) return v->StatId(id, out) ? 0 : ENOENT;
  auto t = NewOp(inst, sfs::kNsStat);
  t->id_ = id;
  int err = 0;
  auto f = RunRemote(inst, t, &err);
  if (err == 0) *out = f->attr_;
  return err;
}

int SfsFederation::Walk(const std::string &path, u64 *parent, std::string *leaf) {
  const std::vector<std::string> comps = ns::SplitPath(path);
  u64 cur = Root();
  leaf->clear();
  if (comps.empty()) {
    *parent = cur;
    return 0;
  }
  for (size_t i = 0; i + 1 < comps.size(); ++i) {
    u64 child = 0;
    u32 type = 0;
    const int rc = EntryGet(cur, comps[i], &child, &type);
    if (rc != 0) return rc;
    if (type != ns::kSfsTypeDir) return ENOTDIR;
    cur = child;
  }
  *parent = cur;
  *leaf = comps.back();
  return 0;
}

int SfsFederation::Resolve(const std::string &path, u64 *id, u32 *type) {
  u64 parent = 0;
  std::string leaf;
  const int rc = Walk(path, &parent, &leaf);
  if (rc != 0) return rc;
  if (leaf.empty()) {
    *id = parent;  // the root
    *type = ns::kSfsTypeDir;
    return 0;
  }
  return EntryGet(parent, leaf, id, type);
}

int SfsFederation::Lookup(const std::string &path, ns::Attr *out) {
  u64 id = 0;
  u32 type = 0;
  const int rc = Resolve(path, &id, &type);
  if (rc != 0) return rc;
  const int src = StatId(id, out);
  // A live entry whose inode is gone is a broken namespace, not a miss.
  return src == ENOENT ? EIO : src;
}

int SfsFederation::CreateNode(const std::string &path, u32 type, u32 mode, u32 uid,
                       u32 gid, bool excl, u64 now, ns::Attr *out,
                       bool *created) {
  *created = false;
  u64 parent = 0;
  std::string leaf;
  int rc = Walk(path, &parent, &leaf);
  if (rc != 0) return rc;
  if (leaf.empty()) return EEXIST;  // the root
  const u32 inst = EntryInstance(parent, leaf);
  if (auto v = LocalView(inst)) {
    rc = v->CreateAt(parent, leaf, type, mode, uid, gid, excl, now, out,
                     created);
  } else {
    auto t = NewOp(inst, sfs::kNsCreateAt);
    t->parent_ = parent;
    SetName(&t->name_, leaf);
    t->type_ = type;
    t->mode_ = mode;
    t->uid_ = uid;
    t->gid_ = gid;
    t->excl_ = excl ? 1 : 0;
    t->now_ = now;
    auto f = RunRemote(inst, t, &rc);
    if (rc == 0) {
      *out = f->attr_;
      *created = f->created_ != 0;
    }
  }
  // An existing file named by an entry whose inode another instance holds
  // came back with only its id: stat it there.
  if (rc == 0 && !*created && InodeInstance(out->id) != inst) {
    rc = StatId(out->id, out);
  }
  return rc;
}

int SfsFederation::Create(const std::string &path, u32 mode, u32 uid, u32 gid,
                   bool excl, u64 now, ns::Attr *out, bool *created) {
  return CreateNode(path, ns::kSfsTypeFile, mode, uid, gid, excl, now, out,
                    created);
}

int SfsFederation::Mkdir(const std::string &path, u32 mode, u32 uid, u32 gid,
                  u64 now, ns::Attr *out) {
  ns::Attr a;
  bool created = false;
  const int rc = CreateNode(path, ns::kSfsTypeDir, mode, uid, gid, true, now,
                            &a, &created);
  if (rc == 0 && out != nullptr) *out = a;
  return rc;
}

int SfsFederation::Unlink(const std::string &path, u64 now) {
  u64 parent = 0;
  std::string leaf;
  int rc = Walk(path, &parent, &leaf);
  if (rc != 0) return rc;
  if (leaf.empty()) return EISDIR;  // the root
  const u32 inst = EntryInstance(parent, leaf);
  u64 child = 0;
  if (auto v = LocalView(inst)) return v->UnlinkAt(parent, leaf, now, &child);
  auto t = NewOp(inst, sfs::kNsUnlinkAt);
  t->parent_ = parent;
  SetName(&t->name_, leaf);
  t->now_ = now;
  (void)RunRemote(inst, t, &rc);
  return rc;
}

int SfsFederation::Readdir(const std::string &path, std::vector<ns::DirEnt> *out) {
  u64 id = 0;
  u32 type = 0;
  int rc = Resolve(path, &id, &type);
  if (rc != 0) return rc;
  if (type != ns::kSfsTypeDir) return ENOTDIR;
  // Every instance holds a fragment: ask the remote ones in parallel, then
  // read the local one while they run.
  std::vector<clio::run::Future<sfs::NsOpTask>> futs;
  std::shared_ptr<ns::View> lv = local_ < Size() ? LocalView(local_) : nullptr;
  for (u32 k = 0; k < Size(); ++k) {
    if (k == local_ && lv != nullptr) continue;
    auto t = NewOp(k, sfs::kNsEntryList);
    t->parent_ = id;
    futs.push_back(clients_[k].SendNsOp(t));
  }
  if (lv != nullptr) {
    const int lrc = lv->EntryList(id, out);
    if (lrc != 0) rc = lrc;
  }
  for (auto &f : futs) {
    f.Wait();
    if (f->GetReturnCode() != 0) {
      rc = EIO;
    } else if (f->err_ != 0) {
      rc = static_cast<int>(f->err_);
    } else if (!sfs::DecodeDirEnts(f->list_.str(), out)) {
      rc = EIO;
    }
  }
  return rc;
}

int SfsFederation::AttrOp(const std::string &path, u32 op, u32 a, u32 b, u64 t1,
                   u64 t2, u64 now) {
  u64 id = 0;
  u32 type = 0;
  int rc = Resolve(path, &id, &type);
  if (rc != 0) return rc;
  const u32 inst = InodeInstance(id);
  if (inst >= Size()) return EIO;
  if (auto v = LocalView(inst)) {
    switch (op) {
      case sfs::kNsChmod:
        return v->ChmodId(id, a, now);
      case sfs::kNsChown:
        return v->ChownId(id, a, b, now);
      default:
        return v->UtimensId(id, t1, t2, now);
    }
  }
  auto t = NewOp(inst, op);
  t->id_ = id;
  t->mode_ = a;
  t->uid_ = a;
  t->gid_ = b;
  t->atime_ = t1;
  t->mtime_ = t2;
  t->now_ = now;
  (void)RunRemote(inst, t, &rc);
  return rc;
}

int SfsFederation::Chmod(const std::string &path, u32 mode, u64 now) {
  return AttrOp(path, sfs::kNsChmod, mode, 0, 0, 0, now);
}

int SfsFederation::Chown(const std::string &path, u32 uid, u32 gid, u64 now) {
  return AttrOp(path, sfs::kNsChown, uid, gid, 0, 0, now);
}

int SfsFederation::Utimens(const std::string &path, u64 atime, u64 mtime, u64 now) {
  return AttrOp(path, sfs::kNsUtimens, 0, 0, atime, mtime, now);
}

}  // namespace clio::cte::hash_fs
