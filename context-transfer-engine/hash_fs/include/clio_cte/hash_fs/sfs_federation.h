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
 * @file sfs_federation.h
 * The single_fs federation of hash_fs: a namespace over single_fs instances
 * (context-transfer-engine/single_fs/DESIGN.md section 3). Placement is a
 * pure function: the entry (parent, name) lives on instance
 * hash(parent, name) % N, a new inode lives with its entry, and an existing
 * inode on the instance in its id's top bits. No instance knows the others;
 * this client composes their primitives (single_fs NsOpTask), using shared
 * memory for the instance on this node.
 *
 * Milestone 4 scope: lookup, stat, create, mkdir, unlink, readdir and the
 * attribute changes. rmdir and rename (seal and intent protocols) are
 * milestone 5; until then a directory is never removed through hash_fs.
 */

#ifndef CLIO_CTE_HASH_FS_SFS_FEDERATION_H_
#define CLIO_CTE_HASH_FS_SFS_FEDERATION_H_

#include <memory>
#include <string>
#include <vector>

#include <clio_cte/single_fs/single_fs_client.h>

namespace clio::cte::hash_fs {

namespace ns = clio::cte::single_fs::ns;
using clio::run::u32;
using clio::run::u64;

/** Where one instance runs. */
struct Member {
  clio::run::PoolId pool_;      ///< its single_fs pool
  clio::run::PoolQuery query_;  ///< how to reach it (Physical(node) on a cluster)
};

/** Path operations over N single_fs instances: hash_fs's delegation layer. */
class SfsFederation {
 public:
  /** Value of `local` when no instance's segment is on this node. */
  static constexpr u32 kNoLocal = 0xFFFFFFFFu;

  /**
   * @param members instance k's pool and route, for k = 0 .. N-1 (instance
   *        k must mint ids for instance number k)
   * @param local the instance whose segment this node maps (its ops go
   *        through shared memory), or kNoLocal
   */
  SfsFederation(std::vector<Member> members, u32 local);

  /**
   * The usual cluster layout: one single_fs pool, a container per node,
   * instance k on node k, this node's instance mapped locally.
   * @param pool the single_fs pool (composed with hash_member: true)
   * @param n_nodes the number of nodes (instances)
   * @param this_node this node's id
   * @return the client
   */
  static SfsFederation ForCluster(const clio::run::PoolId &pool, u32 n_nodes,
                           u32 this_node);

  /** @return the number of instances */
  u32 Size() const { return static_cast<u32>(members_.size()); }

  /**
   * The instance that holds the entry (parent, name).
   * @param parent the parent directory's id
   * @param name one path component
   * @return the instance number
   */
  u32 EntryInstance(u64 parent, const std::string &name) const;

  /**
   * The instance that holds an inode (the one that minted its id).
   * @param id the inode id
   * @return the instance number
   */
  static u32 InodeInstance(u64 id) {
    return static_cast<u32>(id >> ns::kInstanceShift);
  }

  /** @return the global root directory's id (instance 0's root) */
  static u64 Root() { return ns::RootInodeId(0); }

  // ---- path operations ----

  /**
   * stat(2) by path.
   * @param path absolute path
   * @param out receives the attributes
   * @return 0, ENOENT, ENOTDIR or EIO
   */
  int Lookup(const std::string &path, ns::Attr *out);

  /**
   * open(O_CREAT) of a regular file.
   * @param path absolute path
   * @param mode permission bits
   * @param uid owner
   * @param gid group
   * @param excl O_EXCL
   * @param now wall ns
   * @param out receives the file's attributes
   * @param created set when this call made the file
   * @return 0 or an errno
   */
  int Create(const std::string &path, u32 mode, u32 uid, u32 gid, bool excl,
             u64 now, ns::Attr *out, bool *created);

  /**
   * mkdir(2).
   * @param path absolute path
   * @param mode permission bits
   * @param uid owner
   * @param gid group
   * @param now wall ns
   * @param out receives the directory's attributes (may be null)
   * @return 0 or an errno
   */
  int Mkdir(const std::string &path, u32 mode, u32 uid, u32 gid, u64 now,
            ns::Attr *out = nullptr);

  /**
   * unlink(2) of a non-directory.
   * @param path absolute path
   * @param now wall ns
   * @return 0 or an errno
   */
  int Unlink(const std::string &path, u64 now);

  /**
   * readdir(3): the entries of every instance's fragment, merged.
   * @param path absolute directory path
   * @param out receives the entries (unordered)
   * @return 0, ENOENT, ENOTDIR or EIO
   */
  int Readdir(const std::string &path, std::vector<ns::DirEnt> *out);

  /**
   * chmod(2).
   * @param path absolute path
   * @param mode permission bits
   * @param now wall ns
   * @return 0 or an errno
   */
  int Chmod(const std::string &path, u32 mode, u64 now);

  /**
   * chown(2) (ns::kNoChange keeps a field).
   * @param path absolute path
   * @param uid new owner
   * @param gid new group
   * @param now wall ns
   * @return 0 or an errno
   */
  int Chown(const std::string &path, u32 uid, u32 gid, u64 now);

  /**
   * utimensat(2) (0 keeps a time).
   * @param path absolute path
   * @param atime new atime (ns)
   * @param mtime new mtime (ns)
   * @param now wall ns
   * @return 0 or an errno
   */
  int Utimens(const std::string &path, u64 atime, u64 mtime, u64 now);

  // ---- routed primitives ----

  /**
   * One entry, at the instance that holds it.
   * @param parent the parent directory's id
   * @param name one path component
   * @param child receives the child's id
   * @param type receives its kSfsType*
   * @return 0 or an errno
   */
  int EntryGet(u64 parent, const std::string &name, u64 *child, u32 *type);

  /**
   * An inode's attributes, at the instance that holds it.
   * @param id the inode id
   * @param out receives them
   * @return 0, ENOENT or EIO
   */
  int StatId(u64 id, ns::Attr *out);

 private:
  /**
   * Resolve every component but the last: the parent directory's id.
   * @param path absolute path
   * @param parent receives the parent's id
   * @param leaf receives the last component (empty for "/")
   * @return 0, ENOENT, ENOTDIR or EIO
   */
  int Walk(const std::string &path, u64 *parent, std::string *leaf);

  /**
   * Resolve a whole path to its inode.
   * @param path absolute path
   * @param id receives the inode id
   * @param type receives its kSfsType*
   * @return 0 or an errno
   */
  int Resolve(const std::string &path, u64 *id, u32 *type);

  /**
   * The mapped View of an instance when it is this node's, else null.
   * @param inst the instance
   * @return the View or null
   */
  std::shared_ptr<ns::View> LocalView(u32 inst);

  /**
   * Run a primitive on a remote instance and wait for it.
   * @param inst the instance
   * @param task the filled task (made by NewOp)
   * @param err receives the primitive's errno (EIO when the task failed)
   * @return the completed task
   */
  clio::run::Future<single_fs::NsOpTask> RunRemote(
      u32 inst, clio::run::shared_ptr<single_fs::NsOpTask> task, int *err);

  /**
   * Make an NsOpTask for an instance.
   * @param inst the instance
   * @param op the NsOp
   * @return the task, not yet sent
   */
  clio::run::shared_ptr<single_fs::NsOpTask> NewOp(u32 inst, u32 op);

  /**
   * Create a file or directory and its entry at the entry's instance.
   * @param path absolute path
   * @param type kSfsTypeFile or kSfsTypeDir
   * @param mode permission bits
   * @param uid owner
   * @param gid group
   * @param excl fail with EEXIST when it exists
   * @param now wall ns
   * @param out receives the attributes
   * @param created set when made
   * @return 0 or an errno
   */
  int CreateNode(const std::string &path, u32 type, u32 mode, u32 uid,
                 u32 gid, bool excl, u64 now, ns::Attr *out, bool *created);

  /**
   * Run an attribute op (chmod/chown/utimens) at the inode's instance.
   * @param path absolute path
   * @param op kNsChmod, kNsChown or kNsUtimens
   * @param a mode (chmod) or uid (chown)
   * @param b gid (chown)
   * @param t1 atime (utimens)
   * @param t2 mtime (utimens)
   * @param now wall ns
   * @return 0 or an errno
   */
  int AttrOp(const std::string &path, u32 op, u32 a, u32 b, u64 t1, u64 t2,
             u64 now);

  std::vector<Member> members_;
  std::vector<single_fs::Client> clients_;  ///< one per instance
  u32 local_;
  std::shared_ptr<ns::View> local_view_;
};

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_SFS_FEDERATION_H_
