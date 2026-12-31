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
#ifndef CLIO_CTE_HASH_FS_FS_STAT_CACHE_H_
#define CLIO_CTE_HASH_FS_FS_STAT_CACHE_H_

#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <clio_cte/hash_fs/fs_lease_holder.h>

namespace clio::cte::hash_fs {

/**
 * Names and attributes a long-lived client process (a kernel mount) keeps in
 * its own memory, so a stat costs no task. Everything kept is covered by a
 * daemon lease (fs_lease.h), taken in the same round trip as the read:
 *
 * - A change made elsewhere revokes the lease before it is acknowledged
 *   (a directory's own mtime and size excepted, Runtime::
 *   BumpDirEntriesChanged); the revoke drops the item here.
 * - A change made by this process is not held up for its own ack, so the
 *   client reports it here (OwnPath, OwnInode) before the call returns.
 *
 * A read that was under way when either happened is answered but not kept.
 * Only the client's memory is involved: no kernel notification, so nothing
 * here can wait on a kernel lock.
 */
class StatCache {
 public:
  using u32 = clio::run::u32;
  using u64 = clio::run::u64;

  using Item = StatItem;
  /** Whether an inode's size may be kept (this process is not writing it). */
  using KeepFn = std::function<bool(u64 id)>;

  /**
   * @param client the client that owns this cache (outlives it)
   * @param keep asked before attributes are kept
   * @param drop_pages called with a file whose data another client changed,
   *        or with 0 when any cached page may be old: this node was cut off
   *        and others may have changed them (kRevokePages)
   * @param open_files the files whose pages the kernel may hold
   */
  StatCache(Client *client, KeepFn keep, clio::cte::fs::DropPagesFn drop_pages,
            std::function<std::vector<u64>()> open_files);
  ~StatCache() { Stop(); }
  /** Stop taking revokes and give up every lease (idempotent). */
  void Stop();

  /**
   * Stat a path.
   * @param path a full path
   * @param out receives the attributes
   * @return 0 or an errno; -1 when only the runtime can resolve the path
   *         (a symlink inside it, "." or "..")
   */
  int Stat(const std::string &path, Item *out);
  /**
   * Stat an inode by its id.
   * @param id packed id
   * @param is_dir whether it is a directory
   * @param out receives the attributes
   * @return 0 or an errno
   */
  int StatId(u64 id, bool is_dir, Item *out);
  /** @return whether `path` is known to have no extended attributes */
  bool NoXattrs(const std::string &path);

  /** What a read or a change under way is checked against before what it
   *  brought is kept. */
  struct Begun {
    u64 own = 0;          ///< own_seq_ when it was sent
    u64 at_ms = 0;        ///< when it was sent
  };
  /** Note the start of a read or a change. */
  Begun Begin();
  /**
   * This process changed what `path` names: call when the change is done.
   * @param b Begin() from before the change was sent
   * @param path a full path
   * @param name_changed the name itself was made, removed or moved (its
   *        directory's attributes changed too)
   * @param name_new the change made the name: no inode had it before
   * @param grants the leases the change was granted, with its directory's
   *        attributes after it; all zero: none
   * @param file the inode the name leads to now; null: none, or not known
   */
  void OwnPath(const Begun &b, const std::string &path, bool name_changed,
               bool name_new, const LeaseGrants &grants, const Item *file);
  /** This process starts writing inode `id`: its size is not kept until it
   *  closes the file. */
  void OwnWrite(u64 id);
  /** @return the daemon id to ask leases for */
  u64 DaemonId() const { return holder_.Id(); }
  /** This process changed the attributes of inode `id`. */
  void OwnInode(u64 id);

 private:
  /** A cached name: what it leads to, or that it does not exist. */
  struct Name {
    std::string name;     ///< as spelled by the lookup that cached it
    u64 id = 0;           ///< 0: no such name
    bool is_dir = false;
    bool is_symlink = false;
    u64 until_ms = 0;     ///< end of its lease (SteadyMs)
  };
  /** Cached attributes. */
  struct Attr {
    Item item;
    bool sized = false;   ///< false: only has_xattr may be used
    u64 until_ms = 0;
  };
  /** The last changes of the items sharing a bucket. */
  struct Mark {
    u64 own = 0;          ///< own_seq_ of the last change made here
    u64 revoke = 0;       ///< sequence of the last revoke
    u64 revoke_ms = 0;    ///< when it came; older than a lease: void
    u64 stat = 0;         ///< sequence of the last kRevokeStat
    u64 stat_ms = 0;      ///< when it came
  };
  static constexpr size_t kBuckets = 4096;
  static constexpr size_t kMaxItems = 1u << 18;

  /** @return the names_ key of a name (one for every spelling of it) */
  static std::string Key(u64 dir, const std::string &name);
  /** @return the components of a path; false if it has "." or ".." */
  static bool Split(const std::string &path, std::vector<std::string> *out);
  /** Whether something changed the bucket's items after `b` / `seq`. */
  bool ChangedLocked(const Mark &m, const Begun &b, u64 seq) const;
  /** Whether a kRevokeStat numbered above `seq` reached the bucket: only
   *  has_xattr of attributes read under that grant may be used. */
  bool StatRevokedLocked(const Mark &m, u64 seq) const;
  /** A live cached name; false on a miss. */
  bool FindName(u64 dir, const std::string &name, Name *out);
  /** Live cached attributes with their size; false on a miss. */
  bool FindAttr(u64 id, Item *out);
  /** Read a name of directory `dir` under a name and an attribute lease. */
  int FetchName(u64 dir, const std::string &name, Item *out);
  /** Keep what a leased getattr answered, unless it changed meanwhile.
   *  @param dir the directory the name was read in (0: read by id) */
  void Keep(const Begun &b, const GetattrTask &t, u64 dir,
            const std::string &name, const Item &item, bool sized);
  /** Make room (mu_ held). */
  void TrimLocked();
  /** Drop everything (mu_ held). */
  void DropAllLocked(Mark now);
  /** Keep what a change of ours brought (OwnPath; mu_ held).
   *  @param key names_ key of the name changed
   *  @param dir its directory */
  void KeepGrantsLocked(const Begun &b, const std::string &key,
                        const std::string &name, u64 dir,
                        const LeaseGrants &g, const Item *file, bool sized);
  /** Drop an inode's attributes changed by this process (mu_ held). */
  void OwnInodeLocked(u64 id);
  /** The packed id of the root directory; 0 with an errno in *rc. */
  u64 RootId(int *rc);
  /** The LeaseHolder callback. */
  void OnRevokes(const std::vector<LeaseRevoke> &revs);

  Client *client_;
  KeepFn keep_;
  clio::cte::fs::DropPagesFn drop_pages_;
  std::function<std::vector<u64>()> open_files_;
  std::shared_mutex mu_;  ///< guards everything below
  std::unordered_map<std::string, Name> names_;
  std::unordered_map<u64, Attr> attrs_;
  std::array<Mark, kBuckets> name_marks_;
  std::array<Mark, kBuckets> attr_marks_;
  Mark all_mark_;
  u64 own_seq_ = 0;       ///< changes made by this process
  u64 root_id_ = 0;
  LeaseHolder holder_;    ///< its thread uses the members above
  /** Renews the kLeasePages of the open files, at once after a kRevokeAll. */
  void RenewLoop();
  std::mutex renew_mu_;
  std::condition_variable renew_cv_;
  bool renew_now_ = false, renew_stop_ = false;  ///< renew_mu_
  std::thread renewer_;   ///< last: uses all of the above
};

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_STAT_CACHE_H_
