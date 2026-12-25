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
 * @file fuse_hash.cc
 * CLIO_FS_BACKEND=hash: the hash_fs module behind FUSE's low-level API.
 *
 * The kernel is the cache. Every operation is a task to this node's hash_fs
 * container (hash_fs keeps no shared memory), and the kernel keeps what the
 * container leases to this daemon:
 *   - a dentry, positive or negative, for as long as its lease: the
 *     directory's kLeaseEntries on one node, the name's kLeaseName on
 *     several (a create elsewhere revokes only the holders of that name;
 *     entry revokes for names the kernel holds no dentry for are acked
 *     without touching the kernel, and one that lands while an operation of
 *     ours holds the directory is applied when it ends), attributes for as
 *     long as the inode's kLeaseAttr lease;
 *   - inode paths as parent links, so a moved directory moves everything
 *     the kernel holds under it;
 *   - file pages across opens (keep_cache) only while the file's attribute
 *     lease is held: a change elsewhere revokes it first;
 *   - listings (cache_readdir) and the writeback cache only on a one-node
 *     volume. With the writeback cache the kernel never takes a regular
 *     file's size from the server again, so another node's growth of a file
 *     would stay invisible here.
 * Revokes arrive through the LeaseHolder's long poll. Attribute revokes are
 * applied on the poll thread (fuse_lowlevel_notify_inval_inode with a
 * negative offset takes no inode lock). Entry revokes go to a notifier
 * thread, and the poll thread waits for it (briefly: see OnRevokes):
 * fuse_lowlevel_notify_inval_entry takes the directory's lock. An entry revoke for a directory in which this
 * daemon's own create/unlink/rename is in flight is that operation's own
 * (revoke-before-ack): it is not applied at all -- the operation's reply
 * updates the kernel, and invalidating would wait for the operation (which
 * waits for the ack) and unhash a dentry the kernel just moved.
 * Environment:
 *   CLIO_HFS_POOL                  the hash_fs pool (name or major.minor)
 *   CLIO_HASH_FS_WRITEBACK_CACHE=0 turn off the writeback cache on one node
 */

#if defined(__linux__)

#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 35
#endif

#include <fuse3/fuse_lowlevel.h>

#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_cte/hash_fs/fs_lease.h>
#include <clio_cte/hash_fs/fs_lease_holder.h>
#include <clio_cte/hash_fs/fs_inode_table.h>
#include <clio_cte/hash_fs/hash_fs_client.h>
#include <clio_runtime/clio_runtime.h>

#include "fuse_cte_profile.h"  // CLIO_FUSE_PROFILE: per-callback timing
#include "fuse_hash.h"

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)  // <linux/fs.h>
#endif

namespace clio::cte::fuse::hash {

namespace {

namespace hfs = clio::cte::hash_fs;
using clio::run::u32;
using clio::run::u64;

/**
 * One inode the kernel holds a reference to. Its path is rebuilt from the
 * parent links each time (PathOfLocked), so a directory moved -- here or,
 * once the kernel looks it up at its new place, on another node -- moves
 * every inode under it too.
 */
struct Node {
  fuse_ino_t parent = 0;  ///< directory it was last reached in (0: root)
  std::string name;       ///< its name there
  std::string path;       ///< full path when interned (if a link is gone)
  u64 nlookup = 0;        ///< the kernel's lookup count
  bool is_dir = false;
};

/** A lease this daemon holds (or held) on one id. */
struct LeaseState {
  u64 until_ms = 0;  ///< steady-clock ms it ends; 0: not held
  u64 epoch = 0;     ///< bumped by every revoke that touches it
  /**
   * Attribute leases: revoked since the kernel last dropped the file's
   * pages. A revoke only invalidates attributes (dropping pages from the
   * poll thread can wait on a page our own in-flight write holds), and the
   * stat before an open takes a fresh lease, so the next open must still
   * drop the pages (keep_cache off) -- close-to-open.
   */
  bool pages_stale = false;
  /** Attribute leases: the inode had no xattrs when last stated under this
   *  lease, so a getxattr is answered ENODATA here (an xattr set anywhere
   *  changes the inode, which revokes the lease). */
  bool no_xattr = false;
  /** Bumped around this daemon's own xattr changes: a stat that overlapped
   *  one does not set no_xattr. */
  u64 xgen = 0;
  /**
   * The container's revoke sequence at the newest grant this lease holds
   * (fs_lease.h LeaseGrants): a revoke numbered at or below it ended an
   * earlier grant and leaves this one alone.
   */
  u64 grant_seq = 0;
  /** Highest revoke sequence applied to this item (whether or not it ended
   *  the lease): an answer read after grant G is stale if this is above G. */
  u64 rev_seq = 0;
  /**
   * Directories: the attributes last read under this lease (at or after
   * grant dattr_seq), so a getattr the kernel sends after invalidating its
   * own copy (every create or unlink there does) is answered here.
   */
  bool has_dattr = false;
  u64 dattr_seq = 0;
  /** g_dattr_gen when they were kept: they count only while it is
   *  unchanged (DropAllDirAttrsLocked bumps it, in O(1)). */
  u64 dattr_mgen = 0;
  struct stat dattr {};
  /** Bumped by each own change of this directory (DirOp, AttrOp): a
   *  getattr that overlapped one does not keep its answer. */
  u64 dgen = 0;
};

/** An open file. */
struct Handle {
  std::atomic<u64> fh{0};  ///< the module's handle (replaced on failover)
  u64 id = 0;     ///< packed inode id
  std::string path;
  /**
   * O_APPEND without the writeback cache: the kernel places each write at
   * its own idea of the file's end, which another node's appends make
   * stale. The write is placed by a reservation at the inode's home.
   */
  bool append = false;
  int flags = 0;           ///< module open flags, for a reopen
  /**
   * Opened with FOPEN_DIRECT_IO. Kept here because a read's fuse_file_info
   * carries only fh and flags, never the direct_io bit the open set.
   */
  bool direct = false;
  /** The home reported, for a write open, another node writing this file;
   *  for a read open, that its last write session was on several nodes. */
  bool multi_writer = false;
  /** Counted in g_wr_open (a write handle); uncounted when dropped. */
  bool counted = false;
  /** PeerLossSeq of the file this handle has reported (or opened after). */
  std::atomic<u64> loss_seen{0};
  std::mutex reopen_mu;    ///< one reopen at a time
};

hfs::Client *g_cfs = nullptr;
std::unique_ptr<hfs::LeaseHolder> g_lease;
struct fuse_session *g_se = nullptr;
u64 g_root_id = 0;
bool g_multi = true;
bool g_writeback = false;
/** A file data path in this process (CLIO_FS_BACKEND=shm_hash); empty
 *  members keep the Read/Write task path. */
DataHooks g_data;

/**
 * Sticky data errors, per packed inode id: bytes this daemon acknowledged
 * (a write, a writeback) that could not be made durable. Every later flush
 * (close) and fsync of the file returns it, not only the first: a sync
 * consumes the cache's own error report, and an application that closes
 * without fsync must still learn of the loss. Cleared when the file is
 * truncated to empty or forgotten.
 */
std::mutex g_derr_mu;
std::unordered_map<u64, int> g_derr;

/**
 * Remember that a file lost acknowledged data.
 * @param id the packed inode id
 * @param err the errno (ENOSPC or EIO); the first one is kept
 */
void NoteDataErr(u64 id, int err) {
  if (err == 0) return;
  std::lock_guard<std::mutex> g(g_derr_mu);
  g_derr.emplace(id, err);
}

/**
 * @param id the packed inode id
 * @return the file's sticky data error, or 0
 */
int DataErr(u64 id) {
  std::lock_guard<std::mutex> g(g_derr_mu);
  auto it = g_derr.find(id);
  return it == g_derr.end() ? 0 : it->second;
}

/**
 * Forget a file's sticky data error (truncated to empty, or forgotten).
 * @param id the packed inode id
 */
void ClearDataErr(u64 id) {
  std::lock_guard<std::mutex> g(g_derr_mu);
  g_derr.erase(id);
}

/**
 * Files whose unsynced writes a dead node may have taken with it, and when
 * (a process-wide sequence). Unlike a DataErr this does not stick: like the
 * kernel's errseq, each handle open at the loss reports it once, from its
 * next fsync or close, and an fsync of what was written since succeeds.
 */
std::mutex g_ploss_mu;
std::unordered_map<u64, u64> g_ploss;
u64 g_ploss_seq = 0;  ///< guarded by g_ploss_mu

/** @param id the packed inode id that lost unsynced writes to a dead node */
void NotePeerLoss(u64 id) {
  std::lock_guard<std::mutex> g(g_ploss_mu);
  g_ploss[id] = ++g_ploss_seq;
}

/** @param id the packed inode id of a forgotten inode (no open handles) */
void ForgetPeerLoss(u64 id) {
  std::lock_guard<std::mutex> g(g_ploss_mu);
  g_ploss.erase(id);
}

/**
 * @param id the packed inode id
 * @return the sequence of its latest peer loss, 0 if none
 */
u64 PeerLossSeq(u64 id) {
  std::lock_guard<std::mutex> g(g_ploss_mu);
  auto it = g_ploss.find(id);
  return it == g_ploss.end() ? 0 : it->second;
}

/**
 * Take a handle's unreported peer loss.
 * @param h the handle
 * @return EIO the first time after a loss of its file, else 0
 */
int TakePeerLoss(Handle *h) {
  const u64 seq = PeerLossSeq(h->id);
  return h->loss_seen.exchange(seq) < seq ? EIO : 0;
}

/**
 * Note what a publish of the file's writes returned: pages that did not land
 * are lost and stay reported; a size that was not recorded is sent again, so
 * it is reported once per handle, like a peer loss (#1690).
 * @param id the packed inode id
 * @param rc DataPath::Publish's result
 * @return 0 or a positive errno
 */
int NotePublish(u64 id, int rc) {
  if (rc >= 0) {
    NoteDataErr(id, rc);
    return rc;
  }
  NotePeerLoss(id);
  return -rc;
}

/**
 * Direct I/O on regular files (CLIO_HFS_DIRECT_IO=1, only with a data path
 * in this process): one FUSE request per write, no page cache, and no
 * shared writable mmap (the kernel refuses MAP_SHARED with ENODEV).
 */
bool g_direct_io = false;
/**
 * Direct I/O for a write open of a file another node is writing too
 * (CLIO_HFS_SHARED_DIRECT_IO, default on). Buffered writes
 * that start mid-page reach the daemon as two requests on kernels without
 * the writeback cache; concurrent shared-file writers on several nodes
 * (IOR-hard) pay that on every record. Files written from one node stay
 * buffered, so shared mmap (sqlite, MAP_SHARED) keeps working there.
 */
bool g_shared_direct_io = false;
/**
 * Direct I/O for a write open by a process of a job spanning several nodes
 * (MPI or a multi-node Slurm step) of a file another handle of this mount
 * already has open for writing (CLIO_HFS_JOB_DIRECT_IO, default on with
 * g_shared_direct_io). The ranks on the node that created a shared file
 * open it before any other node does, so the home cannot yet report a
 * second writing node; without this they keep buffered handles and the
 * slowest of them sets IOR-hard's time. Also: a read-only open by such a
 * process of a file whose last write session had writers on several nodes
 * (a shared-file output, as the home reports) reads direct.
 */
bool g_job_direct_io = false;
/** Write handles open on this mount, per packed inode id (g_wr_mu). */
std::mutex g_wr_mu;
std::unordered_map<u64, u32> g_wr_open;
/** Per caller pid: (spans several nodes, unix second it was read). */
std::mutex g_job_mu;
std::unordered_map<pid_t, std::pair<bool, int64_t>> g_job_cache;
/** Direct I/O: the size each file had at its last stat (g_dsz_mu). */
std::mutex g_dsz_mu;
std::unordered_map<fuse_ino_t, uint64_t> g_dsz;

std::mutex g_mu;  ///< guards g_nodes, g_attr, g_ent, g_dirops
std::unordered_map<fuse_ino_t, Node> g_nodes;
std::unordered_map<fuse_ino_t, LeaseState> g_attr;
std::unordered_map<fuse_ino_t, LeaseState> g_ent;
std::unordered_map<fuse_ino_t, u32> g_dirops;  ///< mutations in flight
/**
 * kLeaseName leases on several nodes: dir -> name -> lease. A positive
 * dentry is cached for as long as its name's lease, so a change to other
 * names of the directory (another node's create) asks nothing of us.
 */
std::unordered_map<fuse_ino_t, std::unordered_map<std::string, LeaseState>>
    g_names;
/** An entry revoke deferred while a mutation of ours held its directory. */
struct DeferredName {
  std::string name;  ///< the entry
  bool own = true;   ///< an echo of this daemon's own change (LeaseRevoke)
  /** The entry revoke's sequence (EntryCoveredLocked); max: never covered */
  u64 seq = ~0ull;
};
/** Entry revokes that arrived while a mutation of ours held the directory. */
std::unordered_map<fuse_ino_t, std::vector<DeferredName>> g_deferred;
/**
 * Names the kernel may hold a dentry for, per directory: every entry
 * replied (positive, or negative under the name's lease), and every name
 * this daemon removed or renamed away (the kernel keeps a negative dentry
 * for the rest of the old timeout). An entry revoke for a name not here has
 * nothing to invalidate -- in particular a create elsewhere of a name never
 * looked up here -- and is acked without taking the directory's kernel lock
 * (which a create of ours in that directory may hold while it waits for
 * this very ack). A superset is safe; it is dropped with the directory.
 */
std::unordered_map<fuse_ino_t, std::unordered_map<std::string, fuse_ino_t>>
    g_kdents;  ///< dir -> name -> inode replied (0: negative / removed)

/**
 * Attribute revokes applied, in order (several nodes), so a getattr that
 * took its lease inside the stat -- before it knew the inode -- can tell
 * whether a revoke of that inode landed meanwhile (AttrRevokedSinceLocked).
 */
u64 g_attr_rev_seq = 0;  ///< newest attribute revoke's (runtime) sequence
std::deque<std::pair<u64, u64>> g_attr_revs;  ///< (sequence, packed id)
u64 g_attr_all_seq = 0;  ///< sequence of the last revoke-everything
u64 g_attr_rev_trim = 0;  ///< newest sequence dropped from g_attr_revs
constexpr size_t kAttrRevLog = 8192;  ///< revokes remembered
u64 g_xattr_ops = 0;  ///< xattr changes of ours begun (BumpXattrGen)

/** Revoke counters, logged every CLIO_HASH_FS_STATS_S seconds. */
struct RevokeStats {
  std::atomic<u64> attr{0}, entry{0}, all{0}, dir{0};
  std::atomic<u64> skipped{0};   ///< entry revokes with no kernel dentry
  std::atomic<u64> deferred{0};  ///< entry revokes held for our own op
  std::atomic<u64> slow_waits{0};  ///< notifier waits over 100 ms
  std::atomic<u64> moved_dirs{0};  ///< directories replied at a new place
                                   ///< under a new number (PlaceDirLocked)
  std::atomic<u64> kept_dir_attrs{0};  ///< directory getattrs answered here
  std::atomic<u64> own_grants{0};      ///< changes that kept their leases
  std::atomic<u64> writes{0};      ///< write callbacks
  std::atomic<u64> write_us{0};    ///< their total latency
  std::atomic<u64> write_kib{0};   ///< their bytes, KiB
};
RevokeStats g_rstats;
u64 g_stats_ms = 0;                 ///< CLIO_HASH_FS_STATS_S, 0: off
std::atomic<u64> g_stats_last_ms{0};

u64 NowMs();

/** Log the revoke counters if CLIO_HASH_FS_STATS_S has passed. */
void LogStatsMaybe() {
  if (g_stats_ms == 0) return;
  const u64 now = NowMs();
  u64 last = g_stats_last_ms.load();
  if (now < last + g_stats_ms ||
      !g_stats_last_ms.compare_exchange_strong(last, now)) {
    return;
  }
  std::fprintf(stderr, "clio_cte_fuse: revokes attr %llu entry %llu all %llu"
               " dir %llu skipped %llu deferred %llu slow_waits %llu"
               " moved_dirs %llu kept_dir_attrs %llu own_grants %llu"
               " writes %llu avg_write_us %llu write_mib %llu\n",
               static_cast<unsigned long long>(g_rstats.attr.load()),
               static_cast<unsigned long long>(g_rstats.entry.load()),
               static_cast<unsigned long long>(g_rstats.all.load()),
               static_cast<unsigned long long>(g_rstats.dir.load()),
               static_cast<unsigned long long>(g_rstats.skipped.load()),
               static_cast<unsigned long long>(g_rstats.deferred.load()),
               static_cast<unsigned long long>(g_rstats.slow_waits.load()),
               static_cast<unsigned long long>(g_rstats.moved_dirs.load()),
               static_cast<unsigned long long>(g_rstats.kept_dir_attrs.load()),
               static_cast<unsigned long long>(g_rstats.own_grants.load()),
               static_cast<unsigned long long>(g_rstats.writes.load()),
               static_cast<unsigned long long>(
                   g_rstats.write_us.load() /
                   std::max<u64>(1, g_rstats.writes.load())),
               static_cast<unsigned long long>(g_rstats.write_kib.load() >> 10));
}

/** @return steady-clock milliseconds */
u64 NowMs() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now()
                                  .time_since_epoch())
                              .count());
}

/** @return a task return code as an errno */
int Errno(u32 rc) { return rc == 0 ? 0 : (rc < 4096 ? static_cast<int>(rc)
                                                     : EIO); }

/** @return the kernel's inode number for a packed id */
fuse_ino_t ToIno(u64 id) { return id == g_root_id ? FUSE_ROOT_ID : id; }

// ---------------------------------------------------------------------------
// Per-place directory inode numbers (#1472)
// ---------------------------------------------------------------------------
//
// A directory the kernel still holds an inode for, looked up in another
// parent directory than the one the kernel has it in (another node moved
// it), is replied under a NEW kernel inode number. With the same number the
// kernel must move its old dentry into the new place itself (d_splice_alias
// -> __d_unalias), which needs the filesystem's rename mutex by trylock and
// fails ESTALE whenever a rename on this node holds it -- including the very
// rename(2) whose lookup this is, which holds it across its lookups. The old
// dentry cannot always be dropped first: d_invalidate only unhashes a dentry
// that is in use (an open directory, a cwd, a path walk in flight, a child
// in use), and an unhashed dentry still on the inode's alias list is found
// all the same. A fresh number is a fresh kernel inode with no alias, so the
// lookup never needs that lock. st_ino stays the directory's id; the old
// number keeps naming the directory (an open descriptor or a cwd on it keeps
// working: every request on it resolves by id) until the kernel forgets it.
// Files need nothing of this: the kernel never splices a file's alias.

/** Kernel inode numbers minted here: both top bits of the major, a pattern no
 *  packed id has (container ids set only kFsIdFlag; the root's major is
 *  0x3FFFFFFF). */
constexpr fuse_ino_t kPlaceIno = 0xC000000000000000ull;
std::mutex g_place_mu;  ///< guards the maps below; never held into g_mu
std::unordered_map<fuse_ino_t, u64> g_place_id;  ///< minted number -> id
/** id -> its minted numbers the kernel still holds. */
std::unordered_map<u64, std::vector<fuse_ino_t>> g_place_of;
/** id -> the number its newest place is replied under (absent: ToIno(id)). */
std::unordered_map<u64, fuse_ino_t> g_place_cur;
u64 g_place_next = 0;

/** @return the packed id of a kernel inode number */
u64 ToId(fuse_ino_t ino) {
  if (ino == FUSE_ROOT_ID) return g_root_id;
  if ((ino & kPlaceIno) != kPlaceIno) return ino;
  std::lock_guard<std::mutex> g(g_place_mu);
  auto it = g_place_id.find(ino);
  return it == g_place_id.end() ? 0 : it->second;
}

/**
 * The kernel inode number a directory's newest place is replied under.
 * @param id the directory's packed id
 * @return its number
 */
fuse_ino_t CurIno(u64 id) {
  std::lock_guard<std::mutex> g(g_place_mu);
  auto it = g_place_cur.find(id);
  return it == g_place_cur.end() ? ToIno(id) : it->second;
}

/**
 * Every kernel inode number that may name an id: ToIno(id) and the numbers
 * minted for it (a revoke of the id applies to each).
 * @param id the packed id
 * @return the numbers
 */
std::vector<fuse_ino_t> InosOf(u64 id) {
  std::vector<fuse_ino_t> v{ToIno(id)};
  std::lock_guard<std::mutex> g(g_place_mu);
  auto it = g_place_of.find(id);
  if (it != g_place_of.end()) v.insert(v.end(), it->second.begin(),
                                        it->second.end());
  return v;
}

/**
 * Mint a kernel inode number for a directory's new place; it becomes the
 * one the directory is replied under.
 * @param id the directory's packed id
 * @return the number
 */
fuse_ino_t MintPlaceIno(u64 id) {
  std::lock_guard<std::mutex> g(g_place_mu);
  const fuse_ino_t ino = kPlaceIno | (++g_place_next & ~kPlaceIno);
  g_place_id[ino] = id;
  g_place_of[id].push_back(ino);
  g_place_cur[id] = ino;
  return ino;
}

/**
 * Make `ino` the number a directory is replied under (a rename here moved
 * the kernel's dentry for that inode to the directory's new place).
 * @param ino the kernel inode
 */
void SetCurIno(fuse_ino_t ino) {
  const u64 id = ToId(ino);
  std::lock_guard<std::mutex> g(g_place_mu);
  if ((ino & kPlaceIno) == kPlaceIno) {
    g_place_cur[id] = ino;
  } else {
    g_place_cur.erase(id);
  }
}

/**
 * The kernel forgot a minted number: it names nothing any more.
 * @param ino the number (others are ignored)
 */
void ForgetPlaceIno(fuse_ino_t ino) {
  if ((ino & kPlaceIno) != kPlaceIno) return;
  std::lock_guard<std::mutex> g(g_place_mu);
  auto it = g_place_id.find(ino);
  if (it == g_place_id.end()) return;
  const u64 id = it->second;
  g_place_id.erase(it);
  auto of = g_place_of.find(id);
  if (of != g_place_of.end()) {
    auto &v = of->second;
    v.erase(std::remove(v.begin(), v.end(), ino), v.end());
    if (v.empty()) g_place_of.erase(of);
  }
  auto cur = g_place_cur.find(id);
  if (cur != g_place_cur.end() && cur->second == ino) g_place_cur.erase(cur);
}

/**
 * The path of an inode the kernel holds.
 * @param ino inode
 * @param out receives the path
 * @return true if known
 */
/**
 * PathOf with g_mu held.
 * @param ino the inode
 * @param out receives the path
 * @return true if known
 */
bool PathOfLocked(fuse_ino_t ino, std::string *out) {
  auto it = g_nodes.find(ino);
  if (it == g_nodes.end()) return false;
  std::vector<const std::string *> parts;
  fuse_ino_t cur = ino;
  for (int depth = 0; cur != FUSE_ROOT_ID; ++depth) {
    auto n = g_nodes.find(cur);
    if (n == g_nodes.end() || n->second.parent == 0 || depth > 4096) {
      *out = it->second.path;  // a link is gone (hard link's other parent)
      return !out->empty();
    }
    parts.push_back(&n->second.name);
    cur = n->second.parent;
  }
  if (parts.empty()) {
    *out = "/";
    return true;
  }
  out->clear();
  for (auto p = parts.rbegin(); p != parts.rend(); ++p) {
    *out += '/';
    *out += **p;
  }
  return true;
}

/**
 * The path of a kernel inode, built from its parent links.
 * @param ino the inode
 * @param out receives the path
 * @return true if known
 */
bool PathOf(fuse_ino_t ino, std::string *out) {
  std::lock_guard<std::mutex> g(g_mu);
  if (PathOfLocked(ino, out)) return true;
  // The caller answers ESTALE: the kernel named an inode this daemon has
  // no reference for (a lookup-count mismatch). Rare; always worth a line.
  std::fprintf(stderr, "clio_cte_fuse: ESTALE: kernel inode %llu unknown "
               "(known %d)\n", static_cast<unsigned long long>(ino),
               static_cast<int>(g_nodes.count(ino)));
  return false;
}

/** @return the path of `name` in directory path `dir` */
std::string Join(const std::string &dir, const char *name) {
  return dir == "/" ? "/" + std::string(name) : dir + "/" + name;
}

void FlushDeferred(fuse_ino_t dir);

/**
 * Kept directory attributes (LeaseState::dattr) and this daemon's own
 * changes. Our change reaches the kept copy only through its revoke, which
 * the poll delivers after our reply, so while an own change of a directory
 * is in flight -- and once it ends, unless the change kept fresh attributes
 * from its own grants (a create or unlink) -- the kept copy is not used,
 * and a getattr sent before the change ended does not keep its answer.
 */
std::unordered_map<fuse_ino_t, u32> g_dattr_busy;  ///< own attr changes
u32 g_dattr_moves = 0;  ///< own renames / rmdirs in flight (any directory)
u64 g_dattr_gen = 0;    ///< bumped at each start and end of those

/**
 * Forget a directory's kept attributes and bump its generation (g_mu held).
 * @param dir the directory's kernel inode
 */
void DropDirAttrLocked(fuse_ino_t dir) {
  auto it = g_attr.find(dir);
  if (it == g_attr.end()) return;
  it->second.has_dattr = false;
  ++it->second.dgen;
}

/**
 * Forget every kept directory attribute (g_mu held): kept attributes count
 * only under the generation they were kept in (HasDirAttrLocked), so no walk
 * of every inode under the global lock.
 */
void DropAllDirAttrsLocked() { ++g_dattr_gen; }

/**
 * Whether a directory's kept attributes still count (g_mu held).
 * @param l the directory's attribute lease state
 * @return true when kept and not dropped since
 */
bool HasDirAttrLocked(const LeaseState &l) {
  return l.has_dattr && l.dattr_mgen == g_dattr_gen;
}

/**
 * Marks a directory as mutated by this daemon while it lives (RAII). Entry
 * revokes for it are deferred meanwhile (the kernel holds the directory's
 * lock until our reply) and applied when the last such mutation ends. Its
 * kept attributes are not used meanwhile, and dropped at the end unless the
 * operation kept fresh ones (Kept).
 */
class DirOp {
 public:
  /** @param dir the directory whose entries the operation changes */
  explicit DirOp(fuse_ino_t dir) : dir_(dir) {
    std::lock_guard<std::mutex> g(g_mu);
    ++g_dirops[dir_];
    DropDirAttrLocked(dir_);
  }
  ~DirOp() {
    bool last = false;
    {
      std::lock_guard<std::mutex> g(g_mu);
      auto it = g_dirops.find(dir_);
      if (it != g_dirops.end() && --it->second == 0) {
        g_dirops.erase(it);
        last = true;
      }
      if (!kept_) DropDirAttrLocked(dir_);
    }
    if (last) FlushDeferred(dir_);
  }
  /** The operation kept the directory's attributes from its own grants. */
  void Kept() { kept_ = true; }
  DirOp(const DirOp &) = delete;
  DirOp &operator=(const DirOp &) = delete;

 private:
  fuse_ino_t dir_;
  bool kept_ = false;
};

/**
 * Marks an inode's own attributes as changed by this daemon while it lives
 * (setattr, xattrs; RAII): a directory's kept attributes are not used
 * meanwhile and are dropped at both ends.
 */
class AttrOp {
 public:
  /** @param ino the inode whose attributes the operation changes */
  explicit AttrOp(fuse_ino_t ino) : ino_(ino) {
    std::lock_guard<std::mutex> g(g_mu);
    ++g_dattr_busy[ino_];
    DropDirAttrLocked(ino_);
  }
  ~AttrOp() {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_dattr_busy.find(ino_);
    if (it != g_dattr_busy.end() && --it->second == 0) g_dattr_busy.erase(it);
    DropDirAttrLocked(ino_);
  }
  AttrOp(const AttrOp &) = delete;
  AttrOp &operator=(const AttrOp &) = delete;

 private:
  fuse_ino_t ino_;
};

/**
 * Marks a rename or rmdir of this daemon in flight (RAII): it may change a
 * directory's own attributes (the one moved or removed), so no kept
 * directory attributes are used meanwhile, and all are dropped at both ends.
 */
class MoveOp {
 public:
  MoveOp() {
    std::lock_guard<std::mutex> g(g_mu);
    ++g_dattr_moves;
    DropAllDirAttrsLocked();
  }
  ~MoveOp() {
    std::lock_guard<std::mutex> g(g_mu);
    --g_dattr_moves;
    DropAllDirAttrsLocked();
  }
  MoveOp(const MoveOp &) = delete;
  MoveOp &operator=(const MoveOp &) = delete;
};

// ---------------------------------------------------------------------------
// Revokes
// ---------------------------------------------------------------------------

/** One kernel invalidation the notifier thread performs. */
struct Inval {
  fuse_ino_t ino = 0;  ///< inode (entry: its directory)
  std::string name;    ///< entry name; empty: the inode's data and listing
  off_t off = 0;       ///< data: first byte of the pages to drop
  off_t len = 0;       ///< data: bytes from off (0: to the end)
};

/**
 * Whether a kernel inode is a directory, with g_mu held.
 * @param ino the inode (0: a negative entry)
 * @return true for a known directory
 */
bool IsDirLocked(fuse_ino_t ino) {
  if (ino == 0) return false;
  auto it = g_nodes.find(ino);
  return it != g_nodes.end() && it->second.is_dir;
}

/** Runs entry invalidations off the poll thread (see the file comment). */
class Notifier {
 public:
  /** Start the thread. */
  void Start() {
    run_ = true;
    thread_ = std::thread([this] { Loop(); });
  }
  /** Stop the thread (pending invalidations are dropped). */
  void Stop() {
    {
      std::lock_guard<std::mutex> g(mu_);
      run_ = false;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
  }
  /**
   * Queue invalidations.
   * @param v the invalidations
   * @return the sequence number Wait takes
   */
  u64 Push(std::vector<Inval> &&v) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto &i : v) q_.push_back(std::move(i));
    queued_ += v.size();
    cv_.notify_all();
    return queued_;
  }
  /**
   * Wait until the invalidations up to `seq` are done.
   * @param seq Push's return
   * @param ms longest wait
   */
  void Wait(u64 seq, u64 ms) {
    std::unique_lock<std::mutex> l(mu_);
    done_cv_.wait_for(l, std::chrono::milliseconds(ms),
                      [&] { return done_ >= seq || !run_; });
  }
  /**
   * @param seq Push's return
   * @return true once the invalidations up to `seq` are done
   */
  bool Done(u64 seq) {
    std::lock_guard<std::mutex> g(mu_);
    return done_ >= seq || !run_;
  }

 private:
  /** Apply queued invalidations until Stop. */
  void Loop() {
    std::unique_lock<std::mutex> l(mu_);
    while (run_) {
      if (q_.empty()) {
        cv_.wait(l);
        continue;
      }
      Inval i = std::move(q_.front());
      q_.pop_front();
      l.unlock();
      if (g_se != nullptr) {
        if (i.name.empty()) {
          fuse_lowlevel_notify_inval_inode(g_se, i.ino, i.off, i.len);
        } else {
          fuse_lowlevel_notify_inval_entry(g_se, i.ino, i.name.data(),
                                           i.name.size());
        }
      }
      l.lock();
      ++done_;
      done_cv_.notify_all();
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  std::deque<Inval> q_;
  u64 queued_ = 0;
  u64 done_ = 0;
  bool run_ = false;
  std::thread thread_;
};

Notifier g_notifier;
/** Longest a revoke ack waits for the kernel to apply entry invalidations. */
constexpr u64 kInvalWaitMs = 50;
/**
 * Revoke-all's invalidations: every name the kernel holds, nobody waits.
 * Their own thread, so thousands of them queued behind directories' kernel
 * locks never delay an invalidation a revoke ack (or a lookup) needs.
 */
Notifier g_lazy_notifier;
/**
 * Moved directories' old dentries (DropOldPlaces). Their own thread: an
 * entry invalidation of the ordinary queue can sit for the whole of a
 * rename here (the rename holds that directory's kernel lock while it waits
 * for a lookup), and a drop queued behind it would wait as long (#1471).
 */
Notifier g_alias_notifier;
/**
 * Page drops after O_DIRECT writes (DropDirectWritePages). Their own thread:
 * one can wait on a page lock the kernel holds for a write of ours.
 */
Notifier g_dio_notifier;


/**
 * Record an attribute revoke of `ino` (g_mu held).
 * @param ino the inode
 * @param seq the revoke's sequence at the container
 */
void NoteAttrRevokeLocked(fuse_ino_t ino, u64 seq) {
  // By id: a directory's kernel inode minted after the revoke (#1472) must
  // still see it.
  g_attr_revs.emplace_back(seq, ToId(ino));
  g_attr_rev_seq = std::max(g_attr_rev_seq, seq);
  if (g_attr_revs.size() > kAttrRevLog) {
    g_attr_rev_trim = std::max(g_attr_rev_trim, g_attr_revs.front().first);
    g_attr_revs.pop_front();
  }
}

/**
 * Whether an attribute revoke of `ino` (or of everything) numbered above
 * `seq` was applied (g_mu held): an answer read after a grant at `seq` may
 * then predate a change. True when that is no longer known.
 * @param ino the inode
 * @param seq the container's revoke sequence at the grant
 */
bool AttrRevokedSinceLocked(fuse_ino_t ino, u64 seq) {
  if (g_attr_all_seq > seq || g_attr_rev_trim > seq) return true;
  const u64 id = ToId(ino);
  for (auto it = g_attr_revs.rbegin();
       it != g_attr_revs.rend() && it->first > seq; ++it) {
    if (it->second == id) return true;
  }
  return false;
}

/**
 * Apply a revoke to one lease of this daemon (g_mu held). It ends the lease
 * unless the lease was granted at or after the revoke (fs_lease.h
 * LeaseGrants): then it reports a change the grant's reads already saw.
 * @param l the lease
 * @param seq the revoke's sequence at the container
 * @return true if the lease ended
 */
bool EndLeaseLocked(LeaseState *l, u64 seq) {
  l->rev_seq = std::max(l->rev_seq, seq);
  if (seq <= l->grant_seq) return false;
  l->until_ms = 0;
  ++l->epoch;
  l->has_dattr = false;
  return true;
}

/**
 * Whether an entry revoke needs no kernel invalidation (g_mu held): this
 * daemon holds the name's lease under a grant numbered at or above the
 * revoke and no later revoke reached it. Every reply that gave the kernel
 * a cached dentry for the name since that grant was read after it (a
 * reply whose read preceded a grant is given entry_timeout 0: the grant
 * moves the lease's epoch), and the kernel asks for the name again only
 * when it holds no valid dentry, so its dentry already reflects the change.
 * @param dir the directory
 * @param name the name
 * @param seq the revoke's sequence
 */
bool EntryCoveredLocked(fuse_ino_t dir, const std::string &name, u64 seq) {
  if (!g_multi) return false;  // one node: entries leases, not name leases
  auto d = g_names.find(dir);
  if (d == g_names.end()) return false;
  auto n = d->second.find(name);
  if (n == d->second.end()) return false;
  const LeaseState &l = n->second;
  return seq <= l.grant_seq && l.rev_seq <= l.grant_seq &&
         l.until_ms > NowMs();
}

/**
 * Revoke everything: every lease ends, every known inode's attributes and
 * every known file name are invalidated. Directory names are left to their
 * (now unleased) timeouts: invalidating one unhashes it, and a process
 * whose working directory it is then fails getcwd (ENOENT) although the
 * directory never moved -- the global revoke is far broader than the
 * change behind it.
 * @param seq the revoke's sequence at the container
 * @param out receives the entry invalidations to queue
 * @param attrs receives the inodes whose attributes to invalidate
 */
void RevokeAllLocked(u64 seq, std::vector<Inval> *out,
                     std::vector<fuse_ino_t> *attrs) {
  g_attr_all_seq = std::max(g_attr_all_seq, seq);
  g_attr_rev_seq = std::max(g_attr_rev_seq, seq);
  for (auto &kv : g_attr) {
    EndLeaseLocked(&kv.second, seq);
    kv.second.pages_stale = true;
  }
  for (auto &kv : g_ent) EndLeaseLocked(&kv.second, seq);
  for (auto &d : g_names) {
    for (auto &n : d.second) EndLeaseLocked(&n.second, seq);
  }
  for (const auto &kv : g_nodes) {
    attrs->push_back(kv.first);
    if (kv.first == FUSE_ROOT_ID || kv.second.is_dir) continue;
    if (kv.second.parent == 0 || g_nodes.count(kv.second.parent) == 0) {
      continue;
    }
    out->push_back({kv.second.parent, kv.second.name});
  }
  // Names removed here may still be negative dentries: drop those too
  // (directory names keep to their timeouts, as above).
  std::unordered_map<fuse_ino_t, std::unordered_set<std::string>> dir_names;
  for (const auto &kv : g_nodes) {
    if (kv.second.is_dir) dir_names[kv.second.parent].insert(kv.second.name);
  }
  for (const auto &kv : g_kdents) {
    auto d = dir_names.find(kv.first);
    for (const auto &n : kv.second) {
      if (n.second != 0) continue;  // positive file names: pushed above
      if (d == dir_names.end() || d->second.count(n.first) == 0) {
        out->push_back({kv.first, n.first});
      }
    }
  }
}

/**
 * kRevokeDir: both leases on one directory end, and every file name the
 * kernel may hold in it is invalidated (directory names keep to their
 * timeouts, as in RevokeAllLocked). While a mutation of ours holds the
 * directory the names are deferred to its end (FlushDeferred).
 * @param dir the directory
 * @param seq the revoke's sequence at the container
 * @param later receives the invalidations to apply before the ack
 * @param attrs receives the directory, whose attributes to invalidate
 * @return true if `later` grew (the ack waits for it)
 */
bool RevokeDirLocked(fuse_ino_t dir, u64 seq, std::vector<Inval> *later,
                     std::vector<fuse_ino_t> *attrs) {
  LeaseState &a = g_attr[dir];
  EndLeaseLocked(&a, seq);
  a.pages_stale = true;
  NoteAttrRevokeLocked(dir, seq);
  EndLeaseLocked(&g_ent[dir], seq);
  auto nl = g_names.find(dir);
  if (nl != g_names.end()) {
    for (auto &n : nl->second) EndLeaseLocked(&n.second, seq);
  }
  attrs->push_back(dir);
  auto k = g_kdents.find(dir);
  if (k == g_kdents.end()) return false;
  const bool defer = g_dirops.count(dir) != 0;
  bool grew = false;
  for (const auto &n : k->second) {
    auto nd = g_nodes.find(n.second);
    if (n.second != 0 && nd != g_nodes.end() && nd->second.is_dir) continue;
    if (defer) {
      g_deferred[dir].push_back({n.first, true});
    } else {
      later->push_back({dir, n.first});
      grew = true;
    }
  }
  return grew;
}

/**
 * Apply one entry revoke (kRevokeEntry) to one kernel inode of its
 * directory (g_mu held).
 * @param r the revoke
 * @param ino the directory's kernel inode
 * @param later receives the invalidation to apply before the ack
 * @return true if `later` grew (the ack waits for it)
 */
bool RevokeEntryLocked(const hfs::LeaseRevoke &r, fuse_ino_t ino,
                       std::vector<Inval> *later) {
  ++g_ent[ino].epoch;
  auto d = g_names.find(ino);
  if (d != g_names.end()) {
    auto n = d->second.find(r.name_);
    // The container dropped the lease, unless it granted it again since.
    if (n != d->second.end()) EndLeaseLocked(&n->second, r.seq_);
  }
  if (EntryCoveredLocked(ino, r.name_, r.seq_)) {
    ++g_rstats.skipped;
    return false;  // the kernel's dentry was given after this change
  }
  // A mutation of ours in that directory is in flight: the kernel holds the
  // directory until our reply, so the invalidation is deferred to the
  // mutation's end (FlushDeferred), not dropped -- it may be another node's
  // later change to the same name. Deferred before the held-name check: our
  // own operation there may be about to give the kernel that very name (a
  // rename or create whose reply has not been recorded yet).
  if (g_dirops.count(ino) != 0) {
    ++g_rstats.deferred;
    g_deferred[ino].push_back({r.name_, r.own_ != 0, r.seq_});
    return false;
  }
  if (g_multi) {
    auto k = g_kdents.find(ino);
    if (k == g_kdents.end() || k->second.count(r.name_) == 0) {
      ++g_rstats.skipped;
      return false;  // the kernel holds no dentry for it: nothing to drop
    }
    if (r.own_ != 0 && IsDirLocked(k->second.at(r.name_))) {
      ++g_rstats.skipped;
      return false;  // our own move's echo: unhashing it breaks getcwd
    }
  }
  later->push_back({ino, r.name_});
  return true;
}

/**
 * Apply one attribute revoke (kRevokeAttr) to one kernel inode (g_mu held).
 * @param ino the kernel inode
 * @param seq the revoke's sequence at the container
 * @param later receives a directory's listing invalidation
 * @param attrs receives the inode, whose attributes to invalidate
 */
void RevokeAttrLocked(fuse_ino_t ino, u64 seq, std::vector<Inval> *later,
                      std::vector<fuse_ino_t> *attrs) {
  LeaseState &l = g_attr[ino];
  EndLeaseLocked(&l, seq);
  l.pages_stale = true;
  {
    std::lock_guard<std::mutex> dg(g_dsz_mu);  // never takes g_mu
    g_dsz.erase(ino);
  }
  NoteAttrRevokeLocked(ino, seq);
  attrs->push_back(ino);
  auto n = g_nodes.find(ino);
  if (n != g_nodes.end() && n->second.is_dir) later->push_back({ino, ""});
}

/**
 * The LeaseHolder callback: apply a batch of revokes before it is acked.
 * An entry revoke for a name the kernel holds is always applied: whether
 * the name still means what the kernel holds cannot be read reliably here
 * (this node's copy of the directory may not have the change yet). A revoke
 * of an id applies to every kernel inode of it (InosOf, #1472).
 * @param revs the revokes
 */
void OnRevokes(const std::vector<hfs::LeaseRevoke> &revs) {
  LogStatsMaybe();
  std::vector<Inval> later;
  std::vector<Inval> lazy;  ///< revoke-all's: every name, nobody waits
  std::vector<fuse_ino_t> attrs;
  bool wait = false;
  {
    std::lock_guard<std::mutex> g(g_mu);
    for (const auto &r : revs) {
      if (r.kind_ == hfs::kRevokeAll) {
        ++g_rstats.all;
        RevokeAllLocked(r.seq_, &lazy, &attrs);
        continue;
      }
      if (r.kind_ == hfs::kRevokeDir) ++g_rstats.dir;
      if (r.kind_ == hfs::kRevokeAttr) ++g_rstats.attr;
      if (r.kind_ == hfs::kRevokeEntry) ++g_rstats.entry;
      for (fuse_ino_t ino : InosOf(r.id_)) {
        if (r.kind_ == hfs::kRevokeDir) {
          if (RevokeDirLocked(ino, r.seq_, &later, &attrs)) wait = true;
        } else if (r.kind_ == hfs::kRevokeAttr) {
          RevokeAttrLocked(ino, r.seq_, &later, &attrs);
        } else if (r.kind_ == hfs::kRevokeEntry) {
          if (RevokeEntryLocked(r, ino, &later)) wait = true;
        }
      }
    }
  }
  if (g_se == nullptr) return;  // not mounted yet: the kernel holds nothing
  // Attributes only (negative offset): no inode lock, safe on this thread.
  for (fuse_ino_t ino : attrs) {
    fuse_lowlevel_notify_inval_inode(g_se, ino, -1, 0);
  }
  if (!lazy.empty()) g_lazy_notifier.Push(std::move(lazy));
  if (later.empty()) return;
  const u64 seq = g_notifier.Push(std::move(later));
  // The kernel applies an entry invalidation under the directory's lock.
  // Free, it does so at once, before the change is acknowledged. Held, it
  // is held by an operation of ours in that directory that may itself be
  // waiting for another node's ack, whose poll waits the same way on us:
  // the wait is bounded short, and the invalidation lands as soon as that
  // operation ends (meanwhile a process here could still see the old name).
  if (wait) {
    const u64 t0 = NowMs();
    g_notifier.Wait(seq, kInvalWaitMs);
    if (NowMs() - t0 >= kInvalWaitMs) ++g_rstats.slow_waits;
  }
}

// ---------------------------------------------------------------------------
// Leases
// ---------------------------------------------------------------------------

/**
 * Before an attribute lease is taken again: if it had lapsed, its container
 * dropped this daemon from the inode's holders, so a change made since then
 * revoked nobody here and the kernel's pages of the file may predate it.
 * The next open drops them (g_mu held).
 * @param l the attribute lease
 */
void NotePagesIfLapsedLocked(LeaseState *l) {
  if (l->until_ms <= NowMs()) l->pages_stale = true;
}

/**
 * Hold a lease, renewing it once less than half of it is left.
 * @param table g_attr or g_ent
 * @param kind LeaseKind
 * @param ino the inode (directory for kLeaseEntries)
 * @param epoch receives the lease's epoch BEFORE any renewal (compare it
 *        after the answer the kernel will cache was fetched)
 * @param fresh set true when a lease was newly taken (not extended)
 * @return seconds of lease left
 */
double HoldLease(std::unordered_map<fuse_ino_t, LeaseState> *table, u32 kind,
                 fuse_ino_t ino, u64 *epoch, bool *fresh) {
  const u64 now = NowMs();
  {
    std::lock_guard<std::mutex> g(g_mu);
    LeaseState &l = (*table)[ino];
    *epoch = l.epoch;
    if (fresh != nullptr) *fresh = l.until_ms <= now;
    if (l.until_ms > now + hfs::kMaxDaemonLeaseMs / 2) {
      return static_cast<double>(l.until_ms - now) / 1000.0;
    }
  }
  const u32 ms = g_lease->Lease(kind, {ToId(ino)});
  std::lock_guard<std::mutex> g(g_mu);
  LeaseState &l = (*table)[ino];
  if (l.epoch != *epoch || ms == 0) return 0.0;  // revoked meanwhile
  if (table == &g_attr) NotePagesIfLapsedLocked(&l);
  l.until_ms = now + ms;
  return static_cast<double>(ms) / 1000.0;
}

/**
 * Seconds a lease has left, or 0 if it was revoked since `epoch`.
 * @param table g_attr or g_ent
 * @param ino the inode
 * @param epoch HoldLease's epoch
 */
double LeaseLeft(std::unordered_map<fuse_ino_t, LeaseState> *table,
                 fuse_ino_t ino, u64 epoch) {
  std::lock_guard<std::mutex> g(g_mu);
  auto it = table->find(ino);
  const u64 now = NowMs();
  if (it == table->end() || it->second.epoch != epoch ||
      it->second.until_ms <= now) {
    return 0.0;
  }
  return static_cast<double>(it->second.until_ms - now) / 1000.0;
}

/**
 * Hold a kLeaseName on one name of a directory, renewing it once less than
 * half of it is left (several nodes: a positive dentry's lease).
 * @param dir the directory
 * @param name the name
 * @param epoch receives the lease's epoch BEFORE any renewal
 * @return seconds of lease left
 */
double HoldNameLease(fuse_ino_t dir, const std::string &name, u64 *epoch) {
  const u64 now = NowMs();
  {
    std::lock_guard<std::mutex> g(g_mu);
    LeaseState &l = g_names[dir][name];
    *epoch = l.epoch;
    if (l.until_ms > now + hfs::kMaxDaemonLeaseMs / 2) {
      return static_cast<double>(l.until_ms - now) / 1000.0;
    }
  }
  const u32 ms = g_lease->LeaseName(ToId(dir), name);
  std::lock_guard<std::mutex> g(g_mu);
  LeaseState &l = g_names[dir][name];
  if (l.epoch != *epoch || ms == 0) return 0.0;  // revoked meanwhile
  l.until_ms = now + ms;
  return static_cast<double>(ms) / 1000.0;
}

/**
 * Seconds a name's lease has left, or 0 if it was revoked since `epoch`.
 * @param dir the directory
 * @param name the name
 * @param epoch HoldNameLease's epoch
 */
double NameLeaseLeft(fuse_ino_t dir, const std::string &name, u64 epoch) {
  std::lock_guard<std::mutex> g(g_mu);
  auto d = g_names.find(dir);
  if (d == g_names.end()) return 0.0;
  auto it = d->second.find(name);
  const u64 now = NowMs();
  if (it == d->second.end() || it->second.epoch != epoch ||
      it->second.until_ms <= now) {
    return 0.0;
  }
  return static_cast<double>(it->second.until_ms - now) / 1000.0;
}

/**
 * The xattr generation of an inode, read before a stat (NoteXattrs).
 * @param ino the inode
 * @return its xgen
 */
u64 XattrGen(fuse_ino_t ino) {
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_attr.find(ino);
  return it == g_attr.end() ? 0 : it->second.xgen;
}

/**
 * Record whether an inode has xattrs, from a stat made under its attribute
 * lease, unless the lease was revoked or an xattr change of ours overlapped.
 * @param ino the inode
 * @param epoch the lease's epoch when the stat began
 * @param xgen XattrGen when the stat began
 * @param has_xattr what the stat reported
 */
void NoteXattrs(fuse_ino_t ino, u64 epoch, u64 xgen, bool has_xattr) {
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_attr.find(ino);
  if (it == g_attr.end() || it->second.epoch != epoch ||
      it->second.xgen != xgen) {
    return;
  }
  it->second.no_xattr = !has_xattr;
}

/**
 * Whether a getxattr can be answered ENODATA without asking: the attribute
 * lease is held and the inode had no xattrs under it.
 * @param ino the inode
 */
bool NoXattrsUnderLease(fuse_ino_t ino) {
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_attr.find(ino);
  return it != g_attr.end() && it->second.no_xattr &&
         it->second.until_ms > NowMs();
}

/**
 * Mark an xattr change of ours on an inode (before and after it is sent).
 * @param ino the inode
 */
void BumpXattrGen(fuse_ino_t ino) {
  std::lock_guard<std::mutex> g(g_mu);
  LeaseState &l = g_attr[ino];
  ++l.xgen;
  ++g_xattr_ops;
  l.no_xattr = false;
}

/**
 * Whether an open may keep the kernel's pages of `ino`: only while this
 * daemon holds its attribute lease and no revoke came since the pages were
 * last dropped. Answering false records that this open drops them.
 * @param ino the inode
 * @return true to set keep_cache
 */
bool KeepPages(fuse_ino_t ino) {
  std::lock_guard<std::mutex> g(g_mu);
  auto it = g_attr.find(ino);
  if (it == g_attr.end()) return false;
  if (it->second.until_ms > NowMs() && !it->second.pages_stale) return true;
  it->second.pages_stale = false;  // keep_cache off: the open drops them
  return false;
}

/**
 * Record a kernel reference (lookup reply) to an inode.
 * @param ino the inode
 * @param parent the directory it was reached in
 * @param path the name it was reached by
 * @param is_dir whether it is a directory
 */
void Intern(fuse_ino_t ino, fuse_ino_t parent, const std::string &path,
            bool is_dir) {
  std::lock_guard<std::mutex> g(g_mu);
  const std::string name = path.substr(path.find_last_of('/') + 1);
  Node &n = g_nodes[ino];
  if (ino != FUSE_ROOT_ID) {
    n.parent = parent;
    n.name = name;
  }
  n.path = path;
  n.is_dir = is_dir;
  ++n.nlookup;
  g_kdents[parent][name] = ino;
}

/**
 * Note that the kernel may keep a (negative) dentry for a name this daemon
 * removed or renamed away.
 * @param dir the directory
 * @param name the name
 */
void NoteKernelName(fuse_ino_t dir, const char *name) {
  std::lock_guard<std::mutex> g(g_mu);
  g_kdents[dir][name] = 0;
}

/**
 * Drop kernel references; at the last, release the inode's leases.
 * @param items (inode, count) pairs
 */
void ForgetMany(const std::vector<std::pair<fuse_ino_t, u64>> &items) {
  std::vector<u64> attr_ids;
  std::vector<u64> ent_ids;
  {
    std::lock_guard<std::mutex> g(g_mu);
    for (const auto &it : items) {
      auto n = g_nodes.find(it.first);
      if (n == g_nodes.end()) continue;
      n->second.nlookup -= std::min(n->second.nlookup, it.second);
      if (n->second.nlookup != 0 || it.first == FUSE_ROOT_ID) continue;
      const u64 id = ToId(it.first);
      ClearDataErr(id);
      ForgetPeerLoss(id);  // no handle is open on it
      g_nodes.erase(n);
      g_kdents.erase(it.first);
      g_names.erase(it.first);  // their leases end on their own
      const bool had_attr = g_attr.erase(it.first) != 0;
      const bool had_ent = g_ent.erase(it.first) != 0;
      ForgetPlaceIno(it.first);
      // Another kernel inode of the same directory (#1472) may still hold
      // the id's lease: it is released with the last of them.
      bool attr_live = false, ent_live = false;
      for (fuse_ino_t o : InosOf(id)) {
        attr_live = attr_live || g_attr.count(o) != 0;
        ent_live = ent_live || g_ent.count(o) != 0;
      }
      if (had_attr && !attr_live) attr_ids.push_back(id);
      if (had_ent && !ent_live) ent_ids.push_back(id);
    }
  }
  if (!attr_ids.empty()) g_lease->Release(hfs::kLeaseAttr, attr_ids);
  if (!ent_ids.empty()) g_lease->Release(hfs::kLeaseEntries, ent_ids);
}

// ---------------------------------------------------------------------------
// Attributes
// ---------------------------------------------------------------------------

/** The attributes Getattr and Open report. */
struct Attr {
  bool exists = false;
  bool is_dir = false;
  bool is_symlink = false;
  u64 id = 0, size = 0, ctime = 0, mtime = 0, atime = 0;
  u32 uid = 0xFFFFFFFFu, gid = 0xFFFFFFFFu, mode = 0xFFFFFFFFu, nlink = 1;
  bool has_xattr = true;  ///< false: the inode has no extended attributes
};

/** Leases a getattr takes in the same round trip. */
struct LeaseAsk {
  u32 flags = 0;      ///< hfs::kGetattrLease* bits
  u64 name_dir = 0;   ///< kGetattrLeaseName: the directory's packed id
  std::string name;   ///< kGetattrLeaseName: the name
  u32 attr_ms = 0;    ///< out: the attribute lease granted
  u32 name_ms = 0;    ///< out: the name lease granted
  u64 seq = 0;        ///< out: the container's revoke sequence at the grant
};

/**
 * Stat by path or, for an inode, by id ("\x01id:<packed>").
 * @param what a path or hfs::FsIdStatPath(id)
 * @param a receives the attributes
 * @param ask leases to take in the same task (null: none)
 * @return 0 or an errno (ENOENT when it does not exist)
 */
int Stat(const std::string &what, Attr *a, LeaseAsk *ask = nullptr) {
  auto t = ask != nullptr
               ? g_cfs->AsyncGetattrLeased(what, g_lease->Id(), ask->flags,
                                           hfs::kMaxDaemonLeaseMs,
                                           ask->name_dir, ask->name)
               : g_cfs->AsyncGetattr(what);
  t.Wait();
  if (ask != nullptr) {
    ask->attr_ms = t->attr_ms_;
    ask->name_ms = t->name_ms_;
    ask->seq = t->grant_seq_;
  }
  if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
  if (t->exists_ == 0) return ENOENT;
  a->exists = true;
  a->is_dir = t->is_dir_ != 0;
  a->is_symlink = t->is_symlink_ != 0;
  a->id = t->ino_;
  a->size = t->size_;
  a->ctime = t->ctime_;
  a->mtime = t->mtime_;
  a->atime = t->atime_;
  a->uid = t->uid_;
  a->gid = t->gid_;
  a->mode = t->mode_;
  a->nlink = t->nlink_;
  a->has_xattr = t->has_xattr_ != 0;
  if (g_data.adjust && !a->is_dir && !a->is_symlink) {
    // Bytes this process wrote and has not published yet (shm_hash).
    g_data.adjust(a->id, &a->size, &a->mtime);
  }
  return 0;
}

/**
 * The attributes of a kernel inode, stated by its id: a file's names may
 * have moved or gone while it is open, and a directory may have been moved
 * by another node since this daemon last saw its path.
 * @param ino the inode
 * @param a receives the attributes
 * @param ask leases to take in the same task (null: none)
 * @return 0 or an errno
 */
int StatIno(fuse_ino_t ino, Attr *a, LeaseAsk *ask = nullptr) {
  if (ino == FUSE_ROOT_ID) return Stat("/", a, ask);
  bool is_dir = false;
  {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_nodes.find(ino);
    is_dir = it != g_nodes.end() && it->second.is_dir;
  }
  // A directory by its id too (hfs::FsDirIdPath): its times live with its
  // entries, which a stat by id reads as well, and the path this daemon
  // last saw for it goes stale when another node moves it (#1471).
  if (is_dir) return Stat(hfs::FsDirIdPath(ToId(ino)), a, ask);
  return Stat(hfs::FsIdStatPath(ToId(ino)), a, ask);
}

/**
 * Apply the entry revokes deferred while this daemon mutated `dir`. A revoke
 * that arrived then may be another node's later change to the same name
 * (two renames onto one target), so none is dropped, even for a name our
 * own operation just replied (re-looking it up is cheap; trusting a stat
 * here is not: this node's copy of the directory may lack the change).
 * A directory name is dropped only when another node moved or removed it:
 * the kernel cannot splice a directory in at its new place while its old
 * dentry stands (d_splice_alias needs the rename lock, and fails ESTALE
 * when a rename here holds it). Our own move's echo is left alone:
 * invalidating a directory we just moved unhashes it under any process
 * whose working directory it is.
 * The revokes were acked when deferred, so nothing waits: the invalidation
 * takes the directory's kernel lock, which the next create there may
 * already hold.
 * @param dir the directory
 */
void FlushDeferred(fuse_ino_t dir) {
  std::vector<Inval> later;
  {
    std::lock_guard<std::mutex> g(g_mu);
    auto it = g_deferred.find(dir);
    if (it == g_deferred.end()) return;
    // One entry per name: foreign if any revoke of it came from elsewhere.
    std::unordered_map<std::string, bool> names;
    for (auto &dn : it->second) {
      // Re-granted by the very mutation that deferred it (ChangeGrants).
      if (EntryCoveredLocked(dir, dn.name, dn.seq)) continue;
      auto ins = names.emplace(std::move(dn.name), dn.own);
      if (!ins.second) ins.first->second = ins.first->second && dn.own;
    }
    g_deferred.erase(it);
    auto k = g_kdents.find(dir);
    for (auto &[n, own] : names) {
      fuse_ino_t held = 0;
      bool kernel_has = !g_multi;
      if (k != g_kdents.end()) {
        auto h = k->second.find(n);
        if (h != k->second.end()) {
          held = h->second;
          kernel_has = true;
        }
      }
      // Our operation's reply is recorded by now: a name the kernel still
      // holds no dentry for (every one it holds is recorded) needs none.
      if (!kernel_has) continue;
      // A directory: only another node's move of it is dropped (the kernel
      // cannot splice it in at its new place while the old alias stands).
      if (own && IsDirLocked(held)) continue;
      later.push_back({dir, n});
    }
  }
  if (later.empty() || g_se == nullptr) return;
  // The prompt queue, not the revoke-all one: these follow the reply at
  // once, while the kernel's lock is usually free, and a process here may
  // look the name up right after (another node's rename onto it is acked).
  g_notifier.Push(std::move(later));
}

/** Fill a struct stat (the module's defaults: the mounting user, 0644/0755).
 */
void ToStat(const Attr &a, struct stat *st) {
  std::memset(st, 0, sizeof(*st));
  st->st_ino = ToIno(a.id);
  const bool have_mode = a.mode != 0xFFFFFFFFu;
  const u32 perm = a.mode & 07777u;
  if (a.is_dir) {
    st->st_mode = S_IFDIR | (have_mode ? perm : 0755u);
    st->st_nlink = 2;
  } else if (a.is_symlink) {
    st->st_mode = S_IFLNK | 0777;
    st->st_nlink = 1;
  } else {
    st->st_mode = S_IFREG | (have_mode ? perm : 0644u);
    st->st_nlink = a.nlink;
  }
  st->st_size = static_cast<off_t>(a.size);
  st->st_uid = a.uid != 0xFFFFFFFFu ? a.uid : geteuid();
  st->st_gid = a.gid != 0xFFFFFFFFu ? a.gid : getegid();
  st->st_blksize = 4096;
  st->st_blocks = static_cast<blkcnt_t>((a.size + 511) / 512);
  auto ts = [](u64 ns) {
    struct timespec t;
    t.tv_sec = static_cast<time_t>(ns / 1000000000ull);
    t.tv_nsec = static_cast<long>(ns % 1000000000ull);
    return t;
  };
  st->st_atim = ts(a.atime);
  st->st_mtim = ts(a.mtime != 0 ? a.mtime : a.ctime);
  st->st_ctim = ts(a.ctime);
}

/**
 * The kernel inode number to reply a directory under at (parent, name), and
 * the old dentry to drop when it moved (#1472, see "Per-place directory
 * inode numbers"). The number the kernel already holds is kept when the
 * kernel holds none, or holds it in the same parent (renamed within it: the
 * kernel moves that dentry without the rename lock). Otherwise -- another
 * node moved the directory to another parent -- a new number is minted, and
 * the kernel's dentry at the old place is dropped: the directory is no
 * longer there. g_mu held.
 * @param id the directory's packed id
 * @param parent the directory it is replied in
 * @param drop receives the old dentry to invalidate
 * @return the kernel inode number to reply
 */
fuse_ino_t PlaceDirLocked(u64 id, fuse_ino_t parent, std::vector<Inval> *drop) {
  const fuse_ino_t cur = CurIno(id);
  if (cur == FUSE_ROOT_ID) return cur;
  auto it = g_nodes.find(cur);
  if (it == g_nodes.end() || it->second.parent == parent) return cur;
  const Node &n = it->second;
  if (n.parent != 0) {
    auto k = g_kdents.find(n.parent);
    if (k != g_kdents.end()) {
      auto h = k->second.find(n.name);
      if (h != k->second.end() && h->second == cur) {
        h->second = 0;
        drop->push_back({n.parent, n.name});
      }
    }
  }
  ++g_rstats.moved_dirs;
  return MintPlaceIno(id);
}

/**
 * Drop the old dentries PlaceDirLocked returned, waiting a bounded time so
 * that the directory rarely shows at both places here. The wait never fails
 * the lookup: the reply's number is a fresh kernel inode, so the kernel has
 * no alias to move whether or not the drop landed. The drop takes the old
 * directory's kernel lock, which an operation of ours may hold (the very
 * rename whose lookup this is); it then lands when that operation ends.
 * @param drop the invalidations
 */
void DropOldPlaces(std::vector<Inval> &&drop) {
  if (drop.empty()) return;
  const u64 seq = g_alias_notifier.Push(std::move(drop));
  g_alias_notifier.Wait(seq, kInvalWaitMs);
}

/**
 * What a getattr's lease adoption needs, read before it is sent (g_mu).
 */
struct LeaseMark {
  u64 t0 = 0;     ///< when the getattr was sent (steady ms)
  u64 xops = 0;   ///< g_xattr_ops then
  u64 dgen = 0;   ///< the inode's LeaseState::dgen then (MarkLeases(ino))
  u64 mgen = 0;   ///< g_dattr_gen then
};

/**
 * @param ino the inode the getattr is for (0: not known yet)
 * @return a LeaseMark taken now
 */
LeaseMark MarkLeases(fuse_ino_t ino = 0) {
  LeaseMark m;
  m.t0 = NowMs();
  std::lock_guard<std::mutex> g(g_mu);
  m.xops = g_xattr_ops;
  m.mgen = g_dattr_gen;
  if (ino != 0) m.dgen = g_attr[ino].dgen;
  return m;
}

/**
 * Seconds a lease has left (g_mu held).
 * @param l the lease
 * @return seconds, 0 when ended
 */
double LeftLocked(const LeaseState &l) {
  const u64 now = NowMs();
  return l.until_ms > now ? static_cast<double>(l.until_ms - now) / 1000.0
                          : 0.0;
}

/**
 * Adopt the attribute lease a getattr (or a change's grants) took, unless a
 * revoke of the inode (or of everything) numbered after the grant was
 * applied: then the answer may predate a change, and the kernel is told not
 * to keep it (g_mu held).
 * @param ino the inode
 * @param ms the lease the container granted (0: none)
 * @param t0 when the request was sent (steady ms)
 * @param seq the container's revoke sequence at the grant
 * @param epoch receives the lease's epoch
 * @return seconds the kernel may keep the attributes
 */
double AdoptAttrLeaseLocked(fuse_ino_t ino, u32 ms, u64 t0, u64 seq,
                            u64 *epoch) {
  LeaseState &l = g_attr[ino];
  *epoch = l.epoch;
  if (ms == 0 || AttrRevokedSinceLocked(ino, seq)) return 0.0;
  NotePagesIfLapsedLocked(&l);
  l.until_ms = std::max(l.until_ms, t0 + ms);
  l.grant_seq = std::max(l.grant_seq, seq);
  return LeftLocked(l);
}

/**
 * Adopt a name lease granted with a change of ours or a lookup's getattr,
 * unless a revoke of the name numbered after the grant was applied (g_mu
 * held). Operations of ours on the name still in flight read it before the
 * grant: the epoch moves, so they cache nothing.
 * @param dir the directory
 * @param name the name
 * @param ms the lease the container granted (0: none)
 * @param t0 when the request was sent (steady ms)
 * @param seq the container's revoke sequence at the grant
 * @param epoch receives the lease's epoch after the adoption
 * @return seconds the name may be cached
 */
double AdoptNameLeaseLocked(fuse_ino_t dir, const std::string &name, u32 ms,
                            u64 t0, u64 seq, u64 *epoch) {
  LeaseState &l = g_names[dir][name];
  // A grant older than one already adopted read before it: cache nothing.
  if (ms == 0 || l.rev_seq > seq || seq < l.grant_seq) {
    *epoch = l.epoch;
    return 0.0;
  }
  ++l.epoch;
  l.until_ms = std::max(l.until_ms, t0 + ms);
  l.grant_seq = seq;
  *epoch = l.epoch;
  return LeftLocked(l);
}

/**
 * Keep a directory's attributes, read at or after grant `seq` under its
 * attribute lease, to answer the kernel's next getattr of it here (g_mu
 * held). An older read never replaces a newer one, and a getattr that
 * overlapped an own change of the directory keeps nothing.
 * @param dir the directory's kernel inode
 * @param st the attributes
 * @param seq the container's revoke sequence at the grant
 * @param m the mark taken before the getattr was sent (null: the grants of
 *        an own change, read after it)
 */
void KeepDirAttrLocked(fuse_ino_t dir, const struct stat &st, u64 seq,
                       const LeaseMark *m) {
  LeaseState &l = g_attr[dir];
  if (l.until_ms <= NowMs() || AttrRevokedSinceLocked(dir, seq)) return;
  if (HasDirAttrLocked(l) && l.dattr_seq > seq) return;
  if (m != nullptr && (m->dgen != l.dgen || m->mgen != g_dattr_gen ||
                       g_dattr_busy.count(dir) != 0 ||
                       g_dirops.count(dir) != 0 || g_dattr_moves != 0)) {
    return;
  }
  l.dattr = st;
  l.dattr_seq = seq;
  l.dattr_mgen = g_dattr_gen;
  l.has_dattr = true;
}

/**
 * A directory's attributes kept under its live attribute lease (g_mu held).
 * @param dir the directory's kernel inode
 * @param st receives the attributes
 * @return seconds the kernel may keep them; 0: none kept
 */
double KeptDirAttrLocked(fuse_ino_t dir, struct stat *st) {
  if (g_dattr_moves != 0 || g_dirops.count(dir) != 0 ||
      g_dattr_busy.count(dir) != 0) {
    return 0.0;  // an own change of it is in flight
  }
  auto it = g_attr.find(dir);
  if (it == g_attr.end() || !HasDirAttrLocked(it->second)) return 0.0;
  const double left = LeftLocked(it->second);
  // A margin: the kernel must not keep them past the lease.
  if (left < 0.05) return 0.0;
  *st = it->second.dattr;
  return left;
}

/**
 * Reply an absent name on several nodes as a negative dentry, cached for as
 * long as the name's lease covers it. The lease is on the name whether or
 * not it exists, so a create of it anywhere revokes it before that create
 * is acknowledged, and the revoke drops the negative dentry. The name is
 * recorded as held before the lease left is read: a revoke landing after
 * the read then finds it and invalidates it; one landing before zeroes it.
 * @param parent the directory
 * @param leaf the name
 * @param held_s the name lease's seconds left
 * @param epoch the name lease's epoch when they were read
 * @param e receives the negative entry (ino 0)
 * @return 0
 */
int NegativeLeased(fuse_ino_t parent, const std::string &leaf, double held_s,
                   u64 epoch, struct fuse_entry_param *e) {
  if (held_s <= 0.0) return 0;  // entry_timeout 0: nothing cached
  NoteKernelName(parent, leaf.c_str());
  e->entry_timeout = std::min(held_s, NameLeaseLeft(parent, leaf, epoch));
  return 0;
}

/**
 * What a lookup of `leaf` in kernel directory `parent` stats: the name in
 * that directory by its id (hfs::FsDirIdPath), not the path this daemon
 * last saw for it. The kernel holds the directory wherever it now is; that
 * path goes stale when another node moves it or an ancestor, and its
 * "absent" answer for a name the directory holds was cached as a negative
 * dentry under the name's lease (#1471). The root never moves.
 * @param parent the directory (kernel inode)
 * @param path the name's full path (the root's children keep it)
 * @return the Stat argument
 */
std::string LookupWhat(fuse_ino_t parent, const std::string &path) {
  if (parent == FUSE_ROOT_ID) return path;
  return hfs::FsDirIdPath(ToId(parent), path.substr(path.rfind('/') + 1));
}

/**
 * The name lease a lookup holds before it reads the name: kept, when more
 * than half of it is left, or renewed by the lookup's getattr itself
 * (kGetattrLeaseName). Renewing only past half its life keeps the grants
 * (and the owed revokes they cause) rare in a shared directory.
 * @param dir the directory
 * @param name the name
 * @param epoch receives the lease's epoch now (a kept lease)
 * @return true when the getattr must take the lease
 */
bool NeedNameLease(fuse_ino_t dir, const std::string &name, u64 *epoch) {
  std::lock_guard<std::mutex> g(g_mu);
  LeaseState &l = g_names[dir][name];
  *epoch = l.epoch;
  return l.until_ms <= NowMs() + hfs::kMaxDaemonLeaseMs / 2;
}

/**
 * The name lease a lookup ends up with (g_mu held): the one its getattr
 * took, or the one it kept, if no revoke reached it meanwhile.
 * @param dir the directory
 * @param name the name
 * @param ask the getattr's leases (name_ms 0 when it took none)
 * @param t0 when the getattr was sent
 * @param renew whether the getattr took the lease
 * @param epoch the kept lease's epoch (NeedNameLease); receives the lease's
 *        epoch after the lookup
 * @return seconds the name may be cached
 */
double NameLeaseAfterLocked(fuse_ino_t dir, const std::string &name,
                            const LeaseAsk &ask, u64 t0, bool renew,
                            u64 *epoch) {
  if (renew) {
    return AdoptNameLeaseLocked(dir, name, ask.name_ms, t0, ask.seq, epoch);
  }
  LeaseState &l = g_names[dir][name];
  if (l.epoch != *epoch) return 0.0;  // revoked while the getattr ran
  return LeftLocked(l);
}

/**
 * Resolve a name on several nodes: one getattr at this node's container
 * takes the name's lease (when it needs renewing) and the inode's attribute
 * lease before it reads them, so a change after the read revokes them.
 * @param parent the directory
 * @param path the name's full path
 * @param e receives the entry (ino 0: absent, a negative dentry under the
 *        name lease)
 * @return 0 or an errno
 */
int ResolveLeased(fuse_ino_t parent, const std::string &path,
                  struct fuse_entry_param *e) {
  std::memset(e, 0, sizeof(*e));
  const std::string leaf = path.substr(path.rfind('/') + 1);
  u64 name_epoch = 0;
  const bool renew = NeedNameLease(parent, leaf, &name_epoch);
  const LeaseMark m = MarkLeases();
  LeaseAsk ask;
  ask.flags = hfs::kGetattrLeaseAttr;
  if (renew) {
    ask.flags |= hfs::kGetattrLeaseName;
    ask.name_dir = ToId(parent);
    ask.name = leaf;
  }
  Attr a;
  const int rc = Stat(LookupWhat(parent, path), &a, &ask);
  if (rc != 0 && rc != ENOENT) return rc;
  double held_s = 0.0;
  {
    std::lock_guard<std::mutex> g(g_mu);
    held_s = NameLeaseAfterLocked(parent, leaf, ask, m.t0, renew, &name_epoch);
  }
  if (rc == ENOENT) return NegativeLeased(parent, leaf, held_s, name_epoch, e);
  fuse_ino_t ino = ToIno(a.id);
  std::vector<Inval> drop;  ///< a moved directory's old dentry
  double attr_s = 0.0;
  u64 attr_epoch = 0, xgen = 0;
  bool xok = false;
  struct stat st;
  ToStat(a, &st);
  {
    std::lock_guard<std::mutex> g(g_mu);
    if (a.is_dir) ino = PlaceDirLocked(a.id, parent, &drop);
    attr_s = AdoptAttrLeaseLocked(ino, ask.attr_ms, m.t0, ask.seq, &attr_epoch);
    xok = g_xattr_ops == m.xops;
    xgen = g_attr[ino].xgen;
  }
  const double ent_s =
      std::min(held_s, NameLeaseLeft(parent, leaf, name_epoch));
  if (attr_s > 0.0 && xok) NoteXattrs(ino, attr_epoch, xgen, a.has_xattr);
  e->ino = ino;
  e->generation = 1;
  e->attr = st;
  e->attr_timeout = attr_s;
  // The dentry is the name -> inode binding, which the name lease covers:
  // its timeout does not follow the attribute lease. A busy directory's
  // attribute lease is revoked by every create in it (its mtime moves), and
  // tying the two made every path walk through it look the directory up
  // again (#1459: about 6 lookups per open in mdtest-hard).
  e->entry_timeout = ent_s;
  Intern(ino, parent, path, a.is_dir);
  DropOldPlaces(std::move(drop));
  return 0;
}

/**
 * Resolve `name` in `parent` for the kernel: take the entries lease (several
 * nodes: on this name; one node: on the directory), stat the name, take the
 * inode's attribute lease. A revoke landing meanwhile zeroes the timeout it
 * touched.
 * @param parent the directory
 * @param path the name's full path
 * @param e receives the entry (ino 0: a negative entry)
 * @return 0 or an errno
 */
int Resolve(fuse_ino_t parent, const std::string &path,
            struct fuse_entry_param *e) {
  if (g_multi) return ResolveLeased(parent, path, e);
  std::memset(e, 0, sizeof(*e));
  u64 ent_epoch = 0;
  // Several nodes: a lease on this name only (no negative dentries there);
  // one node: the directory's, which also covers negative dentries.
  const std::string leaf = path.substr(path.rfind('/') + 1);
  double ent_s = g_multi ? HoldNameLease(parent, leaf, &ent_epoch)
                         : HoldLease(&g_ent, hfs::kLeaseEntries, parent,
                                     &ent_epoch, nullptr);
  Attr a;
  const std::string what = LookupWhat(parent, path);
  int rc = Stat(what, &a);
  if (rc == ENOENT) {
    // Negative dentries only on one node: on several, a create elsewhere
    // would have to invalidate one under the directory's kernel lock.
    e->entry_timeout = g_multi ? 0.0 : LeaseLeft(&g_ent, parent, ent_epoch);
    return 0;
  }
  if (rc != 0) return rc;
  const fuse_ino_t ino = ToIno(a.id);
  u64 attr_epoch = 0;
  bool fresh = false;
  double attr_s = HoldLease(&g_attr, hfs::kLeaseAttr, ino, &attr_epoch, &fresh);
  bool under_lease = false;  ///< `a` was read with the lease held
  u64 xgen = 0;
  if (fresh && g_multi && attr_s > 0.0) {
    // A change that committed between the stat and the lease revoked no
    // lease of ours: read again under the lease.
    xgen = XattrGen(ino);
    rc = Stat(what, &a);
    if (rc != 0) return rc == ENOENT ? Resolve(parent, path, e) : rc;
    under_lease = ToIno(a.id) == ino;
  }
  ent_s = std::min(ent_s, g_multi ? NameLeaseLeft(parent, leaf, ent_epoch)
                                  : LeaseLeft(&g_ent, parent, ent_epoch));
  attr_s = std::min(attr_s, LeaseLeft(&g_attr, ino, attr_epoch));
  if (under_lease && attr_s > 0.0) {
    NoteXattrs(ino, attr_epoch, xgen, a.has_xattr);
  }
  e->ino = ino;
  e->generation = 1;
  ToStat(a, &e->attr);
  e->attr_timeout = attr_s;
  e->entry_timeout = std::min(ent_s, attr_s);
  Intern(ino, parent, path, a.is_dir);
  return 0;
}

/**
 * Reply with an entry Resolve filled (dropping the reference on failure).
 * @param req the request
 * @param e the entry
 */
void ReplyEntry(fuse_req_t req, const struct fuse_entry_param &e) {
  if (fuse_reply_entry(req, &e) != 0 && e.ino != 0) {
    ForgetMany({{e.ino, 1}});
  }
}

// ---------------------------------------------------------------------------
// A file another node removed under a dentry the kernel still holds (#1323)
// ---------------------------------------------------------------------------
//
// An unlink elsewhere revokes this daemon's lease on the name before it is
// acknowledged, but the kernel applies that invalidation only once it can
// take the directory's lock, and the wait for it is bounded (kInvalWaitMs).
// Meanwhile open(O_CREAT) here still walks onto the old positive dentry: the
// permission check refreshes the inode's revoked attributes (GETATTR) and
// the open goes to the inode (OPEN), and both find the file gone. ENOENT
// there failed the open outright -- the kernel never falls back to CREATE.
// ESTALE makes the VFS walk the path again with LOOKUP_REVAL: the forced
// lookup finds the name gone (or another node's new file under it) and the
// open creates (or opens) as POSIX requires. A plain stat ends in ENOENT, as
// before. The VFS retries an ESTALE syscall once, so a thread is given ESTALE
// for an inode once: if its retry reaches the same inode again (this node's
// view of the directory still names it) the answer is the real ENOENT.

/** A thread's last ESTALE for a vanished inode (guarded by g_stale_mu). */
struct StaleGiven {
  fuse_ino_t ino = 0;
  std::chrono::steady_clock::time_point when;
};
std::mutex g_stale_mu;
std::unordered_map<pid_t, StaleGiven> g_stale_given;
/** Longest a thread's retry may take to come back to the same inode. */
constexpr std::chrono::seconds kStaleRetryBound{1};

/**
 * The errno for an operation that found a file inode gone, given the kernel
 * reached it through a dentry it still holds: ESTALE once per thread and
 * inode (the VFS then looks the path up again), ENOENT on that retry.
 * @param req the request (its thread)
 * @param ino the kernel inode
 * @return ESTALE or ENOENT
 */
int VanishedErrno(fuse_req_t req, fuse_ino_t ino) {
  const pid_t tid = fuse_req_ctx(req)->pid;
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> g(g_stale_mu);
  auto it = g_stale_given.find(tid);
  if (it != g_stale_given.end() && it->second.ino == ino &&
      now - it->second.when < kStaleRetryBound) {
    g_stale_given.erase(it);
    return ENOENT;
  }
  if (g_stale_given.size() >= 4096) g_stale_given.clear();
  g_stale_given[tid] = StaleGiven{ino, now};
  return ESTALE;
}

/**
 * Reply with the attributes of an inode under its attribute lease.
 * @param req the request
 * @param ino the inode
 * @param by_name the kernel asked through a dentry, not an open file: a
 *        file found gone is answered VanishedErrno (#1323)
 */
void ReplyAttr(fuse_req_t req, fuse_ino_t ino, bool by_name = false) {
  // The attribute lease is taken by the getattr itself, before it reads.
  const LeaseMark m = MarkLeases(ino);
  LeaseAsk ask;
  ask.flags = hfs::kGetattrLeaseAttr;
  Attr a;
  const int rc = StatIno(ino, &a, &ask);
  if (rc != 0) {
    if (rc != ENOENT) {
      std::fprintf(stderr, "clio_cte_fuse: getattr of inode %llu failed: "
                   "%s\n", static_cast<unsigned long long>(ino),
                   std::strerror(rc));
    }
    bool file = by_name && rc == ENOENT && ino != FUSE_ROOT_ID;
    if (file) {
      std::lock_guard<std::mutex> g(g_mu);
      file = !IsDirLocked(ino);
    }
    fuse_reply_err(req, file ? VanishedErrno(req, ino) : rc);
    return;
  }
  struct stat st;
  ToStat(a, &st);
  st.st_ino = ino;
  double s = 0.0;
  u64 epoch = 0, xgen = 0;
  bool xok = false;
  {
    std::lock_guard<std::mutex> g(g_mu);
    s = AdoptAttrLeaseLocked(ino, ask.attr_ms, m.t0, ask.seq, &epoch);
    if (a.is_dir && s > 0.0) KeepDirAttrLocked(ino, st, ask.seq, &m);
    xok = g_xattr_ops == m.xops;
    xgen = g_attr[ino].xgen;
  }
  if (s > 0.0 && xok) NoteXattrs(ino, epoch, xgen, a.has_xattr);
  fuse_reply_attr(req, &st, s);
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

/**
 * The path of `name` in `parent`, or an errno reply.
 * @param req the request (answered on failure)
 * @param parent the directory
 * @param name the name
 * @param out receives the path
 * @return true on success
 */
bool ChildPath(fuse_req_t req, fuse_ino_t parent, const char *name,
               std::string *out) {
  std::string dir;
  if (!PathOf(parent, &dir)) {
    fuse_reply_err(req, ESTALE);
    return false;
  }
  if (std::strlen(name) > 255) {
    fuse_reply_err(req, ENAMETOOLONG);
    return false;
  }
  *out = Join(dir, name);
  return true;
}

/** FUSE init: choose the kernel caches this volume can keep. */
void Init(void *, struct fuse_conn_info *conn) {
  if (conn->capable & FUSE_CAP_PARALLEL_DIROPS) {
    conn->want |= FUSE_CAP_PARALLEL_DIROPS;
  }
  if (conn->capable & FUSE_CAP_ASYNC_READ) conn->want |= FUSE_CAP_ASYNC_READ;
  if (conn->capable & FUSE_CAP_CACHE_SYMLINKS) {
    conn->want |= FUSE_CAP_CACHE_SYMLINKS;
  }
  // Plain readdir: the kernel looks up what it needs, under leases.
  conn->want &= ~(FUSE_CAP_READDIRPLUS | FUSE_CAP_READDIRPLUS_AUTO);
  if (g_writeback && (conn->capable & FUSE_CAP_WRITEBACK_CACHE)) {
    conn->want |= FUSE_CAP_WRITEBACK_CACHE;
  } else {
    g_writeback = false;
  }
  // Pages are dropped by revokes and keep_cache, not by every attribute
  // refresh.
  conn->want &= ~FUSE_CAP_AUTO_INVAL_DATA;
  conn->max_write = 1u << 20;
  conn->max_readahead = 1u << 20;
  // Read-ahead and async writes go out as background requests, at most
  // max_background in flight per mount. CLIO_FUSE_MAX_BACKGROUND raises it
  // (the congestion threshold follows at 3/4). Unset: libfuse's default --
  // 256 measured ior-easy reads 5.06 -> 3.82 GiB/s on 4 nodes (#1459).
  if (const char *e = std::getenv("CLIO_FUSE_MAX_BACKGROUND")) {
    const long v = std::strtol(e, nullptr, 10);
    if (v > 0 && v < 65536) {
      conn->max_background = static_cast<unsigned>(v);
      conn->congestion_threshold = static_cast<unsigned>(v * 3 / 4);
    }
  }
  std::fprintf(stderr,
               "clio_cte_fuse: kernel writeback cache %s, max_background %u\n",
               g_writeback ? "on" : "off", conn->max_background);
}

/** lookup: resolve a name under leases (a negative entry if absent). */
void Lookup(fuse_req_t req, fuse_ino_t parent, const char *name) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  struct fuse_entry_param e;
  const int rc = Resolve(parent, path, &e);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  ReplyEntry(req, e);
}

/** forget: drop kernel references. */
void Forget(fuse_req_t req, fuse_ino_t ino, uint64_t n) {
  ForgetMany({{ino, n}});
  fuse_reply_none(req);
}

/** forget_multi: drop kernel references in a batch. */
void ForgetMulti(fuse_req_t req, size_t count,
                 struct fuse_forget_data *forgets) {
  std::vector<std::pair<fuse_ino_t, u64>> v;
  v.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    v.emplace_back(forgets[i].ino, forgets[i].nlookup);
  }
  ForgetMany(v);
  fuse_reply_none(req);
}

/**
 * getattr: attributes under the inode's lease. A directory's are answered
 * here while this daemon holds its attribute lease and kept them (the
 * kernel drops its own copy after every create or unlink in it, and checks
 * permissions on the next path walk through it).
 */
void GetAttr(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  struct stat st;
  double s = 0.0;
  {
    std::lock_guard<std::mutex> g(g_mu);
    if (IsDirLocked(ino) || ino == FUSE_ROOT_ID) s = KeptDirAttrLocked(ino, &st);
  }
  if (s > 0.0) {
    ++g_rstats.kept_dir_attrs;
    fuse_reply_attr(req, &st, s);
    return;
  }
  ReplyAttr(req, ino, fi == nullptr);
}

/** @return nanoseconds of a timespec (UTIME_NOW: now) */
u64 Ns(const struct timespec &t, bool now) {
  struct timespec n = t;
  if (now) clock_gettime(CLOCK_REALTIME, &n);
  return static_cast<u64>(n.tv_sec) * 1000000000ull +
         static_cast<u64>(n.tv_nsec);
}

/**
 * Open the file's unsynced-write window (#1133, #1494) before its bytes
 * reach any node. A write is acknowledged once the page's owner holds it,
 * possibly only in a RAM tier or a write-back cache; if that node dies
 * before the next fsync, the bytes die with it, and the fsync -- which then
 * reaches only the survivors -- must fail with EIO rather than report them
 * durable. hash_fs SyncDurable applies the window; without it an fsync
 * that met the dead node succeeded and the file read back as zeros.
 * @param id the file's packed id (0: unknown, nothing to track)
 */
void NoteUnsynced(u64 id) {
  if (id != 0) hfs::Client::UnsyncedNote(hfs::FsUnpack(id));
}

/**
 * Truncate a file to `size`.
 * @param path its path
 * @param id its packed id
 * @param size the new size
 * @return 0 or an errno
 */
int Truncate(const std::string &path, u64 id, u64 size) {
  // A shrink zeroes the boundary page's tail and a growth may write pages:
  // bytes a node holds unsynced, like a write's (see NoteUnsynced).
  NoteUnsynced(id);
  auto t = g_cfs->AsyncTruncate(path, size, id, 0);
  t.Wait();
  const int rc = Errno(t->GetReturnCode());
  if (rc == 0 && size == 0) ClearDataErr(id);  // nothing left to have lost
  return rc;
}

/**
 * Apply the changes a setattr asks for, by path.
 * @param path the inode's path
 * @param ino the inode
 * @param attr the new values
 * @param to_set FUSE_SET_ATTR_* bits
 * @return 0 or an errno
 */
int ApplySetAttr(const std::string &path, fuse_ino_t ino, struct stat *attr,
                 int to_set) {
  if (to_set & FUSE_SET_ATTR_MODE) {
    auto t = g_cfs->AsyncChmod(path, attr->st_mode & 07777u);
    t.Wait();
    if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
  }
  if (to_set & (FUSE_SET_ATTR_UID | FUSE_SET_ATTR_GID)) {
    const u32 uid = (to_set & FUSE_SET_ATTR_UID) ? attr->st_uid : 0xFFFFFFFFu;
    const u32 gid = (to_set & FUSE_SET_ATTR_GID) ? attr->st_gid : 0xFFFFFFFFu;
    auto t = g_cfs->AsyncChown(path, uid, gid);
    t.Wait();
    if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
  }
  if (to_set & FUSE_SET_ATTR_SIZE) {
    if (g_data.publish) {
      // Land what this process buffered first: a page flushed after the
      // truncate would bring cut bytes back.
      const int prc = g_data.publish(ToId(ino));
      if (prc != 0) return prc;
    }
    const int rc = Truncate(path, ToId(ino), static_cast<u64>(attr->st_size));
    if (rc != 0) return rc;
    if (g_data.truncated) g_data.truncated(ToId(ino));
    {
      std::lock_guard<std::mutex> g(g_dsz_mu);
      g_dsz.erase(ino);
    }
  }
  u32 tflags = 0;
  u64 at = 0, mt = 0;
  if (to_set & (FUSE_SET_ATTR_ATIME | FUSE_SET_ATTR_ATIME_NOW)) {
    tflags |= 1u;
    at = Ns(attr->st_atim, (to_set & FUSE_SET_ATTR_ATIME_NOW) != 0);
  }
  if (to_set & (FUSE_SET_ATTR_MTIME | FUSE_SET_ATTR_MTIME_NOW)) {
    tflags |= 2u;
    mt = Ns(attr->st_mtim, (to_set & FUSE_SET_ATTR_MTIME_NOW) != 0);
  }
  if (tflags != 0) {
    auto t = g_cfs->AsyncUtimens(path, at, mt, tflags);
    t.Wait();
    if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
  }
  return 0;
}

/** setattr: chmod, chown, truncate and utimens through the module. */
void SetAttr(fuse_req_t req, fuse_ino_t ino, struct stat *attr, int to_set,
             struct fuse_file_info *fi) {
  std::string path;
  if (fi != nullptr && fi->fh != 0) {
    // Through an open file: by its inode, which may have no name left (the
    // kernel flushes times and truncates unlinked-but-open files too).
    path = hfs::FsIdStatPath(reinterpret_cast<Handle *>(fi->fh)->id);
  } else if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  int rc = 0;
  {
    AttrOp aop(ino);
    rc = ApplySetAttr(path, ino, attr, to_set);
  }
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  ReplyAttr(req, ino);
}

/**
 * Finish a create-type operation: resolve the new name and reply.
 * @param req the request
 * @param parent the directory
 * @param path the new name's path
 */
void ReplyNew(fuse_req_t req, fuse_ino_t parent, const std::string &path) {
  struct fuse_entry_param e;
  const int rc = Resolve(parent, path, &e);
  if (rc != 0 || e.ino == 0) {
    fuse_reply_err(req, rc != 0 ? rc : EIO);
    return;
  }
  ReplyEntry(req, e);
}

/** mkdir. */
void Mkdir(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  auto t = g_cfs->AsyncMkdir(path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    fuse_reply_err(req, Errno(t->GetReturnCode()));
    return;
  }
  const u32 perm = (mode & ~fuse_req_ctx(req)->umask) & 07777u;
  if (perm != 0755u) {
    auto c = g_cfs->AsyncChmod(path, perm);
    c.Wait();
  }
  ReplyNew(req, parent, path);
}

/**
 * The leases the container granted this daemon with one of its own changes
 * (hfs::LeaseGrants): the changed name's, the named inode's attributes' and
 * the parent's attributes'. Their reads followed the change, so the revokes
 * the change queued (numbered at or below the grant) leave them in place.
 * Built before the change is sent: the parent's kept attributes are
 * installed only if no other change of ours that could move them began or
 * ended meanwhile (their own revokes may not have arrived yet).
 */
class ChangeGrants {
 public:
  /**
   * @param parent the directory changed (kernel inode)
   * @param name the name changed
   */
  ChangeGrants(fuse_ino_t parent, const char *name)
      : parent_(parent), name_(name), mark_(MarkLeases(parent)) {}

  /**
   * Adopt the grants (g_mu taken here).
   * @param g the grants (all zero: none)
   * @param file the named inode's kernel number (0: none)
   * @param op the change's DirOp, told when the parent's attributes are kept
   * @param attr_s receives seconds the inode's attributes may be cached
   * @return seconds the name may be cached
   */
  double Adopt(const hfs::LeaseGrants &g, fuse_ino_t file, DirOp *op,
               double *attr_s = nullptr) {
    std::lock_guard<std::mutex> lk(g_mu);
    u64 epoch = 0;
    const double name_s = AdoptNameLeaseLocked(parent_, name_, g.name_ms_,
                                               mark_.t0, g.seq_, &epoch);
    name_epoch_ = epoch;
    if (attr_s != nullptr) {
      *attr_s = file == 0 ? 0.0
                          : AdoptAttrLeaseLocked(file, g.attr_ms_, mark_.t0,
                                                 g.seq_, &epoch);
      // Read after the grant, as a leased getattr's: a getxattr (the
      // kernel's security.capability check on every write) is answered
      // here while the lease lasts, unless an xattr change of ours
      // overlapped the change.
      if (*attr_s > 0.0 && g_xattr_ops == mark_.xops) {
        g_attr[file].no_xattr = g.file_has_xattr_ == 0;
      }
    }
    if (g.dir_ms_ != 0 && KeepDirLocked(g, &epoch)) {
      op->Kept();
      ++g_rstats.own_grants;
    }
    return name_s;
  }

  /** @return the name lease's epoch after Adopt */
  u64 NameEpoch() const { return name_epoch_; }

 private:
  /**
   * Adopt the parent's attribute lease and keep its attributes (g_mu held).
   * @param g the grants
   * @param epoch scratch
   * @return true if kept
   */
  bool KeepDirLocked(const hfs::LeaseGrants &g, u64 *epoch) {
    if (ToId(parent_) != g.dir_ino_) return false;  // not the one we hold
    LeaseState &l = g_attr[parent_];
    auto ops = g_dirops.find(parent_);
    const bool alone = l.dgen == mark_.dgen && g_dattr_gen == mark_.mgen &&
                       g_dattr_moves == 0 && g_dattr_busy.count(parent_) == 0 &&
                       ops != g_dirops.end() && ops->second == 1;
    if (AdoptAttrLeaseLocked(parent_, g.dir_ms_, mark_.t0, g.seq_, epoch) <=
            0.0 || !alone) {
      return false;
    }
    Attr a;
    a.exists = true;
    a.is_dir = true;
    a.id = g.dir_ino_;
    a.size = g.dir_size_;
    a.atime = g.dir_atime_;
    a.mtime = g.dir_mtime_;
    a.ctime = g.dir_ctime_;
    a.uid = g.dir_uid_;
    a.gid = g.dir_gid_;
    a.mode = g.dir_mode_;
    a.nlink = g.dir_nlink_;
    struct stat st;
    ToStat(a, &st);
    st.st_ino = parent_;
    KeepDirAttrLocked(parent_, st, g.seq_, nullptr);
    return true;
  }

  fuse_ino_t parent_;
  std::string name_;
  LeaseMark mark_;
  u64 name_epoch_ = 0;
};

/**
 * Open (or create) a file through the module.
 * @param path its path
 * @param flags open flags
 * @param mode creation mode
 * @param h receives the handle
 * @param created set true when this call created the file
 * @param opened receives the attributes the inode's home reported at open
 *        (exists stays false when it reported none); null: not wanted
 * @param grants receives the leases the container granted with a create
 *        (ChangeGrants); null: none asked
 * @return 0 or an errno
 */
int OpenPath(const std::string &path, int flags, u32 mode, Handle *h,
             bool *created, Attr *opened = nullptr,
             hfs::LeaseGrants *grants = nullptr) {
  const bool ask = grants != nullptr && g_multi;
  auto t = g_cfs->AsyncOpen(path, static_cast<u32>(flags), mode,
                            ask ? g_lease->Id() : 0,
                            ask ? hfs::kMaxDaemonLeaseMs : 0);
  t.Wait();
  if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
  if (t->handle_ == 0) return ENOENT;
  if (ask && !hfs::DecodeLeaseGrants(t->grants_.str(), grants)) {
    *grants = hfs::LeaseGrants();
  }
  h->fh = t->handle_;
  h->id = t->tag_packed_;
  h->loss_seen = PeerLossSeq(h->id);
  h->path = path;
  h->multi_writer = t->multi_writer_ != 0;
  *created = t->created_ != 0;
  if (opened != nullptr && t->has_attr_ != 0) {
    opened->exists = true;
    opened->id = t->ino_;
    opened->size = t->size_;
    opened->ctime = t->ctime_;
    opened->mtime = t->mtime_;
    opened->atime = t->atime_;
    opened->uid = t->uid_;
    opened->gid = t->gid_;
    opened->mode = t->attr_mode_;
    opened->nlink = t->nlink_;
  }
  if ((flags & O_TRUNC) != 0 && !*created) {
    // As setattr's truncate: what this process buffered of the file (another
    // descriptor's writes) lands first and is then forgotten, so neither a
    // late page nor a later publish of the old end undoes the truncate.
    int rc = g_data.publish ? g_data.publish(h->id) : 0;
    if (rc == 0) rc = Truncate(path, h->id, 0);
    if (rc != 0) {
      auto c = g_cfs->AsyncClose(h->fh);
      c.Wait();
      return rc;
    }
    if (g_data.truncated) g_data.truncated(h->id);
  }
  return 0;
}

/** mknod: regular files only. */
void Mknod(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
           dev_t) {
  if (!S_ISREG(mode)) {
    fuse_reply_err(req, EPERM);  // devices, fifos and sockets: not stored
    return;
  }
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  Handle h;
  bool created = false;
  const int rc = OpenPath(path, O_CREAT | O_EXCL | O_RDWR,
                          (mode & ~fuse_req_ctx(req)->umask) & 07777u, &h,
                          &created);
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  auto c = g_cfs->AsyncClose(h.fh);
  c.Wait();
  ReplyNew(req, parent, path);
}

/** symlink. */
void Symlink(fuse_req_t req, const char *link, fuse_ino_t parent,
             const char *name) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  auto t = g_cfs->AsyncSymlink(link, path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    fuse_reply_err(req, Errno(t->GetReturnCode()));
    return;
  }
  ReplyNew(req, parent, path);
}

/** link: another name for an inode. */
void Link(fuse_req_t req, fuse_ino_t ino, fuse_ino_t parent,
          const char *name) {
  std::string src;
  std::string path;
  if (!PathOf(ino, &src)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  auto t = g_cfs->AsyncLink(src, path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    fuse_reply_err(req, Errno(t->GetReturnCode()));
    return;
  }
  ReplyNew(req, parent, path);
}

/** unlink. */
void Unlink(fuse_req_t req, fuse_ino_t parent, const char *name) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  ChangeGrants cg(parent, name);
  auto t = g_cfs->AsyncUnlink(path, g_multi ? g_lease->Id() : 0,
                              g_multi ? hfs::kMaxDaemonLeaseMs : 0);
  t.Wait();
  if (t->GetReturnCode() == 0) {
    NoteKernelName(parent, name);
    hfs::LeaseGrants g;
    if (g_multi && hfs::DecodeLeaseGrants(t->grants_.str(), &g)) {
      cg.Adopt(g, 0, &op);
    }
  }
  fuse_reply_err(req, Errno(t->GetReturnCode()));
}

/** rmdir. */
void Rmdir(fuse_req_t req, fuse_ino_t parent, const char *name) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  MoveOp mop;
  DirOp op(parent);
  auto t = g_cfs->AsyncRmdir(path);
  t.Wait();
  if (t->GetReturnCode() == 0) NoteKernelName(parent, name);
  fuse_reply_err(req, Errno(t->GetReturnCode()));
}

/**
 * Move the inode named (parent, name) to (newparent, newname); everything
 * under it follows through the parent links. The kernel moved the inode's
 * dentry itself, so a moved directory's number becomes the one it is
 * replied under (SetCurIno): a lookup of the new name right after this
 * rename finds it in place and is answered with the same inode (#1471).
 * @param parent the old directory
 * @param name the old name
 * @param newparent the new directory
 * @param newname the new name
 * @param to the new full path
 */
void RenameNode(fuse_ino_t parent, const char *name, fuse_ino_t newparent,
                const char *newname, const std::string &to) {
  fuse_ino_t moved_dir = 0;
  {
    std::lock_guard<std::mutex> g(g_mu);
    if (parent == newparent && std::strcmp(name, newname) == 0) return;
    for (auto &kv : g_nodes) {
      Node &n = kv.second;
      if (n.parent == newparent && n.name == newname) {
        n.parent = 0;  // the replaced target: no name of its own any more
      }
    }
    fuse_ino_t moved = 0;
    auto &src = g_kdents[parent];
    auto si = src.find(name);
    if (si != src.end()) moved = si->second;
    src[name] = 0;
    g_kdents[newparent][newname] = moved;
    // The inode the kernel holds at the old name: the one replied for it
    // (another of the same directory may linger elsewhere, #1472).
    auto mn = g_nodes.find(moved);
    if (moved == 0 || mn == g_nodes.end() || mn->second.parent != parent ||
        mn->second.name != name) {
      mn = g_nodes.end();
      for (auto it = g_nodes.begin(); it != g_nodes.end(); ++it) {
        if (it->second.parent == parent && it->second.name == name) {
          mn = it;
          break;
        }
      }
    }
    if (mn == g_nodes.end()) return;
    mn->second.parent = newparent;
    mn->second.name = newname;
    mn->second.path = to;
    if (mn->second.is_dir) moved_dir = mn->first;
  }
  if (moved_dir != 0) SetCurIno(moved_dir);
}

/** rename (RENAME_NOREPLACE checked first; EXCHANGE unsupported). */
void Rename(fuse_req_t req, fuse_ino_t parent, const char *name,
            fuse_ino_t newparent, const char *newname, unsigned int flags) {
  std::string from;
  std::string to;
  if (!ChildPath(req, parent, name, &from) ||
      !ChildPath(req, newparent, newname, &to)) {
    return;
  }
  if ((flags & ~static_cast<unsigned int>(RENAME_NOREPLACE)) != 0) {
    fuse_reply_err(req, EINVAL);  // RENAME_EXCHANGE / RENAME_WHITEOUT
    return;
  }
  MoveOp mop;
  DirOp op1(parent);
  DirOp op2(newparent);
  if ((flags & RENAME_NOREPLACE) != 0) {
    Attr a;
    if (Stat(to, &a) == 0) {
      fuse_reply_err(req, EEXIST);
      return;
    }
  }
  auto t = g_cfs->AsyncRename(from, to);
  t.Wait();
  const int rc = Errno(t->GetReturnCode());
  if (rc == 0) RenameNode(parent, name, newparent, newname, to);
  fuse_reply_err(req, rc);
}

/** readlink. */
void Readlink(fuse_req_t req, fuse_ino_t ino) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  auto t = g_cfs->AsyncReadlink(path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    fuse_reply_err(req, Errno(t->GetReturnCode()));
    return;
  }
  fuse_reply_readlink(req, t->target_.str().c_str());
}

/**
 * Open flags as the module should see them: with the writeback cache the
 * kernel reads pages of write-only files and places appends itself.
 * @param flags the kernel's flags
 */
int ModuleFlags(int flags) {
  if (!g_writeback) return flags;
  if ((flags & O_ACCMODE) == O_WRONLY) flags = (flags & ~O_ACCMODE) | O_RDWR;
  return flags & ~O_APPEND;
}

/**
 * Read an integer variable out of a NUL-separated environment block.
 * @param env the block (/proc/<pid>/environ)
 * @param name the variable's name
 * @return its value, or -1 when absent or not a number
 */
long EnvInt(const std::string &env, const char *name) {
  const size_t n = std::strlen(name);
  size_t pos = 0;
  while (pos < env.size()) {
    const size_t end = env.find('\0', pos);
    const size_t stop = end == std::string::npos ? env.size() : end;
    if (stop - pos > n && env.compare(pos, n, name) == 0 && env[pos + n] == '=') {
      char *e = nullptr;
      const std::string v = env.substr(pos + n + 1, stop - pos - n - 1);
      const long x = std::strtol(v.c_str(), &e, 10);
      return (e != v.c_str() && *e == '\0') ? x : -1;
    }
    pos = stop + 1;
  }
  return -1;
}

/**
 * Whether a process belongs to a job with ranks on several nodes: Open MPI
 * (world size above the node's local size), MPICH / Hydra (PMI_SIZE above
 * MPI_LOCALNRANKS), or a Slurm step on several nodes. Read from
 * /proc/<pid>/environ, cached per pid for 10 s.
 * @param pid the caller (fuse_req_ctx); 0 means unknown
 * @return true when the job spans several nodes
 */
bool SpansNodes(pid_t pid) {
  if (pid <= 0) return false;
  const int64_t now = static_cast<int64_t>(std::time(nullptr));
  {
    std::lock_guard<std::mutex> g(g_job_mu);
    auto it = g_job_cache.find(pid);
    if (it != g_job_cache.end() && now - it->second.second < 10) {
      return it->second.first;
    }
  }
  std::string env;
  if (FILE *f = std::fopen(("/proc/" + std::to_string(pid) + "/environ").c_str(),
                           "re")) {
    char buf[65536];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) env.append(buf, got);
    std::fclose(f);
  }
  const long ow = EnvInt(env, "OMPI_COMM_WORLD_SIZE");
  const long ol = EnvInt(env, "OMPI_COMM_WORLD_LOCAL_SIZE");
  const long pw = EnvInt(env, "PMI_SIZE");
  const long pl = EnvInt(env, "MPI_LOCALNRANKS");
  const long sn = EnvInt(env, "SLURM_STEP_NUM_NODES");
  const bool spans = (ow > 0 && ol > 0 && ow > ol) ||
                     (pw > 0 && pl > 0 && pw > pl) ||
                     (sn > 1 && EnvInt(env, "SLURM_PROCID") >= 0);
  std::lock_guard<std::mutex> g(g_job_mu);
  if (g_job_cache.size() > 4096) g_job_cache.clear();
  g_job_cache[pid] = {spans, now};
  return spans;
}

/**
 * Count a write handle on this mount.
 * @param h the handle
 * @return the write handles that were already open on its file
 */
u32 CountWriter(Handle *h) {
  std::lock_guard<std::mutex> g(g_wr_mu);
  h->counted = true;
  return g_wr_open[h->id]++;
}

/**
 * Uncount a write handle (release, or an open the kernel never took).
 * @param h the handle
 */
void UncountWriter(Handle *h) {
  if (!h->counted) return;
  std::lock_guard<std::mutex> g(g_wr_mu);
  h->counted = false;
  auto it = g_wr_open.find(h->id);
  if (it == g_wr_open.end()) return;
  if (--it->second == 0) g_wr_open.erase(it);
}

/**
 * Hand an open file to the kernel's file info.
 * @param req the open's request (its caller decides g_job_direct_io)
 * @param fi the file info
 * @param h the handle (owned by fi from here on)
 * @param ino the inode
 */
void SetOpen(fuse_req_t req, struct fuse_file_info *fi, Handle *h,
             fuse_ino_t ino) {
  h->append = !g_writeback && (fi->flags & O_APPEND) != 0;
  h->flags = ModuleFlags(fi->flags) & ~(O_CREAT | O_EXCL | O_TRUNC);
  fi->fh = reinterpret_cast<uint64_t>(h);
  // Pages survive the open only under a lease nobody revoked since.
  fi->keep_cache = KeepPages(ino) ? 1 : 0;
  const bool write = (fi->flags & O_ACCMODE) != O_RDONLY;
  bool direct = g_direct_io || (g_shared_direct_io && write && h->multi_writer);
  if (!write && !direct && g_job_direct_io && h->multi_writer &&
      SpansNodes(fuse_req_ctx(req)->pid)) {
    // A rank of a multi-node job reading a shared-file output (written from
    // several nodes at once): its strided records gain nothing from the
    // page cache, and buffered reads go out as background requests the
    // kernel caps per mount. Any other reader keeps the page cache and
    // shared mmap.
    direct = true;
  }
  if (write) {
    const u32 others = CountWriter(h);
    // A shared file of a multi-node job: another rank on this node holds it
    // open for writing (the creator, typically), so ranks on other nodes
    // are about to write it too.
    if (!direct && g_job_direct_io && others != 0 &&
        SpansNodes(fuse_req_ctx(req)->pid)) {
      direct = true;
    }
  }
  fi->direct_io = direct ? 1 : 0;
  h->direct = direct;
}

/** open: a module handle; pages kept only under the attribute lease. */
void Open(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  auto *h = new Handle();
  bool created = false;
  const int rc = OpenPath(path, ModuleFlags(fi->flags) & ~(O_CREAT | O_EXCL),
                          0, h, &created);
  if (rc != 0) {
    delete h;
    // The kernel opens only a file it holds a dentry for: gone means another
    // node's unlink or rename won the race (#1323).
    fuse_reply_err(req, rc == ENOENT ? VanishedErrno(req, ino) : rc);
    return;
  }
  SetOpen(req, fi, h, ino);
  if (fuse_reply_open(req, fi) != 0) {
    UncountWriter(h);
    auto c = g_cfs->AsyncClose(h->fh);
    c.Wait();
    delete h;
  }
}

/**
 * The entry for a file this daemon just opened, built from what its home
 * reported at open (#1461). Used when resolving the name afterwards does not
 * find that file: the open went to the name's authority, while the stat is
 * answered at this node's container, whose copy of the directory may not yet
 * hold a name another node's create published a moment ago. No lease backs
 * it, so the kernel caches neither the name nor the attributes.
 * @param parent the directory
 * @param path the file's path
 * @param a the attributes the open returned
 * @param e receives the entry
 */
void EntryFromOpen(fuse_ino_t parent, const std::string &path, const Attr &a,
                   struct fuse_entry_param *e) {
  std::memset(e, 0, sizeof(*e));
  const fuse_ino_t ino = ToIno(a.id);
  e->ino = ino;
  e->generation = 1;
  ToStat(a, &e->attr);
  e->attr_timeout = 0.0;
  e->entry_timeout = 0.0;
  Intern(ino, parent, path, false);
}

/**
 * The entry for a file this daemon just created, from what the open
 * returned and the leases granted with it (one round trip; no lookup).
 * @param parent the directory
 * @param path the file's path
 * @param opened the attributes the open returned (exists false: none)
 * @param g the grants (seq_ 0 and no leases: none)
 * @param cg the change's grants holder
 * @param op the change's DirOp
 * @param e receives the entry
 * @return false when there is nothing to build it from (resolve instead)
 */
bool EntryFromGrants(fuse_ino_t parent, const std::string &path,
                     const Attr &opened, const hfs::LeaseGrants &g,
                     ChangeGrants *cg, DirOp *op,
                     struct fuse_entry_param *e) {
  if (!g_multi || !opened.exists || g.name_ms_ == 0) return false;
  std::memset(e, 0, sizeof(*e));
  const fuse_ino_t ino = ToIno(opened.id);
  double attr_s = 0.0;
  cg->Adopt(g, ino, op, &attr_s);
  e->ino = ino;
  e->generation = 1;
  ToStat(opened, &e->attr);
  e->attr_timeout = attr_s;
  Intern(ino, parent, path, false);
  // Read after the name is interned: a revoke landing later finds it.
  const std::string leaf = path.substr(path.rfind('/') + 1);
  e->entry_timeout = NameLeaseLeft(parent, leaf, cg->NameEpoch());
  return true;
}

/**
 * Resolve the entry of a file Create opened. An open with O_CREAT never
 * fails with ENOENT once the open succeeded: a resolve that misses the file,
 * or finds another inode under the name, yields to the open's own answer.
 * @param parent the directory
 * @param path the file's path
 * @param opened the attributes the open returned (exists false: none)
 * @param e receives the entry
 * @return 0 or an errno
 */
int ResolveCreated(fuse_ino_t parent, const std::string &path,
                   const Attr &opened, struct fuse_entry_param *e) {
  int rc = Resolve(parent, path, e);
  const bool missed = rc == ENOENT || (rc == 0 && e->ino == 0);
  const bool other = rc == 0 && e->ino != 0 && opened.exists &&
                     e->ino != ToIno(opened.id);
  if ((missed || other) && opened.exists) {
    if (other) ForgetMany({{e->ino, 1}});
    EntryFromOpen(parent, path, opened, e);
    return 0;
  }
  if (rc == 0 && e->ino == 0) rc = ENOENT;
  return rc;
}

/** create: open with O_CREAT and reply with the new entry. */
void Create(fuse_req_t req, fuse_ino_t parent, const char *name, mode_t mode,
            struct fuse_file_info *fi) {
  std::string path;
  if (!ChildPath(req, parent, name, &path)) return;
  DirOp op(parent);
  ChangeGrants cg(parent, name);
  auto *h = new Handle();
  bool created = false;
  Attr opened;
  hfs::LeaseGrants grants;
  int rc = OpenPath(path, ModuleFlags(fi->flags) | O_CREAT,
                    (mode & ~fuse_req_ctx(req)->umask) & 07777u, h, &created,
                    &opened, &grants);
  struct fuse_entry_param e;
  if (rc == 0 && !EntryFromGrants(parent, path, opened, grants, &cg, &op, &e)) {
    rc = ResolveCreated(parent, path, opened, &e);
  }
  if (rc != 0) {
    if (h->fh != 0) {
      auto c = g_cfs->AsyncClose(h->fh);
      c.Wait();
    }
    delete h;
    fuse_reply_err(req, rc);
    return;
  }
  SetOpen(req, fi, h, e.ino);
  if (fuse_reply_create(req, &e, fi) != 0) {
    UncountWriter(h);
    auto c = g_cfs->AsyncClose(h->fh);
    c.Wait();
    delete h;
    ForgetMany({{e.ino, 1}});
  }
}

/**
 * Whether a handle's task failed because the node holding the handle is
 * gone (or its successor does not know the handle): the file is reopened on
 * its live home and the operation tried once more.
 * @param rc the task's return code
 */
bool Retriable(u32 rc) {
  return rc == EBADF || rc == EIO || clio::cte::core::IsNodeLostRc(rc);
}

/**
 * Reopen a handle whose home was lost, on the file's live home (its
 * successor while the home is down). Threads that failed on the same old
 * handle share one reopen.
 * @param h the handle
 * @param rc the failure, for the log
 * @return true when the handle is usable again
 */
bool Reopen(Handle *h, u32 rc) {
  const u64 failed = h->fh.load();
  std::lock_guard<std::mutex> g(h->reopen_mu);
  if (h->fh.load() != failed) return true;  // another thread reopened it
  // By the name it was opened by; only if that still names the same inode
  // (a file renamed or unlinked while open fails as before).
  u64 fh = 0;
  auto p = g_cfs->AsyncOpen(h->path, static_cast<u32>(h->flags), 0);
  p.Wait();
  if (p->GetReturnCode() == 0 && p->tag_packed_ == h->id) fh = p->handle_;
  std::fprintf(stderr, "clio_cte_fuse: handle of %s failed (rc %u); reopen "
               "%s\n", h->path.c_str(), rc, fh != 0 ? "ok" : "failed");
  if (fh == 0) return false;
  h->fh.store(fh);
  return true;
}

/**
 * One Read task, run on this node's container (pages from their owners).
 * @param fh the module handle
 * @param tag the file's packed id
 * @param off file offset
 * @param size bytes wanted
 * @param buf destination buffer
 * @param got receives the bytes read
 * @param done cleared if the task was not seen to complete (buf is then
 *        not safe to reuse)
 * @return the task's return code
 */
u32 ReadOnce(u64 fh, u64 tag, u64 off, size_t size,
             const ctp::ipc::FullPtr<char> &buf, u64 *got, bool *done) {
  auto t = g_cfs->AsyncRead(fh, off, size, ctp::ipc::ShmPtr<>(buf.shm_), tag);
  if (!t.Wait()) *done = false;
  *got = t->bytes_read_;
  return t->GetReturnCode();
}

/**
 * One Write task, run on this node's container (pages to their owners, the
 * size to the inode's home).
 * @param fh the module handle
 * @param tag the file's packed id
 * @param off file offset
 * @param buf staged bytes
 * @param size byte count
 * @param n receives the bytes written
 * @param done cleared if the task was not seen to complete (buf is then
 *        not safe to reuse)
 * @return the task's return code
 */
u32 WriteOnce(u64 fh, u64 tag, u64 off, const ctp::ipc::FullPtr<char> &buf,
              size_t size, u64 *n, bool *done) {
  auto t = g_cfs->AsyncWrite(fh, off, size, ctp::ipc::ShmPtr<>(buf.shm_), tag);
  if (!t.Wait()) *done = false;
  *n = t->bytes_written_;
  return t->GetReturnCode();
}

/**
 * Direct I/O reads: the kernel does not clamp them at its file size, so the
 * reply must stop at end of file. Bytes below the size seen at the last stat
 * are served without asking again; a read past it re-stats (the size only
 * grows here unless an attribute revoke dropped the cached value).
 * @param ino the inode
 * @param end offset past the last byte the read wants
 * @param size receives the file's size
 * @return 0 or an errno
 */
int DirectReadSize(fuse_ino_t ino, u64 end, u64 *size) {
  {
    std::lock_guard<std::mutex> g(g_dsz_mu);
    auto it = g_dsz.find(ino);
    if (it != g_dsz.end() && it->second >= end) {
      *size = it->second;
      return 0;
    }
  }
  Attr a;
  const int rc = StatIno(ino, &a);
  if (rc != 0) return rc;
  if (!a.exists) return ENOENT;
  *size = a.size;
  std::lock_guard<std::mutex> g(g_dsz_mu);
  g_dsz[ino] = a.size;
  return 0;
}

/**
 * Read through this process's data path, retrying an EIO once. The first
 * read that reaches a page owner which just died can wait out the transport
 * and fail before the cluster has marked the owner dead; by then the next
 * attempt is routed to its successor's copy. (The page cache hid this: a
 * failed readahead is retried by a synchronous read.)
 * @param h the handle
 * @param ino the inode, for the log
 * @param off file offset
 * @param size bytes to read
 * @param dst destination of size bytes
 * @return 0 or an errno
 */
int DataRead(Handle *h, fuse_ino_t ino, u64 off, size_t size, char *dst) {
  int rc = 0;
  for (int attempt = 0; attempt < 2; ++attempt) {
    const auto r0 = std::chrono::steady_clock::now();
    rc = g_data.read(h->id, off, size, dst);
    if (rc == 0) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - r0).count();
    std::fprintf(stderr, "clio_cte_fuse: read ino %lu off %llu size %zu "
                 "failed: %s after %lld ms (attempt %d)\n",
                 static_cast<unsigned long>(ino),
                 static_cast<unsigned long long>(off), size,
                 std::strerror(rc), static_cast<long long>(ms), attempt + 1);
    if (rc != EIO) break;
  }
  return rc;
}

/** read: one Read task on this node's container. */
void Read(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
          struct fuse_file_info *fi) {
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  if (g_data.read) {
    if (h->direct) {
      u64 fsz = 0;
      const int src = DirectReadSize(ino, static_cast<u64>(off) + size, &fsz);
      if (src != 0) {
        fuse_reply_err(req, src);
        return;
      }
      if (static_cast<u64>(off) >= fsz) {
        fuse_reply_buf(req, nullptr, 0);
        return;
      }
      size = static_cast<size_t>(
          std::min<u64>(size, fsz - static_cast<u64>(off)));
    }
    thread_local std::vector<char> rbuf;
    if (rbuf.size() < size) rbuf.resize(size);
    const int rc = DataRead(h, ino, static_cast<u64>(off), size, rbuf.data());
    if (rc != 0) {
      fuse_reply_err(req, rc);
    } else {
      fuse_reply_buf(req, rbuf.data(), size);
    }
    return;
  }
  auto *ipc = CLIO_IPC;
  ctp::ipc::FullPtr<char> buf = ipc->AcquireScratchBuffer(size);
  if (buf.IsNull()) {
    fuse_reply_err(req, ENOMEM);
    return;
  }
  u64 got = 0;
  bool done = true;
  u32 rc = ReadOnce(h->fh.load(), h->id, static_cast<u64>(off), size, buf,
                    &got, &done);
  if (Retriable(rc) && Reopen(h, rc)) {
    rc = ReadOnce(h->fh.load(), h->id, static_cast<u64>(off), size, buf, &got,
                  &done);
  }
  if (rc != 0) {
    fuse_reply_err(req, Errno(rc));
  } else {
    fuse_reply_buf(req, buf.ptr_, static_cast<size_t>(got));
  }
  ipc->ReleaseScratchBuffer(buf, done);
}

/**
 * The offset an O_APPEND write lands at: `size` bytes reserved at the end of
 * the file by its home, which orders appends from every node.
 * @param h the handle
 * @param size bytes being appended
 * @param off receives the offset
 * @return 0 or an errno
 */
int ReserveAppend(const Handle *h, size_t size, off_t *off) {
  const auto t0 = std::chrono::steady_clock::now();
  auto t = g_cfs->AsyncReserveAppend(h->id, static_cast<u64>(size));
  t.Wait();
  if (t->GetReturnCode() != 0) {
    static std::atomic<u64> logged{0};
    if (logged.fetch_add(1) < 16) {
      std::fprintf(stderr, "clio_cte_fuse: append reservation of %zu bytes "
                   "to %s failed: rc %u after %lld ms\n", size,
                   h->path.c_str(), t->GetReturnCode(),
                   static_cast<long long>(
                       std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0).count()));
    }
    return Errno(t->GetReturnCode());
  }
  *off = static_cast<off_t>(t->old_size_);
  return 0;
}

/**
 * A write failed. Without the kernel writeback cache the writer gets the
 * error itself; with it, the write is the kernel's writeback of bytes the
 * application was already told were written, so the loss is kept for the
 * file's next flush and fsync.
 * @param h the handle
 * @param err the errno returned for the write
 */
void WriteFailed(Handle *h, int err) {
  if (g_writeback) NoteDataErr(h->id, err);
}

/**
 * Close of a write handle: land the pages this process buffered and publish
 * the size (as before), then report a flush of the file's bytes that
 * failed. No durable sync: that is fsync's. The shm cache keeps a failed
 * flush as the tag's sticky error; it is read here without clearing it (the
 * next fsync still takes it) and kept as the file's sticky data error.
 * @param h the handle
 * @return 0, the file's sticky data error, or a peer loss (TakePeerLoss)
 */
int FlushWritten(Handle *h) {
  int prc = 0;
  if (g_data.publish) prc = NotePublish(h->id, g_data.publish(h->id));
  const u32 terr = g_cfs->Cte()->CachedTagError(hfs::FsUnpack(h->id));
  if (terr != 0) {
    NoteDataErr(h->id, clio::cte::core::PutRcIsNoSpace(terr) ? ENOSPC : EIO);
  }
  const int lost = TakePeerLoss(h);
  const int err = DataErr(h->id);
  if (err != 0) return err;
  return prc != 0 ? prc : lost;
}

/**
 * After an O_DIRECT write, drop the kernel's pages of the range before the
 * write is acknowledged.
 *
 * The kernel drops them itself after a synchronous direct write, but not
 * after an asynchronous one (io_submit: generic_file_direct_write skips the
 * second invalidation, and FUSE's completion has none), so pages a buffered
 * reader brought in while the write was in flight would keep the old bytes
 * (xfstests generic/451, #1028). Dropped here -- after the bytes are stored,
 * before the reply -- a read that raced the write either finished first
 * (its page goes) or reaches the store after it (new bytes).
 *
 * Bounded: when the kernel fell back to a buffered write (a direct write
 * it could not do whole) it holds those pages locked until this reply, and
 * the drop then completes just after it.
 * @param ino the inode
 * @param off file offset of the write
 * @param n bytes written
 * @param fi the write's file info (open flags; writepage for writeback)
 */
void DropDirectWritePages(fuse_ino_t ino, off_t off, u64 n,
                          const struct fuse_file_info *fi) {
  if (n == 0 || fi->writepage || (fi->flags & O_DIRECT) == 0) return;
  if (g_se == nullptr) return;
  Inval i;
  i.ino = ino;
  i.off = off;
  i.len = static_cast<off_t>(n);
  std::vector<Inval> v;
  v.push_back(std::move(i));
  const u64 seq = g_dio_notifier.Push(std::move(v));
  g_dio_notifier.Wait(seq, kInvalWaitMs);
}

/** write: one Write task on this node's container. */
void Write(fuse_req_t req, fuse_ino_t ino, const char *data, size_t size,
           off_t off, struct fuse_file_info *fi) {
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  NoteUnsynced(h->id);
  if (h->append && size > 0) {
    const int rc = ReserveAppend(h, size, &off);
    if (rc != 0) {
      fuse_reply_err(req, rc);
      return;
    }
  }
  if (g_data.write) {
    u64 n = 0;
    const int rc = g_data.write(h->id, static_cast<u64>(off), data, size, &n);
    if (rc != 0) {
      WriteFailed(h, rc == ENOSPC ? ENOSPC : EIO);
      fuse_reply_err(req, rc == ENOSPC ? ENOSPC : EIO);
    } else {
      DropDirectWritePages(ino, off, n, fi);
      fuse_reply_write(req, static_cast<size_t>(n));
    }
    return;
  }
  auto *ipc = CLIO_IPC;
  ctp::ipc::FullPtr<char> buf = ipc->AcquireScratchBuffer(size);
  if (buf.IsNull()) {
    fuse_reply_err(req, ENOMEM);
    return;
  }
  std::memcpy(buf.ptr_, data, size);
  const auto w_t0 = std::chrono::steady_clock::now();
  u64 n = 0;
  bool done = true;
  u32 rc = WriteOnce(h->fh.load(), h->id, static_cast<u64>(off), buf, size,
                     &n, &done);
  if (Retriable(rc) && Reopen(h, rc)) {
    rc = WriteOnce(h->fh.load(), h->id, static_cast<u64>(off), buf, size, &n,
                   &done);
  }
  ipc->ReleaseScratchBuffer(buf, done);
  if (rc != 0) {
    const int err = rc == ENOSPC ? ENOSPC : EIO;
    static std::atomic<u64> logged{0};
    if (logged.fetch_add(1) < 16) {
      std::fprintf(stderr, "clio_cte_fuse: write of %zu bytes at %lld to %s "
                   "failed: %s\n", size, static_cast<long long>(off),
                   h->path.c_str(), std::strerror(err));
    }
    WriteFailed(h, err);
    fuse_reply_err(req, err);
    return;
  }
  g_rstats.writes.fetch_add(1);
  g_rstats.write_kib.fetch_add(n >> 10);
  g_rstats.write_us.fetch_add(static_cast<u64>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - w_t0)
          .count()));
  DropDirectWritePages(ino, off, n, fi);
  fuse_reply_write(req, static_cast<size_t>(n));
}

/** flush: nothing to do (writes are synchronous), or, with a data path in
 *  this process, land the pages and publish the size (close-to-open). */
void Flush(fuse_req_t req, fuse_ino_t, struct fuse_file_info *fi) {
  if (fi == nullptr || fi->fh == 0) {
    fuse_reply_err(req, 0);
    return;
  }
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  if ((h->flags & O_ACCMODE) == O_RDONLY) {
    if (g_data.publish) g_data.publish(h->id);  // close-to-open, as before
    fuse_reply_err(req, 0);
    return;
  }
  // Every close of a write handle of a file that lost acknowledged bytes
  // reports it (its buffered pages land first, so their failure counts).
  fuse_reply_err(req, FlushWritten(h));
}

/** release: close the module handle. */
void Release(fuse_req_t req, fuse_ino_t, struct fuse_file_info *fi) {
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  // Writes after the last flush (mmap writeback) still publish.
  if (g_data.publish) g_data.publish(h->id);
  UncountWriter(h);
  auto c = g_cfs->AsyncClose(h->fh);
  c.Wait();
  delete h;
  fuse_reply_err(req, 0);
}

/** fsync: the file's data and size, its directory and the namespace log. */
void Fsync(fuse_req_t req, fuse_ino_t ino, int, struct fuse_file_info *fi) {
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  std::string path = h != nullptr ? h->path : std::string();
  if (path.empty() && !PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  const u64 id = h != nullptr ? h->id : ToId(ino);
  // A failed publish does not end the fsync: what the sync below finds about
  // the same dead node is then part of this report, not of a later one.
  int prc = 0;
  if (g_data.publish) prc = NotePublish(id, g_data.publish(id));
  bool peer_lost = false;
  int rc = g_cfs->SyncDurable(hfs::FsUnpack(id), hfs::FsParentDir(path),
                              &peer_lost);
  rc = rc < 0 ? -rc : rc;
  // A data loss stays reported: this sync consumed the cache's report of it.
  // Writes lost with a node are reported once per handle instead.
  if (peer_lost) {
    NotePeerLoss(id);
  } else if (rc == ENOSPC || rc == EIO) {
    NoteDataErr(id, rc);
  }
  const int lost = h != nullptr ? TakePeerLoss(h) : 0;
  if (rc == 0) rc = lost;
  if (rc == 0) rc = DataErr(id);
  fuse_reply_err(req, prc != 0 ? prc : rc);
}

/** A directory listing, fetched at opendir (and again on a rewind). */
struct DirHandle {
  std::string path;
  std::vector<std::pair<std::string, u32>> ents;  ///< name, kFsType*
  std::vector<u64> ids;
  bool served = false;  ///< entries handed out since the last fetch
};

/**
 * Fetch a directory's whole listing.
 * @param d the listing (path set)
 * @return 0 or an errno
 */
int FetchDir(DirHandle *d) {
  d->ents.clear();
  d->ids.clear();
  size_t prefix = d->path.size() + (d->path == "/" ? 0 : 1);
  u64 off = 0;
  for (;;) {
    auto t = g_cfs->AsyncReaddirRange(d->path, off, 8192);
    t.Wait();
    if (t->GetReturnCode() != 0) return Errno(t->GetReturnCode());
    for (size_t i = 0; i < t->entries_.size(); ++i) {
      std::string full = t->entries_[i].str();
      std::string name = full.size() > prefix ? full.substr(prefix) : full;
      if (!name.empty() && name.back() == '/') name.pop_back();
      if (name.empty() || name.find('/') != std::string::npos) continue;
      d->ents.emplace_back(std::move(name),
                           i < t->types_.size() ? t->types_[i] : 0u);
      d->ids.push_back(i < t->inos_.size() ? t->inos_[i] : 0);
    }
    if (t->next_off_ >= hfs::kDirOffEnd || t->next_off_ <= off) break;
    off = t->next_off_;
  }
  d->served = false;
  return 0;
}

/** opendir: fetch the listing; keep it only on one node under a lease. */
void OpenDir(fuse_req_t req, fuse_ino_t ino, struct fuse_file_info *fi) {
  auto *d = new DirHandle();
  // The directory by its id (hfs::FsDirIdPath), as lookups in it go: the
  // path this daemon last saw for it goes stale when another node moves it
  // (#1471), and its listing then failed or named another directory.
  d->path = ino == FUSE_ROOT_ID ? std::string("/")
                                : hfs::FsDirIdPath(ToId(ino));
  const int rc = FetchDir(d);
  if (rc != 0) {
    delete d;
    fuse_reply_err(req, rc);
    return;
  }
  fi->fh = reinterpret_cast<uint64_t>(d);
  // One node: every change goes through this mount, which drops the cached
  // listing itself. Several: a listing changed elsewhere has no revoke of
  // its own, so it is never kept.
  const bool keep = !g_multi && KeepPages(ino);
  fi->cache_readdir = keep ? 1 : 0;
  fi->keep_cache = keep ? 1 : 0;
  if (fuse_reply_open(req, fi) != 0) delete d;
}

/** @return a dirent's d_type bits (st_mode) for a kFsType* */
mode_t DirentMode(u32 type) {
  if (type == hfs::kFsTypeDir) return S_IFDIR;
  if (type == hfs::kFsTypeSymlink) return S_IFLNK;
  return S_IFREG;
}

/** readdir: entries of the listing fetched at opendir (or rewind). */
void ReadDir(fuse_req_t req, fuse_ino_t ino, size_t size, off_t off,
             struct fuse_file_info *fi) {
  auto *d = reinterpret_cast<DirHandle *>(fi->fh);
  if (off == 0 && d->served) {
    const int rc = FetchDir(d);  // rewinddir: see what changed
    if (rc != 0) {
      fuse_reply_err(req, rc);
      return;
    }
  }
  std::vector<char> buf(size);
  size_t used = 0;
  // Positions: 0 ".", 1 "..", 2 + i entry i; each entry's cookie is the
  // next position (where the kernel resumes).
  for (off_t pos = off; pos < static_cast<off_t>(d->ents.size()) + 2; ++pos) {
    struct stat st;
    std::memset(&st, 0, sizeof(st));
    const char *name = nullptr;
    if (pos == 0) {
      name = ".";
      st.st_mode = S_IFDIR;
      st.st_ino = ino;
    } else if (pos == 1) {
      name = "..";
      st.st_mode = S_IFDIR;
      st.st_ino = FUSE_ROOT_ID;
    } else {
      const size_t i = static_cast<size_t>(pos - 2);
      name = d->ents[i].first.c_str();
      st.st_mode = DirentMode(d->ents[i].second);
      st.st_ino = d->ids[i] != 0 ? ToIno(d->ids[i]) : 0xFFFFFFFFull + i;
    }
    const size_t need = fuse_add_direntry(req, buf.data() + used, size - used,
                                          name, &st, pos + 1);
    if (need > size - used) break;
    used += need;
  }
  d->served = true;
  fuse_reply_buf(req, buf.data(), used);
}

/** releasedir. */
void ReleaseDir(fuse_req_t req, fuse_ino_t, struct fuse_file_info *fi) {
  delete reinterpret_cast<DirHandle *>(fi->fh);
  fuse_reply_err(req, 0);
}

/** fsyncdir: the directory's entries and the namespace log. */
void FsyncDir(fuse_req_t req, fuse_ino_t ino, int, struct fuse_file_info *) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  const int rc = g_cfs->SyncDurable(clio::cte::core::TagId::GetNull(), path);
  fuse_reply_err(req, rc < 0 ? -rc : rc);
}

/** statfs: nominal capacity (the CTE's is shared). */
void StatFs(fuse_req_t req, fuse_ino_t) {
  struct statvfs sv;
  std::memset(&sv, 0, sizeof(sv));
  sv.f_bsize = 4096;
  sv.f_frsize = 4096;
  // Capacity is the CTE's, shared with every other user of the core; the
  // values here only have to let df and space checks proceed.
  sv.f_blocks = sv.f_bfree = sv.f_bavail = u64(1) << 38;
  sv.f_files = sv.f_ffree = sv.f_favail = u64(1) << 40;
  sv.f_namemax = 255;
  fuse_reply_statfs(req, &sv);
}

/** Reply to a get/list xattr with its size-probe convention. */
void ReplyXattr(fuse_req_t req, int rc, const std::string &v, size_t size) {
  if (rc != 0) {
    fuse_reply_err(req, rc);
  } else if (size == 0) {
    fuse_reply_xattr(req, v.size());
  } else if (v.size() > size) {
    fuse_reply_err(req, ERANGE);
  } else {
    fuse_reply_buf(req, v.data(), v.size());
  }
}

/** setxattr. */
void SetXattr(fuse_req_t req, fuse_ino_t ino, const char *name,
              const char *value, size_t size, int flags) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  AttrOp aop(ino);
  BumpXattrGen(ino);
  auto t = g_cfs->AsyncSetxattr(path, name, std::string(value, size),
                                static_cast<u32>(flags));
  t.Wait();
  BumpXattrGen(ino);
  fuse_reply_err(req, Errno(t->GetReturnCode()));
}

/** getxattr. */
void GetXattr(fuse_req_t req, fuse_ino_t ino, const char *name, size_t size) {
  // The kernel asks for security.capability before every first write of a
  // file: answered here while the inode is known to have no xattrs.
  if (NoXattrsUnderLease(ino)) {
    fuse_reply_err(req, ENODATA);
    return;
  }
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  auto t = g_cfs->AsyncGetxattr(path, name);
  t.Wait();
  int rc = Errno(t->GetReturnCode());
  if (rc == 0 && t->found_ == 0) rc = ENODATA;
  ReplyXattr(req, rc, rc == 0 ? t->value_.str() : std::string(), size);
}

/** listxattr. */
void ListXattr(fuse_req_t req, fuse_ino_t ino, size_t size) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  auto t = g_cfs->AsyncListxattr(path);
  t.Wait();
  const int rc = Errno(t->GetReturnCode());
  ReplyXattr(req, rc, rc == 0 ? t->names_.str() : std::string(), size);
}

/** removexattr. */
void RemoveXattr(fuse_req_t req, fuse_ino_t ino, const char *name) {
  std::string path;
  if (!PathOf(ino, &path)) {
    fuse_reply_err(req, ESTALE);
    return;
  }
  AttrOp aop(ino);
  BumpXattrGen(ino);
  auto t = g_cfs->AsyncRemovexattr(path, name);
  t.Wait();
  BumpXattrGen(ino);
  fuse_reply_err(req, Errno(t->GetReturnCode()));
}

/** fallocate: plain allocation grows the file; other modes EOPNOTSUPP. */
void Fallocate(fuse_req_t req, fuse_ino_t ino, int mode, off_t off, off_t len,
               struct fuse_file_info *fi) {
  if (mode != 0) {
    fuse_reply_err(req, EOPNOTSUPP);  // only plain allocation (size growth)
    return;
  }
  auto *h = reinterpret_cast<Handle *>(fi->fh);
  // Land what this process buffered first: the home's size is stale while
  // an end is unpublished, and a "growth" below it would cut acknowledged
  // bytes (#1658).
  int rc = g_data.publish ? g_data.publish(h->id) : 0;
  if (rc != 0) {
    fuse_reply_err(req, rc);
    return;
  }
  Attr a;
  rc = StatIno(ino, &a);
  const u64 end = static_cast<u64>(off + len);
  if (rc == 0 && end > a.size) rc = Truncate(h->path, h->id, end);
  fuse_reply_err(req, rc);
}

/**
 * Times a FUSE callback into a CLIO_FUSE_PROFILE row.
 * @tparam F the callback; Call has its exact signature
 */
template <auto F>
struct TimedOp;
template <typename... A, void (*F)(A...)>
struct TimedOp<F> {
  static inline clio::cte::fuse_profile::OpStat *stat = nullptr;
  /**
   * Run the callback inside a profile scope.
   * @param a the callback's arguments
   */
  static void Call(A... a) {
    clio::cte::fuse_profile::Scope sc(*stat);
    F(a...);
  }
};
/** Register callback FN as ops.FIELD, timed under the row FIELD. */
#define HFS_OP(field, fn)                                              \
  do {                                                                 \
    TimedOp<&fn>::stat = new clio::cte::fuse_profile::OpStat(#field);  \
    ops.field = &TimedOp<&fn>::Call;                                   \
  } while (0)

const struct fuse_lowlevel_ops kOps = [] {
  struct fuse_lowlevel_ops ops = {};
  ops.init = Init;
  HFS_OP(lookup, Lookup);
  HFS_OP(forget, Forget);
  HFS_OP(forget_multi, ForgetMulti);
  HFS_OP(getattr, GetAttr);
  HFS_OP(setattr, SetAttr);
  HFS_OP(readlink, Readlink);
  HFS_OP(mknod, Mknod);
  HFS_OP(mkdir, Mkdir);
  HFS_OP(unlink, Unlink);
  HFS_OP(rmdir, Rmdir);
  HFS_OP(symlink, Symlink);
  HFS_OP(rename, Rename);
  HFS_OP(link, Link);
  HFS_OP(open, Open);
  HFS_OP(read, Read);
  HFS_OP(write, Write);
  HFS_OP(flush, Flush);
  HFS_OP(release, Release);
  HFS_OP(fsync, Fsync);
  HFS_OP(opendir, OpenDir);
  HFS_OP(readdir, ReadDir);
  HFS_OP(releasedir, ReleaseDir);
  HFS_OP(fsyncdir, FsyncDir);
  HFS_OP(statfs, StatFs);
  HFS_OP(setxattr, SetXattr);
  HFS_OP(getxattr, GetXattr);
  HFS_OP(listxattr, ListXattr);
  HFS_OP(removexattr, RemoveXattr);
  HFS_OP(create, Create);
  HFS_OP(fallocate, Fallocate);
  return ops;
}();

/**
 * Ask the hash_fs container a Monitor query.
 * @param key the query
 * @param out receives the answer
 * @return true when it answered
 */
bool MonitorQuery(const std::string &key, std::string *out) {
  auto *ipc = CLIO_CPU_IPC;
  auto task = ipc->NewTask<hfs::MonitorTask>(
      clio::run::CreateTaskId(), g_cfs->pool_id_,
      clio::run::PoolQuery::Local(), key);
  auto fut = ipc->Send(task);
  fut.Wait();
  if (fut->GetReturnCode() != 0 || fut->results_.empty()) return false;
  *out = fut->results_.begin()->second;
  return true;
}

/**
 * Say why the root directory cannot be read. A node whose disk was replaced
 * needs the node with its copies (#1606): name the ones that are down.
 * @param rc errno of the stat, 0 when it is no directory
 */
void PrintRootError(int rc) {
  std::string down;
  if (rc == EHOSTDOWN) {
    auto *ipc = CLIO_CPU_IPC;
    auto fut = ipc->Send(ipc->NewTask<hfs::MonitorTask>(
        clio::run::CreateTaskId(), clio::run::PoolId(561, 0),  // replication
        clio::run::PoolQuery::Broadcast(), std::string("copies")));
    fut.Wait();
    const std::string node = "{\"node\":", state = ",\"state\":\"down\"";
    for (const auto &kv : fut->results_) {
      for (size_t at = 0; (at = kv.second.find(node, at)) != std::string::npos;
           ++at) {
        const size_t from = at + node.size();
        const size_t end = kv.second.find(state, from);
        if (end == std::string::npos || end != kv.second.find(',', from)) {
          continue;
        }
        const std::string id = kv.second.substr(from, end - from);
        down += (down.empty() ? "" : ", ") + id;
      }
    }
  }
  std::fprintf(stderr, "clio_cte_fuse: cannot read the root directory: %s\n",
               rc != 0 ? std::strerror(rc) : "it is no directory");
  if (rc != EHOSTDOWN) return;
  std::fprintf(stderr, "clio_cte_fuse: a node's disk was replaced, and the "
               "node with the copies of what it held is down (node %s). Mount "
               "again once it is back.\n",
               down.empty() ? "unknown, see the runtime's log" : down.c_str());
}

/**
 * Bind the hash_fs pool (by CLIO_HFS_POOL, default its pool name) and the
 * pools it stores through.
 * @return true on success
 */
bool BindPool() {
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    std::fprintf(stderr, "clio_cte_fuse: CLIO_INIT failed\n");
    return false;
  }
  g_cfs = CLIO_HFS_CLIENT;
  std::string target = hfs::kCfsPoolName;
  if (const char *e = std::getenv("CLIO_HFS_POOL")) {
    if (*e != '\0') target = e;
  }
  unsigned major = 0, minor = 0;
  char tail = 0;
  if (std::sscanf(target.c_str(), "%u.%u%c", &major, &minor, &tail) == 2) {
    g_cfs->Init(clio::run::PoolId(major, minor));
  } else {
    auto l = g_cfs->AsyncCreate(clio::run::PoolQuery::Dynamic(), target,
                                clio::run::PoolId::GetNull(),
                                hfs::FilesystemConfig());
    l.Wait();
    if (l->GetReturnCode() != 0 || l->new_pool_id_.IsNull()) {
      std::fprintf(stderr, "clio_cte_fuse: no hash_fs pool named '%s'\n",
                   target.c_str());
      return false;
    }
    g_cfs->Init(l->new_pool_id_);
  }
  if (!g_cfs->BindPools()) {
    std::fprintf(stderr, "clio_cte_fuse: hash_fs pool did not report its "
                 "data and stream pools\n");
    return false;
  }
  return true;
}

/**
 * Bind the pool, learn the root and the volume's size, start the leases.
 * @return true on success
 */
bool MountFs() {
  if (!BindPool()) return false;
  if (g_data.bind && !g_data.bind(g_cfs)) {
    std::fprintf(stderr, "clio_cte_fuse: the data path refused the mount\n");
    return false;
  }
  {
    // Direct I/O on every regular file only with a data path in this
    // process. The shared-file rules hold for both backends: the kernel
    // (5.15) serializes the writes of one file on a node either way, so a
    // record's latency is the node's throughput, and a buffered record that
    // starts mid-page costs two requests (two Write tasks) instead of one.
    const char *dio = std::getenv("CLIO_HFS_DIRECT_IO");
    g_direct_io = g_data.read && dio != nullptr && dio[0] == '1';
    const char *sdio = std::getenv("CLIO_HFS_SHARED_DIRECT_IO");
    g_shared_direct_io = sdio == nullptr || sdio[0] != '0';
    const char *jdio = std::getenv("CLIO_HFS_JOB_DIRECT_IO");
    g_job_direct_io = g_shared_direct_io && (jdio == nullptr || jdio[0] != '0');
    std::fprintf(stderr, "clio_cte_fuse: direct I/O on regular files %s; "
                 "for files written from several nodes %s; for shared files "
                 "of multi-node jobs %s\n",
                 g_direct_io ? "on" : "off",
                 (g_direct_io || g_shared_direct_io) ? "on" : "off",
                 (g_direct_io || g_job_direct_io) ? "on" : "off");
  }
  Attr root;
  int root_rc = g_cfs->AwaitRoot();
  if (root_rc == 0) root_rc = Stat("/", &root);
  if (root_rc != 0 || !root.is_dir) {
    PrintRootError(root_rc);
    return false;
  }
  g_root_id = root.id;
  std::string n;
  g_multi = !MonitorQuery("num_containers", &n) ||
            std::strtoul(n.c_str(), nullptr, 10) != 1;
  const char *wb = std::getenv("CLIO_HASH_FS_WRITEBACK_CACHE");
  g_writeback = !g_multi && !(wb != nullptr && wb[0] == '0');
  const char *st = std::getenv("CLIO_HASH_FS_STATS_S");
  g_stats_ms = st != nullptr ? std::strtoull(st, nullptr, 10) * 1000 : 0;
  {
    std::lock_guard<std::mutex> g(g_mu);
    Node &r = g_nodes[FUSE_ROOT_ID];
    r.path = "/";
    r.is_dir = true;
    r.nlookup = 1;
  }
  g_notifier.Start();
  g_lazy_notifier.Start();
  g_alias_notifier.Start();
  g_dio_notifier.Start();
  g_lease = std::make_unique<hfs::LeaseHolder>(*g_cfs, OnRevokes);
  g_lease->Start();
  std::fprintf(stderr, "clio_cte_fuse: backend hash (%s, writeback cache "
               "%s)\n", g_multi ? "several containers" : "one container",
               g_writeback ? "on" : "off");
  return true;
}

}  // namespace

/** @return true when CLIO_FS_BACKEND=hash */
bool Requested() {
  const char *e = std::getenv("CLIO_FS_BACKEND");
  return e != nullptr && std::strcmp(e, "hash") == 0;
}

#if FUSE_MAJOR_VERSION * 100 + FUSE_MINOR_VERSION >= 312
/* The 3.12 loop takes the opaque config that carries max_threads; this file
 * builds against the 3.5 API, whose fuse_session_loop_mt is the 3.2 loop
 * (a v1 config, at most 10 worker threads). */
extern "C" int fuse_session_loop_mt_312(struct fuse_session *se,
                                        struct fuse_loop_config *config);
#endif

/**
 * Run the multi-threaded loop with up to `max_threads` workers. Through the
 * 3.2 entry point libfuse caps the workers at 10: 16 ranks of a node then
 * queue in the kernel behind 10 requests at a time.
 * @param clone_fd one device fd per worker thread
 * @param max_threads worker threads (0: libfuse's default)
 * @return the loop's return code
 */
int RunLoopMt(int clone_fd, unsigned max_threads) {
#if FUSE_MAJOR_VERSION * 100 + FUSE_MINOR_VERSION >= 312
  if (fuse_version() >= 312) {
    struct fuse_loop_config *cfg = fuse_loop_cfg_create();
    if (cfg != nullptr) {
      fuse_loop_cfg_set_clone_fd(cfg, static_cast<unsigned>(clone_fd));
      if (max_threads > 0) {
        fuse_loop_cfg_set_max_threads(cfg, max_threads);
        fuse_loop_cfg_set_idle_threads(cfg, max_threads);
      }
      const int rc = fuse_session_loop_mt_312(g_se, cfg);
      fuse_loop_cfg_destroy(cfg);
      return rc;
    }
  }
#endif
  struct fuse_loop_config config;
  std::memset(&config, 0, sizeof(config));
  config.clone_fd = clone_fd;
  config.max_idle_threads = max_threads > 0 ? max_threads : 10;
  return fuse_session_loop_mt(g_se, &config);
}

/**
 * Give the kernel the root's attributes before the mount is used (#1625).
 * A fresh mount's root carries only its type (mode 040000, no permission
 * bits) until a getattr reply is applied, and the kernel drops a getattr
 * reply when an invalidation of the same inode lands while it is in flight:
 * a revoke on the lease poll thread can do exactly that. Under
 * default_permissions the first path walk through such a root then fails
 * EACCES, once, without the kernel asking again. Every later drop keeps the
 * attributes already applied, so once access() through the root succeeds
 * the race is harmless. Runs on its own thread while the loop serves.
 * @param mnt the mountpoint
 */
void PrimeRootAttrs(std::string mnt) {
  constexpr int kTries = 3000;  // 10 ms apart: 30 s
  for (int i = 0; i < kTries; ++i) {
    if (access(mnt.c_str(), X_OK) == 0) return;
    if (errno != EACCES) break;  // unmounted or dead: nothing to prime
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::fprintf(stderr, "clio_cte_fuse: the root's attributes did not reach "
               "the kernel: %s\n", std::strerror(errno));
}

int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions) {
  return MainWithHooks(argc, argv, max_threads, default_permissions,
                       DataHooks());
}

int MainWithHooks(int argc, char *argv[], unsigned max_threads,
                  bool default_permissions, const DataHooks &hooks) {
  g_data = hooks;
  // An allocated copy: fuse_opt_add_arg only appends to one.
  struct fuse_args args = FUSE_ARGS_INIT(0, nullptr);
  for (int i = 0; i < argc; ++i) fuse_opt_add_arg(&args, argv[i]);
  if (default_permissions) fuse_opt_add_arg(&args, "-odefault_permissions");
  struct fuse_cmdline_opts opts;
  if (fuse_parse_cmdline(&args, &opts) != 0) return 1;
  if (opts.show_help || opts.mountpoint == nullptr) {
    std::printf("usage: %s [options] <mountpoint>\n", argv[0]);
    fuse_cmdline_help();
    fuse_lowlevel_help();
    free(opts.mountpoint);
    fuse_opt_free_args(&args);
    return opts.show_help ? 0 : 1;
  }
  if (!MountFs()) {
    free(opts.mountpoint);
    fuse_opt_free_args(&args);
    return 1;
  }
  int rc = 1;
  clio::cte::fuse_profile::Start();
  g_se = fuse_session_new(&args, &kOps, sizeof(kOps), nullptr);
  if (g_se != nullptr && fuse_set_signal_handlers(g_se) == 0) {
    if (fuse_session_mount(g_se, opts.mountpoint) == 0) {
      fuse_daemonize(opts.foreground);
      if (default_permissions) {
        std::thread(PrimeRootAttrs, std::string(opts.mountpoint)).detach();
      }
      rc = opts.singlethread ? fuse_session_loop(g_se)
                             : RunLoopMt(opts.clone_fd, max_threads);
      fuse_session_unmount(g_se);
    }
    fuse_remove_signal_handlers(g_se);
  }
  // Leases go before the session: a revoke must not reach a dead session.
  g_lease->Stop();
  g_notifier.Stop();
  g_lazy_notifier.Stop();
  g_alias_notifier.Stop();
  g_dio_notifier.Stop();
  if (g_se != nullptr) fuse_session_destroy(g_se);
  g_se = nullptr;
  g_lease.reset();
  free(opts.mountpoint);
  fuse_opt_free_args(&args);
  return rc != 0 ? 1 : 0;
}

}  // namespace clio::cte::fuse::hash

#endif  // defined(__linux__)
