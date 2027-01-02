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

#ifndef CLIO_CTE_HASH_FS_FILESYSTEM_RUNTIME_H_
#define CLIO_CTE_HASH_FS_FILESYSTEM_RUNTIME_H_

#include <atomic>
#include <cerrno>
#include <chrono>
#include <deque>
#include <map>
#include <set>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/generic_fs/data_mark.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/read_runs.h>
#include <clio_cte/hash_fs/hash_fs_client.h>
#include <clio_cte/hash_fs/hash_fs_tasks.h>
#include <clio_cte/stream/stream_client.h>
#include <clio_cte/stream/stream_runtime.h>
#include <clio_cte/hash_fs/fs_block_log.h>
#include <clio_cte/hash_fs/fs_purge.h>
#include <clio_cte/hash_fs/fs_shard.h>
#include <clio_cte/hash_fs/fs_canonical.h>
#include <clio_cte/hash_fs/fs_inode.h>
#include <clio_cte/hash_fs/fs_lease.h>
#include <clio_cte/hash_fs/fs_inode_table.h>

namespace clio::cte::hash_fs {

/**
 * Filesystem chimod runtime. A thin interface over the CTE core: every op
 * maps a path to a CTE tag and an offset range to 1 MiB page-blobs (exactly
 * like the libfuse adapter), driving the CTE core client. The one addition is
 * per-file logical-size metadata so getattr is exact and truncate/append work.
 */
/** One cached copy named in a lease renewal (kShardRenew). */
struct RenewItem {
  clio::run::u32 kind = 0;     ///< 0: directory block, 1: inode
  clio::run::u64 id = 0;       ///< directory (block) or inode (packed)
  clio::run::u32 index = 0;    ///< block index
  clio::run::u64 version = 0;  ///< block version / inode push sequence
  /** Block: its registration. Inode: the size the copy holds -- a size
   *  can change at the home without a push (a staged append merged by the
   *  stream), and a renewal must not extend a copy that missed one. */
  clio::run::u64 reg = 0;
};

/** One inode record FlushInodes stores and pushes. */
struct FsInodeWork {
  clio::run::u64 packed = 0;
  std::string rec;                      ///< the CTE record
  std::string push;                     ///< EncInodePush of the same state
  std::map<clio::run::u32, clio::run::u64> holders;  ///< caching it (+ reg)
  std::map<clio::run::u32, clio::run::u64> leases;   ///< their lease ends
  bool resync = false;  ///< holders unknown: pushed to every container
  clio::run::u64 seq = 0;  ///< dirty sequence number of the stored change
  clio::run::u64 size = 0;  ///< the file size the record and push carry
  clio::run::u64 push_seq = 0;  ///< the push's sequence number
};

class Runtime : public clio::run::Container {
 public:
  using CreateParams = FilesystemConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override = default;

  /**
   * Per-task cost estimate for the scheduler.
   *
   * Three fields, three consumers:
   *   io_size_    bytes the task moves — used for large-I/O routing.
   *   compute_    estimated CPU microseconds. This is the ONLY feature
   *               Container::InferCpuTime multiplies its learned per-method
   *               coefficient by, so leaving it 0 collapses that model to a
   *               constant with no dependence on request size — which is what
   *               it did here before this override existed (clio-fs had no
   *               GetTaskStats at all, so every task reported all zeros).
   *   wall_time_  estimated wall microseconds, seeded at the ~500 MB/s the
   *               other chimods use; InferWallClockTime learns the coefficient.
   *
   * The seeds below come from measured single-thread costs on this filesystem
   * (clio_cte_reliability_bench, 1 client thread): stat ~31us, readdir ~255us
   * for 10 entries and ~592us for 100, rename ~568us. They only need to be the
   * right ORDER of magnitude — ReinforceCpuModel/ReinforceWallModel converge
   * the coefficient from the first few completions. Every method returns an
   * explicit estimate (clio_runtime/task_cost.h).
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    if (task == nullptr) {
      return clio::run::TaskStat();
    }
    // A MultiCreate record is a path plus mode/flags: ~64 bytes encoded.
    constexpr clio::run::u64 kCreateRecordBytes = 64;
    switch (task->method_) {
      case Method::kRead:
        // Payload copy ~10 KB per CPU us; wall at the ~500 MB/s convention.
        return cost::Data(static_cast<const ReadTask *>(task)->size_);
      case Method::kWrite:
        return cost::Data(static_cast<const WriteTask *>(task)->size_);
      case Method::kReaddir:
      case Method::kReaddirRange:
        // A listing is a trigram regex query over the tag index plus one
        // result marshalled per entry — CPU-bound, and by far the most
        // expensive metadata call. The entry count is not known until the
        // query returns, so this seeds the fixed part.
        return cost::Fixed(200, 250.0f);
      case Method::kRename:
        // Two index searches (self + descendants) plus the re-key.
        return cost::Fixed(400, 500.0f);
      case Method::kStatSize:
      case Method::kGetattr:
        // Resolved through the O(1) name hash when the path is cached.
        return cost::Fixed(20, 30.0f);
      case Method::kMultiCreate: {
        // One create per packed record.
        const auto *t = static_cast<const MultiCreateTask *>(task);
        return cost::PerItem(t->packed_.size() / kCreateRecordBytes + 1, 10,
                             15, 20.0f, 25.0f);
      }
      case Method::kShardOp:
        // One encoded namespace-shard step (lookup/insert/remove).
        return cost::Fixed(30, 50.0f);
      case Method::kSyncMeta:
        // fsync of this container's namespace log.
        return cost::DeviceSync();
      case Method::kCreate:
        return cost::ContainerCreate();  // opens and replays the namespace log
      case Method::kDestroy:
        return cost::ContainerDestroy();
      case Method::kMonitor:
        return cost::Fixed(5, 10.0f);
      default:
        // Open, Close, Mkdir, Rmdir, Unlink, Truncate, Link, Symlink,
        // Readlink, Utimens, Chown, the xattr verbs and AdvanceSize: a single
        // metadata mutation/lookup against the tag map.
        return cost::Fixed(15, 25.0f);
    }
  }

  // ---- Method handlers ----
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  clio::run::TaskResume Open(clio::run::shared_ptr<OpenTask> &task);
  /**
   * Open's work before the leases it grants its daemon (Open).
   * @param task the open
   * @param parent receives the parent directory's packed id (0: unknown)
   */
  clio::run::TaskResume OpenFile(clio::run::shared_ptr<OpenTask> &task,
                                 clio::run::u64 &parent);
  clio::run::TaskResume Close(clio::run::shared_ptr<CloseTask> &task);
  clio::run::TaskResume MultiCreate(clio::run::shared_ptr<MultiCreateTask> &task);
  clio::run::TaskResume AdvanceSize(clio::run::shared_ptr<AdvanceSizeTask> &task);
  /**
   * Send a size advance to the inode's live home, resending a raise when
   * that home was lost with it in flight. The home's push for this
   * container's own copy (self_push_) is applied before returning.
   * @param task the advance (old_size_ and the return code out)
   * @param at_home set true when this container is the home (nothing sent)
   */
  clio::run::TaskResume ForwardAdvanceSize(
      clio::run::shared_ptr<AdvanceSizeTask> &task, bool &at_home);
  /** Reserve a sealed append generation's range (owner; ManyToOne). */
  clio::run::TaskResume IdentifyRange(
      clio::run::shared_ptr<IdentifyRangeTask> &task);
  /** An append range is written; publish the committed prefix (owner). */
  clio::run::TaskResume CommitRange(
      clio::run::shared_ptr<CommitRangeTask> &task);
  /**
   * fsync this container's namespace log (Method::kSyncMeta).
   * @param task sync task; rc 5 (EIO) if the fsync failed
   */
  clio::run::TaskResume SyncMeta(clio::run::shared_ptr<SyncMetaTask> &task);
  clio::run::TaskResume Read(clio::run::shared_ptr<ReadTask> &task);
  clio::run::TaskResume Write(clio::run::shared_ptr<WriteTask> &task);
  clio::run::TaskResume Getattr(clio::run::shared_ptr<GetattrTask> &task);
  clio::run::TaskResume Truncate(clio::run::shared_ptr<TruncateTask> &task);
  clio::run::TaskResume Unlink(clio::run::shared_ptr<UnlinkTask> &task);
  /**
   * Unlink's work before the leases it grants its daemon (Unlink).
   * @param task the unlink
   * @param parent receives the parent directory's packed id (0: unknown)
   * @param old_id receives the packed id of the file that had the name
   */
  clio::run::TaskResume UnlinkName(clio::run::shared_ptr<UnlinkTask> &task,
                                   clio::run::u64 &parent,
                                   clio::run::u64 &old_id);
  clio::run::TaskResume Mkdir(clio::run::shared_ptr<MkdirTask> &task);
  clio::run::TaskResume Rmdir(clio::run::shared_ptr<RmdirTask> &task);
  clio::run::TaskResume Rename(clio::run::shared_ptr<RenameTask> &task);
  clio::run::TaskResume Link(clio::run::shared_ptr<LinkTask> &task);
  clio::run::TaskResume Symlink(clio::run::shared_ptr<SymlinkTask> &task);
  clio::run::TaskResume Readlink(clio::run::shared_ptr<ReadlinkTask> &task);
  clio::run::TaskResume Setxattr(clio::run::shared_ptr<SetxattrTask> &task);
  clio::run::TaskResume Getxattr(clio::run::shared_ptr<GetxattrTask> &task);
  clio::run::TaskResume Listxattr(clio::run::shared_ptr<ListxattrTask> &task);
  clio::run::TaskResume Removexattr(clio::run::shared_ptr<RemovexattrTask> &task);
  clio::run::TaskResume Utimens(clio::run::shared_ptr<UtimensTask> &task);
  clio::run::TaskResume Chown(clio::run::shared_ptr<ChownTask> &task);
  clio::run::TaskResume Readdir(clio::run::shared_ptr<ReaddirTask> &task);
  /**
   * List one chunk of a directory in offset order (Method::kReaddirRange).
   * @param task path_, start_off_ and max_entries_ in; the chunk, its
   *        entries' offsets and next_off_ out; rc as Readdir
   */
  clio::run::TaskResume ReaddirRange(
      clio::run::shared_ptr<ReaddirRangeTask> &task);
  clio::run::TaskResume StatSize(clio::run::shared_ptr<StatSizeTask> &task);
  clio::run::TaskResume ShardOp(clio::run::shared_ptr<ShardOpTask> &task);

  // ---- Container virtuals (defined in autogen/hash_fs_lib_exec.cc) ----
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  /** Recovering start (a plain `clio_run start`): Create replays the metadata log. */
  void Restart(const clio::run::PoolId &pool_id, const std::string &pool_name,
               clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                    const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
                   const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method,
                                             clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method,
                                           clio::run::shared_ptr<clio::run::Task> &orig,
                                           bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;


  // ---- namespace value types (public: the .cc codecs use them) ----

  /** Attributes a stat reports, as carried between containers. */
  struct FsAttr {
    clio::run::u64 id_ = 0;                  ///< packed id (inode number)
    clio::run::u32 type_ = 0;                ///< kFsType*
    clio::run::u64 size_ = 0;                ///< logical size (symlink: target length)
    clio::run::u32 nlink_ = 1;               ///< hard-link count
    clio::run::u32 mode_ = 0xFFFFFFFFu;      ///< permission bits, all-ones = default
    clio::run::u32 uid_ = 0xFFFFFFFFu;       ///< owner, all-ones = default
    clio::run::u32 gid_ = 0xFFFFFFFFu;       ///< group, all-ones = default
    clio::run::u64 atime_ = 0;               ///< ns
    clio::run::u64 mtime_ = 0;               ///< ns
    clio::run::u64 ctime_ = 0;               ///< ns
    clio::run::u64 parent_ = 0;              ///< directories: Inode::parent_
    std::string parent_key_;                 ///< directories: Inode::parent_key_
    clio::run::u32 volume_flags_ = 0;        ///< root: Inode::volume_flags_
    clio::run::u32 has_xattr_ = 1;           ///< 0: the inode has no xattrs
    clio::cte::fs::DataMark mark_;           ///< files: who changed the data
  };

  /**
   * Append attributes to an encoding (shard replies and inode pushes).
   * @param e encoder
   * @param a attributes
   */
  static void EncodeAttr(FsEnc &e, const FsAttr &a);
  /**
   * Read what EncodeAttr wrote.
   * @param d decoder
   * @param a receives the attributes
   * @return false if malformed
   */
  static bool DecodeAttr(FsDec &d, FsAttr *a);

  /** How long a node serves a cached directory block or inode attributes
   *  without asking the home (ms), measured from when it asked. */
  static constexpr clio::run::u64 kCacheLeaseMs = 10000;
  /** Extra the home waits past a lease (ms): the holder's clock started it
   *  earlier than the home's did. */
  static constexpr clio::run::u64 kCacheLeaseSlackMs = 2000;
  /** Steady-clock milliseconds (lease times). @return now */
  static clio::run::u64 SteadyMs() {
    return static_cast<clio::run::u64>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
  }

  struct FsReq {
    std::string dir_, leaf_, str_, str2_;
    clio::run::u64 id_ = 0, a_ = 0, b_ = 0;
    clio::run::u32 type_ = 0, flags_ = 0;
    clio::run::u32 mode_ = 0xFFFFFFFFu, uid_ = 0xFFFFFFFFu, gid_ = 0xFFFFFFFFu;
    clio::run::u64 dir_id_ = 0;   ///< packed id of the directory addressed
    clio::run::u32 block_ = 0;    ///< directory block addressed
    /** Row mutations: the requesting container + 1 when it caches a copy of
     *  the block and takes the change in the reply (FsResp::deltas_) instead
     *  of as a push; 0 otherwise. */
    clio::run::u32 from_ = 0;
    clio::run::u64 have_ = 0;     ///< from_ != 0: version of the requester's copy
    clio::run::u64 reg_ = 0;      ///< from_ != 0: the registration its copy is under
    /** Inode opens (kShardInodeOpen, kInsCreateOpen): the opening container
     *  + 1 when the handle is for writing; 0 for a read-only open. */
    clio::run::u32 writer_ = 0;
    /** kShardInodeCreate, kInsCreateOpen: the new inode's Inode::birth_. */
    clio::run::u64 birth_ = 0;
  };

  /** Response of one ShardOp. */
  struct FsResp {
    clio::run::u32 rc_ = 0;        ///< errno-style result (or kFsRedirect)
    clio::run::u64 id_ = 0;        ///< entry id (lookup / insert winner)
    clio::run::u32 type_ = 0;      ///< entry type
    clio::run::u64 old_id_ = 0;    ///< replaced / removed entry id
    clio::run::u32 old_type_ = 0;  ///< replaced / removed entry type
    clio::run::u32 created_ = 0;   ///< insert created a new entry
    clio::run::u64 handle_ = 0;    ///< open handle
    FsAttr attr_;                  ///< stat result
    std::string str_;              ///< symlink target / xattr value / blob
    /** kTableFetch: the registration number the home gave the fetching
     *  holder (TableBlockSlot::reg_). */
    clio::run::u64 reg_ = 0;
    /** Row mutations: EncodeTableDeltas of the changes the requester's copy
     *  of the block has not been pushed (see TableBlockSlot::owed_); the
     *  requester applies them as it would a push, before completing its
     *  caller. */
    std::string deltas_;
    /** kInsCreateOpen: the encoded response of the inode's create-and-open
     *  (its handle and attributes); empty when no inode was opened. */
    std::string opened_;
    /** kShardInodeOpen of a write handle: 1 when another container already
     *  holds the inode open for writing (InodeState::write_nodes_). */
    clio::run::u32 multi_writer_ = 0;
    /** Row mutations that failed, or were sent again after their home was
     *  lost: 1 when the change may be on disk all the same (#1671). 0 with an
     *  error: the block is as it was, in memory and on disk. */
    clio::run::u32 unsure_ = 0;
  };
  /** Encode a shard response (as ShardOp replies carry it). */
  static std::string EncodeResp(const FsResp &r);
  /** Decode a shard op's request (ShardOpTask::req_).
   *  @param s the encoded request  @param r OUT the request
   *  @return false if malformed */
  static bool DecodeReq(const std::string &s, FsReq *r);
  /** Decode what EncodeResp wrote. @return false if malformed */
  static bool DecodeResp(const std::string &s, FsResp *r);

 private:
  // CTE core client this filesystem sits over (set at Create from next_pool_id_).
  clio::cte::core::Client cte_;
  /** Client for the directory-block blobs (meta_pool_id, else cte_'s pool):
   *  below the caches, so a commit is one durable put. */
  clio::cte::core::Client meta_;
  /** True when meta_ is a pool of its own (no RAM-only fallback there). */
  bool meta_separate_ = false;

  /**
   * Store an inode record at a container: the inode's tag xattr.
   * @param packed the inode
   * @param rec the record bytes
   * @param where the container (DirectId) or Local
   * @param rc receives 0 or a nonzero code
   * @param flags kTagXattr* flags (kTagXattrNewTag for a new inode)
   * @return the coroutine
   */
  clio::run::TaskResume RecStoreAt(clio::run::u64 packed,
                                   const std::string &rec,
                                   clio::run::PoolQuery where, int &rc,
                                   clio::run::u32 flags = 0);
  /**
   * Load an inode record from a container (see RecStoreAt).
   * @param packed the inode
   * @param where the container (DirectId) or Local
   * @param rec receives the record (empty when absent)
   * @param found set when a record exists
   * @param rc receives 0, or nonzero when the store could not answer
   * @param standin receives whether that container changed (or removed) it in
   *        place of the inode's home, which has not replaced it since; may be
   *        nullptr
   * @return the coroutine
   */
  clio::run::TaskResume RecLoadAt(clio::run::u64 packed,
                                  clio::run::PoolQuery where, std::string *rec,
                                  bool *found, int &rc,
                                  bool *standin = nullptr);
  /**
   * Remove an inode record at a container (best effort; see RecStoreAt).
   * @param packed the inode
   * @param where the container (DirectId) or Local
   * @return the coroutine
   */
  clio::run::TaskResume RecDelAt(clio::run::u64 packed,
                                 clio::run::PoolQuery where);
  /** Set once Create has bound cte_. The container is reachable before its
   *  Create runs (PoolManager registers it first); metadata I/O before then
   *  went to the null pool and never completed (#1125). */
  std::atomic<bool> cte_ready_{false};
  /** core GetBlobSize's rc when the tag or blob does not exist (any other
   *  non-zero rc is a failure to answer, not an answer). */
  static constexpr clio::run::u32 kCteBlobNotFoundRc = 1;
  /** How long metadata I/O waits for cte_ before failing with EIO. */
  static constexpr clio::run::u64 kCteReadyWaitMs = 120000;
  /** Re-check period while waiting for cte_. */
  static constexpr double kCteReadyPollUs = 1000.0;

  /**
   * Wait (bounded) until Create has bound the CTE client.
   * @param ok false if it is still unbound after kCteReadyWaitMs
   */
  clio::run::TaskResume AwaitCteReady(bool &ok);
  clio::run::PoolId next_pool_id_ = clio::run::PoolId::GetNull();
  /** The stream pool in use: configured, or derived at Create. */
  clio::run::PoolId stream_pool_id_ = clio::run::PoolId::GetNull();
  /** Score rule for file data pages (YAML `data_score` /
   *  `data_score_head_pages`), fixed at Create. Off by default: every page
   *  put then carries -1. Metadata puts never consult it. */
  clio::cte::core::PageScorePolicy page_score_;
  // Client bound to THIS filesystem pool, for self-submitted tasks (the
  // append pipeline, and ShardOps to the owners of other namespace state).
  Client self_;
  // Global store for per-file extended attributes. Each file's xattrs live in
  // ONE serialized blob under this tag, named by the file's packed tag id
  // (decimal string). Kept OUT of the file's own tag so xattrs never inflate
  // GetTagSize (i.e. the reported st_size). Null until found (read it
  // through SysTagId).
  clio::cte::core::TagId xattr_tag_id_ = clio::cte::core::TagId::GetNull();
  // clio-fs's own small records (the inodes unlinked while open), one blob
  // per container. Null until found (read it through SysTagId).
  clio::cte::core::TagId sys_tag_id_ = clio::cte::core::TagId::GetNull();
  // Every file is a stream (clio::cte::stream): the stream pool owns its
  // logical size and merges its deferred appends. A file's stream home is
  // its inode home, so size reads are in-process (StreamLocal).
  clio::cte::stream::Client stream_;
  /** This node's stream container (resolved in Create; empty if absent). */
  clio::run::ContainerHold stream_hold_;
  /** Rows an inode-table block holds before it splits. */
  clio::run::u32 split_entries_ = 1024;
  /** A block's blob may hold this many bytes of delta frames past its image
   *  before the next commit rewrites it whole (0: every commit writes an
   *  image). Set from FilesystemConfig::dir_log_compact_bytes_. */
  clio::run::u64 dir_log_compact_bytes_ = 256ull << 10;
  /** Delta frames a block blob may hold before the next commit writes an
   *  image. Each frame is one more extent of the blob, and the core logs a
   *  blob's whole extent list in its metadata WAL on every put: an
   *  uncapped log made that WAL grow with the square of the frames (1.4 GB
   *  in two minutes of mdtest) and its forced snapshots stall a worker for
   *  seconds. */
  static constexpr clio::run::u32 kMaxBlockLogFrames = 32;
  /** Names are compared case-insensitively (FilesystemConfig; fixed for the
   *  volume's life by the root inode's record). */
  bool case_insensitive_ = false;

  /**
   * The canonical name of one path component on this volume.
   * @param name the component as spelled
   * @return the inode-table key
   */
  std::string KeyOf(const std::string &name) const {
    return FsCanonicalName(name, case_insensitive_);
  }
  /**
   * The canonical form of a whole path on this volume.
   * @param path the path as spelled
   * @return the path every spelling of it maps to
   */
  std::string KeyOfPath(const std::string &path) const {
    return FsCanonicalPath(path, case_insensitive_);
  }
  /** Next holder registration number (blocks and inodes). */
  std::atomic<clio::run::u64> reg_seq_{1};
  /** When this container started (steady ms): a lease granted by an earlier
   *  incarnation runs out by started_ms_ + kCacheLeaseMs + slack. */
  clio::run::u64 started_ms_ = 0;

  // ---- inodes this container is home for ----
  /** InodeState::peer_loss_ of a record that a live container may have a
   *  newer version of ("/" only): checked again at every access. */
  static constexpr clio::run::u64 kUnverified = ~0ull;
  /** The test hook below moves the stamp at every third look. */
  static constexpr clio::run::u64 kTestPeerLossEvery = 3;
  /**
   * Test hook: while the file named by CLIO_TEST_PEER_LOSS_FILE exists, the
   * stamp keeps moving as if peers died all the time (looked for every
   * 100 ms). Unset: one cached getenv.
   * @return what to add to the stamp
   */
  static clio::run::u64 TestPeerLossShift();
  /**
   * What changes whenever a peer is declared dead that this node heard from
   * since the last time: a stand-in's copy loaded under another value may
   * have been changed by its home in between. (Not the membership epoch,
   * which moves every few seconds while a node stays dead.)
   * @return the value now
   */
  static clio::run::u64 PeerLossStamp() {
    auto *ipc = CLIO_IPC;
    return ipc->LastLivenessChangeNs() + TestPeerLossShift();
  }
  /**
   * An inode resident on its home: its persisted attributes (the Inode
   * base, what its record holds) plus state that lives only in memory.
   * Everything is guarded by meta_mu_.
   */
  struct InodeState : Inode {
    clio::run::u32 open_count_ = 0;  ///< live handles
    /** Write handles open on this inode, per requesting container. */
    std::map<clio::run::u32, clio::run::u32> write_nodes_;
    /** Write handles from two containers met while it was open: every write
     *  open until the last write handle closes is reported multi-writer. */
    bool shared_writes_ = false;
    /** Names removed from this inode since it was loaded: its purge waits
     *  until their removal is known to be durable (#1657, fs_purge.cc).
     *  Kept in the orphan record while the inode is open. */
    std::vector<GoneName> gone_names_;
    /** The last write session (write handles open, from the first to the
     *  last close) had writers on two containers at once. Kept after the
     *  close so a read open can be told the file is a shared-file output
     *  (IOR-hard, MPI-IO N-1); cleared when a new write session starts.
     *  Not persisted: a lost bit only costs the read side's direct I/O. */
    bool shared_history_ = false;
    // push_seq_ (the attribute push sequence) is an Inode field: persisted.
    bool dirty_ = false;      ///< times changed since last logged
    /** A truncate runs; the next one waits, and so do fenced raises. */
    bool truncating_ = false;
    /** Size changes under way that the inode does not show yet (HoldSize). */
    clio::run::u32 size_changes_ = 0;
    /** Its size is being replaced by another container's; changes wait. */
    bool size_replacing_ = false;
    /** Containers caching its attrs -> their registration number. */
    std::map<clio::run::u32, clio::run::u64> holders_;
    /** Loaded from its record: who caches it is unknown (the home restarted
     *  or moved), so the next store pushes to every container. */
    bool holders_unknown_ = false;
    /** When each holder's lease on the cached attributes runs out. */
    std::map<clio::run::u32, clio::run::u64> holder_lease_ms_;
    /** Wall time (ns) of the last explicit mtime set (utimens); a size push
     *  for a write before it keeps that mtime. Not persisted. */
    clio::run::u64 mtime_set_ns_ = 0;
    /** Steady ms of its last use (FindInode, a load). The memory budget
     *  evicts the least recently used clean inodes first. */
    clio::run::u64 last_use_ms_ = 0;
    /** PeerLossStamp it was loaded under, or kUnverified. A stand-in's copy
     *  is good for that one only: see StaleStandInLocked. */
    clio::run::u64 peer_loss_ = 0;
    /** A link change or name stamp moved its ctime since it was created or
     *  loaded here: ctime is then a published name version (#1519), and a
     *  batch create's client creation time may no longer replace it. */
    bool name_stamped_ = false;
    /** Truncate fence (#1662): bumped by every truncate here; 0 = none
     *  since this home created it, UnknownShrinkGen() when loaded from a
     *  record. Not persisted (a reload only costs a fenced raise a probe). */
    clio::run::u64 shrink_gen_ = 0;
    /** Fenced raises of it past their check here: a truncate waits for
     *  them before it sets the size (the check and the raise are one step
     *  as far as a truncate can tell). */
    clio::run::u32 advancing_ = 0;
    /** Who changed the file's data (NoteDataLocked). Not persisted: a load
     *  starts it at mark_floor_, which reads as a change by others. */
    mutable clio::cte::fs::DataMark mark_;
  };
  /** Start of the DataMarks of inodes loaded from now on: no earlier than
   *  any change made here to an inode since evicted. */
  std::atomic<clio::run::u64> mark_floor_{clio::cte::core::GetWallTimeNs()};
  std::mutex meta_mu_;  ///< guards handles_, inodes_ and InodeState fields
  std::unordered_map<clio::run::u64, std::shared_ptr<InodeState>> handles_;
  std::unordered_map<clio::run::u64, std::shared_ptr<InodeState>> inodes_;
  /** Stand-in records already reconciled with this container's stream, by
   *  inode (a hash of the record): reloading one only floors the size. */
  std::unordered_map<clio::run::u64, clio::run::u64> reconciled_recs_;  ///< meta_mu_
  /** Inodes being loaded or refreshed, each by one task (TakeInodeTurn). */
  std::unordered_map<clio::run::u64, std::shared_ptr<std::atomic<int>>>
      inode_turns_;  ///< meta_mu_
  std::atomic<clio::run::u64> next_handle_{1};
  /** Write handles: handle -> requesting container + 1 (meta_mu_). */
  std::unordered_map<clio::run::u64, clio::run::u32> handle_writer_;
  /**
   * Forget a write handle's per-container count (meta_mu_ held).
   * @param h the handle being released
   * @param fi its inode
   */
  void ReleaseWriteHandleLocked(clio::run::u64 h, InodeState &fi);

  // ---- inode-table blocks (fs_inode_table.cc) ----
  /** Identifies one block: (directory id, block index). */
  struct TableBlockKey {
    clio::run::u64 dir_ = 0;
    clio::run::u32 index_ = 0;
    bool operator==(const TableBlockKey &o) const {
      return dir_ == o.dir_ && index_ == o.index_;
    }
  };
  /** Hash of a TableBlockKey. */
  struct TableBlockKeyHash {
    size_t operator()(const TableBlockKey &k) const {
      return static_cast<size_t>(FsMix64(k.dir_ ^ (static_cast<clio::run::u64>(
                                                       k.index_) << 40)));
    }
  };
  /**
   * One block as this container knows it: the authoritative copy when this
   * container is the block's home, otherwise a cached copy kept current by
   * the home's pushes.
   */
  /** How to take back one row change that no commit has written yet. */
  struct RowUndo {
    clio::run::u64 version_ = 0;  ///< the block version the change made
    std::string key_;             ///< the row's canonical name
    bool had_ = false;            ///< the row existed before
    InodeRow prev_;               ///< the row before (had_)
    clio::run::u64 mtime_ = 0;    ///< the block's mtime before
    bool seal_ = false;           ///< not a row: the block was sealed
  };
  /** Changes a failed commit took back: versions from_ to to_ (#1671). */
  struct FailedChanges {
    clio::run::u64 from_ = 0;
    clio::run::u64 to_ = 0;
    int rc_ = 0;           ///< what each of them reports
    bool unsure_ = false;  ///< they may be on disk (FsResp::unsure_)
  };
  struct TableBlockSlot {
    InodeTableBlock blk_;
    bool home_ = false;                ///< this container is the home
    /** Home: PeerLossStamp it was loaded under (StaleStandInBlockLocked). */
    clio::run::u64 peer_loss_ = 0;
    clio::run::u32 home_id_ = 0;       ///< the home (cached copies)
    // ---- home only (ns_mu_) ----
    /** Containers caching a copy -> their registration number (a failed
     *  push only drops a holder that has not re-registered since). */
    std::map<clio::run::u32, clio::run::u64> holders_;
    std::vector<TableDelta> unpushed_;   ///< changes not yet pushed
    clio::run::u64 durable_version_ = 0;  ///< written + pushed up to here
    /** What failed commits took back, oldest first: every operation whose
     *  change is in one of the ranges reports its error (#1588, #1671). */
    std::vector<FailedChanges> failed_;
    /** How to take back each change that is not written yet, oldest first.
     *  Readers do not get to see those (LookupRow, ServeBlockFetch). A
     *  change that must stay whatever its write does (the abort of a
     *  reservation, the restore of a leaving row) has no entry. */
    std::vector<RowUndo> undo_;
    /** No split before this time (steady ms): the last one failed. */
    clio::run::u64 split_retry_ms_ = 0;
    bool persist_dirty_ = false;       ///< durable image changed
    bool committing_ = false;          ///< a commit is writing/pushing
    bool splitting_ = false;           ///< a split is moving entries out
    /** Loaded from the blob: who caches it is unknown (the home restarted
     *  or moved), so the next commit pushes a snapshot to every container
     *  and registers those that answer. */
    bool holders_unknown_ = false;
    /** Home: when each holder's lease runs out (steady ms, see
     *  kCacheLeaseMs); a change is acknowledged only once every holder got
     *  it or its lease has run out. */
    std::map<clio::run::u32, clio::run::u64> holder_lease_ms_;
    /** Copy: served without asking the home until then (steady ms). */
    clio::run::u64 lease_until_ms_ = 0;
    /** Copy: read since its last renewal. Renewal skips copies nobody used
     *  for a lease period, so they expire and leave memory (a copy is a
     *  cache: the next use fetches it again). New copies start used. */
    bool used_since_renew_ = true;
    /** Home: steady ms of its last use (FindCachedBlock, a load). The
     *  memory budget evicts the least recently used clean blocks first. */
    clio::run::u64 last_use_ms_ = 0;
    /** Copy: the registration number the home gave this copy when it was
     *  last fetched or revalidated (the home's holders_ entry). A row
     *  mutation names it, so the home hands the change back in its reply
     *  only while this is still the copy it has registered. */
    clio::run::u64 reg_ = 0;
    /** Home: per holder, the changes it was handed in the reply to its own
     *  row mutation instead of being pushed (oldest first, contiguous, the
     *  newest is the last commit). Whether the reply arrived is unknown, so
     *  they ride along with the next push to that holder and with each
     *  later reply to it, until a push delivers them, the holder reports a
     *  version past them (FsReq::have_) or it fetches the block again. */
    std::map<clio::run::u32, std::vector<TableDelta>> owed_;
    /** Home: holders whose last fetch left out changes that were not written
     *  yet -> the newest version it left out. Until a commit reaches it they
     *  are pushed their own changes too: the replies to those are for the
     *  copy they had before that fetch (reg_). */
    std::map<clio::run::u32, clio::run::u64> behind_;
    /** Home: who the changes in unpushed_ came from (kBatchLocal,
     *  kBatchMixed or a requesting container + 1; see MergeBatchSource). */
    clio::run::u32 batch_from_ = kBatchLocal;
    /** Home: source of the row mutation running under ns_mu_ right now
     *  (what RecordChangeLocked charges its changes to); kBatchLocal
     *  outside one. */
    clio::run::u32 mutator_ = kBatchLocal;
    /** Home: the blob's next write must be a full image, because it has no
     *  log to append to (new, split, sealed, a failed write, or a blob that
     *  LoadHomeBlock found holding more than one frame). */
    bool blob_image_due_ = true;
    /** Home: bytes of delta frames appended to the blob since its image
     *  frame; the log is compacted once this would pass
     *  dir_log_compact_bytes_. */
    clio::run::u64 blob_log_bytes_ = 0;
    /** Home: delta frames appended since the image frame; the log is also
     *  compacted once this reaches kMaxBlockLogFrames. */
    clio::run::u32 blob_log_frames_ = 0;
    /** Home: the blob's length as this home last wrote or read it. An append
     *  must land there (BlockBlobWrite::expect_end_). */
    clio::run::u64 blob_end_ = 0;
  };
  std::mutex ns_mu_;  ///< guards blocks_, loading_, early_ and every slot
  std::unordered_map<TableBlockKey, std::shared_ptr<TableBlockSlot>, TableBlockKeyHash> blocks_;
  /** Home blocks whose last blob write failed (ns_mu_; FlushOwedBlocks). */
  std::unordered_set<TableBlockKey, TableBlockKeyHash> flush_owed_;
  clio::run::u64 flush_pause_ms_ = 0;  ///< not before this (steady ms; ns_mu_)
  /** IpcManager::HeldDeadSeq() when home blocks were last trusted. A change
   *  is a rejoin notice: a peer held this node dead and may have failed its
   *  homes over, so clean home blocks are dropped and reloaded. */
  std::atomic<clio::run::u64> seen_held_dead_seq_{0};
  /** Drop every clean home block (reload on next use); see above. */
  void DropHomeBlocksAfterFailover();
  /**
   * Drop every inode of this home that is not open and has nothing unstored.
   * @param kept receives how many stay
   * @return how many were dropped
   */
  size_t DropCleanInodes(size_t *kept);
  /** IpcManager::RejoinNoticeSeq() when it was last looked at. Used, like
   *  rejoin_recheck_, by the housekeeping task only (WatchMembership). */
  clio::run::u64 seen_rejoin_seq_ = 0;
  /** At the last notice some node still counted as dead here. */
  bool rejoin_recheck_ = false;
  /**
   * Reload this home's inodes after a peer had held this node dead, since it
   * may have changed them as a stand-in.
   * @param members_changed a node died or came back since the last call
   */
  void WatchRejoinNotices(bool members_changed);
  /** issue #1322: until this steady-ms deadline (set by a rejoin notice) a
   *  home that loads its own block also asks its stand-in for a newer copy.
   *  Outside it there is no stand-in to ask: on a full-cluster restart every
   *  node would wait on a neighbour that is itself still loading. */
  std::atomic<clio::run::u64> standin_until_ms_{0};
  /** Blocks being loaded here (a push that arrives meanwhile is kept),
   *  each with the step its loader is on -- named in a slow waiter's
   *  warning, so a load that never returns says where it is stuck. */
  std::unordered_map<TableBlockKey, const char *, TableBlockKeyHash> loading_;

  /**
   * Record which step the loader of `key` is on (static string).
   * @param key the block being loaded
   * @param stage what the loader is waiting on
   */
  void SetLoadStage(const TableBlockKey &key, const char *stage) {
    std::lock_guard<std::mutex> g(ns_mu_);
    auto it = loading_.find(key);
    if (it != loading_.end()) it->second = stage;
  }
  /** Pushes that arrived while their block was loading. */
  std::unordered_map<TableBlockKey, std::vector<TableDelta>, TableBlockKeyHash> early_;

  // ---- directory-block persistence (fs_block_persist.cc) ----
  /** Set once Create has started this container: home block writes wait
   *  for it, as must anything a peer asks before Create. */
  std::atomic<bool> dir_ready_{false};
  /** issue #1322: image + time of a block this container served as stand-in
   *  home, kept after the real home returns so it can fetch the newest copy. */
  std::unordered_map<TableBlockKey, std::pair<std::string, clio::run::u64>,
                     TableBlockKeyHash> handback_;

  // ---- leases that outlive a home copy ----
  /** Steady ms each container's lease ends. */
  using LeaseMap = std::map<clio::run::u32, clio::run::u64>;
  /** Leases of dropped copies, by block or inode. */
  template <typename KeyT, typename HashT = std::hash<KeyT>>
  struct LeftLeases {
    std::unordered_map<KeyT, LeaseMap, HashT> map_;
    /** Entries whose leases have ended are removed at this size. */
    size_t sweep_at_ = kLeftLeasesMinSweep;
  };
  static constexpr size_t kLeftLeasesMinSweep = 1024;
  /** Leases on home blocks dropped here to be loaded again (ns_mu_): their
   *  holders still trust their copies, so the next load must tell them. */
  LeftLeases<TableBlockKey, TableBlockKeyHash> left_block_leases_;
  /** The same for inodes (meta_mu_). */
  LeftLeases<clio::run::u64> left_inode_leases_;
  /**
   * Remember the running leases of a home copy that is being dropped. A
   * failover drops all of them under one lock, so entries that have ended are
   * looked for only when the map has doubled since the last time.
   * @param left left_block_leases_ or left_inode_leases_ (its lock held)
   * @param key the block or inode
   * @param leases the copy's leases
   */
  template <typename KeyT, typename HashT>
  static void KeepLeases(LeftLeases<KeyT, HashT> *left, const KeyT &key,
                         const LeaseMap &leases) {
    const clio::run::u64 now = SteadyMs();
    if (AllEnded(leases, now)) return;
    auto &map = left->map_;
    if (map.size() >= left->sweep_at_) {
      for (auto it = map.begin(); it != map.end();) {
        it = AllEnded(it->second, now) ? map.erase(it) : std::next(it);
      }
      left->sweep_at_ = std::max(kLeftLeasesMinSweep, 2 * map.size());
    }
    LeaseMap &kept = map[key];
    for (const auto &kv : leases) {
      kept[kv.first] = std::max(kept[kv.first], kv.second);
    }
  }
  /**
   * Hand the leases KeepLeases remembered to the copy loaded instead.
   * @param left as for KeepLeases
   * @param key the block or inode
   * @param leases the new copy's leases
   */
  template <typename KeyT, typename HashT>
  static void TakeLeases(LeftLeases<KeyT, HashT> *left, const KeyT &key,
                         LeaseMap *leases) {
    auto it = left->map_.find(key);
    if (it == left->map_.end()) return;
    for (const auto &kv : it->second) {
      (*leases)[kv.first] = std::max((*leases)[kv.first], kv.second);
    }
    left->map_.erase(it);
  }
  /** @return whether every lease in the map has run out
   *  @param leases the leases
   *  @param now steady ms */
  static bool AllEnded(const LeaseMap &leases, clio::run::u64 now) {
    return std::all_of(leases.begin(), leases.end(),
                       [now](const auto &kv) { return kv.second <= now; });
  }

  // ---- bounded home cache (fs_home_cache.cc) ----
  /**
   * What a home remembers of an item it evicted. Every evicted item was
   * clean (its blob or record holds all of it) and held by no live lease,
   * so reloading it in the same membership epoch is an ordinary load: no
   * incarnation jump, no resync of unknown holders, no stand-in fetch.
   */
  struct EvictMark {
    clio::run::u64 version_ = 0;  ///< block version / inode push_seq_
    clio::run::u64 epoch_ = 0;    ///< membership epoch at eviction
    /** Reload may skip the restart steps (false: the item's holders were
     *  unknown when evicted). */
    bool ordinary_ = false;
  };
  /** Home blocks evicted and not loaded since (ns_mu_). */
  std::unordered_map<TableBlockKey, EvictMark, TableBlockKeyHash>
      evicted_blocks_;
  /** Home inodes evicted and not loaded since, when a reload needs the mark
   *  (multi-node, or an SHM mirror key to restore) (meta_mu_). */
  std::unordered_map<clio::run::u64, EvictMark> evicted_inodes_;
  /** Steady ms of the last eviction sweep. */
  std::atomic<clio::run::u64> evict_sweep_ms_{0};
  /** Estimated bytes of home items at the last sweep. */
  std::atomic<clio::run::u64> home_cache_bytes_{0};
  /** Items evicted since start (blocks, inodes) and last logged totals. */
  std::atomic<clio::run::u64> evicted_block_total_{0};
  std::atomic<clio::run::u64> evicted_inode_total_{0};
  clio::run::u64 evict_logged_ms_ = 0;
  /** Sweep period (ms): eviction runs at most this often. */
  static constexpr clio::run::u64 kEvictSweepMs = 1000;
  /** An item used this recently (ms) is never evicted: a caller may be
   *  between loading it and looking it up again. */
  static constexpr clio::run::u64 kEvictIdleMs = 5000;
  /** One candidate for eviction. */
  struct EvictCand {
    clio::run::u64 last_use_ms_ = 0;
    clio::run::u64 bytes_ = 0;
    bool inode_ = false;
    TableBlockKey key_;
    clio::run::u64 id_ = 0;
  };
  /**
   * The home cache's byte budget: CLIO_HASH_FS_CACHE_MB (default 256; 0
   * evicts every clean, idle item).
   * @return bytes
   */
  static clio::run::u64 HomeCacheBudget();
  /**
   * Estimated memory of a home block.
   * @param s the block
   * @return bytes
   */
  static clio::run::u64 BlockBytes(const TableBlockSlot &s);
  /**
   * Estimated memory of a home inode.
   * @param fi the inode
   * @return bytes
   */
  static clio::run::u64 InodeBytes(const InodeState &fi);
  /**
   * Whether a home block may leave memory (ns_mu_ held): clean (its blob
   * holds every change), idle, referenced only by blocks_, no live lease,
   * nothing owed or in flight.
   * @param key the block
   * @param sp its slot
   * @param now steady ms
   * @param why receives the reason it is kept (a static string), if given
   * @return true when evictable
   */
  bool EvictableBlockLocked(const TableBlockKey &key,
                            const std::shared_ptr<TableBlockSlot> &sp,
                            clio::run::u64 now, const char **why = nullptr);
  /**
   * Whether a home inode may leave memory (meta_mu_ held): its record is
   * current, it is idle, unopened, referenced only by inodes_, and no
   * holder's lease is live.
   * @param id packed inode id
   * @param sp its state
   * @param now steady ms
   * @param busy ids with an xattr change or append range in flight
   * @param why receives the reason it is kept (a static string), if given
   * @return true when evictable
   */
  bool EvictableInodeLocked(clio::run::u64 id,
                            const std::shared_ptr<InodeState> &sp,
                            clio::run::u64 now,
                            const std::unordered_set<clio::run::u64> &busy,
                            const char **why = nullptr);
  /**
   * Whether every holder's lease has run out (a holder with no recorded
   * lease counts as live).
   * @param holders registered holders
   * @param leases their lease deadlines (steady ms)
   * @param now steady ms
   * @return true when none is live
   */
  static bool NoLiveLease(
      const std::map<clio::run::u32, clio::run::u64> &holders,
      const std::map<clio::run::u32, clio::run::u64> &leases,
      clio::run::u64 now);
  /**
   * Periodic (kTableBgImage tick, at most every kEvictSweepMs): when home
   * items exceed the budget, evict the least recently used evictable ones
   * down to 90% of it, and prune expired hand-back images.
   */
  void EvictHomeItems();
  /**
   * Add every home block's estimated bytes to the total and collect the
   * evictable ones (takes ns_mu_).
   * @param now steady ms
   * @param cands receives candidates
   * @param kept counts the items kept, by reason
   * @return estimated bytes of home blocks
   */
  clio::run::u64 CollectBlockCands(clio::run::u64 now,
                                   std::vector<EvictCand> *cands,
                                   std::map<std::string, size_t> *kept);
  /**
   * Inode counterpart of CollectBlockCands (takes meta_mu_).
   * @param now steady ms
   * @param busy ids with an xattr change or append range in flight
   * @param cands receives candidates
   * @param kept counts the items kept, by reason
   * @return estimated bytes of home inodes
   */
  clio::run::u64 CollectInodeCands(
      clio::run::u64 now, const std::unordered_set<clio::run::u64> &busy,
      std::vector<EvictCand> *cands, std::map<std::string, size_t> *kept);
  /**
   * Ids with an xattr change or append range in flight (takes xattr_mu_
   * and append_mu_, one at a time).
   * @return the ids
   */
  std::unordered_set<clio::run::u64> BusyInodeIds();
  /**
   * Evict the given blocks that are still evictable (takes ns_mu_).
   * @param keys blocks chosen by the sweep
   * @param now steady ms
   * @return how many left memory
   */
  size_t EvictBlocks(const std::vector<TableBlockKey> &keys,
                     clio::run::u64 now);
  /**
   * Evict the given inodes that are still evictable (takes meta_mu_).
   * @param ids inodes chosen by the sweep
   * @param now steady ms
   * @param busy ids with an xattr change or append range in flight
   * @return how many left memory
   */
  size_t EvictInodes(const std::vector<clio::run::u64> &ids,
                     clio::run::u64 now,
                     const std::unordered_set<clio::run::u64> &busy);
  /**
   * Whether a home block being loaded was evicted cleanly in this
   * membership epoch at exactly this version (ns_mu_ taken): then the load
   * is ordinary, with no restart steps.
   * @param key the block
   * @param version the version the load read
   * @param marked set to whether any eviction mark exists
   * @return true for an ordinary reload
   */
  bool OrdinaryBlockReload(const TableBlockKey &key, clio::run::u64 version,
                           bool *marked);
  /**
   * Whether a home inode about to load was evicted cleanly in this
   * membership epoch (meta_mu_ taken).
   * @param id packed inode id
   * @return true for an ordinary reload (skip the stand-in fetch)
   */
  bool OrdinaryInodeReload(clio::run::u64 id);
  /**
   * Apply and drop an inode's eviction mark as it is installed (meta_mu_
   * held): restore its mirror key, and on an ordinary reload clear
   * holders_unknown_ and keep push_seq_ from going backwards.
   * @param id packed inode id
   * @param fi the loaded state
   */
  void ApplyInodeMarkLocked(clio::run::u64 id, InodeState *fi);
  /** Forget that evicted items may reload without the restart steps (a
   *  rejoin notice: a stand-in may have changed them). */
  void DistrustEvictMarks();

  // ---- inode attribute cache (inodes homed elsewhere) ----
  /** A cached stat of an inode homed on another container. */
  struct InodeCacheEnt {
    FsAttr attr_;
    std::string symlink_;
    clio::run::u32 home_ = 0;  ///< the home that registered this copy
    clio::run::u64 lease_until_ms_ = 0;  ///< served without asking until
    clio::run::u64 seq_ = 0;  ///< the home's push_seq_ this copy reflects
    /** Read since its last renewal (see TableBlockSlot). */
    bool used_since_renew_ = true;
  };
  std::mutex icache_mu_;  ///< guards icache_ and iloading_
  std::unordered_map<clio::run::u64, InodeCacheEnt> icache_;
  /** Inodes being fetched here, with the newest push that arrived meanwhile
   *  (home_ == ~0u when none did). */
  std::unordered_map<clio::run::u64, InodeCacheEnt> iloading_;
  /** Copies dropped at lease end while still in use (see RefetchLostCopy;
   *  guarded by icache_mu_). */
  std::unordered_set<clio::run::u64> copy_lapsed_;

  // ---- system records ----
  bool is_restart_ = false;           ///< set by Restart() before Create
  clio::run::u32 next_minor_ = 1;     ///< next id minor (guarded by meta_mu_)
  clio::run::u32 minted_hi_ = 0;      ///< durably reserved up to (meta_mu_)
  bool reserving_ = false;            ///< a reservation write is in flight
  std::mutex sys_mu_;                 ///< guards sys_tag_id_, xattr_tag_id_
  /** The earlier id reservation was read (or there is none): ids may be
   *  minted. Until then every mint is refused. */
  std::atomic<bool> ids_loaded_{false};
  /** This node's log answered for every system record in it, be it with
   *  "none". Until then nothing is looked up by name. */
  std::atomic<bool> local_read_{false};
  /** This node's log had an id reservation when it was read. */
  std::atomic<bool> local_ids_found_{false};
  /** This node lost its store once (CheckEmptied); kept in its log. */
  std::atomic<bool> came_back_empty_{false};
  /** This node's log had a volume version when it was read. */
  std::atomic<bool> own_version_found_{false};
  /** Another node had a volume version when it was asked. */
  std::atomic<bool> peers_know_volume_{false};
  /** Every other node answered the last time they were asked. */
  std::atomic<bool> peers_answered_{false};
  std::atomic<clio::run::u64> elsewhere_logged_ms_{0};
  std::atomic<clio::run::u64> unsure_logged_ms_{0};  ///< see NoteUnsure
  /** Whose version KeepPeerVersion stored (periodic task and Create only,
   *  never both at a time). */
  std::set<clio::run::u32> kept_versions_;
  /** What came out when the nodes were asked for a directory's table. */
  struct AskedTable {
    bool busy_ = false;             ///< someone is asking
    int rc_ = 0;                    ///< the last refusal
    clio::run::u64 again_ms_ = 0;   ///< not asked before (steady ms)
  };
  std::mutex ask_mu_;               ///< guards asked_
  std::unordered_map<clio::run::u64, AskedTable> asked_;
  std::atomic<clio::run::u32> made_empty_{0};  ///< see NoteMadeEmpty
  bool root_table_made_ = false;  ///< nothing left to do for MakeRootTable
  /** Differs between two starts of this container (ServeTrust). */
  clio::run::u64 start_token_ = 0;
  std::atomic<bool> orphans_loaded_{false};  ///< the orphan list was read
  /** The volume's version is known and this build may serve it. */
  std::atomic<bool> volume_ok_{false};
  std::atomic<bool> volume_refused_{false};  ///< it may not
  std::atomic<bool> create_done_{false};     ///< Create returned
  bool start_finished_ = false;       ///< FinishStart ran (Create, StepVolume)
  /** When to ask the others for their version next (SteadyMs). */
  clio::run::u64 peers_ask_ms_ = 0;
  std::atomic<clio::run::u64> volume_refusals_{0};   ///< operations refused
  std::atomic<clio::run::u64> volume_logged_ms_{0};  ///< last one logged
  /** The tag's id was compared with what the name's owner says. */
  std::atomic<bool> sys_checked_{false};
  std::atomic<bool> xattr_checked_{false};
  std::atomic<bool> sys_resolving_{false};   ///< a ResolveSysTags runs
  std::atomic<clio::run::u64> sys_retry_ms_{0};   ///< not before (SteadyMs)
  std::atomic<clio::run::u64> sys_failures_{0};   ///< lookups failed so far
  std::atomic<clio::run::u64> sys_logged_ms_{0};  ///< last failure logged
  std::atomic<clio::run::u64> id_refusals_{0};    ///< mints refused so far
  std::atomic<clio::run::u64> id_refusal_logged_ms_{0};
  clio::run::u32 num_containers_ = 0; ///< pool size, fetched lazily

  // ---- deferred data purge (unlinked files' pages + xattrs) ----
  struct PurgeItem {
    clio::cte::core::TagId id_;
    bool data_ = false;
    bool xattr_ = false;
    /** Logical size at drop time (the stream's size); valid only when
     *  extent_known_ is set. */
    clio::run::u64 size_ = 0;
    /** True when size_ is authoritative, so the page extent is [0, size_)
     *  and the purge can go to the owning containers only. False means
     *  "unknown": the purge goes to every container. */
    bool extent_known_ = false;
    /** This container stands in for the file's home. A handle opened there
     *  may still be in use: the pages' owners keep a mark (kTagGoneKey), so
     *  that they are not read as holes (#1766). */
    bool mark_ = false;
    clio::run::u64 birth_ = 0;  ///< mark_: the file's Inode::birth_
    /** The removed names (InodeState::gone_names_): the purge runs only
     *  once their removal is known to be durable (#1657). */
    std::vector<GoneName> names_;
    /** SteadyMs() at which the names were last known to be removed: their
     *  earliest removal, then when a probe confirmed it. */
    clio::run::u64 checked_ms_ = 0;
    /** Never purge on checked_ms_ alone: probe the names first. Set for an
     *  orphan recovered after a restart. */
    bool confirm_ = false;
    /** Unlinked while open: its record says so, and a restart must find it
     *  in the orphan record until it is purged. */
    bool orphan_ = false;
  };
  std::mutex purge_mu_;
  std::vector<PurgeItem> purge_pending_;
  /** Items whose names a node loss or a restart may have brought back: each
   *  is probed before it is purged (HeldPurgeTick; purge_mu_). They are
   *  listed in the orphan record, so a restart does not forget them. */
  std::vector<PurgeItem> purge_held_;
  /** Held items being probed right now, still part of the record. */
  std::vector<PurgeItem> purge_checking_;
  PurgeBackoff purge_retry_;  ///< after failed commits (PurgeDrain only)
  PurgeBackoff held_retry_;   ///< after a fruitless pass (HeldPurgeTick only)
  /** Failed writes of directory blocks that a commit round has seen: the
   *  next one asks for others, and an fsync still hears of these
   *  (purge_mu_). */
  std::vector<clio::run::u64> purge_known_failures_;
  size_t held_report_ = kHeldPurgeReport;  ///< next size to log (purge_mu_)
  bool purge_started_ = false;
  bool orphans_dirty_ = false;  ///< orphan record must be rewritten (purge_mu_)
  // Serializes xattr read-modify-write per inode (ids in flight).
  std::mutex xattr_mu_;
  std::unordered_set<clio::run::u64> xattr_busy_;

  // ---- ownership + transport (fs_namespace.cc) ----
  /** @return number of containers in this pool (== nodes). */
  clio::run::u32 NumContainers();
  /**
   * An inode's home container, before failover (its id's home bits, else
   * its hash).
   * @param packed inode id
   * @return the home container id
   */
  clio::run::u32 InodeHome(clio::run::u64 packed);
  /** @return container that is home for inode `packed`. */
  clio::run::u32 InodeOwner(clio::run::u64 packed);

  /**
   * kInsCreateOpen at the inode's home, the name just inserted: register the
   * creator (req.b_ = its container + 1) as a holder of the new inode, as a
   * caching stat would, and return the inode's attributes and push sequence
   * in \a opened, so the creator caches the inode without fetching it.
   * @param req the combined create request
   * @param opened the create-open response; reg_ = push_seq_ + 1 when
   *        registered, 0 otherwise
   */
  void RegisterCreatorCopy(const FsReq &req, FsResp *opened);

  /**
   * A change timestamp that never moves an inode's time backwards: the
   * wall clock, or just past the previous stamp when that is later. A
   * stamp may come from another node's clock (a write's mtime is the
   * writer's), so under clock skew the home's own clock can read behind it,
   * and a chmod after a write reported an earlier ctime.
   * @param prev the inode's current time (ctime or mtime)
   * @param now this node's wall clock
   * @return the time to store
   */
  static clio::run::u64 LaterStamp(clio::run::u64 prev, clio::run::u64 now) {
    return now > prev ? now : prev + 1;
  }

  /**
   * Before a combined create: mark \a packed as being fetched (iloading_),
   * so a push that reaches this node before the reply is kept, as for a
   * stat's fetch.
   * @param packed the new inode
   * @return whether the mark was placed (false: a fetch is already pending)
   */
  bool BeginCreatorCopy(clio::run::u64 packed);

  /**
   * After a combined create: install the creator's copy of the new inode
   * from the home's reply (RegisterCreatorCopy), or just clear the mark.
   * @param packed the new inode
   * @param opened the decoded create-open response, or nullptr on failure
   * @param asked_ms SteadyMs() when the create was sent (the lease start)
   */
  void EndCreatorCopy(clio::run::u64 packed, const FsResp *opened,
                      clio::run::u64 asked_ms);
  /**
   * Run ShardOp `op` on container `target`: inline when it is this
   * container, otherwise as a task sent to it.
   * @param target owner container
   * @param op FsShardOp code
   * @param req request
   * @param resp filled with the response (rc_ = EIO when unreachable)
   * @param node_lost if non-null, set true when the call failed because the
   *        target's node was lost with it in flight (the caller may resolve
   *        the target again: failover names the stand-in once it is dead)
   * @param not_owner if non-null, set true when the target does not own the
   *        inode in its own view: nothing was done (node_lost is set too)
   */
  clio::run::TaskResume CallShard(clio::run::u32 target, clio::run::u32 op,
                                  const FsReq &req, FsResp &resp,
                                  bool *node_lost = nullptr,
                                  bool *not_owner = nullptr);
  /** How long to ask again while nodes disagree about who a home is, and how
   *  often. They agree once each has noticed, by its own probe, that a node
   *  died or came back. Counted from the first "not me", so the wait for a
   *  slow home does not use it up. */
  static constexpr clio::run::u64 kHomeMovedWaitMs = 30000;
  static constexpr double kHomeMovedPollUs = 20000.0;
  static constexpr clio::run::u64 kHomeMovedLogMs = 500;  ///< log if longer
  /** One operation's search for a home that moved. Logs a long one when it
   *  ends. */
  struct HomeMovedWait {
    /**
     * Called for every "not me".
     * @param what "inode" or "directory", for the log
     * @param id its packed id
     * @return whether to ask again
     */
    bool AskAgain(const char *what, clio::run::u64 id);
    HomeMovedWait() = default;
    HomeMovedWait(const HomeMovedWait &) = delete;
    HomeMovedWait &operator=(const HomeMovedWait &) = delete;
    ~HomeMovedWait();
    clio::run::u64 since_ms_ = 0;  ///< first "not me" (steady ms; 0: none)
    const char *what_ = "";
    clio::run::u64 id_ = 0;
  };
  /**
   * CallShard on the owner of inode req.id_. While nodes disagree about who
   * that is (nothing was done), it asks again, for a limited time.
   * @param op FsShardOp code
   * @param req request
   * @param resp filled with the response (EIO when it stays undecided)
   */
  clio::run::TaskResume CallInodeOwner(clio::run::u32 op, const FsReq &req,
                                       FsResp &resp);
  /**
   * Send ShardOp `op` to container `target` without waiting (fan-out).
   * @param target container (may be this one)
   * @param op FsShardOp code
   * @param req request
   * @return the task's future
   */
  clio::run::Future<ShardOpTask> SendShard(clio::run::u32 target,
                                           clio::run::u32 op, const FsReq &req);
  /**
   * Decode the response of a completed SendShard.
   * @param f completed future
   * @param resp receives the response (rc_ = EIO when it failed)
   * @return false if the target was unreachable or answered garbage
   */
  static bool ReadShardResp(clio::run::Future<ShardOpTask> &f, FsResp *resp);
  /**
   * Whether two attribute sets are identical (every field a stat reports).
   * @param a one set
   * @param b the other
   * @return true when equal
   */
  static bool SameAttr(const FsAttr &a, const FsAttr &b);

  /** Renewal period of cached copies (us, kShardRenewTick). */
  static constexpr double kRenewPeriodUs = 2000000.0;
  /** Copies expiring within this many ms are renewed by a tick. */
  static constexpr clio::run::u64 kRenewAheadMs = 5000;

  /**
   * Periodic (kShardRenewTick): renew the leases of this node's cached
   * copies (directory blocks and inodes homed elsewhere) that expire soon,
   * one kShardRenew per home. A home renews a copy only while the copy is
   * current: its version is the home's own and this node is still
   * registered. A change records its push targets with their leases in the
   * same critical section as its version bump, so a renewal either precedes
   * the change (and the change waits for the renewed lease) or sees the
   * new version and renews nothing. A renewed copy is served for
   * kCacheLeaseMs from when the renewal was SENT, which ends before the
   * home's renewed registration does.
   */
  clio::run::TaskResume RenewCopies();

  /**
   * kShardRenew at a home: renew \a req.a_'s registrations for the listed
   * copies that are current (see RenewCopies).
   * @param req a_ = the holder container; str_ = the encoded copies
   * @param resp str_ = one byte per copy, 1 when renewed
   */
  void ServeRenew(const FsReq &req, FsResp &resp);

  /** The current renewal round's start (steady ms, RenewCopies). */
  clio::run::u64 renew_tick_ms_ = 0;

  /**
   * RenewCopies, inodes: drop copies that expired unrenewed (invalidating
   * their clients' entries) and list the copies due for renewal by home.
   * @param now the round's start (steady ms)
   * @param by_home receives the copies to renew, per home
   */
  void CollectInodeRenewals(
      clio::run::u64 now,
      std::map<clio::run::u32, std::vector<RenewItem>> *by_home);

  /**
   * RenewCopies, directory blocks: as CollectInodeRenewals.
   * @param now the round's start (steady ms)
   * @param by_home receives the copies to renew, per home
   */
  void CollectBlockRenewals(
      clio::run::u64 now,
      std::map<clio::run::u32, std::vector<RenewItem>> *by_home);

  /** How long a renewal round waits for the homes' answers (ms). */
  static constexpr clio::run::u64 kRenewWaitMs = 1000;

  /**
   * Apply one home's answer to a renewal round: extend the renewed copies'
   * leases to \a sent_ms + kCacheLeaseMs.
   * @param home the home asked
   * @param items the copies named
   * @param resp its answer (rc_ != 0: nothing renewed)
   * @param sent_ms when the round was sent
   */
  void ApplyRenewReply(clio::run::u32 home, const std::vector<RenewItem> &items,
                       const FsResp &resp, clio::run::u64 sent_ms);

  /** Membership epoch last acted on (WatchMembership). */
  clio::run::u64 seen_member_epoch_ = 0;
  /** Whether this node can't reach most of the others (InMinority). */
  clio::cte::core::MinorityFlag cut_off_;
  bool was_cut_off_ = false;  ///< cut_off_ at the last WatchMembership

  /**
   * Runs every 100 ms (kTableBgImage tick): on a membership change, bump
   * the global generation and withdraw the renewal bound, so no client entry
   * outlives a move of the homes it was fetched from.
   */
  void WatchMembership();
  /**
   * Have this node probe a container's node soon: a peer sent work here
   * that, in this node's view, that container serves (the peer holds it
   * dead). Without this a stand-in that never heard from the home since it
   * started would not look, and answer kFsRedirect while the home is down.
   * @param home the container this node still sees as the home
   */
  void SuspectHome(clio::run::u32 home);

  /**
   * A change to directory (or inode) `dir`'s attributes is applied here:
   * revoke the daemons' attribute leases on it (call after the in-memory
   * change, before the ack).
   * @param dir packed id
   */
  void BumpDirGen(clio::run::u64 dir) {
    if (leases_live_.load(std::memory_order_acquire)) RevokeAttrLeases(dir);
  }
  /**
   * The attributes of inode `a.id_` changed here to `a`, or grew past them:
   * as BumpDirGen, but when `a` is a file without extended attributes the
   * daemons keep that answer (kRevokeStat).
   * @param packed the inode
   * @param a its attributes after the change
   */
  void BumpInodeStat(clio::run::u64 packed, const FsAttr &a) {
    if (!leases_live_.load(std::memory_order_acquire)) return;
    if (a.type_ == kFsTypeFile && a.has_xattr_ == 0) {
      RevokeStatLeases(packed);
    } else {
      RevokeAttrLeases(packed);
    }
  }
  /**
   * The entries of directory `dir` changed here (a create, unlink, rename,
   * split): its mtime and size moved. With several containers the daemons'
   * attribute leases on it are revoked WITHOUT revoke-before-ack: another
   * node may report the directory's old mtime and size until the revoke
   * lands, at most one lease (kMaxDaemonLeaseMs). Names and listings stay
   * exact (BumpRowGen's per-name revokes are still waited for, and listings
   * are not cached on several nodes). A change to the directory's own
   * attributes (chmod, chown, utimes) goes through BumpDirGen and waits.
   * One container keeps the wait: its kernel caches the listing itself.
   * @param dir packed directory id
   */
  void BumpDirEntriesChanged(clio::run::u64 dir) {
    if (leases_live_.load(std::memory_order_acquire)) {
      RevokeAttrLeases(dir, NumContainers() <= 1);
    }
  }
  /**
   * A name of `dir` changed (created, removed, replaced, respelled): revoke
   * the daemons' entry leases on that name, positive or negative.
   * @param dir packed directory id
   * @param key canonical name
   */
  void BumpRowGen(clio::run::u64 dir, const std::string &key) {
    if (leases_live_.load(std::memory_order_acquire)) {
      RevokeEntryLeases(dir, key);
    }
  }
  /** Revoke every daemon lease: a directory was removed or renamed away
   *  (every path through it changes), a cached copy was dropped, a rejoin
   *  notice. Creating a name never needs it (per-name revokes). */
  void BumpDirGenGlobal() {
    if (leases_live_.load(std::memory_order_acquire)) RevokeAllLeases();
  }
  /**
   * What daemons cache of one directory may go stale: this node's copy of
   * it was dropped (no more pushes reach it), or it was removed. Revokes
   * the daemons' entry and attribute leases on that directory only.
   * @param dir packed directory id
   */
  void BumpDirGone(clio::run::u64 dir) {
    if (leases_live_.load(std::memory_order_acquire)) RevokeDirLeases(dir);
  }

  // ---- daemon leases (fs_lease.h; filesystem/hash.md §8.2) ----
  /**
   * The attribute lease a GetattrTask asked for (lease_daemon_ /
   * lease_flags_), granted here at the daemon's container as a LeaseTask
   * would, before the inode is read, so a change after the read revokes it.
   * @param task the getattr (attr_ms_ receives the grant)
   * @param id the inode
   */
  void GrantGetattrLease(GetattrTask *task, clio::run::u64 id);
  /**
   * The name lease a GetattrTask asked for (kGetattrLeaseName), granted
   * before the name is read, so a change to it after the read revokes it.
   * Sets the task's name_ms_ and grant_seq_.
   * @param task the getattr
   */
  void GrantGetattrNameLease(GetattrTask *task);
  /**
   * Grant a name lease (lease_mu_ held).
   * @param daemon the daemon
   * @param dir the directory's packed id
   * @param name the name as spelled (canonicalized here)
   * @param ms the length asked for (clamped to kMaxDaemonLeaseMs)
   * @param now steady ms
   * @return the lease granted in ms
   */
  clio::run::u32 GrantNameLeaseLocked(clio::run::u64 daemon,
                                      clio::run::u64 dir,
                                      const std::string &name,
                                      clio::run::u32 ms, clio::run::u64 now);
  /**
   * After a change made for a daemon (a create or unlink it asked for),
   * grant it the leases on what it changed (fs_lease.h LeaseGrants): the
   * name's, the parent's attributes' and, for a file, the file's attributes'.
   * Call after the change and its revokes are queued, and read what the
   * leases cover only after this returns.
   * @param daemon the daemon
   * @param ms the lease length asked for
   * @param dir the parent's packed id
   * @param leaf the name changed
   * @param file the named file's packed id (0: none, e.g. an unlink)
   * @param out receives seq_ and the *_ms_ grants
   */
  void GrantChangeLeases(clio::run::u64 daemon, clio::run::u32 ms,
                         clio::run::u64 dir, const std::string &leaf,
                         clio::run::u64 file, LeaseGrants *out);
  /**
   * Fill a change's LeaseGrants for its daemon: grant (GrantChangeLeases),
   * then read the parent's attributes and, for a file, the file's. The name
   * is granted only with a file (not to an unlink), and withdrawn (name_ms_
   * 0) unless this container's lookup of it already finds `file`, since
   * later opens and stats by path are answered from that lookup.
   * @param daemon the daemon (0: no grants, nothing done)
   * @param ms the lease length asked for
   * @param dir the parent's packed id
   * @param leaf the name changed
   * @param file the named file's packed id (0: none)
   * @param out receives the grants and the parent's attributes
   * @param file_attr receives the file's attributes when `file` != 0
   *        (rc_ != 0 or attr_.id_ == 0: unknown)
   */
  clio::run::TaskResume FillChangeLeases(clio::run::u64 daemon,
                                         clio::run::u32 ms,
                                         clio::run::u64 dir, std::string leaf,
                                         clio::run::u64 file,
                                         LeaseGrants &out, FsResp &file_attr);
  /**
   * Handler of kLease: grant, extend or release a daemon's leases.
   * @param task the request (granted_ms_ out)
   */
  clio::run::TaskResume Lease(clio::run::shared_ptr<LeaseTask> &task);
  /**
   * Handler of kLeasePoll: take the daemon's acks, then complete with the
   * revokes queued for it, or empty after its wait.
   * @param task the request (batch_ out)
   */
  clio::run::TaskResume LeasePoll(clio::run::shared_ptr<LeasePollTask> &task);
  /**
   * The newest revoke's sequence number: a task compares it before and
   * after it runs to learn whether it queued (or saw queued) revokes.
   * @return the counter
   */
  clio::run::u64 RevokeMark() const {
    return revoke_seq_.load(std::memory_order_acquire);
  }
  /**
   * Revoke-before-ack: wait until each of `seqs` (the revokes one task's
   * changes queued) was acked by its daemon, or the lease it revokes ran
   * out. Only the task's own revokes: waiting for revokes other tasks queued
   * meanwhile closed a cycle -- a daemon's next change in a directory holds
   * the directory's kernel lock while it waited for the previous change's
   * revoke, whose kernel invalidation waits for that lock.
   * A daemon whose own request the task serves is not waited for (see
   * DaemonLeases::pid_): its kernel applies the change from our reply.
   * @param seqs the revokes' sequence numbers (TakeTaskRevokes)
   * @param pid the task's TaskId pid_ (the process it came from)
   * @param node the task's TaskId node_id_
   */
  clio::run::TaskResume AwaitRevokes(std::vector<clio::run::u64> seqs,
                                     clio::run::u32 pid, clio::run::u32 node);
  /**
   * Take the revokes the given task queued (and forget them).
   * @param task the task (GetCurrentTask() while it queued them)
   * @return their sequence numbers, ascending
   */
  std::vector<clio::run::u64> TakeTaskRevokes(const clio::run::Task *task);
  /**
   * Whether a task's completion waits for the lease revokes queued while it
   * ran (revoke-before-ack). Only changes do: a read (getattr, a lookup's
   * stat, a fetch, a periodic sweep) acknowledges nothing, and making it
   * wait closes a cycle -- a daemon's lookup holds the directory's kernel
   * lock, its revoke ack waits for the kernel invalidation, which waits for
   * that lock, which waits for the lookup.
   * @param method the task's method
   * @param task the task (its shard op code for kShardOp)
   * @return true to wait
   */
  bool AcksAfterRevokes(clio::run::u32 method,
                        clio::run::shared_ptr<clio::run::Task> &task);
  /**
   * An inode's (or directory's) attributes changed here: revoke every
   * daemon's attribute lease on it (callable under ns_mu_ / icache_mu_).
   * @param id inode id
   * @param owe false: the change does not wait for the acks (see
   *        BumpDirEntriesChanged)
   */
  void RevokeAttrLeases(clio::run::u64 id, bool owe = true);
  /**
   * A file without extended attributes changed here: revoke every daemon's
   * attribute lease on it, except for the answer that it has none
   * (kRevokeStat). The lease then covers only that answer (xattr_leases_)
   * until the daemon takes another. Callable where RevokeAttrLeases is.
   * @param id inode id
   */
  void RevokeStatLeases(clio::run::u64 id);
  /**
   * Record a daemon's attribute lease (lease_mu_ held).
   * @param id inode id
   * @param daemon the holder
   * @param until lease end (steady ms)
   */
  void GrantAttrLeaseLocked(clio::run::u64 id, clio::run::u64 daemon,
                            clio::run::u64 until);
  /**
   * The current task also waits for every attribute revoke of `id` queued
   * earlier without a wait and not yet acked (lease_mu_ held).
   * @param id inode id
   */
  void OwePendingAttrRevokesLocked(clio::run::u64 id);
  /**
   * A name in a directory changed here: tell every daemon holding the
   * directory's entry lease (the lease stays).
   * @param dir directory id
   * @param key canonical name
   */
  void RevokeEntryLeases(clio::run::u64 dir, const std::string &key);
  /** A copy this node cached was dropped or may lack a change: revoke every
   *  lease of every daemon. */
  void RevokeAllLeases();
  /** As RevokeAllLeases, but for every daemon, with or without a lease, and
   *  its kernel also drops the pages of files that are open. */
  void RevokeAllPages();
  /**
   * Revoke every daemon's entry and attribute leases on one directory
   * (kRevokeDir; see BumpDirGone).
   * @param dir directory id
   */
  void RevokeDirLeases(clio::run::u64 dir);
  /**
   * Lower a lease accumulator to a cached block copy's lease.
   * @param slot the block used
   * @param lease the accumulator (may be null)
   */
  static void LowerLease(const TableBlockSlot &slot, clio::run::u64 *lease) {
    if (lease != nullptr && !slot.home_) {
      *lease = std::min(*lease, slot.lease_until_ms_);
    }
  }
  /**
   * The container a table block hashes to, before failover.
   * @param dir directory id
   * @param k block index
   * @return the container id (0 on one container)
   */
  clio::run::u32 NaturalBlockOwner(clio::run::u64 dir, clio::run::u32 k);
  /** Execute ShardOp `op` against this container's state. */
  clio::run::TaskResume ExecShardOp(clio::run::u32 op, const FsReq &req,
                                    FsResp &resp);
  /** Execute an inode ShardOp (the kShardInode* range). */
  clio::run::TaskResume ExecInodeOp(clio::run::u32 op, const FsReq &req,
                                    FsResp &resp, int &rc);

  // ---- inode-table blocks: homes and caches (fs_inode_table.cc) ----
  /**
   * The container that owns block (dir, k): the owner of its CTE blob, or,
   * while that node is dead, the successor serving it.
   * @param dir packed directory id
   * @param k block index
   * @return home container
   */
  clio::run::u32 BlockHome(clio::run::u64 dir, clio::run::u32 k);
  /** Drop this home's clean blocks once after it was held dead
   *  (DropHomeBlocksAfterFailover). */
  void DropBlocksIfHeldDead();
  /**
   * LoadBlock: ask the home whether a copy whose lease ran out is current.
   * @param key the block
   * @param home its home
   * @param expired the copy; dropped if the home has moved
   * @param may_wait whether there is time left to wait for a failover
   * @param again receives true if the caller must start over
   * @param rc 0 (with again false: the copy is current) or the error
   */
  clio::run::TaskResume RenewExpiredBlock(
      TableBlockKey key, clio::run::u32 home,
      std::shared_ptr<TableBlockSlot> expired, bool may_wait, bool *again,
      int &rc);
  /** What ClaimBlockLoad found. */
  struct BlockClaim {
    bool busy_ = false;       ///< wait and try again
    bool commit_ = false;     ///< for the commit of a copy that has moved
    bool stale_ = false;      ///< for the users of a stand-in's old copy
    const char *stage_ = "";  ///< for another task's load, which is here
  };
  /**
   * LoadBlock: mark a block as being loaded by this task, unless it must wait
   * or a current copy has come up. A copy of a home that moved is dropped.
   * @param key the block
   * @param home its home
   * @param out receives the current copy, if there is one
   * @return what to wait for; nothing if out is set or this task loads it
   */
  BlockClaim ClaimBlockLoad(const TableBlockKey &key, clio::run::u32 home,
                            std::shared_ptr<TableBlockSlot> *out);
  /**
   * LoadBlock: read a claimed block, from its blob or from its home, and log
   * it if that is slow.
   * @param key the block
   * @param home its home
   * @param slot receives the block
   * @param rc see LoadHomeBlock and FetchBlock
   */
  clio::run::TaskResume ReadClaimedBlock(TableBlockKey key,
                                         clio::run::u32 home,
                                         std::shared_ptr<TableBlockSlot> slot,
                                         int &rc);
  /**
   * This container's copy of block (dir, k): the authoritative one when this
   * container is its home (read from the CTE on first use), else a cached
   * copy fetched from the home, which registers this container for pushes.
   * @param dir packed directory id
   * @param k block index
   * @param out receives the slot
   * @param rc 0, ENOENT (no such block/directory) or EIO
   */
  clio::run::TaskResume LoadBlock(clio::run::u64 dir, clio::run::u32 k,
                                  std::shared_ptr<TableBlockSlot> &out, int &rc);
  /**
   * Read block (dir, k) from its CTE blob (the home's first use).
   * @param dir packed directory id
   * @param k block index
   * @param out receives the block
   * @param rc 0, ENOENT (no blob), EHOSTDOWN (none here, and a node that is
   *        down may have it) or EIO
   */
  clio::run::TaskResume ReadBlockBlob(clio::run::u64 dir, clio::run::u32 k,
                                      InodeTableBlock *out, int &rc,
                                      BlockLogInfo *log = nullptr);
  /**
   * Write one planned change to a block's CTE blob: a replacing image frame
   * or an appended delta frame (see BlockBlobWrite).
   * @param dir packed directory id
   * @param k block index
   * @param blob the write
   * @param rc 0, ENOSPC (store full) or EIO
   */
  clio::run::TaskResume WriteBlockBlob(clio::run::u64 dir, clio::run::u32 k,
                                       BlockBlobWrite &blob, int &rc);
  /**
   * The errno of a blob the CTE could not read. EHOSTDOWN if its owner has
   * been down for longer than a failover takes and no copy is left: that lasts
   * until the owner is back, so nobody must wait for a stand-in as after EIO
   * (#1761).
   * @param owner the container the blob's name hashes to
   * @param cte_rc the CTE's return code, not 0 and not "no such blob"
   * @return EHOSTDOWN or EIO
   */
  int BlobReadErrno(clio::run::u32 owner, clio::run::u32 cte_rc);
  /**
   * The errno of a table block the CTE could not read (BlobReadErrno).
   * @param dir directory id
   * @param k block index
   * @param cte_rc the CTE's return code, not 0 and not "no such blob"
   * @return EHOSTDOWN or EIO
   */
  int BlockReadErrno(clio::run::u64 dir, clio::run::u32 k,
                     clio::run::u32 cte_rc);
  /**
   * Read block (dir, k) from its CTE blob only (no stand-in check).
   * @param dir packed directory id
   * @param k block index
   * @param out receives the block
   * @param rc 0, ENOENT (no such blob), EHOSTDOWN (see BlockReadErrno) or EIO
   * @param log if non-null, receives what the blob held (see BlockLogInfo)
   */
  clio::run::TaskResume ReadBlockCte(clio::run::u64 dir, clio::run::u32 k,
                                     InodeTableBlock *out, int &rc,
                                     BlockLogInfo *log = nullptr);
  /**
   * issue #1322: answer kTableStandInFetch from the home slot, the image
   * kept when the home returned (handback_), or this container's CTE copy.
   * @param req names the block (dir_id_, block_)
   * @param resp receives the encoded block, or rc_ ENOENT (none here) or EIO
   */
  clio::run::TaskResume ServeStandInFetch(const FsReq &req, FsResp &resp);
  /**
   * issue #1322: the newest copy of a block that any other live container
   * holds: one of them stood in for its home. That copy is newer than this
   * node's CTE copy until replication hands it back.
   * @param dir packed directory id
   * @param k block index
   * @param out receives the block when rc == 0
   * @param rc 0, ENOENT (nobody has one) or EIO: a live container did not
   *        say whether it has one (kPeerAnswerWaitMs)
   */
  clio::run::TaskResume ReadBlockStandIn(clio::run::u64 dir, clio::run::u32 k,
                                         InodeTableBlock *out, int &rc);
  /**
   * ReadBlockStandIn, one round: ask some containers at once.
   * @param dir packed directory id
   * @param k block index
   * @param peers in: whom to ask; out: those that did not answer
   * @param out in/out: the newest copy so far, when rc == 0
   * @param rc in/out: 0 once a copy was found
   */
  clio::run::TaskResume AskBlockCopies(clio::run::u64 dir, clio::run::u32 k,
                                       std::vector<clio::run::u32> *peers,
                                       InodeTableBlock *out, int &rc);
  /**
   * The copy of a block in this container's own CTE, for a home that asks.
   * @param dir packed directory id
   * @param k block index
   * @param image receives the encoded block when rc == 0
   * @param rc 0, ENOENT (none here, or unreadable) or EIO (cannot say)
   */
  clio::run::TaskResume ReadOwnBlockCopy(clio::run::u64 dir, clio::run::u32 k,
                                         std::string *image, int &rc);
  /** @return whether a home block has nothing unwritten or in flight, so that
   *          it can be dropped and loaded again (ns_mu_ held).
   *  @param s the block */
  static bool BlockIdleLocked(const TableBlockSlot &s);
  /**
   * @return whether a home block here was loaded as a stand-in in an earlier
   *         outage (PeerLossStamp): its home may have changed it, so it must
   *         be loaded again. One with unwritten changes stays until they are
   *         written (ns_mu_ held).
   * @param key the block
   * @param s its slot, home here
   */
  bool StaleStandInBlockLocked(const TableBlockKey &key, TableBlockSlot *s);
  /**
   * Store a planned write in a block's CTE blob, on a non-volatile tier when
   * one accepts it (else RAM). An image replaces the blob (kCtePutReplace);
   * a delta frame is appended (kCtePutAppend), and must land at
   * expect_end_, or the log is no longer the one this home wrote.
   * @param dir packed directory id
   * @param k block index
   * @param blob the write
   * @param rc 0, ENOSPC (store full) or EIO
   */
  clio::run::TaskResume PutBlockCte(clio::run::u64 dir, clio::run::u32 k,
                                    BlockBlobWrite &blob, int &rc);
  /**
   * At the start of a commit (ns_mu_ held): take what this commit must make
   * durable in the block's CTE blob: one image when a full image is due
   * (see blob_image_due_), else the commit's delta batch appended as one
   * frame.
   * @param slot the block (home)
   * @param deltas the changes this commit pushes
   * @param blob receives the CTE blob write (empty bytes: none)
   */
  void TakePersistLocked(TableBlockSlot &slot, const std::vector<TableDelta> &deltas,
                         BlockBlobWrite *blob);
  /**
   * Choose the CTE blob write for a commit (ns_mu_ held): the delta batch as
   * an append while the log stays within dir_log_compact_bytes_, else one
   * image frame that replaces the blob.
   * @param slot the block (home)
   * @param deltas the commit's delta batch (non-empty unless image_due)
   * @param image_due true when a full image is required regardless
   * @param blob receives the write
   */
  void PlanBlobWriteLocked(TableBlockSlot &slot,
                           const std::vector<TableDelta> &deltas,
                           bool image_due, BlockBlobWrite *blob);
  /**
   * Record the outcome of a commit's writes (ns_mu_ held): a successful blob
   * write advances the slot's log bookkeeping; a failed one makes the next
   * commit write a full image, and queues the block for FlushOwedBlocks.
   * @param slot the block (home)
   * @param blob the write the commit planned
   * @param wrc 0, or the error the commit's write returned
   */
  void SettleBlobWriteLocked(TableBlockSlot &slot, const BlockBlobWrite &blob,
                             int wrc);
  /**
   * Perform a commit's durable write: the block's CTE blob frame or image.
   * The change is acknowledged once it returns 0.
   * @param dir packed directory id
   * @param k block index
   * @param blob the planned blob write
   * @param deltas the changes it holds (read by the test hook only)
   * @param wrc receives 0 or the error (ENOSPC or EIO)
   * @param ev_timed true to record the blob write on the CLIO_EVLAT
   *        channel fs_row_blob
   */
  clio::run::TaskResume WriteCommitRecords(clio::run::u64 dir, clio::run::u32 k,
                                           BlockBlobWrite &blob,
                                           const std::vector<TableDelta> &deltas,
                                           int &wrc, bool ev_timed = false);
  /**
   * Home side of a fetch: register the caller as a holder and return the
   * block as it is written (req.dir_id_, req.block_; req.a_ = the caller's
   * container; req.b_ = the version it has, or 0).
   */
  clio::run::TaskResume ServeBlockFetch(const FsReq &req, FsResp &resp);
  /**
   * Load a block this container is home of from its blob (materializing
   * "/"), jumping its version past every earlier incarnation's.
   * @param dir directory id
   * @param k block index
   * @param slot the new slot to fill
   * @param lrc 0 or an errno
   */
  clio::run::TaskResume LoadHomeBlock(clio::run::u64 dir, clio::run::u32 k,
                                      std::shared_ptr<TableBlockSlot> slot,
                                      int &lrc);
  /**
   * Fetch a copy of a block from its home, registering as a holder and
   * taking a lease on the copy.
   * @param dir directory id
   * @param k block index
   * @param home the block's home container
   * @param slot the new slot to fill
   * @param lrc 0, kFsRedirect or an errno
   */
  clio::run::TaskResume FetchBlock(clio::run::u64 dir, clio::run::u32 k,
                                   clio::run::u32 home,
                                   std::shared_ptr<TableBlockSlot> slot, int &lrc);
  /**
   * The containers a home block's next push goes to (ns_mu_ held).
   * @param slot the home block
   * @param resync true: every other container (holders unknown after a
   *        reload), with leases no shorter than this incarnation's horizon
   * @param holders out: containers to push to
   * @param leases out: their lease ends (steady ms), parallel to holders
   */
  /** Hold an abandoned, still in-flight push until it settles. */
  void ParkPush(clio::run::Future<ShardOpTask> &&f);
  std::mutex parked_mu_;
  std::vector<clio::run::Future<ShardOpTask>> parked_pushes_;
  std::vector<clio::run::Future<clio::cte::core::TagXattrTask>> parked_asks_;
  void PushTargetsLocked(const TableBlockSlot &slot, bool resync,
                         std::vector<clio::run::u32> *holders,
                         std::vector<clio::run::u64> *leases);
  /**
   * Look a block up in this container's cache.
   * @param key the block
   * @param home the block's current home
   * @param out set when the cached slot can be used as is (the home's own,
   *        or a copy from that home within its lease)
   * @param expired set to a copy from that home whose lease ran out
   * @return true when out was set
   */
  bool FindCachedBlock(const TableBlockKey &key, clio::run::u32 home,
                       std::shared_ptr<TableBlockSlot> *out,
                       std::shared_ptr<TableBlockSlot> *expired);
  /**
   * Deregister holders a push found gone. Only the registration the push
   * went to is removed (a holder that fetched again meanwhile stays), and a
   * lease is forgotten only once it has run out.
   * @param gone holders PushToHolders gave up on
   * @param pushed the registrations (holder -> seq) the push went to
   * @param holders the block's / inode's current registrations
   * @param leases the matching lease ends (steady ms)
   */
  static void DropGoneHolders(
      const std::vector<clio::run::u32> &gone,
      const std::map<clio::run::u32, clio::run::u64> &pushed,
      std::map<clio::run::u32, clio::run::u64> *holders,
      std::map<clio::run::u32, clio::run::u64> *leases);
  /**
   * Publish a block LoadBlock just loaded (or failed to): clear the loading
   * mark, apply pushes that raced the fetch, and cache it on success.
   * @param key the block
   * @param slot the loaded slot
   * @param lrc the load's result (the slot is cached only when 0)
   * @param out set to slot on success
   */
  void InstallLoadedBlock(const TableBlockKey &key, std::shared_ptr<TableBlockSlot> slot,
                          int lrc, std::shared_ptr<TableBlockSlot> *out);
  /** FsResp::id_ of a fetch whose req.b_ matched the home's version. */
  static constexpr clio::run::u64 kFetchUnchanged = 1;
  /**
   * Renew the lease on a cached (non-home) block whose lease ran out: ask
   * the home whether it is still at our version and take its image if not.
   * @param slot the cached block
   * @param dir directory id
   * @param k block index
   * @param home the block's home container
   * @param rc 0 (copy current, lease renewed), kFsRedirect (not the home
   *           any more) or an errno (unreachable: never serve the copy)
   */
  clio::run::TaskResume RevalidateBlock(std::shared_ptr<TableBlockSlot> slot,
                                        clio::run::u64 dir, clio::run::u32 k,
                                        clio::run::u32 home, int &rc);
  /**
   * Holder side of a push: apply the deltas in req.str_ to cached copies.
   * @return 0, or ENOENT when some block is not cached here (the home then
   *         stops pushing it here)
   */
  int ApplyTablePush(const FsReq &req);
  /** CLIO_EVLAT timing one row mutation accumulates across its waits. */
  struct RowEvlat {
    /** Cycles spent waiting before its commit started (fs_row_wait). */
    unsigned long long wait_cyc_ = 0;
  };
  /**
   * Make client caches of what a change touches go stale (ns_mu_ held).
   * @param delta the change (dir_ and ops_ are read)
   */
  void BumpForChange(const TableDelta &delta);
  /**
   * Record a change to a home block (ns_mu_ held): bumps its version and
   * queues the delta for the next push.
   * @param slot the home block
   * @param delta the change (ops/header; versions, depth, sealed filled here)
   * @param persisted true if the change alters the block's durable image
   * @return the block's new version
   */
  clio::run::u64 RecordChangeLocked(TableBlockSlot &slot, TableDelta delta,
                                    bool persisted);
  /** What CommitBlock pushes for one commit, and to whom. */
  struct CommitPush {
    std::vector<clio::run::u32> holders_;  ///< containers to push to
    std::vector<clio::run::u64> leases_;   ///< their lease ends, parallel
    /** Holders owed earlier changes too: holder -> its own payload. */
    std::map<clio::run::u32, std::string> own_;
  };
  /** One commit of a home block, from its start to its settling. */
  struct BlockCommit {
    clio::run::u64 dir_ = 0;
    clio::run::u32 index_ = 0;
    clio::run::u64 version_ = 0;      ///< the version it writes
    std::vector<TableDelta> deltas_;  ///< the changes it pushes
    clio::run::u32 from_ = 0;         ///< their source (batch_from_)
    BlockBlobWrite blob_;             ///< what the blob gets
    bool resync_ = false;             ///< push a snapshot to every container
    int rc_ = 0;                      ///< the error of its write
    clio::run::u64 failed_to_ = 0;    ///< rc_ != 0: the last change undone
    bool undone_ = false;             ///< rc_ != 0: the undo is on disk
    bool unsure_ = false;             ///< rc_ != 0: see FsResp::unsure_
    CommitPush push_;                 ///< who is pushed, and what
    bool pushed_ = false;             ///< the push was sent
    /** The holders' registrations when the push was planned. */
    std::map<clio::run::u32, clio::run::u64> reg_;
  };
  /**
   * What is needed to take back a change to one row (ns_mu_ held). Call
   * before the change; KeepUndoLocked keeps it.
   * @param b the block
   * @param key the row's canonical name
   * @return the row and the block's mtime as they are now
   */
  static RowUndo UndoOf(const InodeTableBlock &b, const std::string &key);
  /**
   * Keep a change's undo entry until the change is durable (ns_mu_ held).
   * @param slot the home block
   * @param version the version the change made (RecordChangeLocked)
   * @param undo the entry
   */
  static void KeepUndoLocked(TableBlockSlot &slot, clio::run::u64 version,
                             RowUndo undo);
  /**
   * Forget how to take back the changes that are written now (ns_mu_ held).
   * @param slot the home block
   * @param version the newest version written
   */
  static void DropUndoLocked(TableBlockSlot &slot, clio::run::u64 version);
  /**
   * Take one change back in a block; its version stays.
   * @param u the change's undo entry
   * @param b the block, as the change left it
   */
  static void ApplyUndo(const RowUndo &u, InodeTableBlock *b);
  /**
   * Take back every change that is not durable yet, the newest first, and
   * record that as one more change (ns_mu_ held). Changes made after the
   * failed commit began go too: they build on the ones it held.
   * @param slot the home block
   */
  void UndoChangesLocked(TableBlockSlot &slot);
  /**
   * Whether the change that made a version was taken back (ns_mu_ held).
   * @param slot the home block
   * @param version the version the change made
   * @return the range it is in, or nullptr
   */
  static const FailedChanges *FailedLocked(const TableBlockSlot &slot,
                                           clio::run::u64 version);
  /**
   * Start a commit of everything a block has queued (ns_mu_ held; sets
   * committing_).
   * @param slot the home block
   * @param c receives the commit
   */
  void BeginCommitLocked(TableBlockSlot &slot, BlockCommit *c);
  /**
   * After a commit's append found no space: write the block as one image over
   * its log instead, which needs no space unless the block has grown.
   * @param slot the home block
   * @param c the commit; takes in the changes queued since it began
   */
  clio::run::TaskResume CommitAsImage(std::shared_ptr<TableBlockSlot> slot,
                                      BlockCommit &c);
  /**
   * After a commit's write failed (c.rc_): take its changes back, and write
   * the block as it was unless the failed write cannot have changed it.
   * @param slot the home block
   * @param c the commit; from now on it carries the undo to the holders
   */
  clio::run::TaskResume UndoCommit(std::shared_ptr<TableBlockSlot> slot,
                                   BlockCommit &c);
  /**
   * After a commit's write: decide what is pushed and to whom.
   * @param slot the home block
   * @param c the commit, written or undone (push_, reg_, pushed_ are set)
   * @param req receives the push
   * @return whether there is anything to push
   */
  bool StartCommitPush(TableBlockSlot &slot, BlockCommit *c, FsReq *req);
  /**
   * End a commit after its push: record what is durable, or which changes
   * failed (clears committing_).
   * @param slot the home block
   * @param c the commit
   * @param gone holders the push found gone
   */
  void SettleCommit(TableBlockSlot &slot, const BlockCommit &c,
                    const std::vector<clio::run::u32> &gone);
  /**
   * Periodic: write the blocks whose last write failed (flush_owed_), so
   * the disk does not wait for their next change.
   */
  clio::run::TaskResume FlushOwedBlocks();
  /**
   * Make version `version` of a home block durable and pushed to every
   * holder, batching whatever else changed meanwhile (group commit). When
   * the write fails, every change that is not durable is taken back.
   * @param slot home block
   * @param version version the caller needs committed
   * @param rc 0, ENOSPC or EIO (the blob write failed)
   * @param ev CLIO_EVLAT timing of the row mutation this commit is for, or
   *        null (untimed): the wait before this task's commit starts is
   *        added to it, and the commit's stages are recorded (fs_row_*)
   * @param unsure if non-null and rc != 0: whether the change may be on disk
   */
  clio::run::TaskResume CommitBlock(std::shared_ptr<TableBlockSlot> slot,
                                    clio::run::u64 version, int &rc,
                                    RowEvlat *ev = nullptr,
                                    bool *unsure = nullptr);
  /**
   * Send a push (shard op `op`, request `req`) to every holder of a cached
   * block or inode in parallel and wait for them. Holders that no longer
   * cache it, or that could not be reached before their lease ran out, are
   * returned in `gone`. A holder is never given up on while its lease is
   * valid: it could still serve the old copy.
   * @param op kTablePush or kShardInodePush
   * @param req the push
   * @param holders containers caching it
   * @param leases each holder's lease end (steady ms), parallel to holders
   * @param gone out: holders to deregister
   * @param own holders that get their own payload: holder -> the str_ sent
   *        to it in place of req.str_ (nullptr: everyone gets req)
   */
  clio::run::TaskResume PushToHolders(
      clio::run::u32 op, const FsReq &req,
      const std::vector<clio::run::u32> &holders,
      const std::vector<clio::run::u64> &leases,
      std::vector<clio::run::u32> *gone,
      const std::map<clio::run::u32, std::string> *own = nullptr);
  /**
   * Decide who a commit pushes to (ns_mu_ held). A commit whose changes all
   * came from one container's row mutations hands them to that container in
   * the replies (they are added to its owed_) and leaves it out of the
   * push; every other holder is pushed, with what it is still owed in
   * front.
   * @param slot the home block
   * @param resync true if the commit pushes a snapshot to every container
   * @param from the source of its changes (batch_from_ when it began)
   * @param deltas what the commit pushes
   * @param push out: the push targets and per-holder payloads
   */
  void PlanCommitPushLocked(TableBlockSlot &slot, bool resync,
                            clio::run::u32 from,
                            const std::vector<TableDelta> &deltas,
                            CommitPush *push);
  /**
   * After a resync commit (ns_mu_ held): register every holder that took the
   * snapshot and did not leave, with the lease the resync assumed.
   * @param slot the block (home)
   * @param push the commit's push targets and leases
   * @param gone holders the push found gone
   */
  void RegisterResyncedLocked(TableBlockSlot &slot, const CommitPush &push,
                              const std::vector<clio::run::u32> &gone);
  /**
   * After a commit's push (ns_mu_ held, holders already deregistered):
   * forget what the push delivered, and what is owed to containers that are
   * no longer holders.
   * @param slot the home block
   * @param push what PlanCommitPushLocked planned
   * @param pushed true if the push was sent
   */
  void SettleOwedLocked(TableBlockSlot &slot, const CommitPush &push,
                        bool pushed);
  /**
   * Home side, end of a row mutation (ns_mu_ held): put what the requester
   * is owed into its reply, if it is still the copy registered here.
   * @param slot the home block
   * @param req the mutation
   * @param resp its reply (deltas_ is set)
   */
  static void AttachOwedLocked(const TableBlockSlot &slot, const FsReq &req,
                               FsResp &resp);
  /**
   * Home side, start of a row mutation (ns_mu_ held): work out whether the
   * requester takes the change in the reply, and forget what its copy
   * already holds of what it was owed.
   * @param slot the home block
   * @param req the mutation
   * @return the source to charge the mutation's changes to (the requester
   *         + 1, or kBatchLocal when it must be pushed like any holder)
   */
  clio::run::u32 MutationSourceLocked(TableBlockSlot &slot, const FsReq &req);
  /**
   * Requester side of a row mutation that named itself (req.from_): apply
   * the changes its reply carries to the cached copy, exactly as a push
   * would have; if the reply never came, drop the copy (it may have missed
   * its own change) so the next use fetches it again.
   * @param req the mutation as sent
   * @param resp its reply
   * @param lost true if the call failed without a reply from the home
   */
  void SettleMutationReply(const FsReq &req, FsResp &resp, bool lost);
  /**
   * Insert / replace a row in a home block (ns_mu_ held). req.leaf_ is the
   * caller's spelling; the row is keyed by its canonical name.
   */
  int InsertRowLocked(TableBlockSlot &slot, const FsReq &req, FsResp &resp);
  /** Remove / mark / restore a row in a home block (ns_mu_ held). */
  int RemoveRowLocked(TableBlockSlot &slot, const FsReq &req, FsResp &resp);
  /**
   * Change the spelling of a row in a home block (ns_mu_ held): a rename
   * between two spellings of one name (req.leaf_ the new spelling, req.id_
   * the inode the row must still name).
   */
  int RespellRowLocked(TableBlockSlot &slot, const FsReq &req, FsResp &resp);
  /** Insert, remove or respell a row, by `op` (ns_mu_ held).
   *  @param op kTableInsert, kTableRemove or kTableRespell
   *  @param slot the row's home block
   *  @param req the row
   *  @param resp OUT what the operation answers
   *  @return 0 or an errno / kFs code */
  int ChangeRowLocked(clio::run::u32 op, TableBlockSlot &slot,
                      const FsReq &req, FsResp &resp);
  /**
   * Home side of a row mutation (kTableInsert / kTableRemove /
   * kTableRespell): waits out busy rows, commits, splits the block when it
   * grew too big.
   */
  clio::run::TaskResume RowMutation(clio::run::u32 op, const FsReq &req,
                                    FsResp &resp);
  /** @return whether `slot` is the home block in memory for its key: not a
   *          cached copy, and not dropped. Only that one may be written.
   *  @param slot the block (ns_mu_ held) */
  bool ListedHomeLocked(const TableBlockSlot &slot);
  /**
   * Whether changes may be made to a block here: it is a home block, still
   * the one in memory for its key, and this container is still its home. To
   * be asked under the same lock as the change, after every wait (#1683).
   * @param slot the block (ns_mu_ held)
   */
  bool ServedHereLocked(const TableBlockSlot &slot);
  /**
   * Test hook: whether the file named by CLIO_TEST_STANDIN_FILE names this
   * point. Unset: one cached getenv.
   * @param point "row", "split" or "size"
   */
  static bool TestPoint(const char *point);
  /**
   * Test hook: a stand-in waits here while TestPoint(point), at most 90 s;
   * at "row" only until the home is back.
   * @param point where this is
   * @param natural container that serves this when every node is up
   */
  clio::run::TaskResume TestHoldStandIn(const char *point,
                                        clio::run::u32 natural);
  /**
   * CallShard on a block's home. While nodes disagree about who that is
   * (kFsRedirect: nothing was done), it asks again, for a limited time.
   * @param dir packed directory id
   * @param k block index
   * @param op FsShardOp code
   * @param req request
   * @param resp filled with the response (EIO when it stays undecided)
   */
  clio::run::TaskResume CallBlockHome(clio::run::u64 dir, clio::run::u32 k,
                                      clio::run::u32 op, const FsReq &req,
                                      FsResp &resp);
  /**
   * The row change of RowMutation (this container is the block's home),
   * without kInsCreateOpen's inode step.
   * @param op kTableInsert, kTableRemove or kTableRespell
   * @param req the request
   * @param resp the response
   */
  clio::run::TaskResume RowMutationBody(clio::run::u32 op, const FsReq &req,
                                        FsResp &resp);
  /**
   * Whether a home block should split now (ns_mu_ held).
   * @param slot the block
   * @return true if it outgrew split_entries_ and nothing forbids it
   */
  bool SplitDueLocked(const TableBlockSlot &slot);
  /**
   * Work out a split without changing the block (ns_mu_ held).
   * @param slot the block, all of it durable
   * @param child receives the new block
   * @param c receives the old block's commit: its image and its change
   * @return false if an operation in flight on a moving row must end first
   */
  static bool PlanSplitLocked(const TableBlockSlot &slot,
                              InodeTableBlock *child, BlockCommit *c);
  /**
   * Split a home block that outgrew split_entries_. The new block is written
   * first, then the old one's new image; only then does the old block let
   * the rows go, so a write that fails leaves it whole.
   */
  clio::run::TaskResume SplitBlock(std::shared_ptr<TableBlockSlot> slot);
  /**
   * Drop a new block whose first write failed: nothing names it yet.
   * @param slot the block
   */
  void ForgetNewBlock(const std::shared_ptr<TableBlockSlot> &slot);
  /**
   * Put a new block in place at its home and write it, unless a newer one is
   * there: a message can be late, or come from a stand-in whose time is over,
   * and must not undo what was done since (#1768). An older one is a leftover
   * of a split that failed; no name was ever reached through it.
   * @param slot the new block
   * @param stored the block on disk, null if none
   * @param rc 0; EEXIST if the one there must stay (MayReplaceBlock);
   *        kFsRedirect if this container does not serve the block (any more);
   *        or the error of the write
   */
  clio::run::TaskResume PlaceNewBlock(std::shared_ptr<TableBlockSlot> slot,
                                      const InodeTableBlock *stored,
                                      int &rc);
  /** Install a block handed over by a split (this container is its home). */
  clio::run::TaskResume InstallBlock(const FsReq &req, FsResp &resp);
  /** Create a new directory's table block 0 (mkdir stage two; repair too). */
  clio::run::TaskResume CreateTable(const FsReq &req, FsResp &resp);
  /** Seal (req.a_ = 1: fails ENOTEMPTY unless empty) or unseal a block. */
  clio::run::TaskResume SealBlock(const FsReq &req, FsResp &resp);
  /** Delete a sealed block and tell its holders to forget it. */
  clio::run::TaskResume DropBlock(const FsReq &req, FsResp &resp);
  /**
   * Seal every block of a directory (rmdir), or unseal them.
   * @param dir packed directory id
   * @param seal true to seal (fails ENOTEMPTY and unseals on a non-empty
   *        block), false to unseal
   * @param rc 0, ENOTEMPTY or EIO
   */
  clio::run::TaskResume SealTable(clio::run::u64 dir, bool seal, int &rc);
  /** Delete every (sealed) block of a directory. */
  clio::run::TaskResume DropTable(clio::run::u64 dir);
  /**
   * Every block index of a directory (walks the split tree through the
   * cache).
   * @param dir packed directory id
   * @param out receives the indices
   * @param rc 0, ENOENT or EIO
   */
  clio::run::TaskResume TableBlocks(clio::run::u64 dir,
                                    std::vector<clio::run::u32> *out, int &rc);
  /**
   * Every block index of a directory, found breadth first by level. A level
   * whose blocks could hold more than kScanTaskEntries entries is loaded by
   * concurrent subtasks (see LoadBlocksConcurrently); smaller levels are
   * loaded inline. Blocks are cached as they are loaded.
   * @param dir packed directory id
   * @param out receives the indices (every block exactly once)
   * @param rc 0, ENOENT or EIO
   */
  clio::run::TaskResume CollectBlocks(clio::run::u64 dir,
                                      std::vector<clio::run::u32> *out,
                                      int &rc);
  /**
   * Load blocks (dir, blocks...) into this container's cache by sending
   * kTableLoadBlocks subtasks to this container, each covering at most
   * ScanBlocksPerTask blocks. All are in flight before any is awaited.
   * @param dir packed directory id
   * @param blocks block indices to load
   * @param rc 0, or the first failing subtask's error
   */
  clio::run::TaskResume LoadBlocksConcurrently(
      clio::run::u64 dir, const std::vector<clio::run::u32> &blocks, int &rc);
  /**
   * Handler of kTableLoadBlocks: load every block index in req.str_ (encoded
   * with EncIndices) into this container's cache, stopping at the first error.
   * @param req dir_id_ names the directory, str_ the block indices
   * @param resp rc_ receives 0 or the first failing LoadBlock error
   */
  clio::run::TaskResume LoadBlockGroup(const FsReq &req, FsResp &resp);
  /**
   * Snapshot of a directory's listing from this node's block copies, under
   * one lock (see CollectDir). Pending rows are hidden; a leaving row whose
   * inode is live under another name (a rename in progress) is too.
   * @param dir directory id
   * @param blocks the directory's block indices
   * @param slots the loaded copy of each block, in the same order
   * @param out receives (listed name, row) pairs in key order
   * @param newest receives the newest block mtime
   * @return false if a copy was replaced meanwhile (the caller retries)
   */
  bool SnapshotDir(clio::run::u64 dir,
                   const std::vector<clio::run::u32> &blocks,
                   const std::vector<std::shared_ptr<TableBlockSlot>> &slots,
                   std::vector<std::pair<std::string, InodeRow>> *out,
                   clio::run::u64 *newest);
  /**
   * List a directory (every block, through the cache).
   * @param dir packed directory id
   * @param out receives (listed name, row) in key order, pending ones left out
   * @param newest receives the newest block mtime
   * @param rc 0, ENOENT or EIO
   */
  clio::run::TaskResume CollectDir(
      clio::run::u64 dir,
      std::vector<std::pair<std::string, InodeRow>> *out,
      clio::run::u64 *newest, int &rc);
  /**
   * One chunk of a directory's listing in offset order (see DirRangeScan in
   * fs_inode_table.h).
   *
   * A directory whose root block says it fits one reply is listed whole
   * through CollectDir -- one snapshot, a rename in progress listed once --
   * and returned from `start_off` on. A larger one is read block by block
   * in offset order, loading only the blocks at or after `start_off`, until
   * the chunk holds `max_entries` entries; it then reads on to the first
   * visible entry after the chunk, whose offset is `next_off`.
   * @param dir packed directory id
   * @param start_off first offset wanted
   * @param max_entries entries after which the chunk stops taking blocks
   * @param out receives the chunk in (offset, name) order
   * @param next_off receives the offset of the first entry after the chunk,
   *        kDirOffEnd when it reaches the end of the directory
   * @param rc 0, ENOENT, EIO or EAGAIN
   */
  clio::run::TaskResume CollectDirRange(clio::run::u64 dir,
                                        clio::run::u64 start_off,
                                        clio::run::u32 max_entries,
                                        std::vector<DirRangeEntry> *out,
                                        clio::run::u64 *next_off, int &rc);
  /**
   * The large-directory half of CollectDirRange: blocks in offset order
   * from `start_off` on, each read under ns_mu_.
   * @param dir packed directory id
   * @param start_off first offset wanted
   * @param max_entries entries after which the chunk stops taking blocks
   * @param out receives the chunk in (offset, name) order
   * @param next_off receives where the next chunk starts (kDirOffEnd: end)
   * @param rc 0, ENOENT or EIO
   */
  clio::run::TaskResume ScanDirRange(clio::run::u64 dir,
                                     clio::run::u64 start_off,
                                     clio::run::u32 max_entries,
                                     std::vector<DirRangeEntry> *out,
                                     clio::run::u64 *next_off, int &rc);
  /**
   * Blocks one LoadBlocksConcurrently subtask may load: the number of
   * blocks whose entries fit in kScanTaskEntries, at least one.
   * @param split_entries the directory split size (rows per block, at most)
   * @return blocks per subtask
   */
  static size_t ScanBlocksPerTask(clio::run::u32 split_entries);
  /**
   * Stat a directory: its inode record's attributes, with mtime/ctime moved
   * up to its table's newest row change (see DirTimes).
   * @param dir packed directory id
   * @param resp receives attr_; rc_ ENOENT when its record or its table is
   *        missing
   */
  clio::run::TaskResume StatDir(clio::run::u64 dir, FsResp &resp,
                                clio::run::u64 *lease = nullptr);
  /**
   * The block holding canonical name `key` in `dir`, walking down the split
   * tree.
   * @param dir packed directory id
   * @param key canonical name (KeyOf)
   * @param slot receives the block
   * @param rc 0, ENOENT or EIO
   * @param lease when set, lowered to the lease end (steady ms) of every
   *        cached copy of another home's block the walk used; a home's
   *        own block does not expire
   */
  clio::run::TaskResume WalkToBlock(clio::run::u64 dir, const std::string &key,
                                    std::shared_ptr<TableBlockSlot> &slot, int &rc,
                                    clio::run::u64 *lease = nullptr);
  /**
   * Look up a name of `dir` through the cache. At the block's home this
   * waits until a change of the name is written, so that nobody acts on one
   * that is taken back.
   * @param dir packed directory id
   * @param name the name, as spelled (any spelling of it is found)
   * @param out receives the row
   * @param rc 0, ENOENT or EIO
   */
  clio::run::TaskResume LookupRow(clio::run::u64 dir, const std::string &name,
                                  InodeRow &out, int &rc,
                                  clio::run::u64 *lease = nullptr);
  /**
   * Resolve an absolute path through the cache.
   * @param path normalized absolute path
   * @param ent receives the row ("/" resolves to the root)
   * @param parent receives the parent directory's id (0 for "/")
   * @param rc 0, ENOENT, ENOTDIR or EIO
   */
  clio::run::TaskResume ResolvePath(const std::string &path, InodeRow &ent,
                                    clio::run::u64 &parent, int &rc,
                                    clio::run::u64 *lease = nullptr);
  /**
   * Run a row mutation on the home of the block holding (dir, KeyOf(leaf)),
   * re-walking when a split moved the key meanwhile.
   * @param op kTableInsert, kTableRemove or kTableRespell
   * @param req request (dir_id_ and leaf_ set; block_ filled here)
   * @param resp response
   */
  clio::run::TaskResume TableOp(clio::run::u32 op, FsReq req, FsResp &resp);
  /**
   * Refuse to move directory `moving` under `dst_parent` when that would
   * put it inside its own subtree, or when an ancestor is itself moving.
   * @param moving packed id of the directory being moved
   * @param dst_parent packed id of the destination's parent
   * @param rc 0, EINVAL (into its own subtree) or EBUSY (retry later)
   */
  clio::run::TaskResume CheckMoveTarget(clio::run::u64 moving,
                                        clio::run::u64 dst_parent, int &rc);
  /**
   * Queue kAddName for every live row of the blocks this container homes
   * and send them in batches (restart: re-names every link; idempotent).
   */
  clio::run::TaskResume RepublishHomeNames();

  // ---- inodes (fs_namespace.cc) ----
  /**
   * Make sure at least `margin` ids are durably reserved beyond the next
   * one (writes the reservation record when not).
   * @param margin ids that must stay reserved past the next one
   * @param ok OUT false when the reservation could not be recorded (no id
   *        past the recorded one may then be minted)
   */
  clio::run::TaskResume EnsureIdReserve(clio::run::u32 margin, bool &ok);
  /**
   * Mint a new, never-reused inode id homed on `home` (null when none is
   * reserved). The major names this container as the minter, so ids minted
   * for one home by different containers never collide (#1158).
   * @param home the container that will serve the inode
   * @return the id, or null
   */
  clio::cte::core::TagId MintIdFor(clio::run::u32 home);
  /**
   * Mint an id homed on `home`, extending the durable id reservation first
   * when it has run out.
   * @param home the container that will serve the inode
   * @param id OUT the id (null when rc != 0)
   * @param rc OUT 0, or EIO when the reservation could not be recorded
   */
  clio::run::TaskResume MintIdReady(clio::run::u32 home,
                                    clio::cte::core::TagId &id, int &rc);
  /**
   * Store the record of a NEW inode before its name is published (#1158).
   * The inode's home (FsInodeHomeFor) is usually not the container that
   * inserts the name; it loads the inode from this record on first use
   * (EnsureInode). Stored first, a published name never leads to a missing
   * inode. When the home is this container the inode is made resident too.
   * @param ino the new inode: tag_id_, type_, mode_, symlink_ and (for a
   *        directory) parent_ / parent_key_ set; the times are set here
   * An id that is in use at its home is never written over (#1727), unless
   * this is the same create sent again (same birth_), which changes nothing.
   * @param rc OUT 0, ENOSPC / EIO when the record could not be stored, or
   *        kFsIdTaken (nothing stored)
   * @param kept OUT, optional: true when the record of the same create, sent
   *        before, was kept. It may have a name by now: never discard it.
   */
  clio::run::TaskResume CreateInodeRecord(Inode ino, int &rc,
                                          bool *kept = nullptr);
  /**
   * CreateInodeRecord was refused: the id has a record or pages. Find out
   * whether they are of this very create, sent before.
   * @param ino the new inode (tag_id_ and birth_)
   * @param rec OUT the record it left (when rc is 0)
   * @param rc OUT 0 when it is the same create, else kFsIdTaken or EIO
   */
  clio::run::TaskResume CheckSameCreate(const Inode &ino, std::string *rec,
                                        int &rc);
  /**
   * An id minted here was in use (#1727): go on well above it. The step
   * doubles with each attempt, so any used range is left in a few.
   * @param packed the id that was taken
   * @param attempt how many ids this create has found taken before
   * @return false when no higher id is left
   */
  bool SkipTakenIds(clio::run::u64 packed, int attempt);
  /**
   * Undo CreateInodeRecord for an id whose name was never published (the
   * name was taken meanwhile, or the insert failed).
   * @param id the inode's id
   */
  clio::run::TaskResume DiscardInodeRecord(const clio::cte::core::TagId &id);
  /**
   * kShardInodeCreate, on the new inode's owner: store the record of a new
   * regular file (and its mirror on the successor, awaited) exactly as
   * CreateInodeRecord does, keep the inode resident, and open it. One
   * request does what a record store from the creator followed by a
   * kShardInodeOpen did, and the open needs no record read (EnsureInode)
   * since the inode never left memory. The name is not published yet: the
   * creator inserts the row after this returns, and sends
   * kShardInodeDiscard if that does not publish this inode.
   * @param req id_ the minted id, mode_ the permission bits, dir_ the path
   *        it is created under
   * @param resp OUT handle_ and attr_, as kShardInodeOpen fills them
   * @param rc OUT 0; kFsRedirect when this container does not own the id
   *        (nothing was stored: the creator uses the two-step form);
   *        ENOSPC / EIO when the record could not be stored
   * @param kept OUT, optional: see CreateInodeRecord
   */
  clio::run::TaskResume InodeCreateOpen(const FsReq &req, FsResp &resp,
                                        int &rc, bool *kept = nullptr);
  /**
   * Test hook (#1727): whether creates are held at this point: while the
   * file named by CLIO_TEST_CREATE_HOLD_FILE holds its name. A home killed
   * then has done that much of them, and their creators send them again.
   * Unset: one cached getenv.
   * @param at "stored" (the inode is stored and opened, not named) or
   *        "named" (its row is stored too, nothing is answered); also
   *        "resized", for truncates (#1742): the size log has the new size,
   *        the inode doesn't yet; and "located", for a change of a name that
   *        starts with "held_": its block is loaded, but not changed yet;
   *        and "untold": the row is stored, the nodes that cache its
   *        directory block have not been told
   * @return true while creates are held there
   */
  static bool CreateHeld(const char *at);
  /**
   * Test hook (#1745): wait while the file named by CLIO_TEST_ROOT_HOLD_FILE
   * holds this point's name. A test stops and starts other nodes meanwhile.
   * Unset: one cached getenv.
   * @param at "ask" (this container lacks the record of "/" and is about to
   *        ask the others) or "answer" (they have answered, nothing is used)
   */
  static clio::run::TaskResume HoldRootForTest(const char *at);
  /**
   * kShardInodeDiscard, on the container that ran kShardInodeCreate: close
   * the handle that create opened and discard the inode and its record
   * (DiscardInodeRecord). For an inode whose name was never published.
   * @param req id_ the inode, a_ the handle kShardInodeCreate returned
   */
  clio::run::TaskResume InodeDiscard(const FsReq &req);
  /**
   * True when a create-and-open of `packed` may be sent to its owner as one
   * kShardInodeCreate: the owner is another container (homed here, the
   * two-step form already costs no round trip) and the shared-memory mirror
   * is off (an open publishes the path there, which must follow the name).
   * @param packed the new inode's packed id
   */
  bool CombinedCreateOk(clio::run::u64 packed);
  /**
   * Create an inode and its first name: mint an id homed by the path (or
   * adopt the client-minted r.id_), store the inode's record, then insert
   * the row on its block's home. A name taken meanwhile yields the existing
   * row (EEXIST with kInsExcl) and the record is discarded.
   * @param r dir_id_, dir_ and leaf_ set; id_ a client-minted id or 0
   * @param type kFsTypeFile, kFsTypeSymlink or kFsTypeDir
   * @param mode permission bits
   * @param symlink target (symlinks)
   * @param flags kInsExcl, kInsPending (mkdir) or 0
   * @param er OUT the insert result; created_ != 0 when the name is new
   * @param opened when non-null (a regular file the caller opens next, id
   *        minted here): OUT handle_ != 0 and attr_ set when the inode's
   *        owner stored the record and opened the file in one request
   *        (kShardInodeCreate) and the name was published for it; the
   *        caller then skips its kShardInodeOpen. Left with handle_ == 0
   *        otherwise (two-step form used, or the create did not publish
   *        this inode -- its handle is already closed).
   */
  clio::run::TaskResume CreateEntry(FsReq r, clio::run::u32 type,
                                    clio::run::u32 mode,
                                    const std::string &symlink,
                                    clio::run::u32 flags, FsResp &er,
                                    FsResp *opened = nullptr);
  /**
   * CreateEntry with one id: er.rc_ is kFsIdTaken, and nothing was created,
   * when that id is in use. Parameters as for CreateEntry.
   * @param tried OUT the id used
   */
  clio::run::TaskResume CreateEntryOnce(FsReq r, clio::run::u32 type,
                                        clio::run::u32 mode,
                                        const std::string &symlink,
                                        clio::run::u32 flags, FsResp &er,
                                        FsResp *opened,
                                        clio::run::u64 &tried);
  /**
   * CreateEntry's one-request form of "store the record, then open": ask
   * the new file's owner to do both (kShardInodeCreate).
   * @param owner the container that owns the id (InodeOwner)
   * @param packed the new inode's packed id
   * @param mode permission bits
   * @param path the path it is created under
   * @param birth the new inode's Inode::birth_
   * @param maybe_named a combined create may have named it: on a failure its
   *        record stays
   * @param opened OUT the owner's reply (handle_, attr_) when stored
   * @param rc OUT 0, or the errno the create fails with (nothing is left
   *        open on the owner)
   * @param stored OUT true: the record is stored and the file is open on
   *        the owner. false with rc == 0: the owner declined (it does not
   *        own the id in its view) and stored nothing -- the caller stores
   *        the record itself
   */
  clio::run::TaskResume CreateOpenAtOwner(clio::run::u32 owner,
                                          clio::run::u64 packed,
                                          clio::run::u32 mode,
                                          const std::string &path,
                                          clio::run::u64 birth,
                                          bool maybe_named, FsResp &opened,
                                          int &rc,
                                          bool &stored);
  /**
   * Take back what CreateOpenAtOwner left on the owner: close the handle
   * and discard the record there (kShardInodeDiscard); when the owner
   * cannot be reached, delete the record from here (DiscardInodeRecord).
   * @param owner the container CreateOpenAtOwner asked
   * @param id the inode
   * @param handle the handle it returned
   * @param keep_record close the handle only: the inode may have a name
   */
  clio::run::TaskResume DiscardAtOwner(clio::run::u32 owner,
                                       clio::cte::core::TagId id,
                                       clio::run::u64 handle,
                                       bool keep_record = false);
  /**
   * The root directory's record, created by its home the first time the
   * volume is used: it carries the volume's flags (kVolume*) from then on.
   * @param rc OUT 0, or ENOSPC / EIO when it could not be stored
   */
  clio::run::TaskResume MaterializeRoot(int &rc);
  // ---- making what was not found (fs_missing.cc) ----
  /** @return whether every other container's node is up */
  bool AllNodesUp();
  /**
   * Log (rate limited) that something missing here is not made anew.
   * @param what what is missing
   * @param doubt why a copy may exist
   */
  void NoteUnsure(const std::string &what, const std::string &doubt);
  /** Answer kShardTrust: may this node's "I have no copy" be relied on?
   *  @param resp OUT id_ if so, else str_ says why not; reg_: start_token_ */
  void ServeTrust(FsResp &resp);
  /**
   * Ask every other node whether its "no" can be trusted.
   * @param tokens OUT each node's start token, to notice a restart
   * @param doubt OUT why not, naming the nodes (stays empty if all can)
   * @param rc OUT the error if there is a doubt: EHOSTDOWN while it may go
   *     away by itself, EIO when a node lost its store
   */
  clio::run::TaskResume AskTrust(std::vector<clio::run::u64> *tokens,
                                 std::string *doubt, int *rc);
  /**
   * Ask every node's store for a blob of a directory.
   * @param dir directory id
   * @param blob the blob
   * @param doubt OUT set unless no node has it for certain
   */
  clio::run::TaskResume AskStores(clio::run::u64 dir, const std::string &blob,
                                  std::string *doubt);
  /** The same for the record of "/". @param doubt OUT as above */
  clio::run::TaskResume AskRootRecord(std::string *doubt);
  /**
   * Make sure that no node has a directory's table, or the record of "/",
   * before a new one is made. This container must be its home and not have
   * it. The caller writes at once: nothing may be awaited in between.
   * @param dir directory id
   * @param record the record of "/" instead of a table
   * @param rc OUT 0: there is none; EHOSTDOWN: a node is down (for the record
   *     always: CheckVolumeFlags then tries again); EIO: one exists, or it is
   *     not known although all nodes are up
   */
  clio::run::TaskResume ConfirmAbsent(clio::run::u64 dir, bool record,
                                      int &rc);
  /**
   * Become the only one who asks about a directory's table, or wait for the
   * one who does. After a refusal nobody asks for a moment.
   * @param dir directory id
   * @param mine OUT whether the caller is to ask, and then call EndAsk
   * @param rc OUT the last refusal when not
   */
  clio::run::TaskResume BeginAsk(clio::run::u64 dir, bool *mine, int &rc);
  /** @param dir directory id  @param rc what came out (0: it exists now) */
  void EndAsk(clio::run::u64 dir, int rc);
  /** Make the record of "/" if it is missing on all nodes. @param rc OUT */
  clio::run::TaskResume MakeRootRecord(int &rc);
  /**
   * On a container's first start: have the table of "/" made as soon as all
   * nodes are up, so that a node that goes down before "/" is first used
   * does not keep it from being made. StepVolume repeats it until it is.
   */
  clio::run::TaskResume MakeRootTable();
  /** Log and count a table that was made empty.  @param dir directory id */
  clio::run::TaskResume NoteMadeEmpty(clio::run::u64 dir);
  /** Read the count of earlier runs. */
  clio::run::TaskResume LoadMadeEmpty();
  /** kTableCreate with kCreateRepair: make the table of a live directory
   *  again if it is missing on all nodes. */
  clio::run::TaskResume RepairTable(const FsReq &req, FsResp &resp);
  /** Make an empty table block 0.  @param dir directory id  @param rc OUT */
  clio::run::TaskResume MakeTable(clio::run::u64 dir, int &rc);
  /**
   * Refuse a configuration that disagrees with the volume (the root's
   * record), on the root's home. Logs why.
   * @param ok OUT false when the volume was created with other flags
   * @param later OUT whether the root's record may be on a node that is
   *     down: nothing is known yet, ask again
   */
  clio::run::TaskResume CheckVolumeFlags(bool &ok, bool &later);
  /** @return the inode `packed` (nullptr if not homed here). */
  std::shared_ptr<InodeState> FindInode(clio::run::u64 packed);
  /** Fill `attr` from an inode (meta_mu_ held). */
  void InodeAttrLocked(const InodeState &fi, FsAttr *attr);

  /**
   * Set a file's mtime/ctime for a size push (AdvanceSize): the client's
   * write time when it sent one (never moving mtime backwards), else the
   * current time if the push grew the file or reserved an append.
   * @param task the push, after its size op ran (old_size_ is set)
   * @param fi the file, under meta_mu_
   */
  void StampSizePush(const AdvanceSizeTask &task, InodeState *fi);
  /**
   * The data of a file homed here changed: record by whom, and have the
   * other mounts of this node that hold pages of it drop them. The pages'
   * new bytes must have landed.
   * @param fi the file, under meta_mu_
   * @param by the request that changed it
   */
  void NoteDataLocked(InodeState *fi, const clio::run::TaskId &by);
  /** Open inode: allocate a handle (O_TRUNC is applied by the caller). */
  int InodeOpenLocal(const FsReq &req, FsResp &resp);
  /**
   * Add `delta` (req.a_) to nlink; queues the purge when the last link and
   * handle go. req.str_ names the link: a new name (delta > 0) becomes the
   * inode's primary name, a removed one (delta < 0) stops being it.
   */
  int InodeNlink(const FsReq &req, FsResp &resp);
  /** chmod / chown / utimens on an inode. */
  int InodeSetAttr(const FsReq &req, FsResp &resp);
  /**
   * After this node changed an inode homed elsewhere (chmod/chown/utimens),
   * replace its cached attributes with the home's reply, so the next stat
   * here sees the change instead of waiting for the home's async push.
   * @param packed the inode
   * @param attr the attributes the home returned
   */
  void RefreshCachedInode(clio::run::u64 packed, const FsAttr &attr);
  /**
   * Give a file its size back after a shrink that could not be stored, or
   * whose pages could not all be cut.
   * @param fi the inode
   * @param id its id (for the log)
   * @param size the size before, as the home or the caller knew it; less if
   *        pages at the end are gone
   * @param resp gets the attributes
   */
  clio::run::TaskResume UndoShrink(std::shared_ptr<InodeState> fi,
                                   clio::run::u64 id, clio::run::u64 size,
                                   FsResp &resp);
  /**
   * Set an inode's logical size and trim its pages. One at a time per inode:
   * undoing one that failed must not touch the size another one set.
   * @param req id_ the inode, a_ the new size, b_ the caller's own extent
   * @param resp gets the return code and the attributes
   */
  clio::run::TaskResume InodeTruncate(const FsReq &req, FsResp &resp);
  /**
   * Announce a change of a file's size, before the stream is changed. A
   * refresh from another container's record waits for its end, which must
   * come once the change shows in the inode (dirty_, times): setting the size
   * in between would undo a change that is then acknowledged. Waits itself
   * while a refresh is setting the size.
   * @param fi the inode
   * @param hold receives the announcement, which ends when it is released
   *        (meta_mu_ not held)
   */
  clio::run::TaskResume HoldSize(std::shared_ptr<InodeState> fi,
                                 std::shared_ptr<InodeState> *hold);
  /**
   * Before a shrink changes anything: whether the page that keeps some of its
   * bytes can be cut now.
   * @param fi the file
   * @param new_size its new size
   * @param resp gets EHOSTDOWN if the page may only be on a node that is down
   */
  clio::run::TaskResume CheckCutPage(std::shared_ptr<InodeState> fi,
                                     clio::run::u64 new_size, FsResp &resp);
  /** Page requests resent after their owner was lost, and the pause before
   *  each: the stand-in serves once the owner is declared dead. */
  static constexpr int kPageReadRetries = 10;
  static constexpr double kPageReadRetryUs = 500000.0;
  /**
   * Ask a page's owner for its size, again while a stand-in may take over.
   * @param tag the file's tag
   * @param page the page's number
   * @param size receives the bytes stored
   * @param rc receives the CTE's return code
   */
  clio::run::TaskResume PageSizeAt(clio::cte::core::TagId tag,
                                   clio::run::u64 page, clio::run::u64 *size,
                                   clio::run::u32 *rc);
  /**
   * Cut or delete a page, again while a stand-in may take over.
   * @param tag the file's tag
   * @param page the page's number
   * @param keep the bytes it keeps, or kDeletePage
   * @param rc receives the CTE's return code
   */
  clio::run::TaskResume CutPage(clio::cte::core::TagId tag, clio::run::u64 page,
                                clio::run::u64 keep, clio::run::u32 *rc);
  static constexpr clio::run::u64 kDeletePage = ~0ull;
  /** What CutPages found and did. */
  struct PageCut {
    clio::run::u64 end_ = 0;  ///< the file's end by its pages and size
    clio::run::u64 kept_ = 0;  ///< what is left if a page was not cut
    bool cut_ = false;   ///< the last page holds nothing past the new end
    bool gone_ = false;  ///< it was deleted (#1766): zeros would bring it back
    int rc_ = 0;         ///< the errno if a page's owner did not take the cut
  };
  /**
   * Cut a file's pages to a new size. A page that stays although the file is
   * told to be shorter would show its old bytes once the file grows again. So
   * the last page goes first and the one that is cut in two last: if an owner
   * doesn't take it, what is left is the file's beginning, up to out->kept_.
   * @param tag the file's tag
   * @param new_size the new size
   * @param old_size its size before; more pages may follow it, if a client had
   *        not told the file's end yet
   * @param out the result
   */
  clio::run::TaskResume CutPages(clio::cte::core::TagId tag,
                                 clio::run::u64 new_size,
                                 clio::run::u64 old_size, PageCut *out);
  /**
   * For a shrunk file's last page the core could not cut: overwrite the rest
   * of it with zeros, then cut the page's length back to the new end.
   * @param id the file, for the log
   * @param tag its tag
   * @param from the new end
   * @param to the old end within that page
   * @param rc 0 or an errno
   */
  clio::run::TaskResume ZeroPageTail(clio::run::u64 id,
                                     clio::cte::core::TagId tag,
                                     clio::run::u64 from, clio::run::u64 to,
                                     clio::run::u32 *rc);
  /**
   * The errno of a page's cut, 0 if its owner took it (or has no such page).
   * @param tag the file's tag
   * @param page the page's number
   * @param cte_rc the CTE's return code
   */
  int CutErrno(const clio::cte::core::TagId &tag, clio::run::u64 page,
               clio::run::u32 cte_rc);
  /** InodeTruncate's work. The caller has set fi->truncating_. */
  clio::run::TaskResume TruncateHeld(std::shared_ptr<InodeState> fi,
                                     const FsReq &req, FsResp &resp);
  /**
   * A truncate's fence (#1662), after it bumped the inode's shrink
   * generation and set truncating_: wait for fenced raises
   * past their check, then land the page writes the file's writer nodes
   * buffered (LandBufferedEverywhere).
   * @param fi the inode
   * @param rc out: 0, or EIO when a live writer node could not land them
   */
  clio::run::TaskResume FenceTruncate(std::shared_ptr<InodeState> fi, int *rc);
  /** getxattr/setxattr/listxattr/removexattr on an inode. */
  clio::run::TaskResume InodeXattr(const FsReq &req, FsResp &resp);
  /**
   * Destroy inode `packed` now or when its last handle closes.
   * @param fi the inode (caller holds meta_mu_)
   * @param size_trusted false when the inode's size cannot be trusted (an
   *        orphan recovered after a restart); its purge then reaches every
   *        container
   */
  void DropInodeLocked(const std::shared_ptr<InodeState> &fi,
                       bool size_trusted);
  /** Queue the data purge of a destroyed inode. */
  void QueuePurge(const PurgeItem &item);
  /** Drain queued purges (periodic ShardOp body). */
  clio::run::TaskResume PurgeDrain();
  // ---- purges wait for durable name removals (fs_purge.cc, #1657) ----
  /**
   * Commit the directory block changes that removed the names of the inodes
   * in `work`, on every core container, and say what is known afterwards.
   * @param work the purge batch
   * @param out what the commit round answered (see JudgePurge)
   */
  clio::run::TaskResume CommitNameRemovals(const std::vector<PurgeItem> &work,
                                           PurgeCommit &out);
  /**
   * Ask the home of each removed name whether it names the inode again.
   * @param item the inode
   * @param silent directories whose home did not answer in this pass: not
   *        asked again, and extended
   * @param gone receives the names that are gone
   * @param back receives how many of its names are back
   * @param known false when a home could not answer for all of them
   */
  clio::run::TaskResume ProbeGoneNames(const PurgeItem &item,
                                       std::set<clio::run::u64> &silent,
                                       std::vector<GoneName> &gone,
                                       clio::run::u32 &back, bool &known);
  /** @return a number that changes when a peer is lost, rejoins or restarts;
   *  0 while any node of the pool is down */
  clio::run::u64 AllNodesUpEpoch();
  /**
   * Commit, then sort unlinked inodes into those that may be purged and
   * those that must wait (put back in purge_pending_ or purge_held_).
   * @param work the inodes (consumed)
   * @param held they come from purge_held_ and return there
   * @param ready receives those whose names are durably removed
   */
  clio::run::TaskResume SelectDurableRemovals(std::vector<PurgeItem> &work,
                                              bool held,
                                              std::vector<PurgeItem> &ready);
  /**
   * Hold the orphans a restart found: their names may be back. One that has a
   * link after all, or is open again, is left as it is.
   * @param orphans the decoded orphan record
   */
  clio::run::TaskResume HoldRecoveredOrphans(
      const std::vector<OrphanNames> &orphans);
  /** Test hook: purges stop while the file CLIO_TEST_PURGE_STOP_FILE names
   *  exists. */
  static bool PurgeStopped();
  /**
   * Keep an inode whose removal a crash undid: it can be loaded again.
   * @param item the inode
   * @param links its link count: the names that are back or unknown
   * @param gone names still gone: that is not committed, so they stay listed
   * @param ok false when its record could not be loaded: hold the item
   */
  clio::run::TaskResume KeepRevivedInode(const PurgeItem &item,
                                         clio::run::u32 links,
                                         const std::vector<GoneName> &gone,
                                         bool &ok);
  /**
   * An inode lost its last link, but none of its removed names is known (an
   * orphan of an earlier build, or one missing from the orphan record): a
   * name may still point at it, so it is kept, as a file with one link
   * (meta_mu_ held).
   * @param fi the inode
   * @return true when it was kept, false when it may be dropped
   */
  bool KeepNamelessLocked(InodeState &fi);
  /**
   * Set an inode's link count, as changes made by this container
   * (meta_mu_ held).
   * @param links the new count
   * @param fi the inode
   */
  void SetLinksLocked(clio::run::u32 links, InodeState *fi);
  /** Remember failed writes a commit round has reported.
   *  @param ids SyncTagTask::failures_ */
  void NotePurgeFailures(const std::vector<clio::run::u64> &ids);
  /** Periodic: probe the held items, purge those whose names are durably
   *  gone and keep those whose names are back. */
  clio::run::TaskResume HeldPurgeTick();
  /**
   * Destroy inodes: their streams, pages, records and xattrs.
   * @param work inodes whose names are durably removed
   */
  clio::run::TaskResume PurgeItems(const std::vector<PurgeItem> &work);
  /**
   * What a purge needs to know of an inode (meta_mu_ held).
   * @param fi the inode
   * @param size_trusted whether its size may narrow the purge down
   */
  PurgeItem MakePurgeItem(const InodeState &fi, bool size_trusted);
  /**
   * Hold items for HeldPurgeTick (purge_mu_ held). Past kHeldPurgeMax the
   * item is dropped with an error: its space leaks, which is never worse
   * than purging a file that may still have a name.
   * @param items items to hold
   */
  void HoldPurgesLocked(std::vector<PurgeItem> items);
  /**
   * Merge a file's staged appends (origin): seal its generation, reserve
   * its range at the owner (IdentifyRange), write the bytes into the file's
   * pages, commit, and drop the staging blob.
   * @param id the file's packed id
   */
  clio::run::TaskResume MergeAppends(clio::run::u64 id);
  /** Publish reservations whose origin never committed as holes. */
  clio::run::TaskResume ExpireAppendRanges();
  /**
   * Raise a file's size at this (its home) container after appends.
   * @param tag_packed the file's packed id
   * @param size the new size (a max)
   * @param mtime_ns time of the append
   * @param rc receives the size update's return code, if not null
   */
  clio::run::TaskResume PublishAppendSize(clio::run::u64 tag_packed,
                                          clio::run::u64 size,
                                          clio::run::u64 mtime_ns,
                                          clio::run::u32 *rc = nullptr);
  /**
   * Delete, on THIS container only, the pages of every id in `req.str_`
   * (packed u64s). One such request per container replaces a cluster-wide
   * broadcast per deleted file.
   */
  clio::run::TaskResume PurgeLocal(const FsReq &req);
  /**
   * Record in `item` the page extent of the inode being dropped, if the
   * extent is known. Known only for a regular file whose size this container
   * holds (stream_hold_) and whose drop is not a restart recovery.
   * @param fi the inode being dropped (caller holds meta_mu_)
   * @param size_trusted false when the inode's size cannot be trusted
   * @param item the purge item to fill in (size_ and extent_known_)
   */
  void RecordPurgeExtent(const InodeState &fi, bool size_trusted,
                         PurgeItem *item);
  /**
   * The containers that may hold the pages of a purge item. An item with a
   * known extent goes to the owner of each page index in [0, pages); an empty
   * known extent goes nowhere; anything else goes to every container.
   * @param item the purge item
   * @return container indices, each at most once, in ascending order
   */
  std::vector<clio::run::u32> PurgeOwners(const PurgeItem &item);
  /**
   * Build one purge request per container from work[begin, end): each
   * request lists the packed ids that container must purge (str_), and of
   * those whose deletion it must mark, the id and birth stamp (str2_).
   * @param work the purge items
   * @param begin first item of the batch
   * @param end one past the last item of the batch
   * @return a request per container (empty string = nothing to send there)
   */
  std::vector<FsReq> BuildPurgeRequests(const std::vector<PurgeItem> &work,
                                        size_t begin, size_t end);
  /**
   * Send each non-empty purge request to its container, all at once, then
   * wait for every reply. The local container runs its purge in place.
   * @param reqs one request per container, from BuildPurgeRequests
   */
  clio::run::TaskResume SendPurgeRequests(const std::vector<FsReq> &reqs);
  /** Start the periodic purge drain once (call from a task body). */
  void EnsurePurgeDrain();
  /** Rewrite this container's orphan record (inodes unlinked while open).
   *  Does nothing before the stored one was read. */
  clio::run::TaskResume StoreOrphans();

  // ---- system records (fs_sys_records.cc) ----
  // ---- whether this build may serve the volume (fs_volume.cc) ----
  /** What reading a version record gave. */
  enum class VersionRead {
    kNone,    ///< there is none
    kKnown,   ///< one this build knows
    kNewer,   ///< a newer one: the volume is refused
    kFailed,  ///< not read
  };
  /** Test hook: with CLIO_TEST_IGNORE_LOCAL_SYS_TAGS set this node's records
   *  in LocalSysTag() are not read, as on the first start after an upgrade.
   *  @return true to ignore them */
  static bool IgnoreLocalSysForTest();
  /** Test hook: with CLIO_TEST_IGNORE_EMPTIED=1 this node does not notice
   *  that it lost its store.
   *  @return true to ignore it */
  static bool IgnoreEmptiedForTest();
  /** Test hook: with that variable 1 the other nodes' records are ignored
   *  too (with 2 only this node's own).
   *  @return true to ignore them */
  static bool IgnorePeerSysForTest();
  /**
   * Find out whether this build may serve the volume; on success store its
   * version and set volume_ok_. When that needs a node that is down
   * nothing is set, and StepVolume tries again.
   * @param ok OUT false when the volume is refused
   */
  clio::run::TaskResume CheckVolumeVersion(bool &ok);
  /**
   * Read this container's own version record; refuse a newer one.
   * @param tag the tag it is a key of (null: there is none)
   * @param out OUT what was found
   */
  clio::run::TaskResume ReadOwnVersion(clio::cte::core::TagId tag,
                                       VersionRead *out);
  /** Store this build's version as this container's record.
   *  @param ok OUT whether it is stored */
  clio::run::TaskResume WriteOwnVersion(bool *ok);
  /** Ask every live container for its version, and refuse the volume if one
   *  is newer. Does nothing within kPeerAskMs of the last time. */
  clio::run::TaskResume ComparePeerVersions();
  /** Stop serving: a container was written by a newer build.
   *  @param container that container  @param version its version */
  void RefuseVolume(clio::run::u32 container, clio::run::u32 version);
  /**
   * The part of the start that may change the volume: its flags and root, the
   * names of its links. Runs once the version is known.
   * @param ok OUT false when the volume must not be served
   */
  clio::run::TaskResume FinishStart(bool &ok);
  /** Periodic (StepSysTags): finish a check Create could not finish, and
   *  compare with the other containers. */
  clio::run::TaskResume StepVolume();
  /**
   * The error for something this container's store does not have.
   * @return ENOENT; EHOSTDOWN while the volume's version is unknown, since
   *     the store may have been lost and the thing still exist
   */
  int MissingErrno() const;
  /**
   * The error for a directory block or inode this container's store does not
   * have. Ask before looking and again after: a node may come back or go in
   * between.
   * @param before what this returned before looking (0: this is that call)
   * @return EHOSTDOWN if either call found that a node that is down may have
   *     it (MissingErrno, MayBeElsewhere), else ENOENT
   */
  int MissingRecordErrno(int before);
  /** @return whether a node that runs another build has opened its stores, and
   *  with them this volume */
  static bool OtherBuildServes() {
    auto *ipc = CLIO_IPC;
    return ipc->ForeignServing() != 0;
  }
  /**
   * Hold back what must not run before the volume's version is known, and
   * every client's operation while another build serves the volume too.
   * @param method the task's method
   * @param task the task
   * @param err OUT 0: run it. Else it fails with this errno
   */
  clio::run::TaskResume AwaitVolume(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &task,
      int &err);
  /** Whether a task runs whatever is known of the volume.
   *  @param method its method  @param task the task */
  static bool RunsUnchecked(clio::run::u32 method,
                            clio::run::shared_ptr<clio::run::Task> &task);
  /** Whether a task changes the volume.
   *  @param method its method  @param task the task */
  static bool TaskChanges(clio::run::u32 method,
                          clio::run::shared_ptr<clio::run::Task> &task);
  /** Whether a shard op changes the volume.
   *  @param op its FsShardOp  @param enc its encoded request */
  static bool ShardOpChanges(clio::run::u32 op, const std::string &enc);
  /** Fail a task without running it.
   *  @param method its method  @param task the task  @param err the errno */
  static void FailTask(clio::run::u32 method,
                       clio::run::shared_ptr<clio::run::Task> &task, int err);
  /** Log that an operation was refused (rate-limited).
   *  @param err the errno it got */
  void NoteVolumeRefusal(int err);
  /**
   * Start-up, after LoadLocalSysTags: find the system tags this node's log
   * does not name, read the orphan list and destroy the orphans (handles do not
   * survive a restart). What needs a node that is down is left to
   * StepSysTags.
   */
  clio::run::TaskResume LoadSysRecords();
  /** Periodic (kShardSysTags): whatever LoadSysRecords could not finish. */
  clio::run::TaskResume StepSysTags();
  /**
   * Read a system tag's id.
   * @param tag &sys_tag_id_ or &xattr_tag_id_
   * @return the id, null while it is not known
   */
  clio::cte::core::TagId SysTagId(const clio::cte::core::TagId *tag);
  /** Start minting past a reservation made before the restart.
   *  @param hi the reservation's end */
  void RaiseReserved(clio::run::u32 hi);
  /**
   * Read one key this container's own CTE container holds for a tag.
   * @param tag the tag
   * @param key the key
   * @param value OUT its value
   * @param rc OUT 0, ENOENT (no such key) or EIO
   */
  clio::run::TaskResume ReadLocalKey(clio::cte::core::TagId tag,
                                     std::string key, std::string *value,
                                     int *rc);
  /** @return the tag whose keys hold this container's own records, all on
   *  this container's CTE container. Its id is one no container mints. */
  static clio::cte::core::TagId LocalSysTag();
  /** Read the system tags' ids and the reservation from this node's log.
   *  Sets local_read_ unless a read failed. */
  clio::run::TaskResume LoadLocalSysTags();
  /**
   * This node's log has no id reservation. If another node holds a copy of
   * one, or has this node's volume version while this node's store has none,
   * this node was part of the volume and lost its store: start past the
   * reservation and warn that copies are missing (#1606). Nodes that are down
   * are not waited for.
   * @param sys the named system tag, where earlier builds kept the version
   * @param had OUT whether another node had a copy of the reservation
   * @param all OUT whether every other node was up and answered
   */
  clio::run::TaskResume CheckEmptied(clio::cte::core::TagId sys, bool *had,
                                     bool *all);
  /** Note in this node's log, and say, that it lost its store. */
  clio::run::TaskResume MarkEmptied();
  /**
   * Whether this container's own store has its volume version.
   * @param sys the named system tag (null: only LocalSysTag() is read)
   * @param has OUT whether it was found
   * @param read OUT false when a read failed: not found then means nothing
   */
  clio::run::TaskResume HasOwnVersion(clio::cte::core::TagId sys, bool *has,
                                      bool *read);
  /**
   * Keep another container's version here, once per run. Any node can then
   * tell that container that it was part of the volume, not only the one with
   * its copies (#1745).
   * @param c the container
   * @param rec its version record
   */
  clio::run::TaskResume KeepPeerVersion(clio::run::u32 c,
                                        const std::string &rec);
  /** @return the key of container `c`'s volume version */
  static std::string VolumeKey(clio::run::u32 c);
  /** @return the key under which other containers keep container `c`'s
   *  version. Not VolumeKey: a copy of it sent to an emptied container `c`
   *  would look like its own record and hide the loss. */
  static std::string SeenKey(clio::run::u32 c);
  /** @return whether something missing here may still be on a node that is
   *  down: this node lost its store, and not every other node has answered
   *  since it was last up. */
  bool MayBeElsewhere();
  /** @return the nodes that are down, as "2 (host), 3 (host)", or "none". */
  std::string DownNodes();
  /** Log that something missing here is not called missing (rate-limited). */
  void NoteMayBeElsewhere();
  /**
   * Read the reservation builds before #1595 kept under the named tag.
   * @param sys that tag
   * @param ok OUT false when it could not be read (not: there is none)
   */
  clio::run::TaskResume LoadSharedReservation(clio::cte::core::TagId sys,
                                              bool *ok);
  /**
   * Ask the other nodes' logs for a system tag's id. A null id is final only
   * when every node said it has none, or the name's owner knows the name: a
   * node that does not answer may have it, and a new tag would hide all that
   * is stored under the old one.
   * @param name the tag's name
   * @param key the log's key for it
   * @param id OUT the id, null when no node that answered has one
   * @param ok OUT whether the name may be looked up, with this id, creating
   *     its tag
   */
  clio::run::TaskResume LearnTagId(const char *name, const char *key,
                                   clio::cte::core::TagId *id, bool *ok);
  /**
   * Find a system tag by name and keep its id in this node's log.
   * @param name the tag's name
   * @param key the log's key for it
   * A known id never changes; the name is bound to it again if the name's
   * owner has lost the binding.
   * @param tag IN/OUT &sys_tag_id_ or &xattr_tag_id_
   * @param ok OUT true when the name's owner answered
   */
  clio::run::TaskResume LookUpSysTag(const char *name, const char *key,
                                     clio::cte::core::TagId *tag, bool *ok);
  /** Look up the system tags not checked yet, at most once per retry
   *  period; a concurrent caller waits for the one running. */
  clio::run::TaskResume ResolveSysTags();
  /** Log a failed lookup (rate-limited) and set the time of the next one.
   *  @param what what was looked up  @param rc why it failed */
  void NoteSysFailure(const char *what, int rc);
  /** Log which id this node uses for a system tag.
   *  @param name the tag's name  @param id its id */
  void NoteSysTagId(const char *name, const clio::cte::core::TagId &id) const;
  /** Log that no inode id could be handed out (rate-limited).
   *  @param why the reason */
  void NoteIdRefusal(const char *why);
  /**
   * Make a reservation durable in this node's log.
   * @param want the reservation's new end
   * @param ok OUT whether it is stored
   */
  clio::run::TaskResume StoreReservation(clio::run::u32 want, bool *ok);
  /**
   * Read the stored orphan list.
   * @param tag the system tag
   * @param orphans OUT packed inode ids
   * @param ok OUT false when it could not be read (not: there is none)
   */
  clio::run::TaskResume ReadOrphans(clio::cte::core::TagId tag,
                                    std::vector<OrphanNames> *orphans,
                                    bool *ok);
  /** Read the orphan list and destroy what it names. */
  clio::run::TaskResume LoadOrphans();

  // ---- CTE tag names ----
  // Every file and directory is also a CTE tag, named "<leaf>/<inode>"
  // (FsTagName) for each of its links, so CTE search (TagQuery / BlobQuery,
  // the indexer) sees file names. The block homes stay authoritative for
  // paths; each namespace operation queues its name changes here and sends
  // them as one batched core call before it returns.
  std::mutex tn_mu_;             ///< guards tn_batch_ (taken after ns_mu_)
  std::string tn_batch_;         ///< EncodeTagNameOp records not yet sent
  /** A FlushNames is sending (one at a time per container, so the CTE gets
   *  every name op in the order it was published). */
  std::atomic<bool> tn_flushing_{false};
  /** Consecutive flushes that left tag-name ops to re-send (#1182). */
  clio::run::u32 tn_flush_failures_ = 0;
  /**
   * Queue one name operation for the next publish.
   *
   * A name's changes are published by more than one container (a create's
   * add by the home of the new row, a rename's or unlink's change by the
   * container running it), so nothing orders them on the way to the CTE.
   * Each carries a name version instead (#1519), and the CTE drops a change
   * older than one it already applied for the name: a create's add is the
   * name's first change (kNameVerFirst); every later change carries a
   * change stamp of the inode taken at its owner (NameVersionOf), which
   * serializes every link change of the inode.
   * @param op operation
   * @param id tag id (the file/dir id)
   * @param name tag name (FsTagName: "<leaf>/<inode>")
   * @param name2 new tag name (rename only)
   * @param ver the change's name version (see clio::cte::core::kNameVerNone)
   */
  void PublishName(clio::cte::core::TagNameOp op,
                   const clio::cte::core::TagId &id, const std::string &name,
                   const std::string &name2, clio::run::u64 ver);
  /**
   * The name version of a link change, from the reply of the inode-owner
   * call that serialized it (kShardInodeNlink): the inode's change stamp,
   * LaterStamp(prev, now), which only grows and is durable before the reply,
   * so an owner after a restart or failover continues above it.
   * @param r the owner's reply
   * @return a version >= 2, or kNameVerNone when the call failed (no
   *         version: a wall-clock guess could reorder later changes)
   */
  static clio::run::u64 NameVersionOf(const FsResp &r);
  /**
   * NameVersionOf, asking the owner again with a NameStamp when the call
   * failed for a reason other than ENOENT (the owner's node died and its
   * successor now answers).
   * @param packed the inode
   * @param r the reply of the link-count call
   * @param ver receives the version (kNameVerNone if still unanswered)
   */
  clio::run::TaskResume NameVersionOr(clio::run::u64 packed, const FsResp &r,
                                      clio::run::u64 &ver);
  /**
   * Queue a move's name change "<from_leaf>/<id>" -> "<to_leaf>/<id>"; a
   * move that keeps the leaf (another directory, same name) changes no name.
   * @param id the moved inode (packed)
   * @param from_leaf its old leaf, as it was spelled
   * @param to_leaf its new leaf
   * @param ver the move's name version
   */
  void PublishRename(clio::run::u64 id, const std::string &from_leaf,
                     const std::string &to_leaf, clio::run::u64 ver);
  /**
   * Stamp a change of an inode's names at its owner without changing its
   * link count (kShardInodeNlink with a zero delta: ctime moves, as for a
   * rename), for a change that makes no other owner call before its row
   * becomes visible (directory rename, respelling).
   * @param packed the inode
   * @param ver receives the change's name version (NameVersionOf)
   */
  clio::run::TaskResume NameStamp(clio::run::u64 packed, clio::run::u64 &ver);
  /** Send queued name operations as one batched core call (UpdateTagNames),
   *  awaited: a namespace operation calls it before it returns. */
  clio::run::TaskResume FlushNames();
  /**
   * Start a FlushNames in the background unless one is already sending
   * (it loops until the queue is empty). Creates, unlinks and renames
   * publish their names this way: the CTE tag-name index trails the
   * namespace by about one round trip, in publication order.
   */
  void KickNameFlush();

  // ---- file sizes (owned by the stream pool) ----
  /**
   * Logical size of an inode this container is home for (no network).
   * @param fi the inode
   * @return symlink target length, or the file's stream size
   */
  clio::run::u64 FileSize(const InodeState &fi);
  /**
   * Whether a size raise to `end` of an inode this container is home for
   * would change nothing: its co-located stream already reports at least
   * `end` (see clio::cte::stream::Runtime::SizeCovers).
   * @param fi the inode
   * @param end the size to raise to
   * @param size receives the stream's size when known
   * @return true when the raise can skip the stream
   */
  bool StreamCovers(const InodeState &fi, clio::run::u64 end,
                    clio::run::u64 *size);

  // ---- truncate fence (#1662) ----
  /** @return a new shrink generation (never 0 or kNoSizeFence) */
  clio::run::u64 NextShrinkGen();
  /** @return the shrink generation of an inode loaded with an unknown
   *  history (a raise fenced by any other generation is checked) */
  clio::run::u64 UnknownShrinkGen() const { return shrink_gen_base_; }
  /** @return a random base for this container's shrink generations */
  static clio::run::u64 MakeShrinkGenBase();
  /** @return true when the next pool is the shm write-through cache, whose
   *  node segments may buffer page writes not yet landed */
  bool NextIsShmCache();
  /**
   * Before a truncate cuts pages: the shm cache of every live node with a
   * write handle open on the file lands the writes it buffered
   * (core::kSyncLandOnly), so a page written before the truncate cannot
   * land after the cut and survive it. A closed handle's pages landed at
   * its close; a dead node's died with it. Each node bounds its own wait.
   * @param tag the file's tag
   * @param nodes containers with write handles open (InodeState::write_nodes_)
   * @param rc out: 0, or EIO when a node still alive could not land them
   *        (the truncate must not cut: its late pages would survive)
   */
  clio::run::TaskResume LandBufferedEverywhere(
      clio::cte::core::TagId tag, std::vector<clio::run::u32> nodes, int *rc);
  /**
   * The truncate fence of a size raise at the inode's home: when a truncate
   * came after the generation the writer saw, raise only as far as the
   * pages that survived the truncate reach (they landed after its cut, so
   * they were written after it). Waits for truncates in progress, then
   * counts itself in InodeState::advancing_ (the caller drops it once the
   * raise is applied).
   * @param task the raise (size_ lowered when fenced)
   * @param fi the inode
   * @param rc out: 0, or EIO when a page could not be probed (the raise must
   *        fail: capping it would drop written bytes)
   */
  clio::run::TaskResume FenceAdvance(clio::run::shared_ptr<AdvanceSizeTask> &task,
                                     std::shared_ptr<InodeState> fi, int *rc);
  /**
   * End of the data stored past `floor`, searched from `end` down (page
   * blob sizes at their owners).
   * @param tag the file's tag
   * @param floor the file's size (nothing below it is searched; a shrink
   *        cut floor's page back to it, so that page counts only if its
   *        blob reaches past it)
   * @param end the highest end worth looking for
   * @param out receives the end found (floor when none)
   * @param rc out: 0, or EIO when a page's owner could not answer
   */
  clio::run::TaskResume SurvivingEnd(clio::cte::core::TagId tag,
                                     clio::run::u64 floor,
                                     clio::run::u64 end, clio::run::u64 *out,
                                     int *rc);
  /** Random base of this container's shrink generations. */
  const clio::run::u64 shrink_gen_base_ = MakeShrinkGenBase();
  /** Shrink generations handed out (NextShrinkGen). */
  std::atomic<clio::run::u64> shrink_gen_ctr_{0};
  /** NextIsShmCache's answer: -1 unknown, else 0/1. */
  std::atomic<int> next_is_shm_cache_{-1};
  /**
   * Where a file page's blob operations go: the container of the core
   * owner of that page (its live stand-in while the owner's node is down),
   * on the chain this module composes over. Every node reaches a page
   * through that one container, so the node caches in the chain never hold
   * two copies of it, and pages spread over the nodes instead of over the
   * inode's home alone.
   * @param tag the file's tag
   * @param page the page's blob name (PageName)
   * @return the pool query for the page
   */
  clio::run::PoolQuery PageQuery(const clio::cte::core::TagId &tag,
                                 const std::string &page);
  /** A handle whose file was deleted by a stand-in for its home. */
  static constexpr clio::run::u32 kFileGoneErrno = kFsFileGoneErrno;
  /**
   * Whether a page its owner calls deleted (kBlobGoneRc) was deleted with
   * this file, and not with an earlier one of the same id: then the page is
   * a hole of this file.
   * @param tag the file's tag
   * @param owner the page's owner, which has the mark
   * @param rc receives 0 (a hole), kFileGoneErrno, or EIO if a node that has
   *        to be asked does not answer
   */
  clio::run::TaskResume CheckPageGone(clio::cte::core::TagId tag,
                                      clio::run::PoolQuery owner,
                                      clio::run::u32 *rc);
  /**
   * Remembers owners that refuse their pages although this node reaches them:
   * most others don't, and have a stand-in. Waiting for one is no use here, so
   * only the first read of an outage does.
   * @param owner the pages' owner
   * @param note 1: it still refused after the wait; -1: it answered; 0: ask
   * @return for 0, whether a read must not wait for the owner
   */
  bool RefusesFor(clio::run::u32 owner, int note);
  std::mutex refusing_mu_;
  /** Owner -> NodeStatesVersion() when it had refused for the whole wait. */
  std::map<clio::run::u32, clio::run::u64> refusing_;
  std::atomic<size_t> refusing_n_{0};  ///< refusing_.size()
  /** read_ahead_pages when the configuration leaves it to us. */
  static constexpr clio::run::u64 kReadAheadPages = 32;
  clio::run::u64 read_ahead_pages_ = 0;  ///< see FilesystemConfig; 0: off
  clio::cte::core::ReadRuns read_runs_;  ///< by packed tag
  /**
   * Many processes reading small records of one file move through it
   * together, a few pages at a time, and each page's owner fetches it from
   * the drive only when the first of them arrives. Once such a run shows,
   * have the owners fetch the next pages into their cache ahead of it.
   * Costs nothing for large reads, and nothing without a cache below.
   * @param tag the file's tag
   * @param offset offset of the read about to run
   * @param want its bytes
   * @param size the file's size
   */
  void ReadAhead(clio::cte::core::TagId tag, clio::run::u64 offset,
                 clio::run::u64 want, clio::run::u64 size);
  /**
   * Read [offset, offset+want) of a file's pages into dst (holes read as
   * zeros). The caller has clamped the range to the file size.
   * @param tag the file's tag
   * @param offset file offset
   * @param want bytes
   * @param dst destination buffer
   * @param rc receives 0, EIO (a page whose owner cannot answer) or
   *        kFileGoneErrno (the file was deleted during an outage, #1766)
   */
  clio::run::TaskResume ReadPages(clio::cte::core::TagId tag,
                                  clio::run::u64 offset, clio::run::u64 want,
                                  char *dst, clio::run::u32 *rc);
  /**
   * Write [offset, offset+want) of a file's pages from src, page by page in
   * order, stopping at the first failed page. The size is not touched.
   * @param tag the file's tag
   * @param offset file offset
   * @param want bytes
   * @param src source bytes
   * @param done receives the bytes written
   * @param rc receives 0, ENOSPC (store full), EHOSTDOWN (the page may be on
   *        a node that is down only, and the write needs it) or EIO
   */
  clio::run::TaskResume WritePages(clio::cte::core::TagId tag,
                                   clio::run::u64 offset, clio::run::u64 want,
                                   const char *src, clio::run::u64 *done,
                                   clio::run::u32 *rc);
  /**
   * Write a page whose owner refused the write because it can't tell whether
   * the page exists (core::kDataAwayRc). If the write covers all the file has
   * in that page, by the size at the file's home, nothing of it is needed.
   * Never call it while a cache's flusher waits: the home may load or store
   * the inode through that cache, which waits for the flusher.
   * @param tag the file's tag
   * @param cur file offset of the write
   * @param len bytes, within one page
   * @param src source bytes
   * @param prealloc bytes to preallocate
   * @param rc receives the put's return code; kDataAwayRc if the old page is
   *        needed or the size can't be asked for
   */
  clio::run::TaskResume WriteWholePage(clio::cte::core::TagId tag,
                                       clio::run::u64 cur, clio::run::u64 len,
                                       const char *src,
                                       clio::run::u64 prealloc,
                                       clio::run::u32 *rc);
  /**
   * A write run on the writer's own container (WriteTask::tag_ set): pages
   * to their owners, then the size and mtime to the inode's home
   * (AdvanceSize), which pushes them to the inode's copies when needed.
   * @param task the write
   */
  clio::run::TaskResume WriteLocal(clio::run::shared_ptr<WriteTask> &task);
  /**
   * Whether a write ending at `end` needs no size update at the inode's
   * remote home: this container holds a live leased copy of the inode whose
   * size is at least `end`. Every size the home acknowledged reached the copy
   * before that ack (#1452), and a shrink reaches it before any page is cut
   * (InodeTruncate), so a write whose pages landed inside it is covered.
   * CLIO_HFS_SKIP_COVERED_SIZE=0 turns it off.
   * @param packed the inode
   * @param end the write's end offset
   * @param size receives the copy's size (when there is a live copy)
   * @return true when the write may skip AdvanceSize
   */
  bool CopyCovers(clio::run::u64 packed, clio::run::u64 end,
                  clio::run::u64 *size);
  /**
   * Whether a writer here should fetch the inode's copy again: the copy was
   * dropped at its lease end while still in use (the home refuses a renewal
   * while a push of the inode is in flight, and a dropped copy is never
   * renewed again), this container holds no live copy and none is being
   * fetched. Without a copy every later write pays the size round trip to
   * the home: #1476 covers none of them. Consumes the lapse, so one write
   * per lapse fetches.
   * @param packed the inode
   * @return true to fetch it (StatInode registers this container again)
   */
  bool RefetchLostCopy(clio::run::u64 packed);
  /** Most lapsed copies remembered for RefetchLostCopy. */
  static constexpr size_t kCopyLapsedMax = 4096;
  /**
   * fsync of an inode this container serves: store its record, with every
   * copy the replication chimod keeps, if a size raise or a write time was
   * acknowledged without it, and sync the size log (#1690).
   * @param packed the inode
   * @param rc 0, or the errno of the store that failed
   */
  clio::run::TaskResume StoreDeferredRecord(clio::run::u64 packed, int &rc);
  /**
   * Whether this container just looked for an inode and it is gone: being
   * removed, or without a record while this container serves it. False when
   * another container serves it by now.
   * @param packed the inode; EnsureInode returned no error for it
   */
  bool InodeIsGone(clio::run::u64 packed);
  /**
   * The size step of an fsync (AdvanceSizeTask::kSync): StoreDeferredRecord
   * at the container that serves the inode, asked again if that changes
   * meanwhile, since what a container stores after that is not looked at.
   * @param task the task; its return code is set
   */
  clio::run::TaskResume SyncInodeSize(
      clio::run::shared_ptr<AdvanceSizeTask> &task);
  /**
   * Change a file's size at its stream (this container is its home).
   * @param tag file tag
   * @param op size operation
   * @param value operand
   * @param old_size receives the size before (may be null)
   * @param new_size receives the size after (may be null)
   * @param rc receives the return code
   */
  clio::run::TaskResume FileSizeOp(clio::cte::core::TagId tag,
                                   clio::cte::stream::StreamSizeOp op,
                                   clio::run::u64 value,
                                   clio::run::u64 *old_size,
                                   clio::run::u64 *new_size, clio::run::u32 *rc);

  // ---- inode records in CTE + the attribute cache (fs_inode.cc) ----
  // Each inode's persistent attributes live in one xattr key (kInodeKey) of
  // the file's own tag: CTE persists and replicates it. The inode's home is
  // the only writer; every other container that stats the inode caches its
  // attributes and receives each change as a push before it is acknowledged.
  /**
   * Mark an inode's record for storing (meta_mu_ held). Every handler that
   * can dirty an inode calls FlushInodes() before it replies.
   * @param fi the inode
   */
  void MarkInodeDirtyLocked(const InodeState &fi);
  /**
   * Record an inode change (meta_mu_ held): its record is stored before the
   * change is acknowledged, and an orphan (unlinked while open) is kept in
   * this container's orphan record so a restart can destroy it.
   * @param fi the inode
   */
  void LogInode(const InodeState &fi);
  /** Set once a non-volatile placement of metadata failed but a RAM one
   *  succeeded, on a volume configured volatile (persistent_volume_ false):
   *  later metadata puts ask for RAM first. Never set on a persistent volume,
   *  where such a fallback would acknowledge metadata that a restart loses
   *  (#1622). */
  bool inode_volatile_only_ = false;
  /** The volume is configured to survive a restart: it has a namespace log
   *  (metadata_log_path) or a separate metadata pool. Decided once, when the
   *  container is created. On it, metadata no non-volatile tier accepts fails
   *  the operation (ENOSPC on a full store, as on ext4) instead of going to
   *  RAM behind a successful reply that no fsync could make durable. */
  bool persistent_volume_ = false;
  /**
   * Store one inode record in its CTE tag (non-volatile tier first, RAM if
   * no tier accepts it).
   * @param packed the inode's packed tag id
   * @param rec the encoded record (EncInodeRec)
   * @param rc the PutBlob return code (0 on success)
   * @param flags kTagXattr* flags (kTagXattrNewTag for a new inode)
   */
  /**
   * Where an inode's record lives: its owner's CTE container (Local when the
   * owner is this container). EnsureInode reads it there.
   * @param packed the inode's packed id
   */
  clio::run::PoolQuery InodeRecQuery(clio::run::u64 packed);
  /**
   * The flags of a change of an inode's record: kTagXattrStandIn when it goes
   * to another container than the inode's home, which is away then.
   * @param packed the inode's packed id
   * @param where the container (DirectId) or Local
   */
  clio::run::u32 InodeRecFlags(clio::run::u64 packed,
                               const clio::run::PoolQuery &where);
  clio::run::TaskResume StoreInodeRec(clio::run::u64 packed,
                                      const std::string &rec, int &rc,
                                      clio::run::u32 flags = 0);
  /**
   * StoreInodeRec's first half: store the record in its owner's CTE
   * container and wait for it. No mirror.
   * @param packed the inode's packed tag id
   * @param rec the encoded record
   * @param rc OUT the store's return code (0 on success; EIO when the CTE
   *        is not bound yet)
   * @param flags kTagXattr* flags
   */
  clio::run::TaskResume StoreInodeRecPrimary(clio::run::u64 packed,
                                             const std::string &rec, int &rc,
                                             clio::run::u32 flags = 0);
  /**
   * FlushInodes' work on one inode: store its record here, then push the
   * attributes to its holders; both have completed when this returns.
   * @param packed the inode's packed tag id
   * @param rec the encoded record
   * @param push the encoded attribute push (kShardInodePush payload)
   * @param holders the containers caching the inode (with registrations)
   * @param leases their lease ends (steady ms)
   * @param src OUT the store's return code (0 on success)
   * @param gone OUT holders PushToHolders gave up on
   */
  clio::run::TaskResume StoreAndPushInode(
      clio::run::u64 packed, const std::string &rec, const std::string &push,
      const std::map<clio::run::u32, clio::run::u64> &holders,
      const std::map<clio::run::u32, clio::run::u64> &leases, int &src,
      std::vector<clio::run::u32> *gone);
  /**
   * Store every dirty inode record and push it to its holders. Each dirty
   * inode is tried once per call: one that cannot be stored (a full store)
   * stays dirty for a later flush instead of being retried in a loop that
   * never returns.
   * @param err out (optional): 0, or the errno of the first record dirtied
   *        after @p since that could not be stored (ENOSPC for a full
   *        store, else EIO)
   * @param since DirtySeq() when the caller started its change; 0 flushes
   *        every dirty record (the periodic drain). Otherwise only records
   *        dirtied after it are stored, waited on and reported: an earlier
   *        record is another operation's change (one record stuck on a full
   *        store failed every unlink on its container, #1151, and one slow
   *        store made every Close queue behind it, #1149)
   * @param only when not 0, the one inode to store, wait on and report: an
   *        fsync must not fail for another file's record
   */
  clio::run::TaskResume FlushInodes(int *err = nullptr,
                                    clio::run::u64 since = 0,
                                    clio::run::u64 only = 0);
  /**
   * The current inode-dirty sequence number: every MarkInodeDirtyLocked
   * after this call stamps its inode with a larger one.
   * @return the sequence number
   */
  clio::run::u64 DirtySeq();
  /**
   * Whether an inode was dropped (nlink 0, no open) and its purge has not
   * yet deleted its record. EnsureInode must not load such a record: it
   * still says nlink 1, and an open that resolved the name just before a
   * rename replaced it brought the file back with no stream size, so a
   * read through it returned 0 bytes (#1150).
   * @param packed inode id
   * @return true while the inode is between drop and purge
   */
  bool IsDying(clio::run::u64 packed);
  /**
   * Whether an inode's latest change came after a caller's DirtySeq()
   * (meta_mu_ held).
   * @param packed inode id
   * @param since the caller's DirtySeq() when it started
   * @return true when the inode was dirtied after `since`
   */
  bool DirtiedAfterLocked(clio::run::u64 packed, clio::run::u64 since);
  /**
   * Record that a FlushInodes caller owes an inode another task is storing:
   * that store may predate the caller's change, which is acknowledged only
   * once a store that carries it, and its pushes, are done -- whichever task
   * takes the record (#1514: a third task stored the re-dirtied record after
   * the first store finished, and the caller acked meanwhile). The target is
   * the inode's dirty sequence now, capped at the caller's horizon: a store
   * that reaches it carries the caller's change, and changes made after the
   * caller started are not waited for. meta_mu_ held.
   * @param packed the inode
   * @param upto DirtySeq() when the FlushInodes call started
   * @param owed inode -> dirty sequence a finished store must reach
   */
  void NoteOwedLocked(clio::run::u64 packed, clio::run::u64 upto,
                      std::unordered_map<clio::run::u64, clio::run::u64> *owed);
  /**
   * NoteOwedLocked for every inode being stored with a change after `since`
   * (every one when `since` is 0), at a FlushInodes call's first scan.
   * meta_mu_ held.
   * @param since as for FlushInodes
   * @param upto DirtySeq() when the FlushInodes call started
   * @param owed as for NoteOwedLocked
   */
  void CaptureStoringLocked(
      clio::run::u64 since, clio::run::u64 upto,
      std::unordered_map<clio::run::u64, clio::run::u64> *owed);
  /**
   * Drop the owed inodes whose change is stored and pushed: a store that
   * reached the target finished, the inode has nothing left to store, or
   * this call's own store of it failed (reported already). meta_mu_ held.
   * @param failed inodes this call failed to store
   * @param owed as for NoteOwedLocked; covered entries are erased
   * @return how many are still owed
   */
  size_t OwedPendingLocked(
      const std::unordered_set<clio::run::u64> &failed,
      std::unordered_map<clio::run::u64, clio::run::u64> *owed);
  /**
   * Take inode `packed` out of the dirty set for storing: snapshot its
   * record, push and holders, and mark it being stored. An inode no longer
   * in memory is just dropped from the dirty set. meta_mu_ held.
   * @param packed the dirty inode
   * @param w receives the work
   * @return true when there is a record to store
   */
  bool TakeInodeWorkLocked(clio::run::u64 packed, FsInodeWork *w);
  /**
   * Bookkeeping after storing and pushing one record: register a resync's
   * holders, drop the ones gone, and clear or keep the dirty state.
   * meta_mu_ held.
   * @param w the work stored
   * @param src the store's return code
   * @param gone holders that no longer cache it
   * @param since as for FlushInodes
   * @param err as for FlushInodes (optional)
   * @param failed records this call gave up on (gets w.packed on failure)
   */
  void FinishInodeWorkLocked(const FsInodeWork &w, int src,
                             const std::vector<clio::run::u32> &gone,
                             clio::run::u64 since, int *err,
                             std::unordered_set<clio::run::u64> *failed);
  /**
   * Whether a write ending at `end` must push the inode's size to the
   * containers caching it before it is acked (#1452): some copy may report
   * less than `end`, or a store of the record is under way that could. A
   * file nobody else caches, or a write inside the size every copy already
   * holds, needs none. meta_mu_ held.
   * @param fi the inode (this container is its home)
   * @param end the write's end offset
   * @return true when the write must log the record and flush it
   */
  bool NeedSizePushLocked(const InodeState &fi, clio::run::u64 end);
  /**
   * Note a completed push of `size` with sequence `seq` to every holder
   * left: the size the copies now report, unless a later push already
   * completed. meta_mu_ held.
   * @param fi the inode
   * @param seq the push's sequence
   * @param size the size it carried
   */
  static void NotePushedLocked(InodeState *fi, clio::run::u64 seq,
                               clio::run::u64 size);
  /**
   * Push an inode's current attributes (its size, for a write) to the
   * containers caching it, without storing its record: the size is durable
   * in the file's stream, and the record (mtime) is stored at close or by
   * the next flush. Revokes the daemons' leases on it first, as a stored
   * change does. Holders must be known (not holders_unknown_).
   * @param packed the inode
   * @param skip a holder not pushed to (~0u: none): the container that
   *        forwarded the write applies the push itself
   * @param self_push receives the push for `skip` when it holds a copy
   */
  clio::run::TaskResume PushInodeAttrs(clio::run::u64 packed,
                                       clio::run::u32 skip = ~0u,
                                       std::string *self_push = nullptr);
  /** Inodes dropped and queued for purge, until the purge ran (meta_mu_). */
  std::unordered_set<clio::run::u64> dying_;
  /**
   * Whether FlushInodes should skip a dirty record this round (meta_mu_
   * held): its last store failed under kInodeStoreRetryMs ago and the
   * caller did not change it. Every namespace op flushes, so without this
   * a record stuck on a full store was retried by each one.
   * @param packed inode id
   * @param since the caller's DirtySeq() at the start of its change
   * @return true to leave it for a later flush
   */
  bool StoreBackingOff(clio::run::u64 packed, clio::run::u64 since);
  /** How long a record whose store failed waits before another caller's
   *  flush retries it. */
  static constexpr clio::run::u64 kInodeStoreRetryMs = 1000;
  /** A Close slower than this logs how long each of its phases took. */
  static constexpr clio::run::u64 kSlowCloseMs = 5000;
  /** SteadyMs() of each dirty record's last failed store (meta_mu_). */
  std::unordered_map<clio::run::u64, clio::run::u64> inode_store_failed_ms_;
  /**
   * Make sure an inode this container homes is in memory: after a restart
   * inodes load lazily from their records.
   * @param packed inode id
   * @param err if not null, receives EIO when the record could not be read
   *        (its owner's node is down with no copy reachable, #1166; a lost
   *        block; a malformed record) -- as opposed to no record existing,
   *        which leaves it 0. A caller that finds no inode afterwards must
   *        answer EIO, not ENOENT, when it is set.
   * @param change whether the caller may change the inode: that of "/" is
   *        otherwise served although a live container did not say whether it
   *        holds a newer record (LoadNewestRecord)
   * @param held if not null, receives the inode, or null if there is none. It
   *        stays resident while the caller keeps this pointer: looked up
   *        again without it, another task may have dropped it meanwhile to
   *        load it anew, which looks like "no such inode". Only a removal of
   *        the inode takes it out then.
   */
  clio::run::TaskResume EnsureInode(
      clio::run::u64 packed, int *err = nullptr, bool change = false,
      std::shared_ptr<InodeState> *held = nullptr);
  /**
   * EnsureInode: wait until no other task loads or refreshes this inode.
   * @param packed inode id
   * @param turn receives the caller's turn, which it must end (erase it from
   *        inode_turns_ and store its result); null if there is nothing left
   *        to do: the inode is resident and current, or \a rc is set
   * @param held receives the inode if it is resident and current
   * @param rc receives 0, or the error of the load waited for
   */
  clio::run::TaskResume TakeInodeTurn(clio::run::u64 packed,
                                      std::shared_ptr<std::atomic<int>> *turn,
                                      std::shared_ptr<InodeState> *held,
                                      int &rc);
  /**
   * EnsureInode, in the caller's turn: load the inode, or refresh a stale one.
   * @param packed inode id
   * @param err see EnsureInode
   * @param change see EnsureInode
   * @param held see EnsureInode; not null
   */
  clio::run::TaskResume LoadOrRefreshInode(clio::run::u64 packed, int *err,
                                           bool change,
                                           std::shared_ptr<InodeState> *held);
  /**
   * Whether a record found on another container is sure to be the newest,
   * though a node is down: the node after the inode's home gets the copy of
   * every change, so it must be up and have a record too. The newer of the
   * two is kept.
   * @param packed inode id
   * @param rec the record found; replaced by that node's if it is newer
   * @param from the container holding `rec`; changed with it
   * @param current receives the answer (false if this container is that node)
   */
  clio::run::TaskResume CheckCopyHolder(clio::run::u64 packed,
                                        std::string *rec, clio::run::u32 *from,
                                        bool *current);
  /**
   * EnsureInode: the newest record of an inode this container serves. Unless
   * the inode was evicted here cleanly in this membership epoch, every live
   * container is asked for its copy (one round trip, all at once); a newer
   * one than ours is kept here before it is used.
   * @param packed inode id
   * @param change whether the caller may change the inode (see verified)
   * @param rec receives the record
   * @param found receives whether a record exists
   * @param verified receives false when "/" is only being read, a live
   *        container did not answer and ours is used, which may be older
   * @param own_term receives whether this container began the record's term
   *        itself, standing in, and the home has not replaced it since
   * @param rc receives 0; EHOSTDOWN if "/" is not here and a live container
   *        did not say whether it has it (ask again later), or if ours may
   *        have been lost and the newest may be on a node that is down; else
   *        EIO: ours could not be read, a live container did not answer, or
   *        the newer record could not be stored here
   */
  clio::run::TaskResume LoadNewestRecord(clio::run::u64 packed, bool change,
                                         std::string *rec, bool *found,
                                         bool *verified, bool *own_term,
                                         int &rc);
  /**
   * LoadNewestRecord: bring this container's record up to date with the newest
   * one of the others, and store it if that changes it.
   * @param packed inode id
   * @param theirs the others' newest record (empty: none)
   * @param from the container holding it
   * @param marked see FetchPeerRecord
   * @param rec in/out: the record
   * @param found in/out: whether there is one
   * @param taken receives whether theirs was the newer one
   * @param rc receives 0, or EIO if it could not be stored
   */
  clio::run::TaskResume SettleRecord(clio::run::u64 packed,
                                     const std::string &theirs,
                                     clio::run::u32 from, bool marked,
                                     std::string *rec, bool *found, bool *taken,
                                     int &rc);
  /**
   * An inode as its record says, about to be served here: a container that
   * stands in for the home begins a new term, so that whatever it changes is
   * newer than all the home has.
   * @param packed inode id
   * @param own_term see LoadNewestRecord
   * @param term the record's term
   * @param fi the inode
   */
  void BeginTerm(clio::run::u64 packed, bool own_term, clio::run::u64 term,
                 Inode *fi);
  /** @return whether a resident inode of another home was loaded in an
   *  earlier outage (the home may have served it since), or a
   *  record was not verified (meta_mu_ held).
   *  @param packed inode id
   *  @param fi the resident inode */
  bool StaleStandInLocked(clio::run::u64 packed, const InodeState &fi);
  /**
   * EnsureInode, for an inode already resident: when StaleStandInLocked, drop
   * it, so that the caller loads it again; one that is open or in use is
   * brought up to date in place.
   * @param packed inode id
   * @param change see LoadNewestRecord
   * @param rc receives 0, or EIO: it is stale and must not be used
   */
  clio::run::TaskResume RefreshStandInInode(clio::run::u64 packed, bool change,
                                            int &rc);
  /**
   * RefreshStandInInode: take over the attributes of a newer record.
   * @param now the decoded record
   * @param fi the resident inode (meta_mu_ held)
   */
  static void TakeNewerAttrsLocked(const Inode &now, InodeState *fi);
  /**
   * Whether a record's size replaces what this container's stream holds:
   * another container stored it, and it was not taken over here before.
   * @param packed inode id
   * @param rec the record bytes
   * @param writer the container that wrote it
   */
  bool IsForeignRecord(clio::run::u64 packed, const std::string &rec,
                       clio::run::u32 writer);
  /** Note that a record's size was applied here (see IsForeignRecord).
   *  @param packed inode id
   *  @param rec the record bytes */
  void NoteReconciled(clio::run::u64 packed, const std::string &rec);
  /**
   * Bring this container's stream of a file up to the size its record holds.
   * @param ino the decoded inode (tag_id_ set)
   * @param size the size the record holds
   * @param served_elsewhere see IsForeignRecord; if false the size is only
   *        a floor
   * @param fresh true if the record was written at create
   * @param rc receives 0, or EIO: the size could not be applied
   */
  clio::run::TaskResume ReconcileStreamSize(const Inode &ino,
                                            clio::run::u64 size,
                                            bool served_elsewhere, bool fresh,
                                            int &rc);
  /**
   * EnsureInode, after decoding a record: note who may cache it, and
   * reconcile a file's size with this container's stream.
   * @param packed inode id
   * @param fi the decoded inode (tag_id_ set)
   * @param rec the record bytes
   * @param size the size the record holds
   * @param writer the container that wrote the record
   * @param fresh true if written at create (never cached anywhere)
   * @param rc receives 0, or EIO: the size could not be applied
   */
  clio::run::TaskResume ReconcileLoadedInode(clio::run::u64 packed,
                                             std::shared_ptr<InodeState> fi,
                                             const std::string &rec,
                                             clio::run::u64 size,
                                             clio::run::u32 writer, bool fresh,
                                             int &rc);
  /**
   * The newest record of an inode that any other live container holds. One
   * declared dead is skipped; one that is up but silent is waited for.
   * @param packed inode
   * @param limit_ms how long a container may have been silent, over all
   *        inodes, before it is no longer waited for
   * @param rec receives the record (empty: none)
   * @param from receives the container holding it
   * @param marked set if one that answered changed the record in place of the
   *        home and does not know that the home took it over
   * @param ok receives false if a live container did not answer
   */
  clio::run::TaskResume FetchPeerRecord(clio::run::u64 packed,
                                        clio::run::u64 limit_ms,
                                        std::string *rec,
                                        clio::run::u32 *from, bool *marked,
                                        bool &ok);
  /**
   * FetchPeerRecord, one round: ask some containers at once.
   * @param packed inode
   * @param limit_ms see FetchPeerRecord
   * @param peers in: whom to ask; out: those that did not answer
   * @param rec in/out: the newest record so far
   * @param from in/out: the container holding it
   * @param marked see FetchPeerRecord
   */
  clio::run::TaskResume AskPeerRecords(clio::run::u64 packed,
                                       clio::run::u64 limit_ms,
                                       std::vector<clio::run::u32> *peers,
                                       std::string *rec, clio::run::u32 *from,
                                       bool *marked);
  /** Longest wait for a container that is up but does not say whether it
   *  holds a newer inode record or directory block (ms); the operation then
   *  fails with EIO. Longer than a crashed node takes to be declared dead
   *  (30 s of silence), so that an ordinary node loss is waited out. */
  static constexpr clio::run::u64 kPeerAnswerWaitMs = 45000;
  /** Wait before asking again a container that could not answer (us). */
  static constexpr double kPeerAskAgainUs = 100000.0;
  /** Wait for a reply of container c.
   *  @param done tells whether the reply is here
   *  @param c the container; no longer waited for once it is declared dead
   *  @param until_ms give up then (steady ms, PeerDeadlineMs) */
  clio::run::TaskResume AwaitPeer(std::function<bool()> done, clio::run::u32 c,
                                  clio::run::u64 until_ms);
  /** @return every container but this one */
  std::vector<clio::run::u32> OtherContainers();
  /** Take out the containers whose node is declared dead.
   *  @param peers the containers */
  void DropDeadContainers(std::vector<clio::run::u32> *peers);
  /** @return whether one of these silent containers is still worth waiting
   *          for.
   *  @param silent the containers, all alive
   *  @param limit_ms see FetchPeerRecord */
  bool MayAskAgain(const std::vector<clio::run::u32> &silent,
                   clio::run::u64 limit_ms);
  /** @return until when (steady ms) to wait for an answer of container c.
   *  @param c the container
   *  @param limit_ms see FetchPeerRecord */
  clio::run::u64 PeerDeadlineMs(clio::run::u32 c, clio::run::u64 limit_ms);
  /** Note whether container c answered a question for a record.
   *  @param c the container
   *  @param asked_ms when it was asked (steady ms)
   *  @param answered whether it did */
  void NotePeerAnswer(clio::run::u32 c, clio::run::u64 asked_ms,
                      bool answered);
  /** ParkPush, for a question for a record that is no longer waited for.
   *  @param f its future */
  void ParkAsk(clio::run::Future<clio::cte::core::TagXattrTask> &&f);
  /** Since when a live container has not answered, and when it last did not
   *  (steady ms). */
  struct PeerSilence {
    clio::run::u64 since_ms_ = 0;
    clio::run::u64 last_ms_ = 0;
  };
  std::unordered_map<clio::run::u32, PeerSilence> silent_peers_;  ///< meta_mu_
  /**
   * Keep the home's record of an inode that both changed under a key of its
   * own before the stand-in's replaces it, and say so in the log. The key
   * goes with the inode. The pages past the new size are not freed.
   * @param packed the inode
   * @param own the home's record
   * @param standin the stand-in's record
   * @param from the container that stood in
   * @param rc receives 0, or the error that kept it from being stored
   */
  clio::run::TaskResume KeepLostRecord(clio::run::u64 packed,
                                       const std::string &own,
                                       const std::string &standin,
                                       clio::run::u32 from, int &rc);
  /**
   * Stat an inode: the home's own copy, else this container's cached copy,
   * else a fetch from the home (which registers this container for pushes).
   * @param packed inode id
   * @param resp receives attr_ and str_ (symlink target); rc_ ENOENT if the
   *        inode does not exist
   * @param lease if set, lowered to when a cached copy may be used until
   *
   * A home lost with the fetch in flight is not an EIO yet: the stat asks
   * again as soon as the death is declared (InodeOwner then names the
   * stand-in), or every kStatLostRecallMs, for up to kStatLostRetryMs
   * (plus the last call). The death is declared ~10-20 s after a kill.
   */
  clio::run::TaskResume StatInode(clio::run::u64 packed, FsResp &resp,
                                  clio::run::u64 *lease = nullptr);
  /**
   * One attempt of StatInode.
   * @param packed inode id
   * @param resp as for StatInode
   * @param lease as for StatInode
   * @param lost set when the home was lost with the fetch in flight
   */
  clio::run::TaskResume StatInodeOnce(clio::run::u64 packed, FsResp &resp,
                                      clio::run::u64 *lease, bool *lost);
  /** How long StatInode keeps asking after its home is lost (ms). Kept
   *  well under the 120 s a FUSE caller (the suite agent) waits for an op;
   *  the FUSE daemon and kernel set no request timeout of their own. */
  static constexpr clio::run::u64 kStatLostRetryMs = 45000;
  /** StatInode asks a lost home again after this long (ms) if no stand-in
   *  has been named, in case it was only slow. */
  static constexpr clio::run::u64 kStatLostRecallMs = 1000;
  /** How often StatInode checks whether a stand-in was named (us). */
  static constexpr double kStatLostPollUs = 10000.0;
  /**
   * Copy an inode's attributes into a Getattr reply.
   * @param a the attributes (StatRow / StatInode)
   * @param task the reply to fill (exists_ = 1)
   */
  static void FillGetattr(const FsAttr &a, GetattrTask *task);
  /**
   * Copy the attributes the inode's home returned from its open stage into
   * an Open reply: exactly what FillGetattr would report for them. Only a
   * regular file's are passed on (has_attr_ = 1).
   * @param a the attributes (kShardInodeOpen's reply)
   * @param task the reply to fill
   */
  static void FillOpenAttr(const FsAttr &a, OpenTask *task);
  /** Re-resolves of a name whose inode vanished under a racing rename. */
  static constexpr int kNameRaceRetries = 8;
  /**
   * Open's first stage: create-or-find the name's entry (O_CREAT) or look
   * it up. Finishes the task itself (done = true) when the open ends here:
   * a missing name (handle 0), an error, or a directory.
   * @param task the Open task
   * @param name dir_id_ / dir_ / leaf_ of the name
   * @param er out: id_, type_, created_ of the entry
   * @param done out: true when the task's reply is final
   * @param opened out: handle_ != 0 when a create already opened the new
   *        file on its inode's owner (see CreateEntry); the second stage is
   *        then skipped
   */
  clio::run::TaskResume OpenName(OpenTask *task, const FsReq &name,
                                 FsResp &er, bool &done, FsResp &opened);
  /** Holder side of an inode push (req.id_, attrs in req.str_; b_=1 drop). */
  int ApplyInodePush(const FsReq &req);
  /**
   * After a restart, reconcile every stream this node's stream container
   * restored from its log with its file's inode record, before the
   * filesystem serves anything: a file served elsewhere while this node was
   * down (a truncate there) must not come back with the size this node's
   * stream log remembers.
   */
  clio::run::TaskResume ReconcileRestoredStreams();
  std::unordered_set<clio::run::u64> inode_dirty_;    ///< meta_mu_
  /** Sequence number of each dirty inode's latest change (meta_mu_). */
  std::unordered_map<clio::run::u64, clio::run::u64> inode_dirty_seq_;
  clio::run::u64 dirty_seq_ = 0;  ///< meta_mu_; last number handed out
  std::unordered_set<clio::run::u64> inode_storing_;  ///< meta_mu_
  /** meta_mu_; highest dirty sequence a finished store of the inode carried
   *  (kept while inode_dirty_seq_ holds the inode; see OwedPendingLocked) */
  std::unordered_map<clio::run::u64, clio::run::u64> inode_stored_seq_;

  // ---- public-handler building blocks (hash_fs_runtime.cc) ----
  /**
   * Stat the inode a row names.
   * @param parent packed id of the directory holding the row (0 for "/")
   * @param name its name there (to repair a directory lost to a crash)
   * @param e the row
   * @param resp receives the attributes
   */
  clio::run::TaskResume StatRow(clio::run::u64 parent,
                                const std::string &name, const InodeRow &e,
                                FsResp &resp);
  /**
   * Count one more link on an inode, ahead of a new name.
   * @param id the inode
   * @param name the name, for the log
   * @param held the directory (packed) and leaf of the name the caller found
   *        the inode by: one the inode counts as removed came back with a
   *        lost node, and is counted again (#1677)
   * @param made the same of the new name
   * @param nr receives the owner's answer; rc_ != 0: the caller must not
   *        add the name
   */
  clio::run::TaskResume AddLink(
      clio::run::u64 id, const std::string &name,
      const std::pair<clio::run::u64, std::string> &held,
      const std::pair<clio::run::u64, std::string> &made, FsResp &nr);
  /**
   * Take back a rename's destination row because its source row could not
   * be removed: give the replaced name back, or remove the row.
   * @param dp packed id of the destination's directory
   * @param leaf the destination's name
   * @param id the inode being renamed
   * @param ir the reply of the destination's insert
   * @param back receives the outcome; rc_ 0: the destination is as it was
   */
  clio::run::TaskResume MoveBackDest(clio::run::u64 dp,
                                     const std::string &leaf,
                                     clio::run::u64 id, const FsResp &ir,
                                     FsResp &back);
  /**
   * Record in a directory's inode the name it is reached by.
   * @param id the directory
   * @param parent its parent directory
   * @param leaf its name there
   */
  clio::run::TaskResume SetDirParent(clio::run::u64 id, clio::run::u64 parent,
                                     const std::string &leaf);
  /**
   * The two row changes of a directory rename: insert the new name, remove
   * the old one; if the second fails, take the first back.
   * @param src source path
   * @param dst destination path
   * @param sp packed id of the source's directory
   * @param dp packed id of the destination's directory
   * @param id the directory being renamed (its source row is leaving)
   * @param victim the empty, sealed directory at the destination, or 0
   * @param replaced OUT whether the victim lost its name for good
   * @param ir OUT the reply of the destination's insert
   * @param rc OUT 0 or an errno
   */
  clio::run::TaskResume MoveDirRow(const std::string &src,
                                   const std::string &dst, clio::run::u64 sp,
                                   clio::run::u64 dp, clio::run::u64 id,
                                   clio::run::u64 victim, bool &replaced,
                                   FsResp &ir, int &rc);
  /**
   * Rename a non-directory (row move + nlink bookkeeping).
   * @param src source path
   * @param dst destination path
   * @param sp packed id of the source's directory
   * @param dp packed id of the destination's directory
   * @param se the source row
   * @param rc OUT 0 or an errno (EBUSY: crossed another rename, retry)
   */
  clio::run::TaskResume RenameFile(const std::string &src,
                                   const std::string &dst, clio::run::u64 sp,
                                   clio::run::u64 dp, const InodeRow &se,
                                   int &rc);
  /**
   * Rename a directory: one row moves; its subtree stays where it is (its
   * table is keyed by the directory's id, not its path).
   * @param src source path
   * @param dst destination path
   * @param sp packed id of the source's directory
   * @param dp packed id of the destination's directory
   * @param se the source row
   * @param rc OUT 0 or an errno (EBUSY: crossed another rename, retry)
   */
  clio::run::TaskResume RenameDir(const std::string &src,
                                  const std::string &dst, clio::run::u64 sp,
                                  clio::run::u64 dp, const InodeRow &se,
                                  int &rc);
  /**
   * Rename between two spellings of one name (same directory, same key):
   * the row stays, only its spelling changes.
   * @param src source path
   * @param dst destination path (same key as src)
   * @param dir packed id of the directory
   * @param se the row
   * @param rc OUT 0 or an errno
   */
  clio::run::TaskResume RespellName(const std::string &src,
                                    const std::string &dst, clio::run::u64 dir,
                                    const InodeRow &se, int &rc);
  /**
   * Remove an empty directory: seal its blocks, drop them, remove its row,
   * then drop its inode.
   * @param parent packed id of its parent
   * @param leaf its name
   * @param expect its id (0 = whatever is there)
   * @param rc 0, ENOTEMPTY, ENOENT, ENOTDIR, EBUSY or EIO
   */
  clio::run::TaskResume RemoveDir(clio::run::u64 parent,
                                  const std::string &leaf,
                                  clio::run::u64 expect, int &rc);
  /**
   * Drop a replaced/unlinked entry's link on its inode home.
   * @param packed inode id
   * @param name the name that went away (the inode stops mirroring under
   *        it); empty for a link that had no name of its own
   * @param ver when not null, receives the name version of the change
   *        (NameVersionOf the owner's reply)
   * @param flags kNlink*
   * @param dir packed id of the directory the name was removed from (0:
   *        none). The inode's purge waits until that removal is durable
   *        (#1657).
   * @param leaf the entry's name in `dir`
   */
  clio::run::TaskResume UnlinkInode(clio::run::u64 packed,
                                    const std::string &name,
                                    clio::run::u64 *ver = nullptr,
                                    clio::run::u32 flags = 0,
                                    clio::run::u64 dir = 0,
                                    const std::string &leaf = std::string());

  /** One reserved append range of a file this container owns. */
  struct AppendRange {
    clio::run::u64 len_ = 0;
    bool committed_ = false;
    clio::run::u64 reserved_ms_ = 0;
  };
  /** A file's open append reservations, by offset. */
  struct AppendRanges {
    clio::run::u64 end_ = 0;  ///< next offset to reserve
    std::map<clio::run::u64, AppendRange> ranges_;
  };
  /**
   * Drop the committed (or expired) prefix of a file's reservations.
   * @param r the file's reservations (append_mu_ held)
   * @param now_ms steady ms
   * @param frontier receives the new published size
   * @return true when it advanced
   */
  bool AdvanceAppendFrontierLocked(AppendRanges &r, clio::run::u64 now_ms,
                                   clio::run::u64 *frontier);
  /** Guards append_ranges_ (never held across a wait). */
  std::mutex append_mu_;
  std::unordered_map<clio::run::u64, AppendRanges> append_ranges_;

  // ---- daemon leases (fs_lease.h) ----
  /** One daemon's state at this container (lease_mu_). */
  struct DaemonLeases {
    clio::run::u64 last_seen_ms_ = 0;    ///< its last lease call or poll
    clio::run::u64 acked_ = 0;           ///< highest revoke seq it applied
    /** The daemon's process (TaskId pid_/node_id_ of its polls): a change
     *  that came from it (subtasks keep the root's TaskId) does not wait
     *  for its ack -- its own kernel takes the change from the reply. */
    clio::run::u32 pid_ = 0;
    clio::run::u32 node_ = 0;
    std::vector<LeaseRevoke> queue_;     ///< revokes not yet acked, by seq
  };
  /** Holders of one item: daemon -> lease end (steady ms). */
  using LeaseHolders = std::unordered_map<clio::run::u64, clio::run::u64>;
  /**
   * Queue a revoke for a daemon (lease_mu_ held).
   * @param daemon the daemon
   * @param kind RevokeKind
   * @param id inode / directory id
   * @param name kRevokeEntry: the name
   * @param until the revoked lease's end: past it nobody waits for the ack
   * @param owe false: the change that queued it does not wait for its ack
   *        (a directory's mtime and size after a change to its entries)
   */
  void QueueRevokeLocked(clio::run::u64 daemon, clio::run::u32 kind,
                         clio::run::u64 id, const std::string &name,
                         clio::run::u64 until, bool owe = true);
  /**
   * Drop the revokes a daemon acked, or whose lease ran out (lease_mu_).
   * @param d the daemon
   * @param now SteadyMs()
   */
  static void PruneRevokesLocked(DaemonLeases &d, clio::run::u64 now);
  /**
   * Whether any of `seqs` is still owed an ack (lease_mu_ held; prunes what
   * is settled).
   * @param seqs revoke sequence numbers, ascending
   * @param pid,node the waiting task's origin: that daemon is not waited for
   * @return true if the caller must keep waiting
   */
  bool RevokesPendingLocked(const std::vector<clio::run::u64> &seqs,
                            clio::run::u32 pid, clio::run::u32 node);
  /**
   * Forget a daemon that left or went silent (lease_mu_ held).
   * @param daemon the daemon
   */
  void DropDaemonLocked(clio::run::u64 daemon);
  /**
   * Take a poll's acks and collect what to deliver (lease_mu_ held).
   * @param daemon the daemon
   * @param ack its ack
   * @param out out: the revokes to deliver
   */
  void CollectRevokesLocked(clio::run::u64 daemon, clio::run::u64 ack,
                            std::vector<LeaseRevoke> *out);
  /**
   * Grant, extend or release one daemon's kLeaseName (lease_mu_ held).
   * @param task the request (kind_ kLeaseName; granted_ms_ out)
   * @param now steady ms
   * @return 0 or an errno
   */
  clio::run::u32 NameLeaseLocked(LeaseTask *task, clio::run::u64 now);
  /**
   * Drop kLeaseName grants that ended (lease_mu_ held).
   * @param now steady ms
   */
  void PruneNameLeasesLocked(clio::run::u64 now);
  /**
   * Revoke the holders of one name's kLeaseName (lease_mu_ held).
   * @param dir directory
   * @param key canonical name
   * @param now steady ms
   */
  void RevokeNameLeaseLocked(clio::run::u64 dir, const std::string &key,
                             clio::run::u64 now);
  /**
   * Tell the daemons holding pages of a file whose data somebody else changed
   * since they read them.
   * @param id the file's packed id
   * @param mark its mark as this container knows it
   */
  void CheckPageWatch(clio::run::u64 id, const clio::cte::fs::DataMark &mark);
  /**
   * Grant or extend a daemon's kLeasePages, and check them against the files'
   * homes: a change that did not reach this container is found here.
   * @param daemon the daemon
   * @param client the daemon as DataMark names it
   * @param ids the files
   * @param seen ForeignTo(client) of the one file just opened; ~0: a renewal
   */
  clio::run::TaskResume WatchPages(clio::run::u64 daemon,
                                   clio::run::u64 client,
                                   std::vector<clio::run::u64> ids,
                                   clio::run::u64 seen);
  /** Drop kLeasePages that ran out (lease_mu_ held). */
  void PrunePageWatchLocked(clio::run::u64 now);
  std::mutex lease_mu_;  ///< guards the members below (a leaf lock)
  std::unordered_map<clio::run::u64, DaemonLeases> daemons_;
  std::unordered_map<clio::run::u64, LeaseHolders> attr_leases_;   ///< by id
  /** By id: attribute leases left covering only "it has no extended
   *  attributes" after a kRevokeStat. */
  std::unordered_map<clio::run::u64, LeaseHolders> xattr_leases_;
  std::unordered_map<clio::run::u64, LeaseHolders> entry_leases_;  ///< by dir
  /** One daemon's kLeasePages on a file. */
  struct PageWatch {
    clio::run::u64 client_ = 0;  ///< the daemon as DataMark names it
    clio::run::u64 until_ = 0;   ///< lease end (steady ms)
    clio::run::u64 seen_ = 0;    ///< ForeignTo(client_) its pages reflect
  };
  /** kLeasePages holders: file -> daemon -> watch. */
  std::unordered_map<clio::run::u64,
                     std::unordered_map<clio::run::u64, PageWatch>>
      page_watch_;
  std::atomic<bool> page_watch_live_{false};  ///< page_watch_ was ever used
  /** kLeaseName holders: dir -> canonical name -> holders. */
  std::unordered_map<clio::run::u64,
                     std::unordered_map<std::string, LeaseHolders>>
      name_leases_;
  /** One kLeaseName grant, in grant order (all leases share one length,
   *  so the front ends first): PruneNameLeasesLocked drops expired ones. */
  struct NameLeaseEnd {
    clio::run::u64 until_ = 0;   ///< lease end (steady ms)
    clio::run::u64 dir_ = 0;     ///< directory
    clio::run::u64 daemon_ = 0;  ///< holder
    std::string key_;            ///< canonical name
  };
  std::deque<NameLeaseEnd> name_lease_ends_;
  /** Revokes each running task queued, until it takes them (lease_mu_). */
  std::unordered_map<const clio::run::Task *, std::vector<clio::run::u64>>
      task_revokes_;
  /** Last revoke queued (RevokeMark). */
  std::atomic<clio::run::u64> revoke_seq_{0};
  /** Any lease was ever granted here: off, the Bump hooks skip the lock. */
  std::atomic<bool> leases_live_{false};
};

/** ShardOp codes (see Runtime::ExecShardOp). */
enum FsShardOp : clio::run::u32 {
  kTableInsert = 2,      ///< insert / replace a row
  kTableRemove = 3,      ///< remove / mark / restore a row
  kTableCreate = 4,      ///< create a directory's table block 0
  kTableSeal = 5,        ///< seal (rmdir) or unseal one block
  kTableRespell = 6,     ///< change the spelling of a row
  kTableFetch = 7,       ///< send a block and register the caller for pushes
  kTablePush = 8,        ///< apply a home's deltas to cached blocks
  kTableInstall = 9,     ///< take over a block split off another home
  kTableDrop = 10,       ///< delete a sealed block (rmdir)
  kShardInodeStat = 11,  ///< stat an inode (req.b_ != 0: register req.a_ for pushes)
  kShardInodeOpen = 12,  ///< open an inode (handle)
  kShardInodeNlink = 13, ///< add to an inode's link count
  kShardInodeSetAttr = 14,  ///< chmod / chown / utimens
  kShardInodeTruncate = 15, ///< truncate an inode
  kShardInodeXattr = 16,    ///< xattr get/set/list/remove
  kShardPurgeDrain = 17,    ///< periodic: purge dead inodes' data
  kShardPurgeLocal = 18,    ///< drop this container's pages of a batch of ids
  // 19 is reserved (formerly kShardRepublish, removed with the peer name
  // catch-up). Not renumbered: kShardInodePush and kTableStandInFetch follow
  // it on the wire.
  kShardInodePush = 20,     ///< apply an inode home's attribute push
  kTableStandInFetch = 21,  ///< send the block this container served as a stand-in (#1322)
  kTableLoadBlocks = 22,    ///< load a group of a directory's blocks into this container's cache
  kShardInodeCreate = 23,   ///< store a new file's record, keep it resident and open it
  kShardInodeDiscard = 24,  ///< undo kShardInodeCreate: close its handle, drop its record
  // 25, 26 are reserved (formerly the shared-memory namespace's drain and
  // id refill, removed with it). Not renumbered.
  // 27 was kTableMirrorRam (the successor RAM mirror, removed): not reused.
  kTableBgImage = 28,       ///< periodic: write deferred block images to the CTE
  kTableTnFlush = 29,       ///< send queued tag-name ops (FlushNames), in order
  kShardRenew = 30,         ///< renew a holder's registrations for current copies
  kShardRenewTick = 31,     ///< periodic: renew this node's copies before they expire
  kShardSysTags = 40,       ///< periodic: find system tags and records missed at start
  kShardTrust = 41,         ///< may this node's "I have no copy" be relied on?
  kShardPurgeHeld = 32,     ///< periodic: probe and purge held inodes (#1657)
  kTableBgFlush = 33,       ///< periodic: write the blocks whose last write failed
};

/** Insert flags (FsReq::flags_ of kTableInsert). */
enum : clio::run::u32 {
  kInsExcl = 1u,         ///< fail EEXIST when the name exists
  kInsReplace = 2u,      ///< replace an existing non-directory (rename)
  kInsReplaceDir = 4u,   ///< replace an existing (retired) directory row
  kInsFailBusy = 8u,     ///< EBUSY instead of waiting on a busy name/dir
  kInsNewInode = 16u,    ///< the caller stored the new inode's record (req.id_)
  kInsPending = 32u,     ///< insert invisible (mkdir reservation)
  kInsCommit = 64u,      ///< make a pending row live
  kInsNoTagName = 128u,  ///< do not publish the name (rename publishes once)
  /** The block's home also creates and opens the new file inode (req.id_,
   *  req.mode_) before inserting, in the same request: one round trip for a
   *  create whose inode lives with its name. The open goes back in
   *  FsResp::opened_; on any failure the home takes the inode back. */
  kInsCreateOpen = 256u,
  /** Only when the row names inode req.a_ (else ENOENT): a rename that
   *  cannot finish gives the replaced name back. */
  kInsSwap = 512u,
};

/** Link count flags (FsReq::flags_ of kShardInodeNlink). */
enum : clio::run::u32 {
  /** Undoes a link that never got, or no longer needs, a name of its own (see
   *  ChangeLinks). */
  kNlinkTakeBack = 1u,
};

/** Discard flags (FsReq::flags_ of kShardInodeDiscard). */
enum : clio::run::u32 {
  /** Close the handle only: the inode's name may be on disk (#1671). */
  kDiscardKeepRecord = 1u,
};

/** Remove flags (FsReq::flags_ of kTableRemove). */
enum : clio::run::u32 {
  kRmNonDir = 1u,        ///< EISDIR if the row names a directory
  kRmDirOnly = 2u,       ///< ENOTDIR if the row does not name a directory
  kRmMarkLeaving = 4u,   ///< only mark the row leaving (two-phase remove)
  kRmRestore = 8u,       ///< make a leaving row live again (abort)
  kRmFailBusy = 16u,     ///< EBUSY instead of waiting on a busy name
  kRmNoTagName = 32u,    ///< do not publish the removal (rename publishes once)
  /** Change nothing: rc 0 iff the row is live (and names req.id_ when it
   *  is set). An authoritative read at the block's home. With kRmFailBusy,
   *  EBUSY when req.id_'s row is in the middle of a change, and EAGAIN
   *  (kNoTableBlock) when there is no block: that is not "no such name". */
  kRmProbe = 64u,
};

/** Answer of a careful probe (kRmProbe | kRmFailBusy) that found no block: the
 *  directory is gone, or a stand-in cannot see the lost node's copy. */
constexpr int kNoTableBlock = EAGAIN;

/** Attribute-change flags (FsReq::flags_ of kShardInodeSetAttr). */
enum : clio::run::u32 {
  kSetAtime = 1u,        ///< atime := req.a_
  kSetMtime = 2u,        ///< mtime := req.b_
  kSetAtimeNow = 4u,     ///< atime := now (the home's clock)
  kSetMtimeNow = 8u,     ///< mtime := now (the home's clock)
  kSetUid = 16u,         ///< uid := req.uid_
  kSetGid = 32u,         ///< gid := req.gid_
  kSetMode = 64u,        ///< mode := req.mode_
  /** A read: advance atime by the relatime rule, never ctime (see
   *  InodeSetAttr). Set from the UtimensTask flag kUtimensAccess. */
  kAccessTouch = 512u,
  kAccessStrict = 1024u, ///< with kAccessTouch: strictatime, always move
  /** A directory moved: parent_ := req.b_, parent_key_ := req.str_. */
  kSetParent = 2048u,
};

/** Table-create flags (FsReq::flags_ of kTableCreate). */
enum : clio::run::u32 {
  /** Create block 0 only if it is missing (a crash between rmdir's halves
   *  left the parent's row but not the table). */
  kCreateRepair = 1u,
};

/** xattr sub-ops (FsReq::type_ of kShardInodeXattr). */
enum : clio::run::u32 {
  kXattrGet = 1u, kXattrSet = 2u, kXattrList = 3u, kXattrRemove = 4u,
};

/** Internal "try again" result of an entry mutation that must wait. */
static constexpr int kFsRetry = -1;
/** A mutation reached a block that no longer holds the name (it split or
 *  its home moved): the caller re-walks and resends. */
static constexpr int kFsRedirect = 0x10000;
/** A combined create-and-insert (kInsCreateOpen) the home could not do as one
 *  step (it does not own the new id): nothing was stored or inserted; the
 *  sender uses the two-step create. */
static constexpr int kFsNoCombine = 0x10001;
/** An inode op reached a container that does not own the inode in its own
 *  view of membership: the caller already sees it as the stand-in for a
 *  dead home, and this node has not declared that death yet (each node
 *  declares it on its own, ~0.5 s apart). CallShard reports it as a lost
 *  node, so callers that retry on one ask again; never ENOENT. */
static constexpr int kFsNotOwnerYet = 0x10002;
/** A create whose new id already has a record or pages (#1727): nothing was
 *  stored; the creator takes another id. */
static constexpr int kFsIdTaken = 0x10003;

/**
 * Add one finished task to the per-method timing totals that
 * CLIO_HASH_FS_STATS_S logs (handler time and revoke-before-ack wait).
 * @param key the method id, or 100 + the shard op for ShardOp
 * @param handler_us time in the handler
 * @param revoke_us time waiting for revoke acks after it
 * @param container this container's id, for the log line
 */
void RecordMethodTime(clio::run::u32 key, clio::run::u64 handler_us,
                      clio::run::u64 revoke_us, clio::run::u32 container);

/** Microseconds on the steady clock, for the method timing above. */
clio::run::u64 MethodClockUs();

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FILESYSTEM_RUNTIME_H_
