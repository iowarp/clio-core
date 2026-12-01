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
 * single_fs runtime: the owner of one node's namespace segment and of its
 * durable state on the node's core pool (single_fs/DESIGN.md, 2.2).
 *
 * Create formats the segment, recovers the namespace from the core (the
 * last checkpoint, the journal after it), and publishes the segment to
 * clients. The periodic Drain moves op records from the ring into journal
 * chunks, makes them durable when a Sync asks, checkpoints when due, deletes
 * the data of freed files, and rebuilds the segment after a client died
 * holding the writer lock. Nothing here talks to another node.
 */
#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_

#include <atomic>
#include <cerrno>
#include <deque>
#include <string>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/single_fs/sfs_format.h>
#include <clio_cte/single_fs/sfs_ns.h>
#include <clio_cte/single_fs/single_fs_client.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::single_fs {

/** single_fs container: formats, recovers, drains and repairs the segment. */
class Runtime : public clio::run::Container {
 public:
  using CreateParams = SingleFsConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override = default;

  /**
   * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
   * Every method is explicit.
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(
      const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    if (task == nullptr) {
      return clio::run::TaskStat();
    }
    switch (task->method_) {
      case Method::kDrain:
        return cost::Fixed(10, 20.0f);  // periodic: ring, journal, checkpoint
      case Method::kSync:
        return cost::Fixed(10, 50.0f);  // waits for the journal
      case Method::kCreate:
        return cost::ContainerCreate();  // formats and recovers the segment
      case Method::kDestroy:
        return cost::ContainerDestroy();
      case Method::kMonitor:
        return cost::Fixed(5, 10.0f);
      default:
        return cost::Metadata();
    }
  }

  // ---- Method handlers ----
  /** Format the node's segment, recover it from the core, publish it. */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  /** Detach the segment (the owner destroys it). */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  /** No-op monitor. */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  /** Periodic: flush, sync, checkpoint and repair (see the file comment). */
  clio::run::TaskResume Drain(clio::run::shared_ptr<DrainTask> &task);
  /** Wait until the journal is durable through the task's seq. */
  clio::run::TaskResume Sync(clio::run::shared_ptr<SyncTask> &task);
  /**
   * Run one namespace primitive on this instance (hash_fs's remote call).
   * The primitive's errno is returned in err_.
   * @param task the op and its arguments
   * @return the coroutine
   */
  clio::run::TaskResume NsOp(clio::run::shared_ptr<NsOpTask> &task);

  // ---- Container virtuals (autogen/single_fs_lib_exec.cc) ----
  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  clio::run::TaskResume Run(
      clio::run::u32 method,
      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void LocalLoadTask(clio::run::u32 method,
                     clio::run::DefaultLoadArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(
      clio::run::u32 method, clio::run::DefaultLoadArchive &archive) override;
  void LocalSaveTask(clio::run::u32 method,
                     clio::run::DefaultSaveArchive &archive,
                     clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void AggregateOut(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
      const clio::run::shared_ptr<clio::run::Task> &replica_task) override;
  void AggregateIn(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
      const clio::run::shared_ptr<clio::run::Task> &member_task) override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                clio::run::shared_ptr<clio::run::Task> &task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(
      clio::run::u32 method, clio::run::LoadTaskArchive &archive) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(
      clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig,
      bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(
      clio::run::u32 method) override;

 private:
  /** Yield between retries of an NsOp that found the op log full (us). */
  static constexpr double kNsOpRetryUs = 200.0;
  /** Destroy's poll while tasks are still inside the segment (us). */
  static constexpr double kStopPollUs = 1000.0;

  /** Set by Destroy: no Drain or NsOp starts on the segment any more. */
  std::atomic<bool> stopping_{false};
  /** Drain and NsOp bodies inside the segment: Destroy unmaps it only once
   *  this is 0 (a drain suspended mid-flush resumes into the segment). */
  std::atomic<int> view_users_{0};
  /** Holds one view_users_ count for a scope. */
  struct ViewUse {
    std::atomic<int> *n_;
    explicit ViewUse(std::atomic<int> *n) : n_(n) { n_->fetch_add(1); }
    ~ViewUse() { n_->fetch_sub(1); }
    ViewUse(const ViewUse &) = delete;
    ViewUse &operator=(const ViewUse &) = delete;
  };

  /**
   * Run the task's primitive against the namespace once.
   * @param t the task (its OUT fields are set)
   * @return the primitive's errno
   */
  int RunNsOp(NsOpTask *t);

  /** A journal chunk on the core: its number and the last seq it holds. */
  struct ChunkRef {
    clio::run::u64 no_;
    clio::run::u64 last_seq_;
  };

  /** What FetchDurable read back from the core. */
  struct DurableScan {
    bool ok_ = false;                 ///< every read the scan needed worked
    bool have_sb_ = false;            ///< a valid superblock was found
    format::SuperBlock sb_;           ///< the superblock recovered from
    /** The other superblock copy, older than sb_, whose checkpoint is kept
     *  as the fallback (have_prev_ when it exists). */
    bool have_prev_ = false;
    format::SuperBlock prev_sb_;
    /** The newer superblock's checkpoint was missing or failed its check:
     *  recovery fell back to the older copy. */
    bool fell_back_ = false;
    format::SuperBlock broken_sb_;    ///< the newer copy, when fell_back_
    clio::run::u64 next_chunk_ = 0;   ///< first chunk number not on the core
    std::deque<ChunkRef> chunks_;     ///< the journal chunks found
    ns::DurableImage img_;            ///< the image the segment is rebuilt from
  };

  /**
   * Format this pool's segment (not yet published to clients).
   * @param pool the pool the segment serves
   * @return true when the segment is formatted or attached
   */
  bool FormatSegment(const clio::run::PoolId &pool);
  /**
   * Publish the segment's locator in the metadata directory, with the core
   * pool it stores through. Called once the segment is recovered.
   * @param pool the pool the segment serves
   * @return true when published
   */
  bool PublishLocator(const clio::run::PoolId &pool);
  /**
   * Get or create the journal and checkpoint tags on the core.
   * @param ok receives false when a tag could not be made
   * @return the coroutine
   */
  clio::run::TaskResume EnsureTags(bool *ok);
  /**
   * Read the superblock, checkpoint and journal chunks from the core into
   * scan_ (the image the segment is rebuilt from).
   * @return the coroutine
   */
  clio::run::TaskResume FetchDurable();
  /**
   * Read the checkpoint a superblock names into scan_.img_.checkpoint_ and
   * check it.
   * @param sb the superblock
   * @param status 0 loaded; 1 missing or failing its check (another copy may
   *        do); 2 the core could not answer
   * @return the coroutine
   */
  clio::run::TaskResume LoadCheckpoint(const format::SuperBlock &sb,
                                       int *status);
  /**
   * Recovery: delete checkpoint parts neither kept checkpoint names, and
   * journal chunks before the first one recovery read. A crash between a
   * superblock write and the deletes that follow it leaves them behind.
   * @return the coroutine
   */
  clio::run::TaskResume PruneDurableLeftovers();
  /**
   * Startup recovery: fetch the durable state, rebuild the segment from it,
   * and take over its journal numbering.
   * @param ok receives false when recovery failed
   * @return the coroutine
   */
  clio::run::TaskResume Recover(bool *ok);
  /**
   * Move the op ring's next records into one journal chunk on the core, then
   * consume them. The data of files freed by those records is deleted.
   * @return the coroutine
   */
  clio::run::TaskResume FlushJournal();
  /**
   * Make the journal durable when a Sync asks for it, or when the periodic
   * sync is due.
   * @return the coroutine
   */
  clio::run::TaskResume SyncJournal();
  /**
   * Write a checkpoint when the records since the last one, or the time, say
   * it is due.
   * @return the coroutine
   */
  clio::run::TaskResume CheckpointIfDue();
  /**
   * Write one checkpoint: the parts, then the superblock, then the journal
   * chunks it covers are deleted.
   * @return the coroutine
   */
  clio::run::TaskResume WriteCheckpoint();
  /**
   * Repair the segment: reap dead processes' registrations every period, and
   * rebuild the tables when a dead writer holds the lock.
   * @return the coroutine
   */
  clio::run::TaskResume RepairIfDue();
  /**
   * Delete the data tags of files freed by the given records.
   * @param ids the freed regular files' inode ids
   * @return the coroutine
   */
  clio::run::TaskResume FreeFileData(std::vector<clio::run::u64> ids,
                                     int crash_point = 0);
  /**
   * Finish the pending trims (files with hw_ > size): delete the pages past
   * the size, zero the tail of the last page, sync the data tag, and log the
   * trim. Each file is skipped while a live holder has its size lock.
   * Recovery runs it before publishing; repair after releasing dead holders.
   */
  clio::run::TaskResume FinishTrims();
  /**
   * Trim one file (FinishTrims' body for one file; size lock held).
   * @param id the file's id
   * @param size its size
   * @param hw its stale-extent bound (known)
   */
  clio::run::TaskResume TrimOne(clio::run::u64 id, clio::run::u64 size,
                                clio::run::u64 hw);
  /**
   * Delete the data of queued frees whose record is durable in the journal
   * (a free is never applied to data before the journal says it happened).
   * @return the coroutine
   */
  clio::run::TaskResume FreeDurableData();
  /**
   * Delete the data tag of every minted inode id that the recovered
   * namespace does not hold: a free that became durable before a crash
   * whose delete never ran. Ids are never reused, so this finds them all.
   * @return the coroutine
   */
  clio::run::TaskResume GcLeakedData();
  /**
   * Queue the files the last rebuild freed as orphans. They wait for the
   * journal to be durable through the pushed seq, as any free does.
   */
  void QueueOrphans();
  /**
   * Freed regular files among records after a seq, with the seq of each.
   * @param bytes record images (a journal payload or ring copy)
   * @param after_seq only records with a larger seq count
   * @param freed receives (seq, inode id) pairs
   */
  static void CollectFreedFiles(
      const std::string &bytes, clio::run::u64 after_seq,
      std::vector<std::pair<clio::run::u64, clio::run::u64>> *freed);
  /** @return the ids of the (seq, id) pairs. */
  static std::vector<clio::run::u64> IdsOf(
      const std::vector<std::pair<clio::run::u64, clio::run::u64>> &freed);
  SingleFsConfig config_;
  std::string segment_name_;
  ns::View ns_view_;                      ///< the segment this runtime owns
  clio::run::PoolId core_pool_ = clio::run::PoolId::GetNull();
  clio::cte::core::Client core_;          ///< the node's core pool
  clio::cte::core::TagId journal_tag_ = clio::cte::core::TagId::GetNull();
  clio::cte::core::TagId ckpt_tag_ = clio::cte::core::TagId::GetNull();
  clio::run::u64 pool_u64_ = 0;           ///< this pool's id (tag names)
  Client client_;                         ///< this pool: its periodic tasks

  // ---- journal state (lock-free: only the drain and recovery touch it) ----
  clio::run::u64 next_chunk_ = 0;         ///< number of the next chunk to write
  clio::run::u64 flushed_seq_ = 0;        ///< last seq in a chunk on the core
  std::atomic<clio::run::u64> durable_seq_{0};  ///< journal durable through this seq (read by Sync)
  std::atomic<bool> sync_requested_{false};     ///< a Sync waits: sync now
  std::deque<ChunkRef> chunks_;           ///< journal chunks on the core
  clio::run::u64 ckpt_seq_ = 0;           ///< seq of the current checkpoint
  clio::run::u32 ckpt_parts_ = 0;         ///< its parts
  /** The checkpoint before it, kept (with the journal after it) so that a
   *  current checkpoint lost or damaged on the core can be recovered from
   *  the older superblock copy. 0: none. */
  clio::run::u64 prev_ckpt_seq_ = 0;
  clio::run::u32 prev_ckpt_parts_ = 0;
  clio::run::u64 super_gen_ = 0;          ///< generation of the superblock
  clio::run::u64 last_ckpt_ns_ = 0;       ///< when the last checkpoint ran
  clio::run::u64 last_sync_ns_ = 0;       ///< when the journal was last synced
  clio::run::u64 last_repair_ns_ = 0;     ///< when RepairIfDue last ran
  clio::run::u32 flushed_records_ = 0;    ///< records the last drain flushed
  DurableScan scan_;                      ///< the last FetchDurable result
  /** Frees waiting for the journal: (seq of the freeing record, inode id). */
  std::deque<std::pair<clio::run::u64, clio::run::u64>> pending_frees_;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
