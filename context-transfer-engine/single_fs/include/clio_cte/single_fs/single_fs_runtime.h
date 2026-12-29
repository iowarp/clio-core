/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file single_fs_runtime.h
 * The single_fs container: owns the filesystem (single_fs::Fs) of its pool
 * and serves each OpTask on it.
 *
 * Fs talks to the CTE core synchronously (it waits on core futures), and a
 * runtime worker must never block. So every Fs call runs on the container's
 * own executor threads while the task yields its worker until the call is
 * done.
 */

#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/single_fs/change_log.h>
#include <clio_cte/single_fs/fs.h>
#include <clio_cte/single_fs/single_fs_client.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace clio::cte::single_fs {

/** A fixed pool of threads running blocking Fs calls off the workers. */
class Executor {
 public:
  ~Executor() { Stop(); }
  /** Start `n` threads (idempotent). */
  void Start(size_t n);
  /** Finish queued jobs and join the threads. */
  void Stop();
  /** Queue a job. */
  void Submit(std::function<void()> job);

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> jobs_;
  std::vector<std::thread> threads_;
  bool stop_ = false;
};

class Runtime : public clio::run::Container {
 public:
  using CreateParams = SingleFsConfig;  // required by CLIO_TASK_CC

  Runtime() = default;
  ~Runtime() override;

  clio::run::TaskStat GetTaskStats(
      const clio::run::Task *task) const override {
    namespace cost = clio::run::cost;
    if (task == nullptr) return clio::run::TaskStat();
    switch (task->method_) {
      case Method::kOp: {
        const auto *t = static_cast<const OpTask *>(task);
        const auto op = static_cast<SingleFsOp>(t->op_);
        if (op == SingleFsOp::kRead) return cost::Data(t->n_);
        if (op == SingleFsOp::kWrite || op == SingleFsOp::kAppend) {
          return cost::Data(t->data_.size());
        }
        if (op == SingleFsOp::kFsync) return cost::DeviceSync();
        return cost::Fixed(15, 25.0f);
      }
      case Method::kCreate:
        return cost::ContainerCreate();
      case Method::kDestroy:
        return cost::ContainerDestroy();
      default:
        return cost::Fixed(5, 10.0f);
    }
  }

  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  clio::run::TaskResume Op(clio::run::shared_ptr<OpTask> &task);

  // ---- autogen (src/autogen/single_fs_lib_exec.cc) ----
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

 protected:
  /**
   * Prepare the filesystem before it mounts, on an executor thread. A module
   * built on this container (shm_singlefs) connects its store here.
   * @param fs the constructed, not yet mounted filesystem
   */
  virtual void PrepareFs(Fs *fs) { (void)fs; }

 private:
  /** Run one operation on the filesystem (on an executor thread). */
  void Execute(OpTask *t);
  /** Note a finished operation that changed a file's data (changes_). */
  void NoteChange(const OpTask &t);
  /** Wait until others changed files the asking mount may cache (kWatch). */
  clio::run::TaskResume Watch(clio::run::shared_ptr<OpTask> &task);
  /** Run a read, write or append. @return 0 or an errno */
  int ExecuteIo(OpTask *t);
  /**
   * Run a read of the namespace: lookup, resolve, getattr, getxattr.
   * @param t the operation
   * @param cached answer only from memory, without ever waiting: for a call
   *        on a worker, which must not block
   * @return false if this is no such operation, or waiting is needed
   */
  bool ExecuteRead(OpTask *t, bool cached);

  Client client_;  ///< this pool's client (set by the generated Init)
  SingleFsConfig config_;
  /** Identifies this mount to clients (OpTask::mount_). */
  clio::run::u64 mount_ = 0;
  std::unique_ptr<Fs> fs_;
  bool unmounted_ = false;  ///< Destroy unmounted fs_
  ChangeLog changes_;       ///< who changed files' data
  Executor exec_;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_RUNTIME_H_
