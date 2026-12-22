/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 */

#ifndef BDEV_RUNTIME_H_
#define BDEV_RUNTIME_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/comutex.h>
#include "bdev_client.h"
#include "bdev_tasks.h"
#include <clio_runtime/bdev/transports/bdev_transport.h>
#include <vector>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace clio::run::bdev {

/**
 * Runtime container for bdev operations
 */
class Runtime : public clio::run::Container {
 public:
  // Required typedef for CLIO_TASK_CC macro
  using CreateParams = clio::run::bdev::CreateParams;
  
  Runtime() : bdev_type_(BdevType::kFile),
              total_reads_(0), total_writes_(0),
              total_bytes_read_(0), total_bytes_written_(0) {
    start_time_ = std::chrono::high_resolution_clock::now();
  }
  ~Runtime() override;

  /**
   * Get live task statistics for this task instance (every bdev method).
   * Read/Write scale with their length at this bdev type's device rate;
   * every other method returns an explicit constant.
   * @param task the task to estimate
   * @return the task's cost features
   */
  clio::run::TaskStat GetTaskStats(const clio::run::Task *task) const override;

  /**
   * Inline execution (Container::InlineOp) for kAllocateBlocks ONLY.
   *
   * The AllocateBlocks handler is a pure in-memory allocator call
   * (StandardBlockAllocator: per-worker-id free-list shards + atomic heap
   * bump) with no I/O and no co_await, and it already runs on whatever
   * worker the router picks — so calling it directly from another module's
   * worker (with THAT worker's id) is the same concurrency pattern the task
   * path exercises today. Skipping the task round trip removes the dominant
   * per-op cost of fresh-blob small writes.
   *
   *   method: Method::kAllocateBlocks
   *   in:     clio::run::u64*                     (bytes to allocate)
   *   out:    std::vector<clio::run::bdev::Block>* (blocks; appended)
   *
   * Returns false for every other method, and ALSO on allocation failure
   * (ENOSPC) — the caller then falls back to the task path, which fails the
   * same way but keeps a single error-reporting surface. kNoop bdevs report
   * success with no blocks, matching the task handler.
   *
   * An allocation that needs a blocking backing step first (a file to grow,
   * a RAM mapping to populate) also returns false, so the task path does
   * that step off the worker while the task yields. kInlineAllocateBlocksBlocking
   * does it in place instead, for callers that cannot fall back.
   */
  bool InlineOp(clio::run::u32 method, void *in, void *out) override;

  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);
  clio::run::TaskResume AllocateBlocks(clio::run::shared_ptr<AllocateBlocksTask> &task);
  clio::run::TaskResume FreeBlocks(clio::run::shared_ptr<FreeBlocksTask> &task);
  clio::run::TaskResume Write(clio::run::shared_ptr<WriteTask> &task);
  clio::run::TaskResume Read(clio::run::shared_ptr<ReadTask> &task);
  clio::run::TaskResume GetStats(clio::run::shared_ptr<GetStatsTask> &task);
  clio::run::TaskResume SetLifespan(clio::run::shared_ptr<SetLifespanTask> &task);

  /**
   * Make the transport's allocator-state log durable (fsync) and compact it
   * when it has outgrown the live set, for transports that
   * keep a log (file bdevs). The file transport also syncs on its own
   * 50 ms thread; this one-shot form forces a sync now.
   * @param task Flush task (no parameters)
   */
  clio::run::TaskResume FlushAllocLog(
      clio::run::shared_ptr<FlushAllocLogTask> &task);

  /**
   * Make written data and allocator state durable (Method::kSync).
   * @param task Sync task; rc 1 if the device could not be synced
   */
  clio::run::TaskResume Sync(clio::run::shared_ptr<SyncTask> &task);

  /**
   * List the blocks a container holds (Method::kListHeld).
   * @param task names the container; receives its blocks
   */
  clio::run::TaskResume ListHeld(clio::run::shared_ptr<ListHeldTask> &task);

  clio::run::TaskResume Update(clio::run::shared_ptr<UpdateTask> &task);
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task);

  void Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
            clio::run::u32 container_id = 0) override;
  void PostGpuContainerCreate() override;

  /**
   * Register the block-device dashboard page's endpoint (issue #990).
   *
   * The page itself lives in this module's viz/ directory and is mounted at
   * /viz/clio_bdev automatically; this adds the one thing it cannot get from the
   * admin's generic endpoints -- which of this node's pools are block devices.
   * Per-device numbers then come from the generic per-pool Monitor forward,
   * which lands in this module's own Monitor("stats") handler.
   */
  void RegisterViz(clio::run::viz::VizServer &viz,
                   const std::string &mod_name) override;
  clio::run::TaskResume Run(clio::run::u32 method,
                      clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;

  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive& archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive& archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method, clio::run::LoadTaskArchive& archive) override;

  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive& archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive& archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive& archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;

  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task_ptr,
                                        bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                 const clio::run::shared_ptr<clio::run::Task>& replica_task) override;

 public:
  // ---------------------------------------------------------------------
  // Perf-stats persistence (issue #747).
  //
  // The bdev's real performance knowledge lives in two places: the
  // PerfMetrics snapshot (bandwidth/latency/iops) and the runtime's learned
  // per-method wall-clock model coefficients (method_model_wall_[kRead/
  // kWrite]) that GetStats derives its bandwidth numbers from. Both are
  // saved to a small per-bdev stats file so a restarted session starts from
  // the previous session's estimates instead of re-learning from the 1.0
  // model seed. Files live under $CLIO_BDEV_STATS_DIR (default
  // <home>/.clio/bdev_perf), keyed by the sanitized pool name.
  //
  // The file helpers are static so they can be unit-tested without a
  // running container.
  // ---------------------------------------------------------------------

  /** Resolve the stats-file path for a bdev pool name. */
  static std::string MakePerfStatsPath(const std::string &pool_name);

  /**
   * Write a perf-stats file (small text format, tmp+rename).
   * @param path Destination file
   * @param metrics Perf metrics snapshot
   * @param model_wall_read Learned wall-model coefficient for kRead
   * @param model_wall_write Learned wall-model coefficient for kWrite
   * @return true on success
   */
  static bool SavePerfStatsFile(const std::string &path,
                                const PerfMetrics &metrics,
                                float model_wall_read, float model_wall_write);

  /**
   * Read a perf-stats file previously written by SavePerfStatsFile.
   * @param path Source file
   * @param metrics Output metrics (only overwritten on success)
   * @param model_wall_read Output kRead wall coefficient
   * @param model_wall_write Output kWrite wall coefficient
   * @return true if the file existed and parsed
   */
  static bool LoadPerfStatsFile(const std::string &path, PerfMetrics &metrics,
                                float &model_wall_read,
                                float &model_wall_write);

 private:
  /** Load persisted stats into perf_metrics_ + the wall model (Create). */
  void LoadPerfStats();

  /** Persist current stats, throttled to one write per ~10s (GetStats). */
  void SavePerfStats(bool force);

  Client client_;
  BdevType bdev_type_;
  /**
   * Optional synthetic bandwidth cap, in MB/s; 0 disables it.
   *
   * Tiering questions -- "is it worth compressing what spills?" -- are only
   * answerable when the spill tier is actually slower than the thing you are
   * trading against. On a host whose every tier is RAM-speed there is no such
   * tier to measure against, and the answer comes out "never" for reasons that
   * are about the host rather than about the design.
   *
   * Set per bdev from the environment (CLIO_BDEV_THROTTLE_MBPS, restricted to
   * the pools named by CLIO_BDEV_THROTTLE_MATCH) so it can only ever be armed
   * deliberately: a benchmarking facility, not a config surface, and off in
   * every normal run.
   */
  double throttle_mbps_ = 0.0;

  /**
   * Shared completion timeline for the cap, in microseconds.
   *
   * A per-request delay is NOT a bandwidth cap. Delaying each transfer by the
   * time it "should" have taken caps LATENCY, and concurrency hides latency:
   * with 16 blocks in flight the waits overlapped and a 400 MB/s cap measured
   * 3.8 GB/s, i.e. no cap at all. Each request instead reserves the next slice
   * of this timeline, so N concurrent requests queue up behind one another and
   * the device delivers the configured rate no matter how many are in flight.
   */
  std::atomic<double> throttle_next_free_us_{0.0};

  /**
   * Per-device I/O accounting, armed by CLIO_BDEV_IO_TRACE.
   *
   * Tiering questions need to know what each TIER actually did, and the
   * aggregate counters cannot answer that: they say nothing about which
   * device served the traffic, so "the pager wrote 128 MB" and "the pager
   * wrote 128 MB three times to the slowest tier" look identical. Measuring
   * this is what exposed both the placement bug and the write amplification.
   */
  bool io_trace_ = false;
  clio::run::u64 io_trace_period_ = 64;
  std::string trace_name_;
  std::atomic<clio::run::u64> trace_r_ops_{0}, trace_r_bytes_{0};
  std::atomic<clio::run::u64> trace_w_ops_{0}, trace_w_bytes_{0};

  /** Log this device's running totals every `kIoTracePeriod` operations. */
  void TraceIo(clio::run::u64 bytes, bool is_write);

  /** Reserve this transfer's slice of the device timeline and wait for it. */
  clio::run::TaskResume ThrottleFor(clio::run::u64 bytes);

  /**
   * The storage transport. Shared because Destroy() can run while tasks on
   * other workers are still inside it: every operation holds its own
   * reference (Transport()) for its whole duration, so the transport is torn
   * down (its destructor calls Destroy()) when the last of them finishes.
   * Operations that start after Destroy() see null and fail.
   */
  std::shared_ptr<BdevTransport> transport_;
  /** Guards the transport_ pointer itself, not the transport. */
  mutable std::mutex transport_mu_;
  /** This pool's transport, or null once Destroy() has released it. */
  std::shared_ptr<BdevTransport> Transport() const;

  std::atomic<clio::run::u64> total_reads_;
  std::atomic<clio::run::u64> total_writes_;
  std::atomic<clio::run::u64> total_bytes_read_;
  std::atomic<clio::run::u64> total_bytes_written_;
  std::chrono::high_resolution_clock::time_point start_time_;

  PerfMetrics perf_metrics_;

  // Predictive device health: estimated days until drive failure.
  // Populated by a background thread that periodically queries the
  // local prediction server (server.py). Default 999999 = healthy.
  std::atomic<clio::run::u32> predicted_ttl_days_{999999};

  // Path to the device file this bdev owns (set in Init, used for SMART reads)
  std::string device_path_;

  // Background health-poll thread and its stop flag.
  std::thread health_poll_thread_;
  std::atomic<bool> health_poll_stop_{false};

  // How often (seconds) to re-poll the prediction server.
  static constexpr unsigned kHealthPollIntervalSec = 300;  // every 5 minutes

  // URL of the local prediction server.  Override via CLIO_PRED_SERVER env var.
  static constexpr const char *kDefaultPredServerUrl =
      "http://127.0.0.1:8000/predict/auto";

  /**
   * Reads SMART attributes from the OS for device_path_ and posts them to the
   * local prediction server.  Runs on health_poll_thread_.
   */
  void PollPredictionServer();

  /**
   * Stop the background health poll thread and destroy the bdev transport.
   *
   * This is shared by Destroy() and the destructor so shutdown is safe even if
   * the container is torn down without the explicit destroy task.
   */
  void StopHealthPolling();

  // Perf-stats persistence state (issue #747)
  std::string perf_stats_path_;
  std::chrono::steady_clock::time_point last_perf_save_{};
  static constexpr double kPerfSaveThrottleSec = 10.0;

  size_t GetWorkerID(clio::run::RunContext& rctx);

  void UpdatePerformanceMetrics(bool is_write, clio::run::u64 bytes,
                                double duration_us);
};

} // namespace clio::run::bdev

#endif // BDEV_RUNTIME_H_
