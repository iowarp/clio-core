/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 */

#include "clio_runtime/cycle_counter.h"
extern "C" void clio_evlat_add(int which, unsigned long long cycles);
// Direct-read registry (core runtime lib): fault-chain level collapse. The mem
// transport's reads are synchronously servable, so the CTE read path can skip
// the dispatched ReadTask (and its ~240 µs/level await-resume cost) entirely.
extern "C" void clio_direct_read_register(
    unsigned long long pool_id,
    int (*fn)(void *, unsigned long long, unsigned long long, char *),
    void *ctx);
extern "C" void clio_direct_read_unregister(unsigned long long pool_id);
extern "C" void clio_direct_write_register(
    unsigned long long pool_id,
    int (*fn)(void *, unsigned long long, unsigned long long, const char *,
              void **),
    void *ctx);
extern "C" void clio_direct_write_unregister(unsigned long long pool_id);
extern "C" void clio_direct_dev_base_register(unsigned long long pool_id,
                                              char *base);
extern "C" void clio_direct_dev_base_unregister(unsigned long long pool_id);
#include <clio_runtime/bdev/bdev_runtime.h>
#include <clio_runtime/bdev/blocking_offload.h>
#include <clio_runtime/bdev/prediction_parse.h>
#include <clio_runtime/bdev/transports/mem_bdev_transport.h>
#include <clio_runtime/comutex.h>
#include <clio_ctp/util/gpu_api.h>
#include <clio_ctp/util/msan.h>
#include <clio_runtime/work_orchestrator.h>
#include <clio_runtime/worker.h>
#include <clio_ctp/introspect/system_info.h>
#include <clio_ctp/serialize/msgpack_wrapper.h>
#include <clio_runtime/pool_manager.h>
#include <clio_runtime/viz/viz_json.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

#include "clio_ctp/util/timer.h"

namespace clio::run::bdev {

Runtime::~Runtime() { StopHealthPolling(); }

// ---------------------------------------------------------------------------
// Perf-stats persistence (issue #747)
// ---------------------------------------------------------------------------

namespace {
constexpr const char *kPerfStatsHeader = "clio_bdev_perf_v1";
}  // namespace

std::string Runtime::MakePerfStatsPath(const std::string &pool_name) {
  // Master off-switch: CLIO_BDEV_PERSIST_STATS=0 disables persistence
  // entirely (e.g. benchmarks that must start from a cold model).
  if (ctp::SystemInfo::Getenv("CLIO_BDEV_PERSIST_STATS") == "0") {
    return std::string();
  }
  // CLIO_BDEV_STATS_DIR wins if set (explicit override).
  std::string dir = ctp::SystemInfo::Getenv("CLIO_BDEV_STATS_DIR");
  if (dir.empty()) {
    // Fall back to CLIO_STORAGE_ROOT (set by --disk or defaults to ~/.clio).
    dir = ctp::SystemInfo::Getenv("CLIO_STORAGE_ROOT");
    if (dir.empty()) {
      std::string home = ctp::SystemInfo::GetHomeDir();
      if (home.empty()) {
        return std::string();  // nowhere to persist
      }
      dir = home + "/.clio";
    }
    dir += "/bdev_perf";
  }
  dir = ctp::SystemInfo::NormalizePath(dir);  // no "\\?\" prefix (#1356)
  // Sanitize the pool name (it may be a filesystem path or "ram::name")
  // into a flat file name.
  std::string name = pool_name;
  for (char &c : name) {
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-') {
      c = '_';
    }
  }
  return dir + "/" + name + ".perf";
}

bool Runtime::SavePerfStatsFile(const std::string &path,
                                const PerfMetrics &metrics,
                                float model_wall_read,
                                float model_wall_write) {
  if (path.empty()) return false;
  try {
    namespace fs = std::filesystem;
    // Named, not a temporary: libstdc++.so builds it, so its destructor reads
    // memory MSan has no record of. See VizServer::AssetSearchDirs.
    fs::path parent = fs::path(path).parent_path();
    CTP_MSAN_UNPOISON_PATH(parent);
    fs::create_directories(parent);
    // Write to a tmp file then rename so a crash mid-write never leaves a
    // truncated stats file for the next session to trip over.
    const std::string tmp = path + ".tmp";
    {
      std::ofstream ofs(tmp, std::ios::trunc);
      // Stream state lives in uninstrumented libstdc++.so, so is_open()/good()
      // read bytes MSan has no record of.
      CTP_MSAN_UNPOISON_OBJ(ofs);
      if (!ofs.is_open()) return false;
      ofs << kPerfStatsHeader << "\n"
          << "read_bandwidth_mbps " << metrics.read_bandwidth_mbps_ << "\n"
          << "write_bandwidth_mbps " << metrics.write_bandwidth_mbps_ << "\n"
          << "read_latency_us " << metrics.read_latency_us_ << "\n"
          << "write_latency_us " << metrics.write_latency_us_ << "\n"
          << "iops " << metrics.iops_ << "\n"
          << "model_wall_read " << model_wall_read << "\n"
          << "model_wall_write " << model_wall_write << "\n";
      CTP_MSAN_UNPOISON_OBJ(ofs);
      if (!ofs.good()) return false;
    }
    std::error_code ec;
    fs::remove(path, ec);  // Windows rename does not overwrite
    fs::rename(tmp, path, ec);
    return !ec;
  } catch (const std::exception &) {
    return false;
  }
}

bool Runtime::LoadPerfStatsFile(const std::string &path, PerfMetrics &metrics,
                                float &model_wall_read,
                                float &model_wall_write) {
  if (path.empty()) return false;
  std::ifstream ifs(path);
  CTP_MSAN_UNPOISON_OBJ(ifs);  // see SavePerfStatsFile
  if (!ifs.is_open()) return false;
  std::string header;
  if (!std::getline(ifs, header) || header != kPerfStatsHeader) {
    return false;
  }
  PerfMetrics m;
  float wall_read = 0.0f;
  float wall_write = 0.0f;
  std::string key;
  double value = 0.0;
  while (ifs >> key >> value) {
    if (key == "read_bandwidth_mbps") m.read_bandwidth_mbps_ = value;
    else if (key == "write_bandwidth_mbps") m.write_bandwidth_mbps_ = value;
    else if (key == "read_latency_us") m.read_latency_us_ = value;
    else if (key == "write_latency_us") m.write_latency_us_ = value;
    else if (key == "iops") m.iops_ = value;
    else if (key == "model_wall_read") wall_read = static_cast<float>(value);
    else if (key == "model_wall_write") wall_write = static_cast<float>(value);
    // Unknown keys are ignored (forward compatibility).
  }
  metrics = m;
  model_wall_read = wall_read;
  model_wall_write = wall_write;
  return true;
}

void Runtime::LoadPerfStats() {
  perf_stats_path_ = MakePerfStatsPath(pool_name_);
  // Memory-class bdevs NEVER restore persisted perf stats. Their real
  // performance is stable and high, so a persisted profile can only carry
  // risk: one measurement taken through a contended/wedged window (observed:
  // a RAM tier persisted at 0.098 MB/s write) is restored forever after and
  // silently INVERTS tiering — max_bw then places every blob, cache copies
  // included, on disk. Disk-class devices keep the warm start; their
  // measured profiles vary for real reasons.
  if (bdev_type_ == BdevType::kRam || bdev_type_ == BdevType::kHbm ||
      bdev_type_ == BdevType::kPinned) {
    return;
  }
  PerfMetrics m;
  float wall_read = 0.0f;
  float wall_write = 0.0f;
  if (!LoadPerfStatsFile(perf_stats_path_, m, wall_read, wall_write)) {
    return;  // first session for this bdev — keep configured defaults
  }
  perf_metrics_ = m;
  // Seed the learned wall-clock model so InferWallClockTime (which GetStats
  // derives its bandwidth from) starts warm instead of at the 1.0 seed. The
  // model is per container (issue #994), so this seeds exactly the table this
  // bdev's own tasks are scheduled and reinforced against — a second bdev
  // container on the node (recovered from a peer, backing another device)
  // keeps its own profile.
  if (wall_read > 0.0f) {
    SetMethodWallCoef(Method::kRead, wall_read);
  }
  if (wall_write > 0.0f) {
    SetMethodWallCoef(Method::kWrite, wall_write);
  }
  HLOG(kInfo,
       "bdev '{}': restored perf stats from {} (read {} MB/s, write {} MB/s)",
       pool_name_, perf_stats_path_, perf_metrics_.read_bandwidth_mbps_,
       perf_metrics_.write_bandwidth_mbps_);
}

void Runtime::SavePerfStats(bool force) {
  if (perf_stats_path_.empty()) return;
  auto now = std::chrono::steady_clock::now();
  if (!force &&
      std::chrono::duration<double>(now - last_perf_save_).count() <
          kPerfSaveThrottleSec) {
    return;
  }
  last_perf_save_ = now;
  // Read through the accessor: the live coefficients belong to the pool's
  // model owner, not to this container's own table (issue #956).
  const std::vector<float> &wall_model = GetMethodModelWall();
  float wall_read = (Method::kRead < wall_model.size())
                        ? wall_model[Method::kRead] : 0.0f;
  float wall_write = (Method::kWrite < wall_model.size())
                         ? wall_model[Method::kWrite] : 0.0f;
  SavePerfStatsFile(perf_stats_path_, perf_metrics_, wall_read, wall_write);
}

namespace {

/**
 * True for the tiers whose bytes live in memory (no device underneath).
 * @param type the bdev's backend type
 * @return true for kRam, kHbm and kPinned
 */
bool IsMemoryClass(BdevType type) {
  return type == BdevType::kRam || type == BdevType::kHbm ||
         type == BdevType::kPinned;
}

/**
 * Wall-time feature for one bdev Read/Write of `aligned` bytes.
 *
 * Memory-class tiers move bytes at memcpy speed (~5 GB/s), so they use
 * cost::kMemoryBytesPerWallUs; they never restore a persisted profile
 * (LoadPerfStats), so nothing learned against another scale is invalidated.
 * Disk-class and object-store tiers (file, DAOS, S3, GCS) keep the ~500 MB/s
 * house scale: LoadPerfStats seeds their wall coefficient from a profile
 * learned against exactly that feature, and a different scale here would
 * mis-scale every restored profile. kNoop does no I/O at all.
 * @param type the bdev's backend type
 * @param aligned 4 KiB-aligned transfer size in bytes
 * @return the wall_time_ feature in microseconds
 */
float BdevWallFeature(BdevType type, size_t aligned) {
  if (type == BdevType::kNoop) {
    return 1.0f;
  }
  const float rate = IsMemoryClass(type) ? clio::run::cost::kMemoryBytesPerWallUs
                                         : clio::run::cost::kStorageBytesPerWallUs;
  return static_cast<float>(aligned) / rate;
}

}  // namespace

/**
 * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
 *
 * Read/Write scale with their 4 KiB-aligned length: compute_ is the staging
 * copy (~10 KB per CPU microsecond), wall_time_ the device rate for this
 * bdev's type (BdevWallFeature). Every other method is an explicit constant
 * so none is predicted as a silent zero.
 * @param task the task to estimate
 * @return the task's cost features
 */
clio::run::TaskStat Runtime::GetTaskStats(const clio::run::Task *task) const {
  namespace cost = clio::run::cost;
  if (!task) return clio::run::TaskStat();
  switch (task->method_) {
    case Method::kWrite:
    case Method::kRead: {
      const size_t length =
          task->method_ == Method::kWrite
              ? static_cast<const WriteTask *>(task)->length_
              : static_cast<const ReadTask *>(task)->length_;
      const size_t aligned = ((length + 4095) / 4096) * 4096;
      clio::run::TaskStat stat = cost::Data(aligned);
      stat.io_size_ = length;
      stat.wall_time_ = BdevWallFeature(bdev_type_, aligned);
      return stat;
    }
    case Method::kAllocateBlocks:
    case Method::kFreeBlocks:
      // Pure allocator bookkeeping: no payload, a handful of microseconds.
      return cost::Fixed(5, 8.0f);
    case Method::kListHeld:
      // Restart only: copies the held blocks out of the allocator log model.
      return cost::Fixed(50, 100.0f);
    case Method::kGetStats:
      // Reads cached metrics and two model inferences.
      return cost::Fixed(3, 5.0f);
    case Method::kUpdate:
    case Method::kSetLifespan:
      // Swap a buffer pointer / a lifespan field.
      return cost::Fixed(3, 5.0f);
    case Method::kSync:
      // fdatasync of the tier file on disk-class bdevs (offloaded; the task
      // polls it); a no-op for memory tiers.
      return IsMemoryClass(bdev_type_) ? cost::Trivial() : cost::DeviceSync();
    case Method::kFlushAllocLog:
      // Periodic: append + fsync of the allocator log, offloaded like Sync.
      return cost::DeviceSync();
    case Method::kMonitor:
      // "stats" query: serialize metrics into a msgpack buffer.
      return cost::Fixed(10, 15.0f);
    case Method::kCreate:
      return cost::ContainerCreate();
    case Method::kDestroy:
      // Final unthrottled perf-stats save to disk.
      return cost::ContainerDestroy();
    default:
      return cost::Metadata();
  }
}

size_t Runtime::GetWorkerID(clio::run::RunContext &rctx) {
  clio::run::Worker *worker = CLIO_CUR_WORKER;
  if (worker == nullptr) {
    return 0;
  }
  return worker->GetId();
}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN

  CreateParams params = task->GetParams();
  bdev_type_ = params.bdev_type_;
  
  transport_ = BdevTransportFactory::Create(bdev_type_);
  if (!transport_) {
    if (bdev_type_ == BdevType::kNoop) {
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    HLOG(kError, "Failed to create bdev transport for type {}", static_cast<int>(bdev_type_));
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }

  // Synthetic bandwidth cap, armed only from the environment. Matching on the
  // pool name is what makes it useful: a tiering experiment needs the SPILL
  // tier slowed down while the tier above it stays at full speed, and
  // throttling everything would just scale the whole system down.
  {
    const char *mbps = clio::run::env::GetCompat("BDEV_THROTTLE_MBPS");
    if (mbps != nullptr && *mbps != '\0') {
      const char *match = clio::run::env::GetCompat("BDEV_THROTTLE_MATCH");
      const std::string name = task->pool_name_.str();
      if (match == nullptr || *match == '\0' ||
          name.find(match) != std::string::npos) {
        throttle_mbps_ = std::atof(mbps);
        if (throttle_mbps_ > 0.0) {
          HLOG(kInfo, "bdev '{}' throttled to {} MB/s", name, throttle_mbps_);
        }
      }
    }
  }

  {
    const char *tr = clio::run::env::GetCompat("BDEV_IO_TRACE");
    io_trace_ = (tr != nullptr && *tr != '\0' && *tr != '0');
    // The value doubles as the reporting period: 1 logs every operation,
    // which is what makes an exact op count possible when the totals do not
    // reconcile with the expected number of pages.
    if (io_trace_) {
      const int p = std::atoi(tr);
      io_trace_period_ = (p > 0) ? static_cast<clio::run::u64>(p) : 64;
    }
    trace_name_ = task->pool_name_.str();
  }

  // pool_name doubles as the file path (kFile) / S3 bucket (kS3); it lives on
  // the create task, not in CreateParams.
  if (!transport_->Init(params, task->pool_name_.str(), this)) {
    HLOG(kError, "Failed to initialize bdev transport");
    task->return_code_ = 2;
    CLIO_CO_RETURN;
  }

  perf_metrics_ = params.perf_metrics_;
  start_time_ = std::chrono::high_resolution_clock::now();
  total_reads_ = 0;
  total_writes_ = 0;
  total_bytes_read_ = 0;
  total_bytes_written_ = 0;

  // Capture the device path so the poll thread can look up SMART attributes.
  device_path_ = task->pool_name_.str();

  // Start background health-poll thread.  It will periodically query the
  // local prediction server and update predicted_ttl_days_.
  health_poll_stop_.store(false, std::memory_order_relaxed);
  health_poll_thread_ = std::thread(&Runtime::PollPredictionServer, this);

  // Restore persisted performance stats from a previous session (issue
  // #747) so the latency-bandwidth model does not have to be re-estimated
  // on every startup. Overrides the configured defaults when a stats file
  // exists.
  LoadPerfStats();

  // Level collapse: a mem transport's reads are synchronously servable, so
  // publish a direct entry keyed by pool id. Deliberately NOT registered when
  // the throttle or IO-trace experiment knobs are armed — direct reads bypass
  // the handler where those are enforced/counted, and a throttling experiment
  // silently reading at full speed is worse than a slower fault path.
  if (throttle_mbps_ <= 0.0 && !io_trace_) {
    auto *mem = dynamic_cast<MemBdevTransport *>(transport_.get());
    if (mem != nullptr) {
      // Device-backed tier: publish the device base for zero-copy mapping.
      char *db = mem->DeviceBase();
      if (db != nullptr) {
        clio_direct_dev_base_register(pool_id_.ToU64(), db);
      }
      clio_direct_read_register(
          pool_id_.ToU64(),
          [](void *ctx, unsigned long long off, unsigned long long size,
             char *dst) -> int {
            return static_cast<MemBdevTransport *>(ctx)->DirectRead(off, size,
                                                                    dst);
          },
          mem);
      clio_direct_write_register(
          pool_id_.ToU64(),
          [](void *ctx, unsigned long long off, unsigned long long size,
             const char *src, void **pending_stream) -> int {
            return static_cast<MemBdevTransport *>(ctx)->DirectWrite(
                off, size, src, pending_stream);
          },
          mem);
    }
  }

  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::InlineOp(clio::run::u32 method, void *in, void *out) {
  // See the header comment: kAllocateBlocks only, pure in-memory, safe from
  // any worker thread. Everything else falls back to the task path.
  const bool blocking = method == kInlineAllocateBlocksBlocking;
  if ((method != Method::kAllocateBlocks && !blocking) || in == nullptr ||
      out == nullptr) {
    return false;
  }
  auto *blocks = static_cast<std::vector<Block> *>(out);
  if (bdev_type_ == BdevType::kNoop) {
    return true;  // matches the handler: rc=0, no blocks
  }
  const clio::run::u64 size = *static_cast<clio::run::u64 *>(in);
  clio::run::Worker *worker = CLIO_CUR_WORKER;
  const int worker_id = (worker != nullptr) ? static_cast<int>(worker->GetId()) : 0;
  const std::shared_ptr<BdevTransport> transport = Transport();
  if (!transport) {
    return false;  // destroyed: the task path reports the error
  }
  std::vector<Block> local_blocks;
  clio::run::u64 need = 0;
  if (!transport->AllocateBlocksDeferred(static_cast<size_t>(size), worker_id,
                                         local_blocks, &need)) {
    return false;  // ENOSPC etc. — task-path fallback owns error reporting
  }
  if (need != 0 && blocking) {
    transport->FinishAllocate(transport->EnsureBacked(need), worker_id,
                              local_blocks);
    if (local_blocks.empty()) {
      return false;
    }
  } else if (need != 0) {
    // Growing a file or populating a RAM mapping blocks for tens of ms to
    // seconds: give the blocks back and let the task path do it off the
    // worker while the task yields.
    transport->FinishAllocate(false, worker_id, local_blocks);
    return false;
  }
  for (const auto &b : local_blocks) {
    blocks->push_back(b);
  }
  return true;
}

using clio::run::bdev::BlockingOffload;
using clio::run::bdev::kOffloadPollUs;

clio::run::TaskResume Runtime::AllocateBlocks(clio::run::shared_ptr<AllocateBlocksTask> &task) {
  CLIO_TASK_BODY_BEGIN

  if (bdev_type_ == BdevType::kNoop) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }

  clio::run::Worker *worker = CLIO_CUR_WORKER;
  int worker_id = (worker != nullptr) ? static_cast<int>(worker->GetId()) : 0;
  std::vector<Block> local_blocks;

  // Held until this allocation finishes, even if the pool is destroyed
  // meanwhile (see transport_).
  const std::shared_ptr<BdevTransport> transport = Transport();
  clio::run::u64 need = 0;
  if (!transport ||
      !transport->AllocateBlocksDeferred(task->size_, worker_id, local_blocks,
                                         &need)) {
    task->blocks_.clear();
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }
  if (need != 0) {
    // Growing the backing file (fallocate) can take seconds: off the worker.
    auto job = BlockingOffload::Get().Submit(
        [t = transport, need] { return t->EnsureBacked(need) ? 0 : 1; },
        "bdev grow");
    while (!job->done.load(std::memory_order_acquire)) {
      CLIO_CO_AWAIT(clio::run::yield(kOffloadPollUs));
    }
    // Resumed possibly on another worker: free into the current one's list.
    clio::run::Worker *now = CLIO_CUR_WORKER;
    const int wid = now != nullptr ? static_cast<int>(now->GetId()) : 0;
    transport->FinishAllocate(job->rc == 0, wid, local_blocks);
    if (job->rc != 0) {
      task->blocks_.clear();
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
  }

  for (const auto& block : local_blocks) {
    task->blocks_.push_back(block);
  }

  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FreeBlocks(clio::run::shared_ptr<FreeBlocksTask> &task) {
  CLIO_TASK_BODY_BEGIN

  if (bdev_type_ == BdevType::kNoop) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }

  clio::run::Worker *worker = CLIO_CUR_WORKER;
  int worker_id = (worker != nullptr) ? static_cast<int>(worker->GetId()) : 0;
  std::vector<Block> local_blocks;
  for (size_t i = 0; i < task->blocks_.size(); ++i) {
    local_blocks.push_back(task->blocks_[i]);
  }

  const std::shared_ptr<BdevTransport> transport = Transport();
  if (!transport) {
    task->return_code_ = 1;  // destroyed: the blocks went with it
    CLIO_CO_RETURN;
  }
  switch (static_cast<FreeMode>(task->mode_)) {
    case FreeMode::kHold:
      transport->HoldBlocks(
          local_blocks, HoldOwner{task->owner_pool_, task->owner_container_});
      break;
    case FreeMode::kRelease:
      transport->ReleaseHeld(worker_id, local_blocks);
      break;
    case FreeMode::kInUse:
      transport->AdoptBlocks(local_blocks);
      break;
    default:
      transport->FreeBlocks(worker_id, local_blocks);
      break;
  }

  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListHeld(
    clio::run::shared_ptr<ListHeldTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::shared_ptr<BdevTransport> transport = Transport();
  if (transport) {
    for (const Block &b : transport->HeldBlocks(
             HoldOwner{task->owner_pool_, task->owner_container_})) {
      task->blocks_.push_back(b);
    }
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/** Steady-clock microseconds, for the synthetic bandwidth cap. */
double ThrottleNowUs() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
}  // namespace

/**
 * Reserve this transfer's slice of the device's timeline, then wait for it.
 *
 * YIELDS rather than sleeps: this runs on a worker fiber, and blocking the
 * thread would stall every other task on that worker -- turning a per-device
 * cap into a global one and measuring the wrong thing entirely.
 */
/**
 * Running per-device I/O totals, so a tier's traffic can be compared against
 * the logical dataset. Periodic rather than per-op: the point is the ratio,
 * and one line per operation would itself perturb what is being measured.
 */
void Runtime::TraceIo(clio::run::u64 bytes, bool is_write) {
  // Decided ONCE per process, not per container, and read here rather than in
  // Create: a container that never ran Create kept io_trace_ = false and its
  // traffic vanished from the totals. That is exactly how a read path can look
  // like it is skipping work when it is only skipping the instrument -- 8192
  // reads were issued and 4484 were counted.
  static const bool s_trace = [] {
    const char *tr = clio::run::env::GetCompat("BDEV_IO_TRACE");
    return tr != nullptr && *tr != '\0' && *tr != '0';
  }();
  static const clio::run::u64 s_period = [] {
    const char *tr = clio::run::env::GetCompat("BDEV_IO_TRACE");
    const int p = (tr != nullptr) ? std::atoi(tr) : 0;
    return (p > 0) ? static_cast<clio::run::u64>(p) : 64;
  }();
  if (!s_trace) {
    return;
  }
  io_trace_period_ = s_period;
  clio::run::u64 n;
  if (is_write) {
    trace_w_bytes_.fetch_add(bytes);
    n = trace_w_ops_.fetch_add(1) + 1;
  } else {
    trace_r_bytes_.fetch_add(bytes);
    n = trace_r_ops_.fetch_add(1) + 1;
  }
  if ((n % io_trace_period_) != 0) {
    return;
  }
  // Container id included on purpose: a pool can have MORE THAN ONE
  // container, each with its own counters, and totals that ignore that
  // undercount by however many containers were not looked at.
  HLOG(kWarning, "[IO] {}#{} reads={} rMB={} writes={} wMB={}", trace_name_,
       container_id_,
       trace_r_ops_.load(), trace_r_bytes_.load() / (1024 * 1024),
       trace_w_ops_.load(), trace_w_bytes_.load() / (1024 * 1024));
}

clio::run::TaskResume Runtime::ThrottleFor(clio::run::u64 bytes) {
  CLIO_TASK_BODY_BEGIN
  const double want_us =
      (static_cast<double>(bytes) / (throttle_mbps_ * 1024.0 * 1024.0)) * 1e6;
  const double now = ThrottleNowUs();
  // Claim [start, start + want_us) on the shared timeline. A device that is
  // idle starts now; a busy one queues behind whatever is already booked.
  double prev = throttle_next_free_us_.load(std::memory_order_relaxed);
  double start;
  do {
    start = (prev > now) ? prev : now;
  } while (!throttle_next_free_us_.compare_exchange_weak(
      prev, start + want_us, std::memory_order_relaxed));
  const double deadline = start + want_us;
  // Wait to the reserved deadline. Yields rather than sleeps: this runs on a
  // worker fiber, and blocking the thread would stall every other task on it,
  // turning a per-device cap into a global one.
  for (;;) {
    const double left = deadline - ThrottleNowUs();
    if (left <= 0.0) break;
    CLIO_CO_AWAIT(clio::run::yield(left));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Write(clio::run::shared_ptr<WriteTask> &task) {
  CLIO_TASK_BODY_BEGIN

  if (bdev_type_ == BdevType::kNoop) {
    task->return_code_ = 0;
    task->bytes_written_ = task->length_;
    CLIO_CO_RETURN;
  }

  // Held until this write finishes, even if the pool is destroyed meanwhile.
  const std::shared_ptr<BdevTransport> transport = Transport();
  if (transport) {
    CLIO_CO_AWAIT(transport->WriteBlocks(ctp::ipc::FullPtr<WriteTask>(task.get())));
    total_writes_.fetch_add(1);
    total_bytes_written_.fetch_add(task->bytes_written_);
    TraceIo(task->bytes_written_, true);
    if (throttle_mbps_ > 0.0) {
      CLIO_CO_AWAIT(ThrottleFor(task->bytes_written_));
    }
  } else {
    task->return_code_ = 1;
    task->bytes_written_ = 0;
  }

  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Read(clio::run::shared_ptr<ReadTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const unsigned long long ev_b0 = clio::run::CycleNow();

  // Counted at ENTRY, before the kNoop early-out: that path reports success
  // and claims bytes_read_ = length without touching storage, so counting
  // after it hides exactly the reads that did no I/O.
  TraceIo(task->length_, false);

  if (bdev_type_ == BdevType::kNoop) {
    task->return_code_ = 0;
    task->bytes_read_ = task->length_;
    clio_evlat_add(6, clio::run::CycleNow() - ev_b0);
  CLIO_CO_RETURN;
  }

  // Held until this read finishes, even if the pool is destroyed meanwhile.
  const std::shared_ptr<BdevTransport> transport = Transport();
  if (transport) {
    CLIO_CO_AWAIT(transport->ReadBlocks(ctp::ipc::FullPtr<ReadTask>(task.get())));
    total_reads_.fetch_add(1);
    total_bytes_read_.fetch_add(task->bytes_read_);
    if (throttle_mbps_ > 0.0) {
      CLIO_CO_AWAIT(ThrottleFor(task->bytes_read_));
    }
  } else {
    task->return_code_ = 1;
    task->bytes_read_ = 0;
  }

  clio_evlat_add(6, clio::run::CycleNow() - ev_b0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Update(clio::run::shared_ptr<UpdateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetStats(clio::run::shared_ptr<GetStatsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  ReadTask r_synthetic;
  r_synthetic.method_ = Method::kRead;
  r_synthetic.length_ = 1024 * 1024;
  WriteTask w_synthetic;
  w_synthetic.method_ = Method::kWrite;
  w_synthetic.length_ = 1024 * 1024;
  clio::run::TaskStat read_stat = GetTaskStats(&r_synthetic);
  clio::run::TaskStat write_stat = GetTaskStats(&w_synthetic);
  float read_wall_us = InferWallClockTime(Method::kRead, read_stat);
  float write_wall_us = InferWallClockTime(Method::kWrite, write_stat);
  double read_size_mb = static_cast<double>(read_stat.io_size_) / (1024.0 * 1024.0);
  double write_size_mb = static_cast<double>(write_stat.io_size_) / (1024.0 * 1024.0);
  task->metrics_.read_bandwidth_mbps_ = (read_wall_us > 0)
      ? read_size_mb / (read_wall_us * 1e-6) : perf_metrics_.read_bandwidth_mbps_;
  task->metrics_.write_bandwidth_mbps_ = (write_wall_us > 0)
      ? write_size_mb / (write_wall_us * 1e-6) : perf_metrics_.write_bandwidth_mbps_;
  task->metrics_.read_latency_us_ = read_wall_us;
  task->metrics_.write_latency_us_ = write_wall_us;
  task->metrics_.iops_ = perf_metrics_.iops_;

  if (const std::shared_ptr<BdevTransport> transport = Transport()) {
    // Held blocks count as free: the CTE frees them on demand (#1605).
    task->remaining_size_ =
        transport->GetRemainingSize() + transport->HeldBytes();
    task->total_size_ = transport->GetCapacity();
  } else {
    task->remaining_size_ = 0;
    task->total_size_ = 0;
  }

  // Expose the latest ML-predicted TTL so the CTE can make
  // TTL-aware allocation decisions without any external daemon.
  task->predicted_ttl_days_ = predicted_ttl_days_.load(std::memory_order_relaxed);

  // Cache the derived metrics and persist them (throttled) so the next
  // session starts from this one's estimates (issue #747). Merge field-wise:
  // a zero derived value (model not warmed up yet) must not clobber a
  // configured/restored stat.
  if (task->metrics_.read_bandwidth_mbps_ > 0.0) {
    perf_metrics_.read_bandwidth_mbps_ = task->metrics_.read_bandwidth_mbps_;
  }
  if (task->metrics_.write_bandwidth_mbps_ > 0.0) {
    perf_metrics_.write_bandwidth_mbps_ = task->metrics_.write_bandwidth_mbps_;
  }
  if (task->metrics_.read_latency_us_ > 0.0) {
    perf_metrics_.read_latency_us_ = task->metrics_.read_latency_us_;
  }
  if (task->metrics_.write_latency_us_ > 0.0) {
    perf_metrics_.write_latency_us_ = task->metrics_.write_latency_us_;
  }
  SavePerfStats(/*force=*/false);

  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Update the in-memory predicted lifespan that bdev reports to callers.
 *
 * @param task SetLifespan task carrying the new remaining-life estimate.
 * @return Task resume state for the CLIO scheduler.
 */
clio::run::TaskResume Runtime::SetLifespan(
    clio::run::shared_ptr<SetLifespanTask> &task) {
  CLIO_TASK_BODY_BEGIN
  predicted_ttl_days_.store(task->lifespan_days_, std::memory_order_relaxed);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushAllocLog(
    clio::run::shared_ptr<FlushAllocLogTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (std::shared_ptr<BdevTransport> t = Transport()) {
    // fsyncs the allocator log: off the worker (see BlockingOffload).
    auto job = BlockingOffload::Get().Submit([t] {
      t->FlushAllocLog();
      return 0;
    }, "bdev alloc-log sync");
    while (!job->done.load(std::memory_order_acquire)) {
      CLIO_CO_AWAIT(clio::run::yield(kOffloadPollUs));
    }
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Sync(clio::run::shared_ptr<SyncTask> &task) {
  CLIO_TASK_BODY_BEGIN
  std::shared_ptr<BdevTransport> t = Transport();
  if (!t) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  {
    // fdatasync of a large tier file: seconds to over a minute under load.
    // Never on the worker (see BlockingOffload).
    auto job = BlockingOffload::Get().Submit(
        [t] { return t->Sync() ? 0 : 1; }, "bdev sync");
    while (!job->done.load(std::memory_order_acquire)) {
      CLIO_CO_AWAIT(clio::run::yield(kOffloadPollUs));
    }
    task->return_code_ = static_cast<clio::run::u32>(job->rc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Final perf-stats save (unthrottled) so the next session inherits
  // everything learned in this one (issue #747).
  SavePerfStats(/*force=*/true);
  StopHealthPolling();
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->query_ == "stats") {
    ReadTask r_synthetic;
    r_synthetic.method_ = Method::kRead;
    r_synthetic.length_ = 1024 * 1024;
    WriteTask w_synthetic;
    w_synthetic.method_ = Method::kWrite;
    w_synthetic.length_ = 1024 * 1024;
    clio::run::TaskStat read_stat = GetTaskStats(&r_synthetic);
    clio::run::TaskStat write_stat = GetTaskStats(&w_synthetic);
    float read_wall_us = InferWallClockTime(Method::kRead, read_stat);
    float write_wall_us = InferWallClockTime(Method::kWrite, write_stat);
    double read_size_mb = static_cast<double>(read_stat.io_size_) / (1024.0 * 1024.0);
    double write_size_mb = static_cast<double>(write_stat.io_size_) / (1024.0 * 1024.0);
    double read_bw = (read_wall_us > 0)
        ? read_size_mb / (read_wall_us * 1e-6) : perf_metrics_.read_bandwidth_mbps_;
    double write_bw = (write_wall_us > 0)
        ? write_size_mb / (write_wall_us * 1e-6) : perf_metrics_.write_bandwidth_mbps_;

    msgpack::sbuffer sbuf;
    msgpack::packer<msgpack::sbuffer> pk(sbuf);

    pk.pack_map(17);
    pk.pack("pool_name");              pk.pack(pool_name_);
    pk.pack("bdev_type");              pk.pack(static_cast<clio::run::u32>(bdev_type_));
    const std::shared_ptr<BdevTransport> transport = Transport();
    pk.pack("total_capacity");         pk.pack(transport ? transport->GetCapacity() : 0);
    pk.pack("remaining_capacity");     
    pk.pack(transport ? transport->GetRemainingSize() + transport->HeldBytes()
                      : 0);
    pk.pack("reclaimable_bytes");
    pk.pack(transport ? transport->HeldBytes() : 0);
    pk.pack("read_bandwidth_mbps");    pk.pack(read_bw);
    pk.pack("write_bandwidth_mbps");   pk.pack(write_bw);
    pk.pack("read_latency_us");        pk.pack(static_cast<double>(read_wall_us));
    pk.pack("write_latency_us");       pk.pack(static_cast<double>(write_wall_us));
    pk.pack("iops");                   pk.pack(perf_metrics_.iops_);
    pk.pack("total_reads");            pk.pack(total_reads_.load());
    pk.pack("total_writes");           pk.pack(total_writes_.load());
    pk.pack("total_bytes_read");       pk.pack(total_bytes_read_.load());
    pk.pack("total_bytes_written");    pk.pack(total_bytes_written_.load());

    std::string health_json = ctp::SystemInfo::GetDeviceHealthStats(pool_name_);
    std::string drive_type = ctp::SystemInfo::DeriveDriveType(pool_name_);
    std::string prediction_json = ctp::SystemInfo::PredictDriveFailure(drive_type, health_json, pool_name_);

    pk.pack("device_health");          pk.pack(health_json);
    pk.pack("failure_prediction");     pk.pack(prediction_json);
    pk.pack("predicted_ttl_days");     pk.pack(predicted_ttl_days_.load(std::memory_order_relaxed));

    task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  }
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::PostGpuContainerCreate() {}

namespace {

/** The bdev types the dashboard offers, in form order. S3/GCS are omitted: they
 *  need credentials and endpoint state a one-line form cannot express. */
const std::pair<const char *, BdevType> kVizBdevTypes[] = {
    {"ram", BdevType::kRam},       {"file", BdevType::kFile},
    {"hbm", BdevType::kHbm},       {"pinned", BdevType::kPinned},
    {"noop", BdevType::kNoop},
};

/** @return true and set @p out if @p name is an offered bdev type. */
bool ParseVizBdevType(const std::string &name, BdevType *out) {
  for (const auto &kv : kVizBdevTypes) {
    if (name == kv.first) {
      *out = kv.second;
      return true;
    }
  }
  return false;
}

/**
 * Validate the create form's fields, writing per-field messages into @p errors.
 * Shared by action=validate and the create itself, so the two can never
 * disagree about what is acceptable.
 * @return number of errors found (0 = valid; outputs are then set)
 */
size_t ValidateBdevCreate(const clio::run::viz::Request &req,
                          clio::run::viz::JsonWriter &errors,
                          std::string *pool_name, clio::run::PoolId *pool_id,
                          BdevType *bdev_type, clio::run::u64 *capacity) {
  size_t count = 0;
  auto fail = [&errors, &count](const std::string &field,
                                const std::string &message) {
    errors.Field(field, message);
    ++count;
  };

  *pool_name = req.Param("pool_name");
  if (pool_name->empty()) {
    fail("pool_name", "required (\"ram::name\" or a filesystem path)");
  }

  const std::string id_str = req.Param("pool_id");
  if (id_str.empty()) {
    fail("pool_id", "required");
  } else {
    try {
      *pool_id = clio::run::PoolId::FromString(id_str);
      if (pool_id->IsNull()) {
        fail("pool_id", "must not be null");
      }
    } catch (const std::exception &e) {
      fail("pool_id", std::string("unparseable: ") + e.what());
    }
  }

  const std::string type_str = req.Param("bdev_type", "ram");
  if (!ParseVizBdevType(type_str, bdev_type)) {
    fail("bdev_type", "unknown type '" + type_str + "'");
  }

  const std::string cap_str = req.Param("capacity", "0");
  if (!clio::run::viz::ParseSizeField(cap_str, capacity)) {
    fail("capacity", "unparseable size '" + cap_str + "' (e.g. \"16MB\")");
  } else if (count == 0 && *capacity == 0 && *bdev_type != BdevType::kNoop) {
    fail("capacity", "must be > 0");
  }
  return count;
}

}  // namespace

void Runtime::RegisterViz(clio::run::viz::VizServer &viz,
                          const std::string &mod_name) {
  // Node-local read only: the pool table is already in this process, so the
  // page's index costs no task. Runs on an HTTP thread, so it takes the pool
  // manager's own read lock and touches nothing else.
  viz.AddRoute(
      {"GET", "/api/mod/" + mod_name + "/pools", mod_name,
       "Block-device pools on this node",
       [mod_name](const clio::run::viz::Request &,
                  clio::run::viz::Response &resp) {
         auto *pool_manager = CLIO_POOL_MANAGER;
         if (!pool_manager) {
           resp.Error(503, "pool manager unavailable");
           return;
         }
         clio::run::viz::JsonWriter w;
         w.BeginObject();
         w.Key("pools").BeginArray();
         for (const auto &pid : pool_manager->GetAllPoolIds()) {
           const auto *info = pool_manager->GetPoolInfo(pid);
           if (!info || info->chimod_name_ != mod_name) {
             continue;
           }
           w.BeginObject();
           w.Field("pool_id", pid.ToString());
           w.Field("pool_name", info->pool_name_);
           w.EndObject();
         }
         w.EndArray();
         w.EndObject();
         resp.Json(w.Str());
       }});

  // ---- Create form (the dashboard's "Add Pool" convention) ----------------
  // GET answers a form spec the admin's Pools page renders; POST validates the
  // submitted fields (action=validate) or creates the pool. The module owns
  // both, so what the form accepts and what Create accepts is one code path.
  viz.AddRoute(
      {"GET", "/api/mod/" + mod_name + "/create", mod_name,
       "Form spec for creating a block-device pool",
       [mod_name](const clio::run::viz::Request &,
                  clio::run::viz::Response &resp) {
         clio::run::viz::JsonWriter w;
         w.BeginObject();
         w.Field("mod_name", mod_name);
         w.Field("title", "Block device");
         w.Key("fields").BeginArray();
         w.BeginObject();
         w.Field("name", "pool_name").Field("label", "Pool name");
         w.Field("type", "text").Field("required", true);
         w.Field("placeholder", "ram::my_bdev");
         w.Field("help",
                 "\"ram::<name>\" for DRAM, or a filesystem path for a "
                 "file-backed device");
         w.EndObject();
         w.BeginObject();
         w.Field("name", "pool_id").Field("label", "Pool ID");
         w.Field("type", "text").Field("required", true);
         w.Field("default",
                 std::to_string(clio::run::viz::SuggestFreePoolMajor(800)) +
                     ".0");
         w.Field("help", "major.minor; prefilled with a free id");
         w.EndObject();
         w.BeginObject();
         w.Field("name", "bdev_type").Field("label", "Type");
         w.Field("type", "select").Field("default", "ram");
         w.Key("options").BeginArray();
         for (const auto &kv : kVizBdevTypes) {
           w.Value(kv.first);
         }
         w.EndArray();
         w.EndObject();
         w.BeginObject();
         w.Field("name", "capacity").Field("label", "Capacity");
         w.Field("type", "text").Field("default", "1GB");
         w.Field("help", "size with units: 64MB, 1GB, ...");
         w.EndObject();
         w.EndArray();
         w.EndObject();
         resp.Json(w.Str());
       }});

  viz.AddRoute(
      {"POST", "/api/mod/" + mod_name + "/create", mod_name,
       "Validate (action=validate) or create a block-device pool",
       [](const clio::run::viz::Request &req, clio::run::viz::Response &resp) {
         std::string pool_name;
         clio::run::PoolId pool_id;
         BdevType bdev_type = BdevType::kRam;
         clio::run::u64 capacity = 0;
         clio::run::viz::JsonWriter errors;
         errors.BeginObject();
         const size_t error_count = ValidateBdevCreate(
             req, errors, &pool_name, &pool_id, &bdev_type, &capacity);
         errors.EndObject();
         if (error_count > 0) {
           clio::run::viz::JsonWriter w;
           w.BeginObject();
           w.Field("ok", false);
           w.RawField("errors", errors.Str());
           w.EndObject();
           resp.status = 400;
           resp.Json(w.Str());
           return;
         }
         if (req.Param("action") == "validate") {
           resp.Json("{\"ok\":true}");
           return;
         }
         // Get-or-create semantics, like every CreateTask: an existing
         // pool_name returns the existing pool rather than failing.
         Client client(pool_id);
         auto future = client.AsyncCreate(clio::run::PoolQuery::Dynamic(),
                                          pool_name, pool_id, bdev_type,
                                          capacity);
         if (!future.Wait(30.0f)) {
           resp.Error(503, "bdev create timed out");
           return;
         }
         if (future->return_code_ != 0) {
           resp.Error(500, "bdev create failed with rc=" +
                               std::to_string(future->return_code_));
           return;
         }
         clio::run::viz::JsonWriter w;
         w.BeginObject();
         w.Field("ok", true);
         w.Field("pool_name", pool_name);
         w.Field("pool_id", future->new_pool_id_.ToString());
         w.EndObject();
         resp.Json(w.Str());
       }});
}

void Runtime::StopHealthPolling() {
  health_poll_stop_.store(true, std::memory_order_relaxed);
  if (health_poll_thread_.joinable()) {
    health_poll_thread_.join();
  }
  std::shared_ptr<BdevTransport> released;
  {
    std::lock_guard<std::mutex> lock(transport_mu_);
    released.swap(transport_);
  }
  if (released) {
    // Retract the direct entries BEFORE the transport they point at can go
    // (no-ops if this pool never registered them).
    clio_direct_read_unregister(pool_id_.ToU64());
    clio_direct_write_unregister(pool_id_.ToU64());
    clio_direct_dev_base_unregister(pool_id_.ToU64());
  }
  // Not destroyed here: a Write, Read or allocation still running on another
  // worker holds its own reference, and the transport is destroyed when the
  // last of those releases it. Destroying it now freed memory under them.
}

std::shared_ptr<BdevTransport> Runtime::Transport() const {
  std::lock_guard<std::mutex> lock(transport_mu_);
  return transport_;
}

// ---------------------------------------------------------------------------
// PollPredictionServer
//
// Background thread body.  Every kHealthPollIntervalSec seconds it:
//   1. Reads SMART attributes for this device via SystemInfo.
//   2. Posts them to the local prediction server (server.py).
//   3. Parses "days_remaining" from the JSON response.
//   4. Stores the result in predicted_ttl_days_ so GetStats() can expose it
//      to the CTE on the next poll without any external daemon involved.
// ---------------------------------------------------------------------------
void Runtime::PollPredictionServer() {
  // Derive the drive type string ("hdd" or "ssd") from the pool / device name.
  const std::string drive_type = ctp::SystemInfo::DeriveDriveType(pool_name_);

  while (!health_poll_stop_.load(std::memory_order_relaxed)) {
    try {
      // Step 1: collect SMART attributes.
      const std::string health_json =
          ctp::SystemInfo::GetDeviceHealthStats(pool_name_);

      // Step 2 & 3: post to prediction server and get back a JSON response
      // that contains "days_remaining": <int> | null.
      const std::string pred_json =
          ctp::SystemInfo::PredictDriveFailure(drive_type, health_json, pool_name_);

      // Only a response that actually carries "days_remaining" updates the
      // TTL. An {"error": ...} reply (server unreachable) must retain the last
      // known value -- otherwise it clobbers a lifespan injected via
      // SetLifespan whenever this poll lands after it.
      std::optional<clio::run::u32> new_ttl = ParseDaysRemaining(pred_json);
      if (new_ttl.has_value()) {
        predicted_ttl_days_.store(*new_ttl, std::memory_order_relaxed);
      }

    } catch (...) {
      // If the prediction server is unreachable, silently retain the last
      // known TTL rather than falsely marking the drive as dead.
    }

    // Sleep in 1-second increments so we can wake promptly on stop.
    for (unsigned s = 0;
         s < kHealthPollIntervalSec &&
         !health_poll_stop_.load(std::memory_order_relaxed);
         ++s) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
}

}  // namespace clio::run::bdev

// Define ChiMod entry points using CLIO_TASK_CC macro
CLIO_TASK_CC(clio::run::bdev::Runtime)
