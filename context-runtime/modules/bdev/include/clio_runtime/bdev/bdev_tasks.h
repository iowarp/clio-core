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

#ifndef BDEV_TASKS_H_
#define BDEV_TASKS_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/config_manager.h>
#include <clio_ctp/introspect/system_info.h>
#include <yaml-cpp/yaml.h>
#include <clio_ctp/util/msan.h>

#include <cctype>
#include <string>

#include "autogen/bdev_methods.h"
// Include admin tasks for BaseCreateTask
#include <clio_runtime/admin/admin_tasks.h>

/**
 * Task struct definitions for bdev
 *
 * Defines tasks for block device operations with libaio and data allocation
 */

namespace clio::run::bdev {

using MonitorTask = clio::run::admin::MonitorTask;

/**
 * Default RAM-tier sizing policy.
 *
 * When a RAM bdev is configured with a capacity of 0 (e.g. "0g"), it is
 * NOT treated as unbounded. An unbounded RAM tier lets the allocator
 * hand out more than physical memory and OOM-kills the daemon on a
 * shared compute node. Instead it defaults to a fixed fraction of the
 * machine's total physical DRAM. This is the single source of truth for
 * that policy — CTE (context-transfer-engine) uses the same helper so a
 * "0g" RAM device means the same thing whether the bdev is created
 * directly or through CTE's storage config.
 */
constexpr double kDefaultRamCapacityFraction = 0.80;

/** Bytes to use for a RAM bdev configured with capacity 0/"0g": 80% of
 *  total system DRAM. */
inline clio::run::u64 DefaultRamCapacityBytes() {
  return static_cast<clio::run::u64>(
      static_cast<double>(ctp::SystemInfo::GetRamCapacity()) *
      kDefaultRamCapacityFraction);
}

/**
 * Block device type enumeration
 */
enum class BdevType : clio::run::u32 {
  kFile = 0,    // File-based block device (default)
  kRam = 1,     // RAM-based block device
  kHbm = 2,     // GPU High-Bandwidth Memory via cudaMalloc (device memory)
  kPinned = 3,  // Pinned host memory via cudaMallocHost
  kNoop = 4,    // No-op backend for latency testing (no actual I/O)
  kS3 = 5,      // Amazon S3 object store backend
  kGcs = 6,     // Google Cloud Storage object store backend
  kDaos = 7     // Native DAOS backend (a DFS file driven through libdfs)
};

/**
 * When a memory-backed bdev (kRam / kPinned) commits its backing pages.
 *
 * Lazy allocation inside the I/O path is expensive, and for kPinned it is
 * pathological: a cudaMallocHost(1 GiB) executed on the first write to a page
 * costs ~550 ms, paid by whichever I/O happened to touch that page first. Even
 * for pageable kRam, a never-touched page faults in 4 KiB at a time under the
 * writer, which pins a GPU device->host copy to the slowest path the driver
 * offers (~12 GB/s cold vs ~18 GB/s warm vs ~27 GB/s pinned, measured).
 * kEager moves that cost to Init(), off the I/O path.
 *
 * kLazy is the escape hatch in the other direction: a pool may DECLARE a large
 * RAM capacity it never actually fills, and eagerly committing the declared
 * size would waste — or on a shared node, exhaust — physical memory. kLazy
 * keeps the pre-fix behaviour of allocating pages only on first touch.
 *
 * kAuto is the default and preserves existing behaviour: preallocate exactly
 * when the pool was given an explicit size, since a sized pool is one whose
 * memory footprint the operator has already agreed to.
 */
enum class AllocPolicy : clio::run::u32 {
  kAuto = 0,   // Preallocate iff total_size_ != 0 (default)
  kEager = 1,  // Always preallocate + pre-fault in Init() (needs a known size)
  kLazy = 2,   // Allocate pages on first touch, in the I/O path
};

/**
 * Block structure for data allocation
 */
struct Block {
  clio::run::u64 offset_;      // Offset within file
  clio::run::u64 size_;        // Size of block
  clio::run::u32 block_type_;  // Block size category (BlockSizeCategory:
                               // 512B..1MB; see block_allocator.h)

  // CROSS, not GPU: host code constructs Blocks too -- the deserializer
  // placement-news them in priv::vector::resize, and a __device__-only ctor
  // fails that host instantiation under clang-CUDA's strict checking.
  CTP_CROSS_FUN Block() : offset_(0), size_(0), block_type_(0) {}
  CTP_CROSS_FUN Block(clio::run::u64 offset, clio::run::u64 size, clio::run::u32 block_type)
      : offset_(offset), size_(size), block_type_(block_type) {}

  // Cereal serialization
  template <class Archive>
  CTP_CROSS_FUN void serialize(Archive &ar) {
    ar(offset_, size_, block_type_);
  }
};


/**
 * Performance metrics structure
 */
struct PerfMetrics {
  double read_bandwidth_mbps_;   // Read bandwidth in MB/s
  double write_bandwidth_mbps_;  // Write bandwidth in MB/s
  double read_latency_us_;       // Average read latency in microseconds
  double write_latency_us_;      // Average write latency in microseconds
  double iops_;                  // I/O operations per second

  CTP_CROSS_FUN PerfMetrics()
      : read_bandwidth_mbps_(0.0),
        write_bandwidth_mbps_(0.0),
        read_latency_us_(0.0),
        write_latency_us_(0.0),
        iops_(0.0) {}

  // Cereal serialization
  template <class Archive>
  CTP_CROSS_FUN void serialize(Archive &ar) {
    ar(read_bandwidth_mbps_, write_bandwidth_mbps_, read_latency_us_,
       write_latency_us_, iops_);
  }
};

/**
 * Persistence level for block devices
 */
enum class PersistenceLevel : clio::run::u32 {
  kVolatile = 0,            // RAM-backed, lost on crash (e.g., RAM bdev)
  kTemporaryNonVolatile = 1, // File-backed but not long-term (e.g., local SSD scratch)
  kLongTerm = 2             // Durable persistent storage (e.g., PFS, NVMe)
};

/**
 * CreateParams for bdev chimod
 * Contains configuration parameters for bdev container creation
 */
struct CreateParams {
  // bdev-specific parameters
  BdevType bdev_type_;   // Block device type (file or RAM)
  clio::run::u64 total_size_;  // Total size for allocation (0 = file size for kFile,
                         // required for kRam)
  clio::run::u32 io_depth_;    // libaio queue depth (ignored for kRam)
  clio::run::u32 alignment_;   // I/O alignment (default 4096)

  // Performance characteristics (user-defined instead of benchmarked)
  PerfMetrics perf_metrics_;  // User-provided performance characteristics

  // Persistence level for this block device
  PersistenceLevel persistence_level_ = PersistenceLevel::kVolatile;
  // True only when the creator SET persistence_level_ (YAML key or the
  // AsyncCreate argument). The default kVolatile is not a promise that the
  // data is disposable -- CTE creates every tier bdev without it -- so only
  // an explicit "volatile" may drop the allocator WAL (see SkipsAllocLog).
  bool persistence_explicit_ = false;

  // When a memory-backed bdev commits its pages (see AllocPolicy). Defaulted
  // here rather than in each constructor so every existing caller — and every
  // ctor below — keeps today's behaviour without being touched.
  AllocPolicy alloc_policy_ = AllocPolicy::kAuto;

  // Path to the persistent allocator-state log (WAL). Empty => logging
  // disabled (no file created), preserving pre-WAL behavior.
  std::string alloc_log_path_;

  // #858: file-backed devices grow the backing file lazily in units of this
  // many bytes instead of truncating the full capacity at compose (on NTFS a
  // plain SetEndOfFile claims the clusters eagerly, so the old full-capacity
  // truncate reserved the whole tier up front). Ignored by RAM/GPU
  // transports. YAML key: growth_unit (size string, e.g. "1GB").
  clio::run::u64 growth_unit_ = clio::run::u64(1) << 30;  // 1 GiB default

  // A file-backed device whose recovered blocks leave less than this free is
  // extended past total_size_ by what is missing, until as much is freed. The
  // CTE asks for its reserve here, so that files can be deleted from a store
  // that was filled to the last byte. 0: never. Ignored by block devices and
  // by the other transports.
  clio::run::u64 spare_when_full_ = 0;

  // Incremental population unit for the RAM bdev's sparse SHM mapping: when
  // an allocation crosses the populated watermark, the next this-many bytes
  // are bulk-faulted (SystemInfo::BulkFault) so data memcpys stop paying one
  // demand fault per 4KB. 0 disables population (pure lazy faulting).
  // Helper threads stay eight units ahead of the allocations, so committed
  // memory is bounded by the high-water mark plus nine units. YAML key: populate_unit (size string).
  clio::run::u64 populate_unit_ = clio::run::u64(64) << 20;  // 64 MiB default

  // Settings that only one bdev type understands, as the YAML text of the
  // block named after that type in the pool's compose entry (an `s3:` block
  // for bdev_type s3, `gcs:` for gcs). The transport parses it at Init; see
  // S3BdevTransport / GcsBdevTransport for the keys. Empty => none given, and
  // the transport falls back to its environment variables. Holds credentials,
  // so it is never logged.
  std::string ext_yaml_;

  // Required: chimod library name for module manager
  static constexpr const char *chimod_lib_name = "clio_bdev";

  // Default constructor (defaults to file-based with conservative performance
  // estimates)
  CreateParams()
      : bdev_type_(BdevType::kFile),
        total_size_(0),
        io_depth_(32),
        alignment_(4096) {
    // Set conservative default performance characteristics
    perf_metrics_.read_bandwidth_mbps_ = 100.0;  // 100 MB/s
    perf_metrics_.write_bandwidth_mbps_ = 80.0;  // 80 MB/s
    perf_metrics_.read_latency_us_ = 1000.0;     // 1ms
    perf_metrics_.write_latency_us_ = 1200.0;    // 1.2ms
    perf_metrics_.iops_ = 1000.0;                // 1000 IOPS
  }

  // Constructor with basic parameters (uses default performance)
  CreateParams(BdevType bdev_type, clio::run::u64 total_size = 0,
               clio::run::u32 io_depth = 32, clio::run::u32 alignment = 4096)
      : bdev_type_(bdev_type),
        total_size_(total_size),
        io_depth_(io_depth),
        alignment_(alignment) {
    // Set conservative default performance characteristics, then let the
    // device type refine them. This ctor is what RegisterTarget uses for every
    // CTE storage target, so without the refinement a kHbm target and a kRam
    // target report identical bandwidth to the DPE and the GPU tier is never
    // selected.
    perf_metrics_.read_bandwidth_mbps_ = 100.0;
    perf_metrics_.write_bandwidth_mbps_ = 80.0;
    perf_metrics_.read_latency_us_ = 1000.0;
    perf_metrics_.write_latency_us_ = 1200.0;
    perf_metrics_.iops_ = 1000.0;
    ApplyDefaultPerfForType();

    // Debug: Log what parameters were received
    HLOG(kDebug,
         "DEBUG: CreateParams constructor called with: bdev_type={}, "
         "total_size={}, io_depth={}, alignment={}",
         static_cast<clio::run::u32>(bdev_type_), total_size_, io_depth_, alignment_);
  }

  // Constructor with optional performance metrics (as last parameter)
  CreateParams(BdevType bdev_type, clio::run::u64 total_size, clio::run::u32 io_depth,
               clio::run::u32 alignment, const PerfMetrics *perf_metrics = nullptr,
               const std::string &alloc_log_path = "",
               clio::run::u64 growth_unit = clio::run::u64(1) << 30,
               int persistence_level = -1,
               const std::string &ext_yaml = "",
               clio::run::u64 spare_when_full = 0)
      : bdev_type_(bdev_type),
        total_size_(total_size),
        io_depth_(io_depth),
        alignment_(alignment),
        alloc_log_path_(alloc_log_path),
        growth_unit_(growth_unit),
        spare_when_full_(spare_when_full),
        ext_yaml_(ext_yaml) {
    // persistence_level < 0: not specified (keep the default, not explicit).
    if (persistence_level >= 0) {
      persistence_level_ = static_cast<PersistenceLevel>(persistence_level);
      persistence_explicit_ = true;
    }
    // Set performance metrics (use provided metrics or defaults)
    if (perf_metrics != nullptr) {
      perf_metrics_ = *perf_metrics;
      HLOG(kDebug,
           "DEBUG: CreateParams constructor called with custom performance: "
           "bdev_type={}, total_size={}, io_depth={}, alignment={}, "
           "read_bw={}, write_bw={}",
           static_cast<clio::run::u32>(bdev_type_), total_size_, io_depth_,
           alignment_, perf_metrics_.read_bandwidth_mbps_,
           perf_metrics_.write_bandwidth_mbps_);
    } else {
      // Use default performance characteristics, refined by device type.
      perf_metrics_.read_bandwidth_mbps_ = 100.0;
      perf_metrics_.write_bandwidth_mbps_ = 80.0;
      perf_metrics_.read_latency_us_ = 1000.0;
      perf_metrics_.write_latency_us_ = 1200.0;
      perf_metrics_.iops_ = 1000.0;
      ApplyDefaultPerfForType();
      HLOG(kDebug,
           "DEBUG: CreateParams constructor called with default performance: "
           "bdev_type={}, total_size={}, io_depth={}, alignment={}",
           static_cast<clio::run::u32>(bdev_type_), total_size_, io_depth_,
           alignment_);
    }
  }

  // Serialization support for cereal
  template <class Archive>
  void serialize(Archive &ar) {
    ar(bdev_type_, total_size_, io_depth_, alignment_, perf_metrics_,
       persistence_level_, alloc_policy_, alloc_log_path_, growth_unit_,
       populate_unit_, persistence_explicit_, ext_yaml_, spare_when_full_);
  }

  /**
   * A bdev explicitly marked volatile keeps no allocator WAL: its contents
   * do not survive a restart by contract (CTE already drops every block on a
   * volatile target when it recovers), so the log's appends and its periodic
   * fdatasync are pure overhead. An explicit alloc_log path still wins.
   */
  bool SkipsAllocLog() const {
    return persistence_explicit_ &&
           persistence_level_ == PersistenceLevel::kVolatile &&
           alloc_log_path_.empty();
  }

  /**
   * Set perf_metrics_ to values representative of bdev_type_.
   *
   * These only need to be ORDERED correctly -- the DPE ranks targets by them,
   * it does not model absolute throughput. Device HBM must outrank host RAM,
   * host RAM must outrank pinned staging and disk.
   */
  void ApplyDefaultPerfForType() {
    switch (bdev_type_) {
      case BdevType::kHbm:  // on-device HBM: ~1-3 TB/s on current parts
        perf_metrics_.read_bandwidth_mbps_ = 1500000.0;
        perf_metrics_.write_bandwidth_mbps_ = 1500000.0;
        perf_metrics_.read_latency_us_ = 1.0;
        perf_metrics_.write_latency_us_ = 1.0;
        perf_metrics_.iops_ = 10000000.0;
        break;
      case BdevType::kRam:  // host DRAM
        perf_metrics_.read_bandwidth_mbps_ = 20000.0;
        perf_metrics_.write_bandwidth_mbps_ = 20000.0;
        perf_metrics_.read_latency_us_ = 5.0;
        perf_metrics_.write_latency_us_ = 5.0;
        perf_metrics_.iops_ = 1000000.0;
        break;
      case BdevType::kPinned:  // host DRAM reachable by DMA, but staged
        perf_metrics_.read_bandwidth_mbps_ = 12000.0;
        perf_metrics_.write_bandwidth_mbps_ = 12000.0;
        perf_metrics_.read_latency_us_ = 10.0;
        perf_metrics_.write_latency_us_ = 10.0;
        perf_metrics_.iops_ = 500000.0;
        break;
      default:  // kFile / kS3 / kGcs / kDaos / kNoop keep the conservative
                // estimates
        break;
    }
  }

  /**
   * Load configuration from PoolConfig (for compose mode)
   * @param pool_config Pool configuration from compose section
   */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    // Parse YAML config string
    YAML::Node config = YAML::Load(pool_config.config_);
    // yaml-cpp is a prebuilt .so: the scalars its scanner just
    // produced carry no MSan shadow, so every key lookup and
    // .as<>() below reads memory it has no record of. One walk
    // here covers the whole tree.
    ctp::MsanUnpoisonYaml(config);

    // Load bdev type (optional, defaults to kFile)
    if (config["bdev_type"]) {
      std::string type_str = config["bdev_type"].as<std::string>();
      if (type_str == "file") {
        bdev_type_ = BdevType::kFile;
      } else if (type_str == "ram") {
        bdev_type_ = BdevType::kRam;
      } else if (type_str == "hbm") {
        bdev_type_ = BdevType::kHbm;
      } else if (type_str == "pinned") {
        bdev_type_ = BdevType::kPinned;
      } else if (type_str == "noop") {
        bdev_type_ = BdevType::kNoop;
      } else if (type_str == "s3") {
        bdev_type_ = BdevType::kS3;
      } else if (type_str == "gcs") {
        bdev_type_ = BdevType::kGcs;
      } else if (type_str == "daos") {
        bdev_type_ = BdevType::kDaos;
      }
      // The type's own settings block, e.g. `s3: {region: ..., access_key_id:
      // ...}` for bdev_type s3. Kept as YAML text for the transport to read.
      if (config[type_str] && config[type_str].IsMap()) {
        ext_yaml_ = YAML::Dump(config[type_str]);
      }
      // The type now implies its speed. Before this, EVERY bdev type kept the
      // conservative file defaults (100/80 MB/s), so a kHbm tier and a kRam
      // tier were indistinguishable to MaxBwDpe: they tied on write bandwidth
      // and the tie fell to input order, which put RAM first. The effect was
      // that a configured GPU tier never received a single blob -- the "GPU
      // tier" measurements were host-tier measurements. An explicit
      // perf_metrics block below still overrides these.
      ApplyDefaultPerfForType();
    }

    // Load capacity/total_size (parse size strings like "2GB", "512MB")
    if (config["capacity"]) {
      std::string capacity_str = config["capacity"].as<std::string>();
      total_size_ = ctp::ConfigParse::ParseSize(capacity_str);
    }

    // Load page allocation policy (optional, defaults to auto). Case-insensitive;
    // an unrecognized value falls back to kAuto with a warning rather than
    // failing the pool creation.
    if (config["alloc"]) {
      std::string alloc_str = config["alloc"].as<std::string>();
      std::string alloc_lc;
      alloc_lc.reserve(alloc_str.size());
      for (char c : alloc_str) {
        alloc_lc.push_back(
            static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
      }
      if (alloc_lc == "auto") {
        alloc_policy_ = AllocPolicy::kAuto;
      } else if (alloc_lc == "eager") {
        alloc_policy_ = AllocPolicy::kEager;
      } else if (alloc_lc == "lazy") {
        alloc_policy_ = AllocPolicy::kLazy;
      } else {
        alloc_policy_ = AllocPolicy::kAuto;
        HLOG(kWarning,
             "bdev: unknown alloc policy '{}' (expected auto|eager|lazy); "
             "falling back to auto",
             alloc_str);
      }
    }

    // Load io_depth (optional)
    if (config["io_depth"]) {
      io_depth_ = config["io_depth"].as<clio::run::u32>();
    }

    // Load alignment (optional)
    if (config["alignment"]) {
      alignment_ = config["alignment"].as<clio::run::u32>();
    }

    // Load lazy-growth unit for file-backed devices (optional, default 1GB)
    if (config["growth_unit"]) {
      std::string growth_str = config["growth_unit"].as<std::string>();
      growth_unit_ = ctp::ConfigParse::ParseSize(growth_str);
    }

    // Load RAM-bdev incremental population unit (optional, default 64MB)
    if (config["populate_unit"]) {
      std::string populate_str = config["populate_unit"].as<std::string>();
      populate_unit_ = ctp::ConfigParse::ParseSize(populate_str);
    }

    // Load performance metrics (optional)
    if (config["perf_metrics"]) {
      auto perf = config["perf_metrics"];
      if (perf["read_bandwidth_mbps"]) {
        perf_metrics_.read_bandwidth_mbps_ =
            perf["read_bandwidth_mbps"].as<double>();
      }
      if (perf["write_bandwidth_mbps"]) {
        perf_metrics_.write_bandwidth_mbps_ =
            perf["write_bandwidth_mbps"].as<double>();
      }
      if (perf["read_latency_us"]) {
        perf_metrics_.read_latency_us_ = perf["read_latency_us"].as<double>();
      }
      if (perf["write_latency_us"]) {
        perf_metrics_.write_latency_us_ = perf["write_latency_us"].as<double>();
      }
      if (perf["iops"]) {
        perf_metrics_.iops_ = perf["iops"].as<double>();
      }
    }

    // Load allocator-state log path (optional). Empty => logging disabled.
    if (config["alloc_log"]) {
      alloc_log_path_ = config["alloc_log"].as<std::string>();
    }

    if (config["persistence_level"]) {
      std::string pl_str = config["persistence_level"].as<std::string>();
      if (pl_str == "volatile") {
        persistence_level_ = PersistenceLevel::kVolatile;
        persistence_explicit_ = true;
      } else if (pl_str == "temporary") {
        persistence_level_ = PersistenceLevel::kTemporaryNonVolatile;
        persistence_explicit_ = true;
      } else if (pl_str == "long_term") {
        persistence_level_ = PersistenceLevel::kLongTerm;
        persistence_explicit_ = true;
      }
    }
  }
};

/**
 * CreateTask - Initialize the bdev container
 * Type alias for GetOrCreatePoolTask with CreateParams (uses kGetOrCreatePool
 * method) Non-admin modules should use GetOrCreatePoolTask instead of
 * BaseCreateTask
 */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<CreateParams>;

/** Input of the inline kAllocateBlocks (Container::InlineOp). */
struct AllocateRequest {
  clio::run::u64 size_ = 0;       /**< Bytes to allocate */
  clio::run::u64 leave_free_ = 0; /**< See AllocateBlocksTask::leave_free_ */
};

/**
 * AllocateBlocksTask - Allocate multiple blocks with specified total size
 */
struct AllocateBlocksTask : public clio::run::Task {
  // Task-specific data
  IN clio::run::u64 size_;  // Requested total size
  /** Fail unless this many bytes stay free afterwards (0: no condition). A
   *  caller that keeps a reserve passes its size, except in the requests
   *  that may use it (#1684). */
  IN clio::run::u64 leave_free_;
  OUT clio::run::priv::vector<Block> blocks_;  // Allocated blocks information

  /** SHM default constructor */
  CTP_CROSS_FUN AllocateBlocksTask() : clio::run::Task(), size_(0), leave_free_(0), blocks_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit AllocateBlocksTask(const clio::run::TaskId &task_node,
                              const clio::run::PoolId &pool_id,
                              const clio::run::PoolQuery &pool_query, clio::run::u64 size,
                              clio::run::u64 leave_free = 0)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kAllocateBlocks), size_(size), leave_free_(leave_free), blocks_(CLIO_PRIV_ALLOC) {
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(size_, leave_free_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(blocks_);
  }

  /**
   * Copy from another AllocateBlocksTask (assumes this task is already
   * constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<AllocateBlocksTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy AllocateBlocksTask-specific fields
    size_ = other->size_;
    leave_free_ = other->leave_free_;
    blocks_ = other->blocks_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<AllocateBlocksTask>();
    // Allocation is partitioned across the replicas: each contributes the
    // blocks IT reserved, so the origin accumulates the union. Element-wise
    // push_back keeps every Block in the ORIGIN's allocator — assigning the
    // replica's vector would adopt a foreign segment's buffer.
    for (size_t i = 0; i < replica->blocks_.size(); ++i) {
      blocks_.push_back(replica->blocks_[i]);
    }
  }
};

/** What a FreeBlocksTask does with its blocks (#1605). */
enum class FreeMode : clio::run::u32 {
  kNow = 0,      /**< Free them: they can be allocated again at once */
  kHold = 1,     /**< Mark them dropped; they stay allocated, across a restart
                      too, until kRelease or kInUse */
  kRelease = 2,  /**< Free blocks marked by kHold */
  kInUse = 3     /**< Restart, before anything is allocated: a recovered blob
                      uses them, so they are allocated, never held, whatever
                      the allocator log kept */
};

/**
 * FreeBlocksTask - Free allocated blocks, or hold them until the metadata log
 * that stops referencing them is durable (see FreeMode)
 */
struct FreeBlocksTask : public clio::run::Task {
  // Task-specific data
  IN clio::run::priv::vector<Block> blocks_;  // Blocks to free
  IN clio::run::u32 mode_ = 0;                // FreeMode
  IN clio::run::u32 owner_container_ = 0;     // kHold: container holding them
  IN clio::run::u64 owner_pool_ = 0;          // kHold: pool id of that container

  /** SHM default constructor */
  CTP_CROSS_FUN FreeBlocksTask() : clio::run::Task(), blocks_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor for multiple blocks */
  explicit FreeBlocksTask(const clio::run::TaskId &task_node,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query,
                          const std::vector<Block> &blocks)
      : clio::run::Task(task_node, pool_id, pool_query, 10), blocks_(CLIO_PRIV_ALLOC) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kFreeBlocks;
    task_flags_.Clear();
    pool_query_ = pool_query;

    // Copy blocks from std::vector to clio::run::priv::vector
    for (const auto &block : blocks) {
      blocks_.push_back(block);
    }
  }

  /** Emplace constructor for GPU (priv::vector) */
  CTP_CROSS_FUN explicit FreeBlocksTask(const clio::run::TaskId &task_node,
                          const clio::run::PoolId &pool_id,
                          const clio::run::PoolQuery &pool_query,
                          const clio::run::priv::vector<Block> &blocks)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kFreeBlocks),
        blocks_(blocks) {
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(blocks_, mode_, owner_container_, owner_pool_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // No additional output parameters
  }

  /**
   * Copy from another FreeBlocksTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<FreeBlocksTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy FreeBlocksTask-specific fields
    blocks_ = other->blocks_;
    mode_ = other->mode_;
    owner_container_ = other->owner_container_;
    owner_pool_ = other->owner_pool_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * WriteTask - Write data to a block using libaio
 */
struct WriteTask : public clio::run::Task {
  // Task-specific data
  IN clio::run::priv::vector<Block> blocks_;  // Blocks to write to
  IN ctp::ipc::ShmPtr<> data_;              // Data to write (pointer-based)
  IN size_t length_;                    // Size of data to write
  OUT clio::run::u64 bytes_written_;          // Number of bytes actually written
  OUT clio::run::u32 io_error_;               // ctp::IoError category (0 == kOk)

  /** SHM default constructor */
  CTP_CROSS_FUN WriteTask() : clio::run::Task(), blocks_(CLIO_PRIV_ALLOC), length_(0), bytes_written_(0), io_error_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit WriteTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query,
                     const clio::run::priv::vector<Block> &blocks, ctp::ipc::ShmPtr<> data,
                     size_t length)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kWrite),
        blocks_(blocks),
        data_(data),
        length_(length),
        bytes_written_(0),
        io_error_(0) {
  }

  /** Destructor - free buffer if TASK_DATA_OWNER is set */
  CTP_CROSS_FUN ~WriteTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(data_.Cast<char>());
      }
    }
#endif
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(blocks_, length_);
    // Use bulk transfer for data pointer - BULK_XFER for actual data
    // transmission
    ar.bulk(data_, length_, BULK_XFER);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(bytes_written_, io_error_);
  }

  /** AggregateOut */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<WriteTask>();
    // Each replica writes its own slice, so bytes are SUMMED; the first
    // non-zero io_error_ wins so a later success cannot mask a failure.
    bytes_written_ += replica->bytes_written_;
    if (io_error_ == 0) {
      io_error_ = replica->io_error_;
    }
  }

  /**
   * Copy from another WriteTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<WriteTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy WriteTask-specific fields
    blocks_ = other->blocks_;
    data_ = other->data_;
    length_ = other->length_;
    bytes_written_ = other->bytes_written_;
    io_error_ = other->io_error_;
  }
};

/**
 * ReadTask - Read data from a block using libaio
 */
struct ReadTask : public clio::run::Task {
  // Task-specific data
  IN clio::run::priv::vector<Block> blocks_;  // Blocks to read from
  OUT ctp::ipc::ShmPtr<> data_;             // Read data (pointer-based)
  INOUT size_t
      length_;  // Size of data buffer (IN: buffer size, OUT: actual size)
  OUT clio::run::u64 bytes_read_;  // Number of bytes actually read
  OUT clio::run::u32 io_error_;    // ctp::IoError category (0 == kOk)

  /** SHM default constructor */
  CTP_CROSS_FUN ReadTask() : clio::run::Task(), blocks_(CLIO_PRIV_ALLOC), length_(0), bytes_read_(0), io_error_(0) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit ReadTask(const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query,
                    const clio::run::priv::vector<Block> &blocks, ctp::ipc::ShmPtr<> data,
                    size_t length)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kRead),
        blocks_(blocks),
        data_(data),
        length_(length),
        bytes_read_(0),
        io_error_(0) {
  }

  /** Destructor - free buffer if TASK_DATA_OWNER is set */
  CTP_CROSS_FUN ~ReadTask() {
#if !CTP_IS_DEVICE_PASS
    if (task_flags_.Any(TASK_DATA_OWNER) && !data_.IsNull()) {
      auto *ipc_manager = CLIO_CPU_IPC;
      if (ipc_manager) {
        ipc_manager->FreeBuffer(data_.Cast<char>());
      }
    }
#endif
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(blocks_, length_);
    // Use BULK_EXPOSE to indicate metadata only - receiver will allocate buffer
    ar.bulk(data_, length_, BULK_EXPOSE);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    // length_ is INOUT: a response may shorten it (a short read) but never
    // grow it past the buffer the caller exposed, because the bulk below is
    // copied into that buffer using it. When saving, `length` is just
    // length_; when loading, a larger value from the wire is ignored.
    size_t length = length_;
    ar(length, bytes_read_, io_error_);
    if (length < length_) length_ = length;
    // Use BULK_XFER to actually transfer the read data back
    ar.bulk(data_, length_, BULK_XFER);
  }

  /** AggregateOut */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<ReadTask>();
    // data_ is a ShmPtr into the ORIGIN's buffer and the payload already
    // landed there via the bulk transfer — never take the replica's pointer,
    // which addresses a foreign segment.
    // length_ is INOUT: it goes out as the requested length and comes back as
    // the length actually read, so it is adopted rather than reduced (reading
    // one range from several replicas is not a meaningful collective).
    length_ = replica->length_;
    bytes_read_ += replica->bytes_read_;
    if (io_error_ == 0) {
      io_error_ = replica->io_error_;
    }
  }

  /**
   * Copy from another ReadTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<ReadTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy ReadTask-specific fields
    blocks_ = other->blocks_;
    data_ = other->data_;
    length_ = other->length_;
    bytes_read_ = other->bytes_read_;
    io_error_ = other->io_error_;
  }
};

/**
 * GetStatsTask - Get performance statistics and remaining size
 */
struct GetStatsTask : public clio::run::Task {
  // Task-specific data (no inputs)
  OUT PerfMetrics metrics_;            // Performance metrics
  OUT clio::run::u64 remaining_size_;  // Remaining allocatable space
  /** The device's allocatable capacity (its configured size -- not the
   *  physical disk under a file bdev). 0 = unknown. */
  OUT clio::run::u64 total_size_;
  OUT clio::run::u32 predicted_ttl_days_; // Predicted device TTL in days (999999 = healthy)

  /** SHM default constructor */
  GetStatsTask()
      : clio::run::Task(), remaining_size_(0), total_size_(0),
        predicted_ttl_days_(999999) {}

  /** Emplace constructor */
  explicit GetStatsTask(const clio::run::TaskId &task_node,
                        const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, 10), remaining_size_(0),
        total_size_(0), predicted_ttl_days_(999999) {
    // Initialize task
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kGetStats;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    // No additional input parameters
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(metrics_, remaining_size_, total_size_, predicted_ttl_days_);
  }

  /**
   * Copy from another GetStatsTask (assumes this task is already constructed)
   * @param other Pointer to the source task to copy from
   */
  void Copy(const ctp::ipc::FullPtr<GetStatsTask> &other) {
    // Copy base Task fields
    Task::Copy(other.template Cast<Task>());
    // Copy GetStatsTask-specific fields
    metrics_ = other->metrics_;
    remaining_size_ = other->remaining_size_;
    total_size_ = other->total_size_;
    predicted_ttl_days_ = other->predicted_ttl_days_;
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    auto replica = other_base.template Cast<GetStatsTask>();
    // Stats are per-device and partitioned: a replica that does not host the
    // bdev answers zeros. Capacity SUMS, the predicted lifetime keeps the
    // WORST (smallest) figure — 999999 is the "healthy" sentinel the origin
    // starts at — and the throughput model is taken from the first replica
    // that actually measured one.
    if (metrics_.read_bandwidth_mbps_ == 0.0 &&
        metrics_.write_bandwidth_mbps_ == 0.0) {
      metrics_ = replica->metrics_;
    }
    remaining_size_ += replica->remaining_size_;
    total_size_ += replica->total_size_;
    if (replica->predicted_ttl_days_ < predicted_ttl_days_) {
      predicted_ttl_days_ = replica->predicted_ttl_days_;
    }
  }
};

/**
 * SetLifespanTask - Inject a predicted remaining device lifetime in days.
 *
 * This task lets tests and administrative flows override the current health
 * signal that bdev reports through GetStats/Monitor. A value of 999999 is
 * treated as healthy, while smaller values are consumed by CTE's TTL filter.
 */
struct SetLifespanTask : public clio::run::Task {
  IN clio::run::u32 lifespan_days_;

  CTP_CROSS_FUN SetLifespanTask()
      : clio::run::Task(), lifespan_days_(999999) {}

  CTP_CROSS_FUN explicit SetLifespanTask(
      const clio::run::TaskId &task_node, const clio::run::PoolId &pool_id,
      const clio::run::PoolQuery &pool_query, clio::run::u32 lifespan_days)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSetLifespan),
        lifespan_days_(lifespan_days) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSetLifespan;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(lifespan_days_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<SetLifespanTask> &other) {
    Task::Copy(other.template Cast<Task>());
    lifespan_days_ = other->lifespan_days_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * FlushAllocLogTask - Periodic task that flushes (and compacts) the
 * persistent allocator-state log. Registered as TASK_PERIODIC from Create
 * when an alloc_log_path is configured. Carries no I/O parameters.
 */
struct FlushAllocLogTask : public clio::run::Task {
  /** SHM default constructor */
  CTP_CROSS_FUN FlushAllocLogTask() : clio::run::Task() {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit FlushAllocLogTask(const clio::run::TaskId &task_node,
                                           const clio::run::PoolId &pool_id,
                                           const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kFlushAllocLog) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kFlushAllocLog;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  /** Copy from another FlushAllocLogTask */
  void Copy(const ctp::ipc::FullPtr<FlushAllocLogTask> &other) {
    Task::Copy(other.template Cast<Task>());
  }

  /** AggregateOut replica results into this task */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * SyncTask - Make every byte written to this bdev, and its allocator state,
 * durable (fdatasync on a file bdev; a no-op for memory tiers). The fsync
 * path of the CTE sends one per bdev that holds a synced file's blocks.
 */
struct SyncTask : public clio::run::Task {
  /** SHM default constructor */
  CTP_CROSS_FUN SyncTask() : clio::run::Task() {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit SyncTask(const clio::run::TaskId &task_node,
                                  const clio::run::PoolId &pool_id,
                                  const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kSync) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kSync;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  /** Copy from another SyncTask */
  void Copy(const ctp::ipc::FullPtr<SyncTask> &other) {
    Task::Copy(other.template Cast<Task>());
  }

  /** AggregateOut replica results into this task (no OUT fields). */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
  }
};

/**
 * ListHeldTask - The blocks a container holds (FreeMode::kHold). Asked at a
 * restart, to free those that no recovered blob uses.
 */
struct ListHeldTask : public clio::run::Task {
  IN clio::run::u32 owner_container_;  ///< container asking
  IN clio::run::u64 owner_pool_;       ///< its pool id (PoolId::ToU64)
  OUT clio::run::priv::vector<Block> blocks_;  ///< its held blocks

  /** SHM default constructor */
  CTP_CROSS_FUN ListHeldTask()
      : clio::run::Task(), owner_container_(0), owner_pool_(0),
        blocks_(CLIO_PRIV_ALLOC) {}

  /** Emplace constructor */
  CTP_CROSS_FUN explicit ListHeldTask(const clio::run::TaskId &task_node,
                                      const clio::run::PoolId &pool_id,
                                      const clio::run::PoolQuery &pool_query,
                                      clio::run::u64 owner_pool,
                                      clio::run::u32 owner_container)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kListHeld),
        owner_container_(owner_container), owner_pool_(owner_pool),
        blocks_(CLIO_PRIV_ALLOC) {}

  /** Serialize IN and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(owner_container_, owner_pool_);
  }

  /** Serialize OUT and INOUT parameters */
  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(blocks_);
  }

  /** Copy from another ListHeldTask */
  void Copy(const ctp::ipc::FullPtr<ListHeldTask> &other) {
    Task::Copy(other.template Cast<Task>());
    owner_container_ = other->owner_container_;
    owner_pool_ = other->owner_pool_;
    blocks_ = other->blocks_;
  }

  /** AggregateOut: the union of the replicas' blocks (OUT fields only). */
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto replica = other_base.template Cast<ListHeldTask>();
    for (size_t i = 0; i < replica->blocks_.size(); ++i) {
      blocks_.push_back(replica->blocks_[i]);
    }
  }
};

/**
 * UpdateTask - Send device/pinned memory pointers to the GPU container.
 * Called by the CPU bdev runtime after allocating kHbm or kPinned memory,
 * so the GPU-side GpuRuntime container can perform direct device memcpy.
 */
struct UpdateTask : public clio::run::Task {
  IN clio::run::u64 hbm_ptr_;     ///< Device pointer to HBM buffer (0 if none)
  IN clio::run::u64 pinned_ptr_;  ///< Pinned host pointer (0 if none)
  IN clio::run::u64 hbm_size_;    ///< Byte size of the HBM buffer
  IN clio::run::u64 pinned_size_; ///< Byte size of the pinned buffer
  IN clio::run::u64 total_size_;  ///< Allocatable size (max of hbm/pinned)
  IN clio::run::u32 bdev_type_;   ///< BdevType enum value
  IN clio::run::u32 alignment_;   ///< Allocation alignment in bytes

  CTP_CROSS_FUN UpdateTask()
      : clio::run::Task(), hbm_ptr_(0), pinned_ptr_(0), hbm_size_(0),
        pinned_size_(0), total_size_(0), bdev_type_(0), alignment_(4096) {}

  explicit UpdateTask(const clio::run::TaskId &task_node,
                      const clio::run::PoolId &pool_id,
                      const clio::run::PoolQuery &pool_query,
                      clio::run::u64 hbm_ptr, clio::run::u64 pinned_ptr,
                      clio::run::u64 hbm_size, clio::run::u64 pinned_size,
                      clio::run::u64 total_size, clio::run::u32 bdev_type,
                      clio::run::u32 alignment)
      : clio::run::Task(task_node, pool_id, pool_query, 10),
        hbm_ptr_(hbm_ptr), pinned_ptr_(pinned_ptr),
        hbm_size_(hbm_size), pinned_size_(pinned_size),
        total_size_(total_size), bdev_type_(bdev_type), alignment_(alignment) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kUpdate;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(hbm_ptr_, pinned_ptr_, hbm_size_, pinned_size_,
       total_size_, bdev_type_, alignment_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
  }

  void Copy(const ctp::ipc::FullPtr<UpdateTask> &other) {
    Task::Copy(other.template Cast<Task>());
    hbm_ptr_     = other->hbm_ptr_;
    pinned_ptr_  = other->pinned_ptr_;
    hbm_size_    = other->hbm_size_;
    pinned_size_ = other->pinned_size_;
    total_size_  = other->total_size_;
    bdev_type_   = other->bdev_type_;
    alignment_   = other->alignment_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    // OUT fields ONLY -- never Copy() (issue #915): a whole-task assignment
    // destroys this ORIGIN's identity and re-assigns IN shm members across
    // allocator segments. See Task::AggregateOut for the full contract.
    // This task declares no OUT fields, so the base call above (return code +
    // completer) is the entire merge.
  }
};

/**
 * Standard DestroyTask for bdev
 * All ChiMods should use the same DestroyTask structure from admin
 */
using DestroyTask = clio::run::admin::DestroyTask;

}  // namespace clio::run::bdev

#endif  // BDEV_TASKS_H_
