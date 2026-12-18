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

#ifndef CLIO_CAE_CORE_RUNTIME_H_
#define CLIO_CAE_CORE_RUNTIME_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_cae/core/core_tasks.h>
#include <clio_cte/core/shared_client.h>
#include <clio_cte/core/core_task_stats.h>
#include <clio_cae/core/factory/pagify.h>
#include <clio_cae/core/factory/assimilation_ctx.h>
#include <clio_cae/core/factory/base_assimilator.h>
#include <clio_cae/core/core_client.h>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>

// The long-lived container owns the S3 keep-alive connection pool the s3://
// assimilator leases from (see s3_conn_pool.h). Only runtime TUs include this
// header, and they carry the bdev module's include path, so pulling in the Poco
// transport here is confined to the runtime library.
#ifdef CLIO_ENABLE_S3_REST
#include <clio_cae/core/factory/s3_conn_pool.h>
#include <clio_cae/core/factory/s3_file_assimilator.h>
#endif

// Forward declaration for CTE client
namespace clio::cte::core {
  class Client;
}

namespace clio::cae::core {

class Runtime : public clio::run::Container {
 public:
  // CreateParams type used by CLIO_TASK_CC macro for lib_name access
  using CreateParams = clio::cae::core::CreateParams;

  Runtime() = default;

  /**
   * The keep-alive tally is emitted here, in the C++ destructor, NOT in the
   * kDestroy task method. PoolManager::DestroyAllContainers() (the graceful
   * runtime-shutdown path) runs container destructors only -- it deliberately
   * does not dispatch ChiMod Destroy *task* methods, because driving a
   * coroutine inline during finalize crashes; routing them through the workers
   * is tracked as #563. A tally in kDestroy is therefore unreachable on every
   * ordinary shutdown. The destructor runs on both paths (explicit pool
   * destroy and shutdown), so it is the only placement that always fires.
   * Still early enough for HLOG: DestroyAllContainers precedes StopWorkers,
   * and logs its own "Destroyed N container(s)" line right after this.
   */
  ~Runtime() override {
#ifdef CLIO_ENABLE_S3_REST
    // sockets==1 & requests>>1 is reuse. No-ops when no S3 I/O happened.
    s3_conn_pool_.LogTally();
#ifdef CAE_ENABLE_S3
    // Where each object's latency actually went. Same placement, same reason.
    // Defined with the S3 assimilator, which only CAE_ENABLE_S3 builds:
    // CLIO_ENABLE_S3_REST alone also comes from the S3 storage tier
    // (CLIO_ENABLE_AMAZON_DRIVE), which does not.
    S3AssimLogPhaseTally();
#endif
#endif
  }

  /**
   * Per-task cost estimate for the scheduler (see Container::GetTaskStats).
   *
   * compute_ is the feature Container::InferCpuTime scales its learned
   * per-method coefficient by. CAE had no override at all, so every one of its
   * tasks reported all-zero stats and the CPU model degenerated to a single
   * constant per method — a 4 KiB PutBlob and a 1 MiB PutBlob were
   * indistinguishable to the scheduler. PutBlob/GetBlob (CTE's task types)
   * scale with their payload at the shared rates in clio_runtime/task_cost.h;
   * every other method is an explicit constant. Both coefficients are learned
   * from real completions afterwards.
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
      case Method::kPutBlob:
        // CAE reuses CTE's blob task types (core_tasks.h aliases them).
        return cost::Data(clio::cte::core::CoreBlobBytes(
            static_cast<const PutBlobTask *>(task)));
      case Method::kGetBlob:
        return cost::Data(clio::cte::core::CoreBlobBytes(
            static_cast<const GetBlobTask *>(task)));
      case Method::kParseOmni:
        // Parsing an OMNI record is CPU-bound text work whose size is not
        // known from the task alone; seed it as clearly non-trivial.
        return cost::Fixed(300, 400.0f);
      case Method::kExportData:
      case Method::kImportData:
        // Moves a whole dataset between a file and CTE — dominated by the
        // file I/O, whose size is only known once the tag/file is opened.
        return cost::Fixed(50, 5000.0f);
      case Method::kSemanticSearch:
        // Embedding comparison across the indexed set: the most CPU-hungry
        // verb this chimod serves.
        return cost::Fixed(1000, 1200.0f);
      case Method::kGetOrCreateTag:
        return cost::Metadata();
      case Method::kCreate:
        return cost::ContainerCreate();
      case Method::kDestroy:
        return cost::ContainerDestroy();
      case Method::kMonitor:
        return cost::Fixed(5, 10.0f);
      default:
        return cost::Metadata();
    }
  }

  // Virtual methods implemented in autogen/core_lib_exec.cc
  clio::run::TaskResume Run(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> task_ptr) override;
  clio::run::u64 GetWorkRemaining() const override;
  void SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive& archive, clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  void LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive& archive,
                clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> AllocLoadTask(clio::run::u32 method, clio::run::LoadTaskArchive& archive) override;
  void LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive& archive,
                     clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> LocalAllocLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive& archive) override;
  void LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive& archive, clio::run::shared_ptr<clio::run::Task>& task_ptr) override;
  clio::run::shared_ptr<clio::run::Task> NewCopyTask(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task>& orig_task_ptr, bool deep) override;
  clio::run::shared_ptr<clio::run::Task> NewTask(clio::run::u32 method) override;
  void AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task>& orig_task,
                 const clio::run::shared_ptr<clio::run::Task>& replica_task) override;
  /**
   * Initialize container with pool information (REQUIRED)
   * This is called by the framework before Create is called
   */
  void Init(const clio::run::PoolId& pool_id, const std::string& pool_name,
            clio::run::u32 container_id = 0) override;


  /**
   * Monitor container state (Method::kMonitor)
   */
  clio::run::TaskResume Monitor(clio::run::shared_ptr<MonitorTask> &task);

  /**
   * Create the container (Method::kCreate)
   * This method creates queues and sets up container resources
   * NOTE: Container is already initialized via Init() before Create is called
   */
  clio::run::TaskResume Create(clio::run::shared_ptr<CreateTask> &task);

  /**
   * Destroy the container (Method::kDestroy)
   */
  clio::run::TaskResume Destroy(clio::run::shared_ptr<DestroyTask> &task) {
    // The "CAE S3 keepalive TOTAL" tally is emitted from ~Runtime(), not here:
    // this task method is not dispatched on runtime shutdown (see the ctor
    // comment and #563), so a tally here would never be seen in practice.
    HLOG(kInfo, "Core container destroyed for pool: {} (ID: {})",
          pool_name_, pool_id_);
    CLIO_TASK_BODY_BEGIN
    CLIO_CO_RETURN;
    CLIO_TASK_BODY_END
  }

  /**
   * ParseOmni - Parse OMNI YAML file and schedule assimilation tasks (Method::kParseOmni)
   * This is a coroutine that uses co_await for async assimilator operations.
   * @return TaskResume for coroutine suspension/resumption
   */
  clio::run::TaskResume ParseOmni(clio::run::shared_ptr<ParseOmniTask> &task);

  /**
   * ProcessHdf5Dataset - Process a single HDF5 dataset (Method::kProcessHdf5Dataset)
   * Used for distributed processing where each dataset task is routed to a specific node.
   * @return TaskResume for coroutine suspension/resumption
   */
  clio::run::TaskResume ProcessHdf5Dataset(clio::run::shared_ptr<ProcessHdf5DatasetTask> &task);

  /**
   * ExportData - Export all blobs in a CTE tag to a file (Method::kExportData)
   * Supports "hdf5" and "binary" formats.
   * @return TaskResume for coroutine suspension/resumption
   */
  clio::run::TaskResume ExportData(clio::run::shared_ptr<ExportDataTask> &task);

  /**
   * ImportData - Import an HDF5 dataset from a file into a CTE tag
   * (Method::kImportData). The inverse of ExportData; reads the dataset at the
   * in-file path equal to the tag name and stores it in the kvhdf5 form.
   * @return TaskResume for coroutine suspension/resumption
   */
  clio::run::TaskResume ImportData(clio::run::shared_ptr<ImportDataTask> &task);

  /**
   * CTE interceptor handlers (Method::kPutBlob / kGetBlob / kGetOrCreateTag /
   * kSemanticSearch). Each forwards the inbound task to the configured next
   * CTE pool verbatim, so a client pointed at the CAE pool transparently
   * lands data in whatever is behind it. Transparent LLM summarization used
   * to hang off PutBlob here; it is now its own interposer chimod (see
   * context-assimilation-engine/summarizer), composed between this pool and
   * CTE.
   */
  clio::run::TaskResume PutBlob(clio::run::shared_ptr<PutBlobTask> &task);
  clio::run::TaskResume GetBlob(clio::run::shared_ptr<GetBlobTask> &task);
  clio::run::TaskResume GetOrCreateTag(clio::run::shared_ptr<GetOrCreateTagTask> &task);
  clio::run::TaskResume SemanticSearch(clio::run::shared_ptr<SemanticSearchTask> &task);

  /**
   * Resolve PoolQuery::Dynamic() → PoolQuery::Local() for the interceptor
   * methods so they run on the receiving container without re-routing.
   */
  clio::run::PoolQuery ScheduleTask(
      const clio::run::shared_ptr<clio::run::Task> &task) override;

 private:
  /** Resolve the next pool ID (CTE core) we should forward to. */
  clio::run::PoolId ResolveNextPoolId() const;

  Client client_;
  clio::cte::core::SharedClient cte_client_;
  /** pagify: per-tag page map, loaded once from the tag's "pagemap" blob.
   *  Keyed by tag so a pool serving several datasets keeps them apart. */
  std::map<clio::cte::core::TagId, clio::cae::core::Pagify> page_maps_;

  /**
   * Ingest on fault (AssimilationCtx::on_fault): ParseOmni ingests nothing,
   * records the context, and registers the CAE as the destination tag's fault
   * handler. A read of a blob the tag does not hold makes the source's own
   * assimilator ingest exactly that blob (BaseAssimilator::ReadBlob); the
   * blob is stored in the tag and serves the read.
   *
   * Key = fault_params id "fault:<16 hex>", a hash of the context, so it
   * names the same source on EVERY node: a miss is handled by the CAE on the
   * node the read landed on, which loads the context from the shared registry
   * tag when it did not register it itself. Entries are never erased.
   */
  struct OnFault {
    AssimilationCtx ctx;
    std::shared_ptr<BaseAssimilator> assimilator;
    clio::run::u64 blob_bytes = 0;
    // The tag's tier is full: serve faults from the source without storing
    // for the next `skip_stores` faults, then try again (space may free).
    std::atomic<clio::run::u32> skip_stores{0};
    std::atomic<bool> warned_full{false};
  };
  std::map<std::string, std::shared_ptr<OnFault>> on_fault_;
  std::mutex on_fault_mu_;
  static constexpr const char *kOnFaultRegistryTag = "__cae_on_fault";
  static constexpr const char *kOnFaultPrefix = "fault:";
  static constexpr clio::run::u64 kOnFaultDescBytes = 16384;
  static std::string OnFaultId(const AssimilationCtx &ctx);
  static std::string EncodeCtx(const AssimilationCtx &ctx);
  static bool DecodeCtx(const char *buf, size_t n, AssimilationCtx *ctx);
  std::shared_ptr<OnFault> MakeOnFault(const AssimilationCtx &ctx);

  /** HEADROOM. Ingested-on-fault blobs can always be re-ingested from their
   *  source, so they must never take the last of a tier: when they did, the
   *  application's own writes (e.g. a cross-node collective) found no space
   *  and the job deadlocked. Free space across this node's CTE targets, as
   *  last measured and debited by our own stores since. */
  std::atomic<long long> tier_free_{-1};
  std::atomic<long long> tier_free_at_ns_{0};
  std::atomic<bool> tier_refreshing_{false};
#ifdef CLIO_ENABLE_S3_REST
  /// Keep-alive S3 connections leased by the s3:// assimilator, one lease per
  /// object for its whole lifetime (safe across worker migration). Long-lived
  /// with the container so sockets persist across imports.
  S3ConnectionPool s3_conn_pool_;
#endif
  clio::run::PoolId next_pool_id_;  // CTE core pool when CAE is the interceptor
};

}  // namespace clio::cae::core

#endif  // CLIO_CAE_CORE_RUNTIME_H_
