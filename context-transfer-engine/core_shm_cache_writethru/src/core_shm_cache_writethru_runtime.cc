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
 * core_shm_cache_writethru runtime. See ../DESIGN.md.
 *
 * Data verbs route submitter-local: the segment is per node, so the node
 * that issued an op is the one whose cache it reads or fills. Everything the
 * cache does not serve goes down `next_pool_id` through a core client
 * (Dynamic routing) after the blob's (or the log's) pending ranges landed.
 */

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_batch.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core_shm_cache_writethru/core_shm_cache_writethru_runtime.h>

namespace clio::cte::shm_wtc {

/** Wall-clock ms (CLOCK_REALTIME) for cross-node trace ordering. */
static double WallMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

namespace wtc = clio::cte::core::wtc;

/** Poll interval for barrier waits (us). */
static constexpr double kBarrierPollUs = 10.0;
/** Poll interval while big files wait for each other (us). */
static constexpr double kTogetherPollUs = 500.0;
/** Longest a land-only barrier (core::kSyncLandOnly) waits (ms). */
static constexpr double kLandBarrierMaxMs = 30000.0;

// ===========================================================================
// Lifecycle
// ===========================================================================

void Runtime::Restart(const clio::run::PoolId &pool_id,
                      const std::string &pool_name,
                      clio::run::u32 container_id) {
  is_restart_ = true;
  Init(pool_id, pool_name, container_id);
}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // The task is NOT a CreateTask, whatever the parameter says: compose hands
  // this ChiMod a ComposeTask<PoolConfig>, a direct caller its own
  // instantiation. All of them ARE a CreatePoolFields, so every read and write
  // goes through that (see CreatePoolFields::GetParamsAs). Calling a member
  // through `task` is undefined behaviour, which UBSan reports.
  auto &fields = task.template Cast<clio::run::admin::CreatePoolFields>();
  config_ = fields->GetParamsAs<WtcConfig>();
  OpenSharerLog();
  if (sharer_log_.Newer()) {
    fields->return_code_ = clio::cte::core::kCteNewerFormatRc;
    CLIO_CO_RETURN;
  }
  interposer_next_pool_ = config_.next_pool_id_;
  next_client_.Set(CorePoolId());
  PublishLocator();
  if (!config_.data_pool_.IsNull() && !config_.md_only_ &&
      config_.data_capacity_ > 0) {
    if (config_.data_pool_.minor_ == 0) {
      config_.data_pool_.minor_ = 1 + container_id_;  // this node's device
    }
    CLIO_CO_AWAIT(LeaseExtents());
  }
  const bool opened = OpenSegment();
  // Before a client can attach: a put for a home that may refuse it must not
  // be acknowledged here.
  if (opened) SyncDeadHomes();
  FinishLocator(opened);
  auto *ipc = CLIO_IPC;
  auto watch = ipc->NewTask<WatchPeersTask>(clio::run::CreateTaskId(), pool_id_,
                                            clio::run::PoolQuery::Local());
  watch->SetPeriod(kWatchPeriodUs, clio::run::kMicro);
  watch->SetFlags(TASK_PERIODIC);
  ipc->Send(watch);
  if (opened) {
    // The log's only consumer: a periodic flusher on this container.
    auto flush = ipc->NewTask<FlushLogTask>(clio::run::CreateTaskId(),
                                            pool_id_,
                                            clio::run::PoolQuery::Local());
    flush->SetPeriod(config_.flush_period_us_, clio::run::kMicro);
    flush->SetFlags(TASK_PERIODIC);
    ipc->Send(flush);
    auto *manager = CLIO_RUNTIME_MANAGER;
    if (manager != nullptr) {
      stats_hook_id_ = manager->AddStopHook([this]() { LogStats(); });
    }
    HLOG(kInfo,
         "core_shm_cache_writethru {}.{}: segment {} MB, log {} ranges, next {}.{}",
         pool_id_.major_, pool_id_.minor_, config_.capacity_ >> 20,
         config_.log_depth_, CorePoolId().major_, CorePoolId().minor_);
  } else {
    HLOG(kWarning,
         "core_shm_cache_writethru {}.{}: no segment; serving tasks only",
         pool_id_.major_, pool_id_.minor_);
  }
  fields->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

Runtime::~Runtime() {
  if (stats_hook_id_ != 0) {
    auto *manager = CLIO_RUNTIME_MANAGER;
    if (manager != nullptr) manager->RemoveStopHook(stats_hook_id_);
  }
}

void Runtime::LogStats() {
  if (!view_.Ready()) return;
  const wtc::Stats &st = view_.GetRoot()->stats_;
  auto v = [](const std::atomic<clio::run::u64> &a) { return a.load(); };
  HLOG(kWarning,
       "[shm-cache stats] node={} puts={} put_MiB={} refused: log={} slot={} "
       "buf={} busy={} miss={} waits={} flush_batches={} flush_ranges={} "
       "flush_MiB={} flush_skipped={} fills={} md_fills={} get_hits={} "
       "get_misses={} (absent={} nonres={} range={} busy={}) "
       "invalidations={} evictions={} crash_repairs={}",
       container_id_, v(st.puts_), v(st.put_bytes_) >> 20,
       v(st.put_full_log_), v(st.put_full_slot_), v(st.put_full_buf_),
       v(st.put_busy_), v(st.put_miss_), v(st.waits_), v(st.flush_batches_),
       v(st.flush_ranges_), v(st.flush_bytes_) >> 20, v(st.flush_skipped_),
       v(st.fills_), v(st.md_fills_), v(st.get_hits_), v(st.get_misses_),
       v(st.miss_absent_), v(st.miss_nonres_), v(st.miss_range_),
       v(st.miss_busy_), v(st.invalidations_), v(st.evictions_), v(st.repairs_));
}

bool Runtime::OpenSegment() {
  auto *ipc = CLIO_IPC;
  const clio::run::u32 pid = static_cast<clio::run::u32>(ipc->GetRuntimePid());
  wtc::Limits lim;
  lim.seg_size_ = config_.capacity_;
  lim.max_blobs_ = config_.max_blobs_;
  lim.max_tags_ = config_.max_tags_;
  lim.log_depth_ = config_.log_depth_;
  if (lim.log_depth_ == 0) {
    // Metadata only: no byte writes are logged. Otherwise one entry per KiB
    // of segment: the log must outlast what the buffers can absorb, or puts
    // wait on the flusher long before the cache is full.
    const clio::run::u64 auto_depth =
        config_.md_only_ ? 65536ull : std::max<clio::run::u64>(
                                          65536ull, config_.capacity_ >> 10);
    lim.log_depth_ = static_cast<clio::run::u32>(
        std::min<clio::run::u64>(auto_depth, 1ull << 28));
  }
  lim.evict_sample_ = config_.evict_sample_;
  lim.max_fill_ = config_.max_fill_;
  lim.half_life_ns_ = config_.half_life_ms_ * 1000ull * 1000ull;
  lim.md_only_ = config_.md_only_;
  if (!leased_.empty()) {
    // Extent mode: adjacent leased blocks merge into one extent, so runs
    // can span them (a fresh RAM bdev usually hands out one long stretch).
    std::vector<std::pair<clio::run::u64, clio::run::u64>> ext;
    for (const auto &b : leased_) ext.emplace_back(b.offset_, b.size_);
    std::sort(ext.begin(), ext.end());
    for (const auto &x : ext) {
      if (!lim.extents_.empty() &&
          lim.extents_.back().first + lim.extents_.back().second == x.first) {
        lim.extents_.back().second += x.second;
      } else {
        lim.extents_.push_back(x);
      }
    }
    lim.data_pid_ = pid;
    lim.data_pool_major_ = config_.data_pool_.major_;
    lim.data_pool_minor_ = config_.data_pool_.minor_;
  }
  const std::string name = wtc::SegmentName(pid, pool_id_);
  const ctp::ipc::MemoryBackendId id(pid, 0x57540000u | (pool_id_.major_ & 0xFFFFu));
  if (!view_.Format(name, id, lim, SelfNode())) {
    view_.Detach();
    return false;
  }
  view_.SetDropWaitMs(config_.drop_wait_ms_);
  return true;
}

void Runtime::PublishLocator() {
  auto *ipc = CLIO_IPC;
  auto *meta = ipc->GetMetadataAllocator();
  auto *dir = ipc->GetMetadataDirectory();
  if (meta == nullptr || dir == nullptr) {
    return;  // task callers still get the cache; clients cannot attach
  }
  auto loc_fp = meta->template Allocate<wtc::Locator>(sizeof(wtc::Locator));
  if (loc_fp.IsNull()) {
    return;
  }
  wtc::Locator *loc = loc_fp.ptr_;
  std::memset(static_cast<void *>(loc), 0, sizeof(wtc::Locator));
  loc->magic_ = wtc::Locator::kMagic;
  loc->runtime_pid_ = static_cast<clio::run::u32>(ipc->GetRuntimePid());
  loc->entry_pool_ = config_.entry_pool_id_.IsNull()
                         ? 0
                         : config_.entry_pool_id_.ToU64();
  loc->ready_.store(wtc::Locator::kSettingUp, std::memory_order_release);
  locator_ = loc;
  const clio::run::u64 off = static_cast<clio::run::u64>(
      reinterpret_cast<char *>(loc) - reinterpret_cast<char *>(meta));
  if (!dir->RegisterRoot(pool_id_.ToU64(), off)) {
    HLOG(kWarning, "core_shm_cache_writethru: metadata directory full");
  }
}

void Runtime::FinishLocator(bool ok) {
  if (locator_ == nullptr) return;
  if (ok) {
    locator_->root_off_ = view_.RootOff();
    locator_->seg_size_ = view_.SegSize();
  }
  locator_->ready_.store(ok ? wtc::Locator::kReady : wtc::Locator::kFailed,
                         std::memory_order_release);
}

clio::run::TaskResume Runtime::LeaseExtents() {
  CLIO_TASK_BODY_BEGIN
  {
    // In 64 MiB requests until data_capacity is leased or the device is
    // full; whatever was leased is used (a smaller cache, not no cache).
    clio::run::bdev::Client bdev(config_.data_pool_);
    constexpr clio::run::u64 kLeaseChunk = 64ull << 20;
    clio::run::u64 got = 0;
    while (got < config_.data_capacity_) {
      const clio::run::u64 want =
          std::min(kLeaseChunk, config_.data_capacity_ - got);
      auto f = bdev.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), want);
      CLIO_CO_AWAIT(f);
      if (f->GetReturnCode() != 0 || f->blocks_.empty()) break;
      for (size_t i = 0; i < f->blocks_.size(); ++i) {
        leased_.push_back(f->blocks_[i]);
        got += f->blocks_[i].size_;
      }
    }
    HLOG(kInfo, "core_shm_cache_writethru {}.{}: leased {} MB in {} block(s) "
         "from RAM bdev {}.{}", pool_id_.major_, pool_id_.minor_, got >> 20,
         leased_.size(), config_.data_pool_.major_, config_.data_pool_.minor_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (locator_ != nullptr) {
    locator_->ready_.store(0, std::memory_order_release);
    locator_ = nullptr;
  }
  view_.Detach();
  if (!leased_.empty()) {
    clio::run::bdev::Client bdev(config_.data_pool_);
    auto f = bdev.AsyncFreeBlocks(clio::run::PoolQuery::Local(), leased_);
    CLIO_CO_AWAIT(f);
    leased_.clear();
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Helpers
// ===========================================================================

clio::cte::core::Client *Runtime::Next() {
  return next_client_.Ensure(CorePoolId());
}

clio::run::u32 Runtime::SelfNode() const {
  return static_cast<clio::run::u32>(CLIO_IPC->GetNodeId());
}

clio::run::u32 Runtime::HomeOf(const TagId &tag, const std::string &name) const {
  auto *pool_manager = CLIO_POOL_MANAGER;
  const clio::run::PoolInfo *info = pool_manager->GetPoolInfo(pool_id_);
  if (info == nullptr || info->num_containers_ <= 1) {
    return container_id_;
  }
  // Same hash as the core's owner routing (BlobHash), over THIS pool's
  // containers: every chain pool composes one container per node.
  return static_cast<clio::run::u32>(clio::cte::core::BlobHash(tag, name) %
                                     info->num_containers_);
}

clio::run::PoolQuery Runtime::ScheduleTask(
    const clio::run::shared_ptr<clio::run::Task> &task) {
  switch (task->method_) {
    case Method::kPutBlob:
    case Method::kGetBlob:
    case Method::kGetBlobSize:
    case Method::kMultiPutBlob:
    case Method::kGetOrCreateTag:
    case Method::kDelTag:
    case Method::kDelBlob:
    case Method::kFlushLog:
    case Method::kWatchPeers:
      return clio::run::PoolQuery::Local();
    default:
      return CoreInterposer::ScheduleTask(task);
  }
}

// ===========================================================================
// Tags
// ===========================================================================

clio::run::TaskResume Runtime::GetOrCreateTag(
    clio::run::shared_ptr<clio::cte::core::GetOrCreateTagTask<
        clio::cte::core::CreateParams>> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const std::string name = task->tag_name_.str();
    // Only a plain open-by-name is memoized: no fault handler, no id given.
    const bool plain = view_.Ready() && task->tag_id_.IsNull() &&
                       task->fault_pool_id_.IsNull() &&
                       task->fault_params_.str().empty() && !name.empty() &&
                       name.size() <= wtc::kMaxTagName;
    clio::run::u32 maj = 0;
    clio::run::u32 min = 0;
    wtc::TagAttrs a;
    if (plain && view_.LookupTagByName(name.data(), name.size(), &maj, &min) &&
        view_.LookupTagAttrs(maj, min, &a)) {
      task->tag_id_ = TagId(maj, min);
      task->created_ = 0;
      task->tag_size_ = a.size_;
      task->SetReturnCode(0);
      CLIO_CO_RETURN;
    }
    const clio::run::u64 seq = plain ? view_.TagInvalSeq() : 0;
    auto f = Next()->AsyncGetOrCreateTag(
        name, task->fault_pool_id_, task->fault_pool_name_.str(),
        task->fault_params_.str(), task->tag_id_,
        clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(f);
    task->tag_id_ = f->tag_id_;
    task->created_ = f->created_;
    task->tag_size_ = f->tag_size_;
    if (f->GetReturnCode() == 0 && f->created_ != 0 && view_.Ready()) {
      view_.NoteTagCreated(task->tag_id_.major_, task->tag_id_.minor_);
    }
    task->SetReturnCode(f->GetReturnCode());
    if (plain && f->GetReturnCode() == 0 && !f->tag_id_.IsNull()) {
      // Register with the tag's home, THEN confirm the binding: a rename
      // that landed before the registration reached the home would never
      // invalidate us, but it does change what this second lookup returns.
      const TagId id = f->tag_id_;
      CLIO_CO_AWAIT(RegisterSharer(
          id, std::string(wtc::kTagMetaName, wtc::kTagMetaNameLen)));
      auto again = Next()->AsyncGetOrCreateTag(name, TagId::GetNull(),
                                               clio::run::PoolQuery::Dynamic());
      CLIO_CO_AWAIT(again);
      if (again->GetReturnCode() == 0 && again->tag_id_ == id) {
        view_.FillTagName(id.major_, id.minor_, name.data(), name.size(), seq);
      }
      // tag_size_ is the tag's TOTAL bytes (the field's contract). The core
      // answers from one container's TagInfo -- only that container's share
      // when blobs spread over nodes -- so a hit (the cached total) and a
      // miss would disagree. Report the total either way, and cache it.
      clio::run::u32 rc = 0;
      CLIO_CO_AWAIT(FetchTagAttrs(id, &a, &rc));
      if (rc == 0) task->tag_size_ = a.size_;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::TagDead(clio::run::u32 major, clio::run::u32 minor) const {
  std::lock_guard<std::mutex> g(dead_mu_);
  if (dead_tags_.empty()) return false;
  return dead_tags_.count((static_cast<clio::run::u64>(major) << 32) | minor) !=
         0;
}

void Runtime::MarkTagsDead(const std::vector<TagId> &tags) {
  DrainToStage(/*force=*/true);  // the tags' ranges written so far
  // stage_mu_ before dead_mu_, as the flusher takes them: the other order
  // deadlocked rm -rf. A range is popped and checked for a mark under one
  // hold of stage_mu_, so a tag whose ranges all landed needs its mark no more.
  std::lock_guard<std::mutex> s(stage_mu_);
  std::lock_guard<std::mutex> g(dead_mu_);
  // A tag deleted again keeps the newer mark (its older deque entry no
  // longer matches).
  while (!dead_order_.empty() && open_tags_.count(kNoTag) == 0 &&
         open_tags_.count(dead_order_.front().second) == 0) {
    auto it = dead_tags_.find(dead_order_.front().second);
    if (it != dead_tags_.end() && it->second == dead_order_.front().first) {
      dead_tags_.erase(it);
    }
    dead_order_.pop_front();
  }
  for (const TagId &t : tags) {
    if (t.IsNull()) continue;
    const clio::run::u64 k = TagKey(t.major_, t.minor_);
    dead_tags_[k] = ++deletions_;
    dead_order_.emplace_back(deletions_, k);
  }
}

clio::run::TaskResume Runtime::DeleteBarrier(const std::vector<TagId> &tags) {
  CLIO_TASK_BODY_BEGIN
  if (view_.Ready()) {
    LandTargets left;
    clio::run::u64 target = 0;
    if (view_.MdOnly() || tags.empty()) {
      left = FullBarrier();  // nothing of the tags' bytes is logged
    } else {
      MarkTagsDead(tags);
      // Ranges popped before the mark may be landing now; later pops skip.
      target = popped_total_.load(std::memory_order_seq_cst);
    }
    while (!Landed(&left) || !view_.FlushedThrough(target)) {
      KickFlusher();
      CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DelTag(
    clio::run::shared_ptr<clio::cte::core::DelTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    std::vector<TagId> tags;
    if (!task->tag_id_.IsNull()) tags.push_back(task->tag_id_);
    // A delete by name has no id yet: the full drain (an empty list).
    CLIO_CO_AWAIT(DeleteBarrier(tags));
  }
  CLIO_CO_AWAIT(BeginChainWriteAll());
  {
    const std::string name = task->tag_name_.str();
    clio::run::Future<clio::cte::core::DelTagTask> f =
        name.empty() ? Next()->AsyncDelTag(task->tag_id_)
                     : Next()->AsyncDelTag(name, clio::run::PoolQuery::Dynamic(),
                                           task->posix_unlink_ != 0);
    CLIO_CO_AWAIT(f);
    if (!f->tag_id_.IsNull()) {
      task->tag_id_ = f->tag_id_;
    }
    task->SetReturnCode(f->GetReturnCode());
  }
  EndChainWriteAll();
  if (!task->tag_id_.IsNull()) {
    // Every node drops its copies of the tag's blobs (and its own, here).
    BlobKey k{task->tag_id_.major_, task->tag_id_.minor_, std::string()};
    auto *ipc = CLIO_IPC;
    if (ipc->GetNumHosts() > 1) {
      // The delete itself stands even if a node doesn't confirm: that node is
      // told until it does, and a deleted tag's id is never used again.
      const std::vector<BlobKey> keys{k};
      bool told = true;
      CLIO_CO_AWAIT(DropEverywhere(keys, &told, kInvalidateDropTag));
    }
    if (view_.Ready()) {
      const std::vector<TagId> one{task->tag_id_};
      CLIO_CO_AWAIT(DropTagsBlobs(one));
      view_.DropTag(k.major_, k.minor_);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/** Counts a big file among those landing until Done or destruction. */
class BigLanding {
 public:
  explicit BigLanding(std::atomic<clio::run::u32> *n) : n_(n) {
    if (n_ != nullptr) n_->fetch_add(1);
  }
  BigLanding(const BigLanding &) = delete;
  BigLanding &operator=(const BigLanding &) = delete;
  ~BigLanding() { Done(); }
  /** The file has landed, or its sync gave up. */
  void Done() {
    if (n_ != nullptr) n_->fetch_sub(1);
    n_ = nullptr;
  }

 private:
  std::atomic<clio::run::u32> *n_;  ///< null: not a big file, or done
};
}  // namespace

clio::run::TaskResume Runtime::AwaitBigLandings(double took_ms) {
  CLIO_TASK_BODY_BEGIN
  {
    const double until = WallMs() + took_ms;
    while (big_landings_.load() != 0 && WallMs() < until) {
      KickFlusher();
      CLIO_CO_AWAIT(clio::run::yield(kTogetherPollUs));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LandOnly(
    clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->SetReturnCode(0);
  // Test hook: while the file CLIO_TEST_HOLD_LAND_FILE names exists, this
  // node's buffered writes count as not landed.
  static const std::string hold =
      ctp::SystemInfo::Getenv("CLIO_TEST_HOLD_LAND_FILE");
  auto held = [] {
    std::error_code ec;
    return !hold.empty() && std::filesystem::exists(hold, ec);
  };
  if (view_.Ready()) {
    LandTargets left = TagBarrier(task->tag_id_);
    const double t0 = WallMs();
    const bool big =
        (task->sync_flags_ & clio::cte::core::kSyncTogether) != 0 &&
        WaitedBytes(task->tag_id_) >= kBigLandBytes;
    BigLanding landing(big ? &big_landings_ : nullptr);
    while (held() || !Landed(&left)) {
      if (WallMs() - t0 > kLandBarrierMaxMs) {
        HLOG(kWarning, "shm cache {}: buffered writes did not land within "
             "{} ms (tag {}.{}); a truncate waiting on them fails",
             container_id_, kLandBarrierMaxMs, task->tag_id_.major_,
             task->tag_id_.minor_);
        task->SetReturnCode(ETIMEDOUT);
        break;
      }
      KickFlusher();
      CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
    }
    landing.Done();
    if (big) CLIO_CO_AWAIT(AwaitBigLandings(WallMs() - t0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncTag(
    clio::run::shared_ptr<clio::cte::core::SyncTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if ((task->sync_flags_ & clio::cte::core::kSyncLandOnly) != 0) {
    CLIO_CO_AWAIT(LandOnly(task));
    CLIO_CO_RETURN;
  }
  clio::run::u32 sticky = 0;
  std::set<clio::run::u32> homes;
  std::vector<clio::run::u64> dropped;  // seen by the homes' syncs
  const clio::run::u32 hand_over =
      task->sync_flags_ & clio::cte::core::kSyncHandOver;
  if (view_.Ready()) {
    const double t0 = WallMs();
    LandTargets left = TagBarrier(task->tag_id_);
    while (!Landed(&left)) {
      KickFlusher();
      CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
    }
    // The landed writes' tag-metadata invalidations went out in the
    // background: a sync returns only after every one finished.
    while (!ReapTagNotes()) {
      CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
    }
    // A put that failed for lack of space (any PutBlob no-space code) is
    // the sync's ENOSPC, so fsync reports a full store, not an I/O error.
    sticky = TagErrorFor(task.get());
    if (clio::cte::core::PutRcIsNoSpace(sticky)) {
      sticky = clio::cte::core::kSyncNoSpaceRc;
    }
    homes = TakeSyncHomes(task->tag_id_);
    // A hand-over flushes no home's drives, so the next sync goes there too.
    if (hand_over != 0) NoteSyncHomes(task->tag_id_, homes);
    const char *tr = std::getenv("CLIO_WTC_TRACE");
    if (tr != nullptr && tr[0] == '1') {
      HLOG(kInfo, "[WTC-TRACE] t={:.3f} synctag at={} tag={}.{} barrier_ms={:.3f} flushed={}", WallMs(),
           container_id_, task->tag_id_.major_, task->tag_id_.minor_,
           WallMs() - t0, view_.GetRoot()->flushed_.load());
    }
  }
  // This node's flushes landed on remote homes, which wrote them into
  // THEIR next pool: sync the tag there as well. The broadcast arm on a
  // home may have run before these ranges arrived, so it cannot cover them.
  {
    std::vector<clio::run::Future<clio::cte::core::SyncTagTask>> futs;
    for (clio::run::u32 h : homes) {
      futs.push_back(next_client_->AsyncSyncTag(
          task->tag_id_, clio::run::PoolQuery::DirectId(h),
          task->min_persistence_, nullptr, hand_over));
    }
    for (auto &f : futs) {
      CLIO_CO_AWAIT(f);
      clio::run::u32 rc = f.get() == nullptr ? 1 : f->ResultRc();
      sticky = clio::cte::core::WorseSyncRc(sticky, rc);
      if (f.get() != nullptr) {
        dropped.insert(dropped.end(), f->dropped_ids_.begin(),
                       f->dropped_ids_.end());
      }
    }
  }
  CLIO_CO_AWAIT(ForwardToCore(Method::kSyncTag,
                              task.template Cast<clio::run::Task>()));
  task->dropped_ids_.insert(task->dropped_ids_.end(), dropped.begin(),
                            dropped.end());
  // An earlier buffered write failed. Taking its error cleared it, so it must
  // not get lost behind a node that is down (#1722).
  task->SetReturnCode(
      clio::cte::core::WorseSyncRc(task->GetReturnCode(), sticky));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

LandTargets Runtime::BarrierFor(
    clio::run::u32 method, const clio::run::shared_ptr<clio::run::Task> &task) {
  namespace core = clio::cte::core;
  switch (method) {
    case core::Method::kTagXattr:
      // A file's inode record: its size follows the bytes it covers.
      return TagBarrier(task.template Cast<core::TagXattrTask>()->tag_id_);
    case core::Method::kTruncateBlob:
      return TagBarrier(task.template Cast<core::TruncateBlobTask>()->tag_id_);
    default:
      return FullBarrier();
  }
}

clio::run::TaskResume Runtime::BarrierForward(
    clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> task) {
  CLIO_TASK_BODY_BEGIN
  if (method == clio::cte::core::Method::kTruncateBlob) {
    auto t = task.template Cast<clio::cte::core::TruncateBlobTask>();
    if (RefusesAsOwner(t->tag_id_, t->blob_name_.str(),
                       t->IsRemote() || t->pool_query_.IsDirectIdMode())) {
      t->SetReturnCode(clio::cte::core::kBlobOwnerDownRc);
      CLIO_CO_RETURN;
    }
  }
  if (method == clio::cte::core::Method::kMultiDelTag) {
    std::vector<TagId> tags = clio::cte::core::DecodeMultiDelTags(
        task.template Cast<clio::cte::core::MultiDelTagTask>()->tags_);
    CLIO_CO_AWAIT(DeleteBarrier(tags));
  } else if (view_.Ready()) {
    const double t0 = WallMs();
    LandTargets left = BarrierFor(method, task);
    while (!Landed(&left)) {
      KickFlusher();
      CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
    }
    static const bool trace = ctp::SystemInfo::Getenv("CLIO_WTC_TRACE") == "1";
    if (trace) {
      HLOG(kInfo, "[WTC-TRACE] t={:.3f} forward at={} method={} "
           "barrier_ms={:.3f}", WallMs(), container_id_, method, WallMs() - t0);
    }
  }
  CLIO_CO_AWAIT(ForwardToCore(method, task));
  CLIO_CO_AWAIT(InvalidateAfterForward(method, task));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TagAttrs(
    clio::run::shared_ptr<clio::cte::core::GetTagSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const TagId tag = task->tag_id_;
    wtc::TagAttrs a;
    if (view_.Ready() && view_.LookupTagAttrs(tag.major_, tag.minor_, &a)) {
      task->tag_size_ = a.size_;
      task->ctime_ = a.ctime_;
      task->mtime_ = a.mtime_;
      task->atime_ = a.atime_;
      task->SetReturnCode(0);
      CLIO_CO_RETURN;
    }
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(FetchTagAttrs(tag, &a, &rc));
    task->tag_size_ = a.size_;
    task->ctime_ = a.ctime_;
    task->mtime_ = a.mtime_;
    task->atime_ = a.atime_;
    task->SetReturnCode(rc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FetchTagAttrs(const TagId &tag,
                                             wtc::TagAttrs *a,
                                             clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  {
    // Snapshot BEFORE draining and registering: a drop or a local write
    // after this point voids the fill below. Draining puts every write
    // buffered here before the snapshot into the chain's total.
    const clio::run::u64 seq = view_.Ready() ? view_.TagInvalSeq() : 0;
    const clio::run::u64 wseq = view_.Ready() ? view_.LocalWriteSeq() : 0;
    if (view_.Ready()) {
      LandTargets left = TagBarrier(tag);
      while (!Landed(&left)) {
        KickFlusher();
        CLIO_CO_AWAIT(clio::run::yield(kBarrierPollUs));
      }
      CLIO_CO_AWAIT(RegisterSharer(
          tag, std::string(wtc::kTagMetaName, wtc::kTagMetaNameLen)));
    }
    auto f = Next()->AsyncGetTagSize(tag, clio::run::PoolQuery::Broadcast(0.0f));
    CLIO_CO_AWAIT(f);
    a->size_ = f->tag_size_;
    a->ctime_ = f->ctime_;
    a->mtime_ = f->mtime_;
    a->atime_ = f->atime_;
    *rc = f->GetReturnCode();
    if (view_.Ready() && *rc == 0) {
      view_.FillTagAttrs(tag.major_, tag.minor_, *a, seq, wseq);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::Future<InvalidateTask> Runtime::SendTagNote(const TagId &tag) {
  auto *ipc = CLIO_IPC;
  const std::string meta(wtc::kTagMetaName, wtc::kTagMetaNameLen);
  auto inv = ipc->NewTask<InvalidateTask>(
      clio::run::CreateTaskId(), pool_id_,
      clio::run::PoolQuery::DirectId(HomeOf(tag, meta), 0.0f),
      kInvalidateFanout, container_id_,
      PackKeys({BlobKey{tag.major_, tag.minor_, meta}}));
  return ipc->Send(inv);
}

void Runtime::NoteTagsLanded(const std::vector<TagId> &tags) {
  if (!view_.Ready() || CLIO_IPC->GetNumHosts() <= 1) return;
  std::lock_guard<std::mutex> lk(notes_mtx_);
  for (const TagId &t : tags) {
    if (t.IsNull()) continue;
    const clio::run::u64 key =
        (static_cast<clio::run::u64>(t.major_) << 32) | t.minor_;
    auto it = tag_notes_.find(key);
    if (it != tag_notes_.end()) {
      it->second.again_ = true;  // one more after the one in flight
      continue;
    }
    TagNote &n = tag_notes_[key];
    n.fut_ = SendTagNote(t);
  }
}

bool Runtime::PassOnTagNote(const TagId &tag, TagNote *n) {
  const std::string meta(wtc::kTagMetaName, wtc::kTagMetaNameLen);
  bool late = false;
  if (n->direct_ns_ == 0) {
    const clio::run::u32 rc =
        n->fut_.get() == nullptr ? 1 : n->fut_->GetReturnCode();
    late = rc == kDropOwedRc;  // the home goes on telling the missing node
    if (rc != 0 && !late) {
      // The home did not tell the others: tell every node directly.
      const std::vector<BlobKey> keys{BlobKey{tag.major_, tag.minor_, meta}};
      const clio::run::u32 nodes = clio::cte::core::PoolContainers(pool_id_);
      for (clio::run::u32 c = 0; c < nodes; ++c) {
        if (c != container_id_) OweDrops(c, keys, kInvalidateDrop, false);
      }
      n->direct_ns_ = wtc::NowNs();
    }
  }
  if (n->direct_ns_ != 0 &&
      DropOwed(OwedKey(kInvalidateDrop, tag.major_, tag.minor_, meta),
               &late)) {
    if (!late && wtc::NowNs() - n->direct_ns_ >=
                     config_.drop_wait_ms_ * 1000ull * 1000) {
      StopWaitingFor(OwedKey(kInvalidateDrop, tag.major_, tag.minor_, meta));
      late = true;
    }
    if (!late) return false;
  }
  if (late) {
    // Some node may go on serving the old size: this sync says so.
    view_.SetTagError(tag.major_, tag.minor_, kDropOwedRc,
                      NextFailureId(kDropOwedRc));
  }
  return true;
}

bool Runtime::ReapTagNotes() {
  ResendOwed();
  std::lock_guard<std::mutex> lk(notes_mtx_);
  for (auto it = tag_notes_.begin(); it != tag_notes_.end();) {
    TagNote &n = it->second;
    const TagId t(static_cast<clio::run::u32>(it->first >> 32),
                  static_cast<clio::run::u32>(it->first & 0xffffffffu));
    if ((n.direct_ns_ == 0 && !n.fut_.IsComplete()) || !PassOnTagNote(t, &n)) {
      ++it;
      continue;
    }
    if (n.again_) {
      n = TagNote();
      n.fut_ = SendTagNote(t);
      ++it;
      continue;
    }
    it = tag_notes_.erase(it);
  }
  return tag_notes_.empty();
}

clio::run::TaskResume Runtime::NoteTagsWritten(const std::vector<TagId> &tags,
                                               bool *ok) {
  CLIO_TASK_BODY_BEGIN
  if (view_.Ready() && !tags.empty()) {
    view_.NoteLocalWrite();
    std::set<std::pair<clio::run::u32, clio::run::u32>> seen;
    for (const TagId &t : tags) {
      if (t.IsNull() || !seen.insert({t.major_, t.minor_}).second) continue;
      const std::string meta(wtc::kTagMetaName, wtc::kTagMetaNameLen);
      CLIO_CO_AWAIT(FanoutInvalidate(t, meta, ok));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DropTagsBlobs(const std::vector<TagId> &tags) {
  CLIO_TASK_BODY_BEGIN
  if (view_.Ready()) {
    std::vector<clio::run::u64> keys;
    for (const TagId &t : tags) {
      if (!t.IsNull()) {
        keys.push_back((static_cast<clio::run::u64>(t.major_) << 32) | t.minor_);
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    for (clio::run::u32 stripe = 0; !keys.empty() && stripe < wtc::kStripes;
         ++stripe) {
      view_.DropTagsBlobsStripe(stripe, keys);
      // Each stripe is one lock and a slice of the table: let the worker's
      // other tasks (an fsync's barrier, the flusher) run between them.
      if (stripe % kDropStripesPerYield == kDropStripesPerYield - 1) {
        // > 0: yield(0) parks the task until a Future wakes it (none will).
        CLIO_CO_AWAIT(clio::run::yield(kDropYieldUs));
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DropTagDataEverywhere(
    const std::vector<TagId> &tags, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  if (!tags.empty() && view_.Ready()) {
    std::vector<BlobKey> keys;
    CLIO_CO_AWAIT(DropTagsBlobs(tags));
    for (const TagId &t : tags) {
      if (t.IsNull()) continue;
      keys.push_back(BlobKey{t.major_, t.minor_, std::string()});
      view_.DropTagMeta(t.major_, t.minor_);
    }
    auto *ipc = CLIO_IPC;
    if (!keys.empty() && ipc->GetNumHosts() > 1) {
      CLIO_CO_AWAIT(DropEverywhere(keys, ok, kInvalidateDropTagData));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InvalidateAfterForward(
    clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> task) {
  CLIO_TASK_BODY_BEGIN
  {
    namespace core = clio::cte::core;
    std::vector<BlobKey> blobs;   // single blobs: local drop + their homes
    std::vector<TagId> tag_wide;  // every node drops the tag's entries
    std::vector<TagId> tag_meta;  // tag metadata (names) at the tag's home
    switch (method) {
      case core::Method::kTruncateBlob: {
        auto t = task.template Cast<core::TruncateBlobTask>();
        blobs.push_back(BlobKey{t->tag_id_.major_, t->tag_id_.minor_,
                                t->blob_name_.str()});
        break;
      }
      case core::Method::kMultiDelBlob: {
        auto t = task.template Cast<core::MultiDelBlobTask>();
        for (const core::MultiDelKey &k :
             core::DecodeMultiDelKeys(t->keys_)) {
          blobs.push_back(BlobKey{k.tag_id_.major_, k.tag_id_.minor_,
                                  k.blob_name_});
        }
        break;
      }
      case core::Method::kMultiDelTag: {
        auto t = task.template Cast<core::MultiDelTagTask>();
        tag_wide = core::DecodeMultiDelTags(t->tags_);
        break;
      }
      case core::Method::kPodPutBlob:
        tag_wide.push_back(task.template Cast<core::PodPutBlobTask>()->tag_id_);
        break;
      case core::Method::kPodMultiPutBlob:
        tag_wide.push_back(
            task.template Cast<core::PodMultiPutBlobTask>()->tag_id_);
        break;
      case core::Method::kRenameTag:
        tag_meta.push_back(task.template Cast<core::RenameTagTask>()->tag_id_);
        break;
      case core::Method::kGetOrCreateTagAlias:
        tag_meta.push_back(
            task.template Cast<core::GetOrCreateTagAliasTask>()->tag_id_);
        break;
      case core::Method::kUpdateTagNames: {
        auto t = task.template Cast<core::UpdateTagNamesTask>();
        std::vector<core::TagNameOpRec> ops;
        const std::string buf = t->ops_.str();
        core::DecodeTagNameOps(buf.data(), buf.size(), &ops);
        for (const auto &r : ops) tag_meta.push_back(r.tag_);
        break;
      }
      default:
        break;
    }
    if (view_.Ready()) {
      for (const BlobKey &k : blobs) {
        view_.Invalidate(k.major_, k.minor_, k.name_.c_str(), k.name_.size());
      }
      for (const TagId &t : tag_meta) {
        if (!t.IsNull()) view_.DropTagMeta(t.major_, t.minor_);
      }
    }
    bool told = true;
    for (const BlobKey &k : blobs) {
      const TagId t(k.major_, k.minor_);
      CLIO_CO_AWAIT(FanoutInvalidate(t, k.name_, &told));
    }
    for (const TagId &t : tag_meta) {
      if (t.IsNull()) continue;
      const std::string meta(wtc::kTagMetaName, wtc::kTagMetaNameLen);
      CLIO_CO_AWAIT(FanoutInvalidate(t, meta, &told));
    }
    // A delete stands even if a node doesn't confirm, as in DelTag.
    bool deleted_told = true;
    CLIO_CO_AWAIT(DropTagDataEverywhere(
        tag_wide,
        method == core::Method::kMultiDelTag ? &deleted_told : &told));
    {
      std::vector<TagId> written;
      for (const BlobKey &k : blobs) written.push_back(TagId(k.major_, k.minor_));
      CLIO_CO_AWAIT(NoteTagsWritten(written, &told));
      if (!tag_wide.empty() && view_.Ready()) view_.NoteLocalWrite();
    }
    if (!told && task->GetReturnCode() == 0) {
      task->SetReturnCode(core::kSyncIoRc);  // some node may serve old data
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::shm_wtc

// Module entry point.
CLIO_TASK_CC(clio::cte::shm_wtc::Runtime)
