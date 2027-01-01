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
 * core_shm_cache_writethru flusher and coherence.
 *
 * FlushLog is the dirty log's only consumer. One pass pops a batch of
 * ranges, coalesces them per blob, copies each coalesced range's CURRENT
 * bytes into one staging buffer per home container, and ships each group as
 * ONE MultiPutBlob: straight down the chain when this container is the home,
 * else as a HomeFlush to the home, which forwards it down and invalidates
 * the other containers caching those blobs before it acks.
 */

#include <algorithm>
#include <deque>
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <clio_cte/core/blob_batch.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/core/known_failures.h>
#include <clio_cte/core_shm_cache_writethru/core_shm_cache_writethru_runtime.h>
#include <clio_runtime/evlat.h>

namespace clio::cte::shm_wtc {

static_assert(kDropOwedRc == clio::cte::core::wtc::kRcDropOwed);

/** Wall-clock ms (CLOCK_REALTIME) for cross-node trace ordering. */
static double WallMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

namespace wtc = clio::cte::core::wtc;
using clio::cte::core::Context;
using clio::cte::core::MultiPutBlobTask;
using clio::cte::core::MultiPutDesc;

static constexpr size_t kMaxRangesPerFlush = 8192;
/** Raw log ranges (resent or skipped) one batch may pop. */
static constexpr size_t kMaxPopsPerFlush = 65536;
static constexpr clio::run::u32 kWriterMarker = 0xFFFFFFF7u;
static constexpr double kStagingRetryUs = 50.0;
/** Wait between the flusher's looks at the batches in flight (us): short at
 *  first, as an fsync may wait for a small one, and doubled up to a time in
 *  which new writes gather into a batch worth sending. */
static constexpr double kFlushPollMinUs = 50.0;
static constexpr double kFlushPollMaxUs = 400.0;
/** Batches held at most, per batch still being written: finished ones wait
 *  for an older one to land, and keep their cache memory pinned. */
static constexpr size_t kMaxHeldPerDepth = 4;

/**
 * Test hook (#1722): while the file CLIO_TEST_FLUSH_FAIL_FILE names exists,
 * no buffered write lands. Unset: one cached getenv.
 * @return true while the file exists
 */
bool TestFlushFails() {
  static const char *const path = std::getenv("CLIO_TEST_FLUSH_FAIL_FILE");
  std::error_code ec;
  return path != nullptr && std::filesystem::exists(path, ec);
}

/** CLIO_WTC_TRACE=1: log every flush group, home flush and barrier. */
bool WtcTrace() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_WTC_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

void Runtime::NoteLandedHomes(const std::vector<FlushRecord> &recs,
                               const std::set<clio::run::u32> &failed) {
  std::lock_guard<std::mutex> g(sync_homes_mu_);
  for (const FlushRecord &fr : recs) {
    if (fr.size_ == 0 || fr.home_ == container_id_) continue;
    // A home whose flush failed (down) did not take these ranges: RetryGroup
    // replayed them down this node's own chain, which fails over and which
    // SyncTag's forward covers. Syncing the dead home would answer node-lost
    // and fail an fsync of writes made after it died (fsync EIO while a page
    // owner was down, with every byte safe on a survivor).
    if (failed.count(fr.home_) != 0) continue;
    clio::run::u64 k = (static_cast<clio::run::u64>(fr.key_.major_) << 32) |
                       fr.key_.minor_;
    sync_homes_[k].insert(fr.home_);
  }
}

clio::run::u64 Runtime::NextFailureId(clio::run::u32 rc) {
  constexpr int kTimeBits = 48;  // microseconds: wraps after nine years
  const auto now = static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  clio::run::u64 last = last_failure_us_.load(std::memory_order_relaxed);
  clio::run::u64 next;
  do {
    next = std::max(now, last + 1);
  } while (!last_failure_us_.compare_exchange_weak(last, next));
  return (rc == kDropOwedRc ? clio::cte::core::kFailureNoLoss : 0) |
         (static_cast<clio::run::u64>(container_id_ + 1) << kTimeBits) |
         (next & ((1ull << kTimeBits) - 1));
}

clio::run::u32 Runtime::TagErrorFor(clio::cte::core::SyncTagTask *task) {
  const TagId &tag = task->tag_id_;
  if ((task->sync_flags_ & clio::cte::core::kSyncKnowsFailures) == 0) {
    return view_.TakeTagError(tag.major_, tag.minor_);
  }
  clio::run::u64 id = 0;
  const clio::run::u32 rc = view_.TagFailure(tag.major_, tag.minor_,
                                             task->known_failures_, &id);
  if (id == 0) return view_.TakeGlobalError();
  task->failures_.push_back(id);
  return rc;
}

std::set<clio::run::u32> Runtime::TakeSyncHomes(const TagId &tag) {
  clio::run::u64 k = (static_cast<clio::run::u64>(tag.major_) << 32) |
                     tag.minor_;
  std::lock_guard<std::mutex> g(sync_homes_mu_);
  auto it = sync_homes_.find(k);
  if (it == sync_homes_.end()) return {};
  std::set<clio::run::u32> out = std::move(it->second);
  sync_homes_.erase(it);
  return out;
}

void Runtime::NoteSyncHomes(const TagId &tag,
                            const std::set<clio::run::u32> &homes) {
  if (homes.empty()) return;
  const clio::run::u64 k = (static_cast<clio::run::u64>(tag.major_) << 32) |
                           tag.minor_;
  std::lock_guard<std::mutex> g(sync_homes_mu_);
  sync_homes_[k].insert(homes.begin(), homes.end());
}

bool Runtime::Superseded(const wtc::DirtyRange &r) const {
  auto it = flush_marks_.find(r.slot_);
  if (it == flush_marks_.end()) {
    return false;
  }
  const FlushMark &m = it->second;
  return view_.RangeGen(r) <= m.gen_ && r.off_ >= m.off_ &&
         r.off_ + r.size_ <= m.end_;
}

std::vector<FlushRecord> Runtime::PopAndCoalesce(
    clio::run::u64 *popped,
    std::unordered_map<clio::run::u32, clio::run::u32> *skipped,
    std::unordered_map<clio::run::u64, clio::run::u64> *tags) {
  std::vector<wtc::DirtyRange> rs;
  clio::run::u64 bytes = 0;
  clio::run::u64 n = 0;
  StagedRange sr;
  DrainToStage();
  // Lock order: stage_mu_ -> dead_mu_ (TagDead below). Nothing may wait for
  // stage_mu_ while holding dead_mu_ (DeleteBarrier drains first).
  std::unique_lock<std::mutex> stage_lock(stage_mu_);
  // Overwrites: a range whose bytes an earlier flush copy already carried
  // (older generation, covered range) is retired with this batch instead of
  // being resent, and does not count against the batch budget.
  while (rs.size() < kMaxRangesPerFlush && n < kMaxPopsPerFlush &&
         bytes < config_.flush_batch_bytes_ && PopStagedLocked(&sr)) {
    const wtc::DirtyRange &r = sr.r_;
    (*tags)[sr.tag_] = sr.seq_;
    ++n;
    // Counted before the dead check: DeleteBarrier marks a tag dead, then
    // waits for every range counted so far -- one counted later sees it.
    popped_total_.fetch_add(1, std::memory_order_seq_cst);
    clio::run::u32 tmaj = 0;
    clio::run::u32 tmin = 0;
    if (Superseded(r) ||
        (view_.SlotTag(r.slot_, &tmaj, &tmin) && TagDead(tmaj, tmin))) {
      ++(*skipped)[r.slot_];
      continue;
    }
    rs.push_back(r);
    bytes += r.size_;
  }
  stage_lock.unlock();
  *popped = n;
  std::sort(rs.begin(), rs.end(),
            [](const wtc::DirtyRange &a, const wtc::DirtyRange &b) {
              return a.slot_ != b.slot_ ? a.slot_ < b.slot_ : a.off_ < b.off_;
            });
  std::vector<FlushRecord> recs;
  for (const wtc::DirtyRange &x : rs) {
    if (!recs.empty() && recs.back().slot_ == x.slot_ &&
        x.off_ <= recs.back().off_ + recs.back().size_) {
      FlushRecord &cur = recs.back();
      clio::run::u64 end = std::max(cur.off_ + cur.size_, x.off_ + x.size_);
      cur.size_ = end - cur.off_;
      ++cur.ranges_;
      continue;
    }
    FlushRecord fr;
    fr.slot_ = x.slot_;
    fr.off_ = x.off_;
    fr.size_ = x.size_;
    fr.ranges_ = 1;
    recs.push_back(fr);
  }
  return recs;
}

void Runtime::ResolveRecords(std::vector<FlushRecord> &recs,
                             std::map<clio::run::u32, clio::run::u64> *totals) {
  for (FlushRecord &fr : recs) {
    clio::run::u64 none = 0;
    std::string name;
    if (!view_.ReadRange(fr.slot_, fr.off_, &none, nullptr, &fr.key_.major_,
                         &fr.key_.minor_, &name, &fr.put_flags_)) {
      HLOG(kError, "core_shm_cache_writethru: logged range of slot {} [{}, +{}) "
           "has no resident entry; its bytes cannot be flushed",
           fr.slot_, fr.off_, fr.size_);
      fr.size_ = 0;
      continue;
    }
    fr.key_.name_ = std::move(name);
    fr.home_ = HomeOf(TagId(fr.key_.major_, fr.key_.minor_), fr.key_.name_);
    (*totals)[fr.home_] += fr.size_;
  }
}

clio::run::TaskResume Runtime::AllocStaging(
    const std::map<clio::run::u32, clio::run::u64> &totals,
    std::map<clio::run::u32, ctp::ipc::FullPtr<char>> *staging) {
  CLIO_TASK_BODY_BEGIN
  for (const auto &t : totals) {
    if (t.second == 0) {
      continue;
    }
    clio::run::u32 waits = 0;
    while (true) {
      ctp::ipc::FullPtr<char> buf = CLIO_IPC->AllocateBuffer(t.second);
      if (!buf.IsNull()) {
        (*staging)[t.first] = buf;
        break;
      }
      if (waits++ % 10000 == 0) {
        HLOG(kWarning, "core_shm_cache_writethru: no room for a {} B flush staging "
             "buffer; waiting", t.second);
      }
      CLIO_CO_AWAIT(clio::run::yield(kStagingRetryUs));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::PinRecords(std::vector<FlushRecord> &recs) {
  for (size_t i = 0; i < recs.size(); ++i) {
    FlushRecord &fr = recs[i];
    if (fr.size_ == 0) continue;
    clio::run::u64 size = fr.size_;
    clio::run::u64 gen = 0;
    const char *p = view_.PinRange(fr.slot_, fr.off_, &size, &gen);
    if (p == nullptr) {
      for (size_t j = 0; j < i; ++j) {
        if (recs[j].ptr_ != nullptr) view_.UnpinRange(recs[j].slot_);
        recs[j].ptr_ = nullptr;
      }
      return false;
    }
    fr.ptr_ = p;
    fr.size_ = size;
    if (gen != 0 && size != 0) {
      flush_marks_[fr.slot_] = FlushMark{gen, fr.off_, fr.off_ + size};
    }
  }
  return true;
}

void Runtime::UnpinRecords(std::vector<FlushRecord> &recs) {
  for (FlushRecord &fr : recs) {
    if (fr.ptr_ != nullptr) view_.UnpinRange(fr.slot_);
    fr.ptr_ = nullptr;
  }
}

clio::run::u64 Runtime::SendPinned(
    const std::vector<FlushRecord> &recs, std::vector<clio::run::u32> *homes,
    std::vector<clio::run::Future<MultiPutBlobTask>> *futs) {
  auto *ipc = CLIO_IPC;
  clio::run::u64 bytes = 0;
  for (const FlushRecord &fr : recs) {
    if (fr.size_ == 0 || fr.ptr_ == nullptr) continue;
    MultiPutDesc d;
    d.tag_id_ = TagId(fr.key_.major_, fr.key_.minor_);
    d.blob_name_ = fr.key_.name_;
    d.offset_ = fr.off_;
    d.size_ = fr.size_;
    d.payload_off_ = 0;
    d.flags_ = fr.put_flags_;
    const bool local = fr.home_ == container_id_;
    auto t = ipc->NewTask<MultiPutBlobTask>(
        clio::run::CreateTaskId(), local ? CorePoolId() : pool_id_,
        local ? clio::run::PoolQuery::Local()
              : clio::run::PoolQuery::DirectId(fr.home_),
        local ? d.tag_id_ : TagId(container_id_, kWriterMarker), d.blob_name_,
        ctp::ipc::ShmPtr<>::FromRaw(const_cast<char *>(fr.ptr_)), fr.size_,
        clio::cte::core::EncodeMultiPutDescs({d}), Context());
    if (!local) t->method_ = Method::kHomeFlush;
    homes->push_back(fr.home_);
    futs->push_back(ipc->Send(t));
    bytes += fr.size_;
  }
  return bytes;
}

void Runtime::CopyRecords(
    std::vector<FlushRecord> &recs,
    std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
    std::map<clio::run::u32, clio::run::u64> *staged) {
  for (FlushRecord &fr : recs) {
    auto it = staging.find(fr.home_);
    if (fr.size_ == 0 || it == staging.end()) {
      fr.size_ = 0;
      continue;
    }
    clio::run::u64 &cursor = (*staged)[fr.home_];
    clio::run::u64 size = fr.size_;
    std::string ignored;
    clio::run::u32 a = 0;
    clio::run::u32 b = 0;
    clio::run::u32 f = 0;
    clio::run::u64 gen = 0;
    if (!view_.ReadRange(fr.slot_, fr.off_, &size, it->second.ptr_ + cursor,
                         &a, &b, &ignored, &f, &gen)) {
      HLOG(kError, "core_shm_cache_writethru: entry of slot {} vanished while "
           "pending; range [{}, +{}) not flushed", fr.slot_, fr.off_, fr.size_);
      size = 0;
    } else if (gen != 0 && size != 0) {
      flush_marks_[fr.slot_] = FlushMark{gen, fr.off_, fr.off_ + size};
    }
    fr.size_ = size;
    fr.payload_off_ = cursor;
    cursor += size;
  }
}

std::vector<MultiPutDesc> Runtime::GroupDescs(
    const std::vector<FlushRecord> &recs, clio::run::u32 home) {
  std::vector<MultiPutDesc> descs;
  for (const FlushRecord &fr : recs) {
    if (fr.home_ != home || fr.size_ == 0) {
      continue;
    }
    MultiPutDesc d;
    d.tag_id_ = TagId(fr.key_.major_, fr.key_.minor_);
    d.blob_name_ = fr.key_.name_;
    d.offset_ = fr.off_;
    d.size_ = fr.size_;
    d.payload_off_ = fr.payload_off_;
    d.flags_ = fr.put_flags_;
    descs.push_back(std::move(d));
  }
  return descs;
}

clio::run::TaskResume Runtime::RetryGroup(const std::vector<FlushRecord> &recs,
                                          clio::run::u32 home,
                                          ctp::ipc::FullPtr<char> staging) {
  CLIO_TASK_BODY_BEGIN
  // A batch reported a failure: replay its records one by one so a bad
  // record is attributed to its own tag (sticky rc, returned by SyncTag)
  // instead of failing every tag in the batch.
  for (size_t i = 0; i < recs.size(); ++i) {
    if (recs[i].home_ != home || recs[i].size_ == 0) {
      continue;
    }
    clio::run::u32 rc = 1;
    for (clio::run::u32 attempt = 0;
         attempt < config_.flush_retries_ && rc != 0; ++attempt) {
      // Pinned records retry from the cache bytes; staged ones from staging.
      char *src = recs[i].ptr_ != nullptr
                      ? const_cast<char *>(recs[i].ptr_)
                      : staging.ptr_ + recs[i].payload_off_;
      auto f = Next()->AsyncPutBlob(
          TagId(recs[i].key_.major_, recs[i].key_.minor_), recs[i].key_.name_,
          recs[i].off_, recs[i].size_, ctp::ipc::ShmPtr<>::FromRaw(src),
          -1.0f, clio::cte::core::Context(), recs[i].put_flags_);
      CLIO_CO_AWAIT(f);
      rc = TestFlushFails() ? clio::cte::core::kSyncIoRc : f->GetReturnCode();
    }
    if (rc != 0) {
      HLOG(kError, "core_shm_cache_writethru: flush of {}.{}/{} failed rc={}",
           recs[i].key_.major_, recs[i].key_.minor_, recs[i].key_.name_, rc);
      view_.SetTagError(recs[i].key_.major_, recs[i].key_.minor_, rc,
                        NextFailureId(rc));
      // The tier below is full: stop acknowledging buffered puts whose
      // bytes cannot land either; write them through until one fits (#1447).
      if (clio::cte::core::PutRcIsNoSpace(rc)) view_.SetTierFull(true);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::ShardDescs(const std::vector<MultiPutDesc> &descs,
                         std::vector<std::vector<MultiPutDesc>> *shards) {
  const size_t k = std::max<size_t>(
      1, std::min<size_t>(config_.flush_shards_, descs.size()));
  shards->assign(k, {});
  std::hash<std::string> h;
  for (const MultiPutDesc &d : descs) {
    // By blob: one blob's records always share a shard, so its ranges land
    // in log order even with the shards in flight together.
    const size_t i = (h(d.blob_name_) ^ (static_cast<size_t>(d.tag_id_.major_) << 32 |
                                         d.tag_id_.minor_)) % k;
    (*shards)[i].push_back(d);
  }
}

clio::run::u64 Runtime::SendGroups(
    const std::vector<FlushRecord> &recs,
    std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
    std::map<clio::run::u32, clio::run::u64> &staged,
    std::vector<clio::run::u32> *homes,
    std::vector<clio::run::Future<MultiPutBlobTask>> *futs) {
  auto *ipc = CLIO_IPC;
  clio::run::u64 bytes = 0;
  for (const auto &g : staging) {
    if (g.second.IsNull()) continue;
    std::vector<MultiPutDesc> descs = GroupDescs(recs, g.first);
    if (descs.empty()) continue;
    const bool local = g.first == container_id_;
    std::vector<std::vector<MultiPutDesc>> shards;
    if (local) {
      ShardDescs(descs, &shards);
    } else {
      // A HomeFlush ships its whole staging buffer: one per remote home.
      shards.push_back(std::move(descs));
    }
    for (const auto &sh : shards) {
      if (sh.empty()) continue;
      // Every shard shares the home's staging buffer: payload_off_ indexes it.
      auto t = ipc->NewTask<MultiPutBlobTask>(
          clio::run::CreateTaskId(), local ? CorePoolId() : pool_id_,
          local ? clio::run::PoolQuery::Local()
                : clio::run::PoolQuery::DirectId(g.first),
          local ? sh.front().tag_id_ : TagId(container_id_, kWriterMarker),
          sh.front().blob_name_, ctp::ipc::ShmPtr<>(g.second.shm_),
          staged[g.first], clio::cte::core::EncodeMultiPutDescs(sh),
          Context());
      if (!local) t->method_ = Method::kHomeFlush;
      if (WtcTrace()) {
        HLOG(kInfo, "[WTC-TRACE] t={:.3f} flush from={} home={} recs={} bytes={} "
             "first={}.{}/{}", WallMs(), container_id_, g.first, sh.size(),
             staged[g.first], sh.front().tag_id_.major_,
             sh.front().tag_id_.minor_, sh.front().blob_name_);
      }
      homes->push_back(g.first);
      futs->push_back(ipc->Send(t));
    }
    bytes += staged[g.first];
  }
  return bytes;
}

clio::run::TaskResume Runtime::LandGroups(
    const std::vector<FlushRecord> &recs,
    std::map<clio::run::u32, ctp::ipc::FullPtr<char>> &staging,
    const std::vector<clio::run::u32> &homes,
    std::vector<clio::run::Future<MultiPutBlobTask>> &futs,
    std::set<clio::run::u32> *failed_out) {
  CLIO_TASK_BODY_BEGIN
  {
    std::set<clio::run::u32> &failed = *failed_out;
    failed.clear();
    std::set<clio::run::u32> seen;
    std::set<clio::run::u32> owing;
    for (size_t i = 0; i < futs.size(); ++i) {
      CLIO_CO_AWAIT(futs[i]);
      if (WtcTrace()) {
        HLOG(kInfo, "[WTC-TRACE] t={:.3f} flush-done from={} home={} rc={} "
             "first_rc={}", WallMs(), container_id_, homes[i],
             futs[i]->GetReturnCode(), futs[i]->first_rc_);
      }
      if (futs[i]->GetReturnCode() == kDropOwedRc && !TestFlushFails()) {
        // Landed, and the home goes on telling the node that still caches the
        // old bytes. Landing it again could undo another node's newer write.
        owing.insert(homes[i]);
      } else if (futs[i]->GetReturnCode() != 0 || futs[i]->first_rc_ != 0 ||
                 TestFlushFails()) {
        failed.insert(homes[i]);
      }
      seen.insert(homes[i]);
    }
    for (clio::run::u32 home : failed) {
      // Replays every record of the home (puts are idempotent).
      CLIO_CO_AWAIT(RetryGroup(recs, home, staging[home]));
    }
    bool told = true;
    if (!failed.empty()) {
      // A home that failed (down) never fanned these writes out to the
      // nodes caching the blobs: tell every node directly, or a copy cached
      // there stays stale through and after the outage.
      std::vector<BlobKey> keys;
      for (const FlushRecord &fr : recs) {
        if (fr.size_ > 0 && failed.count(fr.home_) != 0) keys.push_back(fr.key_);
      }
      CLIO_CO_AWAIT(DropEverywhere(keys, &told));
    }
    if (seen.count(container_id_) != 0) {
      std::vector<BlobKey> keys;
      for (const FlushRecord &fr : recs) {
        if (fr.home_ == container_id_ && fr.size_ > 0) keys.push_back(fr.key_);
      }
      std::map<clio::run::u32, std::vector<BlobKey>> holders =
          HomeApply(keys, container_id_);
      CLIO_CO_AWAIT(SendHomeDrops(std::move(holders), &told));
    }
    for (const FlushRecord &fr : recs) {
      // Some node may go on serving the old bytes: the next sync says so.
      if (fr.size_ == 0) continue;
      if (told && owing.count(fr.home_) == 0) continue;
      view_.SetTagError(fr.key_.major_, fr.key_.minor_,
                        kDropOwedRc, NextFailureId(kDropOwedRc));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::ConflictsInflight(const std::vector<FlushRecord> &recs) const {
  for (const FlushRecord &fr : recs) {
    if (inflight_slots_.count(fr.slot_) != 0) return true;
  }
  return false;
}

bool Runtime::Written(const InflightBatch &b) {
  for (const auto &f : b.futs_) {
    if (!f.IsComplete()) return false;
  }
  return true;
}

bool Runtime::MayLaunch() const {
  const size_t depth = std::max<clio::run::u32>(1, config_.flush_depth_);
  if (inflight_.size() >= depth * kMaxHeldPerDepth) return false;
  size_t writing = 0;
  for (const InflightBatch &b : inflight_) {
    if (!Written(b)) ++writing;
  }
  return writing < depth;
}

clio::run::TaskResume Runtime::LaunchBatch(bool *launched) {
  CLIO_TASK_BODY_BEGIN
  *launched = false;
  {
    InflightBatch b;
    b.recs_ = PopAndCoalesce(&b.popped_, &b.skipped_, &b.tags_);
    if (b.popped_ != 0) {
      // A blob still landing in an older batch: land those first, so this
      // batch stages (and lands) the blob's newer bytes after them.
      const clio::run::u64 t0 = wtc::NowNs();
      clio::run::u32 landed_first = 0;
      while (ConflictsInflight(b.recs_)) {
        CLIO_CO_AWAIT(LandOldest());
        ++landed_first;
      }
      const clio::run::u64 waited_ns = wtc::NowNs() - t0;
      std::map<clio::run::u32, clio::run::u64> totals;
      ResolveRecords(b.recs_, &totals);
      if (PinRecords(b.recs_)) {
        // Zero copy: the tasks point at the bytes in the cache itself.
        b.pinned_ = true;
        b.bytes_ = SendPinned(b.recs_, &b.homes_, &b.futs_);
      } else {
        CLIO_CO_AWAIT(AllocStaging(totals, &b.staging_));
        std::map<clio::run::u32, clio::run::u64> staged;
        CopyRecords(b.recs_, b.staging_, &staged);
        b.bytes_ = SendGroups(b.recs_, b.staging_, staged, &b.homes_, &b.futs_);
      }
      for (const FlushRecord &fr : b.recs_) ++inflight_slots_[fr.slot_];
      if (WtcTrace()) {
        HLOG(kInfo, "[WTC-TRACE] t={:.3f} launch pinned={} ranges={} recs={} "
             "bytes={} landed_first={} waited_ms={} send_ms={} inflight={}",
             WallMs(), b.pinned_, b.popped_, b.recs_.size(), b.bytes_,
             landed_first, waited_ns / 1e6,
             (wtc::NowNs() - t0 - waited_ns) / 1e6, inflight_.size());
      }
      inflight_.push_back(std::move(b));
      *launched = true;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TestHoldLand() {
  CLIO_TASK_BODY_BEGIN
  // A copy: getenv's pointer dies when the variable is set again, as every
  // test fixture does (Windows frees the old value).
  static const std::string path =
      ctp::SystemInfo::Getenv("CLIO_TEST_HOLD_SHM_LAND_FILE");
  if (path.empty()) CLIO_CO_RETURN;
  // Never open the file: on Windows the test could not remove it meanwhile.
  std::error_code ec;
  while (std::filesystem::exists(path, ec)) {
    CLIO_CO_AWAIT(clio::run::yield(5000.0));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LandOldest() {
  CLIO_TASK_BODY_BEGIN
  CLIO_CO_AWAIT(TestHoldLand());
  {
    InflightBatch b = std::move(inflight_.front());
    inflight_.pop_front();
    const unsigned long long ev_land0 = clio::run::evlat::Now();
    std::set<clio::run::u32> failed_homes;
    CLIO_CO_AWAIT(LandGroups(b.recs_, b.staging_, b.homes_, b.futs_,
                             &failed_homes));
    clio::run::evlat::Span(clio::run::evlat::kWtcLand, ev_land0,
                           clio::run::evlat::Now());
    if (b.pinned_) UnpinRecords(b.recs_);
    auto *ipc = CLIO_IPC;
    for (auto &g : b.staging_) {
      if (!g.second.IsNull()) ipc->FreeBuffer(g.second);
    }
    for (const FlushRecord &fr : b.recs_) {
      view_.CompleteRanges(fr.slot_, fr.ranges_);
      auto it = inflight_slots_.find(fr.slot_);
      if (it != inflight_slots_.end() && --it->second == 0) {
        inflight_slots_.erase(it);
      }
    }
    // Before flushed_ moves: a SyncTag that sees these ranges flushed must
    // also find their homes.
    NoteLandedHomes(b.recs_, failed_homes);
    // Skipped ranges retire only now: every older batch (including the one
    // that carried their bytes) has landed.
    clio::run::u64 nskipped = 0;
    for (const auto &s : b.skipped_) {
      view_.CompleteRanges(s.first, s.second);
      nskipped += s.second;
    }
    // A mark is only useful while the slot has ranges left in the log;
    // one that does is in a later batch, which checks again.
    auto prune = [this](clio::run::u32 slot) {
      if (view_.Pending(slot) == 0) flush_marks_.erase(slot);
    };
    for (const FlushRecord &fr : b.recs_) prune(fr.slot_);
    for (const auto &s : b.skipped_) prune(s.first);
    wtc::Root *root = view_.GetRoot();
    root->stats_.flush_skipped_.fetch_add(nskipped);
    // The batch's writes are in the chain now: other nodes' cached
    // attributes of these tags are stale (once per tag per batch).
    {
      std::vector<TagId> written;
      for (const FlushRecord &fr : b.recs_) {
        if (fr.size_ > 0) written.push_back(TagId(fr.key_.major_, fr.key_.minor_));
      }
      const unsigned long long ev_note0 = clio::run::evlat::Now();
      ReapTagNotes();
      NoteTagsLanded(written);
      clio::run::evlat::Span(clio::run::evlat::kWtcNote, ev_note0,
                             clio::run::evlat::Now());
    }
    root->stats_.flush_batches_.fetch_add(b.futs_.size());
    root->stats_.flush_ranges_.fetch_add(b.popped_);
    root->stats_.flush_bytes_.fetch_add(b.bytes_);
    {
      std::lock_guard<std::mutex> g(stage_mu_);
      for (const auto &t : b.tags_) {
        auto it = open_tags_.find(t.first);
        if (it == open_tags_.end()) continue;
        it->second.landed_ = t.second;
        if (it->second.landed_ == it->second.staged_) open_tags_.erase(it);
      }
    }
    // Oldest-first retirement keeps flushed_ a prefix of the pop order.
    root->flushed_.fetch_add(b.popped_, std::memory_order_acq_rel);
    flush_active_.fetch_sub(1);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::DrainToStage(bool force) {
  if (!force && view_.QueuesEmpty()) return;  // no lock, no scan
  std::vector<wtc::DirtyRange> got;
  std::lock_guard<std::mutex> g(stage_mu_);
  // Everything published now: each queue holds at most qdepth_ ranges.
  view_.Drain(&got, ~static_cast<size_t>(0), force);
  clio::run::u64 seq = staged_total_.load(std::memory_order_relaxed);
  for (const wtc::DirtyRange &x : got) {
    clio::run::u32 major = 0;
    clio::run::u32 minor = 0;
    const clio::run::u64 tag = view_.SlotTag(x.slot_, &major, &minor)
                                   ? TagKey(major, minor) : kNoTag;
    // A tag's first range: all before it counts as landed, so that a barrier
    // taken on the tag earlier, and met since, stays met.
    auto it = open_tags_.try_emplace(tag, TagProgress{seq, seq}).first;
    it->second.staged_ = ++seq;
    auto w = waited_.find(tag);
    (w != waited_.end() ? w->second : stage_).push_back({x, tag, seq});
  }
  staged_total_.store(seq, std::memory_order_seq_cst);
}

LandTargets Runtime::FullBarrier() {
  // Forced, so what is staged is read under stage_mu_. Unforced, DrainToStage
  // returns without the lock when the queues look empty -- and they do
  // while another drain (the flusher's) has advanced the queue heads but
  // not yet staged those ranges. A barrier read in that window missed ranges
  // published before it: GetTagSize then reached the core before a buffered
  // write landed and cached the old size (#1492).
  DrainToStage(/*force=*/true);
  std::lock_guard<std::mutex> g(stage_mu_);
  LandTargets t;
  t.reserve(open_tags_.size());
  for (const auto &e : open_tags_) t.emplace_back(e.first, e.second.staged_);
  return t;
}

LandTargets Runtime::TagBarrier(const TagId &tag) {
  DrainToStage(/*force=*/true);  // as in FullBarrier
  const clio::run::u64 key = TagKey(tag.major_, tag.minor_);
  LandTargets t;
  std::lock_guard<std::mutex> g(stage_mu_);
  // A range of a tag nobody could read may be this one's.
  for (const clio::run::u64 k : {key, kNoTag}) {
    auto it = open_tags_.find(k);
    if (it == open_tags_.end()) continue;
    t.emplace_back(k, it->second.staged_);
    if (waited_.count(k) != 0) continue;
    std::deque<StagedRange> own;
    std::deque<StagedRange> rest;
    for (const StagedRange &s : stage_) {
      (s.tag_ == k ? own : rest).push_back(s);
    }
    if (own.empty()) continue;  // all of them are being written already
    stage_.swap(rest);
    waited_[k] = std::move(own);
    turns_.push_back(k);
  }
  return t;
}

clio::run::u64 Runtime::WaitedBytes(const TagId &tag) const {
  std::lock_guard<std::mutex> g(stage_mu_);
  auto it = waited_.find(TagKey(tag.major_, tag.minor_));
  if (it == waited_.end()) return 0;
  clio::run::u64 bytes = 0;
  for (const StagedRange &s : it->second) bytes += s.r_.size_;
  return bytes;
}

bool Runtime::Landed(LandTargets *t) {
  std::lock_guard<std::mutex> g(stage_mu_);
  while (!t->empty()) {
    auto it = open_tags_.find(t->back().first);
    if (it != open_tags_.end() && it->second.landed_ < t->back().second) {
      return false;
    }
    t->pop_back();
  }
  return true;
}

bool Runtime::PopStagedLocked(StagedRange *r) {
  if (turn_left_ == 0 && !turns_.empty()) {
    oldest_turn_ = ++turn_no_ % kOldestTurn == 0;
    turn_left_ = kTurnBytes;
  }
  const bool oldest = turns_.empty() || (oldest_turn_ && !stage_.empty());
  if (oldest) {
    if (stage_.empty()) return false;
    *r = stage_.front();
    stage_.pop_front();
    turn_left_ -= std::min(turn_left_, r->r_.size_);
    return true;
  }
  auto it = waited_.find(turns_.front());
  *r = it->second.front();
  it->second.pop_front();
  turn_left_ -= std::min(turn_left_, r->r_.size_);
  if (it->second.empty()) {
    waited_.erase(it);
    turns_.pop_front();
    turn_left_ = 0;
  } else if (turn_left_ == 0) {
    turns_.push_back(turns_.front());
    turns_.pop_front();
  }
  return true;
}

bool Runtime::NothingToFlush() const {
  // Lock-free: every staged range is popped exactly once (popped_total_).
  return view_.QueuesEmpty() &&
         popped_total_.load(std::memory_order_acquire) >=
             staged_total_.load(std::memory_order_acquire);
}

void Runtime::KickFlusher() {
  clio::run::TaskLane *lane = flusher_lane_.load(std::memory_order_acquire);
  if (lane == nullptr || !view_.Ready() || NothingToFlush()) return;
  auto *ipc = CLIO_IPC;
  ipc->AwakenWorker(lane);  // skipped (no syscall) while the worker runs
}

bool Runtime::RefusesAsOwner(const TagId &tag, const std::string &name,
                             bool sent) {
  return sent && cut_off_.Get(pool_id_) && HomeOf(tag, name) == container_id_;
}

clio::run::u64 Runtime::UnsureHomes() {
  auto *pool_manager = CLIO_POOL_MANAGER;
  constexpr int kMaxChainHops = 32;
  clio::run::u64 unsure = 0;
  clio::run::PoolId cur = CorePoolId();
  for (int hop = 0; hop < kMaxChainHops && !cur.IsNull(); ++hop) {
    clio::run::DynamicContainer c = pool_manager->GetLocalContainer(cur);
    if (!c) break;
    unsure |= c.get()->UnsureContainers();
    cur = c.get()->GetNextPool();
  }
  return unsure;
}

void Runtime::SyncDeadHomes() {
  auto *ipc = CLIO_IPC;
  // A death advances LastLivenessChangeNs (acted on at once); a rejoin does
  // not, so the states are also re-read every kHomesRecheckNs.
  constexpr clio::run::u64 kHomesRecheckNs = 100ull * 1000 * 1000;
  const clio::run::u64 change = ipc->LastLivenessChangeNs();
  const clio::run::u64 now = static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count());
  if (change == seen_liveness_ns_ && homes_published_ &&
      now - homes_checked_ns_ < kHomesRecheckNs) {
    return;
  }
  seen_liveness_ns_ = change;
  homes_checked_ns_ = now;
  homes_published_ = true;
  auto *pool_manager = CLIO_POOL_MANAGER;
  const clio::run::PoolInfo *info = pool_manager->GetPoolInfo(pool_id_);
  const clio::run::u32 n = info == nullptr ? 0 : info->num_containers_;
  clio::run::u64 dead = 0;
  // Container id == node id (one container per node in every chain pool).
  for (clio::run::u32 c = 0; c < n && c < 64; ++c) {
    if (c != container_id_ && !ipc->IsAlive(c)) dead |= 1ull << c;
  }
  // Cut off from most nodes: this node's own blobs bypass the segment too, so
  // that programs here ask RefusesAsOwner instead of reading their old bytes.
  if (container_id_ < 64 && cut_off_.Get(pool_id_)) {
    dead |= 1ull << container_id_;
  }
  dead |= UnsureHomes();
  if (dead != view_.GetRoot()->dead_homes_.load()) {
    HLOG(kInfo, "core_shm_cache_writethru {}: homes down or without their "
         "data: mask {:#x} of {}; their blobs bypass the cache until then",
         pool_id_.ToString(), dead, n);
  }
  view_.SetDeadHomes(n, dead);
}

clio::run::TaskResume Runtime::WatchPeers(
    clio::run::shared_ptr<WatchPeersTask> &task) {
  CLIO_TASK_BODY_BEGIN
  ResendOwed();
  if (view_.Ready()) {
    SyncDeadHomes();
    // A peer held this node dead (rejoin notice): invalidations meant for
    // it were lost and writes went through stand-in homes meanwhile, so
    // nothing cached here can be trusted (clio_fs_suite
    // cache_holder_partitioned_misses_overwrite).
    auto *ipc = CLIO_IPC;
    const clio::run::u64 hd = ipc->CacheDropSeq();
    if (hd != seen_held_dead_) {
      if (seen_held_dead_ != kNoHeldDeadSeq) {
        view_.InvalidateAll();
        HLOG(kWarning, "core_shm_cache_writethru {}: a peer held this node "
             "dead; dropped every cached copy (they may be stale)",
             pool_id_.ToString());
      }
      seen_held_dead_ = hd;
    }
  }
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushLog(clio::run::shared_ptr<FlushLogTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->ranges_ = 0;
  task->bytes_ = 0;
  {
    // Where waiters find the flusher; a periodic task may move to another
    // worker (stalled-worker rescue), so republish on every run.
    auto *worker = CLIO_CUR_WORKER;
    if (worker != nullptr) {
      flusher_lane_.store(worker->GetLane(), std::memory_order_release);
      clio::run::TaskLane *lane = worker->GetLane();
      if (view_.Ready() && lane != nullptr && lane->GetTid() > 0) {
        view_.SetFlusherThread(static_cast<std::int32_t>(getpid()),
                               static_cast<std::int32_t>(lane->GetTid()));
      }
    }
  }
  if (view_.Ready()) {
    DrainToStage(/*force=*/true);  // ranges a dead producer never counted
    // Thread slots of dead clients retire (and free once drained), so
    // restarts never exhaust them.
    constexpr clio::run::u64 kReapSlotsNs = 1000ull * 1000 * 1000;
    const clio::run::u64 now = wtc::NowNs();
    if (now - slots_reaped_ns_ >= kReapSlotsNs) {
      slots_reaped_ns_ = now;
      const clio::run::u32 n = view_.ReapDeadSlots();
      if (n != 0) {
        HLOG(kInfo, "core_shm_cache_writethru {}: retired {} thread slot(s) "
             "of exited processes", pool_id_.ToString(), n);
      }
    }
  }
  if (!view_.Ready() || flush_running_.exchange(true)) {
    task->SetReturnCode(0);
    CLIO_CO_RETURN;
  }
  // Pipeline: keep up to flush_depth batches being written, staging the next
  // while older ones land; land oldest-first; stop starting batches while a
  // chain read is in progress or waiting, so the fence can open.
  flush_poll_us_ = kFlushPollMinUs;
  while (true) {
    while (MayLaunch() && !NothingToFlush() && reads_waiting_.load() == 0) {
      // seq_cst pairs with BeginChainRead (increment, then check the other).
      flush_active_.fetch_add(1);
      if (chain_reads_.load() != 0) {
        flush_active_.fetch_sub(1);
        break;
      }
      bool launched = false;
      CLIO_CO_AWAIT(LaunchBatch(&launched));
      if (!launched) {
        flush_active_.fetch_sub(1);
        break;
      }
      task->ranges_ += inflight_.back().popped_;
      task->bytes_ += inflight_.back().bytes_;
    }
    if (inflight_.empty()) break;
    if (!Written(inflight_.front())) {
      // Not LandOldest yet: it would start nothing until that batch is done,
      // and leave the drive idle when only that one is slow.
      CLIO_CO_AWAIT(clio::run::yield(flush_poll_us_));
      flush_poll_us_ = std::min(2 * flush_poll_us_, kFlushPollMaxUs);
      continue;
    }
    CLIO_CO_AWAIT(LandOldest());
    flush_poll_us_ = kFlushPollMinUs;
  }
  flush_running_.store(false);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Coherence
// ===========================================================================

void Runtime::OpenSharerLog() {
  if (config_.sharer_log_path_.empty()) return;
  const std::string path =
      config_.sharer_log_path_ + "." + std::to_string(container_id_);
  if (!sharer_log_.Open(path, /*discard=*/!is_restart_)) {
    HLOG(kError, "core_shm_cache_writethru: cannot open sharer log {}; copies "
         "cached elsewhere will not be invalidated after a restart", path);
    return;
  }
  std::lock_guard<std::mutex> lk(sharers_mtx_);
  if (!is_restart_) {
    sharer_log_.Rewrite({});  // a fresh start: no copy survives anywhere
    return;
  }
  const size_t n = sharer_log_.Replay(
      [this](clio::run::u32 type, const std::string &p) {
        if (p.size() < sizeof(clio::run::u32)) return;
        clio::run::u32 node = 0;
        std::memcpy(&node, p.data(), sizeof(node));
        SharerSet &s = sharers_[p.substr(sizeof(node))];
        if (type == kSharerRecWriter) {
          s.writers_.insert(node);
        } else {
          s.nodes_.insert(node);
        }
      });
  CompactSharerLogLocked();
  HLOG(kInfo, "core_shm_cache_writethru {}: replayed {} sharer records ({} "
       "blobs cached elsewhere)", pool_id_.ToString(), n, sharers_.size());
}

void Runtime::LogSharerLocked(const std::string &key, clio::run::u32 node,
                              clio::run::u32 type) {
  if (!sharer_log_.IsOpen()) return;
  std::string p(sizeof(node), '\0');
  std::memcpy(&p[0], &node, sizeof(node));
  p += key;
  if (!sharer_log_.Append(type, p)) {
    HLOG(kError, "core_shm_cache_writethru: sharer log append failed");
  }
  if (sharer_log_.BytesSinceCompact() > kSharerLogCompactBytes) {
    CompactSharerLogLocked();
  }
}

void Runtime::CompactSharerLogLocked() {
  if (!sharer_log_.IsOpen()) return;
  std::vector<std::pair<clio::run::u32, std::string>> recs;
  for (const auto &kv : sharers_) {
    auto add = [&](clio::run::u32 type, clio::run::u32 node) {
      std::string p(sizeof(node), '\0');
      std::memcpy(&p[0], &node, sizeof(node));
      recs.emplace_back(type, p + kv.first);
    };
    for (clio::run::u32 n : kv.second.nodes_) add(kSharerRecNode, n);
    for (clio::run::u32 w : kv.second.writers_) add(kSharerRecWriter, w);
  }
  if (!sharer_log_.Rewrite(recs)) {
    HLOG(kError, "core_shm_cache_writethru: sharer log compaction failed");
  }
}

std::map<clio::run::u32, std::vector<BlobKey>> Runtime::HomeApply(
    const std::vector<BlobKey> &keys, clio::run::u32 writer) {
  std::map<clio::run::u32, std::vector<BlobKey>> by_node;
  std::lock_guard<std::mutex> lk(sharers_mtx_);
  // The directory tracks OTHER containers only. This home's own copy is
  // dropped directly whenever another container's write lands here, so a
  // home writing its own blobs keeps no entries -- and never invalidates
  // its own fresh copies when the bounded directory overflows.
  for (const BlobKey &k : keys) {
    const std::string sk = SharerKey(k.major_, k.minor_, k.name_);
    if (writer != container_id_) by_node[container_id_].push_back(k);
    AddUnconfirmedLocked(sk, k, writer, &by_node);
    auto it = sharers_.find(sk);
    if (it != sharers_.end()) {
      bool foreign_writer = false;
      for (clio::run::u32 w : it->second.writers_) {
        foreign_writer = foreign_writer || w != writer;
      }
      for (clio::run::u32 n : it->second.nodes_) {
        if (n != writer) by_node[n].push_back(k);
      }
      if (foreign_writer) {
        // The writer's buffer may lack another writer's bytes.
        by_node[writer].push_back(k);
      }
    }
    if (writer == container_id_) {
      if (it != sharers_.end()) sharers_.erase(it);
    } else {
      SharerSet &s = sharers_[sk];
      // Log only a membership the directory did not hold: the log keeps a
      // superset, so a repeat writer costs nothing.
      if (s.nodes_.count(writer) == 0) LogSharerLocked(sk, writer, kSharerRecNode);
      if (s.writers_.count(writer) == 0) {
        LogSharerLocked(sk, writer, kSharerRecWriter);
      }
      s.nodes_.clear();
      s.writers_.clear();
      s.nodes_.insert(writer);
      s.writers_.insert(writer);
    }
  }
  while (sharers_.size() > config_.max_sharer_entries_) {
    // Bounded directory: forget an entry by invalidating its holders.
    auto victim = sharers_.begin();
    BlobKey vk;
    size_t slash = victim->first.find('/');
    size_t dot = victim->first.find('.');
    vk.major_ = static_cast<clio::run::u32>(std::stoul(victim->first.substr(0, dot)));
    vk.minor_ = static_cast<clio::run::u32>(
        std::stoul(victim->first.substr(dot + 1, slash - dot - 1)));
    vk.name_ = victim->first.substr(slash + 1);
    for (clio::run::u32 n : victim->second.nodes_) by_node[n].push_back(vk);
    sharers_.erase(victim);
  }
  NoteUnconfirmedLocked(by_node);
  return by_node;
}

void Runtime::NoteUnconfirmedLocked(
    const std::map<clio::run::u32, std::vector<BlobKey>> &by_node) {
  for (const auto &e : by_node) {
    if (e.first == container_id_) continue;
    for (const BlobKey &k : e.second) {
      ++unconfirmed_[SharerKey(k.major_, k.minor_, k.name_)][e.first];
    }
  }
}

void Runtime::AddUnconfirmedLocked(
    const std::string &sk, const BlobKey &key, clio::run::u32 writer,
    std::map<clio::run::u32, std::vector<BlobKey>> *by_node) const {
  auto it = unconfirmed_.find(sk);
  if (it == unconfirmed_.end()) return;
  for (const auto &n : it->second) {
    if (n.first != writer) (*by_node)[n.first].push_back(key);
  }
}

clio::run::TaskResume Runtime::SendHomeDrops(
    std::map<clio::run::u32, std::vector<BlobKey>> by_node, bool *ok) {
  CLIO_TASK_BODY_BEGIN
  {
    std::map<clio::run::u32, std::vector<BlobKey>> sent = by_node;
    CLIO_CO_AWAIT(SendInvalidations(std::move(by_node), ok));
    std::lock_guard<std::mutex> lk(sharers_mtx_);
    for (const auto &e : sent) {
      if (e.first == container_id_) continue;
      for (const BlobKey &k : e.second) {
        auto it = unconfirmed_.find(SharerKey(k.major_, k.minor_, k.name_));
        if (it == unconfirmed_.end()) continue;
        auto n = it->second.find(e.first);
        if (n != it->second.end() && --n->second == 0) it->second.erase(n);
        if (it->second.empty()) unconfirmed_.erase(it);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::CopiesVoid(clio::run::u32 node) const {
  return !clio::cte::core::ContainerNodeAlive(pool_id_, node) &&
         clio::cte::core::MayStandInFor(pool_id_, node);
}

size_t Runtime::MaxOwedDrops() {
  static const std::string test =
      ctp::SystemInfo::Getenv("CLIO_TEST_SHM_OWED_DROPS");
  if (test.empty()) return kMaxOwedDrops;
  return static_cast<size_t>(std::strtoul(test.c_str(), nullptr, 10));
}

void Runtime::OweDrops(clio::run::u32 node, const std::vector<BlobKey> &keys,
                       clio::run::u32 mode, bool late) {
  if (mode == kInvalidateDrop) {
    // It still has its copies: the next change must ask it too.
    std::lock_guard<std::mutex> lk(sharers_mtx_);
    for (const BlobKey &k : keys) {
      if (HomeOf(TagId(k.major_, k.minor_), k.name_) != container_id_) continue;
      const std::string sk = SharerKey(k.major_, k.minor_, k.name_);
      if (sharers_[sk].nodes_.insert(node).second) {
        LogSharerLocked(sk, node, kSharerRecNode);
      }
    }
  }
  std::lock_guard<std::mutex> lk(owed_mtx_);
  OwedDrops &o = owed_[node];
  o.late_ = o.late_ || late;
  for (const BlobKey &k : keys) {
    if (o.all_) break;
    o.keys_.insert(OwedKey(mode, k.major_, k.minor_, k.name_));
    if (o.keys_.size() > MaxOwedDrops()) {
      HLOG(kWarning, "core_shm_cache_writethru: node {} owes too many drops; "
           "it will be told to drop everything", node);
      o.all_ = true;
      o.keys_.clear();
    }
  }
}

bool Runtime::OweLate(
    std::map<clio::run::u32, std::vector<BlobKey>> *by_node,
    clio::run::u32 mode) {
  std::vector<clio::run::u32> late;
  {
    std::lock_guard<std::mutex> lk(owed_mtx_);
    for (const auto &e : *by_node) {
      auto it = owed_.find(e.first);
      if (it != owed_.end() && it->second.late_) late.push_back(e.first);
    }
  }
  bool any = false;
  for (clio::run::u32 node : late) {
    if (!CopiesVoid(node)) {
      OweDrops(node, (*by_node)[node], mode, true);
      any = true;
    }
    by_node->erase(node);
  }
  return any;
}

bool Runtime::ResendTo(clio::run::u32 node, OwedDrops *o) {
  if (o->busy_) {
    if (!o->fut_.IsComplete()) return false;
    o->busy_ = false;
    if (o->fut_.get() != nullptr && o->fut_->GetReturnCode() == 0) {
      o->late_ = false;
    } else {
      o->all_ = o->all_ || o->sent_all_;
      if (!o->all_) o->keys_.insert(o->sent_.begin(), o->sent_.end());
      o->next_ns_ = wtc::NowNs() + static_cast<clio::run::u64>(kDropRetryUs) *
                                       1000;
    }
    o->sent_.clear();
    o->sent_all_ = false;
  }
  if ((o->keys_.empty() && !o->all_) || CopiesVoid(node)) return true;
  if (wtc::NowNs() < o->next_ns_) return false;
  const clio::run::u32 mode =
      o->all_ ? static_cast<clio::run::u32>(kInvalidateDropAll)
              : std::get<0>(*o->keys_.begin());
  std::vector<BlobKey> keys;
  if (o->all_) {
    o->keys_.clear();
  }
  while (!o->keys_.empty() && std::get<0>(*o->keys_.begin()) == mode) {
    const OwedKey &k = *o->keys_.begin();
    keys.push_back(BlobKey{std::get<1>(k), std::get<2>(k), std::get<3>(k)});
    o->sent_.insert(k);
    o->keys_.erase(o->keys_.begin());
  }
  o->sent_all_ = o->all_;
  o->all_ = false;
  o->fut_ = SendDrop(node, mode, keys);
  o->busy_ = true;
  return false;
}

void Runtime::ResendOwed() {
  std::lock_guard<std::mutex> lk(owed_mtx_);
  for (auto it = owed_.begin(); it != owed_.end();) {
    if (ResendTo(it->first, &it->second)) {
      it = owed_.erase(it);
    } else {
      ++it;
    }
  }
}

bool Runtime::DropOwed(const OwedKey &key, bool *late) {
  std::lock_guard<std::mutex> lk(owed_mtx_);
  bool owed = false;
  for (const auto &e : owed_) {
    const OwedDrops &o = e.second;
    if (o.all_ || o.sent_all_ || o.keys_.count(key) != 0 ||
        o.sent_.count(key) != 0) {
      owed = true;
      *late = *late || o.late_;
    }
  }
  return owed;
}

void Runtime::StopWaitingFor(const OwedKey &key) {
  std::lock_guard<std::mutex> lk(owed_mtx_);
  for (auto &e : owed_) {
    OwedDrops &o = e.second;
    if (!o.all_ && !o.sent_all_ && o.keys_.count(key) == 0 &&
        o.sent_.count(key) == 0) {
      continue;
    }
    o.late_ = true;
    HLOG(kError, "core_shm_cache_writethru: node {} did not confirm within {} "
         "ms that it dropped its copy of the size of file {}.{}. Changes to "
         "what it caches fail until it does, or until most nodes hold it "
         "dead: bring it back or stop it",
         e.first, config_.drop_wait_ms_, std::get<1>(key), std::get<2>(key));
  }
}

clio::run::u32 Runtime::DropRoute(clio::run::u32 node) {
  if (clio::cte::core::ContainerNodeAlive(pool_id_, node)) return node;
  const clio::run::u32 n = clio::cte::core::PoolContainers(pool_id_);
  const clio::run::u32 first = relay_next_.fetch_add(1);
  for (clio::run::u32 i = 0; i < n; ++i) {
    const clio::run::u32 c = (first + i) % n;
    if (c != node && c != container_id_ &&
        clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
      return c;
    }
  }
  return node;
}

clio::run::Future<InvalidateTask> Runtime::SendDrop(
    clio::run::u32 node, clio::run::u32 mode,
    const std::vector<BlobKey> &keys) {
  auto *ipc = CLIO_IPC;
  const clio::run::u32 to = DropRoute(node);
  auto t = ipc->NewTask<InvalidateTask>(
      clio::run::CreateTaskId(), pool_id_,
      clio::run::PoolQuery::DirectId(to, 0.0f),
      to == node ? mode : RelayMode(mode, node), container_id_,
      PackKeys(keys));
  return ipc->Send(t);
}

clio::run::TaskResume Runtime::RelayDrop(
    clio::run::shared_ptr<InvalidateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    auto *ipc = CLIO_IPC;
    const clio::run::u32 target = task->mode_ / kInvalidateRelayUnit - 1;
    auto t = ipc->NewTask<InvalidateTask>(
        clio::run::CreateTaskId(), pool_id_,
        clio::run::PoolQuery::DirectId(target, 0.0f),
        task->mode_ % kInvalidateRelayUnit, task->sender_node_,
        task->keys_.str());
    auto f = ipc->Send(t);
    CLIO_CO_AWAIT(f);
    const bool done = f.get() != nullptr && f->GetReturnCode() == 0;
    task->SetReturnCode(done ? 0 : kDropOwedRc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SendInvalidations(
    std::map<clio::run::u32, std::vector<BlobKey>> by_node, bool *ok,
    clio::run::u32 mode) {
  CLIO_TASK_BODY_BEGIN
  {
    auto self = by_node.find(container_id_);
    if (self != by_node.end()) {
      // A cache without a segment (serving tasks only) has nothing here.
      for (size_t i = 0; view_.Ready() && i < self->second.size(); ++i) {
        const BlobKey &k = self->second[i];
        view_.Invalidate(k.major_, k.minor_, k.name_.c_str(), k.name_.size());
      }
      by_node.erase(self);
    }
    const clio::run::u64 end =
        wtc::NowNs() + config_.drop_wait_ms_ * 1000ull * 1000;
    while (!by_node.empty()) {
      if (OweLate(&by_node, mode)) *ok = false;
      std::vector<clio::run::u32> nodes;
      std::vector<clio::run::Future<InvalidateTask>> futs;
      for (const auto &e : by_node) {
        nodes.push_back(e.first);
        futs.push_back(SendDrop(e.first, mode, e.second));
      }
      for (size_t i = 0; i < futs.size(); ++i) {
        CLIO_CO_AWAIT(futs[i]);
        const bool done =
            futs[i].get() != nullptr && futs[i]->GetReturnCode() == 0;
        if (done || CopiesVoid(nodes[i])) by_node.erase(nodes[i]);
      }
      if (by_node.empty()) break;
      if (wtc::NowNs() >= end) {
        for (const auto &e : by_node) {
          HLOG(kError, "core_shm_cache_writethru: node {} did not confirm "
               "within {} ms that it dropped its copies of {} changed "
               "blob(s). Changes to what it caches fail until it does, or "
               "until most nodes hold it dead: bring it back or stop it",
               e.first, config_.drop_wait_ms_, e.second.size());
          OweDrops(e.first, e.second, mode, true);
        }
        *ok = false;
        break;
      }
      CLIO_CO_AWAIT(clio::run::yield(kDropRetryUs));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DropEverywhere(const std::vector<BlobKey> &keys,
                                              bool *ok, clio::run::u32 mode) {
  CLIO_TASK_BODY_BEGIN
  if (!keys.empty()) {
    std::map<clio::run::u32, std::vector<BlobKey>> all;
    const clio::run::u32 n = clio::cte::core::PoolContainers(pool_id_);
    for (clio::run::u32 c = 0; c < n; ++c) {
      if (c != container_id_) all[c] = keys;
    }
    CLIO_CO_AWAIT(SendInvalidations(std::move(all), ok, mode));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::HomeFlush(clio::run::shared_ptr<HomeFlushTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const clio::run::u32 writer = task->route_tag_id_.major_;
    const unsigned long long ev_home0 = clio::run::evlat::Now();
    if (WtcTrace()) {
      HLOG(kInfo, "[WTC-TRACE] t={:.3f} homeflush-recv at={} writer={}", WallMs(),
           container_id_, writer);
    }
    std::vector<MultiPutDesc> descs =
        clio::cte::core::DecodeMultiPutDescs(task->descs_);
    if (!descs.empty()) {
      task->route_tag_id_ = descs.front().tag_id_;
      if (RefusesAsOwner(descs.front().tag_id_, descs.front().blob_name_,
                         true)) {
        task->SetReturnCode(clio::cte::core::kBlobOwnerDownRc);
        CLIO_CO_RETURN;
      }
    }
    // Land the batch below this cache, then invalidate before acking, so a
    // writer's barrier means no other container still serves the old bytes.
    task->method_ = clio::cte::core::Method::kMultiPutBlob;
    CLIO_CO_AWAIT(ForwardToCore(clio::cte::core::Method::kMultiPutBlob,
                                task.template Cast<clio::run::Task>()));
    task->method_ = Method::kHomeFlush;
    if (WtcTrace()) {
      HLOG(kInfo, "[WTC-TRACE] t={:.3f} homeflush at={} writer={} recs={} rc={} "
           "first_rc={} first={}.{}/{}", WallMs(), container_id_, writer, descs.size(),
           task->GetReturnCode(), task->first_rc_,
           descs.empty() ? 0u : descs.front().tag_id_.major_,
           descs.empty() ? 0u : descs.front().tag_id_.minor_,
           descs.empty() ? std::string() : descs.front().blob_name_);
    }
    std::vector<BlobKey> keys;
    for (const MultiPutDesc &d : descs) {
      keys.push_back(BlobKey{d.tag_id_.major_, d.tag_id_.minor_, d.blob_name_});
    }
    std::map<clio::run::u32, std::vector<BlobKey>> holders =
        HomeApply(keys, writer);
    bool told = true;
    CLIO_CO_AWAIT(SendHomeDrops(std::move(holders), &told));
    if (!told && task->GetReturnCode() == 0 && task->first_rc_ == 0) {
      task->SetReturnCode(kDropOwedRc);
    }
    clio::run::evlat::Span(clio::run::evlat::kWtcHome, ev_home0,
                           clio::run::evlat::Now());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::TestRefusesDrop() {
  static const std::string path =
      ctp::SystemInfo::Getenv("CLIO_TEST_REFUSE_SHM_DROP_FILE");
  if (path.empty()) return false;
  std::error_code ec;
  return std::filesystem::exists(path, ec);
}

clio::run::TaskResume Runtime::Invalidate(
    clio::run::shared_ptr<InvalidateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    if (task->mode_ >= kInvalidateRelayUnit) {
      CLIO_CO_AWAIT(RelayDrop(task));
      CLIO_CO_RETURN;
    }
    std::vector<BlobKey> keys = UnpackKeys(task->keys_.str());
    const clio::run::u32 sender = task->sender_node_;
    std::map<clio::run::u32, std::vector<BlobKey>> fan;
    if (task->mode_ > kInvalidateDropAll ||
        (task->mode_ != kInvalidateRegister &&
         task->mode_ != kInvalidateFanout && TestRefusesDrop())) {
      // From a newer build: "done" would be a lie, the sender relies on it.
      task->SetReturnCode(clio::cte::core::kSyncIoRc);
      CLIO_CO_RETURN;
    }
    if (task->mode_ == kInvalidateDrop && view_.Ready()) {
      for (const BlobKey &k : keys) {
        if (WtcTrace() && k.name_.size() == wtc::kTagMetaNameLen &&
            k.name_.compare(0, wtc::kTagMetaNameLen, wtc::kTagMetaName) == 0) {
          HLOG(kInfo, "[WTC-TRACE] tagmeta-drop at={} tag={}.{} from={}",
               container_id_, k.major_, k.minor_, sender);
        }
        view_.Invalidate(k.major_, k.minor_, k.name_.c_str(), k.name_.size());
      }
    } else if ((task->mode_ == kInvalidateDropTagData ||
                task->mode_ == kInvalidateDropTag) &&
               view_.Ready()) {
      std::vector<TagId> tags;
      for (const BlobKey &k : keys) tags.push_back(TagId(k.major_, k.minor_));
      CLIO_CO_AWAIT(DropTagsBlobs(tags));
      for (const BlobKey &k : keys) {
        if (task->mode_ == kInvalidateDropTag) {
          view_.DropTag(k.major_, k.minor_);
        } else {
          view_.DropTagMeta(k.major_, k.minor_);
        }
      }
    } else if (task->mode_ == kInvalidateDropAll) {
      view_.InvalidateAll();
    } else if (task->mode_ == kInvalidateRegister) {
      std::lock_guard<std::mutex> lk(sharers_mtx_);
      for (const BlobKey &k : keys) {
        const std::string sk = SharerKey(k.major_, k.minor_, k.name_);
        // Logged before the registration is acknowledged: a restart of this
        // home still invalidates the copy the sender is about to cache.
        if (sharers_[sk].nodes_.insert(sender).second) {
          LogSharerLocked(sk, sender, kSharerRecNode);
        }
      }
    } else if (task->mode_ == kInvalidateFanout) {
      std::lock_guard<std::mutex> lk(sharers_mtx_);
      for (const BlobKey &k : keys) {
        auto it = sharers_.find(SharerKey(k.major_, k.minor_, k.name_));
        if (WtcTrace() && k.name_.size() == wtc::kTagMetaNameLen &&
            k.name_.compare(0, wtc::kTagMetaNameLen, wtc::kTagMetaName) == 0) {
          HLOG(kInfo, "[WTC-TRACE] tagmeta-fanout at={} tag={}.{} from={} "
               "sharers={}", container_id_, k.major_, k.minor_, sender,
               it == sharers_.end() ? 0 : it->second.nodes_.size());
        }
        // This home's copy is untracked: another container's write drops it.
        if (sender != container_id_) fan[container_id_].push_back(k);
        AddUnconfirmedLocked(SharerKey(k.major_, k.minor_, k.name_), k, sender,
                             &fan);
        if (it == sharers_.end()) continue;
        for (clio::run::u32 n : it->second.nodes_) {
          if (n != sender && n != container_id_) fan[n].push_back(k);
        }
        sharers_.erase(it);
      }
      NoteUnconfirmedLocked(fan);
    }
    bool told = true;
    if (!fan.empty()) {
      CLIO_CO_AWAIT(SendHomeDrops(std::move(fan), &told));
    }
    task->SetReturnCode(told ? 0 : kDropOwedRc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::shm_wtc
