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
 * single_fs runtime: formats the node's namespace segment, recovers it from
 * the core (checkpoint, journal, ring), drains and checkpoints it while it
 * runs, and repairs it after a client dies holding the writer lock.
 */

#include <clio_cte/single_fs/single_fs_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>

namespace clio::cte::single_fs {

namespace {
/** Period of the drain (microseconds). */
constexpr double kDrainPeriodUs = 100.0;
/** Most record bytes one journal chunk holds. */
constexpr clio::run::u64 kChunkBytes = clio::run::u64(1) << 20;
/** Period of the dead-process repair (nanoseconds). */
constexpr clio::run::u64 kRepairPeriodNs = 500ULL * 1000 * 1000;
/** Poll interval of a waiting Sync (microseconds). */
constexpr double kSyncPollUs = 200.0;
/** How long a checkpoint waits for the writer lock (milliseconds). */
constexpr double kCkptWaitMs = 20.0;

/**
 * Convert the pool's sizing into the segment's limits.
 * @param c the pool configuration
 * @return the segment limits
 */
ns::Limits ToLimits(const SingleFsConfig &c) {
  ns::Limits lim;
  lim.max_inodes_ = c.max_inodes_;
  lim.max_dentries_ = c.max_dentries_;
  lim.max_targets_ = c.max_targets_;
  lim.max_append_files_ = c.max_append_files_;
  lim.max_xattrs_ = c.max_xattrs_;
  lim.max_records_ = c.max_records_;
  lim.log_bytes_ = c.log_bytes_;
  return lim;
}

/**
 * Nanoseconds on the steady clock.
 * @return the current steady time in ns
 */
clio::run::u64 SteadyNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

/**
 * Test hook: microseconds a journal flush waits (worker yielded) between
 * reading the ring and putting the chunk, so a test can destroy the pool
 * while a drain is suspended there. CLIO_SFS_TEST_FLUSH_DELAY_US; default 0.
 * @return the delay in microseconds (0 = none)
 */
static double FlushDelayUs() {
  static const double v = [] {
    const char *e = std::getenv("CLIO_SFS_TEST_FLUSH_DELAY_US");
    return e != nullptr ? std::strtod(e, nullptr) : 0.0;
  }();
  return v;
}

bool Runtime::FormatSegment(const clio::run::PoolId &pool) {
  segment_name_ = ns::SegmentName(
      static_cast<clio::run::u32>(ctp::SystemInfo::GetPid()), pool.ToU64());
  const ns::Limits lim = ToLimits(config_);
  clio::run::u32 instance = 0;
  if (config_.instance_ != SingleFsConfig::kInstanceAuto) {
    instance = config_.instance_;
  } else if (config_.hash_member_) {
    auto *ipc = CLIO_IPC;
    instance = static_cast<clio::run::u32>(ipc->GetNodeId());
  }
  if (ns_view_.Format(segment_name_, lim, instance)) return true;
  // A segment of this name from an earlier life of this pid: map it.
  if (ns_view_.Attach(segment_name_)) return true;
  HLOG(kError, "single_fs: could not create or attach segment {}",
       segment_name_);
  return false;
}

bool Runtime::PublishLocator(const clio::run::PoolId &pool) {
  auto *ipc = CLIO_IPC;
  auto *alloc = ipc != nullptr ? ipc->GetMetadataAllocator() : nullptr;
  auto *dir = ipc != nullptr ? ipc->GetMetadataDirectory() : nullptr;
  if (alloc == nullptr || dir == nullptr) {
    HLOG(kError, "single_fs: no metadata segment; cannot publish {}", pool);
    return false;
  }
  const clio::run::u32 pid =
      static_cast<clio::run::u32>(ctp::SystemInfo::GetPid());
  auto loc = alloc->template Allocate<ns::Locator>(sizeof(ns::Locator));
  if (loc.IsNull()) {
    HLOG(kError, "single_fs: no room for the namespace locator");
    return false;
  }
  ns::Locator *l = loc.ptr_;
  l->magic_ = ns::Locator::kMagic;
  l->pid_ = pid;
  l->core_major_ = core_pool_.major_;
  l->core_minor_ = core_pool_.minor_;
  l->ready_.store(1, std::memory_order_release);
  dir->RegisterRoot(ns::LocatorKey(pool.ToU64()),
                    static_cast<clio::run::u64>(
                        reinterpret_cast<char *>(l) -
                        reinterpret_cast<char *>(alloc)));
  HLOG(kInfo, "single_fs: segment {} (inodes={}, entries={}, log={} B, "
       "core pool {})", segment_name_, config_.max_inodes_,
       config_.max_dentries_, config_.log_bytes_, core_pool_);
  return true;
}

clio::run::TaskResume Runtime::EnsureTags(bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  auto jt = core_.AsyncGetOrCreateTag(format::JournalTagName(pool_u64_),
                                      clio::cte::core::TagId::GetNull(),
                                      clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(jt);
  auto ct = core_.AsyncGetOrCreateTag(format::CkptTagName(pool_u64_),
                                      clio::cte::core::TagId::GetNull(),
                                      clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(ct);
  if (jt->GetReturnCode() != 0 || ct->GetReturnCode() != 0) {
    HLOG(kError, "single_fs: could not get the journal tags on core pool {}",
         core_pool_);
    CLIO_CO_RETURN;
  }
  journal_tag_ = jt->tag_id_;
  ckpt_tag_ = ct->tag_id_;
  *ok = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FetchDurable() {
  CLIO_TASK_BODY_BEGIN
  scan_ = DurableScan();
  // The valid superblock copies, newest first.
  std::vector<format::SuperBlock> sbs;
  for (clio::run::u32 slot = 0; slot < 2; ++slot) {
    const std::string name = format::SuperName(slot);
    auto sz = core_.AsyncGetBlobSize(ckpt_tag_, name,
                                     clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == 1) continue;  // never written
    if (sz->GetReturnCode() != 0) CLIO_CO_RETURN;
    // A crash inside the core's put can leave the blob empty: a torn write.
    if (sz->size_ == 0) continue;
    std::string blob(sz->size_, '\0');
    auto g = core_.AsyncGetBlob(ckpt_tag_, name, 0, blob.size(), 0,
                                blob.data(), clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) continue;  // unreadable: as torn
    format::SuperBlock sb;
    if (format::DecodeSuper(blob, &sb)) {
      HLOG(kInfo, "single_fs: superblock slot {} gen {} checkpoint seq {} "
           "({} part(s)) first chunk {}", slot, sb.gen_, sb.ckpt_seq_,
           sb.ckpt_parts_, sb.first_chunk_);
      sbs.push_back(sb);
    }
  }
  std::sort(sbs.begin(), sbs.end(),
            [](const format::SuperBlock &a, const format::SuperBlock &b) {
              return a.gen_ > b.gen_;
            });
  // The newest whose checkpoint loads. A checkpoint lost or damaged on the
  // core falls back to the older copy: its checkpoint and the journal after
  // it are kept until the next checkpoint (WriteCheckpoint).
  for (size_t i = 0; i < sbs.size() && !scan_.have_sb_; ++i) {
    int st = 0;
    CLIO_CO_AWAIT(LoadCheckpoint(sbs[i], &st));
    if (st == 2) CLIO_CO_RETURN;  // scan_.ok_ stays false
    if (st == 1) {
      HLOG(kError, "single_fs: checkpoint seq {} (superblock gen {}) is "
           "missing or damaged{}", sbs[i].ckpt_seq_, sbs[i].gen_,
           i + 1 < sbs.size() ? "; recovering from the older superblock" : "");
      scan_.fell_back_ = true;
      scan_.broken_sb_ = sbs[i];
      continue;
    }
    scan_.have_sb_ = true;
    scan_.sb_ = sbs[i];
    if (i + 1 < sbs.size()) {
      scan_.have_prev_ = true;
      scan_.prev_sb_ = sbs[i + 1];
    }
  }
  // Every copy named a checkpoint that does not load: rebuilding from the
  // journal alone would drop everything the checkpoints held.
  if (!sbs.empty() && !scan_.have_sb_) CLIO_CO_RETURN;
  const format::SuperBlock &best = scan_.sb_;
  // The journal: the chunks on the core from the first a kept superblock
  // names, in number order. Chunks are deleted once a checkpoint covers
  // every record in them, so a chunk a superblock names may be gone (it was
  // the next number when the superblock was written and was later filled
  // with records that checkpoint holds): gaps among covered chunks are fine.
  // What must be contiguous is the SEQUENCE from the checkpoint on: each
  // chunk holding records past it starts right after the last. A gap there,
  // or a chunk that fails its check (the torn tail of an unfinished write),
  // ends the journal.
  clio::run::u64 start = scan_.have_sb_ ? best.first_chunk_ : 0;
  if (scan_.have_prev_) start = std::min(start, scan_.prev_sb_.first_chunk_);
  std::vector<clio::run::u64> present;
  {
    auto lf = core_.AsyncGetContainedBlobs(journal_tag_,
                                           clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(lf);
    if (lf->GetReturnCode() != 0) CLIO_CO_RETURN;
    for (const std::string &name : lf->blob_names_) {
      unsigned long long no = 0;
      if (std::sscanf(name.c_str(), "j%16llx", &no) == 1 && no >= start) {
        present.push_back(no);
      }
    }
    std::sort(present.begin(), present.end());
  }
  clio::run::u64 expect = (scan_.have_sb_ ? best.ckpt_seq_ : 0) + 1;
  clio::run::u64 k = start;
  for (const clio::run::u64 no : present) {
    k = no;
    const std::string name = format::ChunkName(no);
    auto sz = core_.AsyncGetBlobSize(journal_tag_, name,
                                     clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() != 0) CLIO_CO_RETURN;
    std::string blob(sz->size_, '\0');
    clio::run::u32 grc = 0;
    if (!blob.empty()) {  // empty: the core's put of it never finished
      auto g = core_.AsyncGetBlob(journal_tag_, name, 0, blob.size(), 0,
                                  blob.data(), clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(g);
      grc = g->GetReturnCode();
    }
    format::ChunkHeader h;
    const char *payload = nullptr;
    if (blob.empty() || grc != 0 || !format::DecodeChunk(blob, &h, &payload) ||
        h.chunk_no_ != no) {
      HLOG(kWarning, "single_fs: journal chunk {} is torn; the journal ends "
           "before it", no);
      break;
    }
    if (h.last_seq_ >= expect) {
      if (h.first_seq_ > expect) {
        HLOG(kError, "single_fs: journal chunk {} starts at seq {} but seq {} "
             "is in no chunk; the journal ends before it", no, h.first_seq_,
             expect);
        break;
      }
      expect = h.last_seq_ + 1;
    }
    scan_.img_.chunks_.emplace_back(payload, static_cast<size_t>(h.nbytes_));
    scan_.chunks_.push_back({no, h.last_seq_});
    k = no + 1;
  }
  scan_.next_chunk_ = k;
  HLOG(kInfo, "single_fs: journal chunks {} .. {} read ({} chunk(s))",
       scan_.chunks_.empty() ? k : scan_.chunks_.front().no_, k,
       scan_.chunks_.size());
  scan_.img_.valid_ = true;
  scan_.ok_ = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PruneDurableLeftovers() {
  CLIO_TASK_BODY_BEGIN
  {
    auto f = core_.AsyncGetContainedBlobs(ckpt_tag_,
                                          clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() == 0) {
      for (const std::string &name : f->blob_names_) {
        unsigned long long seq = 0;
        unsigned part = 0;
        if (std::sscanf(name.c_str(), "c%16llx.%u", &seq, &part) != 2) {
          continue;  // a superblock
        }
        if (seq == ckpt_seq_ || seq == prev_ckpt_seq_) continue;
        auto d = core_.AsyncDelBlob(ckpt_tag_, name,
                                    clio::run::PoolQuery::Local());
        CLIO_CO_AWAIT(d);
      }
    }
  }
  const clio::run::u64 first =
      chunks_.empty() ? next_chunk_ : chunks_.front().no_;
  {
    auto f = core_.AsyncGetContainedBlobs(journal_tag_,
                                          clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() == 0) {
      for (const std::string &name : f->blob_names_) {
        unsigned long long no = 0;
        if (std::sscanf(name.c_str(), "j%16llx", &no) != 1 || no >= first) {
          continue;
        }
        HLOG(kInfo, "single_fs: recovery deletes leftover journal chunk {} "
             "(first in use {})", no, first);
        auto d = core_.AsyncDelBlob(journal_tag_, name,
                                    clio::run::PoolQuery::Local());
        CLIO_CO_AWAIT(d);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::LoadCheckpoint(const format::SuperBlock &sb,
                                              int *status) {
  CLIO_TASK_BODY_BEGIN
  *status = 0;
  scan_.img_.checkpoint_.clear();
  if (sb.ckpt_seq_ == 0) CLIO_CO_RETURN;  // no checkpoint yet: journal only
  for (clio::run::u32 part = 0; part < sb.ckpt_parts_; ++part) {
    const std::string name = format::CkptPartName(sb.ckpt_seq_, part);
    auto sz = core_.AsyncGetBlobSize(ckpt_tag_, name,
                                     clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == 1) {
      *status = 1;  // a part is gone
      CLIO_CO_RETURN;
    }
    if (sz->GetReturnCode() != 0) {
      *status = 2;
      CLIO_CO_RETURN;
    }
    std::string bytes(sz->size_, '\0');
    auto g = core_.AsyncGetBlob(ckpt_tag_, name, 0, bytes.size(), 0,
                                bytes.data(), clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(g);
    if (g->GetReturnCode() != 0) {
      *status = 1;  // unreadable: as damaged
      CLIO_CO_RETURN;
    }
    scan_.img_.checkpoint_.append(bytes);
  }
  // A checkpoint that does not decode must not be rebuilt from: the rebuild
  // would drop everything it held and the next checkpoint would keep that.
  format::CkptHeader ch;
  const char *body = nullptr;
  if (!format::DecodeCkpt(scan_.img_.checkpoint_, &ch, &body) ||
      ch.seq_ != sb.ckpt_seq_) {
    scan_.img_.checkpoint_.clear();
    *status = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::CollectFreedFiles(
    const std::string &bytes, clio::run::u64 after_seq,
    std::vector<std::pair<clio::run::u64, clio::run::u64>> *freed) {
  (void)ns::ForEachOpRecord(
      bytes.data(), bytes.size(),
      [&](const ns::OpRec &r, const std::string &, const std::string &) {
        if (r.seq_ <= after_seq) return true;
        if ((r.flags_ & ns::kOpFlagFreed) != 0 &&
            r.etype_ == ns::kSfsTypeFile) {
          freed->emplace_back(r.seq_, r.id_);
        }
        if ((r.flags_ & ns::kOpFlagFreed2) != 0 && r.id2_ != 0 &&
            r.etype2_ == ns::kSfsTypeFile) {
          freed->emplace_back(r.seq_, r.id2_);
        }
        return true;
      });
}

std::vector<clio::run::u64> Runtime::IdsOf(
    const std::vector<std::pair<clio::run::u64, clio::run::u64>> &freed) {
  std::vector<clio::run::u64> ids;
  ids.reserve(freed.size());
  for (const auto &p : freed) ids.push_back(p.second);
  return ids;
}

void Runtime::QueueOrphans() {
  for (const clio::run::u64 id : ns_view_.TakeOrphans()) {
    pending_frees_.emplace_back(ns_view_.PushedSeq(), id);
  }
}

clio::run::TaskResume Runtime::FreeDurableData() {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 durable = durable_seq_.load();
  std::vector<clio::run::u64> ids;
  while (!pending_frees_.empty() && pending_frees_.front().first <= durable) {
    ids.push_back(pending_frees_.front().second);
    pending_frees_.pop_front();
  }
  if (!ids.empty()) ns::detail::NsCrashHit(ns::detail::kNsCpFreePending);
  CLIO_CO_AWAIT(FreeFileData(std::move(ids), ns::detail::kNsCpFreeOne));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GcLeakedData() {
  CLIO_TASK_BODY_BEGIN
  // Every data tag of this pool, enumerated from the core. A tag whose inode
  // is not held is garbage: a free whose delete never ran, or a file whose
  // create record was lost in a crash after its data was put. Its id is
  // also kept from ever being minted again (a reused id would inherit the
  // lost file's pages).
  std::string prefix = format::DataTagName(pool_u64_, 0);
  prefix.pop_back();  // "sfs/<pool>/"
  auto q = core_.AsyncTagQuery("^" + prefix + "[0-9]+$", 0,
                               clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(q);
  std::vector<clio::run::u64> ids;
  if (q->GetReturnCode() == 0) {
    ns::Attr a;
    for (const std::string &name : q->results_) {
      const std::string tail = name.substr(std::min(prefix.size(), name.size()));
      if (name.compare(0, prefix.size(), prefix) != 0 || tail.empty() ||
          tail.find_first_not_of("0123456789") != std::string::npos) {
        continue;  // the journal and checkpoint tags, or another pool's
      }
      const clio::run::u64 id = std::stoull(tail);
      ns_view_.RaiseIdNext(id);
      if (!ns_view_.StatId(id, &a)) ids.push_back(id);
    }
  } else {
    HLOG(kError, "single_fs: data tags could not be enumerated (rc {}); "
         "leaked data is kept", q->GetReturnCode());
  }
  if (!ids.empty()) {
    HLOG(kInfo, "single_fs: garbage-collecting data of {} unheld inode(s)",
         ids.size());
  }
  CLIO_CO_AWAIT(FreeFileData(std::move(ids), ns::detail::kNsCpGcOne));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FinishTrims() {
  CLIO_TASK_BODY_BEGIN
  for (const auto &t : ns_view_.PendingTrims()) {
    const clio::run::u64 id = std::get<0>(t);
    if (!ns_view_.TrySizeLock(id)) continue;  // its holder finishes it
    // Re-read under the lock: the holder may have finished it already.
    clio::run::u64 size = 0;
    clio::run::u64 hw = 0;
    if (ns_view_.SizeAndHw(id, &size, &hw) && hw != ns::kHwUnknown &&
        hw > size) {
      CLIO_CO_AWAIT(TrimOne(id, size, hw));
    }
    ns_view_.SizeUnlock(id);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TrimOne(clio::run::u64 id, clio::run::u64 size,
                                       clio::run::u64 hw) {
  CLIO_TASK_BODY_BEGIN
  auto tg = core_.AsyncGetOrCreateTag(format::DataTagName(pool_u64_, id),
                                      clio::cte::core::TagId::GetNull(),
                                      clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(tg);
  if (tg->GetReturnCode() != 0) CLIO_CO_RETURN;  // stays pending
  const clio::cte::core::TagId tag = tg->tag_id_;
  const clio::run::u64 first = (size + kSfsPageSize - 1) / kSfsPageSize;
  const clio::run::u64 last = (hw + kSfsPageSize - 1) / kSfsPageSize;
  for (clio::run::u64 p = first; p < last; ++p) {
    auto d = core_.AsyncDelBlob(tag, std::to_string(p),
                                clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
  }
  if (size % kSfsPageSize != 0) {
    const std::string name = std::to_string(size / kSfsPageSize);
    const clio::run::u64 po = size % kSfsPageSize;
    auto sz = core_.AsyncGetBlobSize(tag, name, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(sz);
    if (sz->GetReturnCode() == 0 && sz->size_ > po) {
      std::vector<char> zeros(sz->size_ - po, '\0');
      auto put = core_.AsyncPutBlob(tag, name, po, zeros.size(), zeros.data(),
                                    -1.0f, clio::cte::core::Context(), 0,
                                    clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(put);
      if (put->GetReturnCode() != 0) CLIO_CO_RETURN;  // stays pending
    } else if (sz->GetReturnCode() != 0 && sz->GetReturnCode() != 1) {
      CLIO_CO_RETURN;  // stays pending
    }
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpRtTrimCleaned);
  auto st = core_.AsyncSyncTag(tag, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(st);
  if (st->GetReturnCode() != 0) CLIO_CO_RETURN;  // stays pending
  ns::detail::NsCrashHit(ns::detail::kNsCpRtTrimSynced);
  (void)ns_view_.MarkTrimmed(id, size);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FreeFileData(std::vector<clio::run::u64> ids,
                                            int crash_point) {
  CLIO_TASK_BODY_BEGIN
  for (const clio::run::u64 id : ids) {
    // A file with no data (never written) has no tag: that answer is fine.
    auto d = core_.AsyncDelTag(format::DataTagName(pool_u64_, id),
                               clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
    ns::detail::NsCrashHit(crash_point);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Recover(bool *ok) {
  CLIO_TASK_BODY_BEGIN
  *ok = false;
  // Test hook (the crash-consistency tests): CLIO_SFS_CRASH_AT names one
  // point at which this runtime SIGKILLs itself (sfs_crash.h).
  ns::detail::NsCrashArmFromEnv(ns::detail::kNsOwnRuntime);
  CLIO_CO_AWAIT(FetchDurable());
  if (!scan_.ok_) {
    HLOG(kError, "single_fs: could not read the durable state on core pool "
         "{}", core_pool_);
    CLIO_CO_RETURN;
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpRecoverFetched);
  clio::run::u64 cursor = 0;
  if (!ns_view_.RecoverFrom(scan_.img_, &cursor)) {
    HLOG(kError, "single_fs: the checkpoint on core pool {} is malformed",
         core_pool_);
    CLIO_CO_RETURN;
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpRecoverRebuilt);
  next_chunk_ = scan_.next_chunk_;
  chunks_ = scan_.chunks_;
  // Durable: what the checkpoint and the chunks hold. Ring records (none
  // after a fresh segment) are not durable until they are journaled.
  clio::run::u64 durable = scan_.have_sb_ ? scan_.sb_.ckpt_seq_ : 0;
  for (const ChunkRef &c : chunks_) durable = std::max(durable, c.last_seq_);
  durable_seq_.store(std::min(durable, cursor));
  flushed_seq_ = durable_seq_.load();
  if (scan_.have_sb_) {
    // After a fallback the next superblock goes over the damaged copy (the
    // generation after the one recovered from), never over the good one.
    super_gen_ = scan_.sb_.gen_;
    ckpt_seq_ = scan_.sb_.ckpt_seq_;
    ckpt_parts_ = scan_.sb_.ckpt_parts_;
  }
  if (scan_.have_prev_) {
    prev_ckpt_seq_ = scan_.prev_sb_.ckpt_seq_;
    prev_ckpt_parts_ = scan_.prev_sb_.ckpt_parts_;
  }
  if (scan_.fell_back_ && scan_.broken_sb_.ckpt_seq_ != ckpt_seq_) {
    // The damaged checkpoint's remaining parts name nothing now.
    for (clio::run::u32 part = 0; part < scan_.broken_sb_.ckpt_parts_; ++part) {
      auto d = core_.AsyncDelBlob(
          ckpt_tag_, format::CkptPartName(scan_.broken_sb_.ckpt_seq_, part),
          clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(d);
    }
  }
  last_ckpt_ns_ = last_sync_ns_ = SteadyNs();
  // Files freed after the checkpoint may still hold their data: the chunks
  // are durable, so their frees are too. Unlinked files that no open handle
  // keeps (the rebuild reaped them) wait for the journal like any free.
  std::vector<std::pair<clio::run::u64, clio::run::u64>> freed;
  for (const std::string &chunk : scan_.img_.chunks_) {
    CollectFreedFiles(chunk, ckpt_seq_, &freed);
  }
  CLIO_CO_AWAIT(FreeFileData(IdsOf(freed), ns::detail::kNsCpFreeOne));
  ns::detail::NsCrashHit(ns::detail::kNsCpRecoverFreed);
  QueueOrphans();
  CLIO_CO_AWAIT(GcLeakedData());
  CLIO_CO_AWAIT(PruneDurableLeftovers());
  // Shrinks whose cleanup never finished: finish them now (logged, after
  // the cleanup is synced). Then every file's stale extent is marked
  // unknown: puts whose size reservation never reached the journal may lie
  // past any size, so the first growth of each file enumerates its pages.
  CLIO_CO_AWAIT(FinishTrims());
  ns_view_.MarkAllHwUnknown();
  ns::detail::NsCrashHit(ns::detail::kNsCpRecoverDone);
  HLOG(kInfo, "single_fs: recovered {} journal chunk(s), checkpoint seq {}, "
       "namespace seq {}", chunks_.size(), ckpt_seq_, cursor);
  *ok = true;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushJournal() {
  CLIO_TASK_BODY_BEGIN
  flushed_records_ = 0;
  std::string bytes;
  clio::run::u64 first = 0;
  clio::run::u64 last = 0;
  clio::run::u64 next_head = 0;
  const clio::run::u32 n =
      ns_view_.PeekRing(kChunkBytes, &bytes, &first, &last, &next_head);
  if (n == 0) CLIO_CO_RETURN;
  format::ChunkHeader h;
  h.chunk_no_ = next_chunk_;
  h.first_seq_ = first;
  h.last_seq_ = last;
  std::string blob;
  format::EncodeChunk(h, bytes, &blob);
  std::vector<std::pair<clio::run::u64, clio::run::u64>> freed;
  CollectFreedFiles(bytes, 0, &freed);
  ns::detail::NsCrashHit(ns::detail::kNsCpFlushChunkBefore);
  if (FlushDelayUs() > 0.0) {
    CLIO_CO_AWAIT(clio::run::yield(FlushDelayUs()));  // tests only
  }
  auto put = core_.AsyncPutBlob(journal_tag_, format::ChunkName(next_chunk_), 0,
                                blob.size(), blob.data(), -1.0f,
                                clio::cte::core::Context(), 0,
                                clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(put);
  if (put->GetReturnCode() != 0) {
    // The records stay in the ring: the next pass tries again.
    HLOG(kError, "single_fs: journal chunk {} not written (rc {})",
         next_chunk_, put->GetReturnCode());
    CLIO_CO_RETURN;
  }
  // A chunk that frees files: a crash here (put, not yet synced) must leave
  // the files' data in place, which FreeDurableData guarantees.
  ns::detail::NsCrashHit(ns::detail::kNsCpFlushChunkPut);
  if (!freed.empty()) ns::detail::NsCrashHit(ns::detail::kNsCpFlushPut);
  ns_view_.ConsumeRingTo(next_head);
  ns_view_.MarkApplied(last);
  ns::detail::NsCrashHit(ns::detail::kNsCpFlushConsumed);
  chunks_.push_back({next_chunk_, last});
  ++next_chunk_;
  flushed_seq_ = last;
  flushed_records_ = n;
  // The data of these files goes once this chunk is durable (FreeDurableData).
  for (const auto &p : freed) pending_frees_.push_back(p);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncJournal() {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 now = SteadyNs();
  const clio::run::u64 period_ns =
      static_cast<clio::run::u64>(config_.journal_sync_ms_) * 1000000ULL;
  const bool due = now - last_sync_ns_ >= period_ns;
  if (flushed_seq_ <= durable_seq_.load() || !(sync_requested_.load() || due)) {
    CLIO_CO_RETURN;
  }
  const clio::run::u64 target = flushed_seq_;
  sync_requested_.store(false);  // a Sync that arrives now asks again
  ns::detail::NsCrashHit(ns::detail::kNsCpSyncBefore);
  auto st = core_.AsyncSyncTag(journal_tag_, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(st);
  last_sync_ns_ = SteadyNs();
  if (st->GetReturnCode() != 0) {
    HLOG(kError, "single_fs: journal sync failed (rc {})",
         st->GetReturnCode());
    CLIO_CO_RETURN;
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpSyncDone);
  durable_seq_.store(std::max(durable_seq_.load(), target));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteCheckpoint() {
  CLIO_TASK_BODY_BEGIN
  // Retried no sooner than the period, even when this attempt fails.
  last_ckpt_ns_ = SteadyNs();
  // A dead writer holds the lock until the repair runs: checkpoint after it.
  if (ns_view_.DeadWriterPending()) CLIO_CO_RETURN;
  std::string blob;
  clio::run::u64 seq = 0;
  double pause_ms = 0.0;
  if (!ns_view_.SerializeCheckpoint(&blob, &seq, &pause_ms, kCkptWaitMs)) {
    HLOG(kWarning, "single_fs: no writer-lock window for a checkpoint; "
         "retried later");
    CLIO_CO_RETURN;
  }
  const clio::run::u32 parts = static_cast<clio::run::u32>(
      std::max<size_t>(1, (blob.size() + format::kCkptPartBytes - 1) /
                              format::kCkptPartBytes));
  for (clio::run::u32 part = 0; part < parts; ++part) {
    const size_t off = size_t(part) * format::kCkptPartBytes;
    const size_t len = std::min(format::kCkptPartBytes, blob.size() - off);
    auto put = core_.AsyncPutBlob(ckpt_tag_, format::CkptPartName(seq, part), 0,
                                  len, blob.data() + off, -1.0f,
                                  clio::cte::core::Context(), 0,
                                  clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(put);
    if (put->GetReturnCode() != 0) CLIO_CO_RETURN;
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptPartsPut);
  auto s1 = core_.AsyncSyncTag(ckpt_tag_, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(s1);
  if (s1->GetReturnCode() != 0) CLIO_CO_RETURN;
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptSynced);
  // The superblock names the new checkpoint and the first chunk it needs:
  // written to the slot the current one is not in, so a torn write leaves
  // the current superblock intact.
  format::SuperBlock sb;
  sb.gen_ = super_gen_ + 1;
  sb.ckpt_seq_ = seq;
  sb.ckpt_parts_ = parts;
  sb.ckpt_bytes_ = blob.size();
  sb.first_chunk_ = next_chunk_;
  for (const ChunkRef &c : chunks_) {
    if (c.last_seq_ > seq) {
      sb.first_chunk_ = c.no_;
      break;
    }
  }
  std::string sbytes;
  format::EncodeSuper(sb, &sbytes);
  auto sput = core_.AsyncPutBlob(ckpt_tag_, format::SuperName(sb.gen_ % 2), 0,
                                 sbytes.size(), sbytes.data(), -1.0f,
                                 clio::cte::core::Context(), 0,
                                 clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(sput);
  if (sput->GetReturnCode() != 0) CLIO_CO_RETURN;
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptSuperPut);
  auto s2 = core_.AsyncSyncTag(ckpt_tag_, clio::run::PoolQuery::Local());
  CLIO_CO_AWAIT(s2);
  if (s2->GetReturnCode() != 0) CLIO_CO_RETURN;
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptSuperSynced);
  // Current now: the records through seq are durable in the checkpoint.
  // The checkpoint before the one just replaced goes; the one just replaced
  // stays as the fallback (FetchDurable), with the journal after it.
  const clio::run::u64 old_seq = prev_ckpt_seq_;
  const clio::run::u32 old_parts = prev_ckpt_parts_;
  prev_ckpt_seq_ = ckpt_seq_;
  prev_ckpt_parts_ = ckpt_parts_;
  super_gen_ = sb.gen_;
  ckpt_seq_ = seq;
  ckpt_parts_ = parts;
  durable_seq_.store(std::max(durable_seq_.load(), seq));
  last_ckpt_ns_ = SteadyNs();
  HLOG(kInfo, "single_fs: checkpoint at seq {} ({} bytes, {} part(s)); the "
       "writer lock was held {} ms", seq, blob.size(), parts, pause_ms);
  if (old_seq != 0 && old_seq != seq) {
    for (clio::run::u32 part = 0; part < old_parts; ++part) {
      auto d = core_.AsyncDelBlob(ckpt_tag_, format::CkptPartName(old_seq, part),
                                  clio::run::PoolQuery::Local());
      CLIO_CO_AWAIT(d);
    }
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptOldDeleted);
  HLOG(kInfo, "single_fs: checkpoint {} names first chunk {}; journal "
       "chunks through seq {} go ({} chunk(s) held, front {} last seq {})",
       seq, sb.first_chunk_, prev_ckpt_seq_, chunks_.size(),
       chunks_.empty() ? 0 : chunks_.front().no_,
       chunks_.empty() ? 0 : chunks_.front().last_seq_);
  while (!chunks_.empty() && chunks_.front().last_seq_ <= prev_ckpt_seq_) {
    auto d = core_.AsyncDelBlob(journal_tag_,
                                format::ChunkName(chunks_.front().no_),
                                clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(d);
    chunks_.pop_front();
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpCkptChunksDeleted);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CheckpointIfDue() {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 pushed = ns_view_.PushedSeq();
  if (pushed <= ckpt_seq_) CLIO_CO_RETURN;
  const clio::run::u64 period_ns =
      static_cast<clio::run::u64>(config_.checkpoint_ms_) * 1000000ULL;
  const bool many = pushed - ckpt_seq_ >= config_.checkpoint_records_;
  const bool old = SteadyNs() - last_ckpt_ns_ >= period_ns;
  if (!many && !old) CLIO_CO_RETURN;
  CLIO_CO_AWAIT(WriteCheckpoint());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RepairIfDue() {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 now = SteadyNs();
  if (!ns_view_.DeadWriterPending()) {
    if (now - last_repair_ns_ >= kRepairPeriodNs) {
      last_repair_ns_ = now;
      const clio::run::u32 freed = ns_view_.RepairDead(nullptr);
      if (freed != 0) {
        HLOG(kInfo, "single_fs: freed {} namespace thread registration(s) of "
             "exited processes", freed);
      }
      // A dead holder's size lock was released: finish its shrink's trim.
      if (ns_view_.TakeReleasedSizeLocks()) CLIO_CO_AWAIT(FinishTrims());
    }
    CLIO_CO_RETURN;
  }
  // A client died holding the writer lock. The rebuild needs the durable
  // image, which is read before the lock is frozen (no waits under it).
  last_repair_ns_ = now;
  CLIO_CO_AWAIT(FetchDurable());
  if (!scan_.ok_) {
    HLOG(kError, "single_fs: a dead writer holds the namespace lock, and the "
         "durable state could not be read; repair retried");
    CLIO_CO_RETURN;
  }
  ns::detail::NsCrashHit(ns::detail::kNsCpRepairFetched);
  ns_view_.RepairDead(&scan_.img_);
  QueueOrphans();
  ns::detail::NsCrashHit(ns::detail::kNsCpRepairDone);
  HLOG(kWarning, "single_fs: a client died holding the writer lock; the "
       "namespace was rebuilt from the journal and the ring");
  CLIO_CO_AWAIT(FinishTrims());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Work this container has queued. The drain is periodic and the namespace is
 * served by clients directly, so nothing is ever queued here.
 * @return 0
 */
clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  config_ = task->GetParams();
  core_pool_ = config_.core_pool_id_;
  if (core_pool_.IsNull()) {
    HLOG(kError, "single_fs {}: core_pool_id is required (the CTE core pool "
         "that holds the journal and file data)", task->new_pool_id_);
    task->SetReturnCode(EINVAL);
    CLIO_CO_RETURN;
  }
  core_ = clio::cte::core::Client(core_pool_);
  client_.Init(task->new_pool_id_);
  pool_u64_ = task->new_pool_id_.ToU64();
  if (!FormatSegment(task->new_pool_id_)) {
    task->SetReturnCode(EIO);
    CLIO_CO_RETURN;
  }
  bool ok = false;
  CLIO_CO_AWAIT(EnsureTags(&ok));
  if (ok) CLIO_CO_AWAIT(Recover(&ok));
  if (!ok || !PublishLocator(task->new_pool_id_)) {
    task->SetReturnCode(EIO);
    CLIO_CO_RETURN;
  }
  // Periodic (100 us): the drain. A periodic task never completes, so the
  // future is dropped.
  client_.AsyncDrain(kDrainPeriodUs);
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(
    clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // No new drain or namespace op enters the segment; the ones inside it
  // (a drain suspended on a journal put) finish first: unmapping under them
  // would have them resume into unmapped memory.
  stopping_.store(true);
  while (view_users_.load() > 0) {
    CLIO_CO_AWAIT(clio::run::yield(kStopPollUs));
  }
  if (ns_view_.Ready()) {
    // What the ring still holds is journaled and synced: a destroy loses
    // nothing a client was told is applied.
    do {
      CLIO_CO_AWAIT(FlushJournal());
    } while (flushed_records_ > 0);
    sync_requested_.store(true);
    CLIO_CO_AWAIT(SyncJournal());
  }
  ns_view_.Detach();  // the owner destroys the segment
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(
    clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Drain(clio::run::shared_ptr<DrainTask> &task) {
  CLIO_TASK_BODY_BEGIN
  ViewUse use(&view_users_);
  if (!stopping_.load() && ns_view_.Ready()) {
    CLIO_CO_AWAIT(RepairIfDue());
    CLIO_CO_AWAIT(FlushJournal());
    CLIO_CO_AWAIT(SyncJournal());
    CLIO_CO_AWAIT(CheckpointIfDue());
    CLIO_CO_AWAIT(FreeDurableData());
  }
  task->popped_ = flushed_records_;
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Sync(clio::run::shared_ptr<SyncTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (!ns_view_.Ready()) {
    task->return_code_ = EIO;
    CLIO_CO_RETURN;
  }
  const auto t0 = std::chrono::steady_clock::now();
  while (durable_seq_.load() < task->seq_) {
    const double waited_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
    if (waited_ms >= task->timeout_ms_) {
      task->return_code_ = ETIMEDOUT;
      CLIO_CO_RETURN;
    }
    if (stopping_.load() && !ns_view_.Ready()) {
      task->return_code_ = EIO;  // destroyed before the seq was durable
      CLIO_CO_RETURN;
    }
    sync_requested_.store(true);  // the drain makes the journal durable
    CLIO_CO_AWAIT(clio::run::yield(kSyncPollUs));
  }
  task->applied_ = durable_seq_.load();
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

int Runtime::RunNsOp(NsOpTask *t) {
  const std::string name = t->name_.str();
  ns::Attr a;
  bool created = false;
  int rc = 0;
  switch (t->op_) {
    case kNsEntryGet: {
      clio::run::u32 type = 0;
      rc = ns_view_.EntryGet(t->parent_, name, &t->child_, &type);
      t->type_ = type;
      break;
    }
    case kNsCreateAt:
      rc = ns_view_.CreateAt(t->parent_, name, t->type_, t->mode_, t->uid_,
                             t->gid_, t->excl_ != 0, t->now_, &a, &created);
      t->attr_ = a;
      t->created_ = created ? 1 : 0;
      break;
    case kNsUnlinkAt:
      rc = ns_view_.UnlinkAt(t->parent_, name, t->now_, &t->child_);
      break;
    case kNsEntryList: {
      std::vector<ns::DirEnt> ents;
      rc = ns_view_.EntryList(t->parent_, &ents);
      if (rc == 0) t->list_ = EncodeDirEnts(ents);
      break;
    }
    case kNsStat:
      rc = ns_view_.StatId(t->id_, &a) ? 0 : ENOENT;
      t->attr_ = a;
      break;
    case kNsChmod:
      rc = ns_view_.ChmodId(t->id_, t->mode_, t->now_);
      break;
    case kNsChown:
      rc = ns_view_.ChownId(t->id_, t->uid_, t->gid_, t->now_);
      break;
    case kNsUtimens:
      rc = ns_view_.UtimensId(t->id_, t->atime_, t->mtime_, t->now_);
      break;
    case kNsRecPut:
      rc = ns_view_.RecPut(t->id_, t->data_.str());
      break;
    case kNsRecGet: {
      std::string rec;
      rc = ns_view_.RecGet(t->id_, &rec);
      if (rc == 0) t->list_ = clio::run::priv::string(CLIO_PRIV_ALLOC, rec);
      break;
    }
    case kNsRecDel:
      rc = ns_view_.RecDel(t->id_);
      break;
    default:
      rc = EINVAL;
  }
  return rc;
}

clio::run::TaskResume Runtime::NsOp(clio::run::shared_ptr<NsOpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->SetReturnCode(0);
  ViewUse use(&view_users_);
  for (;;) {
    // Checked every pass: a full log is only drained while not stopping.
    if (stopping_.load() || !ns_view_.Ready()) {
      task->err_ = ESHUTDOWN;
      break;
    }
    // A full op log is drained by this runtime's own Drain: never wait for
    // it on this worker. A mutation that finds no room runs nothing; yield
    // and retry.
    ns::View::NoWait() = true;
    ns::View::NoRoom() = false;
    const int rc = RunNsOp(task.get());
    const bool no_room = ns::View::NoRoom();
    ns::View::NoWait() = false;
    if (!no_room) {
      task->err_ = static_cast<clio::run::u32>(rc);
      break;
    }
    CLIO_CO_AWAIT(clio::run::yield(kNsOpRetryUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::single_fs

// Define ChiMod entry points (alloc/new/name/destroy) so the runtime's module
// manager can dlopen and instantiate this chimod.
CLIO_TASK_CC(clio::cte::single_fs::Runtime)
