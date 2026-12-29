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
 * @file data_path.cc
 * shm_hashfs DataPath: hash_fs file data through the shm write-through cache
 * in the client process (see data_path.h).
 */

#include <clio_cte/shm_hashfs/data_path.h>

#include <clio_cte/core/blob_placement.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace clio::cte::shm_hashfs {

namespace hfs = clio::cte::hash_fs;
namespace core = clio::cte::core;

bool DataPath::Bind(hfs::Client *cfs) {
  cfs_ = cfs;
  // A read the segment misses goes to the hash_fs Read task (the page
  // owners directly) unless this process buffered writes of the file.
  // CLIO_SHM_HASHFS_READ_FILL=1 fills whole pages into this node's segment
  // instead (faster large sequential reads, much slower small strided ones:
  // ior-easy read 5.6 vs 4.6 GiB/s, ior-hard read 0.54 vs 1.5 GiB/s).
  const char *e = std::getenv("CLIO_SHM_HASHFS_READ_FILL");
  fill_reads_ = e != nullptr && e[0] == '1';
  auto *ipc = CLIO_CPU_IPC;
  me_ = static_cast<u32>(ipc->GetNodeId());
  nodes_ = static_cast<u32>(ipc->GetNumHosts());
  return cfs_ != nullptr && cfs_->Cte()->HasCache();
}

clio::run::PoolQuery DataPath::CacheQuery(const core::TagId &tag,
                                          const std::string &page) {
  if (nodes_ <= 1 || !cfs_->Cte()->CacheAsksHome(me_) ||
      core::BlobHash(tag, page) % nodes_ != me_) {
    return clio::run::PoolQuery::Local();
  }
  return clio::run::PoolQuery::DirectId(
      static_cast<clio::run::ContainerId>(me_));
}

clio::run::PoolQuery DataPath::ReadQuery(const core::TagId &tag,
                                         const std::string &page) {
  if (nodes_ <= 1) return clio::run::PoolQuery::Local();
  return clio::run::PoolQuery::DirectId(static_cast<clio::run::ContainerId>(
      core::BlobHash(tag, page) % nodes_));
}

void DataPath::NoteWritten(u64 id, u64 end) {
  std::lock_guard<std::mutex> g(mu_);
  auto ins = pending_.try_emplace(id);
  Pending &p = ins.first->second;
  if (ins.second) {
    auto k = known_gen_.find(id);
    p.fence = k == known_gen_.end() ? 0 : k->second;
  }
  p.end = std::max(p.end, end);
  p.mtime = core::GetWallTimeNs();
  ++p.gen;
}

int DataPath::Write(u64 id, u64 off, const char *data, size_t size, u64 *n) {
  *n = 0;
  if (size == 0) return 0;
  const core::TagId tag = hfs::FsUnpack(id);
  auto *cte = cfs_->Cte();
  int rc = 0;
  u64 done = 0;
  u64 cur = off;
  while (done < size) {
    const u64 page_off = cur % hfs::kFsPageSize;
    const u64 len = std::min<u64>(hfs::kFsPageSize - page_off, size - done);
    // No score and no context: the put may take the cache segment (a copy,
    // no task). A refusal falls back to a put task on this node's cache
    // container, which orders it against what the segment buffers.
    const u32 prc = cte->PutBlob(tag, hfs::PageName(cur), page_off, len,
                                 data + done, -1.0f, nullptr, 0u,
                                 CacheQuery(tag, hfs::PageName(cur)));
    if (prc == core::kDataAwayRc || core::IsBlobOwnerAwayRc(prc)) {
      // kDataAwayRc: the page's owner can't tell whether the page exists;
      // hash_fs asks the file's home whether this write needs it. Otherwise
      // the owner was lost with the put in flight or is still starting:
      // hash_fs sends the same bytes again until a live owner takes them.
      rc = WriteViaTask(id, cur, len, data + done);
      if (rc != 0) break;
      done += len;
      cur += len;
      continue;
    }
    if (prc != 0) {
      rc = core::PutRcIsNoSpace(prc) ? ENOSPC : EIO;
      HLOG_EVERY_N(kWarning, 32, "shm_hashfs: writing {} bytes at {} of tag "
                   "{}.{} fails (put rc {})", len, cur, tag.major_, tag.minor_,
                   prc);
      break;
    }
    done += len;
    cur += len;
  }
  if (done != 0) {
    NoteWritten(id, off + done);
    hfs::Client::UnlandedNote(tag, off / hfs::kFsPageSize,
                              (off + done - 1) / hfs::kFsPageSize);
  }
  *n = done;
  // A partial write reports what landed in the segment; the next call
  // reports the error.
  return done != 0 ? 0 : rc;
}

int DataPath::WriteDirect(u64 id, u64 off, const char *data, size_t size,
                          u64 *n) {
  *n = 0;
  if (size == 0) return 0;
  const int rc = WriteViaTask(id, off, size, data);
  if (rc == 0) *n = size;
  return rc;
}

int DataPath::Read(u64 id, u64 off, size_t size, char *dst) {
  std::memset(dst, 0, size);
  const core::TagId tag = hfs::FsUnpack(id);
  auto *cte = cfs_->Cte();
  u64 done = 0;
  u64 cur = off;
  while (done < size) {
    const u64 page_off = cur % hfs::kFsPageSize;
    const u64 len = std::min<u64>(hfs::kFsPageSize - page_off, size - done);
    const std::string name = hfs::PageName(cur);
    if (!fill_reads_) {
      if (cte->TryGetCached(tag, name, page_off, len, dst + done)) {
        done += len;
        cur += len;
        continue;
      }
      if (!HasPending(id)) {
        // Not in the segment and nothing of ours is buffered for the file:
        // the hash_fs Read task fetches the rest from the page owners
        // directly (no page-sized fill into this node's segment).
        return ReadViaTask(id, cur, size - done, dst + done);
      }
      if (cte->CachedPending(tag, name) != 0) {
        // This page holds bytes of ours that must land first, next to bytes
        // the segment does not have: Read publishes, then asks the owners.
        return ReadViaTask(id, cur, size - done, dst + done);
      }
    }
    // Asked of the page's home, whose segment may hold a write that has been
    // acknowledged to another node and not landed yet (#1815).
    const u32 grc = cte->GetBlob(
        tag, name, page_off, len, dst + done, 0u, nullptr,
        fill_reads_ ? CacheQuery(tag, name) : ReadQuery(tag, name));
    if (grc == 1) {
      // A hole. A remote miss may still have copied its unfilled transfer
      // buffer (issue #1448): zero it again.
      std::memset(dst + done, 0, len);
    } else if (grc != 0) {
      // The cache's chain could not reach the page (its owner's node is
      // down: the cache routes to the owner, not its stand-in). The hash_fs
      // Read task routes to the live stand-in.
      const int rrc = ReadViaTask(id, cur, size - done, dst + done);
      return rrc;
    }
    done += len;
    cur += len;
  }
  return 0;
}

int DataPath::WriteViaTask(u64 id, u64 off, size_t size, const char *data) {
  const int prc = Publish(id);  // the home must know the size written here
  if (prc != 0) return std::abs(prc);
  auto *ipc = CLIO_CPU_IPC;
  ctp::ipc::FullPtr<char> buf = ipc->AcquireScratchBuffer(size);
  if (buf.IsNull()) return ENOMEM;
  std::memcpy(buf.ptr_, data, size);
  auto t = cfs_->AsyncWrite(0, off, size, ctp::ipc::ShmPtr<>(buf.shm_), id);
  const bool done = t.Wait();
  const u32 rc = t->GetReturnCode();
  const u64 put = t->bytes_written_;
  ipc->ReleaseScratchBuffer(buf, done);
  if (rc != 0) return rc == ENOSPC || rc == EHOSTDOWN ? rc : EIO;
  return done && put == size ? 0 : EIO;
}

int DataPath::ReadViaTask(u64 id, u64 off, size_t size, char *dst) {
  // The task reads up to the size the home knows: publish ours first (it
  // also lands the pages this process buffered).
  const int prc = Publish(id);
  if (prc != 0) return std::abs(prc);
  auto *ipc = CLIO_CPU_IPC;
  ctp::ipc::FullPtr<char> buf = ipc->AcquireScratchBuffer(size);
  if (buf.IsNull()) return ENOMEM;
  auto t = cfs_->AsyncRead(0, off, size, ctp::ipc::ShmPtr<>(buf.shm_), id);
  const bool done = t.Wait();
  const u32 rc = t->GetReturnCode();
  const u64 got = std::min<u64>(t->bytes_read_, size);
  std::memset(dst, 0, size);
  if (rc == 0) std::memcpy(dst, buf.ptr_, got);
  ipc->ReleaseScratchBuffer(buf, done);
  if (rc == 0) return 0;
#ifdef ESTALE
  if (rc == ESTALE) return ESTALE;  // the file was deleted (#1795)
#endif
  return rc == EHOSTDOWN ? EHOSTDOWN : EIO;
}

DataPath::~DataPath() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  retry_cv_.notify_all();
  if (retry_thread_.joinable()) retry_thread_.join();
}

int DataPath::Publish(u64 id) {
  const int rc = PublishOnce(id);
  if (rc != 0) RetryLater(id);
  return rc;
}

void DataPath::RetryLater(u64 id) {
  std::lock_guard<std::mutex> g(mu_);
  if (stop_ || pending_.count(id) == 0) return;
  if (!retry_.insert(id).second) return;
  HLOG(kWarning, "shm_hashfs: publishing the size of file {} failed; "
       "retrying until it succeeds", id);
  if (!retry_thread_.joinable()) {
    retry_thread_ = std::thread([this] { RetryLoop(); });
  }
  retry_cv_.notify_all();
}

void DataPath::RetryLoop() {
  std::unique_lock<std::mutex> lk(mu_);
  while (!stop_) {
    if (retry_.empty()) {
      retry_cv_.wait(lk);
      continue;
    }
    retry_cv_.wait_for(lk, std::chrono::milliseconds(kRetryPeriodMs),
                       [this] { return stop_; });
    const std::vector<u64> ids(retry_.begin(), retry_.end());
    for (u64 id : ids) {
      if (stop_) break;
      lk.unlock();
      const int rc = PublishOnce(id);
      lk.lock();
      if (rc == 0) retry_.erase(id);
    }
  }
}

int DataPath::PublishOnce(u64 id) {
  Pending p;
  bool have = false;
  u64 ticket = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ticket = next_ticket_++;
    auto it = pending_.find(id);
    if (it != pending_.end()) {
      p = it->second;
      have = true;
      publishing_[id].insert(ticket);
    }
  }
  u32 arc = 0;
  bool sent = false;
  bool recorded = false;
  u64 shrink_gen = 0;
  if (have) {
    const core::TagId tag = hfs::FsUnpack(id);
    // Pages first: the size never reaches the home ahead of its bytes.
    if (cfs_->WaitPagesLanded(tag) != 0) {
      arc = EIO;
    } else {
      // Fenced: a truncate another node made after the generation these
      // writes started under caps the raise at the pages that survived it.
      auto a = cfs_->AsyncAdvanceSize(id, p.end, p.mtime, p.fence);
      a.Wait();
      arc = a->GetReturnCode();
      shrink_gen = a->shrink_gen_;
      sent = true;
      // Not recorded: it stays pending, or the next fsync finds nothing to
      // publish and reports success for a size nobody has (#1690).
      recorded = arc == 0 || arc == ENOENT;
    }
  }
  std::unique_lock<std::mutex> g(mu_);
  if (have) {
    auto it = pending_.find(id);
    if (recorded && it != pending_.end() && it->second.gen == p.gen) {
      pending_.erase(it);
    }
    if (arc == 0 && shrink_gen != 0) {
      if (known_gen_.size() >= kMaxKnownGens) known_gen_.clear();
      known_gen_[id] = shrink_gen;
    } else if (arc == 0) {
      known_gen_.erase(id);
    }
    auto pit = publishing_.find(id);
    if (pit != publishing_.end()) {
      pit->second.erase(ticket);
      if (pit->second.empty()) publishing_.erase(pit);
    }
    published_cv_.notify_all();
  }
  // Every publish that took a ticket by now may have copied this file's old
  // end -- also when nothing was pending here, which is exactly the case
  // where another thread took it -- and may still be carrying it to the
  // home: a truncate made after this returns must land after each of them.
  // Publishes that start later find the end already sent (or a newer one
  // written since), so they are not waited for and cannot starve this one.
  const u64 fence = next_ticket_;
  published_cv_.wait(g, [&] {
    auto pit = publishing_.find(id);
    return pit == publishing_.end() || *pit->second.begin() >= fence;
  });
  if (!have || arc == 0 || arc == ENOENT) return 0;  // ENOENT: file is gone
  const int err = arc == ENOSPC ? ENOSPC : EIO;
  return sent ? -err : err;
}

bool DataPath::HasPending(u64 id) {
  std::lock_guard<std::mutex> g(mu_);
  return pending_.count(id) != 0;
}

void DataPath::Adjust(u64 id, u64 *size, u64 *mtime_ns) {
  std::lock_guard<std::mutex> g(mu_);
  auto it = pending_.find(id);
  if (it == pending_.end()) return;
  *size = std::max(*size, it->second.end);
  *mtime_ns = std::max(*mtime_ns, it->second.mtime);
}

void DataPath::Truncated(u64 id) {
  std::lock_guard<std::mutex> g(mu_);
  pending_.erase(id);
}

}  // namespace clio::cte::shm_hashfs
