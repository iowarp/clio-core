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
 * @file fs_data.cc
 * File data of single_fs: 1 MiB page blobs "<ino>.<page>" in the
 * filesystem's one data tag (no tag to create per file). The
 * size protocol is the tested one of single_fs v1 (single.md 4.3, 7.4):
 * an extending write reserves the size under the file's size lock before
 * any byte is put, after cleaning (durably) any stale bytes past the size;
 * a failed write lowers the size back only if no one moved it; a write that
 * raced a shrink widens the stale-extent bound. Every file this runs on is
 * referenced (by the kernel or a handle), so its cache entry is pinned.
 */

#include <algorithm>
#include <cerrno>

#include <clio_ctp/util/logging.h>

#include "fs_internal.h"

namespace clio::cte::single_fs {

std::mutex *Fs::SizeMutex(u64 ino, int *rc) {
  std::lock_guard<NsMutex> g(mu_);
  InodeEnt *e = InodeLocked(ino, rc);
  if (e == nullptr) return nullptr;
  if (e->rec.attr.type != kTypeFile) {
    *rc = e->rec.attr.type == kTypeDir ? EISDIR : EINVAL;
    return nullptr;
  }
  return &e->size_mu;
}

int Fs::StoredPagesEnd(u64 ino, u64 *end) {
  std::lock_guard<std::mutex> g(px_mu_);
  if (!px_built_) {
    const int rc = store_.ListPageEnds(&px_ends_);
    if (rc != 0) return rc;
    px_built_ = true;
  }
  auto it = px_ends_.find(ino);
  *end = it == px_ends_.end() ? 0 : it->second;
  return 0;
}

int Fs::CleanStale(u64 ino, u64 from, u64 hw, u64 known_end) {
  const u64 first = (from + kPageSize - 1) / kPageSize;
  u64 last = 0;
  if (hw == kHwUnknown) {
    // Stray pages of a crashed run lie anywhere past the size: the scan
    // finds them; pages this mount put lie below known_end.
    const int rc = StoredPagesEnd(ino, &last);
    if (rc != 0) return rc;
    last = std::max(last, (known_end + kPageSize - 1) / kPageSize);
  } else {
    last = (hw + kPageSize - 1) / kPageSize;
  }
  if (last > first) {
    const int rc = store_.DeletePages(ino, first, last);
    if (rc != 0) return rc;
  }
  if (from % kPageSize != 0) {
    return store_.ZeroPageTail(ino, from / kPageSize, from % kPageSize);
  }
  return 0;
}

void Fs::NoteRuntime() {
  if (Store::Generation() == data_generation_.load()) return;
  size_t files = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    const u64 generation = Store::Generation();
    if (generation == data_generation_.load()) return;
    const u64 synced = data_synced_.load();
    for (auto &[ino, e] : inodes_) {
      (void)ino;
      if (e->rec.attr.type != kTypeFile || e->data_seq <= synced) continue;
      e->lost_seq++;
      e->lost_reported = false;
      files++;
    }
    data_generation_.store(generation);
  }
  HLOG(kWarning, "single_fs {}: the runtime was restarted; unsynced data of {} "
       "file(s) may be lost, their next fsync or close fails", opt_.name,
       files);
}

int Fs::TakeLostLocked(InodeEnt *e, u64 *seen) {
  if (seen == nullptr ? e->lost_seq == 0 || e->lost_reported
                      : *seen >= e->lost_seq) {
    return 0;
  }
  if (seen != nullptr) *seen = e->lost_seq;
  e->lost_reported = true;
  return EIO;
}

int Fs::TakeErrorLocked(InodeEnt *e, int rc, u64 *seen) {
  if (e == nullptr) return rc;
  if (e->data_err != 0) {
    rc = e->data_err;
    e->data_err = 0;
  }
  // Taken last, so that another error does not use it up.
  return rc != 0 ? rc : TakeLostLocked(e, seen);
}

u64 Fs::SampleLost(u64 ino) {
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr || e->lost_seq == 0) return 0;
  return e->lost_reported ? e->lost_seq : e->lost_seq - 1;
}

int Fs::SyncAllData(u64 need, bool force) {
  std::lock_guard<std::mutex> g(sync_mu_);
  if (!force && need <= data_synced_.load()) return 0;  // a later sync did
  u64 start = 0;
  int rc = 0;
  for (bool retried = false;;) {
    const u64 generation = Store::Generation();
    start = data_ops_.load();
    rc = store_.SyncData();
    // Before data_synced_ moves: what a lost runtime held stays unsynced.
    NoteRuntime();
    if (rc == ENOSPC && !retried) {
      // The space of files deleted just now may not be free yet.
      retried = true;
      store_.SetFull();
      if (MakeRoom()) continue;
    }
    // Replaced under the sync: what was put since may not be covered.
    if (rc != 0 || Store::Generation() == generation) break;
  }
  if (rc == 0) {
    if (start > data_synced_.load()) data_synced_.store(start);
    return 0;
  }
  std::lock_guard<NsMutex> lk(mu_);
  AttributeDataErrorLocked(rc);
  return rc;
}

void Fs::AttributeDataErrorLocked(int rc) {
  const u64 synced = data_synced_.load();
  for (auto &[ino, e] : inodes_) {
    (void)ino;
    if (e->rec.attr.type == kTypeFile && e->data_seq > synced &&
        e->data_err == 0) {
      e->data_err = rc;
    }
  }
}

int Fs::MarkTrimmed(u64 ino, u64 size) {
  std::lock_guard<NsMutex> g(mu_);
  Rec r;
  r.type = kRecTrim;
  r.ino = ino;
  r.value = size;
  return LogApplyLocked(&r);
}

int Fs::TrimHeld(u64 ino, u64 size, u64 hw, u64 known_end) {
  u64 seq = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    seq = e->rec.seq;
  }
  int rc = WaitDurable(seq);
  while (rc == 0) {
    const u64 generation = Store::Generation();
    rc = CleanStale(ino, size, hw, known_end);
    if (rc == 0) rc = SyncAllData(data_ops_.fetch_add(1) + 1, false);
    // A runtime replaced in between may have lost the deletes: again.
    if (Store::Generation() == generation) break;
  }
  if (rc == 0) rc = MarkTrimmed(ino, size);
  return rc;
}

int Fs::ReserveHeld(u64 ino, u64 end, u64 *old_size, bool *reserved) {
  *reserved = false;
  u64 size = 0;
  u64 hw = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    size = e->rec.attr.size;
    hw = e->rec.hw;
  }
  *old_size = size;
  if (end <= size) return 0;
  if (hw == kHwUnknown || hw > size) {
    // Stale bytes may lie past the size: clean and sync them before the
    // growth is logged, so a size never covers them (single.md I4).
    const int rc = TrimHeld(ino, size, hw, size);
    if (rc != 0) return rc;
  }
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  Rec r;
  r.type = kRecSize;
  r.ino = ino;
  r.attr.size = end;
  r.attr.mtime = r.attr.ctime = NowNs();
  rc = LogApplyLocked(&r, /*growth=*/true);
  if (rc == 0) *reserved = true;
  return rc;
}

void Fs::LowerHeld(u64 ino, u64 expect, u64 to) {
  u64 hw = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr || e->rec.attr.size != expect || to >= expect) return;
    Rec r;
    r.type = kRecSize;
    r.ino = ino;
    r.attr.size = to;
    r.attr.mtime = e->rec.attr.mtime;
    r.attr.ctime = NowNs();
    if (LogApplyLocked(&r) != 0) return;
    hw = e->rec.hw;  // stays above the size: the stray bytes are a trim
  }
  (void)TrimHeld(ino, to, hw, expect);  // failed: still a pending trim
}

namespace {
/** @return the space `bytes` of a page occupy on the device */
u64 DeviceBytes(u64 bytes) {
  constexpr u64 kUnit = 4096;
  return (bytes + kUnit - 1) / kUnit * kUnit;
}

/**
 * New space a put of one page needs. A hole filled in a file from before the
 * mount is not seen: it counts as an overwrite.
 * @param page the page
 * @param end where the put ends in it
 * @param size the file's size before the write
 * @param fresh whether nothing of the page is stored yet
 * @return bytes
 */
u64 NewSpace(u64 page, u64 end, u64 size, bool fresh) {
  const u64 start = page * kPageSize;
  const u64 had = size > start ? std::min(size - start, kPageSize) : 0;
  if (fresh) return DeviceBytes(end);
  return DeviceBytes(std::max(end, had)) - DeviceBytes(had);
}
}  // namespace

std::int64_t Fs::WriteImpl(u64 ino, u64 off, const char *buf, size_t n,
                           bool have_lock) {
  int rc = 0;
  std::mutex *size_mu = SizeMutex(ino, &rc);
  if (size_mu == nullptr) return -rc;
  if (n == 0) return 0;
  const u64 end = off + n;
  u64 size = 0;
  u32 shrinks = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return -rc;
    size = e->rec.attr.size;
    shrinks = e->shrinks;  // read with the size (single.md 7.4)
  }
  bool reserved = false;
  u64 old_size = size;
  if (end > size) {
    if (!have_lock) size_mu->lock();
    rc = ReserveHeld(ino, end, &old_size, &reserved);
    if (!have_lock) size_mu->unlock();
    if (rc != 0) return -rc;
  }
  std::vector<u64> fresh;  // pages this write puts first (#1550)
  {
    std::unique_lock<NsMutex> g(mu_);
    ClaimFreshPages(&g, ino, off, n, &fresh);
  }
  const u64 generation = Store::Generation();
  size_t done = 0;
  while (done < n && rc == 0) {
    const u64 cur = off + done;
    const u64 po = cur % kPageSize;
    const size_t len = std::min<size_t>(kPageSize - po, n - done);
    const u64 page = cur / kPageSize;
    const bool is_new = std::binary_search(fresh.begin(), fresh.end(), page);
    const u32 flags = is_new ? clio::cte::core::kCtePutNewBlob : 0u;
    const u64 space =
        have_lock ? 0 : NewSpace(page, po + len, old_size, is_new);
    data_putting_.fetch_add(space);  // before it is admitted: see CountRoom
    rc = AdmitData(space);
    if (rc != 0) {
      data_putting_.fetch_sub(space);
      break;
    }
    data_written_.fetch_add(len, std::memory_order_relaxed);
    rc = store_.PutPage(ino, page, po, len, buf + done, flags);
    if (rc == ENOSPC && !have_lock) {
      store_.SetFull();
      if (MakeRoom()) {
        rc = store_.PutPage(ino, page, po, len, buf + done, flags);
      }
    }
    data_putting_.fetch_sub(space);
    if (rc == 0) done += len;
  }
  // Before LowerHeld: an appender holding the size lock may be waiting.
  ReleaseFreshPages(ino, &fresh);
  // The puts returned: a data sync that starts from here covers them.
  const u64 data_seq = done > 0 ? data_ops_.fetch_add(1) + 1 : 0;
  if (reserved && done < n) {
    if (!have_lock) size_mu->lock();
    LowerHeld(ino, end, done == 0 ? old_size : off + done);
    if (!have_lock) size_mu->unlock();
  }
  std::lock_guard<NsMutex> g(mu_);
  // Its own code: rc still holds why a put failed (ENOSPC on a full store),
  // which a failed write must report -- this lookup used to overwrite it
  // with 0, and the write then failed EIO (#1447).
  int lrc = 0;
  InodeEnt *e = InodeLocked(ino, &lrc);
  if (e != nullptr && done < n && rc != 0 && e->data_err == 0) {
    // With the kernel's writeback cache this write was acknowledged to the
    // program long ago: keep the failure until an fsync or close reports it
    // (#1447) -- once, as Linux reports a writeback error.
    e->data_err = rc;
  }
  if (e != nullptr && done > 0) {
    e->data_seq = std::max(e->data_seq, data_seq);
    if (Store::Generation() != generation) {
      // The runtime was replaced while the pages were put. NoteRuntime may
      // have run before they were counted above, so say it here.
      e->lost_seq++;
      e->lost_reported = false;
    }
    if (!reserved) {
      Rec r;  // mtime only: never moves the size
      r.type = kRecSize;
      r.ino = ino;
      r.attr.size = e->rec.attr.size;
      r.attr.mtime = r.attr.ctime = NowNs();
      (void)LogApplyLocked(&r);
    }
    // A shrink ran while the puts were in flight: its cleanup may have come
    // before a put landed. Widen the bound so the next growth cleans it.
    if (e->shrinks != shrinks && e->rec.hw != kHwUnknown) {
      e->rec.hw = std::max(e->rec.hw, off + done);
      MarkDirtyLocked(e);
    }
  }
  if (done == 0) return -(rc == 0 ? EIO : rc);
  return static_cast<std::int64_t>(done);
}

void Fs::ClaimFreshPages(std::unique_lock<NsMutex> *g, u64 ino, u64 off,
                         size_t n, std::vector<u64> *fresh) {
  const u64 first = off / kPageSize;
  const u64 last = (off + n - 1) / kPageSize;
  auto busy = [&] {
    for (u64 p = first; p <= last; ++p) {
      if (fresh_inflight_.count({ino, p}) != 0) return true;
    }
    return false;
  };
  fresh_cv_.wait(*g, [&] { return !busy(); });
  written_.Mark(ino, off, n, next_ino_, fresh);
  for (const u64 p : *fresh) fresh_inflight_.insert({ino, p});
}

void Fs::ReleaseFreshPages(u64 ino, std::vector<u64> *fresh) {
  if (fresh->empty()) return;
  {
    std::lock_guard<NsMutex> g(mu_);
    for (u64 p : *fresh) fresh_inflight_.erase({ino, p});
  }
  fresh->clear();
  fresh_cv_.notify_all();
}

std::int64_t Fs::Write(u64 ino, u64 off, const char *buf, size_t n) {
  return WriteImpl(ino, off, buf, n, /*have_lock=*/false);
}

std::int64_t Fs::Append(u64 ino, const char *buf, size_t n) {
  int rc = 0;
  std::mutex *size_mu = SizeMutex(ino, &rc);
  if (size_mu == nullptr) return -rc;
  u64 size = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return -rc;
    size = e->rec.attr.size;
  }
  // Before the size lock, which making room must not wait under. Another
  // append may move the end meanwhile; what is needed stays about the same.
  const u64 space = DeviceBytes(size + n) - DeviceBytes(size);
  data_putting_.fetch_add(space);
  // Taken off again on every way out, after the puts.
  const std::unique_ptr<std::atomic<u64>, std::function<void(std::atomic<u64> *)>>
      putting(&data_putting_, [space](std::atomic<u64> *p) { *p -= space; });
  rc = AdmitData(space);
  if (rc != 0) return -rc;
  std::lock_guard<std::mutex> sl(*size_mu);  // appends on this file serialize
  {
    std::lock_guard<NsMutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return -rc;
    size = e->rec.attr.size;
  }
  return WriteImpl(ino, size, buf, n, /*have_lock=*/true);
}

int Fs::Allocate(u64 ino, u64 end) {
  int rc = 0;
  std::mutex *size_mu = SizeMutex(ino, &rc);
  if (size_mu == nullptr) return rc;
  std::lock_guard<std::mutex> sl(*size_mu);
  u64 old_size = 0;
  bool reserved = false;
  return ReserveHeld(ino, end, &old_size, &reserved);
}

int Fs::TruncateFile(u64 ino, u64 size) {
  int rc = 0;
  std::mutex *size_mu = SizeMutex(ino, &rc);
  if (size_mu == nullptr) return rc;
  std::lock_guard<std::mutex> sl(*size_mu);
  u64 cur = 0;
  u64 hw = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    cur = e->rec.attr.size;
    hw = e->rec.hw;
  }
  if (size >= cur) {
    u64 old_size = 0;
    bool reserved = false;
    rc = ReserveHeld(ino, size, &old_size, &reserved);
    if (rc != 0 || reserved || size == cur) return rc;
  }
  u64 seq = 0;
  Rec undo;
  undo.type = kRecSize;
  undo.ino = ino;
  {
    // A shrink is logged first (hw stays above the size: a pending trim),
    // then TrimHeld removes the bytes past it.
    std::lock_guard<NsMutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    Rec r;
    r.type = kRecSize;
    r.ino = ino;
    r.attr.size = size;
    r.attr.mtime = r.attr.ctime = NowNs();
    undo.attr.size = cur;
    undo.attr.mtime = e->rec.attr.mtime;
    undo.attr.ctime = e->rec.attr.ctime;
    rc = LogApplyLocked(&r);
    if (rc != 0) return rc;
    seq = r.seq;
    hw = e->rec.hw == kHwUnknown ? kHwUnknown : std::max(e->rec.hw, cur);
  }
  {
    std::lock_guard<std::mutex> jg(jmu_);
    rc = flushed_seq_.load() >= seq ? 0 : FlushJournal(true);
    if (rc != 0) {
      // Not stored, and nothing is cut yet: the file stays as it was. The
      // truncate's record is back in the journal's buffer. The undo joins it
      // before jmu_ lets anyone commit, so the next chunk holds both.
      std::lock_guard<NsMutex> g(mu_);
      (void)LogApplyLocked(&undo);
      return rc;
    }
  }
  const int trc = TrimHeld(ino, size, hw, cur);
  frees_seen_++;
  if (trc != 0) {
    // The truncate is durable. What is left past the end is a pending trim,
    // done before the file can grow over it (ReserveHeld).
    HLOG(kWarning, "single_fs {}: cutting the pages of inode {} past {} "
         "failed: {}; done again before it grows", opt_.name, ino, size, trc);
  }
  if (trc == 0 && size == 0) {
    // Emptied: the bytes a failed flush lost are gone from the file too.
    std::lock_guard<NsMutex> g(mu_);
    int lrc = 0;
    InodeEnt *e = InodeLocked(ino, &lrc);
    if (e != nullptr) {
      e->data_err = 0;
      e->lost_reported = true;  // handles opened from here on start clean
    }
  }
  return rc;
}

void Fs::ReadAhead(u64 ino, u64 off, size_t want, u64 size) {
  if (opt_.read_ahead_pages == 0) return;
  u64 from = 0;
  const u64 n =
      read_runs_.Take(ino, want, off / kPageSize, (size - 1) / kPageSize,
                      opt_.read_ahead_pages, &from);
  for (u64 p = from; p < from + n; ++p) store_.PrefetchPage(ino, p);
}

std::int64_t Fs::Read(u64 ino, u64 off, size_t n, char *buf) {
  size_t want = 0;
  u64 size = 0;
  bool unwritten = false;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return -rc;
    if (e->rec.attr.type != kTypeFile) return -EISDIR;
    size = e->rec.attr.size;
    if (off >= size || n == 0) return 0;
    want = static_cast<size_t>(std::min<u64>(n, size - off));
    unwritten = mount_lock_.Held() && written_.Unwritten(ino, off, want);
  }
  if (unwritten) {
    // A hole. The kernel's writeback cache reads the page around every
    // partial write inside the size, one at a time under the inode lock; in
    // a file written out of order those are nearly all holes.
    std::fill(buf, buf + want, '\0');
    unwritten_reads_.fetch_add(1, std::memory_order_relaxed);
    return static_cast<std::int64_t>(want);
  }
  ReadAhead(ino, off, want, size);
  size_t done = 0;
  while (done < want) {
    const u64 cur = off + done;
    const u64 po = cur % kPageSize;
    const size_t len = std::min<size_t>(kPageSize - po, want - done);
    const int rc = store_.GetPage(ino, cur / kPageSize, po, len, buf + done);
    if (rc != 0) return done > 0 ? static_cast<std::int64_t>(done) : -rc;
    done += len;
  }
  return static_cast<std::int64_t>(done);
}

int Fs::Fsync(u64 ino, u64 *seen) {
  u64 seq = 0;
  u64 data_seq = 0;
  bool file = false;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    seq = e->rec.seq;
    data_seq = e->data_seq;
    file = e->rec.attr.type == kTypeFile;
  }
  if (file) {
    int rc = SyncAllData(data_seq, false);  // the pages put so far
    std::lock_guard<NsMutex> g(mu_);
    int lrc = 0;
    rc = TakeErrorLocked(InodeLocked(ino, &lrc), rc, seen);
    if (rc != 0) return rc;
  }
  return WaitDurable(seq);  // every record that changed the inode
}

int Fs::Flush(u64 ino, u64 *seen) {
  // Not a sync, and no wait for the runtime to take buffered pages: a
  // killed daemon leaves them in the runtime's segment, which flushes them.
  // A flush that failed since (a full store) is reported here once the
  // cache has seen it, else at fsync or a later close.
  bool unsynced = false;
  {
    std::lock_guard<NsMutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    if (e->rec.attr.type != kTypeFile) return 0;
    unsynced = e->data_seq > data_synced_.load();
  }
  // A dead runtime took unsynced data with it, and a put into its segment
  // needed no answer, so this process may not know yet: the sync waits for
  // the next runtime and finds out. Otherwise, the data tag is shared: a sync
  // takes its error and leaves it on every file with unsynced data, this one
  // included if it has any.
  if ((unsynced && !Store::RuntimeAlive()) || store_.PendingDataError() != 0) {
    (void)SyncAllData(data_ops_.load(), /*force=*/true);
  }
  NoteRuntime();
  std::lock_guard<NsMutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  return TakeErrorLocked(e, 0, seen);
}

}  // namespace clio::cte::single_fs
