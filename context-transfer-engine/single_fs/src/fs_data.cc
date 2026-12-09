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

#include "fs_internal.h"

namespace clio::cte::single_fs {

std::mutex *Fs::SizeMutex(u64 ino, int *rc) {
  std::lock_guard<std::mutex> g(mu_);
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

int Fs::SyncAllData(u64 need, bool force) {
  std::lock_guard<std::mutex> g(sync_mu_);
  if (!force && need <= data_synced_.load()) return 0;  // a later sync did
  const u64 start = data_ops_.load();
  const int rc = store_.SyncData();
  if (rc == 0) {
    if (start > data_synced_.load()) data_synced_.store(start);
    return 0;
  }
  std::lock_guard<std::mutex> lk(mu_);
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
  std::lock_guard<std::mutex> g(mu_);
  Rec r;
  r.type = kRecTrim;
  r.ino = ino;
  r.value = size;
  return LogApplyLocked(&r);
}

int Fs::ReserveHeld(u64 ino, u64 end, u64 *old_size, bool *reserved) {
  *reserved = false;
  u64 size = 0;
  u64 hw = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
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
    int rc = CleanStale(ino, size, hw, size);
    if (rc == 0) rc = SyncAllData(data_ops_.fetch_add(1) + 1, false);
    if (rc == 0) rc = MarkTrimmed(ino, size);
    if (rc != 0) return rc;
  }
  std::lock_guard<std::mutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return rc;
  Rec r;
  r.type = kRecSize;
  r.ino = ino;
  r.attr.size = end;
  r.attr.mtime = r.attr.ctime = NowNs();
  rc = LogApplyLocked(&r);
  if (rc == 0) *reserved = true;
  return rc;
}

void Fs::LowerHeld(u64 ino, u64 expect, u64 to) {
  u64 hw = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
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
  if (CleanStale(ino, to, hw, expect) == 0 &&
      SyncAllData(data_ops_.fetch_add(1) + 1, false) == 0) {
    (void)MarkTrimmed(ino, to);
  }
}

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
    std::lock_guard<std::mutex> g(mu_);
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
  size_t done = 0;
  while (done < n && rc == 0) {
    const u64 cur = off + done;
    const u64 po = cur % kPageSize;
    const size_t len = std::min<size_t>(kPageSize - po, n - done);
    rc = store_.PutPage(ino, cur / kPageSize, po, len, buf + done);
    if (rc == 0) done += len;
  }
  // The puts returned: a data sync that starts from here covers them.
  const u64 data_seq = done > 0 ? data_ops_.fetch_add(1) + 1 : 0;
  if (reserved && done < n) {
    if (!have_lock) size_mu->lock();
    LowerHeld(ino, end, done == 0 ? old_size : off + done);
    if (!have_lock) size_mu->unlock();
  }
  std::lock_guard<std::mutex> g(mu_);
  // Its own code: rc still holds why a put failed (ENOSPC on a full store),
  // which a failed write must report -- this lookup used to overwrite it
  // with 0, and the write then failed EIO (#1447).
  int lrc = 0;
  InodeEnt *e = InodeLocked(ino, &lrc);
  if (e != nullptr && done < n && rc != 0 && e->data_err == 0) {
    // With the kernel's writeback cache this write was acknowledged to the
    // program long ago: keep the failure for every later fsync and close,
    // not only the fsync whose writeback hit it (#1447).
    e->data_err = rc;
  }
  if (e != nullptr && done > 0) {
    e->data_seq = std::max(e->data_seq, data_seq);
    const u64 pf = off / kPageSize, pl = (off + done - 1) / kPageSize;
    e->ul_first = e->ul_any ? std::min(e->ul_first, pf) : pf;
    e->ul_last = e->ul_any ? std::max(e->ul_last, pl) : pl;
    e->ul_any = true;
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

std::int64_t Fs::Write(u64 ino, u64 off, const char *buf, size_t n) {
  return WriteImpl(ino, off, buf, n, /*have_lock=*/false);
}

std::int64_t Fs::Append(u64 ino, const char *buf, size_t n) {
  int rc = 0;
  std::mutex *size_mu = SizeMutex(ino, &rc);
  if (size_mu == nullptr) return -rc;
  std::lock_guard<std::mutex> sl(*size_mu);  // appends on this file serialize
  u64 size = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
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
    std::lock_guard<std::mutex> g(mu_);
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
  {
    // A shrink is logged first (hw stays above the size: a pending trim),
    // then the bytes past it are cleaned and synced, then the trim logged.
    std::lock_guard<std::mutex> g(mu_);
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    Rec r;
    r.type = kRecSize;
    r.ino = ino;
    r.attr.size = size;
    r.attr.mtime = r.attr.ctime = NowNs();
    rc = LogApplyLocked(&r);
    if (rc != 0) return rc;
    hw = e->rec.hw == kHwUnknown ? kHwUnknown : std::max(e->rec.hw, cur);
  }
  rc = CleanStale(ino, size, hw, cur);
  if (rc == 0) rc = SyncAllData(data_ops_.fetch_add(1) + 1, false);
  if (rc == 0) rc = MarkTrimmed(ino, size);
  if (rc == 0 && size == 0) {
    // Emptied: the bytes a failed flush lost are gone from the file too.
    std::lock_guard<std::mutex> g(mu_);
    int lrc = 0;
    InodeEnt *e = InodeLocked(ino, &lrc);
    if (e != nullptr) e->data_err = 0;
  }
  return rc;
}

std::int64_t Fs::Read(u64 ino, u64 off, size_t n, char *buf) {
  u64 size = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return -rc;
    if (e->rec.attr.type != kTypeFile) return -EISDIR;
    size = e->rec.attr.size;
  }
  if (off >= size || n == 0) return 0;
  const size_t want = static_cast<size_t>(std::min<u64>(n, size - off));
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

int Fs::Fsync(u64 ino) {
  u64 seq = 0;
  u64 data_seq = 0;
  bool file = false;
  {
    std::lock_guard<std::mutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    seq = e->rec.seq;
    data_seq = e->data_seq;
    file = e->rec.attr.type == kTypeFile;
  }
  if (file) {
    int rc = SyncAllData(data_seq, false);  // the pages put so far
    std::lock_guard<std::mutex> g(mu_);
    int lrc = 0;
    InodeEnt *e = InodeLocked(ino, &lrc);
    // A failed flush of this file's acknowledged writes, kept since: every
    // later fsync and close reports it (#1447).
    if (e != nullptr && e->data_err != 0) rc = e->data_err;
    if (rc != 0) return rc;
  }
  return WaitDurable(seq);  // every record that changed the inode
}

int Fs::Flush(u64 ino) {
  bool any = false;
  u64 first = 0, last = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    int rc = 0;
    InodeEnt *e = InodeLocked(ino, &rc);
    if (e == nullptr) return rc;
    if (e->rec.attr.type != kTypeFile) return 0;
    any = e->ul_any;
    first = e->ul_first;
    last = e->ul_last;
    e->ul_any = false;
  }
  // Land what was written since the last close (no durable sync: fsync's).
  int lrc = any ? store_.LandPages(ino, first, last) : 0;
  if (lrc == 0 && store_.PendingDataError() != 0) {
    // A buffered flush failed, of this file or another (the data tag is
    // shared): a sync takes the error and leaves it on every file with
    // unsynced data, this one included if it has any.
    (void)SyncAllData(data_ops_.load(), /*force=*/true);
  }
  std::lock_guard<std::mutex> g(mu_);
  int rc = 0;
  InodeEnt *e = InodeLocked(ino, &rc);
  if (e == nullptr) return lrc;
  if (lrc != 0 && e->data_err == 0) e->data_err = lrc;
  return e->data_err;
}

}  // namespace clio::cte::single_fs
