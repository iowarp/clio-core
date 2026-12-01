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
 * Client of the single_fs pool: segment attach through the locator, and the
 * file data path through the node's core pool.
 */

#include <clio_cte/single_fs/single_fs_client.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace clio::cte::single_fs {

namespace {

/** Nanoseconds of wall-clock time (file times). */
clio::run::u64 WallNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

/**
 * Name of a file's data page.
 * @param page the page index
 * @return the decimal index
 */
std::string PageName(clio::run::u64 page) { return std::to_string(page); }

/**
 * Map a core put/get return code to an errno.
 * @param rc the core's return code
 * @return ENOSPC when the core is full, else EIO
 */
int CoreErrno(clio::run::u32 rc) {
  return clio::cte::core::PutRcIsNoSpace(rc) ? ENOSPC : EIO;
}

}  // namespace

std::shared_ptr<ns::View> Client::Attach() {
  if (view_ != nullptr) return view_;
  auto *ipc = CLIO_CPU_IPC;
  auto *alloc = ipc != nullptr ? ipc->GetMetadataAllocator() : nullptr;
  auto *dir = ipc != nullptr ? ipc->GetMetadataDirectory() : nullptr;
  if (alloc == nullptr || dir == nullptr) return nullptr;  // no metadata
  const clio::run::u64 off = dir->FindRoot(ns::LocatorKey(pool_id_.ToU64()));
  if (off == 0) return nullptr;  // not formatted yet
  const auto *l = reinterpret_cast<const ns::Locator *>(
      reinterpret_cast<const char *>(alloc) + off);
  if (l->magic_ != ns::Locator::kMagic ||
      l->ready_.load(std::memory_order_acquire) != 1) {
    return nullptr;
  }
  auto v = std::make_shared<ns::View>();
  if (!v->Attach(ns::SegmentName(l->pid_, pool_id_.ToU64()))) return nullptr;
  core_ = clio::cte::core::Client(
      clio::run::PoolId(l->core_major_, l->core_minor_));
  view_ = std::move(v);
  return view_;
}

clio::cte::core::TagId Client::DataTag(clio::run::u64 id, int *rc) {
  *rc = 0;
  {
    std::lock_guard<std::mutex> g(tags_->mu_);
    auto it = tags_->tags_.find(id);
    if (it != tags_->tags_.end()) return it->second;
  }
  auto f = core_.AsyncGetOrCreateTag(
      format::DataTagName(pool_id_.ToU64(), id),
      clio::cte::core::TagId::GetNull(), clio::run::PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) {
    *rc = EIO;
    return clio::cte::core::TagId::GetNull();
  }
  std::lock_guard<std::mutex> g(tags_->mu_);
  tags_->tags_[id] = f->tag_id_;
  return f->tag_id_;
}

int Client::ReadPage(const clio::cte::core::TagId &tag, clio::run::u64 page,
                     clio::run::u64 page_off, size_t n, char *dst) {
  const std::string name = PageName(page);
  clio::run::u64 bsize = 0;
  const clio::run::u32 src = core_.GetBlobSize(tag, name, &bsize,
                                               clio::run::PoolQuery::Local());
  if (src == 1) {  // no such blob: a hole
    std::memset(dst, 0, n);
    return 0;
  }
  if (src != 0) return EIO;
  const clio::run::u64 avail =
      bsize > page_off ? std::min<clio::run::u64>(n, bsize - page_off) : 0;
  if (avail > 0) {
    const clio::run::u32 rc =
        core_.GetBlob(tag, name, page_off, avail, dst, 0, nullptr,
                      clio::run::PoolQuery::Local());
    if (rc != 0) return EIO;
  }
  std::memset(dst + avail, 0, n - avail);
  return 0;
}

std::int64_t Client::Read(clio::run::u64 id, clio::run::u64 off, char *buf,
                          size_t n) {
  auto v = Attach();
  if (v == nullptr) return -EIO;
  ns::Attr a;
  if (!v->StatId(id, &a)) return -ENOENT;
  if (a.type != ns::kSfsTypeFile) return -EISDIR;
  if (off >= a.size || n == 0) return 0;
  const size_t want = static_cast<size_t>(
      std::min<clio::run::u64>(n, a.size - off));
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return -rc;
  size_t done = 0;
  while (done < want) {
    const clio::run::u64 cur = off + done;
    const clio::run::u64 po = cur % kSfsPageSize;
    const size_t len = std::min<size_t>(kSfsPageSize - po, want - done);
    rc = ReadPage(tag, cur / kSfsPageSize, po, len, buf + done);
    if (rc != 0) return -rc;
    done += len;
  }
  return static_cast<std::int64_t>(done);
}

std::int64_t Client::Write(clio::run::u64 id, clio::run::u64 off,
                           const char *buf, size_t n) {
  return WriteImpl(id, off, buf, n, /*have_lock=*/false);
}

std::int64_t Client::Append(clio::run::u64 id, const char *buf, size_t n) {
  auto v = Attach();
  if (v == nullptr) return -EIO;
  const int lrc = v->SizeLock(id);
  if (lrc != 0) return -lrc;
  ns::Attr a;
  std::int64_t r = -ENOENT;
  if (v->StatId(id, &a)) r = WriteImpl(id, a.size, buf, n, /*have_lock=*/true);
  v->SizeUnlock(id);
  return r;
}

int Client::ReserveForWrite(clio::run::u64 id, clio::run::u64 end,
                            bool have_lock, bool *reserved,
                            clio::run::u64 *old_size) {
  auto v = Attach();
  *reserved = false;
  if (!have_lock) {
    const int lrc = v->SizeLock(id);
    if (lrc != 0) return lrc;
  }
  clio::run::u64 size = 0;
  clio::run::u64 hw = 0;
  int rc = 0;
  if (!v->SizeAndHw(id, &size, &hw)) {
    rc = ENOENT;
  } else if (end > size) {
    // Under the size lock the size is current: clean the stale extent past
    // it (durably), then reserve [size, end) before any byte is put, so a
    // concurrent extending writer never cleans this write's bytes (#1441).
    rc = GrowPrepLocked(id, size, hw);
    if (rc == 0) {
      ns::detail::NsCrashHit(ns::detail::kNsCpWriteReserveBefore);
      rc = v->ReserveSize(id, end, WallNs());
    }
    if (rc == 0) {
      ns::detail::NsCrashHit(ns::detail::kNsCpWriteReserved);
      *reserved = true;
      *old_size = size;
    }
  }
  if (!have_lock) v->SizeUnlock(id);
  return rc;
}

std::int64_t Client::WriteImpl(clio::run::u64 id, clio::run::u64 off,
                               const char *buf, size_t n, bool have_lock) {
  auto v = Attach();
  if (v == nullptr) return -EIO;
  ns::Attr a;
  if (!v->StatId(id, &a)) return -ENOENT;
  if (a.type != ns::kSfsTypeFile) return -EISDIR;
  if (n == 0) return 0;
  const clio::run::u64 end = off + n;
  const clio::run::u32 shrinks = a.shrinks;  // read with the size
  bool reserved = false;
  clio::run::u64 old_size = a.size;
  if (end > a.size) {  // writes wholly inside the size take no lock
    const int rrc = ReserveForWrite(id, end, have_lock, &reserved, &old_size);
    if (rrc != 0) return -rrc;
  }
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return -rc;
  size_t done = 0;
  clio::run::u32 prc = 0;
  while (done < n) {
    const clio::run::u64 cur = off + done;
    const clio::run::u64 po = cur % kSfsPageSize;
    const size_t len = std::min<size_t>(kSfsPageSize - po, n - done);
    ns::detail::NsCrashHit(ns::detail::kNsCpWritePutBefore);
    prc = core_.PutBlob(tag, PageName(cur / kSfsPageSize), po, len,
                        buf + done, -1.0f, nullptr, 0,
                        clio::run::PoolQuery::Local());
    if (prc != 0) break;  // bytes already stored are kept: write(2) is short
    ns::detail::NsCrashHit(ns::detail::kNsCpWritePutAfter);
    done += len;
  }
  if (reserved && done < n) {
    // The reservation names bytes that were not stored: give it back.
    LowerAfterFailedWrite(id, end, done == 0 ? old_size : off + done,
                          have_lock);
  } else if (!reserved && done > 0) {
    ns::detail::NsCrashHit(ns::detail::kNsCpWriteMtimeBefore);
    v->RaiseSize(id, 0, WallNs());  // mtime only: never moves the size
  }
  if (done > 0) CoverIfShrunk(id, shrinks, off + done, have_lock);
  if (done == 0) return -CoreErrno(prc);
  return static_cast<std::int64_t>(done);
}

void Client::CoverIfShrunk(clio::run::u64 id, clio::run::u32 shrinks,
                           clio::run::u64 end, bool have_lock) {
  auto v = Attach();
  ns::Attr a;
  if (!v->StatId(id, &a) || a.shrinks == shrinks) return;
  // A shrink ran while the puts were in flight: its cleanup may have come
  // before a put landed, leaving bytes past the size. Widen the bound under
  // the size lock (a growth reads it, cleans and resets it under the lock).
  if (!have_lock && v->SizeLock(id) != 0) {
    v->MarkHwUnknown(id);  // cannot lock: fall back to a full cleanup
    return;
  }
  v->CoverWrite(id, end);
  if (!have_lock) v->SizeUnlock(id);
}

void Client::LowerAfterFailedWrite(clio::run::u64 id, clio::run::u64 expect,
                                   clio::run::u64 to, bool have_lock) {
  auto v = Attach();
  if (!have_lock && v->SizeLock(id) != 0) return;
  if (v->LowerSize(id, expect, to, WallNs())) {
    ns::detail::NsCrashHit(ns::detail::kNsCpWriteLowered);
    (void)ShrinkCleanLocked(id, to, expect);
  }
  if (!have_lock) v->SizeUnlock(id);
}

void Client::DeletePages(const clio::cte::core::TagId &tag,
                         clio::run::u64 first, clio::run::u64 last) {
  for (clio::run::u64 p = first; p < last; ++p) {
    // A page that was never written has no blob: that answer is fine.
    auto d = core_.AsyncDelBlob(tag, PageName(p), clio::run::PoolQuery::Local());
    d.Wait();
  }
}

int Client::DeletePagesFrom(const clio::cte::core::TagId &tag,
                            clio::run::u64 first) {
  auto f = core_.AsyncGetContainedBlobs(tag, clio::run::PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  for (const std::string &name : f->blob_names_) {
    char *e = nullptr;
    const unsigned long long p = std::strtoull(name.c_str(), &e, 10);
    if (name.empty() || e == nullptr || *e != '\0' || p < first) continue;
    auto d = core_.AsyncDelBlob(tag, name, clio::run::PoolQuery::Local());
    d.Wait();
  }
  return 0;
}

int Client::ZeroTail(const clio::cte::core::TagId &tag, clio::run::u64 size) {
  const clio::run::u64 po = size % kSfsPageSize;
  if (po == 0) return 0;
  const std::string name = PageName(size / kSfsPageSize);
  clio::run::u64 bsize = 0;
  const clio::run::u32 src = core_.GetBlobSize(tag, name, &bsize,
                                               clio::run::PoolQuery::Local());
  if (src == 1) return 0;  // a hole already reads as zeros
  if (src != 0) return EIO;
  if (bsize <= po) return 0;  // the stored bytes end before the new size
  const std::vector<char> zeros(bsize - po, '\0');
  const clio::run::u32 rc =
      core_.PutBlob(tag, name, po, zeros.size(), zeros.data(), -1.0f, nullptr,
                    0, clio::run::PoolQuery::Local());
  return rc == 0 ? 0 : EIO;
}

int Client::CleanStale(const clio::cte::core::TagId &tag, clio::run::u64 from,
                       clio::run::u64 hw, int after_delete, int after_zero) {
  // Whole pages past `from` go: the ones below hw, or every stored one when
  // the extent is not known.
  const clio::run::u64 first = (from + kSfsPageSize - 1) / kSfsPageSize;
  if (hw == ns::kHwUnknown) {
    const int drc = DeletePagesFrom(tag, first);
    if (drc != 0) return drc;
  } else {
    DeletePages(tag, first, (hw + kSfsPageSize - 1) / kSfsPageSize);
  }
  ns::detail::NsCrashHit(after_delete);
  // The bytes past `from` in its own page.
  const int z = ZeroTail(tag, from);
  if (z != 0) return z;
  ns::detail::NsCrashHit(after_zero);
  return 0;
}

int Client::SyncData(const clio::cte::core::TagId &tag) {
  auto st = core_.AsyncSyncTag(tag, clio::run::PoolQuery::Local());
  st.Wait();
  // A full store fails the flush with a no-space code: report ENOSPC (#1129).
  return st->GetReturnCode() == 0 ? 0 : CoreErrno(st->GetReturnCode());
}

int Client::GrowPrepLocked(clio::run::u64 id, clio::run::u64 size,
                           clio::run::u64 hw) {
  if (hw != ns::kHwUnknown && hw <= size) return 0;  // nothing stale stored
  auto v = Attach();
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return rc;
  // The stale extent is cleaned and SYNCED before the trim is logged, and
  // the growth is logged after the trim: a growth never becomes durable
  // ahead of the cleanup that makes its gap read as zeros.
  ns::detail::NsCrashHit(ns::detail::kNsCpGrowCleanBefore);
  rc = CleanStale(tag, size, hw, ns::detail::kNsCpNone,
                  ns::detail::kNsCpGrowCleaned);
  if (rc == 0) rc = SyncData(tag);
  if (rc != 0) return rc;
  ns::detail::NsCrashHit(ns::detail::kNsCpGrowSynced);
  return v->MarkTrimmed(id, size);
}

int Client::ShrinkCleanLocked(clio::run::u64 id, clio::run::u64 size,
                              clio::run::u64 hw) {
  auto v = Attach();
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return rc;
  rc = CleanStale(tag, size, hw, ns::detail::kNsCpTruncDeleted,
                  ns::detail::kNsCpTruncZeroed);
  if (rc == 0) rc = SyncData(tag);
  if (rc != 0) return rc;  // the trim stays pending: a growth or recovery
                           // finishes it
  ns::detail::NsCrashHit(ns::detail::kNsCpTruncSynced);
  return v->MarkTrimmed(id, size);
}

int Client::Truncate(clio::run::u64 id, clio::run::u64 size) {
  auto v = Attach();
  if (v == nullptr) return EIO;
  const int lrc = v->SizeLock(id);
  if (lrc != 0) return lrc;
  const int rc = TruncateLocked(id, size);
  v->SizeUnlock(id);
  return rc;
}

int Client::TruncateLocked(clio::run::u64 id, clio::run::u64 size) {
  auto v = Attach();
  clio::run::u64 cur = 0;
  clio::run::u64 hw = 0;
  clio::run::u32 type = 0;
  if (!v->SizeAndHw(id, &cur, &hw, &type)) return ENOENT;
  if (type == ns::kSfsTypeFile && size > cur) {
    const int grc = GrowPrepLocked(id, cur, hw);
    if (grc != 0) return grc;
  }
  clio::run::u64 old_size = 0;
  clio::run::u64 seq = 0;
  const int rc = v->TruncateId(id, size, WallNs(), &old_size, &seq);
  if (rc != 0) return rc;
  if (size >= old_size) return 0;  // growing: GrowPrepLocked cleaned the gap
  // The shrink is logged and leaves hw_ above the size: a pending trim. A
  // crash from here on leaves it pending; a growth or recovery finishes it.
  ns::detail::NsCrashHit(ns::detail::kNsCpTruncPages);
  return ShrinkCleanLocked(id, size, hw == ns::kHwUnknown
                                         ? ns::kHwUnknown
                                         : std::max(hw, old_size));
}

int Client::Allocate(clio::run::u64 id, clio::run::u64 end) {
  auto v = Attach();
  if (v == nullptr) return EIO;
  bool reserved = false;
  clio::run::u64 old_size = 0;
  return ReserveForWrite(id, end, /*have_lock=*/false, &reserved, &old_size);
}

int Client::PrepareGrow(clio::run::u64 id, clio::run::u64 old_size,
                        clio::run::u64 to) {
  if (to <= old_size) return 0;
  auto v = Attach();
  if (v == nullptr) return EIO;
  const int lrc = v->SizeLock(id);
  if (lrc != 0) return lrc;
  clio::run::u64 size = 0;
  clio::run::u64 hw = 0;
  int rc = ENOENT;
  if (v->SizeAndHw(id, &size, &hw)) rc = GrowPrepLocked(id, size, hw);
  v->SizeUnlock(id);
  return rc;
}

int Client::SyncSeq(clio::run::u64 seq) {
  if (seq == 0) return 0;
  auto f = AsyncSync(seq, 60000.0);
  f.Wait();
  const clio::run::u32 rc = f->GetReturnCode();
  if (rc == 0) return 0;
  return rc == ETIMEDOUT ? ETIMEDOUT : EIO;
}

int Client::Fsync(clio::run::u64 id) {
  auto v = Attach();
  if (v == nullptr) return EIO;
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return rc;
  // The data pages were put synchronously; make them durable at the core.
  rc = SyncData(tag);
  if (rc != 0) return rc;
  ns::detail::NsCrashHit(ns::detail::kNsCpFsyncDataSynced);
  clio::run::u64 seq = 0;
  if (!v->InodeSeq(id, &seq)) return ENOENT;
  return SyncSeq(seq);
}

int Client::FsyncDir(clio::run::u64 id) {
  auto v = Attach();
  if (v == nullptr) return EIO;
  clio::run::u64 seq = 0;
  if (!v->InodeSeq(id, &seq)) return ENOENT;
  return SyncSeq(seq);
}

}  // namespace clio::cte::single_fs
