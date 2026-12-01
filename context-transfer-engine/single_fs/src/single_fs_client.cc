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
  auto v = Attach();
  if (v == nullptr) return -EIO;
  ns::Attr a;
  if (!v->StatId(id, &a)) return -ENOENT;
  if (a.type != ns::kSfsTypeFile) return -EISDIR;
  if (n == 0) return 0;
  if (off > a.size) {
    const int grc = PrepareGrow(id, a.size, off);
    if (grc != 0) return -grc;
  }
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return -rc;
  size_t done = 0;
  while (done < n) {
    const clio::run::u64 cur = off + done;
    const clio::run::u64 po = cur % kSfsPageSize;
    const size_t len = std::min<size_t>(kSfsPageSize - po, n - done);
    const clio::run::u32 prc = core_.PutBlob(
        tag, PageName(cur / kSfsPageSize), po, len, buf + done, -1.0f, nullptr,
        0, clio::run::PoolQuery::Local());
    if (prc != 0) {
      // Bytes already stored are kept: write(2) reports what was stored.
      if (done > 0) break;
      return -CoreErrno(prc);
    }
    done += len;
  }
  v->RaiseSize(id, off + done, WallNs());
  return static_cast<std::int64_t>(done);
}

void Client::DeletePages(const clio::cte::core::TagId &tag,
                         clio::run::u64 first, clio::run::u64 last) {
  for (clio::run::u64 p = first; p < last; ++p) {
    // A page that was never written has no blob: that answer is fine.
    auto d = core_.AsyncDelBlob(tag, PageName(p), clio::run::PoolQuery::Local());
    d.Wait();
  }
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

int Client::ZeroPageHead(const clio::cte::core::TagId &tag,
                         clio::run::u64 page, clio::run::u64 len) {
  if (len == 0) return 0;
  const std::vector<char> zeros(len, '\0');
  const clio::run::u32 rc =
      core_.PutBlob(tag, PageName(page), 0, zeros.size(), zeros.data(), -1.0f,
                    nullptr, 0, clio::run::PoolQuery::Local());
  return rc == 0 ? 0 : EIO;
}

int Client::PrepareGrow(clio::run::u64 id, clio::run::u64 old_size,
                        clio::run::u64 to) {
  if (to <= old_size) return 0;
  int rc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &rc);
  if (rc != 0) return rc;
  // Bytes past old_size in its last page (a shrink's cleanup may not have
  // run): zero them.
  if (const int z = ZeroTail(tag, old_size)) return z;
  // Pages that lie wholly in the gap: drop them (a hole reads as zeros).
  const clio::run::u64 first = (old_size + kSfsPageSize - 1) / kSfsPageSize;
  const clio::run::u64 holder = to / kSfsPageSize;  // the page holding `to`
  DeletePages(tag, first, holder);
  // The page holding `to` keeps its bytes past `to`; the gap bytes before
  // `to` in it must read as zeros when it starts inside the gap.
  const clio::run::u64 holder_start = holder * kSfsPageSize;
  if (holder_start >= old_size && holder_start < to) {
    return ZeroPageHead(tag, holder, to - holder_start);
  }
  return 0;
}

int Client::Truncate(clio::run::u64 id, clio::run::u64 size) {
  auto v = Attach();
  if (v == nullptr) return EIO;
  ns::Attr before;
  if (!v->StatId(id, &before)) return ENOENT;
  if (before.type == ns::kSfsTypeFile && size > before.size) {
    const int grc = PrepareGrow(id, before.size, size);
    if (grc != 0) return grc;
  }
  clio::run::u64 old_size = 0;
  clio::run::u64 seq = 0;
  const int rc = v->TruncateId(id, size, WallNs(), &old_size, &seq);
  if (rc != 0) return rc;
  if (size >= old_size) return 0;  // growing: PrepareGrow zeroed the gap
  // The shrink is logged. Bytes past the new size are garbage from here on:
  // a crash before the cleanup below is harmless, PrepareGrow hides them.
  ns::detail::NsCrashHit(ns::detail::kNsCpTruncPages);
  int trc = 0;
  const clio::cte::core::TagId tag = DataTag(id, &trc);
  if (trc != 0) return trc;
  const clio::run::u64 first_gone =
      (size + kSfsPageSize - 1) / kSfsPageSize;  // whole pages past the end
  const clio::run::u64 last_page =
      (old_size + kSfsPageSize - 1) / kSfsPageSize;
  DeletePages(tag, first_gone, last_page);
  return ZeroTail(tag, size);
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
  auto st = core_.AsyncSyncTag(tag, clio::run::PoolQuery::Local());
  st.Wait();
  // A full store fails the flush with a no-space code: report ENOSPC (#1129).
  if (st->GetReturnCode() != 0) return CoreErrno(st->GetReturnCode());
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
