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

#include <clio_cte/single_fs/store.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>

namespace clio::cte::single_fs {

namespace {

namespace core = clio::cte::core;
namespace fmt = clio::cte::single_fs::format;
using clio::run::PoolQuery;

/** Blob name of an inode slot. */
std::string InodeName(u64 ino, u32 slot) {
  return "i" + std::to_string(ino) + "." + std::to_string(slot);
}

/** Blob name of a directory block slot. */
std::string BlockName(u64 dir, u64 block, u32 slot) {
  return "d" + std::to_string(dir) + "." + std::to_string(block) + "." +
         std::to_string(slot);
}

/** Blob name of a file page in the shared data tag. */
std::string PageName(u64 ino, u64 page) {
  return std::to_string(ino) + "." + std::to_string(page);
}

/**
 * Parse a page blob name.
 * @param name "<ino>.<page>"
 * @param ino receives the inode
 * @param page receives the page number
 * @return false for any other name
 */
bool ParsePageName(const std::string &name, u64 *ino, u64 *page) {
  char *e = nullptr;
  const unsigned long long i = std::strtoull(name.c_str(), &e, 10);
  if (e == name.c_str() || *e != '.') return false;
  const char *p = e + 1;
  const unsigned long long pg = std::strtoull(p, &e, 10);
  if (e == p || *e != '\0') return false;
  *ino = i;
  *page = pg;
  return true;
}

/** Deletes at or below this many blobs go as parallel single deletes. */
constexpr size_t kSmallDelete = 8;
/** Blobs per MultiDelBlob task. */
constexpr size_t kDeleteBatch = 1024;

/**
 * Pick the current slot of a two-slot item: the valid one with the larger
 * seq.
 * @param ok0 slot 0 decoded
 * @param seq0 its seq
 * @param ok1 slot 1 decoded
 * @param seq1 its seq
 * @return 0 or 1, or -1 when neither is valid
 */
int PickSlot(bool ok0, u64 seq0, bool ok1, u64 seq1) {
  if (ok0 && ok1) return seq1 > seq0 ? 1 : 0;
  if (ok0) return 0;
  if (ok1) return 1;
  return -1;
}

}  // namespace

Store::Store(const clio::run::PoolId &core, const std::string &fs_name)
    : core_(core), name_(fs_name) {}

int Store::CoreErrno(clio::run::u32 rc) {
  if (rc == 0) return 0;
  if (core::PutRcIsNoSpace(rc)) return ENOSPC;
  static std::atomic<int> logged{0};
  if (logged.fetch_add(1) < 16) {
    std::fprintf(stderr, "single_fs: core rc %u reported as EIO\n", rc);
  }
  return EIO;
}

int Store::Open() {
  for (auto [suffix, tag] :
       {std::pair<const char *, core::TagId *>{"/meta", &meta_},
        {"/journal", &journal_},
        {"/data", &data_}}) {
    auto f = core_.AsyncGetOrCreateTag(name_ + suffix, core::TagId::GetNull(),
                                       PoolQuery::Local());
    f.Wait();
    if (f->GetReturnCode() != 0) return EIO;
    *tag = f->tag_id_;
  }
  return 0;
}

int Store::ReadBlob(const core::TagId &tag, const std::string &name,
                    std::string *out) {
  clio::run::u64 size = 0;
  const clio::run::u32 src =
      core_.GetBlobSize(tag, name, &size, PoolQuery::Local());
  if (src == 1) return ENOENT;
  if (src != 0) return EIO;
  out->assign(size, '\0');
  if (size == 0) return 0;
  const clio::run::u32 grc = core_.GetBlob(tag, name, 0, size, out->data(), 0,
                                           nullptr, PoolQuery::Local());
  return grc == 0 ? 0 : EIO;
}

int Store::WriteBlob(const core::TagId &tag, const std::string &name,
                     const std::string &bytes, bool in_place, bool commit) {
  // Replace: the blob is exactly the new bytes (no old tail survives).
  const clio::run::u32 flags =
      core::kCtePutReplace | (in_place ? core::kCtePutInPlace : 0u);
  int rc = CoreErrno(core_.PutBlob(tag, name, 0, bytes.size(), bytes.data(),
                                   -1.0f, nullptr, flags, PoolQuery::Local()));
  if (rc != ENOSPC) return rc;
  // Deleting frees space only once its records are written, so these may use
  // the reserve; what makes the store grow is refused from here on (Full).
  SetFull();
  const clio::run::u32 more =
      core::kCtePutReserve | (commit ? core::kCtePutReserveLast : 0u);
  return CoreErrno(core_.PutBlob(tag, name, 0, bytes.size(), bytes.data(),
                                 -1.0f, nullptr, flags | more,
                                 PoolQuery::Local()));
}

bool Store::CheckRoom(u64 written) {
  // Room for a data page and the items of a few new files.
  constexpr clio::run::u64 kRoom = 2 * kPageSize;
  auto f = core_.AsyncGetCapacity(PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() == 0 && f->remaining_capacity_ >= kRoom) {
    const u64 grant = f->remaining_capacity_ / 2;
    granted_.store(grant, std::memory_order_relaxed);
    admit_low_.store(written + grant / 2, std::memory_order_relaxed);
    low_told_.store(false, std::memory_order_relaxed);
    admit_limit_.store(written + grant, std::memory_order_relaxed);
    full_.store(false, std::memory_order_relaxed);
  }
  return !Full();
}

bool Store::Roomy() const {
  /** Test hook, CLIO_TEST_ROOMY_BYTES: small test stores count as roomy. */
  static const u64 least = [] {
    const std::string e = ctp::SystemInfo::Getenv("CLIO_TEST_ROOMY_BYTES");
    return e.empty() ? u64{1} << 30 : std::strtoull(e.c_str(), nullptr, 10);
  }();
  return !Full() && granted_.load(std::memory_order_relaxed) >= least;
}

u64 Store::Generation() {
  auto *ipc = CLIO_CPU_IPC;
  return ipc->GetConnectedGeneration();
}

bool Store::RuntimeAlive() {
  auto *ipc = CLIO_CPU_IPC;
  return ctp::SystemInfo::IsProcessAlive(ipc->GetRuntimePid());
}

int Store::SyncTag(const core::TagId &tag, u32 flags) {
  const u64 handed = handed_.load();
  auto f = core_.AsyncSyncTag(tag, PoolQuery::Local(), -1, nullptr, flags);
  f.Wait();
  const int rc = CoreErrno(f->GetReturnCode());
  if (rc == 0 && (flags & core::kSyncHandOver) == 0) {
    u64 cur = flushed_.load();
    while (cur < handed && !flushed_.compare_exchange_weak(cur, handed)) {
    }
  }
  return rc;
}

int Store::ReadInode(u64 ino, InodeRec *in, u32 *slot) {
  InodeRec v[2];
  bool ok[2] = {false, false};
  for (u32 s = 0; s < 2; ++s) {
    std::string blob;
    const int rc = ReadBlob(meta_, InodeName(ino, s), &blob);
    if (rc == EIO) return EIO;
    ok[s] = rc == 0 && DecodeInode(blob, &v[s]);
  }
  const int pick = PickSlot(ok[0], v[0].seq, ok[1], v[1].seq);
  if (pick < 0) return ENOENT;
  *in = std::move(v[pick]);
  *slot = static_cast<u32>(pick);
  return 0;
}

int Store::WriteInode(const InodeRec &in, u32 slot, bool current) {
  std::string blob;
  EncodeInode(in, &blob);
  // In place: the other slot stays valid until a superblock synced after this
  // one moves W past it.
  return WriteBlob(meta_, InodeName(in.attr.ino, slot), blob, !current);
}

int Store::ReadDirBlock(u64 dir, u64 block, DirBlockRec *b, u32 *slot) {
  DirBlockRec v[2];
  bool ok[2] = {false, false};
  for (u32 s = 0; s < 2; ++s) {
    std::string blob;
    const int rc = ReadBlob(meta_, BlockName(dir, block, s), &blob);
    if (rc == EIO) return EIO;
    ok[s] = rc == 0 && DecodeDirBlock(blob, &v[s]);
  }
  const int pick = PickSlot(ok[0], v[0].seq, ok[1], v[1].seq);
  if (pick < 0) return ENOENT;
  *b = std::move(v[pick]);
  *slot = static_cast<u32>(pick);
  return 0;
}

int Store::WriteDirBlock(u64 dir, u64 block, const DirBlockRec &b, u32 slot,
                         bool current) {
  std::string blob;
  EncodeDirBlock(b, &blob);
  return WriteBlob(meta_, BlockName(dir, block, slot), blob, !current);
}

void Store::DeleteItems(u64 ino, const std::vector<u64> &dir_blocks) {
  std::vector<core::MultiDelKey> keys = {{meta_, InodeName(ino, 0)},
                                         {meta_, InodeName(ino, 1)}};
  for (const u64 b : dir_blocks) {
    keys.push_back({meta_, BlockName(ino, b, 0)});
    keys.push_back({meta_, BlockName(ino, b, 1)});
  }
  (void)DeleteKeys(&keys);  // an absent slot is fine
}

int Store::SyncMeta(bool flush) {
  if (flush) return SyncTag(meta_);
  const int rc = SyncTag(meta_, core::kSyncHandOver);
  if (rc == 0) handed_.fetch_add(1);
  return rc;
}

int Store::SnapshotCore() {
  auto f = core_.AsyncFlushMetadata(PoolQuery::Local(), 0);
  f.Wait();
  return CoreErrno(f->GetReturnCode());
}

int Store::PutChunk(const Chunk &c, bool frees) {
  fmt::ChunkHeader h;
  h.chunk_no_ = c.no;
  h.first_seq_ = c.first_seq;
  h.last_seq_ = c.last_seq;
  std::string blob;
  fmt::EncodeChunk(h, c.payload, &blob);
  // In place: a chunk number is written again only if its commit failed, so
  // nobody was told that its records are durable.
  return WriteBlob(journal_, fmt::ChunkName(c.no), blob, true, frees);
}

int Store::ListChunks(std::vector<u64> *out) {
  auto f = core_.AsyncGetContainedBlobs(journal_, PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  out->clear();
  for (const std::string &name : f->blob_names_) {
    unsigned long long no = 0;
    if (std::sscanf(name.c_str(), "j%16llx", &no) == 1) out->push_back(no);
  }
  std::sort(out->begin(), out->end());
  return 0;
}

int Store::ReadChunk(u64 no, Chunk *c) {
  std::string blob;
  const int rc = ReadBlob(journal_, fmt::ChunkName(no), &blob);
  if (rc != 0) return rc;
  fmt::ChunkHeader h;
  const char *payload = nullptr;
  if (blob.empty() || !fmt::DecodeChunk(blob, &h, &payload) ||
      h.chunk_no_ != no) {
    return EBADMSG;
  }
  c->no = no;
  c->first_seq = h.first_seq_;
  c->last_seq = h.last_seq_;
  c->payload.assign(payload, static_cast<size_t>(h.nbytes_));
  return 0;
}

void Store::DeleteChunk(u64 no) {
  auto d = core_.AsyncDelBlob(journal_, fmt::ChunkName(no), PoolQuery::Local());
  d.Wait();
}

int Store::SetAsideChunk(u64 no, u64 gen) {
  const std::string name = fmt::ChunkName(no);
  std::string blob;
  int rc = ReadBlob(journal_, name, &blob);
  if (rc == EIO) return rc;
  if (rc == 0 && !blob.empty()) {
    rc = WriteBlob(journal_, "lost." + std::to_string(gen) + "." + name, blob,
                   /*in_place=*/false);
    if (rc != 0) return rc;
  }
  DeleteChunk(no);
  return 0;
}

int Store::SyncIsDeferred(u32 *deferred) {
  auto f = core_.AsyncSyncTag(journal_, PoolQuery::Local());
  f.Wait();
  *deferred = f->deferred_ != 0 ? 1 : 0;
  return CoreErrno(f->GetReturnCode());
}

int Store::SyncJournal(bool flush) {
  return SyncTag(journal_, flush ? 0 : core::kSyncHandOver);
}

int Store::ReadSupers(std::vector<Super> *out, BadSupers *bad) {
  out->clear();
  BadSupers found;
  for (u32 s = 0; s < 2; ++s) {
    std::string blob;
    const int rc = ReadBlob(meta_, "super." + std::to_string(s), &blob);
    if (rc == EIO) return EIO;
    Super sb;
    if (rc != 0) continue;  // no such copy
    switch (DecodeSuper(blob, &sb)) {
      case SuperState::kValid:
        out->push_back(sb);
        break;
      case SuperState::kDamaged:
        found.damaged++;
        break;
      case SuperState::kNewer:
        found.newer++;
        found.newer_gen = std::max(found.newer_gen, sb.gen);
        break;
    }
  }
  if (bad != nullptr) *bad = found;
  std::sort(out->begin(), out->end(),
            [](const Super &a, const Super &b) { return a.gen > b.gen; });
  return 0;
}

int Store::IsBlank(bool *blank) {
  *blank = false;
  for (const core::TagId &tag : {meta_, journal_, data_}) {
    auto f = core_.AsyncGetContainedBlobs(tag, PoolQuery::Local());
    f.Wait();
    if (f->GetReturnCode() != 0) return EIO;
    for (const std::string &name : f->blob_names_) {
      const bool root = tag == meta_ && (name == InodeName(kRootIno, 0) ||
                                         name == BlockName(kRootIno, 0, 0));
      if (!root) return 0;
    }
  }
  *blank = true;
  return 0;
}

int Store::WriteSuper(const Super &s) {
  std::string blob;
  EncodeSuper(s, &blob);
  // In place: this is the older of the two copies, and the other stays the
  // one in use until this one is synced (Fs::CommitSuper).
  return WriteBlob(meta_, "super." + std::to_string(s.gen % 2), blob, true,
                   true);
}

int Store::DeleteKeys(std::vector<core::MultiDelKey> *keys) {
  int rc = 0;
  if (keys->size() <= kSmallDelete) {
    std::vector<clio::run::Future<core::DelBlobTask>> futs;
    futs.reserve(keys->size());
    for (const auto &k : *keys) {
      futs.push_back(core_.AsyncDelBlob(k.tag_id_, k.blob_name_,
                                        PoolQuery::Local()));
    }
    for (auto &f : futs) {
      f.Wait();
      const clio::run::u32 drc = f->GetReturnCode();
      if (drc != 0 && drc != 1 && rc == 0) rc = CoreErrno(drc);  // 1: absent
    }
    keys->clear();
    return rc;
  }
  for (size_t at = 0; at < keys->size(); at += kDeleteBatch) {
    const size_t n = std::min(kDeleteBatch, keys->size() - at);
    std::vector<core::MultiDelKey> batch(keys->begin() + at,
                                         keys->begin() + at + n);
    auto f = core_.AsyncMultiDelBlob(batch, PoolQuery::Local());
    f.Wait();
    const int frc = f->first_rc_;
    if (frc != 0 && frc != 1 && rc == 0) {
      rc = CoreErrno(static_cast<clio::run::u32>(frc));
    }
  }
  keys->clear();
  return rc;
}

int Store::PutPage(u64 ino, u64 page, u64 off, u64 n, const char *src,
                   u32 flags) {
  return CoreErrno(core_.PutBlob(data_, PageName(ino, page), off, n, src,
                                 -1.0f, nullptr, flags, PoolQuery::Local()));
}

int Store::GetPage(u64 ino, u64 page, u64 off, u64 n, char *dst) {
  const std::string name = PageName(ino, page);
  // One call: the core (and the shm cache) return zeros past a blob's end.
  const clio::run::u32 grc =
      core_.GetBlob(data_, name, off, n, dst, 0, nullptr, PoolQuery::Local());
  if (grc == 0) return 0;
  if (grc != 1) return EIO;
  return GetPageClipped(name, off, n, dst);
}

void Store::PrefetchPage(u64 ino, u64 page) {
  static char scratch[64];  // the hint's one byte: nobody reads it
  auto *ipc = CLIO_CPU_IPC;
  auto t = ipc->NewTask<core::GetBlobTask>(
      clio::run::CreateTaskId(), core_.pool_id_, PoolQuery::Local(), data_,
      PageName(ino, page).c_str(), 0, 1, core::kCtePrefetchHint,
      ctp::ipc::ShmPtr<>::FromRaw(scratch), core::Context());
  t.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
  ipc->Send(t);
}

int Store::GetPageClipped(const std::string &name, u64 off, u64 n,
                          char *dst) {
  // rc 1 is a missing blob (a hole) or a read the core refused. The core
  // answers a blob that holds no bytes as absent (1) to GetBlob while
  // GetBlobSize can still report it present with size 0 (the shm cache's
  // view), and a crash can leave such a page behind; so read only what the
  // page stores and zero the rest, never EIO for a page that merely ends.
  clio::run::u64 bsize = 0;
  const clio::run::u32 src =
      core_.GetBlobSize(data_, name, &bsize, PoolQuery::Local());
  if (src == 1) {  // a hole
    std::fill(dst, dst + n, 0);
    return 0;
  }
  if (src != 0) return EIO;
  const u64 avail = bsize > off ? std::min<u64>(n, bsize - off) : 0;
  if (avail > 0 && core_.GetBlob(data_, name, off, avail, dst, 0, nullptr,
                                 PoolQuery::Local()) != 0) {
    return EIO;
  }
  std::fill(dst + avail, dst + n, 0);
  return 0;
}

int Store::ZeroPageTail(u64 ino, u64 page, u64 off) {
  const std::string name = PageName(ino, page);
  clio::run::u64 bsize = 0;
  const clio::run::u32 src =
      core_.GetBlobSize(data_, name, &bsize, PoolQuery::Local());
  if (src == 1 || (src == 0 && bsize <= off)) return 0;
  if (src != 0) return EIO;
  const std::string zeros(bsize - off, '\0');
  return CoreErrno(core_.PutBlob(data_, name, off, zeros.size(), zeros.data(),
                                 -1.0f, nullptr, 0, PoolQuery::Local()));
}

int Store::DeletePages(u64 ino, u64 first, u64 last) {
  return DeletePageRanges({PageRange{ino, first, last}});
}

int Store::DeletePageRanges(const std::vector<PageRange> &ranges) {
  std::vector<core::MultiDelKey> keys;
  for (const PageRange &r : ranges) {
    for (u64 p = r.first; p < r.last; ++p) {
      keys.push_back(core::MultiDelKey{data_, PageName(r.ino, p)});
    }
  }
  return DeleteKeys(&keys);
}

int Store::ListPageEnds(std::unordered_map<u64, u64> *out) {
  auto f = core_.AsyncGetContainedBlobs(data_, PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  out->clear();
  for (const std::string &name : f->blob_names_) {
    u64 ino = 0, page = 0;
    if (!ParsePageName(name, &ino, &page)) continue;
    u64 &end = (*out)[ino];
    end = std::max(end, page + 1);
  }
  return 0;
}

int Store::SyncData() { return SyncTag(data_); }

namespace {

/** @return `s` as a regular expression that matches just that text */
std::string RegexLiteral(const std::string &s) {
  std::string out;
  for (const char c : s) {
    if (std::strchr(".[](){}+*?\\^$|", c) != nullptr) out += '\\';
    out += c;
  }
  return out;
}

}  // namespace

int Store::ListOldData(std::vector<OldFile> *out) {
  const std::string prefix = name_ + "/d/";
  auto q = core_.AsyncTagQuery("^" + RegexLiteral(prefix) + "[0-9]+$", 0,
                               PoolQuery::Local());
  q.Wait();
  if (q->GetReturnCode() != 0 ||
      q->result_ids_.size() != q->results_.size()) {
    return EIO;
  }
  out->clear();
  for (size_t i = 0; i < q->results_.size(); ++i) {
    const std::string &name = q->results_[i];
    if (name.compare(0, prefix.size(), prefix) != 0) continue;
    const u64 id = q->result_ids_[i];
    out->push_back(OldFile{
        std::strtoull(name.c_str() + prefix.size(), nullptr, 10),
        core::TagId(static_cast<u32>(id >> 32), static_cast<u32>(id))});
  }
  std::sort(out->begin(), out->end(),
            [](const OldFile &a, const OldFile &b) { return a.ino < b.ino; });
  return 0;
}

int Store::ListOldPages(const OldFile &file, std::vector<OldPage> *out) {
  auto f = core_.AsyncGetContainedBlobs(file.tag, PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  for (const std::string &name : f->blob_names_) {
    char *e = nullptr;
    const unsigned long long page = std::strtoull(name.c_str(), &e, 10);
    if (name.empty() || *e != '\0') return EIO;
    out->push_back(OldPage{file.tag, file.ino, page});
  }
  return 0;
}

int Store::CountBadPages(const std::vector<OldFile> &files, u64 *bad,
                         OldPage *first) {
  *bad = 0;
  std::string blob;
  for (const OldFile &file : files) {
    std::vector<OldPage> pages;
    const int rc = ListOldPages(file, &pages);
    if (rc != 0) return rc;
    for (const OldPage &p : pages) {
      const int prc = ReadBlob(p.tag, std::to_string(p.page), &blob);
      if (prc == 0 || prc == ENOENT) continue;  // ENOENT: a hole
      if ((*bad)++ == 0) *first = p;
    }
  }
  return 0;
}

int Store::DropPageCopies(const std::vector<OldFile> &files, u64 *dropped) {
  *dropped = 0;
  auto f = core_.AsyncGetContainedBlobs(data_, PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  const std::unordered_set<std::string> copies(f->blob_names_.begin(),
                                               f->blob_names_.end());
  std::vector<core::MultiDelKey> keys;
  for (const OldFile &file : files) {
    std::vector<OldPage> pages;
    const int rc = ListOldPages(file, &pages);
    if (rc != 0) return rc;
    for (const OldPage &p : pages) {
      const std::string name = PageName(p.ino, p.page);
      if (copies.count(name) == 0) continue;
      // Only one batch has two copies, so reading them costs little. If the old
      // one can't be read, the other may be the only good one.
      std::string blob;
      if (ReadBlob(p.tag, std::to_string(p.page), &blob) != 0) continue;
      keys.push_back(core::MultiDelKey{data_, name});
    }
  }
  if (keys.empty()) return 0;
  *dropped = keys.size();
  const int rc = DeleteKeys(&keys);
  return rc != 0 ? rc : SyncData();
}

int Store::CopyOldPage(const OldPage &p, u64 *bytes) {
  std::string blob;
  const int rc = ReadBlob(p.tag, std::to_string(p.page), &blob);
  *bytes = blob.size();
  if (rc == ENOENT) return 0;  // holds no bytes: a hole in either layout
  if (rc != 0) return rc;
  if (blob.empty()) return 0;
  // Whole: an attempt cut short before may have left a part of it.
  return CoreErrno(core_.PutBlob(data_, PageName(p.ino, p.page), 0,
                                 blob.size(), blob.data(), -1.0f, nullptr,
                                 core::kCtePutReplace, PoolQuery::Local()));
}

int Store::DeleteOldPages(const std::vector<OldPage> &pages) {
  std::vector<core::MultiDelKey> keys;
  keys.reserve(pages.size());
  for (const OldPage &p : pages) {
    keys.push_back(core::MultiDelKey{p.tag, std::to_string(p.page)});
  }
  return DeleteKeys(&keys);
}

int Store::DeleteOldTag(u64 ino) {
  auto d = core_.AsyncDelTag(name_ + "/d/" + std::to_string(ino),
                             PoolQuery::Local());
  d.Wait();
  return CoreErrno(d->GetReturnCode());
}

int Store::FreeBytes(u64 *bytes, u64 *total) {
  auto f = core_.AsyncGetCapacity(PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  *bytes = f->remaining_capacity_;
  if (total != nullptr) *total = f->total_capacity_;
  return 0;
}

int Store::PendingDataError() {
  const clio::run::u32 rc = core_.CachedTagError(data_);
  return rc == 0 ? 0 : CoreErrno(rc);
}

}  // namespace clio::cte::single_fs
