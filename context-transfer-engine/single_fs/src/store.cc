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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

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

/** Blob name of a file page. */
std::string PageName(u64 page) { return std::to_string(page); }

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
        {"/journal", &journal_}}) {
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
                     const std::string &bytes) {
  // Replace: the blob is exactly the new bytes (no old tail survives).
  const clio::run::u32 rc =
      core_.PutBlob(tag, name, 0, bytes.size(), bytes.data(), -1.0f, nullptr,
                    core::kCtePutReplace, PoolQuery::Local());
  return CoreErrno(rc);
}

int Store::SyncTag(const core::TagId &tag) {
  auto f = core_.AsyncSyncTag(tag, PoolQuery::Local());
  f.Wait();
  return CoreErrno(f->GetReturnCode());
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

int Store::WriteInode(const InodeRec &in, u32 slot) {
  std::string blob;
  EncodeInode(in, &blob);
  return WriteBlob(meta_, InodeName(in.attr.ino, slot), blob);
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

int Store::WriteDirBlock(u64 dir, u64 block, const DirBlockRec &b, u32 slot) {
  std::string blob;
  EncodeDirBlock(b, &blob);
  return WriteBlob(meta_, BlockName(dir, block, slot), blob);
}

void Store::DeleteItems(u64 ino, const std::vector<u64> &dir_blocks) {
  std::vector<std::string> names = {InodeName(ino, 0), InodeName(ino, 1)};
  for (const u64 b : dir_blocks) {
    names.push_back(BlockName(ino, b, 0));
    names.push_back(BlockName(ino, b, 1));
  }
  for (const std::string &n : names) {
    auto d = core_.AsyncDelBlob(meta_, n, PoolQuery::Local());
    d.Wait();  // an absent slot is fine
  }
}

int Store::SyncMeta() { return SyncTag(meta_); }

int Store::PutChunk(const Chunk &c) {
  fmt::ChunkHeader h;
  h.chunk_no_ = c.no;
  h.first_seq_ = c.first_seq;
  h.last_seq_ = c.last_seq;
  std::string blob;
  fmt::EncodeChunk(h, c.payload, &blob);
  return WriteBlob(journal_, fmt::ChunkName(c.no), blob);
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

int Store::SyncJournal() { return SyncTag(journal_); }

int Store::ReadSupers(std::vector<Super> *out) {
  out->clear();
  for (u32 s = 0; s < 2; ++s) {
    std::string blob;
    const int rc = ReadBlob(meta_, "super." + std::to_string(s), &blob);
    if (rc == EIO) return EIO;
    Super sb;
    if (rc == 0 && DecodeSuper(blob, &sb)) out->push_back(sb);
  }
  std::sort(out->begin(), out->end(),
            [](const Super &a, const Super &b) { return a.gen > b.gen; });
  return 0;
}

int Store::WriteSuper(const Super &s) {
  std::string blob;
  EncodeSuper(s, &blob);
  return WriteBlob(meta_, "super." + std::to_string(s.gen % 2), blob);
}

int Store::DataTag(u64 ino, core::TagId *tag) {
  {
    std::lock_guard<std::mutex> g(tags_mu_);
    auto it = data_tags_.find(ino);
    if (it != data_tags_.end()) {
      *tag = it->second;
      return 0;
    }
  }
  auto f = core_.AsyncGetOrCreateTag(name_ + "/d/" + std::to_string(ino),
                                     core::TagId::GetNull(), PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  std::lock_guard<std::mutex> g(tags_mu_);
  if (data_tags_.size() >= kMaxCachedTags) data_tags_.clear();
  data_tags_[ino] = f->tag_id_;
  *tag = f->tag_id_;
  return 0;
}

int Store::PutPage(u64 ino, u64 page, u64 off, u64 n, const char *src) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  return CoreErrno(core_.PutBlob(tag, PageName(page), off, n, src, -1.0f,
                                 nullptr, 0, PoolQuery::Local()));
}

int Store::GetPage(u64 ino, u64 page, u64 off, u64 n, char *dst) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  clio::run::u64 bsize = 0;
  const clio::run::u32 src =
      core_.GetBlobSize(tag, PageName(page), &bsize, PoolQuery::Local());
  if (src == 1) {  // a hole
    std::fill(dst, dst + n, 0);
    return 0;
  }
  if (src != 0) return EIO;
  const u64 avail = bsize > off ? std::min<u64>(n, bsize - off) : 0;
  if (avail > 0 && core_.GetBlob(tag, PageName(page), off, avail, dst, 0,
                                 nullptr, PoolQuery::Local()) != 0) {
    return EIO;
  }
  std::fill(dst + avail, dst + n, 0);
  return 0;
}

int Store::ZeroPageTail(u64 ino, u64 page, u64 off) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  clio::run::u64 bsize = 0;
  const clio::run::u32 src =
      core_.GetBlobSize(tag, PageName(page), &bsize, PoolQuery::Local());
  if (src == 1 || (src == 0 && bsize <= off)) return 0;
  if (src != 0) return EIO;
  const std::string zeros(bsize - off, '\0');
  return CoreErrno(core_.PutBlob(tag, PageName(page), off, zeros.size(),
                                 zeros.data(), -1.0f, nullptr, 0,
                                 PoolQuery::Local()));
}

void Store::DeletePages(u64 ino, u64 first, u64 last) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return;
  for (u64 p = first; p < last; ++p) {
    auto d = core_.AsyncDelBlob(tag, PageName(p), PoolQuery::Local());
    d.Wait();  // a page never written has no blob: fine
  }
}

int Store::DeletePagesFrom(u64 ino, u64 first) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  auto f = core_.AsyncGetContainedBlobs(tag, PoolQuery::Local());
  f.Wait();
  if (f->GetReturnCode() != 0) return EIO;
  for (const std::string &name : f->blob_names_) {
    char *e = nullptr;
    const unsigned long long p = std::strtoull(name.c_str(), &e, 10);
    if (name.empty() || e == nullptr || *e != '\0' || p < first) continue;
    auto d = core_.AsyncDelBlob(tag, name, PoolQuery::Local());
    d.Wait();
  }
  return 0;
}

int Store::DeleteData(u64 ino) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  auto d = core_.AsyncDelTag(tag, PoolQuery::Local());
  d.Wait();
  const clio::run::u32 rc = d->GetReturnCode();
  std::lock_guard<std::mutex> g(tags_mu_);
  data_tags_.erase(ino);
  return CoreErrno(rc);
}

int Store::SyncData(u64 ino) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  return SyncTag(tag);
}

int Store::LandPages(u64 ino, u64 first, u64 last) {
  core::TagId tag;
  if (DataTag(ino, &tag) != 0) return EIO;
  // Fails only when landing stops making progress this long (a stuck
  // flush), never because a large backlog is still draining.
  constexpr auto kStall = std::chrono::seconds(30);
  constexpr int kPollUs = 20;
  constexpr int kKickEveryPolls = 50;  // ~1 ms of polls between kicks
  for (u64 pg = first; pg <= last; ++pg) {
    const std::string name = PageName(pg);
    auto t_progress = std::chrono::steady_clock::now();
    clio::run::u32 seen = ~0u;
    for (int polls = 0;; ++polls) {
      const clio::run::u32 pending = core_.CachedPending(tag, name);
      if (pending == 0) break;
      if (pending < seen) {
        seen = pending;
        t_progress = std::chrono::steady_clock::now();
      }
      if (polls % kKickEveryPolls == 0) core_.KickCacheFlusher();
      if (std::chrono::steady_clock::now() - t_progress >= kStall) return EIO;
      std::this_thread::sleep_for(std::chrono::microseconds(kPollUs));
    }
  }
  const clio::run::u32 terr = core_.CachedTagError(tag);
  return terr == 0 ? 0 : CoreErrno(terr);
}

int Store::ListDataInodes(std::vector<u64> *out) {
  const std::string prefix = name_ + "/d/";
  auto q = core_.AsyncTagQuery("^" + prefix + "[0-9]+$", 0, PoolQuery::Local());
  q.Wait();
  if (q->GetReturnCode() != 0) return EIO;
  out->clear();
  for (const std::string &name : q->results_) {
    if (name.compare(0, prefix.size(), prefix) != 0) continue;
    out->push_back(std::stoull(name.substr(prefix.size())));
  }
  return 0;
}

}  // namespace clio::cte::single_fs
