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

#include <clio_cte/single_fs/types.h>

namespace clio::cte::single_fs {

namespace {

using clio::cte::single_fs::format::Checksum;

constexpr u32 kRecMagic = 0x31524653u;    ///< "SFR1"
constexpr u32 kInodeMagic = 0x31494653u;  ///< "SFI1"
constexpr u32 kBlockMagic = 0x31444653u;  ///< "SFD1"
constexpr u32 kSuperMagic = 0x31534653u;  ///< "SFS1"

/** Append a length-prefixed string. */
void Str(Writer *w, const std::string &s) {
  w->U32(static_cast<u32>(s.size()));
  w->Bytes(s.data(), s.size());
}

/** Read a length-prefixed string. */
bool Str(Reader *r, std::string *s) {
  u32 n = 0;
  const char *p = nullptr;
  if (!r->U32(&n) || !r->Bytes(n, &p)) return false;
  s->assign(p, n);
  return true;
}

void PutAttr(Writer *w, const Attr &a) {
  w->U64(a.ino);
  w->U32(a.type);
  w->U32(a.mode);
  w->U32(a.uid);
  w->U32(a.gid);
  w->U32(a.nlink);
  w->U64(a.size);
  w->U64(a.atime);
  w->U64(a.mtime);
  w->U64(a.ctime);
}

bool GetAttr(Reader *r, Attr *a) {
  return r->U64(&a->ino) && r->U32(&a->type) && r->U32(&a->mode) &&
         r->U32(&a->uid) && r->U32(&a->gid) && r->U32(&a->nlink) &&
         r->U64(&a->size) && r->U64(&a->atime) && r->U64(&a->mtime) &&
         r->U64(&a->ctime);
}

/**
 * Frame a payload: magic, length, payload, checksum. A blob is valid only
 * when all four agree, so a torn or stale-tailed blob is detected.
 * @param magic the item's magic
 * @param payload the encoded item
 * @param out receives the framed bytes
 */
void Frame(u32 magic, const std::string &payload, std::string *out) {
  out->clear();
  Writer w(out);
  w.U32(magic);
  w.U32(static_cast<u32>(payload.size()));
  w.Bytes(payload.data(), payload.size());
  w.U64(Checksum(payload.data(), payload.size()));
}

/**
 * Check a frame and expose its payload.
 * @param blob the framed bytes
 * @param magic the expected magic
 * @param payload receives the payload
 * @return false when the frame is torn or of another kind
 */
bool Unframe(const std::string &blob, u32 magic, std::string *payload) {
  Reader r(blob.data(), blob.size());
  u32 m = 0;
  u32 n = 0;
  const char *p = nullptr;
  u64 sum = 0;
  if (!r.U32(&m) || m != magic || !r.U32(&n) || !r.Bytes(n, &p) ||
      !r.U64(&sum) || Checksum(p, n) != sum) {
    return false;
  }
  payload->assign(p, n);
  return true;
}

}  // namespace

void EncodeRec(const Rec &r, std::string *out) {
  std::string body;
  Writer w(&body);
  w.U32(r.type);
  w.U32(r.flags);
  w.U64(r.seq);
  w.U64(r.ino);
  w.U64(r.parent);
  w.U64(r.parent2);
  w.U64(r.ino2);
  w.U32(r.nlink2);
  w.U64(r.value);
  PutAttr(&w, r.attr);
  Str(&w, r.name);
  Str(&w, r.name2);
  Writer o(out);
  o.U32(kRecMagic);
  o.U32(static_cast<u32>(body.size()));
  o.Bytes(body.data(), body.size());
}

bool DecodeRec(Reader *rd, Rec *r) {
  u32 magic = 0;
  u32 n = 0;
  const char *p = nullptr;
  if (!rd->U32(&magic) || magic != kRecMagic || !rd->U32(&n) ||
      !rd->Bytes(n, &p)) {
    return false;
  }
  Reader b(p, n);
  return b.U32(&r->type) && b.U32(&r->flags) && b.U64(&r->seq) &&
         b.U64(&r->ino) && b.U64(&r->parent) && b.U64(&r->parent2) &&
         b.U64(&r->ino2) && b.U32(&r->nlink2) && b.U64(&r->value) &&
         GetAttr(&b, &r->attr) && Str(&b, &r->name) && Str(&b, &r->name2);
}

void EncodeInode(const InodeRec &in, std::string *out) {
  std::string body;
  Writer w(&body);
  PutAttr(&w, in.attr);
  w.U64(in.hw);
  w.U32(in.dir_depth0);
  w.U64(in.seq);
  w.U64(in.crash_gen);
  Str(&w, in.target);
  w.U32(static_cast<u32>(in.xattrs.size()));
  for (const auto &[k, v] : in.xattrs) {
    Str(&w, k);
    Str(&w, v);
  }
  Frame(kInodeMagic, body, out);
}

bool DecodeInode(const std::string &blob, InodeRec *in) {
  std::string body;
  if (!Unframe(blob, kInodeMagic, &body)) return false;
  Reader r(body.data(), body.size());
  u32 nx = 0;
  if (!GetAttr(&r, &in->attr) || !r.U64(&in->hw) || !r.U32(&in->dir_depth0) ||
      !r.U64(&in->seq) || !r.U64(&in->crash_gen) || !Str(&r, &in->target) ||
      !r.U32(&nx)) {
    return false;
  }
  in->xattrs.clear();
  for (u32 i = 0; i < nx; ++i) {
    std::string k;
    std::string v;
    if (!Str(&r, &k) || !Str(&r, &v)) return false;
    in->xattrs.emplace(std::move(k), std::move(v));
  }
  return r.Left() == 0;
}

void EncodeDirBlock(const DirBlockRec &b, std::string *out) {
  std::string body;
  Writer w(&body);
  w.U32(b.depth);
  w.U64(b.seq);
  w.U32(static_cast<u32>(b.entries.size()));
  for (const auto &[name, e] : b.entries) {
    Str(&w, name);
    w.U64(e.ino);
    w.U32(e.type);
  }
  Frame(kBlockMagic, body, out);
}

bool DecodeDirBlock(const std::string &blob, DirBlockRec *b) {
  std::string body;
  if (!Unframe(blob, kBlockMagic, &body)) return false;
  Reader r(body.data(), body.size());
  u32 n = 0;
  if (!r.U32(&b->depth) || !r.U64(&b->seq) || !r.U32(&n)) return false;
  b->entries.clear();
  b->entries.reserve(n);
  for (u32 i = 0; i < n; ++i) {
    std::string name;
    Dirent e;
    if (!Str(&r, &name) || !r.U64(&e.ino) || !r.U32(&e.type)) return false;
    b->entries.emplace(std::move(name), e);
  }
  return r.Left() == 0;
}

u64 NameHash(const std::string &name) {
  return Checksum(name.data(), name.size());
}

u64 DirCookie(const std::string &name) {
  u64 h = NameHash(name);
  u64 r = 0;
  for (int i = 0; i < 64; ++i) {
    r = (r << 1) | (h & 1u);
    h >>= 1;
  }
  // 63 bits: FUSE and the VFS carry directory offsets as signed loff_t,
  // and a negative one would read as "start over".
  r >>= 1;
  return r < 3 ? r + 3 : r;
}

void EncodeSuper(const Super &s, std::string *out) {
  std::string body;
  Writer w(&body);
  w.U64(s.gen);
  w.U64(s.written_back);
  w.U64(s.next_ino);
  w.U64(s.first_chunk);
  w.U64(s.crash_gen);
  w.U32(s.clean);
  w.U32(static_cast<u32>(s.orphans.size()));
  for (const u64 o : s.orphans) w.U64(o);
  w.U32(static_cast<u32>(s.frees.size()));
  for (const u64 f : s.frees) w.U64(f);
  w.U32(s.layout);
  if (s.deferred != 0) w.U32(s.deferred);
  Frame(kSuperMagic, body, out);
}

/**
 * Decode a superblock's fields.
 * @param body the unframed bytes
 * @param s receives them
 * @return false when the bytes are not exactly the known fields
 */
static bool DecodeSuperBody(const std::string &body, Super *s) {
  Reader r(body.data(), body.size());
  u32 n = 0;
  if (!r.U64(&s->gen) || !r.U64(&s->written_back) || !r.U64(&s->next_ino) ||
      !r.U64(&s->first_chunk) || !r.U64(&s->crash_gen) || !r.U32(&s->clean) ||
      !r.U32(&n)) {
    return false;
  }
  s->orphans.clear();
  for (u32 i = 0; i < n; ++i) {
    u64 o = 0;
    if (!r.U64(&o)) return false;
    s->orphans.push_back(o);
  }
  s->frees.clear();
  if (!r.U32(&n)) return false;
  for (u32 i = 0; i < n; ++i) {
    u64 f = 0;
    if (!r.U64(&f)) return false;
    s->frees.push_back(f);
  }
  s->layout = kLayoutTagPerFile;  // older superblocks end here
  if (r.Left() > 0 && !r.U32(&s->layout)) return false;
  s->deferred = 0;  // absent: every journal sync was a real one
  if (r.Left() > 0 && !r.U32(&s->deferred)) return false;
  return r.Left() == 0;
}

SuperState DecodeSuper(const std::string &blob, Super *s) {
  std::string body;
  if (!Unframe(blob, kSuperMagic, &body)) return SuperState::kDamaged;
  if (DecodeSuperBody(body, s)) return SuperState::kValid;
  // The checksum matches, so these are the bytes a version wrote: one that
  // has more to say than this one. Every version starts with the generation.
  Reader r(body.data(), body.size());
  *s = Super();
  return r.U64(&s->gen) ? SuperState::kNewer : SuperState::kDamaged;
}

}  // namespace clio::cte::single_fs
