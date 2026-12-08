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
 * @file format.h
 * Byte-level codecs single_fs stores with: a little-endian Writer/Reader,
 * the FNV-1a checksum, and journal chunk framing (header: magic, version,
 * chunk_no, first_seq, last_seq, nbytes, checksum; payload: redo records).
 * Item and superblock framing are in types.h/types.cc.
 */
#ifndef CLIO_CTE_SINGLE_FS_FORMAT_H_
#define CLIO_CTE_SINGLE_FS_FORMAT_H_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace clio::cte::single_fs::format {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

/** Magic of a journal chunk ("FJCK"). */
constexpr u32 kChunkMagic = 0x4B434A46u;
/** Journal chunk format version. */
constexpr u32 kFormatVersion = 3;


/** Append-only little-endian encoder. */
class Writer {
 public:
  /**
   * @param out the string the encoding is appended to
   */
  explicit Writer(std::string *out) : out_(out) {}

  /**
   * Append a 16-bit value.
   * @param v the value
   */
  void U16(u16 v) {
    for (unsigned i = 0; i < 2; ++i) {
      out_->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
  }

  /**
   * Append a 32-bit value.
   * @param v the value
   */
  void U32(u32 v) {
    for (unsigned i = 0; i < 4; ++i) {
      out_->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
  }

  /**
   * Append a 64-bit value.
   * @param v the value
   */
  void U64(u64 v) {
    for (unsigned i = 0; i < 8; ++i) {
      out_->push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
    }
  }

  /**
   * Append raw bytes.
   * @param p the bytes
   * @param n how many
   */
  void Bytes(const char *p, size_t n) { out_->append(p, n); }

 private:
  std::string *out_;  ///< receives the encoding
};

/** Bounds-checked little-endian decoder; a short read sets !Ok(). */
class Reader {
 public:
  /**
   * @param p the encoded bytes
   * @param n how many
   */
  Reader(const char *p, size_t n) : p_(p), n_(n) {}

  /** @return false once any read went past the end */
  bool Ok() const { return ok_; }

  /** @return bytes not read yet */
  size_t Left() const { return n_ - off_; }

  /**
   * Read a 16-bit value.
   * @param v receives it
   * @return false when out of bytes
   */
  bool U16(u16 *v) {
    u64 x = 0;
    if (!Take(2, &x)) return false;
    *v = static_cast<u16>(x);
    return true;
  }

  /**
   * Read a 32-bit value.
   * @param v receives it
   * @return false when out of bytes
   */
  bool U32(u32 *v) {
    u64 x = 0;
    if (!Take(4, &x)) return false;
    *v = static_cast<u32>(x);
    return true;
  }

  /**
   * Read a 64-bit value.
   * @param v receives it
   * @return false when out of bytes
   */
  bool U64(u64 *v) { return Take(8, v); }

  /**
   * Read n raw bytes without copying them.
   * @param n how many
   * @param out receives a pointer into the input
   * @return false when out of bytes
   */
  bool Bytes(size_t n, const char **out) {
    if (!Ok() || Left() < n) {
      ok_ = false;
      return false;
    }
    *out = p_ + off_;
    off_ += n;
    return true;
  }

 private:
  /**
   * Read a little-endian integer of `bytes` bytes.
   * @param bytes width (1 to 8)
   * @param v receives the value
   * @return false when out of bytes
   */
  bool Take(size_t bytes, u64 *v) {
    if (!Ok() || Left() < bytes) {
      ok_ = false;
      return false;
    }
    u64 x = 0;
    for (size_t i = 0; i < bytes; ++i) {
      x |= static_cast<u64>(static_cast<unsigned char>(p_[off_ + i])) << (8 * i);
    }
    off_ += bytes;
    *v = x;
    return true;
  }

  const char *p_;   ///< the encoded bytes
  size_t n_;        ///< their length
  size_t off_ = 0;  ///< read position
  bool ok_ = true;  ///< false once a read failed
};

/**
 * FNV-1a 64-bit checksum.
 * @param p the bytes
 * @param n how many
 * @return the checksum
 */
inline u64 Checksum(const char *p, size_t n) {
  u64 h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<unsigned char>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

/** Header fields of one journal chunk. */
struct ChunkHeader {
  u64 chunk_no_ = 0;    ///< position in the journal
  u64 first_seq_ = 0;   ///< seq of its first record
  u64 last_seq_ = 0;    ///< seq of its last record
  u64 nbytes_ = 0;      ///< payload length
  u64 checksum_ = 0;    ///< Checksum of the payload
};

/**
 * Encode a journal chunk: header, then the payload.
 * @param h the header (nbytes_ and checksum_ are computed here)
 * @param payload the op records
 * @param out receives the whole blob
 */
inline void EncodeChunk(ChunkHeader h, const std::string &payload,
                        std::string *out) {
  h.nbytes_ = payload.size();
  h.checksum_ = Checksum(payload.data(), payload.size());
  out->clear();
  Writer w(out);
  w.U32(kChunkMagic);
  w.U32(kFormatVersion);
  w.U64(h.chunk_no_);
  w.U64(h.first_seq_);
  w.U64(h.last_seq_);
  w.U64(h.nbytes_);
  w.U64(h.checksum_);
  w.Bytes(payload.data(), payload.size());
}

/**
 * Decode and verify a journal chunk blob.
 * @param blob the whole blob
 * @param h receives the header
 * @param payload receives a pointer to the op records inside blob
 * @return true when the magic, version, length and checksum all check out
 *         (bytes past the payload are ignored)
 */
inline bool DecodeChunk(const std::string &blob, ChunkHeader *h,
                        const char **payload) {
  Reader r(blob.data(), blob.size());
  u32 magic = 0;
  u32 version = 0;
  if (!r.U32(&magic) || !r.U32(&version) || magic != kChunkMagic ||
      version != kFormatVersion) {
    return false;
  }
  if (!r.U64(&h->chunk_no_) || !r.U64(&h->first_seq_) ||
      !r.U64(&h->last_seq_) || !r.U64(&h->nbytes_) ||
      !r.U64(&h->checksum_)) {
    return false;
  }
  // Trailing bytes are ignored: a chunk number torn by a crash is rewritten
  // by the next runtime, and the core keeps the old blob's tail when the
  // new chunk is shorter. The header and checksum decide validity.
  if (h->nbytes_ > r.Left()) return false;
  if (!r.Bytes(static_cast<size_t>(h->nbytes_), payload)) return false;
  return Checksum(*payload, static_cast<size_t>(h->nbytes_)) == h->checksum_;
}


/**
 * Name of a journal chunk blob.
 * @param no the chunk's position in the journal
 * @return "j" followed by 16 hex digits
 */
inline std::string ChunkName(u64 no) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "j%016llx",
                static_cast<unsigned long long>(no));
  return buf;
}

}  // namespace clio::cte::single_fs::format

#endif  // CLIO_CTE_SINGLE_FS_FORMAT_H_
