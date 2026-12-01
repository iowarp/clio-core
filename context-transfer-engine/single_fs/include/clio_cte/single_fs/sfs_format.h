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
 * On-blob formats of the single_fs durable state (single_fs/DESIGN.md, 2.2):
 * journal chunks, checkpoints, the superblock, and the tag and blob names
 * they live under. This file is pure encoding: it does no I/O.
 *
 * Layout (all integers little-endian):
 *  - Journal chunk `j<chunk no, 16 hex>` in tag `sfs/<pool>/journal`:
 *      header (48 B): magic, version, chunk_no, first_seq, last_seq, nbytes,
 *      checksum (FNV-1a 64 of the payload); payload = op records, each the
 *      raw OpRec image of the segment's op log (8-byte aligned).
 *  - Checkpoint parts `c<seq, 16 hex>.<part>` in tag `sfs/<pool>/ckpt`: the
 *      encoded checkpoint is split into 1 MiB parts. Part 0 starts with the
 *      checkpoint header (44 B): magic, version, seq, id_next, instance,
 *      body_bytes, body_checksum; the body follows (see sfs_ns_repair_impl.h).
 *  - Superblock `super.0` / `super.1` in the same tag: 52 B, double-buffered.
 *      The valid one with the larger gen is current. It names the checkpoint
 *      (ckpt_seq, ckpt_parts) and the first journal chunk recovery must read.
 *  - File data: tag `sfs/<pool>/<inode id>`, 1 MiB page blobs named by
 *      decimal page index (see single_fs_client.h).
 */
#ifndef CLIO_CTE_SINGLE_FS_SFS_FORMAT_H_
#define CLIO_CTE_SINGLE_FS_SFS_FORMAT_H_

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
/** Magic of a checkpoint ("SFCK"). */
constexpr u32 kCkptMagic = 0x4B434653u;
/** Magic of a superblock ("SFSB"). */
constexpr u32 kSuperMagic = 0x42534653u;
/** Version of every format above. */
constexpr u32 kFormatVersion = 2;  // 2: inodes carry hw_
/** Bytes of a journal chunk header. */
constexpr size_t kChunkHeaderBytes = 48;
/** Bytes of a checkpoint header (the first part starts with it). */
constexpr size_t kCkptHeaderBytes = 44;
/** Bytes of a superblock. */
constexpr size_t kSuperBytes = 52;
/** Size of one checkpoint part blob. */
constexpr size_t kCkptPartBytes = size_t(1) << 20;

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

/** Header fields of one checkpoint. */
struct CkptHeader {
  u64 seq_ = 0;            ///< every record through this seq is in the body
  u64 id_next_ = 0;        ///< next local id counter
  u32 instance_ = 0;       ///< the id space it was minted in
  u64 body_bytes_ = 0;     ///< body length
  u64 body_checksum_ = 0;  ///< Checksum of the body
};

/**
 * Encode a checkpoint header.
 * @param h the header (body_bytes_ and body_checksum_ are set by the caller)
 * @param out receives the header bytes
 */
inline void EncodeCkptHeader(const CkptHeader &h, std::string *out) {
  out->clear();
  Writer w(out);
  w.U32(kCkptMagic);
  w.U32(kFormatVersion);
  w.U64(h.seq_);
  w.U64(h.id_next_);
  w.U32(h.instance_);
  w.U64(h.body_bytes_);
  w.U64(h.body_checksum_);
}

/**
 * Decode a checkpoint header and check the body it describes.
 * @param blob the checkpoint (header, then body)
 * @param h receives the header
 * @param body receives a pointer to the body
 * @return true when the magic, version, length and checksum all check out
 */
inline bool DecodeCkpt(const std::string &blob, CkptHeader *h,
                       const char **body) {
  Reader r(blob.data(), blob.size());
  u32 magic = 0;
  u32 version = 0;
  if (!r.U32(&magic) || !r.U32(&version) || magic != kCkptMagic ||
      version != kFormatVersion) {
    return false;
  }
  if (!r.U64(&h->seq_) || !r.U64(&h->id_next_) || !r.U32(&h->instance_) ||
      !r.U64(&h->body_bytes_) || !r.U64(&h->body_checksum_)) {
    return false;
  }
  // Trailing bytes are ignored (a checkpoint seq rewritten by a later
  // runtime keeps the old blob's tail when it is shorter; see DecodeChunk).
  if (h->body_bytes_ > r.Left()) return false;
  if (!r.Bytes(static_cast<size_t>(h->body_bytes_), body)) return false;
  return Checksum(*body, static_cast<size_t>(h->body_bytes_)) ==
         h->body_checksum_;
}

/** The superblock: which checkpoint is current and where the journal starts. */
struct SuperBlock {
  u64 gen_ = 0;           ///< increases with every write; the larger is current
  u64 ckpt_seq_ = 0;      ///< seq of the current checkpoint (0: none)
  u32 ckpt_parts_ = 0;    ///< parts of the current checkpoint
  u64 ckpt_bytes_ = 0;    ///< total bytes of the current checkpoint
  u64 first_chunk_ = 0;   ///< first journal chunk recovery reads
};

/**
 * Encode a superblock (fixed size).
 * @param sb the superblock
 * @param out receives kSuperBytes bytes
 */
inline void EncodeSuper(const SuperBlock &sb, std::string *out) {
  out->clear();
  Writer w(out);
  w.U32(kSuperMagic);
  w.U32(kFormatVersion);
  w.U64(sb.gen_);
  w.U64(sb.ckpt_seq_);
  w.U32(sb.ckpt_parts_);
  w.U64(sb.ckpt_bytes_);
  w.U64(sb.first_chunk_);
  w.U64(Checksum(out->data(), out->size()));
}

/**
 * Decode and verify a superblock.
 * @param blob the blob read back
 * @param sb receives the superblock
 * @return true when it is a whole, checksummed superblock
 */
inline bool DecodeSuper(const std::string &blob, SuperBlock *sb) {
  if (blob.size() != kSuperBytes) return false;
  Reader r(blob.data(), blob.size());
  u32 magic = 0;
  u32 version = 0;
  if (!r.U32(&magic) || !r.U32(&version) || magic != kSuperMagic ||
      version != kFormatVersion) {
    return false;
  }
  if (!r.U64(&sb->gen_) || !r.U64(&sb->ckpt_seq_) ||
      !r.U32(&sb->ckpt_parts_) || !r.U64(&sb->ckpt_bytes_) ||
      !r.U64(&sb->first_chunk_)) {
    return false;
  }
  u64 sum = 0;
  if (!r.U64(&sum)) return false;
  return Checksum(blob.data(), kSuperBytes - 8) == sum;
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

/**
 * Name of one checkpoint part blob.
 * @param seq the checkpoint's seq
 * @param part the part's index
 * @return "c" + 16 hex digits of seq + "." + the part index
 */
inline std::string CkptPartName(u64 seq, u32 part) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "c%016llx.%u",
                static_cast<unsigned long long>(seq), part);
  return buf;
}

/**
 * Name of one of the two superblock blobs.
 * @param slot 0 or 1
 * @return "super.<slot>"
 */
inline std::string SuperName(u32 slot) {
  return "super." + std::to_string(slot);
}

/**
 * Tag holding a pool's journal chunks.
 * @param pool the single_fs pool id as a u64
 * @return "sfs/<pool>/journal"
 */
inline std::string JournalTagName(u64 pool) {
  return "sfs/" + std::to_string(pool) + "/journal";
}

/**
 * Tag holding a pool's checkpoints and superblocks.
 * @param pool the single_fs pool id as a u64
 * @return "sfs/<pool>/ckpt"
 */
inline std::string CkptTagName(u64 pool) {
  return "sfs/" + std::to_string(pool) + "/ckpt";
}

/**
 * Tag holding one regular file's data pages.
 * @param pool the single_fs pool id as a u64
 * @param inode the file's inode id
 * @return "sfs/<pool>/<inode>"
 */
inline std::string DataTagName(u64 pool, u64 inode) {
  return "sfs/" + std::to_string(pool) + "/" + std::to_string(inode);
}

}  // namespace clio::cte::single_fs::format

#endif  // CLIO_CTE_SINGLE_FS_SFS_FORMAT_H_
