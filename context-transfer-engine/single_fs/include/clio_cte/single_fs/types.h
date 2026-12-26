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
 * @file types.h
 * single_fs (FUSE-oriented; see filesystem/single.md section 9): the
 * namespace's items, the redo records that change them, and their
 * encodings. The namespace lives in the FUSE daemon as a memory-bounded
 * cache of per-item CTE blobs; the journal orders every change.
 */

#ifndef CLIO_CTE_SINGLE_FS_TYPES_H_
#define CLIO_CTE_SINGLE_FS_TYPES_H_

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include <clio_cte/single_fs/format.h>

namespace clio::cte::single_fs {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using clio::cte::single_fs::format::Reader;
using clio::cte::single_fs::format::Writer;

/** Inode types (st_mode format bits are derived from these). */
inline constexpr u32 kTypeFile = 1;
inline constexpr u32 kTypeDir = 2;
inline constexpr u32 kTypeSymlink = 3;

/** The root directory's inode number (FUSE_ROOT_ID). */
inline constexpr u64 kRootIno = 1;
/** Longest name component (NAME_MAX). */
inline constexpr u32 kMaxName = 255;
/** Longest symlink target (PATH_MAX - 1). */
inline constexpr u32 kMaxTarget = 4095;
/** Largest xattr value (XATTR_SIZE_MAX). */
inline constexpr u32 kMaxXattrValue = 65536;
/** File data page size: one CTE blob per page. */
inline constexpr u64 kPageSize = u64(1) << 20;
/** Entries a directory block holds before it splits. */
inline constexpr u32 kSplitEntries = 1024;
/** Deepest a directory block can split (2^24 blocks). */
inline constexpr u32 kMaxDirDepth = 24;
/** hw value: the file's stale extent is not known (see single.md I4). */
inline constexpr u64 kHwUnknown = ~u64(0);

/** Attributes of one inode, as FUSE reports them. */
struct Attr {
  u64 ino = 0;
  u32 type = 0;
  u32 mode = 0;   ///< permission bits
  u32 uid = 0;
  u32 gid = 0;
  u32 nlink = 0;
  u64 size = 0;   ///< files: bytes; symlinks: target length
  u64 atime = 0;  ///< ns
  u64 mtime = 0;
  u64 ctime = 0;
};

/**
 * One inode's durable state: what its blob holds. Runtime-only fields
 * (lookup counts, open counts, locks) live in the namespace's cache entry.
 */
struct InodeRec {
  Attr attr;
  u64 hw = kHwUnknown;   ///< stored bytes at or past size lie below hw
  u32 dir_depth0 = 0;    ///< directories: local depth of block 0
  std::string target;    ///< symlinks
  std::map<std::string, std::string> xattrs;
  u64 seq = 0;           ///< seq of the last record applied to it
  /** The superblock's crash count when this version was written: loaded
   *  after a later crash, its hw is not trusted (stray puts of the crashed
   *  run may lie past the size). */
  u64 crash_gen = 0;
};

/** One directory entry. */
struct Dirent {
  u64 ino = 0;
  u32 type = 0;
};

/**
 * One block of a directory (extendible hashing): block k at local depth d
 * holds the names whose hash satisfies hash mod 2^d == k. A block past
 * kSplitEntries splits into k and k + 2^d, both at depth d + 1.
 */
struct DirBlockRec {
  u32 depth = 0;
  std::unordered_map<std::string, Dirent> entries;
  u64 seq = 0;  ///< seq of the last record applied to it
};

/** Redo record types: each is complete (resulting values, not deltas). */
enum RecType : u32 {
  kRecCreate = 1,     ///< new inode `ino` (attr, target) + entry (parent, name)
  kRecLink = 2,       ///< entry (parent, name) -> ino; ino's nlink = attr.nlink
  kRecUnlink = 3,     ///< remove entry (parent, name) -> ino; nlink, or freed
  kRecRename = 4,     ///< (parent, name) -> (parent2, name2); displaces ino2
  kRecSetAttr = 5,    ///< ino's mode/uid/gid/times = attr (resulting values)
  kRecSize = 6,       ///< ino's size = attr.size, mtime = attr.mtime
  kRecTrim = 7,       ///< ino's hw = value (stale extent cleaned and synced)
  kRecSetXattr = 8,   ///< ino's xattr name = value
  kRecRmXattr = 9,    ///< remove ino's xattr name
  kRecRelease = 10,   ///< free ino (unlinked, no handle, no kernel reference)
  kRecSplit = 11,     ///< directory ino: block `value` splits (depth + 1)
};

/** Record flags. */
inline constexpr u32 kRecFlagFreed = 1;       ///< unlink/rename freed an inode
inline constexpr u32 kRecFlagNoReplace = 2;   ///< rename: RENAME_NOREPLACE
inline constexpr u32 kRecFlagExchange = 4;    ///< rename: RENAME_EXCHANGE

/** One redo record. */
struct Rec {
  u32 type = 0;
  u32 flags = 0;
  u64 seq = 0;
  u64 ino = 0;       ///< subject inode
  u64 parent = 0;    ///< entry's directory
  u64 parent2 = 0;   ///< rename destination directory
  u64 ino2 = 0;      ///< rename: the displaced inode (0: none)
  u32 nlink2 = 0;    ///< rename: the displaced inode's resulting nlink
  u64 value = 0;     ///< trim: hw; split: block number
  Attr attr;         ///< resulting attributes
  std::string name;  ///< entry name; xattr name
  std::string name2; ///< rename destination name; symlink target; xattr value
};

/**
 * Append a record's encoding.
 * @param r the record
 * @param out the buffer appended to
 */
void EncodeRec(const Rec &r, std::string *out);

/**
 * Decode one record.
 * @param rd the reader, positioned at a record
 * @param r receives it
 * @return false when the bytes do not hold a whole record
 */
bool DecodeRec(Reader *rd, Rec *r);

/**
 * Encode an inode for its blob (with a checksum).
 * @param in the inode
 * @param out receives the bytes
 */
void EncodeInode(const InodeRec &in, std::string *out);

/**
 * Decode an inode blob.
 * @param blob the bytes
 * @param in receives it
 * @return false when torn or malformed
 */
bool DecodeInode(const std::string &blob, InodeRec *in);

/**
 * Encode a directory block for its blob (with a checksum).
 * @param b the block
 * @param out receives the bytes
 */
void EncodeDirBlock(const DirBlockRec &b, std::string *out);

/**
 * Decode a directory block blob.
 * @param blob the bytes
 * @param b receives it
 * @return false when torn or malformed
 */
bool DecodeDirBlock(const std::string &blob, DirBlockRec *b);

/**
 * The placement hash of a name in a directory (FNV-1a, fixed across builds
 * and processes).
 * @param name the name
 * @return the hash
 */
u64 NameHash(const std::string &name);

/**
 * A readdir cookie: the name hash bit-reversed, so every directory block
 * covers one contiguous cookie range whatever the splits (a resumed listing
 * neither skips nor repeats an entry that did not move).
 * @param name the name
 * @return the cookie: below 2^63 (a positive loff_t), never 0, 1 or 2
 *         (the listing's start, ".", and "..")
 */
u64 DirCookie(const std::string &name);

/** The superblock: where recovery starts. */
/** Super::layout of a filesystem with one data tag per file (before the
 *  shared data tag): its pages are not where this version looks. */
inline constexpr u32 kLayoutTagPerFile = 0;
/** Super::layout: every file's pages in one shared data tag. */
inline constexpr u32 kLayoutSharedData = 1;
/** Super::layout: kLayoutSharedData, on a core whose metadata WAL may be
 *  WAL4 (#1615), which builds before it cannot read: they ignore its
 *  records and would mount a stale store. They refuse this value instead. */
inline constexpr u32 kLayoutSharedDataWal4 = 2;
/** Super::layout: file data is being moved from one tag per file into the
 *  shared tag (Fs::ConvertOldData). Only a build that can finish the move
 *  mounts it; the others refuse a layout above the one they know. */
inline constexpr u32 kLayoutConverting = 3;

struct Super {
  u64 gen = 0;          ///< larger is newer
  u64 written_back = 0; ///< W: every record <= W is in its items' blobs
  u64 next_ino = 2;     ///< ids below this are reserved (root is 1)
  u64 first_chunk = 0;  ///< first journal chunk that may hold records > W
  u64 crash_gen = 0;    ///< mounts that followed an unclean stop
  u32 clean = 0;        ///< 1: written by a clean unmount
  std::vector<u64> orphans;  ///< unlinked inodes still referenced at W
  /** Inodes freed at or before W whose blobs and data may not be deleted
   *  yet: recovery deletes them (the records freeing them may be gone). */
  std::vector<u64> frees;
  /** Where file data lives (kLayout*); a superblock written before the
   *  field existed decodes as kLayoutTagPerFile. */
  u32 layout = kLayoutSharedDataWal4;
  /** 1: the journal may hold chunks put while the core ran with
   *  fsync_mode "deferred", whose syncs promise nothing. Losing some of them
   *  with the runtime is then an accepted outcome. Encoded only when set:
   *  older versions reject a superblock with bytes they do not know, and
   *  would format the store again. */
  u32 deferred = 0;
};

/**
 * Encode a superblock.
 * @param s the superblock
 * @param out receives the bytes
 */
void EncodeSuper(const Super &s, std::string *out);

/** What DecodeSuper made of a superblock's bytes. */
enum class SuperState {
  kValid,
  kDamaged,  ///< torn or altered: the checksum does not match
  kNewer,    ///< whole, but with fields this version does not know
};

/**
 * Decode a superblock.
 * @param blob the bytes
 * @param s receives it (kNewer: only its generation)
 * @return what the bytes are
 */
SuperState DecodeSuper(const std::string &blob, Super *s);

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_TYPES_H_
