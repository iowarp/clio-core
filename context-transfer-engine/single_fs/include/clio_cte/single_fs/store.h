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
 * @file store.h
 * single_fs's view of the CTE: every durable byte of a filesystem goes
 * through this class. Items (inodes, directory blocks) are written to two
 * slots alternately, so a torn write leaves the previous version; the
 * journal is numbered chunks; file data is one tag per file of 1 MiB pages.
 * Every call is synchronous (the FUSE daemon's threads block on it).
 */

#ifndef CLIO_CTE_SINGLE_FS_STORE_H_
#define CLIO_CTE_SINGLE_FS_STORE_H_

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <clio_cte/core/core_client.h>
#include <clio_cte/single_fs/types.h>

namespace clio::cte::single_fs {

/** A journal chunk as read back. */
struct Chunk {
  u64 no = 0;
  u64 first_seq = 0;
  u64 last_seq = 0;
  std::string payload;  ///< encoded records
};

class Store {
 public:
  /**
   * @param core the CTE core pool holding the filesystem
   * @param fs_name the filesystem's name (prefixes every tag)
   */
  Store(const clio::run::PoolId &core, const std::string &fs_name);

  /**
   * Bind the filesystem's tags (created on first use).
   * @return 0 or EIO
   */
  int Open();

  // ---- items: two slots each; the newest valid slot is current ----

  /**
   * Read an inode's current version.
   * @param ino the inode
   * @param in receives it
   * @param slot receives the slot it came from (the next write goes to the
   *        other)
   * @return 0, ENOENT (no valid slot), or EIO
   */
  int ReadInode(u64 ino, InodeRec *in, u32 *slot);

  /**
   * Write an inode version into a slot (the one not holding its current
   * version). Not durable until SyncMeta.
   * @param in the inode
   * @param slot the slot (0 or 1)
   * @return 0 or an errno
   */
  int WriteInode(const InodeRec &in, u32 slot);

  /**
   * Read a directory block's current version.
   * @param dir the directory's inode
   * @param block the block number
   * @param b receives it
   * @param slot receives its slot
   * @return 0, ENOENT, or EIO
   */
  int ReadDirBlock(u64 dir, u64 block, DirBlockRec *b, u32 *slot);

  /**
   * Write a directory block version into a slot.
   * @param dir the directory's inode
   * @param block the block number
   * @param b the block
   * @param slot the slot
   * @return 0 or an errno
   */
  int WriteDirBlock(u64 dir, u64 block, const DirBlockRec &b, u32 slot);

  /**
   * Delete both slots of an inode and of every block of a directory.
   * @param ino the inode
   * @param dir_blocks the directory's block numbers (empty for a file)
   */
  void DeleteItems(u64 ino, const std::vector<u64> &dir_blocks);

  /** @return 0, or an errno when the metadata tag did not sync */
  int SyncMeta();

  // ---- journal ----

  /**
   * Write journal chunk `no` (not durable until SyncJournal).
   * @param c the chunk (payload = encoded records)
   * @return 0 or an errno
   */
  int PutChunk(const Chunk &c);

  /**
   * The chunk numbers on the core, ascending.
   * @param out receives them
   * @return 0 or EIO
   */
  int ListChunks(std::vector<u64> *out);

  /**
   * Read a chunk.
   * @param no the chunk number
   * @param c receives it
   * @return 0, ENOENT (absent), EBADMSG (torn), or EIO
   */
  int ReadChunk(u64 no, Chunk *c);

  /** Delete a chunk. @param no the chunk number */
  void DeleteChunk(u64 no);

  /** @return 0, or an errno when the journal tag did not sync */
  int SyncJournal();

  // ---- superblock: two slots, the larger valid generation is current ----

  /**
   * Read both superblock copies.
   * @param out receives the valid ones (0, 1 or 2)
   * @return 0 or EIO
   */
  int ReadSupers(std::vector<Super> *out);

  /**
   * Write a superblock into slot gen % 2 (not durable until SyncMeta).
   * @param s the superblock
   * @return 0 or an errno
   */
  int WriteSuper(const Super &s);

  // ---- file data: one tag per file, 1 MiB pages ----

  /**
   * Put bytes into one page.
   * @param ino the file
   * @param page the page number
   * @param off offset in the page
   * @param n byte count (off + n <= kPageSize)
   * @param src the bytes
   * @return 0 or an errno
   */
  int PutPage(u64 ino, u64 page, u64 off, u64 n, const char *src);

  /**
   * Read bytes of one page; missing bytes (a hole, or past the page's end)
   * read as zeros.
   * @param ino the file
   * @param page the page number
   * @param off offset in the page
   * @param n byte count
   * @param dst receives the bytes
   * @return 0 or EIO
   */
  int GetPage(u64 ino, u64 page, u64 off, u64 n, char *dst);

  /**
   * Zero the bytes of a page from `off` to its end (a no-op for a hole).
   * @param ino the file
   * @param page the page number
   * @param off first byte to zero
   * @return 0 or an errno
   */
  int ZeroPageTail(u64 ino, u64 page, u64 off);

  /**
   * Delete pages [first, last).
   * @param ino the file
   * @param first first page
   * @param last one past the last
   */
  void DeletePages(u64 ino, u64 first, u64 last);

  /**
   * Delete every stored page numbered >= first (the extent is not known).
   * @param ino the file
   * @param first first page
   * @return 0 or EIO
   */
  int DeletePagesFrom(u64 ino, u64 first);

  /**
   * Delete a file's data tag (all its pages).
   * @param ino the file
   * @return 0, or an errno when the core refused the deletion
   */
  int DeleteData(u64 ino);

  /**
   * Make a file's completed puts and deletes durable.
   * @param ino the file
   * @return 0 or an errno (ENOSPC for a full store)
   */
  int SyncData(u64 ino);

  /**
   * Wait until pages [first, last] of a file, put into the shm cache, have
   * landed below it, then report a flush of the file that failed. Leaves
   * the cache's error for the next SyncData. No durable sync.
   * @param ino the file
   * @param first first page index
   * @param last last page index
   * @return 0, ENOSPC (a full store) or EIO (a failed or stuck flush)
   */
  int LandPages(u64 ino, u64 first, u64 last);

  /**
   * The inode numbers that have a data tag (recovery's leak check).
   * @param out receives them
   * @return 0 or EIO
   */
  int ListDataInodes(std::vector<u64> *out);

  /**
   * The CTE client every store operation goes through. A layer above
   * single_fs (shm_singlefs) may connect it to the node's shared-memory
   * write-through cache before Mount, so page puts and gets run in this
   * process; single_fs itself never does.
   * @return the client (owned by this store)
   */
  clio::cte::core::Client *Core() { return &core_; }

 private:
  /**
   * The data tag of a file (created on first use, then cached).
   * @param ino the file
   * @param tag receives it
   * @return 0 or EIO
   */
  int DataTag(u64 ino, clio::cte::core::TagId *tag);

  /**
   * Read a blob whole.
   * @param tag the tag
   * @param name the blob
   * @param out receives the bytes
   * @return 0, ENOENT, or EIO
   */
  int ReadBlob(const clio::cte::core::TagId &tag, const std::string &name,
               std::string *out);

  /**
   * Replace a blob's bytes (truncated to the new length).
   * @param tag the tag
   * @param name the blob
   * @param bytes the new contents
   * @return 0 or an errno
   */
  int WriteBlob(const clio::cte::core::TagId &tag, const std::string &name,
                const std::string &bytes);

  /**
   * Sync a tag.
   * @param tag the tag
   * @return 0 or an errno
   */
  int SyncTag(const clio::cte::core::TagId &tag);

  /**
   * Map a core return code to an errno.
   * @param rc the core code
   * @return the errno
   */
  static int CoreErrno(clio::run::u32 rc);

  clio::cte::core::Client core_;
  std::string name_;
  clio::cte::core::TagId meta_;
  clio::cte::core::TagId journal_;
  std::mutex tags_mu_;
  /** Data tags in use (bounded: trimmed when it grows past kMaxCachedTags). */
  std::unordered_map<u64, clio::cte::core::TagId> data_tags_;
  static constexpr size_t kMaxCachedTags = 65536;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_STORE_H_
