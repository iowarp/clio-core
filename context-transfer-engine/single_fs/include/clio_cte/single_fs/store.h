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
 * journal is numbered chunks; file data is one shared tag of 1 MiB pages
 * named "<ino>.<page>" (no tag to create or delete per file).
 * Every call is synchronous (the FUSE daemon's threads block on it).
 */

#ifndef CLIO_CTE_SINGLE_FS_STORE_H_
#define CLIO_CTE_SINGLE_FS_STORE_H_

#include <atomic>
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

/** Pages [first, last) of one file. */
struct PageRange {
  u64 ino = 0;
  u64 first = 0;
  u64 last = 0;
};

class Store {
 public:
  /** A put or data sync found no space, and none has been seen since: what is
   *  written now comes out of the core's reserve. */
  bool Full() const { return full_.load(std::memory_order_relaxed); }
  /** Note that the store is full. */
  void SetFull() {
    full_.store(true, std::memory_order_relaxed);
    admit_limit_.store(0, std::memory_order_relaxed);
  }
  /**
   * Ask the core for its free space, and end Full() if there is some again.
   * What is admitted but not yet written is not in the core's count, so it is
   * taken off here.
   * @param written Admitted() when everything admitted until then had been
   *        applied and was about to be written back; the core holds it now
   *        (it need not be durable)
   * @return true if the store is not full (any more)
   */
  bool CheckRoom(clio::run::u64 written);
  /** @return bytes admitted since the store was opened */
  clio::run::u64 Admitted() const {
    return admitted_.load(std::memory_order_acquire);
  }
  /**
   * Whether half of what the last CheckRoom allowed is used up, so that a
   * write-back should make a new count before the rest is gone too.
   * @return true once per CheckRoom
   */
  bool RoomLow() {
    if (Admitted() < admit_low_.load(std::memory_order_relaxed)) return false;
    return !low_told_.exchange(true, std::memory_order_relaxed);
  }
  /** @return whether the last CheckRoom found plenty: a new count is all that
   *  RoomLow() then asks for, and nothing has to be freed soon */
  bool Roomy() const;
  /** @return the bytes the last CheckRoom allowed on top of what it counted */
  clio::run::u64 Granted() const {
    return granted_.load(std::memory_order_relaxed);
  }
  /**
   * Take room for a change that makes the store grow. A change of the
   * namespace is only written back later, so it is counted here when it is
   * made; data is counted too, or it would take the space of those changes.
   * @param bytes an upper bound of what it will occupy
   * @return false if CheckRoom must look at the store first
   */
  bool Admit(clio::run::u64 bytes) {
    if (Full()) return false;
    const clio::run::u64 end =
        admitted_.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
    if (end <= admit_limit_.load(std::memory_order_relaxed)) return true;
    admitted_.fetch_sub(bytes, std::memory_order_relaxed);
    return false;
  }
  /** @return whether Admit(bytes) would succeed now; takes nothing */
  bool HasRoom(clio::run::u64 bytes) const {
    return !Full() &&
           Admitted() + bytes <= admit_limit_.load(std::memory_order_relaxed);
  }

  /**
   * @param core the CTE core pool holding the filesystem
   * @param fs_name the filesystem's name (prefixes every tag)
   */
  Store(const clio::run::PoolId &core, const std::string &fs_name);

  /**
   * Bind the filesystem's tags (meta, journal and the shared data tag;
   * created on first use).
   * @return 0 or EIO
   */
  int Open();

  /**
   * Which runtime the store talks to. A put that was acknowledged but not yet
   * synced may be lost with its runtime, and the next runtime reports a clean
   * sync. So a sync only covers puts made under the same generation.
   * @return the runtime's generation; it changes when the runtime is replaced
   */
  static u64 Generation();

  /**
   * Whether the runtime the store last talked to still runs. Costs no
   * request.
   * @return false once its process is gone
   */
  static bool RuntimeAlive();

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
   * @param current the slot does hold the current version: replace it copy on
   *        write, so that a crash leaves one of the two whole
   * @return 0 or an errno
   */
  int WriteInode(const InodeRec &in, u32 slot, bool current = false);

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
   * @param current as for WriteInode
   * @return 0 or an errno
   */
  int WriteDirBlock(u64 dir, u64 block, const DirBlockRec &b, u32 slot,
                    bool current = false);

  /**
   * Delete both slots of an inode and of every block of a directory.
   * @param ino the inode
   * @param dir_blocks the directory's block numbers (empty for a file)
   */
  void DeleteItems(u64 ino, const std::vector<u64> &dir_blocks);

  /**
   * Make the items and superblocks written so far outlive every process.
   * @param flush also flush the drives; without, AllFlushed() is false until
   *        a later sync did
   * @return 0, or an errno when the metadata tag did not sync
   */
  int SyncMeta(bool flush = true);

  /** @return whether every SyncMeta(false) so far was followed by a sync that
   *  flushed the drives, whichever tag it was for (a commit round of the core
   *  covers everything written before it) */
  bool AllFlushed() const { return flushed_.load() >= handed_.load(); }

  /**
   * Have the core write a metadata snapshot now (one-shot FlushMetadata):
   * everything this store put so far is then in the snapshot, which builds
   * that cannot read the WAL's format still read.
   * @return 0, or an errno
   */
  int SnapshotCore();

  // ---- journal ----

  /**
   * Write journal chunk `no` (not durable until SyncJournal).
   * @param c the chunk (payload = encoded records)
   * @param frees a record in it frees space: on a full store it may use all of
   *        the core's reserve, others leave the last quarter
   * @return 0 or an errno
   */
  int PutChunk(const Chunk &c, bool frees);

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

  /**
   * Move a chunk out of the journal, to a blob "lost.<gen>.<chunk name>" of
   * the same tag, which replay ignores. A chunk that cannot be read is moved
   * as far as its bytes can be.
   * @param no the chunk
   * @param gen tells the moves of different mounts apart
   * @return 0 or an errno (the chunk is then still in the journal)
   */
  int SetAsideChunk(u64 no, u64 gen);

  /**
   * Ask the core whether a sync means durable.
   * @param deferred receives 1 when fsync_mode is "deferred", else 0
   * @return 0 or an errno
   */
  int SyncIsDeferred(u32 *deferred);

  /**
   * Make the journal chunks put so far outlive this daemon and the runtime.
   * @param flush also flush the drives, so they outlive a power loss
   * @return 0, or an errno when the journal tag did not sync
   */
  int SyncJournal(bool flush);

  // ---- superblock: two slots, the larger valid generation is current ----

  /** The superblock copies that are there but not usable. */
  struct BadSupers {
    u32 damaged = 0;    ///< copies whose checksum does not match
    u32 newer = 0;      ///< copies a newer version wrote
    u64 newer_gen = 0;  ///< the largest generation among those
  };

  /**
   * Read both superblock copies.
   * @param out receives the valid ones (0, 1 or 2)
   * @param bad receives what the other copies that exist are (or nullptr)
   * @return 0 or EIO
   */
  int ReadSupers(std::vector<Super> *out, BadSupers *bad = nullptr);

  /**
   * Whether this store never held a filesystem: no metadata, no journal and
   * no file data. What a first format leaves when it dies before its
   * superblock (the empty root) counts as never.
   * @param blank receives the answer
   * @return 0 or EIO
   */
  int IsBlank(bool *blank);

  /**
   * Write a superblock into slot gen % 2 (not durable until SyncMeta).
   * @param s the superblock
   * @return 0 or an errno
   */
  int WriteSuper(const Super &s);

  // ---- file data: one shared data tag, 1 MiB pages "<ino>.<page>" ----

  /**
   * Put bytes into one page.
   * @param ino the file
   * @param page the page number
   * @param off offset in the page
   * @param n byte count (off + n <= kPageSize)
   * @param src the bytes
   * @param flags put flags (kCtePutNewBlob: the page's first put)
   * @return 0 or an errno
   */
  int PutPage(u64 ino, u64 page, u64 off, u64 n, const char *src,
              u32 flags = 0);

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
   * Ask the cache below to load a page soon. Nothing waits for it, and
   * nothing depends on it.
   * @param ino the file
   * @param page the page number
   */
  void PrefetchPage(u64 ino, u64 page);

  /**
   * Zero the bytes of a page from `off` to its end (a no-op for a hole).
   * @param ino the file
   * @param page the page number
   * @param off first byte to zero
   * @return 0 or an errno
   */
  int ZeroPageTail(u64 ino, u64 page, u64 off);

  /**
   * Delete pages [first, last) of one file (absent pages are fine).
   * @param ino the file
   * @param first first page
   * @param last one past the last
   * @return 0, or an errno when the core refused a deletion
   */
  int DeletePages(u64 ino, u64 first, u64 last);

  /**
   * Delete page ranges of many files at once, batched into few core tasks
   * (the reaper frees many files per round).
   * @param ranges (ino, first page, one past the last page) triples
   * @return 0, or an errno when the core refused a deletion
   */
  int DeletePageRanges(const std::vector<PageRange> &ranges);

  /**
   * Scan the data tag once: for every file with a stored page, one past its
   * highest page number. Recovery's per-page cleanup uses it for files
   * whose stale extent is not known (stray puts of a crashed run).
   * @param out receives ino -> one past the highest stored page
   * @return 0 or EIO
   */
  int ListPageEnds(std::unordered_map<u64, u64> *out);

  /**
   * Make every completed put and delete of file data durable. The data tag
   * is shared by all files, so this covers every file's data.
   * @return 0 or an errno (ENOSPC for a full store)
   */
  int SyncData();

  /**
   * A flush of buffered file data that failed after its put returned (the
   * shm cache's sticky error on the data tag), left in place for the next
   * SyncData to take. Not attributable to one file: the tag is shared.
   * @return 0, or the errno the next SyncData will report
   */
  int PendingDataError();

  /**
   * The CTE client every store operation goes through. A layer above
   * single_fs (shm_singlefs) may connect it to the node's shared-memory
   * write-through cache before Mount, so page puts and gets run in this
   * process; single_fs itself never does.
   * @return the client (owned by this store)
   */
  clio::cte::core::Client *Core() { return &core_; }

  // ---- stores with one data tag per file (kLayoutTagPerFile) ----

  /** A file with a data tag of its own. */
  struct OldFile {
    u64 ino = 0;
    clio::cte::core::TagId tag;
  };
  /** One page in its file's own tag. */
  struct OldPage {
    clio::cte::core::TagId tag;
    u64 ino = 0;
    u64 page = 0;
  };
  /**
   * List the files that have a data tag of their own.
   * @param out receives them, by ascending inode number
   * @return 0 or EIO
   */
  int ListOldData(std::vector<OldFile> *out);
  /**
   * List the pages in a file's own tag.
   * @param file the file
   * @param out receives the pages (appended)
   * @return 0, or EIO (also for a blob that is not a page)
   */
  int ListOldPages(const OldFile &file, std::vector<OldPage> *out);
  /**
   * Read every page once and count those that can't be read, e.g. because a
   * device of the store is missing.
   * @param files the files to look at
   * @param bad receives the number of such pages
   * @param first receives one of them
   * @return 0 or EIO
   */
  int CountBadPages(const std::vector<OldFile> &files, u64 *bad,
                    OldPage *first);
  /**
   * Delete the copies in the shared tag of pages that still have their old one
   * and can be read there: what an unfinished batch left. Syncs the deletes.
   * @param files the files not converted yet
   * @param dropped receives the number of copies deleted
   * @return 0 or an errno
   */
  int DropPageCopies(const std::vector<OldFile> &files, u64 *dropped);
  /**
   * Copy a page from its file's own tag to the shared one, not synced.
   * @param p the page
   * @param bytes receives how many bytes it stores
   * @return 0 or an errno
   */
  int CopyOldPage(const OldPage &p, u64 *bytes);
  /**
   * Delete pages from their files' own tags. Their copies must be synced.
   * @param pages the pages
   * @return 0 or an errno
   */
  int DeleteOldPages(const std::vector<OldPage> &pages);
  /**
   * Delete a file's own data tag, after its pages. By name: a crash inside an
   * earlier delete can leave a name whose tag no longer knows it, and deleting
   * by id would leave that name behind, pointing to nothing.
   * @param ino the file's inode number
   * @return 0 or an errno
   */
  int DeleteOldTag(u64 ino);
  /**
   * Ask the core how much it can still store.
   * @param bytes receives it
   * @param total if not null, receives how much it stores in all
   * @return 0 or EIO
   */
  int FreeBytes(u64 *bytes, u64 *total = nullptr);

 private:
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
   * @param in_place overwrite the old bytes where they are (kCtePutInPlace),
   *        which works on a full store. Only for a blob whose old bytes no
   *        reader needs after a crash; each caller says why.
   * @param commit the blob is part of a commit (journal, superblock), which
   *        has to succeed before a full store can free anything: it may use
   *        all of the core's reserve, other items only most of it (#1686)
   * @return 0 or an errno
   */
  int WriteBlob(const clio::cte::core::TagId &tag, const std::string &name,
                const std::string &bytes, bool in_place, bool commit = false);

  std::atomic<bool> full_{false};  ///< see Full()
  std::atomic<clio::run::u64> admitted_{0};     ///< see Admitted()
  std::atomic<clio::run::u64> admit_limit_{0};  ///< admitted_ may reach this
  std::atomic<clio::run::u64> admit_low_{0};    ///< RoomLow() from here on
  std::atomic<bool> low_told_{false};           ///< RoomLow() said so already
  std::atomic<clio::run::u64> granted_{0};  ///< what the last CheckRoom allowed

  /**
   * The slow half of GetPage, after a GetBlob refused the range (rc 1): a
   * hole reads as zeros; a stored page is read up to its stored end and
   * zero-filled past it.
   * @param name the page blob
   * @param off offset in the page
   * @param n byte count
   * @param dst receives the bytes
   * @return 0 or EIO
   */
  int GetPageClipped(const std::string &name, u64 off, u64 n, char *dst);

  /**
   * Sync a tag.
   * @param tag the tag
   * @param flags more sync flags (kSyncHandOver)
   * @return 0 or an errno
   */
  int SyncTag(const clio::cte::core::TagId &tag, u32 flags = 0);
  std::atomic<u64> handed_{0};   ///< SyncMeta(false) calls that succeeded
  std::atomic<u64> flushed_{0};  ///< as many of them are on the drives

  /**
   * Delete a set of blobs: a few in parallel single deletes (each orders
   * only against its own blob's buffered writes), many as batched
   * MultiDelBlob tasks. An absent blob is not an error.
   * @param keys the blobs (consumed)
   * @return 0, or an errno when the core refused a deletion
   */
  int DeleteKeys(std::vector<clio::cte::core::MultiDelKey> *keys);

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
  /** The shared data tag: every file's pages. */
  clio::cte::core::TagId data_;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_STORE_H_
