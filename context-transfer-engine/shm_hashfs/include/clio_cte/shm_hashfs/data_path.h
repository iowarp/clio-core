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
 * @file data_path.h
 * shm_hashfs: the file data path of a hash_fs volume run in the client
 * process (the FUSE daemon) against the node's shared-memory write-through
 * cache (core_shm_cache_writethru, pool 568), instead of through a hash_fs
 * Write/Read task per call.
 *
 * Write: each page goes into the local cache segment (one copy from the
 * caller's buffer, no task); the cache's flusher lands it at the page's
 * owner. The file's size is NOT raised at the inode's home per write: this
 * process remembers the end it wrote to and publishes it (after the pages
 * landed) on Publish -- close, fsync, and before a truncate through this
 * node. Until then this process reports max(home size, local end) for the
 * file, and other nodes see the size and bytes as of the last publish
 * (close-to-open).
 *
 * Read: each page from the local segment when it holds the range. A miss
 * of a file this process has unpublished writes of is a GetBlob task to the
 * local cache container (it waits for this node's buffered writes of the
 * page); any other miss is one hash_fs Read task for the rest of the range
 * (pages from their owners, or a dead owner's stand-in).
 */

#ifndef CLIO_CTE_SHM_HASHFS_DATA_PATH_H_
#define CLIO_CTE_SHM_HASHFS_DATA_PATH_H_

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include <clio_cte/hash_fs/hash_fs_client.h>

namespace clio::cte::shm_hashfs {

using clio::run::u32;
using clio::run::u64;

/** File data I/O for a hash_fs volume through the shm write-through cache. */
class DataPath {
 public:
  DataPath() = default;
  DataPath(const DataPath &) = delete;
  DataPath &operator=(const DataPath &) = delete;
  /** Stops the background retries (RetryLoop). */
  ~DataPath();

  /**
   * Bind to a hash_fs client whose pools are bound (Client::BindPools).
   * @param cfs the client (outlives this object)
   * @param self this node's container (Client::PoolShape)
   * @param count containers in the pool (Client::PoolShape)
   * @return true when its data client reached the shm cache segment; false
   *         means every page op takes the task path (still correct)
   */
  bool Bind(hash_fs::Client *cfs, u32 self, u32 count);

  /**
   * Write bytes of a file into the cache segment, page by page.
   * @param id the file's packed id
   * @param off file offset
   * @param data the bytes
   * @param size byte count
   * @param n receives the bytes written
   * @return 0, ENOSPC or EIO
   */
  int Write(u64 id, u64 off, const char *data, size_t size, u64 *n);

  /**
   * Read bytes of a file; holes (and bytes past the end) read as zeros.
   * @param id the file's packed id
   * @param off file offset
   * @param size byte count
   * @param dst destination of `size` bytes
   * @return 0 or EIO
   */
  int Read(u64 id, u64 off, size_t size, char *dst);

  /**
   * Write through the hash_fs task: the bytes are at the page owners, and the
   * home knows the size, when it returns. For a file that several nodes write.
   * Its ranks share pages, and the one that is ahead of the others shares with
   * nobody: buffered, it runs away from them (3-7x) and fills the segment they
   * all need.
   * @param id file
   * @param off file offset
   * @param data source bytes
   * @param size byte count
   * @param n receives the bytes written
   * @return 0 or an errno
   */
  int WriteDirect(u64 id, u64 off, const char *data, size_t size, u64 *n);

  /**
   * Land the file's buffered pages at their owners, then raise its size and
   * mtime at its home to what this process wrote. No-op when nothing is
   * unpublished. On failure the size stays unpublished: the next Publish
   * sends it again, and so does a background thread until one succeeds (the
   * caller may have been the file's last close).
   * Returns only once every publish of the file that started
   * before this one finished sending has finished too, so a truncate after
   * it cannot be undone by one of them (#1658). Publishes started later are
   * not waited for: a thread publishing in a loop cannot starve it.
   * @param id the file's packed id
   * @return 0; an errno when pages did not land; a negative errno when they
   *         did and only the size could not be recorded: nothing is lost, it
   *         stays pending and goes out with the next publish
   */
  int Publish(u64 id);

  /**
   * Raise attributes the home reported to what this process wrote and has
   * not yet published.
   * @param id the file's packed id
   * @param size in: the home's size; out: the larger of it and the local end
   * @param mtime_ns in/out: likewise for the modification time
   */
  void Adjust(u64 id, u64 *size, u64 *mtime_ns);

  /**
   * Forget the unpublished end of a file truncated through this node (the
   * truncate, after a Publish, set the size at the home).
   * @param id the file's packed id
   */
  void Truncated(u64 id);

 private:
  /** What this process wrote to one file and has not published. */
  struct Pending {
    u64 end = 0;     ///< highest byte offset written + 1
    u64 mtime = 0;   ///< wall-clock ns of the last write
    u64 gen = 0;     ///< bumped per write (a publish erases only its own)
    /** The file's shrink generation as this process knew it at the first
     *  of these writes (the truncate fence of their publish; #1662). */
    u64 fence = 0;
  };

  /** known_gen_ is cleared past this many files (it only saves probes). */
  static constexpr size_t kMaxKnownGens = 1 << 16;

  /** Pause between background retries of failed publishes (ms). */
  static constexpr int kRetryPeriodMs = 1000;

  /**
   * One attempt of Publish.
   * @param id the file's packed id
   * @return 0 or an errno
   */
  int PublishOnce(u64 id);

  /**
   * Have the background thread publish a file until it succeeds; starts the
   * thread on first use.
   * @param id the file's packed id
   */
  void RetryLater(u64 id);

  /** Background thread: publish the files of retry_ every kRetryPeriodMs. */
  void RetryLoop();

  /**
   * Read through the hash_fs Read task (which routes to a dead owner's
   * stand-in), after publishing what this process wrote.
   * @param id the file's packed id
   * @param off file offset
   * @param size byte count
   * @param dst destination of `size` bytes (zeros past the size)
   * @return 0 or an errno
   */
  int ReadViaTask(u64 id, u64 off, size_t size, char *dst);

  /**
   * Write through the hash_fs Write task, after publishing what this process
   * wrote.
   * @param id the file's packed id
   * @param off file offset
   * @param size byte count, within one page
   * @param data source bytes
   * @return 0 or an errno; EHOSTDOWN if the page may only be on a node that is
   *         down and this write needs what is in it
   */
  int WriteViaTask(u64 id, u64 off, size_t size, const char *data);

  /**
   * Note a successful write of [off, end).
   * @param id the file's packed id
   * @param end offset past the last byte written
   */
  void NoteWritten(u64 id, u64 end);

  /**
   * @param id the file's packed id
   * @return true when this process holds unpublished writes of the file
   */
  bool HasPending(u64 id);

  /**
   * Where a page's put or get goes when the segment can't take it: this node's
   * cache container. While this node is cut off from most others, a page it
   * owns names it by its id instead of Local(): that marks the request as sent
   * to the owner, which refuses it then.
   * @param tag the file's tag
   * @param page the page's blob name
   */
  clio::run::PoolQuery CacheQuery(const clio::cte::core::TagId &tag,
                                  const std::string &page);
  /**
   * Where to read a page this process has no unlanded bytes of: its home's
   * cache container, which sees every write acknowledged there.
   * @param tag the file's tag
   * @param page the page's blob name
   */
  clio::run::PoolQuery ReadQuery(const clio::cte::core::TagId &tag,
                                 const std::string &page);

  hash_fs::Client *cfs_ = nullptr;
  u32 me_ = 0;      ///< this node
  u32 nodes_ = 1;   ///< how many there are
  bool fill_reads_ = false;  ///< segment misses fill whole pages here
  std::mutex mu_;
  std::unordered_map<u64, Pending> pending_;
  /** Ticket of the next Publish (all files; monotonic, under mu_). */
  u64 next_ticket_ = 0;
  /** Per file, tickets of publishes whose size advance is on its way. */
  std::unordered_map<u64, std::set<u64>> publishing_;
  std::condition_variable published_cv_;  ///< a publish finished (mu_)
  /** Nonzero shrink generations the files' homes last reported (mu_). */
  std::unordered_map<u64, u64> known_gen_;
  std::unordered_set<u64> retry_;    ///< files whose publish failed (mu_)
  std::condition_variable retry_cv_;  ///< wakes RetryLoop (mu_)
  bool stop_ = false;                 ///< RetryLoop must end (mu_)
  std::thread retry_thread_;          ///< runs RetryLoop once needed (mu_)
};

}  // namespace clio::cte::shm_hashfs

#endif  // CLIO_CTE_SHM_HASHFS_DATA_PATH_H_
