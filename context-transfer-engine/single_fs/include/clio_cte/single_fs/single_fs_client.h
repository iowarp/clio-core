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
 * Client of the single_fs pool. The namespace is not reached through tasks:
 * Attach maps the node's shared-memory segment and returns a View that
 * clients use for every namespace operation. File data goes through the
 * node's core pool (the locator names it): one tag per regular file,
 * `sfs/<pool>/<inode id>`, with 1 MiB page blobs named by page index.
 */
#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/single_fs/sfs_ns.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::single_fs {

/** Size of one file data page blob. */
constexpr clio::run::u64 kSfsPageSize = clio::run::u64(1) << 20;

/** Client of one single_fs pool (one node's namespace and file data). */
class Client : public clio::run::ContainerClient {
 public:
  Client() { pool_id_ = clio::run::PoolId::GetNull(); }
  explicit Client(const clio::run::PoolId &pool_id) { pool_id_ = pool_id; }

  /** @return the bound pool id. */
  const clio::run::PoolId &GetPoolId() const { return pool_id_; }

#if CTP_IS_HOST
  /**
   * Create the single_fs pool.
   * @param pool_query where to create (use Dynamic)
   * @param pool_name pool name
   * @param custom_pool_id pool id to create
   * @param params namespace sizing and the core pool
   * @return creation future
   */
  clio::run::Future<CreateTask> AsyncCreate(
      const clio::run::PoolQuery &pool_query, const std::string &pool_name,
      const clio::run::PoolId &custom_pool_id, const SingleFsConfig &params) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        SingleFsConfig::chimod_lib_name, pool_name, custom_pool_id, this,
        params);
    pool_id_ = custom_pool_id;
    return ipc->Send(task);
  }

  /**
   * Wait until the journal is durable through a seq (a mutation's seq, or
   * the segment's PushedSeq). Completes with ETIMEDOUT after timeout_ms.
   * @param seq the seq to wait for
   * @param timeout_ms give up after this long
   * @return sync future; applied_ is valid after Wait()
   */
  clio::run::Future<SyncTask> AsyncSync(clio::run::u64 seq, double timeout_ms) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<SyncTask>(clio::run::CreateTaskId(), pool_id_,
                                       clio::run::PoolQuery::Local(), seq,
                                       timeout_ms);
    return ipc->Send(task);
  }

  /**
   * Send one namespace primitive to an instance (hash_fs's remote call).
   * The caller fills the op's arguments on the returned task's fields
   * before sending, so this only allocates: see NewNsOp / SendNsOp.
   * @param query where it runs (PoolQuery::Physical(node) for a node's
   *        instance)
   * @param op the NsOp
   * @return the task, not yet sent
   */
  clio::run::shared_ptr<NsOpTask> NewNsOp(const clio::run::PoolQuery &query,
                                       clio::run::u32 op) {
    auto *ipc = CLIO_CPU_IPC;
    return ipc->NewTask<NsOpTask>(clio::run::CreateTaskId(), pool_id_, query,
                                  op);
  }

  /**
   * Send a task made by NewNsOp.
   * @param task the filled task
   * @return its future
   */
  clio::run::Future<NsOpTask> SendNsOp(clio::run::shared_ptr<NsOpTask> task) {
    auto *ipc = CLIO_CPU_IPC;
    return ipc->Send(task);
  }

  /**
   * Periodic drain of the op log (the runtime's own task: it never completes).
   * @param period_us the drain period in microseconds
   * @return the periodic task's future (dropped by the caller)
   */
  clio::run::Future<DrainTask> AsyncDrain(double period_us) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<DrainTask>(clio::run::CreateTaskId(), pool_id_,
                                        clio::run::PoolQuery::Local());
    task->SetPeriod(period_us, clio::run::kMicro);
    task->SetFlags(TASK_PERIODIC);
    return ipc->Send(task);
  }
#endif  // CTP_IS_HOST

  /**
   * Map this pool's namespace segment on this node and bind the core pool
   * that holds its file data. The View is cached: the first successful call
   * attaches, later calls return the same View.
   * @return the mapped View, or null when the segment is not formatted yet
   *         (or this process has no metadata segment, e.g. a remote client)
   */
  std::shared_ptr<ns::View> Attach();

  // ---- file data (through the node's core pool) ----

  /**
   * Read up to n bytes of a regular file at an offset. Holes read as zeros;
   * a read past the size is short.
   * @param id the file's inode id
   * @param off byte offset
   * @param buf receives the bytes
   * @param n most bytes to read
   * @return bytes read (0 at or past the end), or -errno
   */
  std::int64_t Read(clio::run::u64 id, clio::run::u64 off, char *buf,
                    size_t n);

  /**
   * Write bytes of a regular file at an offset (single_fs/DESIGN.md, 2.3).
   * A write wholly inside the size takes no lock: it puts its pages, then
   * logs the mtime. A write that extends the file takes the file's size
   * lock, re-reads the size, cleans the stale extent past it (durably),
   * logs a size reservation of off+n, releases the lock, and only then puts
   * its pages; a short or failed write gives the reservation back (only if
   * nobody changed the size since). A concurrent extending writer therefore
   * never cleans bytes another writer is putting (#1441).
   * @param id the file's inode id
   * @param off byte offset
   * @param buf the bytes
   * @param n how many
   * @return bytes written, or -errno
   */
  std::int64_t Write(clio::run::u64 id, clio::run::u64 off, const char *buf,
                     size_t n);

  /**
   * O_APPEND write: under the file's size lock, write at its current size.
   * @param id the file's inode id
   * @param buf the bytes
   * @param n how many
   * @return bytes written, or -errno
   */
  std::int64_t Append(clio::run::u64 id, const char *buf, size_t n);

  /**
   * Truncate a regular file under its size lock. A shrink is logged (it
   * leaves a pending trim, hw_ > size), whole pages past it are deleted, the
   * tail of the last page is zeroed, the data tag is synced, and the trim is
   * logged as done. A growth first cleans the stale extent (as Write does).
   * @param id the file's inode id
   * @param size the new size
   * @return 0, or an errno
   */
  int Truncate(clio::run::u64 id, clio::run::u64 size);

  /**
   * fallocate(2) without KEEP_SIZE: extend the file to `end` (zeros) if it
   * is shorter, as an extending write does, with no data put.
   * @param id the file's inode id
   * @param end the new end of the file
   * @return 0, or an errno
   */
  int Allocate(clio::run::u64 id, clio::run::u64 end);

  /**
   * Make the bytes past the file's current size read as zeros, durably, so
   * a growth may be logged (takes the size lock itself). Kept for callers
   * that grow a file by other means; Write, Truncate and Allocate do this
   * under the lock already.
   * @param id the file's inode id
   * @param old_size unused bound (the size is re-read under the lock)
   * @param to the growth's end (no-op unless above old_size)
   * @return 0, or an errno
   */
  int PrepareGrow(clio::run::u64 id, clio::run::u64 old_size,
                  clio::run::u64 to);

  /**
   * fsync(2) of a regular file: its data is durable at the core, then the
   * journal is durable through the file's last change.
   * @param id the file's inode id
   * @return 0, or an errno
   */
  int Fsync(clio::run::u64 id);

  /**
   * fsync(2) of a directory: the journal is durable through the directory's
   * last change.
   * @param id the directory's inode id
   * @return 0, or an errno
   */
  int FsyncDir(clio::run::u64 id);

 private:
  /** The data tags this client has resolved, shared by copies of the client. */
  struct TagCache {
    std::mutex mu_;
    std::unordered_map<clio::run::u64, clio::cte::core::TagId> tags_;
  };

  /**
   * Make the journal durable through a seq.
   * @param seq the seq
   * @return 0, or an errno
   */
  int SyncSeq(clio::run::u64 seq);
  /**
   * The data tag of a file, getting it from the core (created on first use).
   * @param id the file's inode id
   * @param rc receives 0, or an errno
   * @return the tag (null on failure)
   */
  clio::cte::core::TagId DataTag(clio::run::u64 id, int *rc);
  /**
   * Read one page's slice; a missing page or missing bytes read as zeros.
   * @param tag the file's tag
   * @param page the page index
   * @param page_off offset within the page
   * @param n bytes wanted
   * @param dst receives them
   * @return 0, or an errno
   */
  int ReadPage(const clio::cte::core::TagId &tag, clio::run::u64 page,
               clio::run::u64 page_off, size_t n, char *dst);
  /**
   * Delete the pages from first to last (exclusive) of a file.
   * @param tag the file's tag
   * @param first first page index to delete
   * @param last one past the last page index to delete
   */
  void DeletePages(const clio::cte::core::TagId &tag, clio::run::u64 first,
                   clio::run::u64 last);
  /**
   * Zero the bytes of the last page past the new size, where it has any.
   * @param tag the file's tag
   * @param size the new size
   * @return 0, or an errno
   */
  int ZeroTail(const clio::cte::core::TagId &tag, clio::run::u64 size);
  /**
   * Write, with the size lock already held by the caller or not.
   * @param id the file's inode id
   * @param off byte offset
   * @param buf the bytes
   * @param n how many
   * @param have_lock true when the caller holds the file's size lock
   * @return bytes written, or -errno
   */
  std::int64_t WriteImpl(clio::run::u64 id, clio::run::u64 off,
                         const char *buf, size_t n, bool have_lock);
  /**
   * Reserve the size an extending write needs (under the size lock): clean
   * the stale extent past the current size, then log size = max(size, end).
   * @param id the file's inode id
   * @param end the write's end
   * @param have_lock true when the caller holds the size lock
   * @param reserved receives true when a reservation was logged
   * @param old_size receives the size before the reservation
   * @return 0, or an errno
   */
  int ReserveForWrite(clio::run::u64 id, clio::run::u64 end, bool have_lock,
                      bool *reserved, clio::run::u64 *old_size);
  /**
   * After a write's puts: if the file shrank since the write read its size
   * (Inode::shrinks_ changed), widen its stale-extent bound to cover the
   * write, so bytes a shrink's cleanup missed are cleaned by the next growth
   * instead of exposed by it.
   * @param id the file's id
   * @param shrinks the file's shrink count read with its size before the puts
   * @param end the end of the bytes put
   * @param have_lock whether the caller holds the size lock
   */
  void CoverIfShrunk(clio::run::u64 id, clio::run::u32 shrinks,
                     clio::run::u64 end, bool have_lock);

  /**
   * Give back a failed write's reservation: lower the size from `expect` to
   * `to` if nobody changed it, then trim the bytes past it.
   * @param id the file's inode id
   * @param expect the reserved size
   * @param to the size the stored bytes justify
   * @param have_lock true when the caller holds the size lock
   */
  void LowerAfterFailedWrite(clio::run::u64 id, clio::run::u64 expect,
                             clio::run::u64 to, bool have_lock);
  /**
   * Under the size lock: when the file has a pending or unknown stale extent
   * past `size`, clean it, sync the data tag, and log the trim (kOpTrim).
   * @param id the file's inode id
   * @param size the file's current size
   * @param hw its stale-extent bound
   * @return 0, or an errno
   */
  int GrowPrepLocked(clio::run::u64 id, clio::run::u64 size,
                     clio::run::u64 hw);
  /**
   * Under the size lock, after a logged shrink to `size`: clean the bytes
   * past it, sync the data tag, log the trim.
   * @param id the file's inode id
   * @param size the new size
   * @param hw the stale-extent bound
   * @return 0, or an errno (the trim then stays pending)
   */
  int ShrinkCleanLocked(clio::run::u64 id, clio::run::u64 size,
                        clio::run::u64 hw);
  /**
   * Truncate under the size lock (Truncate's body).
   * @param id the file's inode id
   * @param size the new size
   * @return 0, or an errno
   */
  int TruncateLocked(clio::run::u64 id, clio::run::u64 size);
  /**
   * Make every stored byte at or past `from` gone: whole pages are deleted
   * (those below hw, or all stored ones when hw is kHwUnknown), then the
   * tail of `from`'s page is zeroed. Not synced.
   * @param tag the file's tag
   * @param from the offset from which no stored byte may remain
   * @param hw the stale-extent bound (or ns::kHwUnknown)
   * @param after_delete crash point passed after the deletes
   * @param after_zero crash point passed after the zeroing
   * @return 0, or an errno
   */
  int CleanStale(const clio::cte::core::TagId &tag, clio::run::u64 from,
                 clio::run::u64 hw, int after_delete, int after_zero);
  /**
   * Delete every stored page of a tag whose index is at least `first`
   * (enumerated from the core).
   * @param tag the file's tag
   * @param first the first page index to delete
   * @return 0, or an errno
   */
  int DeletePagesFrom(const clio::cte::core::TagId &tag, clio::run::u64 first);
  /**
   * Make a file's data tag durable at the core (SyncTag).
   * @param tag the file's tag
   * @return 0, or an errno (ENOSPC when the store is full)
   */
  int SyncData(const clio::cte::core::TagId &tag);

  std::shared_ptr<ns::View> view_;  ///< the cached mapping (null until Attach)
  clio::cte::core::Client core_;    ///< the node's core pool (set by Attach)
  std::shared_ptr<TagCache> tags_ = std::make_shared<TagCache>();
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
