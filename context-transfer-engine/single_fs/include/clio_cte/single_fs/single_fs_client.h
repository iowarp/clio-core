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
   * Write bytes of a regular file at an offset, then raise its size. The
   * pages are written before the size is logged, so a size never names bytes
   * that are not stored.
   * @param id the file's inode id
   * @param off byte offset
   * @param buf the bytes
   * @param n how many
   * @return bytes written, or -errno
   */
  std::int64_t Write(clio::run::u64 id, clio::run::u64 off, const char *buf,
                     size_t n);

  /**
   * Truncate a regular file: the size is logged, whole pages past it are
   * deleted and the tail of the last page is zeroed.
   * @param id the file's inode id
   * @param size the new size
   * @return 0, or an errno
   */
  int Truncate(clio::run::u64 id, clio::run::u64 size);

  /**
   * Make the bytes a growth exposes read as zeros before the growth is
   * logged: the stored bytes past old_size are dropped (the tail of its
   * page is zeroed, the pages wholly inside the gap are deleted, and the
   * gap bytes of the page that holds `to` are zeroed). A shrink whose
   * cleanup never ran leaves such bytes; this makes them invisible.
   * Call it before RaiseSize or TruncateId that extends the file.
   * @param id the file's inode id
   * @param old_size the file's size before the growth
   * @param to the new end of the file (no-op unless above old_size)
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
   * Zero the first `len` bytes of one page (the page may be absent: a hole).
   * @param tag the file's tag
   * @param page the page index
   * @param len bytes to zero from the page start
   * @return 0, or an errno
   */
  int ZeroPageHead(const clio::cte::core::TagId &tag, clio::run::u64 page,
                   clio::run::u64 len);

  std::shared_ptr<ns::View> view_;  ///< the cached mapping (null until Attach)
  clio::cte::core::Client core_;    ///< the node's core pool (set by Attach)
  std::shared_ptr<TagCache> tags_ = std::make_shared<TagCache>();
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
