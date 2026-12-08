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
#ifndef CLIO_CTE_HASH_FS_FS_LEASE_HOLDER_H_
#define CLIO_CTE_HASH_FS_FS_LEASE_HOLDER_H_

#include <atomic>
#include <functional>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include <clio_cte/hash_fs/fs_lease.h>
#include <clio_cte/hash_fs/hash_fs_client.h>

namespace clio::cte::hash_fs {

/**
 * The daemon side of the lease protocol (fs_lease.h): a daemon id, lease
 * calls, and the thread that keeps one kLeasePoll outstanding and hands each
 * batch of revokes to a callback.
 *
 * Using it from a FUSE backend:
 * - Take the lease BEFORE the lookup/getattr whose answer the kernel will
 *   cache, and give the kernel a timeout no longer than the lease granted.
 *   A revoke that lands while the lookup runs is visible through
 *   RevokeCount(): if it moved, reply with a zero timeout.
 * - The callback runs on the poll thread. Each batch is acked (with the next
 *   poll) only after the callback returns, and the change it reports is not
 *   acknowledged to its maker until then -- so the callback must not wait
 *   for a filesystem operation of this daemon. In particular
 *   fuse_lowlevel_notify_inval_entry takes the directory's lock in the
 *   kernel: a revoke caused by this daemon's own operation on that directory
 *   would wait for the operation, which waits for the ack. Such a wait is
 *   bounded only by the lease.
 */
class LeaseHolder {
 public:
  /** Applies a batch of revokes (notify_inval); runs on the poll thread. */
  using RevokeFn = std::function<void(const std::vector<LeaseRevoke> &)>;

  /**
   * @param client a client of the hash_fs pool (copied)
   * @param fn the revoke callback
   * @param daemon_id this daemon's id; 0 picks a random one
   */
  LeaseHolder(const Client &client, RevokeFn fn, clio::run::u64 daemon_id = 0);
  /** Stops the poll thread and releases every lease. */
  ~LeaseHolder();
  LeaseHolder(const LeaseHolder &) = delete;
  LeaseHolder &operator=(const LeaseHolder &) = delete;

  /**
   * Start the poll thread.
   * @param poll_ms how long each poll may wait (bounds Stop's latency)
   */
  void Start(clio::run::u32 poll_ms = 1000);
  /** Stop polling and release every lease (idempotent). */
  void Stop();
  /**
   * Take or extend leases.
   * @param kind LeaseKind
   * @param ids inode ids (kLeaseAttr) or directory ids (kLeaseEntries)
   * @param ms lease length asked for
   * @return the lease granted in ms (0: none; cache nothing)
   */
  clio::run::u32 Lease(clio::run::u32 kind,
                       const std::vector<clio::run::u64> &ids,
                       clio::run::u32 ms = kMaxDaemonLeaseMs);
  /**
   * Take or extend a kLeaseName on one name of a directory.
   * @param dir the directory's packed id
   * @param name the name as spelled
   * @param ms lease length asked for
   * @return the lease granted in ms (0: none; cache nothing)
   */
  clio::run::u32 LeaseName(clio::run::u64 dir, const std::string &name,
                           clio::run::u32 ms = kMaxDaemonLeaseMs);
  /**
   * Give up leases (the kernel forgot the items).
   * @param kind LeaseKind
   * @param ids the ids
   */
  void Release(clio::run::u32 kind, const std::vector<clio::run::u64> &ids);
  /** @return revokes applied so far (compare around a lookup) */
  clio::run::u64 RevokeCount() const {
    return revokes_.load(std::memory_order_acquire);
  }
  /** @return this daemon's id */
  clio::run::u64 Id() const { return id_; }

 private:
  /** The poll thread: poll, apply, ack with the next poll, until Stop. */
  void PollLoop();

  Client client_;
  RevokeFn fn_;
  clio::run::u64 id_;
  clio::run::u32 poll_ms_ = 1000;
  std::atomic<bool> run_{false};
  std::atomic<clio::run::u64> revokes_{0};
  std::thread thread_;
  std::mutex mu_;  ///< serializes Start/Stop
};

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_LEASE_HOLDER_H_
