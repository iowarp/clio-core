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
 * @file mount_lock.h
 * One daemon per filesystem name. Fs keeps the namespace, and which bytes
 * were ever written, in its own memory: a second daemon on the same name
 * changes both behind its back. The lock is a name in the kernel's abstract
 * socket namespace, so it covers every user of the node, leaves no file
 * behind, and is released by the kernel when the daemon dies in any way.
 */

#ifndef CLIO_CTE_SINGLE_FS_MOUNT_LOCK_H_
#define CLIO_CTE_SINGLE_FS_MOUNT_LOCK_H_

#include <string>

namespace clio::cte::single_fs {

/** Held from Mount to Unmount (or process death). */
class MountLock {
 public:
  MountLock() = default;
  ~MountLock() { Release(); }
  MountLock(const MountLock &) = delete;
  MountLock &operator=(const MountLock &) = delete;

  /**
   * Take the lock. The runtime must run on this node: a daemon elsewhere
   * could not see the lock, so it may not mount at all.
   * @param name the filesystem: runtime port, core pool and tag prefix
   * @param server the runtime's address, as this client connects to it
   * @param wait_ms how long to wait for a holder (a killed daemon may still
   *        be exiting)
   * @return 0, EBUSY (another daemon has it mounted), EREMOTE (the runtime
   *         is on another node), or ENOTSUP where the platform has no such
   *         lock (exclusion is then up to the user)
   */
  int Acquire(const std::string &name, const std::string &server, int wait_ms);

  /** Release it. Idempotent. */
  void Release();

  /** @return true while this process holds the lock */
  bool Held() const { return fd_ >= 0; }

 private:
  int fd_ = -1;
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_MOUNT_LOCK_H_
