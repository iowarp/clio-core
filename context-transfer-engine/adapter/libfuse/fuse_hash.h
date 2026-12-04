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
 * @file fuse_hash.h
 * CLIO_FS_BACKEND=hash: the hash_fs module served through FUSE's low-level
 * API, with the kernel as the cache under hash_fs daemon leases
 * (fuse_hash.cc).
 */

#ifndef CLIO_CTE_FUSE_HASH_H_
#define CLIO_CTE_FUSE_HASH_H_

#include <cstddef>
#include <cstdint>
#include <functional>

namespace clio::cte::hash_fs {
class Client;
}  // namespace clio::cte::hash_fs

namespace clio::cte::fuse::hash {

/**
 * A file data path run in this process in place of hash_fs Read/Write tasks
 * (CLIO_FS_BACKEND=shm_hash: fuse_shm_hash.cc). Empty members keep the task
 * path. Ids are packed inode ids; return values are 0 or an errno.
 */
struct DataHooks {
  /** After the pools are bound; false refuses the mount. */
  std::function<bool(clio::cte::hash_fs::Client *)> bind;
  /** Write `size` bytes at `off`; *n receives the bytes written. */
  std::function<int(uint64_t id, uint64_t off, const char *data, size_t size,
                    uint64_t *n)> write;
  /** Read `size` bytes at `off` into dst (holes and past-end as zeros). */
  std::function<int(uint64_t id, uint64_t off, size_t size, char *dst)> read;
  /** Land written pages and publish the size (close, fsync, truncate). */
  std::function<int(uint64_t id)> publish;
  /** Raise a stat's size and mtime to what is written but unpublished. */
  std::function<void(uint64_t id, uint64_t *size, uint64_t *mtime_ns)> adjust;
  /** A truncate through this process set the size at the home. */
  std::function<void(uint64_t id)> truncated;
};

/**
 * Main with a file data path in this process (see DataHooks).
 * @param argc argument count
 * @param argv fuse arguments (options and the mount point)
 * @param max_threads FUSE worker threads (0: libfuse's default)
 * @param default_permissions let the kernel check permission bits
 * @param hooks the data path
 * @return the process exit code
 */
int MainWithHooks(int argc, char *argv[], unsigned max_threads,
                  bool default_permissions, const DataHooks &hooks);

/** @return true when CLIO_FS_BACKEND=hash */
bool Requested();

/**
 * Bind the hash_fs pool, then serve the mount point named in argv until it
 * is unmounted.
 * @param argc argument count
 * @param argv fuse arguments (options and the mount point)
 * @param max_threads FUSE worker threads (0: libfuse's default)
 * @param default_permissions let the kernel check permission bits
 * @return the process exit code
 */
int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions);

}  // namespace clio::cte::fuse::hash

#endif  // CLIO_CTE_FUSE_HASH_H_
