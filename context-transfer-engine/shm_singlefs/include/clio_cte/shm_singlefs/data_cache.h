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

#ifndef CLIO_CTE_SHM_SINGLEFS_DATA_CACHE_H_
#define CLIO_CTE_SHM_SINGLEFS_DATA_CACHE_H_

#include <clio_cte/core/core_client.h>
#include <clio_cte/single_fs/fs.h>

/**
 * shm_singlefs -- a single_fs namespace whose file data path runs in the
 * client process against the node's shared-memory write-through cache.
 *
 * Phase 1 (context-transfer-engine/filesystem/shm_design.md): single_fs's
 * namespace, journal and durability are reused unchanged; only the CTE
 * client under its store is connected to the shm cache segment, so page
 * puts and gets the segment can serve need no task. Every other store call
 * stays on the task path through the cache pool, which orders it against
 * the buffered writes, and SyncData's SyncTag on that pool waits for those
 * writes to land (fsync's guarantee is unchanged).
 */
namespace clio::cte::shm_singlefs {

/**
 * The shm cache keys for a client bound to @p pool: the pool's own locator
 * when the pool is a shm write-through cache, else whatever cache the
 * canonical CTE pool reports as fronting the stack.
 * @param core a client bound to the pool single_fs stores through
 * @param keys receives the keys
 * @return true when valid keys were found
 */
bool FindCacheKeys(clio::cte::core::Client *core,
                   clio::cte::core::ShmCacheKeys *keys);

/**
 * Connect @p fs's store to the node's shm write-through cache. Call after
 * constructing the Fs and before Mount. Logs one line saying which data
 * path the mount uses; a failure leaves the task path (still correct).
 * @param fs the namespace (not yet mounted)
 * @return true when the data path runs through the shm cache segment
 */
bool ConnectDataCache(clio::cte::single_fs::Fs *fs);

}  // namespace clio::cte::shm_singlefs

#endif  // CLIO_CTE_SHM_SINGLEFS_DATA_CACHE_H_
