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
 * @file fuse_shm_single.h
 * CLIO_FS_BACKEND=shm_single: the single_fs backend (fuse_single_fs.cc) with
 * its store's CTE client connected to the node's shared-memory write-through
 * cache (shm_singlefs library), so file pages move in the FUSE daemon.
 */

#ifndef CLIO_CTE_FUSE_SHM_SINGLE_H_
#define CLIO_CTE_FUSE_SHM_SINGLE_H_

namespace clio::cte::fuse::shm_single {

/** @return true when CLIO_FS_BACKEND=shm_single */
bool Requested();

/**
 * Mount the namespace with the shm data path, then serve the mount point
 * named in argv until it is unmounted.
 * @param argc argument count
 * @param argv fuse arguments (options and the mount point)
 * @param max_threads FUSE worker threads (0: libfuse's default)
 * @param default_permissions let the kernel check permission bits
 * @return the process exit code
 */
int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions);

}  // namespace clio::cte::fuse::shm_single

#endif  // CLIO_CTE_FUSE_SHM_SINGLE_H_
