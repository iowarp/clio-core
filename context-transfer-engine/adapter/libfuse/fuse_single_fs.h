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
 * @file fuse_single_fs.h
 * CLIO_FS_BACKEND=single_fs: single_fs served through FUSE's low-level API
 * (fuse_single_fs.cc).
 */

#ifndef CLIO_CTE_FUSE_SINGLE_FS_H_
#define CLIO_CTE_FUSE_SINGLE_FS_H_

#include <functional>

namespace clio::cte::single_fs {
class Fs;
}  // namespace clio::cte::single_fs

namespace clio::cte::fuse::single_fs {

/** Called with the constructed namespace before it mounts. */
using PreMount = std::function<void(clio::cte::single_fs::Fs *)>;

/** @return true when CLIO_FS_BACKEND=single_fs */
bool Requested();

/**
 * Mount the namespace, then serve the mount point named in argv until it is
 * unmounted.
 * @param argc argument count
 * @param argv fuse arguments (options and the mount point)
 * @param max_threads FUSE worker threads (0: libfuse's default)
 * @param default_permissions let the kernel check permission bits
 * @return the process exit code
 */
int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions);

/**
 * Main, with a hook that adjusts the namespace before it mounts (used by
 * the shm_single backend to connect the data path to the shm cache).
 * @param argc argument count
 * @param argv fuse arguments (options and the mount point)
 * @param max_threads FUSE worker threads (0: libfuse's default)
 * @param default_permissions let the kernel check permission bits
 * @param pre_mount called with the Fs before Mount (may be empty)
 * @param backend the backend name logged at mount
 * @return the process exit code
 */
int MainWithHook(int argc, char *argv[], unsigned max_threads,
                 bool default_permissions, const PreMount &pre_mount,
                 const char *backend);

}  // namespace clio::cte::fuse::single_fs

#endif  // CLIO_CTE_FUSE_SINGLE_FS_H_
