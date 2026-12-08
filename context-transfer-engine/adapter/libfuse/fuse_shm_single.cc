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
 * @file fuse_shm_single.cc
 * CLIO_FS_BACKEND=shm_single: single_fs served through FUSE's low-level API,
 * with its file data path through the shm write-through cache.
 */

#if defined(__linux__)

#include "fuse_shm_single.h"

#include <cstdlib>
#include <cstring>

#include <clio_cte/shm_singlefs/data_cache.h>

#include "fuse_single_fs.h"

namespace clio::cte::fuse::shm_single {

bool Requested() {
  const char *e = std::getenv("CLIO_FS_BACKEND");
  return e != nullptr && std::strcmp(e, "shm_single") == 0;
}

int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions) {
  return clio::cte::fuse::single_fs::MainWithHook(
      argc, argv, max_threads, default_permissions,
      [](clio::cte::single_fs::Fs *fs) {
        clio::cte::shm_singlefs::ConnectDataCache(fs);
      },
      "shm_single");
}

}  // namespace clio::cte::fuse::shm_single

#endif  // defined(__linux__)
