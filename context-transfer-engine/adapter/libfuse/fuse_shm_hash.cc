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
 * @file fuse_shm_hash.cc
 * CLIO_FS_BACKEND=shm_hash: fuse_hash.cc's namespace operations with file
 * reads and writes run here by shm_hashfs::DataPath (no hash_fs Read/Write
 * task, no staging buffer). A file's size is published at its home on close,
 * fsync and truncate (close-to-open across nodes).
 */

#if defined(__linux__)

#include "fuse_shm_hash.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <clio_cte/shm_hashfs/data_path.h>

#include "fuse_hash.h"

namespace clio::cte::fuse::shm_hash {

bool Requested() {
  const char *e = std::getenv("CLIO_FS_BACKEND");
  return e != nullptr && std::strcmp(e, "shm_hash") == 0;
}

int Main(int argc, char *argv[], unsigned max_threads,
         bool default_permissions) {
  static clio::cte::shm_hashfs::DataPath dp;
  hash::DataHooks h;
  h.bind = [](clio::cte::hash_fs::Client *cfs) {
    const bool cached = dp.Bind(cfs);
    std::fprintf(stderr, "clio_cte_fuse: backend shm_hash (data path %s)\n",
                 cached ? "through the shm cache segment"
                        : "on the task path: no shm cache segment");
    return true;
  };
  h.write = [](uint64_t id, uint64_t off, const char *data, size_t size,
               uint64_t *n) { return dp.Write(id, off, data, size, n); };
  h.read = [](uint64_t id, uint64_t off, size_t size, char *dst) {
    return dp.Read(id, off, size, dst);
  };
  h.publish = [](uint64_t id) { return dp.Publish(id); };
  h.adjust = [](uint64_t id, uint64_t *size, uint64_t *mtime) {
    dp.Adjust(id, size, mtime);
  };
  h.truncated = [](uint64_t id) { dp.Truncated(id); };
  return hash::MainWithHooks(argc, argv, max_threads, default_permissions, h);
}

}  // namespace clio::cte::fuse::shm_hash

#endif  // defined(__linux__)
