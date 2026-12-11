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

/**
 * @file shm_singlefs_runtime.h
 * shm_singlefs runtime: single_fs's container, with the filesystem's store
 * connected to the shm write-through cache segment before it mounts.
 */

#ifndef CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_RUNTIME_H_
#define CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_RUNTIME_H_

#include <clio_cte/shm_singlefs/shm_singlefs_tasks.h>
#include <clio_cte/single_fs/single_fs_runtime.h>

namespace clio::cte::shm_singlefs {

/** A single_fs container of an shm_singlefs pool. */
class Runtime : public clio::cte::single_fs::Runtime {
 public:
  using CreateParams = ShmSingleFsConfig;  // required by CLIO_TASK_CC
  Runtime() = default;
  ~Runtime() override = default;

 protected:
  /** Connect the store to the shm cache segment (task path without one). */
  void PrepareFs(clio::cte::single_fs::Fs *fs) override;
};

}  // namespace clio::cte::shm_singlefs

#endif  // CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_RUNTIME_H_
