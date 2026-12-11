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
 * @file shm_singlefs_tasks.h
 * shm_singlefs chimod (#1509): a single_fs volume whose store reaches the
 * CTE through the node's shared-memory write-through cache segment
 * (ConnectDataCache), so page puts and gets the segment serves need no
 * task. Its tasks and compose keys are single_fs's; only the module differs.
 */

#ifndef CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_TASKS_H_
#define CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_TASKS_H_

#include <clio_cte/single_fs/single_fs_tasks.h>

namespace clio::cte::shm_singlefs {

/** Default pool name of an shm_singlefs volume. */
static constexpr const char *kShmSingleFsPoolName = "clio_cte_shm_singlefs";

/** single_fs's creation params (same YAML keys), under this module's name. */
struct ShmSingleFsConfig : public clio::cte::single_fs::SingleFsConfig {
  static constexpr const char *chimod_lib_name = "clio_cte_shm_singlefs";
  using clio::cte::single_fs::SingleFsConfig::SingleFsConfig;
};

}  // namespace clio::cte::shm_singlefs

#endif  // CLIO_CTE_SHM_SINGLEFS_SHM_SINGLEFS_TASKS_H_
