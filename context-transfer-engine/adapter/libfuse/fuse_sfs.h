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
 * The single_fs namespace backend of the FUSE adapter. CLIO_FS_BACKEND
 * selects it at mount time: `filesystem` (the default, cte_fuse_ops in
 * fuse_cte.cc, untouched) or `single_fs`, whose operations table is
 * kSingleFsOps (fuse_sfs.cc, fuse_sfs_file.cc). The namespace lives in the
 * node's shared-memory segment, so the namespace callbacks read and change
 * it directly; file data goes through the single_fs client to the core.
 */
#ifndef CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_H_
#define CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_H_

#if defined(__linux__)
#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 35
#endif
#include <fuse3/fuse.h>

#include <cstdint>
#include <memory>

#include <clio_cte/single_fs/sfs_ns.h>
#include <clio_cte/single_fs/single_fs_client.h>

namespace clio::cte::fuse::sfs {

/** Bit 63 of a single_fs file handle (fuse_file_info::fh): the open was
 *  O_APPEND. Inode ids use at most bits 0..63 with instance 0 on one node
 *  (kInstanceShift = 48), so the bit never collides with an id here. */
constexpr std::uint64_t kAppendFhBit = std::uint64_t(1) << 63;

/** Mask that recovers the inode id from a file handle. */
constexpr std::uint64_t kFhIdMask = ~kAppendFhBit;

/** Which namespace backend a mount serves. */
enum class Backend {
  kFilesystem,  ///< the filesystem chimod (cte_fuse_ops); the default
  kSingleFs,    ///< the single_fs shared-memory namespace (kSingleFsOps)
  kInvalid,     ///< CLIO_FS_BACKEND names no known backend
};

/**
 * Read the backend the mount asked for from CLIO_FS_BACKEND. Unset or empty
 * means filesystem; an unknown value is kInvalid (the caller refuses the
 * mount).
 * @return the requested backend
 */
Backend RequestedBackend();

/**
 * Whether the single_fs backend failed to start (its init callback could not
 * bind the runtime or the pool). Checked when the mount exits.
 * @return true after a failed single_fs init
 */
bool InitFailed();

/** The single_fs operations table (registered by fuse_main/fuse_new). */
extern const struct fuse_operations kSingleFsOps;

}  // namespace clio::cte::fuse::sfs

#endif  // defined(__linux__)

#endif  // CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_H_
