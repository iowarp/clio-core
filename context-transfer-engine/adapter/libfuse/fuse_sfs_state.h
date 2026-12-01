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
 * Internal state shared by fuse_sfs.cc (namespace callbacks, lifecycle) and
 * fuse_sfs_file.cc (open, data and attribute callbacks by handle). Not part
 * of the adapter's public surface.
 */
#ifndef CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_STATE_H_
#define CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_STATE_H_

#if defined(__linux__)
#include "fuse_sfs.h"

#include <cstdint>
#include <memory>

namespace clio::cte::fuse::sfs::detail {

/**
 * The single_fs client bound by init (pool and core pool attached). Only
 * valid after a successful init.
 * @return the process-wide client
 */
clio::cte::single_fs::Client &SfsClient();

/**
 * The mapped namespace segment of the bound pool.
 * @return the view, or null when the client is not attached
 */
std::shared_ptr<clio::cte::single_fs::ns::View> MappedView();

/**
 * Wall-clock time in nanoseconds (file times and change times).
 * @return nanoseconds since the Unix epoch
 */
std::uint64_t NowNs();

/**
 * This process's pid, recorded as the holder of each open handle.
 * @return the pid
 */
std::uint32_t OwnPid();

/**
 * The inode id an operation addresses: the open handle's id when fi carries
 * one, otherwise the id the path resolves to.
 * @param path the path (may be null when fi names the file)
 * @param fi the open handle, or null
 * @param id receives the inode id
 * @return 0, or a positive errno (ENOENT, EIO)
 */
int IdOf(const char *path, const struct fuse_file_info *fi, std::uint64_t *id);

/**
 * Fill a struct stat from a namespace attribute record.
 * @param a the attributes (from the namespace segment)
 * @param st receives the stat (every field set)
 */
void FillStat(const clio::cte::single_fs::ns::Attr &a, struct stat *st);

// File callbacks (fuse_sfs_file.cc). Each returns 0 or -errno, as FUSE expects.
int SfsCreate(const char *path, mode_t mode, struct fuse_file_info *fi);
int SfsOpen(const char *path, struct fuse_file_info *fi);
int SfsRelease(const char *path, struct fuse_file_info *fi);
int SfsRead(const char *path, char *buf, size_t size, off_t off,
            struct fuse_file_info *fi);
int SfsWrite(const char *path, const char *buf, size_t size, off_t off,
             struct fuse_file_info *fi);
int SfsTruncate(const char *path, off_t size, struct fuse_file_info *fi);
int SfsFsync(const char *path, int datasync, struct fuse_file_info *fi);
int SfsFlush(const char *path, struct fuse_file_info *fi);
int SfsFallocate(const char *path, int mode, off_t off, off_t len,
                 struct fuse_file_info *fi);

}  // namespace clio::cte::fuse::sfs::detail

#endif  // defined(__linux__)

#endif  // CLIO_CTE_ADAPTER_LIBFUSE_FUSE_SFS_STATE_H_
