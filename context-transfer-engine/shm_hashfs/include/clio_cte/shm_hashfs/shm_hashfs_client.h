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
 * @file shm_hashfs_client.h
 * shm_hashfs client (#1509): hash_fs's client with file reads and writes
 * through DataPath -- pages go into and come from the node's shm
 * write-through cache segment in this process, with no hash_fs task per
 * call. Namespace operations stay hash_fs tasks. A file's size is published
 * at its home on close, fsync, a seek to its end and truncate
 * (close-to-open across processes and nodes).
 */

#ifndef CLIO_CTE_SHM_HASHFS_SHM_HASHFS_CLIENT_H_
#define CLIO_CTE_SHM_HASHFS_SHM_HASHFS_CLIENT_H_

#include <mutex>
#include <unordered_map>

#include <clio_cte/hash_fs/hash_fs_client.h>
#include <clio_cte/shm_hashfs/data_path.h>
#include <clio_cte/shm_hashfs/shm_hashfs_tasks.h>

namespace clio::cte::shm_hashfs {

using clio::cte::fs::FsOff;
using clio::cte::fs::FsSsize;

/** A client of an shm_hashfs pool. */
class Client : public clio::cte::hash_fs::Client {
 public:
  Client() = default;

  /**
   * Filesystem::Create: attach to the pool as hash_fs does, then bind the
   * data path to this node's shm cache segment (without one every page op
   * takes the task path, still correct).
   */
  bool Create(const std::string &pool_name) override;

  FsSsize ReadFd(int fd, void *buf, size_t count) override;
  FsSsize WriteFd(int fd, const void *buf, size_t count) override;
  FsSsize PreadFd(int fd, void *buf, size_t count, FsOff offset) override;
  FsSsize PwriteFd(int fd, const void *buf, size_t count,
                   FsOff offset) override;
  FsOff SeekFd(int fd, FsOff offset, int whence) override;
  FsOff SizeFd(int fd) override;
  /**
   * open(2); O_TRUNC goes through FtruncateFd, so what this process wrote
   * through another descriptor is published first and cannot land after
   * the truncate.
   */
  int OpenFd(const std::string &raw_path, int flags, int mode) override;
  int CloseFd(int fd) override;
  int FtruncateFd(int fd, FsOff length) override;
  int TruncatePath(const std::string &path, FsOff length) override;
  int StatFdInfo(int fd, clio::cte::fs::FsStat *out) override;
  /** As hash_fs; also marks a descriptor of a file that several nodes write,
   *  whose writes then skip this node's buffer (DataPath::WriteDirect). */
  clio::cte::fs::FsOpenHints OpenHints(int fd, int pid) override;
  /** As hash_fs; also maps the cache's memory into the mount in the
   *  background, so writes into it do not fault page by page. */
  void MountStarted(clio::cte::fs::DropPagesFn drop_pages) override;
  /** stat(2) by path; a file this process has open shows its own writes. */
  int StatPathInfo(const std::string &path,
                   clio::cte::fs::FsStat *out) override;

 protected:
  /** Land this process's pages of the file and record its size at the home. */
  int PublishWrites(const OpenFile &of) override;
  bool HasUnpublished(u64 id) override {
    u64 size = 0, mtime = 0;
    dp_.Adjust(id, &size, &mtime);
    return size != 0 || mtime != 0;
  }

 private:
  /**
   * Look up a descriptor and its file's packed id.
   * @return 1 with *id set; 0 when the open reply carried no tag (the
   *         descriptor then takes hash_fs's task path); -1 with errno EBADF
   */
  int IdOf(int fd, OpenFile *of, u64 *id);
  /** Bytes [off, off+count) of the file into buf, clamped to its size. */
  FsSsize ReadAt(const OpenFile &of, int fd, u64 id, void *buf, size_t count,
                 u64 off);
  /** Bytes into the file at off through the segment. */
  FsSsize WriteAt(const OpenFile &of, u64 id, const void *buf, size_t count,
                  u64 off);

  /** Raise *out's size to this process's unpublished writes of the file. */
  void AdjustStat(u64 id, clio::cte::fs::FsStat *out);

  /**
   * The size a read may trust without asking the home: the home's size
   * when this descriptor last asked, raised by its own writes. A read that
   * reaches past it asks again, so another writer's growth shows up at the
   * first read that needs it (close-to-open for shrinking, as on NFS).
   * @return true with *size when known
   */
  bool KnownSize(int fd, u64 *size);
  /** Remember the home's answer, or this descriptor's own write's end. */
  void RaiseKnownSize(int fd, u64 size);
  /** Forget what descriptors know: after a truncate or close. */
  void ForgetKnownSize(int fd);
  void ForgetAllKnownSizes();

  DataPath dp_;
  std::mutex ksz_mu_;
  std::unordered_map<int, u64> known_size_;
};

}  // namespace clio::cte::shm_hashfs

#endif  // CLIO_CTE_SHM_HASHFS_SHM_HASHFS_CLIENT_H_
