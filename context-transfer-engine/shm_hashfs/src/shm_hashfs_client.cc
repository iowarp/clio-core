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
 * @file shm_hashfs_client.cc
 * shm_hashfs client: hash_fs descriptors with file data through DataPath.
 */

#include <clio_cte/shm_hashfs/shm_hashfs_client.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

namespace clio::cte::shm_hashfs {

namespace hfs = clio::cte::hash_fs;

bool Client::Create(const std::string &pool_name) {
  if (!hfs::Client::Create(pool_name)) return false;
  clio::run::u32 self = 0;
  clio::run::u32 count = 0;
  if (!PoolShape(&self, &count)) {
    // Without it a page's home is unknown, and reads could miss its writes.
    HLOG(kError, "shm_hashfs: pool '{}' did not say how many nodes it spans",
         pool_name);
    return false;
  }
  if (!dp_.Bind(this, self, count)) {
    HLOG(kWarning,
         "shm_hashfs: pool '{}' has no shm cache segment on this node; file "
         "data takes the hash_fs task path",
         pool_name);
  }
  return true;
}

int Client::IdOf(int fd, OpenFile *of, u64 *id) {
  if (!LookupFd(fd, of)) return -1;  // errno = EBADF
  if (of->tag.IsNull()) return 0;
  *id = hfs::FsPack(of->tag);
  return 1;
}

FsSsize Client::WriteAt(const OpenFile &of, u64 id, const void *buf,
                        size_t count, u64 off) {
  u64 n = 0;
  UnsyncedNote(of.tag);  // before the bytes can reach a node that dies
  const char *src = static_cast<const char *>(buf);
  const int rc = of.direct_writes ? dp_.WriteDirect(id, off, src, count, &n)
                                  : dp_.Write(id, off, src, count, &n);
  if (rc != 0) {
    errno = rc;
    return -1;
  }
  return static_cast<FsSsize>(n);
}

bool Client::KnownSize(int fd, u64 *size) {
  std::lock_guard<std::mutex> g(ksz_mu_);
  auto it = known_size_.find(fd);
  if (it == known_size_.end()) return false;
  *size = it->second;
  return true;
}

void Client::RaiseKnownSize(int fd, u64 size) {
  std::lock_guard<std::mutex> g(ksz_mu_);
  u64 &k = known_size_[fd];
  k = std::max(k, size);
}

void Client::ForgetKnownSize(int fd) {
  std::lock_guard<std::mutex> g(ksz_mu_);
  known_size_.erase(fd);
}

void Client::ForgetAllKnownSizes() {
  std::lock_guard<std::mutex> g(ksz_mu_);
  known_size_.clear();
}

FsSsize Client::ReadAt(const OpenFile &of, int fd, u64 id, void *buf,
                       size_t count, u64 off) {
  (void)of;
  // Inside the size this descriptor already knows: no round trip to the
  // home. Past it: ask (the home's size, raised to our writes).
  u64 known = 0;
  FsOff size = 0;
  if (KnownSize(fd, &known) && off + count <= known) {
    size = static_cast<FsOff>(known);
  } else {
    size = SizeFd(fd);
    if (size < 0) return -1;
    ForgetKnownSize(fd);
    RaiseKnownSize(fd, static_cast<u64>(size));
  }
  if (off >= static_cast<u64>(size) || count == 0) return 0;
  const size_t n =
      static_cast<size_t>(std::min<u64>(count, static_cast<u64>(size) - off));
  const int rc = dp_.Read(id, off, n, static_cast<char *>(buf));
  if (rc != 0) {
    errno = rc;
    return -1;
  }
  return static_cast<FsSsize>(n);
}

FsSsize Client::ReadFd(int fd, void *buf, size_t count) {
  OpenFile of;
  u64 id = 0;
  const int k = IdOf(fd, &of, &id);
  if (k < 0) return -1;
  if (k == 0) return hfs::Client::ReadFd(fd, buf, count);
  const FsSsize n = ReadAt(of, fd, id, buf, count, of.off);
  if (n > 0) AdvanceFd(fd, static_cast<u64>(n));
  return n;
}

FsSsize Client::WriteFd(int fd, const void *buf, size_t count) {
  OpenFile of;
  u64 id = 0;
  const int k = IdOf(fd, &of, &id);
  if (k < 0) return -1;
  if (k == 0) return hfs::Client::WriteFd(fd, buf, count);
  u64 off = of.off;
  if (of.flags & O_APPEND) {
    // The home orders appends: it must know what this process wrote.
    int rc = PublishWrites(of);
    if (rc == 0 && count > 0) rc = ReserveAppend(of, count, &off);
    if (rc != 0) {
      errno = rc;
      return -1;
    }
  }
  NoteWrite(fd, of);
  const FsSsize n = WriteAt(of, id, buf, count, off);
  if (n > 0) RaiseKnownSize(fd, off + static_cast<u64>(n));
  if (n > 0) {
    // O_APPEND moves the offset to the end it wrote to.
    SetFdOffset(fd, off + static_cast<u64>(n));
  }
  return n;
}

FsSsize Client::PreadFd(int fd, void *buf, size_t count, FsOff offset) {
  OpenFile of;
  u64 id = 0;
  const int k = IdOf(fd, &of, &id);
  if (k < 0) return -1;
  if (k == 0) return hfs::Client::PreadFd(fd, buf, count, offset);
  return ReadAt(of, fd, id, buf, count, static_cast<u64>(offset));
}

FsSsize Client::PwriteFd(int fd, const void *buf, size_t count,
                         FsOff offset) {
  OpenFile of;
  u64 id = 0;
  const int k = IdOf(fd, &of, &id);
  if (k < 0) return -1;
  if (k == 0) return hfs::Client::PwriteFd(fd, buf, count, offset);
  NoteWrite(fd, of);
  const FsSsize n = WriteAt(of, id, buf, count, static_cast<u64>(offset));
  if (n > 0) RaiseKnownSize(fd, static_cast<u64>(offset) + static_cast<u64>(n));
  return n;
}

FsOff Client::SeekFd(int fd, FsOff offset, int whence) {
  if (whence == SEEK_END) {
    OpenFile of;
    u64 id = 0;
    // The end is the home's size: publish what this process wrote first.
    if (IdOf(fd, &of, &id) > 0) {
      const int rc = PublishWrites(of);
      if (rc != 0) {
        errno = rc;
        return -1;
      }
    }
  }
  return hfs::Client::SeekFd(fd, offset, whence);
}

FsOff Client::SizeFd(int fd) {
  OpenFile of;
  u64 id = 0;
  const bool cached = IdOf(fd, &of, &id) > 0;
  const FsOff home = hfs::Client::SizeFd(fd);
  if (home < 0 || !cached) return home;
  u64 size = static_cast<u64>(home), mtime = 0;
  dp_.Adjust(id, &size, &mtime);
  return static_cast<FsOff>(size);
}

void Client::AdjustStat(u64 id, clio::cte::fs::FsStat *out) {
  u64 size = static_cast<u64>(out->st_size), mtime = 0;
  dp_.Adjust(id, &size, &mtime);
  out->st_size = static_cast<decltype(out->st_size)>(size);
  out->st_blocks = static_cast<decltype(out->st_blocks)>((size + 511) / 512);
}

int Client::StatFdInfo(int fd, clio::cte::fs::FsStat *out) {
  const int rc = hfs::Client::StatFdInfo(fd, out);
  if (rc != 0) return rc;
  OpenFile of;
  u64 id = 0;
  if (IdOf(fd, &of, &id) > 0) AdjustStat(id, out);
  return 0;
}

int Client::StatPathInfo(const std::string &path,
                         clio::cte::fs::FsStat *out) {
  const int rc = hfs::Client::StatPathInfo(path, out);
  if (rc != 0) return rc;
  // Unpublished writes are this process's, through one of its descriptors.
  // Found by inode: the name may have been another file's when it was opened.
  u64 id = 0;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    for (const auto &kv : fds_) {
      if (kv.second.tag.IsNull()) continue;
      const u64 packed = hfs::FsPack(kv.second.tag);
      if (hfs::InoFromPacked(packed) == out->st_ino) {
        id = packed;
        break;
      }
    }
  }
  if (id != 0) AdjustStat(id, out);
  return 0;
}

void Client::MountStarted(clio::cte::fs::DropPagesFn drop_pages) {
  hfs::Client::MountStarted(std::move(drop_pages));
  clio::cte::core::Client::PrefaultCaches();
}

clio::cte::fs::FsOpenHints Client::OpenHints(int fd, int pid) {
  clio::cte::fs::FsOpenHints h = hfs::Client::OpenHints(fd, pid);
  std::lock_guard<std::mutex> g(fd_mu_);
  auto it = fds_.find(fd);
  if (it == fds_.end()) return h;
  // Whether the kernel's page cache is used (direct_io) doesn't matter here: a
  // file that may be mapped keeps it (#1818), and still a write must be at the
  // page's owner before it returns, or other nodes read old bytes (#1815).
  if (it->second.multi_writer) it->second.direct_writes = true;
  // hash_fs also skips the page cache for a file that ranks on this node alone
  // share. Not here: ior-hard write gained nothing sure, and reading the file
  // back was 19% slower.
  if (!it->second.direct_writes) h.direct_io = false;
  return h;
}

int Client::OpenFd(const std::string &raw_path, int flags, int mode) {
  if ((flags & O_TRUNC) == 0) return hfs::Client::OpenFd(raw_path, flags, mode);
  const int fd = hfs::Client::OpenFd(raw_path, flags & ~O_TRUNC, mode);
  if (fd < 0) return fd;
  if (FtruncateFd(fd, 0) != 0) {
    const int err = errno;
    hfs::Client::CloseFd(fd);
    errno = err;
    return -1;
  }
  return fd;
}

int Client::CloseFd(int fd) {
  OpenFile of;
  u64 id = 0;
  int prc = 0;
  if (IdOf(fd, &of, &id) > 0) prc = PublishWrites(of);  // close-to-open
  ForgetKnownSize(fd);
  const int rc = hfs::Client::CloseFd(fd);
  if (rc == 0 && prc != 0) {
    errno = prc;  // the descriptor is gone; report the lost writes once
    return -1;
  }
  return rc;
}

int Client::PublishWrites(const OpenFile &of) {
  if (of.tag.IsNull()) return 0;
  // Negative: the pages landed but the size was not recorded. It stays
  // pending and the next publish sends it again (#1690).
  const int rc = dp_.Publish(hfs::FsPack(of.tag));
  if (rc != 0) {
    HLOG(kWarning, "clio-fs: publishing the writes of tag {}.{} fails: {} "
         "(rc {})", of.tag.major_, of.tag.minor_,
         rc > 0 ? "a page did not land" : "the size was not recorded", rc);
  }
  if (rc > 0) NoteLostWrites(of.tag, rc);  // the pages themselves
  return std::abs(rc);
}

int Client::FtruncateFd(int fd, FsOff length) {
  OpenFile of;
  u64 id = 0;
  const bool cached = IdOf(fd, &of, &id) > 0;
  if (cached) {
    const int rc = PublishWrites(of);  // the truncate orders after our writes
    if (rc != 0) {
      errno = rc;
      return -1;
    }
  }
  const int rc = hfs::Client::FtruncateFd(fd, length);
  if (rc == 0 && cached) dp_.Truncated(id);
  // Every descriptor of the file in this process may know a larger size.
  ForgetAllKnownSizes();
  return rc;
}

int Client::TruncatePath(const std::string &path, FsOff length) {
  // Through a descriptor, so what this process wrote is published first.
  const int fd = OpenFd(path, O_WRONLY, 0);
  if (fd < 0) return -1;
  const int rc = FtruncateFd(fd, length);
  const int err = errno;
  CloseFd(fd);
  errno = err;
  return rc;
}

}  // namespace clio::cte::shm_hashfs

// The module's client entry points (#1509).
CLIO_CLIENT_CC(clio::cte::shm_hashfs::Client)
