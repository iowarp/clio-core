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
 * The single_fs FUSE backend's handle callbacks: create and open (which take
 * an open count on the inode), release (which drops it), and the data and
 * size operations, which address the inode by id so that a file unlinked
 * while open keeps working until its last close.
 */

#include "fuse_sfs.h"

#if defined(__linux__)
#include "fuse_sfs_state.h"

#include <fcntl.h>

#include <cerrno>
#include <cstdint>

namespace clio::cte::fuse::sfs::detail {

namespace {

namespace sfs_ns = clio::cte::single_fs::ns;

/** FALLOC_FL_KEEP_SIZE (linux/falloc.h): allocate without growing the file. */
constexpr int kFallocKeepSize = 1;

/**
 * Whether the open that produced a handle was O_APPEND.
 * @param fi the open handle, or null
 * @return true for an O_APPEND handle
 */
bool AppendHandle(const struct fuse_file_info *fi) {
  return fi != nullptr && (fi->fh & kAppendFhBit) != 0;
}

/**
 * Record an open's inode id (and its O_APPEND mode) in the handle.
 * @param fi receives the handle
 * @param id the inode id
 * @param flags the open flags
 */
void SetHandle(struct fuse_file_info *fi, std::uint64_t id, int flags) {
  fi->fh = (id & kFhIdMask) | ((flags & O_APPEND) != 0 ? kAppendFhBit : 0);
}

/**
 * Drop the open count of a handle's inode, as close(2) does.
 * @param id the inode id
 */
void DropOpen(std::uint64_t id) {
  auto view = MappedView();
  if (view == nullptr) return;
  (void)view->CloseId(id, OwnPid(), NowNs());
}

/**
 * Open an existing inode through the namespace: record the open, then
 * truncate on O_TRUNC. On failure the open is dropped again.
 * @param id the inode id
 * @param flags the open flags
 * @param created whether this call created the file (O_TRUNC then is a no-op)
 * @param fi receives the handle
 * @return 0 or a positive errno
 */
int FinishOpen(std::uint64_t id, int flags, bool created,
               struct fuse_file_info *fi) {
  auto view = MappedView();
  if (view == nullptr) return EIO;
  const int rc = view->OpenId(id, OwnPid());
  if (rc != 0) return rc;
  if (!created && (flags & O_TRUNC) != 0) {
    const int trc = SfsClient().Truncate(id, 0);
    if (trc != 0) {
      DropOpen(id);
      return trc;
    }
  }
  SetHandle(fi, id, flags);
  return 0;
}

/**
 * Append one write at the inode's current size. The append lock makes the
 * read of the size, the write and the size raise one step, so concurrent
 * O_APPEND writers on this node do not overwrite each other.
 * @param id the inode id
 * @param buf the bytes
 * @param size how many
 * @return bytes written, or -errno
 */
int WriteAppend(std::uint64_t id, const char *buf, size_t size) {
  auto view = MappedView();
  if (view == nullptr) return -EIO;
  const int lrc = view->AppendLock(id);
  if (lrc != 0) return -lrc;
  sfs_ns::Attr a;
  if (!view->StatId(id, &a)) {
    view->AppendUnlock(id);
    return -ENOENT;
  }
  const std::int64_t n = SfsClient().Write(id, a.size, buf, size);
  view->AppendUnlock(id);
  return static_cast<int>(n);
}

}  // namespace

int SfsCreate(const char *path, mode_t mode, struct fuse_file_info *fi) {
  auto view = MappedView();
  if (view == nullptr) return -EIO;
  const struct fuse_context *cx = fuse_get_context();
  sfs_ns::Attr a;
  bool created = false;
  const bool excl = (fi->flags & O_EXCL) != 0;
  int rc = view->Create(path, mode & 07777u, cx->uid, cx->gid, excl,
                        NowNs(), &a, &created);
  if (rc != 0) return -rc;
  rc = FinishOpen(a.id, fi->flags, created, fi);
  return -rc;
}

int SfsOpen(const char *path, struct fuse_file_info *fi) {
  auto view = MappedView();
  if (view == nullptr) return -EIO;
  sfs_ns::Attr a;
  int rc = view->Lookup(path, &a);
  if (rc != 0) return -rc;
  if (a.type == sfs_ns::kSfsTypeDir) return -EISDIR;
  rc = FinishOpen(a.id, fi->flags, false, fi);
  return -rc;
}

int SfsRelease(const char *path, struct fuse_file_info *fi) {
  (void)path;
  const std::uint64_t id = fi->fh & kFhIdMask;
  if (id != 0) DropOpen(id);
  return 0;
}

int SfsRead(const char *path, char *buf, size_t size, off_t off,
            struct fuse_file_info *fi) {
  std::uint64_t id = 0;
  const int rc = IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  const std::int64_t n = SfsClient().Read(id, static_cast<std::uint64_t>(off),
                                          buf, size);
  return static_cast<int>(n);
}

int SfsWrite(const char *path, const char *buf, size_t size, off_t off,
             struct fuse_file_info *fi) {
  std::uint64_t id = 0;
  const int rc = IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  if (AppendHandle(fi)) return WriteAppend(id, buf, size);
  const std::int64_t n = SfsClient().Write(id, static_cast<std::uint64_t>(off),
                                           buf, size);
  return static_cast<int>(n);
}

int SfsTruncate(const char *path, off_t size, struct fuse_file_info *fi) {
  std::uint64_t id = 0;
  const int rc = IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  return -SfsClient().Truncate(id, static_cast<std::uint64_t>(size));
}

int SfsFsync(const char *path, int datasync, struct fuse_file_info *fi) {
  (void)datasync;
  std::uint64_t id = 0;
  const int rc = IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  return -SfsClient().Fsync(id);
}

int SfsFlush(const char *path, struct fuse_file_info *fi) {
  (void)path;
  (void)fi;
  return 0;  // writes are write-through: nothing is buffered per handle
}

int SfsFallocate(const char *path, int mode, off_t off, off_t len,
                 struct fuse_file_info *fi) {
  if ((mode & ~kFallocKeepSize) != 0) return -EOPNOTSUPP;
  std::uint64_t id = 0;
  const int rc = IdOf(path, fi, &id);
  if (rc != 0) return -rc;
  if ((mode & kFallocKeepSize) != 0) return 0;
  auto view = MappedView();
  if (view == nullptr) return -EIO;
  sfs_ns::Attr a;
  if (!view->StatId(id, &a)) return -ENOENT;
  const std::uint64_t end =
      static_cast<std::uint64_t>(off) + static_cast<std::uint64_t>(len);
  if (end > a.size) {
    const int grc = SfsClient().PrepareGrow(id, a.size, end);
    if (grc != 0) return -grc;
    view->RaiseSize(id, end, NowNs());
  }
  return 0;
}

}  // namespace clio::cte::fuse::sfs::detail

#endif  // defined(__linux__)
