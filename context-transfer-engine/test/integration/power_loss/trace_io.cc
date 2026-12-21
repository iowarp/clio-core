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
 * LD_PRELOAD library: logs every change a runtime makes to the files of its
 * store, with the bytes, and every sync of them. make_image.py builds from
 * the log what a power loss could leave.
 *
 *   CLIO_PL_DIR   log files below this directory only
 *   CLIO_PL_LOG   the log (append; one per process, ".<pid>" is added)
 *
 * Covers write, pwrite, POSIX AIO, f(data)sync, (f)truncate, rename and
 * unlink; run the bdev with CLIO_BDEV_AIO=posix, because the kernel's AIO
 * interfaces are not library calls. Reads and fallocate are not logged (the
 * image gives every file its full length instead).
 *
 * Record: Head, then `len_` bytes (a write's data; a name or two names,
 * separated by a newline, for the others). begin_/end_ are CLOCK_MONOTONIC
 * nanoseconds around the call: a sync covers the writes that ended before it
 * began.
 */

#include <aio.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

/** What a record describes. */
enum Op : uint32_t {
  kWrite = 1,
  kSync = 2,
  kTruncate = 3,
  kRename = 4,
  kUnlink = 5,
  kDirSync = 6
};

/** Header of one log record. */
struct Head {
  uint32_t op_;
  uint32_t len_;    ///< bytes that follow
  uint64_t dev_;    ///< st_dev of the file
  uint64_t ino_;    ///< st_ino of the file
  uint64_t off_;    ///< offset of a write, length of a truncate
  uint64_t begin_;  ///< ns before the call
  uint64_t end_;    ///< ns after it
};

/** A file this process writes; `name_` is below CLIO_PL_DIR. */
struct File {
  uint64_t dev_;
  uint64_t ino_;
  bool dir_;
  bool append_;
  std::string name_;
};

/** An AIO write in flight. */
struct Pending {
  int fd_;
  uint64_t begin_;
  uint64_t off_;
  std::string data_;
};

std::mutex g_mu;  ///< guards the log and g_aio
std::unordered_map<const void *, Pending> *g_aio;


/** @return the next definition of a libc function */
template <typename FnT>
FnT Next(const char *name) {
  return reinterpret_cast<FnT>(dlsym(RTLD_NEXT, name));
}

/** @return CLOCK_MONOTONIC in ns */
uint64_t Now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

/** @return CLIO_PL_DIR ("" when tracing is off) */
const std::string &Root() {
  static const std::string *root = [] {
    const char *d = getenv("CLIO_PL_DIR");
    const char *l = getenv("CLIO_PL_LOG");
    return new std::string(d != nullptr && l != nullptr ? d : "");
  }();
  return *root;
}

/** @return whether a path is below the traced directory */
bool Traced(const char *path) {
  const std::string &root = Root();
  return !root.empty() && path != nullptr &&
         strncmp(path, root.c_str(), root.size()) == 0;
}

/**
 * Describe an open descriptor.
 * @param fd the descriptor
 * @param f receives its identity
 * @return false if it is not a traced regular file or directory
 */
bool Describe(int fd, File *f) {
  if (Root().empty()) return false;
  char link[64], path[PATH_MAX];
  snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
  const ssize_t n = readlink(link, path, sizeof(path) - 1);
  if (n <= 0) return false;
  path[n] = 0;
  if (!Traced(path)) return false;
  struct stat st;
  if (fstat(fd, &st) != 0) return false;
  if (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode)) return false;
  f->dev_ = st.st_dev;
  f->ino_ = st.st_ino;
  f->dir_ = S_ISDIR(st.st_mode);
  f->append_ = (fcntl(fd, F_GETFL) & O_APPEND) != 0;
  f->name_ = path;
  return true;
}

/** Append one record to the log (g_mu held). */
void PutLocked(Head h, const void *data) {
  static const int log = [] {
    const std::string p = std::string(getenv("CLIO_PL_LOG")) + "." +
                          std::to_string(getpid());
    auto open_fn = Next<int (*)(const char *, int, ...)>("open");
    return open_fn(p.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644);
  }();
  static auto writev_fn =
      Next<ssize_t (*)(int, const struct iovec *, int)>("writev");
  struct iovec iov[2] = {{&h, sizeof(h)}, {const_cast<void *>(data), h.len_}};
  if (writev_fn(log, iov, 2) !=
      static_cast<ssize_t>(sizeof(h) + h.len_)) {
    abort();  // an incomplete trace would prove nothing
  }
}

/** Log an operation on a file that carries a name. */
void PutNamed(uint32_t op, const File &f, uint64_t off, uint64_t begin,
              const std::string &names) {
  std::lock_guard<std::mutex> lk(g_mu);
  PutLocked({op, static_cast<uint32_t>(names.size()), f.dev_, f.ino_, off,
             begin, Now()}, names.data());
}

/** @return the inode each name was last logged with (g_mu held) */
std::unordered_map<std::string, uint64_t> &Named() {
  static auto *named = new std::unordered_map<std::string, uint64_t>;
  return *named;
}

/** Log a file's name before the first write to it under that name. */
void NameOnceLocked(const File &f) {
  auto it = Named().find(f.name_);
  if (it != Named().end() && it->second == f.ino_) return;
  Named()[f.name_] = f.ino_;
  const uint64_t now = Now();
  // A truncate to "keep the length": off_ = all ones.
  PutLocked({kTruncate, static_cast<uint32_t>(f.name_.size()), f.dev_, f.ino_,
             UINT64_MAX, now, now}, f.name_.data());
}

/** Sync a traced file, or pass the call through. */
int SyncFd(int fd, int (*fn)(int)) {
  File f;
  if (!Describe(fd, &f)) return fn(fd);
  const uint64_t begin = Now();
  const int rc = fn(fd);
  const int err = errno;
  if (rc == 0) PutNamed(f.dir_ ? kDirSync : kSync, f, 0, begin, f.name_);
  errno = err;
  return rc;
}

/** Log a finished write. */
void LogWriteLocked(const File &f, uint64_t off, uint64_t begin,
                    const void *data, size_t n) {
  NameOnceLocked(f);
  PutLocked({kWrite, static_cast<uint32_t>(n), f.dev_, f.ino_, off, begin,
             Now()}, data);
}

/** Queue an AIO write for logging. */
void AioBegin(const struct aiocb *cb) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_aio == nullptr) g_aio = new std::unordered_map<const void *, Pending>;
  (*g_aio)[cb] = {cb->aio_fildes, Now(), static_cast<uint64_t>(cb->aio_offset),
                  std::string(const_cast<const char *>(
                                  static_cast<volatile char *>(cb->aio_buf)),
                              cb->aio_nbytes)};
}

/** Log an AIO write once it is seen complete. */
void AioEnd(const struct aiocb *cb, int status) {
  if (status == EINPROGRESS) return;
  Pending p;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_aio == nullptr) return;
    auto it = g_aio->find(cb);
    if (it == g_aio->end()) return;
    p = std::move(it->second);
    g_aio->erase(it);
  }
  File f;
  if (status != 0 || !Describe(p.fd_, &f)) return;
  std::lock_guard<std::mutex> lk(g_mu);
  LogWriteLocked(f, p.off_, p.begin_, p.data_.data(), p.data_.size());
}

}  // namespace

extern "C" {

ssize_t write(int fd, const void *buf, size_t n) {
  static auto fn = Next<ssize_t (*)(int, const void *, size_t)>("write");
  File f;
  if (!Describe(fd, &f) || f.dir_) return fn(fd, buf, n);
  // The lock keeps the offset found afterwards this write's own.
  std::lock_guard<std::mutex> lk(g_mu);
  const uint64_t begin = Now();
  const ssize_t rc = fn(fd, buf, n);
  const int err = errno;
  if (rc > 0) {
    LogWriteLocked(f, static_cast<uint64_t>(lseek(fd, 0, SEEK_CUR)) - rc,
                   begin, buf, rc);
  }
  errno = err;
  return rc;
}

ssize_t writev(int fd, const struct iovec *iov, int cnt) {
  static auto fn = Next<ssize_t (*)(int, const struct iovec *, int)>("writev");
  File f;
  if (!Describe(fd, &f) || f.dir_) return fn(fd, iov, cnt);
  std::string all;
  for (int i = 0; i < cnt; ++i) {
    all.append(static_cast<const char *>(iov[i].iov_base), iov[i].iov_len);
  }
  return write(fd, all.data(), all.size());
}

ssize_t pwrite64(int fd, const void *buf, size_t n, off64_t off) {
  static auto fn =
      Next<ssize_t (*)(int, const void *, size_t, off64_t)>("pwrite64");
  File f;
  if (!Describe(fd, &f)) return fn(fd, buf, n, off);
  const uint64_t begin = Now();
  const ssize_t rc = fn(fd, buf, n, off);
  const int err = errno;
  if (rc > 0) {
    std::lock_guard<std::mutex> lk(g_mu);
    LogWriteLocked(f, off, begin, buf, rc);
  }
  errno = err;
  return rc;
}

ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) {
  return pwrite64(fd, buf, n, off);
}

int aio_write(struct aiocb *cb) noexcept {
  static auto fn = Next<int (*)(struct aiocb *)>("aio_write");
  if (!Root().empty()) AioBegin(cb);
  return fn(cb);
}

int aio_error(const struct aiocb *cb) noexcept {
  static auto fn = Next<int (*)(const struct aiocb *)>("aio_error");
  const int rc = fn(cb);
  if (!Root().empty()) AioEnd(cb, rc);
  return rc;
}

int fsync(int fd) {
  static auto fn = Next<int (*)(int)>("fsync");
  return SyncFd(fd, fn);
}

int fdatasync(int fd) {
  static auto fn = Next<int (*)(int)>("fdatasync");
  return SyncFd(fd, fn);
}

int ftruncate64(int fd, off64_t len) noexcept {
  static auto fn = Next<int (*)(int, off64_t)>("ftruncate64");
  File f;
  const bool traced = Describe(fd, &f);
  const uint64_t begin = Now();
  const int rc = fn(fd, len);
  if (traced && rc == 0) PutNamed(kTruncate, f, len, begin, f.name_);
  return rc;
}

int ftruncate(int fd, off_t len) noexcept { return ftruncate64(fd, len); }

int truncate(const char *path, off_t len) noexcept {
  static auto fn = Next<int (*)(const char *, off_t)>("truncate");
  const uint64_t begin = Now();
  const int rc = fn(path, len);
  struct stat st;
  if (rc == 0 && Traced(path) && stat(path, &st) == 0) {
    PutNamed(kTruncate, {st.st_dev, st.st_ino, false, false, path}, len, begin,
             path);
  }
  return rc;
}

int rename(const char *from, const char *to) noexcept {
  static auto fn = Next<int (*)(const char *, const char *)>("rename");
  const uint64_t begin = Now();
  const int rc = fn(from, to);
  struct stat st;
  if (rc == 0 && Traced(to) && stat(to, &st) == 0) {
    PutNamed(kRename, {st.st_dev, st.st_ino, false, false, to}, 0, begin,
             std::string(from) + "\n" + to);
    std::lock_guard<std::mutex> lk(g_mu);
    Named().erase(from);
    Named().erase(to);
  }
  return rc;
}

int unlink(const char *path) noexcept {
  static auto fn = Next<int (*)(const char *)>("unlink");
  struct stat st;
  const bool traced = Traced(path) && stat(path, &st) == 0;
  const uint64_t begin = Now();
  const int rc = fn(path);
  if (rc == 0 && traced) {
    PutNamed(kUnlink, {st.st_dev, st.st_ino, false, false, path}, 0, begin,
             path);
    std::lock_guard<std::mutex> lk(g_mu);
    Named().erase(path);
  }
  return rc;
}

int remove(const char *path) noexcept {
  static auto fn = Next<int (*)(const char *)>("remove");
  struct stat st;
  if (Traced(path) && stat(path, &st) == 0 && S_ISREG(st.st_mode)) {
    return unlink(path);
  }
  return fn(path);
}

}  // extern "C"
