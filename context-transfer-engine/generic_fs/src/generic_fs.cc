/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

#include "clio_cte/generic_fs/generic_fs.h"

#include <cstdlib>

#include "clio_ctp/util/logging.h"
#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/pool_client.h"

namespace clio::cte::fs {

// Out of line so the interface's type information lives in this library
// once: every module client and every caller cast against the same type.
Filesystem::~Filesystem() = default;

namespace {
/** The pool used when CLIO_FS_POOL is unset (the default compose's). */
constexpr const char *kDefaultFsPool = "clio_cte_filesystem";
}  // namespace

std::string GenericFs::PoolName() {
  // CLIO_CFS_POOL is the name this setting had before GenericFs.
  for (const char *var : {"CLIO_FS_POOL", "CLIO_CFS_POOL"}) {
    const char *v = std::getenv(var);
    if (v != nullptr && *v != '\0') return v;
  }
  return kDefaultFsPool;
}

Filesystem *GenericFs::Connected() {
  Filesystem *f = fs_.load(std::memory_order_acquire);
  if (f != nullptr) return f;
  std::lock_guard<std::mutex> g(connect_mu_);
  f = fs_.load(std::memory_order_acquire);
  if (f != nullptr) return f;
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    HLOG(kError, "GenericFs: runtime client init failed");
    errno = EIO;
    return nullptr;
  }
  const std::string pool = PoolName();
  f = CLIO_POOL_MANAGER->GetPoolClient<Filesystem>(pool);
  if (f == nullptr) {
    HLOG(kError,
         "GenericFs: pool '{}' has no filesystem client (no such pool, or "
         "its module does not implement clio::cte::fs::Filesystem); compose "
         "a filesystem pool with that name or set CLIO_FS_POOL", pool);
    errno = EIO;
    return nullptr;
  }
  if (!f->Connect()) {
    HLOG(kError, "GenericFs: pool '{}' refused the connection", pool);
    errno = EIO;
    return nullptr;
  }
  fs_.store(f, std::memory_order_release);
  return f;
}

int GenericFs::OpenFd(const std::string &raw_path, int flags, int mode) {
  Filesystem *f = Connected();
  return f ? f->OpenFd(StripClioPrefix(raw_path), flags, mode) : -1;
}

FsSsize GenericFs::ReadFd(int fd, void *buf, size_t count) {
  Filesystem *f = Opened();
  return f ? f->ReadFd(fd, buf, count) : -1;
}

FsSsize GenericFs::WriteFd(int fd, const void *buf, size_t count) {
  Filesystem *f = Opened();
  return f ? f->WriteFd(fd, buf, count) : -1;
}

FsSsize GenericFs::PreadFd(int fd, void *buf, size_t count, FsOff offset) {
  Filesystem *f = Opened();
  return f ? f->PreadFd(fd, buf, count, offset) : -1;
}

FsSsize GenericFs::PwriteFd(int fd, const void *buf, size_t count,
                            FsOff offset) {
  Filesystem *f = Opened();
  return f ? f->PwriteFd(fd, buf, count, offset) : -1;
}

FsOff GenericFs::SeekFd(int fd, FsOff offset, int whence) {
  Filesystem *f = Opened();
  return f ? f->SeekFd(fd, offset, whence) : -1;
}

FsOff GenericFs::TellFd(int fd) {
  Filesystem *f = Opened();
  return f ? f->TellFd(fd) : -1;
}

FsOff GenericFs::SizeFd(int fd) {
  Filesystem *f = Opened();
  return f ? f->SizeFd(fd) : -1;
}

int GenericFs::CloseFd(int fd) {
  Filesystem *f = Opened();
  return f ? f->CloseFd(fd) : -1;
}

int GenericFs::SyncFd(int fd) {
  Filesystem *f = Opened();
  return f ? f->SyncFd(fd) : -1;
}

int GenericFs::FtruncateFd(int fd, FsOff length) {
  Filesystem *f = Opened();
  return f ? f->FtruncateFd(fd, length) : -1;
}

int GenericFs::TruncatePath(const std::string &raw_path, FsOff length) {
  Filesystem *f = Connected();
  return f ? f->TruncatePath(StripClioPrefix(raw_path), length) : -1;
}

int GenericFs::RemovePath(const std::string &raw_path) {
  Filesystem *f = Connected();
  return f ? f->RemovePath(StripClioPrefix(raw_path)) : -1;
}

int GenericFs::RenamePath(const std::string &raw_src,
                          const std::string &raw_dst) {
  Filesystem *f = Connected();
  return f ? f->RenamePath(StripClioPrefix(raw_src), StripClioPrefix(raw_dst))
           : -1;
}

int GenericFs::ReaddirPath(const std::string &raw_path,
                           std::vector<std::string> *out) {
  Filesystem *f = Connected();
  return f ? f->ReaddirPath(StripClioPrefix(raw_path), out) : -1;
}

GenericFs *GetGenericFs() {
  // Never destroyed: interceptors run during static destruction.
  static GenericFs *g = new GenericFs();
  return g;
}

}  // namespace clio::cte::fs
