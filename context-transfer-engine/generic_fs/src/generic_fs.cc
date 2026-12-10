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

std::string GenericFs::PoolName() {
  const char *v = std::getenv("CLIO_FS_POOL");
  return (v != nullptr && *v != '\0') ? std::string(v) : kDefaultPool;
}

bool GenericFs::Create(const std::string &pool) {
  std::lock_guard<std::mutex> g(connect_mu_);
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    HLOG(kError, "GenericFs: runtime client init failed");
    errno = EIO;
    return false;
  }
  // The runtime names the client library of the chimod that runs `pool`;
  // GetPoolClient loads it, instantiates the client and casts it.
  Filesystem *f = CLIO_POOL_MANAGER->GetPoolClient<Filesystem>(pool);
  if (f == nullptr) {
    HLOG(kError,
         "GenericFs: pool '{}' has no filesystem client (no such pool, or "
         "its chimod's client is not a clio::cte::fs::Filesystem)", pool);
    errno = EIO;
    return false;
  }
  if (!f->Create(pool)) {
    HLOG(kError, "GenericFs: Create of filesystem pool '{}' failed", pool);
    errno = EIO;
    return false;
  }
  fs_.store(f, std::memory_order_release);
  return true;
}

Filesystem *GenericFs::Connected() {
  Filesystem *f = fs_.load(std::memory_order_acquire);
  if (f != nullptr) return f;
  if (!Create(PoolName())) return nullptr;
  return fs_.load(std::memory_order_acquire);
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

int GenericFs::MkdirPath(const std::string &raw_path, uint32_t mode) {
  Filesystem *f = Connected();
  return f ? f->MkdirPath(StripClioPrefix(raw_path), mode) : -1;
}

int GenericFs::RmdirPath(const std::string &raw_path) {
  Filesystem *f = Connected();
  return f ? f->RmdirPath(StripClioPrefix(raw_path)) : -1;
}

int GenericFs::SymlinkPath(const std::string &target,
                           const std::string &raw_path) {
  Filesystem *f = Connected();
  return f ? f->SymlinkPath(target, StripClioPrefix(raw_path)) : -1;
}

int GenericFs::ReadlinkPath(const std::string &raw_path, std::string *target) {
  Filesystem *f = Connected();
  return f ? f->ReadlinkPath(StripClioPrefix(raw_path), target) : -1;
}

int GenericFs::ChmodPath(const std::string &raw_path, uint32_t mode) {
  Filesystem *f = Connected();
  return f ? f->ChmodPath(StripClioPrefix(raw_path), mode) : -1;
}

int GenericFs::UtimensPath(const std::string &raw_path, int64_t atime_ns,
                           int64_t mtime_ns) {
  Filesystem *f = Connected();
  return f ? f->UtimensPath(StripClioPrefix(raw_path), atime_ns, mtime_ns)
           : -1;
}

int GenericFs::GetxattrPath(const std::string &raw_path,
                            const std::string &name, std::string *value) {
  Filesystem *f = Connected();
  return f ? f->GetxattrPath(StripClioPrefix(raw_path), name, value) : -1;
}

int GenericFs::SetxattrPath(const std::string &raw_path,
                            const std::string &name, const std::string &value,
                            int flags) {
  Filesystem *f = Connected();
  return f ? f->SetxattrPath(StripClioPrefix(raw_path), name, value, flags)
           : -1;
}

int GenericFs::ListxattrPath(const std::string &raw_path,
                             std::vector<std::string> *names) {
  Filesystem *f = Connected();
  return f ? f->ListxattrPath(StripClioPrefix(raw_path), names) : -1;
}

int GenericFs::RemovexattrPath(const std::string &raw_path,
                               const std::string &name) {
  Filesystem *f = Connected();
  return f ? f->RemovexattrPath(StripClioPrefix(raw_path), name) : -1;
}

FsSsize GenericFs::ReadResidentFd(int fd, void *buf, size_t count,
                                  FsOff offset) {
  Filesystem *f = fs_.load(std::memory_order_acquire);
  return f ? f->ReadResidentFd(fd, buf, count, offset) : -1;
}

int GenericFs::StatPathInfo(const std::string &raw_path, FsStat *out) {
  Filesystem *f = Connected();
  return f ? f->StatPathInfo(StripClioPrefix(raw_path), out) : -1;
}

GenericFs *GetGenericFs() {
  // Never destroyed: interceptors run during static destruction.
  static GenericFs *g = new GenericFs();
  return g;
}

}  // namespace clio::cte::fs
