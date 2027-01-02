/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

#include "clio_cte/generic_fs/generic_fs.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>

#include "clio_ctp/util/logging.h"
#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/pool_client.h"

namespace clio::cte::fs {

// Out of line so the interface's type information lives in this library
// once: every module client and every caller cast against the same type.
Filesystem::~Filesystem() = default;

int Filesystem::ReaddirPlusPath(const std::string &path,
                                std::vector<FsDirEntry> *out) {
  std::vector<std::string> names;
  if (ReaddirPath(path, &names) != 0) return -1;
  const std::string dir =
      (!path.empty() && path.back() == '/') ? path : path + "/";
  out->clear();
  out->reserve(names.size());
  for (auto &n : names) {
    FsDirEntry e;
    FsStat st;
    // An entry removed since the listing is still listed, typeless.
    if (StatPathInfo(dir + n, &st) == 0) {
      e.ino = st.st_ino;
      e.mode = st.st_mode & kFsModeTypeMask;
    }
    e.name = std::move(n);
    out->push_back(std::move(e));
  }
  return 0;
}

int Filesystem::FallocateFd(int fd, int mode, FsOff offset, FsOff length) {
  if ((mode & ~(kFsFallocKeepSize | kFsFallocZeroRange)) != 0) {
    errno = EOPNOTSUPP;  // punch / collapse / insert change the layout
    return -1;
  }
  if (offset < 0 || length <= 0) {
    errno = EINVAL;
    return -1;
  }
  const FsOff size = SizeFd(fd);
  if (size < 0) return -1;
  const FsOff end = offset + length;
  const bool keep = (mode & kFsFallocKeepSize) != 0;
  if ((mode & kFsFallocZeroRange) != 0) {
    // Zero what the file holds in the range; past EOF only when growing.
    const FsOff zero_end = keep ? std::min(end, size) : end;
    static const std::vector<char> kZeros(1u << 20, 0);
    for (FsOff at = offset; at < zero_end;) {
      const size_t n = static_cast<size_t>(
          std::min<FsOff>(zero_end - at, static_cast<FsOff>(kZeros.size())));
      const FsSsize w = PwriteFd(fd, kZeros.data(), n, at);
      if (w <= 0) {
        if (w == 0) errno = EIO;
        return -1;
      }
      at += w;
    }
    return 0;
  }
  // Plain allocation: storage is reserved on write, so only the size moves.
  if (keep || end <= size) return 0;
  return FtruncateFd(fd, end);
}

#ifdef __linux__
namespace {
/** @return the number NAME=<number> gives in a /proc/<pid>/environ image,
 *          or -1 without one */
long EnvironInt(const std::string &env, const std::string &name) {
  const std::string key = name + "=";
  size_t at = env.compare(0, key.size(), key) == 0
                  ? 0
                  : env.find(std::string(1, '\0') + key);
  if (at == std::string::npos) return -1;
  if (env[at] == '\0') ++at;
  return std::strtol(env.c_str() + at + key.size(), nullptr, 10);
}

/** @return the /proc/<pid>/environ image, empty if it cannot be read */
std::string ReadEnviron(int pid) {
  std::ifstream f("/proc/" + std::to_string(pid) + "/environ",
                  std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
}

/** @return whether /proc/<pid>/environ names a job of several nodes */
bool ReadSpansNodes(int pid) {
  const std::string env = ReadEnviron(pid);
  const long ow = EnvironInt(env, "OMPI_COMM_WORLD_SIZE");
  const long ol = EnvironInt(env, "OMPI_COMM_WORLD_LOCAL_SIZE");
  const long pw = EnvironInt(env, "PMI_SIZE");
  const long pl = EnvironInt(env, "MPI_LOCALNRANKS");
  return (ow > 0 && ol > 0 && ow > ol) || (pw > 0 && pl > 0 && pw > pl) ||
         (EnvironInt(env, "SLURM_STEP_NUM_NODES") > 1 &&
          EnvironInt(env, "SLURM_PROCID") >= 0);
}
}  // namespace

bool ProcessSpansNodes(int pid) {
  if (pid <= 0) return false;
  using Clock = std::chrono::steady_clock;
  constexpr std::chrono::seconds kKeep(10);  // a pid may be reused
  constexpr size_t kMaxKept = 4096;
  static std::mutex mu;
  static std::unordered_map<int, std::pair<bool, Clock::time_point>> kept;
  const auto now = Clock::now();
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = kept.find(pid);
    if (it != kept.end() && now - it->second.second < kKeep) {
      return it->second.first;
    }
  }
  const bool spans = ReadSpansNodes(pid);
  std::lock_guard<std::mutex> g(mu);
  if (kept.size() > kMaxKept) kept.clear();
  kept[pid] = {spans, now};
  return spans;
}

bool ProcessInParallelJob(int pid) {
  if (pid <= 0) return false;
  const std::string env = ReadEnviron(pid);
  return EnvironInt(env, "OMPI_COMM_WORLD_SIZE") > 1 ||
         EnvironInt(env, "PMI_SIZE") > 1 ||
         (EnvironInt(env, "SLURM_STEP_NUM_TASKS") > 1 &&
          EnvironInt(env, "SLURM_PROCID") >= 0);
}
#else
bool ProcessSpansNodes(int) { return false; }  // no /proc to read it from
bool ProcessInParallelJob(int) { return false; }
#endif

std::string GenericFs::PoolName() {
  const char *v = std::getenv("CLIO_FS_POOL");
  return (v != nullptr && *v != '\0') ? std::string(v) : kDefaultPool;
}

bool GenericFs::Create(const std::string &pool) {
  std::lock_guard<std::mutex> g(connect_mu_);
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    HLOG(kError, "GenericFs: runtime client init failed");
    auto *ipc = CLIO_IPC;
    errno = (ipc != nullptr && ipc->RuntimeIsOtherBuild()) ? EPROTO : EIO;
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

namespace {
/**
 * Create the missing ancestor directories of a path, outermost first. A
 * failure (EEXIST above all) is left to the create that follows.
 * @param f the filesystem
 * @param path the path, without its clio:: marker
 */
void MakeParents(Filesystem *f, const std::string &path) {
  for (size_t pos = path.find('/', 1); pos != std::string::npos;
       pos = path.find('/', pos + 1)) {
    f->MkdirPath(path.substr(0, pos), 0755);
  }
}
}  // namespace

int GenericFs::OpenFd(const std::string &raw_path, int flags, int mode) {
  Filesystem *f = Connected();
  if (f == nullptr) return -1;
  const std::string path = StripClioPrefix(raw_path);
  const int fd = f->OpenFd(path, flags, mode);
  if (fd >= 0 || errno != ENOENT || (flags & O_CREAT) == 0) return fd;
  // An intercepted path mirrors a host path whose directories need not exist
  // in the filesystem yet. The FUSE mount calls the module itself, not this:
  // a create there must not bring back a directory that was removed.
  MakeParents(f, path);
  return f->OpenFd(path, flags, mode);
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

int GenericFs::LinkPath(const std::string &raw_target,
                        const std::string &raw_link) {
  Filesystem *f = Connected();
  return f ? f->LinkPath(StripClioPrefix(raw_target), StripClioPrefix(raw_link))
           : -1;
}

int GenericFs::ReaddirPlusPath(const std::string &raw_path,
                               std::vector<FsDirEntry> *out) {
  Filesystem *f = Connected();
  return f ? f->ReaddirPlusPath(StripClioPrefix(raw_path), out) : -1;
}

int GenericFs::FallocateFd(int fd, int mode, FsOff offset, FsOff length) {
  Filesystem *f = Opened();
  return f ? f->FallocateFd(fd, mode, offset, length) : -1;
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

int GenericFs::SpaceInfo(FsSpace *out) {
  constexpr auto kTtl = std::chrono::seconds(1);
  Filesystem *f = Connected();
  if (f == nullptr) return -1;
  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> g(space_mu_);
    if (space_valid_ && (space_asking_ || now - space_at_ < kTtl)) {
      *out = space_;
      return 0;
    }
    space_asking_ = true;
  }
  FsSpace got;
  const int rc = f->SpaceInfo(&got);
  const int err = errno;
  std::lock_guard<std::mutex> g(space_mu_);
  space_asking_ = false;
  if (rc == 0) {
    space_ = got;
    space_valid_ = true;
  }
  space_at_ = now;  // after a failure too: do not ask dead nodes every time
  if (!space_valid_) {
    errno = err;
    return -1;
  }
  *out = space_;
  return 0;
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
