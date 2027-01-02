/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file single_fs_client.cc
 * The single_fs client: inode operations as OpTasks, and the path and
 * descriptor API (clio::cte::fs::Filesystem) on top of them.
 */

#include <clio_cte/single_fs/single_fs_client.h>

#include <fcntl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

#include <clio_ctp/introspect/system_info.h>
#include <clio_ctp/util/logging.h>

// MSVC's <fcntl.h> has O_RDONLY/O_WRONLY/O_RDWR but no O_ACCMODE mask.
#ifndef O_ACCMODE
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif

namespace clio::cte::single_fs {

namespace {

using clio::run::u32;
using clio::run::u64;

/** This process's user and group (portable: no getuid on Windows). */
u32 Uid() { return static_cast<u32>(CTP_SYSTEM_INFO->uid_); }
u32 Gid() { return static_cast<u32>(CTP_SYSTEM_INFO->gid_); }

/** Split "a/b/c" into its non-empty components. */
std::vector<std::string> Components(const std::string &path) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < path.size()) {
    while (i < path.size() && path[i] == '/') ++i;
    size_t j = i;
    while (j < path.size() && path[j] != '/') ++j;
    if (j > i) {
      std::string c = path.substr(i, j - i);
      if (c == "..") {
        if (!out.empty()) out.pop_back();
      } else if (c != ".") {
        out.push_back(std::move(c));
      }
    }
    i = j;
  }
  return out;
}

/** @return the path without "." and "..", as the owner walks it */
std::string CleanPath(const std::string &path) {
  std::string walk;
  for (const auto &c : Components(path)) walk += "/" + c;
  return walk;
}

/** Set errno from an error code and return -1 (0 passes through). */
int Fail(int rc) {
  if (rc == 0) return 0;
  errno = rc;
  return -1;
}

}  // namespace

// ---- inode API --------------------------------------------------------------

int Client::Lookup(u64 parent, const std::string &name, OpAttr *out) {
  auto t = NewOp(SingleFsOp::kLookup);
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = f->attr_;
  return rc;
}

void Client::Forget(u64 ino, u64 n) {
  auto t = NewOp(SingleFsOp::kForget);
  t->ino_ = ino;
  t->n_ = n;
  Go(t);
}

int Client::GetAttr(u64 ino, OpAttr *out) {
  auto t = NewOp(SingleFsOp::kGetAttr);
  t->ino_ = ino;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = f->attr_;
  return rc;
}

int Client::CreateNode(u64 parent, const std::string &name, u32 type, u32 mode,
                       u32 uid, u32 gid, const std::string &target, bool excl,
                       OpAttr *out, bool *created) {
  auto t = NewOp(SingleFsOp::kCreate);
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  t->type_ = type;
  t->mode_ = mode;
  t->uid_ = uid;
  t->gid_ = gid;
  t->data_ = clio::run::priv::string(CTP_MALLOC, target);
  t->flags_ = excl ? 1 : 0;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = f->attr_;
  if (created != nullptr) *created = f->created_ != 0;
  return rc;
}

int Client::Link(u64 ino, u64 parent, const std::string &name, OpAttr *out) {
  auto t = NewOp(SingleFsOp::kLink);
  t->ino_ = ino;
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = f->attr_;
  return rc;
}

int Client::Unlink(u64 parent, const std::string &name) {
  auto t = NewOp(SingleFsOp::kUnlink);
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::Rmdir(u64 parent, const std::string &name) {
  auto t = NewOp(SingleFsOp::kRmdir);
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::Rename(u64 parent, const std::string &name, u64 parent2,
                   const std::string &name2, u32 flags) {
  auto t = NewOp(SingleFsOp::kRename);
  t->parent_ = parent;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  t->parent2_ = parent2;
  t->name2_ = clio::run::priv::string(CTP_MALLOC, name2);
  t->flags_ = flags;
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::SetAttr(u64 ino, u32 mask, const OpAttr &in, OpAttr *out) {
  auto t = NewOp(SingleFsOp::kSetAttr);
  t->ino_ = ino;
  t->flags_ = mask;
  t->attr_ = in;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = f->attr_;
  return rc;
}

int Client::Readlink(u64 ino, std::string *target) {
  auto t = NewOp(SingleFsOp::kReadlink);
  t->ino_ = ino;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && target != nullptr) *target = f->data_.str();
  return rc;
}

int Client::Readdir(u64 dir, u64 after, size_t max,
                    std::vector<OpDirItem> *out) {
  auto t = NewOp(SingleFsOp::kReaddir);
  t->ino_ = dir;
  t->off_ = after;
  t->n_ = max;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && out != nullptr) *out = DecodeDirItems(f->data_.str());
  return rc;
}

int Client::SetXattr(u64 ino, const std::string &name,
                     const std::string &value, int flags) {
  auto t = NewOp(SingleFsOp::kSetXattr);
  t->ino_ = ino;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  t->data_ = clio::run::priv::string(CTP_MALLOC, value);
  t->flags_ = static_cast<u32>(flags);
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::GetXattr(u64 ino, const std::string &name, std::string *value) {
  auto t = NewOp(SingleFsOp::kGetXattr);
  t->ino_ = ino;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && value != nullptr) *value = f->data_.str();
  return rc;
}

int Client::ListXattr(u64 ino, std::string *names) {
  auto t = NewOp(SingleFsOp::kListXattr);
  t->ino_ = ino;
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0 && names != nullptr) *names = f->data_.str();
  return rc;
}

int Client::RemoveXattr(u64 ino, const std::string &name) {
  auto t = NewOp(SingleFsOp::kRemoveXattr);
  t->ino_ = ino;
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::Open(u64 ino, int flags) {
  auto t = NewOp(SingleFsOp::kOpen);
  t->ino_ = ino;
  t->flags_ = static_cast<u32>(flags);
  return static_cast<int>(Go(t)->GetReturnCode());
}

void Client::Release(u64 ino) {
  auto t = NewOp(SingleFsOp::kRelease);
  t->ino_ = ino;
  Go(t);
}

char *Client::AttachBulk(OpTask *t, char *mine, size_t n) {
  constexpr size_t kInlineBytes = 4096;
  if (n <= kInlineBytes) return nullptr;
  auto *rt = CLIO_RUNTIME_MANAGER;
  if (rt->IsRuntime()) {  // one address space: no copy at all
    t->bulk_ = ctp::ipc::ShmPtr<>::FromRaw(mine);
    t->bulk_n_ = n;
    return mine;
  }
  auto *ipc = CLIO_CPU_IPC;
  ctp::ipc::FullPtr<char> b = ipc->AllocateBuffer(n);
  if (b.IsNull()) return nullptr;
  t->bulk_ = b.shm_.template Cast<void>();
  t->bulk_n_ = n;
  return b.ptr_;
}

clio::run::i64 Client::Read(u64 ino, u64 off, size_t n, char *buf) {
  size_t done = 0;
  while (done < n) {
    const size_t want = std::min(n - done, kMaxIo);
    auto t = NewOp(SingleFsOp::kRead);
    t->ino_ = ino;
    t->off_ = off + done;
    t->n_ = want;
    const char *bulk = AttachBulk(t.get(), buf + done, want);
    auto f = Go(t);
    const int rc = static_cast<int>(f->GetReturnCode());
    if (rc != 0) return done > 0 ? static_cast<clio::run::i64>(done) : -rc;
    const size_t got = std::min(static_cast<size_t>(f->result_), want);
    if (bulk != nullptr) {
      if (bulk != buf + done) std::memcpy(buf + done, bulk, got);
    } else {
      const std::string in = f->data_.str();
      std::memcpy(buf + done, in.data(), std::min(got, in.size()));
    }
    done += got;
    if (got < want) break;  // end of file
  }
  return static_cast<clio::run::i64>(done);
}

void Client::FillPayload(OpTask *t, const char *buf, size_t n) {
  // A write's bytes are only read, through this pointer too.
  if (char *bulk = AttachBulk(t, const_cast<char *>(buf), n)) {
    if (bulk != buf) std::memcpy(bulk, buf, n);
  } else {
    t->data_ = clio::run::priv::string(CTP_MALLOC, std::string(buf, n));
  }
}

clio::run::i64 Client::Write(u64 ino, u64 off, const char *buf, size_t n) {
  size_t done = 0;
  while (done < n) {
    const size_t len = std::min(n - done, kMaxIo);
    auto t = NewOp(SingleFsOp::kWrite);
    t->ino_ = ino;
    t->off_ = off + done;
    FillPayload(t.get(), buf + done, len);
    auto f = Go(t);
    const int rc = static_cast<int>(f->GetReturnCode());
    if (rc != 0) return done > 0 ? static_cast<clio::run::i64>(done) : -rc;
    done += static_cast<size_t>(f->result_);
    if (static_cast<size_t>(f->result_) < len) break;
  }
  return static_cast<clio::run::i64>(done);
}

clio::run::i64 Client::Append(u64 ino, const char *buf, size_t n) {
  size_t done = 0;
  while (done < n) {
    const size_t len = std::min(n - done, kMaxIo);
    auto t = NewOp(SingleFsOp::kAppend);
    t->ino_ = ino;
    FillPayload(t.get(), buf + done, len);
    auto f = Go(t);
    const int rc = static_cast<int>(f->GetReturnCode());
    if (rc != 0) return done > 0 ? static_cast<clio::run::i64>(done) : -rc;
    done += static_cast<size_t>(f->result_);
    if (static_cast<size_t>(f->result_) < len) break;
  }
  return static_cast<clio::run::i64>(done);
}

int Client::Allocate(u64 ino, u64 end) {
  auto t = NewOp(SingleFsOp::kAllocate);
  t->ino_ = ino;
  t->off_ = end;
  return static_cast<int>(Go(t)->GetReturnCode());
}

int Client::Settle(SingleFsOp op, u64 ino, OpenFile *f) {
  auto t = NewOp(op);
  t->ino_ = ino;
  if (f != nullptr) {
    t->flags_ = 1;
    t->lost_seen_ = f->lost_seen;
  }
  auto r = Go(t);
  int rc = static_cast<int>(r->GetReturnCode());
  if (f == nullptr || r->mount_ == 0) return rc;
  f->lost_seen = r->lost_seen_;
  // The runtime that took this handle's writes is gone, and with it what it
  // had not made durable: the new one cannot know.
  if (r->mount_ != f->mount && f->unsynced != 0 && rc == 0) rc = EIO;
  if (r->mount_ != f->mount || (op == SingleFsOp::kFsync && rc == 0)) {
    f->unsynced = 0;
  }
  f->mount = r->mount_;
  return rc;
}

void Client::NoteWrite(int fd) {
  std::lock_guard<std::mutex> g(fds_mu_);
  auto it = fds_.find(fd);
  if (it != fds_.end()) it->second.unsynced++;
}

// ---- clio::cte::fs::Filesystem ----------------------------------------------

bool Client::Create(const std::string &pool_name) {
  unsigned major = 0, minor = 0;
  char tail = 0;
  if (std::sscanf(pool_name.c_str(), "%u.%u%c", &major, &minor, &tail) == 2) {
    Init(clio::run::PoolId(major, minor));
    return true;
  }
  // A get-or-create with no pool id is a lookup by name: it returns the
  // composed pool's id.
  auto f = AsyncCreate(clio::run::PoolQuery::Dynamic(), pool_name,
                       clio::run::PoolId::GetNull(), SingleFsConfig());
  f.Wait();
  if (f->GetReturnCode() != 0 || f->new_pool_id_.IsNull()) {
    HLOG(kError, "single_fs Create: no pool named '{}' (rc={})", pool_name,
         f->GetReturnCode());
    return false;
  }
  Init(f->new_pool_id_);
  return true;
}

void Client::ToStat(const OpAttr &a, clio::cte::fs::FsStat *out) const {
  *out = clio::cte::fs::FsStat();
  // Non-zero, and distinct per pool, so (st_dev, st_ino) is a unique key.
  out->st_dev = (static_cast<uint64_t>(pool_id_.major_) << 32 |
                 pool_id_.minor_) + 1;
  u32 kind = clio::cte::fs::kFsModeReg;
  if (a.type == kOpTypeDir) kind = clio::cte::fs::kFsModeDir;
  if (a.type == kOpTypeSymlink) kind = clio::cte::fs::kFsModeLnk;
  out->st_ino = a.ino;
  out->st_mode = kind | (a.mode & 07777);
  out->st_nlink = a.nlink;
  out->st_uid = a.uid;
  out->st_gid = a.gid;
  out->st_size = static_cast<int64_t>(a.size);
  out->st_blksize = 1 << 20;  // the page size: the preferred I/O unit
  out->st_blocks = static_cast<int64_t>((a.size + 511) / 512);
  out->st_atime_ns = static_cast<int64_t>(a.atime);
  out->st_mtime_ns = static_cast<int64_t>(a.mtime);
  out->st_ctime_ns = static_cast<int64_t>(a.ctime);
}

int Client::Resolve(const std::string &path, u64 *ino, OpAttr *attr) {
  // The owner walks the whole path in one call: a call per component made
  // every operation cost more the deeper its path was.
  auto t = NewOp(SingleFsOp::kResolve);
  t->name_ = clio::run::priv::string(CTP_MALLOC, CleanPath(path));
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc != 0) return rc;
  if (ino != nullptr) *ino = f->attr_.ino;
  if (attr != nullptr) *attr = f->attr_;
  return 0;
}

int Client::ResolveParent(const std::string &path, u64 *parent,
                          std::string *name) {
  auto parts = Components(path);
  if (parts.empty()) return EINVAL;
  *name = parts.back();
  parts.pop_back();
  std::string dir;
  for (const auto &p : parts) dir += "/" + p;
  OpAttr a;
  const int rc = Resolve(dir, parent, &a);
  if (rc != 0) return rc;
  return a.type == kOpTypeDir ? 0 : ENOTDIR;
}

bool Client::GetFile(int fd, OpenFile *out) {
  std::lock_guard<std::mutex> g(fds_mu_);
  auto it = fds_.find(fd);
  if (it == fds_.end()) {
    errno = EBADF;
    return false;
  }
  *out = it->second;
  return true;
}

clio::cte::fs::FsOpenHints Client::OpenHints(int fd, int pid) {
  clio::cte::fs::FsOpenHints h;
  bool shared = false;
  {
    std::lock_guard<std::mutex> g(fds_mu_);
    const auto me = fds_.find(fd);
    if (me == fds_.end()) return h;
    h.file_id = me->second.ino;
    h.foreign = me->second.foreign;
    if ((me->second.flags & O_ACCMODE) == O_RDONLY) return h;
    for (const auto &kv : fds_) {
      shared = kv.first != fd && kv.second.ino == me->second.ino &&
               (kv.second.flags & O_ACCMODE) != O_RDONLY;
      if (shared) break;
    }
  }
  h.direct_io = shared && clio::cte::fs::ProcessInParallelJob(pid);
  return h;
}

void Client::MountStarted(clio::cte::fs::DropPagesFn drop_pages) {
  if (watching_.exchange(true)) return;
  watcher_ = std::thread(
      [this, drop = std::move(drop_pages)] { WatchLoop(drop); });
}

void Client::MountStopped() {
  if (watching_.exchange(false) && watcher_.joinable()) watcher_.join();
}

void Client::WatchLoop(const clio::cte::fs::DropPagesFn &drop_pages) {
  constexpr u64 kWaitMs = 500;
  constexpr auto kRetry = std::chrono::milliseconds(100);
  u64 last = 0;
  bool missed = false;
  while (watching_.load()) {
    auto t = NewOp(SingleFsOp::kWatch);
    t->off_ = last;
    t->n_ = kWaitMs;
    auto o = Go(t);
    if (o->GetReturnCode() != 0) {
      missed = true;  // the runtime is away; look again when it is back
      std::this_thread::sleep_for(kRetry);
      continue;
    }
    if (missed && last == 0) drop_pages(0);
    missed = false;
    last = static_cast<u64>(o->result_);
    const std::string ids = o->data_.str();
    for (size_t p = 0; p + sizeof(u64) <= ids.size(); p += sizeof(u64)) {
      u64 ino = 0;
      std::memcpy(&ino, ids.data() + p, sizeof(ino));
      drop_pages(ino);
    }
  }
}

bool Client::IsFdTracked(int fd) {
  std::lock_guard<std::mutex> g(fds_mu_);
  return fds_.count(fd) != 0;
}

int Client::OpenFd(const std::string &path, int flags, int mode) {
  const std::string walk = CleanPath(path);
  if (walk.empty()) return Fail(EINVAL);
  auto t = NewOp(SingleFsOp::kOpenPath);
  t->name_ = clio::run::priv::string(CTP_MALLOC, walk);
  t->flags_ = static_cast<u32>(flags);
  t->mode_ = static_cast<u32>(mode) & 07777;
  t->uid_ = Uid();
  t->gid_ = Gid();
  auto o = Go(t);
  const int rc = static_cast<int>(o->GetReturnCode());
  if (rc != 0) return Fail(rc);
  const int fd = next_fd_.fetch_add(1);
  std::lock_guard<std::mutex> g(fds_mu_);
  fds_[fd] = OpenFile{o->attr_.ino, 0, flags, o->lost_seen_, o->mount_, 0,
                      o->foreign_};
  return fd;
}

clio::cte::fs::FsSsize Client::ReadFd(int fd, void *buf, size_t count) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  const auto n = Read(f.ino, f.pos, count, static_cast<char *>(buf));
  if (n < 0) return Fail(static_cast<int>(-n));
  std::lock_guard<std::mutex> g(fds_mu_);
  fds_[fd].pos = f.pos + static_cast<u64>(n);
  return n;
}

clio::cte::fs::FsSsize Client::WriteFd(int fd, const void *buf,
                                       size_t count) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  const char *p = static_cast<const char *>(buf);
  clio::run::i64 n = 0;
  u64 end = 0;
  if (f.flags & O_APPEND) {
    n = Append(f.ino, p, count);
    OpAttr a;
    if (n >= 0 && GetAttr(f.ino, &a) == 0) end = a.size;
  } else {
    n = Write(f.ino, f.pos, p, count);
    end = f.pos + static_cast<u64>(std::max<clio::run::i64>(n, 0));
  }
  if (n < 0) return Fail(static_cast<int>(-n));
  NoteWrite(fd);
  std::lock_guard<std::mutex> g(fds_mu_);
  fds_[fd].pos = end;
  return n;
}

clio::cte::fs::FsSsize Client::PreadFd(int fd, void *buf, size_t count,
                                       clio::cte::fs::FsOff offset) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  const auto n = Read(f.ino, static_cast<u64>(offset), count,
                      static_cast<char *>(buf));
  return n < 0 ? Fail(static_cast<int>(-n)) : n;
}

clio::cte::fs::FsSsize Client::PwriteFd(int fd, const void *buf, size_t count,
                                        clio::cte::fs::FsOff offset) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  const auto n = Write(f.ino, static_cast<u64>(offset),
                       static_cast<const char *>(buf), count);
  if (n > 0) NoteWrite(fd);
  return n < 0 ? Fail(static_cast<int>(-n)) : n;
}

clio::cte::fs::FsOff Client::SeekFd(int fd, clio::cte::fs::FsOff offset,
                                    int whence) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  clio::cte::fs::FsOff base = 0;
  if (whence == SEEK_CUR) {
    base = static_cast<clio::cte::fs::FsOff>(f.pos);
  } else if (whence == SEEK_END) {
    OpAttr a;
    const int rc = GetAttr(f.ino, &a);
    if (rc != 0) return Fail(rc);
    base = static_cast<clio::cte::fs::FsOff>(a.size);
  } else if (whence != SEEK_SET) {
    return Fail(EINVAL);
  }
  const clio::cte::fs::FsOff pos = base + offset;
  if (pos < 0) return Fail(EINVAL);
  std::lock_guard<std::mutex> g(fds_mu_);
  fds_[fd].pos = static_cast<u64>(pos);
  return pos;
}

clio::cte::fs::FsOff Client::TellFd(int fd) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  return static_cast<clio::cte::fs::FsOff>(f.pos);
}

clio::cte::fs::FsOff Client::SizeFd(int fd) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  OpAttr a;
  const int rc = GetAttr(f.ino, &a);
  if (rc != 0) return Fail(rc);
  return static_cast<clio::cte::fs::FsOff>(a.size);
}

int Client::CloseFd(int fd) {
  OpenFile f;
  {
    std::lock_guard<std::mutex> g(fds_mu_);
    auto it = fds_.find(fd);
    if (it == fds_.end()) return Fail(EBADF);
    f = it->second;
    fds_.erase(it);
  }
  // Only a writer's close reports its data's errors.
  if ((f.flags & O_ACCMODE) != O_RDONLY) {
    return Fail(Settle(SingleFsOp::kRelease, f.ino, &f));
  }
  Release(f.ino);
  return 0;
}

int Client::SyncFd(int fd) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  const u64 covered = f.unsynced;
  const int rc = Settle(SingleFsOp::kFsync, f.ino, &f);
  std::lock_guard<std::mutex> g(fds_mu_);
  auto it = fds_.find(fd);
  if (it != fds_.end()) {
    // Writes made while the sync ran stay counted.
    it->second.unsynced -= std::min(it->second.unsynced, covered - f.unsynced);
    it->second.lost_seen = std::max(it->second.lost_seen, f.lost_seen);
    it->second.mount = f.mount;
  }
  return Fail(rc);
}

int Client::FlushFd(int fd) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  if ((f.flags & O_ACCMODE) == O_RDONLY) return 0;
  // f is a copy: programs ignore close's result, so an fsync through a
  // duplicate of the descriptor must still report the loss.
  return Fail(Settle(SingleFsOp::kFlush, f.ino, &f));
}

int Client::FtruncateFd(int fd, clio::cte::fs::FsOff length) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  if (length < 0) return Fail(EINVAL);
  OpAttr in;
  in.size = static_cast<u64>(length);
  return Fail(SetAttr(f.ino, kOpSetSize, in, nullptr));
}

int Client::StatFdInfo(int fd, clio::cte::fs::FsStat *out) {
  OpenFile f;
  if (!GetFile(fd, &f)) return -1;
  OpAttr a;
  const int rc = GetAttr(f.ino, &a);
  if (rc != 0) return Fail(rc);
  ToStat(a, out);
  return 0;
}

int Client::TruncatePath(const std::string &path,
                         clio::cte::fs::FsOff length) {
  if (length < 0) return Fail(EINVAL);
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  OpAttr in;
  in.size = static_cast<u64>(length);
  return Fail(SetAttr(ino, kOpSetSize, in, nullptr));
}

int Client::RemovePath(const std::string &path) {
  u64 parent = 0;
  std::string name;
  int rc = ResolveParent(path, &parent, &name);
  if (rc != 0) return Fail(rc);
  OpAttr a;
  rc = Lookup(parent, name, &a);
  if (rc != 0) return Fail(rc);
  Forget(a.ino, 1);
  return Fail(a.type == kOpTypeDir ? Rmdir(parent, name) : Unlink(parent, name));
}

int Client::RenamePath(const std::string &src, const std::string &dst) {
  u64 p1 = 0, p2 = 0;
  std::string n1, n2;
  int rc = ResolveParent(src, &p1, &n1);
  if (rc == 0) rc = ResolveParent(dst, &p2, &n2);
  if (rc != 0) return Fail(rc);
  return Fail(Rename(p1, n1, p2, n2, 0));
}

int Client::ReaddirPath(const std::string &path,
                        std::vector<std::string> *out) {
  u64 dir = 0;
  OpAttr a;
  int rc = Resolve(path, &dir, &a);
  if (rc != 0) return Fail(rc);
  if (a.type != kOpTypeDir) return Fail(ENOTDIR);
  out->clear();
  u64 after = 0;
  for (;;) {
    std::vector<OpDirItem> items;
    rc = Readdir(dir, after, 1024, &items);
    if (rc != 0) return Fail(rc);
    if (items.empty()) break;
    for (auto &d : items) {
      after = d.cookie;
      if (d.name != "." && d.name != "..") out->push_back(std::move(d.name));
    }
  }
  return 0;
}

int Client::ReaddirPlusPath(const std::string &path,
                            std::vector<clio::cte::fs::FsDirEntry> *out) {
  u64 dir = 0;
  OpAttr a;
  int rc = Resolve(path, &dir, &a);
  if (rc != 0) return Fail(rc);
  if (a.type != kOpTypeDir) return Fail(ENOTDIR);
  out->clear();
  u64 after = 0;
  for (;;) {
    std::vector<OpDirItem> items;
    rc = Readdir(dir, after, 1024, &items);
    if (rc != 0) return Fail(rc);
    if (items.empty()) break;
    for (auto &d : items) {
      after = d.cookie;
      if (d.name == "." || d.name == "..") continue;
      clio::cte::fs::FsDirEntry e;
      e.name = std::move(d.name);
      e.ino = d.ino;
      e.mode = d.type == kOpTypeDir       ? clio::cte::fs::kFsModeDir
               : d.type == kOpTypeSymlink ? clio::cte::fs::kFsModeLnk
                                          : clio::cte::fs::kFsModeReg;
      out->push_back(std::move(e));
    }
  }
  return 0;
}

int Client::LinkPath(const std::string &target, const std::string &link) {
  u64 ino = 0;
  OpAttr a;
  int rc = Resolve(target, &ino, &a);
  if (rc != 0) return Fail(rc);
  if (a.type == kOpTypeDir) return Fail(EPERM);
  u64 parent = 0;
  std::string name;
  rc = ResolveParent(link, &parent, &name);
  if (rc != 0) return Fail(rc);
  OpAttr out;
  rc = Link(ino, parent, name, &out);
  if (rc != 0) return Fail(rc);
  Forget(out.ino, 1);
  return 0;
}

int Client::StatPathInfo(const std::string &path,
                         clio::cte::fs::FsStat *out) {
  OpAttr a;
  const int rc = Resolve(path, nullptr, &a);
  if (rc != 0) return Fail(rc);
  ToStat(a, out);
  return 0;
}

int Client::MkdirPath(const std::string &path, uint32_t mode) {
  u64 parent = 0;
  std::string name;
  int rc = ResolveParent(path, &parent, &name);
  if (rc != 0) return Fail(rc);
  OpAttr a;
  bool created = false;
  rc = CreateNode(parent, name, kOpTypeDir, mode & 07777u,
                  Uid(), Gid(),
                  std::string(), true, &a, &created);
  if (rc != 0) return Fail(rc);
  Forget(a.ino, 1);
  return 0;
}

int Client::RmdirPath(const std::string &path) {
  u64 parent = 0;
  std::string name;
  const int rc = ResolveParent(path, &parent, &name);
  if (rc != 0) return Fail(rc);
  return Fail(Rmdir(parent, name));
}

int Client::SymlinkPath(const std::string &target, const std::string &path) {
  u64 parent = 0;
  std::string name;
  int rc = ResolveParent(path, &parent, &name);
  if (rc != 0) return Fail(rc);
  OpAttr a;
  bool created = false;
  rc = CreateNode(parent, name, kOpTypeSymlink, 0777u,
                  Uid(), Gid(),
                  target, true, &a, &created);
  if (rc != 0) return Fail(rc);
  Forget(a.ino, 1);
  return 0;
}

int Client::ReadlinkPath(const std::string &path, std::string *target) {
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  return Fail(Readlink(ino, target));
}

int Client::ChmodPath(const std::string &path, uint32_t mode) {
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  OpAttr in;
  in.mode = mode & 07777u;
  return Fail(SetAttr(ino, kOpSetMode, in, nullptr));
}

int Client::UtimensPath(const std::string &path, int64_t atime_ns,
                        int64_t mtime_ns) {
  u32 mask = 0;
  OpAttr in;
  if (atime_ns != clio::cte::fs::kFsTimeOmit) {
    mask |= kOpSetAtime;
    in.atime = static_cast<u64>(atime_ns);
  }
  if (mtime_ns != clio::cte::fs::kFsTimeOmit) {
    mask |= kOpSetMtime;
    in.mtime = static_cast<u64>(mtime_ns);
  }
  if (mask == 0) return 0;
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  return Fail(SetAttr(ino, mask, in, nullptr));
}

int Client::GetxattrPath(const std::string &path, const std::string &name,
                         std::string *value) {
  // One call: the kernel asks for security.capability before every write.
  auto t = NewOp(SingleFsOp::kGetXattr);
  t->name_ = clio::run::priv::string(CTP_MALLOC, name);
  t->name2_ = clio::run::priv::string(CTP_MALLOC, CleanPath(path));
  auto f = Go(t);
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc == 0) *value = f->data_.str();
  return Fail(rc);
}

int Client::SetxattrPath(const std::string &path, const std::string &name,
                         const std::string &value, int flags) {
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  return Fail(SetXattr(ino, name, value, flags));
}

int Client::ListxattrPath(const std::string &path,
                          std::vector<std::string> *names) {
  u64 ino = 0;
  int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  std::string all;
  rc = ListXattr(ino, &all);
  if (rc != 0) return Fail(rc);
  names->clear();
  for (size_t i = 0; i < all.size();) {
    const size_t end = all.find('\0', i);
    const size_t stop = end == std::string::npos ? all.size() : end;
    if (stop > i) names->emplace_back(all.substr(i, stop - i));
    i = stop + 1;
  }
  return 0;
}

int Client::RemovexattrPath(const std::string &path, const std::string &name) {
  u64 ino = 0;
  const int rc = Resolve(path, &ino, nullptr);
  if (rc != 0) return Fail(rc);
  return Fail(RemoveXattr(ino, name));
}

int Client::SpaceInfo(clio::cte::fs::FsSpace *out) {
  auto f = Go(NewOp(SingleFsOp::kSpace));
  const int rc = static_cast<int>(f->GetReturnCode());
  if (rc != 0) return Fail(rc);
  out->total_bytes = f->attr_.size;
  out->free_bytes = static_cast<u64>(f->result_);
  return 0;
}

}  // namespace clio::cte::single_fs

CLIO_CLIENT_CC(clio::cte::single_fs::Client)
