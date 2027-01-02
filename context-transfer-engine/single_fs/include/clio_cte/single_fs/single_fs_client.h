/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file single_fs_client.h
 * Client of the single_fs chimod. Every call is an OpTask to the container
 * that owns the namespace (container 0). Two APIs:
 *   - inode operations (Lookup, GetAttr, ...), the shape FUSE's low-level
 *     API uses, as async futures and blocking helpers;
 *   - clio::cte::fs::Filesystem (paths and descriptors), so GenericFs and
 *     the POSIX / STDIO / MPI-IO adapters reach it like any filesystem.
 */

#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_

#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_cte/generic_fs/filesystem.h>
#include <clio_cte/single_fs/single_fs_tasks.h>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace clio::cte::single_fs {

class Client : public clio::run::ContainerClient,
               public clio::cte::fs::Filesystem {
 public:
  /** Descriptors this client issues start here (kept clear of real fds). */
  static constexpr int kFdBase = 8192;
  /** Largest read or write one task carries. */
  static constexpr size_t kMaxIo = 4u << 20;

  Client() = default;
  explicit Client(const clio::run::PoolId &pool_id) { Init(pool_id); }
  /** Movable (the generated runtime Init assigns a fresh client): the pool
   *  binding and the descriptor table move. */
  Client(Client &&o) noexcept { *this = std::move(o); }
  Client &operator=(Client &&o) noexcept {
    if (this == &o) return *this;
    clio::run::ContainerClient::operator=(o);
    std::scoped_lock l(fds_mu_, o.fds_mu_);
    fds_ = std::move(o.fds_);
    next_fd_.store(o.next_fd_.load());
    return *this;
  }

  /** Create the pool, or look it up by name (a null custom id). */
  clio::run::Future<CreateTask> AsyncCreate(
      const clio::run::PoolQuery &pool_query, const std::string &pool_name,
      const clio::run::PoolId &custom_pool_id, const SingleFsConfig &params) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        SingleFsConfig::chimod_lib_name, pool_name, custom_pool_id, this,
        params);
    return ipc->Send(task);
  }

  /** A blank operation for this pool, routed to the namespace's owner. */
  clio::run::shared_ptr<OpTask> NewOp(SingleFsOp op) {
    return CLIO_CPU_IPC->NewTask<OpTask>(clio::run::CreateTaskId(), pool_id_,
                                         clio::run::PoolQuery::DirectId(0),
                                         op);
  }

  /**
   * Give a read or write a buffer for its bytes (OpTask::bulk_). Go frees it
   * with the task.
   * @param t the operation
   * @param mine the caller's own buffer, used itself inside the runtime
   * @param n bytes
   * @return where the client's side of them is; null: too few to be worth it,
   *         or no buffer to be had, and they go in OpTask::data_
   */
  char *AttachBulk(OpTask *t, char *mine, size_t n);
  /** Put a write's bytes into its request. */
  void FillPayload(OpTask *t, const char *buf, size_t n);

  /** Send an operation. */
  clio::run::Future<OpTask> AsyncOp(clio::run::shared_ptr<OpTask> task) {
    return CLIO_CPU_IPC->Send(task);
  }

  // ---- inode API (blocking; each returns 0 or an errno) ----
  int Lookup(clio::run::u64 parent, const std::string &name, OpAttr *out);
  void Forget(clio::run::u64 ino, clio::run::u64 n);
  int GetAttr(clio::run::u64 ino, OpAttr *out);
  int CreateNode(clio::run::u64 parent, const std::string &name,
                 clio::run::u32 type, clio::run::u32 mode, clio::run::u32 uid,
                 clio::run::u32 gid, const std::string &target, bool excl,
                 OpAttr *out, bool *created);
  int Link(clio::run::u64 ino, clio::run::u64 parent, const std::string &name,
           OpAttr *out);
  int Unlink(clio::run::u64 parent, const std::string &name);
  int Rmdir(clio::run::u64 parent, const std::string &name);
  int Rename(clio::run::u64 parent, const std::string &name,
             clio::run::u64 parent2, const std::string &name2,
             clio::run::u32 flags);
  int SetAttr(clio::run::u64 ino, clio::run::u32 mask, const OpAttr &in,
              OpAttr *out);
  int Readlink(clio::run::u64 ino, std::string *target);
  int Readdir(clio::run::u64 dir, clio::run::u64 after, size_t max,
              std::vector<OpDirItem> *out);
  int SetXattr(clio::run::u64 ino, const std::string &name,
               const std::string &value, int flags);
  int GetXattr(clio::run::u64 ino, const std::string &name,
               std::string *value);
  int ListXattr(clio::run::u64 ino, std::string *names);
  int RemoveXattr(clio::run::u64 ino, const std::string &name);
  int Open(clio::run::u64 ino, int flags);
  void Release(clio::run::u64 ino);
  /** @return bytes read, or -errno */
  clio::run::i64 Read(clio::run::u64 ino, clio::run::u64 off, size_t n,
                      char *buf);
  /** @return bytes written, or -errno */
  clio::run::i64 Write(clio::run::u64 ino, clio::run::u64 off,
                       const char *buf, size_t n);
  /** @return bytes written, or -errno */
  clio::run::i64 Append(clio::run::u64 ino, const char *buf, size_t n);
  int Allocate(clio::run::u64 ino, clio::run::u64 end);
  int Fsync(clio::run::u64 ino) { return Settle(SingleFsOp::kFsync, ino); }
  int Flush(clio::run::u64 ino) { return Settle(SingleFsOp::kFlush, ino); }

  // ---- clio::cte::fs::Filesystem ----
  bool Create(const std::string &pool_name) override;
  bool IsFdTracked(int fd) override;
  int OpenFd(const std::string &path, int flags, int mode) override;
  clio::cte::fs::FsSsize ReadFd(int fd, void *buf, size_t count) override;
  clio::cte::fs::FsSsize WriteFd(int fd, const void *buf,
                                 size_t count) override;
  clio::cte::fs::FsSsize PreadFd(int fd, void *buf, size_t count,
                                 clio::cte::fs::FsOff offset) override;
  clio::cte::fs::FsSsize PwriteFd(int fd, const void *buf, size_t count,
                                  clio::cte::fs::FsOff offset) override;
  clio::cte::fs::FsOff SeekFd(int fd, clio::cte::fs::FsOff offset,
                              int whence) override;
  clio::cte::fs::FsOff TellFd(int fd) override;
  clio::cte::fs::FsOff SizeFd(int fd) override;
  int CloseFd(int fd) override;
  int SyncFd(int fd) override;
  /** close(2) of one descriptor: report its lost writes, sync nothing. */
  int FlushFd(int fd) override;
  int FtruncateFd(int fd, clio::cte::fs::FsOff length) override;
  int StatFdInfo(int fd, clio::cte::fs::FsStat *out) override;
  int TruncatePath(const std::string &path,
                   clio::cte::fs::FsOff length) override;
  int RemovePath(const std::string &path) override;
  int RenamePath(const std::string &src, const std::string &dst) override;
  int MkdirPath(const std::string &path, uint32_t mode) override;
  int RmdirPath(const std::string &path) override;
  int SymlinkPath(const std::string &target, const std::string &path) override;
  int LinkPath(const std::string &target, const std::string &link) override;
  int ReaddirPlusPath(const std::string &path,
                      std::vector<clio::cte::fs::FsDirEntry> *out) override;
  int ReadlinkPath(const std::string &path, std::string *target) override;
  int ChmodPath(const std::string &path, uint32_t mode) override;
  int UtimensPath(const std::string &path, int64_t atime_ns,
                  int64_t mtime_ns) override;
  int GetxattrPath(const std::string &path, const std::string &name,
                   std::string *value) override;
  int SetxattrPath(const std::string &path, const std::string &name,
                   const std::string &value, int flags) override;
  /**
   * single_fs serves one node, so a mount may cache like a local
   * filesystem: names and attributes for a second, and pages across opens
   * while a file is unchanged. The mount expires what the kernel holds under
   * a file's other hard links itself.
   */
  clio::cte::fs::FsCacheHints CacheHints() override {
    clio::cte::fs::FsCacheHints h;
    // No writeback cache: the kernel would own the size of a file under each
    // of its hard links, and one grown through one name would keep its old
    // size under the others.
    h.attr_timeout_s = 1.0;
    h.entry_timeout_s = 1.0;
    h.keep_pages = true;
    h.writeback = false;
    return h;
  }
  /**
   * Past the page cache for a job's ranks that write a file another
   * descriptor writes too: before Linux 6.x the kernel sends an unaligned
   * cached write as two requests, so records shared this way (ior-hard)
   * cost twice. Only ranks: a file opened like this cannot be mapped shared,
   * which other programs that share a file do (SQLite).
   */
  clio::cte::fs::FsOpenHints OpenHints(int fd, int pid) override;
  /** Report files other clients change to the mount (SingleFsOp::kWatch). */
  void MountStarted(clio::cte::fs::DropPagesFn drop_pages) override;
  /** Stop doing so. */
  void MountStopped() override;
  int ListxattrPath(const std::string &path,
                    std::vector<std::string> *names) override;
  int RemovexattrPath(const std::string &path,
                      const std::string &name) override;
  int SpaceInfo(clio::cte::fs::FsSpace *out) override;
  int ReaddirPath(const std::string &path,
                  std::vector<std::string> *out) override;
  int StatPathInfo(const std::string &path,
                   clio::cte::fs::FsStat *out) override;

 private:
  /** An open descriptor. */
  struct OpenFile {
    clio::run::u64 ino = 0;
    clio::run::u64 pos = 0;
    int flags = 0;
    clio::run::u64 lost_seen = 0;  ///< data losses reported (Fs::SampleLost)
    clio::run::u64 mount = 0;      ///< the mount it was opened or synced on
    clio::run::u64 unsynced = 0;   ///< writes since its last good fsync
    clio::run::u64 foreign = 0;    ///< OpTask::foreign_ of its open
  };

  /**
   * fsync or close of an inode, for a handle or for none.
   * @param op kFsync or kFlush
   * @param ino the inode
   * @param f the handle's state, updated; nullptr: no handle
   * @return 0 or an errno; EIO once when the runtime was restarted while the
   *         handle had unsynced writes: they may have died with it
   */
  int Settle(SingleFsOp op, clio::run::u64 ino, OpenFile *f = nullptr);
  /** Count a write through a descriptor (OpenFile::unsynced). */
  void NoteWrite(int fd);

  /** Send an operation and wait for it; read its outputs through the
   *  returned future. */
  clio::run::Future<OpTask> Go(clio::run::shared_ptr<OpTask> task) {
    auto f = AsyncOp(task);
    // Only once it is sent: the flags travel with it, and the runtime would
    // free the same buffer.
    auto *rt = CLIO_RUNTIME_MANAGER;
    if (task->bulk_n_ != 0 && !rt->IsRuntime()) {
      task->SetFlags(TASK_DATA_OWNER);
    }
    f.Wait();
    return f;
  }
  /** Walk a path to its inode; @return 0 or an errno. */
  int Resolve(const std::string &path, clio::run::u64 *ino, OpAttr *attr);
  /** Split a path into its parent's inode and its last name. */
  int ResolveParent(const std::string &path, clio::run::u64 *parent,
                    std::string *name);
  /** The open file of a descriptor, or null (errno EBADF). */
  bool GetFile(int fd, OpenFile *out);
  /** Attributes as a stat; st_dev is a synthetic id of this pool. */
  void ToStat(const OpAttr &a, clio::cte::fs::FsStat *out) const;

  /** The thread behind MountStarted: a long poll at a time. */
  void WatchLoop(const clio::cte::fs::DropPagesFn &drop_pages);
  std::atomic<bool> watching_{false};
  std::thread watcher_;

  std::mutex fds_mu_;
  std::unordered_map<int, OpenFile> fds_;
  std::atomic<int> next_fd_{kFdBase};
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_CLIENT_H_
