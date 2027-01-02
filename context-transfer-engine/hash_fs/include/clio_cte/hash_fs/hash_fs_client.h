/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#ifndef CLIO_CTE_HASH_FS_FILESYSTEM_CLIENT_H_
#define CLIO_CTE_HASH_FS_FILESYSTEM_CLIENT_H_

#include <clio_cte/core/core_client.h>
#include <clio_cte/generic_fs/filesystem.h>
#include <atomic>
#include "clio_cte/hash_fs/api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
// The descriptor layer below is POSIX-SHAPED but not POSIX-only: nothing
// in it makes a system call. posix_compat.h supplies the vocabulary it is
// written in (FsSsize/FsOff/FsSsize) on every platform.
#include "clio_cte/hash_fs/api.h"
#include "clio_cte/hash_fs/posix_compat.h"
#include <cerrno>
#include <functional>
#include <unordered_map>
#include <vector>
#include <memory>
#include <mutex>
#include <clio_cte/hash_fs/hash_fs_tasks.h>
#include <clio_cte/stream/stream_client.h>
#include <clio_cte/hash_fs/fs_shard.h>
#include <clio_cte/hash_fs/fs_lease.h>

namespace clio::cte::hash_fs {

// ---- clio:: path marker (opt-in interception) -----------------------------
//
// Interception is opt-in by a "clio::" path component; the marker is stripped
// before the path is used as a CTE tag name. This lived in the POSIX adapter,
// which meant every other interceptor (STDIO, MPI-IO, libfuse, the HDF5 VFD)
// had to link that adapter to ask "is this path mine?" -- a question about the
// filesystem, not about POSIX.

static constexpr char kClioPrefix[] = "clio::";
static constexpr size_t kClioPrefixLen = sizeof(kClioPrefix) - 1;  // 6

/** Byte offset where "clio::" appears as a path-component prefix, or npos. */
inline size_t FindClioPrefix(const std::string &path) {
  if (path.size() >= kClioPrefixLen &&
      path.compare(0, kClioPrefixLen, kClioPrefix) == 0) {
    return 0;
  }
  for (size_t cur = 0; cur < path.size(); ++cur) {
    if (path[cur] != '/') continue;
    if (cur + 1 + kClioPrefixLen <= path.size() &&
        path.compare(cur + 1, kClioPrefixLen, kClioPrefix) == 0) {
      return cur + 1;
    }
  }
  return std::string::npos;
}

inline bool HasClioPrefix(const std::string &path) {
  return FindClioPrefix(path) != std::string::npos;
}

/** Remove the first "clio::" marker, yielding the bare backend path. */
inline std::string StripClioPrefix(const std::string &path) {
  size_t pos = FindClioPrefix(path);
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(0, pos) + path.substr(pos + kClioPrefixLen);
}

/** CTE-issued descriptors start here so they never collide with kernel fds. */
static constexpr int kCfsFdBase = 8192;
/** Preferred block size reported by stat (matches the chimod page size). */
static constexpr size_t kCfsBlkSize = 1024 * 1024;
/** Synthetic device id -- same for every clio:: file. */
static constexpr dev_t kClioStDev = static_cast<dev_t>(0xC110);

class StatCache;    // fs_stat_cache.h
class WriteBuffer;  // fs_write_buffer.h

/** One inode as Getattr reported it. */
struct StatItem {
  clio::cte::fs::FsStat st;
  clio::run::u64 id = 0;   ///< packed inode id
  bool is_dir = false;
  bool is_symlink = false;
  bool has_xattr = true;   ///< false: it has no extended attributes
};

/**
 * Filesystem client — the single API every interceptor (POSIX, STDIO,
 * libfuse, HDF5 VFD, MPI-IO) calls. Inherits the full CTE core client (so all
 * blob/tag/target operations remain available) and adds POSIX-shaped
 * filesystem operations routed through the filesystem chimod, which owns the
 * path->tag mapping, page-blob I/O, and per-file logical-size metadata.
 */
class Client : public clio::cte::core::Client,
               public clio::cte::fs::Filesystem {
 public:
  Client() = default;
  explicit Client(const clio::run::PoolId &fs_pool_id) { Init(fs_pool_id); }

#if CTP_IS_HOST
  // Copyable by hand, because the descriptor table below carries a std::mutex
  // and the compiler-generated copies would be deleted. The base client is
  // copyable by contract, and callers do copy it, so losing that here would
  // be a silent API break.
  //
  // The lock is on the SOURCE: we are reading its table. Our own mutex is
  // freshly constructed -- a lock is not state worth copying, and copying one
  // would be undefined anyway.
  Client(const Client &other)
      : clio::cte::core::Client(other),
        data_cte_(other.data_cte_),
        stream_(other.stream_) {
    std::lock_guard<std::mutex> g(other.fd_mu_);
    fds_ = other.fds_;
    next_fd_ = other.next_fd_;
  }

  Client &operator=(const Client &other) {
    if (this == &other) {
      return *this;
    }
    clio::cte::core::Client::operator=(other);
    data_cte_ = other.data_cte_;
    stream_ = other.stream_;
    // Both tables are touched, so both locks are taken -- ordered by address
    // so two threads assigning A=B and B=A cannot deadlock.
    std::mutex *first = &fd_mu_;
    std::mutex *second = &other.fd_mu_;
    if (first > second) {
      std::swap(first, second);
    }
    std::lock_guard<std::mutex> g1(*first);
    std::lock_guard<std::mutex> g2(*second);
    fds_ = other.fds_;
    next_fd_ = other.next_fd_;
    return *this;
  }
#endif

#if CTP_IS_HOST
  /**
   * Ask the local filesystem container for one of the pools it uses
   * (Monitor query; the filesystem's config is the only source of pool ids).
   * @param key "next_pool" (the data chain its pages go through) or
   *        "stream_pool" (where file sizes live)
   * @param out receives the pool id on success
   * @return true when the container answered with a valid pool id
   */
  bool QueryPoolId(const std::string &key, clio::run::PoolId *out) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<MonitorTask>(clio::run::CreateTaskId(), pool_id_,
                                          clio::run::PoolQuery::Local(), key);
    auto fut = ipc->Send(task);
    fut.Wait();
    if (fut->GetReturnCode() != 0 || fut->results_.empty()) {
      return false;
    }
    const std::string v = fut->results_.begin()->second;
    const size_t dot = v.find('.');
    if (dot == std::string::npos) {
      return false;
    }
    *out = clio::run::PoolId(
        static_cast<clio::run::u32>(std::strtoul(v.c_str(), nullptr, 10)),
        static_cast<clio::run::u32>(
            std::strtoul(v.c_str() + dot + 1, nullptr, 10)));
    return !out->IsNull();
  }

  /**
   * The pool this filesystem stores page blobs through (the top of its
   * interposition chain).
   * @param out receives the pool id on success
   * @return true when the filesystem answered
   */
  bool GetDataPoolId(clio::run::PoolId *out) {
    return QueryPoolId("next_pool", out);
  }

  /**
   * Bind the data-path and stream clients to the pools this filesystem
   * pool is configured with. Every CTE call a clio-fs client makes (page
   * I/O, fsync, capacity) must take the same chain the filesystem does, or
   * it bypasses the caches and replication above the cores.
   * @return true when both pools were learned
   */
  bool BindPools() {
    clio::run::PoolId data_pool;
    clio::run::PoolId stream_pool;
    if (!QueryPoolId("next_pool", &data_pool) ||
        !QueryPoolId("stream_pool", &stream_pool)) {
      return false;
    }
    data_cte_.Init(data_pool);
    // Connect the data client to the shm cache module when the data pool
    // fronts it (the keys come from the CTE Create; a lookup, no create).
    // Otherwise it stays on the task path.
    data_cte_.ConnectCache();
    stream_.Init(stream_pool);
    return true;
  }

  /**
   * Wait until the root directory can be read, for whoever starts to use the
   * filesystem. On a new volume it is created only once the nodes know the
   * volume's version (#1602). Gives up after 30 s, or at once if a newer
   * build wrote the volume, and logs why.
   * @return 0, or the errno of the last attempt
   */
  int AwaitRoot();

  /** CTE client bound to this filesystem's data chain (see BindPools). */
  clio::cte::core::Client *Cte() { return &data_cte_; }

  /** Stream client bound to this filesystem's stream pool. */
  clio::cte::stream::Client *Stream() { return &stream_; }

  /**
   * Ask the local filesystem container for its file-data score rule (YAML
   * `data_score` / `data_score_head_pages`). A client that puts page blobs
   * itself applies it the way the container's own Write does:
   * `policy.ScoreOf(offset / kFsPageSize)` is the score of that page's put.
   * @param out receives the rule on success (untouched otherwise)
   * @return true when the home answered with a well-formed rule
   */
  bool GetPageScorePolicy(clio::cte::core::PageScorePolicy *out) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<MonitorTask>(clio::run::CreateTaskId(), pool_id_,
                                          clio::run::PoolQuery::Local(),
                                          std::string("data_score"));
    auto fut = ipc->Send(task);
    fut.Wait();
    if (fut->GetReturnCode() != 0 || fut->results_.empty()) {
      return false;
    }
    return DecodePageScore(fut->results_.begin()->second, out);
  }

  /** Create/initialize the filesystem container over a CTE core pool. */  /** Create/initialize the filesystem container over a CTE core pool. */
  clio::run::Future<CreateTask> AsyncCreate(const clio::run::PoolQuery &pool_query,
                                      const std::string &pool_name,
                                      const clio::run::PoolId &custom_pool_id,
                                      const FilesystemConfig &params) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CreateTask>(
        clio::run::CreateTaskId(), clio::run::kAdminPoolId, pool_query,
        FilesystemConfig::chimod_lib_name, pool_name, custom_pool_id, this,
        params);
    return ipc->Send(task);
  }

  /**
   * Open (or create) a file.
   * @param path the path
   * @param flags open flags
   * @param mode creation mode
   * @param lease_daemon a LeaseHolder's id: a create grants it the name's,
   *        the file's and the parent's leases (OpenTask::grants_); 0: none
   * @param lease_ms the lease length requested
   * @return the task's future
   */
  clio::run::Future<OpenTask> AsyncOpen(const std::string &path, clio::run::u32 flags,
                                  clio::run::u32 mode = 0644,
                                  clio::run::u64 lease_daemon = 0,
                                  clio::run::u32 lease_ms = 0,
                                  clio::run::u64 watch_daemon = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<OpenTask>(clio::run::CreateTaskId(), pool_id_,
                                       FsPathQuery(), path, flags,
                                       mode);
    task->lease_daemon_ = lease_daemon;
    task->lease_ms_ = lease_ms;
    task->watch_daemon_ = watch_daemon;
    return ipc->Send(task);
  }

  /**
   * fsync the namespace log on every container (see SyncMetaTask).
   * @return future; rc != 0 if any container failed to sync
   */
  /**
   * Take, extend or give up a daemon's leases at this node's container
   * (fs_lease.h). LeaseHolder wraps it.
   * @param daemon the daemon's id
   * @param op LeaseOp
   * @param kind LeaseKind
   * @param ms lease length asked for (capped at kMaxDaemonLeaseMs)
   * @param ids inode ids (kLeaseAttr) or directory ids (kLeaseEntries)
   * @return future; granted_ms_ is the lease granted
   */
  clio::run::Future<LeaseTask> AsyncLease(
      clio::run::u64 daemon, clio::run::u32 op, clio::run::u32 kind,
      clio::run::u32 ms, const std::vector<clio::run::u64> &ids) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<LeaseTask>(clio::run::CreateTaskId(), pool_id_,
                                        clio::run::PoolQuery::Local(), daemon,
                                        op, kind, ms, EncodeLeaseIds(ids));
    return ipc->Send(task);
  }

  /**
   * Take, extend or release a daemon's kLeaseName on one name of a
   * directory, at this node's container (fs_lease.h).
   * @param daemon the daemon's id
   * @param op LeaseOp (kLeaseGrant or kLeaseRelease)
   * @param ms lease length asked for
   * @param dir the directory's packed id
   * @param name the name as spelled
   * @return the task (granted_ms_ out)
   */
  clio::run::Future<LeaseTask> AsyncLeaseName(clio::run::u64 daemon,
                                              clio::run::u32 op,
                                              clio::run::u32 ms,
                                              clio::run::u64 dir,
                                              const std::string &name) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<LeaseTask>(clio::run::CreateTaskId(), pool_id_,
                                        clio::run::PoolQuery::Local(), daemon,
                                        op, kLeaseName, ms,
                                        EncodeLeaseName(dir, name));
    return ipc->Send(task);
  }

  /**
   * A daemon's long poll for revokes at this node's container (fs_lease.h).
   * @param daemon the daemon's id
   * @param ack_seq every revoke up to this seq has been applied
   * @param wait_ms how long the poll may wait (capped at kMaxLeasePollMs)
   * @return future; batch_ holds EncodeRevokes
   */
  clio::run::Future<LeasePollTask> AsyncLeasePoll(clio::run::u64 daemon,
                                                  clio::run::u64 ack_seq,
                                                  clio::run::u32 wait_ms) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<LeasePollTask>(clio::run::CreateTaskId(),
                                            pool_id_,
                                            clio::run::PoolQuery::Local(),
                                            daemon, ack_seq, wait_ms);
    return ipc->Send(task);
  }

  clio::run::Future<SyncMetaTask> AsyncSyncMeta() {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<SyncMetaTask>(clio::run::CreateTaskId(), pool_id_,
                                           clio::run::PoolQuery::Broadcast());
    return ipc->Send(task);
  }

  /**
   * Tag-keyed size advance (see AdvanceSizeTask).
   * @param tag_packed the file's packed TagId
   * @param size the new size (never lowers it)
   * @param mtime_ns wall time (ns) of the last write the size covers, the
   *        file's new mtime; 0 = the time the push lands
   * @param fence_gen truncate fence (AdvanceSizeTask::fence_gen_):
   *        kNoSizeFence when the writes it covers just landed
   */
  clio::run::Future<AdvanceSizeTask> AsyncAdvanceSize(
      clio::run::u64 tag_packed, clio::run::u64 size,
      clio::run::u64 mtime_ns = 0, clio::run::u64 fence_gen = kNoSizeFence) {
    // Local: the local container forwards to the inode's live home (the
    // encoded one, or its successor while that node is down).
    return AsyncAdvanceSizeAt(clio::run::PoolQuery::Local(), tag_packed, size,
                              0u, mtime_ns, ~0u, fence_gen);
  }

  /**
   * Size advance / append reservation sent to an explicit container (the
   * runtime's forwarding step; clients use AsyncAdvanceSize /
   * AsyncReserveAppend).
   * @param query where to run it
   * @param tag_packed the file's packed TagId
   * @param size new size (raise) or length (reserve)
   * @param reserve nonzero for an append reservation
   * @param mtime_ns raise mode: the file's new mtime (0 = when it lands)
   * @param from the forwarding container (~0u: none; see
   *        AdvanceSizeTask::from_)
   * @param fence_gen truncate fence (AdvanceSizeTask::fence_gen_)
   */
  clio::run::Future<AdvanceSizeTask> AsyncAdvanceSizeAt(
      const clio::run::PoolQuery &query, clio::run::u64 tag_packed,
      clio::run::u64 size, clio::run::u32 reserve,
      clio::run::u64 mtime_ns = 0, clio::run::u32 from = ~0u,
      clio::run::u64 fence_gen = kNoSizeFence) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<AdvanceSizeTask>(clio::run::CreateTaskId(),
                                              pool_id_, query, tag_packed,
                                              size, reserve, mtime_ns);
    task->from_ = from;
    task->fence_gen_ = fence_gen;
    return ipc->Send(task);
  }

  /**
   * fsync of a file's inode record: whoever serves the inode stores what it
   * deferred, and its copies, before this completes.
   * @param tag_packed the file's packed TagId
   */
  clio::run::Future<AdvanceSizeTask> AsyncSyncSize(clio::run::u64 tag_packed) {
    return AsyncAdvanceSizeAt(clio::run::PoolQuery::Local(), tag_packed, 0,
                              AdvanceSizeTask::kSync);
  }

  /**
   * Fire-and-forget mtime stamp (TASK_FIRE_AND_FORGET; see
   * AsyncCloseDetached): a size raise to 0, which never changes the size, so
   * only the write time reaches the inode's home. Sent for a write whose end
   * the size already covered, which needs no size update before its ack.
   * @param tag_packed the file's packed TagId
   * @param mtime_ns wall time (ns) of the write
   */
  void AsyncStampMtimeDetached(clio::run::u64 tag_packed,
                               clio::run::u64 mtime_ns) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<AdvanceSizeTask>(
        clio::run::CreateTaskId(), pool_id_, clio::run::PoolQuery::Local(),
        tag_packed, 0, 0u, mtime_ns);
    task.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
    ipc->Send(task);
  }

  /**
   * Reserve `len` bytes at the end of a file, cluster-wide: the home grows
   * the logical size atomically and reports the old end in old_size_ (the
   * offset an O_APPEND write must use).
   * @param tag_packed the file's packed TagId
   * @param len        bytes being appended
   */
  clio::run::Future<AdvanceSizeTask> AsyncReserveAppend(
      clio::run::u64 tag_packed, clio::run::u64 len) {
    return AsyncAdvanceSizeAt(clio::run::PoolQuery::Local(), tag_packed, len,
                              1u);
  }

  /**
   * Reserve where a sealed append generation goes (ManyToOne: batched on
   * the neighborhood leader, which hands the batch to the file's owner;
   * see IdentifyRangeTask).
   */
  clio::run::Future<IdentifyRangeTask> AsyncIdentifyRange(
      clio::run::u64 tag_packed, clio::run::u32 node, clio::run::u32 gen,
      clio::run::u64 len) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<IdentifyRangeTask>(
        clio::run::CreateTaskId(), pool_id_,
        clio::run::PoolQuery::ManyToOne(FsIdHome(tag_packed),
                                        /*batch_key=*/tag_packed),
        tag_packed, node, gen, len);
    return ipc->Send(task);
  }

  /** An append range is written (to the file's owner). */
  clio::run::Future<CommitRangeTask> AsyncCommitRange(
      clio::run::u64 tag_packed, clio::run::u64 offset, clio::run::u64 len,
      clio::run::u64 mtime_ns) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CommitRangeTask>(
        clio::run::CreateTaskId(), pool_id_,
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(FsIdHome(tag_packed))),
        tag_packed, offset, len, mtime_ns);
    return ipc->Send(task);
  }

  /** Batched sieve-flushed creation (see MultiCreateTask). */
  clio::run::Future<MultiCreateTask> AsyncMultiCreate(
      const std::string &packed) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<MultiCreateTask>(clio::run::CreateTaskId(),
                                              pool_id_,
                                              clio::run::PoolQuery::Local(),
                                              packed);
    return ipc->Send(task);
  }

  clio::run::Future<CloseTask> AsyncClose(clio::run::u64 handle,
                                          clio::run::u64 advance_size = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CloseTask>(clio::run::CreateTaskId(), pool_id_,
                                        FsHandleQuery(handle), handle,
                                        advance_size);
    return ipc->Send(task);
  }

  /** Fire-and-forget close: the task carries TASK_FIRE_AND_FORGET, so no
   *  response is produced and the returned future is complete immediately.
   *  close(2) is not a durability point — data durability lives in the
   *  awaited writes / fsync — and Close's only output is server-side handle
   *  bookkeeping, so metadata-heavy workloads (one close per file) need not
   *  pay a full round trip for it. */
  void AsyncCloseDetached(clio::run::u64 handle,
                          clio::run::u64 advance_size = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<CloseTask>(clio::run::CreateTaskId(), pool_id_,
                                        FsHandleQuery(handle), handle,
                                        advance_size);
    // Flag must be set before Send (same ordering rule as the PutBlob
    // staging flags).
    task.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
    ipc->Send(task);
  }

  /**
   * Read through an open handle.
   * @param tag the file's packed id: nonzero runs the read on this node's
   *        container (pages from their owners), 0 on the handle's home
   */
  clio::run::Future<ReadTask> AsyncRead(clio::run::u64 handle, clio::run::u64 offset,
                                  clio::run::u64 size, ctp::ipc::ShmPtr<> data,
                                  clio::run::u64 tag = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ReadTask>(
        clio::run::CreateTaskId(), pool_id_,
        tag != 0 ? clio::run::PoolQuery::Local() : FsHandleQuery(handle),
        handle, offset, size, data, tag);
    return ipc->Send(task);
  }

  /**
   * Write through an open handle.
   * @param tag the file's packed id: nonzero runs the write on this node's
   *        container (pages to their owners, the size to the inode's home),
   *        0 on the handle's home
   */
  clio::run::Future<WriteTask> AsyncWrite(clio::run::u64 handle, clio::run::u64 offset,
                                    clio::run::u64 size, ctp::ipc::ShmPtr<> data,
                                    clio::run::u64 tag = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<WriteTask>(
        clio::run::CreateTaskId(), pool_id_,
        tag != 0 ? clio::run::PoolQuery::Local() : FsHandleQuery(handle),
        handle, offset, size, data, tag);
    return ipc->Send(task);
  }

  clio::run::Future<GetattrTask> AsyncGetattr(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<GetattrTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), path);
    return ipc->Send(task);
  }

  /**
   * Getattr that also takes a daemon's attribute lease at this node's
   * container, in the same round trip (GetattrTask::lease_flags_).
   * @param path the path, or FsIdStatPath(id)
   * @param daemon the LeaseHolder's id
   * @param flags kGetattrLease* bits
   * @param ms the lease length requested
   * @param lease_dir kGetattrLeaseName: the directory's packed id
   * @param lease_name kGetattrLeaseName: the name in it, as spelled
   * @return the task's future
   */
  clio::run::Future<GetattrTask> AsyncGetattrLeased(
      const std::string &path, clio::run::u64 daemon, clio::run::u32 flags,
      clio::run::u32 ms, clio::run::u64 lease_dir = 0,
      const std::string &lease_name = std::string()) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<GetattrTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), path);
    task->lease_daemon_ = daemon;
    task->lease_flags_ = flags;
    task->lease_ms_ = ms;
    task->lease_dir_ = lease_dir;
    task->lease_name_ = clio::run::priv::string(CTP_MALLOC, lease_name);
    return ipc->Send(task);
  }

  clio::run::Future<TruncateTask> AsyncTruncate(const std::string &path,
                                          clio::run::u64 new_size,
                                          clio::run::u64 tag_packed = 0,
                                          clio::run::u64 old_extent = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<TruncateTask>(clio::run::CreateTaskId(), pool_id_,
                                           FsPathQuery(), path,
                                           new_size, tag_packed, old_extent);
    return ipc->Send(task);
  }

  /**
   * Remove a non-directory name.
   * @param path the path
   * @param lease_daemon a LeaseHolder's id: grants it the name's and the
   *        parent's leases after the change (UnlinkTask::grants_); 0: none
   * @param lease_ms the lease length requested
   * @return the task's future
   */
  clio::run::Future<UnlinkTask> AsyncUnlink(const std::string &path,
                                            clio::run::u64 lease_daemon = 0,
                                            clio::run::u32 lease_ms = 0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<UnlinkTask>(clio::run::CreateTaskId(), pool_id_,
                                         FsPathQuery(), path);
    task->lease_daemon_ = lease_daemon;
    task->lease_ms_ = lease_ms;
    return ipc->Send(task);
  }

  clio::run::Future<UtimensTask> AsyncUtimens(const std::string &path,
                                              clio::run::u64 atime_ns,
                                              clio::run::u64 mtime_ns,
                                              clio::run::u32 flags) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<UtimensTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), path,
                                          atime_ns, mtime_ns, flags);
    return ipc->Send(task);
  }

  /** Fire-and-forget utimens (TASK_FIRE_AND_FORGET; see AsyncCloseDetached).
   *  Timestamp stamping is pure metadata with no caller-visible output — the
   *  kernel's writeback SETATTR issues one per dirtied file, and paying a
   *  round trip for each put a wait on every file of a checkout. */
  void AsyncUtimensDetached(const std::string &path, clio::run::u64 atime_ns,
                            clio::run::u64 mtime_ns, clio::run::u32 flags) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<UtimensTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), path,
                                          atime_ns, mtime_ns, flags);
    task.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
    ipc->Send(task);
  }

  clio::run::Future<ChownTask> AsyncChown(const std::string &path,
                                          clio::run::u32 uid,
                                          clio::run::u32 gid,
                                          clio::run::u32 mode = 0xFFFFFFFFu) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ChownTask>(clio::run::CreateTaskId(), pool_id_,
                                        FsPathQuery(), path, uid,
                                        gid, mode);
    return ipc->Send(task);
  }

  // chmod reuses the ChownTask (per-file mode override) with uid/gid left
  // unchanged, avoiding a separate RPC method for a single stored field.
  clio::run::Future<ChownTask> AsyncChmod(const std::string &path,
                                          clio::run::u32 mode) {
    return AsyncChown(path, 0xFFFFFFFFu, 0xFFFFFFFFu, mode);
  }

  clio::run::Future<MkdirTask> AsyncMkdir(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<MkdirTask>(clio::run::CreateTaskId(), pool_id_,
                                        FsPathQuery(), path);
    return ipc->Send(task);
  }

  clio::run::Future<RmdirTask> AsyncRmdir(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<RmdirTask>(clio::run::CreateTaskId(), pool_id_,
                                        FsPathQuery(), path);
    return ipc->Send(task);
  }

  clio::run::Future<RenameTask> AsyncRename(const std::string &src,
                                      const std::string &dst) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<RenameTask>(clio::run::CreateTaskId(), pool_id_,
                                         FsPathQuery(), src, dst);
    return ipc->Send(task);
  }

  clio::run::Future<LinkTask> AsyncLink(const std::string &target,
                                  const std::string &link) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<LinkTask>(clio::run::CreateTaskId(), pool_id_,
                                       FsPathQuery(), target, link);
    return ipc->Send(task);
  }

  clio::run::Future<SymlinkTask> AsyncSymlink(const std::string &target,
                                              const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<SymlinkTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), target,
                                          path);
    return ipc->Send(task);
  }

  clio::run::Future<ReadlinkTask> AsyncReadlink(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ReadlinkTask>(clio::run::CreateTaskId(), pool_id_,
                                           FsPathQuery(), path);
    return ipc->Send(task);
  }

  clio::run::Future<SetxattrTask> AsyncSetxattr(const std::string &path,
                                                const std::string &name,
                                                const std::string &value,
                                                clio::run::u32 flags) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<SetxattrTask>(clio::run::CreateTaskId(), pool_id_,
                                           FsPathQuery(), path,
                                           name, value, flags);
    return ipc->Send(task);
  }

  clio::run::Future<GetxattrTask> AsyncGetxattr(const std::string &path,
                                                const std::string &name) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<GetxattrTask>(clio::run::CreateTaskId(), pool_id_,
                                           FsPathQuery(), path,
                                           name);
    return ipc->Send(task);
  }

  clio::run::Future<ListxattrTask> AsyncListxattr(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ListxattrTask>(clio::run::CreateTaskId(), pool_id_,
                                            FsPathQuery(), path);
    return ipc->Send(task);
  }

  clio::run::Future<RemovexattrTask> AsyncRemovexattr(const std::string &path,
                                                      const std::string &name) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<RemovexattrTask>(clio::run::CreateTaskId(),
                                              pool_id_,
                                              FsPathQuery(),
                                              path, name);
    return ipc->Send(task);
  }

  /**
   * Internal: run one ShardOp on the container `pool_query` names (the
   * owner of the directory or inode the request addresses).
   * @param op FsShardOp code
   * @param req encoded request
   * @param pool_query owner container
   * @param period_us nonzero = periodic task with this period
   */
  clio::run::Future<ShardOpTask> AsyncShardOp(
      clio::run::u32 op, const std::string &req,
      const clio::run::PoolQuery &pool_query, double period_us = 0.0) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ShardOpTask>(clio::run::CreateTaskId(), pool_id_,
                                          pool_query, op, req);
    if (period_us > 0.0) {
      task->SetPeriod(period_us, clio::run::kMicro);
      task->SetFlags(TASK_PERIODIC);
    }
    return ipc->Send(task);
  }

  clio::run::Future<ReaddirTask> AsyncReaddir(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ReaddirTask>(clio::run::CreateTaskId(), pool_id_,
                                          FsPathQuery(), path);
    return ipc->Send(task);
  }

  /**
   * List one chunk of a directory in offset order (Method::kReaddirRange).
   * @param path directory path
   * @param start_off first offset wanted: 0 for the start, else a previous
   *        chunk's next_off_ or any offset to seek to
   * @param max_entries entries after which the chunk ends (it may run a
   *        little over: chunks are never cut inside a table block)
   * @return future of the chunk; next_off_ is kDirOffEnd at the end
   */
  clio::run::Future<ReaddirRangeTask> AsyncReaddirRange(
      const std::string &path, clio::run::u64 start_off,
      clio::run::u32 max_entries = 8192) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<ReaddirRangeTask>(
        clio::run::CreateTaskId(), pool_id_, FsPathQuery(), path, start_off,
        max_entries);
    return ipc->Send(task);
  }

  clio::run::Future<StatSizeTask> AsyncStatSize(const std::string &path) {
    auto *ipc = CLIO_CPU_IPC;
    auto task = ipc->NewTask<StatSizeTask>(clio::run::CreateTaskId(), pool_id_,
                                           FsPathQuery(), path);
    return ipc->Send(task);
  }

  // =========================================================================
  // Byte-oriented filesystem I/O with POSIX semantics (issues #817, #862).
  //
  // POSIX-SHAPED, but not POSIX-only: nothing here makes a system call. The
  // layer is a descriptor table and a set of seek offsets over the task API,
  // so what tied it to POSIX was its vocabulary -- ssize_t, off_t, O_SYNC --
  // rather than its behaviour. Its types come from posix_compat.h
  // (FsSsize/FsOff) and O_SYNC from SystemInfo, so it builds everywhere.
  // Offsets are FsOff and deliberately not off_t: MSVC's off_t is 32 bits
  // and would cap every offset here at 2 GiB.
  //
  // THIS is the interface an interceptor calls. An adapter (POSIX, STDIO,
  // MPI-IO, libfuse) should own nothing but its handle table and its seek
  // offsets: no pending-write queue, no staging allocator, no drain
  // bookkeeping, no fast-path of its own. Every one of those used to live in
  // the POSIX adapter, which meant the next adapter either duplicated them or
  // silently did without.
  //
  // Writes are synchronous: write(2) returns once the filesystem chimod has
  // the bytes, and a failure is reported by that write(2) itself.
  // =========================================================================

  /**
   * write(2) at an explicit offset. Copies `buf` into a runtime buffer (the
   * caller may reuse its buffer the instant write(2) returns), sends the
   * Write task and waits for it.
   *
   * @param handle chimod handle of the open file
   * @param path bare path of the file (unused; kept for the descriptor API)
   * @param off file offset
   * @param buf source bytes
   * @param count bytes to write
   * @param sync O_SYNC/O_DSYNC (writes already complete before returning)
   * @param tag the file's packed id, 0 to go through the handle
   * @return bytes written, or -1 with errno set (ENOSPC for a full store,
   *         EHOSTDOWN when the page is only on a node that is down, ENOMEM
   *         when no buffer could be allocated, else EIO).
   */
  FsSsize Write(clio::run::u64 handle, const std::string &path,
                clio::run::u64 off, const void *buf, size_t count,
                bool sync = false, clio::run::u64 tag = 0) {
    (void)path;
    (void)sync;
    if (count == 0) {
      return 0;
    }
    auto *ipc = CLIO_IPC;
    ctp::ipc::FullPtr<char> staging = ipc->AcquireScratchBuffer(count);
    if (staging.IsNull()) {
      errno = ENOMEM;
      return -1;
    }
    std::memcpy(staging.ptr_, buf, count);
    auto fut = AsyncWrite(handle, off, count,
                          ctp::ipc::ShmPtr<>(staging.shm_), tag);
    const bool done = fut.Wait();
    FsSsize ret;
    if (fut->GetReturnCode() == 0) {
      ret = static_cast<FsSsize>(fut->bytes_written_);
    } else {
      const clio::run::u32 rc = fut->GetReturnCode();
      errno = rc == ENOSPC || rc == EHOSTDOWN ? static_cast<int>(rc) : EIO;
      ret = -1;
    }
    ipc->ReleaseScratchBuffer(staging, done);
    return ret;
  }

  /**
   * read(2) at an explicit offset. Committed bytes come from shared memory
   * when the mirrors can serve them (no IPC); anything else is one task to
   * the chimod.
   *
   * @param handle chimod handle of the open file
   * @param path bare path of the file
   * @param off file offset
   * @param buf destination
   * @param count bytes to read
   * @param tag the file's packed id, 0 to go through the handle
   * @return bytes read (possibly 0 at EOF), or -1 with errno set.
   */
  FsSsize Read(clio::run::u64 handle, const std::string &path,
               clio::run::u64 off, void *buf, size_t count,
               clio::run::u64 tag = 0) {
    if (count == 0) {
      return 0;
    }
    auto *ipc = CLIO_IPC;
    ctp::ipc::FullPtr<char> shm = ipc->AcquireScratchBuffer(count);
    if (shm.IsNull()) {
      errno = ENOMEM;
      return -1;
    }
    auto t = AsyncRead(handle, off, count, ctp::ipc::ShmPtr<>(shm.shm_), tag);
    const bool done = t.Wait();
    FsSsize ret;
    if (t->GetReturnCode() == 0) {
      size_t got = static_cast<size_t>(t->bytes_read_);
      if (got > 0) {
        std::memcpy(buf, shm.ptr_, got);
      }
      ret = static_cast<FsSsize>(got);
    } else {
      // "The file was deleted" is an answer, not a failed disk (#1795).
      const int rc = static_cast<int>(t->GetReturnCode());
      errno = rc == EHOSTDOWN || rc == kFsFileGoneErrno ? rc : EIO;
      ret = -1;
    }
    ipc->ReleaseScratchBuffer(shm, done);
    return ret;
  }

  /**
   * Open a file's unsynced-write window (issue #1133) if it is not open:
   * the first write after an fsync. SyncDurable then fails with EIO when a
   * node that may have held those bytes died since the window opened.
   * @param tag the file's tag (null: nothing to track)
   */
  static void UnsyncedNote(const clio::cte::core::TagId &tag);

  /**
   * Close-to-open barrier for page writes buffered in the shared-memory
   * cache: wait until every page of `tag` written through this client
   * since the last barrier has landed at its home. A put into the cache
   * returns before its flush lands, so without this an operation another
   * node issues after close(2) -- a truncate, an overwrite -- could be
   * applied first and then be overwritten by the late flush.
   * @param tag the file's tag (null: nothing to wait for)
   * @return 0, or EIO when the pages did not land within the deadline
   */
  int WaitPagesLanded(const clio::cte::core::TagId &tag);

  /**
   * Record that pages [first, last] of `tag` were written through the
   * shared-memory cache (WaitPagesLanded waits for them).
   * @param tag the file's tag
   * @param first first page index written
   * @param last last page index written
   * @return true when the span is new (the tag had nothing unlanded)
   */
  static bool UnlandedNote(const clio::cte::core::TagId &tag,
                           clio::run::u64 first, clio::run::u64 last);

  /**
   * Make one tag durable (SyncTagDurable) and apply its unsynced-write
   * window (see UnsyncedNote).
   * @param tag the tag (null is a no-op)
   * @param peer_lost if given, set when -EIO is the window's (see
   *        SyncDurable), not a failed sync's
   * @return 0, -ENOSPC when no persistent tier had room, or -EIO
   */
  int SyncTagWindow(const clio::cte::core::TagId &tag,
                    bool *peer_lost = nullptr);

  /** What the syncs of one fsync say about lost nodes. */
  struct SyncVerdict {
    bool lost_node = false;          ///< a container's node was down
    bool open = false;               ///< it may be withdrawn in a moment
    clio::run::u64 liveness_ns = 0;  ///< see SyncTagDurable
    std::vector<clio::run::u64> dropped;  ///< of every sync so far
  };

  /**
   * After a sync met a lost node, sync again until it routes around the node,
   * the node answers, or its verdict is open. A transport that fails a send
   * outright can return the lost-node code before the cluster has declared
   * the node dead (#1637). Bounded by kSyncLostRetryMs.
   * @param tag the file's tag
   * @param v in: what the sync before said; out: what they all said
   * @return the last sync's result, see SyncTagDurable
   */
  static int SyncPastLostNode(const clio::cte::core::TagId &tag,
                              SyncVerdict *v);

  /**
   * After a cut link heals, nodes still hold each other dead until a liveness
   * probe is answered: an fsync then would report bytes lost that are not
   * (#1764). Sync again until those verdicts are withdrawn or confirmed, for
   * IpcManager::ReturnWaitSec() at most.
   * @param tag the file's tag
   * @param opened_ns when its unsynced window opened
   * @param v in and out: what the last sync said
   * @return the last sync's result, see SyncTagDurable
   */
  static int AwaitVerdicts(const clio::cte::core::TagId &tag,
                           clio::run::u64 opened_ns, SyncVerdict *v);

  /** Whether getattr reports a path exists, and its size (one task). */
  bool GetAttr(const std::string &path, bool *exists, clio::run::u64 *size) {
    auto t = AsyncGetattr(path);
    t.Wait();
    if (t->GetReturnCode() != 0) return false;
    *exists = t->exists_ != 0;
    *size = *exists ? t->size_ : 0;
    return true;
  }

  /**
   * Attributes of a file by its inode, whatever names it has.
   * @param tag the file
   * @param out receives them
   * @return 0, or -1 with errno set (ESTALE: the file was deleted)
   */
  int StatTag(const clio::cte::core::TagId &tag, clio::cte::fs::FsStat *out);

  /** @return true and the size of an existing path; false otherwise. */
  bool GetSize(const std::string &path, clio::run::u64 *size) {
    bool exists = false;
    return GetAttr(path, &exists, size) && exists;
  }

  // =========================================================================
  // POSIX descriptor layer.
  //
  // Formerly adapter/cfs/CfsIo. It is here because a descriptor table, an
  // O_APPEND seek rule and a synthesized struct stat are FILESYSTEM state, not
  // POSIX-interceptor state: the STDIO, MPI-IO and HDF5-VFD interceptors all
  // need the same table, and while it lived in the POSIX adapter they had to
  // link that adapter to get at it. An interceptor should translate its own
  // API into these calls and hold nothing.
  //
  // The table is process-wide and static rather than a member because
  // clio::cte::core::Client is copyable by contract; a mutex member would
  // silently break that.
  // =========================================================================

  struct OpenFile {
    clio::run::u64 handle = 0;  ///< chimod handle
    std::string path;           ///< bare (stripped) path == CTE tag name
    clio::run::u64 off = 0;     ///< current seek offset
    int flags = 0;              ///< open() flags
    /** The file's CTE tag (from the open reply); null = use the tasks. */
    clio::cte::core::TagId tag = clio::cte::core::TagId::GetNull();
    /** Latest data loss of the file this descriptor reported (LossNote). */
    clio::run::u64 loss_seen = 0;
    /** The home saw writers of the file on several nodes (at open). */
    bool multi_writer = false;
    /** Its writes go to the page owners at once, not to a buffer of this
     *  node (shm_hashfs: a file that several nodes write). */
    bool direct_writes = false;
    /** This descriptor has written: the file's size is not kept (KeepSize). */
    bool written = false;
    /** DataMark::ForeignTo this process when it was opened. */
    clio::run::u64 foreign = 0;

    /** @return the tag for a data task: the task then runs on this node's
     *  container and outlives the home that issued the handle; 0 = none */
    clio::run::u64 DataTag() const { return tag.IsNull() ? 0 : FsPack(tag); }
  };

  /** A path is intercepted iff it carries the clio:: marker. */
  static bool IsPathTracked(const std::string &path) {
    return HasClioPrefix(path);
  }

  /** O_SYNC/O_DSYNC keep the blocking behaviour: the caller asked for
   *  durability over latency, and honouring that is the point of the flag. */
  static bool IsSyncFd(int flags) {
    return ctp::SystemInfo::IsSyncOpenFlags(flags);
  }

  /** Whether fd was issued by us (and is still open). */
  bool IsFdTracked(int fd) override {
    if (fd < kCfsFdBase) {
      return false;
    }
    std::lock_guard<std::mutex> g(fd_mu_);
    return fds_.find(fd) != fds_.end();
  }

  /** The chimod handle behind an fd, or 0 if untracked. */
  clio::run::u64 HandleOf(int fd) {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    return it == fds_.end() ? 0 : it->second.handle;
  }

  /** Copy out a descriptor's state, or set EBADF and return false. */
  bool LookupFd(int fd, OpenFile *out) {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it == fds_.end()) {
      errno = EBADF;
      return false;
    }
    *out = it->second;
    return true;
  }

  /** Advance a descriptor's seek offset after a successful read/write. */
  void AdvanceFd(int fd, clio::run::u64 n) {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it != fds_.end()) {
      it->second.off += n;
    }
  }

  /** Bind the filesystem pool on first tracked use. */
  bool EnsureInit();

  /** Create() bound this client itself (it may not be the singleton). */
  bool connected_ = false;

  /**
   * open(2) for a `clio::`-prefixed path (the interception adapters). With
   * O_CREAT, missing parent directories are created first: the path mirrors
   * a host path whose directories exist on the host.
   * @param raw_path path, optionally with the `clio::` prefix
   * @param flags open flags
   * @param mode creation mode
   * @return a descriptor, or -1 with errno set
   */
  int OpenFd(const std::string &raw_path, int flags, int mode) override;
  FsSsize ReadFd(int fd, void *buf, size_t count) override;
  FsSsize WriteFd(int fd, const void *buf, size_t count) override;
  FsSsize PreadFd(int fd, void *buf, size_t count, FsOff offset) override;
  FsSsize PwriteFd(int fd, const void *buf, size_t count, FsOff offset) override;
  FsOff SeekFd(int fd, FsOff offset, int whence) override;
  FsOff TellFd(int fd) override;
  FsOff SizeFd(int fd) override;
  int CloseFd(int fd) override;
  /** fsync(2): publish what this process buffered (PublishWrites) and make
   *  the file durable (SyncDurable). Writes lost with a node are reported once
   *  by every descriptor that was open then, as Linux does; a write that failed
   *  for good is reported until the file is emptied (#1722). */
  int SyncFd(int fd) override;
  /** close(2) of one descriptor: publish what this process buffered and
   *  report writes known to be lost. Syncs nothing. */
  int FlushFd(int fd) override;

 protected:
  /**
   * What a writer's close must report: a write of the file known to have
   * failed.
   * @param of the open file
   * @param loss_seen the descriptor's OpenFile::loss_seen, updated
   * @return 0 or a positive errno
   */
  int CloseLoss(const OpenFile &of, clio::run::u64 *loss_seen);

  /**
   * Whether this process holds writes of a file its home does not know of.
   * @param id the file's packed id
   */
  virtual bool HasUnpublished(clio::run::u64 id) {
    (void)id;
    return false;
  }

  /** @return the files this process has open, each once (packed ids) */
  std::vector<clio::run::u64> OpenFileIds();
  /** @return whether the size of inode `id` may be kept in the StatCache:
   *          no descriptor open in this process has written it */
  bool KeepSize(clio::run::u64 id);

  /** Reports a change this process made to the StatCache when it goes out of
   *  scope, whatever the change returned. */
  class ChangeNote {
   public:
    /** @param names whether the name itself changes, not just its inode */
    ChangeNote(Client *c, std::string path, bool names);
    ~ChangeNote();
    /** @return the daemon to ask leases for with the change (0: none) */
    clio::run::u64 LeaseDaemon() const;
    /** Take the leases the change was granted (EncodeLeaseGrants). */
    void SetGrants(const std::string &grants);
    /** Take the file a create opened. */
    void SetFile(const OpenTask &t);
    /** The change made the name: nothing had it before. */
    void SetNew() { new_ = true; }
    ChangeNote(const ChangeNote &) = delete;
    ChangeNote &operator=(const ChangeNote &) = delete;

   private:
    Client *c_;
    std::string path_;
    bool names_;
    bool new_ = false;  ///< see SetNew
    clio::run::u64 begun_own_ = 0, begun_ms_ = 0;  ///< StatCache::Begun
    LeaseGrants grants_;
    StatItem file_;  ///< id 0: none
  };
  /** The first write through a descriptor: report it to the StatCache.
   *  @param of the caller's copy of the descriptor */
  void NoteWrite(int fd, const OpenFile &of);
  /** Report a change of an inode's attributes to the StatCache. */
  void NoteInode(const clio::cte::core::TagId &tag);

  /**
   * Hand the file's home whatever this process buffered of the file: here,
   * small writes of a mount. A module with a client-side data path overrides
   * it.
   * @param of the open file
   * @return 0 or a positive errno
   */
  virtual int PublishWrites(const OpenFile &of) { return FlushHeld(of.tag); }

  /**
   * write(2) at an offset: small writes of a mount are held to be joined with
   * the next ones (WriteBuffer), all others are one task each.
   * @param of the open file
   * @return bytes taken, or -1 with errno
   */
  FsSsize WriteOrHold(const OpenFile &of, clio::run::u64 off, const void *buf,
                      size_t count);
  /** Write bytes the WriteBuffer held. @return 0 or a positive errno */
  int WriteHeld(clio::run::u64 id, clio::run::u64 handle, clio::run::u64 off,
                const char *buf, size_t count);
  /** Write what is held of a file. @return 0 or a positive errno, which every
   *          later fsync and close of the file reports as well */
  int FlushHeld(const clio::cte::core::TagId &tag);
  /** Write what is held of any file. */
  void FlushAllHeld();
  /** StatPathInfo without regard to held writes. */
  int StatPathOnce(const std::string &raw_path, clio::cte::fs::FsStat *out);

  /**
   * Record that acknowledged writes of a file failed for good: every fsync and
   * close of it says so until it is emptied (#1722). EHOSTDOWN is reported
   * once instead: the node may come back.
   * @param tag the file's tag
   * @param err the errno to report
   */
  static void NoteLostWrites(const clio::cte::core::TagId &tag, int err);

  /**
   * Where an O_APPEND write lands: `count` bytes reserved at the end of the
   * file by its home, which orders the appends of every node.
   * @param of the open file
   * @param count bytes being appended
   * @param off receives the offset
   * @return 0 or a positive errno
   */
  int ReserveAppend(const OpenFile &of, size_t count, clio::run::u64 *off);

  /** Set a descriptor's offset (after an append). */
  void SetFdOffset(int fd, clio::run::u64 off);

 public:

  // ---- fsync(2) durability (shared by the interceptors and FUSE) ----

  /**
   * Whether CTE performance.fsync_mode is "deferred", as learned from the
   * first SyncTag reply: fsync then skips the device sync and leaves
   * durability to the periodic flushes.
   * @return true once a reply said "deferred"
   */
  static bool FsyncDeferred();

  /**
   * Take a failed write of a tag on this node that this process has not
   * reported yet. Other processes and nodes still learn of it (#1732).
   * @param tag the tag
   * @return the failed write's rc, or 0
   */
  clio::run::u32 TakeWriteFailure(const clio::cte::core::TagId &tag);

  /**
   * Make one CTE tag durable: SyncTag, broadcast to every core container.
   * Fails once per process for a write that failed on any node.
   * @param tag the tag (null is a no-op)
   * @param lost_node out (optional): a container's node was down
   * @param liveness_change_ns out (optional): when the latest peer death the
   *        sync saw happened (that peer last heard from), on THIS node's
   *        steady clock (SteadyNowNs), 0 if none: the reply's receive time
   *        minus SyncTagTask::liveness_age_ns_, so no other node's clock
   *        enters it and transit can only make it later
   * @param dropped out (optional): appended SyncTagTask::dropped_ids_
   * @param open out (optional): SyncTagTask::verdict_open_
   * @param flags more sync flags (core::kSyncHandOver)
   * @return 0, -ENOSPC when no persistent tier had room, or -EIO
   */
  static int SyncTagDurable(const clio::cte::core::TagId &tag,
                            bool *lost_node = nullptr,
                            clio::run::u64 *liveness_change_ns = nullptr,
                            std::vector<clio::run::u64> *dropped = nullptr,
                            bool *open = nullptr,
                            clio::run::u32 flags = 0);

  /**
   * fsync(2)'s size step: whoever serves the inode stores its record, with
   * its copies, and syncs the size log.
   * @param tag the file's tag (null, or an id without a home: nothing to do)
   * @return 0, -ENOSPC or -EIO
   */
  static int SyncFileSize(const clio::cte::core::TagId &tag);

  /**
   * The CTE tag of a file or directory (its id is its inode number).
   * @param path the path
   * @param want_dir true: only a directory resolves
   * @return the tag, or null when the path does not resolve
   */
  clio::cte::core::TagId TagOfPath(const std::string &path, bool want_dir);

  /**
   * Take a tag's buffered writes down to the cores on every node, flushing no
   * drive (core::kSyncHandOver): the next SyncTag of any tag that reaches
   * every node commits them.
   * @param tag the tag; null does nothing
   * @return 0, or a negative errno if one of its writes failed or was dropped
   */
  int HandOverTag(const clio::cte::core::TagId &tag);

  /**
   * fsync(2)'s durability step: the file's blobs (pages and inode record),
   * its size, then the directory blocks naming it, so the bytes, the size
   * and the name all survive power loss.
   * @param tag the file's tag (null: only the directory)
   * @param dir the directory whose entries must be durable
   * @param peer_lost if given, set when -EIO is the unsynced window's: a
   *        node that may have held the bytes died, or dropped a write it had
   *        buffered (#1592). The window is closed by
   *        this report, so what is written after it can be synced. Also set
   *        when only the size could not be stored: it stays pending, and the
   *        next fsync stores it (#1690).
   * @return 0, -ENOSPC or -EIO
   */
  int SyncDurable(const clio::cte::core::TagId &tag, const std::string &dir,
                  bool *peer_lost = nullptr);

  /**
   * fsync every filesystem container's system records (SyncMeta,
   * broadcast). fsync/fsyncdir no longer call it: the SyncTag broadcasts in
   * SyncDurable already sync every core WAL shard, and the other records
   * are durable at ack. A container on a lost node does not fail it.
   * @return 0 or -EIO
   */
  int SyncMetaDurable();
  int FtruncateFd(int fd, FsOff length) override;
  int TruncatePath(const std::string &raw_path, FsOff length) override;
  int RemovePath(const std::string &raw_path) override;
  int RenamePath(const std::string &raw_src, const std::string &raw_dst) override;
  int ReaddirPath(const std::string &raw_path, std::vector<std::string> *out) override;
  int ReaddirPlusPath(const std::string &raw_path,
                      std::vector<clio::cte::fs::FsDirEntry> *out) override;
  int LinkPath(const std::string &target, const std::string &link) override;

  /** Stable 64-bit synthetic inode from the bare path. */
  static uint64_t SyntheticInode(const std::string &path) {
    size_t h = std::hash<std::string>{}(path);
    return static_cast<uint64_t>(h) ^ (static_cast<uint64_t>(h) << 32);
  }

  template <typename StatT>
  static void FillStat(StatT *buf, const std::string &path,
                       clio::run::u64 size) {
    std::memset(buf, 0, sizeof(StatT));
    buf->st_dev = kClioStDev;
    buf->st_ino = SyntheticInode(path);
    buf->st_mode = clio::cte::fs::kFsModeReg | 0644;
    buf->st_nlink = 1;
    buf->st_uid = CTP_SYSTEM_INFO->uid_;
    buf->st_gid = CTP_SYSTEM_INFO->gid_;
    // Cast to whatever the caller's own struct declares rather than to fixed
    // POSIX types: this is a template instantiated with their stat struct.
    buf->st_size = static_cast<decltype(buf->st_size)>(size);
    // st_blksize/st_blocks are POSIX extensions that MSVC's struct stat simply
    // does not have. Detected on the caller's struct rather than on _WIN32,
    // because this is a template: a caller passing a struct that DOES declare
    // them still gets them filled, whatever the platform.
    if constexpr (requires { buf->st_blksize; }) {
      buf->st_blksize = static_cast<decltype(buf->st_blksize)>(kCfsBlkSize);
    }
    if constexpr (requires { buf->st_blocks; }) {
      // POSIX st_blocks counts 512-byte units; round up so non-empty != 0.
      buf->st_blocks =
          static_cast<decltype(buf->st_blocks)>((size + 511) / 512);
    }
  }

  // ---- clio::cte::fs::Filesystem (#1509) ---------------------------------

  /**
   * Filesystem::Create: attach to the pool @p pool_name through this
   * module's Create (a get-or-create by name: it returns the composed pool's
   * id), bind the pools it is configured with, and become this process's
   * client of the module, as CLIO_CFS_CLIENT_INIT does for the singleton.
   * @return false if the pool does not exist or did not report its pools
   */
  bool Create(const std::string &pool_name) override;

  /**
   * Filesystem::StatFdInfo: fstat(2) into an FsStat, by the file's inode: the
   * name it was opened by may be gone, or be another file's by now.
   */
  int StatFdInfo(int fd, clio::cte::fs::FsStat *out) override {
    OpenFile of;
    if (!LookupFd(fd, &of)) return -1;
    if (!of.tag.IsNull()) return StatTag(of.tag, out);
    return StatPathInfo(of.path, out);
  }


  // Filesystem namespace operations (#1518): 0, or -1 with errno set.
  int StatPathInfo(const std::string &path,
                   clio::cte::fs::FsStat *out) override;
  int MkdirPath(const std::string &path, uint32_t mode) override;
  int RmdirPath(const std::string &path) override;
  int SymlinkPath(const std::string &target, const std::string &path) override;
  int ReadlinkPath(const std::string &path, std::string *target) override;
  int ChmodPath(const std::string &path, uint32_t mode) override;
  int UtimensPath(const std::string &path, int64_t atime_ns,
                  int64_t mtime_ns) override;
  int GetxattrPath(const std::string &path, const std::string &name,
                   std::string *value) override;
  int SetxattrPath(const std::string &path, const std::string &name,
                   const std::string &value, int flags) override;
  int ListxattrPath(const std::string &path,
                    std::vector<std::string> *names) override;
  int RemovexattrPath(const std::string &path,
                      const std::string &name) override;
  int SpaceInfo(clio::cte::fs::FsSpace *out) override;
  clio::cte::fs::FsSsize ReadResidentFd(int fd, void *buf, size_t count,
                                        clio::cte::fs::FsOff offset) override;
  /**
   * This node's container of the pool and how many there are, asked of the
   * runtime. A client process has no hostfile: its IpcManager::GetNodeId()
   * and GetNumHosts() are both 0.
   * @param self receives the id of this node's container
   * @param count receives the number of containers
   * @return false when the runtime did not say (both are then unchanged or
   *         meaningless)
   */
  bool PoolShape(clio::run::u32 *self, clio::run::u32 *count);

  /**
   * Kernel caching a mount may do: pages across opens while a file is
   * unchanged, and names for a second on a one-container volume (elsewhere
   * another node may remove them).
   */
  clio::cte::fs::FsCacheHints CacheHints() override;
  /**
   * Direct I/O for a file several nodes write at once. A buffered record that
   * starts mid-page costs the mount two requests, and concurrent shared-file
   * writers (IOR-hard) pay that on every record. Files used from one node
   * stay buffered, so shared mmap keeps working there.
   */
  clio::cte::fs::FsOpenHints OpenHints(int fd, int pid) override;
  /** Keep names and attributes in this process under leases (StatCache). */
  void MountStarted(clio::cte::fs::DropPagesFn drop_pages) override;
  /** Give the leases up. */
  void MountStopped() override;

  /** An inode's attributes as a task reports them (GetattrTask's fields of
   *  the same names). */
  struct NodeAttr {
    bool is_dir = false, is_symlink = false, has_xattr = true;
    clio::run::u64 ino = 0, size = 0, atime = 0, mtime = 0, ctime = 0;
    clio::run::u32 uid = 0xFFFFFFFFu, gid = 0xFFFFFFFFu, mode = 0xFFFFFFFFu;
    clio::run::u32 nlink = 1;
  };
  /**
   * Turn a task's attributes into what a stat reports.
   * @param a the attributes
   * @param out receives the attributes, the id and the type
   */
  static void FillItem(const NodeAttr &a, StatItem *out);
  /** Likewise, from a Getattr that found its inode. */
  static void FillItem(const GetattrTask &t, StatItem *out);
  /** @return the errno a task's return code stands for */
  static int ErrnoOf(clio::run::u32 rc);

  /** fstat(2): fill *buf from the fd's chimod metadata. */
  template <typename StatT>
  int StatFd(int fd, StatT *buf) {
    OpenFile of;
    if (!LookupFd(fd, &of)) {
      return -1;
    }
    const FsOff size = SizeFd(fd);  // by inode: the name may have moved
    if (size < 0) return -1;
    FillStat(buf, of.path, static_cast<clio::run::u64>(size));
    return 0;
  }

  /** stat(2): fill *buf for a clio:: path; ENOENT if it does not exist. */
  template <typename StatT>
  int StatPath(const std::string &raw_path, StatT *buf) {
    // A stat can be the first clio:: call a process makes (IOR stats its
    // target before opening it), so it must bring the client up itself.
    if (!EnsureInit()) {
      std::memset(buf, 0, sizeof(StatT));
      errno = EIO;
      return -1;
    }
    std::string path = StripClioPrefix(raw_path);
    clio::run::u64 size = 0;
    bool exists = false;
    if (!GetAttr(path, &exists, &size) || !exists) {
      std::memset(buf, 0, sizeof(StatT));
      errno = ENOENT;
      return -1;
    }
    FillStat(buf, path, size);
    return 0;
  }

#endif  // CTP_IS_HOST

#if CTP_IS_HOST
 protected:  // a derived module's client (shm_hashfs) keeps this table
  // Bound by BindPools from the filesystem pool's own config.
  clio::cte::core::Client data_cte_;
  clio::cte::stream::Client stream_;

  // ---- POSIX descriptor table ----
  // Guarded by fd_mu_. Held only around map lookups and insertions -- never
  // across a task Wait, so a slow chimod call cannot block an unrelated
  // open(2) or close(2).
  mutable std::mutex fd_mu_;
  std::unordered_map<int, OpenFile> fds_;
  int next_fd_ = kCfsFdBase;
  /** Set by MountStarted only; a copy of a client has none. */
  std::shared_ptr<StatCache> stat_cache_;
  /** Small writes of a mount, set by MountStarted only: an intercepted
   *  program may exit without closing its files. */
  std::shared_ptr<WriteBuffer> held_;
#endif
};

// Process-wide filesystem client singleton, exported through THIS module's
// macro (clio_cte/hash_fs/api.h) rather than the core's. Declared inside
// the namespace so it resolves as clio::cte::hash_fs::g_fs_client
// (matching CLIO_HFS_CLIENT below and the definition in
// hash_fs_client.cc), exactly like core's g_cte_client.
CLIO_CTE_HFS_DEFINE_GLOBAL_PTR_VAR_H(clio::cte::hash_fs::Client, g_fs_client);

/**
 * Initialize the filesystem client singleton: find the composed filesystem
 * pool by name (CLIO_HFS_POOL, default kCfsPoolName; a "major.minor" value
 * names the id directly) and bind the pools it is configured with. Creates
 * nothing and assumes no pool id.
 */
bool CLIO_CFS_CLIENT_INIT(const std::string &config_path = "",
                          const clio::run::PoolQuery &pool_query =
                              clio::run::PoolQuery::Dynamic());

}  // namespace clio::cte::hash_fs

#define CLIO_HFS_CLIENT                                  \
  (&(*CTP_GET_GLOBAL_PTR_VAR(clio::cte::hash_fs::Client, \
                             clio::cte::hash_fs::g_fs_client)))

#endif  // CLIO_CTE_HASH_FS_FILESYSTEM_CLIENT_H_
