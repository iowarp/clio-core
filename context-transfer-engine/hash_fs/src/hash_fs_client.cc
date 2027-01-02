/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/known_failures.h>
#include <clio_cte/core/core_client.h>
#include <clio_cte/hash_fs/fs_stat_cache.h>
#include <clio_cte/hash_fs/fs_write_buffer.h>
#include <clio_cte/hash_fs/hash_fs_client.h>
#include <clio_cte/stream/stream_client.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

// MSVC's <fcntl.h> has O_RDONLY/O_WRONLY/O_RDWR but no O_ACCMODE mask.
#ifndef O_ACCMODE
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif

namespace clio::cte::hash_fs {

// Process-wide filesystem client singleton (defined inside the namespace so it
// is clio::cte::hash_fs::g_fs_client, matching the CLIO_HFS_CLIENT macro).
CLIO_CTE_HFS_DEFINE_GLOBAL_PTR_VAR_CC(clio::cte::hash_fs::Client, g_fs_client);

namespace {
/** This process's client of the module is bound (INIT or Create). */
std::atomic<bool> g_client_ready{false};
}  // namespace

/**
 * Find the filesystem pool this process should use, by name or id.
 * @param fs_client client to bind (pool_id_ is set on success)
 * @param pool_query routing of the lookup
 * @return true when the pool exists
 */
static bool ResolveFsPool(Client *fs_client,
                          const clio::run::PoolQuery &pool_query,
                          const std::string &target) {
  unsigned major = 0, minor = 0;
  char tail = 0;
  if (std::sscanf(target.c_str(), "%u.%u%c", &major, &minor, &tail) == 2) {
    fs_client->Init(clio::run::PoolId(major, minor));
    return true;
  }
  // A get-or-create with no pool id is a lookup by name: it returns the
  // existing pool's id and creates nothing (the admin waits for compose to
  // create a pool its config names, so a client racing startup still binds).
  auto lookup = fs_client->AsyncCreate(pool_query, target,
                                       clio::run::PoolId::GetNull(),
                                       FilesystemConfig());
  lookup.Wait();
  if (lookup->GetReturnCode() != 0 || lookup->new_pool_id_.IsNull()) {
    HLOG(kError,
         "CFS ClientInit: no filesystem pool named '{}' (rc={}); compose a "
         "clio_cte_hash_fs pool with that pool_name, or set CLIO_HFS_POOL",
         target, lookup->GetReturnCode());
    return false;
  }
  fs_client->Init(lookup->new_pool_id_);
  return true;
}

int Client::AwaitRoot() {
  constexpr int kTries = 300;
  constexpr auto kPause = std::chrono::milliseconds(100);
  int rc = 0;
  for (int i = 0; i < kTries; ++i) {
    auto t = AsyncGetattr("/");
    t.Wait();
    rc = static_cast<int>(t->GetReturnCode());
    if (rc == 0 && t->exists_ == 0) rc = ENOENT;
    if (rc == 0) return 0;
    if (rc == EPROTO) break;  // a newer build's volume: waiting won't help
    std::this_thread::sleep_for(kPause);
  }
  HLOG(kError, "clio-fs: cannot read the root directory (rc {}){}", rc,
       rc == EHOSTDOWN ? ": the volume is new or a node lost its store, and a "
                         "node that is needed is down. The runtime's log "
                         "names it; start it and mount again"
       : rc == EPROTO  ? ": the volume was written by a newer build, or "
                         "another node serves it with another build. The "
                         "runtime's log says which"
                       : "");
  return rc;
}

/**
 * Bind the process-wide filesystem client to the composed filesystem pool
 * and to the pools that pool is configured with. Creates no pool: the
 * deployment's compose owns every pool and its id.
 */
bool CLIO_CFS_CLIENT_INIT(const std::string &config_path,
                          const clio::run::PoolQuery &pool_query) {
  if (g_client_ready.load(std::memory_order_acquire)) {
    return true;
  }
  (void)config_path;  // configuration now flows through clio compose
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    HLOG(kError, "CFS ClientInit: runtime client init failed");
    return false;
  }

  // CLIO_HFS_CLIENT lazily allocates the global Client on first access.
  auto *fs_client = CLIO_HFS_CLIENT;
  std::string target = kCfsPoolName;
  if (const char *env = std::getenv("CLIO_HFS_POOL")) {
    if (*env != '\0') target = env;
  }
  if (fs_client == nullptr ||
      !ResolveFsPool(fs_client, pool_query, target)) {
    return false;
  }
  if (!fs_client->BindPools()) {
    HLOG(kError,
         "CFS ClientInit: filesystem pool {}.{} did not report its data and "
         "stream pools", fs_client->pool_id_.major_,
         fs_client->pool_id_.minor_);
    return false;
  }
  if (fs_client->AwaitRoot() != 0) return false;

  g_client_ready.store(true, std::memory_order_release);
  return true;
}

// Descriptor layer -- POSIX only, see hash_fs_client.h.

/**
 * Bind the filesystem pool on first tracked use.
 *
 * Separate from the constructor so a process that never opens a clio:: path
 * never creates a pool -- every interceptor links this client, including ones
 * loaded into programs that do no clio I/O at all.
 */
bool Client::EnsureInit() {
  if (connected_ || g_client_ready.load(std::memory_order_acquire)) {
    return true;
  }
  const bool ready = CLIO_CFS_CLIENT_INIT();
  if (!ready) {
    HLOG(kError, "clio-fs: failed to initialize the filesystem client");
  }
  return ready;
}

bool Client::Create(const std::string &pool_name) {
  if (!ResolveFsPool(this, clio::run::PoolQuery::Dynamic(), pool_name)) {
    return false;
  }
  if (!BindPools()) {
    HLOG(kError,
         "clio-fs Create: pool {}.{} did not report its data and stream pools",
         pool_id_.major_, pool_id_.minor_);
    return false;
  }
  if (AwaitRoot() != 0) return false;
  // The module's static helpers reach the process's client through the
  // singleton: this client is that one from now on.
  connected_ = true;
  // If another client already holds that role (code in this process that
  // uses the module directly, e.g. the HDF5 VFD), it keeps it: this client
  // still serves every call made on it.
  Client *expected = nullptr;
  if (g_fs_client.compare_exchange_strong(expected, this,
                                          std::memory_order_acq_rel)) {
    g_client_ready.store(true, std::memory_order_release);
  } else if (expected != this) {
    HLOG(kWarning,
         "clio-fs Create: another client of this module (pool {}.{}) already "
         "serves this process's module-wide helpers",
         expected->pool_id_.major_, expected->pool_id_.minor_);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Descriptor layer: every call is a task to the filesystem module.
// ---------------------------------------------------------------------------

namespace {
/** @return this node's steady (monotonic) clock in ns: the one clock an
 *  unsynced window and a peer death are compared on (#1494) */
clio::run::u64 SteadyNowNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/** @return the packed (major << 32 | minor) form of a tag */
clio::run::u64 PackTag(const clio::cte::core::TagId &tag) {
  return (static_cast<clio::run::u64>(tag.major_) << 32) |
         static_cast<clio::run::u64>(tag.minor_);
}

/** @return a task return code as an errno */
int TaskErrno(clio::run::u32 rc) {
  return rc < 4096 ? static_cast<int>(rc) : EIO;
}

/** The latest loss of a file's acknowledged writes this process knows of. */
struct Loss {
  clio::run::u64 seq = 0;  ///< process-wide order of the losses
  int err = 0;             ///< errno to report
  bool reported = false;   ///< some descriptor's fsync has returned it
  bool lasting = false;    ///< reported by every sync until it is emptied
};
std::mutex g_loss_mu;
std::unordered_map<clio::run::u64, Loss> g_loss;  ///< by packed tag
clio::run::u64 g_loss_seq = 0;                    ///< guarded by g_loss_mu

/**
 * Record that acknowledged writes of a file were lost or could not be made
 * durable. Like the kernel's errseq: each descriptor open now reports it
 * once, and an fsync of what is written afterwards can succeed. A `lasting`
 * one (a write that failed for good, #1722) every fsync and close reports,
 * until the file is emptied; a later loss does not replace it.
 * @param tag the file's tag
 * @param err the errno to report
 * @param lasting see above; false: writes that went with a lost node
 */
void LossNote(const clio::cte::core::TagId &tag, int err, bool lasting) {
  std::lock_guard<std::mutex> g(g_loss_mu);
  Loss &loss = g_loss[PackTag(tag)];
  if (!loss.lasting) loss = Loss{++g_loss_seq, err, false, lasting};
}

/** Forget a file's losses: it was emptied, nothing is left to have lost. */
void LossForget(const clio::cte::core::TagId &tag) {
  std::lock_guard<std::mutex> g(g_loss_mu);
  g_loss.erase(PackTag(tag));
}

/**
 * @param tag the file's tag
 * @return what a descriptor opened now starts with: every loss counts as
 *         seen, except one no descriptor has reported yet
 */
clio::run::u64 LossSample(const clio::cte::core::TagId &tag) {
  std::lock_guard<std::mutex> g(g_loss_mu);
  auto it = g_loss.find(PackTag(tag));
  if (it == g_loss.end()) return 0;
  return it->second.reported ? it->second.seq : it->second.seq - 1;
}

/**
 * Take the loss a descriptor has not reported yet.
 * @param tag the file's tag
 * @param seen the descriptor's Client::OpenFile::loss_seen, updated
 * @param report whether the caller is sure to see the result (an fsync; a
 *        close's is often ignored, so a later open still hears of it)
 * @return 0 or a positive errno
 */
int LossTake(const clio::cte::core::TagId &tag, clio::run::u64 *seen,
             bool report) {
  std::lock_guard<std::mutex> g(g_loss_mu);
  auto it = g_loss.find(PackTag(tag));
  if (it == g_loss.end()) return 0;
  if (*seen >= it->second.seq && !it->second.lasting) return 0;
  *seen = it->second.seq;
  if (report) it->second.reported = true;
  return it->second.err;
}
}  // namespace

int Client::OpenFd(const std::string &raw_path, int flags, int mode) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  std::string path = StripClioPrefix(raw_path);
  if (FsNameTooLong(path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  std::unique_ptr<ChangeNote> note;  // reported once fds_ has the descriptor
  if ((flags & O_CREAT) != 0) {
    note = std::make_unique<ChangeNote>(this, path, /*names=*/true);
  } else if ((flags & O_TRUNC) != 0) {
    note = std::make_unique<ChangeNote>(this, path, /*names=*/false);
  }
  if ((flags & O_TRUNC) != 0) FlushAllHeld();  // the file isn't known yet
  const clio::run::u64 daemon =
      (flags & O_CREAT) != 0 ? note->LeaseDaemon() : 0;
  const clio::run::u32 lease_ms = daemon != 0 ? kMaxDaemonLeaseMs : 0;
  auto t = AsyncOpen(path, static_cast<clio::run::u32>(flags),
                     static_cast<clio::run::u32>(mode), daemon, lease_ms,
                     stat_cache_ != nullptr ? stat_cache_->DaemonId() : 0);
  t.Wait();
  const clio::run::u32 rc = t->GetReturnCode();
  if (rc != 0 || t->handle_ == 0) {
    const int err = rc != 0 ? TaskErrno(rc) : ENOENT;
    if (err == ENOENT && (flags & O_CREAT) != 0) {
      HLOG(kWarning, "filesystem: creating {} fails with ENOENT (rc {})", path,
           rc);
    }
    errno = err;  // after the log, which may change it
    return -1;
  }
  clio::run::u64 size = t->size_;
  if ((flags & O_TRUNC) != 0 && t->created_ == 0) {
    auto tr = AsyncTruncate(path, 0, t->tag_packed_);
    tr.Wait();
    if (tr->GetReturnCode() != 0) {
      // The file still has its old bytes: this open did not empty it.
      auto c = AsyncClose(t->handle_);
      c.Wait();
      errno = TaskErrno(tr->GetReturnCode());
      return -1;
    }
    size = 0;
  }
  std::lock_guard<std::mutex> g(fd_mu_);
  const int fd = next_fd_++;
  OpenFile of;
  of.handle = t->handle_;
  of.path = path;
  of.flags = flags;
  of.off = (flags & O_APPEND) ? size : 0;
  if (t->tag_packed_ != 0) {
    of.tag = FsUnpack(t->tag_packed_);
    if ((flags & O_TRUNC) != 0) {
      TakeWriteFailure(of.tag);
      LossForget(of.tag);
    }
    of.loss_seen = LossSample(of.tag);
  }
  of.multi_writer = t->multi_writer_ != 0;
  of.foreign = t->foreign_;
  // Only a create is granted leases, and its attributes are then current.
  if (daemon != 0 && t->created_ != 0) {
    note->SetNew();
    note->SetFile(*t);
  }
  fds_[fd] = of;
  return fd;
}

FsSsize Client::ReadFd(int fd, void *buf, size_t count) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  FlushHeld(of.tag);
  const FsSsize n =
      Read(of.handle, of.path, of.off, buf, count, of.DataTag());
  if (n > 0) AdvanceFd(fd, static_cast<clio::run::u64>(n));
  return n;
}

FsSsize Client::WriteFd(int fd, const void *buf, size_t count) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  clio::run::u64 off = of.off;
  if ((of.flags & O_APPEND) != 0 && count > 0) {
    // The home orders appends: it must know what this process wrote.
    int rc = FlushHeld(of.tag);
    if (rc == 0) rc = ReserveAppend(of, count, &off);
    if (rc != 0) {
      errno = rc;
      return -1;
    }
  }
  UnsyncedNote(of.tag);  // before the bytes can reach a node that dies
  NoteWrite(fd, of);
  const FsSsize n = WriteOrHold(of, off, buf, count);
  if (n > 0) SetFdOffset(fd, off + static_cast<clio::run::u64>(n));
  return n;
}

FsSsize Client::PreadFd(int fd, void *buf, size_t count, FsOff offset) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  FlushHeld(of.tag);
  return Read(of.handle, of.path, static_cast<clio::run::u64>(offset), buf,
              count, of.DataTag());
}

FsSsize Client::PwriteFd(int fd, const void *buf, size_t count, FsOff offset) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  UnsyncedNote(of.tag);  // before the bytes can reach a node that dies
  NoteWrite(fd, of);
  return WriteOrHold(of, static_cast<clio::run::u64>(offset), buf, count);
}

FsSsize Client::WriteOrHold(const OpenFile &of, clio::run::u64 off,
                            const void *buf, size_t count) {
  int rc = 0;
  if (held_ != nullptr && !of.tag.IsNull() && count > 0 &&
      count <= WriteBuffer::kMaxWrite && !of.multi_writer &&
      !of.direct_writes && (of.flags & O_APPEND) == 0 && !IsSyncFd(of.flags)) {
    rc = held_->Write(PackTag(of.tag), of.handle, off,
                      static_cast<const char *>(buf), count);
    if (rc == 0) return static_cast<FsSsize>(count);
  } else {
    rc = FlushHeld(of.tag);  // what was written before this goes first
  }
  if (rc != 0) {
    errno = rc;
    return -1;
  }
  return Write(of.handle, of.path, off, buf, count, IsSyncFd(of.flags),
               of.DataTag());
}

int Client::WriteHeld(clio::run::u64 id, clio::run::u64 handle,
                      clio::run::u64 off, const char *buf, size_t count) {
  UnsyncedNote(FsUnpack(id));  // before the bytes can reach a node that dies
  while (count > 0) {
    const FsSsize n = Write(handle, std::string(), off, buf, count,
                            /*sync=*/false, id);
    if (n < 0) return errno;
    if (n == 0) return EIO;
    off += static_cast<clio::run::u64>(n);
    buf += n;
    count -= static_cast<size_t>(n);
  }
  return 0;
}

int Client::FlushHeld(const clio::cte::core::TagId &tag) {
  return held_ == nullptr || tag.IsNull() ? 0 : held_->Flush(PackTag(tag));
}

void Client::FlushAllHeld() {
  if (held_ != nullptr) held_->FlushAll();
}

/**
 * The size of an open file, by its inode (its name may have moved).
 * @param cfs the client
 * @param of the open file
 * @param size receives the size
 * @return 0 or an errno
 */
static int OpenFileSize(Client *cfs, const Client::OpenFile &of,
                        clio::run::u64 *size) {
  auto t = cfs->AsyncGetattr(of.tag.IsNull() ? of.path
                                             : FsIdStatPath(PackTag(of.tag)));
  t.Wait();
  if (t->GetReturnCode() != 0) return TaskErrno(t->GetReturnCode());
  if (t->exists_ == 0) return ENOENT;
  *size = t->size_;
  return 0;
}

int Client::ReserveAppend(const OpenFile &of, size_t count,
                          clio::run::u64 *off) {
  if (of.tag.IsNull()) return OpenFileSize(this, of, off);
  auto t = AsyncReserveAppend(PackTag(of.tag),
                              static_cast<clio::run::u64>(count));
  t.Wait();
  if (t->GetReturnCode() != 0) return TaskErrno(t->GetReturnCode());
  *off = t->old_size_;
  return 0;
}

void Client::SetFdOffset(int fd, clio::run::u64 off) {
  std::lock_guard<std::mutex> g(fd_mu_);
  auto it = fds_.find(fd);
  if (it != fds_.end()) it->second.off = off;
}

FsOff Client::SeekFd(int fd, FsOff offset, int whence) {
  OpenFile of;
  if (!LookupFd(fd, &of)) {
    return -1;
  }
  clio::run::u64 base = 0;
  switch (whence) {
    case SEEK_SET:
      base = 0;
      break;
    case SEEK_CUR:
      base = of.off;
      break;
    case SEEK_END: {
      clio::run::u64 size = 0;
      const int src = OpenFileSize(this, of, &size);
      if (src != 0) {
        errno = src;
        return -1;
      }
      base = size;
      break;
    }
    default:
      errno = EINVAL;
      return -1;
  }
  FsOff newoff = static_cast<FsOff>(base) + offset;
  if (newoff < 0) {
    errno = EINVAL;
    return -1;
  }
  std::lock_guard<std::mutex> g(fd_mu_);
  auto it = fds_.find(fd);
  if (it == fds_.end()) {
    errno = EBADF;
    return -1;
  }
  it->second.off = static_cast<clio::run::u64>(newoff);
  return newoff;
}

FsOff Client::TellFd(int fd) {
  OpenFile of;
  if (!LookupFd(fd, &of)) {
    return -1;
  }
  return static_cast<FsOff>(of.off);
}

FsOff Client::SizeFd(int fd) {
  OpenFile of;
  if (!LookupFd(fd, &of)) {
    return -1;
  }
  FlushHeld(of.tag);
  clio::run::u64 size = 0;
  const int src = OpenFileSize(this, of, &size);
  if (src != 0) {
    errno = src;
    return -1;
  }
  return static_cast<FsOff>(size);
}

void Client::NoteLostWrites(const clio::cte::core::TagId &tag, int err) {
  // A write refused because a node is down is reported once, like any other
  // write that went with a lost node: writes made after the outage are sound.
  LossNote(tag, err, /*lasting=*/err != EHOSTDOWN);
}

int Client::SyncFd(int fd) {
  OpenFile of;
  if (!LookupFd(fd, &of)) {
    return -1;
  }
  if (of.tag.IsNull()) of.tag = TagOfPath(of.path, /*want_dir=*/false);
  // A failed publish does not end the fsync: what the sync below finds about
  // the same dead node is then part of this report, not of a later one.
  const int prc = PublishWrites(of);
  // Every write(2) is put on a persistent device (otherwise it stays on
  // whatever tier took it until the periodic flush, #1188).
  bool peer_lost = false;
  const int src = -SyncDurable(of.tag, FsParentDir(of.path), &peer_lost);
  const int err = prc != 0 ? prc : src;
  // For every other descriptor, too. This sync used up the cache's report of
  // a failed write, so that one is kept.
  if (src != 0) {
    LossNote(of.tag, src, !peer_lost && (src == ENOSPC || src == EIO));
  }
  if (prc != 0) LossNote(of.tag, prc, /*lasting=*/false);
  const int lost = LossTake(of.tag, &of.loss_seen, /*report=*/true);
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it != fds_.end()) {
      it->second.loss_seen = std::max(it->second.loss_seen, of.loss_seen);
    }
  }
  if (err == 0 && lost == 0) return 0;
  errno = err != 0 ? err : lost;
  return -1;
}

namespace {
/** CTE performance.fsync_mode from the first SyncTag reply: -1 not yet
 *  known, 0 "durable", 1 "deferred". */
std::atomic<int> g_fsync_deferred{-1};
}  // namespace

bool Client::FsyncDeferred() {
  return g_fsync_deferred.load(std::memory_order_relaxed) == 1;
}

/**
 * Test hook: while the file CLIO_TEST_FSYNC_NOSPACE_FILE names exists, a sync
 * is answered as by a cache that finds the store full. Unset: one cached
 * getenv.
 * @return true while the file exists
 */
static bool TestFsyncNoSpace() {
  static const char *const path = std::getenv("CLIO_TEST_FSYNC_NOSPACE_FILE");
  std::error_code ec;
  return path != nullptr && std::filesystem::exists(path, ec);
}

/** @return the failed writes this process has reported (#1732) */
static clio::cte::core::KnownFailures &ReportedFailures() {
  static clio::cte::core::KnownFailures known;
  return known;
}

int Client::SyncTagDurable(const clio::cte::core::TagId &tag, bool *lost_node,
                           clio::run::u64 *liveness_change_ns,
                           std::vector<clio::run::u64> *dropped, bool *open,
                           clio::run::u32 flags) {
  if (open != nullptr) *open = false;
  if (lost_node != nullptr) *lost_node = false;
  if (liveness_change_ns != nullptr) *liveness_change_ns = 0;
  if (FsyncDeferred()) return 0;
  // Through the filesystem's own chain: a cache above the cores flushes
  // its dirty copies of the tag before the cores sync.
  auto *cte_c = CLIO_HFS_CLIENT->Cte();
  if (cte_c->pool_id_.IsNull() || tag.IsNull()) return 0;
  if (TestFsyncNoSpace()) return -ENOSPC;
  const std::vector<clio::run::u64> known = ReportedFailures().Of(tag);
  auto fut = cte_c->AsyncSyncTag(tag, clio::run::PoolQuery::Broadcast(), -1,
                                 &known, flags);
  fut.Wait();
  const bool deferred = fut->deferred_ != 0;
  g_fsync_deferred.store(deferred ? 1 : 0, std::memory_order_relaxed);
  if (deferred) return 0;
  // A failed sync says why before anything else: a cache whose flush
  // found no room answers the no-space code without forwarding to the
  // cores, so it reached none of them -- that is ENOSPC, not a dropped
  // sync (#1661).
  const clio::run::u32 rc = fut->ResultRc();
  for (const clio::run::u64 id : fut->failures_) {
    ReportedFailures().Add(tag, id);
  }
  if (rc == clio::cte::core::kSyncNoSpaceRc) return -ENOSPC;
  if (rc == clio::cte::core::kDropOwedRc) {
    // Not the code of lost bytes: that one stays with the file for good.
    HLOG(kError, "fsync of tag {}.{}: the bytes are stored, but a node that "
         "has old copies of them didn't confirm that it dropped them; "
         "reporting 'Host is down'", tag.major_, tag.minor_);
    return -EHOSTDOWN;
  }
  // Written bytes were dropped: the page they belong in may be on a node that
  // is down only. A later write can succeed, so this isn't kept like an EIO.
  if (rc == clio::cte::core::kDataAwayRc) return -EHOSTDOWN;
  if (rc != 0 && !clio::cte::core::IsNodeLostRc(rc)) {
    HLOG(kError, "fsync of tag {}.{} failed (rc {}); reporting EIO",
         tag.major_, tag.minor_,
         static_cast<long long>(static_cast<clio::run::i32>(rc)));
    return -EIO;
  }
  if (fut->containers_ == 0) {
    // A module in front of the core dropped a sync that reported success:
    // nothing was made durable, so fsync must not claim it was.
    static std::once_flag warned;
    std::call_once(warned, [&] {
      HLOG(kError, "fsync reached no CTE core container through pool {}.{}; "
           "fsync fails with EIO", cte_c->pool_id_.major_,
           cte_c->pool_id_.minor_);
    });
    return -EIO;
  }
  // rc != 0 here is the lost-node code: the live containers synced.
  if (lost_node != nullptr) *lost_node = rc != 0;
  if (open != nullptr) *open = fut->verdict_open_ != 0;
  if (dropped != nullptr) {
    dropped->insert(dropped->end(), fut->dropped_ids_.begin(),
                    fut->dropped_ids_.end());
  }
  if (liveness_change_ns != nullptr) {
    const clio::run::u64 age = fut->liveness_age_ns_;
    const clio::run::u64 now = SteadyNowNs();
    *liveness_change_ns = age == ~0ull ? 0 : (now > age ? now - age : 1);
  }
  return 0;
}

clio::run::u32 Client::TakeWriteFailure(const clio::cte::core::TagId &tag) {
  clio::run::u64 id = 0;
  const clio::run::u32 rc =
      Cte()->CachedTagFailure(tag, ReportedFailures().Of(tag), &id);
  return id != 0 && ReportedFailures().Add(tag, id) ? rc : 0;
}

/**
 * Test hook (#1690): CLIO_TEST_FSYNC_GAP_MS holds every fsync that long
 * between its two steps, the size and the data, so that a power loss can be
 * made to fall there. Unset: one cached getenv.
 */
static void TestFsyncGap() {
  static const int ms = [] {
    const char *e = std::getenv("CLIO_TEST_FSYNC_GAP_MS");
    return e == nullptr ? 0 : std::atoi(e);
  }();
  if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

/**
 * Test hook (#1690): while the file CLIO_TEST_FSYNC_SIZE_FAIL_FILE names
 * exists, no size can be stored. Unset: one cached getenv.
 * @return true while the file exists
 */
static bool TestFsyncSizeFails() {
  static const char *const path =
      std::getenv("CLIO_TEST_FSYNC_SIZE_FAIL_FILE");
  std::error_code ec;
  return path != nullptr && std::filesystem::exists(path, ec);
}

int Client::SyncFileSize(const clio::cte::core::TagId &tag) {
  if (tag.IsNull()) return 0;
  const clio::run::u64 packed = FsPack(tag);
  if (!FsIdHasHome(packed)) return 0;
  if (TestFsyncSizeFails()) return -EIO;
  // Retried at the inode's successor if its home dies meanwhile; a node that
  // stays unreachable is a failure: nobody can say the size is stored.
  auto f = CLIO_HFS_CLIENT->AsyncSyncSize(packed);
  f.Wait();
  const clio::run::u32 rc = f->GetReturnCode();
  if (rc == 0) return 0;
  HLOG(kError, "fsync of the size of {}.{} failed (rc {})", tag.major_,
       tag.minor_, rc);
  return rc == ENOSPC ? -ENOSPC : -EIO;
}

clio::cte::core::TagId Client::TagOfPath(const std::string &path,
                                         bool want_dir) {
  auto t = AsyncGetattr(path);
  t.Wait();
  if (t->GetReturnCode() != 0 || t->exists_ == 0 ||
      (want_dir && t->is_dir_ == 0)) {
    return clio::cte::core::TagId::GetNull();
  }
  return FsUnpack(t->ino_);
}

// Unsynced-write windows (issue #1133). With replication_factor 1 the bytes
// a node holds between two fsyncs (RAM tier, write-behind) die with it, and
// failover makes the next SyncTag succeed on the survivors. So each file
// written since its last fsync remembers when that window opened, on this
// node's steady clock; fsync fails with EIO when a peer that has since died
// was last heard from after the window opened -- it may have accepted, and
// lost, some of those bytes. Both times are on THIS node's clock: the death
// arrives as an age (SyncTagTask::liveness_age_ns_) placed back from the
// reply's receive time, so clock skew cannot hide a death inside the window
// and transit only makes it look later (#1494). Conservative: the node may
// have held none of them. Reported once, like Linux's errseq.
namespace {
std::mutex &UnsyncedMu() {
  static std::mutex mu;
  return mu;
}
std::unordered_map<clio::run::u64, clio::run::u64> &Unsynced() {
  static std::unordered_map<clio::run::u64, clio::run::u64> m;
  return m;
}

/**
 * Close a file's unsynced window (taken BEFORE the sync, so a write racing
 * it opens a new one).
 * @param tag the file's tag
 * @param opened_ns receives when the window opened (SteadyNowNs)
 * @return true if the file had a window
 */
bool UnsyncedTake(const clio::cte::core::TagId &tag,
                  clio::run::u64 *opened_ns) {
  std::lock_guard<std::mutex> g(UnsyncedMu());
  auto it = Unsynced().find(PackTag(tag));
  if (it == Unsynced().end()) return false;
  *opened_ns = it->second;
  Unsynced().erase(it);
  return true;
}

/**
 * Reopen a window a sync that failed for lack of space had taken: its bytes
 * are still unsynced, and a node that died with some of them is reported by a
 * later fsync only if the window is still there.
 * @param tag the file's tag
 * @param opened_ns when the window opened; an even earlier one is kept
 */
void UnsyncedPutBack(const clio::cte::core::TagId &tag,
                     clio::run::u64 opened_ns) {
  std::lock_guard<std::mutex> g(UnsyncedMu());
  auto it = Unsynced().emplace(PackTag(tag), opened_ns).first;
  it->second = std::min(it->second, opened_ns);
}

/**
 * Take the drops of a file's acknowledged writes this process has not
 * reported yet (SyncTagTask::dropped_ids_).
 * @param tag the file's tag
 * @param ids what the sync brought
 * @return true if one of them is new
 */
bool DropsTake(const clio::cte::core::TagId &tag,
               const std::vector<clio::run::u64> &ids) {
  if (ids.empty()) return false;
  static std::mutex mu;
  static std::unordered_map<clio::run::u64, std::set<clio::run::u64>> known;
  std::lock_guard<std::mutex> g(mu);
  auto &seen = known[PackTag(tag)];
  bool fresh = false;
  for (const clio::run::u64 id : ids) fresh |= seen.insert(id).second;
  return fresh;
}
}  // namespace

namespace {
/** Pages of a tag written since a WaitPagesLanded last saw them all land. */
struct UnlandedSpan {
  clio::run::u64 first;  ///< first page
  clio::run::u64 last;   ///< last page
  clio::run::u64 gen;    ///< bumped by every note (a barrier erases only its own)
};
std::mutex &UnlandedMu() {
  static std::mutex mu;
  return mu;
}
/** Per tag: its UnlandedSpan (UnlandedMu). */
std::unordered_map<clio::run::u64, UnlandedSpan> &Unlanded() {
  static std::unordered_map<clio::run::u64, UnlandedSpan> m;
  return m;
}
}  // namespace


bool Client::UnlandedNote(const clio::cte::core::TagId &tag,
                          clio::run::u64 first, clio::run::u64 last) {
  if (tag.IsNull()) return false;
  std::lock_guard<std::mutex> g(UnlandedMu());
  auto it = Unlanded().find(PackTag(tag));
  if (it == Unlanded().end()) {
    Unlanded().emplace(PackTag(tag), UnlandedSpan{first, last, 1});
    return true;
  }
  it->second.first = std::min(it->second.first, first);
  it->second.last = std::max(it->second.last, last);
  ++it->second.gen;
  return false;
}

namespace {
/**
 * Asks the shared-memory cache, once per wait, to land one file's buffered
 * writes ahead of other files' (core::kSyncLandOnly). Without it a small
 * file's page waits behind everything buffered before it, seconds of other
 * files' data under heavy writes (#1821). It only sets the order: the waiter
 * still checks that its pages landed. Big files landing at the same time are
 * answered together (core::kSyncTogether).
 */
class LandFirst {
 public:
  LandFirst(clio::cte::core::Client *cte, const clio::cte::core::TagId &tag)
      : cte_(cte), tag_(tag) {}
  LandFirst(const LandFirst &) = delete;
  LandFirst &operator=(const LandFirst &) = delete;
  /** Reaps the request: it ends once the writes it saw have landed. */
  ~LandFirst() {
    if (asked_) task_.Wait();
  }
  /** Send the request, unless this wait already did or no cache is there. */
  void Ask() {
    if (asked_ || !cte_->HasCache()) return;
    asked_ = true;
    task_ = cte_->AsyncSyncTag(tag_, clio::run::PoolQuery::Local(), -1,
                               nullptr,
                               clio::cte::core::kSyncLandOnly |
                                   clio::cte::core::kSyncTogether);
  }

 private:
  clio::cte::core::Client *cte_;
  clio::cte::core::TagId tag_;
  bool asked_ = false;
  clio::run::Future<clio::cte::core::SyncTagTask> task_;
};
}  // namespace

int Client::WaitPagesLanded(const clio::cte::core::TagId &tag) {
  if (tag.IsNull()) return 0;
  // The span stays noted while this barrier waits: every concurrent fsync
  // of the file (shared-file writers) waits for the same pages, not only
  // the first one to take the span.
  UnlandedSpan span;
  {
    std::lock_guard<std::mutex> g(UnlandedMu());
    auto it = Unlanded().find(PackTag(tag));
    if (it == Unlanded().end()) return 0;
    span = it->second;
  }
  auto *cte = Cte();
  // A barrier fails only when landing stops making progress this long (a
  // stuck flush), never because a large backlog is still draining.
  // Waiting for other nodes to drop old copies is no stall and ends with its
  // own error.
  const double land_stall_ms = 30000.0 + cte->CachedDropWaitMs();
  constexpr int kLandPollUs = 20;
  constexpr int kKickEveryPolls = 50;  // ~1 ms of polls between kicks
  const auto t0 = std::chrono::steady_clock::now();
  // CLIO_LAND_TRACE=1: every 1000 barriers, log their mean wait and polls.
  static const bool trace = [] {
    const char *e = std::getenv("CLIO_LAND_TRACE");
    return e != nullptr && e[0] == '1';
  }();
  static std::atomic<clio::run::u64> n_calls{0}, n_waited{0}, wait_us{0},
      polls{0};
  struct TraceOnExit {
    bool on;
    std::chrono::steady_clock::time_point t0;
    clio::run::u64 my_polls = 0;
    ~TraceOnExit() {
      if (!on) return;
      const auto us = static_cast<clio::run::u64>(
          std::chrono::duration<double, std::micro>(
              std::chrono::steady_clock::now() - t0).count());
      if (my_polls != 0) n_waited.fetch_add(1);
      wait_us.fetch_add(us);
      polls.fetch_add(my_polls);
      const clio::run::u64 n = n_calls.fetch_add(1) + 1;
      if (n % 1000 == 0) {
        HLOG(kInfo, "[LAND] {} barriers: {} waited, mean {} us, {} polls/barrier",
             n, n_waited.load(), wait_us.load() / n, polls.load() / n);
      }
    }
  } tr{trace, t0};
  auto t_progress = std::chrono::steady_clock::now();
  LandFirst first(cte, tag);
  for (clio::run::u64 pg = span.first; pg <= span.last; ++pg) {
    const std::string name = PageName(pg * kFsPageSize);
    // The flusher's worker may be parked (a put wakes nothing): wake it on
    // the first miss, and again about every millisecond after.
    int since_kick = -1;
    clio::run::u64 seen = ~0ull;
    for (;;) {
      const clio::run::u64 pending = cte->CachedPending(tag, name);
      if (pending == 0) break;
      if (pending < seen) {
        seen = pending;
        t_progress = std::chrono::steady_clock::now();  // it is draining
      }
      if (since_kick < 0 || since_kick >= kKickEveryPolls) {
        cte->KickCacheFlusher();
        if (since_kick >= kKickEveryPolls) first.Ask();  // waited ~1 ms
        since_kick = 0;
      }
      ++since_kick;
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_progress)
                            .count();
      if (ms >= land_stall_ms) {
        HLOG(kError, "hash_fs: page {} of tag {}.{} made no landing progress "
             "in {} ms", pg, tag.major_, tag.minor_, land_stall_ms);
        return EIO;  // the span stays noted: still owed
      }
      ++tr.my_polls;
      std::this_thread::sleep_for(std::chrono::microseconds(kLandPollUs));
    }
    t_progress = std::chrono::steady_clock::now();  // a page landed
  }
  {
    std::lock_guard<std::mutex> g(UnlandedMu());
    auto it = Unlanded().find(PackTag(tag));
    // Erase only the span this barrier saw land: a write noted since then
    // (a new gen) is owed to the next barrier.
    if (it != Unlanded().end() && it->second.gen == span.gen) {
      Unlanded().erase(it);
    }
  }
  return 0;
}

/** How long fsync keeps re-syncing while a node is lost but not yet declared
 * dead (ms); as long as a stat of a lost home waits (kStatLostRetryMs). */
static constexpr clio::run::u64 kSyncLostRetryMs = 45000;
/** Pause between those re-syncs (ms). */
static constexpr int kSyncLostPollMs = 250;

void Client::UnsyncedNote(const clio::cte::core::TagId &tag) {
  if (tag.IsNull()) return;
  std::lock_guard<std::mutex> g(UnsyncedMu());
  Unsynced().emplace(PackTag(tag), SteadyNowNs());  // keeps an open window
}

/** How long an fsync waits before it asks about an open verdict again. */
static constexpr int kVerdictPollMs = 50;

int Client::SyncPastLostNode(const clio::cte::core::TagId &tag,
                             SyncVerdict *v) {
  const clio::run::u64 start = SteadyNowNs();
  // An open verdict of an answer may be withdrawn by the next (#1764).
  clio::run::u64 latest_ns = v->open ? 0 : v->liveness_ns;
  for (;;) {
    const int rc = SyncTagDurable(tag, &v->lost_node, &v->liveness_ns,
                                  &v->dropped, &v->open);
    if (!v->open) latest_ns = std::max(latest_ns, v->liveness_ns);
    // AwaitVerdicts waits for an open verdict.
    if (rc != 0 || !v->lost_node || v->open ||
        SteadyNowNs() - start >= kSyncLostRetryMs * 1000000ull) {
      v->liveness_ns = std::max(v->liveness_ns, latest_ns);
      return rc;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(kSyncLostPollMs));
  }
}

int Client::AwaitVerdicts(const clio::cte::core::TagId &tag,
                          clio::run::u64 opened_ns, SyncVerdict *v) {
  const clio::run::u64 start = SteadyNowNs();
  const double limit_ns = clio::run::IpcManager::ReturnWaitSec() * 1e9;
  bool waited = false;
  while (v->open && (v->lost_node || v->liveness_ns >= opened_ns) &&
         static_cast<double>(SteadyNowNs() - start) < limit_ns) {
    waited = true;
    std::this_thread::sleep_for(std::chrono::milliseconds(kVerdictPollMs));
    // The last answer counts, not the latest death of all of them: a real
    // death stays in every later answer, a withdrawn one must not.
    const int rc = SyncTagDurable(tag, &v->lost_node, &v->liveness_ns,
                                  &v->dropped, &v->open);
    if (rc != 0) return rc;
  }
  if (waited) {
    HLOG(kInfo, "clio-fs: fsync of tag {}.{} waited {} ms for nodes that "
         "answer again ({})", tag.major_, tag.minor_,
         static_cast<double>(SteadyNowNs() - start) / 1e6,
         v->lost_node || v->liveness_ns >= opened_ns ? "a node was lost"
                                                     : "none was lost");
  }
  return 0;
}

int Client::SyncTagWindow(const clio::cte::core::TagId &tag,
                          bool *peer_lost) {
  if (peer_lost != nullptr) *peer_lost = false;
  if (FsyncDeferred() || tag.IsNull()) return 0;
  clio::run::u64 opened_ns = 0;
  const bool unsynced = UnsyncedTake(tag, &opened_ns);
  SyncVerdict v;
  int rc = SyncTagDurable(tag, &v.lost_node, &v.liveness_ns, &v.dropped,
                          &v.open);
  if (rc == -ENOSPC && unsynced) UnsyncedPutBack(tag, opened_ns);
  if (rc != 0) return rc;
  if (unsynced && v.lost_node) {
    // The sync met a node that is down, but not WHEN it went down: a node
    // that died before this window opened held none of its bytes (#1494:
    // a write after the home died, then fsync, reported EIO). The lost-node
    // code comes back once the cluster has declared the node dead, which
    // records when it was last heard from; sync again (it now routes around
    // the node) and judge the window by that time below.
    rc = SyncPastLostNode(tag, &v);
  }
  if (rc == 0 && unsynced) rc = AwaitVerdicts(tag, opened_ns, &v);
  if (rc == -ENOSPC && unsynced) UnsyncedPutBack(tag, opened_ns);
  if (rc != 0) return rc;
  const bool lost_node = v.lost_node;
  const clio::run::u64 liveness_ns = v.liveness_ns;
  // Whatever the window says: these bytes were acknowledged and are gone.
  const bool newly_dropped = DropsTake(tag, v.dropped);
  // The live containers synced. A container whose node is down answers with
  // the lost-node code; once the cluster declares the node dead the sync
  // routes around it and succeeds. Either way, bytes written since the last
  // fsync that the node held are gone (#1133): fail if the node was last
  // heard from after the window opened, or is still down unaccounted for.
  const bool moved = liveness_ns >= opened_ns;
  if (unsynced && (lost_node || moved)) {
    const clio::run::u64 now = SteadyNowNs();
    HLOG(kError, "clio-fs: fsync of tag {}.{}: a node {} while the file had "
         "unsynced writes; they may be lost, reporting EIO (window opened "
         "{} ms ago, the node last heard {} ms ago)", tag.major_, tag.minor_,
         lost_node ? "is down" : "died", (now - opened_ns) / 1000000,
         liveness_ns == 0 ? -1.0
                          : static_cast<double>(now - liveness_ns) / 1e6);
    if (peer_lost != nullptr) *peer_lost = true;
    return -EIO;
  }
  if (newly_dropped) {
    HLOG(kError, "clio-fs: fsync of tag {}.{}: a write buffered by a node that "
         "was cut off was dropped for a newer one; reporting EIO (#1592)",
         tag.major_, tag.minor_);
    if (peer_lost != nullptr) *peer_lost = true;
    return -EIO;
  }
  if (lost_node) {
    HLOG(kWarning, "clio-fs: fsync of tag {}.{}: a container's node is down; "
         "the file had no unsynced writes", tag.major_, tag.minor_);
  }
  return 0;
}

int Client::HandOverTag(const clio::cte::core::TagId &tag) {
  SyncVerdict v;
  const int rc = SyncTagDurable(tag, &v.lost_node, &v.liveness_ns, &v.dropped,
                                &v.open, clio::cte::core::kSyncHandOver);
  if (rc != 0) return rc;
  if (DropsTake(tag, v.dropped)) {
    HLOG(kError, "clio-fs: fsync of tag {}.{}: a write buffered by a node that "
         "was cut off was dropped for a newer one; reporting EIO (#1592)",
         tag.major_, tag.minor_);
    return -EIO;
  }
  return 0;
}

int Client::SyncDurable(const clio::cte::core::TagId &tag,
                        const std::string &dir, bool *peer_lost) {
  // The size first. If its home dies before the record is stored, the
  // successor answers from an older record; the sync of the data after it
  // then finds a node that died since the write and reports that.
  if (!FsyncDeferred()) {
    const int src = SyncFileSize(tag);
    if (src != 0) {
      // The data is synced all the same: the node that kept the size from
      // being stored may have taken unsynced bytes with it, and a loss found
      // only by the next fsync would be reported as a second one.
      const int drc = SyncTagWindow(tag, peer_lost);
      if (drc != 0) return drc;
      if (peer_lost != nullptr) *peer_lost = true;  // not lost: tried again
      return src;
    }
    TestFsyncGap();
  }
  // The directory goes first, and only down to the cores: the file's sync
  // below ends in a commit of everything each core has, whichever tag it
  // names, so one commit makes both durable. A second one for the directory
  // cost as many drive flushes again (#1821).
  const auto parent = TagOfPath(dir, /*want_dir=*/true);
  const int dir_rc = tag.IsNull() ? 0 : HandOverTag(parent);
  int rc = SyncTagWindow(tag, peer_lost);
  if (rc != 0) return rc;
  if (FsyncDeferred()) return 0;
  // No SyncMeta broadcast (it was SyncTag of each container's system tag).
  // What it covered is already durable here:
  // - the id reservation is a tag xattr: its WAL record reaches the kernel
  //   before any id it covers is minted (EnsureIdReserve), and the SyncTag
  //   broadcasts above and below fdatasync every core container's WAL
  //   shards (core Runtime::SyncTag -> SyncLogs), the system tag's included;
  // - directory blocks are durable delta frames before a change is acked
  //   (ba1e2ce4a), inode records are xattrs replicated before the ack;
  // - the orphan list is written by a drain tick that SyncMeta never forced;
  //   it only bounds storage leaked by a crash.
  // Without a file tag nothing was committed above.
  return tag.IsNull() ? SyncTagWindow(parent, peer_lost) : dir_rc;
}

int Client::SyncMetaDurable() {
  if (FsyncDeferred()) return 0;
  auto t = AsyncSyncMeta();
  t.Wait();
  const clio::run::u32 rc = t->GetReturnCode();
  if (rc != 0 && !clio::cte::core::IsNodeLostRc(rc)) {
    HLOG(kError, "fsync of the filesystem namespace failed (rc {})", rc);
    return -EIO;
  }
  return 0;
}


int Client::FtruncateFd(int fd, FsOff length) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  // The truncate orders after our writes; emptying needs none of them.
  const int held = FlushHeld(of.tag);
  if (held != 0 && length != 0) {
    errno = held;
    return -1;
  }
  auto t = AsyncTruncate(of.path, static_cast<clio::run::u64>(length),
                         of.tag.IsNull() ? 0 : PackTag(of.tag));
  t.Wait();
  NoteInode(of.tag);
  if (t->GetReturnCode() != 0) {
    // The open file was deleted. Not ENOENT: a kernel mount empties the file
    // of an open(O_TRUNC) after opening it, and only a stale file makes the
    // kernel look the name up again and create it (#1323).
    errno = t->GetReturnCode() == ENOENT ? kFsFileGoneErrno
                                         : TaskErrno(t->GetReturnCode());
    return -1;
  }
  if (length == 0 && !of.tag.IsNull()) {
    // Emptied: nothing is left to have lost.
    TakeWriteFailure(of.tag);
    LossForget(of.tag);
  } else {
    UnsyncedNote(of.tag);  // the new size is unsynced
  }
  return 0;
}

int Client::TruncatePath(const std::string &raw_path, FsOff length) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  FlushAllHeld();  // it may name a file with held writes
  ChangeNote note(this, StripClioPrefix(raw_path), /*names=*/false);
  auto t = AsyncTruncate(StripClioPrefix(raw_path),
                         static_cast<clio::run::u64>(length));
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  return 0;
}

int Client::RemovePath(const std::string &raw_path) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  ChangeNote note(this, StripClioPrefix(raw_path), /*names=*/true);
  const clio::run::u64 daemon = note.LeaseDaemon();
  auto t = AsyncUnlink(StripClioPrefix(raw_path), daemon,
                       daemon != 0 ? kMaxDaemonLeaseMs : 0);
  t.Wait();
  if (t->GetReturnCode() == 0) note.SetGrants(t->grants_.str());
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  return 0;
}

int Client::RenamePath(const std::string &raw_src, const std::string &raw_dst) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  if (FsNameTooLong(raw_dst)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  ChangeNote note_src(this, StripClioPrefix(raw_src), /*names=*/true);
  ChangeNote note_dst(this, StripClioPrefix(raw_dst), /*names=*/true);
  auto t = AsyncRename(StripClioPrefix(raw_src), StripClioPrefix(raw_dst));
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  return 0;
}

namespace {
/** The last component of a listed path: ReaddirPath returns bare names. */
std::string EntryName(const std::string &e) {
  std::string n = e;
  while (n.size() > 1 && n.back() == '/') n.pop_back();
  const size_t slash = n.find_last_of('/');
  return slash == std::string::npos ? n : n.substr(slash + 1);
}
}  // namespace

int Client::ReaddirPath(const std::string &raw_path,
                        std::vector<std::string> *out) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  auto t = AsyncReaddir(StripClioPrefix(raw_path));
  t.Wait();
  if (t->GetReturnCode() != 0) {
    // A listing that failed (EAGAIN, EIO) is not a missing directory (#1029).
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  out->clear();
  out->reserve(t->entries_.size());
  for (const auto &e : t->entries_) {
    std::string n = EntryName(e.str());
    if (!n.empty() && n != "." && n != "..") out->emplace_back(std::move(n));
  }
  return 0;
}

int Client::ReaddirPlusPath(const std::string &raw_path,
                            std::vector<clio::cte::fs::FsDirEntry> *out) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  const std::string path = StripClioPrefix(raw_path);
  auto t = AsyncReaddir(path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  const std::string dir =
      (!path.empty() && path.back() == '/') ? path : path + "/";
  out->clear();
  out->reserve(t->entries_.size());
  for (size_t i = 0; i < t->entries_.size(); ++i) {
    clio::cte::fs::FsDirEntry e;
    e.name = EntryName(t->entries_[i].str());
    if (e.name.empty() || e.name == "." || e.name == "..") continue;
    // The same inode number StatPathInfo reports for the entry.
    const clio::run::u64 ino = i < t->inos_.size() ? t->inos_[i] : 0;
    e.ino = ino != 0 ? ino : SyntheticInode(dir + e.name);
    const clio::run::u32 type = i < t->types_.size() ? t->types_[i] : 0;
    e.mode = type == kFsTypeDir       ? clio::cte::fs::kFsModeDir
             : type == kFsTypeSymlink ? clio::cte::fs::kFsModeLnk
             : type == kFsTypeFile    ? clio::cte::fs::kFsModeReg
                                      : 0;
    out->push_back(std::move(e));
  }
  return 0;
}

#define NS_TASK_ERRNO(rc) TaskErrno(rc)
#define NS_STAT_FAST_PATH
#define NS_FAST_PATH(call)
// ---- Filesystem namespace operations (#1518) -----------------------------

namespace {

/** 0, or -1 with errno from a task's return code. */
template <typename FutureT>
int WaitNsTask(FutureT &t) {
  t.Wait();
  const clio::run::u32 rc = t->GetReturnCode();
  if (rc == 0) return 0;
  errno = NS_TASK_ERRNO(rc);
  return -1;
}

}  // namespace

int Client::StatPathInfo(const std::string &raw_path,
                         clio::cte::fs::FsStat *out) {
  const clio::run::u64 before = held_ != nullptr ? held_->Flushes() : 0;
  const int rc = StatPathOnce(raw_path, out);
  if (rc != 0 || held_ == nullptr || (out->st_mode & 0170000u) != clio::cte::fs::kFsModeReg) {
    return rc;
  }
  // Writes this process held when the size was asked for: ask again.
  if (held_->FlushInode(out->st_ino) || held_->Flushes() != before) {
    return StatPathOnce(raw_path, out);
  }
  return 0;
}

int Client::StatPathOnce(const std::string &raw_path,
                         clio::cte::fs::FsStat *out) {
  *out = clio::cte::fs::FsStat();
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  const std::string path = StripClioPrefix(raw_path);
  if (FsNameTooLong(path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  NS_STAT_FAST_PATH
  StatItem item;
  if (stat_cache_ != nullptr) {
    const int rc = stat_cache_->Stat(path, &item);
    if (rc >= 0) {
      *out = item.st;
      errno = rc;
      return rc == 0 ? 0 : -1;
    }
  }
  auto t = AsyncGetattr(path);
  if (WaitNsTask(t) != 0) return -1;
  if (t->exists_ == 0) {
    errno = ENOENT;
    return -1;
  }
  FillItem(*t, &item);
  if (item.id == 0) item.st.st_ino = SyntheticInode(path);
  *out = item.st;
  return 0;
}

int Client::StatTag(const clio::cte::core::TagId &tag,
                    clio::cte::fs::FsStat *out) {
  FlushHeld(tag);
  StatItem item;
  int rc = 0;
  if (stat_cache_ != nullptr) {
    rc = stat_cache_->StatId(FsPack(tag), /*is_dir=*/false, &item);
  } else {
    auto t = AsyncGetattr(FsIdStatPath(FsPack(tag)));
    t.Wait();
    rc = TaskErrno(t->GetReturnCode());
    if (rc == 0 && t->exists_ == 0) rc = ENOENT;
    if (rc == 0) FillItem(*t, &item);
  }
  *out = item.st;
  if (rc == 0) return 0;
  errno = rc == ENOENT ? kFsFileGoneErrno : rc;
  return -1;
}

void Client::FillItem(const NodeAttr &a, StatItem *out) {
  out->id = a.ino;
  out->is_dir = a.is_dir;
  out->is_symlink = a.is_symlink;
  out->has_xattr = a.has_xattr;
  const clio::run::u32 type = a.is_symlink ? clio::cte::fs::kFsModeLnk
                              : a.is_dir   ? clio::cte::fs::kFsModeDir
                                           : clio::cte::fs::kFsModeReg;
  const clio::run::u32 perm = a.is_symlink ? 0777u : a.is_dir ? 0755u : 0644u;
  clio::cte::fs::FsStat &st = out->st;
  st.st_dev = kClioStDev;
  st.st_ino = a.ino;
  st.st_mode = type | (a.mode != 0xFFFFFFFFu ? a.mode & 07777u : perm);
  st.st_nlink = a.nlink != 0 ? a.nlink : (a.is_dir ? 2 : 1);
  st.st_uid = a.uid != 0xFFFFFFFFu ? a.uid : CTP_SYSTEM_INFO->uid_;
  st.st_gid = a.gid != 0xFFFFFFFFu ? a.gid : CTP_SYSTEM_INFO->gid_;
  st.st_size = static_cast<int64_t>(a.size);
  st.st_blksize = kCfsBlkSize;
  st.st_blocks = static_cast<int64_t>((a.size + 511) / 512);
  st.st_atime_ns = static_cast<int64_t>(a.atime);
  st.st_mtime_ns = static_cast<int64_t>(a.mtime);
  st.st_ctime_ns = static_cast<int64_t>(a.ctime);
}

void Client::FillItem(const GetattrTask &t, StatItem *out) {
  NodeAttr a;
  a.is_dir = t.is_dir_ != 0;
  a.is_symlink = t.is_symlink_ != 0;
  a.has_xattr = t.has_xattr_ != 0;
  a.ino = t.ino_;
  a.size = t.size_;
  a.atime = t.atime_;
  a.mtime = t.mtime_;
  a.ctime = t.ctime_;
  a.uid = t.uid_;
  a.gid = t.gid_;
  a.mode = t.mode_;
  a.nlink = t.nlink_;
  FillItem(a, out);
}

int Client::ErrnoOf(clio::run::u32 rc) { return TaskErrno(rc); }

void Client::MountStarted(clio::cte::fs::DropPagesFn drop_pages) {
  if (!EnsureInit() || stat_cache_ != nullptr) return;
  stat_cache_ = std::make_shared<StatCache>(
      this, [this](clio::run::u64 id) { return KeepSize(id); },
      std::move(drop_pages), [this] { return OpenFileIds(); });
  held_ = std::make_shared<WriteBuffer>(
      [this](clio::run::u64 id, clio::run::u64 handle, clio::run::u64 off,
             const char *buf, size_t count) {
        return WriteHeld(id, handle, off, buf, count);
      },
      [](clio::run::u64 id, int err) { NoteLostWrites(FsUnpack(id), err); });
}

void Client::MountStopped() {
  FlushAllHeld();
  if (stat_cache_ != nullptr) stat_cache_->Stop();
}

std::vector<clio::run::u64> Client::OpenFileIds() {
  std::vector<clio::run::u64> ids;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    for (const auto &kv : fds_) {
      if (!kv.second.tag.IsNull()) ids.push_back(kv.second.DataTag());
    }
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

bool Client::KeepSize(clio::run::u64 id) {
  if (HasUnpublished(id) || (held_ != nullptr && held_->Has(id))) return false;
  std::lock_guard<std::mutex> g(fd_mu_);
  return std::none_of(fds_.begin(), fds_.end(), [id](const auto &kv) {
    return kv.second.written && kv.second.DataTag() == id;
  });
}

Client::ChangeNote::ChangeNote(Client *c, std::string path, bool names)
    : c_(c), path_(std::move(path)), names_(names) {
  if (c_->stat_cache_ == nullptr) return;
  const StatCache::Begun b = c_->stat_cache_->Begin();
  begun_own_ = b.own;
  begun_ms_ = b.at_ms;
}

Client::ChangeNote::~ChangeNote() {
  if (c_->stat_cache_ == nullptr) return;
  c_->stat_cache_->OwnPath({begun_own_, begun_ms_}, path_, names_, new_,
                           grants_, file_.id != 0 ? &file_ : nullptr);
}

clio::run::u64 Client::ChangeNote::LeaseDaemon() const {
  return c_->stat_cache_ != nullptr ? c_->stat_cache_->DaemonId() : 0;
}

void Client::ChangeNote::SetGrants(const std::string &grants) {
  if (!DecodeLeaseGrants(grants, &grants_)) grants_ = LeaseGrants();
}

void Client::ChangeNote::SetFile(const OpenTask &t) {
  if (t.has_attr_ == 0) return;  // not a regular file
  SetGrants(t.grants_.str());
  NodeAttr a;
  a.has_xattr = grants_.file_has_xattr_ != 0;
  a.ino = t.ino_;
  a.size = t.size_;
  a.atime = t.atime_;
  a.mtime = t.mtime_;
  a.ctime = t.ctime_;
  a.uid = t.uid_;
  a.gid = t.gid_;
  a.mode = t.attr_mode_;
  a.nlink = t.nlink_;
  FillItem(a, &file_);
}

void Client::NoteWrite(int fd, const OpenFile &of) {
  if (stat_cache_ == nullptr || of.written || of.tag.IsNull()) return;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it != fds_.end()) it->second.written = true;
  }
  stat_cache_->OwnWrite(FsPack(of.tag));
}

void Client::NoteInode(const clio::cte::core::TagId &tag) {
  if (stat_cache_ != nullptr && !tag.IsNull()) {
    stat_cache_->OwnInode(FsPack(tag));
  }
}

int Client::MkdirPath(const std::string &path, uint32_t mode) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  if (FsNameTooLong(path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  ChangeNote note(this, path, /*names=*/true);
  NS_FAST_PATH(FsMkdir(path, mode))
  auto t = AsyncMkdir(path);
  if (WaitNsTask(t) != 0) return -1;
  // The task creates with the default mode; apply the caller's.
  if ((mode & 07777u) != 0755u) {
    auto c = AsyncChmod(path, mode & 07777u);
    return WaitNsTask(c);
  }
  note.SetNew();  // not after the chmod: that changed an inode not known here
  return 0;
}

int Client::RmdirPath(const std::string &path) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  ChangeNote note(this, path, /*names=*/true);
  NS_FAST_PATH(FsRmdir(path))
  auto t = AsyncRmdir(path);
  return WaitNsTask(t);
}

int Client::SymlinkPath(const std::string &target, const std::string &path) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  if (FsNameTooLong(path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  ChangeNote note(this, path, /*names=*/true);
  NS_FAST_PATH(FsSymlink(target, path))
  auto t = AsyncSymlink(target, path);
  return WaitNsTask(t);
}

int Client::LinkPath(const std::string &target, const std::string &link) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  if (FsNameTooLong(link)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  ChangeNote note_target(this, target, /*names=*/false);
  ChangeNote note_link(this, link, /*names=*/true);
  auto t = AsyncLink(target, link);
  return WaitNsTask(t);
}

int Client::ReadlinkPath(const std::string &path, std::string *target) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  NS_FAST_PATH(FsReadlink(path, target))
  auto t = AsyncReadlink(path);
  if (WaitNsTask(t) != 0) return -1;
  *target = t->target_.str();
  return 0;
}

int Client::ChmodPath(const std::string &path, uint32_t mode) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  FlushAllHeld();  // writes made before this must not touch its times
  ChangeNote note(this, path, /*names=*/false);
  NS_FAST_PATH(FsChmod(path, mode & 07777u))
  auto t = AsyncChmod(path, mode & 07777u);
  return WaitNsTask(t);
}

int Client::UtimensPath(const std::string &path, int64_t atime_ns,
                        int64_t mtime_ns) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  FlushAllHeld();  // writes made before this must not touch its times
  ChangeNote note(this, path, /*names=*/false);
  const bool set_a = atime_ns != clio::cte::fs::kFsTimeOmit;
  const bool set_m = mtime_ns != clio::cte::fs::kFsTimeOmit;
  if (!set_a && !set_m) return 0;
  const clio::run::u64 a = set_a ? static_cast<clio::run::u64>(atime_ns) : 0;
  const clio::run::u64 m = set_m ? static_cast<clio::run::u64>(mtime_ns) : 0;
  NS_FAST_PATH(FsUtimens(path, a, m))
  auto t = AsyncUtimens(path, a, m, (set_a ? 1u : 0u) | (set_m ? 2u : 0u));
  return WaitNsTask(t);
}

#undef NS_TASK_ERRNO
#undef NS_STAT_FAST_PATH
#undef NS_FAST_PATH

int Client::GetxattrPath(const std::string &path, const std::string &name,
                         std::string *value) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  // The kernel asks for security.capability before every buffered write.
  if (stat_cache_ != nullptr) {
    // Read again under a lease when the kept answer ran out, or each write
    // to a file open for longer than a lease would cost a task.
    StatItem item;
    if (stat_cache_->NoXattrs(path) ||
        (stat_cache_->Stat(path, &item) == 0 && !item.has_xattr)) {
      errno = ENODATA;
      return -1;
    }
  }
  auto t = AsyncGetxattr(path, name);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  if (t->found_ != 1) {
    errno = ENODATA;
    return -1;
  }
  *value = t->value_.str();
  return 0;
}

int Client::SetxattrPath(const std::string &path, const std::string &name,
                         const std::string &value, int flags) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  ChangeNote note(this, path, /*names=*/false);
  auto t = AsyncSetxattr(path, name, value, static_cast<clio::run::u32>(flags));
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  return 0;
}

int Client::ListxattrPath(const std::string &path,
                          std::vector<std::string> *names) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  auto t = AsyncListxattr(path);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  names->clear();
  const std::string all = t->names_.str();  // NUL-terminated names
  for (size_t i = 0; i < all.size();) {
    const size_t end = all.find('\0', i);
    const size_t stop = end == std::string::npos ? all.size() : end;
    if (stop > i) names->emplace_back(all.substr(i, stop - i));
    i = stop + 1;
  }
  return 0;
}

int Client::RemovexattrPath(const std::string &path, const std::string &name) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  ChangeNote note(this, path, /*names=*/false);
  auto t = AsyncRemovexattr(path, name);
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  return 0;
}

int Client::SpaceInfo(clio::cte::fs::FsSpace *out) {
  if (!EnsureInit()) {
    errno = EIO;
    return -1;
  }
  auto t = Cte()->AsyncGetCapacity(clio::run::PoolQuery::Broadcast());
  t.Wait();
  if (t->GetReturnCode() != 0) {
    errno = TaskErrno(t->GetReturnCode());
    return -1;
  }
  out->total_bytes = t->total_capacity_;
  out->free_bytes = t->remaining_capacity_;
  return 0;
}

bool Client::PoolShape(clio::run::u32 *self, clio::run::u32 *count) {
  auto *ipc = CLIO_CPU_IPC;
  auto task = ipc->NewTask<MonitorTask>(clio::run::CreateTaskId(), pool_id_,
                                        clio::run::PoolQuery::Local(),
                                        std::string("num_containers"));
  auto fut = ipc->Send(task);
  fut.Wait();
  if (fut->GetReturnCode() != 0 || fut->results_.empty()) return false;
  const auto &answer = *fut->results_.begin();
  *self = answer.first;
  *count = static_cast<clio::run::u32>(
      std::strtoul(answer.second.c_str(), nullptr, 10));
  return *count != 0;
}

clio::cte::fs::FsCacheHints Client::CacheHints() {
  clio::cte::fs::FsCacheHints h;
  // 0: hard links. The mount gives each name its own kernel inode, so an
  // unlink through one name cannot expire attributes cached under another
  // (link count, ctime). For the same reason no writeback cache: with it the
  // kernel trusts the size it tracks per inode, so a file grown through one
  // name keeps its old size, and old end, under the others.
  h.attr_timeout_s = 0.0;
  h.writeback = false;
  h.negative_timeout_s = 0.0;  // a create elsewhere must show up at once
  // How many containers share the namespace. With several, another node may
  // remove or replace a name at any time: the kernel must ask, or an
  // open(O_CREAT) of a name just removed elsewhere fails with ENOENT (#1323).
  // Nor may it keep a file's pages from one open to the next: a node that was
  // down serves its old copy until the changes it missed reach it, and a page
  // read then has the file's current size and mtime, so nothing would ever
  // tell the kernel to read it again (#1801).
  clio::run::u32 self = 0;
  clio::run::u32 count = 0;
  if (PoolShape(&self, &count)) {
    const bool alone = count == 1;
    if (alone) h.entry_timeout_s = 1.0;
    h.keep_pages = alone;
  }
  // With several containers the names are kept in this process instead, under
  // leases (StatCache), and the kernel asks each time.
  return h;
}

clio::cte::fs::FsSsize Client::ReadResidentFd(int fd, void *buf, size_t count,
                                              clio::cte::fs::FsOff offset) {
  if (count == 0 || offset < 0) return -1;
  OpenFile of;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it == fds_.end()) return -1;
    of = it->second;
  }
  if (of.tag.IsNull()) return -1;
  if (held_ != nullptr && held_->Has(PackTag(of.tag))) return -1;
  // Page by page from this node's shm cache segment; any page it does not
  // hold whole refuses the read (no fill, no zeros).
  char *dst = static_cast<char *>(buf);
  clio::run::u64 cur = static_cast<clio::run::u64>(offset);
  size_t done = 0;
  while (done < count) {
    const clio::run::u64 page_off = cur % kFsPageSize;
    const clio::run::u64 len =
        std::min<clio::run::u64>(kFsPageSize - page_off, count - done);
    if (!data_cte_.TryGetCached(of.tag, PageName(cur), page_off, len,
                                dst + done)) {
      return -1;
    }
    done += len;
    cur += len;
  }
  return static_cast<clio::cte::fs::FsSsize>(count);
}

int Client::CloseFd(int fd) {
  OpenFile of;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it == fds_.end()) {
      errno = EBADF;
      return -1;
    }
    of = it->second;
    fds_.erase(it);
  }
  FlushHeld(of.tag);  // a failure is noted, and reported below (CloseLoss)
  auto t = AsyncClose(of.handle);
  t.Wait();
  // A writer's close reports a flush of the file's bytes known to have
  // failed. It does not sync: that is fsync's.
  // One that wrote nothing changed no attribute.
  if (of.written) NoteInode(of.tag);
  int err = TaskErrno(t->GetReturnCode());
  const int lost = CloseLoss(of, &of.loss_seen);
  if (lost != 0) err = lost;
  if (err == 0) return 0;
  errno = err;
  return -1;
}

int Client::CloseLoss(const OpenFile &of, clio::run::u64 *loss_seen) {
  if ((of.flags & O_ACCMODE) == O_RDONLY || of.tag.IsNull()) return 0;
  int owed = 0;
  const clio::run::u32 terr = TakeWriteFailure(of.tag);
  if (terr == clio::cte::core::kDropOwedRc) {
    owed = EHOSTDOWN;  // nothing is lost: only this close says so
  } else if (terr != 0) {
    LossNote(of.tag, terr == clio::cte::core::kDataAwayRc ? EHOSTDOWN
                     : clio::cte::core::PutRcIsNoSpace(terr) ? ENOSPC
                                                             : EIO,
             /*lasting=*/terr != clio::cte::core::kDataAwayRc);
  }
  const int lost = LossTake(of.tag, loss_seen, /*report=*/false);
  return lost != 0 ? lost : owed;
}

int Client::FlushFd(int fd) {
  OpenFile of;
  if (!LookupFd(fd, &of)) return -1;
  const int prc = PublishWrites(of);
  if ((of.flags & O_ACCMODE) == O_RDONLY) return 0;
  // For every other descriptor, too.
  if (prc != 0) LossNote(of.tag, prc, /*lasting=*/false);
  // The descriptor's own loss_seen stays: programs ignore close's result, so
  // an fsync through a duplicate must still report the loss.
  clio::run::u64 seen = of.loss_seen;
  const int lost = CloseLoss(of, &seen);
  if (prc == 0 && lost == 0) return 0;
  errno = prc != 0 ? prc : lost;
  return -1;
}

clio::cte::fs::FsOpenHints Client::OpenHints(int fd, int pid) {
  clio::cte::fs::FsOpenHints h;
  OpenFile of;
  if (!LookupFd(fd, &of) || of.tag.IsNull()) return h;
  h.file_id = of.DataTag();
  h.foreign = of.foreign;
  const bool write = (of.flags & O_ACCMODE) != O_RDONLY;
  if (!write) {
    // Strided records of a shared output gain nothing from the page cache;
    // any other reader keeps it, and shared mmap.
    h.direct_io = of.multi_writer && clio::cte::fs::ProcessSpansNodes(pid);
    return h;
  }
  if (of.multi_writer) {
    // Linux before 6.6 refuses a shared mapping of a file opened past the
    // page cache (ENODEV), and a program that maps one to store into it opens
    // it for both. An append must not go through the cache: the kernel would
    // put it at the end of file it knows, which another node may have moved.
    const bool may_map = (of.flags & O_ACCMODE) == O_RDWR &&
                         (of.flags & O_APPEND) == 0;
    h.direct_io = !may_map || clio::cte::fs::ProcessSpansNodes(pid);
    return h;
  }
  // The ranks on the node that created a shared file open it before any
  // other node does, so its home cannot report a second writing node yet.
  bool others = false;
  {
    std::lock_guard<std::mutex> g(fd_mu_);
    for (const auto &kv : fds_) {
      others = kv.first != fd && kv.second.tag == of.tag &&
               (kv.second.flags & O_ACCMODE) != O_RDONLY;
      if (others) break;
    }
  }
  if (!others) return h;
  const bool spans = clio::cte::fs::ProcessSpansNodes(pid);
  // On one node as well: the kernel lets one write at a time into a file, and
  // through the page cache an unaligned one is three requests (a read of the
  // security attribute, then the data in two pieces), all with the file held.
  h.direct_io = spans || clio::cte::fs::ProcessInParallelJob(pid);
  if (spans) {
    std::lock_guard<std::mutex> g(fd_mu_);
    auto it = fds_.find(fd);
    if (it != fds_.end()) it->second.direct_writes = true;
  }
  return h;
}

}  // namespace clio::cte::hash_fs

// The module's client entry points (#1509): a client process that names
// only a pool loads this library and builds its Client through them.
CLIO_CLIENT_CC(clio::cte::hash_fs::Client)
