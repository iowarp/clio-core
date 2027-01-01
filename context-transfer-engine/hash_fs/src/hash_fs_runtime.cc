/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 *
 * Filesystem chimod method handlers. Paths name entries of a hash-sharded
 * namespace (fs_shard.h, fs_namespace.cc); file data lives in the CTE core as
 * 1 MiB page-blobs ("0","1",...) under the file's id, driven through a core
 * client (`cte_`, bound to next_pool_id_ at Create).
 *
 * Every handler runs on the container its client routed it to -- the owner
 * of the path's parent directory, of a directory, or of an inode -- and
 * reaches any other piece of state through CallShard on that state's owner.
 */
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <clio_ctp/util/config_parse.h>
#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>
#include <clio_runtime/evlat.h>

// MSVC's <fcntl.h> has O_RDONLY/O_WRONLY/O_RDWR but no O_ACCMODE mask.
#ifndef O_ACCMODE
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif

namespace clio::cte::hash_fs {

namespace ev = clio::run::evlat;

namespace {
/**
 * CLIO_EVLAT stamps of one Open task. Open has many exits and only learns at
 * the end whether it created the file, so the stamps are kept here and
 * recorded on scope exit: fs_cr_total (the whole task) and fs_cr_parent (the
 * parent-directory resolve), for an Open that created a file only.
 */
struct OpenEvlat {
  const OpenTask *task_;        ///< the Open being timed
  unsigned long long t0_;       ///< task start (0: CLIO_EVLAT is off)
  unsigned long long p0_ = 0;   ///< parent resolve start
  unsigned long long p1_ = 0;   ///< parent resolve end
  /** @param task the Open task; must outlive this object */
  explicit OpenEvlat(const OpenTask *task) : task_(task), t0_(ev::Now()) {}
  /** Record the stamps if the Open created a file. */
  ~OpenEvlat() {
    if (t0_ == 0 || task_->created_ == 0) return;
    ev::Span(ev::kFsCrTotal, t0_, ev::Now());
    ev::Span(ev::kFsCrParent, p0_, p1_);
  }
  OpenEvlat(const OpenEvlat &) = delete;
  OpenEvlat &operator=(const OpenEvlat &) = delete;
};
/** Resends of a size update whose inode home died in flight, and the wait
 *  between them (us) while the cluster marks the node dead. */
constexpr int kAdvanceRetries = 10;
constexpr double kAdvanceRetryUs = 1000000.0;
/** Poll interval of a fenced size raise waiting out a truncate (us). */
constexpr double kFenceWaitUs = 1000.0;
/**
 * Test hook (#1662): while the file named by CLIO_TEST_PROBE_FAIL_FILE
 * exists, a fenced size raise cannot probe the file's pages. Unset: one
 * cached getenv.
 * @return true if armed
 */
bool ProbeFailArmed() {
  static const std::string path =
      ctp::SystemInfo::Getenv("CLIO_TEST_PROBE_FAIL_FILE");
  return !path.empty() && std::ifstream(path).is_open();
}
/** UTC wallclock nanoseconds (system_clock) — the primary append order key. */
inline clio::run::u64 NowUtcNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}


// ---- extended-attribute (xattr) blob (de)serialization ----
// A file's xattrs are stored as ONE blob under the global xattr tag, named by
// the file's packed id (decimal). Payload = repeated records
// [u32 name_len][name][u32 val_len][val] (values may hold NULs).
inline std::string XattrKey(clio::run::u64 packed) {
  return std::to_string(packed);
}
inline void PutU32(std::string &out, clio::run::u32 v) {
  char b[4];
  std::memcpy(b, &v, 4);  // host is little-endian on all supported targets
  out.append(b, 4);
}
/** The record of an inode without xattrs any more: the start of an empty name,
 *  which DeserializeXattrs (of earlier builds too) reads as none. */
const std::string kNoXattrs(4, '\0');

inline std::string SerializeXattrs(
    const std::vector<std::pair<std::string, std::string>> &xa) {
  std::string out;
  for (const auto &kv : xa) {
    PutU32(out, static_cast<clio::run::u32>(kv.first.size()));
    out.append(kv.first.data(), kv.first.size());
    PutU32(out, static_cast<clio::run::u32>(kv.second.size()));
    out.append(kv.second.data(), kv.second.size());
  }
  return out;
}
inline std::vector<std::pair<std::string, std::string>> DeserializeXattrs(
    const char *data, size_t len) {
  std::vector<std::pair<std::string, std::string>> xa;
  size_t pos = 0;
  while (pos + 4 <= len) {
    clio::run::u32 nlen = 0;
    std::memcpy(&nlen, data + pos, 4);
    pos += 4;
    if (pos + nlen > len) break;
    std::string name(data + pos, nlen);
    pos += nlen;
    if (pos + 4 > len) break;
    clio::run::u32 vlen = 0;
    std::memcpy(&vlen, data + pos, 4);
    pos += 4;
    if (pos + vlen > len) break;
    std::string val(data + pos, vlen);
    pos += vlen;
    xa.emplace_back(std::move(name), std::move(val));
  }
  return xa;
}

/** Random backoff (us) for a two-party operation that lost a race. */
inline double BackoffUs(int attempt) {
  thread_local std::mt19937 rng(std::random_device{}());
  const int cap = std::min(2000, 50 << std::min(attempt, 5));
  return static_cast<double>(std::uniform_int_distribution<int>(20, cap)(rng));
}
}  // namespace

// ===========================================================================
// Lifecycle
// ===========================================================================

clio::run::TaskResume Runtime::AwaitCteReady(bool &ok) {
  CLIO_TASK_BODY_BEGIN
  ok = cte_ready_.load(std::memory_order_acquire);
  if (!ok) {
    const clio::run::u64 t0 = SteadyMs();
    while (!cte_ready_.load(std::memory_order_acquire) &&
           SteadyMs() - t0 < kCteReadyWaitMs) {
      CLIO_CO_AWAIT(clio::run::yield(kCteReadyPollUs));
    }
    ok = cte_ready_.load(std::memory_order_acquire);
    if (!ok) {
      HLOG(kError, "filesystem: metadata I/O before this container's Create "
           "bound its CTE client, and it still is not after {} ms",
           kCteReadyWaitMs);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // The task is NOT a CreateTask, whatever the parameter says. The generated
  // dispatch reinterprets whatever create task the runtime is holding into
  // this ChiMod's instantiation, and what it is actually holding depends on
  // who asked for the pool -- compose builds ComposeTask<PoolConfig>, a direct
  // caller builds its own. All of them ARE a CreatePoolFields, so reads go
  // through that; the config type is named at the call instead of being baked
  // into the object's type. Touching the task through `task` itself would be
  // undefined behaviour, which is what UBSan reports here.
  auto &fields = task.template Cast<clio::run::admin::CreatePoolFields>();
  FilesystemConfig cfg = fields->GetParamsAs<FilesystemConfig>();
  // Caches granted by an earlier incarnation of this container run out by
  // started_ms_ + lease; resync pushes wait at most that long for them.
  started_ms_ = SteadyMs();
  start_token_ = static_cast<clio::run::u64>(
      std::chrono::system_clock::now().time_since_epoch().count());
  // Directory blocks this container is home for live in memory, each
  // persisted as an image plus appended delta frames in its own CTE blob.
  dir_ready_.store(true, std::memory_order_release);
  next_pool_id_ = cfg.next_pool_id_;
  page_score_ = cfg.PageScore();
  read_ahead_pages_ = cfg.read_ahead_pages_ < 0
                          ? DefaultReadAheadPages()
                          : static_cast<clio::run::u64>(cfg.read_ahead_pages_);
  if (page_score_.Enabled()) {
    HLOG(kInfo, "filesystem: file data pages are placed with score {} (the "
         "first {} page(s) of each file keep the default score)",
         page_score_.data_score_, page_score_.head_pages_);
  } else if (cfg.data_score_ != -1.0f) {
    HLOG(kWarning, "filesystem: data_score {} is not in (0, 1]; ignored "
         "(file data keeps the default score)", cfg.data_score_);
  }
  if (next_pool_id_.IsNull()) {
    // clio-fs assumes no pool id: the data chain must be configured.
    HLOG(kError, "clio_cte_hash_fs {}: next_pool_id is required (the "
         "CTE pool its pages are stored through)", fields->new_pool_id_);
    fields->SetReturnCode(1);
    CLIO_CO_RETURN;
  }
  cte_ = clio::cte::core::Client(next_pool_id_);
  meta_separate_ = !cfg.meta_pool_id_.IsNull() &&
                   (cfg.meta_pool_id_.major_ != next_pool_id_.major_ ||
                    cfg.meta_pool_id_.minor_ != next_pool_id_.minor_);
  meta_ = clio::cte::core::Client(meta_separate_ ? cfg.meta_pool_id_
                                                 : next_pool_id_);
  // Persistent or volatile is decided here, once, from the configuration:
  // a fallback must never turn a persistent volume volatile (#1622).
  persistent_volume_ = !cfg.metadata_log_path_.empty() || meta_separate_;
  inode_volatile_only_ = false;
  if (meta_separate_) {
    HLOG(kInfo, "filesystem: directory blocks are stored through pool {} "
         "(below the data chain's caches)", cfg.meta_pool_id_.ToString());
  }
  cte_ready_.store(true, std::memory_order_release);
  // Bind a client to our own pool for self-submitted tasks. Use the
  // assigned pool id from the CreateTask (pool_id_ isn't reliable yet here).
  self_.Init(fields->new_pool_id_);

  // Every file's logical size and deferred appends belong to the stream
  // pool. Deployments compose it before this pool and name it in
  // stream_pool_id; otherwise this filesystem creates its own, at the id
  // one minor above its own (no fixed id), over the same chain.
  stream_pool_id_ = cfg.stream_pool_id_;
  std::string stream_pool_name = clio::cte::stream::kStreamPoolName;
  if (stream_pool_id_.IsNull()) {
    stream_pool_id_ = clio::run::PoolId(fields->new_pool_id_.major_,
                                        fields->new_pool_id_.minor_ + 1);
    stream_pool_name = fields->pool_name_.str() + "_stream";
  }
  cfg.stream_pool_id_ = stream_pool_id_;
  stream_.Init(cfg.stream_pool_id_);
  {
    clio::cte::stream::StreamConfig sc;
    sc.next_pool_id_ = next_pool_id_;
    sc.restore_ = is_restart_;  // else a private pool drops its log (#1698)
    if (!cfg.metadata_log_path_.empty()) {
      sc.log_path_ =
          ctp::ConfigParse::ExpandPath(cfg.metadata_log_path_) + ".stream";
    }
    auto sp = stream_.AsyncCreate(clio::run::PoolQuery::Dynamic(),
                                  stream_pool_name, cfg.stream_pool_id_, sc);
    CLIO_CO_AWAIT(sp);
    if (sp->GetReturnCode() != 0) {
      HLOG(kError, "filesystem: stream pool {} unavailable (rc {}); file "
           "sizes cannot be tracked", cfg.stream_pool_id_,
           sp->GetReturnCode());
    }
    auto *pm = CLIO_POOL_MANAGER;
    // Never the static container: it has no sizes, so each file read through
    // it would look empty (#1832).
    clio::run::ContainerHold h =
        pm->GetLocalContainer(cfg.stream_pool_id_).get();
    if (h && dynamic_cast<clio::cte::stream::Runtime *>(&*h) != nullptr) {
      stream_hold_ = h;
      // Deferred appends are merged into the same page blobs by the stream
      // container: it scores them by the rule this pool was configured with.
      if (page_score_.Enabled()) {
        static_cast<clio::cte::stream::Runtime &>(*h).SetPageScorePolicy(
            page_score_);
      }
    } else {
      HLOG(kError, "filesystem: no local stream container for pool {}",
           cfg.stream_pool_id_);
      fields->return_code_ = EIO;  // every file would read as empty
      CLIO_CO_RETURN;
    }
  }
  {
    // The volume version first, before this container writes anything.
    bool version_ok = true;
    CLIO_CO_AWAIT(LoadLocalSysTags());
    CLIO_CO_AWAIT(CheckVolumeVersion(version_ok));
    if (!version_ok) {
      fields->return_code_ = EPROTO;
      CLIO_CO_RETURN;
    }
  }
  split_entries_ = std::max<clio::run::u32>(cfg.dir_split_entries_, 16);
  dir_log_compact_bytes_ = cfg.dir_log_compact_bytes_;
  case_insensitive_ = cfg.case_insensitive_;
  // Inode records load on demand; only this container's id reservation, its
  // orphan list and the ids of clio-fs's named tags are read up front.
  CLIO_CO_AWAIT(LoadSysRecords());
  if (is_restart_) CLIO_CO_AWAIT(ReconcileRestoredStreams());
  if (volume_ok_.load()) {
    bool flags_ok = true;
    CLIO_CO_AWAIT(FinishStart(flags_ok));
    if (!flags_ok) {
      volume_refused_.store(true);
      volume_ok_.store(false);
      fields->return_code_ = EINVAL;
      CLIO_CO_RETURN;
    }
  } else {
    HLOG(kError, "filesystem: container {} has no record of the volume's "
         "version and could not ask every node that may. It serves what it "
         "has, refuses changes, and tries again every second. Nodes that are "
         "down: {}. Start them", container_id_, DownNodes());
  }
  HLOG(kInfo, "filesystem: container {} over CTE pool {} (namespace hash "
       "sharded across {} containers)", container_id_,
       next_pool_id_.ToString(), NumContainers());
  create_done_.store(true);
  EnsurePurgeDrain();  // also publishes the queued tag names
  fields->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReconcileRestoredStreams() {
  CLIO_TASK_BODY_BEGIN
  if (!stream_hold_) CLIO_CO_RETURN;
  auto &stream = static_cast<clio::cte::stream::Runtime &>(*stream_hold_);
  const std::vector<clio::cte::core::TagId> tags = stream.UnverifiedStreams();
  const auto t0 = std::chrono::steady_clock::now();
  size_t loaded = 0;
  for (const clio::cte::core::TagId &tag : tags) {
    const clio::run::u64 packed = FsPack(tag);
    if (InodeOwner(packed) != container_id_) continue;
    // Loading the inode reconciles its stream with the record (see
    // EnsureInode) and releases it.
    CLIO_CO_AWAIT(EnsureInode(packed));
    ++loaded;
  }
  stream.ReleaseRestored();  // the rest have no record to reconcile with
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
  HLOG(kInfo, "filesystem: reconciled {} of {} restored file sizes in {} ms",
       loaded, tags.size(), ms);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // "next_pool": the pool this filesystem stores page blobs through (the top
  // of the interposition chain). Data-path clients (the FUSE adapter writes
  // pages directly) must target it too, or their bytes bypass replication.
  if (task->query_ == "next_pool") {
    task->results_[container_id_] =
        std::to_string(next_pool_id_.major_) + "." +
        std::to_string(next_pool_id_.minor_);
  } else if (task->query_ == "stream_pool") {
    // The stream pool this filesystem keeps file sizes in (clients that
    // talk to it directly, e.g. fsync's size sync, must use the same one).
    task->results_[container_id_] =
        std::to_string(stream_pool_id_.major_) + "." +
        std::to_string(stream_pool_id_.minor_);
  }
  // "data_score": the score rule for file data pages, for the same clients
  // (they put pages themselves, so they must apply it themselves). Encoded
  // by EncodePageScore; decoded by Client::GetPageScorePolicy.
  if (task->query_ == "data_score") {
    task->results_[container_id_] = EncodePageScore(page_score_);
  }
  // "num_containers": how many containers share the namespace. The FUSE
  // backend lets the kernel keep listings and dirty pages only on one.
  if (task->query_ == "num_containers") {
    task->results_[container_id_] = std::to_string(NumContainers());
  }
  // "tables_made_empty": directories of this container whose table was found
  // on no node and made anew, empty (NoteMadeEmpty). `clio_run monitor --once
  // --query pool_stats://<pool>:broadcast:tables_made_empty` shows it.
  if (task->query_ == "tables_made_empty") {
    task->results_[container_id_] = std::to_string(made_empty_.load());
  }
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

static bool RenewEnabled();

void Runtime::EnsurePurgeDrain() {
  {
    std::lock_guard<std::mutex> g(purge_mu_);
    if (purge_started_) return;
    purge_started_ = true;
  }
  // Periodic (20 ms): drains the data of destroyed inodes off the unlink
  // path. A periodic task never completes, so the future is dropped.
  self_.AsyncShardOp(kShardPurgeDrain, std::string(),
                     clio::run::PoolQuery::Local(), 20000.0);
  // Periodic (1 s): system tags and records not found yet (StepSysTags).
  self_.AsyncShardOp(kShardSysTags, std::string(),
                     clio::run::PoolQuery::Local(), 1000000.0);
  // Periodic (100 ms): the inodes whose names must be probed first.
  self_.AsyncShardOp(kShardPurgeHeld, std::string(),
                     clio::run::PoolQuery::Local(), 100000.0);
  // Periodic (100 ms): membership watch and the home cache's eviction sweep.
  self_.AsyncShardOp(kTableBgImage, std::string(),
                     clio::run::PoolQuery::Local(), 100000.0);
  // Periodic (1 s): write again the directory blocks whose last write failed.
  self_.AsyncShardOp(kTableBgFlush, std::string(),
                     clio::run::PoolQuery::Local(), 1000000.0);
  // Periodic (2 s): renew cached copies before their leases run out, so a
  // copy that is still current keeps being served without a fetch.
  if (NumContainers() > 1 && RenewEnabled()) {
    self_.AsyncShardOp(kShardRenewTick, std::string(),
                       clio::run::PoolQuery::Local(), kRenewPeriodUs);
  }
}


// ===========================================================================
// Shared building blocks
// ===========================================================================

clio::run::TaskResume Runtime::StatRow(clio::run::u64 parent,
                                       const std::string &name,
                                       const InodeRow &e, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  if (e.type_ != kFsTypeDir) {
    CLIO_CO_AWAIT(StatInode(e.id_, resp));
    CLIO_CO_RETURN;
  }
  CLIO_CO_AWAIT(StatDir(e.id_, resp));
  if (resp.rc_ == ENOENT && e.state_ == kRowLive && parent != 0) {
    // The parent's live row is authoritative: a table missing behind it
    // (crash between rmdir's halves) is recreated rather than reported gone.
    // Only the row at its home is: a cached copy (or a resolve racing an
    // rmdir) may still show the row live while the rmdir has dropped the
    // table, and recreating it then lets a create land in a directory that
    // is removed right after. An rmdir marks the row leaving before it
    // seals and drops the table, so a live home row means no rmdir did.
    FsReq probe;
    probe.dir_id_ = parent;
    probe.leaf_ = name;
    probe.id_ = e.id_;
    probe.flags_ = kRmProbe;
    FsResp pr;
    CLIO_CO_AWAIT(TableOp(kTableRemove, probe, pr));
    if (pr.rc_ != 0) {
      resp.rc_ = ENOENT;
      CLIO_CO_RETURN;
    }
    FsReq r;
    r.dir_id_ = e.id_;
    r.flags_ = kCreateRepair;
    FsResp cr;
    CLIO_CO_AWAIT(CallBlockHome(e.id_, 0, kTableCreate, r, cr));
    CLIO_CO_AWAIT(StatDir(e.id_, resp));
    // Not made, and why: the name exists, so this is not "no such file".
    if (resp.rc_ == ENOENT && cr.rc_ != 0) {
      resp.rc_ = cr.rc_;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::UnlinkInode(clio::run::u64 packed,
                                           const std::string &name,
                                           clio::run::u64 *ver,
                                           clio::run::u32 flags,
                                           clio::run::u64 dir,
                                           const std::string &leaf) {
  CLIO_TASK_BODY_BEGIN
  FsReq r;
  r.flags_ = flags;
  r.id_ = packed;
  r.dir_id_ = dir;
  r.leaf_ = leaf;
  r.str_ = name;
  r.a_ = static_cast<clio::run::u64>(static_cast<clio::run::i64>(-1));
  FsResp resp;
  CLIO_CO_AWAIT(CallInodeOwner(kShardInodeNlink, r, resp));
  if (ver != nullptr) {
    CLIO_CO_AWAIT(NameVersionOr(packed, resp, *ver));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Resolve `path` through the local cache into `ent` (its entry), `par` (its
 * parent directory's id) and `erc` (0, ENOENT, ENOTDIR or EIO).
 */
#define CLIO_FS_RESOLVE(pathv, ent, par, erc)                                 \
  InodeRow ent;                                                               \
  clio::run::u64 par = 0;                                                     \
  int erc = 0;                                                                \
  CLIO_CO_AWAIT(ResolvePath((pathv), ent, par, erc))

/**
 * Resolve the directory that will hold `pathv`'s entry into `dent` / `derc`
 * (ENOTDIR when it is not a directory).
 */
#define CLIO_FS_PARENT(pathv, dent, derc)                                     \
  CLIO_FS_RESOLVE(FsParentDir(pathv), dent, dent##_par, derc);                \
  (void)dent##_par;                                                           \
  if (derc == 0 && dent.type_ != kFsTypeDir) derc = ENOTDIR

// ===========================================================================
// Open / close / size
// ===========================================================================

clio::run::TaskResume Runtime::FillChangeLeases(
    clio::run::u64 daemon, clio::run::u32 ms, clio::run::u64 dir,
    std::string leaf, clio::run::u64 file, LeaseGrants &out,
    FsResp &file_attr) {
  CLIO_TASK_BODY_BEGIN
  out = LeaseGrants();
  file_attr = FsResp();
  if (daemon == 0 || dir == 0) CLIO_CO_RETURN;
  GrantChangeLeases(daemon, ms, dir, leaf, file, &out);
  // Read only now: a change applied here after the grant revokes it.
  FsResp dr;
  CLIO_CO_AWAIT(StatDir(dir, dr));
  if (dr.rc_ == 0 && dr.attr_.type_ == kFsTypeDir) {
    const FsAttr &a = dr.attr_;
    out.dir_id_ = dir;
    out.dir_ino_ = InoFromPacked(a.id_);
    out.dir_size_ = a.size_;
    out.dir_atime_ = a.atime_;
    out.dir_mtime_ = a.mtime_;
    out.dir_ctime_ = a.ctime_;
    out.dir_uid_ = a.uid_;
    out.dir_gid_ = a.gid_;
    out.dir_mode_ = a.mode_;
    out.dir_nlink_ = a.nlink_;
    out.dir_has_xattr_ = a.has_xattr_;
  } else {
    out.dir_ms_ = 0;  // the daemon caches nothing of the parent
  }
  if (file != 0) {
    CLIO_CO_AWAIT(StatInode(file, file_attr));
    if (file_attr.rc_ != 0 || file_attr.attr_.id_ == 0) out.attr_ms_ = 0;
    out.file_has_xattr_ = file_attr.attr_.has_xattr_;
  }
  // The name lease lets the daemon answer the name from this change (a
  // positive or negative dentry, no lookup). Only when this container's own
  // lookup -- the one a later open or stat by path is answered from --
  // already agrees: a name another node put in a block homed elsewhere
  // reaches this container's cached copy of the block later.
  if (out.name_ms_ != 0) {
    InodeRow row;
    int lrc = 0;
    CLIO_CO_AWAIT(LookupRow(dir, leaf, row, lrc));
    if (lrc != 0 || row.id_ != file) out.name_ms_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Open(clio::run::shared_ptr<OpenTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 parent = 0;
  CLIO_CO_AWAIT(OpenFile(task, parent));
  if (task->watch_daemon_ != 0 && task->return_code_ == 0 &&
      task->has_attr_ != 0) {
    CLIO_CO_AWAIT(WatchPages(
        task->watch_daemon_,
        clio::cte::fs::ClientOf(task->task_id_.pid_, task->task_id_.node_id_),
        {task->tag_packed_}, task->foreign_));
  }
  // A create (or open) for a daemon holding leases: it keeps the name's,
  // the file's and the parent's leases across its own change, granted after
  // the change's revokes were queued, and the attributes read after that.
  if (task->lease_daemon_ != 0 && parent != 0 && task->return_code_ == 0 &&
      task->handle_ != 0) {
    LeaseGrants g;
    FsResp fa;
    CLIO_CO_AWAIT(FillChangeLeases(task->lease_daemon_, task->lease_ms_,
                                   parent,
                                   FsLeaf(FsNormPath(task->path_.str())),
                                   task->tag_packed_, g, fa));
    if (g.attr_ms_ != 0) FillOpenAttr(fa.attr_, task.get());
    if (task->has_attr_ == 0) g.attr_ms_ = 0;  // not a regular file
    task->grants_ = clio::run::priv::string(CTP_MALLOC, EncodeLeaseGrants(g));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Log an open or create that fails with EIO or with a code of our own, which
 * its caller sees as EIO too: from outside no step can be told from another.
 * @param path what was to be opened or created
 * @param step the step that failed
 * @param at the container that step was sent to
 * @param rc its result; success and other errors of a program are not logged
 */
static void LogCreateEio(const std::string &path, const char *step,
                         clio::run::u32 at, clio::run::u32 rc) {
  constexpr clio::run::u32 kLastErrno = 133;  // EHWPOISON
  if (rc != EIO && rc <= kLastErrno) return;
  HLOG(kWarning, "filesystem: opening or creating {} fails: {} (container {}, "
       "rc {})", path, step, at, rc);
}

clio::run::TaskResume Runtime::OpenFile(clio::run::shared_ptr<OpenTask> &task,
                                        clio::run::u64 &parent) {
  CLIO_TASK_BODY_BEGIN
  parent = 0;
  OpenEvlat ev_open(task.get());
  EnsurePurgeDrain();
  const std::string path = FsNormPath(task->path_.str());
  task->handle_ = 0;
  task->size_ = 0;
  task->created_ = 0;
  task->has_attr_ = 0;
  if (path == "/") {
    task->return_code_ = EISDIR;
    CLIO_CO_RETURN;
  }
  ev_open.p0_ = ev::Now();
  CLIO_FS_PARENT(path, pe, perc);
  ev_open.p1_ = ev::Now();
  if (perc == 0) parent = pe.id_;
  if (perc != 0) {
    LogCreateEio(path, "finding its directory", container_id_,
                 static_cast<clio::run::u32>(perc));
    // handle_ = 0 means ENOENT to the client. A create whose parent is gone
    // says so outright: a caller that forgets to check the handle must not
    // think it created a file in a removed directory.
    task->return_code_ =
        (perc == ENOENT && (task->flags_ & O_CREAT) == 0) ? 0 : perc;
    CLIO_CO_RETURN;
  }
  FsReq r;
  r.dir_id_ = pe.id_;
  r.dir_ = FsParentDir(path);
  r.leaf_ = FsLeaf(path);
  // A write open says who opens it: the inode's home counts write handles
  // per container and reports a file written from several nodes.
  if ((task->flags_ & O_ACCMODE) != O_RDONLY) r.writer_ = container_id_ + 1;
  clio::run::u64 last_id = 0;
  for (int attempt = 0;; ++attempt) {
    FsResp er, opened;
    bool done = false;
    CLIO_CO_AWAIT(OpenName(task.get(), r, er, done, opened));
    if (done) CLIO_CO_RETURN;
    if (opened.handle_ != 0) {
      // The create opened the new file on its inode's owner in the request
      // that stored its record: there is no second stage.
      task->handle_ = opened.handle_;
      task->size_ = opened.attr_.size_;
      task->created_ = er.created_;
      task->multi_writer_ = opened.multi_writer_;
      task->tag_packed_ = er.id_;
      FillOpenAttr(opened.attr_, task.get());
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    // Second stage on the inode's home (where it was created; a rename or
    // link can put its name in a block another node homes).
    FsReq o;
    o.id_ = er.id_;
    o.dir_ = path;  // the name it is opened by (mirror key)
    o.flags_ = er.created_ ? 0u : (task->flags_ & O_TRUNC);
    // Who opens it and whether for writing: the home counts write handles
    // per container and says when another node is writing too.
    o.writer_ = r.writer_;
    FsResp orr;
    // fs_cr_open: the separate open of a file this Open just created.
    const unsigned long long ev_o0 = er.created_ ? ev::Now() : 0;
    CLIO_CO_AWAIT(CallInodeOwner(kShardInodeOpen, o, orr));
    ev::Span(ev::kFsCrOpen, ev_o0, ev::Now());
    LogCreateEio(path, "opening its inode", InodeOwner(o.id_), orr.rc_);
    if (orr.rc_ == ENOENT) {
      // The name led to an inode that is gone. A rename over the name (or
      // an unlink + create) between the two stages did that: the name
      // leads to another inode now -- look again. The same missing inode
      // twice is an entry a crash left behind.
      if (attempt < kNameRaceRetries && er.id_ != last_id) {
        last_id = er.id_;
        continue;
      }
      if ((task->flags_ & O_CREAT) != 0) {
        // The caller sees ENOENT from a create, which no program expects.
        HLOG(kWarning, "filesystem: creating {} finds its name leading to "
             "inode {} (created {}, attempt {}), which container {} does not "
             "have", path, er.id_, er.created_, attempt, InodeOwner(er.id_));
      }
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    task->handle_ = orr.handle_;
    task->size_ = orr.attr_.size_;
    task->created_ = er.created_;
    task->tag_packed_ = er.id_;
    task->multi_writer_ = orr.multi_writer_;
    // The home had the inode in hand to open it: its attributes go back
    // too, so the caller need not stat it there right after.
    if (orr.rc_ == 0) FillOpenAttr(orr.attr_, task.get());
    task->return_code_ = orr.rc_;
    CLIO_CO_RETURN;
  }
  CLIO_TASK_BODY_END
}

/**
 * Whether creates use the one-round-trip create-open-insert (kInsCreateOpen):
 * CLIO_FS_COMBINED_CREATE, default on; 0 restores the two-step create.
 * @return true when enabled
 */
static bool CombinedInsertEnabled() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_FS_COMBINED_CREATE");
    return e == nullptr || *e != '0';
  }();
  return v;
}

/**
 * Whether a combined create caches the new inode on the creating node from
 * the home's reply (RegisterCreatorCopy): CLIO_FS_CREATOR_COPY, default on;
 * 0 makes the first stat after a create fetch it from the home.
 * @return true when enabled
 */
/**
 * Whether cached copies' leases are renewed in the background
 * (kShardRenewTick): CLIO_FS_LEASE_RENEW, default on; 0 lets every copy
 * expire kCacheLeaseMs after its fetch.
 * @return true when enabled
 */
static bool RenewEnabled() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_FS_LEASE_RENEW");
    return e == nullptr || *e != '0';
  }();
  return v;
}

/**
 * Whether a file created and opened on a node gets its inode home on that
 * node's container (CLIO_HASH_FS_LOCAL_INODE_HOME=1; default off). Its
 * writer is usually its creator, so the size raise of every write is
 * answered locally instead of at the home of the directory's block, which
 * every file of the directory shared. The create is the two-step one
 * (record here, then the name at the block's home). Measured on 4 nodes
 * (#1459): ior-easy write +15-30%, mdtest-hard create +12-23%, but
 * mdtest-easy stat -14% and delete -10%; IO500 total unchanged (1.78 vs
 * 1.82), hence opt-in.
 * @return true when enabled
 */
static bool LocalInodeHomeEnabled() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_HASH_FS_LOCAL_INODE_HOME");
    return e != nullptr && *e == '1';
  }();
  return v;
}

static bool CreatorCopyEnabled() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_FS_CREATOR_COPY");
    return e == nullptr || *e != '0';
  }();
  return v;
}

clio::run::TaskResume Runtime::CreateEntry(FsReq r, clio::run::u32 type,
                                           clio::run::u32 mode,
                                           const std::string &symlink,
                                           clio::run::u32 flags, FsResp &er,
                                           FsResp *opened) {
  CLIO_TASK_BODY_BEGIN
  // 4096 ids are skipped at first, twice as many each time.
  constexpr int kIdAttempts = 16;
  for (int attempt = 0; attempt < kIdAttempts; ++attempt) {
    clio::run::u64 tried = 0;
    CLIO_CO_AWAIT(
        CreateEntryOnce(r, type, mode, symlink, flags, er, opened, tried));
    if (er.rc_ != static_cast<clio::run::u32>(kFsIdTaken)) CLIO_CO_RETURN;
    // A client's own id is the client's to change.
    if (r.id_ != 0 || !SkipTakenIds(tried, attempt)) break;
  }
  HLOG(kError, "filesystem: no free id found for {}: not created",
       FsJoin(r.dir_, r.leaf_));
  er = FsResp();
  er.rc_ = EIO;
  if (opened != nullptr) *opened = FsResp();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CreateEntryOnce(
    FsReq r, clio::run::u32 type, clio::run::u32 mode,
    const std::string &symlink, clio::run::u32 flags, FsResp &er,
    FsResp *opened, clio::run::u64 &tried) {
  CLIO_TASK_BODY_BEGIN
  er = FsResp();
  if (opened != nullptr) *opened = FsResp();
  // CLIO_EVLAT fs_cr_mint / fs_cr_inode / fs_cr_row: file creates only.
  const bool ev_file = type == kFsTypeFile;
  const bool minted_here = r.id_ == 0;
  const std::string path = FsJoin(r.dir_, r.leaf_);
  // One round trip to the block's home creates, opens and names the file
  // (kInsCreateOpen); off when the inode is homed here instead.
  bool combine = opened != nullptr && minted_here && type == kFsTypeFile &&
                 NumContainers() > 1 && CombinedInsertEnabled();
  clio::cte::core::TagId id;
  if (r.id_ != 0) {
    // Client-minted (sieve create): its home must name a container.
    if (FsIdHome(r.id_) >= NumContainers()) {
      er.rc_ = EINVAL;
      CLIO_CO_RETURN;
    }
    id = FsUnpack(r.id_);
  } else {
    // A file opened by its creator lives with its name: minted for the home
    // of the block the name goes in, so one request to that home creates the
    // inode, opens it and inserts the name (kInsCreateOpen).
    clio::run::u32 mint_home = FsInodeHomeFor(path, NumContainers());
    if (combine) {
      std::shared_ptr<TableBlockSlot> slot;
      int wrc = 0;
      CLIO_CO_AWAIT(WalkToBlock(r.dir_id_, KeyOf(r.leaf_), slot, wrc));
      if (wrc == 0 && slot != nullptr) {
        clio::run::u32 k = 0;
        {
          std::lock_guard<std::mutex> g(ns_mu_);
          k = slot->blk_.index_;
        }
        mint_home = BlockHome(r.dir_id_, k);
      }
      if (LocalInodeHomeEnabled() && mint_home != container_id_) {
        mint_home = container_id_;  // homed with its writer (see above)
        combine = false;
      }
    }
    int mrc = 0;
    const unsigned long long ev_m0 = ev_file ? ev::Now() : 0;
    CLIO_CO_AWAIT(MintIdReady(mint_home, id, mrc));
    ev::Span(ev::kFsCrMint, ev_m0, ev::Now());
    if (mrc != 0) {
      LogCreateEio(path, "no id", container_id_,
                   static_cast<clio::run::u32>(mrc));
      er.rc_ = static_cast<clio::run::u32>(mrc);
      CLIO_CO_RETURN;
    }
  }
  Inode ino;
  ino.tag_id_ = id;
  ino.type_ = type;
  ino.mode_ = mode;
  ino.symlink_ = symlink;
  if (minted_here) ino.birth_ = clio::cte::core::GetWallTimeNs();
  r.birth_ = ino.birth_;
  tried = FsPack(id);
  bool maybe_named = false;  // by a combined create whose home was lost
  if (type == kFsTypeDir) {
    ino.parent_ = r.dir_id_;
    ino.parent_key_ = KeyOf(r.leaf_);
  }
  if (combine) {
    // One round trip: the name's home creates, opens and inserts. Anything
    // it cannot do as one step comes back kFsNoCombine with nothing stored.
    FsReq ci = r;
    ci.id_ = FsPack(id);
    ci.type_ = type;
    ci.mode_ = mode;
    ci.str_ = symlink;
    ci.flags_ = kInsNewInode | kInsCreateOpen | flags;
    // Cache the new inode here from the reply (its home registers us), so
    // the stats that follow a create are not each a fetch from the home.
    const bool copy = CreatorCopyEnabled() && BeginCreatorCopy(ci.id_);
    if (copy) ci.b_ = static_cast<clio::run::u64>(container_id_) + 1;
    const clio::run::u64 asked_ms = SteadyMs();
    const unsigned long long ev_c0 = ev_file ? ev::Now() : 0;
    CLIO_CO_AWAIT(TableOp(kTableInsert, ci, er));
    ev::Span(ev::kFsCrRow, ev_c0, ev::Now());
    if (er.rc_ != static_cast<clio::run::u32>(kFsNoCombine)) {
      if (er.rc_ == 0 && er.created_ != 0 && er.id_ == ci.id_ &&
          !er.opened_.empty() && DecodeResp(er.opened_, opened)) {
        if (copy) EndCreatorCopy(ci.id_, opened, asked_ms);
        CLIO_CO_RETURN;  // created, opened and named
      }
      if (copy) EndCreatorCopy(ci.id_, nullptr, asked_ms);
      LogCreateEio(path, "create, open and name in one",
                   InodeOwner(ci.id_), er.rc_);
      // Not ours (the name went to another inode) or failed: the home took
      // the inode back already.
      if (opened != nullptr) *opened = FsResp();
      CLIO_CO_RETURN;
    }
    if (copy) EndCreatorCopy(ci.id_, nullptr, asked_ms);
    maybe_named = er.unsure_ != 0;
    er = FsResp();  // fall back to the two-step create, same id
  }
  int crc = 0;
  // The record exists (on its owner and the owner's successor) before the
  // name is published, either way.
  clio::run::u32 opened_at = 0;  // the container holding opened->handle_
  bool stored = false;
  const unsigned long long ev_i0 = ev_file ? ev::Now() : 0;
  if (opened != nullptr && minted_here && type == kFsTypeFile &&
      CombinedCreateOk(FsPack(id))) {
    opened_at = InodeOwner(FsPack(id));
    CLIO_CO_AWAIT(CreateOpenAtOwner(opened_at, FsPack(id), mode, path,
                                    r.birth_, maybe_named, *opened, crc,
                                    stored));
  }
  if (!stored && crc == 0) CLIO_CO_AWAIT(CreateInodeRecord(ino, crc));
  ev::Span(ev::kFsCrInode, ev_i0, ev::Now());
  if (crc != 0) {
    LogCreateEio(path, "storing the inode", InodeOwner(FsPack(id)),
                 static_cast<clio::run::u32>(crc));
    er.rc_ = static_cast<clio::run::u32>(crc);
    CLIO_CO_RETURN;
  }
  r.id_ = FsPack(id);
  r.type_ = type;
  r.mode_ = mode;
  r.str_ = symlink;
  r.flags_ = kInsNewInode | flags;
  const unsigned long long ev_r0 = ev_file ? ev::Now() : 0;
  CLIO_CO_AWAIT(TableOp(kTableInsert, r, er));
  ev::Span(ev::kFsCrRow, ev_r0, ev::Now());
  LogCreateEio(path, "adding the name", InodeOwner(FsPack(id)), er.rc_);
  if (maybe_named) er.unsure_ = 1;
  // A row that may be on disk, or was found there when the insert was sent
  // again, keeps its inode: a leak at worst, never a name without a file.
  const bool named = er.unsure_ != 0 && (er.rc_ != 0 || er.id_ == r.id_);
  if (!named && (er.rc_ != 0 || er.created_ == 0 || er.id_ != r.id_)) {
    // The name went to another inode (or nowhere): ours was never published.
    if (stored) {
      CLIO_CO_AWAIT(DiscardAtOwner(opened_at, id, opened->handle_));
      *opened = FsResp();  // closed: the caller must not use or close it
    } else {
      CLIO_CO_AWAIT(DiscardInodeRecord(id));
    }
  } else if (stored && er.rc_ != 0) {
    // In doubt: the inode stays for its name, but the caller gets an error
    // and no handle, so nobody would close this one.
    CLIO_CO_AWAIT(DiscardAtOwner(opened_at, id, opened->handle_, true));
    *opened = FsResp();
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CreateOpenAtOwner(clio::run::u32 owner,
                                                 clio::run::u64 packed,
                                                 clio::run::u32 mode,
                                                 const std::string &path,
                                                 clio::run::u64 birth,
                                                 bool maybe_named,
                                                 FsResp &opened, int &rc,
                                                 bool &stored) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  stored = false;
  FsReq c;
  c.id_ = packed;
  c.mode_ = mode;
  c.dir_ = path;
  c.birth_ = birth;
  CLIO_CO_AWAIT(CallShard(owner, kShardInodeCreate, c, opened));
  if (opened.rc_ == 0 && opened.handle_ != 0) {
    stored = true;
    CLIO_CO_RETURN;
  }
  if (opened.rc_ == static_cast<clio::run::u32>(kFsRedirect)) {
    // It does not own the id in its view and stored nothing: store the
    // record from here, as before (rc stays 0).
    opened = FsResp();
    CLIO_CO_RETURN;
  }
  rc = opened.rc_ != 0 ? static_cast<int>(opened.rc_) : EIO;
  if (opened.handle_ != 0) {
    // Stored and opened, but the request failed after that (its closing
    // flush): take both back rather than leave a handle nobody holds.
    CLIO_CO_AWAIT(DiscardAtOwner(owner, FsUnpack(packed), opened.handle_,
                                 maybe_named));
  }
  opened = FsResp();
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DiscardAtOwner(clio::run::u32 owner,
                                              clio::cte::core::TagId id,
                                              clio::run::u64 handle,
                                              bool keep_record) {
  CLIO_TASK_BODY_BEGIN
  FsReq d;
  d.id_ = FsPack(id);
  d.a_ = handle;
  if (keep_record) d.flags_ = kDiscardKeepRecord;
  FsResp dr;
  CLIO_CO_AWAIT(CallShard(owner, kShardInodeDiscard, d, dr));
  if (dr.rc_ != 0 && !keep_record) {
    // Unreachable: its handle went with it. Best effort on the record
    // (and its mirror) from here, as for a record this container stored.
    CLIO_CO_AWAIT(DiscardInodeRecord(id));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::OpenName(OpenTask *task, const FsReq &name,
                                        FsResp &er, bool &done,
                                        FsResp &opened) {
  CLIO_TASK_BODY_BEGIN
  done = false;
  opened = FsResp();
  FsReq r = name;
  if (task->flags_ & O_CREAT) {
    // Without O_EXCL the common case is an existing file: look first, and
    // create only when the name is free. Of several racing creators (any
    // node) exactly one publishes the name (created_=1), which is what
    // O_EXCL keys off; the others get the winner's entry (CreateEntry).
    bool exists = false;
    if ((task->flags_ & O_EXCL) == 0) {
      InodeRow e;
      int lrc = 0;
      const unsigned long long ev_l0 = ev::Now();
      CLIO_CO_AWAIT(LookupRow(r.dir_id_, r.leaf_, e, lrc));
      if (lrc == 0) {
        exists = true;
        er.id_ = e.id_;
        er.type_ = e.type_;
      } else if (lrc != ENOENT) {
        er.rc_ = static_cast<clio::run::u32>(lrc);
        LogCreateEio(FsJoin(r.dir_, r.leaf_), "looking for the name",
                     container_id_, er.rc_);
      } else {
        // fs_cr_lookup: the name is free, so a create follows.
        ev::Span(ev::kFsCrLookup, ev_l0, ev::Now());
      }
    }
    if (!exists && er.rc_ == 0) {
      CLIO_CO_AWAIT(CreateEntry(r, kFsTypeFile, task->mode_ & 07777u, "",
                                (task->flags_ & O_EXCL) ? kInsExcl : 0u, er,
                                &opened));
    }
  } else {
    InodeRow e;
    int lrc = 0;
    CLIO_CO_AWAIT(LookupRow(r.dir_id_, r.leaf_, e, lrc));
    if (lrc == ENOENT) {  // handle_ = 0: ENOENT to the client
      task->return_code_ = 0;
      done = true;
      CLIO_CO_RETURN;
    }
    er.rc_ = static_cast<clio::run::u32>(lrc);
    er.id_ = e.id_;
    er.type_ = e.type_;
  }
  if (er.rc_ != 0) {
    task->return_code_ = er.rc_;
    done = true;
  } else if (er.type_ == kFsTypeDir) {
    task->return_code_ = EISDIR;
    done = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::StreamCovers(const InodeState &fi, clio::run::u64 end,
                           clio::run::u64 *size) {
  if (!stream_hold_) return false;
  auto &stream = static_cast<clio::cte::stream::Runtime &>(*stream_hold_);
  return stream.SizeCovers(fi.tag_id_, end, size);
}

clio::run::u64 Runtime::FileSize(const InodeState &fi) {
  if (fi.type_ == kFsTypeDir) return 0;
  if (fi.type_ == kFsTypeSymlink) return fi.symlink_.size();
  if (!stream_hold_) return 0;
  // This container is the inode's home and therefore its stream's home: the
  // size is read from the co-located stream container, no task, no network.
  auto &stream = static_cast<clio::cte::stream::Runtime &>(*stream_hold_);
  clio::run::u64 size = 0;
  stream.LocalSize(fi.tag_id_, &size);
  return size;
}

clio::run::TaskResume Runtime::FileSizeOp(clio::cte::core::TagId tag,
                                          clio::cte::stream::StreamSizeOp op,
                                          clio::run::u64 value,
                                          clio::run::u64 *old_size,
                                          clio::run::u64 *new_size,
                                          clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  if (op == clio::cte::stream::StreamSizeOp::kMax && stream_hold_) {
    // A write's size: this container is the stream's home, so apply it in
    // the co-located stream container directly instead of queueing a task
    // behind the data path's own (#1518).
    auto &stream = static_cast<clio::cte::stream::Runtime &>(*stream_hold_);
    clio::run::u64 before = 0, after = 0;
    if (stream.LocalSizeMax(tag, value, &before, &after)) {
      *rc = 0;
      if (old_size != nullptr) *old_size = before;
      if (new_size != nullptr) *new_size = after;
      CLIO_CO_RETURN;
    }
  }
  auto f = stream_.AsyncSizeOp(tag, container_id_, op, value);
  CLIO_CO_AWAIT(f);
  *rc = f->GetReturnCode();
  if (old_size != nullptr) *old_size = f->old_size_;
  if (new_size != nullptr) *new_size = f->new_size_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncMeta(
    clio::run::shared_ptr<SyncMetaTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Inode records and directory blocks live in CTE blobs; fsync/fsyncdir
  // make them durable with SyncTag on the tags involved. This container
  // syncs its own system records: LocalSysTag's keys, which are only in the
  // CTE's log, and the orphan list, a blob of the named tag. One sync does
  // for both: whatever the tag, the core syncs its whole log (SyncLogs), and
  // the named tag, when known, adds the devices its blobs are on.
  task->return_code_ = 0;
  clio::cte::core::TagId sys = SysTagId(&sys_tag_id_);
  if (sys.IsNull()) sys = LocalSysTag();
  {
    auto st = cte_.AsyncSyncTag(sys, clio::run::PoolQuery::Local());
    CLIO_CO_AWAIT(st);
    if (st->GetReturnCode() != 0) task->return_code_ = 5;  // EIO
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteDataLocked(InodeState *fi, const clio::run::TaskId &by) {
  fi->mark_.Init(mark_floor_.load());
  fi->mark_.Note(clio::cte::fs::ClientOf(by.pid_, by.node_id_),
                 clio::cte::core::GetWallTimeNs());
  CheckPageWatch(FsPack(fi->tag_id_), fi->mark_);
}

void Runtime::StampSizePush(const AdvanceSizeTask &task, InodeState *fi) {
  if (task.reserve_ != 0 || task.mtime_ns_ != 0 ||
      task.old_size_ < task.size_) {
    NoteDataLocked(fi, task.task_id_);
  }
  if (task.reserve_ == 0 && task.mtime_ns_ != 0) {
    // A write the client made before an explicit utimens (cp -p, rsync -t,
    // tar): its push lands after close, which is after the utimens, and
    // stamping the write's time would undo the times the caller set.
    if (task.mtime_ns_ <= fi->mtime_set_ns_) return;
    // The write's own time: the push lands after close, and the client has
    // already reported that time to stat callers. Never backwards: a batched
    // create can land after the write and stamp its own (later) time.
    const clio::run::u64 t = std::max(fi->mtime_, task.mtime_ns_);
    fi->mtime_ = t;
    fi->ctime_ = std::max(fi->ctime_, t);
    return;
  }
  // No write time: a reservation, or a client that does not track one.
  // Only a push that grew the file is a change; a repeated push is not.
  if (task.reserve_ != 0 || task.old_size_ < task.size_) {
    const clio::run::u64 now = clio::cte::core::GetWallTimeNs();
    fi->mtime_ = LaterStamp(fi->mtime_, now);
    fi->ctime_ = LaterStamp(fi->ctime_, now);
  }
}

namespace {

/** Size-advance totals at the home, logged every CLIO_HASH_FS_STATS_S s. */
struct AdvStats {
  std::atomic<clio::run::u64> n{0};        ///< size raises handled here
  std::atomic<clio::run::u64> home_us{0};  ///< their time at the home
  std::atomic<clio::run::u64> pushes{0};   ///< raises that pushed the size
  std::atomic<clio::run::u64> push_us{0};  ///< time in those pushes
  std::atomic<clio::run::u64> last_ms{0};  ///< last log
};
AdvStats g_astats;

/** Steady-clock microseconds. */
clio::run::u64 AdvNowUs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/**
 * Record one size raise at the home and log the totals when due.
 * @param container this container's id
 * @param home_us the raise's time at the home
 * @param push_us time spent pushing (0: no push)
 * @param pushed whether it pushed
 */
void NoteAdvance(clio::run::u32 container, clio::run::u64 home_us,
                 clio::run::u64 push_us, bool pushed) {
  static const clio::run::u64 period_ms = [] {
    const char *e = std::getenv("CLIO_HASH_FS_STATS_S");
    return e != nullptr ? std::strtoull(e, nullptr, 10) * 1000ULL : 0ULL;
  }();
  if (period_ms == 0) return;
  g_astats.n.fetch_add(1);
  g_astats.home_us.fetch_add(home_us);
  if (pushed) {
    g_astats.pushes.fetch_add(1);
    g_astats.push_us.fetch_add(push_us);
  }
  const clio::run::u64 now = AdvNowUs() / 1000;
  clio::run::u64 last = g_astats.last_ms.load();
  if (now - last < period_ms ||
      !g_astats.last_ms.compare_exchange_strong(last, now)) {
    return;
  }
  const clio::run::u64 n = g_astats.n.exchange(0);
  const clio::run::u64 p = g_astats.pushes.exchange(0);
  HLOG(kWarning, "hash_fs size stats c{}: raises={} avg_home_us={} pushes={} "
       "avg_push_us={}", container, n, n ? g_astats.home_us.exchange(0) / n : 0,
       p, p ? g_astats.push_us.exchange(0) / p : 0);
}

/**
 * Say why a file's size could not be raised or synced: the program's write or
 * close sees only EIO.
 * @param t the size update
 * @param step what failed
 * @param at the container it failed on
 * @param rc its result
 */
static void LogAdvanceFailure(const AdvanceSizeTask &t, const char *step,
                              clio::run::u32 at, clio::run::u32 rc) {
  HLOG_EVERY_N(kWarning, 32, "filesystem: size update of inode {} to {} (kind "
               "{}) fails {} (container {}, rc {})", t.tag_packed_, t.size_,
               t.reserve_, step, at, rc);
}

}  // namespace

clio::run::TaskResume Runtime::ForwardAdvanceSize(
    clio::run::shared_ptr<AdvanceSizeTask> &task, bool &at_home) {
  CLIO_TASK_BODY_BEGIN
  at_home = false;
  // Clients send it here (Local); it runs on the inode's live home. When
  // that home dies with the forward in flight (before the cluster declares
  // it dead, so InodeOwner still named it), re-resolve and send again: to
  // the restarted home, or its successor once the home is declared dead.
  // A size advance (max) is idempotent. An append reservation adds: if the
  // lost home had applied it, the resend reserves a second range and the
  // first stays a run of zeros -- bytes no write was ever acknowledged for,
  // which a crash may leave as zeros anyway. Failing it instead made the
  // writer's append fail EIO long after the home was back (#1464).
  for (int attempt = 0;; ++attempt) {
    const clio::run::u32 owner = InodeOwner(task->tag_packed_);
    if (owner == container_id_) {
      at_home = true;
      CLIO_CO_RETURN;
    }
    // fs_sz_total: the forward to the inode's home, send -> reply.
    const unsigned long long ev_t0 = ev::Now();
    auto f = self_.AsyncAdvanceSizeAt(
        clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(owner)),
        task->tag_packed_, task->size_, task->reserve_, task->mtime_ns_,
        container_id_, task->fence_gen_);
    CLIO_CO_AWAIT(f);
    ev::Span(ev::kFsSzTotal, ev_t0, ev::Now());
    task->old_size_ = f->old_size_;
    task->shrink_gen_ = f->shrink_gen_;
    task->return_code_ = f->GetReturnCode();
    if (f->GetReturnCode() == 0 && !f->self_push_.str().empty()) {
      // This container's copy takes the new size before the write is
      // acked, as a push from the home would have delivered it (#1452).
      FsReq pr;
      pr.id_ = task->tag_packed_;
      pr.str_ = f->self_push_.str();
      ApplyInodePush(pr);
    }
    if (attempt >= kAdvanceRetries ||
        !clio::cte::core::IsNodeLostRc(task->GetReturnCode())) {
      if (task->GetReturnCode() != 0) {
        LogAdvanceFailure(*task, "at its home", owner, task->GetReturnCode());
      }
      CLIO_CO_RETURN;
    }
    HLOG(kWarning, "filesystem: the home of inode {} was lost with a size "
         "{} in flight; resending (attempt {})", task->tag_packed_,
         task->reserve_ == AdvanceSizeTask::kSync ? "sync"
         : task->reserve_                         ? "reservation"
                                                  : "update",
         attempt + 1);
    CLIO_CO_AWAIT(clio::run::yield(kAdvanceRetryUs));
  }
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::StoreDeferredRecord(clio::run::u64 packed,
                                                   int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  clio::run::u64 since = 0;
  clio::cte::core::TagId tag;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = inodes_.find(packed);
    if (it == inodes_.end()) CLIO_CO_RETURN;  // the caller looks why
    InodeState &fi = *it->second;
    tag = fi.tag_id_;
    if (fi.dirty_) {
      fi.dirty_ = false;
      LogInode(fi);
    }
    // Everything pending on this inode counts, not only what was marked
    // just now: another fsync's store under way is waited for, not repeated.
    auto sit = inode_dirty_seq_.find(packed);
    if (sit != inode_dirty_seq_.end()) since = sit->second;
  }
  if (since != 0) {
    CLIO_CO_AWAIT(FlushInodes(&rc, since - 1, packed));
  }
  if (rc == 0) {
    clio::run::u32 src = 0;
    CLIO_CO_AWAIT(FileSizeOp(tag, clio::cte::stream::StreamSizeOp::kSync, 0,
                             nullptr, nullptr, &src));
    if (src != 0) rc = EIO;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::MakeShrinkGenBase() {
  // Random, so a writer's generation from before a restart never matches a
  // new one; the top bit keeps it nonzero, and the counter added to it
  // never reaches kNoSizeFence.
  std::random_device rd;
  const clio::run::u64 r =
      (static_cast<clio::run::u64>(rd()) << 32) ^ static_cast<clio::run::u64>(rd());
  return (r & 0x3fffffffffffffffull) | 0x4000000000000000ull;
}

clio::run::u64 Runtime::NextShrinkGen() {
  return shrink_gen_base_ +
         shrink_gen_ctr_.fetch_add(1, std::memory_order_relaxed) + 1;
}

bool Runtime::NextIsShmCache() {
  int v = next_is_shm_cache_.load(std::memory_order_acquire);
  if (v < 0) {
    auto *pm = CLIO_POOL_MANAGER;
    const clio::run::PoolInfo *info = pm->GetPoolInfo(next_pool_id_);
    v = info != nullptr &&
                info->chimod_name_.find("shm_cache_writethru") !=
                    std::string::npos
            ? 1
            : 0;
    next_is_shm_cache_.store(v, std::memory_order_release);
  }
  return v == 1;
}

clio::run::TaskResume Runtime::LandBufferedEverywhere(
    clio::cte::core::TagId tag, std::vector<clio::run::u32> nodes, int *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  if (!nodes.empty() && NextIsShmCache()) {
    namespace core = clio::cte::core;
    auto *ipc = CLIO_IPC;
    const clio::run::u32 n =
        std::max<clio::run::u32>(1, core::PoolContainers(next_pool_id_));
    std::vector<clio::run::Future<core::SyncTagTask>> futs;
    std::vector<clio::run::u32> sent;
    for (clio::run::u32 c : nodes) {
      // A dead node's buffered writes died with it: nothing to land.
      if (c >= n || (n > 1 && !core::ContainerNodeAlive(next_pool_id_, c))) {
        continue;
      }
      auto t = ipc->NewTask<core::SyncTagTask>(
          clio::run::CreateTaskId(), next_pool_id_,
          clio::run::PoolQuery::DirectId(static_cast<clio::run::ContainerId>(c)),
          tag);
      t->sync_flags_ |= core::kSyncLandOnly;
      futs.push_back(ipc->Send(t));
      sent.push_back(c);
    }
    for (size_t i = 0; i < futs.size(); ++i) {
      CLIO_CO_AWAIT(futs[i]);
      const clio::run::u32 frc = futs[i]->GetReturnCode();
      if (frc == 0) continue;
      // Lost with its node: its buffered writes are gone too. Still alive:
      // a page written before the truncate may land after the cut.
      if (core::IsNodeLostRc(frc) ||
          !core::ContainerNodeAlive(next_pool_id_, sent[i])) {
        continue;
      }
      HLOG(kWarning, "hash_fs: truncate of tag {}.{}: node container {} "
           "could not land its buffered writes (rc={}); the truncate fails",
           tag.major_, tag.minor_, sent[i], frc);
      *rc = EIO;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::InodeIsGone(clio::run::u64 packed) {
  return IsDying(packed) ||
         (FindInode(packed) == nullptr && InodeOwner(packed) == container_id_);
}

clio::run::TaskResume Runtime::SyncInodeSize(
    clio::run::shared_ptr<AdvanceSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 packed = task->tag_packed_;
  for (int attempt = 0; attempt <= kAdvanceRetries; ++attempt) {
    bool at_home = false;
    CLIO_CO_AWAIT(ForwardAdvanceSize(task, at_home));
    if (!at_home) CLIO_CO_RETURN;  // answered by the serving container
    int rc = 0;
    std::shared_ptr<InodeState> held;  // until its record is stored
    CLIO_CO_AWAIT(EnsureInode(packed, &rc, /*change=*/false, &held));
    const bool loaded = held != nullptr;
    if (rc == 0 && !loaded && InodeIsGone(packed)) {
      task->return_code_ = 0;  // removed: there is nothing to keep
      CLIO_CO_RETURN;
    }
    if (rc == 0 && loaded) {
      CLIO_CO_AWAIT(StoreDeferredRecord(packed, rc));
    }
    if (InodeOwner(packed) == container_id_ && (rc != 0 || loaded)) {
      task->return_code_ = static_cast<clio::run::u32>(rc);
      CLIO_CO_RETURN;
    }
    HLOG(kWarning, "filesystem: inode {} is served elsewhere since its fsync "
         "began; asking there (attempt {})", packed, attempt + 1);
    CLIO_CO_AWAIT(clio::run::yield(kAdvanceRetryUs));
  }
  task->return_code_ = EIO;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SurvivingEnd(clio::cte::core::TagId tag,
                                            clio::run::u64 floor,
                                            clio::run::u64 end,
                                            clio::run::u64 *out, int *rc) {
  CLIO_TASK_BODY_BEGIN
  *out = floor;
  *rc = 0;
  // Top down, a batch of pages at a time: the first page holding data is
  // the end (a post-truncate append usually finds it in the first batch).
  constexpr clio::run::u64 kBatch = 16;
  constexpr clio::run::u64 kMaxPages = 1ull << 16;  // 64 GiB of pages
  const clio::run::u64 lo = floor / kFsPageSize;
  clio::run::u64 hi = end == 0 ? 0 : (end - 1) / kFsPageSize;
  if (hi - lo >= kMaxPages) {
    HLOG(kWarning, "hash_fs: fenced raise of tag {}.{} to {} searches only "
         "the {} pages above {}", tag.major_, tag.minor_, end, kMaxPages,
         floor);
  }
  const clio::run::u64 stop = hi - lo >= kMaxPages ? hi - kMaxPages + 1 : lo;
  bool found = false;
  while (!found) {
    std::vector<clio::run::u64> pages;
    std::vector<clio::run::Future<clio::cte::core::GetBlobSizeTask>> futs;
    for (clio::run::u64 pg = hi; pages.size() < kBatch; --pg) {
      const std::string name = std::to_string(pg);
      pages.push_back(pg);
      futs.push_back(cte_.AsyncGetBlobSize(tag, name, PageQuery(tag, name)));
      if (pg == stop) break;
    }
    for (size_t i = 0; i < futs.size(); ++i) {
      CLIO_CO_AWAIT(futs[i]);
      if (found || *rc != 0) continue;  // decided: only drain the batch
      // The page's owner died with the probe in flight: ask its stand-in,
      // as ReadPages does.
      for (int attempt = 0;
           attempt < kPageReadRetries &&
           clio::cte::core::IsNodeLostRc(futs[i]->GetReturnCode());
           ++attempt) {
        CLIO_CO_AWAIT(clio::run::yield(kPageReadRetryUs));
        const std::string name = std::to_string(pages[i]);
        futs[i] = cte_.AsyncGetBlobSize(tag, name, PageQuery(tag, name));
        CLIO_CO_AWAIT(futs[i]);
      }
      const clio::run::u32 prc =
          ProbeFailArmed() ? EIO : futs[i]->GetReturnCode();
      if (clio::cte::core::IsBlobAbsentRc(prc)) continue;  // a hole
      if (prc != 0) {
        // Unknown is not absent: capping here would drop written bytes.
        HLOG(kWarning, "hash_fs: page {} of tag {}.{} could not be probed "
             "for a fenced raise (rc={})", pages[i], tag.major_, tag.minor_,
             prc);
        *rc = EIO;
        continue;
      }
      const clio::run::u64 base = pages[i] * kFsPageSize;
      const clio::run::u64 e = base + futs[i]->size_;
      // floor's own page holds the kept bytes (a shrink cut it back to
      // them): only a blob reaching past them was written after it.
      const clio::run::u64 need = pages[i] == lo ? floor : base;
      if (futs[i]->size_ != 0 && e > need) {
        *out = std::min(std::max(e, floor), end);
        found = true;
      }
    }
    if (*rc != 0 || pages.back() == stop) break;
    hi = pages.back() - 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FenceAdvance(
    clio::run::shared_ptr<AdvanceSizeTask> &task,
    std::shared_ptr<InodeState> fi, int *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  // A raise must not slip between a truncate's generation bump and its cut:
  // pages it reports could still be cut after it raised the size.
  clio::run::u64 gen = 0;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(meta_mu_);
      if (!fi->truncating_) {
        ++fi->advancing_;  // a truncate now waits for this raise
        gen = fi->shrink_gen_;
        break;
      }
    }
    CLIO_CO_AWAIT(clio::run::yield(kFenceWaitUs));
  }
  task->shrink_gen_ = gen;
  if (gen == 0 || gen == task->fence_gen_) CLIO_CO_RETURN;
  const clio::run::u64 cur = FileSize(*fi);
  if (task->size_ <= cur) CLIO_CO_RETURN;
  clio::run::u64 surv = cur;
  CLIO_CO_AWAIT(SurvivingEnd(fi->tag_id_, cur, task->size_, &surv, rc));
  if (*rc != 0) CLIO_CO_RETURN;
  if (surv < task->size_) {
    HLOG(kInfo, "hash_fs: inode {} raise to {} fenced at {} (home size {}, "
         "writer generation {}, truncate generation {})", task->tag_packed_,
         task->size_, surv, cur, task->fence_gen_, gen);
    task->size_ = surv;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AdvanceSize(
    clio::run::shared_ptr<AdvanceSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->reserve_ == AdvanceSizeTask::kSync) {
    CLIO_CO_AWAIT(SyncInodeSize(task));
    CLIO_CO_RETURN;
  }
  {
    bool at_home = false;
    CLIO_CO_AWAIT(ForwardAdvanceSize(task, at_home));
    if (!at_home) CLIO_CO_RETURN;
    CLIO_CO_AWAIT(EnsureInode(task->tag_packed_));
    if (InodeOwner(task->tag_packed_) != container_id_) {
      // The home came back while the inode was loading (#1683).
      CLIO_CO_AWAIT(ForwardAdvanceSize(task, at_home));
      if (!at_home) CLIO_CO_RETURN;
    }
  }
  // fs_sz_home: everything this container does as the inode's home.
  ev::ScopedSpan ev_home(ev::kFsSzHome);
  const clio::run::u64 adv_t0 = AdvNowUs();
  int load_err = 0;
  std::shared_ptr<InodeState> fi;
  CLIO_CO_AWAIT(
      EnsureInode(task->tag_packed_, &load_err, /*change=*/true, &fi));
  if (load_err != 0) {
    // A copy of an earlier outage may still be here: a change of it would
    // store its old attributes as the newest record.
    LogAdvanceFailure(*task, "loading the inode", container_id_, load_err);
    task->return_code_ = load_err;
    CLIO_CO_RETURN;
  }
  // Only a record this update dirties can fail it (see FlushInodes).
  const clio::run::u64 since = DirtySeq();
  if (fi == nullptr) {
    task->return_code_ = ENOENT;
    CLIO_CO_RETURN;
  }
  // Truncate fence (#1662). Held to the end of the raise (AdvanceMark).
  struct AdvanceMark {
    Runtime *rt;
    std::shared_ptr<InodeState> fi;
    bool on = false;
    ~AdvanceMark() {
      if (!on) return;
      std::lock_guard<std::mutex> g(rt->meta_mu_);
      --fi->advancing_;
    }
  };
  AdvanceMark amark{this, fi};
  if (task->reserve_ == 0 && task->fence_gen_ != kNoSizeFence) {
    int frc = 0;
    CLIO_CO_AWAIT(FenceAdvance(task, fi, &frc));
    amark.on = true;
    if (frc != 0) {
      task->return_code_ = static_cast<clio::run::u32>(frc);
      CLIO_CO_RETURN;
    }
  }
  std::shared_ptr<InodeState> size_hold;
  CLIO_CO_AWAIT(HoldSize(fi, &size_hold));
  // A size push means the file was WRITTEN (the adapter only sends one for a
  // handle that wrote): it is the file's new mtime. The size itself lives in
  // the file's stream (durable in the stream log once this returns). A raise
  // the stream already covers is a no-op there: skip the stream task (an
  // mtime-only stamp, or a write inside the size another writer set).
  if (task->reserve_ != 0 ||
      !StreamCovers(*fi, task->size_, &task->old_size_)) {
    clio::run::u32 rc = 0;
    const unsigned long long ev_s0 = ev::Now();
    CLIO_CO_AWAIT(FileSizeOp(fi->tag_id_,
                             task->reserve_ != 0
                                 ? clio::cte::stream::StreamSizeOp::kReserve
                                 : clio::cte::stream::StreamSizeOp::kMax,
                             task->size_, &task->old_size_, nullptr, &rc));
    ev::Span(ev::kFsSzStream, ev_s0, ev::Now());
    if (rc != 0) {
      LogAdvanceFailure(*task, "in its stream", container_id_, rc);
      task->return_code_ = EIO;
      CLIO_CO_RETURN;
    }
  }
  bool push = true;       // store the record and push it
  bool push_only = false; // push the attributes, store the record later
  FsAttr after;           // what this container's own daemons may not know yet
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    StampSizePush(*task, fi.get());
    InodeAttrLocked(*fi, &after);
    // A stand-in stores the record at once: its stream log stays here when
    // the home returns, which takes the size from the record.
    const bool stand_in = InodeHome(task->tag_packed_) != container_id_;
    if (task->reserve_ == 0 && !fi->holders_unknown_ && !stand_in) {
      // A size raise: durable in the stream already, so the record (mtime)
      // is stored at close or by the next flush. The copies only need the
      // new size before the ack, and only if one may report less (#1452).
      fi->dirty_ = true;
      push = false;
      push_only = NeedSizePushLocked(*fi, task->size_);
    } else {
      LogInode(*fi);
    }
  }
  size_hold.reset();
  // A push tells them as well; without one nothing else would.
  if (!push && !push_only) BumpInodeStat(task->tag_packed_, after);
  int ferr = 0;
  const clio::run::u64 adv_t1 = AdvNowUs();
  if (push_only) {
    std::string self_push;
    CLIO_CO_AWAIT(PushInodeAttrs(task->tag_packed_, task->from_, &self_push));
    if (!self_push.empty()) {
      task->self_push_ = clio::run::priv::string(CTP_MALLOC, self_push);
    }
  }
  if (task->reserve_ == 0) {
    const clio::run::u64 adv_t2 = AdvNowUs();
    NoteAdvance(container_id_, adv_t2 - adv_t0, adv_t2 - adv_t1, push_only);
  }
  if (push) {
    // The record carries the new size/mtime.
    const unsigned long long ev_f0 = ev::Now();
    CLIO_CO_AWAIT(FlushInodes(&ferr, since));
    ev::Span(ev::kFsSzFlush, ev_f0, ev::Now());
    if (ferr != 0) {
      LogAdvanceFailure(*task, "storing the record", container_id_, ferr);
    }
  }
  task->return_code_ = static_cast<clio::run::u32>(ferr);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MultiCreate(
    clio::run::shared_ptr<MultiCreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Batched file creation (sieve create): each entry adopts its
  // client-minted id on the home of its name's block. Per-entry failures
  // don't stop the batch; the first is reported.
  task->num_ok_ = 0;
  task->first_rc_ = 0;
  std::string failed;  // (index, errno) pairs, see MultiCreateTask::failed_
  std::string packed = task->packed_.str();
  std::vector<MultiCreateEnt> ents;
  if (!DecodeMultiCreate(packed.data(), packed.size(), &ents)) {
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }
  for (clio::run::u32 idx = 0; idx < ents.size(); ++idx) {
    const MultiCreateEnt &e = ents[idx];
    const std::string path = FsNormPath(e.path_);
    CLIO_FS_PARENT(path, pe, perc);
    FsResp er;
    if (perc == 0) {
      FsReq r;
      r.dir_id_ = pe.id_;
      r.dir_ = FsParentDir(path);
      r.leaf_ = FsLeaf(path);
      r.id_ = e.tag_packed_;
      CLIO_CO_AWAIT(CreateEntry(r, kFsTypeFile, e.mode_ & 07777u, "",
                                kInsExcl, er));
    } else {
      er.rc_ = static_cast<clio::run::u32>(perc);
    }
    if (er.rc_ != 0) {
      if (task->first_rc_ == 0) task->first_rc_ = er.rc_;
      FsEnc enc(&failed);
      enc.U32(idx);
      enc.U32(er.rc_);
      continue;
    }
    if (auto fi = FindInode(e.tag_packed_)) {
      std::lock_guard<std::mutex> g(meta_mu_);
      // Not once a rename or link stamped it (its row is visible before
      // this): that ctime is a name version, which must only grow (#1519).
      if (e.ctime_ns_ != 0 && !fi->name_stamped_) {
        // The client's creation time, not this batch's arrival: stat
        // already reported it, and git compares it exactly.
        fi->atime_ = fi->mtime_ = fi->ctime_ = e.ctime_ns_;
        LogInode(*fi);
      }
    }
    task->num_ok_++;
  }
  task->failed_ = clio::run::priv::string(CTP_MALLOC, failed);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Close(clio::run::shared_ptr<CloseTask> &task) {
  CLIO_TASK_BODY_BEGIN
  EnsurePurgeDrain();
  // Only a record this close dirties can fail it (see FlushInodes).
  const clio::run::u64 since = DirtySeq();
  // Phase timing for slow closes (#1149: Closes held for minutes on one
  // node while its workers sat idle).
  const clio::run::u64 t_start = SteadyMs();
  clio::run::u64 t_size = 0;
  std::shared_ptr<InodeState> fi;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    auto it = handles_.find(task->handle_);
    if (it != handles_.end()) {
      fi = it->second;
      handles_.erase(it);
      ReleaseWriteHandleLocked(task->handle_, *fi);
    }
  }
  if (fi == nullptr) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  // Sieve-written files advance their logical size at close: the handle's
  // InodeState tracks the file across renames.
  clio::run::u32 size_rc = 0;
  std::shared_ptr<InodeState> size_hold;
  if (task->advance_size_ != 0) {
    CLIO_CO_AWAIT(HoldSize(fi, &size_hold));
    CLIO_CO_AWAIT(FileSizeOp(fi->tag_id_, clio::cte::stream::StreamSizeOp::kMax,
                             task->advance_size_, nullptr, nullptr, &size_rc));
  }
  t_size = SteadyMs();
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    if (fi->open_count_ > 0) fi->open_count_--;
    if (task->advance_size_ != 0) fi->dirty_ = true;
    if (fi->orphan_ && fi->open_count_ == 0) {
      DropInodeLocked(fi, /*size_trusted=*/true);
    } else if (fi->dirty_) {
      fi->dirty_ = false;
      LogInode(*fi);
      }
  }
  size_hold.reset();
  int ferr = 0;
  CLIO_CO_AWAIT(FlushInodes(&ferr, since));
  {
    const clio::run::u64 t_end = SteadyMs();
    if (t_end - t_start >= kSlowCloseMs) {
      HLOG(kWarning, "filesystem: Close of inode {} took {} ms (size update "
           "{} ms, inode flush {} ms, rc {})", FsPack(fi->tag_id_),
           t_end - t_start, t_size - t_start, t_end - t_size, ferr);
    }
  }
  if (ferr == 0 && size_rc != 0) ferr = EIO;
  task->return_code_ = static_cast<clio::run::u32>(ferr);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Look up the InodeState for a handle (nullptr if unknown). Brief lock only.
// The critical section is one hash lookup; sharding or a shared_mutex here
// measured neutral-to-worse (see git history of this file).
#define CLIO_FS_LOOKUP(fi, handle)                       \
  std::shared_ptr<InodeState> fi;                          \
  do {                                                   \
    std::lock_guard<std::mutex> g(meta_mu_);             \
    auto it = handles_.find(handle);                     \
    if (it != handles_.end()) fi = it->second;           \
  } while (0)

clio::run::PoolQuery Runtime::PageQuery(const clio::cte::core::TagId &tag,
                                        const std::string &page) {
  const clio::run::u32 n =
      clio::cte::core::PoolContainers(clio::cte::core::kCtePoolId);
  if (n <= 1) return clio::run::PoolQuery::Local();
  const clio::run::u32 owner = clio::cte::core::BlobHash(tag, page) % n;
  return clio::run::PoolQuery::DirectId(static_cast<clio::run::ContainerId>(
      clio::cte::core::FailoverContainer(clio::cte::core::kCtePoolId, owner)));
}

namespace {

/**
 * Log why a read of a deleted page fails with EIO and not "file is gone".
 * @param tag the file's tag
 * @param why what is not known
 * @param code the return code or size that goes with it
 */
void LogPageGoneUnknown(const clio::cte::core::TagId &tag, const char *why,
                        clio::run::u32 code) {
  HLOG(kWarning, "hash_fs: read of a deleted page of file {}.{} fails with "
       "EIO: {} ({})", tag.major_, tag.minor_, why, code);
}

}  // namespace

clio::run::TaskResume Runtime::CheckPageGone(clio::cte::core::TagId tag,
                                             clio::run::PoolQuery owner,
                                             clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = EIO;
  auto m = cte_.AsyncTagGetXattr(tag, clio::cte::core::kTagGoneKey, owner);
  CLIO_CO_AWAIT(m);
  if (m->GetReturnCode() != 0) {
    LogPageGoneUnknown(tag, "its owner did not say what the mark is",
                       m->GetReturnCode());
    CLIO_CO_RETURN;
  }
  const std::string mark = m->found_ ? m->value_.str() : std::string();
  FsDec dec(mark.data(), mark.size());
  clio::run::u64 birth = 0;
  if (!dec.U64(&birth)) {  // removed meanwhile, or unreadable
    LogPageGoneUnknown(tag, "no readable mark, bytes found",
                       static_cast<clio::run::u32>(mark.size()));
    CLIO_CO_RETURN;
  }
  const clio::run::u64 packed = FsPack(tag);
  std::string rec;
  bool found = false;
  int lrc = 0;
  CLIO_CO_AWAIT(RecLoadAt(packed,
                          clio::run::PoolQuery::DirectId(
                              static_cast<clio::run::ContainerId>(
                                  InodeOwner(packed))),
                          &rec, &found, lrc));
  if (lrc != 0) {
    LogPageGoneUnknown(tag, "the inode record did not load",
                       static_cast<clio::run::u32>(lrc));
    CLIO_CO_RETURN;
  }
  Inode ino;
  clio::run::u64 size = 0;
  clio::run::u32 writer = kNoRecWriter;
  if (found && !DecodeInodeRecord(rec, &ino, &size, &writer, nullptr)) {
    LogPageGoneUnknown(tag, "the inode record is unreadable, bytes",
                       static_cast<clio::run::u32>(rec.size()));
    CLIO_CO_RETURN;
  }
  *rc = found && ino.birth_ != birth ? 0 : kFileGoneErrno;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::RefusesFor(clio::run::u32 owner, int note) {
  auto *ipc = CLIO_IPC;
  if (note < 0) {
    if (refusing_n_.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> g(refusing_mu_);
    refusing_.erase(owner);
    refusing_n_.store(refusing_.size(), std::memory_order_release);
    return false;
  }
  if (cut_off_.Get(pool_id_)) return true;  // no stand-in will be asked
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::u64 node = pm->GetContainerNodeId(pool_id_, owner);
  // Held dead here: its stand-in may be about to answer.
  if (!ipc->IsAlive(node) || ipc->ComingBack(node)) return false;
  const clio::run::u64 states = ipc->NodeStatesVersion();
  std::lock_guard<std::mutex> g(refusing_mu_);
  if (note > 0) {
    refusing_[owner] = states;
    refusing_n_.store(refusing_.size(), std::memory_order_release);
    return true;
  }
  auto it = refusing_.find(owner);
  return it != refusing_.end() && it->second == states;
}

void Runtime::ReadAhead(clio::cte::core::TagId tag, clio::run::u64 offset,
                        clio::run::u64 want, clio::run::u64 size) {
  if (read_ahead_pages_ == 0 || size == 0) return;
  clio::run::u64 from = 0;
  const clio::run::u64 n =
      read_runs_.Take(FsPack(tag), want, offset / kFsPageSize,
                      (size - 1) / kFsPageSize, read_ahead_pages_, &from);
  static char scratch[64];  // the hint's one byte: nobody reads it
  auto *ipc = CLIO_IPC;
  for (clio::run::u64 p = from; p < from + n; ++p) {
    const std::string name = PageName(p * kFsPageSize);
    auto t = ipc->NewTask<clio::cte::core::GetBlobTask>(
        clio::run::CreateTaskId(), next_pool_id_, PageQuery(tag, name), tag,
        name.c_str(), 0, 1, clio::cte::core::kCtePrefetchHint,
        ctp::ipc::ShmPtr<>::FromRaw(scratch), clio::cte::core::Context());
    t.get()->task_flags_.SetBits(TASK_FIRE_AND_FORGET);
    ipc->Send(t);
  }
}

clio::run::TaskResume Runtime::ReadPages(clio::cte::core::TagId tag,
                                         clio::run::u64 offset,
                                         clio::run::u64 want, char *dst,
                                         clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = 0;
  // Holes (never-written bytes within the logical size) read as zeros.
  std::memset(dst, 0, want);
  clio::run::u64 done = 0;
  clio::run::u64 cur = offset;
  while (done < want) {
    const clio::run::u64 page_off = cur % kFsPageSize;
    const clio::run::u64 to_read = std::min(kFsPageSize - page_off, want - done);
    const std::string name = PageName(cur);
    auto g = cte_.AsyncGetBlob(tag, name, page_off, to_read, /*flags*/ 0u,
                               dst + done, PageQuery(tag, name));
    CLIO_CO_AWAIT(g);
    // The page's owner died with the read in flight (#1467): by the time
    // the read fails it is declared dead, so PageQuery now names its
    // stand-in, which holds the replica. Ask there instead of failing. "Its
    // owner is down" is final only once a failover had its time (#1761).
    const clio::run::u32 n =
        clio::cte::core::PoolContainers(clio::cte::core::kCtePoolId);
    const clio::run::u32 owner =
        n <= 1 ? 0 : clio::cte::core::BlobHash(tag, name) % n;
    for (int attempt = 0; attempt < kPageReadRetries; ++attempt) {
      const clio::run::u32 lost = g->GetReturnCode();
      if (!clio::cte::core::IsNodeLostRc(lost) &&
          (lost != clio::cte::core::kBlobOwnerDownRc ||
           BlobReadErrno(owner, lost) == EHOSTDOWN || RefusesFor(owner, 0))) {
        break;
      }
      CLIO_CO_AWAIT(clio::run::yield(kPageReadRetryUs));
      g = cte_.AsyncGetBlob(tag, name, page_off, to_read, /*flags*/ 0u,
                            dst + done, PageQuery(tag, name));
      CLIO_CO_AWAIT(g);
    }
    if (g->GetReturnCode() == clio::cte::core::kBlobOwnerDownRc) {
      RefusesFor(owner, 1);
    } else {
      RefusesFor(owner, -1);
    }
    // A miss (rc 1) is a hole; any other code (a page on an unreachable node)
    // must fail the read, not read as zeros.
    int grc = static_cast<int>(g->GetReturnCode());
    if (grc == static_cast<int>(clio::cte::core::kBlobGoneRc)) {
      CLIO_CO_AWAIT(CheckPageGone(tag, PageQuery(tag, name), rc));
      if (*rc != 0) CLIO_CO_RETURN;
      grc = 1;
    }
    if (grc != 0 && grc != 1) {
      *rc = BlobReadErrno(owner, g->GetReturnCode());
      CLIO_CO_RETURN;
    }
    // A miss answered by a remote page owner still copies its (unfilled)
    // transfer buffer into dst: the hole must be zeroed again here, or it
    // reads as whatever that buffer last carried (issue #1448).
    if (grc == 1) std::memset(dst + done, 0, to_read);
    done += to_read;
    cur += to_read;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WriteWholePage(
    clio::cte::core::TagId tag, clio::run::u64 cur, clio::run::u64 len,
    const char *src, clio::run::u64 prealloc, clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *rc = clio::cte::core::kDataAwayRc;
  if (cur % kFsPageSize != 0) CLIO_CO_RETURN;
  constexpr int kRounds = 3;
  const std::string name = PageName(cur);
  for (int i = 0; i < kRounds && *rc == clio::cte::core::kDataAwayRc; ++i) {
    // The home's own size, not this node's copy of it: every write that was
    // fsynced is in it. A raise to 0 doesn't change it.
    auto a = self_.AsyncAdvanceSize(FsPack(tag), 0);
    CLIO_CO_AWAIT(a);
    if (a->GetReturnCode() != 0) CLIO_CO_RETURN;
    if (len < kFsPageSize && cur + len < a->old_size_) CLIO_CO_RETURN;
    clio::cte::core::Context ctx =
        clio::cte::core::Context::Preallocate(prealloc);
    // Another writer may have made the page meanwhile: keep its bytes.
    ctx.op_flags_ |= clio::cte::core::Context::kPutIfAbsent;
    auto p = cte_.AsyncPutBlob(tag, name, 0, len, src,
                               page_score_.ScoreOf(cur / kFsPageSize), ctx,
                               clio::cte::core::kCtePutReplace,
                               PageQuery(tag, name));
    CLIO_CO_AWAIT(p);
    *rc = p->GetReturnCode();
    if (*rc != clio::cte::core::kPutExistsRc) CLIO_CO_RETURN;
    auto w = cte_.AsyncPutBlob(tag, name, 0, len, src,
                               page_score_.ScoreOf(cur / kFsPageSize),
                               clio::cte::core::Context::Preallocate(prealloc),
                               /*flags*/ 0u, PageQuery(tag, name));
    CLIO_CO_AWAIT(w);
    *rc = w->GetReturnCode();  // kDataAwayRc: it was deleted again
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WritePages(clio::cte::core::TagId tag,
                                          clio::run::u64 offset,
                                          clio::run::u64 want, const char *src,
                                          clio::run::u64 *done,
                                          clio::run::u32 *rc) {
  CLIO_TASK_BODY_BEGIN
  *done = 0;
  *rc = 0;
  clio::run::u64 cur = offset;
  while (*done < want) {
    const clio::run::u64 page_off = cur % kFsPageSize;
    const clio::run::u64 to_write =
        std::min(kFsPageSize - page_off, want - *done);
    // DOUBLING preallocation (2x the written extent, floor 8 KiB, cap 64 KiB)
    // keeps runs of small appends in place without reserving a flat 64 KiB
    // per page (which made a checkout's RAM tier ~3x its data).
    static constexpr clio::run::u64 kFsPreallocCap = 64ull * 1024;
    static const clio::run::u64 flat_prealloc = [] {
      const char *e = std::getenv("CLIO_CFS_PREALLOC");
      return e != nullptr ? std::strtoull(e, nullptr, 10) : 0ULL;
    }();
    const clio::run::u64 prealloc =
        flat_prealloc != 0
            ? flat_prealloc
            : std::min<clio::run::u64>(
                  kFsPreallocCap,
                  std::max<clio::run::u64>(2 * (page_off + to_write), 8192));
    const std::string name = PageName(cur);
    auto p = cte_.AsyncPutBlob(tag, name, page_off, to_write, src + *done,
                               page_score_.ScoreOf(cur / kFsPageSize),
                               clio::cte::core::Context::Preallocate(prealloc),
                               /*flags*/ 0u, PageQuery(tag, name));
    CLIO_CO_AWAIT(p);
    // As for reads: an owner lost with the put in flight is replaced by its
    // stand-in once declared dead; the put (same bytes, same place) is
    // idempotent, so send it again there. An owner that refuses it, as one
    // that has just come back and does not reach the others yet, changed
    // nothing: ask again as well.
    for (int attempt = 0;
         attempt < kPageReadRetries &&
         clio::cte::core::IsBlobOwnerAwayRc(p->GetReturnCode());
         ++attempt) {
      CLIO_CO_AWAIT(clio::run::yield(kPageReadRetryUs));
      p = cte_.AsyncPutBlob(tag, name, page_off, to_write, src + *done,
                            page_score_.ScoreOf(cur / kFsPageSize),
                            clio::cte::core::Context::Preallocate(prealloc),
                            /*flags*/ 0u, PageQuery(tag, name));
      CLIO_CO_AWAIT(p);
    }
    clio::run::u32 prc = p->GetReturnCode();
    if (prc == clio::cte::core::kDataAwayRc) {
      CLIO_CO_AWAIT(WriteWholePage(tag, cur, to_write, src + *done, prealloc,
                                   &prc));
    }
    if (prc != 0) {
      HLOG_EVERY_N(kWarning, 32, "filesystem: writing {} bytes at {} of tag "
                   "{}.{} fails (put rc {})", to_write, cur, tag.major_,
                   tag.minor_, prc);
      *rc = clio::cte::core::PutRcIsNoSpace(prc) ? ENOSPC : ReadErrno(prc);
      break;
    }
    *done += to_write;
    cur += to_write;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Read(clio::run::shared_ptr<ReadTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::cte::core::TagId tag_id;
  clio::run::u64 file_size = 0;
  if (task->tag_ != 0) {
    // This node's container: the size from its copy of the inode (kept
    // current by the pushes every growing write waits for), the pages from
    // their owners.
    FsResp sr;
    CLIO_CO_AWAIT(StatInode(task->tag_, sr));
    if (sr.rc_ != 0) {
      task->return_code_ = sr.rc_ == ENOENT       ? EBADF
                           : sr.rc_ == EHOSTDOWN ? EHOSTDOWN
                                                 : EIO;
      CLIO_CO_RETURN;
    }
    tag_id = FsUnpack(task->tag_);
    file_size = sr.attr_.size_;
  } else {
    CLIO_FS_LOOKUP(fi, task->handle_);
    if (!fi) {
      task->return_code_ = EBADF;
      CLIO_CO_RETURN;
    }
    tag_id = fi->tag_id_;
    file_size = FileSize(*fi);
  }
  // Read directly into the task's payload via the PRIVATE-memory GetBlob path
  // (issue #823): no staging buffer, no copy.
  auto *ipc = CLIO_IPC;
  char *dst = ipc->ToFullPtr<char>(task->data_.template Cast<char>()).ptr_;
  const clio::run::u64 offset = task->offset_;
  clio::run::u64 want = task->size_;
  task->bytes_read_ = 0;
  task->return_code_ = 0;
  if (offset >= file_size) CLIO_CO_RETURN;
  if (offset + want > file_size) want = file_size - offset;  // logical EOF
  clio::run::u32 rc = 0;
  // Large reads need none: the kernel's read-ahead already streams them.
  ReadAhead(tag_id, offset, want, file_size);
  CLIO_CO_AWAIT(ReadPages(tag_id, offset, want, dst, &rc));
  task->bytes_read_ = rc == 0 ? want : 0;
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::NeedSizePushLocked(const InodeState &fi, clio::run::u64 end) {
  if (fi.holders_.empty() && !fi.holders_unknown_) return false;  // no copies
  if (end > fi.pushed_size_) return true;  // a copy may report less
  // A store of this record under way (a truncate's, say) may deliver a
  // smaller size after this write is acked: push again behind it.
  const clio::run::u64 packed = FsPack(fi.tag_id_);
  return inode_dirty_.count(packed) != 0 || inode_storing_.count(packed) != 0;
}

namespace {

/** Write-path phase totals, logged every CLIO_HASH_FS_STATS_S seconds. */
struct WriteStats {
  std::atomic<clio::run::u64> n{0};       ///< Write tasks
  std::atomic<clio::run::u64> bytes{0};   ///< bytes written
  std::atomic<clio::run::u64> put_us{0};  ///< page PutBlobs
  std::atomic<clio::run::u64> size_us{0}; ///< FileSizeOp
  std::atomic<clio::run::u64> flush_us{0};///< FlushInodes before the ack
  std::atomic<clio::run::u64> pushed{0};  ///< writes that logged the record
  std::atomic<clio::run::u64> covered{0}; ///< writes the size already covered
  std::atomic<clio::run::u64> last_ms{0}; ///< last log
};

WriteStats g_wstats;

/** Microseconds on the steady clock. */
clio::run::u64 SteadyUs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/**
 * Log the write-path totals (and reset them) when the stats period passed.
 * @param container this container's id, for the log line
 */
void MaybeLogWriteStats(clio::run::u32 container) {
  static const clio::run::u64 period_ms = [] {
    const char *e = std::getenv("CLIO_HASH_FS_STATS_S");
    return e != nullptr ? std::strtoull(e, nullptr, 10) * 1000ULL : 0ULL;
  }();
  if (period_ms == 0) return;
  const clio::run::u64 now = static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  clio::run::u64 last = g_wstats.last_ms.load();
  if (now - last < period_ms ||
      !g_wstats.last_ms.compare_exchange_strong(last, now)) {
    return;
  }
  const clio::run::u64 n = g_wstats.n.exchange(0);
  if (n == 0) return;
  HLOG(kWarning, "hash_fs write stats c{}: n={} MiB={} avg_us put={} size={} "
       "flush={} pushed={} covered={}", container, n,
       g_wstats.bytes.exchange(0) >> 20, g_wstats.put_us.exchange(0) / n,
       g_wstats.size_us.exchange(0) / n, g_wstats.flush_us.exchange(0) / n,
       g_wstats.pushed.exchange(0), g_wstats.covered.exchange(0));
}

}  // namespace

/**
 * Revokes queued since the last call, by kind, owed (the change waits) or
 * free, and own (an echo of the receiving daemon's change) or other; resets.
 * @return " k<kind><owed|free><own|other>=<n>" items, or empty
 */
std::string RevokeCountsLine();

namespace {

/** Per-method totals for RecordMethodTime (keys < kMethodKeys). */
constexpr clio::run::u32 kMethodKeys = 400;
struct MethodStat {
  std::atomic<clio::run::u64> n{0};          ///< finished tasks
  std::atomic<clio::run::u64> handler_us{0}; ///< time in the handler
  std::atomic<clio::run::u64> revoke_us{0};  ///< revoke-before-ack wait
  std::atomic<clio::run::u64> revoke_n{0};   ///< tasks that waited > 50 us
  std::atomic<clio::run::u64> max_us{0};     ///< slowest task
};
MethodStat g_mstats[kMethodKeys];
std::atomic<clio::run::u64> g_mstats_last_ms{0};

/**
 * Log every method row with traffic since the last log, then reset.
 * @param container this container's id
 */
void LogMethodStats(clio::run::u32 container) {
  std::string line;
  for (clio::run::u32 k = 0; k < kMethodKeys; ++k) {
    MethodStat &m = g_mstats[k];
    const clio::run::u64 n = m.n.exchange(0);
    if (n == 0) continue;
    line += " " + std::string(k >= 100 ? "op" : "m") +
            std::to_string(k >= 100 ? k - 100 : k) + ":n=" +
            std::to_string(n) + ",h=" +
            std::to_string(m.handler_us.exchange(0) / n) + ",rv=" +
            std::to_string(m.revoke_us.exchange(0) / n) + ",rvn=" +
            std::to_string(m.revoke_n.exchange(0)) + ",max=" +
            std::to_string(m.max_us.exchange(0));
  }
  if (!line.empty()) {
    HLOG(kWarning, "hash_fs method stats c{} (avg us):{} revokes:{}",
         container, line, RevokeCountsLine());
  }
}

}  // namespace

clio::run::u64 MethodClockUs() { return SteadyUs(); }

void RecordMethodTime(clio::run::u32 key, clio::run::u64 handler_us,
                      clio::run::u64 revoke_us, clio::run::u32 container) {
  static const clio::run::u64 period_ms = [] {
    const char *e = std::getenv("CLIO_HASH_FS_STATS_S");
    return e != nullptr ? std::strtoull(e, nullptr, 10) * 1000ULL : 0ULL;
  }();
  if (period_ms == 0 || key >= kMethodKeys) return;
  MethodStat &m = g_mstats[key];
  m.n.fetch_add(1, std::memory_order_relaxed);
  m.handler_us.fetch_add(handler_us, std::memory_order_relaxed);
  m.revoke_us.fetch_add(revoke_us, std::memory_order_relaxed);
  if (revoke_us > 50) m.revoke_n.fetch_add(1, std::memory_order_relaxed);
  const clio::run::u64 tot = handler_us + revoke_us;
  clio::run::u64 mx = m.max_us.load(std::memory_order_relaxed);
  while (tot > mx && !m.max_us.compare_exchange_weak(mx, tot)) {
  }
  const clio::run::u64 now = SteadyUs() / 1000;
  clio::run::u64 last = g_mstats_last_ms.load();
  if (now - last >= period_ms &&
      g_mstats_last_ms.compare_exchange_strong(last, now)) {
    LogMethodStats(container);
  }
}

bool Runtime::CopyCovers(clio::run::u64 packed, clio::run::u64 end,
                         clio::run::u64 *size) {
  static const bool enabled = [] {
    const char *e = std::getenv("CLIO_HFS_SKIP_COVERED_SIZE");
    return e == nullptr || e[0] != '0';
  }();
  if (!enabled) return false;
  const clio::run::u32 home = InodeOwner(packed);
  if (home == container_id_) return false;  // AdvanceSize is local: cheap
  std::lock_guard<std::mutex> g(icache_mu_);
  auto it = icache_.find(packed);
  if (it == icache_.end() || it->second.home_ != home ||
      SteadyMs() >= it->second.lease_until_ms_) {
    return false;
  }
  // In use: keep it renewed, so a long write session keeps its copy.
  it->second.used_since_renew_ = true;
  *size = it->second.attr_.size_;
  return it->second.attr_.size_ >= end;
}

bool Runtime::RefetchLostCopy(clio::run::u64 packed) {
  if (InodeOwner(packed) == container_id_) return false;
  std::lock_guard<std::mutex> g(icache_mu_);
  if (copy_lapsed_.count(packed) == 0) return false;
  auto it = icache_.find(packed);
  if (it != icache_.end() && SteadyMs() < it->second.lease_until_ms_) {
    return false;
  }
  if (iloading_.count(packed) != 0) return false;
  copy_lapsed_.erase(packed);
  return true;
}

clio::run::TaskResume Runtime::WriteLocal(
    clio::run::shared_ptr<WriteTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 ws_t0 = SteadyUs();
  auto *ipc = CLIO_IPC;
  const char *src =
      ipc->ToFullPtr<char>(task->data_.template Cast<char>()).ptr_;
  clio::run::u64 done = 0;
  clio::run::u32 rc = 0;
  CLIO_CO_AWAIT(WritePages(FsUnpack(task->tag_), task->offset_, task->size_,
                           src, &done, &rc));
  const clio::run::u64 ws_t1 = SteadyUs();
  const clio::run::u64 end = task->offset_ + done;
  task->new_size_ = end;
  clio::run::u64 covered = 0;
  if (done != 0 && rc == 0 && CopyCovers(task->tag_, end, &covered)) {
    // Every page landed inside the size this container's leased copy of the
    // inode reports, so the home's size already covers the write and a
    // shrink would have reached the copy before cutting pages (InodeTruncate
    // pushes first): no size round trip before the ack (#1476). The write
    // time still reaches the home, off the ack path.
    self_.AsyncStampMtimeDetached(task->tag_, clio::cte::core::GetWallTimeNs());
    task->new_size_ = covered;
    g_wstats.covered.fetch_add(1);
  } else if (done != 0) {
    // The size (and mtime) at the inode's home, after every page landed: the
    // home pushes it to the containers caching the inode before replying,
    // when one of them may report less (#1452).
    auto a = self_.AsyncAdvanceSize(task->tag_, end,
                                    clio::cte::core::GetWallTimeNs());
    CLIO_CO_AWAIT(a);
    if (a->GetReturnCode() != 0 && rc == 0) {
      rc = a->GetReturnCode() == ENOENT   ? EBADF
           : a->GetReturnCode() == ENOSPC ? ENOSPC
                                          : EIO;
    }
    task->new_size_ = std::max(a->old_size_, end);
    if (rc == 0 && RefetchLostCopy(task->tag_)) {
      // The copy lapsed under a writer: fetch it again so the next writes
      // are covered (a stat registers this container with the home).
      FsResp sr;
      CLIO_CO_AWAIT(StatInode(task->tag_, sr));
    }
  }
  task->bytes_written_ = done;
  task->return_code_ = rc;
  g_wstats.n.fetch_add(1);
  g_wstats.bytes.fetch_add(done);
  g_wstats.put_us.fetch_add(ws_t1 - ws_t0);
  g_wstats.size_us.fetch_add(SteadyUs() - ws_t1);
  MaybeLogWriteStats(container_id_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Write(clio::run::shared_ptr<WriteTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->tag_ != 0) {
    CLIO_CO_AWAIT(WriteLocal(task));
    CLIO_CO_RETURN;
  }
  const clio::run::u64 ws_t0 = SteadyUs();
  CLIO_FS_LOOKUP(fi, task->handle_);
  if (!fi) {
    task->return_code_ = EBADF;
    CLIO_CO_RETURN;
  }
  clio::cte::core::TagId tag_id = fi->tag_id_;
  auto *ipc = CLIO_IPC;
  const char *src =
      ipc->ToFullPtr<char>(task->data_.template Cast<char>()).ptr_;
  clio::run::u64 done = 0;
  clio::run::u32 wrc = 0;
  CLIO_CO_AWAIT(WritePages(tag_id, task->offset_, task->size_, src, &done,
                           &wrc));
  bool ok = wrc == 0;
  const bool no_space = wrc == ENOSPC;  // the store is full: ENOSPC, not EIO
  clio::run::u64 end = task->offset_ + done;
  clio::run::u64 new_size = 0;
  clio::run::u64 old_size = 0;
  const clio::run::u64 ws_t1 = SteadyUs();
  std::shared_ptr<InodeState> size_hold;
  CLIO_CO_AWAIT(HoldSize(fi, &size_hold));
  {
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(FileSizeOp(tag_id, clio::cte::stream::StreamSizeOp::kMax,
                             end, &old_size, &new_size, &rc));
    if (rc != 0) ok = false;
  }
  const clio::run::u64 ws_t2 = SteadyUs();
  // Before this write marks the record: FlushInodes then stores and pushes
  // only this inode's record (and waits for a store of it already under
  // way), not every record this container has dirty.
  const clio::run::u64 since = DirtySeq();
  bool push = false;
  FsAttr after;
  {
    // Published AFTER every PutBlob completed, so the mirror can lag the
    // file but never lead it. The record is logged at close -- except when
    // other containers cache the file and their copies may report less than
    // this write's end: they take the new size by the push below, before
    // the write is acked (#1452).
    std::lock_guard<std::mutex> g(meta_mu_);
    const clio::run::u64 now = clio::cte::core::GetWallTimeNs();
    fi->mtime_ = LaterStamp(fi->mtime_, now);
    fi->ctime_ = LaterStamp(fi->ctime_, now);
    if (done != 0) NoteDataLocked(fi.get(), task->task_id_);
    fi->dirty_ = true;
    InodeAttrLocked(*fi, &after);
    // A stand-in stores it before the ack as well (see AdvanceSize).
    const bool stand_in = InodeHome(FsPack(tag_id)) != container_id_;
    if (done != 0 && (stand_in || NeedSizePushLocked(*fi, end))) {
      LogInode(*fi);
      push = true;
      g_wstats.pushed.fetch_add(1);
    }
  }
  size_hold.reset();
  if (!push) BumpInodeStat(FsPack(tag_id), after);  // see AdvanceSize
  task->bytes_written_ = done;
  task->new_size_ = new_size;
  task->return_code_ = ok ? 0 : (no_space ? ENOSPC : EIO);
  if (push) {
    int ferr = 0;
    CLIO_CO_AWAIT(FlushInodes(&ferr, since));
    // The new size is not where a returning home looks: not a success.
    if (ferr != 0 && task->GetReturnCode() == 0) {
      task->return_code_ = static_cast<clio::run::u32>(ferr);
    }
  }
  g_wstats.n.fetch_add(1);
  g_wstats.bytes.fetch_add(done);
  g_wstats.put_us.fetch_add(ws_t1 - ws_t0);
  g_wstats.size_us.fetch_add(ws_t2 - ws_t1);
  g_wstats.flush_us.fetch_add(SteadyUs() - ws_t2);
  MaybeLogWriteStats(container_id_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}


// ===========================================================================
// Stat / truncate
// ===========================================================================

namespace {

/**
 * Log a getattr that took 2 s or more (rate-limited): where it went,
 * resolving the path or the stat at the inode's home (#1169).
 * @param path the path stated
 * @param t0 when the getattr started
 * @param resolve_ms time spent resolving the path
 * @param how where it ended
 * @param rc its result
 */
void LogSlowGetattr(const std::string &path,
                    std::chrono::steady_clock::time_point t0,
                    double resolve_ms, const char *how, int rc) {
  const double total_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
  if (rc == EIO || rc > 133) {  // the program sees only EIO
    HLOG_EVERY_N(kError, 32, "filesystem: getattr of '{}' fails at {} with "
                 "rc {} after {} ms", path, how, rc, total_ms);
    return;
  }
  if (total_ms < 2000.0) return;
  static std::atomic<clio::run::u64> logged{0};
  const clio::run::u64 k = logged.fetch_add(1, std::memory_order_relaxed);
  if (k < 16 || k % 256 == 0) {
    HLOG(kWarning, "filesystem: slow getattr of '{}': {} ms (resolve {} "
         "ms) ended at {} with rc {} ({} such)", path, total_ms, resolve_ms,
         how, rc, k + 1);
  }
}

}  // namespace

clio::run::TaskResume Runtime::Getattr(clio::run::shared_ptr<GetattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->exists_ = 0;
  task->is_dir_ = 0;
  task->size_ = 0;
  const std::string raw = task->path_.str();
  if (raw.rfind(kFsIdStatPrefix, 0) == 0) {
    // By inode (FsIdStatPath): an open descriptor's file, named or not.
    FsResp sr;
    const clio::run::u64 packed = std::strtoull(
        raw.c_str() + sizeof(kFsIdStatPrefix) - 1, nullptr, 10);
    GrantGetattrLease(task.get(), packed);
    CLIO_CO_AWAIT(StatInode(packed, sr));
    if (sr.rc_ == 0) FillGetattr(sr.attr_, task.get());
    if (sr.rc_ == EIO) {
      HLOG_EVERY_N(kError, 32, "filesystem: getattr of '{}' fails", raw);
    }
    task->return_code_ = sr.rc_ == ENOENT ? 0 : sr.rc_;
    CLIO_CO_RETURN;
  }
  const std::string path = FsNormPath(raw);
  GrantGetattrNameLease(task.get());  // a lookup's lease, before the read
  FsResp sr;
  clio::run::u64 last_id = 0;
  const auto ga_t0 = std::chrono::steady_clock::now();
  double resolve_ms = 0;
  auto slow_getattr = [&](const char *how, int rc) {
    LogSlowGetattr(path, ga_t0, resolve_ms, how, rc);
  };
  // Lease bound of the walk's cached copies; unused here.
  clio::run::u64 lease = ~0ull;
  for (int attempt = 0;; ++attempt) {
    InodeRow ent;
    clio::run::u64 par = 0;
    int erc = 0;
    lease = ~0ull;
    if (path == "/" || FsIsBareDirIdPath(path)) {
      // The root, or a directory named by its id (FsDirIdPath): no row of
      // its parent to read.
      CLIO_CO_AWAIT(ResolvePath(path, ent, par, erc, &lease));
    } else {
      InodeRow pent;
      clio::run::u64 ppar = 0;
      CLIO_CO_AWAIT(ResolvePath(FsParentDir(path), pent, ppar, erc, &lease));
      if (erc == 0 && pent.type_ != kFsTypeDir) erc = ENOTDIR;
      if (erc == 0) {
        par = pent.id_;
        CLIO_CO_AWAIT(LookupRow(par, FsLeaf(path), ent, erc, &lease));
        if (erc == ENOENT) {
          slow_getattr("resolve: no entry", erc);
          task->return_code_ = 0;
          CLIO_CO_RETURN;
        }
      }
    }
    resolve_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - ga_t0)
                     .count();
    if (erc == ENOENT || erc == ENOTDIR) {
      slow_getattr("resolve: no entry", erc);
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    if (erc != 0) {
      slow_getattr("resolve", erc);
      task->return_code_ = erc;
      CLIO_CO_RETURN;
    }
    sr = FsResp();
    GrantGetattrLease(task.get(), ent.id_);
    if (ent.type_ == kFsTypeDir) {
      CLIO_CO_AWAIT(StatDir(ent.id_, sr, &lease));
      if (sr.rc_ == ENOENT && ent.state_ == kRowLive && par != 0) {
        lease = 0;  // StatRow repairs a missing table: do not reuse
        CLIO_CO_AWAIT(StatRow(par, FsLeaf(path), ent, sr));
      }
    } else {
      CLIO_CO_AWAIT(StatInode(ent.id_, sr, &lease));
    }
    // The inode the name led to is gone: a rename over the name raced us
    // (look again, see Open) unless it is the same missing inode twice.
    if (sr.rc_ != ENOENT || ent.type_ == kFsTypeDir ||
        attempt >= kNameRaceRetries || ent.id_ == last_id) {
      break;
    }
    last_id = ent.id_;
  }
  if (sr.rc_ == ENOENT) {  // entry without its state: a crash leftover
    slow_getattr("stat: no state", ENOENT);
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  if (sr.rc_ != 0) {
    slow_getattr("stat", static_cast<int>(sr.rc_));
    task->return_code_ = sr.rc_;
    CLIO_CO_RETURN;
  }
  FillGetattr(sr.attr_, task.get());
  slow_getattr("stat", 0);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::FillGetattr(const FsAttr &a, GetattrTask *task) {
  task->exists_ = 1;
  task->is_dir_ = a.type_ == kFsTypeDir ? 1u : 0u;
  task->is_symlink_ = a.type_ == kFsTypeSymlink ? 1u : 0u;
  task->size_ = a.size_;
  task->ino_ = InoFromPacked(a.id_);
  task->atime_ = a.atime_;
  task->mtime_ = a.mtime_;
  task->ctime_ = a.ctime_;
  task->uid_ = a.uid_;
  task->gid_ = a.gid_;
  task->mode_ = a.mode_;
  task->nlink_ = a.nlink_;
  task->volume_flags_ = a.volume_flags_;
  task->has_xattr_ = a.has_xattr_;
}

void Runtime::FillOpenAttr(const FsAttr &a, OpenTask *task) {
  if (a.type_ != kFsTypeFile) return;
  task->has_attr_ = 1;
  task->ino_ = InoFromPacked(a.id_);
  task->atime_ = a.atime_;
  task->mtime_ = a.mtime_;
  task->ctime_ = a.ctime_;
  task->uid_ = a.uid_;
  task->gid_ = a.gid_;
  task->attr_mode_ = a.mode_;
  task->nlink_ = a.nlink_;
  task->foreign_ = a.mark_.ForeignTo(clio::cte::fs::ClientOf(
      task->task_id_.pid_, task->task_id_.node_id_));
}

clio::run::TaskResume Runtime::StatSize(clio::run::shared_ptr<StatSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  task->exists_ = 0;
  task->size_ = 0;
  CLIO_FS_RESOLVE(path, ent, par, erc);
  if (erc == 0) {
    FsResp sr;
    CLIO_CO_AWAIT(StatRow(par, FsLeaf(path), ent, sr));
    if (sr.rc_ == 0) {
      task->exists_ = 1;
      task->size_ = sr.attr_.size_;
    }
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Truncate(clio::run::shared_ptr<TruncateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  FsReq r;
  r.a_ = task->new_size_;
  r.b_ = task->old_extent_;
  std::string path;
  if (task->tag_packed_ != 0) {
    // ftruncate through an open handle: by inode, never by name (the name
    // may be gone -- unlinked while open -- and must not be resurrected).
    r.id_ = task->tag_packed_;
  } else {
    path = FsNormPath(task->path_.str());
    CLIO_FS_RESOLVE(path, ent, par, erc);
    (void)par;
    if (erc != 0) {
      task->return_code_ = erc;
      CLIO_CO_RETURN;
    }
    if (ent.type_ == kFsTypeDir) {
      task->return_code_ = EISDIR;
      CLIO_CO_RETURN;
    }
    r.id_ = ent.id_;
  }
  FsResp tr;
  CLIO_CO_AWAIT(CallInodeOwner(kShardInodeTruncate, r, tr));
  // An fd-truncate of an inode already destroyed is a no-op (the file is
  // gone for everyone but this descriptor's stale view).
  task->return_code_ =
      (tr.rc_ == ENOENT && task->tag_packed_ != 0) ? 0 : tr.rc_;
  if (task->return_code_ != 0) {
    HLOG(kWarning, "filesystem: truncate of {} (id {}) to {} failed rc={}",
         path, r.id_, r.a_, task->return_code_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Namespace mutations
// ===========================================================================

clio::run::TaskResume Runtime::Unlink(clio::run::shared_ptr<UnlinkTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 parent = 0, old_id = 0;
  CLIO_CO_AWAIT(UnlinkName(task, parent, old_id));
  // The daemon that removed the name keeps its (now negative) name lease and
  // the parent's attribute lease (see Open).
  if (task->lease_daemon_ != 0 && parent != 0 && task->return_code_ == 0) {
    LeaseGrants g;
    FsResp none;
    CLIO_CO_AWAIT(FillChangeLeases(task->lease_daemon_, task->lease_ms_,
                                   parent,
                                   FsLeaf(FsNormPath(task->path_.str())), 0,
                                   g, none));
    g.old_ino_ = old_id != 0 ? InoFromPacked(old_id) : 0;
    task->grants_ = clio::run::priv::string(CTP_MALLOC, EncodeLeaseGrants(g));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::UnlinkName(
    clio::run::shared_ptr<UnlinkTask> &task, clio::run::u64 &parent,
    clio::run::u64 &old_id) {
  CLIO_TASK_BODY_BEGIN
  parent = 0;
  // CLIO_EVLAT fs_un_*: recorded at the end, for an unlink that removed a name.
  const unsigned long long ev_t0 = ev::Now();
  EnsurePurgeDrain();
  const std::string path = FsNormPath(task->path_.str());
  if (path == "/") {
    task->return_code_ = EISDIR;
    CLIO_CO_RETURN;
  }
  const unsigned long long ev_p0 = ev::Now();
  CLIO_FS_PARENT(path, pe, perc);
  const unsigned long long ev_p1 = ev::Now();
  if (perc == 0) parent = pe.id_;
  if (perc != 0) {
    task->return_code_ = perc;
    CLIO_CO_RETURN;
  }
  FsReq r;
  r.dir_id_ = pe.id_;
  r.leaf_ = FsLeaf(path);
  r.flags_ = kRmNonDir | kRmNoTagName;  // published below, versioned
  FsResp rr;
  const unsigned long long ev_r0 = ev::Now();
  CLIO_CO_AWAIT(TableOp(kTableRemove, r, rr));
  const unsigned long long ev_r1 = ev::Now();
  if (rr.rc_ != 0) {
    task->return_code_ = rr.rc_;
    CLIO_CO_RETURN;
  }
  // The name is gone; drop its link on the inode (destroyed at nlink 0, or
  // at its last close if still open).
  old_id = rr.old_id_;
  const unsigned long long ev_n0 = ev::Now();
  clio::run::u64 ver = 0;
  CLIO_CO_AWAIT(UnlinkInode(rr.old_id_, path, &ver, 0, r.dir_id_,
                            r.leaf_));
  const unsigned long long ev_n1 = ev::Now();
  // The owner's link change orders this removal after every earlier change
  // of the name, whichever container sent that (#1519).
  PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(rr.old_id_),
              FsTagName(rr.str_, rr.old_id_), std::string(), ver);
  KickNameFlush();
  ev::Span(ev::kFsUnParent, ev_p0, ev_p1);
  ev::Span(ev::kFsUnRow, ev_r0, ev_r1);
  ev::Span(ev::kFsUnNlink, ev_n0, ev_n1);
  ev::Span(ev::kFsUnTotal, ev_t0, ev_n1);
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Mkdir(clio::run::shared_ptr<MkdirTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  if (path == "/") {
    task->return_code_ = EEXIST;
    CLIO_CO_RETURN;
  }
  CLIO_FS_PARENT(path, pe, perc);
  if (perc != 0) {
    task->return_code_ = perc;
    CLIO_CO_RETURN;
  }
  // 1. Store the new directory's inode record and reserve its name
  //    (invisible) on its block's home: exactly one of several racing mkdirs
  //    (any node) gets the name; the others' records are discarded.
  FsReq r;
  r.dir_id_ = pe.id_;
  r.dir_ = FsParentDir(path);
  r.leaf_ = FsLeaf(path);
  FsResp rr;
  CLIO_CO_AWAIT(CreateEntry(r, kFsTypeDir, 0xFFFFFFFFu, std::string(),
                            kInsExcl | kInsPending, rr));
  if (rr.rc_ != 0) {
    task->return_code_ = rr.rc_;
    CLIO_CO_RETURN;
  }
  // 2. Create the new directory's table block 0 on ITS home.
  FsReq c;
  c.dir_id_ = rr.id_;
  FsResp cr;
  CLIO_CO_AWAIT(CallBlockHome(rr.id_, 0, kTableCreate, c, cr));
  // 3. Publish (or roll back) the reservation.
  r.id_ = rr.id_;
  r.type_ = kFsTypeDir;
  r.flags_ = cr.rc_ == 0 ? kInsCommit : 0u;
  FsResp fr;
  CLIO_CO_AWAIT(TableOp(cr.rc_ == 0 ? kTableInsert : kTableRemove, r, fr));
  task->return_code_ = cr.rc_ != 0 ? cr.rc_ : fr.rc_;
  if (task->return_code_ != 0) {
    // Lost the name (or never got a table): nothing can reach the new
    // directory, so its table and record go.
    // Unless the name may be on disk: then it must lead to a directory.
    if (cr.rc_ != 0 || fr.unsure_ == 0) {
      if (cr.rc_ == 0) CLIO_CO_AWAIT(DropTable(rr.id_));
      CLIO_CO_AWAIT(DiscardInodeRecord(FsUnpack(rr.id_)));
    }
  } else {
    // The parent stays COMPLETE: the new name is published right here (as
    // a complete dir of its own), so a mirror miss under the parent is
    // still authoritative. Demoting the parent on every mkdir switched off
    // the negative-lookup fast path in every directory with a subdirectory
    // -- nearly all of a source tree -- and sent the lookup ahead of each
    // create to a task.
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RemoveDir(clio::run::u64 parent,
                                         const std::string &leaf,
                                         clio::run::u64 expect, int &rc) {
  CLIO_TASK_BODY_BEGIN
  // 1. Mark the entry leaving (still visible; nobody else may change it).
  FsReq r;
  r.dir_id_ = parent;
  r.leaf_ = leaf;
  r.id_ = expect;
  r.flags_ = kRmDirOnly | kRmMarkLeaving;
  FsResp mr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, r, mr));
  if (mr.rc_ != 0) {
    rc = static_cast<int>(mr.rc_);
    CLIO_CO_RETURN;
  }
  // 2. Seal every block iff all are empty. A create into it lands on some
  //    block's home first (and this fails ENOTEMPTY) or finds it sealed.
  const clio::run::u64 dir = mr.old_id_;
  int src = 0;
  CLIO_CO_AWAIT(SealTable(dir, true, src));
  if (src == 0) CLIO_CO_AWAIT(DropTable(dir));
  // 3. Remove the row, or restore it.
  r.id_ = dir;
  r.flags_ = src == 0 ? kRmNoTagName : kRmRestore;
  FsResp fr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, r, fr));
  rc = src != 0 ? src : static_cast<int>(fr.rc_);
  if (src == 0 && rc != 0 && rc != ENOENT) {
    // The name stays, so the (empty) directory does too.
    FsReq t;
    t.dir_id_ = dir;
    t.flags_ = kCreateRepair;
    FsResp tr;
    CLIO_CO_AWAIT(CallBlockHome(dir, 0, kTableCreate, t, tr));
  }
  // 4. Its only name is gone: drop the directory's inode, and its CTE tag
  //    name under the version the owner's link change gives (#1519).
  if (rc == 0) {
    clio::run::u64 ver = 0;
    CLIO_CO_AWAIT(UnlinkInode(dir, std::string(), &ver, 0, parent, leaf));
    PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(dir),
                FsTagName(fr.str_, dir), std::string(), ver);
    KickNameFlush();
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Rmdir(clio::run::shared_ptr<RmdirTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  if (path == "/") {
    task->return_code_ = EBUSY;
    CLIO_CO_RETURN;
  }
  CLIO_FS_PARENT(path, pe, perc);
  if (perc != 0) {
    task->return_code_ = perc;
    CLIO_CO_RETURN;
  }
  int rc = 0;
  CLIO_CO_AWAIT(RemoveDir(pe.id_, FsLeaf(path), 0, rc));
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AddLink(clio::run::u64 id,
                                       const std::string &name, FsResp &nr) {
  CLIO_TASK_BODY_BEGIN
  FsReq n;
  n.id_ = id;
  n.a_ = 1;
  n.str_ = name;
  CLIO_CO_AWAIT(CallInodeOwner(kShardInodeNlink, n, nr));
  // A full store: the owner counted the link but could not store the record.
  if (nr.rc_ == ENOSPC) {
    CLIO_CO_AWAIT(UnlinkInode(id, name, nullptr, kNlinkTakeBack));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MoveBackDest(clio::run::u64 dp,
                                            const std::string &leaf,
                                            clio::run::u64 id,
                                            const FsResp &ir, FsResp &back) {
  CLIO_TASK_BODY_BEGIN
  FsReq r;
  r.dir_id_ = dp;
  if (ir.old_id_ != 0) {
    r.leaf_ = ir.str_;  // as it was spelled
    r.id_ = ir.old_id_;
    r.type_ = ir.old_type_;
    r.a_ = id;
    r.flags_ = kInsSwap | kInsReplace | kInsReplaceDir | kInsFailBusy |
               kInsNoTagName;
    CLIO_CO_AWAIT(TableOp(kTableInsert, r, back));
  } else {
    r.leaf_ = leaf;
    r.id_ = id;
    r.flags_ = kRmNoTagName | kRmFailBusy;
    CLIO_CO_AWAIT(TableOp(kTableRemove, r, back));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RenameFile(const std::string &src,
                                          const std::string &dst,
                                          clio::run::u64 sp, clio::run::u64 dp,
                                          const InodeRow &se, int &rc) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 id = se.id_;
  FsReq s;
  s.dir_id_ = sp;
  s.leaf_ = FsLeaf(src);
  s.id_ = id;
  s.flags_ = kRmMarkLeaving | kRmFailBusy;
  FsResp sr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, s, sr));
  if (sr.rc_ != 0) {
    rc = static_cast<int>(sr.rc_);
    CLIO_CO_RETURN;
  }
  // Hold an extra link while the name moves, so a crash between the two
  // halves leaves an over-counted (leaked) file, never a dangling entry.
  FsResp nr;
  CLIO_CO_AWAIT(AddLink(id, dst, nr));
  FsResp ir;
  ir.rc_ = nr.rc_;  // without the extra link the name must not move
  clio::run::u64 ver = 0;
  if (nr.rc_ == 0) {
    // The move's name version (#1519): taken before the destination row is
    // visible, so any later change of the new name carries a newer one.
    CLIO_CO_AWAIT(NameVersionOr(id, nr, ver));
    FsReq ins;
    ins.dir_id_ = dp;
    ins.leaf_ = FsLeaf(dst);
    ins.id_ = id;
    ins.type_ = se.type_;
    ins.flags_ = kInsReplace | kInsFailBusy | kInsNoTagName;
    CLIO_CO_AWAIT(TableOp(kTableInsert, ins, ir));
  }
  // The destination already was this inode: another link of it, unless the
  // insert was sent twice and found its own row (then the move goes on).
  const bool own = ir.rc_ == 0 && ir.old_id_ == id;
  const bool same = own && ir.unsure_ == 0;
  if (own) ir.old_id_ = 0;
  s.flags_ = (ir.rc_ != 0 || same) ? kRmRestore : kRmNoTagName;
  FsResp fr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, s, fr));
  if (ir.rc_ != 0 || same) {
    // The source keeps the name. Drop the extra link, unless there is none
    // or the destination row may be on disk: then the file may come back
    // with two names (#1671).
    if (nr.rc_ == 0 && (same || ir.unsure_ == 0)) {
      CLIO_CO_AWAIT(UnlinkInode(id, dst, nullptr, kNlinkTakeBack));
    }
    rc = static_cast<int>(ir.rc_);
    CLIO_CO_RETURN;
  }
  // ENOENT: gone all the same (sent twice, or replaced underneath us).
  rc = fr.rc_ == ENOENT ? 0 : static_cast<int>(fr.rc_);
  bool drop_victim = ir.old_id_ != 0;
  if (rc != 0) {
    // The source row is still there, or may be. Only when it surely is may
    // the destination go; else both names stay, and with them both links.
    FsResp back;
    back.rc_ = EIO;
    if (fr.unsure_ == 0) CLIO_CO_AWAIT(MoveBackDest(dp, FsLeaf(dst), id, ir, back));
    if (back.rc_ == 0) {
      CLIO_CO_AWAIT(UnlinkInode(id, dst, nullptr, kNlinkTakeBack));
      CLIO_CO_RETURN;
    }
    HLOG(kError, "filesystem: rename {} -> {}: the old name could not be "
         "removed (rc {}) nor the new one taken back (rc {}); the file has "
         "both", src, dst, rc, back.rc_);
    drop_victim = drop_victim && (fr.unsure_ != 0 || back.unsure_ == 0);
  } else {
    // The handoff link.
    CLIO_CO_AWAIT(UnlinkInode(id, src, nullptr, kNlinkTakeBack, sp,
                              FsLeaf(src)));
  }
  if (drop_victim) {
    // The replaced destination.
    clio::run::u64 victim_ver = 0;
    CLIO_CO_AWAIT(UnlinkInode(ir.old_id_, dst, &victim_ver, 0, dp,
                              FsLeaf(dst)));
    PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(ir.old_id_),
                FsTagName(ir.str_, ir.old_id_), std::string(), victim_ver);
  }
  // ONE name change for the whole move (the per-home steps publish none),
  // under the names as they were spelled.
  if (rc == 0) {
    PublishRename(id, sr.str_, FsLeaf(dst), ver);
  } else {
    PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(id),
                FsTagName(FsLeaf(dst), id), std::string(), ver);
  }
  KickNameFlush();  // in the background; the versions order it
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SetDirParent(clio::run::u64 id,
                                            clio::run::u64 parent,
                                            const std::string &leaf) {
  CLIO_TASK_BODY_BEGIN
  FsReq pa;
  pa.id_ = id;
  pa.b_ = parent;
  pa.str_ = KeyOf(leaf);
  pa.flags_ = kSetParent;
  FsResp par;
  CLIO_CO_AWAIT(CallInodeOwner(kShardInodeSetAttr, pa, par));
  if (par.rc_ == 0) RefreshCachedInode(id, par.attr_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MoveDirRow(const std::string &src,
                                          const std::string &dst,
                                          clio::run::u64 sp, clio::run::u64 dp,
                                          clio::run::u64 id,
                                          clio::run::u64 victim, bool &replaced,
                                          FsResp &ir, int &rc) {
  CLIO_TASK_BODY_BEGIN
  replaced = false;
  FsReq ins;
  ins.dir_id_ = dp;
  ins.leaf_ = FsLeaf(dst);
  ins.id_ = id;
  ins.type_ = kFsTypeDir;
  ins.flags_ = kInsReplace | kInsReplaceDir | kInsFailBusy | kInsNoTagName;
  CLIO_CO_AWAIT(TableOp(kTableInsert, ins, ir));
  FsReq s;
  s.dir_id_ = sp;
  s.leaf_ = FsLeaf(src);
  s.id_ = id;
  s.flags_ = ir.rc_ == 0 ? kRmNoTagName : kRmRestore;
  if (ir.rc_ == 0) CLIO_CO_AWAIT(SetDirParent(id, dp, FsLeaf(dst)));
  FsResp fr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, s, fr));
  rc = static_cast<int>(ir.rc_);
  if (rc != 0) CLIO_CO_RETURN;
  replaced = true;
  if (fr.rc_ == 0 || fr.rc_ == ENOENT) CLIO_CO_RETURN;
  // The old name is still there, or may be (see RenameFile).
  rc = static_cast<int>(fr.rc_);
  if (ir.old_id_ == id) {  // the insert was sent twice, and found its own row
    ir.old_id_ = victim;
    ir.old_type_ = kFsTypeDir;
    ir.str_ = FsLeaf(dst);
  }
  FsResp back;
  back.rc_ = EIO;
  if (fr.unsure_ == 0) CLIO_CO_AWAIT(MoveBackDest(dp, FsLeaf(dst), id, ir, back));
  if (back.rc_ == 0) {
    CLIO_CO_AWAIT(SetDirParent(id, sp, FsLeaf(src)));
    replaced = false;
    CLIO_CO_RETURN;
  }
  replaced = fr.unsure_ != 0 || back.unsure_ == 0;
  HLOG(kError, "filesystem: rename {} -> {}: the old name could not be "
       "removed (rc {}) nor the new one taken back (rc {}); the directory has "
       "both", src, dst, rc, back.rc_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RenameDir(const std::string &src,
                                         const std::string &dst,
                                         clio::run::u64 sp, clio::run::u64 dp,
                                         const InodeRow &se, int &rc) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 id = se.id_;
  // 1. Freeze the source entry (a crossing move backs off on it).
  FsReq s;
  s.dir_id_ = sp;
  s.leaf_ = FsLeaf(src);
  s.id_ = id;
  s.flags_ = kRmMarkLeaving | kRmFailBusy | kRmDirOnly;
  FsResp sr;
  CLIO_CO_AWAIT(TableOp(kTableRemove, s, sr));
  if (sr.rc_ != 0) {
    rc = static_cast<int>(sr.rc_);
    CLIO_CO_RETURN;
  }
  // 2. Never into its own subtree, never under an ancestor that is moving.
  CLIO_CO_AWAIT(CheckMoveTarget(id, dp, rc));
  // 3. The destination: absent, or an empty directory (sealed now, dropped
  //    once replaced).
  clio::run::u64 victim = 0;
  if (rc == 0) {
    InodeRow de;
    int lrc = 0;
    CLIO_CO_AWAIT(LookupRow(dp, FsLeaf(dst), de, lrc));
    if (lrc == 0 && de.type_ != kFsTypeDir) {
      rc = ENOTDIR;
    } else if (lrc == 0) {
      CLIO_CO_AWAIT(SealTable(de.id_, true, rc));
      if (rc == 0) victim = de.id_;
    } else if (lrc != ENOENT) {
      rc = lrc;
    }
  }
  if (rc != 0) {
    s.flags_ = kRmRestore;
    FsResp fr;
    CLIO_CO_AWAIT(TableOp(kTableRemove, s, fr));
    CLIO_CO_RETURN;
  }
  // 4. Move the one entry. The subtree does not move: its blocks are keyed
  //    by directory id, not path. Its name version is stamped first, before
  //    the new row is visible (#1519).
  clio::run::u64 ver = 0;
  CLIO_CO_AWAIT(NameStamp(id, ver));
  FsResp ir;
  bool replaced = false;
  CLIO_CO_AWAIT(MoveDirRow(src, dst, sp, dp, id, victim, replaced, ir, rc));
  // 5. The replaced directory: gone, or usable again.
  if (victim != 0 && replaced) {
    clio::run::u64 victim_ver = 0;
    CLIO_CO_AWAIT(DropTable(victim));
    CLIO_CO_AWAIT(UnlinkInode(victim, std::string(), &victim_ver, 0, dp,
                              FsLeaf(dst)));
    PublishName(clio::cte::core::TagNameOp::kRemoveName, FsUnpack(victim),
                FsTagName(ir.str_, victim), std::string(), victim_ver);
  } else if (victim != 0) {
    int urc = 0;
    CLIO_CO_AWAIT(SealTable(victim, false, urc));
  }
  if (rc == 0) {
    PublishRename(id, sr.str_, FsLeaf(dst), ver);
    KickNameFlush();  // in the background; the versions order it
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RespellName(const std::string &src,
                                           const std::string &dst,
                                           clio::run::u64 dir,
                                           const InodeRow &se, int &rc) {
  CLIO_TASK_BODY_BEGIN
  (void)src;
  FsReq r;
  r.dir_id_ = dir;
  r.leaf_ = FsLeaf(dst);
  r.id_ = se.id_;
  r.flags_ = kInsFailBusy;
  // The respelling's name version, stamped before it is visible (#1519);
  // the row's home publishes the change with it.
  CLIO_CO_AWAIT(NameStamp(se.id_, r.b_));
  FsResp rr;
  CLIO_CO_AWAIT(TableOp(kTableRespell, r, rr));
  rc = static_cast<int>(rr.rc_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Rename(clio::run::shared_ptr<RenameTask> &task) {
  CLIO_TASK_BODY_BEGIN
  EnsurePurgeDrain();
  const std::string src = FsNormPath(task->src_.str());
  const std::string dst = FsNormPath(task->dst_.str());
  if (src == dst) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  if (src == "/" || dst == "/") {
    task->return_code_ = EBUSY;
    CLIO_CO_RETURN;
  }
  if (dst.size() > src.size() && dst.compare(0, src.size(), src) == 0 &&
      dst[src.size()] == '/') {
    task->return_code_ = EINVAL;  // a directory into its own subtree
    CLIO_CO_RETURN;
  }
  int rc = EBUSY;
  bool is_dir = false;
  // Two-party operation: on contention with a crossing rename/link (EBUSY)
  // everything is rolled back and retried after a random backoff.
  for (int attempt = 0; attempt < 400 && rc == EBUSY; ++attempt) {
    if (attempt > 0) CLIO_CO_AWAIT(clio::run::yield(BackoffUs(attempt)));
    CLIO_FS_RESOLVE(src, se, sp, erc);
    if (erc != 0) {
      rc = erc;
      break;
    }
    CLIO_FS_PARENT(dst, dpe, derc);
    if (derc != 0) {
      rc = derc;
      break;
    }
    is_dir = se.type_ == kFsTypeDir;
    if (sp == dpe.id_ && KeyOf(FsLeaf(src)) == KeyOf(FsLeaf(dst))) {
      CLIO_CO_AWAIT(RespellName(src, dst, sp, se, rc));
    } else if (is_dir) {
      CLIO_CO_AWAIT(RenameDir(src, dst, sp, dpe.id_, se, rc));
    } else {
      CLIO_CO_AWAIT(RenameFile(src, dst, sp, dpe.id_, se, rc));
    }
  }
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Link(clio::run::shared_ptr<LinkTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string target = FsNormPath(task->target_.str());
  const std::string link = FsNormPath(task->link_.str());
  CLIO_FS_RESOLVE(target, te, tp, erc);
  (void)tp;
  if (erc != 0) {
    task->return_code_ = erc;
    CLIO_CO_RETURN;
  }
  if (te.type_ == kFsTypeDir) {
    task->return_code_ = EPERM;  // no hard links to directories
    CLIO_CO_RETURN;
  }
  CLIO_FS_PARENT(link, le, lerc);
  if (lerc != 0) {
    task->return_code_ = lerc;
    CLIO_CO_RETURN;
  }
  const clio::run::u64 id = te.id_;
  // Count the link first: a crash before the name lands over-counts (a
  // leak), never leaves a name whose inode can be destroyed under it.
  FsResp nr;
  CLIO_CO_AWAIT(AddLink(id, std::string(), nr));
  if (nr.rc_ != 0) {
    task->return_code_ = nr.rc_;
    CLIO_CO_RETURN;
  }
  FsReq ins;
  ins.dir_id_ = le.id_;
  ins.leaf_ = FsLeaf(link);
  ins.id_ = id;
  ins.type_ = te.type_;
  ins.flags_ = kInsExcl | kInsNoTagName;  // published below, versioned
  FsResp ir;
  CLIO_CO_AWAIT(TableOp(kTableInsert, ins, ir));
  if (ir.rc_ != 0) {
    // The link stays counted when the name may be on disk.
    if (ir.unsure_ == 0) {
      CLIO_CO_AWAIT(UnlinkInode(id, std::string(), nullptr, kNlinkTakeBack));
    }
    task->return_code_ = ir.rc_;
    CLIO_CO_RETURN;
  }
  // The new name's version: the link count change above, made before the
  // row was visible, so a later change of the name carries a newer one.
  PublishName(clio::cte::core::TagNameOp::kAddName, FsUnpack(id),
              FsTagName(FsLeaf(link), id), std::string(), NameVersionOf(nr));
  KickNameFlush();
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Symlink(clio::run::shared_ptr<SymlinkTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_PARENT(path, pe, perc);
  if (perc != 0) {
    task->return_code_ = perc;
    CLIO_CO_RETURN;
  }
  FsReq r;
  r.dir_id_ = pe.id_;
  r.dir_ = FsParentDir(path);
  r.leaf_ = FsLeaf(path);
  FsResp rr;
  CLIO_CO_AWAIT(CreateEntry(r, kFsTypeSymlink, 0777u, task->target_.str(),
                            kInsExcl, rr));
  task->return_code_ = rr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Readlink(clio::run::shared_ptr<ReadlinkTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_RESOLVE(path, ent, par, erc);
  if (erc != 0) {
    task->return_code_ = erc;
    CLIO_CO_RETURN;
  }
  if (ent.type_ != kFsTypeSymlink) {
    task->return_code_ = EINVAL;
    CLIO_CO_RETURN;
  }
  FsResp sr;
  CLIO_CO_AWAIT(StatRow(par, FsLeaf(path), ent, sr));
  if (sr.rc_ == 0) {
    task->target_ = clio::run::priv::string(CTP_MALLOC, sr.str_);
  }
  task->return_code_ = sr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Attributes
// ===========================================================================

/**
 * Apply attribute request `req` (flags + values; id/dir filled here) to the
 * entry `path` resolves to: a directory's state on its owner, or an inode
 * on its home. Sets `rcv`.
 */
#define CLIO_FS_SETATTR(pathv, req, rcv)                                      \
  do {                                                                        \
    CLIO_FS_RESOLVE(pathv, _e, _p, _erc);                                     \
    (void)_p;                                                                 \
    if (_erc != 0) {                                                          \
      rcv = _erc;                                                             \
      break;                                                                  \
    }                                                                         \
    (req).id_ = _e.id_;                                                       \
    FsResp _ar;                                                               \
    CLIO_CO_AWAIT(CallInodeOwner(kShardInodeSetAttr, req, _ar));              \
    if (_ar.rc_ == 0) RefreshCachedInode((req).id_, _ar.attr_);               \
    rcv = static_cast<int>(_ar.rc_);                                          \
  } while (0)

clio::run::TaskResume Runtime::Utimens(clio::run::shared_ptr<UtimensTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  FsReq r;
  // Same bit layout as the task: bit0/1 explicit atime/mtime, bit2/3 NOW
  // (resolved on the owner so the stamp shares its clock).
  r.flags_ = task->flags_ &
             (kSetAtime | kSetMtime | kSetAtimeNow | kSetMtimeNow);
  if (task->flags_ & kUtimensAccess) {
    r.flags_ = kAccessTouch |
               ((task->flags_ & kUtimensAccessStrict) ? kAccessStrict : 0u);
  }
  r.a_ = task->atime_ns_;
  r.b_ = task->mtime_ns_;
  int rc = 0;
  CLIO_FS_SETATTR(path, r, rc);
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Chown(clio::run::shared_ptr<ChownTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  FsReq r;
  if (task->uid_ != 0xFFFFFFFFu) { r.flags_ |= kSetUid; r.uid_ = task->uid_; }
  if (task->gid_ != 0xFFFFFFFFu) { r.flags_ |= kSetGid; r.gid_ = task->gid_; }
  if (task->mode_ != 0xFFFFFFFFu) { r.flags_ |= kSetMode; r.mode_ = task->mode_; }
  int rc = 0;
  CLIO_FS_SETATTR(path, r, rc);
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Readdir(clio::run::shared_ptr<ReaddirTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Every block of the directory, from this container's cache (a block not
  // cached yet is fetched once from its home, which then keeps it current).
  const std::string dir = FsNormPath(task->path_.str());
  task->entries_ = clio::run::priv::vector<clio::run::priv::string>(CTP_MALLOC);
  task->inos_ = clio::run::priv::vector<clio::run::u64>(CTP_MALLOC);
  task->types_ = clio::run::priv::vector<clio::run::u32>(CTP_MALLOC);
  CLIO_FS_RESOLVE(dir, de, dpar, rc);
  (void)dpar;
  if (rc == 0 && de.type_ != kFsTypeDir) rc = ENOTDIR;
  std::vector<std::pair<std::string, InodeRow>> listing;
  clio::run::u64 newest = 0;
  if (rc == 0) CLIO_CO_AWAIT(CollectDir(de.id_, &listing, &newest, rc));
  task->entries_.reserve(listing.size());
  task->inos_.reserve(listing.size());
  task->types_.reserve(listing.size());
  for (const auto &kv : listing) {
    task->entries_.push_back(
        clio::run::priv::string(CTP_MALLOC, FsJoin(dir, kv.first)));
    task->inos_.push_back(InoFromPacked(kv.second.id_));
    task->types_.push_back(kv.second.type_);
  }
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReaddirRange(
    clio::run::shared_ptr<ReaddirRangeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string dir = FsNormPath(task->path_.str());
  task->entries_ = clio::run::priv::vector<clio::run::priv::string>(CTP_MALLOC);
  task->inos_ = clio::run::priv::vector<clio::run::u64>(CTP_MALLOC);
  task->types_ = clio::run::priv::vector<clio::run::u32>(CTP_MALLOC);
  task->offs_ = clio::run::priv::vector<clio::run::u64>(CTP_MALLOC);
  task->next_off_ = kDirOffEnd;
  CLIO_FS_RESOLVE(dir, de, dpar, rc);
  (void)dpar;
  if (rc == 0 && de.type_ != kFsTypeDir) rc = ENOTDIR;
  std::vector<DirRangeEntry> chunk;
  clio::run::u64 next_off = kDirOffEnd;
  if (rc == 0) {
    CLIO_CO_AWAIT(CollectDirRange(de.id_, task->start_off_,
                                  task->max_entries_, &chunk, &next_off, rc));
  }
  if (rc != 0) {
    // A failed chunk carries nothing: never half a listing that looks whole.
    chunk.clear();
    next_off = kDirOffEnd;
  }
  task->entries_.reserve(chunk.size());
  task->inos_.reserve(chunk.size());
  task->types_.reserve(chunk.size());
  task->offs_.reserve(chunk.size());
  for (const DirRangeEntry &e : chunk) {
    task->entries_.push_back(
        clio::run::priv::string(CTP_MALLOC, FsJoin(dir, e.name_)));
    task->inos_.push_back(InoFromPacked(e.id_));
    task->types_.push_back(e.type_);
    task->offs_.push_back(e.off_);
  }
  task->next_off_ = next_off;
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Extended attributes
// ===========================================================================

clio::run::TaskResume Runtime::InodeXattr(const FsReq &req, FsResp &resp) {
  CLIO_TASK_BODY_BEGIN
  resp.rc_ = 0;
  std::shared_ptr<InodeState> fi = FindInode(req.id_);
  if (fi == nullptr) {
    resp.rc_ = ENOENT;
    CLIO_CO_RETURN;
  }
  clio::cte::core::TagId xtag = SysTagId(&xattr_tag_id_);
  if (xtag.IsNull()) {
    CLIO_CO_AWAIT(ResolveSysTags());
    xtag = SysTagId(&xattr_tag_id_);
    if (xtag.IsNull()) {
      resp.rc_ = EIO;  // ResolveSysTags logged why
      CLIO_CO_RETURN;
    }
  }
  // Serialize this id's read-modify-write (cooperative wait, no lock held
  // across the awaits below).
  for (;;) {
    {
      std::lock_guard<std::mutex> g(xattr_mu_);
      if (xattr_busy_.insert(req.id_).second) break;
    }
    CLIO_CO_AWAIT(clio::run::yield(20));
  }
  const std::string key = XattrKey(req.id_);
  bool may_have = true;
  {
    std::lock_guard<std::mutex> g(meta_mu_);
    may_have = fi->has_xattr_;
  }
  std::vector<std::pair<std::string, std::string>> xa;
  {
    auto s = cte_.AsyncGetBlobSize(xtag, key,
                                   clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(s);
    const clio::run::u32 src = s->GetReturnCode();
    const clio::run::u64 len = src == 0 ? s->size_ : 0;
    clio::run::u32 grc = 0;
    if (src == kCteBlobNotFoundRc && !volume_ok_.load()) {
      resp.rc_ = MissingErrno();  // it may have some
    } else if (src == clio::cte::core::kBlobOwnerDownRc && !may_have) {
      // Nothing to read: the inode's own record, which has copies, says so.
    } else if (src != 0 && src != kCteBlobNotFoundRc) {
      resp.rc_ = ReadErrno(src);  // not "none": a set would drop the others
    }
    if (len > 0) {
      auto *ipc = CLIO_IPC;
      ctp::ipc::FullPtr<char> buf = ipc->AllocateBuffer(len);
      if (!buf.IsNull()) {
        auto g = cte_.AsyncGetBlob(xtag, key, 0, len, 0u,
                                   buf.shm_.template Cast<void>(),
                                   clio::run::PoolQuery::Dynamic());
        CLIO_CO_AWAIT(g);
        grc = g->GetReturnCode();
        if (grc == 0) {
          xa = DeserializeXattrs(buf.ptr_, len);
        } else {
          resp.rc_ = EIO;
        }
        ipc->FreeBuffer(buf);
      } else {
        resp.rc_ = ENOMEM;
      }
    }
    if (resp.rc_ != 0) {
      HLOG(kError, "filesystem: reading the xattrs of inode {} fails: {} "
           "(size rc {}, {} bytes, read rc {})", req.id_, resp.rc_, src, len,
           grc);
    }
  }
  if (resp.rc_ != 0) {
    std::lock_guard<std::mutex> g(xattr_mu_);
    xattr_busy_.erase(req.id_);
    CLIO_CO_RETURN;
  }
  bool store = false;
  const clio::run::u32 xflags = req.flags_ & 0xFFu;
  auto it = std::find_if(xa.begin(), xa.end(),
                         [&](const auto &kv) { return kv.first == req.str_; });
  switch (req.type_) {
    case kXattrGet:
      resp.created_ = it != xa.end() ? 1u : 0u;  // "found"
      if (it != xa.end()) resp.str_ = it->second;
      break;
    case kXattrList:
      for (const auto &kv : xa) {
        resp.str_.append(kv.first);
        resp.str_.push_back('\0');
      }
      break;
    case kXattrSet:
      if (it != xa.end() && (xflags & 0x1u)) {         // XATTR_CREATE
        resp.rc_ = EEXIST;
      } else if (it == xa.end() && (xflags & 0x2u)) {  // XATTR_REPLACE
        resp.rc_ = ENODATA;
      } else {
        if (it != xa.end()) it->second = req.str2_;
        else xa.emplace_back(req.str_, req.str2_);
        store = true;
      }
      break;
    case kXattrRemove:
      if (it == xa.end()) {
        resp.rc_ = ENODATA;
      } else {
        xa.erase(it);
        store = true;
      }
      break;
    default:
      resp.rc_ = EINVAL;
      break;
  }
  if (store && InodeOwner(req.id_) != container_id_) {
    resp.rc_ = kFsNotOwnerYet;  // the home is back: it does the whole of it
    store = false;
  }
  if (store) {
    // Removing the last one leaves a record that says "none": with the blob
    // deleted, a stand-in for its owner cannot tell that from a lost copy.
    const std::string payload = xa.empty() ? kNoXattrs : SerializeXattrs(xa);
    auto *ipc = CLIO_IPC;
    ctp::ipc::FullPtr<char> buf = ipc->AllocateBuffer(payload.size());
    if (buf.IsNull()) {
      resp.rc_ = EIO;
    } else {
      std::memcpy(buf.ptr_, payload.data(), payload.size());
      // A metadata record like the inode's (#1144): on a non-volatile
      // tier before the change is acknowledged. Placed by default it sat
      // in RAM, and a crash of its node lost every xattr of the file.
      clio::cte::core::Context xctx;
      xctx.op_flags_ |= clio::cte::core::Context::kMetaBlob;
      // Decided once, before the await (see PutBlockCte).
      const bool asked_volatile = inode_volatile_only_;
      xctx.min_persistence_level_ = asked_volatile ? 0 : 1;
      auto p = cte_.AsyncPutBlob(xtag, key, 0, payload.size(),
                                 buf.shm_.template Cast<void>(), -1.0f,
                                 xctx, clio::cte::core::kCtePutReplace,
                                 clio::run::PoolQuery::Dynamic());
      CLIO_CO_AWAIT(p);
      if (p->GetReturnCode() != 0 && !asked_volatile &&
          !persistent_volume_) {
        // A volume configured volatile: RAM is where its metadata lives.
        // On a persistent one the setxattr fails below instead: an xattr
        // acknowledged from RAM is lost on restart, and no fsync covers
        // it (#1622).
        xctx.min_persistence_level_ = 0;
        p = cte_.AsyncPutBlob(xtag, key, 0, payload.size(),
                              buf.shm_.template Cast<void>(), -1.0f, xctx,
                              clio::cte::core::kCtePutReplace,
                              clio::run::PoolQuery::Dynamic());
        CLIO_CO_AWAIT(p);
      }
      if (p->GetReturnCode() != 0) {
        const clio::run::u32 prc = p->GetReturnCode();
        resp.rc_ = clio::cte::core::PutRcIsNoSpace(prc) ? ENOSPC : EIO;
        HLOG(kError, "filesystem: storing the xattrs of inode {} failed "
             "(rc {}); the setxattr fails {}", req.id_, prc,
             resp.rc_ == ENOSPC ? "ENOSPC" : "EIO");
      }
      ipc->FreeBuffer(buf);
    }
    if (resp.rc_ == 0) {
      std::lock_guard<std::mutex> g(meta_mu_);
      fi->has_xattr_ = true;
      fi->ctime_ = LaterStamp(fi->ctime_, clio::cte::core::GetWallTimeNs());
      LogInode(*fi);
    }
  }
  {
    std::lock_guard<std::mutex> g(xattr_mu_);
    xattr_busy_.erase(req.id_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Run xattr sub-op `subop` on `pathv` (name/value/flags from the task) on
 * the owner of the entry's attributes; leaves the response in `xr`.
 */
#define CLIO_FS_XATTR(pathv, subop, namev, valuev, flagsv, xr)                \
  FsResp xr;                                                                  \
  do {                                                                        \
    CLIO_FS_RESOLVE(pathv, _e, _p, _erc);                                     \
    (void)_p;                                                                 \
    if (_erc != 0) {                                                          \
      xr.rc_ = static_cast<clio::run::u32>(_erc);                             \
      break;                                                                  \
    }                                                                         \
    FsReq _xq;                                                                \
    _xq.id_ = _e.id_;                                                         \
    _xq.type_ = (subop);                                                      \
    _xq.str_ = (namev);                                                       \
    _xq.str2_ = (valuev);                                                     \
    _xq.flags_ = (flagsv) & 0xFFu;                                            \
    CLIO_CO_AWAIT(CallInodeOwner(kShardInodeXattr, _xq, xr));                 \
  } while (0)

clio::run::TaskResume Runtime::Setxattr(clio::run::shared_ptr<SetxattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_XATTR(path, kXattrSet, task->name_.str(), task->value_.str(),
                task->flags_, xr);
  task->return_code_ = xr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Getxattr(clio::run::shared_ptr<GetxattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_XATTR(path, kXattrGet, task->name_.str(), std::string(), 0u, xr);
  task->found_ = xr.created_;
  if (xr.rc_ == 0 && xr.created_) {
    task->value_ = clio::run::priv::string(CTP_MALLOC, xr.str_);
  }
  task->return_code_ = xr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Listxattr(clio::run::shared_ptr<ListxattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_XATTR(path, kXattrList, std::string(), std::string(), 0u, xr);
  task->names_ = clio::run::priv::string(CTP_MALLOC, xr.str_);
  task->return_code_ = xr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Removexattr(
    clio::run::shared_ptr<RemovexattrTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const std::string path = FsNormPath(task->path_.str());
  CLIO_FS_XATTR(path, kXattrRemove, task->name_.str(), std::string(), 0u, xr);
  task->return_code_ = xr.rc_;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Deferred-append pipeline handlers
// ===========================================================================





#undef CLIO_FS_LOOKUP
#undef CLIO_FS_RESOLVE
#undef CLIO_FS_PARENT
#undef CLIO_FS_SETATTR
#undef CLIO_FS_XATTR

}  // namespace clio::cte::hash_fs

// Define ChiMod entry points (alloc/new/name/destroy) so the runtime's module
// manager can dlopen and instantiate this chimod.
CLIO_TASK_CC(clio::cte::hash_fs::Runtime)
