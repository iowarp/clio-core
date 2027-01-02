/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file single_fs_tasks.h
 * Tasks of the single_fs chimod: the pool's configuration, Create/Destroy,
 * and OpTask, which carries one filesystem operation (SingleFsOp) to the
 * container that owns the namespace.
 */

#ifndef CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_
#define CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_

#include <clio_runtime/admin/admin_tasks.h>
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/task.h>
#include <clio_cte/single_fs/autogen/single_fs_methods.h>

#include <cstring>
#include <string>
#include <vector>

namespace clio::cte::single_fs {

/** The default name of a single_fs pool. */
static constexpr const char *kSingleFsPoolName = "clio_cte_single_fs";

/** A pool's configuration (compose `config:` keys in parentheses). */
struct SingleFsConfig {
  static constexpr const char *chimod_lib_name = "clio_cte_single_fs";
  clio::run::PoolId core_pool_id_;   ///< CTE core pool (next_pool_id)
  std::string fs_name_;              ///< tag prefix (fs_name; default: pool)
  clio::run::u64 cache_mb_ = 256;    ///< item cache budget (cache_mb)
  clio::run::u32 flush_ms_ = 100;    ///< journal flush period (flush_ms)
  clio::run::u32 writeback_ms_ = 1000;  ///< write-back period (writeback_ms)
  clio::run::u32 stats_s_ = 0;       ///< stats log period, 0 off (stats_s)
  /** Convert a store of the first single_fs builds at mount (convert_old);
   *  there is no way back. 0: the mount refuses such a store. */
  clio::run::u32 convert_old_ = 0;
  /** Pages to load ahead of many small reads that move through one file
   *  together, 0 off (read_ahead_pages). */
  clio::run::u32 read_ahead_pages_ = 32;

  SingleFsConfig() : core_pool_id_(512, 0) {}
  SingleFsConfig(const clio::run::PoolId &pool_id, const SingleFsConfig &o)
      : core_pool_id_(o.core_pool_id_), fs_name_(o.fs_name_),
        cache_mb_(o.cache_mb_), flush_ms_(o.flush_ms_),
        writeback_ms_(o.writeback_ms_), stats_s_(o.stats_s_),
        convert_old_(o.convert_old_),
        read_ahead_pages_(o.read_ahead_pages_) {
    (void)pool_id;
  }

  template <class Archive>
  void serialize(Archive &ar) {
    ar(core_pool_id_, fs_name_, cache_mb_, flush_ms_, writeback_ms_,
       stats_s_, convert_old_, read_ahead_pages_);
  }

  /** Load configuration from the compose entry's `config:` block. */
  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    if (pool_config.config_.empty()) return;
    try {
      YAML::Node n = YAML::Load(pool_config.config_);
      if (n["next_pool_id"]) {
        const std::string s = n["next_pool_id"].as<std::string>();
        const auto dot = s.find('.');
        if (dot != std::string::npos) {
          core_pool_id_ = clio::run::PoolId(
              static_cast<clio::run::u32>(std::stoul(s.substr(0, dot))),
              static_cast<clio::run::u32>(std::stoul(s.substr(dot + 1))));
        }
      }
      if (n["fs_name"]) fs_name_ = n["fs_name"].as<std::string>();
      if (n["cache_mb"]) cache_mb_ = n["cache_mb"].as<clio::run::u64>();
      if (n["flush_ms"]) flush_ms_ = n["flush_ms"].as<clio::run::u32>();
      if (n["writeback_ms"]) {
        writeback_ms_ = n["writeback_ms"].as<clio::run::u32>();
      }
      if (n["stats_s"]) stats_s_ = n["stats_s"].as<clio::run::u32>();
      if (n["convert_old"]) {
        convert_old_ = n["convert_old"].as<bool>() ? 1 : 0;
      }
      if (n["read_ahead_pages"]) {
        read_ahead_pages_ = n["read_ahead_pages"].as<clio::run::u32>();
      }
    } catch (...) {
      // Unparseable keys keep their defaults.
    }
  }
};

using CreateTask = clio::run::admin::GetOrCreatePoolTask<SingleFsConfig>;

struct DestroyTask : public clio::run::Task {
  DestroyTask() : clio::run::Task() {}
  explicit DestroyTask(const clio::run::TaskId &task_id,
                       const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDestroy) {}
  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
  }
  void Copy(const ctp::ipc::FullPtr<DestroyTask> &other) {
    Task::Copy(other.template Cast<clio::run::Task>());
  }
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

using MonitorTask = clio::run::admin::MonitorTask;

// Values of single_fs::Fs the client needs without linking the engine
// (checked against fs.h/types.h in single_fs_runtime.cc).
inline constexpr clio::run::u64 kOpRootIno = 1;      ///< kRootIno
inline constexpr clio::run::u32 kOpTypeFile = 1;     ///< kTypeFile
inline constexpr clio::run::u32 kOpTypeDir = 2;      ///< kTypeDir
inline constexpr clio::run::u32 kOpTypeSymlink = 3;  ///< kTypeSymlink
inline constexpr clio::run::u32 kOpSetMode = 1;      ///< kSetMode
inline constexpr clio::run::u32 kOpSetUid = 2;       ///< kSetUid
inline constexpr clio::run::u32 kOpSetGid = 4;       ///< kSetGid
inline constexpr clio::run::u32 kOpSetSize = 8;      ///< kSetSize
inline constexpr clio::run::u32 kOpSetAtime = 16;    ///< kSetAtime
inline constexpr clio::run::u32 kOpSetMtime = 32;    ///< kSetMtime

/** The operation an OpTask carries (one per single_fs::Fs entry point). */
enum class SingleFsOp : clio::run::u32 {
  kLookup = 0,     ///< parent_, name_ -> attr
  kForget,         ///< ino_, n_
  kGetAttr,        ///< ino_ -> attr
  kCreate,         ///< parent_, name_, type_, mode_, uid_, gid_, data_
                   ///< (symlink target), flags_ (1: excl) -> attr, created_
  kLink,           ///< ino_, parent_, name_ -> attr
  kUnlink,         ///< parent_, name_
  kRmdir,          ///< parent_, name_
  kRename,         ///< parent_, name_, parent2_, name2_, flags_
  kSetAttr,        ///< ino_, flags_ (kSet* mask), attr in -> attr
  kReadlink,       ///< ino_ -> data_
  kReaddir,        ///< ino_, off_ (cookie after), n_ (max) -> data_ (DirItems)
  kSetXattr,       ///< ino_, name_, data_, flags_
  kGetXattr,       ///< ino_ (0: the path name2_), name_ -> data_
  kListXattr,      ///< ino_ -> data_
  kRemoveXattr,    ///< ino_, name_
  kOpen,           ///< ino_, flags_ -> lost_seen_, mount_
  kRelease,        ///< ino_, flags_ (1: also kFlush, for a handle's
                   ///< lost_seen_ -> lost_seen_, mount_)
  kRead,           ///< ino_, off_, n_ -> data_, result_ (bytes)
  kWrite,          ///< ino_, off_, data_ -> result_ (bytes)
  kAppend,         ///< ino_, data_ -> result_ (bytes)
  kAllocate,       ///< ino_, off_ (end)
  kFsync,          ///< ino_, flags_ (1: lost_seen_ is a handle's), lost_seen_
                   ///< -> lost_seen_, mount_
  kFlush,          ///< as kFsync
  kResolve,        ///< name_ (a path from the root) -> attr
  kOpenPath,       ///< name_ (a path from the root), flags_ (open flags),
                   ///< mode_, uid_, gid_ -> attr, lost_seen_, mount_,
                   ///< foreign_
  kWatch,          ///< off_ (last stamp seen; 0: the first call), n_ (ms to
                   ///< wait) -> result_ (last stamp), data_ (ids of files
                   ///< whose data others changed since, 8 bytes each; the
                   ///< id 0: any file)
  kSpace,          ///< -> attr (size: bytes in all), result_ (bytes free)
};

/** Attributes as single_fs reports them (single_fs::Attr on the wire). */
struct OpAttr {
  clio::run::u64 ino = 0;
  clio::run::u32 type = 0;
  clio::run::u32 mode = 0;
  clio::run::u32 uid = 0;
  clio::run::u32 gid = 0;
  clio::run::u32 nlink = 0;
  clio::run::u64 size = 0;
  clio::run::u64 atime = 0;
  clio::run::u64 mtime = 0;
  clio::run::u64 ctime = 0;
  template <class Ar>
  void serialize(Ar &ar) {
    ar(ino, type, mode, uid, gid, nlink, size, atime, mtime, ctime);
  }
};

/** Append a readdir entry to an OpTask's data_ encoding. */
inline void EncodeDirItem(std::string *out, clio::run::u64 ino,
                          clio::run::u32 type, clio::run::u64 cookie,
                          const std::string &name) {
  const clio::run::u32 len = static_cast<clio::run::u32>(name.size());
  out->append(reinterpret_cast<const char *>(&ino), sizeof(ino));
  out->append(reinterpret_cast<const char *>(&type), sizeof(type));
  out->append(reinterpret_cast<const char *>(&cookie), sizeof(cookie));
  out->append(reinterpret_cast<const char *>(&len), sizeof(len));
  out->append(name);
}

/** One decoded readdir entry. */
struct OpDirItem {
  clio::run::u64 ino = 0;
  clio::run::u32 type = 0;
  clio::run::u64 cookie = 0;
  std::string name;
};

/** Decode the readdir entries EncodeDirItem wrote. */
inline std::vector<OpDirItem> DecodeDirItems(const std::string &in) {
  std::vector<OpDirItem> out;
  size_t p = 0;
  constexpr size_t kHead = 8 + 4 + 8 + 4;
  while (p + kHead <= in.size()) {
    OpDirItem d;
    clio::run::u32 len = 0;
    std::memcpy(&d.ino, in.data() + p, 8);
    std::memcpy(&d.type, in.data() + p + 8, 4);
    std::memcpy(&d.cookie, in.data() + p + 12, 8);
    std::memcpy(&len, in.data() + p + 20, 4);
    p += kHead;
    if (p + len > in.size()) break;
    d.name.assign(in.data() + p, len);
    p += len;
    out.push_back(std::move(d));
  }
  return out;
}

/**
 * One filesystem operation. The return code is 0 or an errno; result_ holds
 * a byte count for read/write/append.
 */
struct OpTask : public clio::run::Task {
  IN clio::run::u32 op_;
  IN clio::run::u64 ino_;
  IN clio::run::u64 parent_;
  IN clio::run::u64 parent2_;
  IN clio::run::u64 off_;
  IN clio::run::u64 n_;
  IN clio::run::u32 type_;
  IN clio::run::u32 mode_;
  IN clio::run::u32 uid_;
  IN clio::run::u32 gid_;
  IN clio::run::u32 flags_;
  IN clio::run::priv::string name_;
  IN clio::run::priv::string name2_;
  INOUT clio::run::priv::string data_;  ///< write/xattr payload; read result
  /** The bytes of a larger read or write, beside the message rather than in
   *  it (a message is copied several times on its way); 0 of them: data_. */
  IN ctp::ipc::ShmPtr<> bulk_;
  IN clio::run::u64 bulk_n_;
  INOUT OpAttr attr_;                   ///< setattr input; attributes out
  /** A handle's data-loss counter (Fs::SampleLost, Fs::Fsync). */
  INOUT clio::run::u64 lost_seen_;
  /** Which mount of the filesystem answered: it changes when the runtime
   *  was restarted. */
  OUT clio::run::u64 mount_;
  OUT clio::run::i64 result_;
  OUT clio::run::u32 created_;
  /** An open: DataMark::ForeignTo the caller. */
  OUT clio::run::u64 foreign_;

  OpTask()
      : clio::run::Task(), op_(0), ino_(0), parent_(0), parent2_(0), off_(0),
        n_(0), type_(0), mode_(0), uid_(0), gid_(0), flags_(0),
        name_(CTP_MALLOC), name2_(CTP_MALLOC), data_(CTP_MALLOC),
        bulk_(ctp::ipc::ShmPtr<>::GetNull()), bulk_n_(0),
        lost_seen_(0), mount_(0), result_(0), created_(0),
        foreign_(0) {}

  explicit OpTask(const clio::run::TaskId &task_id,
                  const clio::run::PoolId &pool_id,
                  const clio::run::PoolQuery &pool_query, SingleFsOp op)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kOp),
        op_(static_cast<clio::run::u32>(op)), ino_(0), parent_(0),
        parent2_(0), off_(0), n_(0), type_(0), mode_(0), uid_(0), gid_(0),
        flags_(0), name_(CTP_MALLOC), name2_(CTP_MALLOC), data_(CTP_MALLOC),
        bulk_(ctp::ipc::ShmPtr<>::GetNull()), bulk_n_(0),
        lost_seen_(0), mount_(0), result_(0), created_(0),
        foreign_(0) {}

  /** Frees bulk_ if it is this task's own: the client's staging buffer, or
   *  the copy a receiver made of bytes that came over a socket. */
  ~OpTask() {
    if (!task_flags_.Any(TASK_DATA_OWNER) || bulk_.IsNull()) return;
    auto *ipc = CLIO_CPU_IPC;
    if (ipc != nullptr) ipc->FreeBuffer(bulk_.template Cast<char>());
  }

  /** @return whether the bytes in bulk_ go to the server (else: come back) */
  bool BulkIsInput() const {
    return op_ != static_cast<clio::run::u32>(SingleFsOp::kRead);
  }

  void Copy(const ctp::ipc::FullPtr<OpTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    op_ = o->op_; ino_ = o->ino_; parent_ = o->parent_;
    parent2_ = o->parent2_; off_ = o->off_; n_ = o->n_; type_ = o->type_;
    mode_ = o->mode_; uid_ = o->uid_; gid_ = o->gid_; flags_ = o->flags_;
    name_ = o->name_; name2_ = o->name2_; data_ = o->data_;
    bulk_ = o->bulk_; bulk_n_ = o->bulk_n_;
    attr_ = o->attr_; lost_seen_ = o->lost_seen_; mount_ = o->mount_;
    result_ = o->result_; created_ = o->created_;
    foreign_ = o->foreign_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    Task::AggregateOut(other_base);
    auto o = other_base.template Cast<OpTask>();
    data_ = o->data_; attr_ = o->attr_; result_ = o->result_;
    created_ = o->created_; lost_seen_ = o->lost_seen_; mount_ = o->mount_;
    foreign_ = o->foreign_;
  }

  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(op_, ino_, parent_, parent2_, off_, n_, type_, mode_, uid_, gid_,
       flags_, name_, name2_, data_, attr_, lost_seen_, bulk_, bulk_n_);
    if (bulk_n_ != 0) {
      ar.bulk(bulk_, bulk_n_, BulkIsInput() ? BULK_XFER : BULK_EXPOSE);
    }
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(data_, attr_, lost_seen_, mount_, result_, created_, foreign_);
    // bulk_ itself stays out: each side has its own buffer.
    if (bulk_n_ != 0 && !BulkIsInput()) ar.bulk(bulk_, bulk_n_, BULK_XFER);
  }
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_SINGLE_FS_TASKS_H_
