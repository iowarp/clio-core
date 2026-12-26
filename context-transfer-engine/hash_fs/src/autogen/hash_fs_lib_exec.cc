/**
 * Container virtual API dispatch for the filesystem ChiMod (Run / Save / Load /
 * NewTask / Aggregate), switch-case over Method ids. Hand-maintained to match
 * clio_mod.yaml + hash_fs_methods.h (mirrors compressor's
 * autogen/compressor_lib_exec.cc — no clio_repo.yaml in-tree).
 */
#include "clio_cte/hash_fs/hash_fs_runtime.h"
#include "clio_cte/hash_fs/autogen/hash_fs_methods.h"
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/task.h>

namespace clio::cte::hash_fs {

// One case body per (function, method). FN is the archive/op expression using
// the typed_task; declared once to keep the 12 dispatch functions in sync.
#define CLIO_FS_FOR_EACH_METHOD(X)        \
  X(kCreate, CreateTask, Create)          \
  X(kDestroy, DestroyTask, Destroy)       \
  X(kMonitor, MonitorTask, Monitor)       \
  X(kOpen, OpenTask, Open)                \
  X(kClose, CloseTask, Close)             \
  X(kMultiCreate, MultiCreateTask, MultiCreate) \
  X(kAdvanceSize, AdvanceSizeTask, AdvanceSize) \
  X(kIdentifyRange, IdentifyRangeTask, IdentifyRange) \
  X(kCommitRange, CommitRangeTask, CommitRange) \
  X(kShardOp, ShardOpTask, ShardOp)       \
  X(kSyncMeta, SyncMetaTask, SyncMeta)    \
  X(kRead, ReadTask, Read)                \
  X(kWrite, WriteTask, Write)             \
  X(kGetattr, GetattrTask, Getattr)       \
  X(kTruncate, TruncateTask, Truncate)    \
  X(kReaddir, ReaddirTask, Readdir)       \
  X(kReaddirRange, ReaddirRangeTask, ReaddirRange) \
  X(kMkdir, MkdirTask, Mkdir)             \
  X(kRmdir, RmdirTask, Rmdir)             \
  X(kUnlink, UnlinkTask, Unlink)          \
  X(kRename, RenameTask, Rename)          \
  X(kLink, LinkTask, Link)                \
  X(kStatSize, StatSizeTask, StatSize)    \
  X(kUtimens, UtimensTask, Utimens)   \
  X(kSymlink, SymlinkTask, Symlink)   \
  X(kReadlink, ReadlinkTask, Readlink)   \
  X(kSetxattr, SetxattrTask, Setxattr)   \
  X(kGetxattr, GetxattrTask, Getxattr)   \
  X(kListxattr, ListxattrTask, Listxattr)   \
  X(kRemovexattr, RemovexattrTask, Removexattr)   \
  X(kChown, ChownTask, Chown)             \
  X(kLease, LeaseTask, Lease)             \
  X(kLeasePoll, LeasePollTask, LeasePoll)

void Runtime::Init(const clio::run::PoolId &pool_id, const std::string &pool_name,
                   clio::run::u32 container_id) {
  clio::run::Container::Init(pool_id, pool_name, container_id);
  DefineModel(Method::kMaxMethodId);
  SetMethodNames(Method::GetMethodNames());
}

void Runtime::Restart(const clio::run::PoolId &pool_id,
                      const std::string &pool_name,
                      clio::run::u32 container_id) {
  is_restart_ = true;
  Init(pool_id, pool_name, container_id);
}

clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

clio::run::TaskResume Runtime::Run(clio::run::u32 method,
                             clio::run::shared_ptr<clio::run::Task> task_ptr) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u64 mt_t0 = MethodClockUs();
  clio::run::u64 mt_t1 = 0;
  // No changes before the volume's version is known, and nothing at all while
  // another build serves the volume too (fs_volume.cc).
  if (!volume_ok_.load(std::memory_order_acquire) || OtherBuildServes()) {
    int err = 0;
    CLIO_CO_AWAIT(AwaitVolume(method, task_ptr, err));
    if (err != 0) {
      FailTask(method, task_ptr, err);
      CLIO_CO_RETURN;
    }
  }
  // Revoke-before-ack (fs_lease.h): a change this task made, or applied to
  // a cached copy, is acknowledged only once the daemons holding leases on
  // it acked their revokes or the leases ran out.
  switch (method) {
#define X(MID, TASK, HANDLER)                                       \
    case Method::MID: {                                             \
      auto &typed = task_ptr.template Cast<TASK>();                 \
      CLIO_CO_AWAIT(HANDLER(typed));                                \
      break;                                                        \
    }
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      break;
  }
  mt_t1 = MethodClockUs();
  {
    std::vector<clio::run::u64> owed = TakeTaskRevokes(task_ptr.get());
    if (!owed.empty() && AcksAfterRevokes(method, task_ptr)) {
      CLIO_CO_AWAIT(AwaitRevokes(std::move(owed), task_ptr->task_id_.pid_,
                                 task_ptr->task_id_.node_id_));
    }
  }
  {
    const clio::run::u32 key =
        method == Method::kShardOp
            ? 100 + task_ptr.template Cast<ShardOpTask>()->op_
            : method;
    RecordMethodTime(key, mt_t1 - mt_t0, MethodClockUs() - mt_t1,
                     container_id_);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::SaveTask(clio::run::u32 method, clio::run::SaveTaskArchive &archive,
                       clio::run::shared_ptr<clio::run::Task> &task_ptr) {
  switch (method) {
#define X(MID, TASK, HANDLER)                                  \
    case Method::MID:                                          \
      archive << *task_ptr.template Cast<TASK>();              \
      break;
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      break;
  }
}

void Runtime::LoadTask(clio::run::u32 method, clio::run::LoadTaskArchive &archive,
                       clio::run::shared_ptr<clio::run::Task> &task_ptr) {
  switch (method) {
#define X(MID, TASK, HANDLER)                                  \
    case Method::MID:                                          \
      archive >> *task_ptr.template Cast<TASK>();              \
      break;
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      break;
  }
}

clio::run::shared_ptr<clio::run::Task> Runtime::AllocLoadTask(
    clio::run::u32 method, clio::run::LoadTaskArchive &archive) {
  clio::run::shared_ptr<clio::run::Task> task_ptr = NewTask(method);
  if (!task_ptr.IsNull()) {
    LoadTask(method, archive, task_ptr);
  }
  return task_ptr;
}

void Runtime::LocalLoadTask(clio::run::u32 method, clio::run::DefaultLoadArchive &archive,
                            clio::run::shared_ptr<clio::run::Task> &task_ptr) {
  switch (method) {
#define X(MID, TASK, HANDLER)                                  \
    case Method::MID:                                          \
      archive >> *task_ptr.template Cast<TASK>();              \
      break;
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      break;
  }
}

clio::run::shared_ptr<clio::run::Task> Runtime::LocalAllocLoadTask(
    clio::run::u32 method, clio::run::DefaultLoadArchive &archive) {
  clio::run::shared_ptr<clio::run::Task> task_ptr = NewTask(method);
  if (!task_ptr.IsNull()) {
    LocalLoadTask(method, archive, task_ptr);
  }
  return task_ptr;
}

void Runtime::LocalSaveTask(clio::run::u32 method, clio::run::DefaultSaveArchive &archive,
                            clio::run::shared_ptr<clio::run::Task> &task_ptr) {
  switch (method) {
#define X(MID, TASK, HANDLER)                                  \
    case Method::MID:                                          \
      archive << *task_ptr.template Cast<TASK>();              \
      break;
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      break;
  }
}

clio::run::shared_ptr<clio::run::Task> Runtime::NewCopyTask(
    clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task_ptr, bool deep) {
  auto *ipc_manager = CLIO_IPC;
  if (!ipc_manager) {
    return clio::run::shared_ptr<clio::run::Task>();
  }
  (void)deep;
  switch (method) {
#define X(MID, TASK, HANDLER)                                            \
    case Method::MID: {                                                  \
      auto new_task = ipc_manager->NewTask<TASK>();                      \
      if (!new_task.IsNull()) {                                          \
        new_task->Copy(ctp::ipc::FullPtr<TASK>(                          \
            orig_task_ptr.template Cast<TASK>().get()));                 \
        return new_task.template Cast<clio::run::Task>();                \
      }                                                                  \
      break;                                                             \
    }
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default: {
      auto new_task = ipc_manager->NewTask<clio::run::Task>();
      if (!new_task.IsNull()) {
        new_task->Copy(ctp::ipc::FullPtr<clio::run::Task>(orig_task_ptr.get()));
        return new_task;
      }
      break;
    }
  }
  return clio::run::shared_ptr<clio::run::Task>();
}

clio::run::shared_ptr<clio::run::Task> Runtime::NewTask(clio::run::u32 method) {
  auto *ipc_manager = CLIO_IPC;
  if (!ipc_manager) {
    return clio::run::shared_ptr<clio::run::Task>();
  }
  switch (method) {
#define X(MID, TASK, HANDLER)                                  \
    case Method::MID:                                          \
      return ipc_manager->NewTask<TASK>().template Cast<clio::run::Task>();
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      return clio::run::shared_ptr<clio::run::Task>();
  }
}

/**
 * Merge a single remote replica's result into the originating task.
 *
 * Every filesystem task goes to exactly ONE container (the hash-chosen owner
 * of the state it touches), so "aggregating" its reply is taking the
 * replica's fields wholesale. The
 * task types define no AggregateOut of their own, and the base one moves
 * only a nonzero return code: a task answered by another node came back
 * with every OUT field at its default (mkdir reported ENOENT for a
 * directory it had just created, readdir came back empty). The copy also
 * overwrites the base fields, so the originating task's identity (the ids
 * and query its completion and reply routing key off) is restored after.
 * @param orig    the task the local runtime is completing
 * @param replica the reply deserialized from the remote container
 */
template <typename TaskT>
static void TakeReplicaResult(clio::run::shared_ptr<clio::run::Task> &orig,
                              const clio::run::shared_ptr<clio::run::Task> &replica) {
  auto dst = orig.template Cast<TaskT>();
  const clio::run::PoolId pool_id = dst->pool_id_;
  const clio::run::TaskId task_id = dst->task_id_;
  const clio::run::PoolQuery pool_query = dst->pool_query_;
  const clio::run::u32 method = dst->method_;
  const auto task_flags = dst->task_flags_;
  const double period_ns = dst->period_ns_;
  const auto task_group = dst->task_group_;
  dst->Copy(ctp::ipc::FullPtr<TaskT>(replica.template Cast<TaskT>().get()));
  dst->pool_id_ = pool_id;
  dst->task_id_ = task_id;
  dst->pool_query_ = pool_query;
  dst->method_ = method;
  dst->task_flags_ = task_flags;
  dst->period_ns_ = period_ns;
  dst->task_group_ = task_group;
}

/**
 * Monitor is the exception: it can be sent to all containers, and each one's
 * answer must stay (results_ is keyed by container), not only the last.
 * @param orig    the task the local runtime is completing
 * @param replica the reply deserialized from the remote container
 */
template <>
void TakeReplicaResult<MonitorTask>(
    clio::run::shared_ptr<clio::run::Task> &orig,
    const clio::run::shared_ptr<clio::run::Task> &replica) {
  orig.Cast<MonitorTask>()->AggregateOut(
      ctp::ipc::FullPtr<clio::run::Task>(replica.get()));
}

void Runtime::AggregateOut(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &orig_task,
                           const clio::run::shared_ptr<clio::run::Task> &replica_task) {
  switch (method) {
#define X(MID, TASK, HANDLER)                                            \
    case Method::MID:                                                    \
      TakeReplicaResult<TASK>(orig_task, replica_task);                  \
      break;
    CLIO_FS_FOR_EACH_METHOD(X)
#undef X
    default:
      orig_task->AggregateOut(
          ctp::ipc::FullPtr<clio::run::Task>(replica_task.get()));
      break;
  }
}

void Runtime::AggregateIn(clio::run::u32 method, clio::run::shared_ptr<clio::run::Task> &agg_task,
                          const clio::run::shared_ptr<clio::run::Task> &member_task) {
  // IdentifyRange is the one ManyToOne collective: the aggregate lists
  // every member. Every other aggregate is a copy of its first member.
  if (method == Method::kIdentifyRange) {
    auto &typed = agg_task.template Cast<IdentifyRangeTask>();
    typed->AggregateIn(ctp::ipc::FullPtr<clio::run::Task>(member_task.get()));
  }
}

#undef CLIO_FS_FOR_EACH_METHOD

}  // namespace clio::cte::hash_fs
