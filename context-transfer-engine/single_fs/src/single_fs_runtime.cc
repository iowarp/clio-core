/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file single_fs_runtime.cc
 * The single_fs container: Create mounts the pool's filesystem, Op runs one
 * operation on it, Destroy unmounts it. Fs calls block on the CTE core, so
 * they run on the executor while the task yields its worker.
 */

#include <clio_cte/single_fs/single_fs_runtime.h>

#include <cerrno>
#include <chrono>

#include <clio_ctp/util/logging.h>

namespace clio::cte::single_fs {

// ---- Executor ---------------------------------------------------------------

void Executor::Start(size_t n) {
  std::lock_guard<std::mutex> g(mu_);
  if (!threads_.empty()) return;
  stop_ = false;
  for (size_t i = 0; i < n; ++i) {
    threads_.emplace_back([this] {
      for (;;) {
        std::function<void()> job;
        {
          std::unique_lock<std::mutex> l(mu_);
          cv_.wait(l, [this] { return stop_ || !jobs_.empty(); });
          if (jobs_.empty()) return;  // stopping, and nothing left
          job = std::move(jobs_.front());
          jobs_.pop_front();
        }
        job();
      }
    });
  }
}

void Executor::Stop() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto &t : threads_) {
    if (t.joinable()) t.join();
  }
  threads_.clear();
}

void Executor::Submit(std::function<void()> job) {
  {
    std::lock_guard<std::mutex> g(mu_);
    jobs_.push_back(std::move(job));
  }
  cv_.notify_one();
}

static_assert(kOpRootIno == kRootIno && kOpTypeFile == kTypeFile &&
                  kOpTypeDir == kTypeDir && kOpTypeSymlink == kTypeSymlink,
              "single_fs_tasks.h constants must match types.h");
static_assert(kOpSetMode == kSetMode && kOpSetUid == kSetUid &&
                  kOpSetGid == kSetGid && kOpSetSize == kSetSize &&
                  kOpSetAtime == kSetAtime && kOpSetMtime == kSetMtime,
              "single_fs_tasks.h constants must match fs.h");

namespace {

/** Executor threads: Fs calls are short, but each may wait on the core. */
constexpr size_t kExecThreads = 16;
/** How long a waiting task sleeps between checks (us). */
constexpr double kPollUs = 20.0;

OpAttr ToWire(const Attr &a) {
  OpAttr o;
  o.ino = a.ino; o.type = a.type; o.mode = a.mode; o.uid = a.uid;
  o.gid = a.gid; o.nlink = a.nlink; o.size = a.size; o.atime = a.atime;
  o.mtime = a.mtime; o.ctime = a.ctime;
  return o;
}

Attr FromWire(const OpAttr &o) {
  Attr a;
  a.ino = o.ino; a.type = o.type; a.mode = o.mode; a.uid = o.uid;
  a.gid = o.gid; a.nlink = o.nlink; a.size = o.size; a.atime = o.atime;
  a.mtime = o.mtime; a.ctime = o.ctime;
  return a;
}

}  // namespace

clio::run::u64 Runtime::GetWorkRemaining() const { return 0; }

Runtime::~Runtime() {
  exec_.Stop();
  // Destroy unmounts. A container destroyed without it (runtime teardown)
  // cannot write back: the core may already be gone, and its calls would
  // block the teardown. Fs's destructor would unmount, so the object is
  // left to the process exit; the journal makes what was committed
  // recoverable at the next mount.
  if (fs_ && !unmounted_) (void)fs_.release();
}

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  config_ = task->GetParams();
  // One namespace, one owner: container 0 mounts it and clients route every
  // operation there (PoolQuery::DirectId(0)). Other containers of a
  // multi-node pool stay empty.
  if (container_id_ != 0) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  Options opt;
  opt.core = config_.core_pool_id_;
  opt.name = config_.fs_name_.empty() ? pool_name_ : config_.fs_name_;
  opt.cache_bytes = static_cast<size_t>(config_.cache_mb_) << 20;
  opt.flush_ms = config_.flush_ms_;
  opt.writeback_ms = config_.writeback_ms_;
  opt.stats_s = config_.stats_s_;
  opt.convert_old = config_.convert_old_ != 0;
  mount_ = static_cast<clio::run::u64>(
      std::chrono::system_clock::now().time_since_epoch().count());
  fs_ = std::make_unique<Fs>(opt);
  exec_.Start(kExecThreads);
  // Mount recovers from the CTE: off the worker, like every Fs call.
  auto done = std::make_shared<std::atomic<int>>(-1);
  Fs *fs = fs_.get();
  exec_.Submit([this, fs, done] {
    PrepareFs(fs);
    done->store(fs->Mount());
  });
  while (done->load() < 0) CLIO_CO_AWAIT(clio::run::yield(kPollUs));
  const int rc = done->load();
  if (rc != 0) {
    HLOG(kError, "single_fs: mount of '{}' on core pool {} failed: errno {}",
         opt.name, opt.core.ToString(), rc);
  } else {
    HLOG(kInfo, "single_fs: pool '{}' mounted '{}' on core pool {}",
         pool_name_, opt.name, opt.core.ToString());
  }
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(
    clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (fs_) {
    auto done = std::make_shared<std::atomic<bool>>(false);
    Fs *fs = fs_.get();
    exec_.Submit([fs, done] { fs->Unmount(); done->store(true); });
    while (!done->load()) CLIO_CO_AWAIT(clio::run::yield(kPollUs));
    unmounted_ = true;
  }
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(
    clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Op(clio::run::shared_ptr<OpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (!fs_) {
    task->return_code_ = ENODEV;
    CLIO_CO_RETURN;
  }
  auto done = std::make_shared<std::atomic<bool>>(false);
  OpTask *t = task.get();
  exec_.Submit([this, t, done] {
    Execute(t);
    done->store(true, std::memory_order_release);
  });
  while (!done->load(std::memory_order_acquire)) {
    CLIO_CO_AWAIT(clio::run::yield(kPollUs));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::Execute(OpTask *t) {
  Fs &fs = *fs_;
  const std::string name = t->name_.str();
  int rc = 0;
  Attr a;
  switch (static_cast<SingleFsOp>(t->op_)) {
    case SingleFsOp::kLookup:
      rc = fs.Lookup(t->parent_, name, &a);
      if (rc == 0) t->attr_ = ToWire(a);
      break;
    case SingleFsOp::kForget:
      fs.Forget(t->ino_, t->n_);
      break;
    case SingleFsOp::kGetAttr:
      rc = fs.GetAttr(t->ino_, &a);
      if (rc == 0) t->attr_ = ToWire(a);
      break;
    case SingleFsOp::kCreate: {
      bool created = false;
      rc = fs.Create(t->parent_, name, t->type_, t->mode_, t->uid_, t->gid_,
                     t->data_.str(), (t->flags_ & 1) != 0, &a, &created);
      if (rc == 0) t->attr_ = ToWire(a);
      t->created_ = created ? 1 : 0;
      t->data_ = clio::run::priv::string(CTP_MALLOC, "");
      break;
    }
    case SingleFsOp::kLink:
      rc = fs.Link(t->ino_, t->parent_, name, &a);
      if (rc == 0) t->attr_ = ToWire(a);
      break;
    case SingleFsOp::kUnlink:
      rc = fs.Unlink(t->parent_, name);
      break;
    case SingleFsOp::kRmdir:
      rc = fs.Rmdir(t->parent_, name);
      break;
    case SingleFsOp::kRename:
      rc = fs.Rename(t->parent_, name, t->parent2_, t->name2_.str(),
                     t->flags_);
      break;
    case SingleFsOp::kSetAttr:
      rc = fs.SetAttr(t->ino_, t->flags_, FromWire(t->attr_), &a);
      if (rc == 0) t->attr_ = ToWire(a);
      break;
    case SingleFsOp::kReadlink: {
      std::string target;
      rc = fs.Readlink(t->ino_, &target);
      t->data_ = clio::run::priv::string(CTP_MALLOC, target);
      break;
    }
    case SingleFsOp::kReaddir: {
      std::vector<DirItem> items;
      rc = fs.Readdir(t->ino_, t->off_, static_cast<size_t>(t->n_), &items);
      std::string enc;
      for (const auto &d : items) {
        EncodeDirItem(&enc, d.ino, d.type, d.cookie, d.name);
      }
      t->data_ = clio::run::priv::string(CTP_MALLOC, enc);
      break;
    }
    case SingleFsOp::kSetXattr:
      rc = fs.SetXattr(t->ino_, name, t->data_.str(),
                       static_cast<int>(t->flags_));
      t->data_ = clio::run::priv::string(CTP_MALLOC, "");
      break;
    case SingleFsOp::kGetXattr: {
      std::string v;
      rc = fs.GetXattr(t->ino_, name, &v);
      t->data_ = clio::run::priv::string(CTP_MALLOC, v);
      break;
    }
    case SingleFsOp::kListXattr: {
      std::string v;
      rc = fs.ListXattr(t->ino_, &v);
      t->data_ = clio::run::priv::string(CTP_MALLOC, v);
      break;
    }
    case SingleFsOp::kRemoveXattr:
      rc = fs.RemoveXattr(t->ino_, name);
      break;
    case SingleFsOp::kOpen:
      rc = fs.Open(t->ino_, static_cast<int>(t->flags_));
      if (rc == 0) t->lost_seen_ = fs.SampleLost(t->ino_);
      t->mount_ = mount_;
      break;
    case SingleFsOp::kRelease:
      fs.Release(t->ino_);
      break;
    case SingleFsOp::kRead: {
      std::string buf(static_cast<size_t>(t->n_), '\0');
      const std::int64_t n = fs.Read(t->ino_, t->off_, buf.size(), buf.data());
      if (n < 0) {
        rc = static_cast<int>(-n);
        buf.clear();
      } else {
        buf.resize(static_cast<size_t>(n));
        t->result_ = n;
      }
      t->data_ = clio::run::priv::string(CTP_MALLOC, buf);
      break;
    }
    case SingleFsOp::kWrite:
    case SingleFsOp::kAppend: {
      const std::string in = t->data_.str();
      const std::int64_t n =
          static_cast<SingleFsOp>(t->op_) == SingleFsOp::kWrite
              ? fs.Write(t->ino_, t->off_, in.data(), in.size())
              : fs.Append(t->ino_, in.data(), in.size());
      if (n < 0) rc = static_cast<int>(-n); else t->result_ = n;
      t->data_ = clio::run::priv::string(CTP_MALLOC, "");
      break;
    }
    case SingleFsOp::kAllocate:
      rc = fs.Allocate(t->ino_, t->off_);
      break;
    case SingleFsOp::kFsync:
      rc = fs.Fsync(t->ino_, t->flags_ != 0 ? &t->lost_seen_ : nullptr);
      t->mount_ = mount_;
      break;
    case SingleFsOp::kFlush:
      rc = fs.Flush(t->ino_, t->flags_ != 0 ? &t->lost_seen_ : nullptr);
      t->mount_ = mount_;
      break;
    default:
      rc = ENOSYS;
      break;
  }
  t->return_code_ = static_cast<clio::run::u32>(rc);
}

}  // namespace clio::cte::single_fs

CLIO_TASK_CC(clio::cte::single_fs::Runtime)
