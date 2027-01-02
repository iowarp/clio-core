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

#include <fcntl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <unordered_map>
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
  opt.read_ahead_pages = config_.read_ahead_pages_;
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

namespace {

/** Mean times of the steps of the operations that go to a thread, by kind;
 *  logged every kEvery of a kind when CLIO_SINGLE_FS_OP_TIMES is set. */
class OpTimes {
 public:
  using Clock = std::chrono::steady_clock;
  /** @return whether times are kept in this process */
  static bool On() {
    static const bool on = std::getenv("CLIO_SINGLE_FS_OP_TIMES") != nullptr;
    return on;
  }
  /**
   * Count one operation.
   * @param op its kind (SingleFsOp)
   * @param t when it was submitted, started, done, and seen to be done
   */
  void Add(clio::run::u32 op, const Clock::time_point (&t)[4]) {
    constexpr clio::run::u64 kEvery = 1000;
    std::lock_guard<std::mutex> g(mu_);
    Sum &s = sums_[op];
    for (int k = 0; k < 3; ++k) {
      s.ms[k] += std::chrono::duration<double, std::milli>(t[k + 1] - t[k])
                     .count();
    }
    if (++s.n % kEvery != 0) return;
    HLOG(kWarning, "single_fs op {} times: {} ops, to start {} ms, run {} ms, "
         "to notice {} ms", op, s.n, s.ms[0] / kEvery, s.ms[1] / kEvery,
         s.ms[2] / kEvery);
    s.ms[0] = s.ms[1] = s.ms[2] = 0;
  }

 private:
  struct Sum {
    clio::run::u64 n = 0;
    double ms[3] = {0, 0, 0};
  };
  std::mutex mu_;
  std::unordered_map<clio::run::u32, Sum> sums_;
};
OpTimes g_op_times;

}  // namespace

clio::run::TaskResume Runtime::Op(clio::run::shared_ptr<OpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (!fs_) {
    task->return_code_ = ENODEV;
    CLIO_CO_RETURN;
  }
  if (static_cast<SingleFsOp>(task->op_) == SingleFsOp::kWatch) {
    CLIO_CO_AWAIT(Watch(task));
    CLIO_CO_RETURN;
  }
  // What is in memory is answered here: waking a thread for it costs many
  // times the work.
  if (ExecuteRead(task.get(), /*cached=*/true)) CLIO_CO_RETURN;
  auto done = std::make_shared<std::atomic<bool>>(false);
  OpTask *t = task.get();
  auto at = std::make_shared<std::array<OpTimes::Clock::time_point, 3>>();
  if (OpTimes::On()) (*at)[0] = OpTimes::Clock::now();
  exec_.Submit([this, t, done, at] {
    if (OpTimes::On()) (*at)[1] = OpTimes::Clock::now();
    Execute(t);
    if (OpTimes::On()) (*at)[2] = OpTimes::Clock::now();
    done->store(true, std::memory_order_release);
  });
  while (!done->load(std::memory_order_acquire)) {
    CLIO_CO_AWAIT(clio::run::yield(kPollUs));
  }
  if (OpTimes::On()) {
    g_op_times.Add(t->op_, {(*at)[0], (*at)[1], (*at)[2],
                            OpTimes::Clock::now()});
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Watch(clio::run::shared_ptr<OpTask> &task) {
  CLIO_TASK_BODY_BEGIN
  constexpr clio::run::u64 kMaxWaitMs = 1000;
  constexpr double kLookUs = 1000.0;
  const auto end = std::chrono::steady_clock::now() +
                   std::chrono::milliseconds(std::min(task->n_, kMaxWaitMs));
  const clio::run::u64 client = clio::cte::fs::ClientOf(
      task->task_id_.pid_, task->task_id_.node_id_);
  std::vector<clio::run::u64> ids;
  clio::run::u64 last = task->off_;
  while (true) {
    last = changes_.Collect(client, last, &ids);
    if (!ids.empty() || std::chrono::steady_clock::now() >= end) break;
    CLIO_CO_AWAIT(clio::run::yield(kLookUs));
  }
  task->result_ = static_cast<clio::run::i64>(last);
  task->data_ = clio::run::priv::string(
      CTP_MALLOC, std::string(reinterpret_cast<const char *>(ids.data()),
                              ids.size() * sizeof(clio::run::u64)));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NoteChange(const OpTask &t) {
  bool data = false;
  clio::run::u64 ino = t.ino_;
  switch (static_cast<SingleFsOp>(t.op_)) {
    case SingleFsOp::kWrite:
    case SingleFsOp::kAppend:
    case SingleFsOp::kAllocate:
      data = true;
      break;
    case SingleFsOp::kSetAttr:
      data = (t.flags_ & kOpSetSize) != 0;
      break;
    case SingleFsOp::kOpenPath:
      data = (t.flags_ & O_TRUNC) != 0;
      ino = t.attr_.ino;
      break;
    default:
      break;
  }
  // A failed one may have changed part of it.
  if (data && ino != 0) {
    changes_.Note(ino, clio::cte::fs::ClientOf(t.task_id_.pid_,
                                               t.task_id_.node_id_));
  }
}

bool Runtime::ExecuteRead(OpTask *t, bool cached) {
  Fs &fs = *fs_;
  const std::string name = t->name_.str();
  int rc = 0;
  Attr a;
  std::string value;
  switch (static_cast<SingleFsOp>(t->op_)) {
    case SingleFsOp::kLookup:
      rc = fs.Lookup(t->parent_, name, &a, cached);
      break;
    case SingleFsOp::kResolve:
      rc = fs.Resolve(name, &a, cached);
      break;
    case SingleFsOp::kGetAttr:
      rc = fs.GetAttr(t->ino_, &a, cached);
      break;
    case SingleFsOp::kGetXattr:
      rc = t->ino_ != 0
               ? fs.GetXattr(t->ino_, name, &value, cached)
               : fs.GetXattrAt(t->name2_.str(), name, &value, cached);
      break;
    default:
      return false;
  }
  if (rc == Fs::kNotCached) return false;
  if (static_cast<SingleFsOp>(t->op_) == SingleFsOp::kGetXattr) {
    t->data_ = clio::run::priv::string(CTP_MALLOC, value);
  } else if (rc == 0) {
    t->attr_ = ToWire(a);
  }
  t->return_code_ = static_cast<clio::run::u32>(rc);
  return true;
}

int Runtime::ExecuteIo(OpTask *t) {
  Fs &fs = *fs_;
  const auto op = static_cast<SingleFsOp>(t->op_);
  char *bulk = nullptr;
  if (t->bulk_n_ != 0) {
    auto *ipc = CLIO_CPU_IPC;
    bulk = ipc->ToFullPtr(t->bulk_.template Cast<char>()).ptr_;
    if (bulk == nullptr) return EIO;  // the client is gone
  }
  std::int64_t n = 0;
  if (op == SingleFsOp::kRead) {
    std::string buf;
    if (bulk == nullptr) buf.resize(static_cast<size_t>(t->n_));
    const size_t want = bulk != nullptr ? t->bulk_n_ : buf.size();
    n = fs.Read(t->ino_, t->off_, want, bulk != nullptr ? bulk : buf.data());
    buf.resize(bulk != nullptr || n < 0 ? 0 : static_cast<size_t>(n));
    t->data_ = clio::run::priv::string(CTP_MALLOC, buf);
  } else {
    const std::string in = bulk != nullptr ? std::string() : t->data_.str();
    const char *src = bulk != nullptr ? bulk : in.data();
    const size_t len = bulk != nullptr ? t->bulk_n_ : in.size();
    n = op == SingleFsOp::kWrite ? fs.Write(t->ino_, t->off_, src, len)
                                 : fs.Append(t->ino_, src, len);
    t->data_ = clio::run::priv::string(CTP_MALLOC, "");
  }
  if (n < 0) return static_cast<int>(-n);
  t->result_ = n;
  return 0;
}

void Runtime::Execute(OpTask *t) {
  if (ExecuteRead(t, /*cached=*/false)) return;
  Fs &fs = *fs_;
  const std::string name = t->name_.str();
  int rc = 0;
  Attr a;
  switch (static_cast<SingleFsOp>(t->op_)) {
    case SingleFsOp::kForget:
      fs.Forget(t->ino_, t->n_);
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
    case SingleFsOp::kOpenPath:
      rc = fs.OpenPath(name, static_cast<int>(t->flags_), t->mode_, t->uid_,
                       t->gid_, &a);
      if (rc == 0) {
        t->attr_ = ToWire(a);
        t->lost_seen_ = fs.SampleLost(a.ino);
      }
      t->mount_ = mount_;
      break;
    case SingleFsOp::kRelease:
      if (t->flags_ != 0) {
        rc = fs.Flush(t->ino_, &t->lost_seen_);
        t->mount_ = mount_;
      }
      fs.Release(t->ino_);
      break;
    case SingleFsOp::kRead:
    case SingleFsOp::kWrite:
    case SingleFsOp::kAppend:
      rc = ExecuteIo(t);
      break;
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
    case SingleFsOp::kSpace: {
      clio::run::u64 free_bytes = 0;
      rc = fs.GetStore()->FreeBytes(&free_bytes, &t->attr_.size);
      t->result_ = static_cast<clio::run::i64>(free_bytes);
      break;
    }
    default:
      rc = ENOSYS;
      break;
  }
  NoteChange(*t);
  if (rc == 0 && static_cast<SingleFsOp>(t->op_) == SingleFsOp::kOpenPath) {
    t->foreign_ = changes_.ForeignTo(
        t->attr_.ino, clio::cte::fs::ClientOf(t->task_id_.pid_,
                                              t->task_id_.node_id_));
  }
  t->return_code_ = static_cast<clio::run::u32>(rc);
}

}  // namespace clio::cte::single_fs

CLIO_TASK_CC(clio::cte::single_fs::Runtime)
