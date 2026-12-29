/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

#include "clio_cte/hash_fs/fs_write_buffer.h"

#include <algorithm>
#include <utility>

#include "clio_cte/hash_fs/fs_shard.h"
#include "clio_cte/hash_fs/hash_fs_tasks.h"

namespace clio::cte::hash_fs {

/** How long bytes are held at most (a run is looked at every kAgeTick). */
static constexpr std::chrono::milliseconds kMaxAge{1000};
static constexpr std::chrono::milliseconds kAgeTick{250};

WriteBuffer::WriteBuffer(WriteFn write, LostFn lost)
    : write_(std::move(write)), lost_(std::move(lost)) {
  ager_ = std::thread([this] { AgeLoop(); });
}

WriteBuffer::~WriteBuffer() {
  {
    std::lock_guard<std::mutex> g(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  ager_.join();
  FlushAll();
}

int WriteBuffer::WriteOut(u64 id, Run *run) {
  if (run->data.empty()) return 0;
  const int rc =
      write_(id, run->handle, run->off, run->data.data(), run->data.size());
  // Before the lock is released: a loss is known by the time a flush that
  // waited for this write returns.
  if (rc != 0) lost_(id, rc);
  run->data.clear();
  flushes_.fetch_add(1, std::memory_order_acq_rel);
  return rc;
}

int WriteBuffer::Write(u64 id, u64 handle, u64 off, const char *buf,
                       size_t count) {
  std::shared_ptr<Run> run;
  std::unique_lock<std::mutex> held;
  for (;;) {
    {
      std::lock_guard<std::mutex> g(mu_);
      std::shared_ptr<Run> &slot = runs_[id];
      if (slot == nullptr) slot = std::make_shared<Run>();
      run = slot;
    }
    held = std::unique_lock<std::mutex>(run->mu);
    if (!run->dead) break;
    held.unlock();
  }
  if (!run->data.empty() && off != run->off + run->data.size()) {
    const int rc = WriteOut(id, run.get());
    if (rc != 0) return rc;
  }
  while (count > 0) {
    if (run->data.empty()) {
      run->off = off;
      run->since = Clock::now();
    }
    run->handle = handle;
    const size_t n = std::min<size_t>(count, kFsPageSize - off % kFsPageSize);
    run->data.append(buf, n);
    off += n;
    buf += n;
    count -= n;
    if (off % kFsPageSize == 0) {  // the page is complete
      const int rc = WriteOut(id, run.get());
      if (rc != 0) return rc;
    }
  }
  return 0;
}

int WriteBuffer::FlushRun(u64 id, const std::shared_ptr<Run> &run) {
  std::lock_guard<std::mutex> h(run->mu);
  if (run->dead) return 0;
  const int rc = WriteOut(id, run.get());
  run->dead = true;
  std::lock_guard<std::mutex> g(mu_);
  runs_.erase(id);
  return rc;
}

int WriteBuffer::Flush(u64 id) {
  std::shared_ptr<Run> run;
  {
    std::lock_guard<std::mutex> g(mu_);
    auto it = runs_.find(id);
    if (it == runs_.end()) return 0;
    run = it->second;
  }
  return FlushRun(id, run);
}

std::vector<std::pair<WriteBuffer::u64, std::shared_ptr<WriteBuffer::Run>>>
WriteBuffer::Runs() {
  std::lock_guard<std::mutex> g(mu_);
  return {runs_.begin(), runs_.end()};
}

bool WriteBuffer::FlushInode(u64 ino) {
  for (const auto &[id, run] : Runs()) {
    if (InoFromPacked(id) != ino) continue;
    FlushRun(id, run);
    return true;
  }
  return false;
}

void WriteBuffer::FlushAll() {
  for (const auto &[id, run] : Runs()) FlushRun(id, run);
}

bool WriteBuffer::Has(u64 id) {
  std::lock_guard<std::mutex> g(mu_);
  return runs_.find(id) != runs_.end();
}

void WriteBuffer::AgeLoop() {
  std::unique_lock<std::mutex> g(mu_);
  while (!stop_) {
    cv_.wait_for(g, kAgeTick);
    if (stop_) return;
    g.unlock();
    const Clock::time_point old = Clock::now() - kMaxAge;
    for (const auto &[id, run] : Runs()) {
      bool due = false;
      {
        std::lock_guard<std::mutex> h(run->mu);
        due = run->data.empty() || run->since <= old;
      }
      if (due) FlushRun(id, run);
    }
    g.lock();
  }
}

}  // namespace clio::cte::hash_fs
