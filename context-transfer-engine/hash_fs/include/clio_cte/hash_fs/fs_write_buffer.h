/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

#ifndef CLIO_CTE_HASH_FS_FS_WRITE_BUFFER_H_
#define CLIO_CTE_HASH_FS_FS_WRITE_BUFFER_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "clio_runtime/types.h"

namespace clio::cte::hash_fs {

/**
 * Joins small writes that follow each other in a file, so that they reach the
 * filesystem as one. A program that writes a file 4 KiB at a time (git) pays
 * for one task to the page's owner, not for one per write.
 *
 * Holds at most one run of bytes per file, inside one page, for about a
 * second. What it holds is not in the filesystem yet: whoever looks at the
 * file, or orders something after its writes, calls Flush first.
 */
class WriteBuffer {
 public:
  using u64 = clio::run::u64;
  /**
   * Writes a run: (file id, chimod handle, offset, bytes, count).
   * @return 0 or a positive errno
   */
  using WriteFn = std::function<int(u64, u64, u64, const char *, size_t)>;
  /** Told that a run was lost: (file id, positive errno). */
  using LostFn = std::function<void(u64, int)>;

  /** The largest write that is held back; a larger one gains nothing. */
  static constexpr size_t kMaxWrite = 64u << 10;

  /**
   * @param write writes a run to the filesystem
   * @param lost hears of every run that `write` failed on
   */
  WriteBuffer(WriteFn write, LostFn lost);
  /** Flushes everything. */
  ~WriteBuffer();
  WriteBuffer(const WriteBuffer &) = delete;
  WriteBuffer &operator=(const WriteBuffer &) = delete;

  /**
   * Take a write.
   * @param id the file's packed id
   * @param handle chimod handle of the descriptor
   * @param off file offset
   * @param buf the bytes
   * @param count how many, at most kMaxWrite
   * @return 0, or the positive errno of a run that had to be written first;
   *         the caller's bytes are then not taken in full
   */
  int Write(u64 id, u64 handle, u64 off, const char *buf, size_t count);

  /**
   * Write what is held of a file, and wait for a write of it under way.
   * @param id the file's packed id
   * @return 0 or a positive errno (also given to LostFn)
   */
  int Flush(u64 id);

  /**
   * Flush the file with this inode number.
   * @param ino st_ino, as InoFromPacked gives it
   * @return whether anything may have been held of it
   */
  bool FlushInode(u64 ino);

  /** Flush every file. Failures go to LostFn only. */
  void FlushAll();

  /** @return whether bytes of the file may be held */
  bool Has(u64 id);

  /** @return a number that changes whenever held bytes were written. Sampled
   *  before asking for attributes, it tells whether they may be too old. */
  u64 Flushes() const { return flushes_.load(std::memory_order_acquire); }

 private:
  using Clock = std::chrono::steady_clock;
  /** Consecutive bytes of one file. */
  struct Run {
    std::mutex mu;       ///< held while the run is written
    bool dead = false;   ///< no longer in runs_: look the file up again
    u64 handle = 0;      ///< handle of the last write
    u64 off = 0;         ///< file offset of data[0]
    std::string data;    ///< the bytes
    Clock::time_point since;  ///< when data[0] was written
  };

  /** Write a run's bytes. The caller holds run->mu. @return 0 or an errno */
  int WriteOut(u64 id, Run *run);
  /** Flush one run and drop it. @return 0 or an errno */
  int FlushRun(u64 id, const std::shared_ptr<Run> &run);
  /** @return the runs of every file */
  std::vector<std::pair<u64, std::shared_ptr<Run>>> Runs();
  /** Writes runs that have been held for kMaxAge. */
  void AgeLoop();

  WriteFn write_;
  LostFn lost_;
  std::mutex mu_;  ///< guards runs_ and stop_; never held during a write
  std::unordered_map<u64, std::shared_ptr<Run>> runs_;
  std::atomic<u64> flushes_{0};
  bool stop_ = false;
  std::condition_variable cv_;
  std::thread ager_;
};

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_WRITE_BUFFER_H_
