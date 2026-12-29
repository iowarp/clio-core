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

/**
 * Which pages of a file to load ahead of its readers.
 */

#ifndef CLIO_CTE_CORE_READ_RUNS_H_
#define CLIO_CTE_CORE_READ_RUNS_H_

#include <algorithm>
#include <mutex>
#include <unordered_map>

#include <clio_runtime/types.h>

namespace clio::cte::core {

/**
 * Many processes reading small records of one file move through it together,
 * a few pages at a time. This finds such runs, and says which pages to ask
 * for ahead of them (GetBlob with kCtePrefetchHint). Thread safe.
 */
class ReadRuns {
 public:
  /** Reads of more bytes than this are large: they end their file's run. */
  static constexpr clio::run::u64 kSmallRead = 256ull << 10;

  /**
   * Note a read in its file's run and take the pages to ask for. A large read
   * ends the run: it is served by range and does not use pages loaded ahead
   * into the cache, so loading them would read them from storage twice.
   * @param file the file
   * @param bytes size of the read
   * @param page page the read starts in
   * @param last the file's last page
   * @param ahead how many pages past the front to stay
   * @param from receives the first page to ask for
   * @return how many pages to ask for (0: none)
   */
  clio::run::u64 Take(clio::run::u64 file, clio::run::u64 bytes,
                      clio::run::u64 page, clio::run::u64 last,
                      clio::run::u64 ahead,
                      clio::run::u64 *from) {
    std::lock_guard<std::mutex> g(mu_);
    auto it = runs_.find(file);
    if (bytes > kSmallRead) {
      if (it != runs_.end()) runs_.erase(it);
      return 0;
    }
    if (it == runs_.end()) {
      if (runs_.size() >= kMaxRuns) runs_.clear();
      it = runs_.emplace(file, Run{page, page, page, 0}).first;
    }
    Run &r = it->second;
    if (page > r.front + kJump || page + kLag < r.front) {
      r = Run{page, page, page, 0};
    }
    ++r.reads;
    r.front = std::max(r.front, page);
    // It must have moved: re-reading one place is no run.
    if (r.reads < kMinReads || r.front < r.first + 2) return 0;
    const clio::run::u64 end = std::min(r.front + ahead, last);
    *from = std::max(r.hinted, r.front) + 1;
    if (*from > end) return 0;
    r.hinted = end;
    return end - *from + 1;
  }

 private:
  static constexpr size_t kMaxRuns = 1024;       ///< files tracked at once
  static constexpr clio::run::u32 kMinReads = 8;  ///< a run is this long
  static constexpr clio::run::u64 kJump = 64;     ///< further ahead: new run
  static constexpr clio::run::u64 kLag = 1024;    ///< further back: new run

  /** One file's small reads as this node sees them. */
  struct Run {
    clio::run::u64 first = 0;   ///< page the run started at
    clio::run::u64 front = 0;   ///< furthest page read
    clio::run::u64 hinted = 0;  ///< last page asked for ahead
    clio::run::u32 reads = 0;   ///< reads since the run started
  };
  std::mutex mu_;
  std::unordered_map<clio::run::u64, Run> runs_;
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_READ_RUNS_H_
