/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from
 *    this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef BDEV_ALLOC_LOG_H_
#define BDEV_ALLOC_LOG_H_

#include <clio_runtime/clio_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

/**
 * Reusable persistent allocator-state log (write-ahead log) for the bdev
 * allocator. This is a SHARED mechanism: the plain bdev uses group_id 0,
 * and safe-bdev (erasure-coding) will namespace its per-group state by a
 * distinct group_id. Local storage only — no remote concerns.
 *
 * On-disk format is a stream of fixed-size 40-byte packed POD records in
 * host byte order. The minimal record set that reproduces the current live
 * state is: one kGroupOpen per live group, then one kAlloc per live block.
 */

namespace clio::run::bdev {

/** Record types for the allocator WAL */
enum class AllocLogType : clio::run::u32 {
  kAlloc = 1,       /**< A block was allocated */
  kFree = 2,        /**< A block was freed */
  kGroupOpen = 3,   /**< A group/stripe was opened */
  kGroupFreeze = 4  /**< A group/stripe was frozen (final row count) */
};

/**
 * Fixed-size binary record (packed POD, host byte order, 40 bytes).
 *
 * Field meaning depends on `type`:
 *  - kAlloc / kFree:   group_id (0 for plain bdev), block_type, offset, size.
 *  - kGroupOpen:       group_id, block_type = k, offset = logical_base,
 *                      size = num_rows, row = first_row.
 *  - kGroupFreeze:     group_id, size = num_rows.
 */
struct AllocLogRecord {
  clio::run::u32 type;        /**< AllocLogType */
  clio::run::u32 group_id;    /**< Allocator/group namespace (0 = plain bdev) */
  clio::run::u32 block_type;  /**< Block size category, or k for kGroupOpen */
  clio::run::u32 reserved;    /**< Padding / reserved for future use */
  clio::run::u64 offset;      /**< Block offset, or logical_base for kGroupOpen */
  clio::run::u64 size;        /**< Block size, or num_rows for group records */
  clio::run::u64 row;         /**< first_row for kGroupOpen */
};
static_assert(sizeof(AllocLogRecord) == 40,
              "AllocLogRecord must be exactly 40 bytes");

/** A recovered live block within a group. */
struct LiveBlock {
  clio::run::u64 offset;
  clio::run::u64 size;
  clio::run::u32 block_type;
};

/** A recovered group record. */
struct GroupRec {
  clio::run::u32 group_id;
  clio::run::u32 k;
  clio::run::u64 first_row;
  clio::run::u64 num_rows;
  clio::run::u64 logical_base;
};

/**
 * Persistent allocator-state log.
 *
 * Holds an in-memory append buffer plus the file path. Logging is
 * thread-safe (a brief std::mutex around buffer mutations). An empty path
 * means logging is disabled (every API is a no-op) — this preserves the
 * pre-WAL behaviour where no file is created.
 */
class AllocatorLog {
 public:
  AllocatorLog() = default;
  ~AllocatorLog() { Close(); }

  AllocatorLog(const AllocatorLog &) = delete;
  AllocatorLog &operator=(const AllocatorLog &) = delete;

  /**
   * Open (or create) the log file.
   * @param path Path to the log file. Empty => logging disabled (no-op).
   * @param recover If true and the file exists, replay it into recovered
   *                state (accessible via groups() / live()).
   * @return true on success (including the disabled/empty-path case).
   */
  bool Open(const std::string &path, bool recover) {
    std::lock_guard<std::mutex> lock(mu_);
    path_ = path;
    buffer_.clear();
    enabled_ = !path.empty();
    live_.clear();
    groups_.clear();
    live_cache_valid_ = false;
    if (!enabled_) {
      return true;  // Disabled: success, but nothing on disk.
    }
    namespace fs = std::filesystem;
    bool exists = fs::exists(path_);
    if (recover && exists) {
      ReplayFileLocked();
    }
    // Ensure the file exists so a later Flush()/append always has a target.
    CloseFileLocked();
    file_ = std::fopen(path_.c_str(), "ab");
    if (file_ == nullptr) {
      enabled_ = false;
      return false;
    }
    return true;
  }

  /** Append an allocation record to the in-memory buffer. */
  void LogAlloc(clio::run::u32 group_id, clio::run::u64 offset, clio::run::u64 size,
                clio::run::u32 block_type) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return;
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kAlloc);
    rec.group_id = group_id;
    rec.block_type = block_type;
    rec.offset = offset;
    rec.size = size;
    buffer_.push_back(rec);
  }

  /** Append a free record to the in-memory buffer. */
  void LogFree(clio::run::u32 group_id, clio::run::u64 offset, clio::run::u64 size,
               clio::run::u32 block_type) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return;
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kFree);
    rec.group_id = group_id;
    rec.block_type = block_type;
    rec.offset = offset;
    rec.size = size;
    buffer_.push_back(rec);
  }

  /** Append a group-open record (used by safe-bdev). */
  void LogGroupOpen(clio::run::u32 group_id, clio::run::u32 k, clio::run::u64 first_row,
                    clio::run::u64 num_rows, clio::run::u64 logical_base) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return;
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kGroupOpen);
    rec.group_id = group_id;
    rec.block_type = k;
    rec.offset = logical_base;
    rec.size = num_rows;
    rec.row = first_row;
    buffer_.push_back(rec);
  }

  /** Append a group-freeze record (used by safe-bdev). */
  void LogGroupFreeze(clio::run::u32 group_id, clio::run::u64 num_rows) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return;
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kGroupFreeze);
    rec.group_id = group_id;
    rec.size = num_rows;
    buffer_.push_back(rec);
  }

  /**
   * Hand the buffered records to the OS (write, no fsync) and fold them into
   * the in-memory model. Survives a process crash -- the bytes sit in the
   * page cache -- at the cost of one write syscall per call, so callers
   * batch every record of one allocate/free into a single Append().
   * Idempotent when the buffer is empty.
   */
  void Append() {
    std::lock_guard<std::mutex> lock(mu_);
    AppendLocked();
  }

  /**
   * Append the buffered records, then fsync the log so they also survive
   * power loss. Idempotent when nothing was written since the last sync.
   */
  void Flush() {
    std::lock_guard<std::mutex> lock(mu_);
    AppendLocked();
    if (!enabled_ || file_ == nullptr || !unsynced_) return;
#ifndef _WIN32
    int fd = ::fileno(file_);
    if (fd >= 0) {
      ::fsync(fd);
    }
#endif
    unsynced_ = false;
  }

  /**
   * Flush() without holding the log lock across the fsync: append under the
   * lock, then fsync a duplicate of the descriptor, so other threads keep
   * appending (and a concurrent Compact may swap the file: the duplicate
   * still names the old one, whose records Compact already carried over).
   * For a dedicated sync thread; everything appended before the call is
   * durable when it returns.
   * @return false if the fsync failed
   */
  bool SyncAppended() {
#ifndef _WIN32
    int fd = -1;
    clio::run::u64 target = 0;
    {
      std::lock_guard<std::mutex> lock(mu_);
      AppendLocked();
      if (!enabled_ || file_ == nullptr) return true;
      // Nothing appended since the last COMPLETED sync: skip the fdatasync.
      // The sync thread calls this every 50 ms; syncing an idle log anyway
      // forced an XFS log commit + drive cache flush 20x/s, which stalled the
      // data writes behind it (plain bdev 1 MiB writes ~350 MB/s on an NVMe
      // that does ~1.1 GB/s). Sequence numbers, not a flag: a caller must not
      // return while another thread's fdatasync of its records is in flight.
      target = append_seq_;
      if (durable_seq_ >= target) return true;
      const int cur = ::fileno(file_);
      if (cur >= 0) fd = ::dup(cur);
      unsynced_ = false;
    }
    if (fd < 0) return false;
#if defined(__linux__)
    const bool ok = ::fdatasync(fd) == 0;
#elif defined(__APPLE__)
    // macOS has no fdatasync, and its fsync stops at the drive cache.
    const bool ok = ::fcntl(fd, F_FULLFSYNC) == 0 || ::fsync(fd) == 0;
#else
    const bool ok = ::fsync(fd) == 0;
#endif
    ::close(fd);
    if (ok) {
      std::lock_guard<std::mutex> lock(mu_);
      if (durable_seq_ < target) durable_seq_ = target;
    }
    return ok;
#else
    Flush();
    return true;
#endif
  }

  /**
   * Recompute the current state by replaying the WHOLE log (file + buffer)
   * in memory, then rewrite the file as the minimal record set that
   * reproduces it: one kGroupOpen per live group, then one kAlloc per live
   * block (no frees). Written to a temp file and atomically renamed over the
   * original. Bounds the file size to ~live-block count.
   */
  void Compact() {
    // Snapshot under the lock, write and fsync it WITHOUT the lock (#1459:
    // a compaction of a large log held mu_ for the whole rewrite and fsync,
    // and every worker logging an allocation waited on it), then fold in
    // what was appended meanwhile and swap the file under the lock.
    std::vector<AllocLogRecord> snap;
    if (!BeginCompact(&snap)) return;
    namespace fs = std::filesystem;
    const std::string tmp = path_ + ".compact.tmp";
    bool ok = WriteRecordsDurably(tmp, "wb", snap);
    std::lock_guard<std::mutex> lock(mu_);
    AppendLocked();  // anything still buffered lands in the old file and tail_
    compacting_ = false;
    std::vector<AllocLogRecord> tail;
    tail.swap(tail_);
    if (ok && !tail.empty()) ok = WriteRecordsDurably(tmp, "ab", tail);
    std::error_code ec;
    if (!ok) {
      fs::remove(tmp, ec);
      return;
    }
    CloseFileLocked();
    fs::rename(tmp, path_, ec);
    if (ec) {
      fs::remove(tmp, ec);
    } else {
      records_on_disk_ = snap.size() + tail.size();
      live_cache_valid_ = false;
      SyncDirOf(path_);
    }
    // Appends continue on whichever file now sits at path_.
    file_ = std::fopen(path_.c_str(), "ab");
    if (file_ == nullptr) {
      enabled_ = false;
    }
  }

  /** Sync then close the file handle (flushes any buffered records). */
  void Close() {
    Flush();
    std::lock_guard<std::mutex> lock(mu_);
    CloseFileLocked();
  }

  /** Recovered group table (after replay). */
  const std::vector<GroupRec> &groups() {
    std::lock_guard<std::mutex> lock(mu_);
    RebuildGroupCacheLocked();
    return group_cache_;
  }

  /**
   * Recovered live blocks for a group (after replaying alloc/free; a free
   * removes the matching live alloc by (group_id, offset)).
   */
  const std::vector<LiveBlock> &live(clio::run::u32 group_id) {
    std::lock_guard<std::mutex> lock(mu_);
    RebuildLiveCacheLocked();
    auto it = live_cache_.find(group_id);
    if (it == live_cache_.end()) {
      return empty_live_;
    }
    return it->second;
  }

  /** Number of fixed-size records currently on disk. */
  clio::run::u64 records_on_disk() {
    std::lock_guard<std::mutex> lock(mu_);
    return records_on_disk_;
  }

  /** Current live-block count across all groups (recovered model). */
  clio::run::u64 live_block_count() {
    std::lock_guard<std::mutex> lock(mu_);
    clio::run::u64 n = 0;
    for (const auto &gkv : live_) {
      n += gkv.second.size();
    }
    return n;
  }

  /** Whether logging is enabled (non-empty path, file opened). */
  bool enabled() {
    std::lock_guard<std::mutex> lock(mu_);
    return enabled_;
  }

  /** On-disk file size in bytes (for tests). */
  clio::run::u64 file_size() {
    std::lock_guard<std::mutex> lock(mu_);
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(path_, ec)) return 0;
    return static_cast<clio::run::u64>(fs::file_size(path_, ec));
  }

 private:
  std::string path_;
  std::vector<AllocLogRecord> buffer_;
  bool enabled_ = false;
  std::FILE *file_ = nullptr;  /**< Append handle, open while enabled */
  bool unsynced_ = false;      /**< Appended since the last fsync */
  clio::run::u64 append_seq_ = 0;   /**< Bumped by every AppendLocked write */
  clio::run::u64 durable_seq_ = 0;  /**< append_seq_ covered by a completed sync */
  clio::run::u64 records_on_disk_ = 0;
  std::mutex mu_;
  /** A Compact() is writing its snapshot outside the lock. */
  bool compacting_ = false;
  /** Records appended while compacting_: carried into the compacted file. */
  std::vector<AllocLogRecord> tail_;

  // Recovered in-memory model. live_[group_id][offset] = LiveBlock.
  std::map<clio::run::u32, std::map<clio::run::u64, LiveBlock>> live_;
  std::map<clio::run::u32, GroupRec> groups_;

  // Lazily-rebuilt flat caches for the accessors (so we can hand out
  // stable references). Invalidated whenever the model changes.
  bool live_cache_valid_ = false;
  std::map<clio::run::u32, std::vector<LiveBlock>> live_cache_;
  std::vector<GroupRec> group_cache_;
  std::vector<LiveBlock> empty_live_;

  /** Write the buffer to the append handle (no fsync) and apply it. */
  /**
   * Start a compaction: fold buffered records into the model and render the
   * minimal record set (one kGroupOpen per live group, one kAlloc per live
   * block) into @p snap. Records appended from here until the compaction
   * finishes are also kept in tail_, so they can be carried into the new file.
   * @param snap receives the snapshot records
   * @return false if disabled or a compaction is already running
   */
  bool BeginCompact(std::vector<AllocLogRecord> *snap) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_ || compacting_) return false;
    AppendLocked();
    for (const auto &kv : groups_) {
      const GroupRec &g = kv.second;
      AllocLogRecord rec{};
      rec.type = static_cast<clio::run::u32>(AllocLogType::kGroupOpen);
      rec.group_id = g.group_id;
      rec.block_type = g.k;
      rec.offset = g.logical_base;
      rec.size = g.num_rows;
      rec.row = g.first_row;
      snap->push_back(rec);
    }
    for (const auto &gkv : live_) {
      for (const auto &bkv : gkv.second) {
        const LiveBlock &b = bkv.second;
        AllocLogRecord rec{};
        rec.type = static_cast<clio::run::u32>(AllocLogType::kAlloc);
        rec.group_id = gkv.first;
        rec.block_type = b.block_type;
        rec.offset = b.offset;
        rec.size = b.size;
        snap->push_back(rec);
      }
    }
    compacting_ = true;
    tail_.clear();
    return true;
  }

  /**
   * Write records to a file and fsync it.
   * @param path file to write
   * @param mode fopen mode ("wb" to create, "ab" to append)
   * @param recs records to write
   * @return true if every record was written and synced
   */
  static bool WriteRecordsDurably(const std::string &path, const char *mode,
                                  const std::vector<AllocLogRecord> &recs) {
    std::FILE *f = std::fopen(path.c_str(), mode);
    if (f == nullptr) return false;
    bool ok = recs.empty() ||
              std::fwrite(recs.data(), sizeof(AllocLogRecord), recs.size(),
                          f) == recs.size();
    ok = std::fflush(f) == 0 && ok;
#ifndef _WIN32
    const int fd = ::fileno(f);
    if (fd >= 0) ok = ::fsync(fd) == 0 && ok;
#endif
    return std::fclose(f) == 0 && ok;
  }

  /** Make a rename in @p path's directory durable (fsync the directory). */
  static void SyncDirOf(const std::string &path) {
#ifndef _WIN32
    namespace fs = std::filesystem;
    const std::string dir = fs::path(path).parent_path().string();
    const int dfd = ::open(dir.empty() ? "." : dir.c_str(),
                           O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
      (void)::fsync(dfd);
      ::close(dfd);
    }
#else
    (void)path;
#endif
  }

  void AppendLocked() {
    if (!enabled_ || buffer_.empty() || file_ == nullptr) return;
    std::fwrite(buffer_.data(), sizeof(AllocLogRecord), buffer_.size(), file_);
    std::fflush(file_);
    if (compacting_) tail_.insert(tail_.end(), buffer_.begin(), buffer_.end());
    for (const auto &rec : buffer_) {
      ApplyRecordLocked(rec);
    }
    records_on_disk_ += buffer_.size();
    buffer_.clear();
    unsynced_ = true;
    ++append_seq_;
  }

  /** Close the append handle if open. */
  void CloseFileLocked() {
    if (file_ != nullptr) {
      std::fclose(file_);
      file_ = nullptr;
    }
  }

  /** Apply a single record to the in-memory recovered model. */
  void ApplyRecordLocked(const AllocLogRecord &rec) {
    switch (static_cast<AllocLogType>(rec.type)) {
      case AllocLogType::kAlloc: {
        LiveBlock b{rec.offset, rec.size, rec.block_type};
        live_[rec.group_id][rec.offset] = b;
        break;
      }
      case AllocLogType::kFree: {
        auto git = live_.find(rec.group_id);
        if (git != live_.end()) {
          git->second.erase(rec.offset);
        }
        break;
      }
      case AllocLogType::kGroupOpen: {
        GroupRec g{};
        g.group_id = rec.group_id;
        g.k = rec.block_type;
        g.first_row = rec.row;
        g.num_rows = rec.size;
        g.logical_base = rec.offset;
        groups_[rec.group_id] = g;
        break;
      }
      case AllocLogType::kGroupFreeze: {
        auto it = groups_.find(rec.group_id);
        if (it != groups_.end()) {
          it->second.num_rows = rec.size;
        } else {
          GroupRec g{};
          g.group_id = rec.group_id;
          g.num_rows = rec.size;
          groups_[rec.group_id] = g;
        }
        break;
      }
      default:
        break;
    }
    live_cache_valid_ = false;
  }

  /** Replay the on-disk file into the recovered model. */
  void ReplayFileLocked() {
    std::FILE *f = std::fopen(path_.c_str(), "rb");
    if (f == nullptr) return;
    AllocLogRecord rec{};
    clio::run::u64 count = 0;
    while (std::fread(&rec, sizeof(rec), 1, f) == 1) {
      ApplyRecordLocked(rec);
      ++count;
    }
    std::fclose(f);
    records_on_disk_ = count;
  }

  void RebuildLiveCacheLocked() {
    if (live_cache_valid_) return;
    live_cache_.clear();
    for (const auto &gkv : live_) {
      std::vector<LiveBlock> &out = live_cache_[gkv.first];
      out.reserve(gkv.second.size());
      for (const auto &bkv : gkv.second) {
        out.push_back(bkv.second);
      }
    }
    live_cache_valid_ = true;
  }

  void RebuildGroupCacheLocked() {
    group_cache_.clear();
    group_cache_.reserve(groups_.size());
    for (const auto &kv : groups_) {
      group_cache_.push_back(kv.second);
    }
  }
};

}  // namespace clio::run::bdev

#endif  // BDEV_ALLOC_LOG_H_
