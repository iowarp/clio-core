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
#include <cerrno>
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
 * state is: one kGroupOpen per live group, then one kAlloc per live block,
 * followed by one kPendingFree for each of those that is only held.
 *
 * Versions. A log without a kLogVersion record is version 1 (types 1-4); it
 * carries no checksums. The first kPendingFree is preceded by a kLogVersion
 * record. A reader refuses a log whose version it does not know, and a log
 * with an unknown type that valid records follow; unknown types at the very
 * end are a torn tail and are cut off. Builds older than version 2 have no
 * such check: they skip both new types and so keep a held block allocated,
 * which leaks it and never hands it out.
 */

namespace clio::run::bdev {

/** Record types for the allocator WAL */
enum class AllocLogType : clio::run::u32 {
  kAlloc = 1,       /**< A block was allocated */
  kFree = 2,        /**< A block was freed */
  kGroupOpen = 3,   /**< A group/stripe was opened */
  kGroupFreeze = 4, /**< A group/stripe was frozen (final row count) */
  kPendingFree = 5, /**< Its owner dropped a block: allocated until kFree */
  kLogVersion = 6   /**< Format version, in `offset` */
};

/** Newest log format this build reads and writes. */
inline constexpr clio::run::u64 kAllocLogVersion = 2;

/**
 * Device space a block takes: allocators give out whole 4 KiB units. A held
 * block counts as free (GetStats), so it must count for what comes back.
 * @param size the block's size
 * @return its size in whole units
 */
inline constexpr clio::run::u64 HeldSpace(clio::run::u64 size) {
  constexpr clio::run::u64 kUnit = 4096;
  return (size + kUnit - 1) / kUnit * kUnit;
}

/**
 * Who asked for a block to be held: one container of the pool whose metadata
 * log must be durable before the block may be reused (#1605).
 */
struct HoldOwner {
  clio::run::u64 pool_ = 0;       /**< Pool id, major << 32 | minor */
  clio::run::u32 container_ = 0;  /**< Container id within that pool */

  /** @return whether both name the same container */
  bool operator==(const HoldOwner &o) const {
    return pool_ == o.pool_ && container_ == o.container_;
  }
};

/**
 * Fixed-size binary record (packed POD, host byte order, 40 bytes).
 *
 * Field meaning depends on `type`:
 *  - kAlloc / kFree:   group_id (0 for plain bdev), block_type, offset, size.
 *  - kGroupOpen:       group_id, block_type = k, offset = logical_base,
 *                      size = num_rows, row = first_row.
 *  - kGroupFreeze:     group_id, size = num_rows.
 *  - kPendingFree:     as kFree, plus the owner: row = pool, reserved =
 *                      container.
 *  - kLogVersion:      offset = version.
 */
struct AllocLogRecord {
  clio::run::u32 type;        /**< AllocLogType */
  clio::run::u32 group_id;    /**< Allocator/group namespace (0 = plain bdev) */
  clio::run::u32 block_type;  /**< Block size category, or k for kGroupOpen */
  clio::run::u32 reserved;    /**< Owner container of kPendingFree, else 0 */
  clio::run::u64 offset;      /**< Block offset, or logical_base for kGroupOpen */
  clio::run::u64 size;        /**< Block size, or num_rows for group records */
  clio::run::u64 row;         /**< first_row for kGroupOpen, owner pool of
                                   kPendingFree */
};
static_assert(sizeof(AllocLogRecord) == 40,
              "AllocLogRecord must be exactly 40 bytes");

/** A recovered live block within a group. */
struct LiveBlock {
  clio::run::u64 offset;
  clio::run::u64 size;
  clio::run::u32 block_type;
  bool held = false;  /**< kPendingFree seen: waits for its owner's log */
  HoldOwner owner;    /**< who holds it (held only) */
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
   * @return true on success (including the disabled/empty-path case); false
   *         if the file cannot be opened or a newer build wrote it
   */
  bool Open(const std::string &path, bool recover) {
    std::lock_guard<std::mutex> lock(mu_);
    path_ = path;
    buffer_.clear();
    enabled_ = !path.empty();
    live_.clear();
    groups_.clear();
    live_cache_valid_ = false;
    held_bytes_ = 0;
    version_ = 1;
    refused_ = false;
    write_failed_ = false;
    if (!enabled_) {
      return true;  // Disabled: success, but nothing on disk.
    }
    namespace fs = std::filesystem;
    bool exists = fs::exists(path_);
    if (recover && exists) {
      ReplayFileLocked();
      if (refused_) {
        enabled_ = false;  // the file is left exactly as it is
        errno = ENOTSUP;
        return false;
      }
    }
    // Ensure the file exists so a later Flush()/append always has a target.
    CloseFileLocked();
    if (!OpenAppendLocked()) {
      enabled_ = false;
      return false;
    }
    if (!exists) SyncDirOf(path_);  // the new file's name, for a power loss
    return true;
  }

  /** @return true if the last Open refused a newer build's log. */
  bool Newer() {
    std::lock_guard<std::mutex> lock(mu_);
    return refused_;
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

  /**
   * Append a pending-free record: the block's owner dropped it, but it stays
   * allocated -- also across a restart -- until LogFree, or until a LogAlloc
   * of the same block cancels the mark.
   * @param group_id allocator namespace of the block
   * @param offset block offset
   * @param size block size
   * @param block_type block size category
   * @param owner whose metadata log must be durable first
   */
  void LogPendingFree(clio::run::u32 group_id, clio::run::u64 offset,
                      clio::run::u64 size, clio::run::u32 block_type,
                      const HoldOwner &owner) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return;
    if (version_ < kAllocLogVersion) {
      buffer_.push_back(VersionRecord());
      version_ = kAllocLogVersion;
    }
    LiveBlock b{offset, size, block_type, true, owner};
    buffer_.push_back(PendingRecord(group_id, b));
  }

  /**
   * Make sure a block its owner still uses is allocated (restart): cancel a
   * pending free of it, and add it when its allocation record was lost.
   * @param group_id allocator namespace of the block
   * @param offset block offset
   * @param size block size
   * @param block_type block size category
   * @return true if it was not allocated, so the caller's allocator must be
   *         told too
   */
  bool LogInUse(clio::run::u32 group_id, clio::run::u64 offset,
                clio::run::u64 size, clio::run::u32 block_type) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_) return false;
    AppendLocked();
    auto &blocks = live_[group_id];
    auto it = blocks.find(offset);
    const bool known = it != blocks.end() && it->second.size >= size;
    if (known && !it->second.held) return false;
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kAlloc);
    rec.group_id = group_id;
    rec.block_type = known ? it->second.block_type : block_type;
    rec.offset = offset;
    rec.size = known ? it->second.size : size;
    buffer_.push_back(rec);
    return !known;
  }

  /**
   * Blocks one owner holds (see LogPendingFree).
   * @param group_id allocator namespace
   * @param owner the owner asking
   * @return its held blocks
   */
  std::vector<LiveBlock> held(clio::run::u32 group_id, const HoldOwner &owner) {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<LiveBlock> out;
    auto git = live_.find(group_id);
    if (git == live_.end()) return out;
    for (const auto &kv : git->second) {
      if (kv.second.held && kv.second.owner == owner) out.push_back(kv.second);
    }
    return out;
  }

  /** Space held across all groups and owners (appended records), in whole
   *  units (HeldSpace). */
  clio::run::u64 held_bytes() {
    std::lock_guard<std::mutex> lock(mu_);
    return held_bytes_;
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
      if (write_failed_) return false;  // a record is not in the file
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
   * block (no frees), plus the marks of held blocks. Written to a temp file and atomically renamed over the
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
    if (!OpenAppendLocked()) enabled_ = false;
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

  /** Number of record slots in use on disk (SlotsFor leaves some empty). */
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

  /** Bytes of records in the file, without zeros behind them (for tests). */
  clio::run::u64 file_size() {
    std::lock_guard<std::mutex> lock(mu_);
    return end_;
  }

  /**
   * Make a file's creation or rename durable (fsync its directory).
   * @param path the file
   */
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

 private:
  std::string path_;
  std::vector<AllocLogRecord> buffer_;
  bool enabled_ = false;
  std::FILE *file_ = nullptr;  /**< Append handle, open while enabled */
  /** Zeros written ahead of the records at a time (Linux only), about 1 MiB:
   *  whole records, so that one appended at the file's end is still read. */
  static constexpr clio::run::u64 kReserveBytes =
      ((1ull << 20) / sizeof(AllocLogRecord)) * sizeof(AllocLogRecord);
  clio::run::u64 end_ = 0;       /**< where the next record goes */
  clio::run::u64 reserved_ = 0;  /**< the file's length: zeros from end_ on */
  bool write_failed_ = false;    /**< a record did not reach the file (sticky) */
  bool unsynced_ = false;      /**< Appended since the last fsync */
  clio::run::u64 append_seq_ = 0;   /**< Bumped by every AppendLocked write */
  clio::run::u64 durable_seq_ = 0;  /**< append_seq_ covered by a completed sync */
  clio::run::u64 records_on_disk_ = 0;
  clio::run::u64 held_bytes_ = 0;  /**< HeldSpace of the held blocks in live_ */
  clio::run::u64 version_ = 1;     /**< Version the file declares */
  bool refused_ = false;           /**< Replay met a format it cannot read */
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
    if (version_ > 1) snap->push_back(VersionRecord());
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
        if (b.held) snap->push_back(PendingRecord(gkv.first, b));
      }
    }
    compacting_ = true;
    tail_.clear();
    return true;
  }

  /** @return the record that declares this build's log format. */
  static AllocLogRecord VersionRecord() {
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kLogVersion);
    rec.offset = kAllocLogVersion;
    return rec;
  }

  /**
   * Render a held block as its kPendingFree record.
   * @param group_id allocator namespace of the block
   * @param b the held block
   * @return the record
   */
  static AllocLogRecord PendingRecord(clio::run::u32 group_id,
                                      const LiveBlock &b) {
    AllocLogRecord rec{};
    rec.type = static_cast<clio::run::u32>(AllocLogType::kPendingFree);
    rec.group_id = group_id;
    rec.block_type = b.block_type;
    rec.reserved = b.owner.container_;
    rec.offset = b.offset;
    rec.size = b.size;
    rec.row = b.owner.pool_;
    return rec;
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

  /**
   * Open the append handle at the end of the file. On Linux it is no O_APPEND
   * handle: records go over the zeros ReserveLocked puts behind them.
   * @return true on success
   */
  bool OpenAppendLocked() {
    namespace fs = std::filesystem;
    file_ = std::fopen(path_.c_str(), "ab");
    if (file_ == nullptr) return false;
    std::error_code ec;
    end_ = static_cast<clio::run::u64>(fs::file_size(path_, ec));
    if (ec) end_ = 0;
    reserved_ = end_;
#ifdef __linux__
    std::fclose(file_);  // it only created the file
    file_ = std::fopen(path_.c_str(), "r+b");
    if (file_ == nullptr) return false;
    if (ec || std::fseek(file_, static_cast<long>(end_), SEEK_SET) != 0) {
      CloseFileLocked();
      return false;
    }
#endif
    return true;
  }

  /**
   * Write zeros ahead when the next records would make the file longer. A
   * file that keeps its length is synced without the file system's metadata,
   * and the drive takes such syncs of several files together. Replay takes
   * the zeros for the end. Best effort: without them the records extend it.
   * @param bytes length of the records about to be written
   */
  void ReserveLocked(clio::run::u64 bytes) {
#ifdef __linux__
    if (end_ + bytes <= reserved_) return;
    const std::string zeros(bytes + kReserveBytes, '\0');
    const ssize_t n = ::pwrite(::fileno(file_), zeros.data(), zeros.size(),
                               static_cast<off_t>(end_));
    if (n > 0) reserved_ = std::max<clio::run::u64>(reserved_, end_ + n);
#else
    (void)bytes;
#endif
  }

  /**
   * Lay records out so that none crosses a disk sector: a zero record, which
   * replay skips, fills a slot that would. Records have no checksum, and a
   * power loss can keep one sector of a write and not the next: the rest of
   * a record would then read as zeros, "free offset 0" for one.
   * @param at where in the file the first one goes
   * @param recs the records
   * @return what to write there
   */
  static std::vector<AllocLogRecord> SlotsFor(
      clio::run::u64 at, const std::vector<AllocLogRecord> &recs) {
    constexpr clio::run::u64 kSector = 512;
    std::vector<AllocLogRecord> slots;
    slots.reserve(recs.size() + recs.size() / 8 + 1);
    for (const AllocLogRecord &rec : recs) {
      if (at % kSector + sizeof(rec) > kSector) {
        slots.push_back(AllocLogRecord{});
        at += sizeof(rec);
      }
      slots.push_back(rec);
      at += sizeof(rec);
    }
    return slots;
  }

  /** Write the buffer to the append handle (no fsync) and apply it. */
  void AppendLocked() {
    if (!enabled_ || buffer_.empty() || file_ == nullptr) return;
    const std::vector<AllocLogRecord> slots = SlotsFor(end_, buffer_);
    const clio::run::u64 bytes = slots.size() * sizeof(AllocLogRecord);
    ReserveLocked(bytes);
    if (std::fwrite(slots.data(), sizeof(AllocLogRecord), slots.size(),
                    file_) != slots.size() ||
        std::fflush(file_) != 0) {
      if (!write_failed_) {
        HLOG(kError, "Allocator log {}: write failed ({}); every sync of it "
             "fails until a restart", path_, std::strerror(errno));
      }
      write_failed_ = true;
    }
    end_ += bytes;
    if (compacting_) tail_.insert(tail_.end(), buffer_.begin(), buffer_.end());
    for (const auto &rec : buffer_) {
      ApplyRecordLocked(rec);
    }
    records_on_disk_ += slots.size();
    buffer_.clear();
    unsynced_ = true;
    ++append_seq_;
  }

  /** Close the append handle if open, cutting the zeros behind the records. */
  void CloseFileLocked() {
    if (file_ != nullptr) {
#ifdef __linux__
      if (reserved_ > end_ && !write_failed_ &&
          ::ftruncate(::fileno(file_), static_cast<off_t>(end_)) == 0) {
        reserved_ = end_;
      }
#endif
      std::fclose(file_);
      file_ = nullptr;
    }
  }

  /**
   * Forget a block's held mark before its entry is replaced or erased.
   * @param blocks blocks of one group
   * @param offset the block
   */
  void UnholdLocked(const std::map<clio::run::u64, LiveBlock> &blocks,
                    clio::run::u64 offset) {
    auto it = blocks.find(offset);
    if (it != blocks.end() && it->second.held) {
      held_bytes_ -= HeldSpace(it->second.size);
    }
  }

  /** Apply a single record to the in-memory recovered model. */
  void ApplyRecordLocked(const AllocLogRecord &rec) {
    switch (static_cast<AllocLogType>(rec.type)) {
      case AllocLogType::kAlloc: {
        LiveBlock b{rec.offset, rec.size, rec.block_type};
        auto &blocks = live_[rec.group_id];
        UnholdLocked(blocks, rec.offset);
        blocks[rec.offset] = b;
        break;
      }
      case AllocLogType::kPendingFree: {
        // Only of a block that is allocated: never creates one.
        auto git = live_.find(rec.group_id);
        if (git == live_.end()) break;
        auto it = git->second.find(rec.offset);
        if (it == git->second.end()) break;
        if (!it->second.held) held_bytes_ += HeldSpace(it->second.size);
        it->second.held = true;
        it->second.owner = HoldOwner{rec.row, rec.reserved};
        break;
      }
      case AllocLogType::kFree: {
        auto git = live_.find(rec.group_id);
        if (git != live_.end()) {
          UnholdLocked(git->second, rec.offset);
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
      case AllocLogType::kLogVersion:
        version_ = std::max(version_, rec.offset);
        break;
      default:
        break;
    }
    live_cache_valid_ = false;
  }

  /** @return whether this build knows the record type. */
  static bool KnownType(clio::run::u32 type) {
    return type >= static_cast<clio::run::u32>(AllocLogType::kAlloc) &&
           type <= static_cast<clio::run::u32>(AllocLogType::kLogVersion);
  }

  /**
   * Replay the on-disk file into the recovered model. Sets refused_ when a
   * newer build wrote it; cuts a torn or garbage tail off, so that records
   * appended later stay aligned and are not taken for a newer format.
   */
  void ReplayFileLocked() {
    std::FILE *f = std::fopen(path_.c_str(), "rb");
    if (f == nullptr) return;
    AllocLogRecord rec{};
    clio::run::u64 count = 0;      // whole records read
    clio::run::u64 good = 0;       // records up to the last known one
    clio::run::u32 unknown = 0;    // first unknown type (0: none)
    while (!refused_ && std::fread(&rec, sizeof(rec), 1, f) == 1) {
      ++count;
      if (!KnownType(rec.type)) {  // zeroes are a hole a crash left
        if (unknown == 0) unknown = rec.type;
        continue;
      }
      good = count;
      const bool newer =
          rec.type == static_cast<clio::run::u32>(AllocLogType::kLogVersion) &&
          rec.offset > kAllocLogVersion;
      if (unknown != 0 || newer) {
        RefuseLocked(newer ? rec.offset : 0, unknown);
        break;
      }
      ApplyRecordLocked(rec);
    }
    std::fclose(f);
    if (refused_) return;
    records_on_disk_ = good;
    CutTailLocked(good * sizeof(AllocLogRecord), unknown != 0);
  }

  /**
   * Note that this build cannot read the log.
   * @param version version the log declares (0: undeclared)
   * @param type unknown record type met (0: none)
   */
  void RefuseLocked(clio::run::u64 version, clio::run::u32 type) {
    refused_ = true;
    live_.clear();
    groups_.clear();
    held_bytes_ = 0;
    HLOG(kError, "Allocator log {} was written by a newer build (version {}, "
         "unknown record type {}; this build reads up to version {}). It is "
         "left untouched: start the build that wrote it.", path_, version,
         type, kAllocLogVersion);
  }

  /**
   * Cut the file after its last readable record.
   * @param bytes length to keep
   * @param garbage whether what follows is more than zeros written ahead
   */
  void CutTailLocked(clio::run::u64 bytes, bool garbage) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const clio::run::u64 size = fs::file_size(path_, ec);
    if (ec || size <= bytes) return;
    if (garbage || size - bytes < sizeof(AllocLogRecord)) {
      HLOG(kWarning, "Allocator log {}: cut {} unreadable byte(s) off its end "
           "(torn by a crash)", path_, size - bytes);
    }
    fs::resize_file(path_, bytes, ec);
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
