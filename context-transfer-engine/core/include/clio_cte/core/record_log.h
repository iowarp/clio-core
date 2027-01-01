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

/**
 * Append-only, self-checking record log for one container's durable state.
 *
 * Shared by CTE modules that keep a node-local slice of metadata (the
 * clio-fs namespace shard, stream sizes and merge plans). Every mutation
 * appends one record with a single write(2), so a daemon crash (kill -9)
 * loses nothing that returned to the caller. At startup the log is replayed,
 * a torn tail is cut off, and the owner rewrites its live state as a compact
 * snapshot.
 *
 * Record: [u32 magic][u32 len][u8 type][payload(len)][u32 fnv1a(type+payload)]
 */
#ifndef CLIO_CTE_CORE_RECORD_LOG_H_
#define CLIO_CTE_CORE_RECORD_LOG_H_

#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <clio_runtime/clio_runtime.h>

namespace clio::cte::core {

/** @return this boot's id (CLIO_TEST_BOOT_ID overrides it in tests) */
std::string CurrentBootId();

/** One container's append-only record log (thread-safe). */
class RecordLog {
 public:
  RecordLog() = default;
  ~RecordLog();
  RecordLog(const RecordLog &) = delete;
  RecordLog &operator=(const RecordLog &) = delete;

  /** Version of the records this build writes. A build that changes them must
   *  write a kFormatRecord with a higher one as the log's first record. */
  static constexpr clio::run::u32 kFormatVersion = 1;
  /** Record type that states the log's version, [u32]; Replay skips it. A
   *  log without one has version 1. */
  static constexpr clio::run::u32 kFormatRecord = 0xFF;

  /**
   * Open (creating parent directories and the file) for replay + append. A
   * log whose first record is intact and states a higher version is refused
   * and left as it is; a torn one opens as before.
   * @param path log file path
   * @param discard the caller drops what the log holds (a fresh start): do
   *        not look at the version
   * @return true on success; false also if a newer build wrote it (Newer)
   */
  bool Open(const std::string &path, bool discard = false);

  /** @return true if the last Open refused a newer build's log. */
  bool Newer() const { return newer_; }

  /** @return true once Open succeeded. */
  bool IsOpen() const { return fd_ >= 0; }

  /**
   * Replay every intact record in order, then cut the file after the last
   * intact one (a crash can leave a torn final record).
   * @param fn called with (record type, payload) per record
   * @return number of records replayed
   */
  size_t Replay(
      const std::function<void(clio::run::u32, const std::string &)> &fn);

  /**
   * Append one record. No-op when not open.
   * @param type record type (low 8 bits are stored)
   * @param payload encoded record body
   * @return false when the write failed (errno says why: ENOSPC on a full
   *         device); true when it landed or the log is not open
   */
  bool Append(clio::run::u32 type, const std::string &payload);

  /**
   * fsync the log so every appended record survives power loss (Append
   * alone survives only a process crash). Records can be appended meanwhile.
   * @return true on success, or when the log is not open; false from a
   *         failure on, until Rewrite succeeds
   */
  bool Sync();

  /** @return true when the log holds records no finished Sync/Rewrite covers. */
  bool Unsynced();

  /**
   * Atomically replace the log with `records` (write temp, fsync, rename)
   * and keep appending to the new file.
   * @param records full snapshot of the live state
   * @return true on success (the old log stays in place on failure)
   */
  bool Rewrite(
      const std::vector<std::pair<clio::run::u32, std::string>> &records);

  /** @return bytes appended since the last Open/Rewrite. */
  clio::run::u64 BytesSinceCompact() const { return since_compact_; }

 private:
  /**
   * Serialize one record into `out`.
   * @param type record type
   * @param payload record body
   * @param out destination buffer (appended to)
   */
  static void Frame(clio::run::u32 type, const std::string &payload,
                    std::string *out);

  /**
   * The version the open file states in its first record.
   * @return the version; 1 if it states none or the record is not intact
   */
  clio::run::u32 FileVersion();

  /** Zeros written ahead of the records at a time (Linux only). */
  static constexpr size_t kReserveBytes = 1u << 20;

  /**
   * Write zeros ahead if the next record would make the file longer (mu_
   * held): a file that keeps its length is synced without the file system's
   * own metadata. Replay takes them for the end. Best effort.
   * @param bytes length of the record about to be written
   */
  void Reserve(size_t bytes);

  std::string path_;
  bool newer_ = false;  ///< the last Open refused a newer build's log
  /** Held by a whole Sync and by every change of fd_; taken before mu_. */
  std::mutex sync_mu_;
  int fd_ = -1;
  std::mutex mu_;
  clio::run::u64 since_compact_ = 0;
  clio::run::u64 end_ = 0;       ///< where the next record goes
  clio::run::u64 reserved_ = 0;  ///< file length: zeros from end_ on
  bool unsynced_ = false;  ///< records the last fsync did not cover
  bool syncing_ = false;   ///< an fsync is under way
  bool sync_failed_ = false;  ///< an fsync failed: Sync fails until Rewrite
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_RECORD_LOG_H_
