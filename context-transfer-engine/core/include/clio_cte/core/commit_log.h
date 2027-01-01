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

#ifndef WRPCTE_CORE_COMMIT_LOG_H_
#define WRPCTE_CORE_COMMIT_LOG_H_

#include <clio_cte/core/transaction_log.h>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <algorithm>
#include <string>
#include <vector>

namespace clio::cte::core {

/** A shard's newest record that a commit record vouches for. */
struct CommitShardSeq {
  uint32_t shard_;  /**< blob shard i: 2i; tag shard i: 2i + 1 */
  uint64_t seq_;    /**< that shard must hold this seq (or a later one) */
};

/** One commit record. */
struct CommitRecord {
  uint64_t cut_ = 0;    /**< every WAL record below it is committed */
  uint64_t round_ = 0;  /**< round number (diagnostic) */
  /** Shards whose tail was not yet known durable when the cut was taken. */
  std::vector<CommitShardSeq> shards_;
};

/**
 * The WAL's commit file (#1615): `<metadata_log_path>.commit`.
 *
 * Each record is one commit point: every WAL record with a seq below its
 * `cut` names data that was durable when the record was written. Seqs are
 * global across shards and survive shard rewrites, so one cut is every
 * shard's position. A round writes its commit record in parallel with the
 * WAL shard fsyncs, so the record also names, per shard whose tail was not
 * yet durable, the newest seq that shard held below the cut. A record is
 * valid only if every shard it names still holds that seq or a later one: a
 * shard loads up to its first bad record, so then every record of it below
 * the cut is intact. After a power loss replay keeps the WAL4 records below
 * the cut of the last valid record and drops the rest.
 *
 * File: [u32 magic "WCM2"] then records
 * [u32 size][u64 cut][u64 round][u32 n][n x (u32 shard, u64 seq)]
 * [u32 crc32c of size and payload]. A torn or corrupt record ends the file
 * for readers. Open() and Compact() rewrite it to the newest complete
 * commit point (naming no shard) plus any newer record, so it stays small
 * and nothing is appended behind a bad tail. On Linux a rewrite also writes
 * zeros behind the records, and later records go over them: the file does not
 * grow, so a commit flushes the drive without the file system's own metadata
 * (4 ms -> 2 ms). To a reader the zeros are a torn record, the end.
 */
class CommitLog {
 public:
  static constexpr uint32_t kMagic = 0x57434D32;  // "WCM2"
  /** Compact once the file grows past this many bytes. */
  static constexpr uint64_t kCompactBytes = 64 * 1024;
  /** Largest shard list a record may carry (sanity bound for readers). */
  static constexpr uint32_t kMaxShards = 1u << 16;
  /** Zeros written behind the records at a rewrite (Linux only): room for
   *  every record until the next compaction. */
  static constexpr uint64_t kReserveBytes = kCompactBytes + 4096;

  CommitLog() = default;
  CommitLog(const CommitLog &) = delete;
  CommitLog &operator=(const CommitLog &) = delete;
  ~CommitLog() { CloseFd(); }

  /**
   * Read the commit records of a file, up to the first torn or bad one.
   * @param path the commit file
   * @param out the records, in file order
   * @return true if the file exists and starts with the magic
   */
  static bool ReadAll(const std::string &path,
                      std::vector<CommitRecord> &out) {
    out.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    std::string bytes((std::istreambuf_iterator<char>(in)),
                      std::istreambuf_iterator<char>());
    uint32_t magic = 0;
    if (bytes.size() < 4) return false;
    std::memcpy(&magic, bytes.data(), 4);
    if (magic != kMagic) return false;
    size_t off = 4;
    while (true) {
      CommitRecord rec;
      size_t used = 0;
      if (!Decode(bytes.data() + off, bytes.size() - off, rec, used)) break;
      if (!out.empty() && rec.cut_ < out.back().cut_) break;
      out.push_back(std::move(rec));
      off += used;
    }
    return true;
  }

  /**
   * Read the cut of the last good commit record, whatever it names.
   * @param path the commit file
   * @param cut set to its cut (0 when there is none)
   * @param records if not null, set to the number of good records
   * @return true if the file exists and starts with the magic
   */
  static bool ReadLast(const std::string &path, uint64_t &cut,
                       uint64_t *records = nullptr) {
    std::vector<CommitRecord> recs;
    const bool ok = ReadAll(path, recs);
    cut = recs.empty() ? 0 : recs.back().cut_;
    if (records != nullptr) *records = recs.size();
    return ok;
  }

  /**
   * The commit point a set of shards supports: the cut of the last record
   * every shard it names still backs.
   * @param recs the commit records, in file order
   * @param shard_max the highest seq each shard loads (0 if none)
   * @return every WAL4 record below this is committed (0: none)
   */
  static uint64_t Committed(
      const std::vector<CommitRecord> &recs,
      const std::function<uint64_t(uint32_t)> &shard_max) {
    // CLIO_TEST_NO_COMMIT_FALLBACK=1 trusts the last record whatever its
    // shards hold: the torn-shard test's control.
    const char *no_fallback = std::getenv("CLIO_TEST_NO_COMMIT_FALLBACK");
    if (no_fallback != nullptr && no_fallback[0] == '1') {
      return recs.empty() ? 0 : recs.back().cut_;
    }
    for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
      bool valid = true;
      for (const auto &s : it->shards_) {
        if (shard_max(s.shard_) < s.seq_) {
          valid = false;
          break;
        }
      }
      if (valid) return it->cut_;
    }
    return 0;
  }

  /**
   * Open the commit file for appending, rewriting it to one record for
   * `cut` that names no shard (none if `cut` is 0). The caller has found
   * that cut valid against the shards and made them durable.
   * @param path the commit file
   * @param cut the commit point replay settled on
   * @return true on success
   */
  bool Open(const std::string &path, uint64_t cut) {
    std::lock_guard<std::mutex> lk(mu_);
    path_ = path;
    kept_.clear();
    last_cut_ = cut;
    complete_cut_ = cut;
    round_ = 0;
    return RewriteLocked();
  }

  /**
   * Write a commit point and fsync it. Its round fsyncs the shards in
   * parallel: until MarkComplete(cut), the point holds only if each shard
   * it names keeps the seq given. A cut that does not advance writes
   * nothing. A failure is sticky, as for the WAL (fsyncgate).
   * @param cut every WAL record below it is written, its data durable
   * @param shards the shards whose tail was not yet durable at the cut
   * @return true once the record is durable
   */
  bool Append(uint64_t cut, const std::vector<CommitShardSeq> &shards) {
    std::lock_guard<std::mutex> lk(mu_);
    if (failed_) return false;
    // Never opened: the core has no WAL, so there is nothing to commit.
    if (path_.empty()) return true;
    if (cut <= last_cut_) return true;
    CommitRecord rec;
    rec.cut_ = cut;
    rec.round_ = ++round_;
    rec.shards_ = shards;
    const std::string buf = Encode(rec);
    if (!WriteRecordLocked(buf)) return FailLocked();
    last_cut_ = cut;
    size_ += buf.size();
    kept_.push_back(std::move(rec));
    if (size_ > kCompactBytes && !RewriteLocked()) return FailLocked();
    return true;
  }

  /**
   * Note that a round's shard fsyncs all succeeded: its commit point no
   * longer depends on the shards' tails.
   * @param cut that round's cut
   */
  void MarkComplete(uint64_t cut) {
    std::lock_guard<std::mutex> lk(mu_);
    complete_cut_ = std::max(complete_cut_, cut);
    kept_.erase(std::remove_if(kept_.begin(), kept_.end(),
                               [this](const CommitRecord &r) {
                                 return r.cut_ <= complete_cut_;
                               }),
                kept_.end());
  }

  /**
   * Rewrite the file to its newest complete commit point (naming no shard)
   * and, if one is newer, the last record as written. Called at a snapshot
   * before the shards are truncated: a record naming a seq the truncation
   * removes must not be the only one left.
   * @return true on success
   */
  bool Compact() {
    std::lock_guard<std::mutex> lk(mu_);
    if (failed_ || path_.empty()) return false;
    return RewriteLocked();
  }

  /** @return whether Open() was called (the core writes a WAL) */
  bool IsOpen() {
    std::lock_guard<std::mutex> lk(mu_);
    return !path_.empty();
  }

  /** @return the cut of the last durable commit record (0 if none) */
  uint64_t LastCut() {
    std::lock_guard<std::mutex> lk(mu_);
    return last_cut_;
  }

  /** @return the file's size as this object last wrote it */
  uint64_t Size() {
    std::lock_guard<std::mutex> lk(mu_);
    return size_;
  }

  /**
   * Encode one record.
   * @param rec the record
   * @return its bytes
   */
  static std::string Encode(const CommitRecord &rec) {
    const uint32_t n = static_cast<uint32_t>(rec.shards_.size());
    const uint32_t size = 8 + 8 + 4 + n * 12;
    std::string buf(4 + size + 4, '\0');
    char *p = buf.data();
    std::memcpy(p, &size, 4);
    std::memcpy(p + 4, &rec.cut_, 8);
    std::memcpy(p + 12, &rec.round_, 8);
    std::memcpy(p + 20, &n, 4);
    for (uint32_t i = 0; i < n; ++i) {
      std::memcpy(p + 24 + i * 12, &rec.shards_[i].shard_, 4);
      std::memcpy(p + 28 + i * 12, &rec.shards_[i].seq_, 8);
    }
    const uint32_t crc = TransactionLog::Crc32c(0, p, 4 + size);
    std::memcpy(p + 4 + size, &crc, 4);
    return buf;
  }

 private:
  /**
   * Decode one record.
   * @param p bytes
   * @param len how many are left
   * @param rec OUT the record
   * @param used OUT its length
   * @return false if it is torn or corrupt
   */
  static bool Decode(const char *p, size_t len, CommitRecord &rec,
                     size_t &used) {
    if (len < 4) return false;
    uint32_t size = 0;
    std::memcpy(&size, p, 4);
    if (size < 20 || (size - 20) % 12 != 0 ||
        (size - 20) / 12 > kMaxShards || len < 4ull + size + 4) {
      return false;
    }
    uint32_t crc = 0;
    std::memcpy(&crc, p + 4 + size, 4);
    if (TransactionLog::Crc32c(0, p, 4 + size) != crc) return false;
    uint32_t n = 0;
    std::memcpy(&rec.cut_, p + 4, 8);
    std::memcpy(&rec.round_, p + 12, 8);
    std::memcpy(&n, p + 20, 4);
    if (n != (size - 20) / 12) return false;
    rec.shards_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      std::memcpy(&rec.shards_[i].shard_, p + 24 + i * 12, 4);
      std::memcpy(&rec.shards_[i].seq_, p + 28 + i * 12, 8);
    }
    used = 4 + size + 4;
    return true;
  }

  /**
   * Write a record behind the last one and make it durable (mu_ held).
   * @param buf the encoded record
   * @return true on success; else errno says why
   */
  bool WriteRecordLocked(const std::string &buf) {
#ifdef __linux__
    // Never by appending: the end of the file is behind the zeros.
    if (fd_ < 0) {
      errno = EBADF;
      return false;
    }
    size_t done = 0;
    while (done < buf.size()) {
      const ssize_t n = ::pwrite(fd_, buf.data() + done, buf.size() - done,
                                 static_cast<off_t>(size_ + done));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      done += static_cast<size_t>(n);
    }
    // Also covers the new length should a record ever pass the zeros.
    return ::fdatasync(fd_) == 0;
#else
    {
      std::ofstream out(path_, std::ios::binary | std::ios::app);
      out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
      out.flush();
      if (out.fail()) return false;
    }
    return TransactionLog::FsyncPath(path_);
#endif
  }

  /**
   * Open the file just rewritten for WriteRecordLocked (mu_ held).
   * @return true on success
   */
  bool OpenFd() {
#ifdef __linux__
    CloseFd();
    fd_ = ::open(path_.c_str(), O_WRONLY | O_CLOEXEC);
    return fd_ >= 0;
#else
    return true;
#endif
  }

  /** Close the descriptor of WriteRecordLocked, if open. */
  void CloseFd() {
#ifdef __linux__
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
  }

  /**
   * Durably replace the file with the magic, the newest complete commit
   * point naming no shard, and the newer records as written (mu_ held).
   * @return true on success
   */
  bool RewriteLocked() {
    std::string bytes(4, '\0');
    const uint32_t magic = kMagic;
    std::memcpy(bytes.data(), &magic, 4);
    std::vector<CommitRecord> keep;
    if (complete_cut_ != 0) {
      CommitRecord done;
      done.cut_ = complete_cut_;
      keep.push_back(done);
    }
    for (const auto &rec : kept_) {
      if (rec.cut_ > complete_cut_) keep.push_back(rec);
    }
    for (const auto &rec : keep) bytes += Encode(rec);
    const std::string tmp = path_ + ".tmp";
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (out.fail()) return false;
#ifdef __linux__
      // Not needed for correctness: on a full disk records extend the file.
      const std::string zeros(kReserveBytes, '\0');
      out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
      out.flush();
#endif
    }
    if (!TransactionLog::DurableReplace(tmp, path_)) return false;
    size_ = bytes.size();
    if (!OpenFd()) return false;
    kept_.erase(std::remove_if(kept_.begin(), kept_.end(),
                               [this](const CommitRecord &r) {
                                 return r.cut_ <= complete_cut_;
                               }),
                kept_.end());
    return true;
  }

  /**
   * Record a failed append or fsync, sticky (mu_ held).
   * @return false
   */
  bool FailLocked() {
    const int err = errno;
    failed_ = true;
    HLOG(kError, "CommitLog: write or sync of {} failed ({}); every later "
         "commit fails until a restart", path_, std::strerror(err));
    return false;
  }

  std::mutex mu_;
  std::string path_;
  uint64_t last_cut_ = 0;
  uint64_t complete_cut_ = 0;
  uint64_t round_ = 0;
  uint64_t size_ = 0;
  /** Records in the file whose rounds have not completed (normally at
   *  most one: rounds run one at a time). */
  std::vector<CommitRecord> kept_;
  bool failed_ = false;
#ifdef __linux__
  int fd_ = -1;  ///< the file, for WriteRecordLocked
#endif
};

}  // namespace clio::cte::core

#endif  // WRPCTE_CORE_COMMIT_LOG_H_
