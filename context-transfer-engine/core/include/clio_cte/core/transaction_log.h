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

#ifndef WRPCTE_CORE_TRANSACTION_LOG_H_
#define WRPCTE_CORE_TRANSACTION_LOG_H_

#include <clio_runtime/clio_runtime.h>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace clio::cte::core {

/** Transaction types for the WAL */
enum class TxnType : uint8_t {
  kCreateNewBlob = 0,
  kExtendBlob = 1,
  kClearBlob = 2,
  kDelBlob = 3,
  kCreateTag = 4,
  kDelTag = 5,
  /**
   * Blob's stored bytes were transformed (issue #818).
   *
   * A separate record rather than a field on kCreateNewBlob for two reasons.
   * The transform is only known at the END of a put, after the bytes have been
   * written, whereas kCreateNewBlob is logged when the blob is first created.
   * And replay must be able to re-apply the mark on top of a blob that
   * kCreateNewBlob has just reinserted with default (untransformed) state --
   * see ReplayTransactionLogs.
   *
   * Appending a type is safe for an older runtime: its replay chain ignores
   * types it does not recognise, which leaves it exactly where it was before
   * this record existed.
   */
  kSetBlobTransform = 6,
  /**
   * Replace one replica's block layout (issue #886).
   *
   * A separate record from kExtendBlob for the same appending-is-safe reason
   * as kSetBlobTransform: an older runtime replaying a newer WAL skips the
   * unknown type, losing only replica layouts it could not have addressed
   * anyway -- the primary's kExtendBlob records replay untouched. Folding a
   * replica index into kExtendBlob instead would make every old record
   * unreadable.
   *
   * Semantics mirror kExtendBlob: the record holds the replica's FULL block
   * layout at log time (full replacement on replay, not a delta).
   */
  kExtendReplica = 7,
  /**
   * Blob is an expendable cache copy (kCtePutDroppable).
   *
   * Separate from kCreateNewBlob because droppability is classified under the
   * per-blob write token, which is acquired after the create record is
   * written. Without this record, replay restores every blob as authoritative,
   * and since droppability is write-once it can never be marked again.
   *
   * Appending a type is safe for an older runtime: replay ignores types it
   * does not recognise.
   */
  kSetBlobDroppable = 8,
  /**
   * Full replacement of a tag's name identity: its canonical name plus every
   * alias (hard link) bound to it (issue: renames/hard links lost on crash).
   *
   * RenameTag and GetOrCreateTagAlias/DelTag's alias-unlink and
   * promote-alias-to-canonical paths mutated TagInfo::tag_name_/aliases_ and
   * tag_name_to_id_ purely in memory, with no WAL record at all -- only the
   * ORIGINAL kCreateTag binding survived a restart, so a rename or hard link
   * made after the last FlushMetadata snapshot (and before a crash) vanished.
   * A full-identity record (not a delta) after ANY of those mutations is
   * simplest to replay correctly regardless of which shard/seq order the
   * records land in -- see ApplyWalSetTagIdentity.
   */
  kSetTagIdentity = 9,
  /**
   * Set one key of a tag's xattr section (TagXattrTask). The record holds
   * the key's full value, so replay is an upsert.
   */
  kSetTagXattr = 10,
  /**
   * Remove one key of a tag's xattr section, or the whole section when the
   * key is empty.
   */
  kDelTagXattr = 11,
  /**
   * A name was bound to a tag on the container that holds the name's
   * binding (TxnCreateTag payload). Replay rebinds; a later record wins.
   */
  kBindName = 12,
  /** A name's binding was dropped (TxnCreateTag payload: name, its tag). */
  kUnbindName = 13,
  /**
   * A put changed only the END of a blob's block layout (issue #1488): the
   * record holds the blocks from index first_ on, and replay keeps the
   * replayed blob's first first_ blocks and replaces the rest. A small
   * append to a blob of N blocks logs one or two blocks instead of N; a
   * clio-fs directory block blob (one delta frame per commit) was logging
   * ~110 blocks, ~9 KB, per create.
   *
   * Positional, not a delta: applying a record twice, or on a layout that a
   * snapshot already brought past it, leaves the same result once the later
   * records replay, so it is as safe as kExtendBlob around snapshots.
   *
   * An older runtime skips this type and would restore such a blob at its
   * last full kExtendBlob layout: do not downgrade across a crash.
   */
  kExtendBlobTail = 14,
  /**
   * The newest versioned change of a tag name this container applied
   * (TxnNameVersion, #1519): replay restores it, so a change older than
   * it that is still in flight when the container restarts is dropped
   * there as before the crash. An older runtime skips this type.
   */
  kNameVersion = 15,
};

/** A single block entry within TxnExtendBlob */
struct TxnExtendBlobBlock {
  clio::run::u32 bdev_major_;
  clio::run::u32 bdev_minor_;
  clio::run::PoolQuery target_query_;
  clio::run::u64 target_offset_;
  clio::run::u64 size_;
};

/** Payload: create a new blob (metadata only, no blocks yet) */
struct TxnSetBlobDroppable {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  clio::run::u32 droppable_;
};

struct TxnCreateNewBlob {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  float score_;
  /** Wall-clock ns of the create (issue #796); 0 = not recorded. Trailing
   *  field: an older runtime ignores it, and records without it read 0. */
  clio::run::u64 wall_ns_ = 0;
};

/** Payload: extend (or replace) blob blocks */
struct TxnExtendBlob {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  std::vector<TxnExtendBlobBlock> new_blocks_;
  /** Wall-clock ns of the content change (issue #796); 0 when the record
   *  only moves or restores the layout. Trailing, as in TxnCreateNewBlob. */
  clio::run::u64 wall_ns_ = 0;
};

/** Payload: replace the blocks of a blob from index first_ on (#1488). */
struct TxnExtendBlobTail {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  /** Blocks before this index are unchanged and not in the record. */
  clio::run::u32 first_ = 0;
  /** Bytes the first first_ blocks hold (what a replay that is missing some
   *  of them counts as lost). */
  clio::run::u64 prefix_bytes_ = 0;
  /** The layout from index first_ to the end. */
  std::vector<TxnExtendBlobBlock> blocks_;
  /** Wall-clock ns of the content change (#796), as in TxnExtendBlob. */
  clio::run::u64 wall_ns_ = 0;
};

/** Payload: replace one replica's block layout (issue #886) */
struct TxnExtendReplica {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  clio::run::u32 replica_;  // 1-based, Context::replica_ semantics
  std::string replica_name_;
  float score_ = -1.0f;       // the replica's own placement score
  clio::run::u32 flags_ = 0;  // REPLICA_* bits
  clio::run::u32 transform_flags_ = 0;  // THIS copy's transform state (#886)
  float min_score_ = -1.0f;   // organizer rescore floor (-1 = none)
  std::vector<TxnExtendBlobBlock> new_blocks_;
};

/** Payload: clear all blocks from a blob */
struct TxnClearBlob {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
};

/** Payload: mark a blob's stored bytes as transformed (issue #818) */
struct TxnSetBlobTransform {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
  clio::run::u32 transform_flags_;
};

/** Payload: delete a blob */
struct TxnDelBlob {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string blob_name_;
};

/** Payload: create a tag */
struct TxnCreateTag {
  std::string tag_name_;
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
};

/** Payload: delete a tag. `aliases_` is the FULL alias list at the moment of
 *  delete, captured so replay can drop every alias's tag_name_to_id_
 *  binding, not just the canonical name -- otherwise a hard-linked tag
 *  deleted before a crash left its alias names dangling after restart. */
struct TxnDelTag {
  std::string tag_name_;
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::vector<std::string> aliases_;
};

/** Payload: full replacement of a tag's name identity (issue: renames/hard
 *  links lost on crash). See TxnType::kSetTagIdentity. */
struct TxnSetTagIdentity {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string canonical_name_;
  std::vector<std::string> aliases_;
};

/** Payload: a tag name's newest applied version (TxnType::kNameVersion). */
struct TxnNameVersion {
  std::string name_;
  clio::run::u64 ver_ = 0;
};

/** Payload: set or remove one key of a tag's xattr section (value unused
 *  for kDelTagXattr; an empty key there removes every key). */
struct TxnTagXattr {
  clio::run::u32 tag_major_;
  clio::run::u32 tag_minor_;
  std::string key_;
  std::string value_;
};

/**
 * One record read back from a WAL shard by TransactionLog::Load(): the
 * transaction type, its GLOBAL sequence number (see seq_counter_ below), and
 * the raw (type-specific) payload bytes to hand to the matching
 * Deserialize*() helper.
 */
struct WalRecord {
  TxnType type_;
  clio::run::u64 seq_;
  std::vector<char> payload_;
  int shard_ = -1; /**< replay's index of the shard file it came from */
};

/**
 * Header-only Write-Ahead Transaction Log.
 *
 * Record format on disk:
 *   [u8 txn_type][u64 seq][u32 payload_size][payload bytes]
 *
 * The payload bytes are a simple binary serialization (not cereal) so the
 * on-disk format is self-contained.
 *
 * Every shard file opens with a 4-byte format magic (kWalMagic) so a reader
 * can tell this (post-sequence-number) format apart from the pre-existing
 * one that had no magic and no per-record seq. This branch is new (no
 * deployed WAL predates it), so an old-format file is simply rejected with a
 * log line rather than parsed -- see Load().
 */
class TransactionLog {
 public:
  /** Format marker written as the first 4 bytes of every WAL shard file
   *  created by this (sequence-numbered) record format. */
  static constexpr uint32_t kWalMagic = 0x57414C34;  // "WAL4"

  /** Magic of the format before WAL4: the same records without the CRC32C
   *  that now ends each one. Load() reads it; an existing WAL3 shard is
   *  rewritten as WAL4 before anything is appended to it. */
  static constexpr uint32_t kWalMagicV3 = 0x57414C33;  // "WAL3"

  /** "WAL" followed by a version digit newer than this build's: refused
   *  (a newer build wrote it), never read as foreign or appended to. */
  /**
   * The format magic a shard file opens with.
   * @param path shard file
   * @return the magic, or 0 if the file is missing or shorter than 4 bytes
   */
  static uint32_t FileMagic(const std::string &path) {
    return ReadFileMagic(path);
  }

  static bool IsNewerMagic(uint32_t magic) {
    const uint32_t digit = magic & 0xFFu;
    return (magic >> 8) == (kWalMagic >> 8) && digit > (kWalMagic & 0xFFu) &&
           digit <= '9';
  }

  /** Magic of the previous format: identical records, except that the raw
   *  PoolQuery in kExtendBlob / kExtendReplica blocks is
   *  PoolQuery::kLegacySize bytes (before the federation id was appended,
   *  issue #270). Load() reads it and upgrades those payloads; an existing
   *  WAL2 shard is migrated to WAL3 before anything is appended to it. */
  static constexpr uint32_t kWalMagicV2 = 0x57414C32;  // "WAL2"

  /**
   * Test hook: CLIO_TEST_OLD_FORMAT=1 makes this build write WAL3 like the
   * builds before WAL4 (new files and snapshot rewrites alike), so a test
   * can build an older build's store and then upgrade it.
   * @return true if the hook is set
   */
  static bool ForcedWal3() {
    const char *v = std::getenv("CLIO_TEST_OLD_FORMAT");
    return v != nullptr && v[0] == '1';
  }

  /**
   * CRC32C (Castagnoli) of a buffer, continuing from `crc`.
   * @param crc the CRC so far (0 to start)
   * @param data bytes to add
   * @param n how many
   * @return the updated CRC
   */
  static uint32_t Crc32c(uint32_t crc, const void *data, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
      std::array<uint32_t, 256> t{};
      for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
        t[i] = c;
      }
      return t;
    }();
    const auto *p = static_cast<const unsigned char *>(data);
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
  }

  /**
   * The CRC32C a WAL4 record ends with: over its type, seq, size and payload.
   * @param type_byte record type
   * @param seq record sequence number
   * @param payload record payload
   * @return the checksum
   */
  static uint32_t RecordCrc(uint8_t type_byte, clio::run::u64 seq,
                            const std::vector<char> &payload) {
    const uint32_t size = static_cast<uint32_t>(payload.size());
    uint32_t crc = Crc32c(0, &type_byte, sizeof(type_byte));
    crc = Crc32c(crc, &seq, sizeof(seq));
    crc = Crc32c(crc, &size, sizeof(size));
    return Crc32c(crc, payload.data(), payload.size());
  }

  TransactionLog() = default;
  ~TransactionLog() { Close(); }

  /** Open (or create) the WAL file in append mode. A brand-new (empty or
   *  absent) file gets the format magic written first; an existing file is
   *  left exactly as it is -- appending must never rewrite bytes a
   *  not-yet-replayed reader may still need. */
  void Open(const std::string &file_path, clio::run::u64 capacity_bytes) {
    std::lock_guard<std::mutex> sl(sync_mu_);
    Configure(file_path, capacity_bytes);
    OpenFile();
  }

  /**
   * Set the shard's file and capacity without opening it. Records logged
   * while the shard is not open are dropped (WriteRecord), which is how a
   * volatile core keeps its shards without writing a WAL.
   * @param file_path path of this shard's file
   * @param capacity_bytes compaction threshold for this shard
   */
  void Configure(const std::string &file_path, clio::run::u64 capacity_bytes) {
    file_path_ = file_path;
    capacity_bytes_ = capacity_bytes;
    buffer_.reserve(4096);
  }

  /**
   * Start logging to the configured file (the core became persistent).
   * Serialized with Log() by the shard mutex, so a concurrent record is
   * either dropped or fully written.
   */
  void Activate() {
    std::lock_guard<std::mutex> sl(sync_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    if (!ofs_.is_open()) OpenFile();
  }

  /**
   * Stop logging (the core became volatile): flush and close the file.
   * Later records are dropped until Activate().
   */
  void Deactivate() {
    std::lock_guard<std::mutex> sl(sync_mu_);
    std::lock_guard<std::mutex> lk(mu_);
    CloseFile();
  }

  /** @return true while records are being written to the file */
  bool IsActive() {
    std::lock_guard<std::mutex> lk(mu_);
    return ofs_.is_open();
  }

 private:
  /** Open file_path_ for append; a new or empty file gets the magic. */
  void OpenFile() {
    namespace fs = std::filesystem;
    // error_code overload: the file can vanish between a check and the stat
    // (a test or a compaction removing it); never throw out of a coroutine.
    std::error_code ec;
    const auto sz = fs::file_size(file_path_, ec);
    const bool is_new = ec || sz == 0;
    const uint32_t magic = is_new ? 0 : ReadFileMagic(file_path_);
    if (IsNewerMagic(magic)) {
      // Written by a newer build: appending in this format would corrupt it
      // and replaying it is impossible. The shard stays closed and the core
      // refuses to start (Refused()).
      refused_ = true;
      HLOG(kError, "TransactionLog: {} was written by a newer build (format "
           "WAL{}); this build reads up to WAL{} and refuses it", file_path_,
           static_cast<char>(magic & 0xFFu), static_cast<char>(kWalMagic & 0xFFu));
      return;
    }
    // An older build's shard stays WAL3, which that build can still read,
    // until a snapshot covers its records and TruncateThrough rewrites it as
    // WAL4: converting it here would hide every record since the last
    // snapshot from that build. A WAL2 shard becomes WAL3 (issue #270).
    if (magic == kWalMagicV2) MigrateLegacyFile();
    crc_ = is_new ? new_wal4_ && !ForcedWal3() : magic == kWalMagic;
    if (!is_new) CutBadTail();
    OpenStream(is_new ? 0 : FileLength());
    OpenSyncFd();
    if (is_new && ofs_.is_open()) {
      WriteMagic();
      // Sync() covers the file's bytes, not its name in the directory.
      if (!FsyncParentDir(file_path_)) {
        HLOG(kError, "TransactionLog: cannot sync the directory of the new "
             "file {} ({}); a power loss may lose the file", file_path_,
             std::strerror(errno));
      }
    }
    // Nothing here is known to be durable yet: not a new file's magic and
    // name, nor the records of a runtime that was killed before its last sync.
    if (ofs_.is_open()) dirty_ = true;
  }

  /**
   * Cut the shard back to its last good record before anything is appended
   * (#1616). Records appended after a zeroed or torn tail would sit behind a
   * record no load gets past, and the next restart would drop them all. The
   * file as it was is copied to <shard>.bad.<offset> first, so nothing is
   * destroyed, and the cut is reported at error level.
   */
  void CutBadTail() {
    namespace fs = std::filesystem;
    const uint32_t magic = ReadFileMagic(file_path_);
    if (magic != kWalMagic && magic != kWalMagicV3) return;
    LoadResult res = LoadChecked();
    // Records a killed run left are in the page cache, not known durable:
    // the next commit round names them (UnsyncedSeqLocked).
    for (const auto &rec : res.records) {
      max_logged_seq_ = std::max(max_logged_seq_, rec.seq_);
    }
    if (res.foreign || res.valid_end >= res.file_size) return;
    if (res.zero_tail) {  // the space a killed runtime had written ahead
      std::error_code ec;
      fs::resize_file(file_path_, res.valid_end, ec);
      if (!ec) return;
    }
    ReportDropped(res);
    const std::string kept =
        file_path_ + ".bad." + std::to_string(res.valid_end);
    std::error_code copy_ec, cut_ec;
    fs::copy_file(file_path_, kept, fs::copy_options::overwrite_existing,
                  copy_ec);
    PruneBadCopies();
    fs::resize_file(file_path_, res.valid_end, cut_ec);
    if (cut_ec) {
      HLOG(kError,
           "TransactionLog: could not cut {} to {} bytes ({}); records "
           "appended now are lost at the next restart",
           file_path_, res.valid_end, cut_ec.message());
      return;
    }
    FsyncPath(file_path_);
    HLOG(kError, "TransactionLog: cut {} to {} bytes; the file as it was is {}",
         file_path_, res.valid_end, copy_ec ? "not kept (copy failed)" : kept);
  }

  /** How many <shard>.bad.<offset> copies CutBadTail keeps per shard. */
  static constexpr size_t kMaxBadCopies = 3;

  /** Remove all but the newest kMaxBadCopies copies of this shard's cut
   *  tails, so repeated cuts cannot fill the disk. */
  void PruneBadCopies() const {
    namespace fs = std::filesystem;
    const fs::path shard(file_path_);
    const std::string prefix = shard.filename().string() + ".bad.";
    std::vector<std::pair<fs::file_time_type, fs::path>> copies;
    std::error_code ec;
    for (const auto &e : fs::directory_iterator(shard.parent_path(), ec)) {
      const std::string name = e.path().filename().string();
      if (name.compare(0, prefix.size(), prefix) != 0) continue;
      std::error_code tec;
      copies.emplace_back(fs::last_write_time(e.path(), tec), e.path());
    }
    if (copies.size() <= kMaxBadCopies) return;
    std::sort(copies.begin(), copies.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    for (size_t i = kMaxBadCopies; i < copies.size(); ++i) {
      std::error_code rec;
      fs::remove(copies[i].second, rec);
    }
  }

  /**
   * Read the 4-byte format magic a shard file opens with.
   * @param path shard file
   * @return the magic, or 0 if the file is missing or shorter than 4 bytes
   */
  static uint32_t ReadFileMagic(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary);
    uint32_t magic = 0;
    if (!ifs.is_open()) return 0;
    ifs.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    return ifs.good() ? magic : 0;
  }

  /**
   * Rewrite a WAL2 shard as WAL3 (issue #270), so records appended after it
   * share one format. Load() already upgrades every record it returns; they
   * are written to a temp file under the WAL3 magic and durably renamed over
   * the shard. On failure the shard is left as it was (and appending would
   * then mix formats, so the error is loud).
   */
  void MigrateLegacyFile() {
    const std::string tmp = file_path_ + ".v3tmp";
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      uint32_t magic = kWalMagicV3;
      out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
      for (const auto &rec : Load()) {
        WriteRecordTo(out, rec.type_, rec.seq_, rec.payload_, false);
      }
    }
    if (!DurableReplace(tmp, file_path_)) {
      HLOG(kError,
           "TransactionLog: could not migrate WAL2 shard {} to WAL3; new "
           "records appended to it will not replay",
           file_path_);
      return;
    }
    HLOG(kInfo, "TransactionLog: migrated {} from WAL2 to WAL3", file_path_);
  }

  /**
   * Upgrade one record of a WAL2 shard to the WAL3 payload layout: in
   * kExtendBlob / kExtendReplica, every block's raw PoolQuery grows from
   * PoolQuery::kLegacySize bytes to sizeof(PoolQuery). The appended bytes
   * are the new trailing fields' defaults (no federation: all zero). Other
   * record types are unchanged.
   * @param type record type
   * @param payload WAL2 payload
   * @return the WAL3 payload (the input unchanged if it cannot be parsed:
   *         replay then reports it as corrupt, as it would have before)
   */
  static std::vector<char> UpgradeLegacyPayload(TxnType type,
                                                const std::vector<char> &payload) {
    if (type != TxnType::kExtendBlob && type != TxnType::kExtendReplica) {
      return payload;
    }
    constexpr size_t kOld = clio::run::PoolQuery::kLegacySize;
    constexpr size_t kGrow = sizeof(clio::run::PoolQuery) - kOld;
    try {
      size_t off = 0;
      ReadU32(payload, off);  // tag_major_
      ReadU32(payload, off);  // tag_minor_
      ReadString(payload, off);  // blob_name_
      if (type == TxnType::kExtendReplica) {
        ReadU32(payload, off);     // replica_
        ReadString(payload, off);  // replica_name_
        ReadFloat(payload, off);   // score_
        ReadU32(payload, off);     // flags_
        ReadU32(payload, off);     // transform_flags_
        ReadFloat(payload, off);   // min_score_
      }
      const clio::run::u32 n = ReadCount(
          payload, off, 2 * sizeof(clio::run::u32) + kOld +
                            2 * sizeof(clio::run::u64));
      std::vector<char> out(payload.begin(), payload.begin() + off);
      out.reserve(payload.size() + n * kGrow);
      for (clio::run::u32 i = 0; i < n; ++i) {
        const size_t blk = 2 * sizeof(clio::run::u32) + kOld;
        Need(payload, off, blk + 2 * sizeof(clio::run::u64));
        out.insert(out.end(), payload.begin() + off, payload.begin() + off + blk);
        out.insert(out.end(), kGrow, 0);
        off += blk;
        out.insert(out.end(), payload.begin() + off,
                   payload.begin() + off + 2 * sizeof(clio::run::u64));
        off += 2 * sizeof(clio::run::u64);
      }
      out.insert(out.end(), payload.begin() + off, payload.end());
      return out;
    } catch (const std::out_of_range &) {
      return payload;
    }
  }

  /**
   * Open ofs_ to write from `end` on. On Linux it is no append stream: the
   * end of the file may be behind zeros written ahead (Reserve).
   * @param end where the next record goes
   */
  void OpenStream(clio::run::u64 end) {
    ofs_.open(file_path_, std::ios::binary | std::ios::app);
#ifdef __linux__
    if (ofs_.is_open()) {
      ofs_.close();  // it created the file if there was none
      ofs_.open(file_path_, std::ios::binary | std::ios::in | std::ios::out);
      if (ofs_.is_open()) ofs_.seekp(static_cast<std::streamoff>(end));
    }
#endif
    end_.store(end);
    reserved_ = end;
  }

  /**
   * Close ofs_ and cut off the zeros written ahead. After a failed write the
   * file stays as it is: end_ may not be where its records end.
   */
  void CloseStream() {
    ofs_.flush();
    const bool good = !ofs_.fail();
    ofs_.close();
#ifdef __linux__
    if (good && reserved_ > end_.load() && sync_fd_ >= 0 &&
        ::ftruncate(sync_fd_, static_cast<off_t>(end_.load())) == 0) {
      reserved_ = end_.load();
    }
#else
    (void)good;
#endif
  }

  /** Zeros written ahead of the records at a time (Linux, WAL4 only). */
  static constexpr clio::run::u64 kReserveBytes = 1ull << 20;

  /**
   * Write zeros ahead if the next record would make the file longer (mu_
   * held). A file that keeps its length is synced without the file system's
   * own metadata, and the drive takes such syncs of several shards together.
   * A load takes the zeros for the end; WAL3 records have no checksum to tell
   * a torn one by, so such a shard gets none. Best effort: without the zeros
   * the record extends the file.
   * @param bytes length of the record about to be written
   */
  void Reserve(clio::run::u64 bytes) {
#ifdef __linux__
    const clio::run::u64 end = end_.load();
    if (!crc_ || sync_fd_ < 0 || end + bytes <= reserved_) return;
    const std::string zeros(bytes + kReserveBytes, '\0');
    const ssize_t n = ::pwrite(sync_fd_, zeros.data(), zeros.size(),
                               static_cast<off_t>(end));
    if (n > 0) {
      reserved_ = std::max(reserved_, end + static_cast<clio::run::u64>(n));
    }
#else
    (void)bytes;
#endif
  }

  /**
   * Make what `fd` names durable, its length included.
   * @param fd the file
   * @return true on success
   */
  static bool SyncFd(int fd) {
#ifdef __linux__
    return ::fdatasync(fd) == 0;
#elif !defined(_WIN32)
    return ::fsync(fd) == 0;
#else
    (void)fd;
    return false;
#endif
  }

  /**
   * Open the descriptor Sync() fsyncs: the file ofs_ writes, not whatever
   * the path names when Sync runs. A path renamed over (compaction) or
   * unlinked would otherwise sync another file, or fail with ENOENT.
   */
  void OpenSyncFd() {
#ifndef _WIN32
    CloseSyncFd();
    if (ofs_.is_open()) {
      sync_fd_ = ::open(file_path_.c_str(), O_RDWR | O_CLOEXEC);
    }
#endif
  }

  /** Close the descriptor OpenSyncFd opened. */
  void CloseSyncFd() {
#ifndef _WIN32
    if (sync_fd_ >= 0) ::close(sync_fd_);
#endif
    sync_fd_ = -1;
  }

  /**
   * Write a new shard file holding the records of the first `end` bytes of
   * this one whose seq is above `seq` (TruncateThrough's first phase).
   * @param tmp the file to write
   * @param seq highest seq the snapshot covers
   * @param end bytes of this shard to read (a record boundary)
   * @param wal4 write WAL4 (else WAL3)
   * @return false if a write failed (a full volume): the copy is short
   */
  bool WriteKeptRecords(const std::string &tmp, clio::run::u64 seq,
                        clio::run::u64 end, bool wal4 = true) const {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    uint32_t magic = wal4 ? kWalMagic : kWalMagicV3;
    out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    for (const auto &rec : Load(end)) {
      if (rec.seq_ > seq) {
        WriteRecordTo(out, rec.type_, rec.seq_, rec.payload_, wal4);
      }
    }
    out.flush();
    return !out.fail();
  }

  /**
   * Append this shard's bytes past `end` -- whole records appended since
   * TruncateThrough's first phase -- to `tmp` (mu_ held).
   * @param tmp the rewritten shard
   * @param end where the first phase stopped
   * @return false if the copy failed
   */
  bool CopyTail(const std::string &tmp, clio::run::u64 end) const {
    const clio::run::u64 now = Size();
    if (now <= end) return true;
    std::ifstream in(file_path_, std::ios::binary);
    std::ofstream out(tmp, std::ios::binary | std::ios::app);
    if (!in.is_open() || !out.is_open()) return false;
    in.seekg(static_cast<std::streamoff>(end));
    std::vector<char> buf(now - end);
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (static_cast<clio::run::u64>(in.gcount()) != buf.size()) return false;
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    out.flush();
    return !out.fail();
  }

  /**
   * Flush and close the file and the descriptor Sync() fsyncs (sync_mu_
   * held).
   */
  void CloseFile() {
    if (ofs_.is_open()) CloseStream();
    CloseSyncFd();
    end_.store(0);
  }

  /**
   * Record a failed sync, sticky (mu_ held; see Sync()).
   * @param stream_failed whether a write to the file failed (else the fsync)
   * @return false
   */
  bool SyncFailedLocked(bool stream_failed) {
    const int err = errno;
    sync_failed_ = true;
    dirty_ = true;
    HLOG(kError, "TransactionLog: sync of {} failed ({}); this log reports "
         "every later sync as failed until a restart", file_path_,
         stream_failed ? "a write to it failed" : std::strerror(err));
    return false;
  }


 public:

  /**
   * Global sequence-number source for records this log writes (issue: WAL
   * cross-shard replay ordering). Records are sharded per-worker
   * (blob_txn_logs_[wid % N] / tag_txn_logs_[wid % N]), so two records for
   * the SAME blob can land in different shard files; ReplayTransactionLogs
   * used to apply shards strictly in file-index order, which is not the
   * same as the order the records were actually written in and could apply
   * a full-block-replacement record (kExtendBlob/kExtendReplica) OUT of
   * order, regressing a blob to an earlier, shorter layout. Every shard of
   * one core container now draws its per-record seq from the SAME atomic
   * counter (owned by Runtime, one per container), so merging every
   * shard's records by seq at replay recovers true write order regardless
   * of which shard each record landed in. Not owned: the counter outlives
   * this object for the container's whole lifetime.
   */
  void SetSeqCounter(std::atomic<clio::run::u64> *seq_counter) {
    seq_counter_ = seq_counter;
  }

  // ---- Log helpers for each transaction type ----

  void Log(TxnType type, const TxnSetBlobDroppable &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteU32(buffer_, txn.droppable_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnCreateNewBlob &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteFloat(buffer_, txn.score_);
    WriteU64(buffer_, txn.wall_ns_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnExtendBlob &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteU32(buffer_, static_cast<clio::run::u32>(txn.new_blocks_.size()));
    for (const auto &blk : txn.new_blocks_) {
      WriteU32(buffer_, blk.bdev_major_);
      WriteU32(buffer_, blk.bdev_minor_);
      WriteRaw(buffer_, &blk.target_query_, sizeof(clio::run::PoolQuery));
      WriteU64(buffer_, blk.target_offset_);
      WriteU64(buffer_, blk.size_);
    }
    WriteU64(buffer_, txn.wall_ns_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnExtendBlobTail &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteU32(buffer_, txn.first_);
    WriteU64(buffer_, txn.prefix_bytes_);
    WriteU32(buffer_, static_cast<clio::run::u32>(txn.blocks_.size()));
    for (const auto &blk : txn.blocks_) {
      WriteU32(buffer_, blk.bdev_major_);
      WriteU32(buffer_, blk.bdev_minor_);
      WriteRaw(buffer_, &blk.target_query_, sizeof(clio::run::PoolQuery));
      WriteU64(buffer_, blk.target_offset_);
      WriteU64(buffer_, blk.size_);
    }
    WriteU64(buffer_, txn.wall_ns_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnExtendReplica &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteU32(buffer_, txn.replica_);
    WriteString(buffer_, txn.replica_name_);
    WriteFloat(buffer_, txn.score_);
    WriteU32(buffer_, txn.flags_);
    WriteU32(buffer_, txn.transform_flags_);
    WriteFloat(buffer_, txn.min_score_);
    WriteU32(buffer_, static_cast<clio::run::u32>(txn.new_blocks_.size()));
    for (const auto &blk : txn.new_blocks_) {
      WriteU32(buffer_, blk.bdev_major_);
      WriteU32(buffer_, blk.bdev_minor_);
      WriteRaw(buffer_, &blk.target_query_, sizeof(clio::run::PoolQuery));
      WriteU64(buffer_, blk.target_offset_);
      WriteU64(buffer_, blk.size_);
    }
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnClearBlob &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnDelBlob &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnSetBlobTransform &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.blob_name_);
    WriteU32(buffer_, txn.transform_flags_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnCreateTag &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteString(buffer_, txn.tag_name_);
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnDelTag &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteString(buffer_, txn.tag_name_);
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteStringVector(buffer_, txn.aliases_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnSetTagIdentity &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.canonical_name_);
    WriteStringVector(buffer_, txn.aliases_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnNameVersion &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteString(buffer_, txn.name_);
    WriteU64(buffer_, txn.ver_);
    WriteRecord(type, buffer_);
  }

  void Log(TxnType type, const TxnTagXattr &txn) {
    std::lock_guard<std::mutex> lk(mu_);
    buffer_.clear();
    WriteU32(buffer_, txn.tag_major_);
    WriteU32(buffer_, txn.tag_minor_);
    WriteString(buffer_, txn.key_);
    WriteString(buffer_, txn.value_);
    WriteRecord(type, buffer_);
  }

  /**
   * Flush pending writes to disk. A shard with nothing written since its
   * last successful sync is skipped: every durability point syncs all of
   * the runtime's shards, and fsyncing the clean ones cost a client fsync
   * ~16 device flushes for the one or two shards it actually touched.
   *
   * A failure is sticky (#1443). After a failed fsync the kernel may have
   * dropped the dirty pages and marked them clean, so a retry can succeed
   * with the records lost ("fsyncgate"); a failed write(2) means records
   * never reached the file. Either way no later sync of this log may report
   * durability, until a restart replays what the file actually holds.
   * @return true when every record written so far is durable
   */
  bool Sync() {
    // The fsync runs outside mu_: every record is already in the kernel
    // (WriteRecord flushes each one), so it needs no exclusion from Log(),
    // only from a change of sync_fd_ (sync_mu_). Holding mu_ across it
    // blocked every record of this shard -- the worker thread logging it --
    // for the whole fsync, hundreds of ms with a busy WAL.
    std::lock_guard<std::mutex> sl(sync_mu_);
    int fd = -1;
    clio::run::u64 target = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (sync_failed_) return false;
      if (!ofs_.is_open() || !dirty_) return true;
      ofs_.flush();
      if (ofs_.fail()) return SyncFailedLocked(true);
      dirty_ = false;  // a record logged from here on sets it again
      fd = sync_fd_;
      target = max_logged_seq_;
    }
    errno = 0;
#ifndef _WIN32
    const bool ok = fd >= 0 ? SyncFd(fd) : FsyncPath(file_path_);
#else
    (void)fd;
    const bool ok = FsyncPath(file_path_);
#endif
    std::lock_guard<std::mutex> lk(mu_);
    if (!ok) return SyncFailedLocked(false);
    synced_seq_ = std::max(synced_seq_, target);
    return true;
  }

  /**
   * The newest record of this shard not yet known durable, for a commit
   * record (#1615). Call with HoldAppends held. WAL3 shards are never cut,
   * so they report none.
   * @return its seq, or 0 if every record is durable (or not WAL4)
   */
  clio::run::u64 UnsyncedSeqLocked() const {
    if (!crc_ || max_logged_seq_ <= synced_seq_) return 0;
    return max_logged_seq_;
  }

  /** @return true while some record may not be durable: Sync() will fsync. */
  bool NeedsSync() {
    std::lock_guard<std::mutex> lk(mu_);
    return ofs_.is_open() && dirty_;
  }

  /**
   * Choose the framing a new (empty) shard file gets. The core passes false
   * while the store still has a shard an older build wrote, so no WAL4 file
   * appears before a snapshot of this build covers those records.
   * @param wal4 true for WAL4, false for WAL3
   */
  void SetNewFileWal4(bool wal4) {
    std::lock_guard<std::mutex> lk(mu_);
    new_wal4_ = wal4;
  }

  /** @return true if the open file uses WAL4 framing */
  bool IsWal4() {
    std::lock_guard<std::mutex> lk(mu_);
    return crc_;
  }

  /**
   * Block appends to this shard (seq assignment and write happen under the
   * same lock). The core holds every shard's lock while it reads the seq
   * counter, so every record below the value read is already written.
   * @return the held lock
   */
  std::unique_lock<std::mutex> HoldAppends() {
    return std::unique_lock<std::mutex>(mu_);
  }

  /** @return true if the shard's file is a newer build's format, which
   *  this build neither replays nor appends to */
  bool Refused() const { return refused_; }

  /** @return true once a write or fsync of this log has failed (sticky). */
  bool SyncFailed() {
    std::lock_guard<std::mutex> lk(mu_);
    return sync_failed_;
  }

  /**
   * fsync a file by path (works on any open of the inode, so a read-only
   * descriptor suffices).
   * @param path file to sync
   * @return true on success
   */
  static bool FsyncPath(const std::string &path) {
#ifdef _WIN32
    // _commit (FlushFileBuffers) needs a writable handle.
    const int fd = ::_open(path.c_str(), _O_RDWR | _O_BINARY);
    if (fd < 0) return false;
    const bool ok = ::_commit(fd) == 0;
    ::_close(fd);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
#endif
    return ok;
  }

  /**
   * fsync the directory holding `path`, making a create or rename of it
   * durable.
   * @param path file whose parent directory is synced
   * @return true on success
   */
  static bool FsyncParentDir(const std::string &path) {
#ifdef _WIN32
    // A directory cannot be opened or flushed through the CRT; NTFS journals
    // the rename itself.
    (void)path;
    return true;
#else
    std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) parent = ".";
    return FsyncPath(parent.string());
#endif
  }

  /**
   * Durably replace `path` with `tmp_path`: fsync the new file, rename it
   * over the old one, fsync the directory. A crash at any point leaves
   * either the complete old file or the complete new one.
   * @param tmp_path fully written replacement
   * @param path destination
   * @return true on success
   */
  static bool DurableReplace(const std::string &tmp_path,
                             const std::string &path) {
    if (!FsyncPath(tmp_path)) return false;
    std::error_code ec;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) return false;
    return FsyncParentDir(path);
  }

  /** @return bytes of records in the file, without zeros written ahead */
  clio::run::u64 Size() const {
    const clio::run::u64 end = end_.load();
    return end != 0 ? end : FileLength();
  }

  /** @return the file's length on disk (0 if there is none) */
  clio::run::u64 FileLength() const {
    namespace fs = std::filesystem;
    // Non-throwing: a file removed concurrently (exists() then file_size()
    // raced) threw filesystem_error out of a coroutine and aborted the
    // runtime (cte_blob_replicas_force_net, PR #1334 leak-check).
    std::error_code ec;
    const auto sz = fs::file_size(file_path_, ec);
    return ec ? 0 : static_cast<clio::run::u64>(sz);
  }

  /** One shard as read from disk: its good records and where they end. */
  struct LoadResult {
    std::vector<WalRecord> records;  /**< every record before the first bad one */
    clio::run::u64 valid_end = 0;    /**< file offset just past the last good record */
    clio::run::u64 file_size = 0;    /**< bytes considered (file size, or the limit) */
    bool foreign = false;            /**< the file does not open with a known magic */
    bool newer = false;              /**< written by a newer build: refused */
    bool zero_tail = false;          /**< only zeros follow the last record */
    std::string why;                 /**< why reading stopped before file_size */
  };

  /**
   * Load every record from the WAL file on disk, each carrying the GLOBAL
   * seq it was written with (see SetSeqCounter). A file that does not open
   * with kWalMagic predates the sequence-numbered format (or is corrupt);
   * it is rejected wholesale with a log line. Reading ends at the first
   * record that is cut short or does not decode; the bytes from there on
   * are reported at error level, never dropped silently (#1616).
   * @param limit read only the records within the file's first `limit`
   *        bytes (a record boundary; default: the whole file)
   * @return the records before the first bad one
   */
  std::vector<WalRecord> Load(clio::run::u64 limit = ~clio::run::u64(0)) const {
    LoadResult res = LoadChecked(limit);
    ReportDropped(res);
    return std::move(res.records);
  }

  /**
   * Read the shard like Load, without logging.
   * @param limit read only within the file's first `limit` bytes
   * @return the good records, where they end, and why reading stopped
   */
  LoadResult LoadChecked(clio::run::u64 limit = ~clio::run::u64(0)) const {
    LoadResult res;
    std::vector<WalRecord> &entries = res.records;
    namespace fs = std::filesystem;
    if (!fs::exists(file_path_)) return res;

    std::ifstream ifs(file_path_, std::ios::binary);
    if (!ifs.is_open()) return res;
    std::error_code size_ec;
    const clio::run::u64 file_size = std::min<clio::run::u64>(
        static_cast<clio::run::u64>(fs::file_size(file_path_, size_ec)),
        limit);
    if (size_ec) return res;
    res.file_size = file_size;

    uint32_t magic = 0;
    ifs.read(reinterpret_cast<char *>(&magic), sizeof(magic));
    const bool legacy = ifs.good() && magic == kWalMagicV2;
    // WAL4 ends every record with a CRC32C; WAL2/WAL3 records carry none.
    const bool checked = ifs.good() && magic == kWalMagic;
    if (ifs.good() && IsNewerMagic(magic)) {
      res.newer = true;
      res.why = "written by a newer build";
      return res;
    }
    if (!ifs.good() || (!checked && !legacy && magic != kWalMagicV3)) {
      HLOG(kWarning,
           "TransactionLog::Load: '{}' is not a sequence-numbered WAL file "
           "(missing/mismatched format magic) -- ignoring it. Old-format "
           "WALs from before this change are not replayable; wipe the "
           "metadata_log_path to start a fresh log.",
           file_path_);
      res.foreign = true;
      return res;
    }
    res.valid_end = sizeof(magic);

    while (ifs.peek() != EOF &&
           static_cast<clio::run::u64>(ifs.tellg()) < file_size) {
      uint8_t type_byte;
      ifs.read(reinterpret_cast<char *>(&type_byte), sizeof(type_byte));
      if (!ifs.good()) break;

      clio::run::u64 seq = 0;
      ifs.read(reinterpret_cast<char *>(&seq), sizeof(seq));
      if (!ifs.good()) break;

      uint32_t payload_size;
      ifs.read(reinterpret_cast<char *>(&payload_size), sizeof(payload_size));
      if (!ifs.good()) break;

      // A torn tail (crash mid-append) or a corrupt length must end the
      // load, not drive a multi-GB allocation off a garbage u32 (#725).
      const std::streamoff pos = ifs.tellg();
      if (pos < 0 || static_cast<clio::run::u64>(pos) + payload_size >
                         file_size) {
        res.why = "a record claims more bytes than the file holds";
        break;
      }
      std::vector<char> payload(payload_size);
      ifs.read(payload.data(), payload_size);
      if (static_cast<uint32_t>(ifs.gcount()) != payload_size) break;
      if (checked) {
        uint32_t crc = 0;
        ifs.read(reinterpret_cast<char *>(&crc), sizeof(crc));
        if (!ifs.good() || static_cast<clio::run::u64>(ifs.tellg()) >
                               file_size) {
          break;  // cut short: reported below
        }
        if (crc != RecordCrc(type_byte, seq, payload)) {
          res.why = "a record fails its checksum (type " +
                    std::to_string(type_byte) + ", seq " +
                    std::to_string(seq) + ")";
          break;
        }
      }

      if (legacy) {
        payload = UpgradeLegacyPayload(static_cast<TxnType>(type_byte), payload);
      }
      // A zeroed or garbage tail (a power loss can leave the file's size
      // without its bytes) parses as records that do not decode. The shard
      // ends at the first one: nothing after it can be trusted (#1616).
      if (!Decodes(static_cast<TxnType>(type_byte), payload)) {
        res.why = "a record does not decode (type " +
                  std::to_string(type_byte) + ", seq " + std::to_string(seq) +
                  ", " + std::to_string(payload_size) + " bytes)";
        break;
      }
      entries.push_back(
          WalRecord{static_cast<TxnType>(type_byte), seq, std::move(payload)});
      res.valid_end = static_cast<clio::run::u64>(ifs.tellg());
    }
    if (res.valid_end < file_size && res.why.empty()) {
      res.why = "a record header is cut short";
    }
    res.zero_tail = checked && res.valid_end < file_size &&
                    OnlyZeros(file_path_, res.valid_end, file_size);
    return res;
  }

  /**
   * @param path a file
   * @param from first byte to look at
   * @param to end of the range
   * @return whether that range could be read and holds only zeros
   */
  static bool OnlyZeros(const std::string &path, clio::run::u64 from,
                        clio::run::u64 to) {
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(from));
    std::vector<char> buf(64 * 1024);
    while (from < to) {
      const size_t n = static_cast<size_t>(
          std::min<clio::run::u64>(buf.size(), to - from));
      in.read(buf.data(), static_cast<std::streamsize>(n));
      if (static_cast<size_t>(in.gcount()) != n) return false;
      for (size_t i = 0; i < n; ++i) {
        if (buf[i] != 0) return false;
      }
      from += n;
    }
    return true;
  }

  /**
   * Log, at error level, the part of a shard a load could not use.
   * @param res the result of LoadChecked on this shard
   */
  void ReportDropped(const LoadResult &res) const {
    if (res.foreign || res.valid_end >= res.file_size) return;
    if (res.zero_tail) return;  // space written ahead: nothing was lost
    HLOG(kError,
         "TransactionLog: {}: {} at offset {}; kept {} records, dropped the "
         "last {} bytes",
         file_path_, res.why, res.valid_end, res.records.size(),
         res.file_size - res.valid_end);
  }

  /**
   * Whether a record's payload decodes as its type. Types this build does
   * not know are accepted (replay skips them), so a newer build's record
   * types do not end an older build's shard.
   * @param type the record's type byte
   * @param p the record's payload
   * @return false if the payload is too short or inconsistent for the type
   */
  static bool Decodes(TxnType type, const std::vector<char> &p) {
    try {
      switch (type) {
        case TxnType::kCreateNewBlob: DeserializeCreateNewBlob(p); break;
        case TxnType::kExtendBlob: DeserializeExtendBlob(p); break;
        case TxnType::kClearBlob: DeserializeClearBlob(p); break;
        case TxnType::kDelBlob: DeserializeDelBlob(p); break;
        case TxnType::kCreateTag:
        case TxnType::kBindName:
        case TxnType::kUnbindName: DeserializeCreateTag(p); break;
        case TxnType::kDelTag: DeserializeDelTag(p); break;
        case TxnType::kSetBlobTransform: DeserializeSetBlobTransform(p); break;
        case TxnType::kExtendReplica: DeserializeExtendReplica(p); break;
        case TxnType::kSetBlobDroppable: DeserializeSetBlobDroppable(p); break;
        case TxnType::kSetTagIdentity: DeserializeSetTagIdentity(p); break;
        case TxnType::kSetTagXattr:
        case TxnType::kDelTagXattr: DeserializeTagXattr(p); break;
        case TxnType::kExtendBlobTail: DeserializeExtendBlobTail(p); break;
        case TxnType::kNameVersion: DeserializeNameVersion(p); break;
        default: break;
      }
    } catch (const std::exception &) {
      return false;
    }
    return true;
  }

  /** Truncate the WAL file (called after a full snapshot compaction). The
   *  freshly-truncated file gets the format magic rewritten immediately, so
   *  a crash right after truncation still leaves a well-formed (if empty)
   *  file rather than one Load() would reject. */
  void Truncate() { TruncateThrough(~clio::run::u64(0)); }

  /**
   * Drop every record whose global seq is <= `seq` -- the ones a snapshot
   * taken after `seq` was issued already contains -- and keep the rest. A
   * record logged while the snapshot was being built (seq > `seq`) may
   * describe state the snapshot never saw, so dropping it would lose that
   * update on the next restart. The shard is rewritten to a temp file and
   * durably renamed over the original.
   * @param seq highest seq the snapshot covers
   */
  void TruncateThrough(clio::run::u64 seq) {
    // Two phases, so records keep being appended meanwhile (only sync_mu_
    // is held): the records up to the file's current end are filtered into
    // the temp file outside mu_; then, under mu_, the bytes appended since
    // are copied over raw (whole records: each is flushed under mu_) and
    // the temp file replaces the shard. Rewriting a busy shard under mu_
    // blocked every record of it for the whole read, rewrite and fsync.
    std::lock_guard<std::mutex> sl(sync_mu_);
    clio::run::u64 end = 0;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (ofs_.is_open()) ofs_.flush();
      end = Size();
    }
    const std::string tmp = file_path_ + ".tmp";
    bool kept_ok = WriteKeptRecords(tmp, seq, end);
    std::lock_guard<std::mutex> lk(mu_);
    const bool was_open = ofs_.is_open();
    if (was_open) ofs_.flush();
    // A record that did not reach the file is lost, and the reopen below
    // clears the stream's error: note it, or a later Sync() would succeed.
    if (was_open && ofs_.fail()) SyncFailedLocked(true);
    // The rewrite is WAL4. Bytes appended to a WAL3 shard since the first
    // phase are WAL3 records and cannot be copied raw: filter the whole
    // shard again here instead (once per shard, at its first snapshot).
    const bool to_wal4 = !ForcedWal3();
    const bool legacy = ReadFileMagic(file_path_) != kWalMagic;
    if (legacy || !to_wal4) {
      kept_ok = WriteKeptRecords(tmp, seq, Size(), to_wal4);
    }
    const bool tail_ok =
        kept_ok && (legacy || !to_wal4 || CopyTail(tmp, end));
    clio::run::u64 now = Size();  // unless it is replaced
    if (was_open) CloseStream();
    CloseSyncFd();
    end_.store(0);
    if (!tail_ok || !DurableReplace(tmp, file_path_)) {
      HLOG(kError, "TransactionLog: could not rewrite {}; keeping it whole",
           file_path_);
    } else {
      now = FileLength();
      if (to_wal4) {
        crc_ = true;
        new_wal4_ = true;
      }
    }
    // A deactivated shard (volatile core) stays closed.
    if (was_open) {
      OpenStream(now);
      OpenSyncFd();
    }
  }

  /**
   * Rewrite the shard keeping only records below `cut`: after a reboot,
   * the records no commit record (CommitLog) covers are dropped from the
   * file, so a later restart on the same boot cannot replay them. The
   * shard must not be open.
   * @param cut first seq to drop
   */
  void KeepBelow(clio::run::u64 cut) {
    std::lock_guard<std::mutex> sl(sync_mu_);
    const std::string tmp = file_path_ + ".tmp";
    bool written = false;
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      uint32_t magic = kWalMagic;
      out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
      for (const auto &rec : Load()) {
        if (rec.seq_ < cut) {
          WriteRecordTo(out, rec.type_, rec.seq_, rec.payload_);
        }
      }
      out.flush();
      written = !out.fail();
    }
    if (!written || !DurableReplace(tmp, file_path_)) {
      HLOG(kError, "TransactionLog: could not drop the uncommitted records "
           "of {}", file_path_);
    }
  }

  /** Flush then close the file handle */
  void Close() {
    std::lock_guard<std::mutex> sl(sync_mu_);
    CloseFile();
  }

  // ---- Static deserialization helpers ----

  static TxnSetBlobDroppable DeserializeSetBlobDroppable(
      const std::vector<char> &data) {
    TxnSetBlobDroppable txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    txn.droppable_ = ReadU32(data, off);
    return txn;
  }

  static TxnCreateNewBlob DeserializeCreateNewBlob(const std::vector<char> &data) {
    TxnCreateNewBlob txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    txn.score_ = ReadFloat(data, off);
    txn.wall_ns_ = ReadTrailingU64(data, off);
    return txn;
  }

  static TxnExtendBlob DeserializeExtendBlob(const std::vector<char> &data) {
    TxnExtendBlob txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    clio::run::u32 num_blocks = ReadCount(data, off, kBlockRecordBytes);
    txn.new_blocks_.resize(num_blocks);
    for (clio::run::u32 i = 0; i < num_blocks; ++i) {
      txn.new_blocks_[i].bdev_major_ = ReadU32(data, off);
      txn.new_blocks_[i].bdev_minor_ = ReadU32(data, off);
      ReadRaw(data, off, &txn.new_blocks_[i].target_query_,
              sizeof(clio::run::PoolQuery));
      txn.new_blocks_[i].target_offset_ = ReadU64(data, off);
      txn.new_blocks_[i].size_ = ReadU64(data, off);
    }
    txn.wall_ns_ = ReadTrailingU64(data, off);
    return txn;
  }

  static TxnExtendBlobTail DeserializeExtendBlobTail(
      const std::vector<char> &data) {
    TxnExtendBlobTail txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    txn.first_ = ReadU32(data, off);
    txn.prefix_bytes_ = ReadU64(data, off);
    clio::run::u32 num_blocks = ReadCount(data, off, kBlockRecordBytes);
    txn.blocks_.resize(num_blocks);
    for (clio::run::u32 i = 0; i < num_blocks; ++i) {
      txn.blocks_[i].bdev_major_ = ReadU32(data, off);
      txn.blocks_[i].bdev_minor_ = ReadU32(data, off);
      ReadRaw(data, off, &txn.blocks_[i].target_query_,
              sizeof(clio::run::PoolQuery));
      txn.blocks_[i].target_offset_ = ReadU64(data, off);
      txn.blocks_[i].size_ = ReadU64(data, off);
    }
    txn.wall_ns_ = ReadU64(data, off);
    return txn;
  }

  static TxnExtendReplica DeserializeExtendReplica(
      const std::vector<char> &data) {
    TxnExtendReplica txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    txn.replica_ = ReadU32(data, off);
    txn.replica_name_ = ReadString(data, off);
    txn.score_ = ReadFloat(data, off);
    txn.flags_ = ReadU32(data, off);
    txn.transform_flags_ = ReadU32(data, off);
    txn.min_score_ = ReadFloat(data, off);
    clio::run::u32 num_blocks = ReadCount(data, off, kBlockRecordBytes);
    txn.new_blocks_.resize(num_blocks);
    for (clio::run::u32 i = 0; i < num_blocks; ++i) {
      txn.new_blocks_[i].bdev_major_ = ReadU32(data, off);
      txn.new_blocks_[i].bdev_minor_ = ReadU32(data, off);
      ReadRaw(data, off, &txn.new_blocks_[i].target_query_,
              sizeof(clio::run::PoolQuery));
      txn.new_blocks_[i].target_offset_ = ReadU64(data, off);
      txn.new_blocks_[i].size_ = ReadU64(data, off);
    }
    return txn;
  }

  static TxnSetBlobTransform DeserializeSetBlobTransform(
      const std::vector<char> &data) {
    TxnSetBlobTransform txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    txn.transform_flags_ = ReadU32(data, off);
    return txn;
  }

  static TxnClearBlob DeserializeClearBlob(const std::vector<char> &data) {
    TxnClearBlob txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    return txn;
  }

  static TxnDelBlob DeserializeDelBlob(const std::vector<char> &data) {
    TxnDelBlob txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.blob_name_ = ReadString(data, off);
    return txn;
  }

  /**
   * Read a kNameVersion payload.
   * @param data the payload
   * @return the name and its version
   */
  static TxnNameVersion DeserializeNameVersion(const std::vector<char> &data) {
    TxnNameVersion txn;
    size_t off = 0;
    txn.name_ = ReadString(data, off);
    txn.ver_ = ReadU64(data, off);
    return txn;
  }

  static TxnCreateTag DeserializeCreateTag(const std::vector<char> &data) {
    TxnCreateTag txn;
    size_t off = 0;
    txn.tag_name_ = ReadString(data, off);
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    return txn;
  }

  static TxnDelTag DeserializeDelTag(const std::vector<char> &data) {
    TxnDelTag txn;
    size_t off = 0;
    txn.tag_name_ = ReadString(data, off);
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    // Older (pre-alias-tracking) records end here: no aliases_ to read.
    if (off < data.size()) {
      txn.aliases_ = ReadStringVector(data, off);
    }
    return txn;
  }

  /**
   * Decode a kSetTagXattr / kDelTagXattr payload.
   * @param data record payload
   * @return the decoded record (throws std::out_of_range if corrupt)
   */
  static TxnTagXattr DeserializeTagXattr(const std::vector<char> &data) {
    TxnTagXattr txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.key_ = ReadString(data, off);
    txn.value_ = ReadString(data, off);
    return txn;
  }

  static TxnSetTagIdentity DeserializeSetTagIdentity(
      const std::vector<char> &data) {
    TxnSetTagIdentity txn;
    size_t off = 0;
    txn.tag_major_ = ReadU32(data, off);
    txn.tag_minor_ = ReadU32(data, off);
    txn.canonical_name_ = ReadString(data, off);
    txn.aliases_ = ReadStringVector(data, off);
    return txn;
  }

 private:
  std::string file_path_;
  clio::run::u64 capacity_bytes_ = 0;
  std::ofstream ofs_;
  /** Bytes in a record before its payload: type, seq and size. */
  static constexpr clio::run::u64 kRecordHeader = 1 + 8 + 4;
  /** Where the next record goes; 0 while the shard is closed. Changed with
   *  mu_ held, read by Size() without. */
  std::atomic<clio::run::u64> end_{0};
  clio::run::u64 reserved_ = 0;  /**< file length: zeros from end_ on */
  /** Records were written since the last successful Sync() (guarded by
   *  mu_). Set conservatively: a failed or skipped durable rewrite keeps it. */
  bool dirty_ = false;
  bool refused_ = false;  /**< the file is a newer build's format */
  /** Framing of the open file: true = WAL4 (records end with a CRC32C),
   *  false = WAL3, kept for a store an older build wrote until a snapshot
   *  rewrites the shard (see SetNewFileWal4). */
  bool crc_ = true;
  /** Framing a new (empty) file gets: false while the store still has WAL3
   *  shards that no snapshot of this build has rewritten. */
  bool new_wal4_ = true;
  /** Highest seq written to the shard (by this process, or found in it at
   *  open). */
  clio::run::u64 max_logged_seq_ = 0;
  /** Every record up to this seq is durable (a Sync() covered it). */
  clio::run::u64 synced_seq_ = 0;
  /** A write or fsync of this log failed; Sync() fails from then on
   *  (guarded by mu_). */
  bool sync_failed_ = false;
  /** Descriptor of the file ofs_ writes, for Sync() (-1: none). */
  int sync_fd_ = -1;
  std::vector<char> buffer_;  // Reusable serialization buffer
  /**
   * One log is shared by every worker whose id maps onto it: the runtime
   * shards logs by `worker_id % num_logs`, and elastic workers (ids past the
   * configured count) alias the base workers' logs. Two threads then raced on
   * buffer_ and ofs_ -- heap corruption that surfaced as zeroed regions in a
   * blob written by 8 threads with the metadata log on (RELIABILITY.md
   * defect 14). Log() never suspends, so a plain mutex is correct here.
   */
  std::mutex mu_;
  /**
   * Serializes Sync() with every change of sync_fd_ (open, close,
   * truncate), so the fsync can run outside mu_. Taken before mu_.
   */
  std::mutex sync_mu_;

  /** Shared global sequence-number source (see SetSeqCounter). Null means
   *  "not wired up yet" (e.g. a standalone TransactionLog used in a unit
   *  test), in which case every record logs seq 0 -- replay still works
   *  within a single shard (insertion order == seq order there), it just
   *  cannot be merged across shards. */
  std::atomic<clio::run::u64> *seq_counter_ = nullptr;

  /** Next global seq for a record this log is about to write. */
  clio::run::u64 NextSeq() {
    if (seq_counter_ == nullptr) return 0;
    return seq_counter_->fetch_add(1, std::memory_order_relaxed) + 1;
  }

  /** Write the format magic as the first bytes of the (empty) file. */
  void WriteMagic() {
    uint32_t magic = crc_ ? kWalMagic : kWalMagicV3;
    ofs_.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
    end_.store(sizeof(magic));
    // Out of the stream buffer at once: the store's framing is read from
    // the files' magics (FileMagic), also before any record is logged.
    ofs_.flush();
  }

  /**
   * Write a complete record: [u8 type][u64 seq][u32 size][payload], then
   * flush() the C++ stream buffer to the OS immediately.
   *
   * Without this, a record sits in the ofstream's userspace buffer (libstdc++
   * default ~a few KB) until it fills, something else calls Sync(), or the
   * file is closed -- none of which a SIGKILL waits for. Nothing syncs a WAL4
   * shard periodically (Runtime::SyncWalForFlush), so a crash could lose
   * every WAL record written since the last commit round, however long ago that data was actually acked to the
   * client via fsync(). flush() pushes the buffer out via write(2); the
   * bytes then survive THIS process dying (they are in the kernel page
   * cache), which is the durability contract callers of fsync()/close() are
   * relying on. It is not an fsync(2) -- surviving raw power loss still
   * needs Sync()/Close(), which already run at the existing checkpoints.
   */
  void WriteRecord(TxnType type, const std::vector<char> &payload) {
    if (!ofs_.is_open()) return;
    const clio::run::u64 seq = NextSeq();
    const clio::run::u64 bytes = kRecordHeader + payload.size() +
                                 (crc_ ? sizeof(uint32_t) : 0);
    Reserve(bytes);
    WriteRecordTo(ofs_, type, seq, payload, crc_);
    ofs_.flush();
    end_.store(end_.load() + bytes);
    dirty_ = true;
    max_logged_seq_ = std::max(max_logged_seq_, seq);
  }

  /** Serialize one WAL4 record [u8 type][u64 seq][u32 size][payload]
   *  [u32 crc32c of everything before it] to `out`. */
  static void WriteRecordTo(std::ofstream &out, TxnType type,
                            clio::run::u64 seq,
                            const std::vector<char> &payload,
                            bool crc = true) {
    uint8_t type_byte = static_cast<uint8_t>(type);
    uint32_t payload_size = static_cast<uint32_t>(payload.size());
    const bool with_crc = crc;
    const uint32_t crc32 = with_crc ? RecordCrc(type_byte, seq, payload) : 0;
    out.write(reinterpret_cast<const char *>(&type_byte), sizeof(type_byte));
    out.write(reinterpret_cast<const char *>(&seq), sizeof(seq));
    out.write(reinterpret_cast<const char *>(&payload_size),
              sizeof(payload_size));
    out.write(payload.data(), payload_size);
    if (with_crc) out.write(reinterpret_cast<const char *>(&crc32), sizeof(crc32));
  }


  // ---- Serialization primitives ----
  static void WriteU32(std::vector<char> &buf, clio::run::u32 val) {
    const char *p = reinterpret_cast<const char *>(&val);
    buf.insert(buf.end(), p, p + sizeof(val));
  }
  static void WriteU64(std::vector<char> &buf, clio::run::u64 val) {
    const char *p = reinterpret_cast<const char *>(&val);
    buf.insert(buf.end(), p, p + sizeof(val));
  }
  static void WriteFloat(std::vector<char> &buf, float val) {
    const char *p = reinterpret_cast<const char *>(&val);
    buf.insert(buf.end(), p, p + sizeof(val));
  }
  static void WriteString(std::vector<char> &buf, const std::string &s) {
    WriteU32(buf, static_cast<clio::run::u32>(s.size()));
    buf.insert(buf.end(), s.data(), s.data() + s.size());
  }
  static void WriteRaw(std::vector<char> &buf, const void *ptr, size_t len) {
    const char *p = reinterpret_cast<const char *>(ptr);
    buf.insert(buf.end(), p, p + len);
  }
  /** [u32 count][WriteString each] -- used for TagInfo::aliases_. */
  static void WriteStringVector(std::vector<char> &buf,
                                const std::vector<std::string> &v) {
    WriteU32(buf, static_cast<clio::run::u32>(v.size()));
    for (const auto &s : v) {
      WriteString(buf, s);
    }
  }

  // ---- Deserialization primitives ----
  // Every read is bounds-checked: a corrupt or truncated record throws
  // std::out_of_range instead of reading past the payload (#725). Replay
  // catches it per record and reports the record as corrupt.

  /** Serialized size of one TxnExtendBlobBlock (bdev ids, query, offset,
   *  size); used to bound block counts read from disk. */
  static constexpr size_t kBlockRecordBytes =
      2 * sizeof(clio::run::u32) + sizeof(clio::run::PoolQuery) +
      2 * sizeof(clio::run::u64);

  /**
   * Throw unless `len` bytes are available at `off`.
   * @param data record payload
   * @param off current read offset
   * @param len bytes about to be read
   */
  static void Need(const std::vector<char> &data, size_t off, size_t len) {
    if (off > data.size() || len > data.size() - off) {
      throw std::out_of_range("transaction log record truncated or corrupt");
    }
  }

  /**
   * Read an element count and check the payload can hold that many
   * elements, so a garbage count cannot drive a huge resize.
   * @param data record payload
   * @param off read offset, advanced past the count
   * @param elem_bytes minimum serialized size of one element
   * @return the validated count
   */
  static clio::run::u32 ReadCount(const std::vector<char> &data, size_t &off,
                                  size_t elem_bytes) {
    clio::run::u32 n = ReadU32(data, off);
    Need(data, off, static_cast<size_t>(n) * elem_bytes);
    return n;
  }

  static clio::run::u32 ReadU32(const std::vector<char> &data, size_t &off) {
    Need(data, off, sizeof(clio::run::u32));
    clio::run::u32 val;
    std::memcpy(&val, data.data() + off, sizeof(val));
    off += sizeof(val);
    return val;
  }
  static clio::run::u64 ReadU64(const std::vector<char> &data, size_t &off) {
    Need(data, off, sizeof(clio::run::u64));
    clio::run::u64 val;
    std::memcpy(&val, data.data() + off, sizeof(val));
    off += sizeof(val);
    return val;
  }
  /**
   * Read an optional trailing u64: a field appended to a record type after
   * records without it were already written (issue #796).
   * @param data the record payload
   * @param off in/out read offset
   * @return the value, or 0 when the record ends before it
   */
  static clio::run::u64 ReadTrailingU64(const std::vector<char> &data,
                                        size_t &off) {
    if (data.size() < off + sizeof(clio::run::u64)) return 0;
    return ReadU64(data, off);
  }
  static float ReadFloat(const std::vector<char> &data, size_t &off) {
    Need(data, off, sizeof(float));
    float val;
    std::memcpy(&val, data.data() + off, sizeof(val));
    off += sizeof(val);
    return val;
  }
  static std::string ReadString(const std::vector<char> &data, size_t &off) {
    clio::run::u32 len = ReadU32(data, off);
    Need(data, off, len);
    std::string s(data.data() + off, len);
    off += len;
    return s;
  }
  static std::vector<std::string> ReadStringVector(
      const std::vector<char> &data, size_t &off) {
    clio::run::u32 count = ReadU32(data, off);
    std::vector<std::string> v;
    v.reserve(count);
    for (clio::run::u32 i = 0; i < count; ++i) {
      v.push_back(ReadString(data, off));
    }
    return v;
  }
  static void ReadRaw(const std::vector<char> &data, size_t &off, void *ptr,
                      size_t len) {
    Need(data, off, len);
    std::memcpy(ptr, data.data() + off, len);
    off += len;
  }
};

}  // namespace clio::cte::core

#endif  // WRPCTE_CORE_TRANSACTION_LOG_H_
