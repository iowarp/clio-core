/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * Unit tests for the header-only Write-Ahead Transaction Log
 * (clio_cte/core/transaction_log.h). Exercises every Log/Deserialize
 * helper plus Open/Sync/Size/Load/Truncate/Close with temp files.
 */

#include "simple_test.h"

#ifndef _WIN32
#include <sys/resource.h>
#endif

#include <clio_cte/core/commit_log.h>
#include <clio_cte/core/record_log.h>
#include <clio_cte/core/transaction_log.h>

#include <csignal>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <chrono>
#include <set>
#include <thread>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace clio::cte::core;
namespace fs = std::filesystem;

static std::string TxnTempFile(const std::string &name) {
  std::string fname = name + "_" + std::to_string(::getpid()) + ".wal";
  return (fs::temp_directory_path() / fname).string();
}

static void TxnRemove(const std::string &path) {
  std::error_code ec;
  fs::remove(path, ec);
}

TEST_CASE("TransactionLog - Open Log Sync Size", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_basic");
  TxnRemove(path);

  TransactionLog log;
  // Size() before the file exists -> 0
  REQUIRE(log.Size() == 0);
  log.Open(path, 4096);

  TxnCreateNewBlob txn;
  txn.tag_major_ = 1;
  txn.tag_minor_ = 2;
  txn.blob_name_ = "blob_a";
  txn.score_ = 0.5f;
  log.Log(TxnType::kCreateNewBlob, txn);
  log.Sync();

  // File: 4 byte format magic, then one record of
  // 1 byte type + 8 byte seq + 4 byte payload-size + payload: tag major,
  // tag minor, name length, name, score, and the write's wall-clock stamp
  // (8 bytes, #796), then the record's 4-byte CRC32C (WAL4, #1615).
  REQUIRE(log.Size() == 4 + 1 + 8 + 4 + (4 + 4 + 4 + 6 + 4 + 8) + 4);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - Sync reports success on a healthy log",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_sync_ok");
  TxnRemove(path);
  TransactionLog log;
  log.Open(path, 4096);
  TxnDelTag txn;
  txn.tag_major_ = 1;
  txn.tag_minor_ = 2;
  log.Log(TxnType::kDelTag, txn);
  REQUIRE(log.Sync());
  REQUIRE(log.Sync());  // clean: nothing to flush, still durable
  REQUIRE_FALSE(log.SyncFailed());
  log.Close();
  TxnRemove(path);
}

/**
 * #1443: a log whose records cannot be written must say so, and keep
 * saying so. /dev/full accepts the open and fails every write with ENOSPC,
 * the same as a full device under the WAL.
 */
TEST_CASE("TransactionLog - a failed sync is reported and sticky",
          "[cte][txnlog]") {
  if (!fs::exists("/dev/full")) return;
  TransactionLog log;
  log.Open("/dev/full", 4096);
  REQUIRE(log.IsActive());
  TxnDelTag txn;
  txn.tag_major_ = 3;
  txn.tag_minor_ = 4;
  log.Log(TxnType::kDelTag, txn);
  REQUIRE_FALSE(log.Sync());
  REQUIRE(log.SyncFailed());
  // A retry must not report durability: nothing new was written, yet the
  // earlier records are still lost.
  REQUIRE_FALSE(log.Sync());
  log.Close();
}

#ifndef _WIN32
/** Limits the size of files this process writes, while it lives: a write
 *  past the limit fails, as on a full volume. */
class FileSizeLimit {
 public:
  /** @param bytes the limit */
  explicit FileSizeLimit(clio::run::u64 bytes) {
    old_handler_ = std::signal(SIGXFSZ, SIG_IGN);
    getrlimit(RLIMIT_FSIZE, &old_);
    struct rlimit lim = old_;
    lim.rlim_cur = bytes;
    setrlimit(RLIMIT_FSIZE, &lim);
  }
  ~FileSizeLimit() {
    setrlimit(RLIMIT_FSIZE, &old_);
    std::signal(SIGXFSZ, old_handler_);
  }

 private:
  struct rlimit old_;
  void (*old_handler_)(int);
};

/** Log `n` tag deletes to a log. */
static void LogDeletes(TransactionLog *log, int n) {
  TxnDelTag txn;
  txn.tag_major_ = 3;
  for (int i = 0; i < n; ++i) {
    txn.tag_minor_ = static_cast<clio::run::u32>(i);
    log->Log(TxnType::kDelTag, txn);
  }
}

/** #1673: compacting a shard on a full volume must not replace it with the
 *  part of it that fitted. */
TEST_CASE("TransactionLog - a rewrite that does not fit keeps the log whole",
          "[cte][txnlog]") {
  const std::string path = TxnTempFile("txn_short_rewrite");
  TxnRemove(path);
  std::atomic<clio::run::u64> seq{1};
  TransactionLog log;
  log.SetSeqCounter(&seq);
  log.Open(path, 4096);
  constexpr int kRecords = 500;
  LogDeletes(&log, kRecords);
  REQUIRE(log.Sync());
  {
    FileSizeLimit limit(1000);
    log.TruncateThrough(0);  // keeps every record: the copy is as large
  }
  log.Close();
  REQUIRE(log.Load().size() == static_cast<size_t>(kRecords));
  TxnRemove(path);
}

/** #1443: a record that did not reach the file stays known after the shard
 *  is rewritten and reopened. */
TEST_CASE("TransactionLog - a rewrite does not hide a failed write",
          "[cte][txnlog]") {
  const std::string path = TxnTempFile("txn_failed_then_rewrite");
  TxnRemove(path);
  std::atomic<clio::run::u64> seq{1};
  TransactionLog log;
  log.SetSeqCounter(&seq);
  log.Open(path, 4096);
  LogDeletes(&log, 100);
  REQUIRE(log.Sync());
  const clio::run::u64 covered = seq.load();
  {
    FileSizeLimit limit(log.Size());
    LogDeletes(&log, 1);  // lost
  }
  log.TruncateThrough(covered - 1);
  REQUIRE_FALSE(log.Sync());
  log.Close();
  TxnRemove(path);
}
#endif

TEST_CASE("TransactionLog - CreateNewBlob roundtrip", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_create_blob");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);
  TxnCreateNewBlob txn;
  txn.tag_major_ = 7;
  txn.tag_minor_ = 9;
  txn.blob_name_ = "my_blob";
  txn.score_ = 0.75f;
  txn.wall_ns_ = 1759800000123456789ULL;  // the write's time (#796)
  log.Log(TxnType::kCreateNewBlob, txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  REQUIRE(entries[0].type_ == TxnType::kCreateNewBlob);
  TxnCreateNewBlob out =
      TransactionLog::DeserializeCreateNewBlob(entries[0].payload_);
  REQUIRE(out.tag_major_ == 7);
  REQUIRE(out.tag_minor_ == 9);
  REQUIRE(out.blob_name_ == "my_blob");
  REQUIRE(out.score_ > 0.74f);
  REQUIRE(out.score_ < 0.76f);
  REQUIRE(out.wall_ns_ == 1759800000123456789ULL);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - ExtendBlob roundtrip with blocks", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_extend_blob");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnExtendBlob txn;
  txn.tag_major_ = 3;
  txn.tag_minor_ = 4;
  txn.blob_name_ = "extended";
  TxnExtendBlobBlock blk0;
  blk0.bdev_major_ = 512;
  blk0.bdev_minor_ = 1;
  blk0.target_query_ = clio::run::PoolQuery::Local();
  blk0.target_offset_ = 4096;
  blk0.size_ = 1024;
  TxnExtendBlobBlock blk1;
  blk1.bdev_major_ = 513;
  blk1.bdev_minor_ = 2;
  blk1.target_query_ = clio::run::PoolQuery::Local();
  blk1.target_offset_ = 8192;
  blk1.size_ = 2048;
  txn.new_blocks_.push_back(blk0);
  txn.new_blocks_.push_back(blk1);
  log.Log(TxnType::kExtendBlob, txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  REQUIRE(entries[0].type_ == TxnType::kExtendBlob);
  TxnExtendBlob out = TransactionLog::DeserializeExtendBlob(entries[0].payload_);
  REQUIRE(out.tag_major_ == 3);
  REQUIRE(out.tag_minor_ == 4);
  REQUIRE(out.blob_name_ == "extended");
  REQUIRE(out.new_blocks_.size() == 2);
  REQUIRE(out.new_blocks_[0].bdev_major_ == 512);
  REQUIRE(out.new_blocks_[0].bdev_minor_ == 1);
  REQUIRE(out.new_blocks_[0].target_offset_ == 4096);
  REQUIRE(out.new_blocks_[0].size_ == 1024);
  REQUIRE(out.new_blocks_[1].bdev_major_ == 513);
  REQUIRE(out.new_blocks_[1].bdev_minor_ == 2);
  REQUIRE(out.new_blocks_[1].target_offset_ == 8192);
  REQUIRE(out.new_blocks_[1].size_ == 2048);
  // PoolQuery raw bytes round-trip
  REQUIRE(std::memcmp(&out.new_blocks_[0].target_query_,
                      &blk0.target_query_, sizeof(clio::run::PoolQuery)) == 0);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - ExtendBlobTail roundtrip", "[cte][txnlog]") {
  // #1488: a put that changed only the end of a layout logs that end.
  std::string path = TxnTempFile("txn_extend_blob_tail");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnExtendBlobTail txn;
  txn.tag_major_ = 5;
  txn.tag_minor_ = 6;
  txn.blob_name_ = "d.0";
  txn.first_ = 107;
  txn.prefix_bytes_ = 438272;
  txn.wall_ns_ = 1759800000987654321ULL;
  TxnExtendBlobBlock blk;
  blk.bdev_major_ = 600;
  blk.bdev_minor_ = 3;
  blk.target_query_ = clio::run::PoolQuery::Local();
  blk.target_offset_ = 1u << 20;
  blk.size_ = 3500;
  txn.blocks_.push_back(blk);
  log.Log(TxnType::kExtendBlobTail, txn);
  // A truncating put: no blocks after first_.
  TxnExtendBlobTail cut = txn;
  cut.first_ = 2;
  cut.blocks_.clear();
  log.Log(TxnType::kExtendBlobTail, cut);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 2);
  REQUIRE(entries[0].type_ == TxnType::kExtendBlobTail);
  TxnExtendBlobTail out =
      TransactionLog::DeserializeExtendBlobTail(entries[0].payload_);
  REQUIRE(out.tag_major_ == 5);
  REQUIRE(out.tag_minor_ == 6);
  REQUIRE(out.blob_name_ == "d.0");
  REQUIRE(out.first_ == 107);
  REQUIRE(out.prefix_bytes_ == 438272);
  REQUIRE(out.wall_ns_ == 1759800000987654321ULL);
  REQUIRE(out.blocks_.size() == 1);
  REQUIRE(out.blocks_[0].bdev_major_ == 600);
  REQUIRE(out.blocks_[0].bdev_minor_ == 3);
  REQUIRE(out.blocks_[0].target_offset_ == (1u << 20));
  REQUIRE(out.blocks_[0].size_ == 3500);
  REQUIRE(std::memcmp(&out.blocks_[0].target_query_, &blk.target_query_,
                      sizeof(clio::run::PoolQuery)) == 0);
  // The record is far smaller than the full layout it stands for.
  REQUIRE(entries[0].payload_.size() < 200);
  TxnExtendBlobTail out2 =
      TransactionLog::DeserializeExtendBlobTail(entries[1].payload_);
  REQUIRE(out2.first_ == 2);
  REQUIRE(out2.blocks_.empty());

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - ExtendReplica roundtrip", "[cte][txnlog]") {
  // issue #886: the record that persists a replica's block layout between the
  // replica write that produced it and the next metadata flush. A separate
  // appended type (not a replica index folded into kExtendBlob) so old replay
  // chains skip it instead of misparsing the record.
  std::string path = TxnTempFile("txn_extend_replica");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnExtendReplica txn;
  txn.tag_major_ = 5;
  txn.tag_minor_ = 6;
  txn.blob_name_ = "replicated";
  txn.replica_ = 2;
  txn.replica_name_ = "replicated#2";
  txn.score_ = 0.25f;
  txn.flags_ = 3;  // REPLICA_FIXED | REPLICA_PERSISTENT
  txn.transform_flags_ = 2;  // this copy holds transformed bytes (#886)
  txn.min_score_ = 0.4f;     // organizer rescore floor
  TxnExtendBlobBlock blk0;
  blk0.bdev_major_ = 512;
  blk0.bdev_minor_ = 1;
  blk0.target_query_ = clio::run::PoolQuery::Local();
  blk0.target_offset_ = 4096;
  blk0.size_ = 1024;
  TxnExtendBlobBlock blk1;
  blk1.bdev_major_ = 513;
  blk1.bdev_minor_ = 2;
  blk1.target_query_ = clio::run::PoolQuery::Local();
  blk1.target_offset_ = 8192;
  blk1.size_ = 2048;
  txn.new_blocks_.push_back(blk0);
  txn.new_blocks_.push_back(blk1);
  log.Log(TxnType::kExtendReplica, txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  REQUIRE(entries[0].type_ == TxnType::kExtendReplica);
  TxnExtendReplica out =
      TransactionLog::DeserializeExtendReplica(entries[0].payload_);
  REQUIRE(out.tag_major_ == 5);
  REQUIRE(out.tag_minor_ == 6);
  REQUIRE(out.blob_name_ == "replicated");
  REQUIRE(out.replica_ == 2);
  REQUIRE(out.replica_name_ == "replicated#2");
  REQUIRE(out.score_ == 0.25f);
  REQUIRE(out.flags_ == 3);
  REQUIRE(out.transform_flags_ == 2);
  REQUIRE(out.min_score_ == 0.4f);
  REQUIRE(out.new_blocks_.size() == 2);
  REQUIRE(out.new_blocks_[0].bdev_major_ == 512);
  REQUIRE(out.new_blocks_[0].bdev_minor_ == 1);
  REQUIRE(out.new_blocks_[0].target_offset_ == 4096);
  REQUIRE(out.new_blocks_[0].size_ == 1024);
  REQUIRE(out.new_blocks_[1].bdev_major_ == 513);
  REQUIRE(out.new_blocks_[1].bdev_minor_ == 2);
  REQUIRE(out.new_blocks_[1].target_offset_ == 8192);
  REQUIRE(out.new_blocks_[1].size_ == 2048);
  REQUIRE(std::memcmp(&out.new_blocks_[0].target_query_,
                      &blk0.target_query_, sizeof(clio::run::PoolQuery)) == 0);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - ClearBlob DelBlob roundtrip", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_clear_del");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnClearBlob clear_txn;
  clear_txn.tag_major_ = 11;
  clear_txn.tag_minor_ = 12;
  clear_txn.blob_name_ = "to_clear";
  log.Log(TxnType::kClearBlob, clear_txn);

  TxnDelBlob del_txn;
  del_txn.tag_major_ = 13;
  del_txn.tag_minor_ = 14;
  del_txn.blob_name_ = "to_delete";
  log.Log(TxnType::kDelBlob, del_txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 2);
  REQUIRE(entries[0].type_ == TxnType::kClearBlob);
  REQUIRE(entries[1].type_ == TxnType::kDelBlob);

  TxnClearBlob clear_out =
      TransactionLog::DeserializeClearBlob(entries[0].payload_);
  REQUIRE(clear_out.tag_major_ == 11);
  REQUIRE(clear_out.tag_minor_ == 12);
  REQUIRE(clear_out.blob_name_ == "to_clear");

  TxnDelBlob del_out = TransactionLog::DeserializeDelBlob(entries[1].payload_);
  REQUIRE(del_out.tag_major_ == 13);
  REQUIRE(del_out.tag_minor_ == 14);
  REQUIRE(del_out.blob_name_ == "to_delete");

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - SetBlobTransform roundtrip", "[cte][txnlog]") {
  // issue #818: the record that persists a blob's transform mark between the
  // put that set it and the next metadata flush.
  std::string path = TxnTempFile("txn_set_transform");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnSetBlobTransform txn;
  txn.tag_major_ = 21;
  txn.tag_minor_ = 22;
  txn.blob_name_ = "compressed_blob";
  txn.transform_flags_ = 0x3;  // kBlobTransformed | kBlobTransformCompressed
  log.Log(TxnType::kSetBlobTransform, txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  REQUIRE(entries[0].type_ == TxnType::kSetBlobTransform);

  TxnSetBlobTransform out =
      TransactionLog::DeserializeSetBlobTransform(entries[0].payload_);
  REQUIRE(out.tag_major_ == 21);
  REQUIRE(out.tag_minor_ == 22);
  REQUIRE(out.blob_name_ == "compressed_blob");
  REQUIRE(out.transform_flags_ == 0x3);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - CreateTag DelTag roundtrip", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_tags");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnCreateTag create_txn;
  create_txn.tag_name_ = "tag_one";
  create_txn.tag_major_ = 21;
  create_txn.tag_minor_ = 22;
  log.Log(TxnType::kCreateTag, create_txn);

  TxnDelTag del_txn;
  del_txn.tag_name_ = "tag_two";
  del_txn.tag_major_ = 23;
  del_txn.tag_minor_ = 24;
  log.Log(TxnType::kDelTag, del_txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 2);
  REQUIRE(entries[0].type_ == TxnType::kCreateTag);
  REQUIRE(entries[1].type_ == TxnType::kDelTag);

  TxnCreateTag create_out =
      TransactionLog::DeserializeCreateTag(entries[0].payload_);
  REQUIRE(create_out.tag_name_ == "tag_one");
  REQUIRE(create_out.tag_major_ == 21);
  REQUIRE(create_out.tag_minor_ == 22);

  TxnDelTag del_out = TransactionLog::DeserializeDelTag(entries[1].payload_);
  REQUIRE(del_out.tag_name_ == "tag_two");
  REQUIRE(del_out.tag_major_ == 23);
  REQUIRE(del_out.tag_minor_ == 24);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - TagXattr set and delete roundtrip",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_tag_xattr");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);

  TxnTagXattr set_txn;
  set_txn.tag_major_ = 31;
  set_txn.tag_minor_ = 32;
  set_txn.key_ = "~i";
  set_txn.value_ = std::string("a\0b", 3);  // values are binary
  log.Log(TxnType::kSetTagXattr, set_txn);

  TxnTagXattr del_txn;
  del_txn.tag_major_ = 31;
  del_txn.tag_minor_ = 32;
  del_txn.key_ = "";  // the whole section
  log.Log(TxnType::kDelTagXattr, del_txn);
  log.Sync();

  auto entries = log.Load();
  REQUIRE(entries.size() == 2);
  REQUIRE(entries[0].type_ == TxnType::kSetTagXattr);
  REQUIRE(entries[1].type_ == TxnType::kDelTagXattr);

  TxnTagXattr set_out = TransactionLog::DeserializeTagXattr(entries[0].payload_);
  REQUIRE(set_out.tag_major_ == 31);
  REQUIRE(set_out.tag_minor_ == 32);
  REQUIRE(set_out.key_ == "~i");
  REQUIRE(set_out.value_ == std::string("a\0b", 3));

  TxnTagXattr del_out = TransactionLog::DeserializeTagXattr(entries[1].payload_);
  REQUIRE(del_out.key_.empty());
  REQUIRE(del_out.value_.empty());

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - Load from nonexistent file", "[cte][txnlog]") {
  TransactionLog log;
  // No Open() was performed -> file_path_ empty, fs::exists("") is false
  auto entries = log.Load();
  REQUIRE(entries.empty());

  // Logging on a closed log is a no-op (WriteRecord early-returns)
  TxnDelTag txn;
  txn.tag_name_ = "noop";
  txn.tag_major_ = 1;
  txn.tag_minor_ = 1;
  log.Log(TxnType::kDelTag, txn);
  REQUIRE(log.Size() == 0);
}

TEST_CASE("TransactionLog - Truncate resets the file", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_truncate");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);
  TxnCreateTag txn;
  txn.tag_name_ = "will_be_truncated";
  txn.tag_major_ = 1;
  txn.tag_minor_ = 2;
  log.Log(TxnType::kCreateTag, txn);
  log.Sync();
  REQUIRE(log.Size() > 0);

  log.Truncate();
  // Truncate rewrites the 4-byte format magic immediately, so the file is
  // not literally empty -- but it carries no records.
  REQUIRE(log.Size() == 4);
  REQUIRE(log.Load().empty());

  // The log remains usable in append mode after Truncate
  log.Log(TxnType::kCreateTag, txn);
  log.Sync();
  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  TxnCreateTag out = TransactionLog::DeserializeCreateTag(entries[0].payload_);
  REQUIRE(out.tag_name_ == "will_be_truncated");

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - Append across Open Close cycles", "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_reopen");
  TxnRemove(path);

  {
    TransactionLog log;
    log.Open(path, 4096);
    TxnCreateNewBlob txn;
    txn.tag_major_ = 1;
    txn.tag_minor_ = 1;
    txn.blob_name_ = "first";
    txn.score_ = 0.1f;
    log.Log(TxnType::kCreateNewBlob, txn);
    // destructor calls Close() -> flush
  }
  {
    TransactionLog log;
    log.Open(path, 4096);
    TxnDelBlob txn;
    txn.tag_major_ = 1;
    txn.tag_minor_ = 1;
    txn.blob_name_ = "first";
    log.Log(TxnType::kDelBlob, txn);
    log.Sync();

    auto entries = log.Load();
    REQUIRE(entries.size() == 2);
    REQUIRE(entries[0].type_ == TxnType::kCreateNewBlob);
    REQUIRE(entries[1].type_ == TxnType::kDelBlob);
    log.Close();
    // Close twice is safe
    log.Close();
  }
  TxnRemove(path);
}

TEST_CASE("TransactionLog - Truncated trailing record is skipped",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_partial");
  TxnRemove(path);

  TransactionLog log;
  log.Open(path, 4096);
  TxnCreateTag txn;
  txn.tag_name_ = "complete";
  txn.tag_major_ = 5;
  txn.tag_minor_ = 6;
  log.Log(TxnType::kCreateTag, txn);
  log.Sync();

  // Append a corrupt half-record: type byte + size claiming more payload
  // bytes than are present.
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    uint8_t type_byte = 0;
    uint32_t payload_size = 1024;  // lie: no payload follows
    ofs.write(reinterpret_cast<const char *>(&type_byte), sizeof(type_byte));
    ofs.write(reinterpret_cast<const char *>(&payload_size),
              sizeof(payload_size));
    char partial[3] = {1, 2, 3};
    ofs.write(partial, sizeof(partial));
  }

  auto entries = log.Load();
  REQUIRE(entries.size() == 1);
  REQUIRE(entries[0].type_ == TxnType::kCreateTag);

  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - WAL2 shard is read and migrated to WAL3",
          "[cte][txnlog]") {
  // Issue #270 appended federation_id_ to PoolQuery, so the raw query in
  // ExtendBlob blocks grew. A WAL2 shard written before that must still
  // replay, and records appended after it must replay too.
  std::string path = TxnTempFile("txn_wal2_compat");
  TxnRemove(path);

  // Hand-write a WAL2 shard: magic, then one kExtendBlob record whose
  // block query is the legacy 56-byte PoolQuery prefix.
  clio::run::PoolQuery q = clio::run::PoolQuery::DirectId(5);
  {
    std::vector<char> payload;
    auto put = [&payload](const void *p, size_t n) {
      const char *c = static_cast<const char *>(p);
      payload.insert(payload.end(), c, c + n);
    };
    clio::run::u32 u;
    u = 9; put(&u, 4);                         // tag_major_
    u = 10; put(&u, 4);                        // tag_minor_
    const std::string name = "legacy_blob";
    u = static_cast<clio::run::u32>(name.size()); put(&u, 4);
    put(name.data(), name.size());             // blob_name_
    u = 1; put(&u, 4);                         // one block
    u = 512; put(&u, 4);                       // bdev_major_
    u = 7; put(&u, 4);                         // bdev_minor_
    put(&q, clio::run::PoolQuery::kLegacySize);  // legacy query
    clio::run::u64 v = 4096; put(&v, 8);       // target_offset_
    v = 1024; put(&v, 8);                      // size_
    v = 123; put(&v, 8);                       // wall_ns_

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    uint32_t magic = TransactionLog::kWalMagicV2;
    out.write(reinterpret_cast<const char *>(&magic), 4);
    uint8_t type = static_cast<uint8_t>(TxnType::kExtendBlob);
    clio::run::u64 seq = 1;
    uint32_t size = static_cast<uint32_t>(payload.size());
    out.write(reinterpret_cast<const char *>(&type), 1);
    out.write(reinterpret_cast<const char *>(&seq), 8);
    out.write(reinterpret_cast<const char *>(&size), 4);
    out.write(payload.data(), payload.size());
  }

  auto check = [&q](const WalRecord &rec) {
    REQUIRE(rec.type_ == TxnType::kExtendBlob);
    TxnExtendBlob out = TransactionLog::DeserializeExtendBlob(rec.payload_);
    REQUIRE(out.tag_major_ == 9);
    REQUIRE(out.blob_name_ == "legacy_blob");
    REQUIRE(out.new_blocks_.size() == 1);
    REQUIRE(out.new_blocks_[0].bdev_minor_ == 7);
    REQUIRE(out.new_blocks_[0].target_query_.IsDirectIdMode());
    REQUIRE(out.new_blocks_[0].target_query_.GetContainerId() == 5u);
    REQUIRE_FALSE(out.new_blocks_[0].target_query_.IsFederated());
    REQUIRE(out.new_blocks_[0].target_offset_ == 4096);
    REQUIRE(out.new_blocks_[0].size_ == 1024);
    REQUIRE(out.wall_ns_ == 123);
  };

  // Open migrates the shard to WAL3, which the build before WAL4 still
  // reads; the old record still reads back.
  TransactionLog log;
  log.Open(path, 4096);
  {
    std::ifstream in(path, std::ios::binary);
    uint32_t magic = 0;
    in.read(reinterpret_cast<char *>(&magic), 4);
    REQUIRE(magic == TransactionLog::kWalMagicV3);
  }
  TxnCreateNewBlob nb;
  nb.tag_major_ = 1;
  nb.tag_minor_ = 2;
  nb.blob_name_ = "after";
  log.Log(TxnType::kCreateNewBlob, nb);
  log.Sync();
  auto entries = log.Load();
  REQUIRE(entries.size() == 2);
  check(entries[0]);
  REQUIRE(entries[1].type_ == TxnType::kCreateNewBlob);

  log.Close();
  TxnRemove(path);
}

/** Log `n` CreateTag records named t0..t(n-1) to an open log. */
static void TxnLogTags(TransactionLog &log, int first, int n) {
  for (int i = first; i < first + n; ++i) {
    TxnCreateTag txn;
    txn.tag_name_ = "t" + std::to_string(i);
    txn.tag_major_ = 1;
    txn.tag_minor_ = static_cast<clio::run::u32>(i);
    log.Log(TxnType::kCreateTag, txn);
  }
  log.Sync();
}

/** Append `n` zero bytes to a file, as a power loss can leave a tail. */
static void TxnAppendZeros(const std::string &path, size_t n) {
  std::ofstream ofs(path, std::ios::binary | std::ios::app);
  std::vector<char> z(n, 0);
  ofs.write(z.data(), static_cast<std::streamsize>(z.size()));
}

TEST_CASE("TransactionLog - a zeroed tail ends the shard, earlier records kept",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_zero_tail");
  TxnRemove(path);
  {
    TransactionLog log;
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 3);
    log.Close();
  }
  TxnAppendZeros(path, 4096);
  TransactionLog reader;
  reader.Configure(path, 1 << 20);
  auto res = reader.LoadChecked();
  REQUIRE(res.records.size() == 3);
  REQUIRE(res.valid_end + 4096 == res.file_size);
  REQUIRE_FALSE(res.why.empty());
  TxnRemove(path);
}

TEST_CASE("TransactionLog - reopening cuts a bad tail so new records survive",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_cut_tail");
  TxnRemove(path);
  clio::run::u64 good_size = 0;
  {
    TransactionLog log;
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 3);
    log.Close();
    good_size = fs::file_size(path);
  }
  {  // a torn record, with zeros behind it
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out << std::string(17, '\xA5');
  }
  TxnAppendZeros(path, 1000);
  {
    TransactionLog log;
    log.Open(path, 1 << 20);  // cuts the tail, keeps a copy
    REQUIRE(fs::file_size(path) == good_size);
    REQUIRE(fs::exists(path + ".bad." + std::to_string(good_size)));
    TxnLogTags(log, 3, 2);
    log.Close();
  }
  TransactionLog reader;
  reader.Configure(path, 1 << 20);
  auto entries = reader.Load();
  REQUIRE(entries.size() == 5);
  TxnCreateTag last = TransactionLog::DeserializeCreateTag(entries[4].payload_);
  REQUIRE(last.tag_name_ == "t4");
  TxnRemove(path + ".bad." + std::to_string(good_size));
  TxnRemove(path);
}

TEST_CASE("TransactionLog - a killed runtime's shard goes on where it ended",
          "[cte][txnlog]") {
  // Records are written over zeros written ahead (Linux). A killed runtime
  // leaves those zeros: they are the end of the shard, not damage.
  std::string path = TxnTempFile("txn_reserved");
  std::string killed = TxnTempFile("txn_reserved_killed");
  TxnRemove(path);
  TxnRemove(killed);
  clio::run::u64 good_size = 0;
  std::atomic<clio::run::u64> seq{0};
  {
    TransactionLog log;
    log.SetSeqCounter(&seq);
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 1);
    const auto length = fs::file_size(path);
    TxnLogTags(log, 1, 2);
    REQUIRE(log.Sync());
    good_size = log.Size();
#ifdef __linux__
    REQUIRE(fs::file_size(path) == length);  // it did not grow
    REQUIRE(length > good_size);
#endif
    fs::copy_file(path, killed);
    log.Close();
    REQUIRE(fs::file_size(path) == good_size);  // a clean stop leaves none
    REQUIRE(log.Size() == good_size);
  }
  {
    TransactionLog log;
    log.SetSeqCounter(&seq);
    log.Open(killed, 1 << 20);
    REQUIRE(log.Size() == good_size);
    REQUIRE_FALSE(fs::exists(killed + ".bad." + std::to_string(good_size)));
    TxnLogTags(log, 3, 2);
    log.TruncateThrough(0);  // rewrites the shard, zeros left out
    TxnLogTags(log, 5, 1);
    REQUIRE(log.Sync());
  }
  TransactionLog reader;
  reader.Configure(killed, 1 << 20);
  auto entries = reader.Load();
  REQUIRE(entries.size() == 6);
  for (size_t i = 0; i < entries.size(); ++i) {
    TxnCreateTag tag =
        TransactionLog::DeserializeCreateTag(entries[i].payload_);
    REQUIRE(tag.tag_name_ == "t" + std::to_string(i));
  }
  TxnRemove(path);
  TxnRemove(killed);
}

TEST_CASE("TransactionLog - a record that does not decode ends the shard",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_bad_record");
  TxnRemove(path);
  {
    TransactionLog log;
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 2);
    log.Close();
  }
  {
    // A whole record whose 2-byte payload is too short for a CreateNewBlob.
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    uint8_t type = static_cast<uint8_t>(TxnType::kCreateNewBlob);
    uint64_t seq = 99;
    uint32_t size = 2;
    ofs.write(reinterpret_cast<const char *>(&type), 1);
    ofs.write(reinterpret_cast<const char *>(&seq), 8);
    ofs.write(reinterpret_cast<const char *>(&size), 4);
    ofs.write("ab", 2);
  }
  {
    TransactionLog log;
    log.Configure(path, 1 << 20);
    REQUIRE(log.LoadChecked().records.size() == 2);
  }
  TxnRemove(path);
}


TEST_CASE("TransactionLog - at most a few cut tails are kept per shard",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_cut_cap");
  TxnRemove(path);
  auto copies = [&path]() {
    size_t n = 0;
    const std::string prefix = fs::path(path).filename().string() + ".bad.";
    for (const auto &e : fs::directory_iterator(fs::path(path).parent_path())) {
      if (e.path().filename().string().rfind(prefix, 0) == 0) ++n;
    }
    return n;
  };
  for (int round = 0; round < 6; ++round) {
    {
      TransactionLog log;
      log.Open(path, 1 << 20);  // cuts the previous round's junk
      TxnLogTags(log, round, 1);
      log.Close();
    }
    std::ofstream junk(path, std::ios::binary | std::ios::app);
    junk << std::string(100, '\xA5');
  }
  REQUIRE(copies() == 3);
  for (const auto &e : fs::directory_iterator(fs::path(path).parent_path())) {
    if (e.path().string().rfind(path + ".bad.", 0) == 0) TxnRemove(e.path().string());
  }
  TransactionLog reader;
  reader.Configure(path, 1 << 20);
  REQUIRE(reader.LoadChecked().records.size() == 6);
  TxnRemove(path);
}

TEST_CASE("TransactionLog - a reopened log is synced before it counts",
          "[cte][txnlog]") {
  // The records of a killed runtime may sit in the page cache only. The next
  // one replays them, so its first Sync() must really sync: it used to find
  // nothing new written and report them durable.
  std::string path = TxnTempFile("txn_reopen_sync");
  TxnRemove(path);
  TxnCreateTag txn;
  txn.tag_name_ = "t";
  txn.tag_major_ = 1;
  txn.tag_minor_ = 2;
  {
    TransactionLog killed;
    killed.Open(path, 4096);
    killed.Log(TxnType::kCreateTag, txn);
    REQUIRE(killed.NeedsSync());
  }
  TransactionLog log;
  log.Open(path, 4096);
  REQUIRE(log.Load().size() == 1);
  REQUIRE(log.NeedsSync());
  REQUIRE(log.Sync());
  REQUIRE_FALSE(log.NeedsSync());
  log.Close();
  TxnRemove(path);
}

/** Read a whole file. */
static std::string TxnSlurp(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

/** Overwrite a file with `bytes`. */
static void TxnWriteAll(const std::string &path, const std::string &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

TEST_CASE("TransactionLog - CRC32C matches the Castagnoli check value",
          "[cte][txnlog]") {
  // The standard check value of CRC-32C over "123456789".
  REQUIRE(TransactionLog::Crc32c(0, "123456789", 9) == 0xE3069283u);
  // Continuing a CRC equals computing it in one pass.
  uint32_t part = TransactionLog::Crc32c(0, "1234", 4);
  REQUIRE(TransactionLog::Crc32c(part, "56789", 5) == 0xE3069283u);
}

TEST_CASE("TransactionLog - a record whose bytes changed fails its checksum",
          "[cte][txnlog]") {
  // A torn write can leave a record of the right length holding old or
  // foreign bytes that still decode; only its checksum catches it.
  std::string path = TxnTempFile("txn_crc_flip");
  TxnRemove(path);
  {
    TransactionLog log;
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 3);
    log.Close();
  }
  std::string bytes = TxnSlurp(path);
  // The last record's tag name is "t2", near the end before its 4-byte CRC:
  // make it "t9", which decodes just as well.
  const size_t pos = bytes.rfind("t2");
  REQUIRE(pos != std::string::npos);
  bytes[pos + 1] = '9';
  TxnWriteAll(path, bytes);
  TransactionLog reader;
  reader.Configure(path, 1 << 20);
  auto res = reader.LoadChecked();
  REQUIRE(res.records.size() == 2);
  REQUIRE(res.why.find("checksum") != std::string::npos);
  TxnRemove(path);
}

TEST_CASE("TransactionLog - a WAL3 shard stays WAL3 until a snapshot",
          "[cte][txnlog]") {
  // WAL3 records are WAL4 records without the trailing CRC. A shard an
  // older build wrote must replay, and records appended after it too. It
  // keeps WAL3 framing (the older build can still read it) until a
  // snapshot's TruncateThrough rewrites it as WAL4.
  // Sequence numbers, as the core gives them: TruncateThrough keeps the
  // records above a seq.
  std::atomic<clio::run::u64> counter{0};
  std::string path = TxnTempFile("txn_wal3_compat");
  TxnRemove(path);
  {
    TransactionLog log;
    log.SetSeqCounter(&counter);
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 2);
    log.Close();
  }
  // Rewrite as WAL3: the old magic, and each record without its CRC.
  {
    TransactionLog reader;
    reader.Configure(path, 1 << 20);
    auto recs = reader.LoadChecked().records;
    REQUIRE(recs.size() == 2);
    std::string out;
    uint32_t magic = TransactionLog::kWalMagicV3;
    out.append(reinterpret_cast<const char *>(&magic), 4);
    for (const auto &r : recs) {
      uint8_t t = static_cast<uint8_t>(r.type_);
      uint32_t n = static_cast<uint32_t>(r.payload_.size());
      out.append(reinterpret_cast<const char *>(&t), 1);
      out.append(reinterpret_cast<const char *>(&r.seq_), 8);
      out.append(reinterpret_cast<const char *>(&n), 4);
      out.append(r.payload_.data(), r.payload_.size());
    }
    TxnWriteAll(path, out);
  }
  {
    TransactionLog reader;
    reader.Configure(path, 1 << 20);
    REQUIRE(reader.LoadChecked().records.size() == 2);
  }
  TransactionLog log;
  log.SetSeqCounter(&counter);
  log.Open(path, 1 << 20);
  REQUIRE(TransactionLog::FileMagic(path) == TransactionLog::kWalMagicV3);
  REQUIRE_FALSE(log.IsWal4());
  TxnLogTags(log, 2, 1);
  auto recs = log.Load();
  REQUIRE(recs.size() == 3);
  REQUIRE(TransactionLog::DeserializeCreateTag(recs[2].payload_).tag_name_ ==
          "t2");
  // A snapshot covering the first record: the rewrite keeps the other two,
  // as WAL4, and later records are WAL4 too.
  log.TruncateThrough(recs[0].seq_);
  REQUIRE(TransactionLog::FileMagic(path) == TransactionLog::kWalMagic);
  REQUIRE(log.IsWal4());
  TxnLogTags(log, 3, 1);
  {
    TransactionLog reader;
    reader.Configure(path, 1 << 20);
    auto res = reader.LoadChecked();
    // The log is open: zeros written ahead may follow the records.
    REQUIRE((res.why.empty() || res.zero_tail));
    REQUIRE(res.records.size() == 3);
  }
  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - a new file follows the store's framing",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_new_wal3");
  TxnRemove(path);
  TransactionLog log;
  log.SetNewFileWal4(false);
  log.Open(path, 1 << 20);
  REQUIRE(TransactionLog::FileMagic(path) == TransactionLog::kWalMagicV3);
  TxnLogTags(log, 0, 2);
  REQUIRE(log.Load().size() == 2);
  log.Close();
  TxnRemove(path);
}

TEST_CASE("TransactionLog - a newer build's shard is refused, never appended",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_newer");
  TxnRemove(path);
  std::string bytes;
  uint32_t magic = 0x57414C35u;  // "WAL5"
  bytes.append(reinterpret_cast<const char *>(&magic), 4);
  bytes.append(64, 'x');
  TxnWriteAll(path, bytes);
  REQUIRE(TransactionLog::IsNewerMagic(TransactionLog::FileMagic(path)));
  REQUIRE_FALSE(TransactionLog::IsNewerMagic(TransactionLog::kWalMagic));
  REQUIRE_FALSE(TransactionLog::IsNewerMagic(TransactionLog::kWalMagicV3));
  REQUIRE_FALSE(TransactionLog::IsNewerMagic(0));
  {
    TransactionLog reader;
    reader.Configure(path, 1 << 20);
    auto res = reader.LoadChecked();
    REQUIRE(res.newer);
    REQUIRE(res.records.empty());
  }
  TransactionLog log;
  log.Open(path, 1 << 20);
  REQUIRE(log.Refused());
  TxnLogTags(log, 0, 1);
  log.Close();
  // Untouched: not cut, not migrated, nothing appended.
  REQUIRE(TxnSlurp(path) == bytes);
  TxnRemove(path);
}

TEST_CASE("RecordLog - a newer build's log is refused, a torn one is not",
          "[cte][txnlog][recordlog]") {
  using clio::cte::core::RecordLog;
  const std::string path = TxnTempFile("record_log_newer");
  TxnRemove(path);
  // A log a later version wrote: its version, then a record.
  {
    RecordLog log;
    REQUIRE(log.Open(path));
    const clio::run::u32 version = RecordLog::kFormatVersion + 1;
    REQUIRE(log.Append(
        RecordLog::kFormatRecord,
        std::string(reinterpret_cast<const char *>(&version), 4)));
    REQUIRE(log.Append(1, "kept"));
  }
  const std::string bytes = TxnSlurp(path);
  size_t seen = 0;
  const auto count = [&seen](clio::run::u32, const std::string &) { ++seen; };
  {
    RecordLog log;
    REQUIRE_FALSE(log.Open(path));
    REQUIRE(log.Newer());
    REQUIRE_FALSE(log.IsOpen());
    log.Replay(count);
    log.Append(1, "lost");
  }
  REQUIRE(seen == 0);
  REQUIRE(TxnSlurp(path) == bytes);  // not cut, nothing appended
  {
    RecordLog log;  // a fresh start drops the log whatever it holds
    REQUIRE(log.Open(path, /*discard=*/true));
    REQUIRE_FALSE(log.Newer());
  }
  // The same log cut inside its first record, or with a flipped bit there, is
  // what a crash leaves: it opens, and is cut to nothing, as before.
  for (const size_t keep : {size_t(0), size_t(3), size_t(12), size_t(16)}) {
    TxnWriteAll(path, bytes.substr(0, keep));
    RecordLog log;
    REQUIRE(log.Open(path));
    REQUIRE_FALSE(log.Newer());
    REQUIRE(log.Replay(count) == 0);
    REQUIRE(TxnSlurp(path).empty());
  }
  {
    std::string bad = bytes;
    bad[9] = static_cast<char>(bad[9] ^ 0x10);  // in the version
    TxnWriteAll(path, bad);
    RecordLog log;
    REQUIRE(log.Open(path));
    REQUIRE_FALSE(log.Newer());
  }
  // This build's own version stated, and logs without one, replay in full.
  TxnRemove(path);
  {
    RecordLog log;
    REQUIRE(log.Open(path));
    const clio::run::u32 version = RecordLog::kFormatVersion;
    REQUIRE(log.Append(
        RecordLog::kFormatRecord,
        std::string(reinterpret_cast<const char *>(&version), 4)));
    REQUIRE(log.Append(1, "kept"));
  }
  {
    RecordLog log;
    REQUIRE(log.Open(path));
    seen = 0;
    log.Replay(count);
    REQUIRE(seen == 1);  // the version is not a caller's record
  }
  TxnRemove(path);
}

TEST_CASE("RecordLog - a killed run's log goes on where its records ended",
          "[cte][txnlog][recordlog]") {
  // Records are written over zeros written ahead (Linux); a kill leaves them.
  using clio::cte::core::RecordLog;
  const std::string path = TxnTempFile("record_log_reserved");
  const std::string killed = TxnTempFile("record_log_reserved_killed");
  TxnRemove(path);
  TxnRemove(killed);
  std::vector<std::string> seen;
  const auto collect = [&seen](clio::run::u32, const std::string &p) {
    seen.push_back(p);
  };
  {
    RecordLog log;
    REQUIRE(log.Open(path));
    REQUIRE(log.Append(1, "a"));
    const auto length = fs::file_size(path);
    REQUIRE(log.Append(1, "b"));
    REQUIRE(log.Unsynced());
    REQUIRE(log.Sync());
    REQUIRE_FALSE(log.Unsynced());
#ifdef __linux__
    REQUIRE(fs::file_size(path) == length);  // it did not grow
#endif
    fs::copy_file(path, killed);
  }
  const auto clean = fs::file_size(path);
  REQUIRE(clean == 2 * (4 + 4 + 1 + 1 + 4));  // a clean stop leaves no zeros
  {
    RecordLog log;
    REQUIRE(log.Open(killed));
    REQUIRE(log.Unsynced());  // nobody knows whether they were synced
    REQUIRE(log.Replay(collect) == 2);
    REQUIRE(fs::file_size(killed) == clean);
    REQUIRE(log.Append(1, "c"));
    REQUIRE(log.Rewrite({{1, "x"}, {1, "y"}}));
    REQUIRE(log.Append(1, "z"));
    REQUIRE(log.Sync());
  }
  REQUIRE(seen == std::vector<std::string>({"a", "b"}));
  seen.clear();
  {
    RecordLog log;
    REQUIRE(log.Open(killed));
    REQUIRE(log.Replay(collect) == 3);
  }
  REQUIRE(seen == std::vector<std::string>({"x", "y", "z"}));
  TxnRemove(path);
  TxnRemove(killed);
}

TEST_CASE("RecordLog - records appended while it syncs are all kept",
          "[cte][txnlog][recordlog]") {
  using clio::cte::core::RecordLog;
  const std::string path = TxnTempFile("record_log_parallel");
  TxnRemove(path);
  const int kThreads = 4;
  const int kRecords = 2000;
  {
    RecordLog log;
    REQUIRE(log.Open(path));
    std::atomic<int> left{kThreads};
    std::atomic<int> failed{0};
    std::vector<std::thread> writers;
    for (int t = 0; t < kThreads; ++t) {
      writers.emplace_back([&, t] {
        for (int i = 0; i < kRecords; ++i) {
          if (!log.Append(1, std::to_string(t * kRecords + i))) ++failed;
        }
        --left;
      });
    }
    std::thread syncer([&] {
      while (left.load() != 0) {
        if (!log.Sync()) ++failed;
      }
    });
    for (auto &w : writers) w.join();
    syncer.join();
    REQUIRE(failed.load() == 0);
    REQUIRE(log.Sync());
    REQUIRE_FALSE(log.Unsynced());
  }
  std::set<std::string> seen;
  RecordLog log;
  REQUIRE(log.Open(path));
  log.Replay([&seen](clio::run::u32, const std::string &p) { seen.insert(p); });
  REQUIRE(seen.size() == static_cast<size_t>(kThreads * kRecords));
  TxnRemove(path);
}

using clio::cte::core::CommitLog;

using clio::cte::core::CommitRecord;
using clio::cte::core::CommitShardSeq;

/** Size of an encoded commit record naming `n` shards. */
static size_t TxnCommitSize(size_t n) { return 4 + 20 + 12 * n + 4; }

/** Zeros a commit file holds behind its records after a rewrite. */
#ifdef __linux__
static constexpr size_t kTxnCommitZeros = CommitLog::kReserveBytes;
#else
static constexpr size_t kTxnCommitZeros = 0;
#endif

TEST_CASE("CommitLog - the last good record is the commit point",
          "[cte][txnlog][commit]") {
  const std::string path = TxnTempFile("txn_commit_file");
  TxnRemove(path);
  clio::run::u64 cut = 99, n = 0;
  REQUIRE_FALSE(CommitLog::ReadLast(path, cut));
  REQUIRE(cut == 0);
  {
    CommitLog log;
    REQUIRE(log.Open(path, 0));
    REQUIRE(CommitLog::ReadLast(path, cut, &n));
    REQUIRE(cut == 0);
    REQUIRE(n == 0);
    REQUIRE(log.Append(3, {}));
    REQUIRE(log.Append(7, {{0, 6}, {3, 5}}));
    // A cut that does not advance is already covered: nothing written.
    REQUIRE(log.Append(5, {}));
    REQUIRE(log.Append(7, {}));
  }
  std::vector<CommitRecord> recs;
  REQUIRE(CommitLog::ReadAll(path, recs));
  REQUIRE(recs.size() == 2);
  REQUIRE(recs[1].cut_ == 7);
  REQUIRE(recs[1].shards_.size() == 2);
  REQUIRE(recs[1].shards_[1].shard_ == 3);
  REQUIRE(recs[1].shards_[1].seq_ == 5);
#ifdef __linux__
  // Records go over the zeros: the file has the length its rewrite gave it.
  REQUIRE(std::filesystem::file_size(path) == 4 + kTxnCommitZeros);
#else
  REQUIRE(std::filesystem::file_size(path) ==
          4 + TxnCommitSize(0) + TxnCommitSize(2));
#endif
  TxnRemove(path);
}

TEST_CASE("CommitLog - a torn or corrupt record falls back to the previous",
          "[cte][txnlog][commit]") {
  const std::string path = TxnTempFile("txn_commit_torn");
  TxnRemove(path);
  {
    CommitLog log;
    REQUIRE(log.Open(path, 0));
    REQUIRE(log.Append(3, {}));
    REQUIRE(log.Append(7, {{1, 6}}));
  }
  const std::string good =
      TxnSlurp(path).substr(0, 4 + TxnCommitSize(0) + TxnCommitSize(1));
  const std::string second = good.substr(4 + TxnCommitSize(0));
  clio::run::u64 cut = 0;
  // Torn: half a record after the last good one.
  TxnWriteAll(path, good + second.substr(0, second.size() / 2));
  REQUIRE(CommitLog::ReadLast(path, cut));
  REQUIRE(cut == 7);
  // Torn within the zeros the file is written over: every length of it.
  for (size_t keep = 0; keep < second.size(); ++keep) {
    TxnWriteAll(path, good.substr(0, good.size() - second.size()) +
                          second.substr(0, keep) + std::string(4096, '\0'));
    REQUIRE(CommitLog::ReadLast(path, cut));
    // Cut short only by zeros the record ends in, it is complete.
    const bool whole = second.find_first_not_of('\0', keep) ==
                       std::string::npos;
    REQUIRE(cut == (whole ? 7 : 3));
  }
  // A core that starts on such a file writes behind the last good record.
  {
    CommitLog log;
    REQUIRE(log.Open(path, 3));
    REQUIRE(log.Append(9, {}));
  }
  REQUIRE(CommitLog::ReadLast(path, cut));
  REQUIRE(cut == 9);
  // Corrupt: the last record's cut changed, its CRC no longer matches.
  std::string bad = good;
  bad[4 + TxnCommitSize(0) + 4] ^= 0x40;
  TxnWriteAll(path, bad);
  REQUIRE(CommitLog::ReadLast(path, cut));
  REQUIRE(cut == 3);
  TxnRemove(path);
}

TEST_CASE("CommitLog - a shard missing its named seq falls back",
          "[cte][txnlog][commit]") {
  // The round writes its commit record in parallel with the shard fsyncs.
  // A power loss that kept the record but not a shard's tail must not let
  // the record stand: replay falls back to the previous one.
  const std::string pa = TxnTempFile("txn_torn_shard_a");
  const std::string pc = TxnTempFile("txn_torn_shard_commit");
  TxnRemove(pa);
  TxnRemove(pc);
  std::atomic<clio::run::u64> counter{0};
  TransactionLog a;
  a.SetSeqCounter(&counter);
  a.Open(pa, 1 << 20);
  CommitLog commits;
  REQUIRE(commits.Open(pc, 0));
  TxnLogTags(a, 0, 3);  // seq 1..3
  REQUIRE(a.Sync());
  const clio::run::u64 size_after_3 = a.Size();
  REQUIRE(commits.Append(4, {}));  // round 1: shard already durable
  commits.MarkComplete(4);
  for (int i = 3; i < 6; ++i) {  // seq 4..6, not synced (no TxnLogTags:
    TxnCreateTag txn;            // it syncs)
    txn.tag_name_ = "t" + std::to_string(i);
    txn.tag_major_ = 1;
    txn.tag_minor_ = static_cast<clio::run::u32>(i);
    a.Log(TxnType::kCreateTag, txn);
  }
  clio::run::u64 cut = 0;
  std::vector<CommitShardSeq> tails;
  {
    auto lk = a.HoldAppends();
    const clio::run::u64 tail = a.UnsyncedSeqLocked();
    REQUIRE(tail == 6);
    tails.push_back({0, tail});
    cut = counter.load() + 1;
  }
  REQUIRE(cut == 7);
  REQUIRE(commits.Append(cut, tails));  // round 2: the shard fsync is lost
  a.Close();
  std::vector<CommitRecord> recs;
  REQUIRE(CommitLog::ReadAll(pc, recs));
  auto max_of = [&pa](uint32_t) {
    TransactionLog r;
    r.Configure(pa, 0);
    clio::run::u64 m = 0;
    for (const auto &rec : r.Load()) m = std::max(m, rec.seq_);
    return m;
  };
  // The shard kept its tail: round 2 stands.
  REQUIRE(CommitLog::Committed(recs, max_of) == 7);
  // The power loss took the shard's unsynced tail (and tore a record).
  std::string bytes = TxnSlurp(pa);
  TxnWriteAll(pa, bytes.substr(0, size_after_3 + 5));
  REQUIRE(CommitLog::Committed(recs, max_of) == 4);
  // Nothing of the shard left at all: a record naming no shard still holds.
  TxnWriteAll(pa, bytes.substr(0, 4));
  REQUIRE(CommitLog::Committed(recs, max_of) == 4);
  TxnRemove(pa);
  TxnRemove(pc);
}

TEST_CASE("CommitLog - the file stays bounded", "[cte][txnlog][commit]") {
  const std::string path = TxnTempFile("txn_commit_bound");
  TxnRemove(path);
  CommitLog log;
  REQUIRE(log.Open(path, 0));
  const clio::run::u64 rounds = 3 * CommitLog::kCompactBytes / TxnCommitSize(1);
  for (clio::run::u64 c = 1; c <= rounds; ++c) {
    REQUIRE(log.Append(c, {{0, c}}));
    log.MarkComplete(c);
  }
  REQUIRE(std::filesystem::file_size(path) <=
          CommitLog::kCompactBytes + TxnCommitSize(1) + 4 + kTxnCommitZeros);
  clio::run::u64 cut = 0;
  REQUIRE(CommitLog::ReadLast(path, cut));
  REQUIRE(cut == rounds);
  // An incomplete round keeps its record (and the shard seqs it names)
  // through a compaction; the complete point before it names no shard.
  REQUIRE(log.Append(rounds + 1, {{2, rounds}}));
  REQUIRE(log.Compact());
  std::vector<CommitRecord> recs;
  REQUIRE(CommitLog::ReadAll(path, recs));
  REQUIRE(recs.size() == 2);
  REQUIRE(recs[0].cut_ == rounds);
  REQUIRE(recs[0].shards_.empty());
  REQUIRE(recs[1].cut_ == rounds + 1);
  REQUIRE(recs[1].shards_.size() == 1);
  log.MarkComplete(rounds + 1);
  REQUIRE(log.Compact());
  REQUIRE(std::filesystem::file_size(path) ==
          4 + TxnCommitSize(0) + kTxnCommitZeros);
  // A record longer than the zeros left extends the file.
  std::vector<CommitShardSeq> many;
  for (uint32_t i = 0; i < 8000; ++i) many.push_back({i, 1});
  REQUIRE(log.Append(rounds + 2, many));
  REQUIRE(CommitLog::ReadAll(path, recs));
  REQUIRE(recs.back().cut_ == rounds + 2);
  REQUIRE(recs.back().shards_.size() == many.size());
  // Reopened at the point a replay settled on.
  CommitLog again;
  REQUIRE(again.Open(path, rounds));
  REQUIRE(CommitLog::ReadAll(path, recs));
  REQUIRE(recs.size() == 1);
  REQUIRE(recs[0].cut_ == rounds);
  TxnRemove(path);
}

/**
 * Take a commit cut the way the core does: every shard's appends held while
 * the seq counter is read.
 */
static clio::run::u64 TxnTakeCut(std::vector<TransactionLog *> shards,
                                 std::atomic<clio::run::u64> &counter) {
  std::vector<std::unique_lock<std::mutex>> held;
  for (auto *s : shards) held.push_back(s->HoldAppends());
  return counter.load() + 1;
}

TEST_CASE("CommitLog - a core with no WAL commits every round",
          "[cte][txnlog][commit]") {
  // No metadata_log_path: the commit file is never opened. A round has no
  // record to protect, so it must succeed, not fail every fsync with EIO.
  CommitLog log;
  REQUIRE(log.Append(5, {}));
  REQUIRE(log.Append(9, {{0, 8}}));
  REQUIRE(log.LastCut() == 0);
}

TEST_CASE("TransactionLog - a writer mid-append holds the cut back",
          "[cte][txnlog][commit]") {
  // A seq is allocated and its record appended under the shard's lock. A
  // writer stopped between the two (here: holding that lock) blocks the
  // cut, so the cut never passes a seq whose record is not in the file.
  const std::string pa = TxnTempFile("txn_cut_hold_a");
  const std::string pb = TxnTempFile("txn_cut_hold_b");
  TxnRemove(pa);
  TxnRemove(pb);
  std::atomic<clio::run::u64> counter{0};
  TransactionLog a, b;
  a.SetSeqCounter(&counter);
  b.SetSeqCounter(&counter);
  a.Open(pa, 1 << 20);
  b.Open(pb, 1 << 20);
  TxnLogTags(a, 0, 2);  // seq 1, 2
  std::atomic<bool> cut_taken{false};
  clio::run::u64 cut = 0;
  {
    auto writer = b.HoldAppends();
    // The writer "allocates" its seq; its record is not written yet.
    const clio::run::u64 mine = counter.fetch_add(1) + 1;
    std::thread round([&] {
      cut = TxnTakeCut({&a, &b}, counter);
      cut_taken.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    REQUIRE_FALSE(cut_taken.load());
    // The writer finishes (its append) and lets go.
    writer.unlock();
    round.join();
    REQUIRE(cut_taken.load());
    REQUIRE(cut == mine + 1);
  }
  a.Close();
  b.Close();
  TxnRemove(pa);
  TxnRemove(pb);
}

/** Records each writer of the cut-gap test logs at most. */
constexpr int kTxnCutWriterRecords = 20000;

TEST_CASE("TransactionLog - every seq below a cut is in some shard",
          "[cte][txnlog][commit]") {
  // Writers log to two shards while rounds take cuts. After each cut, the
  // shards (as a crash would leave them, every record flushed) hold every
  // seq below it: replay keeping seq < cut keeps no record above a gap.
  const std::string pa = TxnTempFile("txn_cut_gap_a");
  const std::string pb = TxnTempFile("txn_cut_gap_b");
  TxnRemove(pa);
  TxnRemove(pb);
  std::atomic<clio::run::u64> counter{0};
  TransactionLog a, b;
  a.SetSeqCounter(&counter);
  b.SetSeqCounter(&counter);
  a.Open(pa, 1 << 30);
  b.Open(pb, 1 << 30);
  std::atomic<bool> stop{false};
  std::vector<std::thread> writers;
  for (int w = 0; w < 4; ++w) {
    writers.emplace_back([&, w] {
      TransactionLog &log = (w % 2 == 0) ? a : b;
      // Bounded, and yielding between appends: a cut must not depend on the
      // mutex being fair. macOS's is not: two writers re-taking a shard's
      // lock in a tight loop starved the cut, which held the other shard's
      // lock meanwhile, until the ctest timeout.
      for (int i = 0; i < kTxnCutWriterRecords && !stop.load(); ++i) {
        TxnLogTags(log, w * 1000000 + i, 1);
        std::this_thread::yield();
      }
    });
  }
  int checked = 0;
  for (int round = 0; round < 50; ++round) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const clio::run::u64 cut = TxnTakeCut({&a, &b}, counter);
    std::set<clio::run::u64> seen;
    for (const auto &r : a.Load()) seen.insert(r.seq_);
    for (const auto &r : b.Load()) seen.insert(r.seq_);
    for (clio::run::u64 s = 1; s < cut; ++s) {
      if (seen.count(s) == 0) {
        INFO("seq " << s << " below cut " << cut << " is in no shard");
        REQUIRE(seen.count(s) == 1);
      }
    }
    if (cut > 1) ++checked;
  }
  stop.store(true);
  for (auto &t : writers) t.join();
  REQUIRE(checked > 0);
  a.Close();
  b.Close();
  TxnRemove(pa);
  TxnRemove(pb);
}

TEST_CASE("TransactionLog - KeepBelow drops uncommitted records only",
          "[cte][txnlog]") {
  std::string path = TxnTempFile("txn_keep_below");
  TxnRemove(path);
  std::atomic<clio::run::u64> counter{0};
  {
    TransactionLog log;
    log.SetSeqCounter(&counter);
    log.Open(path, 1 << 20);
    TxnLogTags(log, 0, 4);  // seq 1..4
    log.Close();
  }
  TransactionLog shard;
  shard.Configure(path, 0);
  shard.KeepBelow(3);
  auto recs = shard.Load();
  REQUIRE(recs.size() == 2);
  REQUIRE(recs[1].seq_ == 2);
  shard.KeepBelow(3);  // idempotent
  REQUIRE(shard.Load().size() == 2);
  TxnRemove(path);
}

SIMPLE_TEST_MAIN()
