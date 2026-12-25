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
 * @file fs_convert.cc
 * One-time conversion of a store with one data tag per file
 * (kLayoutTagPerFile) to the shared data tag. Inodes, directory blocks and
 * the journal are the same in both layouts, so only pages move, a batch at a
 * time: copy, sync, and only then delete the old ones. A page is therefore
 * always whole and durable in at least one place, and free space is needed
 * for one batch, not for a second copy of the store. After a crash the pages
 * that still have an old copy are copied again; nothing can have changed
 * them, since no filesystem was mounted in between.
 */

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <thread>
#include <unordered_map>

#include <clio_ctp/util/logging.h>

#include "fs_internal.h"

namespace clio::cte::single_fs {

namespace {

/** Moves pages in batches; see the file comment. */
class PageMover {
 public:
  /**
   * @param store the store
   * @param batch bytes to copy between two syncs
   * @param kill the test hook to call between the steps
   */
  PageMover(Store *store, u64 batch, void (*kill)(const char *))
      : store_(store), batch_(batch), kill_(kill) {}

  /** @return true if the next page belongs into a new batch */
  bool BatchFull() const { return !done_.empty() && copied_ >= batch_; }

  /** Copy one page. @param p the page @return 0 or an errno */
  int Copy(const Store::OldPage &p) {
    if (done_.empty()) generation_ = Store::Generation();
    u64 bytes = 0;
    const int rc = store_->CopyOldPage(p, &bytes);
    if (rc != 0) return rc;
    copied_ += std::max<u64>(bytes, 4096);  // what a small page occupies
    total_bytes_ += bytes;
    ++total_pages_;
    done_.push_back(p);
    kill_("sfs_convert_copied");
    return 0;
  }

  /** The file's pages are all copied: delete its tag with this batch. */
  void EndFile(u64 ino) { ended_.push_back(ino); }

  /** Sync the copies, then delete the old pages. @return 0 or an errno */
  int Finish() {
    if (!done_.empty()) {
      int rc = store_->SyncData();
      // A runtime replaced meanwhile lost what was not synced to it.
      if (rc == 0 && Store::Generation() != generation_) rc = EIO;
      if (rc != 0) return rc;
      kill_("sfs_convert_synced");
      rc = store_->DeleteOldPages(done_);
      if (rc != 0) return rc;
      kill_("sfs_convert_deleted");
      done_.clear();
      copied_ = 0;
    }
    for (const u64 ino : ended_) {
      const int rc = store_->DeleteOldTag(ino);
      if (rc != 0) return rc;
    }
    ended_.clear();
    return 0;
  }

  u64 TotalBytes() const { return total_bytes_; }
  u64 TotalPages() const { return total_pages_; }

 private:
  Store *store_;
  u64 batch_;
  void (*kill_)(const char *);
  std::vector<Store::OldPage> done_;  ///< copied, not yet deleted
  std::vector<u64> ended_;  ///< files whose own tag goes with this batch
  u64 copied_ = 0;      ///< space the pages in done_ take
  u64 generation_ = 0;  ///< the runtime's, before the batch's first copy
  u64 total_bytes_ = 0;
  u64 total_pages_ = 0;
};

}  // namespace

int Fs::WaitConvertRoom() {
  // A batch ends with the page that reaches its size, so it may be a page
  // larger; two more for the metadata.
  const u64 need = opt_.convert_batch + 3 * kPageSize;
  u64 room = 0;
  for (int i = 0; i < 50; ++i) {
    const int rc = store_.FreeBytes(&room);
    if (rc != 0) return rc;
    if (room >= need) return 0;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  HLOG(kError, "single_fs {}: converting needs {} MiB of free space in the "
       "store, it has {} MiB", opt_.name, need >> 20, room >> 20);
  return ENOSPC;
}

int Fs::PrepareConvert(const std::vector<Store::OldFile> &files, bool resumed) {
  u32 deferred = 0;
  int rc = store_.SyncIsDeferred(&deferred);
  if (rc == 0 && deferred != 0) {
    HLOG(kError, "single_fs {}: not converting: the core runs with fsync_mode "
         "\"deferred\", so no sync says that the copied data is safe",
         opt_.name);
    return EINVAL;
  }
  if (rc != 0) return rc;
  if (resumed) {
    u64 dropped = 0;
    rc = store_.DropPageCopies(files, &dropped);
    if (rc != 0) return rc;
    if (dropped != 0) {
      HLOG(kInfo, "single_fs {}: {} pages of an unfinished batch are copied "
           "again", opt_.name, dropped);
    }
    return WaitConvertRoom();
  }
  // An older build does not know a newer store: it formats it again and leaves
  // the pages in the shared tag, under inode numbers it hands out anew. They
  // would show up in the holes of its files.
  std::unordered_map<u64, u64> strays;
  rc = store_.ListPageEnds(&strays);
  if (rc != 0) return rc;
  if (!strays.empty()) {
    HLOG(kError, "single_fs {}: not converting: this store holds data of {} "
         "files of a newer version, which an older version formatted over. "
         "Copy the files out with the older version", opt_.name,
         strays.size());
    return EPROTO;
  }
  // Once begun, a page that can't be read keeps the whole store from being
  // mounted. The older version can still serve all the other files.
  // So all of them are read first, at the price of reading the store twice.
  HLOG(kInfo, "single_fs {}: reading the data of {} files before converting "
       "them", opt_.name, files.size());
  u64 bad = 0;
  Store::OldPage first;
  rc = store_.CountBadPages(files, &bad, &first);
  if (rc != 0) return rc;
  if (bad != 0) {
    HLOG(kError, "single_fs {}: not converting: {} pages can't be read, the "
         "first is page {} of inode {}. If a device of the store is missing, "
         "add it again. Otherwise delete or restore these files with the older "
         "version first", opt_.name, bad, first.page, first.ino);
    return EIO;
  }
  return WaitConvertRoom();
}

int Fs::MoveOldPages(const std::vector<Store::OldFile> &files) {
  PageMover mover(&store_, opt_.convert_batch, &Fs::KillPoint);
  auto told = std::chrono::steady_clock::now();
  int rc = 0;
  for (size_t i = 0; i < files.size(); ++i) {
    std::vector<Store::OldPage> pages;
    rc = store_.ListOldPages(files[i], &pages);
    for (size_t p = 0; rc == 0 && p < pages.size(); ++p) {
      if (mover.BatchFull()) {
        rc = mover.Finish();
        if (rc == 0) rc = WaitConvertRoom();
        if (rc != 0) break;
      }
      rc = mover.Copy(pages[p]);
      if (rc != 0) {
        HLOG(kError, "single_fs {}: copying page {} of inode {} failed: {}",
             opt_.name, pages[p].page, files[i].ino, rc);
      }
    }
    if (rc != 0) return rc;
    mover.EndFile(files[i].ino);
    const auto now = std::chrono::steady_clock::now();
    if (now - told > std::chrono::seconds(10)) {
      told = now;
      HLOG(kInfo, "single_fs {}: converted {} of {} files, {} MiB", opt_.name,
           i + 1, files.size(), mover.TotalBytes() >> 20);
    }
  }
  rc = mover.Finish();
  if (rc != 0) return rc;
  KillPoint("sfs_convert_done");
  HLOG(kInfo, "single_fs {}: converted {} files: {} pages, {} MiB", opt_.name,
       files.size(), mover.TotalPages(), mover.TotalBytes() >> 20);
  return 0;
}

int Fs::ConvertOldData() {
  const bool resumed = committed_.layout == kLayoutConverting;
  std::vector<Store::OldFile> files;
  int rc = store_.ListOldData(&files);
  if (rc == 0) rc = PrepareConvert(files, resumed);
  if (rc != 0) {
    HLOG(kError, "single_fs {}: not converting: {}. {}", opt_.name, rc,
         resumed ? "The store stays half converted; mount it again to go on"
                 : "No file was changed");
    return rc;
  }
  HLOG(kInfo, "single_fs {}: {} the conversion to the shared data tag: {} "
       "files with data. The version that wrote this store cannot use it "
       "again", opt_.name, resumed ? "going on with" : "starting",
       files.size());
  if (!resumed) rc = CommitLayout(kLayoutConverting);
  KillPoint("sfs_convert_marked");
  // In a core snapshot too, so that a build which cannot read this build's
  // WAL still finds the layout and refuses (see Mount).
  if (rc == 0) rc = store_.SnapshotCore();
  if (rc == 0) rc = MoveOldPages(files);
  if (rc != 0) {
    HLOG(kError, "single_fs {}: the conversion stopped: {}. Every page is "
         "still in its old or its new place. Mount again with "
         "CLIO_SINGLE_FS_CONVERT=1 to go on. If a page can't be read, it stops "
         "there again until the core can read it", opt_.name, rc);
  }
  return rc;
}

}  // namespace clio::cte::single_fs
