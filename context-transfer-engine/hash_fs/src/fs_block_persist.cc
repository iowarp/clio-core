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
 * Directory-block persistence: how a home makes its blocks durable.
 *
 * The blocks live in memory (fs_inode_table.cc). Each block has one CTE
 * blob holding an image frame followed by appended delta frames; a commit
 * appends the commit's delta batch as one frame, or replaces the blob with
 * a full image when none is there to build on, the log has grown past
 * dir_log_compact_bytes, or it holds kMaxBlockLogFrames frames. Concurrent
 * changes to a block share one commit (CommitBlock), so a create storm in
 * one directory pays one put per batch.
 *
 * The blob is the only persistence: a change is acknowledged once its frame
 * is in the CTE. Redundancy is the chain's business: with the replication
 * chimod composed below, the blob has a copy on the successor node, which
 * serves it if this node dies; without it, a dead home's directories are
 * unavailable until it returns.
 */
#include <string>
#include <utility>
#include <vector>

#include <clio_cte/hash_fs/hash_fs_runtime.h>

namespace clio::cte::hash_fs {

void Runtime::TakePersistLocked(TableBlockSlot &slot,
                                const std::vector<TableDelta> &deltas,
                                BlockBlobWrite *blob) {
  // A full image is due when the blob has no log to append to.
  const bool image_due = slot.blob_image_due_;
  slot.persist_dirty_ = false;
  // Every commit with changes writes them to the blob (not only durable
  // ones): a non-durable change (a reservation, a leaving mark) is part of
  // the version chain the next frame builds on.
  if (image_due || !deltas.empty()) {
    PlanBlobWriteLocked(slot, deltas, image_due, blob);
  }
}

void Runtime::PlanBlobWriteLocked(TableBlockSlot &slot,
                                  const std::vector<TableDelta> &deltas,
                                  bool image_due, BlockBlobWrite *blob) {
  if (!image_due && dir_log_compact_bytes_ > 0 &&
      slot.blob_log_frames_ < kMaxBlockLogFrames) {
    BlockBlobWrite w = MakeDeltaWrite(deltas);
    if (slot.blob_log_bytes_ + w.bytes_.size() <= dir_log_compact_bytes_) {
      w.expect_end_ = slot.blob_end_;
      *blob = std::move(w);
      return;
    }
  }
  // Compaction: one image replaces the log (and the old frames with it).
  *blob = MakeImageWrite(slot.blk_);
}

void Runtime::SettleBlobWriteLocked(TableBlockSlot &slot,
                                    const BlockBlobWrite &blob, int wrc) {
  if (wrc != 0) {
    // The blob may lack this commit's changes (or hold a partial frame): the
    // next commit writes a full image, which covers them.
    slot.blob_image_due_ = true;
    slot.persist_dirty_ = true;  // the next commit retries
    flush_owed_.insert(TableBlockKey{slot.blk_.dir_, slot.blk_.index_});
    return;
  }
  if (blob.bytes_.empty()) return;  // nothing was planned
  slot.blob_image_due_ = false;
  if (blob.append_) {
    slot.blob_log_bytes_ += blob.bytes_.size();
    slot.blob_log_frames_++;
    slot.blob_end_ += blob.bytes_.size();
  } else {
    slot.blob_log_bytes_ = 0;
    slot.blob_log_frames_ = 0;
    slot.blob_end_ = blob.bytes_.size();
  }
}

}  // namespace clio::cte::hash_fs
