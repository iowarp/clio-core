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
 * Copies that missed changes of their owner (#1691). The owner lists them
 * (missed_list.h), but may be down when the node with the copies returns. That
 * node then stands in for it, and would serve the old copies as current. So
 * before the owner confirms a change that a copy missed, it leaves a mark on
 * the nodes that are up: "the copies of my blobs on that node are old". A
 * returning node learns of the mark when it asks what it missed, and while the
 * owner is down it refuses that owner's blobs and tag xattrs, no others. The
 * owner withdraws the mark once the copies are up to date.
 */

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/replication/replication_runtime.h>

namespace clio::cte::replication {

clio::run::TaskResume Runtime::MarkMissedCopies(
    clio::run::shared_ptr<clio::run::Task> task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    const clio::run::u32 c = (container_id_ + i) % n;
    if (!missed_.HasHolder(c)) continue;
    MarkHold hold;
    bool ok = false;
    CLIO_CO_AWAIT(EnsureMark(c, &hold, &ok, true));
    if (!ok) task->SetReturnCode(clio::cte::core::kDataAwayRc);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::CountOldCopiesLocked() {
  size_t n = 0;
  for (const auto &m : marks_[container_id_]) {
    if (m.second.OldCopies()) ++n;
  }
  old_copies_.store(n, std::memory_order_release);
}

void Runtime::AdoptOldCopies(const OwedList &list) {
  std::lock_guard<std::mutex> g(marks_mu_);
  bool changed = false;
  for (const OwedList::Mark &m : list.marks_) {
    if (!m.OldCopies() || m.holder_ == container_id_) continue;
    // An answer that the withdrawal of its mark has overtaken.
    auto current = copies_current_.find(m.holder_);
    if (current != copies_current_.end() &&
        !current->second.Before(m.token_)) {
      continue;
    }
    OwedList::Mark &have = marks_[container_id_][{m.holder_, m.store_}];
    const bool newer = have.token_.Before(m.token_);
    if (newer) have = m;
    changed = changed || newer;
  }
  // Not written to disk here: the peer keeps it until the owner withdraws it.
  if (changed) CountOldCopiesLocked();
}

bool Runtime::OldCopiesOf(clio::run::u32 owner) {
  if (old_copies_.load(std::memory_order_acquire) == 0) return false;
  std::lock_guard<std::mutex> g(marks_mu_);
  return marks_[container_id_].count({owner, OwedList::Mark::kOldCopies}) != 0;
}

bool Runtime::RefuseOldCopy(clio::run::u32 owner) {
  if (owner == container_id_ || ContainerAlive(owner) || !OldCopiesOf(owner)) {
    return false;
  }
  {
    std::lock_guard<std::mutex> g(owed_->mu_);
    if (accepted_.count(owner) != 0) return false;  // an operator's decision
  }
  if (LogAwayNow(&old_copies_logged_ms_)) {
    HLOG(kError, "replication: node {} is down, and it made changes that the "
         "copies here missed. This node refuses node {}'s data (Host is down) "
         "until that one is back. If it is gone for good, accept the older "
         "copies: clio-run pool give-up {} {}", owner, owner,
         pool_id_.ToString(), owner);
  }
  return true;
}

bool Runtime::RefuseAnyOldCopy() {
  if (old_copies_.load(std::memory_order_acquire) == 0) return false;
  const clio::run::u32 n = NumContainers();
  for (int i = 1; i <= config_.remote_copies_ && i < static_cast<int>(n); ++i) {
    if (RefuseOldCopy((container_id_ + n - i) % n)) return true;
  }
  return false;
}

}  // namespace clio::cte::replication
