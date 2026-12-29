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
#include <clio_cte/single_fs/change_log.h>

#include <algorithm>
#include <chrono>
#include <iterator>

namespace clio::cte::single_fs {

using clio::run::u64;

ChangeLog::ChangeLog() { floor_ = forgotten_ = StampLocked(); }

u64 ChangeLog::StampLocked() {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  stamp_ = std::max<u64>(
      stamp_ + 1,
      std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
  return stamp_;
}

void ChangeLog::SeenLocked(u64 client) {
  if (clients_.count(client) != 0) return;
  // What the first client changed was not kept: to the second every file has
  // changed, and to the first nothing has been until now.
  if (clients_.size() == 1) floor_ = forgotten_ = StampLocked();
  clients_.insert(client);
}

void ChangeLog::Note(u64 ino, u64 client) {
  std::lock_guard<std::mutex> g(mu_);
  SeenLocked(client);
  if (clients_.size() < 2) return;
  if (marks_.size() >= kMaxMarks && marks_.count(ino) == 0) {
    marks_.clear();
    floor_ = StampLocked();
  }
  clio::cte::fs::DataMark &m = marks_[ino];
  m.Init(floor_);
  m.Note(client, StampLocked());
  // One entry for a run of writes; the last keeps its place at the end, so a
  // mount that took the earlier ones is told again.
  if (!changes_.empty() && changes_.back().ino_ == ino &&
      changes_.back().client_ == client) {
    changes_.back().stamp_ = stamp_;
    return;
  }
  changes_.push_back({stamp_, ino, client});
  if (changes_.size() > kMaxChanges) {
    forgotten_ = changes_.front().stamp_;
    changes_.pop_front();
  }
}

u64 ChangeLog::ForeignTo(u64 ino, u64 client) {
  std::lock_guard<std::mutex> g(mu_);
  const auto it = marks_.find(ino);
  return it == marks_.end() ? floor_ : it->second.ForeignTo(client);
}

u64 ChangeLog::Collect(u64 client, u64 after, std::vector<u64> *out) {
  std::lock_guard<std::mutex> g(mu_);
  SeenLocked(client);
  out->clear();
  if (after == 0) return stamp_;  // it caches nothing yet
  if (after < forgotten_) {
    out->push_back(0);
    return stamp_;
  }
  std::set<u64> ids;
  for (auto it = changes_.rbegin();
       it != changes_.rend() && it->stamp_ > after; ++it) {
    if (it->client_ != client || client == 0) ids.insert(it->ino_);
  }
  out->assign(ids.begin(), ids.end());
  return stamp_;
}

}  // namespace clio::cte::single_fs
