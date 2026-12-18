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

#include <clio_cte/replication/owed_blobs.h>

#include <algorithm>
#include <cstring>
#include <iterator>

namespace clio::cte::replication {

namespace {
/** Append a fixed-width integer. */
template <typename T>
void PutInt(std::string *out, T v) {
  out->append(reinterpret_cast<const char *>(&v), sizeof(v));
}

/** Read a fixed-width integer at *off. @return false past the end */
template <typename T>
bool GetInt(const std::string &s, size_t *off, T *v) {
  if (s.size() - *off < sizeof(T)) return false;
  std::memcpy(v, s.data() + *off, sizeof(T));
  *off += sizeof(T);
  return true;
}
}  // namespace

std::string OwedList::Encode() const {
  std::string s;
  PutInt<clio::run::u32>(&s, static_cast<clio::run::u32>(stood_in_.size()));
  for (clio::run::u32 c : stood_in_) PutInt(&s, c);
  for (const auto &b : blobs_) {
    PutInt<clio::run::u64>(&s, b.second.cover_);
    PutInt<clio::run::u64>(&s, b.second.age_plus_one_);
    PutInt<clio::run::u32>(&s, static_cast<clio::run::u32>(b.first.size()));
    s += b.first;
  }
  return s;
}

bool OwedList::Decode(const std::string &s, OwedList *out) {
  *out = OwedList();
  size_t off = 0;
  clio::run::u32 n = 0;
  if (!GetInt(s, &off, &n)) return false;
  for (clio::run::u32 i = 0; i < n; ++i) {
    clio::run::u32 c = 0;
    if (!GetInt(s, &off, &c)) return false;
    out->stood_in_.insert(c);
  }
  while (off < s.size()) {
    Blob b;
    clio::run::u32 len = 0;
    if (!GetInt(s, &off, &b.cover_) || !GetInt(s, &off, &b.age_plus_one_) ||
        !GetInt(s, &off, &len) || s.size() - off < len) {
      return false;
    }
    out->blobs_[s.substr(off, len)] = b;
    off += len;
  }
  return true;
}

void OwedBlobs::Begin(clio::run::u64 seq,
                      const std::vector<clio::run::u32> &peers,
                      Clock::time_point now, bool fresh) {
  seq_ = seq;
  if (fresh) started_ = now;
  stood_in_.clear();
  for (clio::run::u32 p : peers) {
    peers_[p].answered_ = false;
    peers_[p].given_up_ = false;
  }
}

void OwedBlobs::Answer(clio::run::u32 peer, OwedList list,
                       clio::run::u64 wall_ns) {
  Peer &p = peers_[peer];
  p.answered_ = true;
  stood_in_.insert(list.stood_in_.begin(), list.stood_in_.end());
  for (auto it = list.blobs_.begin(); it != list.blobs_.end();) {
    it = Superseded(it->first, it->second.age_plus_one_, wall_ns)
             ? list.blobs_.erase(it)
             : std::next(it);
  }
  p.list_ = std::move(list);
}

bool OwedBlobs::MustAsk(clio::run::u32 peer) const {
  auto it = peers_.find(peer);
  return it != peers_.end() &&
         (!it->second.answered_ || !it->second.list_.blobs_.empty());
}

bool OwedBlobs::Replaces(const std::string &key, clio::run::u64 off,
                         clio::run::u64 size, clio::run::u64 have) const {
  if (off != 0 || size < have) return false;
  for (const auto &p : peers_) {
    auto it = p.second.list_.blobs_.find(key);
    if (it != p.second.list_.blobs_.end() && size < it->second.cover_) {
      return false;
    }
  }
  return true;
}

bool OwedBlobs::Superseded(const std::string &key,
                           clio::run::u64 age_plus_one,
                           clio::run::u64 wall_ns) const {
  auto it = superseded_.find(key);
  if (it == superseded_.end() || age_plus_one == 0) return false;
  const clio::run::u64 age = age_plus_one - 1;
  return (wall_ns > age ? wall_ns - age : 0) <= it->second;
}

void OwedBlobs::Supersede(const std::string &key, clio::run::u64 wall_ns) {
  bool owed = false;
  for (auto &p : peers_) owed = p.second.list_.blobs_.erase(key) != 0 || owed;
  if (owed) superseded_[key] = wall_ns;
}

size_t OwedBlobs::Pending() const {
  size_t n = 0;
  for (const auto &p : peers_) n += p.second.list_.blobs_.size();
  return n;
}

}  // namespace clio::cte::replication
