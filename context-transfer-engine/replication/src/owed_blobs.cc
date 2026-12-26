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
#include <iterator>
#include <limits>

namespace clio::cte::replication {

namespace {
/** Leads the wire form. A list from before change ids starts with a small
 *  count instead, so neither version takes the other's for its own. */
constexpr clio::run::u32 kListFormat = 0x4f574c33;  // "OWL3"
}  // namespace

std::string OwedList::Encode() const {
  std::string s;
  PutInt(&s, kListFormat);
  PutInt<std::uint8_t>(&s, holds_dead_ ? 1 : 0);
  PutInt<clio::run::u64>(&s, store_);
  PutInt<std::uint8_t>(&s, vouches_ ? 1 : 0);
  PutInt<clio::run::u32>(&s, static_cast<clio::run::u32>(marks_.size()));
  for (const Mark &m : marks_) {
    PutInt<clio::run::u32>(&s, m.holder_);
    PutInt<clio::run::u64>(&s, m.store_);
    PutInt<clio::run::u64>(&s, m.token_.boot_);
    PutInt<clio::run::u64>(&s, m.token_.seq_);
  }
  for (const auto &b : blobs_) {
    PutInt<clio::run::u64>(&s, b.second.cover_);
    PutInt<clio::run::u64>(&s, b.second.age_plus_one_);
    PutInt<clio::run::u64>(&s, b.second.id_.boot_);
    PutInt<clio::run::u64>(&s, b.second.id_.seq_);
    PutInt<std::uint8_t>(&s, b.second.meta_ ? 1 : 0);
    PutInt<clio::run::u32>(&s, static_cast<clio::run::u32>(b.first.size()));
    s += b.first;
  }
  return s;
}

bool OwedList::Decode(const std::string &s, OwedList *out) {
  *out = OwedList();
  size_t off = 0;
  clio::run::u32 format = 0, n = 0;
  std::uint8_t dead = 0;
  if (!GetInt(s, &off, &format) || format != kListFormat ||
      !GetInt(s, &off, &dead)) {
    return false;
  }
  out->holds_dead_ = dead != 0;
  std::uint8_t vouches = 0;
  if (!GetInt(s, &off, &out->store_) || !GetInt(s, &off, &vouches) ||
      !GetInt(s, &off, &n)) {
    return false;
  }
  out->vouches_ = vouches != 0;
  for (clio::run::u32 i = 0; i < n; ++i) {
    Mark m;
    if (!GetInt(s, &off, &m.holder_) || !GetInt(s, &off, &m.store_) ||
        !GetInt(s, &off, &m.token_.boot_) ||
        !GetInt(s, &off, &m.token_.seq_)) {
      return false;
    }
    out->marks_.push_back(m);
  }
  while (off < s.size()) {
    Blob b;
    std::uint8_t meta = 0;
    clio::run::u32 len = 0;
    if (!GetInt(s, &off, &b.cover_) || !GetInt(s, &off, &b.age_plus_one_) ||
        !GetInt(s, &off, &b.id_.boot_) || !GetInt(s, &off, &b.id_.seq_) ||
        !GetInt(s, &off, &meta) || !GetInt(s, &off, &len) ||
        s.size() - off < len) {
      return false;
    }
    b.meta_ = meta != 0;
    out->blobs_[s.substr(off, len)] = b;
    off += len;
  }
  return true;
}

void OwedBlobs::Begin(clio::run::u64 seq,
                      const std::vector<clio::run::u32> &peers,
                      Clock::time_point now, bool fresh) {
  seq_ = seq;
  open_ = true;
  round_at_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  now.time_since_epoch()).count();
  if (fresh) {
    started_ = now;
    landed_before_ = std::move(landed_);
    landed_.clear();
  }
  for (clio::run::u32 p : peers) {
    peers_[p].answered_ = false;
  }
}

std::vector<std::pair<std::string, ChangeId>> OwedBlobs::Answer(
    clio::run::u32 peer, const OwedList &list, SteadyNs asked,
    SteadyNs answered) {
  if (asked < seen_[peer].asked_) return {};  // overtaken by a later one
  Peer &p = peers_[peer];
  const bool in_round = open_ && asked >= round_at_;
  if (in_round) {
    p.answered_ = true;
  }
  for (auto it = landing_.begin(); it != landing_.end();) {
    // This peer has finished handing the blob back.
    const bool done = in_round && it->second == 0 &&
                      p.list_.blobs_.count(it->first) != 0 &&
                      list.blobs_.count(it->first) == 0;
    it = done ? landing_.erase(it) : std::next(it);
  }
  std::vector<std::pair<std::string, ChangeId>> voided;
  SeenList now;
  now.asked_ = asked;
  const SeenList &before = seen_[peer];
  OwedList owed;
  owed.marks_ = list.marks_;
  owed.store_ = list.store_;
  owed.vouches_ = list.vouches_;
  for (const auto &b : list.blobs_) {
    Seen s;
    s.id_ = b.second.id_;
    const SteadyNs age = static_cast<SteadyNs>(b.second.age_plus_one_) - 1;
    // A change of unknown age was made at any time before the answer.
    s.lo_ = age < 0 ? std::numeric_limits<SteadyNs>::min() : asked - age;
    s.hi_ = age < 0 ? answered : answered - age;
    auto old = before.blobs_.find(b.first);
    if (old != before.blobs_.end() && old->second.id_ == s.id_) {
      s.lo_ = std::max(s.lo_, old->second.lo_);
      s.hi_ = std::min(s.hi_, old->second.hi_);
    }
    if (Compare(b.first, s.id_, s.lo_, s.hi_) == Judgement::kStale) {
      if (voided_.count(s.id_) == 0) {
        Void(b.first, s.id_);
        voided.emplace_back(b.first, s.id_);
      }
    } else if (!b.second.meta_) {
      owed.blobs_.insert(b);
    }
    now.blobs_.emplace(b.first, s);
  }
  // Settled changes are gone from the list: their ids need no memory.
  if (voided_by_.count(peer) != 0) {
    for (auto it = voided_.begin(); it != voided_.end();) {
      auto in = now.blobs_.find(it->second.key_);
      const bool gone =
          it->first.Container() == peer && it->second.made_ < asked &&
          (in == now.blobs_.end() || !(in->second.id_ == it->first));
      if (gone && --voided_by_[peer] == 0) voided_by_.erase(peer);
      it = gone ? voided_.erase(it) : std::next(it);
    }
  }
  if (list.blobs_.empty() && !list.holds_dead_) {
    unsettled_.erase(peer);
  } else {
    unsettled_.insert(peer);
  }
  seen_[peer] = std::move(now);
  if (in_round) p.list_ = std::move(owed);
  return voided;
}

bool OwedBlobs::MustAsk(clio::run::u32 peer) const {
  auto it = peers_.find(peer);
  return it != peers_.end() &&
         (!it->second.answered_ || !it->second.list_.blobs_.empty());
}

bool OwedBlobs::WantAsk(clio::run::u32 peer) const {
  if (unsettled_.count(peer) != 0 || voided_by_.count(peer) != 0) return true;
  if (prune_from_ == 0) return false;
  auto it = seen_.find(peer);
  return it == seen_.end() || it->second.asked_ < prune_from_;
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

OwedBlobs::Judgement OwedBlobs::Compare(const std::string &key,
                                        const ChangeId &id, SteadyNs lo,
                                        SteadyNs hi) const {
  if (voided_.count(id) != 0) return Judgement::kStale;
  auto it = marks_.find(key);
  if (it == marks_.end() || it->second.at_ < lo) return Judgement::kLand;
  return it->second.at_ >= hi ? Judgement::kStale : Judgement::kAsk;
}

OwedBlobs::Judgement OwedBlobs::Judge(const std::string &key,
                                      const ChangeId &id,
                                      clio::run::u64 age_plus_one,
                                      SteadyNs received, SteadyNs *lo,
                                      SteadyNs *hi) const {
  const SteadyNs age = static_cast<SteadyNs>(age_plus_one) - 1;
  *lo = std::numeric_limits<SteadyNs>::min();
  *hi = age < 0 ? received : received - age;
  auto peer = seen_.find(id.Container());
  if (peer != seen_.end()) {
    auto it = peer->second.blobs_.find(key);
    if (it != peer->second.blobs_.end() && it->second.id_ == id) {
      *lo = it->second.lo_;
      *hi = std::min(*hi, it->second.hi_);
    } else if (peer->second.asked_ >= received) {
      // Its maker no longer has it to hand back: a push that was overtaken.
      return Judgement::kStale;
    }
  }
  return Compare(key, id, *lo, *hi);
}

bool OwedBlobs::NewerThan(const std::string &key, SteadyNs written) const {
  for (const auto *m : {&landed_, &landed_before_}) {
    auto it = m->find(key);
    if (it != m->end() && it->second > written) return true;
  }
  for (const auto &s : seen_) {
    auto it = s.second.blobs_.find(key);
    if (it != s.second.blobs_.end() && it->second.lo_ > written &&
        voided_.count(it->second.id_) == 0) {
      return true;
    }
  }
  return false;
}

SteadyNs OwedBlobs::ChangedAt(const std::string &key) const {
  auto it = marks_.find(key);
  return it == marks_.end() ? 0 : it->second.at_;
}

void OwedBlobs::Void(const std::string &key, const ChangeId &id) {
  if (!voided_.emplace(id, Voided{key, SteadyNow()}).second) return;
  ++voided_by_[id.Container()];
}

OwedBlobs::Logged OwedBlobs::Changed(const std::string &key, SteadyNs began,
                                     clio::run::u64 gen) {
  Logged log;
  Mark &m = marks_[key];
  m.at_ = m.at_ == 0 ? began : std::max(m.at_, began);
  for (auto &s : seen_) {
    auto it = s.second.blobs_.find(key);
    if (it == s.second.blobs_.end() || it->second.hi_ > began) continue;
    auto p = peers_.find(s.first);
    if (p != peers_.end()) p->second.list_.blobs_.erase(key);
    if (voided_.count(it->second.id_) != 0) continue;
    Void(key, it->second.id_);
    log.voided_.push_back(it->second.id_);
  }
  log.needed_ = gen != 0;
  if (gen != 0) m.gen_ = gen;
  if (marks_.size() > prune_at_ && prune_from_ == 0) prune_from_ = SteadyNow();
  return log;
}

void OwedBlobs::Prune(const std::vector<clio::run::u32> &peers) {
  if (prune_from_ == 0) return;
  std::set<std::string> listed;
  for (clio::run::u32 c : peers) {
    auto it = seen_.find(c);
    if (it == seen_.end() || it->second.asked_ < prune_from_) return;
    for (const auto &b : it->second.blobs_) listed.insert(b.first);
  }
  for (auto it = marks_.begin(); it != marks_.end();) {
    const bool old =
        it->second.at_ < prune_from_ && listed.count(it->first) == 0;
    it = old ? marks_.erase(it) : std::next(it);
  }
  prune_at_ = std::max(prune_min_, marks_.size() * 2);
  prune_from_ = 0;
}

void OwedBlobs::Restore(const std::string &key, SteadyNs at,
                        clio::run::u64 gen,
                        const std::vector<ChangeId> &voided) {
  Mark &m = marks_[key];
  m.at_ = m.gen_ == 0 ? at : std::max(m.at_, at);
  m.gen_ = gen;
  for (const ChangeId &id : voided) Void(key, id);
}

void OwedBlobs::EndReplace(const std::string &key) {
  auto it = replacing_.find(key);
  if (it != replacing_.end() && --it->second == 0) replacing_.erase(it);
}

void OwedBlobs::BeginLanding(const std::string &key) { ++landing_[key]; }

void OwedBlobs::EndLanding(const std::string &key) {
  auto it = landing_.find(key);
  if (it != landing_.end() && it->second != 0) --it->second;
}

void OwedBlobs::EndRound() {
  open_ = false;
  for (auto it = landing_.begin(); it != landing_.end();) {
    it = it->second == 0 ? landing_.erase(it) : std::next(it);
  }
}

void OwedHold::ChangeLocked(const std::shared_ptr<OwedState> &state,
                            const std::string &key, bool whole) {
  state->blobs_.BeginReplace(key);
  state_ = state;
  key_ = key;
  whole_ = whole;
}

void OwedHold::LandLocked(const std::shared_ptr<OwedState> &state,
                          const std::string &key) {
  state->blobs_.BeginLanding(key);
  state_ = state;
  key_ = key;
  landing_ = true;
}

void OwedHold::End() {
  if (!state_) return;
  {
    std::lock_guard<std::mutex> g(state_->mu_);
    if (landing_) {
      state_->blobs_.EndLanding(key_);
    } else {
      state_->blobs_.EndReplace(key_);
    }
  }
  state_.reset();
}

std::vector<OwedList::Mark> OwedBlobs::NamedMarks() const {
  std::vector<OwedList::Mark> marks;
  for (const auto &p : peers_) {
    const auto &m = p.second.list_.marks_;
    marks.insert(marks.end(), m.begin(), m.end());
  }
  return marks;
}

size_t OwedBlobs::Pending() const {
  size_t n = 0;
  for (const auto &p : peers_) n += p.second.list_.blobs_.size();
  return n;
}

void DroppedWrites::Note(const std::string &tag, clio::run::u32 container) {
  // Distinct across nodes and restarts: clock, count and container, mixed
  // (splitmix64).
  clio::run::u64 x =
      static_cast<clio::run::u64>(
          std::chrono::system_clock::now().time_since_epoch().count()) +
      ++made_ + (static_cast<clio::run::u64>(container) << 48);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  x ^= x >> 31;
  if (x == 0) x = 1;
  if (latest_.size() >= limit_ && latest_.count(tag) == 0) {
    latest_.clear();
    all_ = x;
    return;
  }
  latest_[tag] = x;
}

clio::run::u64 DroppedWrites::Latest(const std::string &tag) const {
  auto it = latest_.find(tag);
  return it == latest_.end() ? all_ : it->second;
}

}  // namespace clio::cte::replication
