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

#include "clio_runtime/ipc/client_request_log.h"

#include <algorithm>
#include <utility>

namespace clio::run {

ClientRequestLog::Verdict ClientRequestLog::Admit(u64 client, u64 seq,
                                                  bool resent,
                                                  const Route &route) {
  const auto now = std::chrono::steady_clock::now();
  std::lock_guard<std::mutex> lock(mu_);
  DropIdleClients(now);
  Client &c = clients_[client];
  c.seen = now;
  auto it = c.requests.find(seq);
  if (it == c.requests.end()) {
    if (resent && seq <= c.forgotten) return Verdict::kForgotten;
    c.requests[seq].route = route;
    return Verdict::kRun;
  }
  Entry &e = it->second;
  if (!e.answered) {
    // The first copy can arrive after the repeat: its connection is the old
    // one, so only a repeat moves the route.
    if (resent) e.route = route;
    return Verdict::kDrop;
  }
  if (!resent) return Verdict::kDrop;
  if (e.answer == nullptr) return Verdict::kRun;
  resends_.push_back({e.answer, route, 0});
  return Verdict::kDrop;
}

void ClientRequestLog::Answered(u64 client, u64 seq,
                                std::shared_ptr<SaveTaskArchive> answer,
                                Route *route) {
  std::lock_guard<std::mutex> lock(mu_);
  auto c = clients_.find(client);
  if (c == clients_.end()) return;
  auto it = c->second.requests.find(seq);
  if (it == c->second.requests.end() || it->second.answered) return;
  Entry &e = it->second;
  e.answered = true;
  *route = std::exchange(e.route, Route());
  if (answer->GetSendBulkCount() == 0) {
    e.bytes = answer->GetBuffer().size();
    e.answer = std::move(answer);
    answer_bytes_ += e.bytes;
  }
  answered_.emplace_back(client, seq);
  Trim();
}

std::vector<ClientRequestLog::Resend> ClientRequestLog::TakeResends() {
  std::lock_guard<std::mutex> lock(mu_);
  return std::exchange(resends_, {});
}

void ClientRequestLog::PutBack(Resend resend) {
  std::lock_guard<std::mutex> lock(mu_);
  resends_.push_back(std::move(resend));
}

void ClientRequestLog::Trim() {
  while (answered_.size() > kMaxAnswers || answer_bytes_ > kMaxAnswerBytes) {
    const auto [client, seq] = answered_.front();
    answered_.pop_front();
    Client &c = clients_[client];
    auto it = c.requests.find(seq);
    if (it == c.requests.end()) continue;
    answer_bytes_ -= it->second.bytes;
    c.requests.erase(it);
    c.forgotten = std::max(c.forgotten, seq);
    if (c.requests.empty()) empty_.push_back(client);
  }
}

void ClientRequestLog::DropIdleClients(
    std::chrono::steady_clock::time_point now) {
  while (!empty_.empty()) {
    auto it = clients_.find(empty_.front());
    if (it != clients_.end() && it->second.requests.empty()) {
      if (now - it->second.seen < kClientIdle) return;
      clients_.erase(it);
    }
    empty_.pop_front();  // gone, or in use again: listed anew when emptied
  }
}

}  // namespace clio::run
