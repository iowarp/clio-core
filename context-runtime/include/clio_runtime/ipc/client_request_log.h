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

#ifndef CLIO_RUNTIME_INCLUDE_IPC_CLIENT_REQUEST_LOG_H_
#define CLIO_RUNTIME_INCLUDE_IPC_CLIENT_REQUEST_LOG_H_

#include <chrono>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "clio_runtime/task_archives.h"
#include "clio_runtime/types.h"

namespace clio::run {

/**
 * What this runtime knows of the requests clients sent it over a socket
 * (#1706). A client that loses its connection sends its unanswered requests
 * again, and cannot tell which of them were already taken. The runtime can:
 * a repeat of a request it is still running is dropped (its answer will
 * come), and a repeat of an answered one gets the same answer again, so that
 * no rename, delete or append runs twice.
 *
 * Answers that carry data are not kept: only reads have them, and a read can
 * run again. The other answers are kept, oldest dropped first, within
 * kMaxAnswers and kMaxAnswerBytes.
 *
 * It lives as long as the runtime: a restarted one knows nothing of the
 * requests its predecessor took (#1709).
 */
class ClientRequestLog {
 public:
  /** Most answers kept, over all clients. */
  static constexpr size_t kMaxAnswers = 64 * 1024;
  /** Most bytes of answers kept, over all clients. */
  static constexpr size_t kMaxAnswerBytes = 64ull << 20;
  /** A client of which nothing is kept is forgotten after this silence. */
  static constexpr std::chrono::minutes kClientIdle{30};

  /** What to do with a request that arrived. */
  enum class Verdict {
    kRun,       ///< not seen before, or a read: run it
    kDrop,      ///< a repeat: its answer comes, or was queued again
    kForgotten  ///< a repeat of a request too old to know: must fail
  };

  /** Where an answer goes. */
  struct Route {
    ctp::lbm::Transport *transport = nullptr;
    /** Keeps `transport` alive; null when it is owned elsewhere. */
    std::shared_ptr<ctp::lbm::Transport> owner;
    int fd = -1;  ///< the client's socket, unix sockets only
  };

  /** An answer to send once more. */
  struct Resend {
    std::shared_ptr<SaveTaskArchive> answer;
    Route route;
    u32 failures = 0;  ///< attempts that failed so far
  };

  /**
   * Note a request that arrived.
   * @param client the client process's identity (NetTaskArchive::client_inc_)
   * @param seq the request's number in that process, from 1
   * @param resent whether the client says that it sent it before
   * @param route where this copy of the request wants its answer
   * @return what to do with it
   */
  Verdict Admit(u64 client, u64 seq, bool resent, const Route &route);

  /**
   * Note the answer of a request, before it is sent: from here on a repeat
   * gets this answer. Later calls for the same request change nothing.
   * @param client the client process's identity
   * @param seq the request's number
   * @param answer the message; kept when it carries no data
   * @param route in: where the first copy wanted it; out: where to send it,
   *        as a repeat may have come over a newer connection
   */
  void Answered(u64 client, u64 seq, std::shared_ptr<SaveTaskArchive> answer,
                Route *route);

  /**
   * Take the answers that repeats asked for.
   * @return the answers, each to be sent once
   */
  std::vector<Resend> TakeResends();

  /**
   * Try an answer again in the next round.
   * @param resend an answer from TakeResends that could not be sent
   */
  void PutBack(Resend resend);

 private:
  /** One request. */
  struct Entry {
    bool answered = false;
    Route route;                              ///< latest, while running
    std::shared_ptr<SaveTaskArchive> answer;  ///< null: running, or a read
    size_t bytes = 0;                         ///< size of `answer`
  };
  /** One client process. */
  struct Client {
    std::unordered_map<u64, Entry> requests;
    u64 forgotten = 0;  ///< highest number dropped from `requests`
    std::chrono::steady_clock::time_point seen;  ///< its last request
  };

  /** Drop the oldest answers until the limits hold. Caller holds mu_. */
  void Trim();
  /** Drop clients that are long gone. Caller holds mu_. */
  void DropIdleClients(std::chrono::steady_clock::time_point now);

  std::mutex mu_;
  std::unordered_map<u64, Client> clients_;
  std::deque<std::pair<u64, u64>> answered_;  ///< (client, seq), oldest first
  std::deque<u64> empty_;  ///< clients whose last kept request was dropped
  size_t answer_bytes_ = 0;
  std::vector<Resend> resends_;
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_INCLUDE_IPC_CLIENT_REQUEST_LOG_H_
