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

#ifndef CLIO_CTE_CORE_SHARED_CLIENT_H_
#define CLIO_CTE_CORE_SHARED_CLIENT_H_

#include <clio_cte/core/core_client.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace clio::cte::core {

/**
 * A core client that every worker of a container uses at once.
 *
 * `if (!client_) client_ = make_unique<...>()` let two workers that both found
 * no client each make one: the second assignment freed the client the first
 * was still using, and its task went to whatever pool id the freed memory
 * held. After a restart several tasks need the client at the same moment.
 *
 * Create should call Set(). Ensure() covers a task of this node that gets to
 * the container before that; tasks from peers and clients are held until the
 * pool's Create has finished.
 * A client, once handed out, lives as long as this object.
 */
class SharedClient {
 public:
  /**
   * The client, made for `pool` if there is none yet. Once there is one this
   * is a single atomic load.
   * @param pool pool a newly made client talks to; unused if one exists
   * @return the client, never null
   */
  Client *Ensure(const clio::run::PoolId &pool) {
    Client *c = cur_.load(std::memory_order_acquire);
    if (c != nullptr) return c;
    std::lock_guard<std::mutex> g(mu_);
    c = cur_.load(std::memory_order_relaxed);
    if (c != nullptr) return c;
    TestDelay();
    return MakeLocked(pool);
  }

  /**
   * Make the client talk to `pool`. One made earlier for another pool stays
   * allocated: a task may be using it.
   * @param pool the pool
   * @return the client, never null
   */
  Client *Set(const clio::run::PoolId &pool) {
    std::lock_guard<std::mutex> g(mu_);
    Client *c = cur_.load(std::memory_order_relaxed);
    return c != nullptr && c->pool_id_ == pool ? c : MakeLocked(pool);
  }

  /** @return the client, or null before the first Set() or Ensure() */
  Client *get() const { return cur_.load(std::memory_order_acquire); }
  Client *operator->() const { return get(); }
  explicit operator bool() const { return get() != nullptr; }

  /** @return an owning handle to the client (null before there is one), for
   *          a holder that may outlive this object */
  std::shared_ptr<Client> Share() const {
    std::lock_guard<std::mutex> g(mu_);
    return made_.empty() ? nullptr : made_.back();
  }

 private:
  /** Make and publish a client. Caller holds mu_. */
  Client *MakeLocked(const clio::run::PoolId &pool) {
    made_.push_back(std::make_shared<Client>(pool));
    cur_.store(made_.back().get(), std::memory_order_release);
    return made_.back().get();
  }

  /** Widen the first-use window (tests only: CLIO_TEST_FIRST_CLIENT_DELAY_MS,
   *  unset in any deployment). Reached at most once per client. */
  static void TestDelay() {
    const char *e = std::getenv("CLIO_TEST_FIRST_CLIENT_DELAY_MS");
    if (e != nullptr) {
      std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(e)));
    }
  }

  std::atomic<Client *> cur_{nullptr};
  mutable std::mutex mu_;
  std::vector<std::shared_ptr<Client>> made_;  ///< last one is cur_
};

}  // namespace clio::cte::core

#endif  // CLIO_CTE_CORE_SHARED_CLIENT_H_
