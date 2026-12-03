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

#include <clio_cte/hash_fs/fs_lease_holder.h>

#include <random>
#include <utility>

namespace clio::cte::hash_fs {

namespace {
/**
 * A random, non-zero daemon id.
 * @return the id
 */
clio::run::u64 RandomDaemonId() {
  std::random_device rd;
  const clio::run::u64 v = (static_cast<clio::run::u64>(rd()) << 32) ^ rd();
  return v != 0 ? v : 1;
}
}  // namespace

LeaseHolder::LeaseHolder(const Client &client, RevokeFn fn,
                         clio::run::u64 daemon_id)
    : client_(client), fn_(std::move(fn)),
      id_(daemon_id != 0 ? daemon_id : RandomDaemonId()) {}

LeaseHolder::~LeaseHolder() { Stop(); }

void LeaseHolder::Start(clio::run::u32 poll_ms) {
  std::lock_guard<std::mutex> g(mu_);
  if (run_.load()) return;
  poll_ms_ = poll_ms;
  run_.store(true);
  thread_ = std::thread([this] { PollLoop(); });
}

void LeaseHolder::Stop() {
  std::lock_guard<std::mutex> g(mu_);
  if (!run_.exchange(false)) return;
  if (thread_.joinable()) thread_.join();
  auto f = client_.AsyncLease(id_, kLeaseReleaseAll, kLeaseAttr, 0, {});
  f.Wait();
}

clio::run::u32 LeaseHolder::Lease(clio::run::u32 kind,
                                  const std::vector<clio::run::u64> &ids,
                                  clio::run::u32 ms) {
  auto f = client_.AsyncLease(id_, kLeaseGrant, kind, ms, ids);
  f.Wait();
  if (f->GetReturnCode() != 0) return 0;
  return f->granted_ms_;
}

clio::run::u32 LeaseHolder::LeaseName(clio::run::u64 dir,
                                      const std::string &name,
                                      clio::run::u32 ms) {
  auto f = client_.AsyncLeaseName(id_, kLeaseGrant, ms, dir, name);
  f.Wait();
  if (f->GetReturnCode() != 0) return 0;
  return f->granted_ms_;
}

void LeaseHolder::Release(clio::run::u32 kind,
                          const std::vector<clio::run::u64> &ids) {
  auto f = client_.AsyncLease(id_, kLeaseRelease, kind, 0, ids);
  f.Wait();
}

void LeaseHolder::PollLoop() {
  clio::run::u64 acked = 0;
  std::vector<LeaseRevoke> revs;
  while (run_.load(std::memory_order_acquire)) {
    auto f = client_.AsyncLeasePoll(id_, acked, poll_ms_);
    f.Wait();
    if (f->GetReturnCode() != 0 || !DecodeRevokes(f->batch_.str(), &revs)) {
      continue;
    }
    if (revs.empty()) continue;
    // Count first: a lookup that raced with this revoke sees it moved.
    revokes_.fetch_add(revs.size(), std::memory_order_acq_rel);
    if (fn_) fn_(revs);
    for (const LeaseRevoke &r : revs) acked = std::max(acked, r.seq_);
  }
  // Ack what was applied, without waiting for more.
  if (acked != 0) {
    auto f = client_.AsyncLeasePoll(id_, acked, 0);
    f.Wait();
  }
}

}  // namespace clio::cte::hash_fs
