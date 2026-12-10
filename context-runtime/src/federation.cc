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
 * Federation registry (issue #270).
 *
 * A federation is a separate clio runtime that this runtime does not manage.
 * The runtime remembers each one as {id, name, addr, port}; a task whose
 * PoolQuery carries a federation id is sent to that address by IpcManagerRun2Run
 * (see SendInFederated) instead of being routed inside this cluster.
 */

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <shared_mutex>

#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/config_manager.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_runtime/pool_manager.h"

namespace clio::run {

int IpcManager::RegisterFederation(const FederationInfo &info,
                                   FederationInfo *out, std::string *err) {
  auto fail = [err](const std::string &why) {
    if (err != nullptr) *err = why;
    return 1;
  };
  if (info.name.empty()) {
    return fail("a federation needs a name (--fed-name)");
  }
  FederationInfo entry = info;
  if (entry.addr.empty()) {
    // No address: the federation is another runtime on this machine.
    entry.addr = "127.0.0.1";
  }
  if (entry.port == 0) {
    entry.port = CLIO_CONFIG_MANAGER->GetPort();
  }

  std::unique_lock<std::shared_mutex> lk(federations_mu_);
  for (const auto &kv : federations_) {
    if (kv.second.name == entry.name) {
      return fail("federation '" + entry.name + "' is already registered as id " +
                  std::to_string(kv.first) + " (use `federation edit`)");
    }
  }
  if (entry.id == kNullFederationId) {
    FederationId next = 1;
    while (federations_.count(next) != 0) ++next;
    entry.id = next;
  } else if (federations_.count(entry.id) != 0) {
    return fail("federation id " + std::to_string(entry.id) +
                " is already taken by '" + federations_[entry.id].name + "'");
  }
  federations_[entry.id] = entry;
  JournalFederationLocked(entry);
  lk.unlock();

  HLOG(kInfo, "Federation registered: id={} name={} addr={}:{}", entry.id,
       entry.name, entry.addr, entry.port);
  if (out != nullptr) *out = entry;
  return 0;
}

int IpcManager::EditFederation(const std::string &name,
                               const std::string &new_addr, u32 new_port,
                               FederationInfo *out, std::string *err) {
  std::unique_lock<std::shared_mutex> lk(federations_mu_);
  for (auto &kv : federations_) {
    FederationInfo &entry = kv.second;
    if (entry.name != name) continue;
    if (!new_addr.empty()) entry.addr = new_addr;
    if (new_port != 0) entry.port = new_port;
    JournalFederationLocked(entry);
    FederationInfo copy = entry;
    lk.unlock();
    HLOG(kInfo, "Federation edited: id={} name={} addr={}:{}", copy.id,
         copy.name, copy.addr, copy.port);
    if (out != nullptr) *out = copy;
    return 0;
  }
  if (err != nullptr) *err = "no federation named '" + name + "'";
  return 1;
}

int IpcManager::RemoveFederation(const std::string &name,
                                 FederationInfo *out, std::string *err) {
  std::unique_lock<std::shared_mutex> lk(federations_mu_);
  for (auto it = federations_.begin(); it != federations_.end(); ++it) {
    if (it->second.name != name) continue;
    const FederationInfo removed = it->second;
    federations_.erase(it);
    if (fed_journal_enabled_ && CLIO_POOL_MANAGER != nullptr) {
      CLIO_POOL_MANAGER->LogFederation(removed, /*removed=*/true);
    }
    lk.unlock();
    HLOG(kInfo, "Federation removed: id={} name={}", removed.id, removed.name);
    if (out != nullptr) *out = removed;
    return 0;
  }
  if (err != nullptr) *err = "no federation named '" + name + "'";
  return 1;
}

int IpcManager::ApplyFederation(const FederationInfo &info,
                                FederationInfo *out, std::string *err) {
  FederationInfo existing;
  if (!GetFederationByName(info.name, &existing)) {
    return RegisterFederation(info, out, err);
  }
  if (info.id != kNullFederationId && info.id != existing.id) {
    if (err != nullptr) {
      *err = "federation '" + info.name + "' is registered as id " +
             std::to_string(existing.id) + ", not " + std::to_string(info.id);
    }
    return 1;
  }
  // Same defaults as a register: no address = this machine, no port = ours.
  const std::string addr = info.addr.empty() ? "127.0.0.1" : info.addr;
  const u32 port =
      info.port != 0 ? info.port : CLIO_CONFIG_MANAGER->GetPort();
  if (addr == existing.addr && port == existing.port) {
    if (out != nullptr) *out = existing;
    return 0;  // unchanged: nothing to journal
  }
  return EditFederation(info.name, addr, port, out, err);
}

bool IpcManager::GetFederation(FederationId fed_id, FederationInfo *out) const {
  std::shared_lock<std::shared_mutex> lk(federations_mu_);
  auto it = federations_.find(fed_id);
  if (it == federations_.end()) return false;
  if (out != nullptr) *out = it->second;
  return true;
}

bool IpcManager::GetFederationByName(const std::string &name,
                                     FederationInfo *out) const {
  std::shared_lock<std::shared_mutex> lk(federations_mu_);
  for (const auto &kv : federations_) {
    if (kv.second.name == name) {
      if (out != nullptr) *out = kv.second;
      return true;
    }
  }
  return false;
}

std::vector<FederationInfo> IpcManager::ListFederations() const {
  std::vector<FederationInfo> all;
  {
    std::shared_lock<std::shared_mutex> lk(federations_mu_);
    all.reserve(federations_.size());
    for (const auto &kv : federations_) all.push_back(kv.second);
  }
  std::sort(all.begin(), all.end(),
            [](const FederationInfo &a, const FederationInfo &b) {
              return a.id < b.id;
            });
  return all;
}

void IpcManager::JournalFederationLocked(const FederationInfo &info) {
  // Recorded in the pool log, the one registry a recovering start replays.
  if (!fed_journal_enabled_ || CLIO_POOL_MANAGER == nullptr) return;
  CLIO_POOL_MANAGER->LogFederation(info);
}

size_t IpcManager::RestoreFederations() {
  auto *pool_manager = CLIO_POOL_MANAGER;
  if (pool_manager == nullptr) return 0;
  std::vector<FederationInfo> feds;
  PoolManager::ReadPoolLogFile(pool_manager->PoolLogPath(), &feds);
  {
    std::unique_lock<std::shared_mutex> lk(federations_mu_);
    for (const auto &f : feds) federations_[f.id] = f;
  }
  for (const auto &f : feds) {
    HLOG(kInfo, "Federation restored: id={} name={} addr={}:{}", f.id, f.name,
         f.addr, f.port);
  }
  return feds.size();
}

std::string IpcManager::GetFederationReturnAddr() const {
  if (const char *env = std::getenv("CLIO_FEDERATION_ADDR")) {
    if (*env != '\0') return std::string(env);
  }
  const Host *self = GetHost(GetNodeId());
  if (self != nullptr && !self->ip_address.empty() &&
      self->ip_address != "0.0.0.0") {
    return self->ip_address;
  }
  // The 0.0.0.0 wildcard listens on every interface; the hostname names one
  // the federation can resolve.
  return ctp::SystemInfo::GetHostname();
}

}  // namespace clio::run
