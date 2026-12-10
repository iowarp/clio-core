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
#include <filesystem>
#include <fstream>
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

namespace {
/** Journal record: [u8 kFedRecord][u32 id][u32 port][str name][str addr];
 *  a later record for the same id replaces the earlier one. */
constexpr uint8_t kFedRecord = 1;

void PutU32(std::ofstream &o, u32 v) {
  o.write(reinterpret_cast<const char *>(&v), sizeof(v));
}
bool GetU32(std::ifstream &i, u32 *v) {
  return static_cast<bool>(i.read(reinterpret_cast<char *>(v), sizeof(*v)));
}
void PutStr(std::ofstream &o, const std::string &v) {
  PutU32(o, static_cast<u32>(v.size()));
  o.write(v.data(), static_cast<std::streamsize>(v.size()));
}
bool GetStr(std::ifstream &i, std::string *v) {
  u32 n = 0;
  if (!GetU32(i, &n) || n > (1u << 20)) return false;  // torn or garbage
  v->resize(n);
  return n == 0 || static_cast<bool>(i.read(&(*v)[0], n));
}
void PutRecord(std::ofstream &o, const FederationInfo &f) {
  o.write(reinterpret_cast<const char *>(&kFedRecord), sizeof(kFedRecord));
  PutU32(o, f.id);
  PutU32(o, f.port);
  PutStr(o, f.name);
  PutStr(o, f.addr);
}
}  // namespace

std::string IpcManager::FederationLogPath() const {
  auto *config = CLIO_CONFIG_MANAGER;
  return config->GetConfDir() + "/wal/federations." +
         std::to_string(GetNodeId()) + "." +
         std::to_string(config->GetPort()) + ".bin";
}

void IpcManager::JournalFederationLocked(const FederationInfo &info) {
  if (!fed_journal_enabled_ || CLIO_CONFIG_MANAGER == nullptr) return;
  const std::string path = FederationLogPath();
  std::error_code ec;
  std::filesystem::create_directories(
      std::filesystem::path(path).parent_path(), ec);
  {
    std::ofstream ofs(path, std::ios::binary | std::ios::app);
    if (!ofs.is_open()) {
      HLOG(kError,
           "Federation journal {} cannot be opened; federation '{}' will be "
           "forgotten at the next restart",
           path, info.name);
      return;
    }
    PutRecord(ofs, info);
  }
  // Registrations are rare; one made just before a power loss must not
  // vanish at the next start.
  PoolManager::SyncFileAndDirectory(path);
}

size_t IpcManager::LoadFederationLog() {
  if (CLIO_CONFIG_MANAGER == nullptr) return 0;
  const std::string path = FederationLogPath();
  std::unordered_map<FederationId, FederationInfo> live;
  {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return 0;
    while (true) {
      uint8_t op = 0;
      FederationInfo f;
      if (!ifs.read(reinterpret_cast<char *>(&op), sizeof(op))) break;
      if (op != kFedRecord || !GetU32(ifs, &f.id) || !GetU32(ifs, &f.port) ||
          !GetStr(ifs, &f.name) || !GetStr(ifs, &f.addr)) {
        break;  // torn tail from a crash mid-append
      }
      live[f.id] = std::move(f);
    }
  }
  // Compact: one record per federation, synced before it replaces the log.
  const std::string tmp = path + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    for (const auto &kv : live) PutRecord(ofs, kv.second);
  }
  PoolManager::SyncFileAndDirectory(tmp);
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (!ec) PoolManager::SyncFileAndDirectory(path);
  {
    std::unique_lock<std::shared_mutex> lk(federations_mu_);
    for (auto &kv : live) federations_[kv.first] = kv.second;
  }
  for (const auto &kv : live) {
    HLOG(kInfo, "Federation restored: id={} name={} addr={}:{}", kv.first,
         kv.second.name, kv.second.addr, kv.second.port);
  }
  return live.size();
}

void IpcManager::ClearFederationLog() {
  if (CLIO_CONFIG_MANAGER == nullptr) return;
  std::error_code ec;
  std::filesystem::remove(FederationLogPath(), ec);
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
