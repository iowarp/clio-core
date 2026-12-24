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
 * Lists what the core of this node holds, copies for other nodes included,
 * with checksums: to compare the stores of a cluster from outside (#1606).
 *
 *   blob <tag> <name> <bytes> <checksum>
 *   key <tag> <key> <bytes> <checksum>
 *   end <number of lines before>
 *
 * Without the last line the list is not whole. Blobs come from the core's
 * table of blobs. Usage: cte_list_store [core pool major id]
 */

#include <clio_cte/core/core_client.h>
#include <clio_runtime/clio_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
using clio::cte::core::TagId;
using clio::run::PoolQuery;
using clio::run::u32;
using clio::run::u64;

/** Continue a checksum (FNV-1a) over bytes. */
u64 Sum(u64 h, const char *p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    h = (h ^ static_cast<unsigned char>(p[i])) * 0x100000001B3ULL;
  }
  return h;
}
constexpr u64 kSumStart = 0xCBF29CE484222325ULL;

/** Print one line. */
void Print(const char *what, const TagId &tag, const std::string &name,
           u64 size, u64 sum) {
  std::printf("%s %u.%u %s %llu %llx\n", what, tag.major_, tag.minor_,
              name.c_str(), static_cast<unsigned long long>(size),
              static_cast<unsigned long long>(sum));
}

/** Print a blob. @return false when it can't be read */
bool PrintBlob(clio::cte::core::Client &core, const TagId &tag,
               const std::string &name, u64 size) {
  constexpr u64 kChunk = 1 << 20;
  auto *ipc = CLIO_IPC;
  u64 sum = kSumStart;
  for (u64 off = 0; off < size; off += kChunk) {
    const u64 len = std::min(kChunk, size - off);
    auto buf = ipc->AllocateBuffer(len);
    if (buf.IsNull()) return false;
    auto get = core.AsyncGetBlob(tag, name, off, len, 0u,
                                 buf.shm_.template Cast<void>(),
                                 PoolQuery::Local());
    get.Wait();
    const bool ok = get->GetReturnCode() == 0;
    if (ok) sum = Sum(sum, buf.ptr_, len);
    ipc->FreeBuffer(buf);
    if (!ok) return false;
  }
  Print("blob", tag, name, size, sum);
  return true;
}

/** Print all blobs. @return their number, or -1 */
long PrintBlobs(clio::cte::core::Client &core) {
  auto list = core.AsyncListBlobStats(0, 1, PoolQuery::Local());
  list.Wait();
  if (list->GetReturnCode() != 0) return -1;
  for (size_t i = 0; i < list->tag_ids_.size(); ++i) {
    const u64 id = list->tag_ids_[i];
    const TagId tag(static_cast<u32>(id >> 32), static_cast<u32>(id));
    const std::string name = list->blob_names_[i];
    if (!PrintBlob(core, tag, name, list->sizes_[i])) {
      std::fprintf(stderr, "cannot read %u.%u %s\n", tag.major_, tag.minor_,
                   name.c_str());
      return -1;
    }
  }
  return static_cast<long>(list->tag_ids_.size());
}

/** Print the keys of all tags. @return their number, or -1 */
long PrintKeys(clio::cte::core::Client &core) {
  auto tags = core.AsyncListTags(clio::cte::core::kTagListBlobParts,
                                 PoolQuery::Local());
  tags.Wait();
  if (tags->GetReturnCode() != 0 || tags->found_ == 0) return -1;
  const std::string ids = tags->value_.str();
  long count = 0;
  for (size_t at = 0; at + sizeof(u64) <= ids.size(); at += sizeof(u64)) {
    u64 id = 0;
    std::memcpy(&id, ids.data() + at, sizeof(id));
    const TagId tag(static_cast<u32>(id >> 32), static_cast<u32>(id));
    auto keys = core.AsyncTagListXattr(tag, std::string(), 0,
                                       PoolQuery::Local());
    keys.Wait();
    if (keys->GetReturnCode() != 0) return -1;
    for (const std::string &key : keys->keys_) {
      auto get = core.AsyncTagGetXattr(tag, key, PoolQuery::Local());
      get.Wait();
      if (get->GetReturnCode() != 0) return -1;
      if (get->found_ == 0) continue;
      const std::string value = get->value_.str();
      Print("key", tag, key, value.size(),
            Sum(kSumStart, value.data(), value.size()));
      ++count;
    }
  }
  return count;
}
}  // namespace

int main(int argc, char **argv) {
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    std::fprintf(stderr, "no runtime on this node\n");
    return 1;
  }
  const u32 major = argc > 1 ? static_cast<u32>(std::atoi(argv[1])) : 512;
  clio::cte::core::Client core(clio::run::PoolId(major, 0));
  const long blobs = PrintBlobs(core);
  const long keys = blobs < 0 ? -1 : PrintKeys(core);
  if (keys >= 0) std::printf("end %ld\n", blobs + keys);
  std::fflush(stdout);
  clio::run::CLIO_RUNTIME_FINALIZE();
  return keys >= 0 ? 0 : 1;
}
