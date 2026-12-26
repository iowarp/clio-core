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
 * One write, truncate or delete of one blob, at this node's container of one
 * pool: lets a test change a blob below the caches, where it decides which
 * node and which layer the change reaches. Prints "rc=<return code>".
 *
 * cte_blob_op <pool M.m> <tag M.m> <blob> put <bytes> <fill byte>
 * cte_blob_op <pool M.m> <tag M.m> <blob> replace <bytes> <fill byte>
 *     the bytes become the whole blob, also if it was longer
 * cte_blob_op <pool M.m> <tag M.m> <blob> size
 *     prints "size=<bytes>"
 * cte_blob_op <pool M.m> <tag M.m> <blob> puts <bytes> <fill byte> <ms>
 *     puts until <ms> are over, four at any time; also prints how many
 *     finished and how long the slowest one took
 * cte_blob_op <pool M.m> <tag M.m> <blob> get <bytes> <offset>
 *     prints them as "data=<hex>"
 * cte_blob_op <pool M.m> <tag M.m> <blob> truncate <bytes>
 * cte_blob_op <pool M.m> <tag M.m> <blob> delete
 * cte_blob_op <pool M.m> <tag M.m> <key> getxattr
 *     prints the value of that key of the tag as "data=<hex>"
 * cte_blob_op <pool M.m> <tag M.m> <key> setxattr <hex>
 */

#include <clio_cte/core/core_client.h>
#include <clio_runtime/clio_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <string>
#include <thread>
#include <utility>

namespace {
using Clock = std::chrono::steady_clock;

/**
 * Keep four overlapping puts of one blob running, so that at no moment none
 * is, then wait for them.
 * @param client client of the pool
 * @param tag tag of the blob
 * @param blob blob name
 * @param buf what each writes at offset 0
 * @param size bytes of it
 * @param ms how long to go on
 * @return the first return code that is not 0, or 0
 */
int PutsFor(clio::cte::core::Client &client, clio::cte::core::TagId tag,
            const std::string &blob, const ctp::ipc::FullPtr<char> &buf,
            clio::run::u64 size, int ms) {
  constexpr size_t kAtOnce = 4;
  const auto put = [&] {
    return client.AsyncPutBlob(tag, blob, 0, size,
                               buf.shm_.template Cast<void>(), -1.0f,
                               clio::cte::core::Context(), 0u,
                               clio::run::PoolQuery::Local());
  };
  const auto end = Clock::now() + std::chrono::milliseconds(ms);
  std::deque<std::pair<Clock::time_point, decltype(put())>> running;
  int rc = 0, finished = 0;
  double slowest_ms = 0;
  do {
    while (running.size() < kAtOnce && Clock::now() < end) {
      running.emplace_back(Clock::now(), put());
    }
    if (running.empty()) break;
    auto &first = running.front();
    first.second.Wait();
    slowest_ms = std::max(slowest_ms,
                          std::chrono::duration<double, std::milli>(
                              Clock::now() - first.first).count());
    const int r = static_cast<int>(first.second->GetReturnCode());
    if (rc == 0) rc = r;
    ++finished;
    running.pop_front();
  } while (true);
  std::cout << "finished=" << finished << " slowest_ms=" << slowest_ms
            << std::endl;
  return rc;
}

/**
 * Print a range of a blob as hex.
 * @param client client of the pool
 * @param tag tag of the blob
 * @param blob blob name
 * @param off first byte
 * @param size bytes
 * @return the return code of the read
 */
int Get(clio::cte::core::Client &client, clio::cte::core::TagId tag,
        const std::string &blob, clio::run::u64 off, clio::run::u64 size) {
  auto buf = CLIO_IPC->AllocateBuffer(size);
  if (buf.IsNull()) return -1;
  std::memset(buf.ptr_, 0, size);
  auto t = client.AsyncGetBlob(tag, blob, off, size, 0u,
                               buf.shm_.template Cast<void>(),
                               clio::run::PoolQuery::Local());
  t.Wait();
  const int rc = static_cast<int>(t->GetReturnCode());
  std::printf("data=");
  for (clio::run::u64 i = 0; i < size; ++i) {
    std::printf("%02x", static_cast<unsigned char>(buf.ptr_[i]));
  }
  std::printf("\n");
  std::fflush(stdout);
  CLIO_IPC->FreeBuffer(buf);
  return rc;
}

/**
 * Read or set one key of a tag's xattr section.
 * @param client client of the pool
 * @param tag the tag
 * @param key the key
 * @param hex the new value in hex, or null to read
 * @return the return code; 1 if the key to read is not there
 */
int Xattr(clio::cte::core::Client &client, clio::cte::core::TagId tag,
          const std::string &key, const char *hex) {
  const auto here = clio::run::PoolQuery::Local();
  if (hex != nullptr) {
    std::string value;
    for (size_t i = 0; hex[i] != '\0' && hex[i + 1] != '\0'; i += 2) {
      value += static_cast<char>(
          std::stoi(std::string(hex + i, 2), nullptr, 16));
    }
    auto t = client.AsyncTagSetXattr(tag, key, value, 0, here);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  }
  auto t = client.AsyncTagGetXattr(tag, key, here);
  t.Wait();
  const int rc = static_cast<int>(t->GetReturnCode());
  if (rc != 0 || !t->found_) return rc != 0 ? rc : 1;
  std::printf("data=");
  for (const char c : t->value_.str()) {
    std::printf("%02x", static_cast<unsigned char>(c));
  }
  std::printf("\n");
  std::fflush(stdout);
  return 0;
}

/**
 * Run the operation.
 * @param argc main's
 * @param argv main's
 * @return its return code, or -1 on bad arguments
 */
int RunOp(int argc, char **argv) {
  unsigned pmaj = 0, pmin = 0;
  clio::cte::core::TagId tag;
  if (std::sscanf(argv[1], "%u.%u", &pmaj, &pmin) != 2 ||
      std::sscanf(argv[2], "%u.%u", &tag.major_, &tag.minor_) != 2) {
    return -1;
  }
  clio::cte::core::Client client(clio::run::PoolId(pmaj, pmin));
  const std::string blob = argv[3], op = argv[4];
  const auto here = clio::run::PoolQuery::Local();
  if (op == "delete") {
    auto t = client.AsyncDelBlob(tag, blob, here);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  }
  if (op == "size") {
    auto t = client.AsyncGetBlobSize(tag, blob, here);
    t.Wait();
    std::cout << "size=" << t->size_ << std::endl;
    return static_cast<int>(t->GetReturnCode());
  }
  if (op == "getxattr") return Xattr(client, tag, blob, nullptr);
  if (argc < 6) return -1;
  if (op == "setxattr") return Xattr(client, tag, blob, argv[5]);
  const clio::run::u64 size = std::stoull(argv[5]);
  if (op == "truncate") {
    auto t = client.AsyncTruncateBlob(tag, blob, size, here);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  }
  if (argc < 7) return -1;
  if (op == "get") return Get(client, tag, blob, std::stoull(argv[6]), size);
  const bool replace = op == "replace";
  if (op != "put" && !replace && (op != "puts" || argc < 8)) return -1;
  auto buf = CLIO_IPC->AllocateBuffer(size);
  if (buf.IsNull()) return -1;
  std::memset(buf.ptr_, std::stoi(argv[6]), size);
  if (op == "puts") {
    const int rc = PutsFor(client, tag, blob, buf, size, std::stoi(argv[7]));
    CLIO_IPC->FreeBuffer(buf);
    return rc;
  }
  auto t = client.AsyncPutBlob(tag, blob, 0, size,
                               buf.shm_.template Cast<void>(), -1.0f,
                               clio::cte::core::Context(),
                               replace ? clio::cte::core::kCtePutReplace : 0u,
                               here);
  t.Wait();
  const int rc = static_cast<int>(t->GetReturnCode());
  CLIO_IPC->FreeBuffer(buf);
  return rc;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " <pool> <tag> <blob> "
                 "put|replace|puts|get|size|truncate|delete|getxattr|setxattr "
                 "[args]\n";
    return 2;
  }
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) return 3;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const int rc = RunOp(argc, argv);
  std::cout << "rc=" << rc << std::endl;
  CLIO_RUNTIME_MANAGER->ClientFinalize();
  return rc < 0 ? 2 : 0;
}
