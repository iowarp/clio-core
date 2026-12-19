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
 * cte_blob_op <pool M.m> <tag M.m> <blob> truncate <bytes>
 * cte_blob_op <pool M.m> <tag M.m> <blob> delete
 */

#include <clio_cte/core/core_client.h>
#include <clio_runtime/clio_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

namespace {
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
  if (argc < 6) return -1;
  const clio::run::u64 size = std::stoull(argv[5]);
  if (op == "truncate") {
    auto t = client.AsyncTruncateBlob(tag, blob, size, here);
    t.Wait();
    return static_cast<int>(t->GetReturnCode());
  }
  if (op != "put" || argc < 7) return -1;
  auto buf = CLIO_IPC->AllocateBuffer(size);
  if (buf.IsNull()) return -1;
  std::memset(buf.ptr_, std::stoi(argv[6]), size);
  auto t = client.AsyncPutBlob(tag, blob, 0, size,
                               buf.shm_.template Cast<void>(), -1.0f,
                               clio::cte::core::Context(), 0u, here);
  t.Wait();
  const int rc = static_cast<int>(t->GetReturnCode());
  CLIO_IPC->FreeBuffer(buf);
  return rc;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " <pool> <tag> <blob> put|truncate|delete [bytes [fill]]\n";
    return 2;
  }
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) return 3;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const int rc = RunOp(argc, argv);
  std::cout << "rc=" << rc << std::endl;
  CLIO_RUNTIME_MANAGER->ClientFinalize();
  return rc < 0 ? 2 : 0;
}
