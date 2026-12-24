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
 * open(O_TRUNC) and close of hash_fs files, sent by this process to the local
 * runtime rather than through a FUSE mount: the mount truncates again after
 * its open, which hides an open that did not truncate (#1683). One thread per
 * file. Prints "rc=<return code> <path>" for each.
 *
 * hfs_open_trunc <pool M.m> <path>...
 *
 * <path> is relative to the volume root ("/dir/file"), as the daemon names it.
 */

#include <clio_cte/hash_fs/hash_fs_client.h>
#include <clio_runtime/clio_runtime.h>
#include <fcntl.h>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

/**
 * Open one file with O_TRUNC and close it.
 * @param pool the hash_fs pool
 * @param path the file
 * @return the open's return code (ENOENT if there is no such file)
 */
int OpenTrunc(const clio::run::PoolId &pool, const std::string &path) {
  clio::cte::hash_fs::Client fs(pool);
  auto t = fs.AsyncOpen(path, O_RDWR | O_TRUNC, 0644);
  t.Wait();
  const int rc = static_cast<int>(t->GetReturnCode());
  if (rc != 0) return rc;
  if (t->handle_ == 0) return ENOENT;
  auto c = fs.AsyncClose(t->handle_);
  c.Wait();
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  unsigned pmaj = 0, pmin = 0;
  if (argc < 3 || std::sscanf(argv[1], "%u.%u", &pmaj, &pmin) != 2) {
    std::cerr << "usage: " << argv[0] << " <pool> <path>...\n";
    return 2;
  }
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) return 3;
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  const std::vector<std::string> paths(argv + 2, argv + argc);
  std::vector<int> rcs(paths.size(), -1);
  std::vector<std::thread> threads;
  for (size_t i = 0; i < paths.size(); ++i) {
    threads.emplace_back([&, i] {
      rcs[i] = OpenTrunc(clio::run::PoolId(pmaj, pmin), paths[i]);
    });
  }
  for (std::thread &t : threads) t.join();
  for (size_t i = 0; i < paths.size(); ++i) {
    std::cout << "rc=" << rcs[i] << " " << paths[i] << std::endl;
  }
  CLIO_RUNTIME_MANAGER->ClientFinalize();
  return 0;
}
