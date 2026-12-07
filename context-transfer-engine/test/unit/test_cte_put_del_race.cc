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
 * #1446: a PutBlob that resolved its blob before a DelBlob removed it must
 * not write into the removed entry. CLIO_TEST_PUT_RESOLVE_DELAY_US holds every
 * put between resolving the blob and taking its write token, so a delete can
 * run inside that window deterministically. Without the re-resolve under the
 * token, the put returns 0 and its bytes are found nowhere.
 */

#include <clio_runtime/clio_runtime.h>
#include <clio_cte/core/core_client.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include "simple_test.h"

namespace fs = std::filesystem;
using clio::cte::core::TagId;

namespace {

/** Microseconds each put waits between resolving its blob and locking it. */
constexpr const char *kDelayUs = "300000";

std::string DataDir() {
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  return (d && *d) ? d : ".";
}

/** One embedded runtime with a RAM core, every put delayed (see above). */
class RaceFixture {
 public:
  RaceFixture() {
    conf_ = DataDir() + "/put_del_race_config.yaml";
    restart_log_ = DataDir() + "/put_del_race_restart.bin";
    std::ofstream f(conf_);
    f << R"(
runtime:
  num_threads: 4
  queue_depth: 1024
compose:
  - mod_name: clio_cte_core
    pool_name: clio_cte
    pool_query: local
    pool_id: 512.0
    targets:
      neighborhood: 1
    storage:
      - path: "ram::put_del_race_dram"
        bdev_type: "ram"
        capacity_limit: "64MB"
        score: 1.0
    dpe:
      dpe_type: "max_bw"
)";
    f.close();
    ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf_.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_RESTART_LOG", restart_log_.c_str(), 1);
    ctp::SystemInfo::Setenv("CLIO_TEST_PUT_RESOLVE_DELAY_US", kDelayUs, 1);
    REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    REQUIRE(clio::cte::core::CLIO_CTE_CLIENT_INIT());
  }
  ~RaceFixture() {
    std::error_code ec;
    fs::remove(conf_, ec);
    fs::remove(restart_log_, ec);
  }

 private:
  std::string conf_;
  std::string restart_log_;
};

TagId MakeTag(const std::string &name) {
  auto t = CLIO_CTE_CLIENT->AsyncGetOrCreateTag(name);
  t.Wait();
  REQUIRE(t->GetReturnCode() == 0);
  return t->tag_id_;
}

}  // namespace

TEST_CASE("PutBlob racing DelBlob: the put is not lost (#1446)",
          "[cte][race][1446]") {
  RaceFixture fx;
  auto *cte = CLIO_CTE_CLIENT;
  const TagId tag = MakeTag("put_del_race");
  const std::string old_bytes(4096, 'o');
  auto p0 = cte->AsyncPutBlob(tag, "b", 0, old_bytes.size(), old_bytes.data(),
                              -1.0f);
  p0.Wait();
  REQUIRE(p0->GetReturnCode() == 0);
  // The put resolves "b" (it exists) and then waits; the delete runs and
  // completes inside that wait.
  const std::string new_bytes(4096, 'n');
  auto p1 = cte->AsyncPutBlob(tag, "b", 0, new_bytes.size(), new_bytes.data(),
                              -1.0f);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  auto d = cte->AsyncDelBlob(tag, "b");
  d.Wait();
  REQUIRE(d->GetReturnCode() == 0);
  p1.Wait();
  REQUIRE(p1->GetReturnCode() == 0);
  // The put is ordered after the delete: its bytes are the blob.
  std::string out(new_bytes.size(), '\0');
  auto g = cte->AsyncGetBlob(tag, "b", 0, out.size(), 0u, out.data());
  g.Wait();
  INFO("get rc " << g->GetReturnCode());
  REQUIRE(g->GetReturnCode() == 0);
  REQUIRE(out == new_bytes);
}

SIMPLE_TEST_MAIN()
