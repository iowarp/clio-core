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
 * Tasks whose pool is not on this node (#1758). The worker's retry queue lost
 * a subtask at its first retry, so whoever waited for it waited forever: a
 * read of a blob on a device that is no longer configured, for example. One
 * case for each way into the queue, and what a reader is told.
 */

#include <clio_cte/core/core_client.h>
#include <clio_cte/replication/replication_client.h>
#include <clio_ctp/introspect/system_info.h>
#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/ipc/ipc_run2run.h>
#include <clio_runtime/pool_manager.h>
#include <clio_runtime/work_orchestrator.h>
#include <clio_runtime/worker.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "simple_test.h"

namespace cte = clio::cte::core;
namespace repl = clio::cte::replication;
using clio::run::PoolId;
using clio::run::PoolQuery;
using clio::run::bdev::BdevType;

namespace {

constexpr int kWaitMs = 6000;  // missing_pool_wait_ms in these tests
constexpr int kBlobs = 16;
constexpr size_t kBlobSize = 64 * 1024;
constexpr clio::run::u64 kDeviceSize = 64ull << 20;
constexpr clio::run::u32 kNotFoundRc = 1;
constexpr clio::run::u32 kMissingRc =
    static_cast<clio::run::u32>(clio::run::kUnknownPoolRc);

/** @return the directory for the config and the device files */
std::string DataDir() {
  const char *d = clio::run::env::GetCompat("TEST_DATA_DIR");
  return (d != nullptr && *d != '\0') ? d : ".";
}

/** Start the runtime without any CTE pool, once. */
void StartRuntime() {
  static bool done = false;
  if (done) return;
  done = true;
  const std::string conf = DataDir() + "/missing_pool.yaml";
  std::ofstream(conf) << "runtime:\n  num_threads: 4\n"
                         "  missing_pool_wait_ms: "
                      << kWaitMs << "\n";
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", conf.c_str(), 1);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true));
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

/** Wait for a future without risking a hang. @return whether it completed */
template <typename FutureT>
bool DoneWithin(FutureT &fut, int seconds) {
  // By the clock: a sleep of 10 ms can take several times as long (macOS CI).
  const auto end =
      std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  while (std::chrono::steady_clock::now() < end) {
    if (fut.IsComplete()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return fut.IsComplete();
}

/** Create a core without storage. @param id its pool */
void CreateCore(const PoolId &id) {
  cte::Client core(id);
  auto create = core.AsyncCreate(PoolQuery::Local(),
                                 "missing_core_" + std::to_string(id.major_),
                                 id, cte::CreateParams());
  REQUIRE(DoneWithin(create, 60));
  REQUIRE(create->GetReturnCode() == 0);
}

/**
 * Create a replication pool.
 * @param id its pool
 * @param next the core below it, which need not exist
 * @param replicas extra copies on this node
 */
void CreateReplication(const PoolId &id, const PoolId &next, int replicas) {
  repl::Client client(id, next);
  repl::ReplicationConfig params;
  params.next_pool_id_ = next;
  params.num_replicas_ = replicas;
  params.replicate_period_ms_ = 0;  // the put itself writes the replica
  auto create = client.AsyncCreateReplication(
      PoolQuery::Local(), "missing_repl_" + std::to_string(id.major_), id,
      params);
  REQUIRE(DoneWithin(create, 60));
  REQUIRE(create->GetReturnCode() == 0);
}

/** Give a core a device. @param core the core @param dev the device's pool
 *  @param type RAM or file @param level its persistence level */
void AddDevice(const PoolId &core, const PoolId &dev, BdevType type,
               int level) {
  const std::string name =
      type == BdevType::kFile
          ? DataDir() + "/missing_pool_" + std::to_string(dev.major_) + ".dat"
          : "ram::missing_pool_" + std::to_string(dev.major_);
  if (type == BdevType::kFile) std::filesystem::remove(name);
  cte::Client client(core);
  auto reg = client.AsyncRegisterTarget(name, type, kDeviceSize,
                                        PoolQuery::Local(), dev,
                                        PoolQuery::Local(), 0, 1ull << 30,
                                        level);
  REQUIRE(DoneWithin(reg, 60));
  REQUIRE(reg->GetReturnCode() == 0);
}

/** Take a pool away. @param id the pool */
void DestroyPool(const PoolId &id) {
  auto destroy = CLIO_ADMIN->AsyncDestroyPool(PoolQuery::Local(), id);
  REQUIRE(DoneWithin(destroy, 60));
  REQUIRE(destroy->GetReturnCode() == 0);
}

/** @return the bytes of blob i */
std::string Bytes(int i) {
  return std::string(kBlobSize, static_cast<char>('a' + i));
}

/** Write kBlobs blobs. @param pool where to @return their tag */
cte::TagId PutAll(const PoolId &pool) {
  cte::Client client(pool);
  auto tag = client.AsyncGetOrCreateTag("missing_pool_tag");
  REQUIRE(DoneWithin(tag, 30));
  REQUIRE(tag->GetReturnCode() == 0);
  for (int i = 0; i < kBlobs; ++i) {
    const std::string bytes = Bytes(i);
    auto put = client.AsyncPutBlob(tag->tag_id_, "b" + std::to_string(i), 0,
                                   kBlobSize, bytes.data());
    REQUIRE(DoneWithin(put, 30));
    REQUIRE(put->GetReturnCode() == 0);
  }
  return tag->tag_id_;
}

/**
 * Put a task into a worker's retry queue, as routing does.
 * @param task the task, with no parent
 * @param result why it could not be routed
 * @return its future
 */
template <typename TaskT>
clio::run::Future<TaskT> Park(const clio::run::shared_ptr<TaskT> &task,
                              clio::run::RouteResult result) {
  auto base = task.template Cast<clio::run::Task>();
  clio::run::Future<clio::run::Task> future(base->pool_id_, base->method_,
                                            base);
  future.GetFutureShm()->origin_ = clio::run::ClientOrigin::kClientShm;
  base->BeginRunContext();
  auto *orch = CLIO_WORK_ORCHESTRATOR;
  auto *ipc = CLIO_IPC;
  ipc->RetryOrFail(orch->GetWorker(0), future, result);
  return future.template Cast<TaskT>();
}

}  // namespace

TEST_CASE("RetryQueue - a subtask waits for a pool that comes later",
          "[runtime][missing_pool]") {
  StartRuntime();
  const PoolId core(700, 0), top(701, 0);
  CreateReplication(top, core, 0);
  cte::Client client(top);
  std::string buf(kBlobSize, 0);
  // Replication asks the core for the blob's size: a subtask of a worker.
  auto get = client.AsyncGetBlob(cte::TagId(9, 9), std::string("late"), 0,
                                 kBlobSize, 0, buf.data(),
                                 PoolQuery::Local());
  REQUIRE_FALSE(DoneWithin(get, 1));
  CreateCore(core);
  REQUIRE(DoneWithin(get, 30));
  REQUIRE(get->GetReturnCode() == kNotFoundRc);  // the core's own answer
}

TEST_CASE("RetryQueue - a pool that never comes is an error, not a hang",
          "[runtime][missing_pool]") {
  StartRuntime();
  const PoolId top(703, 0);
  CreateReplication(top, PoolId(702, 0), 0);
  cte::Client client(top);
  std::vector<std::string> bufs(kBlobs, std::string(kBlobSize, 0));
  std::vector<clio::run::Future<cte::GetBlobTask>> gets;
  for (int i = 0; i < kBlobs; ++i) {
    gets.push_back(client.AsyncGetBlob(cte::TagId(9, 9), std::string("never"),
                                       0, kBlobSize, 0, bufs[i].data(),
                                       PoolQuery::Local()));
  }
  REQUIRE_FALSE(DoneWithin(gets[0], 1));
  for (auto &g : gets) {
    REQUIRE(DoneWithin(g, 20));  // well below the default wait of 30 s
    REQUIRE(g->GetReturnCode() == kMissingRc);
  }
  // The wait belongs to the pool: later tasks do not wait again.
  const auto t0 = std::chrono::steady_clock::now();
  auto again = client.AsyncGetBlob(cte::TagId(9, 9), std::string("never"), 0,
                                   kBlobSize, 0, bufs[0].data(),
                                   PoolQuery::Local());
  REQUIRE(DoneWithin(again, 30));
  REQUIRE(again->GetReturnCode() == kMissingRc);
  REQUIRE(std::chrono::steady_clock::now() - t0 <
          std::chrono::milliseconds(kWaitMs / 2));
}

TEST_CASE("RetryQueue - plugged and periodic tasks", "[runtime][missing_pool]") {
  StartRuntime();
  auto *ipc = CLIO_CPU_IPC;
  // Plugged container: nothing sets it today, so the task is put in directly.
  const PoolId core(704, 0);
  CreateCore(core);
  auto plugged = Park(
      ipc->NewTask<cte::GetBlobSizeTask>(clio::run::CreateTaskId(), core,
                                         PoolQuery::Local(), cte::TagId(9, 9),
                                         "none"),
      clio::run::RouteResult::Retry);
  REQUIRE(DoneWithin(plugged, 30));
  REQUIRE(plugged->GetReturnCode() != kMissingRc);  // it ran

  // A periodic task of a pool that is not here ends too.
  auto task = ipc->NewTask<cte::GetBlobSizeTask>(
      clio::run::CreateTaskId(), PoolId(705, 0), PoolQuery::Local(),
      cte::TagId(9, 9), "none");
  task->SetPeriod(10, clio::run::kMilli);
  task->SetFlags(TASK_PERIODIC);
  auto periodic = Park(task, clio::run::RouteResult::Dne);
  REQUIRE(DoneWithin(periodic, 30));
  REQUIRE(periodic->GetReturnCode() == kMissingRc);
}

TEST_CASE("Core - a blob on a missing device is an error, not absent",
          "[cte][missing_pool]") {
  StartRuntime();
  const PoolId core(710, 0), dev(711, 0);
  CreateCore(core);
  AddDevice(core, dev, BdevType::kFile, -1);
  const cte::TagId tag = PutAll(core);
  DestroyPool(dev);
  cte::Client client(core);
  std::string buf(kBlobSize, 0);
  for (int i = 0; i < kBlobs; ++i) {
    auto get = client.AsyncGetBlob(tag, "b" + std::to_string(i), 0, kBlobSize,
                                   0, buf.data());
    REQUIRE(DoneWithin(get, 30));
    REQUIRE(get->GetReturnCode() == cte::kGetBlobIoErrorRc);
  }
  auto absent = client.AsyncGetBlob(tag, std::string("absent"), 0, kBlobSize,
                                    0, buf.data());
  REQUIRE(DoneWithin(absent, 30));
  REQUIRE(absent->GetReturnCode() == kNotFoundRc);
  // An overwrite and a delete come back as well.
  const std::string bytes = Bytes(1);
  auto put = client.AsyncPutBlob(tag, "b0", 0, kBlobSize, bytes.data());
  REQUIRE(DoneWithin(put, 60));
  REQUIRE(put->GetReturnCode() != 0);
  auto del = client.AsyncDelBlob(tag, "b1");
  REQUIRE(DoneWithin(del, 60));
}

TEST_CASE("Replication - reads the second copy if a device is missing",
          "[cte][replication][missing_pool]") {
  StartRuntime();
  const PoolId core(720, 0), ram(721, 0), file(722, 0), top(723, 0);
  CreateCore(core);
  AddDevice(core, ram, BdevType::kRam, -1);
  AddDevice(core, file, BdevType::kFile, 1);
  CreateReplication(top, core, 1);
  const cte::TagId tag = PutAll(top);

  DestroyPool(ram);
  // Without this the case would prove nothing: the first copies are gone.
  cte::Client below(core);
  std::string buf(kBlobSize, 0);
  auto first = below.AsyncGetBlob(tag, "b0", 0, kBlobSize, 0, buf.data());
  REQUIRE(DoneWithin(first, 30));
  REQUIRE(first->GetReturnCode() == cte::kGetBlobIoErrorRc);

  cte::Client client(top);
  for (int i = 0; i < kBlobs; ++i) {
    std::fill(buf.begin(), buf.end(), 0);
    auto get = client.AsyncGetBlob(tag, "b" + std::to_string(i), 0, kBlobSize,
                                   0, buf.data());
    REQUIRE(DoneWithin(get, 30));
    REQUIRE(get->GetReturnCode() == 0);
    REQUIRE(buf == Bytes(i));
  }
}

SIMPLE_TEST_MAIN()
