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
 * Comprehensive unit tests for bdev ChiMod
 *
 * Tests the complete bdev functionality: container creation, block allocation,
 * write/read operations, async I/O, performance metrics, and error handling.
 * Uses simple custom test framework for testing.
 */

#ifndef _WIN32
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#define access(path, mode) _access(path, mode)
#define unlink(path) _unlink(path)
#ifndef F_OK
#define F_OK 0
#endif
#endif
#include <clio_ctp/introspect/system_info.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "simple_test.h"

using namespace std::chrono_literals;

// Include CLIO Runtime headers
#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/pool_query.h>
#include <clio_runtime/singletons.h>
#include <clio_runtime/types.h>

// Include bdev client and tasks
#include <clio_runtime/bdev/bdev_client.h>
#include <clio_runtime/bdev/transports/block_allocator.h>
#include <clio_runtime/bdev/bdev_tasks.h>
#include <clio_runtime/bdev/prediction_parse.h>
// Include the allocator WAL directly for the compaction test (drives the log
// without a runtime).
#include <clio_runtime/bdev/bdev_alloc_log.h>

#include <clio_ctp/io/io_error.h>

// Include admin client for pool management
#include "clio_ctp/serialize/msgpack_wrapper.h"
#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/admin/admin_tasks.h>

namespace {
// Test configuration constants
constexpr clio::run::u32 kTestTimeoutMs = 10000;
constexpr clio::run::u32 kMaxRetries = 100;
constexpr clio::run::u32 kRetryDelayMs = 50;

// Note: Tests use default pool ID (0) instead of hardcoding specific values

// Test file configurations
const std::string kTestFilePrefix =
    (std::filesystem::temp_directory_path() / "test_bdev_").string();
const clio::run::u64 kDefaultFileSize = 10 * 1024 * 1024;  // 10MB
const clio::run::u64 kLargeFileSize = 100 * 1024 * 1024;   // 100MB

// Block size constants for testing
const clio::run::u64 k4KB = 4096;
const clio::run::u64 k64KB = 65536;
const clio::run::u64 k256KB = 262144;
const clio::run::u64 k1MB = 1048576;

// Global test state
bool g_initialized = false;
int g_test_counter = 0;

/**
 * Helper function to wrap a single block in a clio::run::priv::vector
 * @param block Single block to wrap
 * @return clio::run::priv::vector containing the single block
 */
inline clio::run::priv::vector<clio::run::bdev::Block> WrapBlock(
    const clio::run::bdev::Block& block) {
  clio::run::priv::vector<clio::run::bdev::Block> blocks(CTP_MALLOC);
  blocks.push_back(block);
  return blocks;
}

/**
 * Helper function to convert std::vector of blocks to clio::run::priv::vector
 * @param blocks_vec std::vector of blocks
 * @return clio::run::priv::vector containing all blocks
 */
inline clio::run::priv::vector<clio::run::bdev::Block> ConvertBlocks(
    const std::vector<clio::run::bdev::Block>& blocks_vec) {
  clio::run::priv::vector<clio::run::bdev::Block> blocks(CTP_MALLOC);
  for (const auto& block : blocks_vec) {
    blocks.push_back(block);
  }
  return blocks;
}

/**
 * Simple test fixture for bdev ChiMod tests
 * Handles setup and teardown of runtime, client, and test files
 */
class BdevChimodFixture {
 public:
  BdevChimodFixture() : current_test_file_("") {
    // Initialize CLIO Runtime once per test suite
    if (!g_initialized) {
      HLOG(kInfo, "Initializing Clio...");
      bool success = clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true);
      if (success) {
        g_initialized = true;
        SimpleTest::g_test_finalize = clio::run::CLIO_RUNTIME_FINALIZE;
        std::this_thread::sleep_for(500ms);
        HLOG(kInfo, "Clio initialization successful");
      } else {
        HLOG(kInfo, "Failed to initialize Clio");
      }
    }

    // Generate unique test file name
    current_test_file_ = kTestFilePrefix +
                         std::to_string(getpid()) + "_" +
                         std::to_string(++g_test_counter) + ".dat";
  }

  ~BdevChimodFixture() { cleanup(); }

  /**
   * Create a test file with specified size
   */
  bool createTestFile(clio::run::u64 size = kDefaultFileSize) {
    // Create the test file
    std::ofstream file(current_test_file_, std::ios::binary);
    if (!file.is_open()) {
      return false;
    }

    // Write zeros to create file of specified size
    std::vector<char> buffer(4096, 0);
    clio::run::u64 written = 0;

    while (written < size) {
      clio::run::u64 to_write =
          std::min(static_cast<clio::run::u64>(buffer.size()), size - written);
      file.write(buffer.data(), to_write);
      if (!file.good()) {
        file.close();
        return false;
      }
      written += to_write;
    }

    file.close();

    // Verify file was created with correct size
    struct stat st;
    if (stat(current_test_file_.c_str(), &st) != 0) {
      return false;
    }

    return static_cast<clio::run::u64>(st.st_size) == size;
  }

  /**
   * Get the current test file path
   */
  const std::string& getTestFile() const { return current_test_file_; }

  /**
   * Generate test data with specified pattern
   */
  std::vector<ctp::u8> generateTestData(size_t size, ctp::u8 pattern = 0xAB) {
    std::vector<ctp::u8> data;
    data.reserve(size);

    // Create a repeating pattern
    for (size_t i = 0; i < size; ++i) {
      data.push_back(static_cast<ctp::u8>((pattern + i) % 256));
    }

    return data;
  }

  /**
   * Get the number of containers from environment variable
   * @return Number of containers in the distributed setup
   */
  clio::run::u32 getNumContainers() const {
    // First check CLIO_NUM_CONTAINERS environment variable
    const char* num_containers_env = clio::run::env::GetCompat("NUM_CONTAINERS");
    if (num_containers_env) {
      clio::run::u32 num_containers = std::atoi(num_containers_env);
      if (num_containers > 0) {
        HLOG(kInfo, "Using CLIO_NUM_CONTAINERS={} from environment",
             num_containers);
        return num_containers;
      }
    }

    // Default to 1 for local/non-distributed tests
    HLOG(kInfo,
         "CLIO_NUM_CONTAINERS not set, defaulting to 1 container (local test)");
    return 1;
  }

  /**
   * Validate that allocated blocks meet the requested size requirement
   * @param blocks Vector of allocated blocks
   * @param requested_size The originally requested allocation size
   * @return true if sum of block sizes >= requested_size
   */
  bool validateBlockAllocation(const std::vector<clio::run::bdev::Block>& blocks,
                               clio::run::u64 requested_size) const {
    if (blocks.empty()) {
      return false;
    }

    clio::run::u64 total_size = 0;
    for (const auto& block : blocks) {
      total_size += block.size_;
    }

    return total_size >= requested_size;
  }

  /**
   * Create bdev container using async API
   * @param client Reference to bdev client
   * @param pool_query Pool query for routing
   * @param pool_name Pool name (file path for file bdev)
   * @param pool_id Pool ID to use
   * @param bdev_type Type of bdev (file or RAM)
   * @param total_size Total size (0 = use file size)
   * @return true if creation succeeded
   */
  static bool CreateBdevAsync(clio::run::bdev::Client& client,
                              const clio::run::PoolQuery& pool_query,
                              const std::string& pool_name,
                              const clio::run::PoolId& pool_id,
                              clio::run::bdev::BdevType bdev_type,
                              clio::run::u64 total_size = 0) {
    auto create_task = client.AsyncCreate(pool_query, pool_name, pool_id,
                                          bdev_type, total_size);
    create_task.Wait();

    client.pool_id_ = create_task->new_pool_id_;
    client.return_code_ = create_task->return_code_;

    return create_task->GetReturnCode() == 0;
  }

  /**
   * Allocate blocks using async API
   * @param client Reference to bdev client
   * @param pool_query Pool query for routing
   * @param size Size to allocate
   * @return Vector of allocated blocks
   */
  static std::vector<clio::run::bdev::Block> AllocateBlocksAsync(
      clio::run::bdev::Client& client, const clio::run::PoolQuery& pool_query,
      clio::run::u64 size) {
    auto alloc_task = client.AsyncAllocateBlocks(pool_query, size);
    alloc_task.Wait();

    std::vector<clio::run::bdev::Block> blocks;
    for (size_t i = 0; i < alloc_task->blocks_.size(); ++i) {
      blocks.push_back(alloc_task->blocks_[i]);
    }
    return blocks;
  }

  /**
   * Get stats using async API
   * @param client Reference to bdev client
   * @param remaining_size Output parameter for remaining size
   * @return Performance metrics
   */
  static clio::run::bdev::PerfMetrics GetStatsAsync(
      clio::run::bdev::Client& client, clio::run::u64& remaining_size) {
    auto stats_task = client.AsyncGetStats();
    stats_task.Wait();

    clio::run::bdev::PerfMetrics metrics = stats_task->metrics_;
    remaining_size = stats_task->remaining_size_;
    return metrics;
  }

  /**
   * Clean up test resources
   */
  void cleanup() {
    // Remove test file if it exists
    if (!current_test_file_.empty()) {
      if (ctp::SystemInfo::RemoveFile(current_test_file_)) {
        HLOG(kInfo, "Cleaned up test file: {}", current_test_file_);
      }
    }
  }

 private:
  std::string current_test_file_;
};

}  // end anonymous namespace

//==============================================================================
// BASIC FUNCTIONALITY TESTS
//==============================================================================

TEST_CASE("bdev_container_creation", "[bdev][create]") {
  BdevChimodFixture fixture;

  SECTION("Initialize runtime and client") { REQUIRE(g_initialized); }

  SECTION("Create test file") {
    REQUIRE(fixture.createTestFile(kDefaultFileSize));
  }

  SECTION("Create bdev container with default parameters") {
    clio::run::PoolId custom_pool_id(100, 0);  // Custom pool ID for this container
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    HLOG(kInfo, "Successfully created bdev container with default parameters");
  }
}

TEST_CASE("bdev_block_allocation_4kb", "[bdev][allocate][4kb]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kDefaultFileSize));
  }

  SECTION("Create container and allocate 4KB blocks") {
    clio::run::PoolId custom_pool_id(102, 0);
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    // Allocate multiple 4KB blocks using DirectHash for distributed execution
    // Get number of containers from environment variable
    const clio::run::u32 num_containers = fixture.getNumContainers();
    HLOG(kInfo, "Running test with num_containers={}", num_containers);
    std::vector<clio::run::bdev::Block> blocks;

    for (int i = 0; i < 16; ++i) {
      auto pool_query = clio::run::PoolQuery::DirectHash(i);
      auto alloc_task = client.AsyncAllocateBlocks(pool_query, k4KB);
      alloc_task.Wait();
      REQUIRE(alloc_task->return_code_ == 0);
      REQUIRE(alloc_task->blocks_.size() > 0);

      clio::run::bdev::Block block = alloc_task->blocks_[0];
      REQUIRE(block.size_ >= k4KB);
      // Category is derived from the request size against the live block-size
      // table (issue #862 added 512B/1KB/2KB classes below 4KB, shifting the
      // ordinals) — assert the mapping, not a magic index.
      REQUIRE(block.block_type_ ==
              static_cast<clio::run::u32>(
                  clio::run::bdev::GlobalBlockMap::FindBlockType(k4KB)));
      // RAM bdevs allocate at 512B granularity (byte-addressable; issue
      // #862); device-aligned tiers still round to 4KB.
      REQUIRE(block.offset_ % 512 == 0);

      // Verify that completer matches expected value based on DirectHash
      // Formula: expected_container_id = hash_value % num_containers
      clio::run::ContainerId expected_completer =
          static_cast<clio::run::ContainerId>(i % num_containers);
      clio::run::ContainerId actual_completer = alloc_task->GetCompleter();

      HLOG(kInfo,
           "Iteration {}: DirectHash({}) -> completer={}, expected={} "
           "(num_containers={})",
           i, i, actual_completer, expected_completer, num_containers);
      REQUIRE(actual_completer == expected_completer);
      HLOG(kInfo,
           "Allocated 4KB block {}: offset={}, size={}, completer={} "
           "(expected={})",
           i, block.offset_, block.size_, actual_completer, expected_completer);

      blocks.push_back(block);
    }

    // Note: We don't check if blocks overlap because blocks come from different
    // nodes in distributed execution, and each node has its own independent
    // storage space. Blocks from different nodes can have overlapping offsets
    // within their respective storage backends.
  }
}

/**
 * Regression for #858: the backing file of a file bdev must be allocated
 * LAZILY, in growth-unit steps, instead of being truncated to the full
 * capacity at create. (On NTFS a plain SetEndOfFile claims the clusters
 * eagerly, so the old full-capacity truncate physically reserved the whole
 * tier at compose time.)
 */
TEST_CASE("bdev_lazy_file_growth", "[bdev][file][growth]") {
  BdevChimodFixture fixture;

  if (fixture.getNumContainers() != 1) {
    HLOG(kInfo, "bdev_lazy_file_growth: skipping (needs a local stat of the "
                "backing file; num_containers != 1)");
    return;
  }

  constexpr clio::run::u64 kCapacity = 64 * 1024 * 1024;   // 64MB device
  constexpr clio::run::u64 kGrowthUnit = 8 * 1024 * 1024;  // 8MB steps

  auto file_size_of = [](const std::string& path) -> clio::run::i64 {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<clio::run::i64>(st.st_size);
  };

  SECTION("Fresh file is backed one growth unit at a time") {
    REQUIRE(g_initialized);
    // Deliberately NO createTestFile: the lazy path is the fresh-file path.
    clio::run::PoolId custom_pool_id(141, 0);
    clio::run::bdev::Client client(custom_pool_id);
    auto create_task = client.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), custom_pool_id,
        clio::run::bdev::BdevType::kFile, kCapacity, 32, 4096,
        /*perf_metrics=*/nullptr, /*alloc_log_path=*/"", kGrowthUnit);
    create_task.Wait();
    REQUIRE(create_task->GetReturnCode() == 0);
    client.pool_id_ = create_task->new_pool_id_;

    // After create: exactly ONE growth unit on disk, not the full capacity.
    REQUIRE(file_size_of(fixture.getTestFile()) ==
            static_cast<clio::run::i64>(kGrowthUnit));

    auto pool_query = clio::run::PoolQuery::DirectHash(0);

    // An allocation inside the backed prefix must not grow the file.
    auto alloc1 = client.AsyncAllocateBlocks(pool_query, 4 * 1024 * 1024);
    alloc1.Wait();
    REQUIRE(alloc1->return_code_ == 0);
    REQUIRE(fixture.validateBlockAllocation(
        std::vector<clio::run::bdev::Block>(alloc1->blocks_.begin(),
                                            alloc1->blocks_.end()),
        4 * 1024 * 1024));
    REQUIRE(file_size_of(fixture.getTestFile()) ==
            static_cast<clio::run::i64>(kGrowthUnit));

    // Crossing the frontier grows the file by whole growth units.
    auto alloc2 = client.AsyncAllocateBlocks(pool_query, 8 * 1024 * 1024);
    alloc2.Wait();
    REQUIRE(alloc2->return_code_ == 0);
    REQUIRE(file_size_of(fixture.getTestFile()) ==
            static_cast<clio::run::i64>(2 * kGrowthUnit));

    // Growth is capped at the device capacity, never past it.
    auto alloc3 = client.AsyncAllocateBlocks(pool_query, 46 * 1024 * 1024);
    alloc3.Wait();
    REQUIRE(alloc3->return_code_ == 0);
    clio::run::i64 final_size = file_size_of(fixture.getTestFile());
    REQUIRE(final_size > static_cast<clio::run::i64>(2 * kGrowthUnit));
    REQUIRE(final_size <= static_cast<clio::run::i64>(kCapacity));
  }
}

/** Every growth pauses the writes to the file, so one that keeps growing must
 *  take ever larger steps, and still back every block it hands out. */
TEST_CASE("bdev_file_growth_steps", "[bdev][file][growth]") {
  BdevChimodFixture fixture;
  if (fixture.getNumContainers() != 1) return;  // stats the file locally
  auto file_size_of = [](const std::string &path) -> clio::run::i64 {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return -1;
    return static_cast<clio::run::i64>(st.st_size);
  };
  REQUIRE(g_initialized);
  constexpr clio::run::u64 kUnit = 1024 * 1024;
  constexpr int kUnits = 64;
  clio::run::PoolId custom_pool_id(157, 0);
  clio::run::bdev::Client client(custom_pool_id);
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), custom_pool_id,
      clio::run::bdev::BdevType::kFile, 2 * kUnits * kUnit, 32, 4096,
      /*perf_metrics=*/nullptr, /*alloc_log_path=*/"", kUnit);
  create_task.Wait();
  REQUIRE(create_task->GetReturnCode() == 0);
  client.pool_id_ = create_task->new_pool_id_;
  auto pool_query = clio::run::PoolQuery::DirectHash(0);
  clio::run::u64 used = 0;
  clio::run::i64 last = file_size_of(fixture.getTestFile());
  int steps = 0;
  for (int i = 0; i < kUnits; ++i) {
    auto alloc = client.AsyncAllocateBlocks(pool_query, kUnit);
    alloc.Wait();
    REQUIRE(alloc->return_code_ == 0);
    for (const auto &b : alloc->blocks_) {
      used = std::max<clio::run::u64>(used, b.offset_ + b.size_);
    }
    const clio::run::i64 size = file_size_of(fixture.getTestFile());
    REQUIRE(size >= static_cast<clio::run::i64>(used));  // always backed
    REQUIRE(size <= static_cast<clio::run::i64>(used + 16 * kUnit));
    REQUIRE(size % static_cast<clio::run::i64>(kUnit) == 0);
    if (size != last) ++steps;
    last = size;
    // The free space of the disk is sampled in the background.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  INFO("growth steps: " << steps);
  REQUIRE(steps < kUnits / 2);
}

/**
 * The backing file is deleted while the device is in use (#1210). The bdev
 * reopens it by path to sync and to grow; with O_CREAT those reopens made a
 * NEW empty file, so the durability sync flushed the wrong file and later
 * writes and reads went to the new one (reads came back as zeros). Now both
 * refuse loudly and the path is not recreated. POSIX-only: deleting a file
 * other handles hold open is the POSIX behaviour being exercised.
 */
#ifndef _WIN32
TEST_CASE("bdev_volatile_skips_alloc_log", "[bdev][file][alloc_log][volatile]") {
  // Only an EXPLICITLY volatile file bdev drops its allocator WAL; the
  // default (unspecified) and non-volatile levels keep it, since CTE tiers
  // and safe-bdev members rely on it to recover after a restart.
  BdevChimodFixture fixture;
  if (fixture.getNumContainers() != 1) {
    HLOG(kInfo, "bdev_volatile_skips_alloc_log: skipping (needs a local stat; "
                "num_containers != 1)");
    return;
  }
  REQUIRE(g_initialized);
  struct Case { int level; bool want_log; clio::run::u32 major; const char *tag; };
  const Case cases[] = {
      {-1, true, 151, "unset"},
      {static_cast<int>(clio::run::bdev::PersistenceLevel::kVolatile), false, 152, "volatile"},
      {static_cast<int>(clio::run::bdev::PersistenceLevel::kTemporaryNonVolatile), true, 153, "temporary"},
      {static_cast<int>(clio::run::bdev::PersistenceLevel::kLongTerm), true, 154, "long_term"},
  };
  for (const Case &c : cases) {
    const std::string file = fixture.getTestFile() + "." + c.tag;
    const std::string log = file + ".alloc_log";
    std::remove(file.c_str());
    // A stale log from an earlier non-volatile run must not survive a
    // volatile create either.
    { std::ofstream stale(log); stale << "stale"; }
    clio::run::PoolId pool_id(c.major, 0);
    clio::run::bdev::Client client(pool_id);
    auto create_task = client.AsyncCreate(
        clio::run::PoolQuery::Dynamic(), file, pool_id,
        clio::run::bdev::BdevType::kFile, 16 * 1024 * 1024, 32, 4096,
        /*perf_metrics=*/nullptr, /*alloc_log_path=*/"",
        /*growth_unit=*/clio::run::u64(1) << 30, c.level);
    create_task.Wait();
    REQUIRE(create_task->GetReturnCode() == 0);
    client.pool_id_ = create_task->new_pool_id_;
    // The bdev still works: allocate, write, read back.
    auto alloc = client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), 65536);
    alloc.Wait();
    REQUIRE(alloc->GetReturnCode() == 0);
    REQUIRE(!alloc->blocks_.empty());
    struct stat st;
    const bool has_log = stat(log.c_str(), &st) == 0;
    HLOG(kInfo, "bdev_volatile_skips_alloc_log: {} -> alloc_log {}", c.tag,
         has_log ? "present" : "absent");
    REQUIRE(has_log == c.want_log);
    std::remove(file.c_str());
    std::remove(log.c_str());
  }
}

TEST_CASE("bdev_backing_file_deleted_in_use", "[bdev][file][1210]") {
  BdevChimodFixture fixture;
  if (fixture.getNumContainers() != 1) {
    HLOG(kInfo, "bdev_backing_file_deleted_in_use: skipping "
                "(num_containers != 1)");
    return;
  }
  REQUIRE(g_initialized);
  constexpr clio::run::u64 kCapacity = 64 * 1024 * 1024;
  constexpr clio::run::u64 kGrowthUnit = 8 * 1024 * 1024;
  clio::run::PoolId pool_id(143, 0);
  clio::run::bdev::Client client(pool_id);
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), pool_id,
      clio::run::bdev::BdevType::kFile, kCapacity, 32, 4096,
      /*perf_metrics=*/nullptr, /*alloc_log_path=*/"", kGrowthUnit);
  create_task.Wait();
  REQUIRE(create_task->GetReturnCode() == 0);
  client.pool_id_ = create_task->new_pool_id_;
  auto q = clio::run::PoolQuery::DirectHash(0);

  auto sync_ok = client.AsyncSync(q);
  sync_ok.Wait();
  REQUIRE(sync_ok->GetReturnCode() == 0);

  std::filesystem::remove(fixture.getTestFile());
  REQUIRE_FALSE(std::filesystem::exists(fixture.getTestFile()));

  // Syncing would flush a different (or no) file: it must fail.
  auto sync_gone = client.AsyncSync(q);
  sync_gone.Wait();
  REQUIRE(sync_gone->GetReturnCode() != 0);

  // Growing past the backed prefix reopens the file: it must fail, and must
  // not have recreated the path.
  auto grow = client.AsyncAllocateBlocks(q, 2 * kGrowthUnit);
  grow.Wait();
  REQUIRE(grow->return_code_ != 0);
  REQUIRE_FALSE(std::filesystem::exists(fixture.getTestFile()));

  // A DIFFERENT file now sits at the path (an operator restored a copy, a
  // tool rewrote it). Syncing by path used to flush that file and report
  // success while the device's data stayed unsynced.
  { std::ofstream(fixture.getTestFile()) << "not the device"; }
  auto sync_other = client.AsyncSync(q);
  sync_other.Wait();
  REQUIRE(sync_other->GetReturnCode() != 0);
  std::filesystem::remove(fixture.getTestFile());
}
#endif

/**
 * A disk with less room than one growth unit: the backing file grows by just
 * what an allocation needs, so the space that exists is used, and once the
 * disk is full allocations fail at once. RLIMIT_FSIZE stands in for a full
 * disk (growing past it fails with EFBIG, as past a full disk with ENOSPC).
 * Before, a failed unit-sized grow refused every allocation past the backed
 * prefix even with room left, and each refusal retried the whole
 * reservation (gigabytes on a real deployment), stalling writers for
 * minutes.
 */
#ifndef _WIN32
TEST_CASE("bdev_file_remaining_capped_by_host_disk",
          "[bdev][file][capacity]") {
  // #1108: a file bdev configured larger than its disk's free space
  // reported the configured free space, so placement kept choosing it after
  // the disk filled. Its remaining size must not exceed what the backing
  // filesystem can hold (plus its already-reserved prefix).
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  constexpr clio::run::u64 kMiB = 1024 * 1024;
  constexpr clio::run::u64 kGrowthUnit = 32 * kMiB;
  std::error_code ec;
  const auto si = std::filesystem::space(
      std::filesystem::path(fixture.getTestFile()).parent_path(), ec);
  REQUIRE_FALSE(ec);
  // Far beyond the disk: 64x its total size.
  const clio::run::u64 capacity =
      static_cast<clio::run::u64>(si.capacity) * 64;
  clio::run::PoolId custom_pool_id(143, 0);
  clio::run::bdev::Client client(custom_pool_id);
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), custom_pool_id,
      clio::run::bdev::BdevType::kFile, capacity, 32, 4096,
      /*perf_metrics=*/nullptr, /*alloc_log_path=*/"", kGrowthUnit);
  create_task.Wait();
  REQUIRE(create_task->GetReturnCode() == 0);
  client.pool_id_ = create_task->new_pool_id_;
  auto stats = client.AsyncGetStats();
  stats.Wait();
  const clio::run::u64 remaining = stats->remaining_size_;
  const clio::run::u64 bound =
      static_cast<clio::run::u64>(si.available) + kGrowthUnit + 64 * kMiB;
  HLOG(kInfo, "bdev_file_remaining_capped_by_host_disk: capacity {} "
       "remaining {} host free {}", capacity, remaining, si.available);
  REQUIRE(remaining > 0);
  REQUIRE(remaining <= bound);
}

TEST_CASE("bdev_file_growth_near_full_disk", "[bdev][file][growth][enospc]") {
  BdevChimodFixture fixture;
  if (fixture.getNumContainers() != 1) {
    HLOG(kInfo, "bdev_file_growth_near_full_disk: skipping (the file size "
                "limit must apply to the runtime: num_containers != 1)");
    return;
  }
  REQUIRE(g_initialized);
  constexpr clio::run::u64 kMiB = 1024 * 1024;
  constexpr clio::run::u64 kCapacity = 64 * kMiB;
  constexpr clio::run::u64 kGrowthUnit = 32 * kMiB;
  constexpr rlim_t kDiskRoom = 40 * kMiB;  // less than two growth units

  clio::run::PoolId custom_pool_id(142, 0);
  clio::run::bdev::Client client(custom_pool_id);
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), custom_pool_id,
      clio::run::bdev::BdevType::kFile, kCapacity, 32, 4096,
      /*perf_metrics=*/nullptr, /*alloc_log_path=*/"", kGrowthUnit);
  create_task.Wait();
  REQUIRE(create_task->GetReturnCode() == 0);
  client.pool_id_ = create_task->new_pool_id_;

  struct rlimit old_lim;
  REQUIRE(getrlimit(RLIMIT_FSIZE, &old_lim) == 0);
  auto old_sig = signal(SIGXFSZ, SIG_IGN);
  struct rlimit lim = old_lim;
  lim.rlim_cur = kDiskRoom;
  REQUIRE(setrlimit(RLIMIT_FSIZE, &lim) == 0);

  auto pool_query = clio::run::PoolQuery::DirectHash(0);
  auto alloc = [&](clio::run::u64 bytes) {
    auto a = client.AsyncAllocateBlocks(pool_query, bytes);
    a.Wait();
    return a->return_code_;
  };
  // Inside the first (backed) unit.
  const auto rc1 = alloc(24 * kMiB);
  // Past it: the next unit (to 64 MiB) does not fit, 36 MiB does.
  const auto rc2 = alloc(12 * kMiB);
  // Past the room left: every one refused. How fast is not asserted: the
  // transport's fail-fast memo (kGrowRetryNs) is itself time-based, and a
  // slow runner that outlives it merely re-tries the reservation, which must
  // still be refused. refused == 20 is the property that matters.
  const auto t0 = std::chrono::steady_clock::now();
  int refused = 0;
  for (int i = 0; i < 20; ++i) refused += alloc(8 * kMiB) != 0 ? 1 : 0;
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();

  setrlimit(RLIMIT_FSIZE, &old_lim);
  signal(SIGXFSZ, old_sig);
  HLOG(kInfo, "bdev_file_growth_near_full_disk: rc {} {}, {} of 20 refused "
       "in {} ms", rc1, rc2, refused, ms);
  REQUIRE(rc1 == 0);
  REQUIRE(rc2 == 0);
  REQUIRE(refused == 20);
}
#endif  // _WIN32

/**
 * Regression for #798: alloc/free accounting must be alignment-symmetric.
 *
 * StandardBlockAllocator charged the caller's raw request on allocate but
 * credited AlignSize(request) on free, so every first allocation of a
 * non-4096-multiple block drifted allocated_bytes_ down by
 * (AlignSize(size) - size). GetRemainingSize() — surfaced to the CTE as
 * TargetInfo::remaining_space_ — then reported steadily more free space
 * than the target actually had, letting DPE over-commit it. The `std::min`
 * clamp in FreeBlocks hid the drift by absorbing it instead of underflowing.
 *
 * This deliberately uses an UNALIGNED size. Both existing bdev leak-stress
 * tests use 1 MiB blobs, which are already 4096-aligned, so for them
 * AlignSize(size) - size == 0 and they cannot observe this class of bug.
 */
TEST_CASE("bdev_allocate_leave_free", "[bdev][allocate][leave_free]") {
  // An allocation can ask for bytes to stay free; the check holds when many
  // ask at once, and what is freed can be asked for again.
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kDefaultFileSize));
  clio::run::PoolId custom_pool_id(111, 0);
  clio::run::bdev::Client client(custom_pool_id);
  REQUIRE(BdevChimodFixture::CreateBdevAsync(
      client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
      custom_pool_id, clio::run::bdev::BdevType::kFile));
  auto pool_query = clio::run::PoolQuery::DirectHash(0);

  constexpr clio::run::u64 kBlock = 65536;
  constexpr clio::run::u64 kRoom = 8;  // blocks above what must stay free
  clio::run::u64 before = 0;
  BdevChimodFixture::GetStatsAsync(client, before);
  REQUIRE(before > 4 * kRoom * kBlock);
  const clio::run::u64 leave = before - kRoom * kBlock;

  std::vector<clio::run::Future<clio::run::bdev::AllocateBlocksTask>> asks;
  for (clio::run::u64 i = 0; i < 4 * kRoom; ++i) {
    asks.push_back(client.AsyncAllocateBlocks(pool_query, kBlock, leave));
  }
  std::vector<clio::run::bdev::Block> got;
  clio::run::u64 granted = 0;
  for (auto &a : asks) {
    a.Wait();
    if (a->return_code_ != 0) continue;
    ++granted;
    got.insert(got.end(), a->blocks_.begin(), a->blocks_.end());
  }
  REQUIRE(granted == kRoom);
  clio::run::u64 after = 0;
  BdevChimodFixture::GetStatsAsync(client, after);
  REQUIRE(after >= leave);

  // Without the condition the same bytes are there.
  auto plain = client.AsyncAllocateBlocks(pool_query, kBlock);
  plain.Wait();
  REQUIRE(plain->return_code_ == 0);
  got.insert(got.end(), plain->blocks_.begin(), plain->blocks_.end());

  auto freed = client.AsyncFreeBlocks(pool_query, got);
  freed.Wait();
  REQUIRE(freed->return_code_ == 0);
  auto again = client.AsyncAllocateBlocks(pool_query, kBlock, leave);
  again.Wait();
  REQUIRE(again->return_code_ == 0);
}

TEST_CASE("bdev_unaligned_alloc_free_accounting", "[bdev][allocate][align]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kDefaultFileSize));
  }

  SECTION("Unaligned alloc/free cycles leave remaining_size unchanged") {
    clio::run::PoolId custom_pool_id(110, 0);
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    auto pool_query = clio::run::PoolQuery::DirectHash(0);

    // 5000 is deliberately not a multiple of 4096: AlignSize(5000) == 8192,
    // so a broken allocator drifts 3192 bytes for every fresh block.
    const clio::run::u64 kUnalignedSize = 5000;
    const int kBatch = 32;

    // A residual batch must stay allocated across the measurement, for two
    // reasons that both otherwise hide the bug:
    //
    //   1. Freed blocks return to the free list, and the reuse path in
    //      AllocateBlocks is alignment-symmetric. A simple
    //      alloc/free/alloc/free loop therefore takes the heap path only
    //      once and never accumulates drift.
    //   2. FreeBlocks clamps with `dec = std::min(cur, freed_bytes)`, so
    //      once everything is released allocated_bytes_ floors at 0 and the
    //      drift is absorbed rather than observable.
    //
    // Holding kBatch blocks keeps allocated_bytes_ positive, so the
    // over-credit from the second batch eats into a non-zero balance and
    // becomes visible as inflated free space.
    std::vector<clio::run::bdev::Block> held;
    for (int i = 0; i < kBatch; ++i) {
      auto alloc = client.AsyncAllocateBlocks(pool_query, kUnalignedSize);
      alloc.Wait();
      REQUIRE(alloc->return_code_ == 0);
      REQUIRE(alloc->blocks_.size() > 0);
      held.insert(held.end(), alloc->blocks_.begin(), alloc->blocks_.end());
    }

    clio::run::u64 remaining_before = 0;
    BdevChimodFixture::GetStatsAsync(client, remaining_before);

    // Balanced batch: allocate kBatch fresh blocks (these take the heap
    // path, since the free list is empty) and release them all again.
    std::vector<clio::run::bdev::Block> churn;
    for (int i = 0; i < kBatch; ++i) {
      auto alloc = client.AsyncAllocateBlocks(pool_query, kUnalignedSize);
      alloc.Wait();
      REQUIRE(alloc->return_code_ == 0);
      REQUIRE(alloc->blocks_.size() > 0);
      churn.insert(churn.end(), alloc->blocks_.begin(), alloc->blocks_.end());
    }
    {
      auto freed = client.AsyncFreeBlocks(pool_query, churn);
      freed.Wait();
      REQUIRE(freed->return_code_ == 0);
    }

    clio::run::u64 remaining_after = 0;
    BdevChimodFixture::GetStatsAsync(client, remaining_after);

    // Release the residual batch so the test leaves no allocation behind.
    {
      auto freed = client.AsyncFreeBlocks(pool_query, held);
      freed.Wait();
      REQUIRE(freed->return_code_ == 0);
    }

    HLOG(kInfo, "unaligned alloc/free accounting: before={} after={}",
         remaining_before, remaining_after);

    // Balanced alloc/free must be a no-op for the accounting in EITHER
    // direction. Drifting upward is as wrong as leaking: it over-reports
    // free space, so the target can be over-committed while still claiming
    // capacity. Hence exact equality rather than a one-sided bound.
    REQUIRE(remaining_after == remaining_before);
  }
}

/**
 * A request the kernel answers with a passing error (EAGAIN) is submitted
 * again: the write lands and the read gives its bytes. An error that doesn't
 * go away is still reported, as a passing one (#1783).
 */
TEST_CASE("bdev_passing_errors_are_retried", "[bdev][io][1783]") {
  BdevChimodFixture fixture;
  if (fixture.getNumContainers() != 1) {
    HLOG(kInfo, "bdev_passing_errors_are_retried: skipping "
                "(num_containers != 1)");
    return;
  }
  REQUIRE(g_initialized);
  clio::run::PoolId pool_id(144, 0);
  clio::run::bdev::Client client(pool_id);
  REQUIRE(fixture.createTestFile(kDefaultFileSize));
  REQUIRE(BdevChimodFixture::CreateBdevAsync(
      client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), pool_id,
      clio::run::bdev::BdevType::kFile));
  const auto q = clio::run::PoolQuery::DirectHash(0);
  auto alloc = client.AsyncAllocateBlocks(q, k64KB);
  alloc.Wait();
  REQUIRE(alloc->return_code_ == 0);
  REQUIRE(alloc->blocks_.size() == 1);
  const clio::run::bdev::Block block = alloc->blocks_[0];
  auto buf = CLIO_IPC->AllocateBuffer(k64KB);
  REQUIRE_FALSE(buf.IsNull());
  const std::string marker = fixture.getTestFile() + ".again";
  // The first `n` submissions of each request get EAGAIN from now on.
  auto fail_first = [&](size_t n) {
    std::filesystem::remove(marker);
    if (n > 0) std::ofstream(marker) << std::string(n, 'x');
    std::this_thread::sleep_for(300ms);  // the device looks every 100 ms
  };
  auto write = [&](int byte) {
    memset(buf.ptr_, byte, k64KB);
    auto t = client.AsyncWrite(q, WrapBlock(block),
                               buf.shm_.template Cast<void>(), k64KB);
    t.Wait();
    return std::make_pair(t->GetReturnCode(), t->io_error_);
  };
  // The return code, the error category and how many bytes are `byte`.
  auto read = [&](int byte) {
    memset(buf.ptr_, 0, k64KB);
    auto t = client.AsyncRead(q, WrapBlock(block),
                              buf.shm_.template Cast<void>(), k64KB);
    t.Wait();
    const auto good = std::count(buf.ptr_, buf.ptr_ + k64KB,
                                 static_cast<char>(byte));
    return std::make_tuple(t->GetReturnCode(), t->io_error_,
                           static_cast<clio::run::u64>(good));
  };
  constexpr auto kPassing =
      static_cast<clio::run::u32>(ctp::IoError::kTransient);

  fail_first(3);
  REQUIRE(write(0x5A).first == 0);
  REQUIRE(read(0x5A) == std::make_tuple(0u, 0u, k64KB));

  fail_first(5000);  // more than it tries
  const auto w = write(0x5B);
  REQUIRE(w.first != 0);
  REQUIRE(w.second == kPassing);
  const auto r = read(0x5B);
  REQUIRE(std::get<0>(r) != 0);
  REQUIRE(std::get<1>(r) == kPassing);

  fail_first(0);
  REQUIRE(write(0x5C).first == 0);
  REQUIRE(read(0x5C) == std::make_tuple(0u, 0u, k64KB));
  CLIO_IPC->FreeBuffer(buf);
}

TEST_CASE("bdev_write_read_basic", "[bdev][io][basic]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kDefaultFileSize));
  }

  SECTION("Write and read data verification") {
    clio::run::PoolId custom_pool_id(103, 0);
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    // Run write/read operations using DirectHash for distributed execution
    // Get number of containers from environment variable
    const clio::run::u32 num_containers = fixture.getNumContainers();
    HLOG(kInfo, "Running test with num_containers={}", num_containers);

    for (int i = 0; i < 16; ++i) {
      auto pool_query = clio::run::PoolQuery::DirectHash(i);

      // Expected container ID based on DirectHash formula
      clio::run::ContainerId expected_completer =
          static_cast<clio::run::ContainerId>(i % num_containers);

      // Allocate a block
      auto alloc_task = client.AsyncAllocateBlocks(pool_query, k4KB);
      alloc_task.Wait();
      REQUIRE(alloc_task->return_code_ == 0);
      REQUIRE(alloc_task->blocks_.size() > 0);
      clio::run::bdev::Block block = alloc_task->blocks_[0];

      // Verify allocate task completer
      HLOG(kInfo,
           "Iteration {}: DirectHash({}) Allocate -> completer={}, expected={} "
           "(num_containers={})",
           i, i, alloc_task->GetCompleter(), expected_completer,
           num_containers);
      REQUIRE(alloc_task->GetCompleter() == expected_completer);

      // Generate test data
      std::vector<ctp::u8> write_data =
          fixture.generateTestData(k4KB, 0xCD + i);

      // Write data - allocate buffer and copy data
      auto write_buffer = CLIO_IPC->AllocateBuffer(write_data.size());
      REQUIRE_FALSE(write_buffer.IsNull());
      memcpy(write_buffer.ptr_, write_data.data(), write_data.size());

      auto write_task = client.AsyncWrite(
          pool_query, WrapBlock(block),
          write_buffer.shm_.template Cast<void>().template Cast<void>(),
          write_data.size());
      write_task.Wait();
      REQUIRE(write_task->return_code_ == 0);
      REQUIRE(write_task->bytes_written_ == write_data.size());

      // Verify write task completer
      REQUIRE(write_task->GetCompleter() == expected_completer);
      HLOG(kInfo, "Iteration {}: Write completed by container {} (expected={})",
           i, write_task->GetCompleter(), expected_completer);

      // Read data back - allocate buffer for reading
      auto read_buffer = CLIO_IPC->AllocateBuffer(k4KB);
      REQUIRE_FALSE(read_buffer.IsNull());

      auto read_task = client.AsyncRead(
          pool_query, WrapBlock(block),
          read_buffer.shm_.template Cast<void>().template Cast<void>(), k4KB);
      read_task.Wait();
      REQUIRE(read_task->return_code_ == 0);
      REQUIRE(read_task->bytes_read_ == write_data.size());

      // Verify read task completer
      REQUIRE(read_task->GetCompleter() == expected_completer);
      HLOG(kInfo, "Iteration {}: Read completed by container {} (expected={})",
           i, read_task->GetCompleter(), expected_completer);

      // Convert read data back to vector for verification
      std::vector<ctp::u8> read_data(read_task->bytes_read_);
      memcpy(read_data.data(), read_buffer.ptr_, read_task->bytes_read_);

      // Verify data matches
      for (size_t j = 0; j < write_data.size(); ++j) {
        REQUIRE(read_data[j] == write_data[j]);
      }

      // Free buffers
      CLIO_IPC->FreeBuffer(write_buffer);
      CLIO_IPC->FreeBuffer(read_buffer);

      HLOG(kInfo, "Iteration {}: Successfully wrote and read {} bytes", i,
           write_data.size());
    }
  }
}

TEST_CASE("bdev_async_operations", "[bdev][async][io]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kLargeFileSize));
  }

  SECTION("Async allocate, write, and read") {
    clio::run::PoolId custom_pool_id(104, 0);
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    // Run async operations using DirectHash for distributed execution
    for (int i = 0; i < 16; ++i) {
      auto pool_query = clio::run::PoolQuery::DirectHash(i);

      // Async allocate
      auto alloc_task = client.AsyncAllocateBlocks(pool_query, k64KB);
      alloc_task.Wait();
      REQUIRE(alloc_task->return_code_ == 0);
      REQUIRE(alloc_task->blocks_.size() > 0);
      clio::run::bdev::Block block = alloc_task->blocks_[0];

      // Prepare test data
      std::vector<ctp::u8> write_data =
          fixture.generateTestData(k64KB, 0xEF + i);

      // Async write - allocate buffer and copy data
      auto async_write_buffer = CLIO_IPC->AllocateBuffer(write_data.size());
      REQUIRE_FALSE(async_write_buffer.IsNull());
      memcpy(async_write_buffer.ptr_, write_data.data(), write_data.size());

      auto write_task = client.AsyncWrite(
          pool_query, WrapBlock(block),
          async_write_buffer.shm_.template Cast<void>().template Cast<void>(),
          write_data.size());
      write_task.Wait();
      REQUIRE(write_task->return_code_ == 0);
      REQUIRE(write_task->bytes_written_ == write_data.size());

      // Async read - allocate buffer for reading
      auto async_read_buffer = CLIO_IPC->AllocateBuffer(k64KB);
      REQUIRE_FALSE(async_read_buffer.IsNull());

      auto read_task = client.AsyncRead(
          pool_query, WrapBlock(block),
          async_read_buffer.shm_.template Cast<void>().template Cast<void>(),
          k64KB);
      read_task.Wait();
      REQUIRE(read_task->return_code_ == 0);
      REQUIRE(read_task->bytes_read_ == write_data.size());

      // Verify data - copy from buffer to check
      std::vector<ctp::u8> async_read_data(read_task->bytes_read_);
      memcpy(async_read_data.data(), async_read_buffer.ptr_,
             read_task->bytes_read_);

      REQUIRE(async_read_data.size() == write_data.size());
      for (size_t j = 0; j < write_data.size(); ++j) {
        REQUIRE(async_read_data[j] == write_data[j]);
      }

      // Free buffers
      CLIO_IPC->FreeBuffer(async_write_buffer);
      CLIO_IPC->FreeBuffer(async_read_buffer);

      HLOG(kInfo,
           "Iteration {}: Successfully completed async allocate/write/read "
           "cycle",
           i);
    }
  }
}

TEST_CASE("bdev_performance_metrics", "[bdev][performance][metrics]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kLargeFileSize));
  }

  SECTION("Track performance metrics during operations") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kLargeFileSize));

    clio::run::PoolId custom_pool_id(105, 0);
    clio::run::bdev::Client client(custom_pool_id);

    // Use Broadcast to ensure fresh pool creation with current file
    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Broadcast(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);

    // Get initial stats
    clio::run::u64 initial_remaining;
    auto stats_task = client.AsyncGetStats();
    stats_task.Wait();
    HLOG(kInfo, "Test: GetStats return_code={}, remaining_size={}",
         stats_task->GetReturnCode(), stats_task->remaining_size_);
    clio::run::bdev::PerfMetrics initial_metrics = stats_task->metrics_;
    initial_remaining = stats_task->remaining_size_;

    HLOG(kInfo, "Test: Got initial_remaining={}", initial_remaining);
    REQUIRE(initial_remaining > 0);
    REQUIRE(initial_metrics.read_bandwidth_mbps_ >= 0.0);
    REQUIRE(initial_metrics.write_bandwidth_mbps_ >= 0.0);

    // Perform I/O operations using DirectHash for distributed execution
    for (int i = 0; i < 16; ++i) {
      auto pool_query = clio::run::PoolQuery::DirectHash(i);

      // Allocate blocks
      auto alloc_task1 = client.AsyncAllocateBlocks(pool_query, k1MB);
      alloc_task1.Wait();
      REQUIRE(alloc_task1->return_code_ == 0);
      REQUIRE(alloc_task1->blocks_.size() > 0);
      clio::run::bdev::Block block1 = alloc_task1->blocks_[0];

      auto alloc_task2 = client.AsyncAllocateBlocks(pool_query, k256KB);
      alloc_task2.Wait();
      REQUIRE(alloc_task2->return_code_ == 0);
      REQUIRE(alloc_task2->blocks_.size() > 0);
      clio::run::bdev::Block block2 = alloc_task2->blocks_[0];

      std::vector<ctp::u8> data1 = fixture.generateTestData(k1MB, 0x12 + i);
      std::vector<ctp::u8> data2 = fixture.generateTestData(k256KB, 0x34 + i);

      // Allocate buffers for data1 write
      auto data1_write_buffer = CLIO_IPC->AllocateBuffer(data1.size());
      REQUIRE_FALSE(data1_write_buffer.IsNull());
      memcpy(data1_write_buffer.ptr_, data1.data(), data1.size());

      auto write_task1 = client.AsyncWrite(
          pool_query, WrapBlock(block1),
          data1_write_buffer.shm_.template Cast<void>().template Cast<void>(),
          data1.size());
      write_task1.Wait();
      REQUIRE(write_task1->return_code_ == 0);

      // Allocate buffers for data2 write
      auto data2_write_buffer = CLIO_IPC->AllocateBuffer(data2.size());
      REQUIRE_FALSE(data2_write_buffer.IsNull());
      memcpy(data2_write_buffer.ptr_, data2.data(), data2.size());

      auto write_task2 = client.AsyncWrite(
          pool_query, WrapBlock(block2),
          data2_write_buffer.shm_.template Cast<void>().template Cast<void>(),
          data2.size());
      write_task2.Wait();
      REQUIRE(write_task2->return_code_ == 0);

      // Allocate buffers for reads
      auto data1_read_buffer = CLIO_IPC->AllocateBuffer(k1MB);
      REQUIRE_FALSE(data1_read_buffer.IsNull());

      auto read_task1 = client.AsyncRead(
          pool_query, WrapBlock(block1),
          data1_read_buffer.shm_.template Cast<void>().template Cast<void>(),
          k1MB);
      read_task1.Wait();
      REQUIRE(read_task1->return_code_ == 0);

      auto data2_read_buffer = CLIO_IPC->AllocateBuffer(k256KB);
      REQUIRE_FALSE(data2_read_buffer.IsNull());

      auto read_task2 = client.AsyncRead(
          pool_query, WrapBlock(block2),
          data2_read_buffer.shm_.template Cast<void>().template Cast<void>(),
          k256KB);
      read_task2.Wait();
      REQUIRE(read_task2->return_code_ == 0);

      // Free buffers
      CLIO_IPC->FreeBuffer(data1_write_buffer);
      CLIO_IPC->FreeBuffer(data2_write_buffer);
      CLIO_IPC->FreeBuffer(data1_read_buffer);
      CLIO_IPC->FreeBuffer(data2_read_buffer);

      HLOG(kInfo, "Iteration {}: Completed I/O operations", i);
    }

    // Get updated stats
    clio::run::u64 final_remaining;
    clio::run::bdev::PerfMetrics final_metrics =
        BdevChimodFixture::GetStatsAsync(client, final_remaining);

    // Remaining space should have decreased
    REQUIRE(final_remaining < initial_remaining);

    // Performance metrics should be updated (may be zero for very fast
    // operations)
    REQUIRE(final_metrics.read_bandwidth_mbps_ >= 0.0);
    REQUIRE(final_metrics.write_bandwidth_mbps_ >= 0.0);
    REQUIRE(final_metrics.iops_ >= 0.0);

    HLOG(kInfo, "Initial remaining: {} bytes, Final remaining: {} bytes",
         initial_remaining, final_remaining);
    HLOG(kInfo, "Read BW: {} MB/s", final_metrics.read_bandwidth_mbps_);
    HLOG(kInfo, "Write BW: {} MB/s", final_metrics.write_bandwidth_mbps_);
    HLOG(kInfo, "IOPS: {}", final_metrics.iops_);
  }
}

// Full-chain drive-failure prediction integration test.
//
// Exercises the real production path end to end: a live bdev's Monitor("stats")
// entry point collects device health statistics, derives the drive type, and
// calls the local ML prediction server, which loads the trained LightGBM models
// and runs a real inference; the resulting failure_prediction is packed back
// into the Monitor payload that this C++ driver receives and asserts on.
//
// This requires the Python prediction server to be running with the trained
// models and CLIO_PREDICT_URL pointing at it — the run_bdev_prediction_
// integration.sh driver sets that up. When run outside that harness (e.g. the
// ordinary bdev suite, with no server), the test no-ops so it never fails a
// plain build.
TEST_CASE("bdev_failure_prediction_integration", "[bdev][prediction][integration]") {
  const char *predict_url = std::getenv("CLIO_PREDICT_URL");
  if (predict_url == nullptr || *predict_url == '\0') {
    HLOG(kInfo,
         "CLIO_PREDICT_URL unset; skipping live bdev->model integration "
         "(run via run_bdev_prediction_integration.sh)");
    return;
  }

  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Name the pool with "hdd" so DeriveDriveType routes to the HDD model.
  clio::run::PoolId custom_pool_id(9137, 0);
  std::string pool_name = "hdd_pred_" + std::to_string(getpid());
  clio::run::bdev::Client client(custom_pool_id);
  bool created = BdevChimodFixture::CreateBdevAsync(
      client, clio::run::PoolQuery::Broadcast(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, 4 * 1024 * 1024);
  REQUIRE(created);

  // Publish synthetic SMART device statistics where GetDeviceHealthStats(pool_name)
  // will read them: it derives /tmp/iowarp_hw_health_<name>.json from the pool
  // name. These are the "device statistics" the runtime collects and feeds to
  // the model for inference.
  std::string health_path = "/tmp/iowarp_hw_health_" + pool_name + ".json";
  const std::string health_json =
      "{\"smart_5_raw\": 24, \"smart_187_raw\": 5, \"smart_197_raw\": 2, "
      "\"smart_198_raw\": 1, \"smart_9_raw\": 13000}";
  {
    std::ofstream hf(health_path);
    REQUIRE(hf.is_open());
    hf << health_json;
  }

  // Production entry point: collect health -> derive type -> call live model.
  auto monitor_task = client.AsyncMonitor(clio::run::PoolQuery::Local(), "stats");
  monitor_task.Wait();
  REQUIRE_FALSE(monitor_task->results_.empty());

  // msgpack packs the device_health / failure_prediction JSON strings as raw
  // bytes, so the JSON text is embedded verbatim in the payload. Assert on it
  // to prove the whole chain fired.
  bool checked_any = false;
  for (const auto &[node_id, result] : monitor_task->results_) {
    HLOG(kInfo, "bdev Monitor(stats) payload from node {}: {} bytes", node_id,
         result.size());

    // (1) Device statistics were collected and embedded (our injected marker).
    REQUIRE(result.find("device_health") != std::string::npos);
    REQUIRE(result.find("smart_5_raw") != std::string::npos);

    // (2) The live model produced a real inference that round-tripped back
    //     through the bdev Monitor payload.
    REQUIRE(result.find("failure_prediction") != std::string::npos);
    REQUIRE(result.find("failure_probability") != std::string::npos);
    REQUIRE(result.find("model_used") != std::string::npos);

    // (3) Not the graceful-degradation fallback (server was genuinely reached).
    REQUIRE(result.find("unreachable") == std::string::npos);
    checked_any = true;
  }
  REQUIRE(checked_any);

  std::error_code ec;
  std::filesystem::remove(health_path, ec);
}

TEST_CASE("bdev_set_lifespan_overrides_stats", "[bdev][health][ttl]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kDefaultFileSize));

  clio::run::PoolId custom_pool_id(9141, 0);
  clio::run::bdev::Client client(custom_pool_id);
  bool created = BdevChimodFixture::CreateBdevAsync(
      client, clio::run::PoolQuery::Broadcast(), fixture.getTestFile(),
      custom_pool_id, clio::run::bdev::BdevType::kFile);
  REQUIRE(created);

  auto set_lifespan = client.AsyncSetLifespan(clio::run::PoolQuery::Local(), 3);
  set_lifespan.Wait();
  REQUIRE(set_lifespan->GetReturnCode() == 0);

  clio::run::u64 remaining_size = 0;
  auto stats_task = client.AsyncGetStats();
  stats_task.Wait();
  remaining_size = stats_task->remaining_size_;

  REQUIRE(stats_task->predicted_ttl_days_ == 3);
  REQUIRE(remaining_size > 0);

  HLOG(kInfo, "Injected bdev lifespan: {} days", stats_task->predicted_ttl_days_);
}

TEST_CASE("bdev_parse_days_remaining", "[bdev][health][ttl]") {
  using clio::run::bdev::kHealthyTtlDays;
  using clio::run::bdev::ParseDaysRemaining;

  // A reply without the key (server unreachable) must not produce a value,
  // so the poll thread keeps an injected / last-known TTL.
  REQUIRE_FALSE(ParseDaysRemaining("").has_value());
  REQUIRE_FALSE(ParseDaysRemaining("{}").has_value());
  REQUIRE_FALSE(ParseDaysRemaining(
      "{\"error\": \"Prediction server unreachable: Host not found\"}")
      .has_value());

  // Integer values, with and without whitespace around the colon.
  REQUIRE(ParseDaysRemaining("{\"days_remaining\": 42}") == 42u);
  REQUIRE(ParseDaysRemaining("{\"days_remaining\":7,\"x\":1}") == 7u);
  REQUIRE(ParseDaysRemaining("{\"days_remaining\" :  0}") == 0u);

  // null means healthy; anything unparseable is treated as healthy too.
  REQUIRE(ParseDaysRemaining("{\"days_remaining\": null}") == kHealthyTtlDays);
  REQUIRE(ParseDaysRemaining("{\"days_remaining\": \"soon\"}") ==
          kHealthyTtlDays);
  REQUIRE(ParseDaysRemaining("{\"days_remaining\": -3}") == kHealthyTtlDays);
  REQUIRE(ParseDaysRemaining("\"days_remaining\":") == kHealthyTtlDays);
  REQUIRE(ParseDaysRemaining("\"days_remaining\": nul") == kHealthyTtlDays);
}

TEST_CASE("bdev_error_conditions", "[bdev][error][edge_cases]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(fixture.createTestFile(kDefaultFileSize));
  }

  SECTION("Handle invalid file paths") {
    clio::run::PoolId custom_pool_id(106, 0);
    clio::run::bdev::Client client(custom_pool_id);

    // Try to create with non-existent file
    auto create_task = client.AsyncCreate(
        clio::run::PoolQuery::Broadcast(), "/nonexistent/path/file.dat",
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    create_task.Wait();
    REQUIRE(create_task->return_code_ != 0);  // Should fail

    HLOG(kInfo, "Correctly handled invalid file path");
  }
}

//==============================================================================
// RAM BACKEND TESTS
//==============================================================================

TEST_CASE("bdev_ram_container_creation", "[bdev][ram][create]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Create bdev client for RAM backend
  clio::run::PoolId custom_pool_id(8001, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  // Create RAM-based bdev container (1MB)
  const clio::run::u64 ram_size = 1024 * 1024;
  std::string pool_name =
      "ram_test_" + std::to_string(getpid()) + "_" + std::to_string(8001);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);

  std::this_thread::sleep_for(100ms);

  HLOG(kInfo, "RAM backend container created successfully with size: {} bytes",
       ram_size);
}

TEST_CASE("bdev_ram_allocation_and_io", "[bdev][ram][io]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Create bdev client for RAM backend
  clio::run::PoolId custom_pool_id(8002, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  // Create RAM-based bdev container (1MB)
  const clio::run::u64 ram_size = 1024 * 1024;
  std::string pool_name =
      "ram_test_" + std::to_string(getpid()) + "_" + std::to_string(8002);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  // Run I/O operations using DirectHash for distributed execution
  for (int i = 0; i < 16; ++i) {
    auto pool_query = clio::run::PoolQuery::DirectHash(i);

    // Allocate a 4KB block
    auto alloc_task = bdev_client.AsyncAllocateBlocks(pool_query, k4KB);
    alloc_task.Wait();
    REQUIRE(alloc_task->return_code_ == 0);
    REQUIRE(alloc_task->blocks_.size() > 0);
    clio::run::bdev::Block block = alloc_task->blocks_[0];
    REQUIRE(block.size_ == k4KB);
    REQUIRE(block.offset_ < ram_size);

    // Verify that completer_ is set (can be 0, which is a valid container ID)
    clio::run::ContainerId completer = alloc_task->GetCompleter();
    HLOG(kInfo, "Iteration {}: Task completed by container {}", i, completer);

    // Prepare test data with pattern
    std::vector<ctp::u8> write_data(k4KB);
    for (size_t j = 0; j < write_data.size(); ++j) {
      write_data[j] = static_cast<ctp::u8>((j + 0xAB + i) % 256);
    }

    // Write data to RAM - allocate buffer and copy data
    auto write_buffer = CLIO_IPC->AllocateBuffer(write_data.size());
    REQUIRE_FALSE(write_buffer.IsNull());
    memcpy(write_buffer.ptr_, write_data.data(), write_data.size());

    auto write_task = bdev_client.AsyncWrite(
        pool_query, WrapBlock(block),
        write_buffer.shm_.template Cast<void>().template Cast<void>(),
        write_data.size());
    write_task.Wait();
    REQUIRE(write_task->return_code_ == 0);
    REQUIRE(write_task->bytes_written_ == k4KB);

    // Read data back from RAM - allocate buffer for reading
    auto read_buffer = CLIO_IPC->AllocateBuffer(k4KB);
    REQUIRE_FALSE(read_buffer.IsNull());

    auto read_task = bdev_client.AsyncRead(
        pool_query, WrapBlock(block),
        read_buffer.shm_.template Cast<void>().template Cast<void>(), k4KB);
    read_task.Wait();
    REQUIRE(read_task->return_code_ == 0);
    REQUIRE(read_task->bytes_read_ == k4KB);

    // Convert read data back to vector for verification
    std::vector<ctp::u8> read_data(read_task->bytes_read_);
    memcpy(read_data.data(), read_buffer.ptr_, read_task->bytes_read_);

    // Verify data integrity
    bool data_matches =
        std::equal(write_data.begin(), write_data.end(), read_data.begin());
    REQUIRE(data_matches);

    // Free buffers
    CLIO_IPC->FreeBuffer(write_buffer);
    CLIO_IPC->FreeBuffer(read_buffer);

    // Free the block
    std::vector<clio::run::bdev::Block> free_blocks;
    free_blocks.push_back(block);
    auto free_task = bdev_client.AsyncFreeBlocks(pool_query, free_blocks);
    free_task.Wait();
    REQUIRE(free_task->return_code_ == 0);

    HLOG(kInfo,
         "Iteration {}: RAM backend I/O operations completed successfully", i);
  }
}

// Phase one of an unplug (kDestroyPoolQuiesceOnly) runs bdev Destroy and
// leaves the pool routable until phase two. Operations that reach it in
// between must fail cleanly; they used to dereference the released transport
// and take the runtime down.
TEST_CASE("bdev_ram_ops_after_quiesce_fail_cleanly", "[bdev][ram][destroy]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  std::this_thread::sleep_for(100ms);

  clio::run::PoolId pool_id(8003, 0);
  clio::run::bdev::Client bdev_client(pool_id);
  const clio::run::u64 ram_size = 1024 * 1024;
  std::string pool_name =
      "ram_test_" + std::to_string(getpid()) + "_" + std::to_string(8003);
  REQUIRE(BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, pool_id,
      clio::run::bdev::BdevType::kRam, ram_size));
  std::this_thread::sleep_for(100ms);

  auto alloc = bdev_client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), k4KB);
  alloc.Wait();
  REQUIRE(alloc->return_code_ == 0);
  REQUIRE(alloc->blocks_.size() > 0);
  clio::run::bdev::Block block = alloc->blocks_[0];

  clio::run::admin::Client admin(clio::run::kAdminPoolId);
  auto quiesce = admin.AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id,
                                        clio::run::admin::kDestroyPoolQuiesceOnly);
  quiesce.Wait();
  REQUIRE(quiesce->GetReturnCode() == 0);

  auto alloc_after =
      bdev_client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), k4KB);
  alloc_after.Wait();
  REQUIRE(alloc_after->return_code_ != 0);

  auto buffer = CLIO_IPC->AllocateBuffer(k4KB);
  REQUIRE_FALSE(buffer.IsNull());
  auto write_after = bdev_client.AsyncWrite(
      clio::run::PoolQuery::Local(), WrapBlock(block),
      buffer.shm_.template Cast<void>().template Cast<void>(), k4KB);
  write_after.Wait();
  REQUIRE(write_after->return_code_ != 0);
  REQUIRE(write_after->bytes_written_ == 0);

  auto read_after = bdev_client.AsyncRead(
      clio::run::PoolQuery::Local(), WrapBlock(block),
      buffer.shm_.template Cast<void>().template Cast<void>(), k4KB);
  read_after.Wait();
  REQUIRE(read_after->return_code_ != 0);
  REQUIRE(read_after->bytes_read_ == 0);
  CLIO_IPC->FreeBuffer(buffer);

  std::vector<clio::run::bdev::Block> free_blocks{block};
  auto free_after =
      bdev_client.AsyncFreeBlocks(clio::run::PoolQuery::Local(), free_blocks);
  free_after.Wait();
  REQUIRE(free_after->return_code_ != 0);

  auto remove =
      admin.AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id);
  remove.Wait();
  REQUIRE(remove->GetReturnCode() == 0);
}

TEST_CASE("bdev_pinned_allocation_and_io", "[bdev][pinned][io]") {
  // A kPinned pool routes to the same MemBdevTransport as kRam but backs its
  // pages with page-locked host memory (GpuApi::MallocHost). With a host source
  // buffer the copy still takes the synchronous CPU path, so this verifies that
  // pinned-page allocation, correctness, and the pinned free path all work — and
  // that kPinned is behaviourally identical to kRam for round-trip data.
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  std::this_thread::sleep_for(100ms);

  clio::run::PoolId custom_pool_id(8006, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  const clio::run::u64 pool_size = 1024 * 1024;  // 1 MiB
  std::string pool_name =
      "pinned_test_" + std::to_string(getpid()) + "_" + std::to_string(8006);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kPinned, pool_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  auto pool_query = clio::run::PoolQuery::DirectHash(0);

  // --- Round-trip correctness through a pinned page ---
  auto alloc_task = bdev_client.AsyncAllocateBlocks(pool_query, k4KB);
  alloc_task.Wait();
  REQUIRE(alloc_task->return_code_ == 0);
  REQUIRE(alloc_task->blocks_.size() > 0);
  clio::run::bdev::Block block = alloc_task->blocks_[0];
  REQUIRE(block.size_ == k4KB);

  std::vector<ctp::u8> write_data(k4KB);
  for (size_t j = 0; j < write_data.size(); ++j) {
    write_data[j] = static_cast<ctp::u8>((j * 7 + 0x5C) % 256);
  }

  auto write_buffer = CLIO_IPC->AllocateBuffer(write_data.size());
  REQUIRE_FALSE(write_buffer.IsNull());
  memcpy(write_buffer.ptr_, write_data.data(), write_data.size());
  auto write_task = bdev_client.AsyncWrite(
      pool_query, WrapBlock(block),
      write_buffer.shm_.template Cast<void>(), write_data.size());
  write_task.Wait();
  REQUIRE(write_task->return_code_ == 0);
  REQUIRE(write_task->bytes_written_ == k4KB);

  auto read_buffer = CLIO_IPC->AllocateBuffer(k4KB);
  REQUIRE_FALSE(read_buffer.IsNull());
  auto read_task = bdev_client.AsyncRead(
      pool_query, WrapBlock(block),
      read_buffer.shm_.template Cast<void>(), k4KB);
  read_task.Wait();
  REQUIRE(read_task->return_code_ == 0);
  REQUIRE(read_task->bytes_read_ == k4KB);

  std::vector<ctp::u8> read_data(read_task->bytes_read_);
  memcpy(read_data.data(), read_buffer.ptr_, read_task->bytes_read_);
  REQUIRE(std::equal(write_data.begin(), write_data.end(), read_data.begin()));

  // --- Edge case: reading a never-written block ---
  auto alloc_task2 = bdev_client.AsyncAllocateBlocks(pool_query, k4KB);
  alloc_task2.Wait();
  REQUIRE(alloc_task2->return_code_ == 0);
  REQUIRE(alloc_task2->blocks_.size() > 0);
  clio::run::bdev::Block fresh_block = alloc_task2->blocks_[0];

  auto zero_buffer = CLIO_IPC->AllocateBuffer(k4KB);
  REQUIRE_FALSE(zero_buffer.IsNull());
  memset(zero_buffer.ptr_, 0xEE, k4KB);  // poison so a missing read is visible
  auto zero_read = bdev_client.AsyncRead(
      pool_query, WrapBlock(fresh_block),
      zero_buffer.shm_.template Cast<void>(), k4KB);
  zero_read.Wait();
  REQUIRE(zero_read->return_code_ == 0);
  REQUIRE(zero_read->bytes_read_ == k4KB);
#if defined(__linux__)
  // A never-written region reads back as zeros only where the OS hands out
  // zeroed pages on first touch (Linux). The transport backs pages with
  // un-zeroed `new char[]` and only explicitly zero-fills reads of pages that
  // were never allocated, so this is not guaranteed on Windows/macOS — assert
  // it on Linux only rather than treating it as a cross-platform contract.
  std::vector<ctp::u8> zeros(k4KB);
  memcpy(zeros.data(), zero_buffer.ptr_, k4KB);
  bool all_zero = std::all_of(zeros.begin(), zeros.end(),
                              [](ctp::u8 b) { return b == 0; });
  REQUIRE(all_zero);
#endif

  CLIO_IPC->FreeBuffer(write_buffer);
  CLIO_IPC->FreeBuffer(read_buffer);
  CLIO_IPC->FreeBuffer(zero_buffer);

  std::vector<clio::run::bdev::Block> free_blocks{block, fresh_block};
  auto free_task = bdev_client.AsyncFreeBlocks(pool_query, free_blocks);
  free_task.Wait();
  REQUIRE(free_task->return_code_ == 0);
}

TEST_CASE("bdev_ram_large_blocks", "[bdev][ram][large]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Create bdev client for RAM backend
  clio::run::PoolId custom_pool_id(8003, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  // Create RAM-based bdev container (32MB to accommodate multiple 1MB
  // allocations)
  const clio::run::u64 ram_size = 32 * 1024 * 1024;
  std::string pool_name =
      "ram_test_" + std::to_string(getpid()) + "_" + std::to_string(8003);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  // Test different block sizes using DirectHash for distributed execution
  std::vector<clio::run::u64> block_sizes = {k4KB, k64KB, k256KB, k1MB};

  for (clio::run::u64 block_size : block_sizes) {
    HLOG(kInfo, "Testing RAM backend with block size: {} bytes", block_size);

    for (int i = 0; i < 16; ++i) {
      auto pool_query = clio::run::PoolQuery::DirectHash(i);

      // Allocate block
      auto alloc_task = bdev_client.AsyncAllocateBlocks(pool_query, block_size);
      alloc_task.Wait();
      REQUIRE(alloc_task->return_code_ == 0);
      REQUIRE(alloc_task->blocks_.size() > 0);

      // Convert ctp::ipc::vector to std::vector for validation
      std::vector<clio::run::bdev::Block> blocks;
      for (size_t j = 0; j < alloc_task->blocks_.size(); ++j) {
        blocks.push_back(alloc_task->blocks_[j]);
      }

      REQUIRE(fixture.validateBlockAllocation(blocks, block_size));
      HLOG(kInfo, "Allocated {} blocks for requested size = {}", blocks.size(),
           block_size);

      // Create test pattern
      std::vector<ctp::u8> test_data(block_size);
      for (size_t j = 0; j < test_data.size(); j += 1024) {
        test_data[j] = static_cast<ctp::u8>(((j / 1024) + i) % 256);
      }

      // Write and read - allocate buffers
      auto test_write_buffer = CLIO_IPC->AllocateBuffer(test_data.size());
      REQUIRE_FALSE(test_write_buffer.IsNull());
      memcpy(test_write_buffer.ptr_, test_data.data(), test_data.size());

      // Pass all allocated blocks to Write
      auto write_task = bdev_client.AsyncWrite(
          pool_query, ConvertBlocks(blocks),
          test_write_buffer.shm_.template Cast<void>().template Cast<void>(),
          test_data.size());
      write_task.Wait();
      REQUIRE(write_task->return_code_ == 0);
      REQUIRE(write_task->bytes_written_ == block_size);

      auto test_read_buffer = CLIO_IPC->AllocateBuffer(block_size);
      REQUIRE_FALSE(test_read_buffer.IsNull());

      // Pass all allocated blocks to Read
      auto read_task = bdev_client.AsyncRead(
          pool_query, ConvertBlocks(blocks),
          test_read_buffer.shm_.template Cast<void>().template Cast<void>(),
          block_size);
      read_task.Wait();
      REQUIRE(read_task->return_code_ == 0);
      REQUIRE(read_task->bytes_read_ == block_size);

      // Convert read data back to vector for verification
      std::vector<ctp::u8> read_data(read_task->bytes_read_);
      memcpy(read_data.data(), test_read_buffer.ptr_, read_task->bytes_read_);

      // Verify critical points in the data
      for (size_t j = 0; j < read_data.size(); j += 1024) {
        REQUIRE(read_data[j] == test_data[j]);
      }

      // Free buffers
      CLIO_IPC->FreeBuffer(test_write_buffer);
      CLIO_IPC->FreeBuffer(test_read_buffer);

      // Free all allocated blocks
      auto free_task = bdev_client.AsyncFreeBlocks(pool_query, blocks);
      free_task.Wait();
      REQUIRE(free_task->return_code_ == 0);
    }
  }

  HLOG(kInfo, "RAM backend large block tests completed");
}

TEST_CASE("bdev_ram_bounds_checking", "[bdev][ram][bounds]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Create bdev client for RAM backend
  clio::run::PoolId custom_pool_id(8005, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  // Create small RAM-based bdev container (64KB)
  const clio::run::u64 ram_size = 64 * 1024;
  std::string pool_name =
      "ram_test_" + std::to_string(getpid()) + "_" + std::to_string(8005);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  // Test bounds checking using DirectHash for distributed execution
  for (int i = 0; i < 16; ++i) {
    auto pool_query = clio::run::PoolQuery::DirectHash(i);

    // Create a block that would go beyond bounds
    clio::run::bdev::Block out_of_bounds_block;
    out_of_bounds_block.offset_ = ram_size - 1024;  // Near end of buffer
    out_of_bounds_block.size_ = 2048;               // Extends beyond buffer
    out_of_bounds_block.block_type_ = 0;

    // Prepare test data
    std::vector<ctp::u8> test_data(2048, 0xEF + i);

    // Write should fail with bounds check - allocate buffer
    auto error_write_buffer = CLIO_IPC->AllocateBuffer(test_data.size());
    REQUIRE_FALSE(error_write_buffer.IsNull());
    memcpy(error_write_buffer.ptr_, test_data.data(), test_data.size());

    auto write_task = bdev_client.AsyncWrite(
        pool_query, WrapBlock(out_of_bounds_block),
        error_write_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_data.size());
    write_task.Wait();
    REQUIRE(write_task->bytes_written_ == 0);  // Should fail

    // Read should also fail with bounds check - allocate buffer
    auto error_read_buffer = CLIO_IPC->AllocateBuffer(2048);
    REQUIRE_FALSE(error_read_buffer.IsNull());

    auto read_task = bdev_client.AsyncRead(
        pool_query, WrapBlock(out_of_bounds_block),
        error_read_buffer.shm_.template Cast<void>().template Cast<void>(),
        2048);
    read_task.Wait();
    REQUIRE(read_task->bytes_read_ == 0);  // Should fail

    // Convert read data back to vector (should be empty due to error)
    std::vector<ctp::u8> read_data(read_task->bytes_read_);
    if (read_task->bytes_read_ > 0) {
      memcpy(read_data.data(), error_read_buffer.ptr_, read_task->bytes_read_);
    }
    REQUIRE(read_data.empty());  // Should fail

    // Free buffers
    CLIO_IPC->FreeBuffer(error_write_buffer);
    CLIO_IPC->FreeBuffer(error_read_buffer);

    HLOG(kInfo, "Iteration {}: RAM backend bounds checking working correctly",
         i);
  }
}

//==============================================================================
// FILE BACKEND TESTS (Enhanced)
//==============================================================================

TEST_CASE("bdev_file_vs_ram_comparison", "[bdev][file][ram][comparison]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kDefaultFileSize));

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Create two bdev clients - one for file, one for RAM
  clio::run::PoolId file_pool_id(8006, 0);
  clio::run::PoolId ram_pool_id(8007, 0);
  clio::run::bdev::Client file_client(file_pool_id);
  clio::run::bdev::Client ram_client(ram_pool_id);

  // Create file-based container
  bool file_success = BdevChimodFixture::CreateBdevAsync(
      file_client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
      file_pool_id, clio::run::bdev::BdevType::kFile);
  REQUIRE(file_success);
  std::this_thread::sleep_for(100ms);

  // Create RAM-based container (same size as file)
  std::string ram_pool_name =
      "ram_comparison_" + std::to_string(getpid()) + "_" + std::to_string(8007);
  bool ram_success = BdevChimodFixture::CreateBdevAsync(
      ram_client, clio::run::PoolQuery::Dynamic(), ram_pool_name, ram_pool_id,
      clio::run::bdev::BdevType::kRam, kDefaultFileSize);
  REQUIRE(ram_success);
  std::this_thread::sleep_for(100ms);

  // Test same operations on both backends using DirectHash for distributed
  // execution
  const clio::run::u64 test_size = k64KB;

  for (int i = 0; i < 16; ++i) {
    auto pool_query = clio::run::PoolQuery::DirectHash(i);

    // Allocate blocks on both
    auto file_alloc_task =
        file_client.AsyncAllocateBlocks(pool_query, test_size);
    file_alloc_task.Wait();
    REQUIRE(file_alloc_task->return_code_ == 0);
    REQUIRE(file_alloc_task->blocks_.size() > 0);
    clio::run::bdev::Block file_block = file_alloc_task->blocks_[0];

    auto ram_alloc_task = ram_client.AsyncAllocateBlocks(pool_query, test_size);
    ram_alloc_task.Wait();
    REQUIRE(ram_alloc_task->return_code_ == 0);
    REQUIRE(ram_alloc_task->blocks_.size() > 0);
    clio::run::bdev::Block ram_block = ram_alloc_task->blocks_[0];

    REQUIRE(file_block.size_ == test_size);
    REQUIRE(ram_block.size_ == test_size);

    // Create identical test data
    std::vector<ctp::u8> test_data(test_size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, 255);

    for (size_t j = 0; j < test_data.size(); ++j) {
      test_data[j] = static_cast<ctp::u8>(dis(gen));
    }

    // Allocate buffer for file write
    auto file_write_buffer = CLIO_IPC->AllocateBuffer(test_data.size());
    REQUIRE_FALSE(file_write_buffer.IsNull());
    memcpy(file_write_buffer.ptr_, test_data.data(), test_data.size());

    // Write to file backend and measure time
    auto file_write_start = std::chrono::high_resolution_clock::now();
    auto file_write_task = file_client.AsyncWrite(
        pool_query, WrapBlock(file_block),
        file_write_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_data.size());
    file_write_task.Wait();
    auto file_write_end = std::chrono::high_resolution_clock::now();

    REQUIRE(file_write_task->return_code_ == 0);
    REQUIRE(file_write_task->bytes_written_ == test_size);

    // Allocate buffer for ram write
    auto ram_write_buffer = CLIO_IPC->AllocateBuffer(test_data.size());
    REQUIRE_FALSE(ram_write_buffer.IsNull());
    memcpy(ram_write_buffer.ptr_, test_data.data(), test_data.size());

    auto ram_write_start = std::chrono::high_resolution_clock::now();
    auto ram_write_task = ram_client.AsyncWrite(
        pool_query, WrapBlock(ram_block),
        ram_write_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_data.size());
    ram_write_task.Wait();
    auto ram_write_end = std::chrono::high_resolution_clock::now();

    REQUIRE(ram_write_task->return_code_ == 0);
    REQUIRE(ram_write_task->bytes_written_ == test_size);

    // Allocate buffer for file read
    auto file_read_buffer = CLIO_IPC->AllocateBuffer(test_size);
    REQUIRE_FALSE(file_read_buffer.IsNull());

    // Read from file backend and measure time
    auto file_read_start = std::chrono::high_resolution_clock::now();
    auto file_read_task = file_client.AsyncRead(
        pool_query, WrapBlock(file_block),
        file_read_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_size);
    file_read_task.Wait();
    auto file_read_end = std::chrono::high_resolution_clock::now();

    REQUIRE(file_read_task->return_code_ == 0);
    REQUIRE(file_read_task->bytes_read_ == test_size);

    // Convert read data back to vector
    std::vector<ctp::u8> file_read_data(file_read_task->bytes_read_);
    memcpy(file_read_data.data(), file_read_buffer.ptr_,
           file_read_task->bytes_read_);

    // Allocate buffer for ram read
    auto ram_read_buffer = CLIO_IPC->AllocateBuffer(test_size);
    REQUIRE_FALSE(ram_read_buffer.IsNull());

    auto ram_read_start = std::chrono::high_resolution_clock::now();
    auto ram_read_task = ram_client.AsyncRead(
        pool_query, WrapBlock(ram_block),
        ram_read_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_size);
    ram_read_task.Wait();
    auto ram_read_end = std::chrono::high_resolution_clock::now();

    REQUIRE(ram_read_task->return_code_ == 0);
    REQUIRE(ram_read_task->bytes_read_ == test_size);

    // Convert read data back to vector
    std::vector<ctp::u8> ram_read_data(ram_read_task->bytes_read_);
    memcpy(ram_read_data.data(), ram_read_buffer.ptr_,
           ram_read_task->bytes_read_);

    REQUIRE(file_read_data.size() == test_size);
    REQUIRE(ram_read_data.size() == test_size);

    // Verify data integrity on both
    bool file_data_ok =
        std::equal(test_data.begin(), test_data.end(), file_read_data.begin());
    bool ram_data_ok =
        std::equal(test_data.begin(), test_data.end(), ram_read_data.begin());

    REQUIRE(file_data_ok);
    REQUIRE(ram_data_ok);

    // Calculate and compare performance
    auto file_write_time = std::chrono::duration<double, std::micro>(
        file_write_end - file_write_start);
    auto ram_write_time = std::chrono::duration<double, std::micro>(
        ram_write_end - ram_write_start);
    auto file_read_time = std::chrono::duration<double, std::micro>(
        file_read_end - file_read_start);
    auto ram_read_time = std::chrono::duration<double, std::micro>(
        ram_read_end - ram_read_start);

    HLOG(kInfo, "Iteration {} - Performance Comparison (64KB operations):", i);
    HLOG(kInfo, "  File Write: {} μs", file_write_time.count());
    HLOG(kInfo, "  RAM Write:  {} μs", ram_write_time.count());
    HLOG(kInfo, "  File Read:  {} μs", file_read_time.count());
    HLOG(kInfo, "  RAM Read:   {} μs", ram_read_time.count());

    // Note: In distributed mode with network overhead, RAM may not always be
    // faster than file due to serialization/network costs. We verify operations
    // complete successfully but don't enforce strict performance requirements
    // in distributed tests.

    // Free buffers
    CLIO_IPC->FreeBuffer(file_write_buffer);
    CLIO_IPC->FreeBuffer(ram_write_buffer);
    CLIO_IPC->FreeBuffer(file_read_buffer);
    CLIO_IPC->FreeBuffer(ram_read_buffer);

    // Clean up
    std::vector<clio::run::bdev::Block> file_free_blocks;
    file_free_blocks.push_back(file_block);
    auto file_free_task =
        file_client.AsyncFreeBlocks(pool_query, file_free_blocks);
    file_free_task.Wait();
    REQUIRE(file_free_task->return_code_ == 0);

    std::vector<clio::run::bdev::Block> ram_free_blocks;
    ram_free_blocks.push_back(ram_block);
    auto ram_free_task =
        ram_client.AsyncFreeBlocks(pool_query, ram_free_blocks);
    ram_free_task.Wait();
    REQUIRE(ram_free_task->return_code_ == 0);
  }
}

/**
 * Helper: runs the bdev file explicit backend write/read test.
 * Called by per-mode TEST_CASEs (SHM, TCP, IPC).
 * Each mode must run in a separate process because g_initialized
 * prevents re-initialization with a different CLIO_IPC_MODE.
 */
void run_bdev_file_explicit_backend_test(const char *mode_name) {
  HLOG(kInfo, "[bdev_file_explicit_backend_{}] TEST START", mode_name);
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kDefaultFileSize));

  std::this_thread::sleep_for(100ms);

  // Create bdev client with explicit file backend.
  // Pool ID is process-unique: the clio runtime daemon outlives a
  // single clio_run_bdev_chimod_tests invocation (the distributed test
  // runner does `docker exec` three times for shm/tcp/ipc against the
  // same daemon), and a hardcoded pool ID would let the second test
  // attach to the FIRST test's stale pool whose file has already been
  // unlinked by the prior fixture dtor — every read would then return
  // 0 bytes. Using pid + a per-mode salt makes each invocation own
  // its own pool. Major must fit u32 (PoolId(u32, u32)).
  unsigned mode_salt = (mode_name && mode_name[0]) ?
      static_cast<unsigned>(mode_name[0]) : 0u;
  clio::run::PoolId custom_pool_id(
      (8008u + (static_cast<unsigned>(getpid()) & 0xFFFFu) * 16u + mode_salt),
      0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  auto create_task = bdev_client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), fixture.getTestFile(), custom_pool_id,
      clio::run::bdev::BdevType::kFile, 0, 32, 4096);
  create_task.Wait();
  bdev_client.pool_id_ = create_task->new_pool_id_;
  bdev_client.return_code_ = create_task->return_code_;
  REQUIRE(create_task->GetReturnCode() == 0);
  std::this_thread::sleep_for(100ms);

  const clio::run::u32 num_containers = fixture.getNumContainers();
  HLOG(kInfo, "[bdev_file_explicit_backend_{}] num_containers={}",
       mode_name, num_containers);

  for (int i = 0; i < 16; ++i) {
    HLOG(kInfo, "[bdev_file_explicit_backend_{}] === ITERATION {} START ===",
         mode_name, i);
    auto pool_query = clio::run::PoolQuery::DirectHash(i);

    // Allocate block
    auto alloc_task = bdev_client.AsyncAllocateBlocks(pool_query, k4KB);
    alloc_task.Wait();
    REQUIRE(alloc_task->return_code_ == 0);
    REQUIRE(alloc_task->blocks_.size() > 0);
    clio::run::bdev::Block block = alloc_task->blocks_[0];
    REQUIRE(block.size_ == k4KB);

    // Write data
    std::vector<ctp::u8> test_data(k4KB, 0x42 + i);
    auto final_write_buffer = CLIO_IPC->AllocateBuffer(test_data.size());
    REQUIRE_FALSE(final_write_buffer.IsNull());
    memcpy(final_write_buffer.ptr_, test_data.data(), test_data.size());

    auto write_task = bdev_client.AsyncWrite(
        pool_query, WrapBlock(block),
        final_write_buffer.shm_.template Cast<void>().template Cast<void>(),
        test_data.size());
    write_task.Wait();
    REQUIRE(write_task->return_code_ == 0);
    REQUIRE(write_task->bytes_written_ == k4KB);

    // Read data back
    auto final_read_buffer = CLIO_IPC->AllocateBuffer(k4KB);
    REQUIRE_FALSE(final_read_buffer.IsNull());

    auto read_task = bdev_client.AsyncRead(
        pool_query, WrapBlock(block),
        final_read_buffer.shm_.template Cast<void>().template Cast<void>(),
        k4KB);
    read_task.Wait();
    REQUIRE(read_task->return_code_ == 0);
    REQUIRE(read_task->bytes_read_ == k4KB);

    // Verify data
    std::vector<ctp::u8> read_data(read_task->bytes_read_);
    memcpy(read_data.data(), final_read_buffer.ptr_, read_task->bytes_read_);
    bool data_ok =
        std::equal(test_data.begin(), test_data.end(), read_data.begin());
    HLOG(kInfo,
         "[bdev_file_explicit_backend_{}] Iteration {}: data_ok={}",
         mode_name, i, data_ok);
    REQUIRE(data_ok);

    // Free buffers
    CLIO_IPC->FreeBuffer(final_write_buffer);
    CLIO_IPC->FreeBuffer(final_read_buffer);

    // Free blocks
    std::vector<clio::run::bdev::Block> free_blocks;
    free_blocks.push_back(block);
    auto free_task = bdev_client.AsyncFreeBlocks(pool_query, free_blocks);
    free_task.Wait();
    REQUIRE(free_task->return_code_ == 0);

    HLOG(kInfo,
         "[bdev_file_explicit_backend_{}] === ITERATION {} COMPLETE ===",
         mode_name, i);
  }
  HLOG(kInfo,
       "[bdev_file_explicit_backend_{}] TEST COMPLETE - All 16 iterations "
       "passed",
       mode_name);
}

TEST_CASE("bdev_file_explicit_backend_shm", "[bdev][file][explicit][shm]") {
  const char* ipc_mode = clio::run::env::GetCompat("IPC_MODE");
  if (ipc_mode && std::string(ipc_mode) != "SHM" && std::string(ipc_mode) != "shm") {
    INFO("Skipping: CLIO_IPC_MODE=" + std::string(ipc_mode) + " (need SHM)");
    return;
  }
  ctp::SystemInfo::Setenv("CLIO_IPC_MODE", "SHM", 1);
  run_bdev_file_explicit_backend_test("shm");
}

TEST_CASE("bdev_file_explicit_backend_tcp", "[bdev][file][explicit][tcp]") {
  const char* ipc_mode = clio::run::env::GetCompat("IPC_MODE");
  if (ipc_mode && std::string(ipc_mode) != "TCP" && std::string(ipc_mode) != "tcp") {
    INFO("Skipping: CLIO_IPC_MODE=" + std::string(ipc_mode) + " (need TCP)");
    return;
  }
  ctp::SystemInfo::Setenv("CLIO_IPC_MODE", "TCP", 1);
  run_bdev_file_explicit_backend_test("tcp");
}

TEST_CASE("bdev_file_explicit_backend_ipc", "[bdev][file][explicit][ipc]") {
  const char* ipc_mode = clio::run::env::GetCompat("IPC_MODE");
  if (ipc_mode && std::string(ipc_mode) != "IPC" && std::string(ipc_mode) != "ipc") {
    INFO("Skipping: CLIO_IPC_MODE=" + std::string(ipc_mode) + " (need IPC)");
    return;
  }
  ctp::SystemInfo::Setenv("CLIO_IPC_MODE", "IPC", 1);
  run_bdev_file_explicit_backend_test("ipc");
}

TEST_CASE("bdev_error_conditions_enhanced", "[bdev][error][enhanced]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);

  // Admin client is automatically initialized via CLIO_ADMIN singleton
  std::this_thread::sleep_for(100ms);

  // Test 1: RAM backend without size specification
  {
    clio::run::PoolId custom_pool_id(8009, 0);
    clio::run::bdev::Client ram_client_no_size(custom_pool_id);

    // This should fail because RAM backend requires explicit size
    std::string pool_name = "ram_fail_test_" + std::to_string(getpid());
    bool creation_success = BdevChimodFixture::CreateBdevAsync(
        ram_client_no_size, clio::run::PoolQuery::Dynamic(), pool_name,
        custom_pool_id, clio::run::bdev::BdevType::kRam,
        0);  // Size 0 should fail
    std::this_thread::sleep_for(100ms);

    // Creation should fail for RAM backend with zero size
    bool creation_failed = !creation_success;

    // If creation didn't fail at the Create level, test allocation to see if
    // the container is invalid
    if (!creation_failed) {
      std::vector<clio::run::bdev::Block> blocks =
          BdevChimodFixture::AllocateBlocksAsync(ram_client_no_size,
                                                 clio::run::PoolQuery::Local(), k4KB);
      creation_failed = (blocks.size() == 0);  // Should be invalid block list
    }

    HLOG(kInfo, "RAM backend properly rejects zero size: {}",
         creation_failed ? "YES" : "NO");
  }

  // Test 2: File backend with non-existent file
  {
    clio::run::PoolId custom_pool_id(8010, 0);
    clio::run::bdev::Client file_client_bad_path(custom_pool_id);

    // This should fail because the file path doesn't exist
    bool creation_success = BdevChimodFixture::CreateBdevAsync(
        file_client_bad_path, clio::run::PoolQuery::Dynamic(),
        "/nonexistent/path/file.dat", custom_pool_id,
        clio::run::bdev::BdevType::kFile);
    std::this_thread::sleep_for(100ms);

    // Creation should fail for non-existent file path
    bool creation_failed = !creation_success;

    // If creation didn't fail at the Create level, test allocation to see if
    // the container is invalid
    if (!creation_failed) {
      std::vector<clio::run::bdev::Block> blocks =
          BdevChimodFixture::AllocateBlocksAsync(file_client_bad_path,
                                                 clio::run::PoolQuery::Local(), k4KB);
      creation_failed = (blocks.size() == 0);
    }

    HLOG(kInfo, "File backend properly handles bad path: {}",
         creation_failed ? "YES" : "NO");
  }
}

//==============================================================================
// PARALLEL OPERATIONS TESTS
//==============================================================================

TEST_CASE("bdev_parallel_io_operations", "[bdev][parallel][io]") {
  BdevChimodFixture fixture;

  SECTION("Setup") {
    REQUIRE(g_initialized);
    REQUIRE(
        fixture.createTestFile(100 * 1024 * 1024));  // 100MB for parallel ops
  }

  SECTION("Parallel allocate/write/free operations") {
    // Test configuration
    const size_t num_threads = 4;
    const size_t ops_per_thread = 100;
    const size_t io_size = 4096;  // 4KB I/O size

    // Create BDev container
    clio::run::PoolId custom_pool_id(200, 0);
    clio::run::bdev::Client client(custom_pool_id);

    bool success = BdevChimodFixture::CreateBdevAsync(
        client, clio::run::PoolQuery::Dynamic(), fixture.getTestFile(),
        custom_pool_id, clio::run::bdev::BdevType::kFile);
    REQUIRE(success);
    REQUIRE(client.GetReturnCode() == 0);

    HLOG(kInfo, "Starting parallel I/O operations test:");
    HLOG(kInfo, "  Threads: {}", num_threads);
    HLOG(kInfo, "  Operations per thread: {}", ops_per_thread);
    HLOG(kInfo, "  I/O size: {} bytes", io_size);
    HLOG(kInfo, "  Total operations: {}", num_threads * ops_per_thread);

    // Worker thread function using DirectHash for distributed execution
    auto worker_thread = [&](size_t thread_id) {
      // Create thread-local BDev client
      clio::run::bdev::Client thread_client(custom_pool_id);

      // Allocate write buffer in shared memory
      auto write_buffer = CLIO_IPC->AllocateBuffer(io_size);
      std::memset(write_buffer.ptr_, static_cast<int>(thread_id), io_size);

      // Perform I/O operations with DirectHash
      for (size_t i = 0; i < ops_per_thread; i++) {
        // Use DirectHash for distributed execution (cycle through hash values)
        auto pool_query = clio::run::PoolQuery::DirectHash(i % 16);

        // Allocate block
        auto alloc_task =
            thread_client.AsyncAllocateBlocks(pool_query, io_size);
        alloc_task.Wait();
        REQUIRE(alloc_task->return_code_ == 0);
        REQUIRE(alloc_task->blocks_.size() > 0);

        // Convert ctp::ipc::vector to std::vector for FreeBlocks
        std::vector<clio::run::bdev::Block> blocks;
        for (size_t i = 0; i < alloc_task->blocks_.size(); ++i) {
          blocks.push_back(alloc_task->blocks_[i]);
        }

        // Write data
        auto write_task = thread_client.AsyncWrite(
            pool_query, WrapBlock(blocks[0]),
            write_buffer.shm_.template Cast<void>().template Cast<void>(),
            io_size);
        write_task.Wait();
        HLOG(kInfo, "Write task: return code = {}, bytes written = {}",
             write_task->return_code_, write_task->bytes_written_);
        REQUIRE(write_task->return_code_ == 0);
        REQUIRE(write_task->bytes_written_ == io_size);

        // Free block
        auto free_task = thread_client.AsyncFreeBlocks(pool_query, blocks);
        free_task.Wait();
        REQUIRE(free_task->return_code_ == 0);
      }

      // Free buffer after all operations complete
      CLIO_IPC->FreeBuffer(write_buffer);
    };

    // Launch worker threads
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    auto start_time = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < num_threads; i++) {
      threads.emplace_back(worker_thread, i);
    }

    // Wait for all threads to complete
    for (auto& thread : threads) {
      thread.join();
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time);

    // Calculate and log statistics
    size_t total_ops = num_threads * ops_per_thread;
    double ops_per_sec = (total_ops * 1000.0) / elapsed.count();
    double bandwidth_mbps =
        (total_ops * io_size * 1000.0) / (elapsed.count() * 1024 * 1024);

    HLOG(kInfo, "Parallel I/O test completed:");
    HLOG(kInfo, "  Total time: {} ms", elapsed.count());
    HLOG(kInfo, "  IOPS: {:.0f} ops/sec", ops_per_sec);
    HLOG(kInfo, "  Bandwidth: {:.2f} MB/s", bandwidth_mbps);
    HLOG(kInfo, "  Avg latency: {:.3f} us/op",
         (elapsed.count() * 1000.0) / total_ops);

    // Verify all operations completed successfully
    REQUIRE(elapsed.count() > 0);
    REQUIRE(ops_per_sec > 0);
  }
}

//==============================================================================
// ALLOCATOR WAL (PERSISTENT ALLOCATOR STATE) TESTS
//==============================================================================
// These tests exercise the persistent allocator-state log (WAL). They use a
// FILE-backed bdev so written data survives a pool destroy, and a SECOND bdev
// pool pointing at the SAME data file + SAME alloc-log file to simulate
// recovery. Routed Local() so a single container owns the whole allocator.

namespace {

// Create a file bdev with an explicit alloc-log path. Returns success.
bool CreateBdevWithLog(clio::run::bdev::Client& client,
                       const std::string& data_file,
                       const clio::run::PoolId& pool_id,
                       const std::string& log_path,
                       clio::run::u64 total_size = 0) {
  auto create_task = client.AsyncCreate(
      clio::run::PoolQuery::Dynamic(), data_file, pool_id,
      clio::run::bdev::BdevType::kFile, total_size, 32, 4096,
      /*perf_metrics=*/nullptr, log_path);
  create_task.Wait();
  client.pool_id_ = create_task->new_pool_id_;
  client.return_code_ = create_task->return_code_;
  return create_task->GetReturnCode() == 0;
}

// Allocate one block of `size` via Local() routing.
clio::run::bdev::Block AllocOne(clio::run::bdev::Client& client,
                                clio::run::u64 size) {
  auto alloc_task =
      client.AsyncAllocateBlocks(clio::run::PoolQuery::Local(), size);
  alloc_task.Wait();
  REQUIRE(alloc_task->return_code_ == 0);
  REQUIRE(alloc_task->blocks_.size() > 0);
  return alloc_task->blocks_[0];
}

// Deterministically flush the allocator WAL to disk via a one-shot
// FlushAllocLog task (period 0). The PoolManager-level DestroyPool does not
// invoke the bdev container's Destroy handler, so we cannot rely on Destroy
// to persist buffered records — issue an explicit flush before destroying.
void FlushLog(clio::run::bdev::Client& client) {
  auto task = client.AsyncFlushAllocLog(clio::run::PoolQuery::Local(), /*period=*/0);
  task.Wait();
}

// Whether two [offset,size) ranges overlap.
bool RangesOverlap(clio::run::u64 a_off, clio::run::u64 a_size, clio::run::u64 b_off,
                   clio::run::u64 b_size) {
  return a_off < b_off + b_size && b_off < a_off + a_size;
}

}  // namespace

TEST_CASE("bdev_alloc_log_recover_no_collision",
          "[bdev][alloc_log][recover]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kLargeFileSize));

  const std::string log_path = fixture.getTestFile() + ".alog";
  ctp::SystemInfo::RemoveFile(log_path);

  // --- First pool: allocate several blocks, write known data ---
  std::vector<clio::run::bdev::Block> orig_blocks;
  std::vector<std::vector<ctp::u8>> orig_data;
  {
    clio::run::PoolId pool_id(9100, 0);
    clio::run::bdev::Client client(pool_id);
    REQUIRE(CreateBdevWithLog(client, fixture.getTestFile(), pool_id,
                              log_path));

    for (int i = 0; i < 8; ++i) {
      clio::run::bdev::Block block = AllocOne(client, k4KB);
      std::vector<ctp::u8> data = fixture.generateTestData(k4KB, 0x10 + i);

      auto wbuf = CLIO_IPC->AllocateBuffer(data.size());
      REQUIRE_FALSE(wbuf.IsNull());
      memcpy(wbuf.ptr_, data.data(), data.size());
      auto wtask = client.AsyncWrite(
          clio::run::PoolQuery::Local(), WrapBlock(block),
          wbuf.shm_.template Cast<void>().template Cast<void>(), data.size());
      wtask.Wait();
      REQUIRE(wtask->return_code_ == 0);
      CLIO_IPC->FreeBuffer(wbuf);

      orig_blocks.push_back(block);
      orig_data.push_back(std::move(data));
    }

    // Persist the WAL, then destroy the pool. (PoolManager DestroyPool does
    // not call the bdev Destroy handler, so flush explicitly.)
    FlushLog(client);
    auto destroy_task =
        clio::run::admin::Client(clio::run::kAdminPoolId)
            .AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id);
    destroy_task.Wait();
    std::this_thread::sleep_for(200ms);
  }

  // --- Second pool: same data file + same alloc log => recovery ---
  {
    clio::run::PoolId pool_id(9101, 0);
    clio::run::bdev::Client client(pool_id);
    REQUIRE(CreateBdevWithLog(client, fixture.getTestFile(), pool_id,
                              log_path));

    // New allocations must NOT overlap any recovered live block.
    std::vector<clio::run::bdev::Block> new_blocks;
    for (int i = 0; i < 8; ++i) {
      clio::run::bdev::Block nb = AllocOne(client, k4KB);
      for (const auto& ob : orig_blocks) {
        REQUIRE_FALSE(RangesOverlap(nb.offset_, nb.size_, ob.offset_,
                                    ob.size_));
      }
      for (const auto& other : new_blocks) {
        REQUIRE_FALSE(RangesOverlap(nb.offset_, nb.size_, other.offset_,
                                    other.size_));
      }
      new_blocks.push_back(nb);
    }

    // Earlier blocks' data must still be intact (file backend preserved it).
    for (size_t i = 0; i < orig_blocks.size(); ++i) {
      auto rbuf = CLIO_IPC->AllocateBuffer(k4KB);
      REQUIRE_FALSE(rbuf.IsNull());
      auto rtask = client.AsyncRead(
          clio::run::PoolQuery::Local(), WrapBlock(orig_blocks[i]),
          rbuf.shm_.template Cast<void>().template Cast<void>(), k4KB);
      rtask.Wait();
      REQUIRE(rtask->return_code_ == 0);
      REQUIRE(rtask->bytes_read_ == k4KB);
      std::vector<ctp::u8> got(rtask->bytes_read_);
      memcpy(got.data(), rbuf.ptr_, rtask->bytes_read_);
      REQUIRE(std::equal(orig_data[i].begin(), orig_data[i].end(),
                         got.begin()));
      CLIO_IPC->FreeBuffer(rbuf);
    }

    auto destroy_task =
        clio::run::admin::Client(clio::run::kAdminPoolId)
            .AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id);
    destroy_task.Wait();
  }

  ctp::SystemInfo::RemoveFile(log_path);
}

TEST_CASE("bdev_alloc_log_free_then_recover_reuse",
          "[bdev][alloc_log][reuse]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  REQUIRE(fixture.createTestFile(kLargeFileSize));

  const std::string log_path = fixture.getTestFile() + ".alog";
  ctp::SystemInfo::RemoveFile(log_path);

  clio::run::bdev::Block a, b, c;
  {
    clio::run::PoolId pool_id(9110, 0);
    clio::run::bdev::Client client(pool_id);
    REQUIRE(CreateBdevWithLog(client, fixture.getTestFile(), pool_id,
                              log_path));

    a = AllocOne(client, k64KB);
    b = AllocOne(client, k64KB);
    c = AllocOne(client, k64KB);
    // Distinct, non-overlapping.
    REQUIRE_FALSE(RangesOverlap(a.offset_, a.size_, b.offset_, b.size_));
    REQUIRE_FALSE(RangesOverlap(b.offset_, b.size_, c.offset_, c.size_));

    // Free B only.
    std::vector<clio::run::bdev::Block> free_b{b};
    auto ftask = client.AsyncFreeBlocks(clio::run::PoolQuery::Local(), free_b);
    ftask.Wait();
    REQUIRE(ftask->return_code_ == 0);

    // Persist the WAL (allocs of A/B/C + free of B) before destroying.
    FlushLog(client);
    auto destroy_task =
        clio::run::admin::Client(clio::run::kAdminPoolId)
            .AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id);
    destroy_task.Wait();
    std::this_thread::sleep_for(200ms);
  }

  // Recover: B's range must be reusable; A and C must NOT be re-handed-out.
  {
    clio::run::PoolId pool_id(9111, 0);
    clio::run::bdev::Client client(pool_id);
    REQUIRE(CreateBdevWithLog(client, fixture.getTestFile(), pool_id,
                              log_path));

    // Next 64KB allocation should land exactly in B's freed gap.
    clio::run::bdev::Block reuse = AllocOne(client, k64KB);
    REQUIRE(reuse.offset_ == b.offset_);
    // It must NOT overlap A or C.
    REQUIRE_FALSE(RangesOverlap(reuse.offset_, reuse.size_, a.offset_,
                                a.size_));
    REQUIRE_FALSE(RangesOverlap(reuse.offset_, reuse.size_, c.offset_,
                                c.size_));

    // A further allocation must avoid A and C too.
    clio::run::bdev::Block more = AllocOne(client, k64KB);
    REQUIRE_FALSE(RangesOverlap(more.offset_, more.size_, a.offset_, a.size_));
    REQUIRE_FALSE(RangesOverlap(more.offset_, more.size_, c.offset_, c.size_));

    auto destroy_task =
        clio::run::admin::Client(clio::run::kAdminPoolId)
            .AsyncDestroyPool(clio::run::PoolQuery::Dynamic(), pool_id);
    destroy_task.Wait();
  }

  ctp::SystemInfo::RemoveFile(log_path);
}

TEST_CASE("bdev_alloc_log_compaction", "[bdev][alloc_log][compact]") {
  // This test drives the AllocatorLog directly (no runtime) so it can call
  // Compact() and inspect the on-disk file size deterministically.
  BdevChimodFixture fixture;
  const std::string log_path = fixture.getTestFile() + ".alog";
  ctp::SystemInfo::RemoveFile(log_path);

  const clio::run::u64 rec_size =
      sizeof(clio::run::bdev::AllocLogRecord);  // 40 bytes

  // --- Build a churny log: many allocs, free most of them ---
  const int kNumAlloc = 500;
  const int kNumLive = 50;  // keep first 50, free the rest
  {
    clio::run::bdev::AllocatorLog log;
    REQUIRE(log.Open(log_path, /*recover=*/false));
    for (int i = 0; i < kNumAlloc; ++i) {
      log.LogAlloc(0, static_cast<clio::run::u64>(i) * 4096, 4096, 0);
    }
    for (int i = kNumLive; i < kNumAlloc; ++i) {
      log.LogFree(0, static_cast<clio::run::u64>(i) * 4096, 4096, 0);
    }
    log.Flush();

    // On disk: kNumAlloc allocs + (kNumAlloc - kNumLive) frees.
    clio::run::u64 expected_recs = kNumAlloc + (kNumAlloc - kNumLive);
    // Plus one empty slot per 12 records: none crosses a disk sector.
    REQUIRE(log.file_size() >= expected_recs * rec_size);
    REQUIRE(log.file_size() <= (expected_recs + expected_recs / 12) * rec_size);
    REQUIRE(log.live_block_count() == static_cast<clio::run::u64>(kNumLive));

    // Compact: file should shrink to ~kNumLive alloc records.
    log.Compact();
    REQUIRE(log.file_size() == static_cast<clio::run::u64>(kNumLive) * rec_size);
    REQUIRE(log.records_on_disk() == static_cast<clio::run::u64>(kNumLive));
  }

  // --- Recovery from the compacted log yields the correct live set ---
  {
    clio::run::bdev::AllocatorLog log2;
    REQUIRE(log2.Open(log_path, /*recover=*/true));
    const auto& live = log2.live(0);
    REQUIRE(live.size() == static_cast<size_t>(kNumLive));

    std::set<clio::run::u64> got;
    for (const auto& lb : live) {
      got.insert(lb.offset);
    }
    for (int i = 0; i < kNumLive; ++i) {
      REQUIRE(got.count(static_cast<clio::run::u64>(i) * 4096) == 1);
    }
    // None of the freed offsets should be present.
    for (int i = kNumLive; i < kNumAlloc; ++i) {
      REQUIRE(got.count(static_cast<clio::run::u64>(i) * 4096) == 0);
    }
  }

  ctp::SystemInfo::RemoveFile(log_path);
}

//==============================================================================
// Held blocks and the log's format version (#1605)
//==============================================================================

namespace {
using clio::run::bdev::AllocatorLog;
using clio::run::bdev::AllocLogRecord;
using clio::run::bdev::AllocLogType;
using clio::run::bdev::HoldOwner;

/** Read every whole record of an allocator log. */
std::vector<AllocLogRecord> ReadLogRecords(const std::string &path) {
  std::vector<AllocLogRecord> out;
  std::ifstream in(path, std::ios::binary);
  AllocLogRecord rec{};
  while (in.read(reinterpret_cast<char *>(&rec), sizeof(rec))) {
    out.push_back(rec);
  }
  return out;
}

/** Append raw bytes to a file. */
void AppendBytes(const std::string &path, const void *data, size_t n) {
  std::ofstream out(path, std::ios::binary | std::ios::app);
  out.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
}

/** Append a record of the given type (offset and size set, as garbage). */
void AppendRecord(const std::string &path, clio::run::u32 type,
                  clio::run::u64 offset) {
  AllocLogRecord rec{};
  rec.type = type;
  rec.offset = offset;
  rec.size = 4096;
  AppendBytes(path, &rec, sizeof(rec));
}

/** Write a log with blocks 0, 4096 and 8192 live, 4096 of them held. */
void WriteHeldLog(const std::string &path, const HoldOwner &owner) {
  ctp::SystemInfo::RemoveFile(path);
  AllocatorLog log;
  REQUIRE(log.Open(path, /*recover=*/false));
  for (clio::run::u64 i = 0; i < 3; ++i) log.LogAlloc(0, i * 4096, 4096, 0);
  log.LogPendingFree(0, 4096, 4096, 0, owner);
  log.Flush();
}
}  // namespace

TEST_CASE("bdev_alloc_log_held_blocks", "[bdev][alloc_log][hold]") {
  BdevChimodFixture fixture;
  const std::string path = fixture.getTestFile() + ".alog";
  const HoldOwner owner{clio::run::PoolId(512, 0).ToU64(), 3};
  const HoldOwner other{clio::run::PoolId(512, 0).ToU64(), 4};
  WriteHeldLog(path, owner);

  // Held: still live after a restart, and after the compaction that rewrites
  // the file; only its owner is told about it.
  for (int round = 0; round < 2; ++round) {
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/true));
    REQUIRE(log.live(0).size() == 3);
    REQUIRE(log.held_bytes() == 4096);
    REQUIRE(log.held(0, owner).size() == 1);
    REQUIRE(log.held(0, owner)[0].offset == 4096);
    REQUIRE(log.held(0, other).empty());
    log.Compact();
  }
  // LogInUse cancels the mark and adds a block the log lost; LogFree frees a
  // held block. All of it lasts.
  {
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/true));
    REQUIRE_FALSE(log.LogInUse(0, 0, 4096, 0));
    REQUIRE_FALSE(log.LogInUse(0, 4096, 4096, 0));
    REQUIRE(log.LogInUse(0, 1 << 20, 8192, 0));
    log.LogPendingFree(0, 8192, 4096, 0, owner);
    log.LogFree(0, 8192, 4096, 0);
    log.Append();
    REQUIRE(log.held_bytes() == 0);
  }
  {
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/true));
    REQUIRE(log.held_bytes() == 0);
    REQUIRE(log.live(0).size() == 3);
    REQUIRE(log.live(0).back().size == 8192);
  }
  // A small block takes, and gives back, a whole unit.
  {
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/false));
    log.LogAlloc(0, 0, 112, 0);
    log.LogPendingFree(0, 0, 112, 0, owner);
    log.Append();
    REQUIRE(log.held_bytes() == 4096);
    log.LogFree(0, 0, 112, 0);
    log.Append();
    REQUIRE(log.held_bytes() == 0);
  }
  ctp::SystemInfo::RemoveFile(path);
}

TEST_CASE("bdev_alloc_log_old_reader", "[bdev][alloc_log][hold]") {
  // A build from before version 2 applies types 1-4 and skips the rest. It
  // must keep a held block allocated (a leak), and see nothing else.
  BdevChimodFixture fixture;
  const std::string path = fixture.getTestFile() + ".alog";
  WriteHeldLog(path, HoldOwner{1, 1});
  std::set<clio::run::u64> live;
  for (const AllocLogRecord &rec : ReadLogRecords(path)) {
    if (rec.type == static_cast<clio::run::u32>(AllocLogType::kAlloc)) {
      live.insert(rec.offset);
    } else if (rec.type == static_cast<clio::run::u32>(AllocLogType::kFree)) {
      live.erase(rec.offset);
    }
  }
  REQUIRE(live == std::set<clio::run::u64>({0, 4096, 8192}));
  ctp::SystemInfo::RemoveFile(path);
}

TEST_CASE("bdev_alloc_log_bad_tail", "[bdev][alloc_log][tail]") {
  // Records carry no checksum: whatever a crash left at the end must not
  // keep the store from opening, nor hide what is appended afterwards.
  BdevChimodFixture fixture;
  const std::string path = fixture.getTestFile() + ".alog";
  const HoldOwner owner{1, 1};
  const std::vector<std::string> kinds = {"torn", "zeroed", "garbage",
                                          "garbage and torn"};
  for (const std::string &kind : kinds) {
    INFO("tail: " << kind);
    WriteHeldLog(path, owner);
    const std::vector<char> zero(sizeof(AllocLogRecord), 0);
    const std::vector<char> junk(sizeof(AllocLogRecord), '\xA5');
    if (kind == "zeroed") AppendBytes(path, zero.data(), zero.size());
    if (kind != "torn" && kind != "zeroed") {
      AppendBytes(path, junk.data(), junk.size());
    }
    if (kind == "torn" || kind == "garbage and torn") {
      AppendBytes(path, junk.data(), 17);
    }
    {
      AllocatorLog log;
      REQUIRE(log.Open(path, /*recover=*/true));
      REQUIRE(log.live(0).size() == 3);
      REQUIRE(log.held_bytes() == 4096);
      log.LogAlloc(0, 12288, 4096, 0);  // no compaction: appended as is
      log.Flush();
    }
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/true));
    REQUIRE(log.live(0).size() == 4);
  }
  ctp::SystemInfo::RemoveFile(path);
}

TEST_CASE("bdev_alloc_log_power_loss_tail", "[bdev][alloc_log][tail]") {
  // Records go over zeros written ahead, and a power loss can keep some
  // sectors of the last writes and not others. Whatever it keeps, replay sees
  // whole records only: never a block of size 0, or a free of offset 0.
  BdevChimodFixture fixture;
  const std::string path = fixture.getTestFile() + ".alog";
  const std::string crashed = path + ".crashed";
  ctp::SystemInfo::RemoveFile(path);
  const clio::run::u64 block = 4096;
  const clio::run::u64 count = 200;
  std::string bytes;
  {
    AllocatorLog log;
    REQUIRE(log.Open(path, /*recover=*/false));
    for (clio::run::u64 i = 0; i < count; ++i) {
      log.LogAlloc(0, i * block, block, 0);
      if (i % 3 == 0) log.Append();  // records of one write and of several
    }
    for (clio::run::u64 i = 1; i < count; i += 2) {
      log.LogFree(0, i * block, block, 0);
      log.Append();
    }
    REQUIRE(log.SyncAppended());
    // What a killed process leaves: the file as it is, zeros included.
    std::ifstream in(path, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(in),
                 std::istreambuf_iterator<char>());
    REQUIRE(bytes.size() >= log.file_size());
    REQUIRE(bytes.size() % sizeof(AllocLogRecord) == 0);
    bytes.resize(log.file_size() + 4096, '\0');
  }
  const size_t sectors = bytes.size() / 512;
  auto check = [&](const std::string &image, bool whole) {
    std::ofstream(crashed, std::ios::binary | std::ios::trunc) << image;
    AllocatorLog log;
    REQUIRE(log.Open(crashed, /*recover=*/true));
    for (const auto &b : log.live(0)) {
      REQUIRE(b.size == block);
      REQUIRE(b.offset % block == 0);
    }
    // Block 0 is never freed; its record is in the first sector.
    REQUIRE(!log.live(0).empty());
    REQUIRE(log.live(0).front().offset == 0);
    if (whole) REQUIRE(log.live(0).size() == count / 2);
    // It goes on behind what survived.
    const size_t before = log.live(0).size();
    log.LogAlloc(0, count * block, block, 0);
    REQUIRE(log.SyncAppended());
    log.Close();
    AllocatorLog again;
    REQUIRE(again.Open(crashed, /*recover=*/true));
    REQUIRE(again.live(0).size() == before + 1);
  };
  check(bytes, true);
  for (size_t k = 1; k < sectors; ++k) {
    std::string cut = bytes;  // nothing from sector k on
    std::fill(cut.begin() + k * 512, cut.end(), '\0');
    check(cut, false);
    std::string hole = bytes;  // only sector k is missing
    std::fill(hole.begin() + k * 512, hole.begin() + (k + 1) * 512, '\0');
    check(hole, false);
  }
  ctp::SystemInfo::RemoveFile(path);
  ctp::SystemInfo::RemoveFile(crashed);
}

TEST_CASE("bdev_alloc_log_refuses_newer", "[bdev][alloc_log][version]") {
  BdevChimodFixture fixture;
  const std::string path = fixture.getTestFile() + ".alog";
  const clio::run::u32 version_type =
      static_cast<clio::run::u32>(AllocLogType::kLogVersion);
  const clio::run::u32 alloc_type =
      static_cast<clio::run::u32>(AllocLogType::kAlloc);
  for (const bool declared : {true, false}) {
    INFO("declared version: " << declared);
    WriteHeldLog(path, HoldOwner{1, 1});
    if (declared) {
      AppendRecord(path, version_type, clio::run::bdev::kAllocLogVersion + 1);
    } else {  // an unknown type that a valid record follows
      AppendRecord(path, version_type + 1, 0);
      AppendRecord(path, alloc_type, 65536);
    }
    const size_t before = ReadLogRecords(path).size();
    AllocatorLog log;
    REQUIRE_FALSE(log.Open(path, /*recover=*/true));
    REQUIRE_FALSE(log.enabled());
    log.Compact();  // must not touch the file either
    REQUIRE(ReadLogRecords(path).size() == before);
  }
  ctp::SystemInfo::RemoveFile(path);
}

//==============================================================================
// ManyToOne collective batch + aggregate (#587)
//==============================================================================

// Submits several AllocateBlocks tasks with PoolQuery::ManyToOne sharing the
// same (container_hash, batch_key). On a single node the local node IS the
// neighborhood leader, so the tasks are parked, batched within the batch_for
// window, aggregated into one task, executed once, and the result is broadcast
// back to every submitter. Each submitter's future must complete with the
// aggregate's blocks.
TEST_CASE("bdev_manytoone_batch", "[bdev][manytoone]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  std::this_thread::sleep_for(100ms);

  clio::run::PoolId custom_pool_id(8009, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  const clio::run::u64 ram_size = 1024 * 1024;
  std::string pool_name =
      "manytoone_" + std::to_string(getpid()) + "_" + std::to_string(8009);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  // Submit a batch of ManyToOne allocations sharing one (hash, key). A 2ms
  // window comfortably covers issuing all requests before the flush fires.
  constexpr int kBatch = 4;
  constexpr clio::run::u32 kContainerHash = 0;
  constexpr clio::run::u64 kBatchKey = 0;
  constexpr clio::run::u64 kBatchForNs = 2'000'000;  // 2ms

  std::vector<clio::run::Future<clio::run::bdev::AllocateBlocksTask>> futures;
  futures.reserve(kBatch);
  for (int i = 0; i < kBatch; ++i) {
    auto q = clio::run::PoolQuery::ManyToOne(kContainerHash, kBatchKey, kBatchForNs);
    futures.push_back(bdev_client.AsyncAllocateBlocks(q, k4KB));
  }

  // Every submitter must complete successfully with the broadcast result.
  for (int i = 0; i < kBatch; ++i) {
    futures[i].Wait();
    REQUIRE(futures[i]->return_code_ == 0);
    REQUIRE(futures[i]->blocks_.size() > 0);
    HLOG(kInfo, "ManyToOne member {} got {} block(s)", i,
         futures[i]->blocks_.size());
  }
}

// AllToOne collective barrier: unlike ManyToOne (time-windowed), the aggregate
// must NOT run until a task from EVERY container in the pool has arrived. We
// submit exactly num_containers AllToOne requests sharing one (hash, key); the
// neighborhood leader holds them until the count reaches the pool's container
// count, then runs the aggregate ONCE and broadcasts the result to all members.
//
// Meaningful on a multi-node cluster (num_containers = node count, set via
// CLIO_NUM_CONTAINERS); degenerates to a single-member barrier on one node.
// Correctness relies on the barrier: if the leader flushed before all arrived,
// the remaining members would never reach the count and their Wait() would hang
// (the test would time out), so completion-of-all confirms the count-based
// flush fired at exactly the right moment. The single 1->N broadcast is checked
// by requiring every member to observe the SAME allocated blocks.
TEST_CASE("bdev_alltoone_barrier", "[bdev][alltoone]") {
  BdevChimodFixture fixture;
  REQUIRE(g_initialized);
  std::this_thread::sleep_for(100ms);

  clio::run::PoolId custom_pool_id(8019, 0);
  clio::run::bdev::Client bdev_client(custom_pool_id);

  const clio::run::u64 ram_size = 16 * 1024 * 1024;
  std::string pool_name =
      "alltoone_" + std::to_string(getpid()) + "_" + std::to_string(8019);
  bool bdev_success = BdevChimodFixture::CreateBdevAsync(
      bdev_client, clio::run::PoolQuery::Dynamic(), pool_name, custom_pool_id,
      clio::run::bdev::BdevType::kRam, ram_size);
  REQUIRE(bdev_success);
  std::this_thread::sleep_for(100ms);

  // One AllToOne request per container in the pool — the collective contract.
  const clio::run::u32 num_containers = fixture.getNumContainers();
  HLOG(kInfo, "AllToOne barrier over num_containers={}", num_containers);
  constexpr clio::run::u32 kContainerHash = 0;
  constexpr clio::run::u64 kBatchKey = 0;

  std::vector<clio::run::Future<clio::run::bdev::AllocateBlocksTask>> futures;
  futures.reserve(num_containers);
  for (clio::run::u32 i = 0; i < num_containers; ++i) {
    auto q = clio::run::PoolQuery::AllToOne(kContainerHash, kBatchKey);
    futures.push_back(bdev_client.AsyncAllocateBlocks(q, k4KB));
  }

  // Every submitter completes once the barrier releases (all arrived), each
  // carrying the single aggregate's broadcast result.
  clio::run::u64 first_block = 0;
  bool have_first = false;
  for (clio::run::u32 i = 0; i < num_containers; ++i) {
    futures[i].Wait();
    REQUIRE(futures[i]->return_code_ == 0);
    REQUIRE(futures[i]->blocks_.size() > 0);
    HLOG(kInfo, "AllToOne member {} got {} block(s)", i,
         futures[i]->blocks_.size());
    // All members must observe the SAME blocks — one aggregate broadcast 1->N.
    if (!have_first) {
      first_block = futures[i]->blocks_[0].offset_;
      have_first = true;
    } else {
      REQUIRE(futures[i]->blocks_[0].offset_ == first_block);
    }
  }
}

//==============================================================================
// FREE-SPACE COALESCING (#1333): StandardBlockAllocator driven directly
//==============================================================================

namespace {
using clio::run::bdev::Block;
using clio::run::bdev::StandardBlockAllocator;
constexpr clio::run::u64 kA4K = 4096;
constexpr clio::run::u64 kA1M = 1024 * 1024;

std::vector<Block> AllocN(StandardBlockAllocator &a, size_t n, size_t sz) {
  std::vector<Block> out;
  for (size_t i = 0; i < n; ++i) {
    std::vector<Block> b;
    REQUIRE(a.AllocateBlocks(sz, 0, b));
    REQUIRE(b.size() == 1);
    out.push_back(b[0]);
  }
  return out;
}

void FreeShuffled(StandardBlockAllocator &a, std::vector<Block> v, int seed) {
  std::mt19937_64 rng(seed);
  std::shuffle(v.begin(), v.end(), rng);
  for (const Block &b : v) a.FreeBlocks(static_cast<int>(rng() % 8), {b});
}
}  // namespace

TEST_CASE("bdev_coalesce_shred_then_large", "[bdev][allocator][coalesce]") {
  // Fill 16 MiB with 4 KiB blocks, free them in random order from random
  // workers, then ask for 1 MiB: it must be ONE block, not 256 scraps.
  StandardBlockAllocator a;
  a.Init(8, 16 * kA1M, 4096);
  auto blocks = AllocN(a, 16 * kA1M / kA4K, kA4K);
  std::vector<Block> none;
  REQUIRE(!a.AllocateBlocks(kA4K, 0, none));  // full
  FreeShuffled(a, blocks, 1);
  // Everything merged and handed back to the heap.
  REQUIRE(a.GetFreeExtentCount() == 0);
  REQUIRE(a.GetHeapCursor() == 0);
  REQUIRE(a.GetRemainingSize() == 16 * kA1M);
  for (int i = 0; i < 16; ++i) {
    std::vector<Block> big;
    REQUIRE(a.AllocateBlocks(kA1M, 0, big));
    REQUIRE(big.size() == 1);
    REQUIRE(big[0].size_ == kA1M);
  }
}

TEST_CASE("bdev_coalesce_interior_hole", "[bdev][allocator][coalesce]") {
  // A live block at the top pins the heap; the freed space below it must
  // still merge into one extent that serves a 1 MiB request in one piece.
  StandardBlockAllocator a;
  a.Init(8, 64 * kA1M, 4096);
  auto blocks = AllocN(a, 512, kA4K);         // 2 MiB
  auto pin = AllocN(a, 1, kA4K);              // keeps the heap cursor up
  FreeShuffled(a, blocks, 2);
  REQUIRE(a.GetFreeExtentCount() == 1);
  REQUIRE(a.GetFreeIndexBytes() == 2 * kA1M);
  const clio::run::u64 cursor = a.GetHeapCursor();
  std::vector<Block> big;
  REQUIRE(a.AllocateBlocks(kA1M, 0, big));
  REQUIRE(big.size() == 1);
  REQUIRE(big[0].offset_ == 0);               // reused, not fresh heap
  REQUIRE(a.GetHeapCursor() == cursor);
  REQUIRE(a.GetFreeIndexBytes() == kA1M);     // remainder split back
  a.FreeBlocks(0, big);
  a.FreeBlocks(0, pin);
  REQUIRE(a.GetFreeExtentCount() == 0);
  REQUIRE(a.GetHeapCursor() == 0);
}

TEST_CASE("bdev_coalesce_checkerboard", "[bdev][allocator][coalesce]") {
  // Every other 4 KiB block freed: nothing can merge, the heap is full, so a
  // 1 MiB request is assembled from pieces -- and must still be exact,
  // non-overlapping, and fully reusable.
  StandardBlockAllocator a;
  a.Init(8, 2 * kA1M, 4096);
  auto blocks = AllocN(a, 512, kA4K);
  std::vector<Block> keep, drop;
  for (size_t i = 0; i < blocks.size(); ++i)
    (i % 2 ? keep : drop).push_back(blocks[i]);
  FreeShuffled(a, drop, 3);
  REQUIRE(a.GetFreeExtentCount() == 256);
  std::vector<Block> big;
  REQUIRE(a.AllocateBlocks(kA1M, 0, big));
  REQUIRE(big.size() == 256);
  clio::run::u64 sum = 0;
  std::set<clio::run::u64> offs;
  for (const Block &b : big) {
    sum += b.size_;
    REQUIRE(b.offset_ % (2 * kA4K) == 0);     // only the freed slots
    offs.insert(b.offset_);
  }
  REQUIRE(sum == kA1M);
  REQUIRE(offs.size() == 256);
  a.FreeBlocks(0, big);
  FreeShuffled(a, keep, 4);
  REQUIRE(a.GetFreeExtentCount() == 0);
  REQUIRE(a.GetHeapCursor() == 0);
}

TEST_CASE("bdev_coalesce_out_of_space_rollback", "[bdev][allocator][coalesce]") {
  StandardBlockAllocator a;
  a.Init(8, 2 * kA1M, 4096);
  auto blocks = AllocN(a, 512, kA4K);
  std::vector<Block> drop = {blocks[10], blocks[100], blocks[300]};
  FreeShuffled(a, drop, 5);
  const clio::run::u64 free_before = a.GetFreeIndexBytes();
  const clio::run::u64 remain_before = a.GetRemainingSize();
  std::vector<Block> big;
  REQUIRE(!a.AllocateBlocks(kA1M, 0, big));
  REQUIRE(big.empty());
  REQUIRE(a.GetFreeIndexBytes() == free_before);
  REQUIRE(a.GetRemainingSize() == remain_before);
  REQUIRE(a.GetFreeExtentCount() == 3);
}

TEST_CASE("bdev_coalesce_concurrent", "[bdev][allocator][coalesce]") {
  // 8 threads randomly allocate (512 B .. 1 MiB) and free. A shadow map
  // proves no byte is ever owned twice; at the end everything must have
  // merged back into the heap.
  StandardBlockAllocator a;
  const clio::run::u64 cap = 256 * kA1M;
  a.Init(8, cap, 4096);
  std::mutex mu;
  std::map<clio::run::u64, clio::run::u64> live;  // off -> end
  std::atomic<int> overlaps{0}, fails{0};
  auto claim = [&](const std::vector<Block> &v) {
    std::lock_guard<std::mutex> g(mu);
    for (const Block &b : v) {
      const clio::run::u64 lo = b.offset_, hi = b.offset_ + ((b.size_ + 4095) / 4096) * 4096;
      auto it = live.upper_bound(lo);
      if (it != live.begin() && std::prev(it)->second > lo) overlaps++;
      if (it != live.end() && it->first < hi) overlaps++;
      if (hi > cap) overlaps++;
      live[lo] = hi;
    }
  };
  auto release = [&](const std::vector<Block> &v) {
    std::lock_guard<std::mutex> g(mu);
    for (const Block &b : v) live.erase(b.offset_);
  };
  const size_t sizes[] = {512, 4096, 5000, 16384, 65536, 131072, kA1M};
  std::vector<std::thread> th;
  for (int t = 0; t < 8; ++t) {
    th.emplace_back([&, t] {
      std::mt19937_64 rng(100 + t);
      std::vector<std::vector<Block>> mine;
      for (int i = 0; i < 20000; ++i) {
        if (mine.empty() || rng() % 100 < 55) {
          std::vector<Block> b;
          if (a.AllocateBlocks(sizes[rng() % 7], t, b)) {
            claim(b);
            mine.push_back(std::move(b));
          } else {
            fails++;
          }
        } else {
          size_t k = rng() % mine.size();
          release(mine[k]);
          a.FreeBlocks(t, mine[k]);
          mine[k] = std::move(mine.back());
          mine.pop_back();
        }
      }
      for (auto &b : mine) { release(b); a.FreeBlocks(t, b); }
    });
  }
  for (auto &x : th) x.join();
  REQUIRE(overlaps.load() == 0);
  REQUIRE(live.empty());
  REQUIRE(a.GetFreeExtentCount() == 0);
  REQUIRE(a.GetHeapCursor() == 0);
  REQUIRE(a.GetRemainingSize() == cap);
  HLOG(kInfo, "bdev_coalesce_concurrent: {} allocation failures (full)", fails.load());
}

//==============================================================================
// MAIN TEST RUNNER
//==============================================================================

SIMPLE_TEST_MAIN()
