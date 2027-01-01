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

#include "clio_runtime/cycle_counter.h"
#include "clio_runtime/evlat.h"
extern "C" void clio_evlat_add(int which, unsigned long long cycles);
// Direct-read registry (core runtime lib): a node-local mem-transport bdev
// publishes a synchronous read entry; ReadData services those blocks inline
// on its own fiber, skipping the dispatched ReadTask and its per-level
// await-resume latency. Returns 0 on success; nonzero → task path.
extern "C" int clio_direct_read(unsigned long long pool_id,
                                unsigned long long off, unsigned long long size,
                                char *dst);
// Write-side twin: ModifyExistingData services tier-resident blocks inline
// through it, skipping the dispatched WriteTask. 0 on success; nonzero →
// task path. *pending_stream may return a borrowed GPU stream with the
// copy still in flight; the caller yields until it drains and returns it.
extern "C" int clio_direct_write(unsigned long long pool_id,
                                 unsigned long long off,
                                 unsigned long long size, const char *src,
                                 void **pending_stream);
// Zero-copy device-tier mapping: register an in-process blob locator so the
// gpu_vector can resolve page blobs to (pool, target offset) at init.
extern "C" void clio_cte_locate_register(
    int (*fn)(void *, const void *, const char *, unsigned long long *,
              unsigned long long *, unsigned long long *),
    void *ctx);
#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/manager.h>
#include <clio_cte/core/core_config.h>
#include <clio_cte/core/dpe/dpe.h>
#include <clio_cte/core/core_task_stats.h>
#include <clio_cte/core/core_runtime.h>
#include <clio_cte/core/record_log.h>
#include <clio_ctp/serialize/msgpack_wrapper.h>
#include <clio_ctp/io/io_error.h>

#include <algorithm>
#include <set>
#include <chrono>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "clio_ctp/types/atomic.h"  // ctp::ipc::atomic_ref
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "clio_runtime/worker.h"
#include "clio_ctp/util/gpu_api.h"
#include "clio_ctp/util/logging.h"
#include "clio_ctp/util/msan.h"
#include "clio_ctp/util/timer.h"

namespace clio::cte::core {

/**
 * Decide whether a target should participate in blob placement.
 *
 * @param target Target metadata including predicted TTL and persistence.
 * @param min_persistence_level Required minimum persistence tier.
 * @return True if the target can safely accept the blob.
 */
bool IsTargetEligibleForBlob(const TargetInfo &target,
                             int min_persistence_level) {
  const clio::run::u32 ttl = target.expected_ttl_days_;
  if (ttl > 7) {
    return true;
  }
  if (ttl >= 1) {
    return static_cast<int>(target.persistence_level_) <
           static_cast<int>(clio::run::bdev::PersistenceLevel::kLongTerm) &&
           static_cast<int>(target.persistence_level_) >= min_persistence_level;
  }
  return false;
}

// Bring chi namespace items into scope for CLIO_CUR_WORKER macro
using clio::run::chi_cur_worker_key_;
using clio::run::Worker;

namespace {

// ExtendBlob/ResizeBlob placement failure codes. These are the RAW allocator
// codes; PutBlob surfaces them to clients as 10 + code, which is the 11-13
// band the HDF5 adapters key on.
constexpr clio::run::u32 kCteAllocNoTargetSpace = 1;    // -> 11
constexpr clio::run::u32 kCteAllocNoHealthyTarget = 2;  // -> 12
constexpr clio::run::u32 kCteAllocExhausted = 3;        // -> 13

// All three mean the tier could not hold the bytes, and all three are
// retryable. Code 2 reads like a device-health rejection, but ExtendBlob sets
// it whenever the placement engine returns no target able to hold the request
// -- which is what an ordinary out-of-space tier looks like -- so excluding it
// disables the retry for the common case.
//
// 4 and up are defects, not placement, and must never cost data.
constexpr bool CteAllocIsCapacityFailure(clio::run::u32 rc) {
  return rc >= kCteAllocNoTargetSpace && rc <= kCteAllocExhausted;
}


// min_tier_score for the make-room eviction: 0.0 offers every tier as a
// candidate. Scoping it to the tier that actually failed would need the
// placement engine's target choice, which is not exposed here.
constexpr float kCteEvictAnyTier = 0.0f;

// How long a make-room evict that freed nothing keeps later failed puts from
// scanning again, absent any new droppable blob: blobs skipped as
// write-locked by that scan may have become free since.
constexpr clio::run::u64 kMakeRoomRecheckNs = 5ull * 1000 * 1000 * 1000;

/** @return steady-clock nanoseconds (for intervals, not wall time). */
clio::run::u64 SteadyNowNs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// Resends of a forwarded put whose owner died mid-flight, and the wait
// between them (us) while the cluster marks the node dead.
constexpr int kForwardRetries = 10;
constexpr double kForwardRetryUs = 1000000.0;

// A metadata snapshot slower than this is reported (milliseconds).
constexpr double kSlowSnapshotMs = 1000.0;

// Unlogged metadata changes (blob scores) wait at most this long for a full
// snapshot (milliseconds).
constexpr clio::run::u64 kSnapshotMaxAgeMs = 60000;

/**
 * Test hook: CLIO_TEST_KILL_AT=<point> ends the runtime at once, without any
 * cleanup, when it reaches `point` -- as a SIGKILL there would.
 * @param point name of this point
 */
void TestKillPoint(const char *point) {
  const char *at = std::getenv("CLIO_TEST_KILL_AT");
  if (at == nullptr || std::strcmp(at, point) != 0) return;
  std::fprintf(stderr, "CLIO_TEST_KILL_AT: exiting at %s\n", point);
  std::fflush(stderr);
  std::_Exit(137);
}
/**
 * Test hook (#1666): CLIO_TEST_SNAPSHOT_PAUSE_MS=<ms> holds the first
 * snapshot of this process for that long, just before its file is closed,
 * so a second flush can run in the window.
 * @return the pause in ms for this call (0: none)
 */
clio::run::u64 TestSnapshotPauseMs() {
  static std::atomic<bool> used{false};
  const char *e = std::getenv("CLIO_TEST_SNAPSHOT_PAUSE_MS");
  if (e == nullptr || used.exchange(true)) return 0;
  return std::strtoull(e, nullptr, 10);
}
/**
 * Test hook (#1666): CLIO_TEST_NO_SNAPSHOT_GUARD=1 lets snapshots overlap,
 * as before the guard (the control).
 * @return true when the guard is off
 */
bool TestNoSnapshotGuard() {
  static const bool off = [] {
    const char *e = std::getenv("CLIO_TEST_NO_SNAPSHOT_GUARD");
    return e != nullptr && e[0] == '1';
  }();
  return off;
}
/**
 * Test hook (#1673): CLIO_TEST_SNAPSHOT_TAKES_BUSY=1 writes a blob whose
 * token cannot be had as it stands, and publishes, as before (the control).
 * @return true when busy blobs are taken
 */
bool TestSnapshotTakesBusy() {
  static const bool on = [] {
    const char *e = std::getenv("CLIO_TEST_SNAPSHOT_TAKES_BUSY");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}
/**
 * Test hook (#1673): CLIO_TEST_REPLICA_WRITE_PAUSE=<blob>:<ms> holds each
 * replica write of that blob that long while its old layout is moved out.
 * @param blob_name the blob being written
 * @return the pause in ms (0: none)
 */
clio::run::u64 TestReplicaWritePauseMs(const std::string &blob_name) {
  const char *e = std::getenv("CLIO_TEST_REPLICA_WRITE_PAUSE");
  if (e == nullptr) return 0;
  const std::string spec(e);
  const size_t colon = spec.rfind(':');
  if (colon == std::string::npos || spec.substr(0, colon) != blob_name) {
    return 0;
  }
  return std::strtoull(spec.c_str() + colon + 1, nullptr, 10);
}
constexpr double kSpaceHoldPollUs = 200.0;  ///< poll while SpaceHeld()
/**
 * Test hook (#1741): CLIO_TEST_SPACE_PAUSE_MS holds every allocation and free
 * that long after the bdev did it and before the target's count includes it.
 * @return the pause in us (0: none)
 */
double TestSpacePauseUs() {
  static const double us = [] {
    const char *e = std::getenv("CLIO_TEST_SPACE_PAUSE_MS");
    return e == nullptr ? 0.0 : std::atof(e) * 1000.0;
  }();
  return us;
}
/**
 * How long a metadata snapshot goes on without getting any further blob's
 * write token before it is abandoned (#1673). Live holders under load were
 * seen to take 4 s; the snapshot holds nothing while it waits.
 * @return ms (CLIO_TEST_SNAPSHOT_TOKEN_WAIT_MS overrides)
 */
clio::run::u64 SnapshotTokenWaitMs() {
  constexpr clio::run::u64 kDefaultMs = 10000;
  const char *e = std::getenv("CLIO_TEST_SNAPSHOT_TOKEN_WAIT_MS");
  return e != nullptr ? std::strtoull(e, nullptr, 10) : kDefaultMs;
}
/** FlushMetadata return code: a blob stayed busy, no snapshot was written. */
constexpr clio::run::u32 kSnapshotBusyRc = 16;  // EBUSY
/** How often a flush waiting for another's snapshot checks it (us). */
constexpr double kSnapshotTurnPollUs = 1000.0;

/** Releases the snapshot turn (#1666) on every way out of FlushMetadata. */
struct SnapshotTurn {
  std::atomic<bool> *busy = nullptr;
  ~SnapshotTurn() {
    if (busy != nullptr) busy->store(false, std::memory_order_release);
  }
};
/** Poll period (us) of a task waiting for RunOffWorker's helper thread. */
constexpr double kOffWorkerPollUs = 1000.0;
/** How often a caller waiting for a group commit round checks it (us). */
constexpr double kCommitWaitPollUs = 50.0;
/** Write rate (bytes per ms) between two commit rounds from which the next one
 *  waits (CommitPause): 200 MB/s. Small-file work stays below it, and its
 *  fsyncs must not wait. A rate, not an amount: rounds back to back each
 *  cover little, and those are the ones to space out. */
constexpr clio::run::u64 kCommitPauseBytesPerMs = 200 * 1000;
/** Least bytes since the last round for its rate to count. */
constexpr clio::run::u64 kCommitPauseMinBytes = 8ull << 20;
/** The pause ends early once no write has completed for this long (ms). */
constexpr clio::run::u64 kCommitQuietMs = 30;
/** The pause is this many times as long as the round before it took. */
constexpr clio::run::u64 kCommitPauseRounds = 4;

/**
 * Pause before the next commit round while a lot of data is being written.
 * Every round makes the drives flush their caches, and rounds back to back
 * nearly halve what they write (ior-easy's closing fsyncs). A caller that
 * arrives meanwhile shares the next round; none returns before its round.
 * @param bytes written since the round before the one that just ended
 * @param since_ms time since that round started
 * @param round_ms how long the round that just ended took
 * @return the pause, at most CLIO_COMMIT_PAUSE_MS; 0 (the default) starts
 *         rounds back to back
 */
std::chrono::milliseconds CommitPause(clio::run::u64 bytes,
                                      clio::run::u64 since_ms,
                                      clio::run::u64 round_ms) {
  static const clio::run::u64 most = [] {
    const char *e = std::getenv("CLIO_COMMIT_PAUSE_MS");
    const long v = e != nullptr ? std::atol(e) : 0;
    return v > 0 ? static_cast<clio::run::u64>(v) : 0;
  }();
  if (bytes < kCommitPauseMinBytes ||
      bytes / std::max<clio::run::u64>(since_ms, 1) < kCommitPauseBytesPerMs) {
    return std::chrono::milliseconds(0);
  }
  return std::chrono::milliseconds(
      std::min(most, kCommitPauseRounds * round_ms));
}

/**
 * Milliseconds on the steady clock (for snapshot pacing).
 * @return current steady-clock time in ms
 */
clio::run::u64 SteadyNowMs() {
  return static_cast<clio::run::u64>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

// #680 per-blob write-token re-check period (microseconds). Default 10us: a
// loser is parked ONLY during active same-blob write contention, where a fast
// hand-off beats the CPU saved by sleeping. 10us lands in the worker's fastest
// periodic bucket (Queue[0]) and caps GetSuspendPeriod's idle suspend, so a
// freed token is re-grabbed in single-digit us instead of the old ~2ms
// idle-suspend worst case. Overridable via CLIO_WRITE_TOKEN_POLL_US for tuning
// / A-B measurement (read once; do NOT put on a hot path uncached).
/** CLIO_CTE_TRACE_PUT=1: log every put's token/layout/zero-fill/block write
 *  (diagnostic for lost regions under concurrent same-blob writes). */
inline bool TracePutEnv() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_CTE_TRACE_PUT");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return v;
}

/**
 * CLIO_CTE_WAL_FULL_LAYOUT=1: log every put's whole block layout
 * (kExtendBlob), as before #1488, instead of only the blocks it changed.
 * For A/B measurement of the WAL volume.
 * @return true when the full-layout records are forced
 */
inline bool TailWalDisabled() {
  static const bool v = [] {
    const char *e = std::getenv("CLIO_CTE_WAL_FULL_LAYOUT");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

/**
 * Test hook (#1513): whether to SIGKILL this runtime once a delete or shrink
 * of `blob_name` has returned its blocks to the bdev -- the point at which
 * the WAL record dropping them must already be written. Armed while the file
 * named by CLIO_TEST_KILL_AFTER_FREE_FILE exists; its first line, if not
 * empty, is an ECMAScript regex the blob's name must match. Unset: one
 * cached getenv. Callers also require a durable block among those freed
 * (a volatile one is dropped on restart, so its free is no crash point).
 * @param blob_name the blob whose blocks are about to be freed
 * @return true if KillAfterFree must run after the free
 */
static bool KillAfterFreeArmed(const std::string &blob_name) {
  static const char *path = [] {
    const char *e = std::getenv("CLIO_TEST_KILL_AFTER_FREE_FILE");
    return (e != nullptr && *e != '\0') ? e : nullptr;
  }();
  if (path == nullptr) return false;
  std::ifstream in(path);
  if (!in.is_open()) return false;
  std::string pattern;
  std::getline(in, pattern);
  return pattern.empty() || std::regex_search(blob_name, std::regex(pattern));
}

/**
 * Test hook (#1513): SIGKILL this runtime (see KillAfterFreeArmed).
 * @param blob_name the blob whose blocks were just freed, for the log
 */
[[noreturn]] static void KillAfterFree(const std::string &blob_name) {
  HLOG(kError, "CLIO_TEST_KILL_AFTER_FREE_FILE: killing the runtime after "
       "freeing blob '{}'", blob_name);
#if defined(SIGKILL)
  std::raise(SIGKILL);
  std::abort();
#else
  std::_Exit(137);  // no SIGKILL (Windows)
#endif
}

/**
 * Test hook (#1446): microseconds a PutBlob waits, worker yielded, between
 * resolving its blob and taking the blob's write token, so a test can delete
 * the blob inside that window. CLIO_TEST_PUT_RESOLVE_DELAY_US; default 0.
 * @return the delay in microseconds (0 = none)
 */
inline double PutResolveDelayUs() {
  static const double v = [] {
    if (const char *e = std::getenv("CLIO_TEST_PUT_RESOLVE_DELAY_US")) {
      char *end = nullptr;
      const double d = std::strtod(e, &end);
      if (end != e && d > 0.0) return d;
    }
    return 0.0;
  }();
  return v;
}

inline double BlobWriteLockPollUs() {
  static const double v = [] {
    if (const char *e = std::getenv("CLIO_WRITE_TOKEN_POLL_US")) {
      char *end = nullptr;
      double d = std::strtod(e, &end);
      if (end != e && d > 0.0) return d;
    }
    return 10.0;
  }();
  return v;
}

/**
 * Length of the part of [offset, offset + size) that lies inside a blob of
 * `declared` bytes.
 * @param offset   first byte of the requested range
 * @param size     requested length
 * @param declared the blob's declared (logical) size
 * @return bytes that may be read; 0 when the range starts at/after the end
 */
size_t ClampToDeclared(size_t offset, size_t size, size_t declared) {
  if (offset >= declared) {
    return 0;
  }
  return std::min(size, declared - offset);
}

/**
 * Zero bytes [from, size) of a read destination.
 *
 * Used for the part of a GetBlob request that lies past the blob's declared
 * end, so a short read never exposes the destination buffer's old contents.
 * Device (GPU) destinations are left alone: they are not host-addressable.
 * @param dst  destination buffer (shared or private-memory pointer)
 * @param from first byte to clear (the bytes actually read end here)
 * @param size total requested length
 */
void ZeroReadTail(const ctp::ipc::ShmPtr<> &dst, size_t from, size_t size) {
  if (from >= size || dst.IsNull()) {
    return;
  }
  auto *ipc = CLIO_IPC;
  char *base = ipc->ToFullPtr<char>(dst.template Cast<char>()).ptr_;
  if (base == nullptr || ctp::IsDevicePointer(base)) {
    return;
  }
  std::memset(base + from, 0, size - from);
}

// If `re` is an anchored literal pattern ("^...$" whose body is only literal
// characters and backslash-escaped metacharacters), decode the literal string
// it matches into `*literal` and return true. This lets TagQuery serve exact
// lookups from the O(1) name hash instead of compiling a std::regex per call
// (#680). Patterns with real
// metacharacters (e.g. the readdir child glob "^dir/[^/]+$") return false and
// fall back to the trigram regex search index.
bool TryParseAnchoredLiteral(const std::string &re, std::string *literal) {
  if (re.size() < 2 || re.front() != '^' || re.back() != '$') {
    return false;
  }
  std::string out;
  out.reserve(re.size());
  for (size_t i = 1; i + 1 < re.size(); ++i) {
    char c = re[i];
    if (c == '\\') {
      // A backslash must escape a body char, not the closing '$' anchor.
      if (i + 2 >= re.size()) {
        return false;
      }
      out += re[++i];
      continue;
    }
    // Any unescaped regex metacharacter means this is not a pure literal.
    if (c == '.' || c == '[' || c == ']' || c == '(' || c == ')' ||
        c == '{' || c == '}' || c == '+' || c == '*' || c == '?' ||
        c == '^' || c == '$' || c == '|') {
      return false;
    }
    out += c;
  }
  *literal = std::move(out);
  return true;
}

}  // namespace

// No more static member definitions - using instance-based locking

clio::run::u64 Runtime::ParseCapacityToBytes(const std::string &capacity_str) {
  if (capacity_str.empty()) {
    return 0;
  }

  // Parse numeric part
  double value = 0.0;
  size_t pos = 0;
  try {
    value = std::stod(capacity_str, &pos);
  } catch (const std::exception &) {
    HLOG(kWarning, "Invalid capacity format: {}", capacity_str);
    return 0;
  }

  // Parse suffix (case-insensitive)
  std::string suffix = capacity_str.substr(pos);
  // Remove whitespace
  suffix.erase(std::remove_if(suffix.begin(), suffix.end(), ::isspace),
               suffix.end());

  // Convert to uppercase for case-insensitive comparison
  std::transform(suffix.begin(), suffix.end(), suffix.begin(), ::toupper);

  clio::run::u64 multiplier = 1;
  if (suffix.empty() || suffix == "B" || suffix == "BYTES") {
    multiplier = 1;
  } else if (suffix == "KB" || suffix == "K") {
    multiplier = 1024ULL;
  } else if (suffix == "MB" || suffix == "M") {
    multiplier = 1024ULL * 1024ULL;
  } else if (suffix == "GB" || suffix == "G") {
    multiplier = 1024ULL * 1024ULL * 1024ULL;
  } else if (suffix == "TB" || suffix == "T") {
    multiplier = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
  } else {
    HLOG(kWarning, "Unknown capacity suffix: {}", suffix);
    return static_cast<clio::run::u64>(value);
  }

  return static_cast<clio::run::u64>(value * multiplier);
}

namespace {

/**
 * Does this target's storage live on THIS node? (issue #817)
 *
 * Resolves the target's routing query to a node, rather than asking whether
 * the query was literally written as `Local`. That distinction is the whole
 * bug: `Runtime::Create` registers every composed target as
 * `PoolQuery::DirectHash(target_node)` (the sliding neighborhood window), so
 * `IsLocalMode()` is false for every target in a real deployment. The payload
 * fast path was therefore only ever enabled for a target a test had
 * hand-registered with `PoolQuery::Local()` -- it could never turn on in
 * production, on any node, for any blob.
 *
 * Mirrors ResolveDirectHashQuery's own resolution (hash % num_containers, then
 * ask the pool manager where that container lives), so "the fast path thinks
 * it is local" and "the router would keep the task local" cannot disagree.
 *
 * Unknown or multi-destination modes return false: the default must be refuse.
 */
bool TargetIsNodeLocal(const clio::run::PoolQuery &q,
                       const clio::run::PoolId &bdev_pool) {
  if (q.IsLocalMode()) {
    return true;
  }
  auto *pool_manager = CLIO_POOL_MANAGER;
  auto *ipc = CLIO_IPC;
  if (pool_manager == nullptr || ipc == nullptr) {
    return false;
  }
  clio::run::ContainerId container_id = 0;
  if (q.IsDirectIdMode()) {
    container_id = q.GetContainerId();
  } else if (q.IsDirectHashMode()) {
    const clio::run::PoolInfo *pi = pool_manager->GetPoolInfo(bdev_pool);
    if (pi == nullptr || pi->num_containers_ == 0) {
      return false;
    }
    container_id = q.GetHash() % pi->num_containers_;
  } else if (q.IsPhysicalMode()) {
    return q.GetNodeId() == ipc->GetNodeId();
  } else {
    // Broadcast/Range/Dynamic name zero or many destinations; a payload read
    // needs exactly one, and it must be here.
    return false;
  }
  if (pool_manager->HasContainer(bdev_pool, container_id)) {
    return true;
  }
  return pool_manager->GetContainerNodeId(bdev_pool, container_id) ==
         ipc->GetNodeId();
}

}  // namespace

// ===========================================================================
// Projection of the authoritative BlobInfo into a ShmBlobRecord. Used by
// GetResidency to answer whether a range lies on node-local RAM in one
// contiguous, untransformed run (direct_readable_).
// ===========================================================================
bool Runtime::BuildShmBlobRecord(const BlobInfo &info, ShmBlobRecord *out) {
  if (out == nullptr) {
    return false;
  }
  *out = ShmBlobRecord();
  out->total_size_ = info.total_size_cache_;
  out->last_modified_ = info.last_modified_;
  out->last_read_ = info.last_read_;
  out->score_ = info.score_;
  // Carries the block-layout generation to the client, which compares it
  // before and after copying a payload (issue #817).
  out->placement_gen_ = info.placement_gen_;
  out->content_seq_ = info.content_seq_;
  // Carry the authoritative transform state across verbatim (issue #818),
  // plus the flag-word mirror so a client that only looks at flags_ refuses
  // too.
  out->transform_flags_ = info.transform_flags_;
  if (info.IsTransformed()) {
    out->flags_ |= kShmBlobTransformed;
  }

  size_t n = info.blocks_.size();
  if (n > kMaxInlineBlocks) {
    // More blocks than fit. Cache the first kMaxInlineBlocks -- they are the
    // blob's leading blocks in logical order, so they describe a known PREFIX
    // exactly (issue #817). The truncated flag tells a client to bound its
    // read by CoveredBytes() instead of total_size_; it no longer means
    // "unreadable", which used to refuse every blob over 512 KB (= 8 x the
    // 64 KB kMaxBlockChunk) and so refused every 1 MiB clio-fs page.
    out->flags_ |= kShmBlobTruncated;
    n = kMaxInlineBlocks;
  }
  out->num_blocks_ = static_cast<clio::run::u32>(n);

  // A payload may only be read directly out of shared memory when every
  // CACHED block is node-local and RAM-backed. This starts true and is cleared
  // by the first block that fails to qualify -- the default must be "refuse",
  // so an unknown target can never be mistaken for a readable one. Blocks past
  // the cached prefix are not inspected and are never read from.
  //
  // A transformed blob is excluded up front regardless of placement: its bytes
  // are a codec's output, so copying them out would succeed and return the
  // wrong thing (issue #818). The client falls back to RPC, which is the only
  // path that knows how to undo the transform.
  bool all_direct = (n > 0) && !info.IsTransformed();

  for (size_t i = 0; i < n; ++i) {
    const BlobBlock &b = info.blocks_[i];
    ShmBlockDesc &d = out->blocks_[i];
    // Only the POD identity of the target is copied. The bdev::Client in
    // BlobBlock carries a vtable pointer and must never enter shared memory.
    d.target_pool_ = b.bdev_client_.pool_id_;
    d.target_offset_ = b.target_offset_;
    d.size_ = b.size_;
    d.bdev_type_ = 0;
    d.node_id_ = 0;

    TargetInfo *tinfo = registered_targets_.find(d.target_pool_);
    if (tinfo == nullptr) {
      // Unknown target: record nothing and refuse direct reads.
      all_direct = false;
      continue;
    }
    d.bdev_type_ = static_cast<clio::run::u32>(tinfo->bdev_type_);
    const bool is_ram = (tinfo->bdev_type_ == clio::run::bdev::BdevType::kRam);
    const bool is_local =
        TargetIsNodeLocal(tinfo->target_query_, d.target_pool_);
    d.node_id_ = is_local ? CLIO_IPC->GetNodeId() : 0xFFFFFFFFu;
    if (!is_ram || !is_local) {
      // kPinned/kHbm are excluded deliberately: their pages come from GPU
      // allocators and are not SHM-backed, so their offsets are meaningless
      // to a client. Remote targets are excluded because the bytes are not on
      // this node at all.
      all_direct = false;
    }
  }

  if (all_direct) {
    out->flags_ |= kShmBlobDirectReadable;
  }

  // Serving-replica extension (issue #886 cache/replication split): publish
  // the first UNTRANSFORMED replica whose entire layout fits inline and
  // qualifies for direct reads (node-local RAM blocks only) — in practice
  // the REPLICA_CACHE copy. Default-refuse discipline: any disqualifying
  // block, unknown target, or oversized layout publishes nothing.
  for (size_t ri = 0; ri < info.replicas_.size(); ++ri) {
    const Replica &rep = info.replicas_[ri];
    if (rep.IsTransformed() || rep.blocks_.empty() ||
        rep.blocks_.size() > kMaxInlineBlocks) {
      continue;
    }
    bool rep_ok = true;
    for (size_t i = 0; i < rep.blocks_.size(); ++i) {
      const BlobBlock &b = rep.blocks_[i];
      ShmBlockDesc &d = out->rep_blocks_[i];
      d.target_pool_ = b.bdev_client_.pool_id_;
      d.target_offset_ = b.target_offset_;
      d.size_ = b.size_;
      d.bdev_type_ = 0;
      d.node_id_ = 0;
      TargetInfo *tinfo = registered_targets_.find(d.target_pool_);
      if (tinfo == nullptr) {
        rep_ok = false;
        break;
      }
      d.bdev_type_ = static_cast<clio::run::u32>(tinfo->bdev_type_);
      const bool is_ram =
          (tinfo->bdev_type_ == clio::run::bdev::BdevType::kRam);
      const bool is_local =
          TargetIsNodeLocal(tinfo->target_query_, d.target_pool_);
      d.node_id_ = is_local ? CLIO_IPC->GetNodeId() : 0xFFFFFFFFu;
      if (!is_ram || !is_local) {
        rep_ok = false;
        break;
      }
    }
    if (rep_ok) {
      out->rep_num_blocks_ = static_cast<clio::run::u32>(rep.blocks_.size());
      out->rep_total_size_ = rep.total_size_cache_;
      out->rep_direct_ = 1;
      break;
    }
    out->rep_num_blocks_ = 0;  // partial fill above must not leak
  }
  return true;
}

/**
 * Whether reads served from a non-primary copy are traced
 * (CLIO_TRACE_COPY_READS=1; diagnosis of #1131).
 * @return true when tracing is on
 */
/**
 * Read-trace level from CLIO_TRACE_COPY_READS: 0 off, 1 reads served from
 * a replica slot (#1131), 2 every read including the primary's -- so a
 * garbage chunk found by a test can be matched to the extents, and thus the
 * array member and slot, it was read from (#1165).
 * @return the level
 */
static int TraceCopyReadsEnv() {
  static const int v = [] {
    const char *e = std::getenv("CLIO_TRACE_COPY_READS");
    if (e == nullptr || e[0] == '\0' || e[0] == '0') return 0;
    if (e[0] == '3') return 3;  // + every put's and free's extents (#1165)
    return e[0] == '2' ? 2 : 1;
  }();
  return v;
}

/**
 * A blob layout as "pool:offset+size ..." (first 32 blocks), the form the
 * extent traces use so one extent can be grepped across reads, puts, frees.
 * @param blocks the blob's blocks
 * @return the layout string
 */
static std::string BlockLayout(const clio::run::priv::vector<BlobBlock> &blocks) {
  std::string layout;
  for (size_t i = 0; i < blocks.size() && i < 32; ++i) {
    layout += std::to_string(blocks[i].bdev_client_.pool_id_.major_) + ":" +
              std::to_string(blocks[i].target_offset_) + "+" +
              std::to_string(blocks[i].size_) + " ";
  }
  return layout;
}

void Runtime::TraceCopyRead(const TagId &tag_id, const std::string &blob_name,
                            int replica_sel,
                            const clio::run::priv::vector<BlobBlock> &blocks,
                            clio::run::u64 offset, clio::run::u64 size,
                            size_t declared_size) {
  // Which copy served a read, and from where: a FOREIGN block found by a
  // test is matched to the copy (and extents) that produced it (#1131).
  std::string layout;
  for (size_t i = 0; i < blocks.size() && i < 32; ++i) {
    layout += std::to_string(blocks[i].bdev_client_.pool_id_.major_) + ":" +
              std::to_string(blocks[i].target_offset_) + "+" +
              std::to_string(blocks[i].size_) + " ";
  }
  HLOG(kWarning, "[copy-read] tag={}.{} blob={} replica={} off={} len={} "
       "declared={} blocks=[{}]", tag_id.major_, tag_id.minor_, blob_name,
       replica_sel, offset, size, declared_size, layout);
}

namespace {
// In-process blob locator (see clio_cte_locate in the core lib). Returns the
// FIRST block's (pool, target offset) — page blobs are single-block.
int CteLocateTrampoline(void *ctx, const void *tag_id_p, const char *name,
                        unsigned long long *pool_u64,
                        unsigned long long *target_off,
                        unsigned long long *stored_size) {
  auto *rt = static_cast<Runtime *>(ctx);
  const auto *tag_id = static_cast<const TagId *>(tag_id_p);
  const std::string key = std::to_string(tag_id->major_) + "." +
                          std::to_string(tag_id->minor_) + "." + name;
  std::shared_ptr<BlobInfo> bi = rt->LocateBlobShared(key);
  if (!bi || bi->blocks_.empty()) return -1;
  // A multi-extent blob has no single (offset, size) — mapping its first
  // block would serve a truncated page. Report it distinctly so the mapper
  // leaves the page on the fetch path.
  if (bi->blocks_.size() != 1) return -2;
  *pool_u64 = bi->blocks_[0].bdev_client_.pool_id_.ToU64();
  *target_off = bi->blocks_[0].target_offset_;
  // STORED size (post-codec): what an in-kernel decompressor must read.
  *stored_size = bi->blocks_[0].size_;
  return 0;
}

/**
 * How many WAL shards of each kind (blob, tag) to open. One per worker, or
 * performance.metadata_log_shards if that is set, and never fewer than the store already has: the worker count changes from
 * run to run (an elastic worker spawned before Create), and a shard left
 * unopened is never truncated, so its records -- older than every later
 * snapshot -- would be replayed on top of it at each restart, bringing
 * back deleted blobs and stale layouts.
 * @param log_path the core's metadata_log_path
 * @param workers the runtime's worker count
 * @param configured performance.metadata_log_shards (0: one per worker)
 * @return the shard count
 */
clio::run::u32 WalShardCount(const std::string &log_path,
                             clio::run::u32 workers,
                             clio::run::u32 configured) {
  if (configured != 0) workers = configured;
  // Test hooks: force the worker-derived count, and (the control) open only
  // that many, as before.
  const std::string forced = ctp::SystemInfo::Getenv("CLIO_TEST_WAL_SHARDS");
  if (!forced.empty()) workers = static_cast<clio::run::u32>(std::stoul(forced));
  clio::run::u32 n = std::max(workers, static_cast<clio::run::u32>(1));
  if (!ctp::SystemInfo::Getenv("CLIO_TEST_WAL_WORKER_SHARDS_ONLY").empty()) {
    return n;
  }
  for (const char *kind : {".blob.", ".tag."}) {
    clio::run::u32 i = n;
    while (std::filesystem::exists(log_path + kind + std::to_string(i))) ++i;
    n = i;
  }
  return n;
}
}  // namespace

std::shared_ptr<BlobInfo> Runtime::LocateBlobShared(const std::string &key) {
  return tag_blob_name_to_info_.get(key);
}


clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  clio_cte_locate_register(&CteLocateTrampoline, this);
  // Initialize unordered_map_ll instances with appropriately sized bucket
  // counts. Tag/blob maps are large to avoid excessive collisions at scale.
  // Target maps stay small — target counts are O(1–10), not O(100K) — so
  // for_each over registered_targets_ does not have to scan 100K empty slots
  // on every PutBlob.
  static const size_t kTargetMapSize = 64;
  targets_ready_.store(false, std::memory_order_release);
  registered_targets_ =
      ctp::priv::unordered_map_ll<clio::run::PoolId, TargetInfo>(kTargetMapSize);
  target_name_to_id_ =
      ctp::priv::unordered_map_ll<std::string, clio::run::PoolId>(kTargetMapSize);
  tag_name_to_id_ =
      ctp::priv::unordered_map_ll<std::string, TagId>(kTagMapSize);
  tag_id_to_info_ = ctp::priv::unordered_map_ll<TagId, std::shared_ptr<TagInfo>>(kTagMapSize);
  tag_blob_name_to_info_ =
      ctp::priv::unordered_map_ll<std::string, std::shared_ptr<BlobInfo>>(kBlobMapSize);

  // Initialize lock vectors for concurrent access
  target_locks_.reserve(kMaxLocks);
  tag_locks_.reserve(kMaxLocks);
  for (size_t i = 0; i < kMaxLocks; ++i) {
    target_locks_.emplace_back(std::make_unique<clio::run::CoRwLock>());
    tag_locks_.emplace_back(std::make_unique<clio::run::CoRwLock>());
  }

  // Get IPC manager for later use
  auto *ipc_manager = CLIO_IPC;

  // Initialize atomic counters
  next_tag_id_minor_ = 1;

  // Initialize WAL vectors (will be opened later if metadata_log_path is set)
  blob_txn_logs_.clear();
  tag_txn_logs_.clear();

  // Get configuration from params (loaded from pool_config.config_ via
  // LoadConfig)
  HLOG(kDebug, "CTE Create: About to call GetParams(), do_compose_={}",
       task->do_compose_);
  auto params = task->GetParams();
  config_ = params.config_;
  HLOG(kDebug,
       "CTE Create: GetParams() returned, storage devices in config: {}",
       config_.storage_.devices_.size());
  if (!ApplyDurability()) {
    task->return_code_ = kCteInvalidDurabilityRc;
    CLIO_CO_RETURN;
  }

  // Configuration is now loaded from compose pool_config via
  // CreateParams::LoadConfig()

  // Build the DPE once from config so ExtendBlob does not pay a heap alloc
  // (and the per-call vtable construction) on every PutBlob.
  dpe_ = DpeFactory::CreateDpe(config_.dpe_.dpe_type_);

  // Store storage configuration in runtime
  storage_devices_ = config_.storage_.devices_;
  HLOG(kDebug, "CTE Create: Copied storage devices to runtime, count: {}",
       storage_devices_.size());

  // Initialize the client with the pool ID
  client_.Init(task->new_pool_id_);

  // Register targets across this container's `neighborhood` window.
  //
  // The prior buggy loop used `target_query = DirectHash(i)` where
  // `i` was the loop iterator alone — every clio_cte_core container
  // on every node registered targets to the same bdev containers
  // (0, 1, ..., neighborhood-1) — and HashBlobToContainer-distributed
  // PutBlobs all funnelled into bdev container 0 (since neighborhood=1
  // made every target route via DirectHash(0)). At 4n × 48 PPN this
  // 144→1 cross-node fan-in saturated libzmq's DEALER send path and
  // the receiving daemon aborted with "Bad address" in tcp.cpp.
  //
  // The intended pattern is a sliding window around the current
  // container: target_query = DirectHash((container_id_ + i) %
  // num_nodes). So clio_cte_core container 0 registers neighborhood
  // targets at bdev containers 0..neighborhood-1, container 1 at
  // 1..neighborhood, etc. With neighborhood=1 each clio_cte_core
  // container registers exactly one target — its own local bdev —
  // and HashBlobToContainer spreads blobs across the N clio_cte_core
  // containers, keeping the write path node-local. Higher neighborhood
  // values give replication breadth without collapsing onto one node.
  if (!storage_devices_.empty()) {
    clio::run::u32 neighborhood_size = config_.targets_.neighborhood_;
    clio::run::u32 num_nodes = ipc_manager->GetNumHosts();
    clio::run::u32 actual_neighborhood = std::min(neighborhood_size, num_nodes);
    HLOG(kDebug,
         "Registering targets across neighborhood window (size: {} nodes, "
         "this container_id_={})",
         actual_neighborhood, container_id_);

    for (size_t device_idx = 0; device_idx < storage_devices_.size();
         ++device_idx) {
      const auto &device = storage_devices_[device_idx];
      clio::run::u64 capacity_bytes = device.capacity_limit_;
      clio::run::bdev::BdevType bdev_type = clio::run::bdev::BdevType::kFile;
      if (device.bdev_type_ == "ram") {
        bdev_type = clio::run::bdev::BdevType::kRam;
      } else if (device.bdev_type_ == "hbm") {
        bdev_type = clio::run::bdev::BdevType::kHbm;
      } else if (device.bdev_type_ == "pinned") {
        bdev_type = clio::run::bdev::BdevType::kPinned;
      } else if (device.bdev_type_ == "noop") {
        bdev_type = clio::run::bdev::BdevType::kNoop;
      } else if (device.bdev_type_ == "s3") {
        bdev_type = clio::run::bdev::BdevType::kS3;
      } else if (device.bdev_type_ == "gcs") {
        bdev_type = clio::run::bdev::BdevType::kGcs;
      } else if (device.bdev_type_ == "daos") {
        bdev_type = clio::run::bdev::BdevType::kDaos;
      }

      // Memory tiers stay node-local (issue #1110): a blob placed in another
      // node's RAM/HBM/pinned buffer pays a network hop on every access
      // (no locality) and dies with that node (no durability), so it is
      // strictly worse than the local copy or a neighbor's disk. The
      // neighborhood therefore spans only persistent tiers; memory tiers
      // register for this node alone (i == 0). An attached existing pool is
      // node-independent and keeps the full window.
      const bool memory_tier = bdev_type == clio::run::bdev::BdevType::kRam ||
                               bdev_type == clio::run::bdev::BdevType::kHbm ||
                               bdev_type == clio::run::bdev::BdevType::kPinned;
      const clio::run::u32 device_window =
          (memory_tier && !device.HasExistingPool()) ? 1u : actual_neighborhood;
      if (device_window < actual_neighborhood) {
        HLOG(kDebug,
             "Device {} ({}) is a memory tier: registered on this node only, "
             "not across the neighborhood of {}",
             device.path_, device.bdev_type_, actual_neighborhood);
      }

      for (clio::run::u32 i = 0; i < device_window; ++i) {
        // Sliding-window neighbor index. Modulo num_nodes wraps the
        // window for containers near the end of the cluster.
        clio::run::u32 target_node =
            (container_id_ + i) % std::max<clio::run::u32>(num_nodes, 1u);

        std::string target_path =
            device.path_ + "_node" + std::to_string(target_node);
        clio::run::PoolQuery target_query =
            clio::run::PoolQuery::DirectHash(target_node);

        // When this storage device binds to an ALREADY-EXISTING pool (e.g. a
        // safe-bdev pool composed elsewhere), route the target at that pool id
        // directly and tell the handler to attach (not create). Otherwise use
        // the per-node 512+idx scheme and create a fresh bdev as before.
        clio::run::u32 attach_existing = 0;
        clio::run::PoolId bdev_id;
        if (device.HasExistingPool()) {
          bdev_id = device.existing_pool_id_;
          attach_existing = 1;
        } else {
          // Keyed off THIS core's pool id so a volatile and a persistent
          // core on one runtime never name the same bdev pool (the
          // canonical core at 512.0 keeps 512+idx).
          bdev_id = clio::run::PoolId(
              task->new_pool_id_.major_ +
                  static_cast<clio::run::u32>(device_idx),
              1 + target_node);
        }

        HLOG(kDebug,
             "Registering target ({}): {} ({}, {} bytes) on node {} (i={}) "
             "with bdev_id=({},{}) attach_existing={}",
             client_.pool_id_, target_path, device.bdev_type_, capacity_bytes,
             target_node, i, bdev_id.major_, bdev_id.minor_, attach_existing);
        // TEST HOOK: CLIO_CTE_REGISTER_DELAY_MS stretches this container's
        // registration so a peer that is already seeding can be shown
        // putting into an empty target list (the 64-node startup race).
        static const clio::run::u64 reg_delay_us = [] {
          const char *e = std::getenv("CLIO_CTE_REGISTER_DELAY_MS");
          return (e != nullptr && *e) ? std::strtoull(e, nullptr, 10) * 1000ull
                                      : 0ull;
        }();
        if (reg_delay_us != 0) {
          HLOG(kWarning, "cte_core Create: test delay of {} ms before registering {}",
               reg_delay_us / 1000, target_path);
          CLIO_CO_AWAIT(clio::run::yield(static_cast<double>(reg_delay_us)));
        }
        auto reg_task = client_.AsyncRegisterTarget(
            target_path, bdev_type, capacity_bytes, target_query, bdev_id,
            clio::run::PoolQuery::Dynamic(), attach_existing,
            device.growth_unit_);
        CLIO_CO_AWAIT(reg_task);
        clio::run::u32 result = reg_task->GetReturnCode();
        if (result == 0) {
          HLOG(kDebug, "  - Registered target: {} on node {}", target_path,
               target_node);
        } else {
          // Left unregistered, this node refuses every put it owns for the
          // whole run (rc 11), which looks exactly like the startup race
          // below. Say so loudly.
          HLOG(kError,
               "Failed to register target {} on node {} (error code: {}); "
               "this container will refuse puts",
               target_path, target_node, result);
        }
      }
    }
  } else {
    HLOG(kWarning, "Warning: No storage devices configured");
  }
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    HLOG(kInfo, "cte_core Create: {} storage target(s) registered; accepting puts",
         target_list_.size());
  }
  targets_ready_.store(true, std::memory_order_release);

  // Queue management has been removed - queues are now managed by CLIO Runtime
  // runtime Local queues (kTargetManagementQueue, kTagManagementQueue,
  // kBlobOperationsQueue, kStatsQueue) are no longer created explicitly

  HLOG(kInfo,
       "CTE Core container created and initialized for pool: {} (ID: {})",
       pool_name_, task->new_pool_id_);

  HLOG(kInfo,
       "Configuration: neighborhood={}, poll_period_ms={}, "
       "stat_targets_period_ms={}",
       config_.targets_.neighborhood_, config_.targets_.poll_period_ms_,
       config_.performance_.stat_targets_period_ms_);

  // A WAL from a newer build cannot be replayed or appended to: refuse the
  // restart rather than start without the metadata it holds.
  if (is_restart_) {
    std::string newer = WalShardOfNewerBuild();
    if (newer.empty()) newer = SnapshotOfNewerBuild();
    if (!newer.empty()) {
      HLOG(kError, "CTE restart: {} was written by a newer build; this build "
           "cannot read it, so pool {} is not started", newer, pool_name_);
      task->return_code_ = kCteNewerFormatRc;
      CLIO_CO_RETURN;
    }
  }

  // If this is a restart, restore metadata from the persistent log
  if (is_restart_) {
    // A corrupt record that slips past the bounds checks must not take the
    // daemon down silently before it binds its port (#725): report it and
    // start with whatever was restored.
    // The snapshot and the WAL are restored separately: a snapshot that
    // fails part-way must not keep any WAL record from replaying (#1616).
    try {
      RestoreMetadataFromLog();
    } catch (const std::exception &e) {
      HLOG(kError,
           "CTE restart: metadata snapshot under {} failed ({}); replaying "
           "the WAL onto the state restored so far",
           config_.performance_.metadata_log_path_, e.what());
      NoteStoreIncomplete("the metadata snapshot");
    }
    try {
      ReplayTransactionLogs();
    } catch (const std::exception &e) {
      HLOG(kError, "CTE restart: WAL replay under {} failed ({})",
           config_.performance_.metadata_log_path_, e.what());
      NoteStoreIncomplete("the metadata log");
    }
    LoadStoreIncomplete();
    BindRestoredNames();
    // Both paths populate the tag table directly (bypassing GetOrAssignTagId's
    // per-insert indexing), so rebuild the regex search index once from the
    // final tag set (#598).
    RebuildTagSearchIndexLocked();
    // Node-local cache copies missed any invalidation sent while this node
    // was down; never serve them after a restart.
    size_t dropped = DropRestoredCacheReplicas();
    if (dropped > 0) {
      HLOG(kInfo, "cte_core Create: dropped {} restored cache copies", dropped);
    }
    // Teach every bdev target's (currently fresh, cursor-at-0) block
    // allocator about the bytes the just-restored blobs/replicas already
    // occupy, BEFORE this container's pool is reachable for new PutBlobs.
    // No co_await between here and targets_ready_ above having been set, so
    // nothing else can interleave on this worker in that window.
    ReserveRestoredBlockSpace();
  }

  if (!is_restart_) DiscardPersistentMetadata();

  // Open WAL files if metadata_log_path is configured
  if (!config_.performance_.metadata_log_path_.empty()) {
    const clio::run::u32 num_workers =
        WalShardCount(config_.performance_.metadata_log_path_,
                      CLIO_WORK_ORCHESTRATOR->GetTotalWorkerCount(),
                      config_.performance_.metadata_log_shards_);
    clio::run::u64 per_worker_capacity = std::max(
        config_.performance_.transaction_log_capacity_bytes_ / num_workers,
        (clio::run::u64)4096);
    blob_txn_logs_.resize(num_workers);
    tag_txn_logs_.resize(num_workers);
    // A store an older build wrote keeps WAL3 framing, which that build can
    // still read, until this build's first snapshot covers its records (by
    // now restored and replayed above) and rewrites the shards as WAL4.
    const bool wal3_store = WalStoreHasWal3Shard();
    if (wal3_store) {
      HLOG(kInfo, "WAL: {} holds shards an older build wrote; they stay WAL3 "
           "until the first snapshot", config_.performance_.metadata_log_path_);
    }
    for (clio::run::u32 i = 0; i < num_workers; ++i) {
      blob_txn_logs_[i] = std::make_unique<TransactionLog>();
      blob_txn_logs_[i]->Configure(config_.performance_.metadata_log_path_ +
                                       ".blob." + std::to_string(i),
                                   per_worker_capacity);
      // Every shard of this container draws its per-record seq from the SAME
      // atomic (next_wal_seq_), so ReplayTransactionLogs can merge shards
      // back into true write order regardless of which worker's shard a
      // record landed in (see TransactionLog::SetSeqCounter docstring).
      blob_txn_logs_[i]->SetSeqCounter(&next_wal_seq_);
      blob_txn_logs_[i]->SetNewFileWal4(!wal3_store);
      tag_txn_logs_[i] = std::make_unique<TransactionLog>();
      tag_txn_logs_[i]->Configure(
          config_.performance_.metadata_log_path_ + ".tag." + std::to_string(i),
          per_worker_capacity);
      tag_txn_logs_[i]->SetSeqCounter(&next_wal_seq_);
      tag_txn_logs_[i]->SetNewFileWal4(!wal3_store);
    }
    // Seqs continue past the last cut: the records below it may be gone (a
    // snapshot truncated them, a reboot cut what followed), and a new record
    // with a seq below it would count as committed before a round covered
    // it.
    if (open_commit_cut_ > next_wal_seq_.load()) {
      next_wal_seq_.store(open_commit_cut_);
    }
    // The shards exist for the container's whole life (writers index them
    // without a lock); only whether they write changes with the class.
    if (!IsVolatileCore()) ActivateWal();
    HLOG(kInfo, "WAL: {} blob and {} tag transaction logs ({})", num_workers,
         num_workers, IsVolatileCore() ? "closed while volatile" : "open");
  }
  CLIO_CO_AWAIT(AdoptExtentsAfterRestart());

  // Start periodic StatTargets task to keep target stats updated
  clio::run::u32 stat_period_ms = config_.performance_.stat_targets_period_ms_;
  if (stat_period_ms > 0) {
    HLOG(kInfo, "Starting periodic StatTargets task with period {} ms",
         stat_period_ms);
    client_.AsyncStatTargets(clio::run::PoolQuery::Local(), stat_period_ms);
  }

  // Spawn periodic FlushMetadata if metadata_log_path is configured and period
  // > 0
  if (!config_.performance_.metadata_log_path_.empty() &&
      config_.performance_.flush_metadata_period_ms_ > 0) {
    client_.AsyncFlushMetadata(
        clio::run::PoolQuery::Local(),
        config_.performance_.flush_metadata_period_ms_ * 1000.0);
  }

  // The core moves no data between durability classes (a core is uniform),
  // so there is no periodic data flush and no stop-time flush here: both
  // belong to the write-back cache module above the cores. The stop hook
  // only quiesces the tier moves of the data reorganizer module above.
  RegisterStopHook();

  // Re-serialize the params back into chimod_params_ (a
  // clio::run::priv::string) so the client's GetParams() sees the OUT
  // fields after Wait().
  WriteCreateOut(task.get());

  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::WriteCreateOut(clio::run::admin::CreatePoolFields *create_task) {
  CreateParams out_params;
  out_params.config_ = config_;
  out_params.cache_keys_ = FindFrontCache();
  clio::run::Task::Serialize(CLIO_PRIV_ALLOC, create_task->chimod_params_,
                             out_params);
}

void Runtime::FillExistingCreate(clio::run::Task *create_task) {
  auto *t = static_cast<clio::run::admin::CreatePoolFields *>(create_task);
  if (t->do_compose_) {
    return;  // chimod_params_ holds the compose PoolConfig; nobody reads OUT
  }
  WriteCreateOut(t);
}

ShmCacheKeys Runtime::FindFrontCache() const {
  ShmCacheKeys keys;
  auto *ipc = CLIO_IPC;
  auto *meta = ipc->GetMetadataAllocator();
  const clio::run::MetadataDirectory *dir = ipc->GetMetadataDirectory();
  if (meta == nullptr || dir == nullptr) {
    return keys;
  }
  auto *pm = CLIO_POOL_MANAGER;
  constexpr int kMaxChainHops = 32;
  for (clio::run::u32 i = 0;
       i < dir->num_entries_ && i < clio::run::MetadataDirectory::kMaxEntries;
       ++i) {
    const auto &e = dir->entries_[i];
    if (e.pool_id_ == 0 || e.root_off_ == 0) {
      continue;
    }
    // Every registered root is some module's; only a cache Locator carries
    // this magic (the directory is runtime-written, so the read is in
    // bounds of the metadata segment).
    const auto *loc = reinterpret_cast<const wtc::Locator *>(
        reinterpret_cast<const char *>(meta) + e.root_off_);
    if (loc->magic_ != wtc::Locator::kMagic ||
        loc->ready_.load(std::memory_order_acquire) != 1) {
      continue;
    }
    // Walk the cache's chain of next pools down to its bottom.
    clio::run::PoolId cur = clio::run::PoolId::FromU64(e.pool_id_);
    for (int hop = 0; hop < kMaxChainHops && !cur.IsNull(); ++hop) {
      if (cur == pool_id_) {
        // Later directory entries were registered later: the last ready
        // match is the newest cache fronting this pool.
        keys.runtime_pid_ = loc->runtime_pid_;
        keys.cache_pool_ = e.pool_id_;
        keys.root_off_ = loc->root_off_;
        keys.entry_pool_ = loc->entry_pool_;
        break;
      }
      clio::run::DynamicContainer c = pm->GetLocalContainer(cur);
      if (!c) {
        break;
      }
      cur = c.get()->GetNextPool();
    }
  }
  return keys;
}

bool Runtime::ApplyDurability() {
  std::string error;
  CoreDurability cls = CoreDurability::kVolatile;
  if (!config_.ResolveDurability(&cls, &error)) {
    HLOG(kError, "cte_core Create ({}): invalid durability: {}", pool_name_,
         error);
    return false;
  }
  durability_class_.store(cls, std::memory_order_release);
  // A volatile core starts empty: nothing is restored, and its WAL shards
  // stay closed (records are dropped) unless SetDurability makes it
  // persistent.
  if (IsVolatileCore()) is_restart_ = false;
  const bool has_log = !config_.performance_.metadata_log_path_.empty();
  HLOG(kInfo, "cte_core Create ({}): {} core ({}), WAL {}", pool_name_,
       IsVolatileCore() ? "volatile" : "persistent",
       config_.durability_.empty() ? "inferred from its bdevs" : "stated",
       !has_log ? "off (no metadata_log_path)"
                : (IsVolatileCore() ? "off while volatile" : "on"));
  return true;
}

clio::run::bdev::PersistenceLevel Runtime::RegisteringTargetLevel(
    RegisterTargetTask &task) {
  using clio::run::bdev::PersistenceLevel;
  if (task.persistence_level_ >= 0) {
    return task.persistence_level_ >= static_cast<int>(PersistenceLevel::kLongTerm)
               ? PersistenceLevel::kLongTerm
               : static_cast<PersistenceLevel>(task.persistence_level_);
  }
  const int configured = ConfiguredPersistenceLevel(task.target_name_.str());
  return configured >= 0 ? static_cast<PersistenceLevel>(configured)
                         : PersistenceLevel::kVolatile;
}

clio::run::u32 Runtime::CheckTargetDurability(
    const std::string &target_name, clio::run::bdev::PersistenceLevel level) {
  const bool volatile_bdev =
      level == clio::run::bdev::PersistenceLevel::kVolatile;
  if (!IsVolatileCore() && volatile_bdev) {
    HLOG(kError,
         "cte_core ({}): refusing volatile bdev '{}': this core is "
         "persistent (set persistence_level on the bdev, or make the core "
         "volatile)",
         pool_name_, target_name);
    return kCteVolatileTargetRc;
  }
  if (IsVolatileCore() && !volatile_bdev) {
    HLOG(kWarning,
         "cte_core ({}): persistent bdev '{}' registered in a volatile core; "
         "its data will not survive a restart",
         pool_name_, target_name);
  }
  return 0;
}

bool Runtime::HasVolatileTarget() {
  for (const auto &t : target_list_) {
    if (t.persistence_level_ == clio::run::bdev::PersistenceLevel::kVolatile) {
      return true;
    }
  }
  return false;
}

void Runtime::ActivateWal() {
  // Before any record of this run: a power loss from here on is seen by
  // the next start as a reboot.
  RecordBootId();
  // The commit file (#1615), like the boot id, only once the core writes a
  // WAL: a volatile core creates nothing at metadata_log_path. Opened once;
  // opening drops a torn tail, so every record appended from now on is
  // visible to a replay.
  if (!commit_log_.IsOpen() &&
      !commit_log_.Open(CommitFilePath(), open_commit_cut_)) {
    HLOG(kError, "WAL: cannot open the commit file {}; every fsync fails "
         "until it can be written", CommitFilePath());
  }
  for (auto &log : blob_txn_logs_) {
    if (log) log->Activate();
  }
  for (auto &log : tag_txn_logs_) {
    if (log) log->Activate();
  }
}

void Runtime::DeactivateWal() {
  for (auto &log : blob_txn_logs_) {
    if (log) log->Deactivate();
  }
  for (auto &log : tag_txn_logs_) {
    if (log) log->Deactivate();
  }
}

clio::run::TaskResume Runtime::SetDurability(
    clio::run::shared_ptr<SetDurabilityTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 want = task->durability_;
  task->previous_ =
      IsVolatileCore() ? kCteDurabilityVolatile : kCteDurabilityPersistent;
  if (want != kCteDurabilityVolatile && want != kCteDurabilityPersistent) {
    task->return_code_ = kCteInvalidDurabilityRc;
    CLIO_CO_RETURN;
  }
  if (want == task->previous_) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  if (want == kCteDurabilityVolatile) {
    durability_class_.store(CoreDurability::kVolatile,
                            std::memory_order_release);
    DeactivateWal();
    HLOG(kInfo, "cte_core ({}): now volatile; WAL off", pool_name_);
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }
  // To persistent. Holding the target write lock makes the check and the
  // switch atomic with respect to RegisterTarget's insert.
  {
    clio::run::ScopedCoRwWriteLock write_lock(target_lock_);
    if (HasVolatileTarget()) {
      HLOG(kWarning,
           "cte_core ({}): stays volatile: a volatile bdev is registered",
           pool_name_);
      task->return_code_ = kCteVolatileTargetRc;
      CLIO_CO_RETURN;
    }
    durability_class_.store(CoreDurability::kPersistent,
                            std::memory_order_release);
  }
  if (!config_.performance_.metadata_log_path_.empty()) {
    // Open the WAL first, then snapshot: a record logged in between is in
    // both, and replay applies only records newer than the snapshot.
    ActivateWal();
    auto snap = client_.AsyncFlushMetadata(clio::run::PoolQuery::Local(), 0);
    CLIO_CO_AWAIT(snap);
    if (snap->GetReturnCode() != 0) {
      HLOG(kError, "cte_core ({}): snapshot after becoming persistent failed "
           "(rc {})", pool_name_, snap->GetReturnCode());
    }
  }
  HLOG(kInfo, "cte_core ({}): now persistent; WAL {}", pool_name_,
       config_.performance_.metadata_log_path_.empty() ? "off (no path)"
                                                       : "on");
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RegisterStopHook() {
  auto *manager = CLIO_RUNTIME_MANAGER;
  if (manager == nullptr) return;
  stop_hook_id_ = manager->AddStopHook([this]() {
    // No new tier moves from here on (#1137): the drain that follows waits
    // for the ones in flight (GetWorkRemaining). The hook is removed in
    // Destroy/~Runtime, so `this` outlives every call.
    stopping_.store(true, std::memory_order_release);
  });
}

void Runtime::SyncAndCloseLogs() {
  if (!SyncLogs()) {
    HLOG(kError, "SyncAndCloseLogs: a WAL shard is not durable; changes "
         "since its last good sync may be lost");
  }
  for (auto &log : blob_txn_logs_) {
    if (log) log->Close();
  }
  blob_txn_logs_.clear();
  for (auto &log : tag_txn_logs_) {
    if (log) log->Close();
  }
  tag_txn_logs_.clear();
}

bool Runtime::SyncLogs() {
  // Only Sync(): the shard vectors and their files stay as they are, so a
  // record appended concurrently still reaches the file.
  bool ok = true;
  for (auto &log : blob_txn_logs_) {
    if (log && !log->Sync()) ok = false;
  }
  for (auto &log : tag_txn_logs_) {
    if (log && !log->Sync()) ok = false;
  }
  return ok;
}

Runtime::~Runtime() {
  // Mirror Destroy()'s cleanup so deleting the container on graceful shutdown
  // frees this module's runtime-heap state (the member containers below are
  // also RAII, but closing the WAL files explicitly here is the safe, intended
  // teardown). Destructor-safe: no task/RunContext, no coroutine, no worker
  // state access.
  if (stop_hook_id_ != 0) {
    auto *manager = CLIO_RUNTIME_MANAGER;
    if (manager != nullptr) manager->RemoveStopHook(stop_hook_id_);
  }
  sync_pool_.Stop();  // its calls name the shards closed below
  SyncAndCloseLogs();

  registered_targets_.clear();
  target_list_.clear();
  target_name_to_id_.clear();
  tag_name_to_id_.clear();
  tag_id_to_info_.clear();
  tag_blob_name_to_info_.clear();
  BlobIndexClear();
  storage_devices_.clear();
  target_locks_.clear();
  tag_locks_.clear();
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // A per-pool destroy runs while other tasks of this container may still be
  // in flight: their WAL appends and map accesses must stay valid. So this
  // only makes the logs durable (SyncLogs leaves them open: closing them or
  // clearing the shard vectors under a concurrent Log() would drop or crash
  // that record), and the in-memory maps are kept. A stop (restartable) keeps
  // the WAL for the next start; a removal with DeleteData discards it.
  try {
    namespace admin = clio::run::admin;
    const bool quiesce_only =
        (task->destruction_flags_ & admin::kDestroyPoolQuiesceOnly) != 0;
    const bool delete_data =
        (task->destruction_flags_ & admin::kDestroyPoolDeleteData) != 0;
    SyncLogs();
    if (!quiesce_only) {
      // The pool is going away: no stop-time work from this container.
      if (stop_hook_id_ != 0) {
        auto *manager = CLIO_RUNTIME_MANAGER;
        if (manager != nullptr) manager->RemoveStopHook(stop_hook_id_);
        stop_hook_id_ = 0;
      }
      if (delete_data) DiscardPersistentMetadata();
    }
    task->return_code_ = 0;
  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::IsNodeLocalRefTag(const TagId &tag_id) {
  std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(tag_id);
  if (ti == nullptr || ti->fault_pool_id_.IsNull()) return false;
  const std::string p = ti->fault_params_.str();
  return p.compare(0, 6, "fault:") == 0;  // CAE ingest-on-fault tag
}

/**
 * Resolve a Dynamic pool query for a CTE task into a concrete route.
 *
 * The rule: a Dynamic query is resolved by HASHING the task's key to its
 * owner container, or LOCALLY when the operation is a per-container scan or
 * answer. A Dynamic query is never resolved to Broadcast. A caller that wants
 * the cluster-wide view passes PoolQuery::Broadcast() explicitly.
 *
 * Only called by the IPC manager for Dynamic queries; explicit routes pass
 * through untouched.
 *
 * @param task the CTE task whose method_ selects the rule
 * @return the concrete PoolQuery the task should be routed with
 */
clio::run::PoolQuery Runtime::ScheduleTask(const clio::run::shared_ptr<clio::run::Task> &task) {
  using namespace clio::cte::core;
  switch (task->method_) {
    // Methods that route locally
    case Method::kRegisterTarget:
    case Method::kUnregisterTarget:
    case Method::kListTargets:
    case Method::kStatTargets:
    case Method::kGetTargetInfo:
      return clio::run::PoolQuery::Local();

    // Tag names are flat. A name's binding lives on the container the name
    // hashes to; a tag's name list on its home (TagHomeHash of its id).
    case Method::kGetOrCreateTag: {
      auto typed = task.template Cast<GetOrCreateTagTask<CreateParams>>();
      return clio::run::PoolQuery::DirectHash(NameHash(typed->tag_name_.str()));
    }
    case Method::kDelTag: {
      auto typed = task.template Cast<DelTagTask>();
      if (typed->tag_id_.IsNull()) {
        return clio::run::PoolQuery::DirectHash(NameHash(typed->tag_name_.str()));
      }
      return clio::run::PoolQuery::DirectHash(TagHomeHash(typed->tag_id_));
    }
    case Method::kRenameTag: {
      auto typed = task.template Cast<RenameTagTask>();
      if (typed->tag_id_.IsNull()) {
        return clio::run::PoolQuery::DirectHash(NameHash(typed->old_name_.str()));
      }
      return clio::run::PoolQuery::DirectHash(TagHomeHash(typed->tag_id_));
    }
    case Method::kGetOrCreateTagAlias: {
      auto typed = task.template Cast<GetOrCreateTagAliasTask>();
      return clio::run::PoolQuery::DirectHash(NameHash(typed->alias_name_.str()));
    }
    case Method::kGetTagName: {
      auto typed = task.template Cast<GetTagNameTask>();
      return clio::run::PoolQuery::DirectHash(TagHomeHash(typed->tag_id_));
    }
    case Method::kGetNumAliases: {
      auto typed = task.template Cast<GetNumAliasesTask>();
      if (typed->tag_id_.IsNull()) {
        return clio::run::PoolQuery::DirectHash(NameHash(typed->tag_name_.str()));
      }
      return clio::run::PoolQuery::DirectHash(TagHomeHash(typed->tag_id_));
    }
    // The batched name verb routes its own steps from wherever it runs.
    case Method::kUpdateTagNames:
      return clio::run::PoolQuery::Local();

    // Blob operations: hash blob name to container -- except on a CAE
    // INGEST-ON-FAULT tag (fault_params "fault:..."): its source is readable
    // from every node, so each node ingests and keeps the blobs it reads. Routing those to
    // a hashed owner only added a network hop per page (and a remote fault
    // round trip that returned wrong data at 2+ nodes).
    case Method::kPutBlob: {
      auto typed = task.template Cast<PutBlobTask>();
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      return HashBlobToContainer(typed->tag_id_, typed->GetBlobName());
    }
    case Method::kGetBlob: {
      auto typed = task.template Cast<GetBlobTask>();
      // Ingest-on-fault tag: served on this node (see above).
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      clio::run::PoolQuery q =
          HashBlobToContainer(typed->tag_id_, typed->GetBlobName());
      // Routed to a stand-in: tell it, so a miss there is never "no blob".
      if (q.IsDirectIdMode()) {
        typed->context_.op_flags_ |= Context::kStandInRead;
      }
      return q;
    }
    case Method::kReorganizeBlob: {
      auto typed = task.template Cast<ReorganizeBlobTask>();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kDelBlob: {
      auto typed = task.template Cast<DelBlobTask>();
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kGetBlobScore: {
      auto typed = task.template Cast<GetBlobScoreTask>();
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kGetBlobSize: {
      auto typed = task.template Cast<GetBlobSizeTask>();
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kGetResidency: {
      // Blob-keyed, so it must reach the container that OWNS the blob.
      // Without this the task fell to the default (the client's Dynamic
      // query, resolved as LOCAL), and on more than one node a probe for a
      // remotely-owned blob would find no BlobInfo and report exists_ = 0 --
      // which a caller is entitled to read as "hole, zeros are correct".
      // Absence is the one answer this op must never get wrong.
      auto typed = task.template Cast<GetResidencyTask>();
      if (IsNodeLocalRefTag(typed->tag_id_)) return clio::run::PoolQuery::Local();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kRegisterReplicaContainer: {
      // Coherence registration must land on the blob's OWNER container —
      // that is whose next primary write performs the invalidation.
      auto typed = task.template Cast<RegisterReplicaContainerTask>();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }
    case Method::kMultiPutBlob: {
      // Route by the FIRST put's blob (single-node/local semantics — see the
      // task's doc comment; all puts in a batch must map to one container).
      auto typed = task.template Cast<MultiPutBlobTask>();
      return HashBlobToContainer(typed->route_tag_id_,
                                 typed->route_blob_.str());
    }
    case Method::kMultiDelBlob: {
      // Route by the first blob, like MultiPutBlob; the handler splits the
      // rest by owner.
      auto typed = task.template Cast<MultiDelBlobTask>();
      return HashBlobToContainer(typed->route_tag_id_,
                                 typed->route_blob_.str());
    }
    case Method::kGetBlobInfo: {
      auto typed = task.template Cast<GetBlobInfoTask>();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }

    // Per-container scan: each container answers for the tags it holds.
    case Method::kTagQuery:
      return clio::run::PoolQuery::Local();
    case Method::kTruncateBlob: {
      // Blob-keyed: it must reach the container that OWNS the blob. The
      // default (Local) silently truncated nothing on every other node.
      auto typed = task.template Cast<TruncateBlobTask>();
      return HashBlobToContainer(typed->tag_id_, typed->blob_name_.str());
    }

    // GetTagSize answers for the blobs this container holds. A caller that
    // wants the cluster-wide size passes Broadcast(0.0f) explicitly.
    case Method::kGetTagSize:
      return clio::run::PoolQuery::Local();

    // A tag's xattr section lives on the container its id hashes to.
    case Method::kTagXattr: {
      auto typed = task.template Cast<TagXattrTask>();
      return TagXattrOwner(typed->tag_id_);
    }

    // Per-container scans and answers: each container reports its own share.
    // A caller that wants the cluster-wide answer passes Broadcast explicitly.
    case Method::kGetContainedBlobs:
    case Method::kBlobQuery:
    case Method::kListBlobStats:
    case Method::kEvict:
      return clio::run::PoolQuery::Local();

    default:
      return task->pool_query_;
  }
}

clio::run::TaskResume Runtime::RegisterTarget(clio::run::shared_ptr<RegisterTargetTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string target_name = task->target_name_.str();
    clio::run::bdev::BdevType bdev_type = task->bdev_type_;
    clio::run::u64 total_size = task->total_size_;
    clio::run::PoolId bdev_pool_id = task->bdev_id_;
    HLOG(kDebug, "Registering target ({}): {} ({} bytes) with bdev_id=({},{})",
         client_.pool_id_, target_name, total_size, bdev_pool_id.major_,
         bdev_pool_id.minor_);

    // Durability rule, before any bdev is created: a persistent core
    // refuses a volatile bdev; a volatile core warns about a persistent one.
    const clio::run::bdev::PersistenceLevel target_level =
        RegisteringTargetLevel(*task);
    const clio::run::u32 durability_rc =
        CheckTargetDurability(target_name, target_level);
    if (durability_rc != 0) {
      task->return_code_ = durability_rc;
      CLIO_CO_RETURN;
    }

    // Create bdev client and container first to get the TargetId (pool_id)
    clio::run::bdev::Client bdev_client;
    std::string bdev_pool_name =
        target_name;  // Use target_name as the bdev pool name

    const bool attach_existing = (task->attach_existing_ != 0);

    if (attach_existing) {
      // ATTACH path: bind to an ALREADY-EXISTING pool (e.g. a safe-bdev pool)
      // at bdev_pool_id WITHOUT creating it. The pool must implement the bdev
      // task interface (AllocateBlocks/FreeBlocks/Write/Read/GetStats), which
      // safe-bdev does. Routing is purely by pool id, so the module name is
      // never referenced here.
      bdev_client.Init(bdev_pool_id);
      HLOG(kDebug,
           "RegisterTarget: ATTACH to existing pool ({},{}), target_name={}",
           bdev_pool_id.major_, bdev_pool_id.minor_, target_name);
    } else {
      HLOG(kDebug, "Creating bdev with pool ID: major={}, minor={}",
           bdev_pool_id.major_, bdev_pool_id.minor_);

      // Create the bdev container ON THE TARGET NODE ONLY. A per-node tier
      // is one container; the previous Dynamic query became a Broadcast for
      // a pool that did not exist yet and instantiated a container on every
      // node -- N pool creates per node, N^2 cluster-wide (4,096 at 64
      // nodes), which is what stalled node 5 at 16 nodes long enough to be
      // declared dead (RELIABILITY.md defect 12). Same pattern as a
      // compose entry with `pool_query: local`: the container is composed
      // where it lives. Routing to it from elsewhere (neighborhood > 1)
      // needs only the pool's address map, which the registrant seeds
      // below without creating anything.
      auto *ipc_manager = CLIO_IPC;
      const clio::run::u32 num_hosts = static_cast<clio::run::u32>(
          std::max<size_t>(ipc_manager->GetNumHosts(), 1));
      const clio::run::u32 this_node =
          static_cast<clio::run::u32>(ipc_manager->GetNodeId());
      const clio::run::u32 target_node =
          task->target_query_.IsDirectHashMode()
              ? task->target_query_.GetHash() % num_hosts
              : this_node;
      const clio::run::PoolQuery pool_query =
          target_node == this_node
              ? clio::run::PoolQuery::Local()
              : clio::run::PoolQuery::Physical(target_node);
      HLOG(kDebug,
           "RegisterTarget: Creating bdev with custom_pool_id=({},{}), "
           "target_name={} on node {} (this node {})",
           bdev_pool_id.major_, bdev_pool_id.minor_, target_name, target_node,
           this_node);
      auto create_task = bdev_client.AsyncCreate(
          pool_query, target_name, bdev_pool_id, bdev_type, total_size,
          /*io_depth=*/32, /*alignment=*/4096, /*perf_metrics=*/nullptr,
          /*alloc_log_path=*/"", task->growth_unit_,
          // The target's CONFIGURED persistence: a tier explicitly marked
          // volatile drops its blocks on recovery anyway, so its bdev may skip
          // the allocator WAL. A target with no configured level (registered
          // at runtime, or no persistence_level key) passes -1 and keeps the
          // WAL -- GetPersistenceLevelForTarget's kVolatile fallback is not a
          // promise that its blocks are disposable.
          ConfiguredPersistenceLevel(target_name),
          // The tier's s3: / gcs: block (endpoint, region, credentials).
          ConfiguredBdevExt(target_name),
          // Found full, it gets what its reserve lacks (#1684).
          ReserveBytes(total_size, GetPersistenceLevelForTarget(target_name)));
      CLIO_CO_AWAIT(create_task);
      if (create_task->return_code_ == 0 && target_node != this_node) {
        // The pool exists only on target_node, so this node has no metadata
        // for it: SendIn would find no static container to serialize with and
        // drop every task to it (issue #1110 -- GetStats below never returned
        // and the CTE create hung). Learn the pool's routing (metadata,
        // ContainerId == NodeId address map, static container) without
        // creating a container here.
        auto *pool_manager = CLIO_POOL_MANAGER;
        if (!pool_manager->RegisterRemotePool(
                create_task->new_pool_id_, target_name,
                create_task->chimod_name_.str(),
                create_task->chimod_params_.str(), num_hosts)) {
          HLOG(kError,
               "RegisterTarget: cannot route to remote bdev ({},{}) '{}' on "
               "node {}",
               create_task->new_pool_id_.major_,
               create_task->new_pool_id_.minor_, target_name, target_node);
          task->return_code_ = 1;
          CLIO_CO_RETURN;
        }
      }
      HLOG(kDebug,
           "RegisterTarget: After create, create_task->new_pool_id_=({},{}), "
           "create_task->return_code_={}",
           create_task->new_pool_id_.major_, create_task->new_pool_id_.minor_,
           create_task->return_code_.load());
      bdev_client.pool_id_ = create_task->new_pool_id_;
      bdev_client.return_code_ = create_task->return_code_;
      HLOG(kDebug,
           "RegisterTarget: After assignment, bdev_client.pool_id_=({},{})",
           bdev_client.pool_id_.major_, bdev_client.pool_id_.minor_);

      // Check if creation was successful
      if (bdev_client.return_code_ != 0) {
        HLOG(kError, "Failed to create bdev container {} : {}", target_name,
             bdev_client.return_code_);
        task->return_code_ = 1;
        CLIO_CO_RETURN;
      }
    }

    // Get the TargetId (bdev_client's pool_id) for indexing
    clio::run::PoolId target_id = bdev_client.pool_id_;

    // Check if target is already registered using TargetId
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      TargetInfo *existing_target = registered_targets_.find(target_id);
      if (existing_target != nullptr) {
        CLIO_CO_RETURN;
      }
    }

    // Get actual statistics from bdev using AsyncGetStats method. For the
    // ATTACH path this doubles as a liveness probe: a failed GetStats means
    // the existing pool is not reachable, so we refuse to register it.
    clio::run::u64 remaining_size;
    auto stats_task = bdev_client.AsyncGetStats(task->target_query_);
    CLIO_CO_AWAIT(stats_task);
    if (attach_existing && stats_task->GetReturnCode() != 0) {
      HLOG(kError,
           "RegisterTarget: existing pool ({},{}) failed GetStats (rc={}); "
           "refusing to bind target '{}'",
           bdev_pool_id.major_, bdev_pool_id.minor_,
           stats_task->GetReturnCode(), target_name);
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
    clio::run::bdev::PerfMetrics perf_metrics = stats_task->metrics_;
    remaining_size = stats_task->remaining_size_;

    // Create target info with bdev client and performance stats
    TargetInfo target_info(target_name, bdev_pool_name);
    HLOG(kDebug, "RegisterTarget: Before move, bdev_client.pool_id_=({},{})",
         bdev_client.pool_id_.major_, bdev_client.pool_id_.minor_);
    target_info.bdev_client_ = std::move(bdev_client);
    HLOG(
        kDebug,
        "RegisterTarget: After move, target_info.bdev_client_.pool_id_=({},{})",
        target_info.bdev_client_.pool_id_.major_,
        target_info.bdev_client_.pool_id_.minor_);
    target_info.target_query_ =
        task->target_query_;  // Store target query for bdev API calls
    target_info.bytes_read_ = 0;
    target_info.bytes_written_ = 0;
    target_info.ops_read_ = 0;
    target_info.ops_written_ = 0;
    // Check if this target has a manually configured score from storage device
    // config
    float manual_score = GetManualScoreForTarget(target_name);
    if (manual_score >= 0.0f) {
      target_info.target_score_ = manual_score;  // Use configured manual score
      HLOG(kDebug, "Target '{}' using manual score: {:.2f}", target_name,
           manual_score);
    } else {
      target_info.target_score_ =
          0.0f;  // Will be calculated based on performance metrics
    }
    if (attach_existing) {
      // For an attached pool the config has no authoritative capacity; the
      // existing pool's GetStats is the source of truth for free space.
      target_info.remaining_space_ = remaining_size;
      // Existing pools (e.g. safe-bdev) may report default/zero perf metrics.
      // DPE selection needs a nonzero bandwidth to consider the target, so
      // fall back to a reasonable default when the pool didn't supply one.
      // (target_score_ from config still drives ranking; this just keeps the
      // target eligible.)
      if (perf_metrics.read_bandwidth_mbps_ <= 0.0) {
        perf_metrics.read_bandwidth_mbps_ = 1000.0;  // 1 GB/s placeholder
      }
      if (perf_metrics.write_bandwidth_mbps_ <= 0.0) {
        perf_metrics.write_bandwidth_mbps_ = 1000.0;  // 1 GB/s placeholder
      }
    } else {
      target_info.remaining_space_ =
          total_size;  // Use actual remaining space from bdev
    }
    // Max (total) capacity, fixed for the life of the target. Attached pools
    // have no authoritative config capacity, so use their reported free space.
    target_info.max_capacity_ = attach_existing ? remaining_size : total_size;
    target_info.perf_metrics_ =
        perf_metrics;  // Store the entire PerfMetrics structure
    target_info.expected_ttl_days_ = stats_task->predicted_ttl_days_;
    target_info.persistence_level_ = target_level;
    target_info.bdev_type_ = task->bdev_type_;

    // Register the target using TargetId as key. Mirror into target_list_ so
    // iteration sites (ExtendBlob, ListTargets, StatTargets, FlushData) can
    // walk live entries directly without scanning empty map slots.
    {
      clio::run::ScopedCoRwWriteLock write_lock(target_lock_);
      // SetDurability may have made the core persistent while the bdev was
      // being created; it checks for volatile targets under this same lock.
      if (!IsVolatileCore() &&
          target_level == clio::run::bdev::PersistenceLevel::kVolatile) {
        HLOG(kError,
             "cte_core ({}): refusing volatile bdev '{}': the core became "
             "persistent during registration (bdev pool left in place)",
             pool_name_, target_name);
        task->return_code_ = kCteVolatileTargetRc;
        CLIO_CO_RETURN;
      }
      registered_targets_.insert_or_assign(target_id, target_info);
      target_name_to_id_.insert_or_assign(
          target_name,
          target_id);  // Maintain reverse lookup
      // Replace existing entry if present, else append.
      bool found_in_list = false;
      for (auto &t : target_list_) {
        if (t.bdev_client_.pool_id_ == target_id) {
          t = target_info;
          found_in_list = true;
          break;
        }
      }
      if (!found_in_list) {
        target_list_.push_back(target_info);
      }
    }

    task->return_code_ = 0;  // Success
    HLOG(kDebug,
         "Target '{}' registered with ID (major={}, minor={}) - bdev pool: {} "
         "(type={}, path={}, "
         "size={}, remaining={})",
         target_name, target_id.major_, target_id.minor_, bdev_pool_name,
         static_cast<int>(bdev_type), target_name, total_size, remaining_size);
    HLOG(kDebug,
         "  Initial statistics: read_bw={} MB/s, write_bw={} MB/s, "
         "avg_latency={} μs, iops={}",
         perf_metrics.read_bandwidth_mbps_, perf_metrics.write_bandwidth_mbps_,
         (target_info.perf_metrics_.read_latency_us_ +
          target_info.perf_metrics_.write_latency_us_) /
             2.0,
         perf_metrics.iops_);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::UnregisterTarget(
    clio::run::shared_ptr<UnregisterTargetTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string target_name = task->target_name_.str();

    // Check if target exists and remove it (don't destroy bdev container)
    {
      clio::run::ScopedCoRwWriteLock write_lock(target_lock_);

      // Look up TargetId from target_name (under lock)
      clio::run::PoolId *target_id_ptr = target_name_to_id_.find(target_name);
      if (target_id_ptr == nullptr) {
        task->return_code_ = 1;
        CLIO_CO_RETURN;
      }

      // Copy by value: target_id_ptr points into the map node that
      // erase(target_name) below frees, and target_id is still read in the
      // target_list_ loop after that (ASan heap-use-after-free, issue #520).
      const clio::run::PoolId target_id = *target_id_ptr;
      if (!registered_targets_.contains(target_id)) {
        task->return_code_ = 1;
        CLIO_CO_RETURN;
      }

      registered_targets_.erase(target_id);
      target_name_to_id_.erase(target_name);  // Remove reverse lookup
      // Remove from target_list_ via swap-and-pop (order doesn't matter)
      for (size_t i = 0; i < target_list_.size(); ++i) {
        if (target_list_[i].bdev_client_.pool_id_ == target_id) {
          if (i + 1 != target_list_.size()) {
            target_list_[i] = target_list_.back();
          }
          target_list_.pop_back();
          break;
        }
      }
    }

    task->return_code_ = 0;  // Success
    HLOG(kDebug, "Target '{}' unregistered", target_name);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListTargets(clio::run::shared_ptr<ListTargetsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Clear the output vector and populate with current target names
    task->target_names_.clear();

    clio::run::ScopedCoRwReadLock read_lock(target_lock_);

    // Populate target name list from the contiguous mirror (live entries only)
    task->target_names_.reserve(target_list_.size());
    for (const auto &t : target_list_) {
      task->target_names_.push_back(t.target_name_.str());
    }

    task->return_code_ = 0;  // Success

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RefreshCacheCopyBytes() {
  clio::run::u64 bytes = 0;
  tag_blob_name_to_info_.for_each(
      [&bytes](const std::string &, const std::shared_ptr<BlobInfo> &info) {
        for (const auto &rep : info->replicas_) {
          if (!(rep.flags_ & REPLICA_CACHE)) continue;
          for (const auto &b : rep.blocks_) bytes += b.capacity_;
        }
      },
      ctp::priv::ForEachLock::kShared);
  cache_copy_bytes_.store(bytes, std::memory_order_relaxed);
}

clio::run::TaskResume Runtime::StatTargets(clio::run::shared_ptr<StatTargetsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  RefreshCacheCopyBytes();
  CLIO_CO_AWAIT(RetryPendingInvals());
  if (names_migration_pending_) CLIO_CO_AWAIT(MigrateRestoredNames());
  try {
    // Collect all target IDs under read lock (can't co_await inside lambda)
    std::vector<clio::run::PoolId> target_ids;
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      target_ids.reserve(target_list_.size());
      for (const auto &t : target_list_) {
        target_ids.push_back(t.bdev_client_.pool_id_);
      }
    }

    // Now iterate and co_await each UpdateTargetStats call
    // Cannot hold lock across co_await, so acquire/release per-target
    for (const auto &target_id : target_ids) {
      // Copy bdev_client under read lock for the async call
      clio::run::bdev::Client bdev_client_copy;
      clio::run::PoolQuery stat_query;
      clio::run::u64 epoch_before = 0;
      bool found = false;
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *target_info = registered_targets_.find(target_id);
        if (target_info != nullptr) {
          bdev_client_copy = target_info->bdev_client_;
          stat_query = target_info->target_query_;
          epoch_before =
              ctp::ipc::atomic_ref<clio::run::u64>(target_info->space_epoch_)
                  .load(std::memory_order_relaxed);
          found = true;
        }
      }
      if (!found) continue;

      // Ask the bdev WHERE IT LIVES (target_query_, as every data op does):
      // the default Local query read this node's container of the pool --
      // another node's device, or a passive safe_bdev container's zeros.
      clio::run::u64 remaining_size;
      auto stats_task = bdev_client_copy.AsyncGetStats(stat_query);
      CLIO_CO_AWAIT(stats_task);
      if (stats_task->GetReturnCode() != 0) {
        continue;  // no answer: keep the last known figures, not garbage
      }
      clio::run::bdev::PerfMetrics perf_metrics = stats_task->metrics_;
      remaining_size = stats_task->remaining_size_;
      const clio::run::u64 total_size = stats_task->total_size_;

      // Re-acquire write lock to update target info. Mutate the map and the
      // mirror in target_list_ in lockstep so DPE selection sees fresh stats.
      {
        clio::run::ScopedCoRwWriteLock write_lock(target_lock_);
        TargetInfo *target_info = registered_targets_.find(target_id);
        if (target_info != nullptr) {
          target_info->perf_metrics_ = perf_metrics;
          // Lost-update guard: a free or alloc credited/debited this target
          // while GetStats was in flight, so remaining_size predates it.
          // Writing it back erased an eviction's freed bytes and failed the
          // put that evicted for room (cte_evict_trigger under ubsan). Keep
          // the incremental figure; the next period resyncs, at the latest
          // SyncOverdueSpace.
          // The same while one is open (#1741): the bdev may have done it
          // already, and it would then be booked a second time.
          StoreSpace(*target_info, epoch_before, remaining_size);
          // The device's capacity can change (a safe_bdev member added,
          // lost or replaced); df and the dashboard follow within a period.
          if (total_size != 0) target_info->max_capacity_ = total_size;
          target_info->expected_ttl_days_ = stats_task->predicted_ttl_days_;

          float manual_score =
              GetManualScoreForTarget(target_info->target_name_.str());
          if (manual_score >= 0.0f) {
            target_info->target_score_ = manual_score;
          } else {
            double max_bandwidth =
                std::max(target_info->perf_metrics_.read_bandwidth_mbps_,
                         target_info->perf_metrics_.write_bandwidth_mbps_);
            if (max_bandwidth > 0.0) {
              double global_max_bandwidth = 1000.0;
              target_info->target_score_ =
                  static_cast<float>(std::log(max_bandwidth + 1.0) /
                                     std::log(global_max_bandwidth + 1.0));
              target_info->target_score_ =
                  std::max(0.0f, std::min(1.0f, target_info->target_score_));
            }
          }
          // Mirror into target_list_
          for (auto &t : target_list_) {
            if (t.bdev_client_.pool_id_ == target_id) {
              t.perf_metrics_ = target_info->perf_metrics_;
              t.remaining_space_ = target_info->remaining_space_;
              t.max_capacity_ = target_info->max_capacity_;
              t.target_score_ = target_info->target_score_;
              t.expected_ttl_days_ = target_info->expected_ttl_days_;
              break;
            }
          }
        }
      }

      CLIO_CO_AWAIT(SyncOverdueSpace(target_id));

      // Evacuation Check (Cordon & Drain)
      // Per policy:
      //   - If TTL < 1 day: Evacuate all blobs off this target immediately.
      //   - If 1 <= TTL <= 7 days and it is a LongTerm device: Evacuate all blobs
      //     off this target to move them to a healthy LongTerm target.
      bool should_evacuate = false;
      std::string target_name_str;
      clio::run::PoolQuery target_query;
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *target_info = registered_targets_.find(target_id);
        if (target_info != nullptr) {
          target_name_str = target_info->target_name_.str();
          target_query = target_info->target_query_;
          clio::run::u32 ttl = target_info->expected_ttl_days_;
          if (ttl < 1) {
            should_evacuate = true;
          } else if (ttl <= 7 && target_info->persistence_level_ ==
                                     clio::run::bdev::PersistenceLevel::kLongTerm) {
            should_evacuate = true;
          }
        }
      }

      if (should_evacuate) {
        HLOG(kWarning,
             "StatTargets: Target %s has degraded health. Evacuating all residing blobs...",
             target_name_str.c_str());

        // Find all blobs that have blocks on this target
        std::vector<std::pair<TagId, std::string>> blobs_to_evacuate;
        tag_blob_name_to_info_.for_each(
            [&](const std::string &composite_key,
                const std::shared_ptr<BlobInfo> &blob_info_sp) {
              const BlobInfo &blob_info = *blob_info_sp;
              for (const auto &block : blob_info.blocks_) {
                if (block.bdev_client_.pool_id_ == target_id) {
                  const size_t first_sep = composite_key.find('.');
                  const size_t second_sep =
                      (first_sep == std::string::npos)
                          ? std::string::npos
                          : composite_key.find('.', first_sep + 1);
                  if (first_sep == std::string::npos ||
                      second_sep == std::string::npos) {
                    break;
                  }
                  TagId blob_tag_id(
                      static_cast<clio::run::u32>(
                          std::stoul(composite_key.substr(0, first_sep))),
                      static_cast<clio::run::u32>(
                          std::stoul(composite_key.substr(first_sep + 1,
                                                          second_sep - first_sep - 1))));
                  blobs_to_evacuate.push_back(
                      std::make_pair(blob_tag_id,
                                     composite_key.substr(second_sep + 1)));
                  break;
                }
              }
            },
            ctp::priv::ForEachLock::kShared);

        for (const auto &pair : blobs_to_evacuate) {
          HLOG(kInfo, "StatTargets: Evacuating blob %s off failing target %s...",
               pair.second.c_str(), target_name_str.c_str());

          // Reorganize with the same score.
          // Since the target has degraded TTL, new target selection (ExtendBlob)
          // will automatically route this data to a healthy device.
          auto reorg_task = client_.AsyncReorganizeBlob(
              pair.first, pair.second, 0.99f, target_query);
          CLIO_CO_AWAIT(reorg_task);
        }
      }
    }

    task->return_code_ = 0;  // Success

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

template <typename CreateParamsT>
clio::run::TaskResume Runtime::GetOrCreateTag(
    clio::run::shared_ptr<GetOrCreateTagTask<CreateParamsT>> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string tag_name = task->tag_name_.str();
    TagId preferred_id = task->tag_id_;

    // The name's binding lives on the container the name hashes to. Any
    // other container that gets the request holds no binding: with a known
    // id and a fault handler it is that container's handler registration
    // (the CAE sends one to every container); anything else was misrouted
    // and goes to the owner.
    const bool is_remote_tag = !OwnsHash(NameHash(tag_name));
    if (is_remote_tag &&
        (preferred_id.IsNull() || task->fault_pool_id_.IsNull())) {
      auto fwd = client_.AsyncGetOrCreateTag(
          tag_name, preferred_id,
          clio::run::PoolQuery::DirectHash(NameHash(tag_name)));
      CLIO_CO_AWAIT(fwd);
      task->tag_id_ = fwd->tag_id_;
      task->created_ = fwd->created_;
      task->tag_size_ = fwd->tag_size_;
      task->return_code_ = fwd->GetReturnCode();
      CLIO_CO_RETURN;
    }
    if (is_remote_tag) {
      // A FAULT HANDLER registered on a remote-canonical tag must still take
      // effect HERE: a blob op on this tag that lands on this container
      // (hashed owner, or node-local by-reference routing) consults THIS
      // container's TagInfo for the handler. Without a record the miss was
      // answered as create_on_get / not-found -- buffer untouched -- and a
      // CAE by-reference dataset silently read garbage at 2+ nodes. Seed a
      // stub record (the same kind PutBlob seeds for a non-owner container).
      if (!task->fault_pool_id_.IsNull()) {
        std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(preferred_id);
        if (ti == nullptr) {
          TagInfo seed;
          seed.tag_id_ = preferred_id;
          seed.last_modified_ = GetWallTimeNs();
          seed.last_read_ = seed.last_modified_;
          seed.last_changed_ = seed.last_modified_;
          seed.total_size_ = 0;
          ti = std::make_shared<TagInfo>(seed);
          tag_id_to_info_.insert_or_assign(preferred_id, ti);
        }
        ti->fault_pool_id_ = task->fault_pool_id_;
        ti->fault_pool_name_ = task->fault_pool_name_;
        ti->fault_params_ = task->fault_params_;
      }
      task->tag_id_ = preferred_id;
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }

    // created_ comes from the insert that actually won, so of several racing
    // creators of one name exactly one sees created_=1 -- O_EXCL and mkdir
    // exclusivity across nodes key off it.
    bool leaf_created = false;
    TagId tag_id = GetOrAssignTagId(tag_name, preferred_id, &leaf_created);
    task->tag_id_ = tag_id;
    task->created_ = leaf_created ? 1u : 0u;
    // A new tag whose home is another container: its name list starts there.
    if (leaf_created && !OwnsHash(TagHomeHash(tag_id))) {
      std::vector<TagNameOpRec> steps(1);
      steps[0].op_ = TagNameOp::kHomeAdd;
      steps[0].tag_ = tag_id;
      steps[0].name_ = tag_name;
      std::vector<TagNameOpRec> res;
      CLIO_CO_AWAIT(SendNameSteps(std::move(steps), &res));
    }

    auto now = GetCurrentTimeNs();
    {
      if (!task->fault_pool_id_.IsNull() && !tag_id_to_info_.contains(tag_id)) {
        EditTagInfo(tag_id, [](TagInfo &) {});  // a share to hold the handler
      }
      std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
      if (tag_info_ptr != nullptr) {
        tag_info_ptr->last_read_ = GetWallTimeNs()  /* atime: wall clock */;
        // FAULT HANDLER registration (checkpointing / lazy copy): remember
        // which pool resolves this tag's missing blobs and with what params.
        // Re-registering overwrites -- the tag has ONE handler.
        if (!task->fault_pool_id_.IsNull()) {
          tag_info_ptr->fault_pool_id_ = task->fault_pool_id_;
          tag_info_ptr->fault_pool_name_ = task->fault_pool_name_;
          tag_info_ptr->fault_params_ = task->fault_params_;
        }
        task->tag_size_ = tag_info_ptr->total_size_;
      }
    }
    // COPY-ON-WRITE registration (lazy checkpoint). Only the name owner gets
    // here; it broadcasts the link so every container knows the copy.
    if (!task->fault_pool_id_.IsNull() &&
        task->fault_pool_name_.str() == kCowFaultPoolName) {
      clio::run::u32 cow_rc = 0;
      CLIO_CO_AWAIT(CowRegisterCopy(tag_id, task->fault_pool_id_,
                                    task->fault_pool_name_.str(),
                                    task->fault_params_.str(), &cow_rc));
      if (cow_rc != 0) {
        task->return_code_ = cow_rc;
        CLIO_CO_RETURN;
      }
    }
    task->return_code_ = 0;

  } catch (const std::exception &e) {
    HLOG(kError, "GetOrCreateTag: Exception: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetTargetInfo(clio::run::shared_ptr<GetTargetInfoTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string target_name = task->target_name_.str();

    // Look up target by name (under lock for concurrent safety)
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    clio::run::PoolId *target_id_ptr = target_name_to_id_.find(target_name);
    if (target_id_ptr == nullptr) {
      task->return_code_ = 1;  // Target not found
      CLIO_CO_RETURN;
    }

    clio::run::PoolId target_id = *target_id_ptr;

    // Find target in registered_targets_
    auto target_ptr = registered_targets_.find(target_id);
    if (!target_ptr) {
      task->return_code_ = 2;  // Target not in registered list
      CLIO_CO_RETURN;
    }

    // Copy target information to task output
    task->target_score_ = target_ptr->target_score_;
    // As GetCapacity: the reserve is not free space.
    task->remaining_space_ = UsableSpace(*target_ptr);
    task->bytes_read_ = target_ptr->bytes_read_;
    task->bytes_written_ = target_ptr->bytes_written_;
    task->ops_read_ = target_ptr->ops_read_;
    task->ops_written_ = target_ptr->ops_written_;
    task->capacity_ = target_ptr->max_capacity_;

    task->return_code_ = 0;  // Success

  } catch (const std::exception &e) {
    task->return_code_ = 3;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Decides whether a kCtePutAppend put must be refused because its shape is one
 * the append path cannot honour (see kCtePutAppend). Logs the first refusal in
 * the process at kWarning, so a misuse cannot flood the log.
 * @param flags PutBlobTask::flags_ of the put
 * @param replica Context::replica_ of the put (0 = primary blob)
 * @param vectored true when the put carries vectored segments
 * @return true when the put must fail with kCtePutAppendInvalidRc
 */
static bool AppendPutRefused(clio::run::u32 flags, int replica, bool vectored) {
  if ((flags & kCtePutAppend) == 0) return false;
  const char *reason = nullptr;
  if ((flags & kCtePutReplace) != 0) {
    reason = "combined with kCtePutReplace";
  } else if (replica != 0) {
    reason = "on a replica-targeted put";
  } else if (vectored) {
    reason = "on a vectored put";
  }
  if (reason == nullptr) return false;
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true)) {
    HLOG(kWarning, "PutBlob kCtePutAppend refused: {} (rc {})", reason,
         kCtePutAppendInvalidRc);
  }
  return true;
}

template <typename TaskT>
clio::run::TaskResume Runtime::PutBlobImpl(clio::run::shared_ptr<TaskT> &task) {
  CLIO_TASK_BODY_BEGIN
  // Per-PutBlob diagnostic logging — disabled in perf builds. Was burning
  // an atomic fetch_add + clock_gettime + branch on every 64 KB chunk plus
  // an HLOG every 8th chunk (300+/s at FUSE saturation), measurably slowing
  // the FUSE→CTE write path. Re-enable by flipping `#if 0` → `#if 1`.
#if 0
  // DEBUG: unconditional log to verify the handler is hit and to
  // print whether submit_ts_ns_ survived the client→daemon hop.
  {
    static std::atomic<uint64_t> s_seen{0};
    uint64_t n = s_seen.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n & 7) == 0 || n <= 4) {
      HLOG(kInfo,
           "[PutLat-DBG] handler entered #{} submit_ts_ns={} size={}",
           n, task->submit_ts_ns_, task->size_);
    }
  }
  // Submit→handler-entry latency. submit_ts_ns_ is stamped at
  // AsyncPutBlob time on the client; reading it here measures
  // (client newtask) + (ipc send) + (cross-node serialize+wire+
  // deserialize, if remote) + (lane queue wait) + (worker dispatch)
  // — i.e. everything between when the rank issued the put and when
  // clio actually started executing it. Dumped sparsely to keep
  // log volume sane; the per-task ns are kInfo at 1 in 64 and the
  // running aggregate is kInfo every kPutLatDumpPeriod tasks.
  {
    static std::atomic<uint64_t> s_n{0};
    static std::atomic<uint64_t> s_sum_ns{0};
    static std::atomic<uint64_t> s_max_ns{0};
    static constexpr uint64_t kPutLatDumpPeriod = 16;
    if (task->submit_ts_ns_ != 0) {
      uint64_t now_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count();
      // Guard against clock skew on cross-node tasks: drop negatives.
      if (now_ns > task->submit_ts_ns_) {
        uint64_t dt = now_ns - task->submit_ts_ns_;
        uint64_t n = s_n.fetch_add(1, std::memory_order_relaxed) + 1;
        s_sum_ns.fetch_add(dt, std::memory_order_relaxed);
        // Lock-free max
        uint64_t cur_max = s_max_ns.load(std::memory_order_relaxed);
        while (dt > cur_max &&
               !s_max_ns.compare_exchange_weak(cur_max, dt,
                                               std::memory_order_relaxed)) {
        }
        if ((n & 7) == 0) {
          HLOG(kInfo,
               "[PutLat] sample dt_us={} task={} size={}",
               dt / 1000, task->task_id_, task->size_);
        }
        if ((n % kPutLatDumpPeriod) == 0) {
          uint64_t avg_us =
              (s_sum_ns.load(std::memory_order_relaxed) / n) / 1000;
          uint64_t max_us =
              s_max_ns.load(std::memory_order_relaxed) / 1000;
          HLOG(kInfo,
               "[PutLat] n={} avg_us={} max_us={}", n, avg_us, max_us);
        }
      }
    }
  }
#endif

  try {
    static const bool put_prof = getenv("CLIO_PUT_PROF") != nullptr;
    // CLIO_EVLAT pb_exec: the whole put, whichever way it leaves.
    clio::run::evlat::ScopedSpan ev_pb_exec(clio::run::evlat::kPbExec);
    const auto pi_t0 = std::chrono::steady_clock::now();
    auto pi_t1 = pi_t0, pi_t2 = pi_t0;
    // Inside "pre": the reader drain and the hole zero-fill (see SLOW-PUT).
    auto pi_dr0 = pi_t0, pi_dr1 = pi_t0, pi_z0 = pi_t0, pi_z1 = pi_t0;
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->GetBlobName();
    // Append the per-page suffix when a GPU client (gpu_vector::Vector)
    // routed this put through a per-(block, page) sub-blob — keeps cache
    // pages from colliding on a shared blob name. Sentinel kNoPageIdx
    // means "no suffix", which is the path non-GPU clients take.
    if (task->gpu_page_idx_ != TaskT::kNoPageIdx) {
      blob_name += "_pi" + std::to_string(task->gpu_page_idx_);
    }
    clio::run::u64 offset = task->offset_;
    clio::run::u64 size = task->size_;
    ctp::ipc::ShmPtr<> blob_data = task->blob_data_;
    float blob_score = task->score_;

    // Vectored put (issue #820): the task carries N regions instead of one.
    // Everything from here to the data write treats the blob as if a single
    // write covered the UNION of the segments — the extend/resize must cover
    // every region, and the sparse-hole fill keys off the union's start — and
    // only the data write itself fans back out per segment, under the one write
    // token this whole body already holds. That is the entire point: N regions,
    // one token acquire, one metadata mutation.
    bool vectored = false;
    if constexpr (TaskT::kSupportsVectored) {
      vectored = !task->segments_.empty();
      if (vectored) {
        clio::run::u64 lo = ~static_cast<clio::run::u64>(0);
        clio::run::u64 hi = 0;
        for (size_t i = 0; i < task->segments_.size(); ++i) {
          const auto &seg = task->segments_[i];
          if (seg.size_ == 0) {
            task->return_code_ = 2;
            CLIO_CO_RETURN;
          }
          if (seg.data_.IsNull() && !task->context_.emulate_) {
            task->return_code_ = 3;
            CLIO_CO_RETURN;
          }
          if (seg.blob_off_ < lo) lo = seg.blob_off_;
          if (seg.blob_off_ + seg.size_ > hi) hi = seg.blob_off_ + seg.size_;
        }
        offset = lo;
        size = hi - lo;
      }
    }

    // Validate inputs
    if (size == 0) {
      task->return_code_ = 2;
      CLIO_CO_RETURN;
    }
    // Emulated puts (issue #747) skip the data write AND its wire transfer,
    // so on a cross-node receiver blob_data_ is legitimately null. A vectored
    // task validated its per-segment buffers above and leaves blob_data_ null
    // by construction, so it is exempt from this single-region check.
    if (!vectored && blob_data.IsNull() && !task->context_.emulate_) {
      task->return_code_ = 3;
      CLIO_CO_RETURN;
    }
    if (blob_name.empty()) {
      task->return_code_ = 4;
      CLIO_CO_RETURN;
    }
    // Append shapes this path cannot honour fail before any blob state is
    // touched. See kCtePutAppend.
    if (AppendPutRefused(task->flags_, task->context_.replica_, vectored)) {
      task->return_code_ = kCtePutAppendInvalidRc;
      CLIO_CO_RETURN;
    }

    // Resolve the blob and take its write token. The token is waited for
    // with the worker yielded, so a DelBlob can remove the blob meanwhile:
    // writing into the removed entry would lose the put (no reader finds it)
    // and leak its new blocks (#1446). Re-resolve once the token is held and
    // start over when the map no longer names this entry.
    std::shared_ptr<BlobInfo> blob_info_ptr;
    bool blob_found = false;
    clio::run::u64 old_blob_size = 0;
    const float score_in = blob_score;
    const clio::run::u64 lock_tok = reinterpret_cast<clio::run::u64>(task.get());
    unsigned long long ev_tok0 = 0;
    for (;;) {
      // Check if blob exists and resolve score
      blob_score = score_in;
      blob_info_ptr = CheckBlobExists(blob_name, tag_id);
      blob_found = (blob_info_ptr != nullptr);
      if (blob_found && (task->context_.op_flags_ & Context::kKeepScore)) {
        blob_score = blob_info_ptr->score_;  // a rewrite in place: the blob stays where its score put it
      }
      if (blob_score < 0.0f) {
        blob_score = blob_found ? blob_info_ptr->score_ : 1.0f;
      }
      if (blob_score > 1.0f) {
        task->return_code_ = 5;
        CLIO_CO_RETURN;
      }

      // Create blob metadata if new. CheckBlobExists..CreateNewBlob run with no
      // intervening co_await, so two concurrent puts to a not-yet-existing blob
      // cannot double-create it: whichever runs its synchronous prefix second
      // sees the winner's freshly-inserted blob on its own CheckBlobExists.
      if (!blob_found && (task->context_.op_flags_ & Context::kNoFault) == 0) {
        // FAULT HANDLER (checkpointing / lazy copy): a put into a blob this
        // tag does not hold yet must materialise the source content FIRST, or
        // a partial write would leave the untouched remainder of the page
        // zero instead of carrying the copied-from bytes. A size-0 fault get
        // asks the handler to materialise without serving data; the put then
        // proceeds against whatever now exists. NOTE the await breaks the
        // no-co_await double-create guarantee above, so existence is
        // re-probed afterwards.
        clio::run::PoolId fault_pool = clio::run::PoolId::GetNull();
        std::string fault_params;
        {
          std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(tag_id);
          if (ti != nullptr && !ti->fault_pool_id_.IsNull()) {
            fault_pool = ti->fault_pool_id_;
            fault_params = ti->fault_params_.str();
          }
        }
        if (!fault_pool.IsNull()) {
          Context fault_ctx = task->context_;
          // The sub-task carries the DECODED blob name (incl. any _pi suffix),
          // so the raw-int32 name flag must not survive into it -- a forwarded
          // decimal name with the flag still set gets decoded a second time.
          fault_ctx.op_flags_ &= ~Context::kBlobNameRawInt32;
          std::snprintf(fault_ctx.fault_params_, Context::kFaultParamsSize,
                        "%s", fault_params.c_str());
          auto *fault_ipc = CLIO_CPU_IPC;
          auto sub = fault_ipc->NewTask<GetBlobTask>(
              clio::run::CreateTaskId(), fault_pool,
              clio::run::PoolQuery::Local(), tag_id, blob_name, 0, 0, 0,
              ctp::ipc::ShmPtr<>::GetNull(), fault_ctx);
          auto fault_fut = fault_ipc->Send(sub);
          CLIO_CO_AWAIT(fault_fut);
          blob_info_ptr = CheckBlobExists(blob_name, tag_id);
          blob_found = (blob_info_ptr != nullptr);
        }
      }
      if (!blob_found) {
        blob_info_ptr = CreateNewBlob(blob_name, tag_id, blob_score);
        if (!blob_info_ptr) {
          task->return_code_ = 5;
          CLIO_CO_RETURN;
        }
      }

      // Serialize this blob's read-modify-write against other concurrent
      // PutBlob/Resize tasks for the SAME blob (issue #680 / generic/074). They
      // hash to the same container and interleave on ONE worker at every co_await
      // below (ExtendBlob, the sparse-hole zero-fill, ModifyExistingData), racing
      // on blocks_ (the block layout) and the size read-modify-write — which
      // corrupts data (fsx O_DIRECT content mismatches). Acquire this blob's write
      // token; on contention busy-poll by yielding the worker. The busy-poll is
      // deliberately lost-wakeup-proof: the waiter re-checks the token every time
      // the worker re-runs it, so there is no wakeup signal that can be missed and
      // hang the write path. A thread-blocking lock (ctp::Mutex / CoRwLock) is
      // unusable here — it would deadlock the single worker the instant the holder
      // suspends at one of those co_awaits. The guard releases the token on EVERY
      // exit below (normal completion, early CLIO_CO_RETURN, or a thrown
      // exception).
      // #680 write-token re-check period; see BlobWriteLockPollUs() (default 10us,
      // env CLIO_WRITE_TOKEN_POLL_US).
      clio::run::u64 _tok_spin = 0;  // [HANGWATCH-TOK] stuck-holder probe (#822)
      if (PutResolveDelayUs() > 0.0) {
        CLIO_CO_AWAIT(clio::run::yield(PutResolveDelayUs()));  // tests only
      }
      ev_tok0 = clio::run::evlat::Now();  // pb_tok
      while (!blob_info_ptr->TryLockWrite(lock_tok, "PutBlob",
                                          GetCurrentTimeNs())) {
        if ((++_tok_spin % 20000) == 0) {
          ctp::ipc::atomic_ref<clio::run::u64> _own(blob_info_ptr->write_owner_);
          const char *site = blob_info_ptr->write_site_;
          HLOG(kError,
               "[HANGWATCH-TOK] PutBlob spinning on write token blob='{}' "
               "owner_tok={} held by {} for {} ms; my_tok={} spins={}",
               task->GetBlobName(),
               _own.load(std::memory_order_relaxed),
               site != nullptr ? site : "?",
               (GetCurrentTimeNs() - blob_info_ptr->write_since_ns_) / 1e6,
               lock_tok, _tok_spin);
        }
        CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      }
      if (CheckBlobExists(blob_name, tag_id) == blob_info_ptr) break;
      blob_info_ptr->UnlockWrite(lock_tok);  // deleted while waiting: retry
    }
    BlobWriteLockGuard blob_write_guard(blob_info_ptr.get(), lock_tok);
    clio::run::evlat::Span(clio::run::evlat::kPbTok, ev_tok0,
                           clio::run::evlat::Now());
    pi_t1 = std::chrono::steady_clock::now();

    // Conditional puts (Context::kPutIfAbsent / kPutIfVersion), decided under
    // the write token so two racing conditional puts cannot both win.
    if (task->context_.replica_ == 0 &&
        (task->context_.op_flags_ &
         (Context::kPutIfAbsent | Context::kPutIfVersion)) != 0) {
      const bool exists = blob_info_ptr->last_modified_ != 0 ||
                          blob_info_ptr->GetTotalSize() > 0;
      const clio::run::u64 cur_version =
          exists ? blob_info_ptr->last_modified_ : 0;
      if ((task->context_.op_flags_ & Context::kPutIfAbsent) && exists) {
        task->return_code_ = kPutExistsRc;
        task->context_.version_ = cur_version;
        CLIO_CO_RETURN;
      }
      if ((task->context_.op_flags_ & Context::kPutIfVersion) &&
          cur_version != task->context_.version_) {
        task->return_code_ = kPutVersionMismatchRc;
        task->context_.version_ = cur_version;
        CLIO_CO_RETURN;
      }
    }

    // COPY-ON-WRITE: every lazy copy of this tag that lacks the blob takes its
    // pre-write bytes before this write overwrites them. Under the write token;
    // a copy that holds the blob costs one probe. Skipped for the handler's own
    // materialising puts (kNoCow) and for replica/shadow writes.
    if (CowActive() && task->context_.replica_ == 0 &&
        !task->context_.emulate_ &&
        (task->context_.op_flags_ &
         (Context::kNoCow | Context::kShadowCopy)) == 0) {
      clio::run::u32 cow_rc = 0;
      CLIO_CO_AWAIT(CowMaterializeBlob(tag_id, blob_name, &cow_rc));
      if (cow_rc != 0) {
        task->return_code_ = cow_rc;
        CLIO_CO_RETURN;
      }
    }

    // Drain in-flight readers before touching a byte. PutBlob overwrites the
    // blob's extents IN PLACE, and a GetBlob pinned mid-ReadData on the same
    // extents would return a mixture of the old and the new bytes with rc=0.
    // Measured, not hypothetical: clio_cte_vector_stress (4 co-located
    // nodes, generational 1 MB pages) read pages whose header carried the
    // new generation and whose tail still held the old one -- word 102608
    // of 131072 in one run, word 121336 in another -- on both the scalar
    // and the PodMultiPutBlob paths. Readers back off un-pinned while the
    // drain bit is set (TryPinRead), so this never waits on a reader that is
    // itself waiting; and a reader that pinned before the token was taken
    // finishes with a consistent OLD page. Same discipline as every
    // extent-freeing mutator (#753); the guard re-admits readers on every
    // exit below.
    blob_info_ptr->BeginDrainReaders();
    BlobReaderDrainGuard reader_drain_guard(blob_info_ptr.get());
    pi_dr0 = std::chrono::steady_clock::now();
    const unsigned long long ev_dr0 = clio::run::evlat::Now();  // pb_drain
    while (blob_info_ptr->HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    clio::run::evlat::Span(clio::run::evlat::kPbDrain, ev_dr0,
                           clio::run::evlat::Now());
    pi_dr1 = std::chrono::steady_clock::now();

    // Content seqlock, writer half (BlobInfo::content_seq_): odd while this
    // put may be mutating the extents in place, even again on every exit.
    // Declared after the drain guard, so readers are re-admitted only once
    // the sequence is even again.
    ++blob_info_ptr->content_seq_;
    struct ContentSeqGuard {
      BlobInfo *blob;
      ~ContentSeqGuard() { ++blob->content_seq_; }
    } content_seq_guard{blob_info_ptr.get()};
    if (TracePutEnv()) {
      HLOG(kInfo, "[TRACE-PUT] tok blob='{}' off={} size={} cur_size={} nblocks={} tok={} worker={}",
           blob_name, offset, size, blob_info_ptr->GetTotalSize(),
           blob_info_ptr->blocks_.size(), lock_tok,
           CLIO_CUR_WORKER ? (int)CLIO_CUR_WORKER->GetWorkerStats().worker_id_ : -1);
    }

    // Droppability: decided at creation, never revisited. Both branches run
    // under the write token, like every other mutation of this blob.
    // See kCtePutDroppable.
    if (blob_info_ptr->droppable_ != 0 &&
        !(task->flags_ & kCtePutDroppable)) {
      task->return_code_ = kCteDroppabilityConflictRc;
      CLIO_CO_RETURN;
    }
    // Mark at creation only. The emptiness check covers the case where this
    // task created the blob but another writer took the token first and wrote
    // to it: a blob that already holds bytes is never marked.
    if ((task->flags_ & kCtePutDroppable) && !blob_found &&
        blob_info_ptr->GetTotalSize() == 0) {
      blob_info_ptr->droppable_ = 1;
      droppable_gen_.fetch_add(1, std::memory_order_relaxed);
      // Persist it. The create record is written before the token is acquired
      // and cannot carry this, so droppability needs its own record or it is
      // lost on replay. Logged once per blob, at the transition.
      if (!task->context_.emulate_ && !blob_txn_logs_.empty()) {
        clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
        TxnSetBlobDroppable txn;
        txn.tag_major_ = tag_id.major_;
        txn.tag_minor_ = tag_id.minor_;
        txn.blob_name_ = blob_name;
        txn.droppable_ = blob_info_ptr->droppable_;
        blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(
            TxnType::kSetBlobDroppable, txn);
      }
    }

    // Replica-targeted put (issue #886): Context::replica_ == N > 0 diverts
    // this ENTIRE write to replica N's block layout — the primary's blocks,
    // size and tag accounting are untouched, which is the whole
    // point (a persistent copy of a RAM-cached blob that costs the primary
    // nothing). Runs under the same write token as any other mutation of
    // this blob. A first write to replica N creates it (and any lower
    // indices) lazily.
    int rep_target = task->context_.replica_;
    if (rep_target == kCacheReplica || rep_target > 0) {
      // Selector -> raw slot (under the write token; a slot append is a
      // replicas_ mutation). kCacheReplica finds-or-creates the
      // REPLICA_CACHE slot; N > 0 is the N-th NON-cache slot, so explicit
      // replica numbering can never clobber the cache copy.
      // UPDATE_ONLY (issue #886 locality): apply only to an EXISTING slot —
      // absent reports kReplicaAbsentRc without writing, fusing the cache
      // layer's exists-probe + update into this one task.
      const bool update_only =
          (task->context_.replica_flags_ & REPLICA_UPDATE_ONLY) != 0;
      rep_target = blob_info_ptr->ResolveReplicaSel(rep_target,
                                                    /*create=*/!update_only);
      if (update_only &&
          (rep_target == 0 ||
           blob_info_ptr->GetReplica(rep_target, /*create=*/false)
                   ->total_size_cache_ == 0)) {
        // Absent OR reclaimed-empty: a partial update against no bytes
        // would mint a prefix pretending to be complete.
        task->return_code_ = kReplicaAbsentRc;
        CLIO_CO_RETURN;
      }
    }
    if (rep_target > 0) {
      clio::run::u32 rep_result = 0;
      CLIO_CO_AWAIT(WriteReplicaData(task, *blob_info_ptr, blob_name, tag_id,
                              rep_target, offset, size,
                              task->score_, blob_score, rep_result));
      if (rep_result != 0) {
        task->return_code_ = rep_result;
        CLIO_CO_RETURN;
      }
      auto rep_now = GetCurrentTimeNs();
      blob_info_ptr->last_modified_ = rep_now;
      blob_info_ptr->access_count_++;
      // GENERATIONAL PUT: publish the writer's generation on the EXTENTS it
      // wrote, never lowering one. Per extent, because two writers sharing a
      // blob otherwise release each other's waits -- see BlobBlock.
      if (task->context_.op_flags_ & Context::kGenerational) {
        blob_info_ptr->PublishGeneration(
            offset, size, task->context_.generation_,
            (task->context_.transform_flags_ & kBlobTransformed) != 0);
      }

      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }

    // Read the current size UNDER the write token. If we parked above waiting on
    // a prior holder, it may have grown the blob while we were suspended, so this
    // must be read here — never hoisted above the acquire.
    old_blob_size = blob_info_ptr->GetTotalSize();
    // kCtePutAppend: the write position is the blob's size as it stands under
    // the token, read just above. The caller's offset_ input is ignored. Every
    // accounting, generation stamp, SLOW-PUT) sees this resolved value.
    if (task->flags_ & kCtePutAppend) {
      offset = old_blob_size;
    }
    // State BEFORE the extend, for the tail-write scan hint (see below). Capture
    // the last block's index and its start offset in the blob (blocks' sizes sum
    // to old_blob_size, so the last block starts at old_blob_size - its size).
    const size_t old_num_blocks = blob_info_ptr->blocks_.size();
    // #1488: the layout before this put, so the WAL logs only what changed.
    const std::vector<WalBlockKey> wal_before =
        (!task->context_.emulate_ && !blob_txn_logs_.empty())
            ? WalLayoutKeys(blob_info_ptr->blocks_)
            : std::vector<WalBlockKey>();
    const clio::run::u64 old_last_blk_size =
        (old_num_blocks > 0)
            ? blob_info_ptr->blocks_[old_num_blocks - 1].size_
            : 0;

    // Step 1+2: size the blob to fit the write, making room if the tier is
    // full. See PlaceBlobBytes.
    //  - default (partial modify): grow to cover [offset, offset+size) but
    //    NEVER shrink — writing must not truncate the tail (POSIX write
    //    semantics). This is what makes out-of-order / descending partial
    //    writes (e.g. HDF5 writing data high, then the superblock at offset 0)
    //    safe; the old offset==0 "clear the whole blob" heuristic corrupted
    //    them.
    //  - kCtePutReplace (wholesale replace): resize to exactly offset+size,
    //    shrinking if needed, via the shared ResizeBlob helper.
    clio::run::u32 alloc_result = 0;
    // Timing kept across the merge: pi_ext0/pi_ext1 feed the put-path
    // breakdown printed further down, which is how the extend cost was found
    // in the first place.
    const auto pi_ext0 = std::chrono::steady_clock::now();
    const unsigned long long ev_al0 = clio::run::evlat::Now();  // pb_alloc
    // Emulated puts write no data and log no layout (#747), so their
    // replace-shrink logs none either.
    const BlobWalKey put_wal_key{tag_id, &blob_name};
    // #1619: a replace of persistent bytes writes fresh extents. Writing over
    // the old ones in place left a durable record describing bytes no longer
    // there whenever the new record was lost (power loss) or not yet logged
    // (a kill mid-write). The put then runs as a plain write into the empty
    // blob: no shrink record, no zero fill. Not with kCtePutInPlace: that
    // writer does not need the old bytes.
    const bool cow_replace = !task->context_.emulate_ &&
                             (task->flags_ & kCtePutReplace) != 0 &&
                             (task->flags_ & kCtePutInPlace) == 0 &&
                             offset == 0 && size > 0 &&
                             CowReplaceApplies(*blob_info_ptr);
    if (cow_replace) {
      CLIO_CO_AWAIT(BeginCowReplace(*blob_info_ptr));
    }
    const clio::run::u32 place_flags =
        cow_replace ? (task->flags_ & ~kCtePutReplace) : task->flags_;
    CLIO_CO_AWAIT(PlaceBlobBytes(*blob_info_ptr, place_flags, offset, size,
                                 blob_score,
                                 task->context_.min_persistence_level_,
                                 task->context_.preallocate_, alloc_result,
                                 task->context_.emulate_ ? nullptr
                                                         : &put_wal_key));
    const ReserveShare share =
        CteAllocIsCapacityFailure(alloc_result) && !task->context_.emulate_
            ? MayUseReserve(*blob_info_ptr, task->flags_, size)
            : ReserveShare::kNone;
    if (share != ReserveShare::kNone) {
      CLIO_CO_AWAIT(ExtendFromReserve(*blob_info_ptr, offset + size,
                                      task->context_.min_persistence_level_,
                                      share, alloc_result));
    }
    clio::run::evlat::Span(clio::run::evlat::kPbAlloc, ev_al0,
                           clio::run::evlat::Now());
    const auto pi_ext1 = std::chrono::steady_clock::now();
    if (alloc_result != 0) {
      task->return_code_ = 10 + alloc_result;
      CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                        blob_score, tag_id, blob_name));
      CLIO_CO_RETURN;
    }

    // Tail-write fast path: a write landing at/after the pre-extend end went
    // through ExtendBlob (append/grow), so ModifyExistingData may start its block
    // walk near the tail instead of block 0. Start at the LAST EXISTING block —
    // not old_num_blocks — because ExtendBlob's spare-capacity fill can grow that
    // block in place, so the write may land inside it rather than in a brand-new
    // block. Its start offset is old_blob_size - old_last_blk_size. The hole-fill
    // and data writes below both target [old_blob_size, ...), so the same hint
    // serves both. (0,0) preserves the full-scan default (overwrites, replace).
    const bool tail_write =
        !(task->flags_ & kCtePutReplace) && offset >= old_blob_size;
    const size_t hint_idx =
        (tail_write && old_num_blocks > 0) ? (old_num_blocks - 1) : 0;
    const clio::run::u64 hint_off =
        (tail_write && old_num_blocks > 0) ? (old_blob_size - old_last_blk_size)
                                           : 0;

    if (task->context_.emulate_) {
      // I/O emulation (issue #747): the placement above (DPE selection +
      // block allocation) is real so tier capacities stay honest, but the
      // data transfer is skipped — model its wall time from the selected
      // targets' latency-bandwidth metrics instead. The blob's bytes are
      // never written; reads return whatever the recycled blocks hold.
      task->context_.emulated_time_ns_ =
          EstimateIoTimeNs(blob_info_ptr->blocks_, offset, size,
                           /*is_write=*/true);
    } else {
      // Step 2.5: Zero any hole created by writing past the old end-of-blob
      // (sparse write). Newly allocated space is NOT guaranteed to be zero —
      // the bdev recycles freed blocks, so a fresh block can hold stale data
      // — and POSIX requires allocated-but-unwritten bytes to read as zeros.
      // Only the gap [old_blob_size, offset) needs it; sequential appends
      // (offset == old_blob_size) and overwrites (offset < old_blob_size)
      // create no hole.
      pi_z0 = std::chrono::steady_clock::now();
      if (offset > old_blob_size) {
        if (TracePutEnv()) {
          HLOG(kInfo, "[TRACE-PUT] zero blob='{}' from={} to={} hint_idx={} hint_off={} nblocks={} tok={}",
               blob_name, old_blob_size, offset, hint_idx, hint_off,
               blob_info_ptr->blocks_.size(), lock_tok);
        }
        // CHUNKED (generic/112): the old whole-hole AllocateBuffer could be
        // ~1 MiB and fail under SHM pressure — returning EIO AFTER ExtendBlob
        // had already grown the blob left recycled, unzeroed blocks exposed
        // as the hole's content. 64 KiB chunks make the allocation reliably
        // small and bound what a mid-way failure can leave unzeroed.
        // (Larger chunks are not possible here: ModifyExistingData fails a
        // 1 MiB zero write with rc 22, which broke every sparse write.)
        auto *ipc_mgr = CLIO_IPC;
        clio::run::u64 zcur = old_blob_size;
        while (zcur < offset) {
          constexpr clio::run::u64 kHoleChunk = 64 * 1024;
          clio::run::u64 zlen = std::min(kHoleChunk, offset - zcur);
          ctp::ipc::FullPtr<char> zbuf = ipc_mgr->AllocateBuffer(zlen);
          if (zbuf.IsNull()) {
            task->return_code_ = 6;
            CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                              blob_score, tag_id, blob_name));
            CLIO_CO_RETURN;
          }
          std::memset(zbuf.ptr_, 0, zlen);
          clio::run::u32 zero_result = 0;
          CLIO_CO_AWAIT(ModifyExistingData(blob_info_ptr->blocks_,
                                      zbuf.shm_.template Cast<void>(), zlen,
                                      zcur, zero_result, hint_idx,
                                      hint_off));
          ipc_mgr->FreeBuffer(zbuf);
          if (zero_result != 0) {
            task->return_code_ = 20 + zero_result;
            CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                              blob_score, tag_id, blob_name));
            CLIO_CO_RETURN;
          }
          zcur += zlen;
        }
      }

      // Step 2.6 (vectored): zero the INTERIOR gaps between segments that
      // lie at or above the old end-of-blob. The extend above sized the blob
      // to the UNION of the segments, but recycled blocks are not zero — a
      // batch of two non-contiguous writes past the old end (fsx generic/091:
      // two fallocate ZERO_RANGEs coalesced into one deferred put) otherwise
      // exposes stale block bytes between them, where POSIX requires hole
      // zeros. Gaps BELOW the old end keep their old bytes: that is
      // partial-modify semantics, not a hole.
      if constexpr (TaskT::kSupportsVectored) {
        if (vectored && offset + size > old_blob_size) {
          std::vector<std::pair<clio::run::u64, clio::run::u64>> zsegs;
          zsegs.reserve(task->segments_.size());
          for (size_t i = 0; i < task->segments_.size(); ++i) {
            const auto &seg = task->segments_[i];
            zsegs.emplace_back(seg.blob_off_, seg.blob_off_ + seg.size_);
          }
          std::sort(zsegs.begin(), zsegs.end());
          clio::run::u64 zcursor = std::max(offset, old_blob_size);
          const clio::run::u64 zuhi = offset + size;
          auto *zipc_mgr = CLIO_IPC;
          for (size_t i = 0; i <= zsegs.size() && zcursor < zuhi; ++i) {
            clio::run::u64 gap_end = (i < zsegs.size())
                                         ? std::min(zsegs[i].first, zuhi)
                                         : zuhi;
            while (zcursor < gap_end) {
              constexpr clio::run::u64 kGapChunk = 64 * 1024;
              clio::run::u64 zlen = std::min(kGapChunk, gap_end - zcursor);
              ctp::ipc::FullPtr<char> gzbuf = zipc_mgr->AllocateBuffer(zlen);
              if (gzbuf.IsNull()) {
                task->return_code_ = 6;
                CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                                  blob_score, tag_id, blob_name));
                CLIO_CO_RETURN;
              }
              std::memset(gzbuf.ptr_, 0, zlen);
              clio::run::u32 gz_result = 0;
              CLIO_CO_AWAIT(ModifyExistingData(
                  blob_info_ptr->blocks_, gzbuf.shm_.template Cast<void>(),
                  zlen, zcursor, gz_result, hint_idx, hint_off));
              zipc_mgr->FreeBuffer(gzbuf);
              if (gz_result != 0) {
                task->return_code_ = 20 + gz_result;
                CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                                  blob_score, tag_id, blob_name));
                CLIO_CO_RETURN;
              }
              zcursor += zlen;
            }
            if (i < zsegs.size() && zsegs[i].second > zcursor) {
              zcursor = zsegs[i].second;
            }
          }
        }
      }

      // Step 3: ModifyExistingData — write data to blocks.
      pi_t2 = std::chrono::steady_clock::now();
      pi_z1 = pi_t2;
      const unsigned long long ev_bd0 = clio::run::evlat::Now();  // pb_bdev
      clio::run::u32 write_result = 0;
      if constexpr (TaskT::kSupportsVectored) {
       if (vectored) {
        // One region at a time, but all of them inside the single write-token
        // acquire above (issue #820). IN LIST ORDER, which is what makes two
        // segments covering the same bytes resolve last-writer-wins — the
        // ordering guarantee the #680 token race does NOT provide when the same
        // writes arrive as separate tasks racing for the token.
        //
        // hint_idx/hint_off stay valid for every segment: they are only set
        // when the union offset is at/after old_blob_size (a pure append
        // batch), in which case every segment starts at/after hint_off too, so
        // the block-scan hint can never skip past a segment's blocks.
        for (size_t i = 0; i < task->segments_.size(); ++i) {
          const auto &seg = task->segments_[i];
          CLIO_CO_AWAIT(ModifyExistingData(blob_info_ptr->blocks_, seg.data_,
                                      seg.size_, seg.blob_off_, write_result,
                                      hint_idx, hint_off));
          if (write_result != 0) {
            task->return_code_ = 20 + write_result;
            CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                              blob_score, tag_id, blob_name));
            CLIO_CO_RETURN;
          }
        }
       } else {
        CLIO_CO_AWAIT(ModifyExistingData(blob_info_ptr->blocks_, blob_data, size,
                                    offset, write_result, hint_idx, hint_off));
        if (write_result != 0) {
          task->return_code_ = 20 + write_result;
          CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                            blob_score, tag_id, blob_name));
          CLIO_CO_RETURN;
        }
       }
      } else {
        CLIO_CO_AWAIT(ModifyExistingData(blob_info_ptr->blocks_, blob_data, size,
                                    offset, write_result, hint_idx, hint_off));
        if (write_result != 0) {
          task->return_code_ = 20 + write_result;
          CLIO_CO_AWAIT(RollbackFailedPut(*blob_info_ptr, old_blob_size,
                                            blob_score, tag_id, blob_name));
          CLIO_CO_RETURN;
        }
      }
      clio::run::evlat::Span(clio::run::evlat::kPbBdev, ev_bd0,
                             clio::run::evlat::Now());
    }
    // WAL: log all current blocks (full replacement semantics) -- only now,
    // AFTER the data writes above landed. A record logged first reaches the
    // page cache at once (WriteRecord flushes), so a crash before the data
    // write left the blob pointing at a recycled extent's OLD bytes:
    // another file's data read back as this one's after a SIGKILL. Logged
    // after, a crash in between just leaves the blob at its previous layout,
    // which is all an unsynced write is promised.
    // Skipped in emulation mode (issue #747): emulated puts are training
    // traffic, not recoverable state — no data was written, so replaying
    // their block layout after a crash would resurrect garbage.
    // Only the blocks from the first one this put changed (#1488); the
    // whole layout when that is the first block.
    if (!task->context_.emulate_ && !blob_txn_logs_.empty() &&
        !blob_info_ptr->blocks_.empty()) {
      LogPutLayout(tag_id, blob_name, *blob_info_ptr,
                   FirstChangedBlock(wal_before, blob_info_ptr->blocks_),
                   GetWallTimeNs());  // a put changed the content (#796)
      if (TracePutEnv()) {
        HLOG(kInfo, "[TRACE-PUT] wal blob='{}' off={} size={} nblocks={} size_now={} tok={}",
             blob_name, offset, size, blob_info_ptr->blocks_.size(),
             blob_info_ptr->GetTotalSize(), lock_tok);
      }
      if (TraceCopyReadsEnv() >= 3) {
        // Every writer of an extent, matched later against the reads and
        // frees of the same extent (#1165: a chunk read back as garbage).
        HLOG(kWarning, "[extent-put] tag={}.{} blob={} off={} len={} blocks=[{}]",
             tag_id.major_, tag_id.minor_, blob_name, offset, size,
             BlockLayout(blob_info_ptr->blocks_));
      }
    }
    // The new layout is logged: the old extents may go (#1619). The hold
    // keeps them from reuse until the WAL naming their successor is synced.
    if (!blob_info_ptr->cow_old_blocks_.empty()) {
      CLIO_CO_AWAIT(ReleaseCowOld(*blob_info_ptr));
    }

    // Under the write token, with the blocks placed and the size current:
    // what this put rewrote of a range a restart lost is no longer lost.
    blob_info_ptr->NoteWritten(offset, size);

    {
      const auto pi_t3 = std::chrono::steady_clock::now();
      auto us = [](auto a, auto b) {
        return (long long) std::chrono::duration_cast<
            std::chrono::microseconds>(b - a).count();
      };
      if (put_prof) {
        fprintf(stderr, "[pimp] tok_us=%lld pre_us=%lld ext_us=%lld mod_us=%lld\n",
                us(pi_t0, pi_t1), us(pi_t1, pi_t2), us(pi_ext0, pi_ext1),
                us(pi_t2, pi_t3));
      }
      // Where a slow put spent its time: waiting for the blob's write token
      // (another put or a tier move holds it), the pre-placement
      // checks, placing the bytes (ExtendBlob, with its make-room eviction),
      // or the write + WAL. Under tier overflow the inode-record stores of
      // #1149 took 6-7 s each; this tells which phase.
      const double put_ms = us(pi_t0, pi_t3) / 1000.0;
      if (put_ms > kSlowPutMs) {
        HLOG(kWarning,
             "[SLOW-PUT] blob='{}' off={} size={} took {} ms: token {} ms, "
             "pre {} ms (reader drain {} ms, extend {} ms, hole zero {} ms), "
             "modify {} ms",
             blob_name, offset, size, put_ms, us(pi_t0, pi_t1) / 1000.0,
             us(pi_t1, pi_t2) / 1000.0, us(pi_dr0, pi_dr1) / 1000.0,
             us(pi_ext0, pi_ext1) / 1000.0, us(pi_z0, pi_z1) / 1000.0,
             us(pi_t2, pi_t3) / 1000.0);
      }
    }

    // Write-through (issue #886): Context::replica_ == kAllReplicas repeats
    // the write into every EXISTING replica, after the primary write above and
    // under the same write token — one token acquire covers primary + all
    // copies, so no reader or competing writer can observe some copies updated
    // and not others between token holds. Absent replicas are not created:
    // write-through keeps copies coherent, it does not decide how many exist
    // (that is the replication module's call).
    if (task->context_.replica_ == kAllReplicas) {
      for (size_t rep_i = 1; rep_i <= blob_info_ptr->replicas_.size();
           ++rep_i) {
        clio::run::u32 rep_result = 0;
        CLIO_CO_AWAIT(WriteReplicaData(task, *blob_info_ptr, blob_name, tag_id,
                                static_cast<int>(rep_i), offset, size,
                                /*requested_score=*/-1.0f, blob_score,
                                rep_result));
        if (rep_result != 0) {
          task->return_code_ = rep_result;
          CLIO_CO_RETURN;
        }
      }
    }

    // Record whether the bytes we just stored are still the caller's bytes
    // (issue #818). The producer that rewrote them tells us; we never infer it
    // from compress_lib_, which reports the codec *requested* and is wrong in
    // both directions. Unconditionally compiled so a build with compression
    // off cannot silently claim an untransformed blob.
    Context &context = task->context_;
    if (context.transform_flags_ != kBlobTransformNone) {
      const clio::run::u32 before = blob_info_ptr->transform_flags_;
      blob_info_ptr->MarkTransformed(context.transform_flags_);
      if (blob_info_ptr->transform_flags_ != before &&
          !blob_txn_logs_.empty()) {
        // Persist the mark. Without this the bit is only in the metadata log,
        // which is written on flush -- so a crash between the put and the next
        // flush would replay this blob from the transaction log alone and
        // resurrect it as untransformed, i.e. direct-readable codec bytes.
        // Logged only on an actual transition, so a stream of puts to an
        // already-marked blob costs nothing.
        clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
        TxnSetBlobTransform txn;
        txn.tag_major_ = tag_id.major_;
        txn.tag_minor_ = tag_id.minor_;
        txn.blob_name_ = blob_name;
        txn.transform_flags_ = blob_info_ptr->transform_flags_;
        blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(
            TxnType::kSetBlobTransform, txn);
      }
    }

    // Unconditional like the fields themselves (unified Context layout).
    blob_info_ptr->compress_lib_ = context.compress_lib_;
    blob_info_ptr->compress_preset_ = context.compress_preset_;
    blob_info_ptr->trace_key_ = context.trace_key_;

    // Update tag size
    clio::run::u64 new_blob_size = blob_info_ptr->GetTotalSize();
    clio::run::i64 size_change = static_cast<clio::run::i64>(new_blob_size) -
                           static_cast<clio::run::i64>(old_blob_size);
    // last_modified_ doubles as the blob's content version (cache coherence,
    // conditional puts): strictly increasing per blob.
    auto now = std::max<clio::run::u64>(GetCurrentTimeNs(),
                                        blob_info_ptr->last_modified_ + 1);
    blob_info_ptr->last_modified_ = now;
    task->context_.version_ = now;
    blob_info_ptr->access_count_++;  // frequency input for the data organizer
    if (blob_info_ptr->score_ != blob_score) snapshot_dirty_.store(true);
    blob_info_ptr->score_ = blob_score;
    // GENERATIONAL PUT: see the note on the replica path above.
    if (task->context_.op_flags_ & Context::kGenerational) {
      blob_info_ptr->PublishGeneration(
          offset, size, task->context_.generation_,
          (context.transform_flags_ & kBlobTransformed) != 0);
      // EMPTY IS OFF. docker-compose declares `CLIO_GEN_LOG=${CLIO_GEN_LOG:-}`
    // unconditionally, so the variable is always PRESENT in the container and
    // `getenv != nullptr` would leave this on for every run.
    static const bool gen_log = [] {
      const char *v = getenv("CLIO_GEN_LOG");
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
      if (gen_log) {
        fprintf(stderr, "[gen] STAMP blob '%s' [%llu,%llu) gen=%llu (node %u)\n",
                task->GetBlobName().c_str(), (unsigned long long)offset,
                (unsigned long long)(offset + size),
                (unsigned long long)task->context_.generation_,
                (unsigned)CLIO_IPC->GetNodeId());
      }
    }

    {
      // CLIO_CTE_PUT_TRACE=N: log the first N blob writes this container stores.
      static const long kPutTrace = [] {
        const char *e = std::getenv("CLIO_CTE_PUT_TRACE");
        return (e != nullptr && *e) ? std::strtol(e, nullptr, 10) : 0L;
      }();
      static std::atomic<long> put_traced{0};
      if (kPutTrace > 0 && put_traced.fetch_add(1) < kPutTrace) {
        HLOG(kInfo, "CTE_PUT_TRACE container={} tag={}.{} blob={} nodelocal={}",
             container_id_, tag_id.major_, tag_id.minor_, task->GetBlobName(),
             IsNodeLocalRefTag(tag_id) ? 1 : 0);
      }
    }
    if (task->context_.op_flags_ & Context::kShadowCopy) {
      blob_info_ptr->shadow_ = true;  // another container owns this blob
    }
    if (!blob_info_ptr->shadow_) {
      // Write lock: we may need to insert a fresh tag_info entry. The
      // tag's name lives on whichever container `GetOrCreateTag`'s
      // `DirectHash(tag_name)` selected; this container only owns the
      // blobs that `HashBlobToContainer(tag_id, blob_name)` routed
      // here. To keep the `GetTagSize` broadcast-and-AggregateOut sum
      // correct, every container that holds any of the tag's bytes
      // must carry a `TagInfo` whose `total_size_` reflects its share.
      // The silent-skip variant of this block dropped the accounting
      // when the tag wasn't locally registered, so on 2n the
      // tag-owning container saw total_size_ = 0 (no PutBlobs hashed
      // to it) and the blob-owning container had no TagInfo at all
      // (rc=1, tag_size_=0). stat() then returned 0 after writes.
      std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
      if (tag_info_ptr == nullptr) {
        // No prior local accounting; seed an entry. tag_name_ stays
        // empty -- the canonical name<->id binding lives on the
        // tag-owning container and isn't this container's concern.
        TagInfo seed;
        seed.tag_id_ = tag_id;
        seed.last_modified_ = GetWallTimeNs();
        seed.last_read_ = GetWallTimeNs();  // atime: wall clock
        seed.last_changed_ = seed.last_modified_;
        seed.total_size_ = 0;
        tag_info_ptr = std::make_shared<TagInfo>(seed);
        tag_id_to_info_.insert_or_assign(tag_id, tag_info_ptr);
      }
      if (tag_info_ptr) {
        if ((task->context_.op_flags_ & Context::kMetaBlob) == 0) {
          tag_info_ptr->last_modified_ = GetWallTimeNs();
          tag_info_ptr->last_changed_ =
              tag_info_ptr->last_modified_;  // size change => ctime bump
        }
        if (size_change >= 0) {
          tag_info_ptr->total_size_ += static_cast<clio::run::u64>(size_change);
        } else {
          clio::run::u64 abs_change = static_cast<clio::run::u64>(-size_change);
          tag_info_ptr->total_size_ -= abs_change;
        }
      }
    }

    // issue #886 distributed coherence: a primary write invalidates every
    // registered remote cached copy BEFORE the put completes, so after an
    // acked write no node can serve its stale cache — its next read misses
    // and refetches the new bytes. The registration list is snapshotted
    // (a re-registration during the awaits below must not dangle this
    // iteration) and cleared: caches re-register when they re-populate.
    if (!task->context_.emulate_) {
      CLIO_CO_AWAIT(InvalidateCachedCopies(tag_id, blob_name, *blob_info_ptr,
                                           task->context_.origin_node_));
    }
    // Register-with-put (issue #886 locality): the writer declared it holds
    // a raw node-local copy of exactly these bytes. Recording it HERE —
    // under the blob's write token, after invalidating every other copy —
    // makes the registration atomic with the write: any LATER put's
    // invalidation snapshot will see it, so the copy can never be missed.
    //
    // VERIFY_COMPLETE: the writer built its copy SPECULATIVELY from this
    // put alone (it had no copy before), so it is only a faithful mirror if
    // this put covers the ENTIRE pre-existing blob. Otherwise refuse:
    // clear origin_node_ in the OUT context — the writer drops its copy on
    // return. (Unflagged registrations mirror an existing complete copy in
    // place; they register unconditionally, any put shape.)
    if (task->context_.origin_node_ != Context::kNoOriginNode &&
        task->context_.origin_node_ != CLIO_IPC->GetNodeId() &&
        !task->context_.emulate_) {
      bool ok = true;
      if ((task->context_.replica_flags_ & REPLICA_VERIFY_COMPLETE) != 0) {
        // `offset`, not task->offset_: an append's resolved offset is only
        // published below, and the check must see where the bytes went.
        ok = offset == 0 && task->size_ >= old_blob_size;
        if constexpr (TaskT::kSupportsVectored) {
          ok = ok && task->segments_.empty();
        }
      }
      if (!ok) {
        HLOG(kInfo, "[COH] put blob={} REFUSED origin {} (incomplete)",
             blob_name, task->context_.origin_node_);
        task->context_.origin_node_ = Context::kNoOriginNode;
      } else {
        bool present = false;
        for (size_t ni = 0; ni < blob_info_ptr->replica_nodes_.size(); ++ni) {
          if (blob_info_ptr->replica_nodes_[ni] ==
              task->context_.origin_node_) {
            present = true;
            break;
          }
        }
        if (!present) {
          blob_info_ptr->replica_nodes_.push_back(
              task->context_.origin_node_);
        }
        HLOG(kInfo, "[COH] put blob={} registered origin {} ver={}",
             blob_name, task->context_.origin_node_,
             blob_info_ptr->last_modified_);
      }
    }

    // Report where the bytes landed. For an ordinary put this echoes the input
    // offset; for kCtePutAppend it is the resolved append position.
    task->offset_ = offset;
    task->return_code_ = 0;
  } catch (const std::exception &e) {
    HLOG(kError, "PutBlob failed with exception: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Cut a block list at `new_size` bytes. The block across the cut is kept,
 * and stays allocated whole, as in ResizeBlob.
 * @param blocks INOUT the list
 * @param new_size bytes to keep
 * @param dropped OUT gets the blocks past the cut, to be freed
 * @return whether the list was longer
 */
static bool CutBlocks(clio::run::priv::vector<BlobBlock> *blocks,
                      clio::run::u64 new_size, BlobInfo *dropped) {
  std::vector<BlobBlock> keep;
  clio::run::u64 start = 0;
  for (const auto &b : *blocks) {
    BlobBlock blk = b;
    const clio::run::u64 end = start + blk.size_;
    if (start >= new_size) {
      dropped->blocks_.push_back(blk);
    } else {
      if (end > new_size) blk.size_ = new_size - start;
      keep.push_back(blk);
    }
    start = end;
  }
  if (start <= new_size) return false;
  blocks->clear();
  for (const auto &blk : keep) blocks->push_back(blk);
  dropped->RecomputeTotalSize();
  return true;
}

template <typename TaskT>
clio::run::TaskResume Runtime::WriteReplicaData(
    clio::run::shared_ptr<TaskT> &task, BlobInfo &blob_info,
    const std::string &blob_name, TagId tag_id, int replica_idx,
    clio::run::u64 offset, clio::run::u64 size, float requested_score,
    float fallback_score, clio::run::u32 &error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  error_code = 0;
  BlobInfo staging;
  float rep_score = requested_score;
  int rep_min_pers = task->context_.min_persistence_level_;
  bool cache_copy = false;
  {
    Replica *rep = blob_info.GetReplica(replica_idx, /*create=*/true);
    if (rep == nullptr) {
      error_code = 8;
      CLIO_CO_RETURN;
    }
    // Flags first (sticky-OR), THEN derive the placement constraints from
    // the merged bits — a put that both marks REPLICA_PERSISTENT and writes
    // bytes must already place those bytes off volatile tiers.
    // REQUEST-only bits (UPDATE_ONLY / VERIFY_COMPLETE) steer this one call
    // and must never persist on the slot.
    rep->flags_ |= task->context_.replica_flags_ &
                   ~(REPLICA_UPDATE_ONLY | REPLICA_VERIFY_COMPLETE);
    cache_copy = (rep->flags_ & REPLICA_CACHE) != 0;
    // THIS copy's transform state is whatever the writer declares (issue
    // #886 cache/replication split): assignment, not OR — a replica write
    // replaces the copy's content. The cache chimod writes raw bytes
    // (flags 0); the replication sweep stamps the stored form's flags.
    rep->transform_flags_ = task->context_.transform_flags_;
    if (task->context_.replica_min_score_ >= 0.0f) {
      rep->min_score_ = task->context_.replica_min_score_;
    }
    rep_min_pers = rep->MinPersistenceLevel(rep_min_pers);
    // Per-replica score: an explicit put score targets THIS replica; -1
    // keeps the replica's own score (write-through path), seeding a
    // never-scored replica from the resolved primary score.
    if (rep_score < 0.0f) {
      rep_score = (rep->score_ >= 0.0f) ? rep->score_ : fallback_score;
    }
    // Lend the replica's layout to ExtendBlob/ModifyExistingData through a
    // staging BlobInfo (the ReorganizeBlob pattern): every placement and I/O
    // helper operates on a BlobInfo's blocks_, so a replica write is just the
    // primary flow pointed at a different block vector. While the blocks live
    // in staging the replica's total_size_cache_ is zeroed, which the GetBlob
    // replica torn-layout guard reads as "mid-mutation" (we hold the write
    // token) instead of full-size-but-empty. rep is NOT held across the
    // co_awaits below — a write-through loop never grows replicas_ mid-write,
    // but re-fetching after the awaits costs nothing and cannot dangle.
    staging.blob_name_ = blob_info.blob_name_;
    staging.score_ = rep_score;
    staging.blocks_ = std::move(rep->blocks_);
    rep->blocks_.clear();
    rep->total_size_cache_ = 0;
    staging.RecomputeTotalSize();
  }
  if (staging.GetTotalSize() > 0) {
    const clio::run::u64 until =
        SteadyNowMs() + TestReplicaWritePauseMs(blob_name);
    while (SteadyNowMs() < until) {
      CLIO_CO_AWAIT(clio::run::yield(kSnapshotTurnPollUs));
    }
  }
  {
    clio::run::u64 old_size = staging.GetTotalSize();
    clio::run::u32 step_result = 0;
    // A cache copy never goes below the temporary tiers (#1140): if those
    // are full it is not stored at all (the caller deletes the copy).
    const int rep_max_pers =
        cache_copy ? static_cast<int>(clio::run::bdev::PersistenceLevel::
                                          kTemporaryNonVolatile)
                   : -1;
    CLIO_CO_AWAIT(ExtendBlob(staging, offset, size, rep_score, step_result,
                        rep_min_pers,
                        task->context_.preallocate_, nullptr, rep_max_pers));
    if (step_result != 0) {
      error_code = 10 + step_result;
    } else if (!task->context_.emulate_) {
      // Zero any sparse hole [old_size, offset) — same POSIX zeros contract
      // as the primary path; recycled blocks can hold stale bytes.
      if (offset > old_size) {
        clio::run::u64 hole = offset - old_size;
        auto *ipc_mgr = CLIO_IPC;
        ctp::ipc::FullPtr<char> zbuf = ipc_mgr->AllocateBuffer(hole);
        if (zbuf.IsNull()) {
          error_code = 6;
        } else {
          std::memset(zbuf.ptr_, 0, hole);
          CLIO_CO_AWAIT(ModifyExistingData(staging.blocks_,
                                      zbuf.shm_.template Cast<void>(), hole,
                                      old_size, step_result, 0, 0));
          ipc_mgr->FreeBuffer(zbuf);
          if (step_result != 0) {
            error_code = 20 + step_result;
          }
        }
      }
      if (error_code == 0) {
        bool wrote_vectored = false;
        if constexpr (TaskT::kSupportsVectored) {
          if (!task->segments_.empty()) {
            wrote_vectored = true;
            // Segment offsets are blob-absolute, so they address the replica
            // in the same coordinates as the primary. In list order for
            // last-writer-wins, as in the primary path.
            for (size_t i = 0; i < task->segments_.size(); ++i) {
              const auto &seg = task->segments_[i];
              CLIO_CO_AWAIT(ModifyExistingData(staging.blocks_, seg.data_,
                                          seg.size_, seg.blob_off_,
                                          step_result, 0, 0));
              if (step_result != 0) {
                error_code = 20 + step_result;
                break;
              }
            }
          }
        }
        if (!wrote_vectored) {
          CLIO_CO_AWAIT(ModifyExistingData(staging.blocks_, task->blob_data_,
                                      size, offset, step_result, 0, 0));
          if (step_result != 0) {
            error_code = 20 + step_result;
          }
        }
      }
    }
    // Emulated puts (issue #747): placement above is real, data write skipped.
    // No WAL either — nothing was written, replaying the layout would
    // resurrect garbage (same rule as the primary path).
  }
  // A write that replaces the blob leaves no old end behind (#1736). Cut
  // before the layout is logged, once: a kill between two records would leave
  // the new bytes with the old end. Freed only after the record (#1513).
  BlobInfo dropped;
  if (error_code == 0 && (task->flags_ & kCtePutReplace) != 0 &&
      !task->context_.emulate_ &&
      CutBlocks(&staging.blocks_, offset + size, &dropped)) {
    staging.total_size_cache_ = offset + size;
  }
  {
    // Publish the layout back to the replica — on failure too: blocks a
    // failed attempt allocated belong to the replica now and must not leak.
    Replica *rep = blob_info.GetReplica(replica_idx, /*create=*/true);
    rep->blocks_ = std::move(staging.blocks_);
    rep->total_size_cache_ = staging.total_size_cache_;
    if (error_code == 0) {
      rep->score_ = rep_score;
    }

    // WAL: full-replacement record of this replica's layout.
    if (error_code == 0 && !task->context_.emulate_ &&
        !blob_txn_logs_.empty() && !rep->blocks_.empty()) {
      clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      TxnExtendReplica txn;
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      txn.blob_name_ = blob_name;
      txn.replica_ = static_cast<clio::run::u32>(replica_idx);
      txn.replica_name_ = rep->name_.str();
      txn.score_ = rep->score_;
      txn.flags_ = rep->flags_;
      txn.transform_flags_ = rep->transform_flags_;
      txn.min_score_ = rep->min_score_;
      for (const auto &blk : rep->blocks_) {
        TxnExtendBlobBlock tb;
        tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
        tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
        tb.target_query_ = blk.target_query_;
        tb.target_offset_ = blk.target_offset_;
        tb.size_ = blk.size_;
        txn.new_blocks_.push_back(tb);
      }
      blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendReplica,
                                                       txn);
    }
  }

  // The replica layout changed: bump the placement generation so a read
  // that snapshotted the old layout notices. Runs under the blob's write
  // token like the primary's.
  blob_info.BumpPlacementGen();
  if (!dropped.blocks_.empty()) {
    clio::run::u32 free_result = 0;
    CLIO_CO_AWAIT(FreeAllBlobBlocks(dropped, free_result));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::EstimateIoTimeNs(
    const clio::run::priv::vector<BlobBlock> &blocks, clio::run::u64 offset,
    clio::run::u64 size, bool is_write) {
  // Fallbacks when a target is unknown or reports zeroed metrics — same
  // defaults the bdev module seeds for un-benchmarked devices.
  static constexpr double kFallbackReadBwMbps = 100.0;
  static constexpr double kFallbackWriteBwMbps = 80.0;
  static constexpr double kFallbackReadLatUs = 1000.0;
  static constexpr double kFallbackWriteLatUs = 1200.0;

  // Aggregate the transfer bytes per target. Blocks are laid out
  // sequentially in the blob, so walk them accumulating each block's
  // overlap with [offset, offset+size).
  std::unordered_map<clio::run::PoolId, clio::run::u64> bytes_per_target;
  const clio::run::u64 end = offset + size;
  clio::run::u64 cur = 0;
  for (size_t i = 0; i < blocks.size() && cur < end; ++i) {
    const BlobBlock &blk = blocks[i];
    const clio::run::u64 blk_start = cur;
    const clio::run::u64 blk_end = cur + blk.size_;
    cur = blk_end;
    const clio::run::u64 lo = std::max(blk_start, offset);
    const clio::run::u64 hi = std::min(blk_end, end);
    if (hi > lo) {
      bytes_per_target[blk.bdev_client_.pool_id_] += hi - lo;
    }
  }
  if (bytes_per_target.empty()) {
    return 0;
  }

  // Per target: latency + bytes/bandwidth. Targets transfer concurrently
  // (the real Put/Get issues all block I/Os and waits for them), so the
  // modeled duration is the max across targets.
  double max_ns = 0.0;
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    for (const auto &entry : bytes_per_target) {
      double lat_us = is_write ? kFallbackWriteLatUs : kFallbackReadLatUs;
      double bw_mbps = is_write ? kFallbackWriteBwMbps : kFallbackReadBwMbps;
      TargetInfo *tinfo = registered_targets_.find(entry.first);
      if (tinfo != nullptr) {
        const clio::run::bdev::PerfMetrics &pm = tinfo->perf_metrics_;
        double lat = is_write ? pm.write_latency_us_ : pm.read_latency_us_;
        double bw = is_write ? pm.write_bandwidth_mbps_ : pm.read_bandwidth_mbps_;
        if (lat > 0.0) lat_us = lat;
        if (bw > 0.0) bw_mbps = bw;
      }
      const double bytes = static_cast<double>(entry.second);
      // bandwidth is in MB/s with MB = 1024*1024 (matches bdev GetStats math)
      const double ns = lat_us * 1e3 + (bytes / (bw_mbps * 1048576.0)) * 1e9;
      max_ns = std::max(max_ns, ns);
    }
  }
  return static_cast<clio::run::u64>(max_ns);
}

template <typename TaskT>
clio::run::TaskResume Runtime::GetBlobImpl(clio::run::shared_ptr<TaskT> &task) {
  CLIO_TASK_BODY_BEGIN
  const unsigned long long ev_g0 = clio::run::CycleNow();
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->GetBlobName();
    if (task->gpu_page_idx_ != TaskT::kNoPageIdx) {
      blob_name += "_pi" + std::to_string(task->gpu_page_idx_);
    }
    clio::run::u64 offset = task->offset_;
    clio::run::u64 size = task->size_;
    clio::run::u32 flags = task->flags_;

    // Suppress unused variable warning for flags - may be used in future
    (void)flags;

    // Vectored get (issue #820): N regions, each read into its OWN buffer, all
    // served from the single block snapshot taken below — so the whole read is
    // one consistent view of the blob rather than N independent ones. `size`
    // becomes the union extent purely for the validation and emulation paths.
    bool vectored = false;
    if constexpr (TaskT::kSupportsVectored) {
      vectored = !task->segments_.empty();
      if (vectored) {
        clio::run::u64 lo = ~static_cast<clio::run::u64>(0);
        clio::run::u64 hi = 0;
        for (size_t i = 0; i < task->segments_.size(); ++i) {
          const auto &seg = task->segments_[i];
          if (seg.size_ == 0 || seg.data_.IsNull()) {
            task->return_code_ = 1;
            clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
          }
          if (seg.blob_off_ < lo) lo = seg.blob_off_;
          if (seg.blob_off_ + seg.size_ > hi) hi = seg.blob_off_ + seg.size_;
        }
        offset = lo;
        size = hi - lo;
      }
    }

    // Validate input parameters
    if (size == 0) {
      task->return_code_ = 1;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
    }

    // Validate that blob_name is provided
    if (blob_name.empty()) {
      task->return_code_ = 1;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
    }

    // Step 1: Check if blob exists
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);

    // GENERATIONAL GET: do not serve until the writer has published.
    //
    // This is the whole point of the flag. Without it a reader that runs
    // ahead of its writer is handed whatever exists -- and with
    // create_on_get_ that is a zero-filled blob returned as SUCCESS, so
    // correctness silently becomes a question of which side ran first. Here
    // the reader waits for the generation it named.
    //
    // Yielding, not spinning: the worker runs other tasks while this one is
    // parked. Bounded, because a writer that never arrives has to surface as
    // an error rather than a hung worker.
    // A missing blob on a tag with a fault handler (e.g. CAE by-reference
    // assimilation) is materialised by that handler, not by a writer, so
    // waiting for a generation would only stall the fault for the full
    // timeout. Skip straight to the fault dispatch below.
    bool fault_backed_miss = false;
    if (blob_info_ptr == nullptr &&
        (task->context_.op_flags_ & Context::kNoFault) == 0) {
      std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(tag_id);
      fault_backed_miss = ti != nullptr && !ti->fault_pool_id_.IsNull();
    }
    if (!fault_backed_miss &&
        (task->context_.op_flags_ & Context::kGenerational) && task->context_.generation_ != 0) {
      // Bound by TIME, not iterations: how long a yield actually parks is
      // not something this loop can assume, and an iteration count silently
      // became a 167 ms timeout that fired before a writer 400 ms away.
      // Default 120 s; CLIO_GEN_WAIT_MS overrides it. Out of core, a step
      // takes tens of seconds and ranks drift further apart than 10 s, so a
      // healthy neighbour's halo was reported as never published under the old
      // fixed 10 s bound (E5 at 16
      // nodes, grayscott: "generation 8 never reached (range at 6)").
      static const clio::run::u64 kGenWaitNs = [] {
        const char *e = std::getenv("CLIO_GEN_WAIT_MS");
        const clio::run::u64 ms = (e != nullptr && *e) ? std::strtoull(e, nullptr, 10) : 120000ull;
        return ms * 1000ull * 1000ull;
      }();
      const clio::run::u64 gen_t0 = GetCurrentTimeNs();
      while (blob_info_ptr == nullptr ||
             blob_info_ptr->RangeGeneration(offset, size) <
                 task->context_.generation_) {
        if (GetCurrentTimeNs() - gen_t0 > kGenWaitNs) {
          HLOG(kWarning,
                "GetBlob '{}': generation {} never reached for [{},{}) "
                "(range at {})",
                blob_name,
                (unsigned long long) task->context_.generation_,
                (unsigned long long) offset, (unsigned long long) size,
                (unsigned long long) (blob_info_ptr == nullptr
                                          ? 0ull
                                          : blob_info_ptr->RangeGeneration(
                                                offset, size)));
          task->return_code_ = 1;
          clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
          CLIO_CO_RETURN;
        }
        // ADAPTIVE, NOT 25 ms FLAT. A per-step halo exchange arrives here
        // microseconds before the writer's stamp, and a fixed 25 ms nap
        // quantized every MD step to the poll clock -- measured as a 15
        // ms/step kick phase that neither batching nor round-trip count
        // could move. Poll fast while the wait is young (the common case is
        // sub-millisecond), back off once it is clearly a straggler.
        {
          const clio::run::u64 waited_ns = GetCurrentTimeNs() - gen_t0;
          const double nap_ms = (waited_ns < 2ull * 1000 * 1000)   ? 0.05
                                : (waited_ns < 50ull * 1000 * 1000) ? 1.0
                                                                    : 25.0;
          // yield() takes microseconds; passing the millisecond value made
          // every nap ~0 and the wait a hot spin.
          CLIO_CO_AWAIT(clio::run::yield(nap_ms * 1000.0));
        }
        blob_info_ptr = CheckBlobExists(blob_name, tag_id);
      }
      // SERVED-NEWER IS THE FREE-RUNNING-PEER SIGNATURE. The gate promises
      // ">= generation", so a slow reader (an out-of-core fault chain) can
      // arrive AFTER the writer has already advanced past the demanded
      // version -- the read then returns a LATER step's bytes with rc=0.
      // Log it so a physics drift can be attributed instead of inferred.
      {
        static const bool gen_log = [] {
          const char *v = getenv("CLIO_GEN_LOG");
          return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (gen_log && blob_info_ptr != nullptr) {
          const clio::run::u64 served =
              blob_info_ptr->RangeGeneration(offset, size);
          if (served > task->context_.generation_) {
            fprintf(stderr,
                    "[gen] NEWER get blob '%s' [%llu,%llu) want=%llu "
                    "served=%llu (node %u)\n",
                    blob_name.c_str(), (unsigned long long)offset,
                    (unsigned long long)(offset + size),
                    (unsigned long long)task->context_.generation_,
                    (unsigned long long)served,
                    (unsigned)CLIO_IPC->GetNodeId());
          }
        }
      }
    }

    // If blob doesn't exist and the TAG has a fault handler registered
    // (checkpointing / lazy copy), dispatch the whole request to that pool:
    // the handler materialises the blob (typically from a source tag named
    // in the params) and serves the read. kNoFault marks the handler's own
    // core operations so they cannot re-enter here.
    if (blob_info_ptr == nullptr &&
        (task->context_.op_flags_ & Context::kNoFault) == 0) {
      clio::run::PoolId fault_pool = clio::run::PoolId::GetNull();
      std::string fault_params;
      {
        std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(tag_id);
        if (ti != nullptr && !ti->fault_pool_id_.IsNull()) {
          fault_pool = ti->fault_pool_id_;
          fault_params = ti->fault_params_.str();
        }
      }
      if (!fault_pool.IsNull()) {
        Context fault_ctx = task->context_;
        // The sub-task carries the DECODED blob name (incl. any _pi suffix),
        // so the raw-int32 name flag must not survive into it -- a forwarded
        // decimal name with the flag still set gets decoded a second time.
        fault_ctx.op_flags_ &= ~Context::kBlobNameRawInt32;
        std::snprintf(fault_ctx.fault_params_, Context::kFaultParamsSize,
                      "%s", fault_params.c_str());
        auto *fault_ipc = CLIO_CPU_IPC;
        auto sub = fault_ipc->NewTask<GetBlobTask>(
            clio::run::CreateTaskId(), fault_pool,
            clio::run::PoolQuery::Local(), tag_id, blob_name, offset, size,
            task->flags_, task->blob_data_, fault_ctx);
        auto fault_fut = fault_ipc->Send(sub);
        CLIO_CO_AWAIT(fault_fut);
        task->return_code_ = fault_fut->GetReturnCode();
        clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
        CLIO_CO_RETURN;
      }
    }

    // If blob doesn't exist, error -- unless the caller asked for it to be
    // created. Context::create_on_get_ makes a first read of a never-written
    // blob succeed with the caller's buffer untouched, so a pager does not
    // have to tell "missing" apart from "read failed" itself.
    if (blob_info_ptr == nullptr) {
      const clio::run::u32 miss_rc = NotFoundRc(
          tag_id, blob_name,
          (task->context_.op_flags_ & Context::kStandInRead) != 0);
      {
        // CLIO_CTE_MISS_TRACE=N: log the first N misses this container
        // answers with no fault handler (create_on_get or not-found).
        static const long kMissTrace = [] {
          const char *e = std::getenv("CLIO_CTE_MISS_TRACE");
          return (e != nullptr && *e) ? std::strtol(e, nullptr, 10) : 0L;
        }();
        static std::atomic<long> miss_traced{0};
        if (kMissTrace > 0 && miss_traced.fetch_add(1) < kMissTrace) {
          std::shared_ptr<TagInfo> mti = tag_id_to_info_.get(tag_id);
          HLOG(kInfo,
               "CTE_MISS_TRACE container={} tag={}.{} blob={} create_on_get={} "
               "taginfo={} fault_pool_null={} nodelocal={} method_ctx_gen={}",
               container_id_, tag_id.major_, tag_id.minor_, blob_name,
               task->context_.create_on_get_ ? 1 : 0, mti != nullptr ? 1 : 0,
               (mti == nullptr || mti->fault_pool_id_.IsNull()) ? 1 : 0,
               IsNodeLocalRefTag(tag_id) ? 1 : 0,
               (unsigned long long)task->context_.generation_);
        }
      }
      if (task->context_.create_on_get_ && miss_rc == 1) {
        // Bind the name so a later put has something to extend; the read
        // itself returns success with the caller's buffer untouched. Not
        // while standing in for the blob's dead owner without its copies:
        // the blob may exist there, and a fresh one here would read as
        // zeros for it (#1166).
        CreateNewBlob(blob_name, tag_id, 0.5f);
        task->return_code_ = 0;
        clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
        CLIO_CO_RETURN;
      }
      // Not found -- or unknowable, while this container stands in for the
      // blob's dead owner without its copies (#1166).
      task->return_code_ = miss_rc;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
      CLIO_CO_RETURN;
    }

    // Replica-targeted read (issue #886): Context::replica_ == N > 0 serves
    // this read from replica N's blocks instead of the primary's. A read
    // needs one concrete source, so kAllReplicas (a write-through selector)
    // and a replica that no write has created yet both fail cleanly here.
    int replica_sel = task->context_.replica_;
    if (replica_sel == kCacheReplica || replica_sel > 0) {
      // Selector resolution for reads (kCacheReplica -> the REPLICA_CACHE
      // slot, N > 0 -> the N-th non-cache slot): an absent selected copy
      // fails cleanly here.
      replica_sel = blob_info_ptr->ResolveReplicaSel(replica_sel,
                                                     /*create=*/false);
      if (replica_sel == 0) {
        task->return_code_ = 1;
        clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
      }
    } else if (replica_sel < 0) {
      // kAllReplicas and friends: a read needs one concrete source.
      task->return_code_ = 1;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
    }

    // Torn-layout guard (issue #753): a reorganize holds this blob's write
    // token while it frees the old placement and publishes the new one; in
    // that window blocks_ is transiently EMPTY, and snapshotting it would make
    // ReadData silently succeed without reading a byte (it reports success for
    // ranges no block covers) — the caller would get stale buffer contents.
    // A requested range beyond the blob's CURRENT extent while a writer holds
    // the token means the layout is mid-mutation: wait for the writer and
    // re-check. Once the token is free the pre-existing behavior applies
    // unchanged (a genuine read past EOF stays a short read).
    // For a replica read the same guard keys off the REPLICA's size cache:
    // WriteReplicaData zeroes it while the replica's blocks are lent to its
    // staging BlobInfo, so a mid-write replica reads as size 0 here and we
    // wait out the writer instead of snapshotting an empty layout.
    // ch8 reorg_stall: HOW LONG A READ WAITED FOR A WRITER. Almost always a
    // reorganize -- PutBlob frees nothing and so never empties the layout --
    // which makes this the direct measure of tier migration stalling the
    // demand path. Sampled only when the wait actually happens, so a run with
    // no contention reports n=0 rather than a floor of zeros.
    // CLIO_EVLAT gb_tok: everything a read can wait on before its target
    // read -- this writer wait plus the pin retries below. Recorded for
    // every get that reaches the pin, so a quiet run shows a floor near 0.
    const unsigned long long ev_tok0 = clio::run::evlat::Now();
    {
      const unsigned long long ev_r0 = clio::run::CycleNow();
      bool ev_waited = false;
      while ((replica_sel > 0
                  ? blob_info_ptr->GetReplica(replica_sel, false)
                        ->total_size_cache_
                  : blob_info_ptr->GetTotalSize()) < offset + size &&
             blob_info_ptr->IsWriteLocked()) {
        ev_waited = true;
        CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      }
      if (ev_waited) clio_evlat_add(8, clio::run::CycleNow() - ev_r0);
    }

    // A replica slot with NO bytes (post-eviction reclaim, or never written)
    // holds nothing to read: report ABSENT, exactly like GetBlobSize does
    // for the same state. Without this a replica-targeted read of a
    // reclaimed copy "succeeds" as a zero-byte short read and hands the
    // caller its own uninitialized buffer.
    if (replica_sel > 0 &&
        blob_info_ptr->GetReplica(replica_sel, false)->total_size_cache_ ==
            0) {
      task->return_code_ = 1;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
    }

    // OUT: report the blob's transform state so every Get caller -- scalar,
    // POD, and vectored all route through this Impl -- can detect that the
    // bytes it is about to receive are not the producer's bytes (issue #818;
    // GetBlob returns STORED bytes and does not undo transforms).
    task->context_.transform_flags_ =
        replica_sel > 0
            ? blob_info_ptr->GetReplica(replica_sel, false)->transform_flags_
            : blob_info_ptr->transform_flags_;
    // OUT: content version at serve time (issue #894), read BEFORE the block
    // snapshot — if a put completes between this read and the snapshot the
    // caller holds NEW bytes stamped with the OLD version, and a
    // version-checked registration then REJECTS (safe, refetch) rather than
    // accepting stale bytes under a fresh version.
    task->context_.version_ = blob_info_ptr->last_modified_;

    // Use the pre-provided data pointer from the task
    ctp::ipc::ShmPtr<> blob_data_ptr = task->blob_data_;

    // Pin the blob's extents for the duration of snapshot+read (issue #753,
    // reader half). The snapshot below protects against the blocks_ VECTOR
    // reallocating, but not against an extent-freeing mutator (ReorganizeBlob/
    // DelBlob/Truncate) taking the write token after the snapshot and FREEING
    // the extents it references mid-ReadData — this read would then return
    // reused bytes with rc=0. The pin makes those mutators drain us first.
    // PutBlob never drains (it modifies data in place but frees nothing), so
    // read/write concurrency on a blob is unchanged. The back-off loop must
    // never wait while pinned — TryPinRead fails instead of blocking, and we
    // retry un-pinned, so the drainer can always make progress.
    while (!blob_info_ptr->TryPinRead()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    clio::run::evlat::Span(clio::run::evlat::kGbTok, ev_tok0,
                           clio::run::evlat::Now());
    BlobReadPinGuard read_pin_guard(blob_info_ptr.get());

    // Liveness re-check, and it MUST be here -- after the pin, not before it
    // (issue #753). The torn-layout loop above only waits while a writer HOLDS
    // the token; once DelBlob finishes it releases the token, frees every
    // extent and erases the name binding -- but a reader that resolved
    // blob_info_ptr before that still holds the BlobInfo alive. Checking the
    // size before TryPinRead leaves the whole delete free to complete in the
    // window between the check and the pin: the reader then pins a dead blob,
    // snapshots an EMPTY blocks_, and ReadData reports success without reading
    // a byte (it succeeds for ranges no block covers). The caller gets rc=0
    // and its own untouched buffer -- indistinguishable from a real read, and
    // once the freed extents are recycled by another put the same window hands
    // back whatever now lives there. That is the failure
    // 'DelBlob under pipelined reads never yields garbage' asserts on.
    //
    // Once the pin is held the state is stable: TryPinRead refuses while the
    // drain bit is set, so no extent-freeing mutator can be mid-flight here.
    // Either the delete already finished -- caught below -- or it has not
    // started and must drain this pin first.
    //
    // A deleted blob must read as ABSENT, exactly like the replica case above.
    // This does not change past-EOF behaviour for a live blob: a non-empty blob
    // whose range extends beyond its size still takes the short-read path.
    // The replica arm is re-checked here for the same reason: the early-out
    // above runs before the pin, so it has the identical window. Re-reading it
    // under the pin is what actually makes it safe.
    const bool blob_is_gone =
        replica_sel > 0
            ? blob_info_ptr->GetReplica(replica_sel, false)->total_size_cache_ ==
                  0
            : blob_info_ptr->GetTotalSize() == 0;
    if (blob_is_gone) {
      // create_on_get_: a blob with no bytes yet is not an error. The caller
      // asked to treat "nothing stored" as readable -- it owns whatever is in
      // its buffer and will overwrite it. Report success, copy nothing.
      // A primary emptied by a restart (#1163) is not "nothing stored": its
      // bytes existed and are gone, so an ordinary read gets the I/O error
      // that sends the replication layer to a copy.
      if (task->context_.create_on_get_) {
        task->return_code_ = 0;
      } else if (replica_sel == 0 && blob_info_ptr->lost_bytes_ != 0) {
        task->return_code_ = kGetBlobIoErrorRc;
      } else {
        // An emptied entry is authoritative only on the blob's owner (or
        // while it is alive): on a stand-in it is a dropped cache or shadow
        // copy and says nothing about the dead owner's blob -- answered 1
        // it read a dead pair's page as zeros with success.
        task->return_code_ = NotFoundRc(
            tag_id, blob_name,
            (task->context_.op_flags_ & Context::kStandInRead) != 0);
      }
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
    }
    if (replica_sel == 0 && !task->context_.create_on_get_ &&
        blob_info_ptr->ReadTouchesLost(offset, size)) {
      // The range includes bytes a restart lost (#1163): fail the read as an
      // I/O error -- the same code an unreadable device yields -- so the
      // replication layer serves it from a copy and a bare client gets EIO,
      // not zeros inside its fsynced file.
      static std::atomic<clio::run::u64> lost_reads{0};
      const clio::run::u64 nlost = lost_reads.fetch_add(1) + 1;
      if (nlost <= 20 || (nlost & (nlost - 1)) == 0) {
        HLOG(kWarning, "GetBlob: read #{} into bytes lost at a restart: blob "
             "'{}' ({}.{}) asked [{}, {}), {} byte(s) kept, {} lost",
             nlost, blob_name, tag_id.major_, tag_id.minor_, offset,
             offset + size, blob_info_ptr->GetTotalSize(),
             blob_info_ptr->lost_bytes_);
      }
      task->return_code_ = kGetBlobIoErrorRc;
      clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
      CLIO_CO_RETURN;
    }
    if (replica_sel == 0 && blob_info_ptr->GetTotalSize() < offset + size) {
      // A read past the blob's current size is served short and the caller
      // cannot tell (#1124: a page read short right after a restart reached
      // the application as zeros inside an fsynced file). Rate-limited.
      static std::atomic<clio::run::u64> short_reads{0};
      const clio::run::u64 nshort = short_reads.fetch_add(1) + 1;
      if (nshort <= 20 || (nshort & (nshort - 1)) == 0) {
        HLOG(kWarning, "GetBlob: short read #{} of blob '{}' ({}.{}): asked "
             "[{}, {}), blob size {}, {} block(s)",
             nshort, blob_name, tag_id.major_, tag_id.minor_, offset,
             offset + size, blob_info_ptr->GetTotalSize(),
             blob_info_ptr->blocks_.size());
      }
    }

    // Snapshot the block layout BEFORE the read I/O. ReadData co_awaits a bdev
    // read per block; a concurrent PutBlob/Truncate (holding the per-blob write
    // token) may ExtendBlob/ResizeBlob and push_back into the SAME blocks_
    // vector during those awaits, reallocating it and dangling the reference
    // ReadData iterates — a torn read that fsx (generic/074) flags as an
    // O_DIRECT content mismatch. Copying here runs in a co_await-free region, so
    // it is atomic with respect to other tasks on this worker (cooperative
    // scheduling only switches at co_await); the reader then iterates its own
    // stable copy. #680 read-vs-write safety.
    clio::run::priv::vector<BlobBlock> blocks_snapshot(
        replica_sel > 0
            ? blob_info_ptr->GetReplica(replica_sel, false)->blocks_
            : blob_info_ptr->blocks_);

    // A block's CAPACITY can exceed the blob's declared size (whole-block
    // allocation, a preallocated page, extents recycled from a freed blob),
    // and ReadData copies whatever the blocks cover. Reading past the
    // declared size therefore handed back stale bytes -- another file's
    // data -- instead of a short read: a sparse file grown by ftruncate read
    // copies of its own first write every 128 KiB inside the hole. Clamp
    // every read to the declared size so past-EOF stays a true short read.
    const size_t declared_size =
        replica_sel > 0
            ? blob_info_ptr->GetReplica(replica_sel, false)->total_size_cache_
            : blob_info_ptr->GetTotalSize();
    if (TraceCopyReadsEnv() >= (replica_sel > 0 ? 1 : 2)) {
      TraceCopyRead(tag_id, blob_name, replica_sel, blocks_snapshot, offset,
                    size, declared_size);
    }

    // Step 2: Read data from blob blocks (no lock held during I/O).
    // In emulation mode (issue #747) the read is skipped entirely — the
    // caller's buffer is left untouched and no WAL/bdev traffic happens;
    // the modeled wall time is returned via context_.emulated_time_ns_.
    if (task->context_.emulate_) {
      task->context_.emulated_time_ns_ =
          EstimateIoTimeNs(blocks_snapshot, offset, size, /*is_write=*/false);
    } else if (vectored) {
      // Each region into its own buffer, off the one shared snapshot.
      if constexpr (TaskT::kSupportsVectored) {
        for (size_t i = 0; i < task->segments_.size(); ++i) {
          const auto &seg = task->segments_[i];
          clio::run::u32 read_result = 0;
          const size_t seg_len =
              ClampToDeclared(seg.blob_off_, seg.size_, declared_size);
          ZeroReadTail(seg.data_, seg_len, seg.size_);
          if (seg_len == 0) {
            continue;
          }
          CLIO_CO_AWAIT(ReadData(blocks_snapshot, seg.data_, seg_len,
                            seg.blob_off_, read_result));
          if (read_result != 0) {
            task->return_code_ = read_result;
            clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
          }
        }
      }
    } else {
      clio::run::u32 read_result = 0;
      size_t covered = 0;
      clio_evlat_add(5, clio::run::CycleNow() - ev_g0);   // metadata phase
      { const unsigned long long ev_r0 = clio::run::CycleNow();
      const size_t read_len = ClampToDeclared(offset, size, declared_size);
      if (read_len > 0) {
        CLIO_CO_AWAIT(ReadData(blocks_snapshot, blob_data_ptr, read_len,
                               offset, read_result, &covered));
      }
      // The part of the request past the blob's end must come back as
      // ZEROS, not as whatever the destination held: for a client read the
      // destination is a recycled shared staging buffer whose full `size`
      // bytes are copied back to the caller, so a short read handed the
      // client stale staging contents (copies of an old sieve page appeared
      // every 128 KiB inside a sparse file's hole after ftruncate-grow).
      ZeroReadTail(blob_data_ptr, read_len, size);
      clio_evlat_add(4, clio::run::CycleNow() - ev_r0); }  // ReadData await

      if (read_result != 0) {
        task->return_code_ = read_result;
        clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
      }
      // A READ THAT COVERED LESS THAN THE BLOB SAYS IT HAS IS NOT A SUCCESS.
      // ReadData reports success for ranges no block covers, so a torn or
      // incomplete layout returned rc 0 with the caller's buffer untouched
      // -- indistinguishable from a real read, and the exact silent shape
      // the guards above this were added one at a time to close.
      //
      // Reading PAST EOF stays a legitimate short read: the expectation is
      // clamped to the blob's declared size, so only bytes the blob claims
      // to have and did not deliver are an error.
      {
        // As it was when the blocks were copied: a write may have extended
        // the blob since.
        const size_t live_end = std::min<size_t>(offset + size, declared_size);
        const size_t want = (offset < live_end) ? live_end - offset : 0;
        if (covered < want) {
          HLOG(kError,
               "GetBlob: layout covered {} of {} live bytes for blob {} "
               "(offset {}, declared size {}) -- refusing to report success",
               covered, want, blob_name, offset, declared_size);
          // Not 1: that is "no such blob", which reads as a hole of zeros.
          task->return_code_ = kGetBlobIoErrorRc;
          clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
          CLIO_CO_RETURN;
        }
      }
    }

    // Step 3: Update timestamp (no lock needed - just updating values, not
    // modifying map structure)
    auto now = GetCurrentTimeNs();
    size_t num_blocks = 0;
    blob_info_ptr->last_read_ = now;
    blob_info_ptr->access_count_++;  // frequency input for the data organizer
    num_blocks = blob_info_ptr->blocks_.size();

    // A data read also advances the TAG's access time (atime), so a later stat
    // reflects real reads and not just metadata queries. last_read_ is a plain
    // timestamp; the read lock only guards the map lookup.
    {
      std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
      if (tag_info_ptr != nullptr) {
        tag_info_ptr->last_read_ = GetWallTimeNs()  /* atime: wall clock */;
      }
    }

    // CLIO_GET_READBACK=1: read the first word BACK through the very
    // pointer this read just filled. The gpu_vector fault path has a case
    // where a get completes with rc 0 into the right frame and the DEVICE
    // still sees zeros; this separates "the bytes never landed anywhere"
    // from "they landed somewhere the device cannot see".
    {
      static const bool readback = getenv("CLIO_GET_READBACK") != nullptr;
      if (readback && !task->context_.emulate_ && !vectored) {
        char *dst = CLIO_IPC->ToFullPtr(blob_data_ptr)
                        .template Cast<char>().ptr_;
        if (dst != nullptr) {
          unsigned int word = 0xdeadbeefu;
          ctp::DeviceAwareMemcpy(&word, dst, sizeof(word));
          if (word == 0u) {
            fprintf(stderr, "[readback] blob %s size %zu dst %p -> ZERO\n",
                    blob_name.c_str(), (size_t)size, (void *)dst);
          }
        }
      }
    }


    task->return_code_ = 0;

  } catch (const std::exception &e) {
    HLOG(kError, "GetBlob failed: {}", e.what());
    task->return_code_ = kGetBlobIoErrorRc;  // not 1: it may well exist
  }
  clio_evlat_add(2, clio::run::CycleNow() - ev_g0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RegisterReplicaContainer(
    clio::run::shared_ptr<RegisterReplicaContainerTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string blob_name = task->blob_name_.str();
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
    std::shared_ptr<BlobInfo> blob_info_ptr =
        CheckBlobExists(blob_name, task->tag_id_);
    if (blob_info_ptr == nullptr) {
      task->return_code_ = 1;  // Nothing to be coherent WITH
      CLIO_CO_RETURN;
    }
    // The owner's own node never registers: its copy IS the primary, and a
    // registered self would make the next put's invalidation delete the
    // authoritative blob (replicas included).
    if (task->node_id_ == CLIO_IPC->GetNodeId()) {
      HLOG(kInfo, "[COH] register blob={} node {} SELF-refused",
           task->blob_name_.str(), task->node_id_);
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    // Version gate (issue #894): the registrant fetched its copy at
    // expected_version_. If the content has moved on since, the copy is
    // STALE and must not be registered — a put that completed between the
    // fetch and this registration took its invalidation snapshot without
    // the registrant, so accepting here would leave a permanently stale
    // registered copy (the CI-reproduced fragmented-round winner split).
    if (task->expected_version_ != 0 &&
        blob_info_ptr->last_modified_ != task->expected_version_) {
      HLOG(kInfo,
           "[COH] register blob={} node {} VERSION-reject (want {} have {})",
           task->blob_name_.str(), task->node_id_, task->expected_version_,
           blob_info_ptr->last_modified_);
      task->return_code_ = RegisterReplicaContainerTask::kVersionMismatchRc;
      CLIO_CO_RETURN;
    }
    // Dedup append. No co_await from the check to the push, so this is
    // atomic w.r.t. every other task on this worker; PutBlob's invalidation
    // loop snapshots before it awaits, so a concurrent registration can
    // never dangle its iteration.
    bool present = false;
    for (size_t i = 0; i < blob_info_ptr->replica_nodes_.size(); ++i) {
      if (blob_info_ptr->replica_nodes_[i] == task->node_id_) {
        present = true;
        break;
      }
    }
    if (!present) {
      blob_info_ptr->replica_nodes_.push_back(task->node_id_);
    }
    HLOG(kInfo, "[COH] register blob={} node {} ACCEPTED ver={}",
         task->blob_name_.str(), task->node_id_,
         blob_info_ptr->last_modified_);
    task->return_code_ = 0;
  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReorganizeBlobInternal(
    const TagId &tag_id, const std::string &blob_name, float new_score,
    clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  MoveInFlight move_in_flight(&moves_in_flight_);  // stop drain waits (#1137)
  try {
    rc = 0;
    if (stopping_.load(std::memory_order_acquire)) {
      rc = 7;  // stopping: no new moves; the blob stays where it is
      CLIO_CO_RETURN;
    }

    // Validate inputs
    if (blob_name.empty()) {
      rc = 1;  // Invalid input - empty blob name
      CLIO_CO_RETURN;
    }

    if (new_score < 0.0f || new_score > 1.0f) {
      rc = 1;
      CLIO_CO_RETURN;
    }

    // Get configuration for score difference threshold
    const Config &config = GetConfig();
    float score_difference_threshold =
        config.performance_.score_difference_threshold_;

    // Step 1: Get blob info directly from table
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
    if (blob_info_ptr == nullptr) {
      rc = 3;  // Blob not found
      CLIO_CO_RETURN;
    }
    BlobInfo &blob_info = *blob_info_ptr;

    // Step 2: Serialize the whole move against concurrent PutBlob/DelBlob/
    // Truncate for the SAME blob (the #680 per-blob write token). The old
    // implementation moved the blob via AsyncDelBlob + AsyncPutBlob sub-tasks;
    // besides opening a window where the blob's metadata entry did not exist
    // at all (issue #753: a concurrent GetBlob returned "not found"), it also
    // let a writer land between the read and the re-put and be silently
    // overwritten by the stale buffered bytes. Everything below therefore runs
    // inline through the internal helpers (ClearBlob/ExtendBlob/
    // ModifyExistingData) — NOT through Put/Del sub-tasks, which acquire this
    // same token and would deadlock against us.
    clio::run::u64 lock_tok =
        reinterpret_cast<clio::run::u64>(clio::run::GetCurrentTask().get());
    if (lock_tok == 0) {
      // Non-worker caller (e.g. a test driving the container directly): the
      // caller's rc lives on its stable frame, so its address is a unique
      // non-zero token for the duration of this call.
      lock_tok = reinterpret_cast<clio::run::u64>(&rc);
    }
    // ch9 reorg_move: the WHOLE migration, token acquisition included. Paired
    // with ch8 (reorg_stall) this says both what a move costs and what it
    // cost everyone else -- the two numbers a "reorganization should be free"
    // claim actually rests on. Timed from here rather than from entry so it
    // excludes the cheap early-outs (score unchanged, blob absent, empty).
    const unsigned long long ev_m0 = clio::run::CycleNow();
    struct EvMoveScope {
      unsigned long long t0;
      ~EvMoveScope() { clio_evlat_add(9, clio::run::CycleNow() - t0); }
    } ev_move_scope{ev_m0};
    while (!blob_info.TryLockWrite(lock_tok, "ReorganizeBlob",
                                   GetCurrentTimeNs())) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    if (CheckBlobExists(blob_name, tag_id) != blob_info_ptr) {
      // #1446: the blob was deleted while this waited for its token.
      blob_info.UnlockWrite(lock_tok);
      rc = 3;  // Blob not found
      CLIO_CO_RETURN;
    }
    BlobWriteLockGuard blob_write_guard(&blob_info, lock_tok);

    // Step 3: Check if score needs updating. Read UNDER the token — a writer
    // we waited on above may have changed the score/size while we were parked.
    float current_score = blob_info.score_;
    float score_diff = std::abs(new_score - current_score);
    HLOG(kDebug,
         "SCORE CHECK: blob={}, current={}, new={}, diff={}, threshold={}",
         blob_name, current_score, new_score, score_diff,
         score_difference_threshold);

    if (score_diff < score_difference_threshold) {
      // Score difference too small, no reorganization needed
      rc = 0;
      HLOG(kDebug,
           "ReorganizeBlob: score difference below threshold, skipping");
      CLIO_CO_RETURN;
    }

    HLOG(kDebug, "ReorganizeBlob: blob={}, current_score={}, target_score={}",
         blob_name, blob_info.score_, new_score);

    // Step 4: Get blob size from blob_info
    clio::run::u64 blob_size = blob_info.GetTotalSize();

    if (blob_size == 0) {
      // Empty blob, no data to reorganize
      rc = 0;
      CLIO_CO_RETURN;
    }

    // issue #886 cache policy: when the primary is being rescored BELOW the
    // best persistent replica's score, migrating it is pure waste — a
    // REPLICA_PERSISTENT copy already holds these bytes on storage at least
    // that good. Drop the primary (it is the temporary/cache copy in the
    // caching model) instead of moving it: free its blocks, keep the
    // metadata entry and every replica. A later CachedGet re-populates the
    // fast copy from a persistent replica.
    {
      float best_persistent = -1.0f;
      for (size_t ri = 0; ri < blob_info.replicas_.size(); ++ri) {
        const Replica &r = blob_info.replicas_[ri];
        if ((r.flags_ & REPLICA_PERSISTENT) && !r.blocks_.empty()) {
          float s = (r.score_ >= 0.0f) ? r.score_ : 0.0f;
          if (s > best_persistent) {
            best_persistent = s;
          }
        }
      }
      if (best_persistent >= 0.0f && new_score < best_persistent) {
        // Same reader-drain-then-free discipline as the move path: a pinned
        // reader's snapshot may still reference these extents.
        blob_info.BeginDrainReaders();
        BlobReaderDrainGuard drop_drain_guard(&blob_info);
        while (blob_info.HasReadPins()) {
          CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
        }
        // Empty the primary and log kClearBlob BEFORE the free (#1513): a
        // free is durable at once in the bdev's allocator log, and a record
        // logged after it could be lost to a kill, replaying the primary
        // onto extents another blob was given.
        BlobInfo old_primary;
        old_primary.blocks_ = std::move(blob_info.blocks_);
        blob_info.blocks_.clear();
        blob_info.total_size_cache_ = 0;
        blob_info.BumpPlacementGen();
        if (!blob_txn_logs_.empty()) {
          clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
          TxnClearBlob txn;
          txn.tag_major_ = tag_id.major_;
          txn.tag_minor_ = tag_id.minor_;
          txn.blob_name_ = blob_name;
          blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kClearBlob,
                                                           txn);
        }
        clio::run::u32 free_rc = 0;
        CLIO_CO_AWAIT(FreeAllBlobBlocks(old_primary, free_rc));
        if (blob_info.score_ != new_score) snapshot_dirty_.store(true);
        blob_info.score_ = new_score;
        // The primary's bytes leave the tag (same bookkeeping as DelBlob):
        // GetTagSize stays equal to the sum of primary sizes.
        {
          std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
          if (tag_info_ptr != nullptr) {
            if (blob_size <= tag_info_ptr->total_size_) {
              tag_info_ptr->total_size_ -= blob_size;
            } else {
              tag_info_ptr->total_size_ = 0;
            }
          }
        }
        // (kClearBlob, logged above, replays as "primary emptied"; the
        // replica records replay separately and rebuild the copies.)
        HLOG(kDebug,
             "ReorganizeBlob: dropped primary of blob={} (new_score={} < "
             "persistent replica score {})",
             blob_name, new_score, best_persistent);
        rc = 0;
        CLIO_CO_RETURN;
      }
    }

    // A move into this score band found no room moments ago: the tiers it
    // maps to are still full. Fail before reading the whole blob, the cost
    // that, retried by the organizer, kept workers busy with nothing but
    // doomed moves on a full cluster.
    if (ReorgBandBackingOff(new_score)) {
      rc = 7;  // left in place
      CLIO_CO_RETURN;
    }

    // Step 5: Allocate buffer for blob data
    auto *ipc_manager = CLIO_IPC;
    ctp::ipc::FullPtr<char> blob_data_buffer =
        ipc_manager->AllocateBuffer(blob_size);
    if (blob_data_buffer.IsNull()) {
      HLOG(kError, "Failed to allocate buffer for blob during reorganization");
      rc = 5;  // Buffer allocation failed
      CLIO_CO_RETURN;
    }

    // Step 6: Read the blob's bytes. Inline ReadData, not AsyncGetBlob: no
    // writer can race us (we hold the token), and the internal read leaves
    // last_read_/access_count_ untouched — a reorganize is internal data
    // movement, not a user access, and must be invisible to the frecency
    // organizer's own inputs (the old sub-task path had to snapshot and
    // restore those stats around the move).
    {
      clio::run::u32 read_rc = 0;
      CLIO_CO_AWAIT(ReadData(blob_info.blocks_,
                             blob_data_buffer.shm_.template Cast<void>(),
                             blob_size, 0, read_rc));
      if (read_rc != 0) {
        // LCOV_EXCL_START error path: needs a bdev read failure on a blob that
        // CheckBlobExists just returned; not deterministically triggerable.
        HLOG(kWarning, "Failed to read blob data during reorganization");
        ipc_manager->FreeBuffer(blob_data_buffer);
        rc = 6;  // Read failed; blob untouched
        CLIO_CO_RETURN;
        // LCOV_EXCL_STOP
      }
    }

    // Step 6.5: The blob data is now safely held in blob_data_buffer, so free
    // the OLD placement before re-placing. Re-placing before the old blocks
    // are freed needs transient 2x tier space (old copy + new copy); near
    // capacity that spike makes the re-place fail with "no space" for a few
    // blobs -- which is exactly how reorganizing 128 MB toward a 64 MB DRAM
    // tier flakes 3/128 in a constrained container. ClearBlob (NOT DelBlob):
    // it frees the blocks but keeps this BlobInfo entry in the map, so a
    // concurrent GetBlob can never see "blob not found" mid-move (issue #753).
    // Readers that would race the emptied layout instead wait on the write
    // token (see the torn-layout guard in GetBlobImpl).
    // issue #753 (reader half): drain in-flight GetBlob readers before the
    // ClearBlob below frees the old extents. Readers snapshot blocks_ and then
    // read with NO lock held (see GetBlobImpl), so without this drain the free
    // could reclaim extents a reader's snapshot still references mid-ReadData
    // — that reader would return reused bytes with rc=0. Pinned readers only
    // finish (they never wait while pinned), new readers back off until the
    // guard clears the drain bit at scope exit, and the write token above
    // guarantees at most one drainer.
    // Issue #1097: place the new copy FIRST, while the old blocks still hold
    // the data, and free the old placement only once the copy is written.
    // Clearing first and re-placing afterwards destroyed the blob whenever
    // the re-placement failed (capacity pressure): reorganizing is an
    // optimization and must never lose data, so a move that finds no room
    // leaves the blob exactly where it was.
    BlobInfo staging;
    bool placed = false;
    const float placed_score = new_score;
    // No durability floor: a core is uniform in durability (config
    // validation), so any of its tiers is as durable as any other.
    for (int attempt = 0; attempt < 2 && !placed; ++attempt) {
      clio::run::u32 place_rc = 0;
      CLIO_CO_AWAIT(ExtendBlob(staging, 0, blob_size, placed_score, place_rc,
                               /*min_persistence_level=*/0,
                               /*preallocate=*/0));
      if (place_rc == 0) {
        clio::run::u32 write_rc = 0;
        CLIO_CO_AWAIT(ModifyExistingData(
            staging.blocks_, blob_data_buffer.shm_.template Cast<void>(),
            blob_size, 0, write_rc, 0, 0));
        placed = write_rc == 0;
        if (!placed) {
          HLOG(kWarning, "Reorganize copy write failed: blob={}, score={}, "
               "rc={}", blob_name, placed_score, write_rc);
        }
      } else {
        HLOG(kDebug, "Reorganize copy allocation failed: blob={}, score={}, "
             "rc={}", blob_name, placed_score, place_rc);
      }
      if (!placed) {
        clio::run::u32 free_rc = 0;
        CLIO_CO_AWAIT(FreeAllBlobBlocks(staging, free_rc));
      }
    }
    ipc_manager->FreeBuffer(blob_data_buffer);
    if (!placed) {
      const clio::run::u64 skipped = NoteReorgNoRoom(new_score);
      if (skipped != kReorgNoLog) {
        HLOG(kWarning, "ReorganizeBlob: no room to move blob={} to score {}; "
             "left in place at score {} ({} move(s) to that score band "
             "skipped in the last {} ms)", blob_name, new_score,
             current_score, skipped, kReorgBackoffMs);
      }
      rc = 7;  // Move failed; blob intact at its original placement
      CLIO_CO_RETURN;
    }

    // Swap in the new layout (readers drained: none holds the old extents),
    // then return the old placement to its targets.
    blob_info.BeginDrainReaders();
    BlobReaderDrainGuard reader_drain_guard(&blob_info);
    while (blob_info.HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    BlobInfo old_layout;
    old_layout.blocks_ = std::move(blob_info.blocks_);
    old_layout.RecomputeTotalSize();
    blob_info.blocks_ = std::move(staging.blocks_);
    blob_info.total_size_cache_ = staging.total_size_cache_;
    if (blob_info.score_ != placed_score) snapshot_dirty_.store(true);
    blob_info.score_ = placed_score;
    blob_info.BumpPlacementGen();
    if (TraceCopyReadsEnv() >= 3) {
      // A tier move copies stored bytes into fresh extents: trace the
      // source and destination so a garbage chunk can be followed back to
      // where its bytes were read (#1165).
      HLOG(kWarning, "[extent-move] reorganize blob={} from=[{}] to=[{}]",
           blob_info.blob_name_.str(), BlockLayout(old_layout.blocks_),
           BlockLayout(blob_info.blocks_));
    }
    // WAL: log the new block layout (kExtendBlob replays with full-replacement
    // semantics, so this single record captures the whole move). Deliberately
    // logged only AFTER the publish: a crash mid-move replays the previous
    // kExtendBlob record, i.e. the blob at its old placement — the same bytes,
    // rather than the lost blob the old del-then-reput WAL sequence replayed.
    // And logged BEFORE the old placement is freed: freed extents can be
    // reused by another blob at once, and a crash between the free and this
    // record would replay this blob onto them.
    if (!blob_txn_logs_.empty()) {
      clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      TxnExtendBlob txn;
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      txn.blob_name_ = blob_name;
      for (const auto &blk : blob_info.blocks_) {
        TxnExtendBlobBlock tb;
        tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
        tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
        tb.target_query_ = blk.target_query_;
        tb.target_offset_ = blk.target_offset_;
        tb.size_ = blk.size_;
        txn.new_blocks_.push_back(tb);
      }
      blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendBlob,
                                                       txn);
    }

    {
      clio::run::u32 free_rc = 0;
      CLIO_CO_AWAIT(FreeAllBlobBlocks(old_layout, free_rc));
      if (free_rc != 0) {
        HLOG(kWarning, "ReorganizeBlob: freeing the old placement of blob={} "
             "failed (rc {}); its space leaks", blob_name, free_rc);
      }
    }

    // Success
    rc = 0;

    HLOG(kDebug,
         "ReorganizeBlob completed: tag_id={},{}, blob={}, new_score={}",
         tag_id.major_, tag_id.minor_, blob_name, new_score);

  } catch (const std::exception &e) {
    HLOG(kError, "ReorganizeBlob failed: {}", e.what());
    rc = 1;  // Error during reorganization
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::ReplicaBlocksOnFailingTarget(const Replica &rep) {
  // Same degraded-health predicate as the StatTargets evacuation sweep:
  // predicted TTL below a day, or a long-term tier within its 7-day warning
  // window. LCOV_EXCL_LINE rationale for the true-branch: TTL predictions
  // come from live bdev stats and cannot be forced from a unit test.
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  for (size_t i = 0; i < rep.blocks_.size(); ++i) {
    TargetInfo *target_info =
        registered_targets_.find(rep.blocks_[i].bdev_client_.pool_id_);
    if (target_info == nullptr) {
      continue;
    }
    clio::run::u32 ttl = target_info->expected_ttl_days_;
    if (ttl < 1 ||
        (ttl <= 7 && target_info->persistence_level_ ==
                         clio::run::bdev::PersistenceLevel::kLongTerm)) {
      // LCOV_EXCL_START — see rationale above.
      return true;
      // LCOV_EXCL_STOP
    }
  }
  return false;
}

clio::run::TaskResume Runtime::ReorganizeReplicaInternal(
    const TagId &tag_id, const std::string &blob_name, int replica_idx,
    float new_score, clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  MoveInFlight move_in_flight(&moves_in_flight_);  // stop drain waits (#1137)
  try {
    rc = 0;
    if (stopping_.load(std::memory_order_acquire)) {
      rc = 7;  // stopping: no new moves; the replica stays where it is
      CLIO_CO_RETURN;
    }
    if (blob_name.empty() || replica_idx <= 0 || new_score < 0.0f ||
        new_score > 1.0f) {
      rc = 1;
      CLIO_CO_RETURN;
    }
    const Config &config = GetConfig();
    float score_difference_threshold =
        config.performance_.score_difference_threshold_;

    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
    if (blob_info_ptr == nullptr) {
      rc = 3;  // Blob not found
      CLIO_CO_RETURN;
    }
    BlobInfo &blob_info = *blob_info_ptr;

    // Selector -> raw slot (N-th non-cache replica; the cache slot is only
    // reachable via capacity eviction, never a caller's replica number).
    replica_idx = blob_info.ResolveReplicaSel(replica_idx, /*create=*/false);
    if (replica_idx == 0) {
      rc = 3;  // Replica not found
      CLIO_CO_RETURN;
    }

    // Same serialization story as the primary flow: the whole move runs
    // under the blob's #680 write token, via the internal helpers — never
    // via Put/Del sub-tasks, which would deadlock on this same token.
    clio::run::u64 lock_tok =
        reinterpret_cast<clio::run::u64>(clio::run::GetCurrentTask().get());
    if (lock_tok == 0) {
      lock_tok = reinterpret_cast<clio::run::u64>(&rc);
    }
    while (!blob_info.TryLockWrite(lock_tok, "ReorganizeReplica",
                                   GetCurrentTimeNs())) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    if (CheckBlobExists(blob_name, tag_id) != blob_info_ptr) {
      // #1446: the blob was deleted while this waited for its token.
      blob_info.UnlockWrite(lock_tok);
      rc = 3;  // Blob not found
      CLIO_CO_RETURN;
    }
    {
      // min_score floor (issue #886 cache chimod): the organizer never
      // rescores a replica below its declared floor — under-floor
      // reclamation is capacity eviction's job, not rescoring's.
      Replica *floor_rep = blob_info.GetReplica(replica_idx, /*create=*/false);
      if (floor_rep != nullptr && floor_rep->min_score_ >= 0.0f &&
          new_score < floor_rep->min_score_) {
        new_score = floor_rep->min_score_;
      }
    }
    BlobWriteLockGuard blob_write_guard(&blob_info, lock_tok);

    // The replica must already exist — a reorganize moves bytes, it does
    // not create copies (that is a replica-targeted put's job).
    Replica *rep = blob_info.GetReplica(replica_idx, /*create=*/false);
    if (rep == nullptr) {
      rc = 3;  // Replica not found
      CLIO_CO_RETURN;
    }
    bool evacuating = false;
    if (rep->flags_ & REPLICA_FIXED) {
      // Pinned: the reorganizer must not touch this replica — UNLESS its
      // blocks sit on storage the health predictor expects to fail. A pin
      // protects placement intent; it must not ride the copy down with a
      // dying disk. Same TTL predicate the StatTargets evacuation uses.
      evacuating = ReplicaBlocksOnFailingTarget(*rep);
      if (!evacuating) {
        HLOG(kDebug,
             "ReorganizeReplica: blob={} replica={} is FIXED, skipping",
             blob_name, replica_idx);
        rc = 0;
        CLIO_CO_RETURN;
      }
      HLOG(kWarning,
           "ReorganizeReplica: blob={} replica={} is FIXED but on failing "
           "storage — evacuating",
           blob_name, replica_idx);
    }
    // The replica's OWN score decides whether the move is worth it; a
    // never-scored replica falls back to the primary's. A health evacuation
    // moves regardless of score delta.
    float current_score =
        (rep->score_ >= 0.0f) ? rep->score_ : blob_info.score_;
    if (!evacuating &&
        std::abs(new_score - current_score) < score_difference_threshold) {
      rc = 0;
      CLIO_CO_RETURN;
    }
    clio::run::u64 rep_size = rep->total_size_cache_;
    if (rep_size == 0) {
      // Nothing to move; still adopt the score so organizer decisions
      // converge instead of re-triggering forever.
      rep->score_ = new_score;
      rc = 0;
      CLIO_CO_RETURN;
    }

    auto *ipc_manager = CLIO_IPC;
    ctp::ipc::FullPtr<char> data_buffer = ipc_manager->AllocateBuffer(rep_size);
    if (data_buffer.IsNull()) {
      rc = 5;  // Buffer allocation failed
      CLIO_CO_RETURN;
    }

    // Read the replica's bytes inline (not GetBlob): no writer can race us
    // under the token, and the move must not perturb access stats.
    {
      clio::run::u32 read_rc = 0;
      CLIO_CO_AWAIT(ReadData(rep->blocks_,
                             data_buffer.shm_.template Cast<void>(), rep_size,
                             0, read_rc));
      if (read_rc != 0) {
        // LCOV_EXCL_START error path: needs a bdev read failure mid-move.
        ipc_manager->FreeBuffer(data_buffer);
        rc = 6;  // Read failed; replica untouched
        CLIO_CO_RETURN;
        // LCOV_EXCL_STOP
      }
    }

    // Drain in-flight readers before freeing the old extents — replica
    // readers pin the same read_state_ as primary readers (issue #753).
    blob_info.BeginDrainReaders();
    BlobReaderDrainGuard reader_drain_guard(&blob_info);
    while (blob_info.HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }

    // Free the OLD placement before re-placing (same transient-2x-capacity
    // reasoning as the primary flow). While the blocks sit in staging the
    // replica reads as size 0 + write-locked, which the GetBlob replica
    // torn-layout guard treats as mid-mutation.
    // Issue #1097 (replica half): place the moved copy FIRST, while the old
    // extents still hold the bytes; drop the old placement only after the
    // copy is written. A move that finds no room leaves the replica intact.
    const int min_pers =
        blob_info.GetReplica(replica_idx, /*create=*/false)
            ->MinPersistenceLevel(0);
    BlobInfo staging;
    bool placed = false;
    const float placed_score = new_score;
    for (int attempt = 0; attempt < 2 && !placed; ++attempt) {
      clio::run::u32 place_rc = 0;
      CLIO_CO_AWAIT(ExtendBlob(staging, 0, rep_size, placed_score, place_rc,
                               min_pers, /*preallocate=*/0));
      if (place_rc == 0) {
        clio::run::u32 write_rc = 0;
        CLIO_CO_AWAIT(ModifyExistingData(
            staging.blocks_, data_buffer.shm_.template Cast<void>(), rep_size,
            0, write_rc, 0, 0));
        placed = write_rc == 0;
      }
      if (!placed) {
        clio::run::u32 free_rc = 0;
        CLIO_CO_AWAIT(FreeAllBlobBlocks(staging, free_rc));
      }
    }
    ipc_manager->FreeBuffer(data_buffer);
    if (!placed) {
      HLOG(kWarning, "ReorganizeReplica: no room to move blob={} replica={} "
           "to score {}; left in place", blob_name, replica_idx, new_score);
      rc = 7;  // Move failed; replica intact
      CLIO_CO_RETURN;
    }

    // Publish (readers were drained above), then free the old placement.
    rep = blob_info.GetReplica(replica_idx, /*create=*/false);
    BlobInfo old_layout;
    old_layout.blocks_ = std::move(rep->blocks_);
    old_layout.RecomputeTotalSize();
    rep->blocks_ = std::move(staging.blocks_);
    rep->total_size_cache_ = staging.total_size_cache_;
    rep->score_ = placed_score;
    // WAL: one kExtendReplica record captures the whole move (logged after
    // the publish; a crash mid-move replays the pre-move layout) and before
    // the old extents are freed, which another blob may reuse at once.
    if (!blob_txn_logs_.empty()) {
      clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      TxnExtendReplica txn;
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      txn.blob_name_ = blob_name;
      txn.replica_ = static_cast<clio::run::u32>(replica_idx);
      txn.replica_name_ = rep->name_.str();
      txn.score_ = rep->score_;
      txn.flags_ = rep->flags_;
      txn.transform_flags_ = rep->transform_flags_;
      txn.min_score_ = rep->min_score_;
      for (const auto &blk : rep->blocks_) {
        TxnExtendBlobBlock tb;
        tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
        tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
        tb.target_query_ = blk.target_query_;
        tb.target_offset_ = blk.target_offset_;
        tb.size_ = blk.size_;
        txn.new_blocks_.push_back(tb);
      }
      blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendReplica,
                                                       txn);
    }

    {
      clio::run::u32 free_rc = 0;
      CLIO_CO_AWAIT(FreeAllBlobBlocks(old_layout, free_rc));
      blob_info.BumpPlacementGen();
    }

    rc = 0;
    HLOG(kDebug, "ReorganizeReplica completed: blob={} replica={} score={}",
         blob_name, replica_idx, placed_score);
  } catch (const std::exception &e) {
    HLOG(kError, "ReorganizeReplica failed: {}", e.what());
    rc = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Thin task-handler wrapper over ReorganizeBlobInternal. Written once as a
// member template so both the priv::string task and its fixed_string POD
// variant (issue #556) share it; the internal data organizers (issue #738)
// bypass this wrapper and call ReorganizeBlobInternal directly instead of
// spawning per-blob ReorganizeBlobTasks.
template <typename TaskT>
clio::run::TaskResume Runtime::ReorganizeBlobImpl(
    clio::run::shared_ptr<TaskT> &task) {
  CLIO_TASK_BODY_BEGIN
  clio::run::u32 rc = 0;
  if (task->replica_ > 0) {
    // issue #886: migrate ONE replica's blocks by its own score. Negative
    // selectors are meaningless here (a reorganize needs one concrete
    // layout to move), so anything but 0/N>0 is rejected below.
    CLIO_CO_AWAIT(ReorganizeReplicaInternal(task->tag_id_,
                                            task->blob_name_.str(),
                                            task->replica_, task->new_score_,
                                            rc));
  } else if (task->replica_ < 0) {
    rc = 1;
  } else {
    CLIO_CO_AWAIT(ReorganizeBlobInternal(task->tag_id_, task->blob_name_.str(),
                                         task->new_score_, rc));
  }
  task->return_code_ = rc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Thin dispatchers over the *Impl<TaskT> templates above. Defining them in this
// TU instantiates each template for both the priv::string task and its
// fixed_string POD variant (issue #556) — the handler logic is written once.

clio::run::TaskResume Runtime::PutBlob(clio::run::shared_ptr<PutBlobTask> &task) {
  return PutBlobImpl(task);
}
// ---------------------------------------------------------------------------
// Cross-node forwarding for device-originated (Pod) blob ops.
//
// A Pod task's data pointer targets memory only the ORIGIN node can touch (a
// GPU page or a device task slot). That is a property OF THE POINTER, and it
// now says so: the ShmPtr carries AllocatorId::GetGpuPointer() rather than
// the host-address tag it used to borrow, so a holder can ask instead of
// relying on the task having been pinned to this node. In a multi-node pool
// blob metadata lives on the blob's HASHED owner (HashBlobToContainer), so a
// local Impl for a remote-owned blob would simply miss.
//
// The forward closes that gap CPU-side, which is exactly the architecture:
// the fault handler orchestrates a normal hashed client op (bytes cross the
// wire in an ordinary Put/GetBlob), and the device-visible copy happens
// locally with the same device-aware primitive the local path uses. The GPU
// never knows the page was remote. Single-node pools take the fast path
// unchanged (TargetIsNodeLocal is true for every blob).
// ---------------------------------------------------------------------------

clio::run::TaskResume Runtime::CoDeviceCopy(void *dst, const void *src,
                                            size_t n) {
  CLIO_TASK_BODY_BEGIN
  if (n == 0) {
    CLIO_CO_RETURN;
  }
  if (!ctp::IsDeviceAccessible(dst) && !ctp::IsDeviceAccessible(src)) {
    std::memcpy(dst, src, n);
    CLIO_CO_RETURN;
  }
  // SYNCHRONOUS ON PURPOSE, on this thread's own queue. The yielding form
  // (enqueue, then `yield 10 us` until the stream drains) was tried and
  // measured: the copy lands in well under a millisecond, but a yielded
  // coroutine is only re-polled at the periodic queue's cadence, eight
  // tasks per pass, so the 64 KB bounce took 10-22 ms of wall time on the
  // two-node kmeans (clio-evchan pput_bounce) and every poll was an
  // executing segment charged to the task. A blocking copy on a
  // per-thread queue is 40 us alone and 0.3-0.5 ms with ten threads
  // copying at once (sycl_copy_probe), which is the cheaper wait.
  ctp::DeviceAwareMemcpy(dst, src, n);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::PodPutBlob(
    clio::run::shared_ptr<PodPutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->NormalizeBlobName();
  {
    std::string eff_name = task->GetBlobName();
    if (task->gpu_page_idx_ != PodPutBlobTask::kNoPageIdx) {
      eff_name += "_pi" + std::to_string(task->gpu_page_idx_);
    }
    const clio::run::PoolQuery owner =
        HashBlobToContainer(task->tag_id_, eff_name);
    // CLIO_GEN_LOG=1: where a GENERATIONAL put/get actually goes. The whole
    // question in a decomposed run is whether the writer's stamp and the
    // reader's wait meet on the SAME container; this prints the branch each
    // side took so that stops being an inference.
    // EMPTY IS OFF. docker-compose declares `CLIO_GEN_LOG=${CLIO_GEN_LOG:-}`
    // unconditionally, so the variable is always PRESENT in the container and
    // `getenv != nullptr` would leave this on for every run.
    static const bool gen_log = [] {
      const char *v = getenv("CLIO_GEN_LOG");
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (gen_log && (task->context_.op_flags_ & Context::kGenerational)) {
      fprintf(stderr, "[gen] PUT blob '%s' gen=%llu -> %s (node %u)\n",
              eff_name.c_str(),
              (unsigned long long)task->context_.generation_,
              TargetIsNodeLocal(owner, task->pool_id_) ? "LOCAL" : "REMOTE",
              (unsigned)CLIO_IPC->GetNodeId());
    }
    if (!TargetIsNodeLocal(owner, task->pool_id_)) {
      // Stage the device bytes into a host bounce, then hand the bytes to
      // the owning node through the ordinary put path (score and context --
      // including any compression request -- ride along).
      char *src = CLIO_IPC->ToFullPtr(task->blob_data_)
                      .template Cast<char>().ptr_;
      if (src == nullptr) {
        task->SetReturnCode(22);  // unmappable source
        CLIO_CO_RETURN;
      }
      // Latency report (CLIO_EVLAT) channels 12-14: the bounce copy, the
      // client-side send call, and the await of the owner's reply.
      const unsigned long long ev_p0 = clio::run::CycleNow();
      std::vector<char> bounce(task->size_);
      CLIO_CO_AWAIT(CoDeviceCopy(bounce.data(), src, task->size_));
      const unsigned long long ev_p1 = clio::run::CycleNow();
      clio_evlat_add(12, ev_p1 - ev_p0);
      auto fut = client_.AsyncPutBlob(task->tag_id_, eff_name, task->offset_,
                                      task->size_, bounce.data(),
                                      task->score_, task->context_,
                                      task->flags_, owner);
      const unsigned long long ev_p2 = clio::run::CycleNow();
      clio_evlat_add(13, ev_p2 - ev_p1);
      CLIO_CO_AWAIT(fut);
      clio_evlat_add(14, clio::run::CycleNow() - ev_p2);
      task->SetReturnCode(fut->GetReturnCode());
      // The owner resolved any kCtePutAppend position; hand it back.
      task->offset_ = fut->offset_;
      CLIO_CO_RETURN;
    }
  }
  {
    static const bool put_prof = getenv("CLIO_PUT_PROF") != nullptr;
    const auto pp_t0 = std::chrono::steady_clock::now();
    CLIO_CO_AWAIT(PutBlobImpl(task));
    if (put_prof) {
      fprintf(stderr, "[pput] us=%lld\n",
              (long long)
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - pp_t0).count());
    }
  }
  CLIO_CO_RETURN;
}
clio::run::TaskResume Runtime::GetBlob(clio::run::shared_ptr<GetBlobTask> &task) {
  return GetBlobImpl(task);
}

clio::run::TaskResume Runtime::PodGetBlob(
    clio::run::shared_ptr<PodGetBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->NormalizeBlobName();
  {
    // CLIO_DR_LOG=1: task-identity trace for the stale-page hunt. A repeated
    // (task ptr, id) pair here means one submission was DELIVERED TWICE by
    // the gpu2cpu queue; distinct ids into one destination mean the device
    // double-issued.
    static const bool dr_log = getenv("CLIO_DR_LOG") != nullptr;
    if (dr_log) {
      fprintf(stderr, "[gb] t %p id %u.%u.%u.%u blob %s dst %p\n",
              (void *)task.get(), task->task_id_.pid_, task->task_id_.tid_,
              task->task_id_.major_, task->task_id_.unique_,
              task->blob_name_.c_str(),
              (void *)CLIO_IPC->ToFullPtr(task->blob_data_)
                  .template Cast<char>().ptr_);
    }
  }
  {
    std::string eff_name = task->GetBlobName();
    if (task->gpu_page_idx_ != PodGetBlobTask::kNoPageIdx) {
      eff_name += "_pi" + std::to_string(task->gpu_page_idx_);
    }
    const clio::run::PoolQuery owner =
        HashBlobToContainer(task->tag_id_, eff_name);
    // EMPTY IS OFF. docker-compose declares `CLIO_GEN_LOG=${CLIO_GEN_LOG:-}`
    // unconditionally, so the variable is always PRESENT in the container and
    // `getenv != nullptr` would leave this on for every run.
    static const bool gen_log = [] {
      const char *v = getenv("CLIO_GEN_LOG");
      return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (gen_log && (task->context_.op_flags_ & Context::kGenerational)) {
      fprintf(stderr, "[gen] GET blob '%s' gen=%llu -> %s (node %u)\n",
              eff_name.c_str(),
              (unsigned long long)task->context_.generation_,
              TargetIsNodeLocal(owner, task->pool_id_) ? "LOCAL" : "REMOTE",
              (unsigned)CLIO_IPC->GetNodeId());
    }
    if (!TargetIsNodeLocal(owner, task->pool_id_)) {
      // Fetch the remote-owned bytes into a host bounce through the ordinary
      // hashed get, then serve the device-visible destination locally.
      //
      // task->context_ RIDES ALONG, and dropping it was a silent correctness
      // bug. The last parameter defaults to a fresh Context(), so a get that
      // named a generation lost kGenerational and generation_ the moment it
      // had to cross a node: the wait-for-the-writer gate in GetBlobImpl never
      // ran and the reader was handed whatever the owner had. Local-owner gets
      // waited correctly, remote-owner gets did not -- the kind of split that
      // makes a distributed bug look like a race. The PUT side has always
      // passed it (see PodPutBlob).
      std::vector<char> bounce(task->size_);
      auto fut = client_.AsyncGetBlob(task->tag_id_, eff_name, task->offset_,
                                      task->size_, task->flags_,
                                      bounce.data(), owner, task->context_);
      CLIO_CO_AWAIT(fut);
      task->SetReturnCode(fut->GetReturnCode());
      if (task->GetReturnCode() == 0) {
        char *dst = CLIO_IPC->ToFullPtr(task->blob_data_)
                        .template Cast<char>().ptr_;
        if (dst != nullptr) {
          CLIO_CO_AWAIT(CoDeviceCopy(dst, bounce.data(), task->size_));
        } else {
          task->SetReturnCode(22);  // unmappable destination
        }
      }
      CLIO_CO_RETURN;
    }
  }
  CLIO_CO_AWAIT(GetBlobImpl(task));
  CLIO_CO_RETURN;
}
clio::run::TaskResume Runtime::ReorganizeBlob(
    clio::run::shared_ptr<ReorganizeBlobTask> &task) {
  return ReorganizeBlobImpl(task);
}
clio::run::TaskResume Runtime::PodReorganizeBlob(
    clio::run::shared_ptr<PodReorganizeBlobTask> &task) {
  return ReorganizeBlobImpl(task);
}

// Batched POD paging (gpu_vector flush/fault batching). A block's page cache
// flush is one queue entry per kPodMultiMax pages instead of one per page,
// which is what makes the GPU fault path affordable: the device-side cost is
// dominated by per-task submission, not by the bytes moved.
//
// Each record executes as a NESTED scalar call on this fiber, exactly like
// MultiPutBlob does — so a batched page keeps scalar-identical semantics
// (interposition, replica addressing, scoring) and no code path is duplicated.
// Per-record rc lands in reqs_[i].rc_; the task rc is the first failure so a
// caller that ignores the detail still sees the batch fail.
clio::run::TaskResume Runtime::PodMultiPutBlob(
    clio::run::shared_ptr<PodMultiPutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->NormalizeBlobName();
  auto *ipc_manager = CLIO_CPU_IPC;
  task->num_ok_ = 0;
  int first_rc = 0;
  clio::run::u32 n = task->count_;
  if (n > kPodMultiMax) n = kPodMultiMax;
  // CLIO_PUT_PROF=1: which worker serves each flush batch and how long it
  // takes -- separates "all batches on one worker" from "copies don't
  // overlap" when flush throughput is under investigation.
  static const bool put_prof = getenv("CLIO_PUT_PROF") != nullptr;
  const auto prof_t0 = std::chrono::steady_clock::now();
  // Serial-inline ON PURPOSE, and it was re-litigated with data: dispatching
  // the records issue-all/await-all (mirroring PodMultiGetBlob's large-batch
  // regime) costs each child the blocked-queue resume cadence (~560us) that
  // inline avoids, which measured as a 7x SLOWDOWN for a single-block flush
  // (954 MB/s vs the historical 6.5 GB/s) and no gain at 16 blocks.
  // LOCAL RECORDS INLINE, REMOTE RECORDS IN PARALLEL. Serial-inline was
  // measured right for the all-local flush (dispatch cost a single-block
  // flush 7x), but a DECOMPOSED batch is ~half remote-owned, and each remote
  // record is a full network forward -- serialized, four of them stack
  // ~2 ms each on the critical path of the PEER'S generational stamp-wait.
  // Issue the remote forwards together and they cost max(), not sum().
  clio::run::Future<PodPutBlobTask> rem_futs[kPodMultiMax];
  clio::run::u32 rem_idx[kPodMultiMax];
  clio::run::u32 n_rem = 0;
  for (clio::run::u32 i = 0; i < n; ++i) {
    auto &req = task->reqs_[i];
    const std::string rec_name = task->GetBlobName(i);
    auto sub = ipc_manager->NewTask<PodPutBlobTask>(
        clio::run::CreateTaskId(), task->pool_id_,
        clio::run::PoolQuery::Local(), task->tag_id_, rec_name.c_str(),
        req.offset_, req.size_, req.data_, req.score_, task->context_,
        task->flags_);
    // Level collapse: skip the PodPutBlob wrapper when the record is
    // node-local. Its only other job -- the "_pi" suffix -- lives inside
    // PutBlobImpl already, and each skipped nested-coroutine level is
    // ~100us per record.
    std::string eff_name = sub->GetBlobName();
    if (sub->gpu_page_idx_ != PodPutBlobTask::kNoPageIdx) {
      eff_name += "_pi" + std::to_string(sub->gpu_page_idx_);
    }
    const clio::run::PoolQuery owner =
        HashBlobToContainer(sub->tag_id_, eff_name);
    if (TargetIsNodeLocal(owner, sub->pool_id_)) {
      sub.get()->BeginRunContext();
      CLIO_CO_AWAIT(PutBlobImpl(sub));
      int rc = sub->GetReturnCode();
      req.rc_ = static_cast<clio::run::u32>(rc);
      if (rc == 0) {
        task->num_ok_++;
      } else if (first_rc == 0) {
        first_rc = rc;
      }
    } else {
      rem_idx[n_rem] = i;
      rem_futs[n_rem] = ipc_manager->Send(sub);
      ++n_rem;
    }
  }
  for (clio::run::u32 r = 0; r < n_rem; ++r) {
    CLIO_CO_AWAIT(rem_futs[r]);
    int rc = rem_futs[r]->GetReturnCode();
    task->reqs_[rem_idx[r]].rc_ = static_cast<clio::run::u32>(rc);
    if (rc == 0) {
      task->num_ok_++;
    } else if (first_rc == 0) {
      first_rc = rc;
    }
  }
  if (put_prof) {
    auto *w = CLIO_CUR_WORKER;
    fprintf(stderr, "[mput] worker=%u n=%u us=%lld\n",
            w != nullptr ? w->GetId() : 9999u, n,
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - prof_t0).count());
  }
  task->SetReturnCode(first_rc);
  CLIO_CO_RETURN;
}

clio::run::TaskResume Runtime::PodMultiGetBlob(
    clio::run::shared_ptr<PodMultiGetBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->NormalizeBlobName();
  auto *ipc_manager = CLIO_CPU_IPC;
  {
    // CLIO_DR_LOG=1: per-record trace (stale-page hunt) -- multi gets were
    // invisible to the PodGetBlob trace and are most of a rebuild storm.
    static const bool dr_log = getenv("CLIO_DR_LOG") != nullptr;
    if (dr_log) {
      clio::run::u32 nn = task->count_;
      if (nn > kPodMultiMax) nn = kPodMultiMax;
      for (clio::run::u32 i = 0; i < nn; ++i) {
        fprintf(stderr, "[mg] t %p id %u.%u rec %u blob %s dst %p\n",
                (void *)task.get(), task->task_id_.major_,
                task->task_id_.unique_, i, task->reqs_[i].blob_name_.c_str(),
                (void *)CLIO_IPC->ToFullPtr(task->reqs_[i].data_)
                    .template Cast<char>().ptr_);
      }
    }
  }
  const unsigned long long ev_t0 = clio::run::CycleNow();
  task->num_ok_ = 0;
  int first_rc = 0;
  clio::run::u32 n = task->count_;
  if (n > kPodMultiMax) n = kPodMultiMax;
  // Two regimes, picked by batch size — the tradeoff INVERTED when ReadData
  // grew its direct-read path (clio_direct_read):
  //  - Dispatch (issue-all/await-all): overlaps reads across workers, but
  //    every subtask await pays the blocked-queue resume cadence (~560 µs
  //    measured ON TOP of an 80 µs direct-read child).
  //  - Inline (CLIO_CO_AWAIT(PodGetBlob(sub)) on this fiber): serial, but a
  //    tier-resident record now completes synchronously in ~80 µs with no
  //    dispatch and no resume. For the MoE fault path (2-3 records/batch)
  //    serial-inline beats parallel-dispatch ~4×.
  // Small batches inline; large batches keep the dispatch overlap.
  // CLIO_MULTI_INLINE=0 forces dispatch-always, =1 inline-always.
  {
    clio::run::u32 inline_max = 8;
    {
      static const int env_inline = [] {
        const char *e = getenv("CLIO_MULTI_INLINE");
        return e == nullptr ? -1 : atoi(e);
      }();
      if (env_inline == 0) inline_max = 0;
      if (env_inline == 1) inline_max = kPodMultiMax;
    }
    // A PREFETCH batch's completion latency is off the caller's critical
    // path — dispatch it across workers so a concurrent DEMAND fault (which
    // is latency-critical and served inline) never queues behind it.
    if (task->flags_ & kCtePrefetchHint) inline_max = 0;
    const clio::run::u32 sub_flags = task->flags_ & ~kCtePrefetchHint;
    if (n <= inline_max) {
      const unsigned long long ev_t1 = clio::run::CycleNow();
      for (clio::run::u32 i = 0; i < n; ++i) {
        auto &req = task->reqs_[i];
        auto sub = ipc_manager->NewTask<PodGetBlobTask>(
            clio::run::CreateTaskId(), task->pool_id_,
            clio::run::PoolQuery::Local(), task->tag_id_,
            task->GetBlobName(i).c_str(), req.offset_, req.size_, sub_flags,
            req.data_, task->context_);
        sub.get()->BeginRunContext();
        CLIO_CO_AWAIT(PodGetBlob(sub));
        int rc = sub->GetReturnCode();
        req.rc_ = static_cast<clio::run::u32>(rc);
        if (rc == 0) {
          task->num_ok_++;
        } else if (first_rc == 0) {
          first_rc = rc;
        }
      }
      clio_evlat_add(1, clio::run::CycleNow() - ev_t1);
    } else {
      clio::run::Future<PodGetBlobTask> futs[kPodMultiMax];
      for (clio::run::u32 i = 0; i < n; ++i) {
        auto &req = task->reqs_[i];
        auto sub = ipc_manager->NewTask<PodGetBlobTask>(
            clio::run::CreateTaskId(), task->pool_id_,
            clio::run::PoolQuery::Local(), task->tag_id_,
            task->GetBlobName(i).c_str(), req.offset_, req.size_, sub_flags,
            req.data_, task->context_);
        futs[i] = ipc_manager->Send(sub);
      }
      const unsigned long long ev_t1 = clio::run::CycleNow();
      for (clio::run::u32 i = 0; i < n; ++i) {
        CLIO_CO_AWAIT(futs[i]);
        int rc = futs[i]->GetReturnCode();
        task->reqs_[i].rc_ = static_cast<clio::run::u32>(rc);
        if (rc == 0) {
          task->num_ok_++;
        } else if (first_rc == 0) {
          first_rc = rc;
        }
      }
      clio_evlat_add(1, clio::run::CycleNow() - ev_t1);
    }
  }
  clio_evlat_add(0, clio::run::CycleNow() - ev_t0);
  task->SetReturnCode(first_rc);
  CLIO_CO_RETURN;
}

// Batched rescore. `size_`/`data_` are unused here; only blob_name_ and score_
// carry meaning, which keeps one record type across all three batched ops.
clio::run::TaskResume Runtime::PodMultiScore(
    clio::run::shared_ptr<PodMultiScoreTask> &task) {
  CLIO_TASK_BODY_BEGIN
  auto *ipc_manager = CLIO_CPU_IPC;
  task->num_ok_ = 0;
  int first_rc = 0;
  clio::run::u32 n = task->count_;
  if (n > kPodMultiMax) n = kPodMultiMax;
  // SERIAL-INLINE, AND MEASURED TO BE THE RIGHT CHOICE -- do not "fix" this
  // into the dispatch-then-await shape PodMultiGetBlob uses for large
  // batches. That was tried, on the reasoning that a record here is far
  // heavier than a get (ReorganizeBlobInternal reads the WHOLE blob into a
  // host staging buffer, frees the old placement, re-runs the DPE and writes
  // the blob to its new tier -- ~200 us for a 256 KB page, so 64 of them pin
  // one fiber for ~13 ms). Dispatching them was WORSE on every axis:
  //
  //   Gray-Scott, 2048 MB over three tiers, 61k migrations:
  //     serial   4605 ms, reorg_move avg  215 us, reorg_stall n=0
  //     dispatch 5350 ms, reorg_move avg 1956 us, reorg_stall n=12
  //
  // Bulk tier migration is BANDWIDTH-bound, not latency-bound. Running 64 of
  // them at once does not finish them sooner -- it queues them against each
  // other on the same bdevs, multiplies each one's latency ~9x, and starts
  // colliding with demand reads on the per-blob write token (reorg_stall
  // appeared only in the dispatched run). Serializing is what keeps
  // reorganization behaving like background work: one migration's bandwidth
  // at a time, leaving the rest for the data path.
  for (clio::run::u32 i = 0; i < n; ++i) {
    auto &req = task->reqs_[i];
    auto sub = ipc_manager->NewTask<PodReorganizeBlobTask>(
        clio::run::CreateTaskId(), task->pool_id_,
        clio::run::PoolQuery::Local(), task->tag_id_, task->GetBlobName(i).c_str(),
        req.score_);
    sub.get()->BeginRunContext();
    CLIO_CO_AWAIT(PodReorganizeBlob(sub));
    int rc = sub->GetReturnCode();
    req.rc_ = static_cast<clio::run::u32>(rc);
    if (rc == 0) {
      task->num_ok_++;
    } else if (first_rc == 0) {
      first_rc = rc;
    }
  }
  task->SetReturnCode(first_rc);
  CLIO_CO_RETURN;
}

clio::run::TaskResume Runtime::MultiDelBlob(
    clio::run::shared_ptr<MultiDelBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->num_ok_ = 0;
  task->first_rc_ = 0;
  {
    std::vector<MultiDelKey> keys = DecodeMultiDelKeys(task->keys_);
    if (task->del_flags_ & kDelCacheCopyOnly) {
      // Coherence invalidations touch only this node's cache copies.
      for (const MultiDelKey &k : keys) {
        clio::run::u64 freed = 0;
        clio::run::u32 rrc = 0;
        CLIO_CO_AWAIT(ReclaimCacheReplica(k.tag_id_, k.blob_name_, freed, rrc));
        if (rrc == 0) {
          ++task->num_ok_;
        } else if (task->first_rc_ == 0) {
          task->first_rc_ = static_cast<int>(rrc);
        }
      }
    } else {
      // Split by owner, as the core's own routing names it.
      std::vector<std::pair<TagId, std::string>> local;
      std::vector<std::pair<clio::run::PoolQuery, std::vector<MultiDelKey>>> remote;
      for (MultiDelKey &k : keys) {
        const clio::run::PoolQuery q = HashBlobToContainer(k.tag_id_, k.blob_name_);
        if (TargetIsNodeLocal(q, pool_id_)) {
          local.emplace_back(k.tag_id_, std::move(k.blob_name_));
          continue;
        }
        size_t g = 0;
        for (; g < remote.size(); ++g) {
          const clio::run::PoolQuery &o = remote[g].first;
          if (o.GetRoutingMode() == q.GetRoutingMode() &&
              o.GetHash() == q.GetHash() &&
              o.GetContainerId() == q.GetContainerId()) {
            break;
          }
        }
        if (g == remote.size()) remote.emplace_back(q, std::vector<MultiDelKey>());
        remote[g].second.push_back(std::move(k));
      }
      // Every remote owner's subset at once, while this container deletes
      // its own as one plan.
      std::vector<clio::run::Future<MultiDelBlobTask>> futs;
      for (auto &grp : remote) {
        futs.push_back(client_.AsyncMultiDelBlob(grp.second, grp.first,
                                                 task->del_flags_));
      }
      clio::run::u32 deleted = 0;
      const clio::run::u32 local_n = static_cast<clio::run::u32>(local.size());
      if (!local.empty()) {
        CLIO_CO_AWAIT(DeleteBlobsPlanned(std::move(local), &deleted));
      }
      task->num_ok_ += deleted;
      if (deleted < local_n && task->first_rc_ == 0) task->first_rc_ = 1;
      for (auto &f : futs) {
        CLIO_CO_AWAIT(f);
        task->num_ok_ += f->num_ok_;
        if (task->first_rc_ == 0) {
          task->first_rc_ = f->GetReturnCode() != 0
                                ? static_cast<int>(f->GetReturnCode())
                                : f->first_rc_;
        }
      }
    }
  }
  task->SetReturnCode(static_cast<clio::run::u32>(task->first_rc_));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::MultiDelTag(
    clio::run::shared_ptr<MultiDelTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->num_ok_ = 0;
  task->first_rc_ = 0;
  {
    // Each tag's share on this container, one after another on this fiber:
    // one scheduled task for the whole set.
    std::vector<TagId> tags = DecodeMultiDelTags(task->tags_);
    for (const TagId &tag : tags) {
      bool found = false;
      CLIO_CO_AWAIT(DelTagShare(tag, &found));
      if (found) ++task->num_ok_;
    }
  }
  // A container with no share of a tag is not an error for the set; num_ok_
  // counts the shares dropped.
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DeleteBlobsPlanned(
    std::vector<std::pair<TagId, std::string>> blobs,
    clio::run::u32 *deleted,
    std::vector<std::pair<TagId, std::string>> *kept) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // Lock in one global order, so two plans over the same blobs (or a plan
    // and a DelBlob) can never wait on each other in a cycle.
    std::sort(blobs.begin(), blobs.end(),
              [](const std::pair<TagId, std::string> &a,
                 const std::pair<TagId, std::string> &b) {
                if (a.first.major_ != b.first.major_)
                  return a.first.major_ < b.first.major_;
                if (a.first.minor_ != b.first.minor_)
                  return a.first.minor_ < b.first.minor_;
                return a.second < b.second;
              });
    struct Entry {
      TagId tag_;
      std::string name_;
      std::shared_ptr<BlobInfo> info_;
      clio::run::u64 size_ = 0;
    };
    std::vector<Entry> plan;
    plan.reserve(blobs.size());  // stable addresses: they are the lock tokens
    std::vector<std::unique_ptr<BlobWriteLockGuard>> write_guards;
    std::vector<std::unique_ptr<BlobReaderDrainGuard>> drain_guards;
    PoolBlocks free_plan;
    for (auto &tb : blobs) {
      std::shared_ptr<BlobInfo> info = CheckBlobExists(tb.second, tb.first);
      if (info == nullptr) continue;  // raced away: nothing to free
      plan.push_back(Entry{tb.first, std::move(tb.second), info, 0});
      Entry &e = plan.back();
      const clio::run::u64 tok = reinterpret_cast<clio::run::u64>(&e);
      while (!info->TryLockWrite(tok, "DelTag", GetCurrentTimeNs())) {
        CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      }
      if (CheckBlobExists(e.name_, e.tag_) != info) {
        // #1446: deleted while this waited for its token: nothing to free
        // (freeing its blocks again would double-free them).
        info->UnlockWrite(tok);
        plan.pop_back();
        continue;
      }
      write_guards.push_back(std::make_unique<BlobWriteLockGuard>(info.get(), tok));
      // COPY-ON-WRITE: lazy copies must hold the blob before it is freed. On
      // failure the blob is kept (its snapshot would otherwise be lost).
      if (CowActive()) {
        clio::run::u32 cow_rc = 0;
        CLIO_CO_AWAIT(CowMaterializeBlob(e.tag_, e.name_, &cow_rc));
        if (cow_rc != 0) {
          HLOG(kError, "copy-on-write: keeping blob '{}' (materialise rc={})",
               e.name_, cow_rc);
          if (kept != nullptr) kept->emplace_back(e.tag_, e.name_);
          write_guards.pop_back();
          plan.pop_back();
          continue;
        }
      }
      // Same per-blob steps as DelBlob, up to (not including) the free.
      CLIO_CO_AWAIT(InvalidateCachedCopies(e.tag_, e.name_, *info, ~0ULL));
      e.size_ = info->GetTotalSize();
      info->BeginDrainReaders();
      drain_guards.push_back(std::make_unique<BlobReaderDrainGuard>(info.get()));
      while (info->HasReadPins()) {
        CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      }
      for (size_t r = 0; r < info->replicas_.size(); ++r) {
        auto &rep = info->replicas_[r];
        for (size_t k = 0; k < rep.blocks_.size(); ++k) {
          info->blocks_.push_back(rep.blocks_[k]);
        }
        rep.blocks_.clear();
        rep.total_size_cache_ = 0;
      }
      CollectBlobBlocks(*info, &free_plan);
    }
    // Unpublish and WAL-log every blob BEFORE its blocks go back: the bdev
    // logs a free at once, and a kill between that free and a later delete
    // record replayed the blob onto extents another blob then took (#1513).
    const Entry *kill_hook = nullptr;  // test hook (#1513)
    for (Entry &e : plan) {
      if (kill_hook == nullptr && KillAfterFreeArmed(e.name_) &&
          HasDurableBlock(e.info_->blocks_)) {
        kill_hook = &e;
      }
      FinishBlobDelete(e.tag_, e.name_, *e.info_, e.size_);
    }
    // ONE FreeBlocks per pool for every blob of the plan.
    CLIO_CO_AWAIT(FreeBlocksByPool(free_plan));
    if (kill_hook != nullptr) KillAfterFree(kill_hook->name_);
    for (Entry &e : plan) {
      e.info_->blocks_.clear();
      e.info_->total_size_cache_ = 0;
      e.info_->BumpPlacementGen();
    }
    if (deleted != nullptr) *deleted = static_cast<clio::run::u32>(plan.size());
    // Guards release (drain, then write tokens) as the scope ends.
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::FinishBlobDelete(const TagId &tag_id, const std::string &blob_name,
                               const BlobInfo &blob_info,
                               clio::run::u64 blob_size) {
  // Step 3: Update tag's total_size_ (shadow copies never entered it)
  if (!blob_info.shadow_) {
    std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
    if (tag_info_ptr != nullptr) {
      if (blob_size <= tag_info_ptr->total_size_) {
        tag_info_ptr->total_size_ -= blob_size;
      } else {
        tag_info_ptr->total_size_ = 0;
      }
      // Deleting page-blobs is part of a truncate-down: bump BOTH mtime
      // (content shrank) and ctime (metadata changed).
      auto now = GetCurrentTimeNs();
      tag_info_ptr->last_modified_ = GetWallTimeNs();
      tag_info_ptr->last_changed_ = tag_info_ptr->last_modified_;
    }
  }

  // Step 5: Remove blob from tag_blob_name_to_info_ map
  {
    std::string compound_key = std::to_string(tag_id.major_) + "." +
                               std::to_string(tag_id.minor_) + "." +
                               blob_name;
    tag_blob_name_to_info_.erase(compound_key);
    BlobIndexErase(compound_key);
  }

  auto now = GetCurrentTimeNs();

  // WAL: log blob deletion
  if (!blob_txn_logs_.empty()) {
    clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    TxnDelBlob txn;
    txn.tag_major_ = tag_id.major_;
    txn.tag_minor_ = tag_id.minor_;
    txn.blob_name_ = blob_name;
    blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kDelBlob, txn);
  }
}

clio::run::TaskResume Runtime::DelBlob(clio::run::shared_ptr<DelBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();

    // Validate that blob_name is provided
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    // A coherence invalidation: drop only this node's cache copy; a primary
    // or durable copy held here (e.g. a remote replica) stays.
    if (task->del_flags_ & kDelCacheCopyOnly) {
      clio::run::u64 freed = 0;
      clio::run::u32 rrc = 0;
      CLIO_CO_AWAIT(ReclaimCacheReplica(tag_id, blob_name, freed, rrc));
      task->return_code_ = rrc;
      CLIO_CO_RETURN;
    }

    // Step 1: Check if blob exists
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);

    if (blob_info_ptr == nullptr) {
      task->return_code_ = 1;  // Blob not found
      CLIO_CO_RETURN;
    }

    // Serialize against concurrent writes/truncates to the SAME blob (issue
    // #680 per-blob write token): freeing its blocks under FreeAllBlobBlocks
    // while a PutBlob iterates blocks_ across a co_await is a use-after-free.
    // The local shared_ptr keeps this BlobInfo alive past the map erase below,
    // so releasing the token in the guard destructor stays valid.
    // #680 write-token re-check period; see BlobWriteLockPollUs() (default 10us,
    // env CLIO_WRITE_TOKEN_POLL_US).
    clio::run::u64 lock_tok = reinterpret_cast<clio::run::u64>(task.get());
    while (!blob_info_ptr->TryLockWrite(lock_tok, "DelBlob",
                                        GetCurrentTimeNs())) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    if (CheckBlobExists(blob_name, tag_id) != blob_info_ptr) {
      // #1446: another delete removed it while this waited for the token;
      // freeing its blocks again would double-free them.
      blob_info_ptr->UnlockWrite(lock_tok);
      task->return_code_ = 1;  // Blob not found
      CLIO_CO_RETURN;
    }
    BlobWriteLockGuard blob_write_guard(blob_info_ptr.get(), lock_tok);

    // COPY-ON-WRITE: lazy copies must hold this blob's bytes before it is freed.
    if (CowActive()) {
      clio::run::u32 cow_rc = 0;
      CLIO_CO_AWAIT(CowMaterializeBlob(tag_id, blob_name, &cow_rc));
      if (cow_rc != 0) {
        task->return_code_ = cow_rc;
        CLIO_CO_RETURN;
      }
    }

    // Remote cached copies must not outlive the blob: a page deleted and later
    // re-created would otherwise be served from a copy no one invalidates.
    CLIO_CO_AWAIT(InvalidateCachedCopies(tag_id, blob_name, *blob_info_ptr,
                                         ~0ULL));

    // Step 2: Get blob size before deletion for tag size accounting
    clio::run::u64 blob_size = blob_info_ptr->GetTotalSize();

    // issue #753 (reader half): drain in-flight GetBlob readers before freeing
    // the blocks. A reader's snapshot may still reference these extents
    // mid-ReadData; freeing them under it would let the read return reused
    // bytes with rc=0. The #820 Evict path routes through this handler, so
    // capacity eviction drains readers too.
    blob_info_ptr->BeginDrainReaders();
    BlobReaderDrainGuard reader_drain_guard(blob_info_ptr.get());
    while (blob_info_ptr->HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }

    // Replica blocks (issue #886) die with the blob. Fold them into blocks_
    // so the single FreeAllBlobBlocks below frees every copy — the blob is
    // being destroyed, so mangling its layout is harmless. Done here rather
    // than inside FreeAllBlobBlocks because that helper also serves
    // ClearBlob/ReorganizeBlob, where a full primary replacement must NOT
    // destroy replicas. blob_size above was captured first: replica bytes
    // never entered the tag's total_size_, so they must not leave it either.
    for (size_t rep_i = 0; rep_i < blob_info_ptr->replicas_.size(); ++rep_i) {
      auto &rep = blob_info_ptr->replicas_[rep_i];
      for (size_t blk_i = 0; blk_i < rep.blocks_.size(); ++blk_i) {
        blob_info_ptr->blocks_.push_back(rep.blocks_[blk_i]);
      }
      rep.blocks_.clear();
      rep.total_size_cache_ = 0;
    }

    // Step 2.5: unpublish the blob and log its delete, THEN free its blocks.
    // The bdev records a free at once (its allocator log survives a kill), so
    // the delete record must already be there: logged after, a kill in
    // between replayed the blob onto extents the next allocation took --
    // another file's page read back as this one's (#1513). Killed after the
    // log and before the free, the extents only leak.
    const bool kill_hook = KillAfterFreeArmed(blob_name) &&
                           HasDurableBlock(blob_info_ptr->blocks_);
    FinishBlobDelete(tag_id, blob_name, *blob_info_ptr, blob_size);
    clio::run::u32 free_result = 0;
    CLIO_CO_AWAIT(FreeAllBlobBlocks(*blob_info_ptr, free_result));
    if (free_result != 0) {
      HLOG(kWarning,
           "Failed to free some blocks for blob={}; the blob is deleted",
           blob_name);
    }
    if (kill_hook) KillAfterFree(blob_name);

    // Success
    task->return_code_ = 0;
    HLOG(kDebug, "DelBlob successful: name={}, blob_size={}", blob_name,
         blob_size);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReclaimCacheReplica(const TagId &tag_id,
                                                   const std::string &blob_name,
                                                   clio::run::u64 &freed_bytes,
                                                   clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  freed_bytes = 0;
  std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
  if (blob_info_ptr == nullptr) {
    rc = 1;
    CLIO_CO_RETURN;
  }
  {
    // Same write-token + reader-drain discipline as every extent-freeing
    // mutator (#753): a pinned reader's snapshot may reference the blocks.
    clio::run::u64 lock_tok = reinterpret_cast<clio::run::u64>(&freed_bytes);
    while (!blob_info_ptr->TryLockWrite(lock_tok, "ReclaimCacheReplica",
                                        GetCurrentTimeNs())) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    if (CheckBlobExists(blob_name, tag_id) != blob_info_ptr) {
      // #1446: the blob was deleted while this waited for its token.
      blob_info_ptr->UnlockWrite(lock_tok);
      rc = 1;
      CLIO_CO_RETURN;
    }
    BlobWriteLockGuard guard(blob_info_ptr.get(), lock_tok);
    int idx = blob_info_ptr->CacheReplicaIndex(/*create=*/false);
    Replica *rep =
        idx > 0 ? blob_info_ptr->GetReplica(idx, /*create=*/false) : nullptr;
    if (rep == nullptr || rep->blocks_.empty()) {
      CLIO_CO_RETURN;  // nothing to reclaim
    }
    blob_info_ptr->BeginDrainReaders();
    BlobReaderDrainGuard drain_guard(blob_info_ptr.get());
    while (blob_info_ptr->HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    for (const auto &blk : rep->blocks_) {
      freed_bytes += blk.capacity_;
    }
    // Lend the replica's blocks to a staging BlobInfo so FreeAllBlobBlocks
    // (which frees blocks_) can do the work — the WriteReplicaData pattern.
    BlobInfo staging;
    staging.blocks_ = std::move(rep->blocks_);
    rep->blocks_.clear();
    rep->total_size_cache_ = 0;
    clio::run::u32 free_rc = 0;
    CLIO_CO_AWAIT(FreeAllBlobBlocks(staging, free_rc));
    if (free_rc != 0) {
      rc = 10 + free_rc;
    }
    // WAL: full-replacement empty layout for the reclaimed cache copy.
    if (!blob_txn_logs_.empty()) {
      clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      Replica *rep2 = blob_info_ptr->GetReplica(idx, /*create=*/false);
      TxnExtendReplica txn;
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      txn.blob_name_ = blob_name;
      txn.replica_ = static_cast<clio::run::u32>(idx);
      txn.replica_name_ = rep2->name_.str();
      txn.score_ = rep2->score_;
      txn.flags_ = rep2->flags_;
      txn.transform_flags_ = rep2->transform_flags_;
      txn.min_score_ = rep2->min_score_;
      blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendReplica,
                                                       txn);
    }
    blob_info_ptr->BumpPlacementGen();  // invalidate in-flight replica views
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Evict(clio::run::shared_ptr<EvictTask> &task) {
  CLIO_TASK_BODY_BEGIN
  const float min_tier_score = task->min_tier_score_;
  const clio::run::u64 target_bytes = task->bytes_;
  // Only blobs marked expendable may be taken. See kCtePutDroppable.
  const bool droppable_only = (task->droppable_only_ != 0);
  task->bytes_evicted_ = 0;
  task->blobs_evicted_ = 0;

  // 1. Which registered targets qualify as "the tier to evict from"? Any target
  //    whose score is at least min_tier_score. Snapshot their PoolIds under the
  //    target read lock (tiny list — a linear membership test below is cheaper
  //    than hashing PoolId).
  std::vector<clio::run::PoolId> qualifying_targets;
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    registered_targets_.for_each(
        [&](const clio::run::PoolId &pool_id, const TargetInfo &info) {
          if (info.target_score_ >= min_tier_score) {
            qualifying_targets.push_back(pool_id);
          }
        });
  }
  if (qualifying_targets.empty() || target_bytes == 0) {
    CLIO_CO_RETURN;  // nothing to evict from / no budget
  }
  auto on_qualifying_target = [&](const clio::run::PoolId &pid) {
    for (const auto &t : qualifying_targets) {
      if (t == pid) return true;
    }
    return false;
  };

  // 1.5 Cache-replica reclaim FIRST (issue #886 cache chimod): droppable
  //     uncompressed cache copies on the pressured tier are the cheapest
  //     bytes to give back — they can always be refilled from the
  //     authoritative chain. Reclaim lowest-score copies until the budget
  //     is met before touching whole blobs.
  {
    struct CacheCandidate {
      float score;
      TagId tag_id;
      std::string blob_name;
    };
    std::vector<CacheCandidate> cache_candidates;
    tag_blob_name_to_info_.for_each(
        [&](const std::string &composite_key,
            const std::shared_ptr<BlobInfo> &blob_info_sp) {
          // Never evict a blob under an active write. Reclaiming one takes
          // its write token, and a caller awaiting this eviction may be the
          // holder -- which would spin forever, since the token cannot be
          // released until the eviction returns.
          if (blob_info_sp->IsWriteLocked()) {
            return;
          }
          const BlobInfo &blob_info = *blob_info_sp;
          // Reclaiming a cache replica is correctness-free -- it is a second
          // copy the authoritative chain can refill -- but under
          // droppable_only it is still limited to blobs whose writer
          // volunteered them, so a write cannot drain another subsystem's
          // cache to make room for itself.
          if (droppable_only && blob_info.droppable_ == 0) {
            return;
          }
          for (size_t ri = 0; ri < blob_info.replicas_.size(); ++ri) {
            const Replica &rep = blob_info.replicas_[ri];
            if (!(rep.flags_ & REPLICA_CACHE) || rep.blocks_.empty()) {
              continue;
            }
            bool on_tier = false;
            for (const auto &block : rep.blocks_) {
              if (on_qualifying_target(block.bdev_client_.pool_id_)) {
                on_tier = true;
                break;
              }
            }
            if (!on_tier) {
              continue;
            }
            const size_t s1 = composite_key.find('.');
            const size_t s2 = s1 == std::string::npos
                                  ? std::string::npos
                                  : composite_key.find('.', s1 + 1);
            if (s2 == std::string::npos) {
              continue;
            }
            TagId btid(static_cast<clio::run::u32>(
                           std::stoul(composite_key.substr(0, s1))),
                       static_cast<clio::run::u32>(std::stoul(
                           composite_key.substr(s1 + 1, s2 - s1 - 1))));
            cache_candidates.push_back(CacheCandidate{
                rep.score_, btid, composite_key.substr(s2 + 1)});
            break;  // one cache replica per blob by construction
          }
        },
        ctp::priv::ForEachLock::kShared);
    std::sort(cache_candidates.begin(), cache_candidates.end(),
              [](const CacheCandidate &a, const CacheCandidate &b) {
                return a.score < b.score;
              });
    for (const auto &c : cache_candidates) {
      if (task->bytes_evicted_ >= target_bytes) {
        break;
      }
      clio::run::u64 freed = 0;
      clio::run::u32 rrc = 0;
      CLIO_CO_AWAIT(ReclaimCacheReplica(c.tag_id, c.blob_name, freed, rrc));
      if (rrc == 0 && freed > 0) {
        task->bytes_evicted_ += freed;
        task->blobs_evicted_ += 1;  // counts reclaimed copies too
      }
    }
    if (task->bytes_evicted_ >= target_bytes) {
      HLOG(kDebug, "Evict: budget met by cache-replica reclaim ({} bytes)",
           task->bytes_evicted_);
      CLIO_CO_RETURN;
    }
  }

  // 2. Rank this shard's blobs that occupy a qualifying tier by their own score
  //    (ascending) so the cheapest-to-lose data is evicted first. evict_bytes is
  //    the PHYSICAL footprint (capacity_) this blob holds on qualifying targets,
  //    which is what gets returned to the tier's remaining_space_.
  struct Candidate {
    float score;
    clio::run::u64 evict_bytes;
    TagId tag_id;
    std::string blob_name;
  };
  std::vector<Candidate> candidates;
  tag_blob_name_to_info_.for_each(
      [&](const std::string &composite_key,
          const std::shared_ptr<BlobInfo> &blob_info_sp) {
        // See the write-lock note in the cache-replica loop above.
        if (blob_info_sp->IsWriteLocked()) {
          return;
        }
        const BlobInfo &blob_info = *blob_info_sp;
        // A whole-blob eviction destroys the only copy, so under
        // droppable_only it is limited to blobs marked expendable.
        if (droppable_only && blob_info.droppable_ == 0) {
          return;
        }
        clio::run::u64 evict_bytes = 0;
        for (const auto &block : blob_info.blocks_) {
          if (on_qualifying_target(block.bdev_client_.pool_id_)) {
            evict_bytes += block.capacity_;
          }
        }
        if (evict_bytes == 0) {
          return;
        }
        const size_t first_sep = composite_key.find('.');
        const size_t second_sep =
            (first_sep == std::string::npos)
                ? std::string::npos
                : composite_key.find('.', first_sep + 1);
        if (first_sep == std::string::npos ||
            second_sep == std::string::npos) {
          return;
        }
        TagId blob_tag_id(
            static_cast<clio::run::u32>(
                std::stoul(composite_key.substr(0, first_sep))),
            static_cast<clio::run::u32>(std::stoul(composite_key.substr(
                first_sep + 1, second_sep - first_sep - 1))));
        candidates.push_back(Candidate{blob_info.score_, evict_bytes,
                                       blob_tag_id,
                                       composite_key.substr(second_sep + 1)});
      },
      ctp::priv::ForEachLock::kShared);

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) {
              return a.score < b.score;
            });

  // 3. Evict lowest-score-first until the byte budget is met. Reuse the DelBlob
  //    each of these blobs hashes to THIS container, so AsyncDelBlob routes back
  //    here. Await serially so bytes_evicted_ reflects only confirmed frees and
  //    we can stop as soon as the budget is satisfied.
  for (const auto &c : candidates) {
    if (task->bytes_evicted_ >= target_bytes) {
      break;
    }
    auto del = client_.AsyncDelBlob(c.tag_id, c.blob_name);
    CLIO_CO_AWAIT(del);
    if (del->return_code_ == 0) {
      task->bytes_evicted_ += c.evict_bytes;
      task->blobs_evicted_ += 1;
    } else {
      HLOG(kWarning, "Evict: DelBlob failed for {}, skipping", c.blob_name);
    }
  }

  HLOG(kDebug,
       "Evict: min_tier_score={} budget={} -> evicted {} bytes across {} blobs",
       min_tier_score, target_bytes, task->bytes_evicted_,
       task->blobs_evicted_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}



clio::run::TaskResume Runtime::MultiPutBlob(
    clio::run::shared_ptr<MultiPutBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Batched multi-blob put (issue #862): execute each put as a NESTED PutBlob
  // call on this fiber. One scheduled task, one completion, one staging
  // buffer — the per-put task machinery is amortized across the batch.
  task->num_ok_ = 0;
  task->first_rc_ = 0;
  auto *ipc_manager = CLIO_CPU_IPC;
  // Shared batch decode (blob_batch.h) — the one wire-format authority for
  // MultiPutBlob, used identically by the interposing chimods.
  MultiPutBatchView batch;
  if (!MultiPutBatchView::Attach(*task, &batch)) {
    task->SetReturnCode(batch.descs_.empty() ? 0 : 1);
    CLIO_CO_RETURN;
  }
  // A flush batch can hold thousands of records; running them all without
  // yielding held one worker for seconds, and every task queued behind it
  // (file creates, reads) waited that long. Yield between runs once this
  // task has worked kBatchYieldNs since it last yielded.
  constexpr clio::run::u64 kBatchYieldNs = 2000000;  // 2 ms
  clio::run::u64 since_yield_ns = GetCurrentTimeNs();
  for (size_t bi = 0; bi < batch.size();) {
    if (GetCurrentTimeNs() - since_yield_ns >= kBatchYieldNs) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      since_yield_ns = GetCurrentTimeNs();
    }
    // RUN of consecutive records for one (tag, blob), shipped as ONE nested
    // VECTORED put (issue #820): one write-token acquire, one blob sizing,
    // one metadata mutation for the whole run instead of one each, with
    // segments applied in list order — the same last-writer-wins the scalar
    // sequence gave. Same-key streams and sieve sweeps (#1007) produce
    // exactly these runs; distinct-key batches degrade to runs of one and
    // keep the scalar sub-put unchanged. A run also shares ONE placement
    // score (the nested put carries a single score), so a score change ends
    // it; records default to -1, which leaves the runs as they always were.
    size_t re = bi + 1;
    while (re < batch.size() &&
           batch.descs_[re].tag_id_ == batch.descs_[bi].tag_id_ &&
           batch.descs_[re].blob_name_ == batch.descs_[bi].blob_name_ &&
           batch.descs_[re].score_ == batch.descs_[bi].score_) {
      ++re;
    }
    // Collect the run's valid records. Null-allocator ShmPtr = absolute
    // in-process address of the slice; the put's bdev write reads it
    // directly (same contract as the private put's co-located zero-copy
    // path).
    std::vector<size_t> valid;
    valid.reserve(re - bi);
    for (size_t i = bi; i < re; ++i) {
      if (batch.RecordValid(i)) {
        valid.push_back(i);
      } else if (task->first_rc_ == 0) {
        task->first_rc_ = 2;  // malformed batch entry
      }
    }
    if (valid.empty()) {
      bi = re;
      continue;
    }
    const auto &d0 = batch.descs_[valid.front()];
    // The batch context applies to every record's nested put (replica
    // addressing, transform flags, persistence, score floors) — batches have
    // scalar-equivalent semantics, they are not context-less writes.
    clio::run::shared_ptr<PutBlobTask> sub;
    if (valid.size() == 1) {
      sub = ipc_manager->NewTask<PutBlobTask>(
          clio::run::CreateTaskId(), task->pool_id_,
          clio::run::PoolQuery::Local(), d0.tag_id_, d0.blob_name_,
          d0.offset_, d0.size_, batch.RecordSlice(valid.front()),
          d0.score_, task->context_, d0.flags_);
    } else {
      sub = ipc_manager->NewTask<PutBlobTask>(
          clio::run::CreateTaskId(), task->pool_id_,
          clio::run::PoolQuery::Local(), d0.tag_id_, d0.blob_name_,
          static_cast<clio::run::u64>(0), static_cast<clio::run::u64>(0),
          ctp::ipc::ShmPtr<>::GetNull(), d0.score_, task->context_,
          d0.flags_);
      auto *t = sub.get();
      for (size_t i : valid) {
        const auto &d = batch.descs_[i];
        t->segments_.push_back(
            BlobSegment(d.offset_, d.size_, batch.RecordSlice(i)));
      }
    }
    sub.get()->BeginRunContext();
    // EVERY RUN GOES TO ITS OWN BLOB'S OWNER.
    //
    // The TASK is routed by `route_blob_` -- the FIRST put only -- and the
    // handler then ran every record through PutBlobImpl locally. So a batch
    // whose blobs hash to different containers wrote all of them to whichever
    // container the first blob happened to own, silently: the records landed
    // in the wrong place, and a later get (routed by ITS blob's hash, to the
    // right owner) found nothing there. Single-container pools never saw it,
    // because there is only one place a blob can be.
    //
    // A batch is not required to be owner-homogeneous, so the split belongs
    // here rather than in a precondition on the caller. Local runs keep the
    // nested fast path; remote runs ship through the ordinary hashed put, the
    // same way PodPutBlob forwards a device-originated record.
    const clio::run::PoolQuery owner =
        HashBlobToContainer(d0.tag_id_, d0.blob_name_);
    int rc = 0;
    if (TargetIsNodeLocal(owner, task->pool_id_)) {
      CLIO_CO_AWAIT(PutBlob(sub));
      rc = sub->GetReturnCode();
    } else {
      for (size_t i : valid) {
        const auto &d = batch.descs_[i];
        char *src = CLIO_IPC->ToFullPtr(batch.RecordSlice(i))
                        .template Cast<char>().ptr_;
        if (src == nullptr) {
          rc = 22;  // unmappable source slice
          break;
        }
        auto fut = client_.AsyncPutBlob(d.tag_id_, d.blob_name_, d.offset_,
                                        d.size_, src, d.score_,
                                        task->context_, /*flags=*/0, owner);
        CLIO_CO_AWAIT(fut);
        rc = fut->GetReturnCode();
        // The owner died with this put in flight: re-resolve the owner
        // (failover now names its successor) and write again -- idempotent.
        for (int attempt = 0; attempt < kForwardRetries && IsNodeLostRc(rc);
             ++attempt) {
          HLOG(kWarning, "MultiPutBlob: owner of {}.{}/{} was lost with the "
               "put in flight; resending (attempt {})", d.tag_id_.major_,
               d.tag_id_.minor_, d.blob_name_, attempt + 1);
          CLIO_CO_AWAIT(clio::run::yield(kForwardRetryUs));
          fut = client_.AsyncPutBlob(
              d.tag_id_, d.blob_name_, d.offset_, d.size_, src,
              d.score_, task->context_, /*flags=*/0,
              HashBlobToContainer(d.tag_id_, d.blob_name_));
          CLIO_CO_AWAIT(fut);
          rc = fut->GetReturnCode();
        }
        if (rc != 0) break;
      }
    }
    if (rc == 0) {
      task->num_ok_ += static_cast<clio::run::u32>(valid.size());
    } else if (task->first_rc_ == 0) {
      task->first_rc_ = rc;
    }
    bi = re;
  }
  task->SetReturnCode(task->first_rc_ == 0 ? 0 : task->first_rc_);
  CLIO_CO_RETURN;
}

clio::run::TaskResume Runtime::TruncateBlob(clio::run::shared_ptr<TruncateBlobTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();
    clio::run::u64 new_size = task->new_size_;
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
    if (blob_info_ptr == nullptr) {
      // A missing blob is already "empty" — no data to truncate. But a truncate
      // is still a modification of the tag (the filesystem adapter also uses a
      // truncate of a not-yet-materialized page to stamp timestamps on a
      // truncate-up, which reserves no storage), so bump mtime/ctime.
      std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
      if (tag_info_ptr != nullptr) {
        auto now = GetWallTimeNs();
        // The ctime-only sentinel (link(2): the FILE's ctime changes because
        // nlink changed, but its mtime must NOT — generic/236 checks both).
        if (blob_name != "__clio_ts_ctime__") {
          tag_info_ptr->last_modified_ = now;
        }
        tag_info_ptr->last_changed_ = now;
      }
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    // Serialize against concurrent PutBlob/Truncate for the SAME blob (the
    // per-blob write token from PutBlobImpl, issue #680 / generic/074): a
    // truncate and a write racing on blocks_ across the ResizeBlob co_await
    // corrupt the block layout. Busy-poll the token (lost-wakeup-proof — see
    // PutBlobImpl); the guard releases it on every exit path.
    // #680 write-token re-check period; see BlobWriteLockPollUs() (default 10us,
    // env CLIO_WRITE_TOKEN_POLL_US).
    clio::run::u64 lock_tok = reinterpret_cast<clio::run::u64>(task.get());
    while (!blob_info_ptr->TryLockWrite(lock_tok, "TruncateBlob",
                                        GetCurrentTimeNs())) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    if (CheckBlobExists(blob_name, tag_id) != blob_info_ptr) {
      // #1446: deleted while this waited for its token: nothing is left to
      // truncate (a missing blob is empty).
      blob_info_ptr->UnlockWrite(lock_tok);
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    BlobWriteLockGuard blob_write_guard(blob_info_ptr.get(), lock_tok);

    // Read sizes UNDER the token — a prior holder we waited on may have resized
    // the blob while we were parked, so these must not be hoisted above acquire.
    clio::run::u64 old_size = blob_info_ptr->GetTotalSize();
    float blob_score = blob_info_ptr->score_;

    // COPY-ON-WRITE: a shrink destroys the bytes past new_size; copies first.
    if (CowActive() && new_size < old_size) {
      clio::run::u32 cow_rc = 0;
      CLIO_CO_AWAIT(CowMaterializeBlob(tag_id, blob_name, &cow_rc));
      if (cow_rc != 0) {
        task->return_code_ = cow_rc;
        CLIO_CO_RETURN;
      }
    }

    // Shared resize helper (also used by PutBlob's replace path). The shrink
    // path drains in-flight readers itself before freeing dropped extents
    // (issue #753, reader half) — see ResizeBlob.
    clio::run::u32 resize_result = 0;
    const BlobWalKey wal_key{tag_id, &blob_name};
    CLIO_CO_AWAIT(ResizeBlob(*blob_info_ptr, new_size, blob_score,
                        resize_result, 0, nullptr, &wal_key));
    if (resize_result != 0) {
      task->return_code_ = 10 + resize_result;
      CLIO_CO_RETURN;
    }
    clio::run::u64 final_size = blob_info_ptr->GetTotalSize();
    // Replicas shrink with the primary, and no node may keep serving the old
    // bytes from a cached copy.
    {
      blob_info_ptr->BeginDrainReaders();
      BlobReaderDrainGuard reader_drain_guard(blob_info_ptr.get());
      while (blob_info_ptr->HasReadPins()) {
        CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
      }
      for (size_t ri = 0; ri < blob_info_ptr->replicas_.size(); ++ri) {
        CLIO_CO_AWAIT(ShrinkReplica(tag_id, blob_name, *blob_info_ptr, ri,
                                    new_size));
      }
    }
    CLIO_CO_AWAIT(InvalidateCachedCopies(tag_id, blob_name, *blob_info_ptr,
                                         ~0ULL));

    // Update the tag's total_size_ by the delta (not for shadow copies).
    if (!blob_info_ptr->shadow_) {
      std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
      if (tag_info_ptr != nullptr) {
        if (final_size >= old_size) {
          tag_info_ptr->total_size_ += (final_size - old_size);
        } else {
          clio::run::u64 d = old_size - final_size;
          tag_info_ptr->total_size_ =
              (d <= tag_info_ptr->total_size_) ? tag_info_ptr->total_size_ - d
                                               : 0;
        }
        // Truncate changes file content and size, so POSIX bumps BOTH mtime
        // (last_modified_) and ctime (last_changed_).
        auto now = GetCurrentTimeNs();
        tag_info_ptr->last_modified_ = GetWallTimeNs();
        tag_info_ptr->last_changed_ = tag_info_ptr->last_modified_;
      }
    }

    // WAL: record the resized block list (full-replacement semantics), so a
    // restart replays the truncated blob -- also when nothing is left: a
    // truncate to 0 that was not logged came back at full length.
    if (!blob_txn_logs_.empty()) {
      clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      TxnExtendBlob txn;
      txn.wall_ns_ = GetWallTimeNs();  // a truncate changed the content (#796)
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      txn.blob_name_ = blob_name;
      for (const auto &blk : blob_info_ptr->blocks_) {
        TxnExtendBlobBlock tb;
        tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
        tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
        tb.target_query_ = blk.target_query_;
        tb.target_offset_ = blk.target_offset_;
        tb.size_ = blk.size_;
        txn.new_blocks_.push_back(tb);
      }
      blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendBlob,
                                                       txn);
    }

    blob_info_ptr->last_modified_ = GetCurrentTimeNs();
    task->return_code_ = 0;
  } catch (const std::exception &e) {
    HLOG(kError, "TruncateBlob failed: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::LogTagIdentity(const TagId &tag_id, const TagInfo &info) {
  if (tag_txn_logs_.empty()) return;
  TxnSetTagIdentity txn;
  txn.tag_major_ = tag_id.major_;
  txn.tag_minor_ = tag_id.minor_;
  txn.canonical_name_ = info.tag_name_.str();
  txn.aliases_.reserve(info.aliases_.size());
  for (size_t i = 0; i < info.aliases_.size(); ++i) {
    txn.aliases_.push_back(info.aliases_[i].str());
  }
  clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
  tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kSetTagIdentity, txn);
}

clio::run::TaskResume Runtime::RenameTag(clio::run::shared_ptr<RenameTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const std::string old_name = task->old_name_.str();
    const std::string new_name = task->new_name_.str();
    if (old_name.empty() || new_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
    if (old_name == new_name) {
      task->return_code_ = 0;
      CLIO_CO_RETURN;
    }
    // The tag keeps its TagId, so its blobs (keyed by TagId) are untouched.
    std::vector<TagNameOpRec> ops(1);
    ops[0].op_ = TagNameOp::kRename;
    ops[0].tag_ = task->tag_id_;
    ops[0].name_ = old_name;
    ops[0].name2_ = new_name;
    std::vector<TagNameOpRec> res;
    CLIO_CO_AWAIT(RunNameOps(std::move(ops), &res));
    const bool ok = res[0].op_ == static_cast<TagNameOp>(kTnOk);
    if (ok) task->tag_id_ = res[0].tag_;
    task->return_code_ = ok ? 0 : 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetOrCreateTagAlias(
    clio::run::shared_ptr<GetOrCreateTagAliasTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const std::string alias_name = task->alias_name_.str();
    if (alias_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
    // A tag-level hard link: the alias shares the target's id and so all of
    // its blobs. The target may be given by id or by one of its names.
    std::vector<TagNameOpRec> ops(1);
    ops[0].op_ = TagNameOp::kAddName;
    ops[0].tag_ = task->tag_id_;
    ops[0].flags_ = kTnMustExist;
    ops[0].name_ = alias_name;
    ops[0].name2_ = task->existing_name_.str();
    std::vector<TagNameOpRec> res;
    CLIO_CO_AWAIT(RunNameOps(std::move(ops), &res));
    const clio::run::u32 rc = static_cast<clio::run::u32>(res[0].op_);
    // GetOrCreate: an alias already bound reports the tag it names.
    task->found_ = rc == kTnMissing ? 0 : 1;
    task->tag_id_ = rc == kTnMissing ? TagId::GetNull() : res[0].tag_;
    task->return_code_ = 0;  // found_ conveys "target missing"; not an error
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {

/** Split a '\0'-joined name list (a kHomeNames / kTnDeleted result). */
std::vector<std::string> SplitNameList(const std::string &joined) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < joined.size()) {
    size_t j = joined.find('\0', i);
    if (j == std::string::npos) j = joined.size();
    out.push_back(joined.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

/** Every name of a tag, canonical first. */
std::vector<std::string> NamesOf(const TagInfo &t) {
  std::vector<std::string> out;
  if (!t.tag_name_.empty()) out.push_back(t.tag_name_.str());
  for (size_t i = 0; i < t.aliases_.size(); ++i) {
    out.push_back(t.aliases_[i].str());
  }
  return out;
}

/** Join names with '\0' (the result encoding of a name list). */
std::string JoinNameList(const std::vector<std::string> &names) {
  std::string out;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i != 0) out.push_back('\0');
    out += names[i];
  }
  return out;
}

/**
 * One step record.
 * @param op the step
 * @param tag the tag it names
 * @param name the name
 * @param flags kTn* step flags
 * @param name2 the new name (kHomeRename)
 * @param ver the name version the step carries (kNameVerNone: unversioned)
 * @return the record
 */
TagNameOpRec NameStep(TagNameOp op, const TagId &tag, const std::string &name,
                      clio::run::u64 flags = 0,
                      const std::string &name2 = std::string(),
                      clio::run::u64 ver = kNameVerNone) {
  TagNameOpRec r;
  r.op_ = op;
  r.tag_ = tag;
  r.flags_ = flags;
  r.ver_ = ver;
  r.name_ = name;
  r.name2_ = name2;
  return r;
}

/** True for a step result of `rc`. */
bool StepIs(const TagNameOpRec &r, clio::run::u32 rc) {
  return static_cast<clio::run::u32>(r.op_) == rc;
}

}  // namespace

clio::run::TaskResume Runtime::DelTag(clio::run::shared_ptr<DelTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    TagId tag_id = task->tag_id_;
    const std::string tag_name = task->tag_name_.str();
    std::vector<TagNameOpRec> res;
    if (tag_id.IsNull()) {
      if (tag_name.empty()) {
        task->return_code_ = 1;
        CLIO_CO_RETURN;
      }
      std::vector<TagNameOpRec> look{
          NameStep(TagNameOp::kLookup, TagId::GetNull(), tag_name)};
      CLIO_CO_AWAIT(SendNameSteps(std::move(look), &res));
      if (!StepIs(res[0], kTnOk)) {
        task->return_code_ = 1;  // no such name
        CLIO_CO_RETURN;
      }
      tag_id = res[0].tag_;
      task->tag_id_ = tag_id;
    }
    // The tag's home decides: a name that is not the tag's last (an alias,
    // or with POSIX unlink any name while another is left) is only unbound;
    // otherwise the tag goes, with every name it has.
    std::vector<TagNameOpRec> home{
        tag_name.empty()
            ? NameStep(TagNameOp::kHomeDrop, tag_id, std::string())
            : NameStep(TagNameOp::kHomeUnlink, tag_id, tag_name,
                       task->posix_unlink_ != 0 ? kTnPosix : 0)};
    res.clear();
    CLIO_CO_AWAIT(SendNameSteps(std::move(home), &res));
    const bool deleted = StepIs(res[0], kTnDeleted);
    std::vector<std::string> names =
        deleted ? SplitNameList(res[0].name_)
                : std::vector<std::string>{tag_name};
    std::vector<TagNameOpRec> unbind;
    for (const std::string &n : names) {
      if (!n.empty()) unbind.push_back(NameStep(TagNameOp::kUnbind, tag_id, n));
    }
    if (!unbind.empty()) {
      res.clear();
      CLIO_CO_AWAIT(SendNameSteps(std::move(unbind), &res));
    }
    clio::run::u32 shares = 0;
    if (deleted) {
      // A tag's blobs hash to every container: each drops its own share.
      auto f = client_.AsyncMultiDelTag({tag_id},
                                        clio::run::PoolQuery::Broadcast());
      CLIO_CO_AWAIT(f);
      shares = f->num_ok_;
    }
    // By id, a tag nobody knew is "not found"; by name the name existed.
    task->return_code_ =
        (tag_name.empty() && names.empty() && shares == 0) ? 1 : 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::DelTagShare(TagId tag_id, bool *found) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // Every blob this container holds under the tag, from the per-tag index,
    // deleted as ONE plan (lock + invalidate each, one FreeBlocks per pool):
    // its own blobs and the shadow copies it keeps for other containers.
    std::vector<std::pair<TagId, std::string>> blobs;
    for (auto &name : BlobIndexNames(tag_id)) {
      blobs.emplace_back(tag_id, std::move(name));
    }
    std::shared_ptr<TagInfo> info = tag_id_to_info_.get(tag_id);
    *found = info != nullptr || !blobs.empty() || HasTagXattrs(tag_id);
    const clio::run::u64 total_size = info != nullptr ? info->total_size_ : 0;
    std::vector<std::pair<TagId, std::string>> kept;
    CLIO_CO_AWAIT(DeleteBlobsPlanned(blobs, nullptr, &kept));
    // A blob KEPT because its lazy copies could not take their snapshot is
    // still allocated and readable: its index entries must stay, or its blocks
    // leak and the copy's snapshot is lost with them.
    std::unordered_set<std::string> kept_keys;
    for (const auto &tb : kept) {
      kept_keys.insert(std::to_string(tb.first.major_) + "." +
                       std::to_string(tb.first.minor_) + "." + tb.second);
    }
    for (const auto &tb : blobs) {
      const std::string key = std::to_string(tb.first.major_) + "." +
                              std::to_string(tb.first.minor_) + "." + tb.second;
      if (kept_keys.count(key) != 0) continue;
      tag_blob_name_to_info_.erase(key);
      BlobIndexErase(key);
    }
    if (!kept.empty()) {
      // The tag is partly alive: keep its TagInfo, xattrs and links so the
      // kept blobs stay addressable and their copies stay registered.
      HLOG(kError, "DelTag: {} blob(s) kept, lazy copy snapshot not taken",
           kept.size());
    } else {
      tag_id_to_info_.erase(tag_id);
      if (CowActive()) CowForgetTag(tag_id);
      EraseTagXattrs(tag_id);
    }
    if (*found && !tag_txn_logs_.empty()) {
      TxnDelTag txn;  // names are unbound by their own records
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kDelTag, txn);
    }
    if (*found) {
      auto now = GetCurrentTimeNs();
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ---------------------------------------------------------------------------
// Copy-on-write for lazy checkpoints (vector.Copy with sync=false).
//
// A lazy copy holds no bytes until something touches it. Without this block
// the copy would materialise from the source AT THE MOMENT of the first access,
// so a source overwritten in between would leak its later bytes into the
// snapshot. The fix: every owner-side mutation of a source blob (put, delete,
// shrinking truncate) first makes each registered copy hold the blob's
// pre-write bytes. The materialisation runs under the blob's write token, so
// two writers to one blob materialise once and the second sees the copy holds
// it. A copy that already holds the blob is never touched.
// ---------------------------------------------------------------------------

std::vector<CowCopyLink> Runtime::CowCopiesOf(const TagId &source) {
  std::shared_ptr<const std::vector<CowCopyLink>> list = cow_links_.get(source);
  if (list == nullptr) return {};
  return *list;
}

void Runtime::CowAddLink(const TagId &source, const CowCopyLink &link) {
  std::lock_guard<std::mutex> guard(cow_mutex_);
  std::vector<CowCopyLink> next;
  bool replaced = false;
  std::shared_ptr<const std::vector<CowCopyLink>> cur = cow_links_.get(source);
  if (cur != nullptr) {
    for (const CowCopyLink &existing : *cur) {
      if (existing.copy_tag_ == link.copy_tag_) {
        next.push_back(link);  // re-registration replaces, it does not add
        replaced = true;
      } else {
        next.push_back(existing);
      }
    }
  }
  if (!replaced) {
    next.push_back(link);
    cow_link_count_.fetch_add(1, std::memory_order_release);
  }
  cow_links_.insert_or_assign(
      source, std::make_shared<const std::vector<CowCopyLink>>(std::move(next)));
}

void Runtime::CowForgetTag(const TagId &tag) {
  std::lock_guard<std::mutex> guard(cow_mutex_);
  // for_each forbids re-entering the map, so gather first, then edit.
  std::vector<std::pair<TagId, std::shared_ptr<const std::vector<CowCopyLink>>>>
      all;
  cow_links_.for_each([&all](const TagId &key, const auto &value) {
    all.emplace_back(key, value);
  });
  for (const auto &entry : all) {
    const TagId &source = entry.first;
    std::vector<CowCopyLink> kept;
    clio::run::u32 dropped = 0;
    for (const CowCopyLink &link : *entry.second) {
      if (source == tag || link.copy_tag_ == tag) {
        ++dropped;  // a source being deleted drops all its links; a copy
      } else {      // being deleted drops its own
        kept.push_back(link);
      }
    }
    if (dropped == 0) continue;
    cow_link_count_.fetch_sub(dropped, std::memory_order_release);
    if (kept.empty()) {
      cow_links_.erase(source);
    } else {
      cow_links_.insert_or_assign(
          source, std::make_shared<const std::vector<CowCopyLink>>(std::move(kept)));
    }
  }
}

clio::run::TaskResume Runtime::CowMaterializeCopy(const CowCopyLink &link,
                                                  const std::string &blob_name,
                                                  clio::run::u32 *rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    *rc = 0;
    // 1. The copy already holds the blob: its own bytes stay as they are.
    auto probe = client_.AsyncGetBlobSize(link.copy_tag_, blob_name,
                                          clio::run::PoolQuery::Dynamic());
    CLIO_CO_AWAIT(probe);
    // Exists, possibly as an empty tombstone (absent at the snapshot).
    if (probe->GetReturnCode() == 0) {
      CLIO_CO_RETURN;
    }
    // 2. Materialise-only fault: the copy's handler reads the source (which
    // still holds the pre-write bytes -- this runs before the mutation) and
    // puts the whole blob into the copy.
    if (link.fault_pool_id_.IsNull()) {
      *rc = 1;
      CLIO_CO_RETURN;
    }
    // The fault executes on this node's copy of the checkpoint pool. A pool
    // absent here would be retried forever by the router: fail the mutation.
    auto *pool_manager = CLIO_POOL_MANAGER;
    if (!pool_manager->HasPool(link.fault_pool_id_)) {
      HLOG(kError, "copy-on-write: fault pool {} absent on this node",
           link.fault_pool_id_);
      *rc = kCowErrFaultPoolMissing;
      CLIO_CO_RETURN;
    }
    Context fault_ctx;
    std::snprintf(fault_ctx.fault_params_, Context::kFaultParamsSize, "%s",
                  link.fault_params_.c_str());
    auto *ipc = CLIO_CPU_IPC;
    auto sub = ipc->NewTask<GetBlobTask>(
        clio::run::CreateTaskId(), link.fault_pool_id_,
        clio::run::PoolQuery::Local(), link.copy_tag_, blob_name, 0, 0, 0,
        ctp::ipc::ShmPtr<>::GetNull(), fault_ctx);
    auto fault_fut = ipc->Send(sub);
    CLIO_CO_AWAIT(fault_fut);
    *rc = fault_fut->GetReturnCode();
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CowMaterializeBlob(const TagId &source,
                                                  const std::string &blob_name,
                                                  clio::run::u32 *rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    *rc = 0;
    const std::vector<CowCopyLink> copies = CowCopiesOf(source);
    for (const CowCopyLink &link : copies) {
      clio::run::u32 one_rc = 0;
      CLIO_CO_AWAIT(CowMaterializeCopy(link, blob_name, &one_rc));
      if (one_rc != 0) {
        *rc = one_rc;  // the mutation must not proceed without the snapshot
        break;
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CowRegisterCopy(
    const TagId &copy_tag, const clio::run::PoolId &fault_pool_id,
    const std::string &fault_pool_name, const std::string &fault_params,
    clio::run::u32 *rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    *rc = 0;
    // The copy binds its source by id from here on: a tag delete that keeps
    // blobs unbinds the source's name, and the copy must still resolve.
    TagId source = TagId::GetNull();
    if (!ParseCowSourceParam(fault_params, &source)) {
      // The source's name binding lives on the name's owner. Look it up; never
      // create it, since a copy of a missing source is an error.
      std::vector<TagNameOpRec> look{
          NameStep(TagNameOp::kLookup, TagId::GetNull(), fault_params)};
      std::vector<TagNameOpRec> res;
      CLIO_CO_AWAIT(SendNameSteps(std::move(look), &res));
      if (!StepIs(res[0], kTnOk)) {
        HLOG(kError, "copy-on-write: source tag '{}' not found", fault_params);
        *rc = 1;
        CLIO_CO_RETURN;
      }
      source = res[0].tag_;
    }
    // One broadcast: every container records the link before this returns,
    // so a write that starts after the copy was created sees it everywhere.
    auto fut = client_.AsyncCowLink(source, copy_tag, fault_pool_id,
                                    fault_pool_name, CowSourceParam(source));
    CLIO_CO_AWAIT(fut);
    *rc = fut->GetReturnCode();
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CowLink(
    clio::run::shared_ptr<CowLinkTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    CowCopyLink link;
    link.copy_tag_ = task->copy_tag_;
    link.fault_pool_id_ = task->fault_pool_id_;
    link.fault_pool_name_ = task->fault_pool_name_.str();
    link.fault_params_ = task->fault_params_.str();
    CowAddLink(task->source_tag_, link);
    // The copy's fault handler on THIS container: a miss on the copy is
    // resolved where its blob lives, which need not be the name owner.
    EditTagInfo(task->copy_tag_, [&task](TagInfo &info) {
      info.fault_pool_id_ = task->fault_pool_id_;
      info.fault_pool_name_ = task->fault_pool_name_;
      info.fault_params_ = task->fault_params_;
    });
    task->SetReturnCode(0);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetTagName(clio::run::shared_ptr<GetTagNameTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    const TagId tag_id = task->tag_id_;
    std::string name;
    std::shared_ptr<TagInfo> info = tag_id_to_info_.get(tag_id);
    if (info != nullptr) name = info->tag_name_.str();
    if (name.empty() && !OwnsHash(TagHomeHash(tag_id))) {
      // Only the tag's home holds its name list.
      std::vector<TagNameOpRec> res;
      std::vector<TagNameOpRec> ask{
          NameStep(TagNameOp::kHomeNames, tag_id, std::string())};
      CLIO_CO_AWAIT(SendNameSteps(std::move(ask), &res));
      if (StepIs(res[0], kTnOk)) {
        std::vector<std::string> names = SplitNameList(res[0].name_);
        if (!names.empty()) name = names[0];
      }
    }
    if (!name.empty()) {
      task->tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, name);
    }
    task->found_ = name.empty() ? 0 : 1;
    task->return_code_ = 0;  // found_ conveys existence; the op itself is fine
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetTagSize(clio::run::shared_ptr<GetTagSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    TagId tag_id = task->tag_id_;

    // Find the tag
    std::shared_ptr<TagInfo> tag_info_ptr = tag_id_to_info_.get(tag_id);
    if (tag_info_ptr == nullptr) {
      task->return_code_ = 1;  // Tag not found
      task->tag_size_ = 0;
      CLIO_CO_RETURN;
    }

    // Surface the tag's timestamps to getattr. Read last_read_ (atime) BEFORE
    // bumping it below, so a stat reports the prior access time rather than the
    // instant of the stat itself.
    task->tag_size_ = tag_info_ptr->total_size_;
    task->ctime_ = tag_info_ptr->last_changed_;   // ctime  (metadata change)
    task->mtime_ = tag_info_ptr->last_modified_;  // mtime  (content change)
    task->atime_ = tag_info_ptr->last_read_;      // atime  (last access)

    // Update access timestamp and return the total size
    auto now = GetCurrentTimeNs();
    tag_info_ptr->last_read_ = GetWallTimeNs()  /* atime: wall clock */;
    task->return_code_ = 0;


    HLOG(kDebug, "GetTagSize successful: tag_id={},{}, total_size={}",
         tag_id.major_, tag_id.minor_, task->tag_size_);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
    task->tag_size_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetCapacity(
    clio::run::shared_ptr<GetCapacityTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Sum the total and remaining capacity of every target registered on this
  // node. A Local query returns this node's capacity; the task's AggregateOut
  // sums replicas, so a Broadcast returns the whole cluster's capacity.
  //
  // Iterate registered_targets_ (the canonical map) rather than the target_list_
  // mirror: the PutBlob/Free data path debits/credits remaining_space_ on the
  // canonical entry only (the mirror is refreshed lazily by StatTargets), so the
  // mirror lags real usage. for_each takes the map's internal lock for a
  // consistent snapshot; target_lock_ (read) guards structural stability.
  clio::run::u64 total = 0;
  clio::run::u64 remaining = 0;
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    // Count only the targets that live on THIS container's node: with a
    // neighborhood > 1 each device is also registered by its neighbors (and
    // an attached pool by every node), and the broadcast sums every node's
    // answer, so counting all of them multiplied the capacity.
    const clio::run::u32 me = container_id_;
    registered_targets_.for_each(
        [this, &total, &remaining, me](const clio::run::PoolId & /*key*/,
                                 const TargetInfo &t) {
          if (t.target_query_.IsDirectHashMode() &&
              t.target_query_.GetHash() != me) {
            return;
          }
          total += t.max_capacity_;
          remaining += UsableSpace(t);  // the reserve is not free space
        });
  }
  // Evictable cache copies are reclaimed before a put fails: count their
  // bytes as free, or df reports a store full that still takes writes (#1140).
  remaining = std::min(total,
                       remaining + cache_copy_bytes_.load(
                                       std::memory_order_relaxed));
  task->total_capacity_ = total;
  task->remaining_capacity_ = remaining;
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ===========================================================================
// Published tag names (UpdateTagNames)
//
// A publisher (the filesystem chimod) owns a namespace elsewhere and mirrors
// it here as hierarchical names "$tagid{parent}/leaf" so tag search sees
// paths. Batches arrive asynchronously and from many publishers, so every
// operation is idempotent, ordered per name by last-writer-wins, and a name
// whose ancestor has not arrived yet is parked instead of indexed wrong.
// ===========================================================================


void Runtime::EditTagInfo(const TagId &id,
                          const std::function<void(TagInfo &)> &edit) {
  std::shared_ptr<TagInfo> cur = tag_id_to_info_.get(id);
  TagInfo next;
  if (cur != nullptr) {
    next = *cur;
  } else {
    next.tag_id_ = id;
    const auto now = GetWallTimeNs();
    next.last_changed_ = next.last_modified_ = next.last_read_ = now;
  }
  edit(next);
  // Replace, never mutate in place: tag_name_ is read lock-free by scans.
  tag_id_to_info_.insert_or_assign(id, std::make_shared<TagInfo>(next));
}

bool Runtime::OwnsHash(clio::run::u32 h) {
  return TargetIsNodeLocal(clio::run::PoolQuery::DirectHash(h), pool_id_);
}

void Runtime::BindNameLocal(const std::string &name, const TagId &id) {
  tag_name_to_id_.insert_or_assign(name, id);
  tag_search_.Insert(name, id);
  if (!tag_txn_logs_.empty()) {
    TxnCreateTag txn;
    txn.tag_name_ = name;
    txn.tag_major_ = id.major_;
    txn.tag_minor_ = id.minor_;
    const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kBindName, txn);
  }
}

bool Runtime::UnbindNameLocal(const std::string &name, const TagId &id) {
  TagId *bound = tag_name_to_id_.find(name);
  if (bound == nullptr || !(*bound == id)) return false;
  tag_name_to_id_.erase(name);
  tag_search_.Delete(name);
  if (!tag_txn_logs_.empty()) {
    TxnCreateTag txn;
    txn.tag_name_ = name;
    txn.tag_major_ = id.major_;
    txn.tag_minor_ = id.minor_;
    const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kUnbindName, txn);
  }
  return true;
}

namespace {

/**
 * Add a name to a tag's name list: canonical when it has none, else an alias
 * (a name already listed is left as is).
 * @param t the tag's info
 * @param n the name
 */
void ListAddName(TagInfo &t, const std::string &n) {
  if (t.tag_name_.empty()) {
    t.tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, n);
    return;
  }
  if (t.tag_name_.str() == n) return;
  for (size_t i = 0; i < t.aliases_.size(); ++i) {
    if (t.aliases_[i].str() == n) return;
  }
  t.aliases_.push_back(clio::run::priv::string(CLIO_PRIV_ALLOC, n));
}

/**
 * Remove a name from a tag's name list, promoting the first alias when it
 * was the canonical name.
 * @param t the tag's info
 * @param n the name
 */
void ListRemoveName(TagInfo &t, const std::string &n) {
  if (t.tag_name_.str() == n) {
    std::string promoted;
    if (!t.aliases_.empty()) {
      promoted = t.aliases_[0].str();
      t.aliases_.erase(t.aliases_.begin());
    }
    t.tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, promoted);
    return;
  }
  for (size_t i = 0; i < t.aliases_.size(); ++i) {
    if (t.aliases_[i].str() == n) {
      t.aliases_.erase(t.aliases_.begin() + i);
      return;
    }
  }
}

/**
 * Replace `from` with `to` in a tag's name list, in place (so a canonical
 * name stays canonical). A list without `from` just gains `to`; a list that
 * already holds `to` just loses `from`.
 * @param t the tag's info
 * @param from the old name
 * @param to the new name
 */
void ListRenameName(TagInfo &t, const std::string &from,
                    const std::string &to) {
  bool has_to = t.tag_name_.str() == to;
  for (size_t i = 0; !has_to && i < t.aliases_.size(); ++i) {
    has_to = t.aliases_[i].str() == to;
  }
  if (has_to) {
    if (from != to) ListRemoveName(t, from);
    return;
  }
  if (t.tag_name_.str() == from) {
    t.tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, to);
    return;
  }
  for (size_t i = 0; i < t.aliases_.size(); ++i) {
    if (t.aliases_[i].str() == from) {
      t.aliases_[i] = clio::run::priv::string(CLIO_PRIV_ALLOC, to);
      return;
    }
  }
  ListAddName(t, to);  // never had the old name: just a bind
}

}  // namespace

bool Runtime::NameStepStale(const std::string &name, clio::run::u64 ver) {
  if (ver == kNameVerNone) return false;
  const clio::run::u64 now_ms = SteadyNowMs();
  SweepNameVersions(now_ms);
  auto it = name_vers_.find(name);
  if (it != name_vers_.end() && it->second.ver_ > ver) return true;
  if (ver == kNameVerFirst) return false;  // a first change remembers nothing
  if (it == name_vers_.end()) {
    name_vers_.emplace(name, NameVersion{ver, now_ms});
  } else {
    if (it->second.ver_ == ver) return false;  // a re-sent step
    it->second = NameVersion{ver, now_ms};
  }
  LogNameVersion(name, ver);
  return false;
}

void Runtime::SweepNameVersions(clio::run::u64 now_ms) {
  if (now_ms - name_vers_swept_ms_ < kNameVersionSweepMs) return;
  name_vers_swept_ms_ = now_ms;
  for (auto it = name_vers_.begin(); it != name_vers_.end();) {
    if (now_ms - it->second.at_ms_ >= kNameVersionTtlMs) {
      it = name_vers_.erase(it);
    } else {
      ++it;
    }
  }
}

void Runtime::LogNameVersion(const std::string &name, clio::run::u64 ver) {
  if (tag_txn_logs_.empty()) return;
  TxnNameVersion txn;
  txn.name_ = name;
  txn.ver_ = ver;
  const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
  tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kNameVersion, txn);
}

void Runtime::RestoreNameVersion(const std::string &name, clio::run::u64 ver) {
  std::lock_guard<std::mutex> g(tag_names_mu_);
  NameVersion &v = name_vers_[name];
  if (ver > v.ver_) v.ver_ = ver;
  v.at_ms_ = SteadyNowMs();  // a restored version gets a full TTL
}

TagNameOpRec Runtime::ApplyNameStep(const TagNameOpRec &r) {
  switch (r.op_) {
    case TagNameOp::kBind:
    case TagNameOp::kUnbind:
    case TagNameOp::kLookup:
      return ApplyBindStep(r);
    default:
      return ApplyHomeStep(r);
  }
}

TagNameOpRec Runtime::ApplyBindStep(const TagNameOpRec &r) {
  TagNameOpRec out;
  out.tag_ = r.tag_;
  auto done = [&out](clio::run::u32 rc) {
    out.op_ = static_cast<TagNameOp>(rc);
    return out;
  };
  switch (r.op_) {
    case TagNameOp::kBind: {
      // A newer change of the name already landed here: this one is moot.
      if (NameStepStale(r.name_, r.ver_)) return done(kTnOk);
      TagId *bound = tag_name_to_id_.find(r.name_);
      if (bound != nullptr && !(*bound == r.tag_)) {
        if ((r.flags_ & kTnReplace) == 0) {
          out.tag_ = *bound;
          return done(kTnTaken);
        }
        // Report the tag that lost the name: its home must drop it too.
        out.flags_ = (static_cast<clio::run::u64>(bound->major_) << 32) |
                   bound->minor_;
      }
      if (bound == nullptr || !(*bound == r.tag_)) BindNameLocal(r.name_, r.tag_);
      return done(kTnOk);
    }
    case TagNameOp::kUnbind:
      // An unbind leaves the name's version behind (a tombstone): an add
      // older than it, arriving late, is dropped.
      if (NameStepStale(r.name_, r.ver_)) return done(kTnOk);
      return done(UnbindNameLocal(r.name_, r.tag_) ? kTnOk : kTnMissing);
    default: {  // kLookup
      TagId *bound = tag_name_to_id_.find(r.name_);
      if (bound == nullptr) return done(kTnMissing);
      out.tag_ = *bound;
      return done(kTnOk);
    }
  }
}

TagNameOpRec Runtime::ApplyHomeStep(const TagNameOpRec &r) {
  TagNameOpRec out;
  out.tag_ = r.tag_;
  auto done = [&out](clio::run::u32 rc) {
    out.op_ = static_cast<TagNameOp>(rc);
    return out;
  };
  // Edit the tag's name list (home side) and WAL-log the result.
  auto edit_names = [this, &r](const std::function<void(TagInfo &)> &fn) {
    EditTagInfo(r.tag_, [&fn](TagInfo &t) {
      fn(t);
      t.last_changed_ = GetWallTimeNs();  // a name change is a ctime change
    });
    std::shared_ptr<TagInfo> now = tag_id_to_info_.get(r.tag_);
    if (now != nullptr) LogTagIdentity(r.tag_, *now);
  };
  auto clear = [](TagInfo &t) {
    t.tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, std::string());
    t.aliases_.clear();
  };
  std::shared_ptr<TagInfo> cur;
  switch (r.op_) {
    case TagNameOp::kHomeAdd:
      if (NameStepStale(r.name_, r.ver_)) return done(kTnOk);
      if ((r.flags_ & kTnMustExist) != 0 && !tag_id_to_info_.contains(r.tag_)) {
        return done(kTnMissing);
      }
      edit_names([&](TagInfo &t) { ListAddName(t, r.name_); });
      return done(kTnOk);
    case TagNameOp::kHomeRemove:
      if (NameStepStale(r.name_, r.ver_)) return done(kTnOk);
      if (!tag_id_to_info_.contains(r.tag_)) return done(kTnMissing);
      edit_names([&](TagInfo &t) { ListRemoveName(t, r.name_); });
      return done(kTnOk);
    case TagNameOp::kHomeRename: {
      // Each half stands on its own version: the old name is dropped unless
      // a newer change of it landed, the new one added likewise.
      const bool drop = !NameStepStale(r.name_, r.ver_);
      const bool add = !NameStepStale(r.name2_, r.ver_);
      if (drop && add) {
        edit_names([&](TagInfo &t) { ListRenameName(t, r.name_, r.name2_); });
      } else if (drop) {
        if (tag_id_to_info_.contains(r.tag_)) {
          edit_names([&](TagInfo &t) { ListRemoveName(t, r.name_); });
        }
      } else if (add) {
        edit_names([&](TagInfo &t) { ListAddName(t, r.name2_); });
      }
      return done(kTnOk);
    }
    case TagNameOp::kHomeUnlink: {
      cur = tag_id_to_info_.get(r.tag_);
      std::vector<std::string> names;
      if (cur != nullptr) names = NamesOf(*cur);
      if (names.empty()) {  // a tag the home holds no names for
        out.name_ = r.name_;
        return done(kTnDeleted);
      }
      const bool canonical = names[0] == r.name_;
      bool listed = canonical;
      for (size_t i = 1; !listed && i < names.size(); ++i) {
        listed = names[i] == r.name_;
      }
      if (!listed) return done(kTnOk);  // a stale binding: unbind just it
      if (!canonical || ((r.flags_ & kTnPosix) != 0 && names.size() > 1)) {
        edit_names([&](TagInfo &t) { ListRemoveName(t, r.name_); });
        return done(kTnOk);
      }
      edit_names(clear);
      out.name_ = JoinNameList(names);
      return done(kTnDeleted);
    }
    case TagNameOp::kHomeDrop:
      cur = tag_id_to_info_.get(r.tag_);
      if (cur != nullptr) {
        out.name_ = JoinNameList(NamesOf(*cur));
        edit_names(clear);
      }
      return done(kTnDeleted);
    case TagNameOp::kHomeNames:
      cur = tag_id_to_info_.get(r.tag_);
      if (cur == nullptr) return done(kTnMissing);
      out.name_ = JoinNameList(NamesOf(*cur));
      return done(kTnOk);
    default:
      return done(kTnMissing);
  }
}

namespace {

/** Container hash of a per-container step: the name's owner or the tag's home. */
clio::run::u32 StepHash(const TagNameOpRec &r) {
  switch (r.op_) {
    case TagNameOp::kBind:
    case TagNameOp::kUnbind:
    case TagNameOp::kLookup:
      return NameHash(r.name_);
    default:
      return TagHomeHash(r.tag_);
  }
}

/** True for the caller-level ops RunNameOps expands. */
bool IsCallerNameOp(TagNameOp op) {
  return op == TagNameOp::kAddName || op == TagNameOp::kRemoveName ||
         op == TagNameOp::kRename;
}

}  // namespace

clio::run::TaskResume Runtime::SendNameSteps(std::vector<TagNameOpRec> steps,
                                             std::vector<TagNameOpRec> *results) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    TagNameOpRec missing;
    missing.op_ = static_cast<TagNameOp>(kTnMissing);
    results->assign(steps.size(), missing);
    const clio::run::PoolInfo *pi = CLIO_POOL_MANAGER->GetPoolInfo(pool_id_);
    const clio::run::u32 n =
        (pi != nullptr && pi->num_containers_ > 0) ? pi->num_containers_ : 1;
    // Group by container, keeping each container's steps in input order.
    std::vector<size_t> local;
    std::vector<std::pair<clio::run::u32, std::vector<size_t>>> remote;
    for (size_t i = 0; i < steps.size(); ++i) {
      const clio::run::u32 h = StepHash(steps[i]);
      if (OwnsHash(h)) {
        local.push_back(i);
        continue;
      }
      const clio::run::u32 cid = h % n;
      size_t g = 0;
      while (g < remote.size() && remote[g].first != cid) ++g;
      if (g == remote.size()) remote.emplace_back(cid, std::vector<size_t>());
      remote[g].second.push_back(i);
    }
    std::vector<clio::run::Future<UpdateTagNamesTask>> futs;
    for (auto &grp : remote) {
      std::string buf;
      for (size_t i : grp.second) {
        const TagNameOpRec &r = steps[i];
        EncodeTagNameOp(&buf, r.op_, r.tag_, r.flags_, r.name_, r.name2_,
                        r.ver_);
      }
      futs.push_back(client_.AsyncUpdateTagNames(
          buf, clio::run::PoolQuery::DirectId(
                   static_cast<clio::run::ContainerId>(grp.first))));
    }
    {
      std::lock_guard<std::mutex> g(tag_names_mu_);
      for (size_t i : local) (*results)[i] = ApplyNameStep(steps[i]);
    }
    for (size_t g = 0; g < futs.size(); ++g) {
      CLIO_CO_AWAIT(futs[g]);
      std::vector<TagNameOpRec> got;
      const std::string rb = futs[g]->results_.str();
      DecodeTagNameOps(rb.data(), rb.size(), &got);
      const std::vector<size_t> &idx = remote[g].second;
      for (size_t i : idx) {
        (*results)[i].op_ = static_cast<TagNameOp>(kTnUnreached);
      }
      if (futs[g]->GetReturnCode() != 0) got.clear();  // nothing applied there
      if (got.size() < idx.size()) {
        HLOG(kWarning, "UpdateTagNames: container {} answered {} of {} "
             "step(s) (rc {})", remote[g].first, got.size(), idx.size(),
             futs[g]->GetReturnCode());
      }
      for (size_t k = 0; k < idx.size() && k < got.size(); ++k) {
        (*results)[idx[k]] = std::move(got[k]);
      }
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {

/**
 * Expand one caller op (kAddName / kRemoveName / kRename, tag resolved) into
 * its per-container steps, each carrying the op's name version.
 * @param o the op
 * @param steps receives its steps, in the order they apply
 */
void AppendCallerSteps(const TagNameOpRec &o, std::vector<TagNameOpRec> *steps) {
  switch (o.op_) {
    case TagNameOp::kAddName:
      steps->push_back(
          NameStep(TagNameOp::kBind, o.tag_, o.name_, 0, "", o.ver_));
      steps->push_back(NameStep(TagNameOp::kHomeAdd, o.tag_, o.name_,
                                o.flags_ & kTnMustExist, "", o.ver_));
      break;
    case TagNameOp::kRemoveName:
      steps->push_back(
          NameStep(TagNameOp::kUnbind, o.tag_, o.name_, 0, "", o.ver_));
      steps->push_back(
          NameStep(TagNameOp::kHomeRemove, o.tag_, o.name_, 0, "", o.ver_));
      break;
    default:  // kRename
      if (o.name2_.empty()) break;
      steps->push_back(
          NameStep(TagNameOp::kUnbind, o.tag_, o.name_, 0, "", o.ver_));
      steps->push_back(NameStep(TagNameOp::kBind, o.tag_, o.name2_,
                                kTnReplace, "", o.ver_));
      steps->push_back(NameStep(TagNameOp::kHomeRename, o.tag_, o.name_, 0,
                                o.name2_, o.ver_));
      break;
  }
}

/**
 * Log the undo steps RunNameOps is about to send (the first 20, then every
 * power of two).
 * @param undo the steps
 */
void ReportNameUndos(const std::vector<TagNameOpRec> &undo) {
  static std::atomic<clio::run::u64> undos{0};
  for (const TagNameOpRec &u : undo) {
    const clio::run::u64 nu = undos.fetch_add(1) + 1;
    if (nu <= 20 || (nu & (nu - 1)) == 0) {
      HLOG(kWarning, "UpdateTagNames: undo #{} {} of '{}' on tag {}.{} "
           "(a step lost a race or its container did not answer)", nu,
           static_cast<clio::run::u32>(u.op_), u.name_, u.tag_.major_,
           u.tag_.minor_);
    }
  }
}

/**
 * Turn a caller op's step results into its result, and queue the undo of a
 * step whose partner lost a race (a kAddName whose name is taken, or whose
 * tag does not exist; a kRename that took the name from another tag).
 * @param o the op
 * @param got every step result
 * @param first index of the op's first step in `got`
 * @param res the op's result (kTnOk on entry)
 * @param undo receives the undo steps
 */
void ResolveCallerResult(const TagNameOpRec &o,
                         const std::vector<TagNameOpRec> &got, size_t first,
                         TagNameOpRec *res, std::vector<TagNameOpRec> *undo) {
  if (o.op_ == TagNameOp::kAddName) {
    const TagNameOpRec &bind = got[first];
    const TagNameOpRec &home = got[first + 1];
    if (StepIs(bind, kTnTaken)) {  // the name already names another tag
      *res = bind;
      if (StepIs(home, kTnOk)) {
        undo->push_back(NameStep(TagNameOp::kHomeRemove, o.tag_, o.name_,
                                 0, "", o.ver_));
      }
    } else if (!StepIs(home, kTnOk)) {  // the target does not exist
      res->op_ = static_cast<TagNameOp>(kTnMissing);
      undo->push_back(
          NameStep(TagNameOp::kUnbind, o.tag_, o.name_, 0, "", o.ver_));
    }
  } else if (o.op_ == TagNameOp::kRemoveName) {
    if (!StepIs(got[first], kTnOk) && !StepIs(got[first + 1], kTnOk)) {
      res->op_ = static_cast<TagNameOp>(kTnMissing);
    }
  } else if (got[first + 1].flags_ != 0) {  // rename took the name from a tag
    const TagId lost(static_cast<clio::run::u32>(got[first + 1].flags_ >> 32),
                     static_cast<clio::run::u32>(got[first + 1].flags_));
    undo->push_back(
        NameStep(TagNameOp::kHomeRemove, lost, o.name2_, 0, "", o.ver_));
  }
}

}  // namespace

clio::run::TaskResume Runtime::RunNameOps(std::vector<TagNameOpRec> ops,
                                          std::vector<TagNameOpRec> *results) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    TagNameOpRec missing;
    missing.op_ = static_cast<TagNameOp>(kTnMissing);
    results->assign(ops.size(), missing);
    // 1. Ops given by name rather than id: look the tag up at the name's
    //    owner (an alias names its target in name2_).
    std::vector<TagNameOpRec> look;
    std::vector<size_t> look_of;
    for (size_t i = 0; i < ops.size(); ++i) {
      if (!IsCallerNameOp(ops[i].op_) || !ops[i].tag_.IsNull()) continue;
      const std::string &key =
          ops[i].op_ == TagNameOp::kAddName ? ops[i].name2_ : ops[i].name_;
      if (key.empty()) continue;
      look.push_back(NameStep(TagNameOp::kLookup, TagId::GetNull(), key));
      look_of.push_back(i);
    }
    if (!look.empty()) {
      std::vector<TagNameOpRec> got;
      CLIO_CO_AWAIT(SendNameSteps(std::move(look), &got));
      for (size_t k = 0; k < got.size(); ++k) {
        if (StepIs(got[k], kTnOk)) ops[look_of[k]].tag_ = got[k].tag_;
        if (StepIs(got[k], kTnUnreached)) {
          (*results)[look_of[k]].op_ = static_cast<TagNameOp>(kTnUnreached);
        }
      }
    }
    // 2. Every op's steps, all at once (one round trip per container).
    std::vector<TagNameOpRec> steps;
    std::vector<size_t> first(ops.size(), 0);
    for (size_t i = 0; i < ops.size(); ++i) {
      const TagNameOpRec &o = ops[i];
      first[i] = steps.size();
      if (!IsCallerNameOp(o.op_)) {
        steps.push_back(o);  // a step sent as is
        continue;
      }
      if (o.tag_.IsNull() || o.name_.empty()) continue;  // unresolved
      AppendCallerSteps(o, &steps);
    }
    std::vector<TagNameOpRec> got;
    CLIO_CO_AWAIT(SendNameSteps(steps, &got));
    // 3. Results, and the undo of a step whose partner lost a race.
    std::vector<TagNameOpRec> undo;
    for (size_t i = 0; i < ops.size(); ++i) {
      const TagNameOpRec &o = ops[i];
      const size_t s = first[i];
      const size_t e = i + 1 < ops.size() ? first[i + 1] : steps.size();
      if (s == e) continue;  // unresolved: stays kTnMissing
      TagNameOpRec &res = (*results)[i];
      if (!IsCallerNameOp(o.op_)) {
        res = got[s];
        continue;
      }
      res.tag_ = o.tag_;
      res.op_ = static_cast<TagNameOp>(kTnOk);
      bool unreached = false;
      for (size_t k = s; k < e; ++k) {
        unreached = unreached || StepIs(got[k], kTnUnreached);
      }
      if (unreached) {
        // A holder is down: undo nothing (every step is idempotent), and
        // tell the caller to send the op again.
        res.op_ = static_cast<TagNameOp>(kTnUnreached);
        continue;
      }
      ResolveCallerResult(o, got, s, &res, &undo);
    }
    if (!undo.empty()) {
      ReportNameUndos(undo);
      std::vector<TagNameOpRec> ignored;
      CLIO_CO_AWAIT(SendNameSteps(std::move(undo), &ignored));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {

/** A name from the hierarchical layout ("$tagid{..}/leaf" or the root "/"). */
bool IsLegacyHierName(const std::string &n) {
  return n == "/" || n.rfind("$tagid{", 0) == 0;
}

}  // namespace

void Runtime::BindRestoredNames() {
  std::vector<std::pair<TagId, std::vector<std::string>>> lists;
  tag_id_to_info_.for_each(
      [&lists](const TagId &id, const std::shared_ptr<TagInfo> &info) {
        std::vector<std::string> names = NamesOf(*info);
        if (!names.empty()) lists.emplace_back(id, std::move(names));
      },
      ctp::priv::ForEachLock::kShared);
  for (const auto &l : lists) {
    for (const std::string &n : l.second) {
      if (IsLegacyHierName(n)) continue;
      if (tag_name_to_id_.find(n) == nullptr) tag_name_to_id_.insert_or_assign(n, l.first);
    }
  }
  names_migration_pending_ = !lists.empty();
}

clio::run::TaskResume Runtime::MigrateRestoredNames() {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    names_migration_pending_ = false;  // one pass at a time; set on failure
    std::vector<std::pair<TagId, std::vector<std::string>>> lists;
    tag_id_to_info_.for_each(
        [&lists](const TagId &id, const std::shared_ptr<TagInfo> &info) {
          std::vector<std::string> names = NamesOf(*info);
          if (!names.empty()) lists.emplace_back(id, std::move(names));
        },
        ctp::priv::ForEachLock::kShared);
    // Every flat name bound on its owner; every list on its home.
    std::vector<TagNameOpRec> steps;
    std::vector<std::pair<size_t, size_t>> step_of;  // (list, name) per step
    for (size_t l = 0; l < lists.size(); ++l) {
      const TagId id = lists[l].first;
      const bool home_here = OwnsHash(TagHomeHash(id));
      for (size_t k = 0; k < lists[l].second.size(); ++k) {
        const std::string &n = lists[l].second[k];
        if (IsLegacyHierName(n)) continue;
        if (!OwnsHash(NameHash(n))) {
          steps.push_back(NameStep(TagNameOp::kBind, id, n));
          step_of.emplace_back(l, k);
        }
        if (!home_here) {
          steps.push_back(NameStep(TagNameOp::kHomeAdd, id, n));
          step_of.emplace_back(l, k);
        }
      }
    }
    std::vector<TagNameOpRec> res;
    if (!steps.empty()) CLIO_CO_AWAIT(SendNameSteps(steps, &res));
    std::set<std::pair<size_t, size_t>> taken;
    for (size_t i = 0; i < res.size(); ++i) {
      if (StepIs(res[i], kTnTaken)) {
        taken.insert(step_of[i]);  // the owner binds it to another tag now
      } else if (!StepIs(res[i], kTnOk)) {
        names_migration_pending_ = true;  // an owner/home is not up yet
        HLOG(kInfo, "cte_core: restored-name migration waits for container "
             "{} (retried next tick)", StepHash(steps[i]));
        CLIO_CO_RETURN;
      }
    }
    // Every remote step landed: make this container's state agree.
    std::lock_guard<std::mutex> g(tag_names_mu_);
    size_t moved = 0, dropped = 0;
    for (size_t l = 0; l < lists.size(); ++l) {
      const TagId id = lists[l].first;
      const bool home_here = OwnsHash(TagHomeHash(id));
      std::vector<std::string> keep;
      for (size_t k = 0; k < lists[l].second.size(); ++k) {
        const std::string &n = lists[l].second[k];
        const bool legacy = IsLegacyHierName(n);
        if (legacy || !OwnsHash(NameHash(n))) {
          TagId *b = tag_name_to_id_.find(n);
          if (b != nullptr && *b == id) {
            tag_name_to_id_.erase(n);
            tag_search_.Delete(n);
          }
        }
        if (legacy || taken.count({l, k}) != 0) {
          ++dropped;
          continue;
        }
        if (home_here) keep.push_back(n);
      }
      if (keep != lists[l].second) {
        if (!home_here) ++moved;
        EditTagInfo(id, [&keep](TagInfo &t) {
          t.tag_name_ = clio::run::priv::string(
              CLIO_PRIV_ALLOC, keep.empty() ? std::string() : keep[0]);
          t.aliases_.clear();
          for (size_t i = 1; i < keep.size(); ++i) {
            t.aliases_.push_back(clio::run::priv::string(CLIO_PRIV_ALLOC, keep[i]));
          }
        });
        std::shared_ptr<TagInfo> now = tag_id_to_info_.get(id);
        if (now != nullptr) LogTagIdentity(id, *now);
      }
    }
    if (moved != 0 || dropped != 0) {
      HLOG(kInfo, "cte_core: restored names migrated: {} list(s) moved to "
           "their homes, {} old or superseded name(s) dropped", moved, dropped);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::UpdateTagNames(
    clio::run::shared_ptr<UpdateTagNamesTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    std::vector<TagNameOpRec> ops;
    const std::string buf = task->ops_.str();
    if (!DecodeTagNameOps(buf.data(), buf.size(), &ops)) {
      HLOG(kWarning, "UpdateTagNames: malformed batch; applying {} records",
           ops.size());
    }
    bool caller = false;
    for (const auto &r : ops) caller = caller || IsCallerNameOp(r.op_);
    std::vector<TagNameOpRec> res;
    if (caller) {
      CLIO_CO_AWAIT(RunNameOps(std::move(ops), &res));
    } else {
      // Steps another container sent here: this container holds their state.
      std::lock_guard<std::mutex> g(tag_names_mu_);
      for (const auto &r : ops) res.push_back(ApplyNameStep(r));
    }
    std::string out;
    clio::run::u32 applied = 0;
    for (const auto &r : res) {
      if (StepIs(r, kTnOk) || StepIs(r, kTnDeleted)) ++applied;
      EncodeTagNameOp(&out, r.op_, r.tag_, r.flags_, r.name_, r.name2_);
    }
    task->results_ = clio::run::priv::string(CLIO_PRIV_ALLOC, out);
    task->applied_ = applied;
    task->return_code_ = 0;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetNumAliases(
    clio::run::shared_ptr<GetNumAliasesTask> &task) {
  CLIO_TASK_BODY_BEGIN
  {
    task->num_aliases_ = 0;
    task->found_ = 0;
    TagId tag_id = task->tag_id_;
    std::vector<TagNameOpRec> res;
    if (tag_id.IsNull() && !task->tag_name_.str().empty()) {
      std::vector<TagNameOpRec> look{NameStep(
          TagNameOp::kLookup, TagId::GetNull(), task->tag_name_.str())};
      CLIO_CO_AWAIT(SendNameSteps(std::move(look), &res));
      if (StepIs(res[0], kTnOk)) tag_id = res[0].tag_;
    }
    if (!tag_id.IsNull()) {
      std::vector<TagNameOpRec> ask{
          NameStep(TagNameOp::kHomeNames, tag_id, std::string())};
      res.clear();
      CLIO_CO_AWAIT(SendNameSteps(std::move(ask), &res));
      if (StepIs(res[0], kTnOk)) {
        const size_t names = SplitNameList(res[0].name_).size();
        task->num_aliases_ =
            static_cast<clio::run::u32>(names > 0 ? names - 1 : 0);
        task->found_ = 1;
      }
    }
    task->return_code_ = 0;  // found_ conveys existence; the op itself is fine
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Private helper methods
const Config &Runtime::GetConfig() const { return config_; }

float Runtime::GetManualScoreForTarget(const std::string &target_name) {
  // Check if the target name matches a configured storage device with manual
  // score
  for (size_t i = 0; i < storage_devices_.size(); ++i) {
    const auto &device = storage_devices_[i];

    // Create the expected target name based on how targets are registered
    std::string expected_target_name = "storage_device_" + std::to_string(i);

    // Check if target name matches:
    // 1. Exact match with "storage_device_N"
    // 2. Exact match with device path
    // 3. Starts with device path (to handle "_nodeX" suffix added during
    // registration)
    if (target_name == expected_target_name || target_name == device.path_ ||
        (target_name.rfind(device.path_, 0) == 0 &&
         (target_name.size() == device.path_.size() ||
          target_name[device.path_.size()] == '_'))) {
      return device.score_;  // Return configured score (-1.0f if not set)
    }
  }

  return -1.0f;  // No manual score configured for this target
}

int Runtime::ConfiguredPersistenceLevel(const std::string &target_name) {
  for (size_t i = 0; i < storage_devices_.size(); ++i) {
    const auto &device = storage_devices_[i];
    const std::string expected_target_name = "storage_device_" + std::to_string(i);
    if (target_name == expected_target_name || target_name == device.path_ ||
        (target_name.rfind(device.path_, 0) == 0 &&
         (target_name.size() == device.path_.size() ||
          target_name[device.path_.size()] == '_'))) {
      if (device.persistence_level_ == "volatile") {
        return static_cast<int>(clio::run::bdev::PersistenceLevel::kVolatile);
      }
      if (device.persistence_level_ == "temporary") {
        return static_cast<int>(
            clio::run::bdev::PersistenceLevel::kTemporaryNonVolatile);
      }
      if (device.persistence_level_ == "long_term") {
        return static_cast<int>(clio::run::bdev::PersistenceLevel::kLongTerm);
      }
      return -1;  // configured device without an explicit level
    }
  }
  return -1;  // not a configured device (registered at runtime)
}

std::string Runtime::ConfiguredBdevExt(const std::string &target_name) {
  for (size_t i = 0; i < storage_devices_.size(); ++i) {
    const auto &device = storage_devices_[i];
    const std::string expected_target_name = "storage_device_" + std::to_string(i);
    if (target_name == expected_target_name || target_name == device.path_ ||
        (target_name.rfind(device.path_, 0) == 0 &&
         (target_name.size() == device.path_.size() ||
          target_name[device.path_.size()] == '_'))) {
      return device.bdev_ext_yaml_;
    }
  }
  return std::string();
}

clio::run::bdev::PersistenceLevel Runtime::GetPersistenceLevelForTarget(
    const std::string &target_name) {
  for (size_t i = 0; i < storage_devices_.size(); ++i) {
    const auto &device = storage_devices_[i];
    std::string expected_target_name = "storage_device_" + std::to_string(i);
    if (target_name == expected_target_name || target_name == device.path_ ||
        (target_name.rfind(device.path_, 0) == 0 &&
         (target_name.size() == device.path_.size() ||
          target_name[device.path_.size()] == '_'))) {
      // Convert string persistence level to enum
      if (device.persistence_level_ == "temporary") {
        return clio::run::bdev::PersistenceLevel::kTemporaryNonVolatile;
      } else if (device.persistence_level_ == "long_term") {
        return clio::run::bdev::PersistenceLevel::kLongTerm;
      }
      return clio::run::bdev::PersistenceLevel::kVolatile;
    }
  }
  return clio::run::bdev::PersistenceLevel::kVolatile;
}

namespace {
/**
 * Split "major.minor.blob_name" into a tag id and a blob name.
 * @return false when the key is malformed
 */
bool SplitBlobKey(const std::string &key, TagId *tag, std::string *name) {
  const size_t d1 = key.find('.');
  if (d1 == std::string::npos) return false;
  const size_t d2 = key.find('.', d1 + 1);
  if (d2 == std::string::npos) return false;
  tag->major_ = static_cast<clio::run::u32>(
      std::strtoul(key.c_str(), nullptr, 10));
  tag->minor_ = static_cast<clio::run::u32>(
      std::strtoul(key.c_str() + d1 + 1, nullptr, 10));
  *name = key.substr(d2 + 1);
  return true;
}
}  // namespace

void Runtime::BlobIndexAdd(const std::string &composite_key) {
  TagId tag;
  std::string name;
  if (!SplitBlobKey(composite_key, &tag, &name)) return;
  auto &st = blob_index_[std::hash<TagId>()(tag) % kBlobIndexStripes];
  std::lock_guard<std::mutex> g(st.mu_);
  st.tags_[tag].insert(std::move(name));
}

void Runtime::BlobIndexErase(const std::string &composite_key) {
  TagId tag;
  std::string name;
  if (!SplitBlobKey(composite_key, &tag, &name)) return;
  auto &st = blob_index_[std::hash<TagId>()(tag) % kBlobIndexStripes];
  std::lock_guard<std::mutex> g(st.mu_);
  auto it = st.tags_.find(tag);
  if (it == st.tags_.end()) return;
  it->second.erase(name);
  if (it->second.empty()) st.tags_.erase(it);
}

std::vector<std::string> Runtime::BlobIndexNames(const TagId &tag) {
  auto &st = blob_index_[std::hash<TagId>()(tag) % kBlobIndexStripes];
  std::lock_guard<std::mutex> g(st.mu_);
  auto it = st.tags_.find(tag);
  if (it == st.tags_.end()) return {};
  return std::vector<std::string>(it->second.begin(), it->second.end());
}

bool Runtime::BlobIndexHas(const TagId &tag) {
  auto &st = blob_index_[std::hash<TagId>()(tag) % kBlobIndexStripes];
  std::lock_guard<std::mutex> g(st.mu_);
  auto it = st.tags_.find(tag);
  return it != st.tags_.end() && !it->second.empty();
}

void Runtime::BlobIndexClear() {
  for (auto &st : blob_index_) {
    std::lock_guard<std::mutex> g(st.mu_);
    st.tags_.clear();
  }
}

TagId Runtime::GetOrAssignTagId(const std::string &tag_name,
                                const TagId &preferred_id, bool *created) {
  if (created != nullptr) {
    *created = false;
  }
  // Check if tag already exists
  TagId *existing_tag_id_ptr = tag_name_to_id_.find(tag_name);
  if (existing_tag_id_ptr != nullptr) {
    return *existing_tag_id_ptr;
  }

  // Assign new tag ID. A NAMELESS SEED TagInfo does not block adoption of
  // the preferred id: a sieve page-put that ships before its file's batched
  // MultiCreate lands materializes exactly such a seed (PutBlob creates
  // TagInfo for size accounting), and rejecting the preferred id here FORKED
  // the file's identity — its data stayed under the minted id while the name
  // was bound to a fresh server id, so every read of the file returned
  // hole-zeros under a ghost inode. Adopting merges into the seed instead,
  // preserving the accounting the early puts already accrued.
  TagId tag_id;
  std::shared_ptr<TagInfo> seed;
  if (preferred_id.major_ != 0 || preferred_id.minor_ != 0) {
    // Only the tag's home can tell whether a named tag already owns the
    // preferred id; elsewhere the caller's (unique-minted) id is taken.
    seed = OwnsHash(TagHomeHash(preferred_id)) ? tag_id_to_info_.get(preferred_id)
                                               : nullptr;
    if (seed == nullptr || seed->tag_name_.empty()) {
      tag_id = preferred_id;
    } else {
      seed.reset();  // a real, named tag owns this id — do not adopt
      tag_id = GenerateNewTagId();
    }
  } else {
    tag_id = GenerateNewTagId();
  }
  // The binding is this container's; the name list (TagInfo) is the home's.
  // GetOrCreateTag sends it there when the home is another container.
  const bool home_here = OwnsHash(TagHomeHash(tag_id));

  // Create tag info (use default constructor, allocator not used in struct).
  // Stamp all three timestamps at creation so a fresh tag (file OR directory)
  // reports mtime == ctime == atime == creation time instead of a zero mtime.
  TagInfo tag_info;
  tag_info.tag_name_ = tag_name;
  tag_info.tag_id_ = tag_id;
  auto creation_now = GetWallTimeNs();
  tag_info.last_changed_ = creation_now;   // ctime
  tag_info.last_modified_ = creation_now;  // mtime
  tag_info.last_read_ = creation_now;      // atime

  // Insert IF ABSENT and adopt the winner on a lost race — the tag-level
  // twin of the CreateNewBlob insert_or_assign data-loss bug: two parallel
  // creates of one name (every file create walks the SAME parent-directory
  // tags, so a checkout races this constantly) minted two TagIds, and the
  // second insert_or_assign rebound the name — children and blobs created
  // under the first id were orphaned, surfacing as git refs pointing at
  // 'nonexistent' objects. The winner's id IS the tag.
  const bool won = tag_name_to_id_.insert(tag_name, tag_id).inserted;
  if (created != nullptr) {
    *created = won;
  }
  if (!won) {
    TagId *winner = tag_name_to_id_.find(tag_name);
    if (winner != nullptr) {
      return *winner;
    }
    // Winner erased between our insert and find (concurrent DelTag) —
    // pathologically cold; claim the name ourselves and continue.
    tag_name_to_id_.insert_or_assign(tag_name, tag_id);
  }
  tag_search_.Insert(tag_name, tag_id);
  if (!home_here) {
    if (!tag_txn_logs_.empty()) {
      TxnCreateTag txn;
      txn.tag_name_ = tag_name;
      txn.tag_major_ = tag_id.major_;
      txn.tag_minor_ = tag_id.minor_;
      const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
      tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kBindName, txn);
    }
    return tag_id;
  }
  if (seed != nullptr) {
    // Adopt by REPLACING the map entry with a named copy — never by renaming
    // the live seed: tag_name_ is a heap string read lock-free by TagQuery
    // scans (the maps self-lock per operation only), and
    // assigning it on a live object corrupts the heap under a concurrent
    // reader (clone-scale malloc_consolidate abort). The copy carries the
    // seed's accounting (total_size_, put-stamped times); readers still
    // holding the old shared_ptr see a consistent nameless seed until they
    // re-fetch.
    TagInfo adopted = *seed;
    adopted.tag_name_ = tag_name;
    adopted.tag_id_ = tag_id;
    tag_info = adopted;
    tag_id_to_info_.insert_or_assign(tag_id,
                                     std::make_shared<TagInfo>(adopted));
  } else {
    // Keyed by our freshly generated unique id: no cross-task collision.
    tag_id_to_info_.insert_or_assign(tag_id,
                                     std::make_shared<TagInfo>(tag_info));
  }


  // WAL: log tag creation
  if (!tag_txn_logs_.empty()) {
    clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    TxnCreateTag txn;
    txn.tag_name_ = tag_name;
    txn.tag_major_ = tag_id.major_;
    txn.tag_minor_ = tag_id.minor_;
    tag_txn_logs_[wid % tag_txn_logs_.size()]->Log(TxnType::kCreateTag, txn);
  }

  return tag_id;
}

void Runtime::RebuildTagSearchIndexLocked() {
  // The index holds the names this container binds (#598): rebuilt from the
  // bindings after WAL/metadata restore, which insert them directly.
  tag_search_.Clear();
  std::vector<std::pair<std::string, TagId>> names;
  tag_name_to_id_.for_each([&](const std::string &name, const TagId &id) {
    names.emplace_back(name, id);
  });
  for (const auto &kv : names) tag_search_.Insert(kv.first, kv.second);
}

/**
 * Write a blob's access times as metadata-log entry type 6 (issue #796),
 * right after the blob's own record so restore can attach them by key. The
 * times are steady-clock in memory and wall-clock on disk, because the steady
 * clock restarts at boot. A new entry type for the same reason as types 2-4:
 * the log has no version header, so an older reader must stop loudly rather
 * than misparse the extra bytes.
 * @param ofs the metadata log being written
 * @param key the blob's composite key
 * @param blob_info the blob, held under its write token
 */
static void WriteBlobTimesEntry(std::ofstream &ofs, const std::string &key,
                                const BlobInfo &blob_info) {
  const uint8_t entry_type = 6;
  const uint32_t key_len = static_cast<uint32_t>(key.size());
  const clio::run::u64 times[3] = {SteadyToWallNs(blob_info.last_modified_),
                                   SteadyToWallNs(blob_info.last_read_),
                                   blob_info.access_count_};
  ofs.write(reinterpret_cast<const char *>(&entry_type), sizeof(entry_type));
  ofs.write(reinterpret_cast<const char *>(&key_len), sizeof(key_len));
  ofs.write(key.data(), key_len);
  ofs.write(reinterpret_cast<const char *>(times), sizeof(times));
}

/**
 * Write one blob's record to a metadata snapshot. The caller holds the blob's
 * write token: every change of a layout is made, and logged, under it.
 * @param ofs the snapshot being written
 * @param key the blob's composite key
 * @param blob_info the blob
 */
static void WriteBlobEntry(std::ofstream &ofs, const std::string &key,
                           const BlobInfo &blob_info) {
  // Entry type 2 == blob record carrying transform_flags_ (issue #818);
  // type 3 additionally carries droppable_. A NEW type each time rather
  // than an extra field on the previous one, because this log has no
  // version header: an old reader given an appended field would parse it
  // as block data and silently reconstruct garbage placement, whereas an
  // unknown entry type stops the restore loudly.
  //
  // droppable_ belongs here as well as in the WAL, which is truncated once
  // folded into this snapshot.
  uint8_t entry_type = 3;
  uint32_t key_len = static_cast<uint32_t>(key.size());
  uint32_t blob_name_len =
      static_cast<uint32_t>(blob_info.blob_name_.size());
  float score = blob_info.score_;
  uint32_t transform_flags = blob_info.transform_flags_;
  uint32_t droppable = blob_info.droppable_;
  int32_t compress_lib = blob_info.compress_lib_;
  int32_t compress_preset = blob_info.compress_preset_;
  clio::run::u64 trace_key = blob_info.trace_key_;
  uint32_t num_blocks = static_cast<uint32_t>(blob_info.blocks_.size());

  ofs.write(reinterpret_cast<const char *>(&entry_type),
            sizeof(entry_type));
  ofs.write(reinterpret_cast<const char *>(&key_len), sizeof(key_len));
  ofs.write(key.data(), key_len);
  ofs.write(reinterpret_cast<const char *>(&blob_name_len),
            sizeof(blob_name_len));
  ofs.write(blob_info.blob_name_.data(), blob_name_len);
  ofs.write(reinterpret_cast<const char *>(&score), sizeof(score));
  ofs.write(reinterpret_cast<const char *>(&transform_flags),
            sizeof(transform_flags));
  ofs.write(reinterpret_cast<const char *>(&droppable), sizeof(droppable));
  ofs.write(reinterpret_cast<const char *>(&compress_lib),
            sizeof(compress_lib));
  ofs.write(reinterpret_cast<const char *>(&compress_preset),
            sizeof(compress_preset));
  ofs.write(reinterpret_cast<const char *>(&trace_key), sizeof(trace_key));
  ofs.write(reinterpret_cast<const char *>(&num_blocks),
            sizeof(num_blocks));

  // Write per-block data
  for (const auto &block : blob_info.blocks_) {
    clio::run::u32 bdev_major = block.bdev_client_.pool_id_.major_;
    clio::run::u32 bdev_minor = block.bdev_client_.pool_id_.minor_;
    ofs.write(reinterpret_cast<const char *>(&bdev_major),
              sizeof(bdev_major));
    ofs.write(reinterpret_cast<const char *>(&bdev_minor),
              sizeof(bdev_minor));

    // Write target_query as raw bytes (POD-like struct)
    ofs.write(reinterpret_cast<const char *>(&block.target_query_),
              sizeof(clio::run::PoolQuery));

    clio::run::u64 offset = block.target_offset_;
    clio::run::u64 size = block.size_;
    ofs.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
    ofs.write(reinterpret_cast<const char *>(&size), sizeof(size));
  }
  WriteBlobTimesEntry(ofs, key, blob_info);
}

/**
 * Entry type 4 == one replica's layout (issue #886), written right
 * after its blob's record so restore can attach it to the
 * just-inserted BlobInfo. A NEW type for the same no-version-header
 * reason as type 2: an old reader stops loudly instead of parsing
 * replica blocks as the next entry.
 *
 * It MUST NOT be 3, which is what it was until this fix: 3 is already
 * the tag of the BLOB record written just above (droppable_ layout), and
 * the reader's blob branch accepts 1|2|3. Every replica record was
 * therefore parsed as a blob record, which desynchronised the whole
 * stream: the reader went on to interpret string bytes as binary fields
 * and produced garbage bdev pool ids (observed: 1936876912 == "pers",
 * 1650422899 == "st_b"). Those ids matched no registered target, so the
 * volatile-block filter -- which keeps a block when the target is
 * unknown -- failed OPEN and the DRAM primary survived a reboot, which
 * is exactly what cte_replication_persist_integration asserts against.
 * The replica branch in the reader was dead code for the same reason.
 * The snapshot MUST carry replicas —
 * FlushMetadata may truncate the WAL below, and the kExtendReplica
 * records being truncated are the only other place these layouts live.
 * Empty replicas are skipped; they hold nothing to restore and are
 * recreated lazily by the next replica write.
 * @param ofs the snapshot being written
 * @param key the blob's composite key
 * @param blob_info the blob, held under its write token
 * @return number of entries written
 */
static size_t WriteReplicaEntries(std::ofstream &ofs, const std::string &key,
                                  const BlobInfo &blob_info) {
  size_t entries = 0;
  const uint32_t key_len = static_cast<uint32_t>(key.size());
  for (size_t rep_i = 0; rep_i < blob_info.replicas_.size(); ++rep_i) {
    const Replica &rep = blob_info.replicas_[rep_i];
    if (rep.blocks_.empty()) {
      continue;
    }
    uint8_t rep_entry_type = 4;
    uint32_t rep_idx = static_cast<uint32_t>(rep_i + 1);
    uint32_t rep_name_len = static_cast<uint32_t>(rep.name_.size());
    float rep_score = rep.score_;
    uint32_t rep_flags = rep.flags_;
    uint32_t rep_num_blocks = static_cast<uint32_t>(rep.blocks_.size());
    ofs.write(reinterpret_cast<const char *>(&rep_entry_type),
              sizeof(rep_entry_type));
    ofs.write(reinterpret_cast<const char *>(&key_len), sizeof(key_len));
    ofs.write(key.data(), key_len);
    ofs.write(reinterpret_cast<const char *>(&rep_idx), sizeof(rep_idx));
    ofs.write(reinterpret_cast<const char *>(&rep_name_len),
              sizeof(rep_name_len));
    ofs.write(rep.name_.data(), rep_name_len);
    ofs.write(reinterpret_cast<const char *>(&rep_score),
              sizeof(rep_score));
    ofs.write(reinterpret_cast<const char *>(&rep_flags),
              sizeof(rep_flags));
    uint32_t rep_transform = rep.transform_flags_;
    float rep_min_score = rep.min_score_;
    ofs.write(reinterpret_cast<const char *>(&rep_transform),
              sizeof(rep_transform));
    ofs.write(reinterpret_cast<const char *>(&rep_min_score),
              sizeof(rep_min_score));
    ofs.write(reinterpret_cast<const char *>(&rep_num_blocks),
              sizeof(rep_num_blocks));
    for (const auto &block : rep.blocks_) {
      clio::run::u32 bdev_major = block.bdev_client_.pool_id_.major_;
      clio::run::u32 bdev_minor = block.bdev_client_.pool_id_.minor_;
      ofs.write(reinterpret_cast<const char *>(&bdev_major),
                sizeof(bdev_major));
      ofs.write(reinterpret_cast<const char *>(&bdev_minor),
                sizeof(bdev_minor));
      ofs.write(reinterpret_cast<const char *>(&block.target_query_),
                sizeof(clio::run::PoolQuery));
      clio::run::u64 offset = block.target_offset_;
      clio::run::u64 size = block.size_;
      ofs.write(reinterpret_cast<const char *>(&offset), sizeof(offset));
      ofs.write(reinterpret_cast<const char *>(&size), sizeof(size));
    }
    ++entries;
  }
  return entries;
}

clio::run::TaskResume Runtime::WriteBlobSnapshot(std::ofstream &ofs,
                                                 clio::run::u64 &count,
                                                 bool &complete) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  complete = true;
  {
    // Collect the blobs under a shared scan (shared_ptr keeps each alive),
    // then leave the map lock before awaiting anything -- holding a map lock
    // across a co_await is what deadlocks the single worker.
    using Entry = std::pair<std::string, std::shared_ptr<BlobInfo>>;
    std::vector<Entry> todo;
    tag_blob_name_to_info_.for_each(
        [&](const std::string &k, const std::shared_ptr<BlobInfo> &v) {
          if (v != nullptr) todo.emplace_back(k, v);
        },
        ctp::priv::ForEachLock::kShared);

    // A busy blob is passed over and tried again after the others, so one
    // wait covers all of them: a DelTag holds many tokens at once for
    // seconds. The time limit counts from the last blob written, so only a
    // blob that stays busy that long ends the snapshot.
    const clio::run::u64 wait_ms = SnapshotTokenWaitMs();
    clio::run::u64 progress_ms = SteadyNowMs();
    size_t since_yield = 0;
    while (!todo.empty()) {
      std::vector<Entry> busy;
      for (Entry &kv : todo) {
        // Give the worker back every kSnapshotYieldEvery blobs: a snapshot of
        // ~12k blobs ran 1-3 s straight on one worker every period, and the
        // requests queued behind it (a filesystem home's Closes) waited for
        // minutes (#1149).
        if (++since_yield >= kSnapshotYieldEvery) {
          since_yield = 0;
          // A delay > 0: yield(0) parks the task until a Future wakes it, and
          // nothing does -- the snapshot never finished.
          CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
        }
        BlobInfo &blob_info = *kv.second;
        // Own the token, do not just see it free: a put parked on it holds
        // nothing, and would empty the layout while it is written here.
        const clio::run::u64 tok = reinterpret_cast<clio::run::u64>(&kv);
        if (!blob_info.TryLockWrite(tok, "FlushMetadata", GetCurrentTimeNs())) {
          busy.push_back(std::move(kv));
          continue;
        }
        BlobWriteLockGuard guard(&blob_info, tok);
        WriteBlobEntry(ofs, kv.first, blob_info);
        count += 1 + WriteReplicaEntries(ofs, kv.first, blob_info);
        progress_ms = SteadyNowMs();
      }
      todo.swap(busy);
      if (todo.empty()) break;
      if (SteadyNowMs() - progress_ms >= wait_ms) {
        ReportBusyBlobs(todo);
        complete = false;
        if (!TestSnapshotTakesBusy()) break;
        for (Entry &kv : todo) {  // the control: as before #1673
          WriteBlobEntry(ofs, kv.first, *kv.second);
          count += 1 + WriteReplicaEntries(ofs, kv.first, *kv.second);
        }
        break;
      }
      CLIO_CO_AWAIT(clio::run::yield(kSnapshotTurnPollUs));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::ReportBusyBlobs(
    const std::vector<std::pair<std::string, std::shared_ptr<BlobInfo>>>
        &busy) {
  constexpr size_t kMaxNamed = 8;
  for (size_t i = 0; i < busy.size() && i < kMaxNamed; ++i) {
    const BlobInfo &info = *busy[i].second;
    const char *site = info.write_site_;
    HLOG(kError, "FlushMetadata: blob '{}' stayed busy (held by {} for {} ms); "
         "its layout may be mid-change ({} such blobs)", busy[i].first,
         site != nullptr ? site : "?",
         (GetCurrentTimeNs() - info.write_since_ns_) / 1e6, busy.size());
  }
}

clio::run::u64 Runtime::WalBytes() const {
  clio::run::u64 bytes = 0;
  for (const auto &log : blob_txn_logs_) {
    if (log) bytes += log->Size();
  }
  for (const auto &log : tag_txn_logs_) {
    if (log) bytes += log->Size();
  }
  return bytes;
}

/**
 * Test hook: CLIO_TEST_PERIODIC_SYNC_FILE names a file that gets one line per
 * periodic metadata flush: "sync" when it synced the logs, else "skip".
 * @param what the line
 */
static void TestNotePeriodicSync(const char *what) {
  static const char *path = std::getenv("CLIO_TEST_PERIODIC_SYNC_FILE");
  if (path == nullptr || path[0] == '\0') return;
  std::ofstream(path, std::ios::app) << what << "\n";
}

clio::run::TaskResume Runtime::SyncWalForFlush(bool periodic,
                                               clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (extent_hold_.sync_requested_.load()) {
    // Held extents over their limit (#1605) need a commit round to be freed:
    // a plain WAL sync does not release them. The round syncs the allocation
    // logs before the WAL itself.
    clio::run::u64 devs = 0;
    clio::run::u32 commit_rc = 0;
    CLIO_CO_AWAIT(CommitRound(devs, commit_rc));
    if (commit_rc != 0) rc = kSyncIoRc;
    CLIO_CO_RETURN;
  }
  // Asked on every run: a snapshot rewrites older shards as WAL4.
  if (periodic && !HasOpenWal3Shard()) {
    TestNotePeriodicSync("skip");
    CLIO_CO_RETURN;
  }
  if (periodic) TestNotePeriodicSync("sync");
  // Allocations before the WAL that names them (#1466).
  CLIO_CO_AWAIT(FlushTargetAllocLogs(rc));
  // The fsyncs block: off this worker (its lane keeps running).
  bool synced = false;
  CLIO_CO_AWAIT(RunOffWorker([this] { return SyncLogs(); }, synced));
  if (!synced) rc = kSyncIoRc;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushMetadata(clio::run::shared_ptr<FlushMetadataTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->entries_flushed_ = 0;

  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty() || IsVolatileCore()) {
    task->return_code_ = 0;
    CLIO_CO_RETURN;
  }

  // A failed WAL sync fails this flush, also when it ends early (#1443).
  clio::run::u32 wal_rc = 0;
  // Held from taking the snapshot turn to the end of this flush (#1666).
  SnapshotTurn turn;
  {
    CLIO_CO_AWAIT(SyncWalForFlush(task->IsPeriodic(), wal_rc));
    // The full snapshot below is compaction -- it costs a pass over every
    // blob, taking each one's write token -- so rebuild it only when the WAL
    // must be truncated, or when a change the WAL does not record is pending
    // and the last snapshot is old enough.
    const clio::run::u64 wal_bytes = WalBytes();
    const clio::run::u64 now_ms = SteadyNowMs();
    const clio::run::u64 last_ms = last_snapshot_ms_.load();
    const bool must_compact =
        wal_bytes > config_.performance_.transaction_log_capacity_bytes_;
    // #1312: a WAL far past its capacity means snapshots are not completing
    // (nothing else truncates it), and every restart replays all of it into
    // memory. Say so at error level -- embedders run at kError -- at most
    // once a minute.
    const clio::run::u64 cap = config_.performance_.transaction_log_capacity_bytes_;
    if (cap > 0 && wal_bytes > 4 * cap &&
        now_ms - last_wal_overflow_log_ms_ >= 60000) {
      last_wal_overflow_log_ms_ = now_ms;
      const clio::run::u64 done = last_snapshot_done_ms_.load();
      HLOG(kError,
           "FlushMetadata: metadata WAL is {} bytes, {}x its {}-byte "
           "capacity; last completed snapshot {} -- a snapshot is not "
           "finishing, so the WAL cannot be truncated",
           wal_bytes, wal_bytes / cap, cap,
           done == 0 ? std::string("never (this run)")
                     : std::to_string((now_ms - done) / 1000) + " s ago");
    }
    const bool unlogged_due =
        snapshot_dirty_.load() &&
        (last_ms == 0 || now_ms - last_ms >= kSnapshotMaxAgeMs);
    // An explicit (one-shot) flush always writes the snapshot: callers ask
    // for one. Only the periodic task may skip it.
    const bool have_wal = !blob_txn_logs_.empty();
    if (have_wal && task->IsPeriodic() && !must_compact && !unlogged_due) {
      task->return_code_ = wal_rc;
      CLIO_CO_RETURN;
    }
    // One snapshot at a time (#1666): every snapshot is built in the same
    // temp file, and one that truncates it under another can let that other
    // publish a mix of both and compact the WAL against it. The periodic
    // flush skips its turn (the next period retries); a flush someone asked
    // for waits, and reports its own snapshot's outcome.
    if (!TestNoSnapshotGuard()) {
      if (snapshot_busy_.exchange(true, std::memory_order_acq_rel)) {
        if (task->IsPeriodic()) {
          task->return_code_ = wal_rc;
          CLIO_CO_RETURN;
        }
        while (snapshot_busy_.exchange(true, std::memory_order_acq_rel)) {
          CLIO_CO_AWAIT(clio::run::yield(kSnapshotTurnPollUs));
        }
      }
      turn.busy = &snapshot_busy_;
    }
    snapshot_dirty_.store(false);  // changes after this point set it again
    last_snapshot_ms_.store(now_ms);
  }

  try {
    namespace fs = std::filesystem;
    fs::create_directories(fs::path(log_path).parent_path());

    bool snapshot_complete = false;  // false past the blobs: test only
    const clio::run::u64 now_snapshot_ms = SteadyNowMs();
    // Every WAL record up to here has already been applied in memory, so the
    // snapshot below contains it; records logged while the snapshot is being
    // built (it yields on write tokens) might not be, and must survive the
    // WAL truncation that follows.
    const clio::run::u64 snapshot_seq = next_wal_seq_.load();
    const auto snapshot_t0 = std::chrono::steady_clock::now();

    // Build the snapshot beside the live one and swap it in durably: writing
    // the live file in place left a truncated snapshot -- and the blobs only
    // it recorded lost -- whenever the process died mid-flush.
    const std::string tmp_path = log_path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      HLOG(kError, "FlushMetadata: Failed to open log file: {}", tmp_path);
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    // TagInfo entries (entry_type 5: name + total_size + aliases; see
    // RestoreMetadataFromLog -- carrying aliases_ here is what lets a hard
    // link survive a restart even when the WAL that recorded it has since
    // been compacted into this snapshot), then each tag's xattr section
    // (entry_type 7), then the name bindings this container holds
    // (entry_type 8). All are written outside the maps' locks, yielding.
    {
      size_t n = 0;
      CLIO_CO_AWAIT(WriteTagSnapshot(ofs, n));
      task->entries_flushed_ += n;
    }

    // Every blob, each under its write token. A blob whose token cannot be
    // had may be mid-change: a put moves a replica's layout out while it
    // writes, a delete merges the replicas into the primary. Its last logged
    // layout may be only in the snapshot this one would replace, so then
    // this one is abandoned (#1673): the old snapshot and the whole WAL stay
    // authoritative, whoever holds the token and however long. A wedged
    // holder thus keeps the WAL growing, which the errors here say.
    {
      bool complete = false;
      CLIO_CO_AWAIT(WriteBlobSnapshot(ofs, task->entries_flushed_, complete));
      snapshot_complete = complete;
      if (!complete && !TestSnapshotTakesBusy()) {
        ofs.close();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        // Retry at the next period, not after kSnapshotMaxAgeMs.
        snapshot_dirty_.store(true);
        last_snapshot_ms_.store(0);
        HLOG(kError, "FlushMetadata: snapshot abandoned after {} ms; the "
             "previous one and the WAL ({} bytes) stay authoritative "
             "(abandoned {}, completed {} since the start)",
             SteadyNowMs() - now_snapshot_ms, WalBytes(),
             snapshots_abandoned_.fetch_add(1) + 1, snapshots_done_.load());
        task->return_code_ = kSnapshotBusyRc;
        CLIO_CO_RETURN;
      }
    }
    // Last: the seq it covers (#1646).
    if (snapshot_complete) {
      ofs.write(reinterpret_cast<const char *>(&kSnapCoveredSeqEntry), 1);
      ofs.write(reinterpret_cast<const char *>(&snapshot_seq),
                sizeof(snapshot_seq));
    }
    // The snapshot names blocks too: their data and allocations must be
    // durable before it is (#1466, #1615). A commit round does both, and
    // its cut is past snapshot_seq, so the records the snapshot replaces
    // are committed too.
    {
      clio::run::u64 synced_devs = 0;
      clio::run::u32 commit_rc = 0;
      CLIO_CO_AWAIT(CommitRound(synced_devs, commit_rc));
      if (commit_rc != 0) {
        HLOG(kError, "FlushMetadata: commit round failed (rc {}); not "
             "publishing snapshot {}", commit_rc, log_path);
        task->return_code_ = commit_rc;
        CLIO_CO_RETURN;
      }
    }
    if (const clio::run::u64 pause_ms = TestSnapshotPauseMs()) {
      const clio::run::u64 until = SteadyNowMs() + pause_ms;
      while (SteadyNowMs() < until) {
        CLIO_CO_AWAIT(clio::run::yield(kSnapshotTurnPollUs));
      }
    }
    ofs.close();
    TestKillPoint("core_snapshot_unpublished");
    bool replaced = false;
    if (!ofs.fail()) {
      CLIO_CO_AWAIT(RunOffWorker(
          [&tmp_path, &log_path] {
            return TransactionLog::DurableReplace(tmp_path, log_path);
          },
          replaced));
    }
    if (!replaced) {
      HLOG(kError, "FlushMetadata: could not write snapshot {}; the previous "
           "snapshot and the WAL stay authoritative", log_path);
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    TestKillPoint("core_snapshot_published");
    // WAL: sync and compact transaction logs after snapshot
    if (!blob_txn_logs_.empty()) {
      // The snapshot's commit round above released what was held.
      bool synced = false;
      CLIO_CO_AWAIT(RunOffWorker([this] { return SyncLogs(); }, synced));
      if (!synced) wal_rc = kSyncIoRc;  // #1443
      const clio::run::u64 total_wal_size = WalBytes();
      if (snapshot_complete &&
          (total_wal_size >
               config_.performance_.transaction_log_capacity_bytes_ ||
           HasOpenWal3Shard())) {
        // A shard an older build wrote is rewritten as WAL4 now that a
        // snapshot covers its records, whatever the WAL's size.
        bool truncated = false;
        CLIO_CO_AWAIT(RunOffWorker(
            [this, snapshot_seq] {
              // The commit file first (#1615): it keeps its newest complete
              // commit point, which names no shard, so no record is left
              // that names a seq the truncation removes.
              commit_log_.Compact();
              for (auto &log : blob_txn_logs_) {
                if (log) log->TruncateThrough(snapshot_seq);
              }
              for (auto &log : tag_txn_logs_) {
                if (log) log->TruncateThrough(snapshot_seq);
              }
              return true;
            },
            truncated));
        (void)truncated;
        HLOG(kDebug, "FlushMetadata: Truncated WAL files (was {} bytes)",
             total_wal_size);
      }
    }

    last_snapshot_done_ms_.store(SteadyNowMs());
    snapshots_done_.fetch_add(1);
    task->return_code_ = wal_rc;
    const double snapshot_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - snapshot_t0).count();
    // A full snapshot runs every flush_metadata_period_ms and takes every
    // blob's write token in turn; when it costs on the order of the period it
    // competes with foreground I/O the whole time. Say so.
    if (snapshot_ms > kSlowSnapshotMs) {
      HLOG(kWarning, "FlushMetadata: snapshot of {} entries took {} ms "
           "(period {} ms)", task->entries_flushed_,
           static_cast<clio::run::u64>(snapshot_ms),
           config_.performance_.flush_metadata_period_ms_);
    }
    HLOG(kDebug, "FlushMetadata: Flushed {} entries to {}",
         task->entries_flushed_, log_path);
  } catch (const std::exception &e) {
    HLOG(kError, "FlushMetadata: Exception: {}", e.what());
    task->return_code_ = 99;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushData(clio::run::shared_ptr<FlushDataTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // A core is uniform in durability (config validation), so "flush" no
  // longer means moving bytes to another tier: it means making what this
  // core already accepted durable -- sync every non-volatile device, then
  // the WAL. A volatile core has neither, so this is a no-op there.
  task->bytes_flushed_ = 0;
  task->blobs_flushed_ = 0;
  task->return_code_ = 0;
  {
    clio::run::u64 synced = 0;
    clio::run::u32 rc = 0;
    CLIO_CO_AWAIT(CommitRound(synced, rc));
    task->return_code_ = rc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

size_t Runtime::ReorgBand(float score) {
  const float s = std::min(std::max(score, 0.0f), 1.0f);
  return std::min(static_cast<size_t>(s * kReorgBands), kReorgBands - 1);
}

bool Runtime::ReorgBandBackingOff(float score) {
  ReorgBandState &b = reorg_bands_[ReorgBand(score)];
  const clio::run::u64 until = b.until_ns_.load(std::memory_order_relaxed);
  if (until == 0 || GetCurrentTimeNs() >= until) return false;
  b.skipped_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

clio::run::u64 Runtime::NoteReorgNoRoom(float score) {
  ReorgBandState &b = reorg_bands_[ReorgBand(score)];
  const clio::run::u64 now = GetCurrentTimeNs();
  b.until_ns_.store(now + kReorgBackoffMs * 1000000ull,
                    std::memory_order_relaxed);
  // One warning per band per backoff window, carrying what it skipped.
  clio::run::u64 last = b.logged_ns_.load(std::memory_order_relaxed);
  if (now < last + kReorgBackoffMs * 1000000ull ||
      !b.logged_ns_.compare_exchange_strong(last, now)) {
    return kReorgNoLog;
  }
  return b.skipped_.exchange(0, std::memory_order_relaxed);
}

void Runtime::LogBlobLayout(const TagId &tag_id, const std::string &blob_name,
                            const BlobInfo &blob_info) {
  if (blob_txn_logs_.empty()) return;
  clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
  TxnExtendBlob txn;
  txn.tag_major_ = tag_id.major_;
  txn.tag_minor_ = tag_id.minor_;
  txn.blob_name_ = blob_name;
  for (const auto &blk : blob_info.blocks_) {
    TxnExtendBlobBlock tb;
    tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
    tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
    tb.target_query_ = blk.target_query_;
    tb.target_offset_ = blk.target_offset_;
    tb.size_ = blk.size_;
    txn.new_blocks_.push_back(tb);
  }
  blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendBlob, txn);
}

std::vector<WalBlockKey> Runtime::WalLayoutKeys(
    const clio::run::priv::vector<BlobBlock> &blocks) {
  std::vector<WalBlockKey> keys;
  keys.reserve(blocks.size());
  for (const auto &blk : blocks) {
    WalBlockKey k;
    k.bdev_major_ = blk.bdev_client_.pool_id_.major_;
    k.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
    k.target_offset_ = blk.target_offset_;
    k.size_ = blk.size_;
    keys.push_back(k);
  }
  return keys;
}

size_t Runtime::FirstChangedBlock(const std::vector<WalBlockKey> &before,
                                  const clio::run::priv::vector<BlobBlock> &after) {
  const size_t n = std::min(before.size(), after.size());
  for (size_t i = 0; i < n; ++i) {
    const WalBlockKey &b = before[i];
    const BlobBlock &a = after[i];
    if (b.bdev_major_ != a.bdev_client_.pool_id_.major_ ||
        b.bdev_minor_ != a.bdev_client_.pool_id_.minor_ ||
        b.target_offset_ != a.target_offset_ || b.size_ != a.size_) {
      return i;
    }
  }
  return n;
}

void Runtime::LogPutLayout(const TagId &tag_id, const std::string &blob_name,
                           const BlobInfo &blob_info, size_t first,
                           clio::run::u64 wall_ns) {
  if (blob_txn_logs_.empty()) return;
  const clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
  TransactionLog *log = blob_txn_logs_[wid % blob_txn_logs_.size()].get();
  const auto to_txn_block = [](const BlobBlock &blk) {
    TxnExtendBlobBlock tb;
    tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
    tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
    tb.target_query_ = blk.target_query_;
    tb.target_offset_ = blk.target_offset_;
    tb.size_ = blk.size_;
    return tb;
  };
  const auto &blocks = blob_info.blocks_;
  first = std::min(first, blocks.size());
  if (first == 0 || TailWalDisabled()) {
    TxnExtendBlob txn;
    txn.wall_ns_ = wall_ns;
    txn.tag_major_ = tag_id.major_;
    txn.tag_minor_ = tag_id.minor_;
    txn.blob_name_ = blob_name;
    txn.new_blocks_.reserve(blocks.size());
    for (const auto &blk : blocks) txn.new_blocks_.push_back(to_txn_block(blk));
    log->Log(TxnType::kExtendBlob, txn);
    return;
  }
  TxnExtendBlobTail txn;
  txn.wall_ns_ = wall_ns;
  txn.tag_major_ = tag_id.major_;
  txn.tag_minor_ = tag_id.minor_;
  txn.blob_name_ = blob_name;
  txn.first_ = static_cast<clio::run::u32>(first);
  for (size_t i = 0; i < first; ++i) txn.prefix_bytes_ += blocks[i].size_;
  txn.blocks_.reserve(blocks.size() - first);
  for (size_t i = first; i < blocks.size(); ++i) {
    txn.blocks_.push_back(to_txn_block(blocks[i]));
  }
  log->Log(TxnType::kExtendBlobTail, txn);
}

clio::run::TaskResume Runtime::SyncTag(
    clio::run::shared_ptr<SyncTagTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->deferred_ = 0;
  task->blobs_moved_ = 0;
  task->bdevs_synced_ = 0;
  task->containers_ = 1;
  task->verdict_open_ = 0;
  task->return_code_ = 0;
  auto *liveness_ipc = CLIO_IPC;
  task->liveness_change_ns_ = liveness_ipc->LastLivenessChangeNs();
  // The latest peer death as an AGE on this node's clock (liveness_age_ns_),
  // stamped on every way out: as late as possible, so a death declared
  // while this sync ran counts and the caller's receive time minus the age
  // is off only by the reply's transit.
  struct LivenessAgeStamp {
    SyncTagTask *t;
    ~LivenessAgeStamp() {
      auto *ipc = CLIO_IPC;
      // Asked first: a verdict withdrawn in between only costs one more ask.
      t->verdict_open_ = ipc->DeathVerdictOpen() ? 1 : 0;
      t->liveness_age_ns_ = ipc->LivenessAgeNs();
    }
  } liveness_age_stamp{task.get()};
  if (config_.performance_.fsync_deferred_) {
    task->deferred_ = 1;  // durability is the write-back cache's job
    CLIO_CO_RETURN;
  }
  // Every put has written its bytes to the device and its WAL record to the
  // kernel before it returned: no process can take them along when it dies.
  if ((task->sync_flags_ & kSyncHandOver) != 0) CLIO_CO_RETURN;
  const TagId tag = task->tag_id_;
  // A commit round: every non-volatile device, then the WAL and a commit
  // record (#1615). Only the tag's own devices used to be synced, but the
  // commit record vouches for every record below its cut, whichever tag it
  // names; after a power loss replay keeps only records a commit covers.
  clio::run::u64 synced = 0;
  clio::run::u32 rc = 0;
  CLIO_CO_AWAIT(CommitRound(synced, rc));
  task->bdevs_synced_ = synced;
  if (rc != 0) {
    task->return_code_ = kSyncIoRc;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "SyncTag {}.{}: {} device(s) synced",
       tag.major_, tag.minor_, task->bdevs_synced_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ListLocalBlobs(
    clio::run::shared_ptr<ListLocalBlobsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->tag_ids_.clear();
  task->blob_names_.clear();
  task->return_code_ = 0;
  try {
    const std::regex pattern(task->blob_regex_.str());
    tag_blob_name_to_info_.for_each(
        [&](const std::string &key, const std::shared_ptr<BlobInfo> &info) {
          TagId tag;
          std::string name;
          if (!SplitBlobKey(key, &tag, &name)) return;
          if (!std::regex_match(name, pattern)) return;
          if (!ServesBlob(*info, tag, name)) return;
          task->tag_ids_.push_back(
              (static_cast<clio::run::u64>(tag.major_) << 32) | tag.minor_);
          task->blob_names_.push_back(name);
        },
        ctp::priv::ForEachLock::kShared);
  } catch (const std::exception &e) {
    HLOG(kError, "ListLocalBlobs: bad pattern '{}': {}",
         task->blob_regex_.str(), e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Read-only per-blob placement and access snapshot (Method::kListBlobStats).
 *
 * The slice filter hashes the composite blob key, the same partition the
 * data reorganizer's replicas used before this verb existed, so a set of
 * `num_shards_` callers still covers the blob space disjointly. Blobs with no
 * blocks, or with both access timestamps still zero, are skipped: the first
 * is nothing to move, the second has not been stamped yet (#792).
 * @param task Output vectors are filled one entry per matching blob
 */
clio::run::TaskResume Runtime::ListBlobStats(
    clio::run::shared_ptr<ListBlobStatsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->tag_ids_.clear();
  task->tag_names_.clear();
  task->blob_names_.clear();
  task->scores_.clear();
  task->last_modified_.clear();
  task->last_read_.clear();
  task->access_counts_.clear();
  task->sizes_.clear();
  task->return_code_ = 0;
  const clio::run::u32 num_shards = std::max(1u, task->num_shards_);
  const clio::run::u32 shard_id = task->shard_id_;
  std::hash<std::string> hasher;
  tag_blob_name_to_info_.for_each(
      [&](const std::string &key, const std::shared_ptr<BlobInfo> &info_sp) {
        const BlobInfo &info = *info_sp;
        if (info.blocks_.empty()) return;
        if (info.last_modified_ == 0 && info.last_read_ == 0) return;
        if (num_shards > 1 && (hasher(key) % num_shards) != shard_id) return;
        TagId tag_id;
        std::string blob_name;
        if (!SplitBlobKey(key, &tag_id, &blob_name)) return;
        // Missing tags (deleted mid-round) leave the name empty: the stat is
        // still true, only the name is unknown.
        std::string tag_name;
        if (tag_id_to_info_.contains(tag_id)) {
          std::shared_ptr<TagInfo> ti = tag_id_to_info_.get(tag_id);
          if (ti) tag_name = ti->tag_name_.str();
        }
        task->tag_ids_.push_back(
            (static_cast<clio::run::u64>(tag_id.major_) << 32) | tag_id.minor_);
        task->tag_names_.push_back(std::move(tag_name));
        task->blob_names_.push_back(std::move(blob_name));
        task->scores_.push_back(info.score_);
        task->last_modified_.push_back(info.last_modified_);
        task->last_read_.push_back(info.last_read_);
        task->access_counts_.push_back(info.access_count_);
        task->sizes_.push_back(info.GetTotalSize());
      },
      ctp::priv::ForEachLock::kShared);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SyncAllDevices(clio::run::u64 &synced,
                                              clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  synced = 0;
  std::vector<std::pair<clio::run::PoolId, clio::run::PoolQuery>> devices;
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    for (const auto &t : target_list_) {
      if (t.persistence_level_ ==
          clio::run::bdev::PersistenceLevel::kVolatile) {
        continue;
      }
      devices.emplace_back(t.bdev_client_.pool_id_, t.target_query_);
    }
  }
  std::vector<clio::run::Future<clio::run::bdev::SyncTask>> futs;
  futs.reserve(devices.size());
  for (const auto &d : devices) {
    clio::run::bdev::Client bdev(d.first);
    futs.push_back(bdev.AsyncSync(d.second));
  }
  for (auto &f : futs) {
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() != 0) rc = 1;
    ++synced;
  }
  {
    // Test hook: while the file CLIO_TEST_FAIL_DEVICE_SYNC names exists,
    // every device sync fails, slowly (300 ms), so that concurrent fsyncs
    // pile up behind a failing round.
    static const std::string fail_flag =
        ctp::SystemInfo::Getenv("CLIO_TEST_FAIL_DEVICE_SYNC");
    if (!fail_flag.empty() && std::filesystem::exists(fail_flag)) {
      CLIO_CO_AWAIT(clio::run::yield(300000.0));
      rc = 1;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::TakeCommitCut(std::vector<CommitShardSeq> *shards) {
  // With every shard's appends held, every seq handed out so far belongs to
  // a record already written (seq assignment and write share the lock).
  std::vector<std::unique_lock<std::mutex>> held;
  held.reserve(blob_txn_logs_.size() + tag_txn_logs_.size());
  auto hold = [&](auto &logs, uint32_t odd) {
    for (size_t i = 0; i < logs.size(); ++i) {
      if (!logs[i]) continue;
      held.push_back(logs[i]->HoldAppends());
      const clio::run::u64 tail = logs[i]->UnsyncedSeqLocked();
      if (shards != nullptr && tail != 0) {
        shards->push_back({static_cast<uint32_t>(2 * i) + odd, tail});
      }
    }
  };
  hold(blob_txn_logs_, 0);
  hold(tag_txn_logs_, 1);
  return next_wal_seq_.load() + 1;
}

void Runtime::EndCommitPauseIfQuiet() {
  const clio::run::u64 now = SteadyNowMs();
  const clio::run::u64 bytes = bytes_since_commit_.load();
  if (commit_seen_bytes_.exchange(bytes) != bytes) {
    commit_moved_ms_.store(now);
  } else if (now >= commit_moved_ms_.load() + kCommitQuietMs) {
    group_commit_.EndPause();
  }
}

clio::run::TaskResume Runtime::CommitRound(clio::run::u64 &synced,
                                           clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // The first round to start after this call covers it (GroupCommit).
    const clio::run::u64 need = group_commit_.Arrive();
    while (true) {
      const GroupCommit::Step step = group_commit_.Poll(need, rc, synced);
      if (step == GroupCommit::Step::kDone) break;
      if (step == GroupCommit::Step::kWait) {
        EndCommitPauseIfQuiet();
        CLIO_CO_AWAIT(clio::run::yield(kCommitWaitPollUs));
        continue;
      }
      // Leading. If this coroutine is destroyed mid-round, the guard gives
      // the round up so that the waiters lead a new one.
      struct LeadGuard {
        GroupCommit *gc;
        bool finished = false;
        ~LeadGuard() {
          if (!finished) gc->Abandon();
        }
      } guard{&group_commit_};
      clio::run::u64 round_synced = 0;
      clio::run::u32 round_rc = 0;
      const clio::run::u64 start_ms = SteadyNowMs();
      const clio::run::u64 since_ms =
          start_ms - commit_started_ms_.exchange(start_ms);
      const clio::run::u64 bytes = bytes_since_commit_.exchange(0);
      CLIO_CO_AWAIT(RunCommitRound(round_synced, round_rc));
      guard.finished = true;
      commit_moved_ms_.store(SteadyNowMs());
      group_commit_.Finish(
          round_rc, round_synced,
          CommitPause(bytes, since_ms, SteadyNowMs() - start_ms));
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RunCommitRound(clio::run::u64 &synced,
                                              clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  synced = 0;
  {
    // 1. The cut: every record below it is written. 2. All at once, so that
    // the drive can merge the flushes: the devices (the data those records
    // name, and its allocations, #1466) and the WAL shards. 3. The cut in the
    // commit file. After a power loss the records no commit covers are
    // dropped, so none can name data or space that did not become durable.
    // Shards in the old WAL3 format are never cut: with one open, the WAL
    // waits for the devices.
    //
    // Held extents (#1605) are released here and nowhere else. A record that
    // drops an extent is final only once a commit record covers it: after a
    // reboot the records past the commit point are cut, and the layout they
    // replaced comes back naming that extent. So a periodic WAL sync must not
    // release them; the round's commit record does. The plan is taken before the cut: the
    // records dropping its extents are written, so they are below it.
    const ExtentHold::Plan plan = extent_hold_.Take();
    ReleaseGuard release_guard{extent_hold_};
    extent_hold_.sync_requested_.store(false);
    std::vector<CommitShardSeq> tails;
    const clio::run::u64 cut = TakeCommitCut(&tails);
    std::shared_ptr<LogSyncs> logs;
    if (!HasOpenWal3Shard()) logs = StartLogSyncs();
    clio::run::u32 dev_rc = 0;
    CLIO_CO_AWAIT(SyncAllDevices(synced, dev_rc));
    if (dev_rc != 0) {
      // No commit record: the data may not be durable.
      rc = kSyncIoRc;
      extent_hold_.PutBack(plan);
      CLIO_CO_RETURN;
    }
    // The data and allocations below the cut are durable now. Only after
    // this may a commit record for the cut be written (#1615).
    devices_synced_cut_.store(cut);
    if (logs == nullptr) logs = StartLogSyncs();
    bool committed = false;
    CLIO_CO_AWAIT(CommitLogs(cut, tails, logs, committed));
    if (!committed) {
      rc = kSyncIoRc;  // #1443
      extent_hold_.PutBack(plan);
      CLIO_CO_RETURN;
    }
    CLIO_CO_AWAIT(ReleaseHeldPlan(plan));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::AddCommitStep(
    const std::shared_ptr<clio::run::CommitStep> &step) {
  std::lock_guard<std::mutex> g(commit_steps_mu_);
  commit_steps_.push_back(step);
}

bool Runtime::RunCommitSteps() {
  std::vector<std::shared_ptr<clio::run::CommitStep>> steps;
  {
    std::lock_guard<std::mutex> g(commit_steps_mu_);
    commit_steps_.erase(
        std::remove_if(commit_steps_.begin(), commit_steps_.end(),
                       [](const auto &s) { return s->Closed(); }),
        commit_steps_.end());
    steps = commit_steps_;
  }
  for (const auto &s : steps) {
    if (!s->Run()) {
      HLOG(kError, "commit round: a step before the commit failed; no commit "
           "record written");
      return false;
    }
  }
  return true;
}

std::shared_ptr<Runtime::LogSyncs> Runtime::StartLogSyncs() {
  auto st = std::make_shared<LogSyncs>();
  std::vector<TransactionLog *> logs;
  for (auto &log : blob_txn_logs_) {
    if (log) logs.push_back(log.get());
  }
  for (auto &log : tag_txn_logs_) {
    if (log) logs.push_back(log.get());
  }
  st->left.store(logs.size());
  for (TransactionLog *log : logs) {
    sync_pool_.Submit([log, st] {
      if (!log->Sync()) st->ok.store(false);
      st->left.fetch_sub(1);
    });
  }
  return st;
}

clio::run::TaskResume Runtime::CommitLogs(
    clio::run::u64 cut, const std::vector<CommitShardSeq> &tails,
    std::shared_ptr<LogSyncs> logs, bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    ok = false;
    if (devices_synced_cut_.load() < cut) {
      // Never write a commit record whose data sync has not completed.
      HLOG(kError, "commit round: devices not synced through cut {}; no "
           "commit record written", cut);
      CLIO_CO_RETURN;
    }
    while (logs->left.load() != 0) {
      CLIO_CO_AWAIT(clio::run::yield(kCommitWaitPollUs));
    }
    if (!logs->ok.load()) CLIO_CO_RETURN;
    auto st = std::make_shared<LogSyncs>();
    st->left.store(1);
    CommitLog *commit_log = &commit_log_;
    sync_pool_.Submit([this, commit_log, cut, tails, st] {
      // The steps cover every change below the cut: they come after it.
      if (!RunCommitSteps() || !commit_log->Append(cut, tails)) {
        st->ok.store(false);
      }
      st->left.fetch_sub(1);
    });
    while (st->left.load() != 0) {
      CLIO_CO_AWAIT(clio::run::yield(kCommitWaitPollUs));
    }
    ok = st->ok.load();
    if (ok) {
      TestKillPoint("commit_logs_synced");
      commit_log_.MarkComplete(cut);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RunOffWorker(std::function<bool()> fn,
                                            bool &ok) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // Shared with the thread, which may outlive nothing: it is joined below.
    auto done = std::make_shared<std::atomic<bool>>(false);
    auto result = std::make_shared<bool>(false);
    std::thread th([fn = std::move(fn), done, result] {
      *result = fn();
      done->store(true, std::memory_order_release);
    });
    while (!done->load(std::memory_order_acquire)) {
      CLIO_CO_AWAIT(clio::run::yield(kOffWorkerPollUs));
    }
    th.join();
    ok = *result;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FlushTargetAllocLogs(clio::run::u32 &rc) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  std::vector<std::pair<clio::run::PoolId, clio::run::PoolQuery>> devices;
  {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    auto *pool_manager = CLIO_POOL_MANAGER;
    for (const auto &t : target_list_) {
      if (t.persistence_level_ ==
          clio::run::bdev::PersistenceLevel::kVolatile) {
        continue;
      }
      const clio::run::PoolId pid = t.bdev_client_.pool_id_;
      const clio::run::PoolInfo *info =
          pool_manager ? pool_manager->GetPoolInfo(pid) : nullptr;
      // Method ids differ between bdev modules: only a pool known to be the
      // plain bdev module gets bdev's FlushAllocLog.
      if (info == nullptr || info->chimod_name_ != "clio_bdev") continue;
      devices.emplace_back(pid, t.target_query_);
    }
  }
  std::vector<clio::run::Future<clio::run::bdev::FlushAllocLogTask>> futs;
  futs.reserve(devices.size());
  for (const auto &d : devices) {
    clio::run::bdev::Client bdev(d.first);
    futs.push_back(bdev.AsyncFlushAllocLog(d.second));
  }
  for (auto &f : futs) {
    CLIO_CO_AWAIT(f);
    if (f->GetReturnCode() != 0) rc = kSyncIoRc;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::RestoreMetadataFromLog() {
  restore_lost_blobs_ = 0;
  restore_lost_bytes_ = 0;
  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty()) {
    HLOG(kInfo, "RestoreMetadataFromLog: No metadata log path configured");
    return;
  }

  namespace fs = std::filesystem;
  if (!fs::exists(log_path)) {
    HLOG(kInfo, "RestoreMetadataFromLog: No log file found at {}", log_path);
    return;
  }

  std::ifstream ifs(log_path, std::ios::binary);
  // Stream state belongs to uninstrumented libstdc++.so: is_open(), peek() and
  // good() below all read bytes MSan never saw written.
  CTP_MSAN_UNPOISON_OBJ(ifs);
  if (!ifs.is_open()) {
    HLOG(kError, "RestoreMetadataFromLog: Failed to open log file: {}",
         log_path);
    NoteStoreIncomplete("the metadata snapshot");
    return;
  }

  clio::run::u32 max_minor = 0;
  clio::run::u32 tags_restored = 0;
  clio::run::u32 blobs_restored = 0;

  // Every length and count below comes off disk. A torn or corrupt log must
  // stop the restore with a message, never size a std::string or loop off a
  // garbage u32 -- that used to kill the daemon before it bound its port,
  // with nothing in the log (#725).
  std::error_code size_ec;
  const clio::run::u64 file_size =
      static_cast<clio::run::u64>(fs::file_size(log_path, size_ec));
  if (size_ec) {
    HLOG(kError, "RestoreMetadataFromLog: cannot stat {}: {}", log_path,
         size_ec.message());
    NoteStoreIncomplete("the metadata snapshot");
    return;
  }
  auto remaining = [&ifs, file_size]() -> clio::run::u64 {
    std::streamoff pos = ifs.tellg();
    if (pos < 0 || static_cast<clio::run::u64>(pos) > file_size) return 0;
    return file_size - static_cast<clio::run::u64>(pos);
  };
  bool damaged = false;
  auto corrupt = [&log_path, &ifs, &damaged](const char *what,
                                             clio::run::u64 value) {
    damaged = true;
    HLOG(kError,
         "RestoreMetadataFromLog: {} is corrupt near offset {} ({} = {}); "
         "keeping what was restored before it and ignoring the rest",
         log_path, static_cast<long long>(ifs.tellg()), what, value);
  };
  // Every read goes through here: libstdc++.so copies the bytes into place
  // where MSan cannot see it, so the bytes actually read -- and the stream
  // state that says how many -- are marked initialized right after.
  auto read_raw = [&ifs](char *dst, std::streamsize n) {
    ifs.read(dst, n);
    CTP_MSAN_UNPOISON_OBJ(ifs);
    CTP_MSAN_UNPOISON(dst, static_cast<size_t>(ifs.gcount()));
  };
  // Length-prefixed string, bounded by the bytes left in the file.
  auto read_str = [&](std::string &out, const char *what) -> bool {
    uint32_t len = 0;
    read_raw(reinterpret_cast<char *>(&len), sizeof(len));
    if (!ifs.good()) return false;
    if (len > remaining()) {
      corrupt(what, len);
      return false;
    }
    out.assign(len, '\0');
    read_raw(out.data(), len);
    return ifs.good();
  };
  // Serialized size of one block record: bdev ids, target query, offset, size.
  constexpr clio::run::u64 kBlockBytes =
      2 * sizeof(clio::run::u32) + sizeof(clio::run::PoolQuery) +
      2 * sizeof(clio::run::u64);
  bool stop = false;

  while (!stop && ifs.peek() != EOF) {
    uint8_t entry_type;
    read_raw(reinterpret_cast<char *>(&entry_type), sizeof(entry_type));
    if (!ifs.good()) break;

    if (entry_type == 0) {
      // TagInfo entry (legacy layout, no aliases -- see type 5).
      std::string tag_name;
      if (!read_str(tag_name, "tag name length")) break;
      TagId tag_id;
      read_raw(reinterpret_cast<char *>(&tag_id), sizeof(tag_id));
      clio::run::u64 total_size;
      read_raw(reinterpret_cast<char *>(&total_size), sizeof(total_size));

      if (!ifs.good()) break;

      // Populate maps
      tag_name_to_id_.insert_or_assign(tag_name, tag_id);
      TagInfo tag_info(tag_name, tag_id);
      tag_info.total_size_ = total_size;
      tag_id_to_info_.insert_or_assign(tag_id, std::make_shared<TagInfo>(tag_info));

      if (tag_id.minor_ >= max_minor) {
        max_minor = tag_id.minor_ + 1;
      }
      tags_restored++;

    } else if (entry_type == 5) {
      // TagInfo entry WITH aliases (issue: renames/hard links lost on
      // crash). FlushMetadata writes this type exclusively now; type 0 is
      // only read for a snapshot file left by an older binary.
      std::string tag_name;
      if (!read_str(tag_name, "tag name length")) break;
      TagId tag_id;
      read_raw(reinterpret_cast<char *>(&tag_id), sizeof(tag_id));
      clio::run::u64 total_size;
      read_raw(reinterpret_cast<char *>(&total_size), sizeof(total_size));
      uint32_t num_aliases;
      read_raw(reinterpret_cast<char *>(&num_aliases), sizeof(num_aliases));
      if (!ifs.good()) break;
      // Each alias costs at least its 4-byte length prefix.
      if (static_cast<clio::run::u64>(num_aliases) * sizeof(uint32_t) >
          remaining()) {
        corrupt("tag alias count", num_aliases);
        break;
      }
      std::vector<std::string> aliases;
      aliases.reserve(num_aliases);
      bool aliases_ok = true;
      for (uint32_t i = 0; i < num_aliases; ++i) {
        std::string alias;
        if (!read_str(alias, "tag alias length")) {
          aliases_ok = false;
          break;
        }
        aliases.push_back(alias);
      }
      if (!aliases_ok) break;

      // The name list only: bindings are their owners' type-8 entries.
      TagInfo tag_info(tag_name, tag_id);
      tag_info.total_size_ = total_size;
      for (const auto &alias : aliases) {
        tag_info.aliases_.push_back(
            clio::run::priv::string(CLIO_PRIV_ALLOC, alias));
      }
      tag_id_to_info_.insert_or_assign(tag_id, std::make_shared<TagInfo>(tag_info));

      if (tag_id.minor_ >= max_minor) {
        max_minor = tag_id.minor_ + 1;
      }
      tags_restored++;

    } else if (entry_type == 1 || entry_type == 2 || entry_type == 3) {
      // BlobInfo entry. Type 1 is the pre-#818 layout with no transform_flags_;
      // type 2 carries it; type 3 additionally carries droppable_. All are
      // accepted so an existing metadata log still restores after an upgrade;
      // older layouts restore as non-droppable.
      const bool has_transform_flags = (entry_type >= 2);
      const bool has_droppable = (entry_type >= 3);
      std::string composite_key;
      if (!read_str(composite_key, "blob key length")) break;
      std::string blob_name;
      if (!read_str(blob_name, "blob name length")) break;

      float score;
      read_raw(reinterpret_cast<char *>(&score), sizeof(score));
      uint32_t transform_flags = 0;
      uint32_t droppable = 0;
      if (has_transform_flags) {
        read_raw(reinterpret_cast<char *>(&transform_flags),
                 sizeof(transform_flags));
      }
      if (has_droppable) {
        read_raw(reinterpret_cast<char *>(&droppable), sizeof(droppable));
      }
      int32_t compress_lib;
      read_raw(reinterpret_cast<char *>(&compress_lib), sizeof(compress_lib));
      int32_t compress_preset;
      read_raw(reinterpret_cast<char *>(&compress_preset),
               sizeof(compress_preset));
      clio::run::u64 trace_key;
      read_raw(reinterpret_cast<char *>(&trace_key), sizeof(trace_key));
      uint32_t num_blocks;
      read_raw(reinterpret_cast<char *>(&num_blocks), sizeof(num_blocks));

      if (!ifs.good()) break;
      if (num_blocks * kBlockBytes > remaining()) {
        corrupt("blob block count", num_blocks);
        break;
      }

      size_t snap_volatile_dropped = 0;
      clio::run::u64 snap_lost_bytes = 0;
      BlobInfo blob_info;
      blob_info.blob_name_ = blob_name;
      blob_info.score_ = score;
      blob_info.compress_lib_ = compress_lib;
      blob_info.compress_preset_ = compress_preset;
      blob_info.trace_key_ = trace_key;
      blob_info.droppable_ = droppable;
      if (droppable != 0) {
        droppable_gen_.fetch_add(1, std::memory_order_relaxed);
      }
      if (has_transform_flags) {
        blob_info.transform_flags_ = transform_flags;
      } else if (compress_lib != 0) {
        // Legacy entry: the authoritative bit did not exist when this log was
        // written, so compress_lib_ is the only evidence available. Treat it as
        // "transformed" -- it over-reports (it is also set when compression was
        // attempted but not applied), and over-reporting only costs the direct-
        // read fast path, whereas under-reporting hands back codec bytes.
        blob_info.MarkTransformed(kBlobTransformCompressed);
      }

      // Read per-block data
      for (uint32_t i = 0; i < num_blocks; i++) {
        clio::run::u32 bdev_major, bdev_minor;
        read_raw(reinterpret_cast<char *>(&bdev_major), sizeof(bdev_major));
        read_raw(reinterpret_cast<char *>(&bdev_minor), sizeof(bdev_minor));

        // Read target_query as raw bytes (POD-like struct)
        clio::run::PoolQuery target_query;
        read_raw(reinterpret_cast<char *>(&target_query),
                 sizeof(clio::run::PoolQuery));

        clio::run::u64 offset, size;
        read_raw(reinterpret_cast<char *>(&offset), sizeof(offset));
        read_raw(reinterpret_cast<char *>(&size), sizeof(size));

        if (!ifs.good()) break;

        // Filter by persistence level: skip volatile blocks
        clio::run::PoolId bdev_pool_id(bdev_major, bdev_minor);
        bool is_volatile = false;
        {
          clio::run::ScopedCoRwReadLock read_lock(target_lock_);
          TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
          if (tinfo && tinfo->persistence_level_ ==
                           clio::run::bdev::PersistenceLevel::kVolatile) {
            is_volatile = true;
          }
        }
        if (is_volatile) ++snap_volatile_dropped;
        if (is_volatile || snap_lost_bytes != 0) {
          // Lost on restart, and so is every block after it (#1163). The
          // record is still consumed so the stream stays aligned.
          snap_lost_bytes += size;
          continue;
        }

        // Reconstruct block
        clio::run::bdev::Client bdev_client(bdev_pool_id);
        BlobBlock block(bdev_client, target_query, offset, size);
        blob_info.blocks_.push_back(block);
      }
      // blocks_ was rebuilt directly: resync the O(1) size cache, or every
      // restored blob reports GetTotalSize()==0 (a Debug build asserts) and
      // post-restart reads/rebuilds see empty blobs. The WAL-replay path
      // below already did this; the snapshot path forgot.
      blob_info.RecomputeTotalSize();
      blob_info.SetRestoreLoss(snap_lost_bytes);
      if (snap_lost_bytes != 0) {
        // As in WAL replay: what a restart lost (#1147, #1163), summarized.
        NoteRestoreLoss(snap_lost_bytes);
        HLOG(kDebug, "Metadata restore: blob {} lost {} volatile block(s), {} "
             "byte(s) after offset {}", composite_key, snap_volatile_dropped,
             snap_lost_bytes, blob_info.GetTotalSize());
      }

      tag_blob_name_to_info_.insert_or_assign(composite_key, std::make_shared<BlobInfo>(blob_info));
      BlobIndexAdd(composite_key);
      blobs_restored++;

    } else if (entry_type == 4) {
      // Replica layout (issue #886), attached to the blob whose record
      // FlushMetadata wrote just before it. Same volatile-block filter as the
      // primary restore.
      //
      // Tag 4, not 3: the blob branch above accepts 1|2|3, so while replicas
      // were written as 3 this branch was unreachable and every replica record
      // was misparsed as a blob (see the writer for the full consequence).
      std::string composite_key;
      if (!read_str(composite_key, "replica key length")) break;
      uint32_t rep_idx;
      read_raw(reinterpret_cast<char *>(&rep_idx), sizeof(rep_idx));
      std::string rep_name;
      if (!read_str(rep_name, "replica name length")) break;
      float rep_score;
      read_raw(reinterpret_cast<char *>(&rep_score), sizeof(rep_score));
      uint32_t rep_flags;
      read_raw(reinterpret_cast<char *>(&rep_flags), sizeof(rep_flags));
      uint32_t rep_transform;
      read_raw(reinterpret_cast<char *>(&rep_transform),
               sizeof(rep_transform));
      float rep_min_score;
      read_raw(reinterpret_cast<char *>(&rep_min_score),
               sizeof(rep_min_score));
      uint32_t num_blocks;
      read_raw(reinterpret_cast<char *>(&num_blocks), sizeof(num_blocks));

      if (!ifs.good()) break;
      if (num_blocks * kBlockBytes > remaining()) {
        corrupt("replica block count", num_blocks);
        break;
      }

      std::shared_ptr<BlobInfo> blob_info_ptr =
          tag_blob_name_to_info_.get(composite_key);
      Replica *rep = nullptr;
      if (blob_info_ptr && rep_idx > 0) {
        rep = blob_info_ptr->GetReplica(static_cast<int>(rep_idx),
                                        /*create=*/true);
        rep->name_ = rep_name;
        rep->score_ = rep_score;
        rep->flags_ = rep_flags;
        rep->transform_flags_ = rep_transform;
        rep->min_score_ = rep_min_score;
        rep->blocks_.clear();
        rep->total_size_cache_ = 0;
      }

      // Blocks must be consumed from the stream even when the blob lookup
      // failed — the record's bytes are in the file either way.
      for (uint32_t i = 0; i < num_blocks; i++) {
        clio::run::u32 bdev_major, bdev_minor;
        read_raw(reinterpret_cast<char *>(&bdev_major), sizeof(bdev_major));
        read_raw(reinterpret_cast<char *>(&bdev_minor), sizeof(bdev_minor));
        clio::run::PoolQuery target_query;
        read_raw(reinterpret_cast<char *>(&target_query),
                 sizeof(clio::run::PoolQuery));
        clio::run::u64 offset, size;
        read_raw(reinterpret_cast<char *>(&offset), sizeof(offset));
        read_raw(reinterpret_cast<char *>(&size), sizeof(size));
        if (!ifs.good()) break;
        if (rep == nullptr) continue;

        clio::run::PoolId bdev_pool_id(bdev_major, bdev_minor);
        bool is_volatile = false;
        {
          clio::run::ScopedCoRwReadLock read_lock(target_lock_);
          TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
          if (tinfo && tinfo->persistence_level_ ==
                           clio::run::bdev::PersistenceLevel::kVolatile) {
            is_volatile = true;
          }
        }
        if (is_volatile) {
          continue;  // Volatile data is lost on restart
        }

        clio::run::bdev::Client bdev_client(bdev_pool_id);
        BlobBlock block(bdev_client, target_query, offset, size);
        rep->blocks_.push_back(block);
        rep->total_size_cache_ += size;
      }

    } else if (entry_type == 6) {
      // A blob's access times (issue #796), attached to the blob whose record
      // FlushMetadata wrote just before it. Stored as wall clock; converted
      // back to this boot's steady clock.
      std::string composite_key;
      if (!read_str(composite_key, "blob times key length")) break;
      clio::run::u64 times[3];
      read_raw(reinterpret_cast<char *>(times), sizeof(times));
      if (!ifs.good()) break;
      std::shared_ptr<BlobInfo> blob_info_ptr =
          tag_blob_name_to_info_.get(composite_key);
      if (blob_info_ptr) {
        blob_info_ptr->last_modified_ = WallToSteadyNs(times[0]);
        blob_info_ptr->last_read_ = WallToSteadyNs(times[1]);
        blob_info_ptr->access_count_ = times[2];
      }

    } else if (entry_type == kSnapTagXattrEntry) {
      // One tag's xattr section: [TagId][u32 count]{[key][value]}*.
      TagId tag_id;
      ifs.read(reinterpret_cast<char *>(&tag_id), sizeof(tag_id));
      uint32_t count = 0;
      ifs.read(reinterpret_cast<char *>(&count), sizeof(count));
      if (!ifs.good()) break;
      // Each pair costs at least its two 4-byte length prefixes.
      if (static_cast<clio::run::u64>(count) * 2 * sizeof(uint32_t) >
          remaining()) {
        corrupt("tag xattr count", count);
        break;
      }
      std::vector<std::pair<std::string, std::string>> kvs(count);
      bool kvs_ok = true;
      for (auto &kv : kvs) {
        if (!read_str(kv.first, "tag xattr key length") ||
            !read_str(kv.second, "tag xattr value length")) {
          kvs_ok = false;
          break;
        }
      }
      if (!kvs_ok) break;
      RestoreTagXattrSection(tag_id, std::move(kvs));

    } else if (entry_type == kSnapNameBindEntry) {
      std::string name;
      if (!read_str(name, "name binding length")) break;
      TagId tag_id;
      read_raw(reinterpret_cast<char *>(&tag_id), sizeof(tag_id));
      if (!ifs.good()) break;
      tag_name_to_id_.insert_or_assign(name, tag_id);

    } else if (entry_type == kSnapNameVersionEntry) {
      std::string name;
      if (!read_str(name, "name version length")) break;
      clio::run::u64 ver = 0;
      read_raw(reinterpret_cast<char *>(&ver), sizeof(ver));
      if (!ifs.good()) break;
      RestoreNameVersion(name, ver);

    } else if (entry_type == kSnapCoveredSeqEntry) {
      clio::run::u64 covered = 0;
      read_raw(reinterpret_cast<char *>(&covered), sizeof(covered));
      if (!ifs.good()) break;
      snapshot_covered_seq_ = covered;

    } else if (entry_type == kSnapVersionEntry) {
      clio::run::u32 version[2] = {0, 0};  // checked before the restore
      read_raw(reinterpret_cast<char *>(version), sizeof(version));
      if (!ifs.good()) break;

    } else {
      corrupt("entry type", entry_type);
      stop = true;
    }
  }
  // The end of the file inside an entry (a clean end only sets eofbit).
  if (damaged || ifs.fail()) NoteStoreIncomplete("the metadata snapshot");

  ifs.close();

  // Update next_tag_id_minor_ to be past any restored tag IDs
  clio::run::u32 current_minor = next_tag_id_minor_.load();
  if (max_minor > current_minor) {
    next_tag_id_minor_.store(max_minor);
  }

  HLOG(kInfo, "RestoreMetadataFromLog: Restored {} tags and {} blobs from {}",
       tags_restored, blobs_restored, log_path);
  LogRestoreLoss("Metadata restore");
}

void Runtime::LogRestoreLoss(const char *what) {
  if (restore_lost_blobs_ == 0) return;
  // Reads into these bytes fail (kGetBlobIoErrorRc) until a put or a
  // replica heal rewrites them; the replication layer serves them from a
  // copy meanwhile (#1161).
  HLOG(kWarning, "{}: {} blob(s) lost {} byte(s) that lived on a volatile "
       "tier when this node went down; reads into them fail until they are "
       "rewritten or healed from a copy",
       what, restore_lost_blobs_, restore_lost_bytes_);
  restore_lost_blobs_ = 0;
  restore_lost_bytes_ = 0;
}

/**
 * Apply one WAL record during replay.
 * @param rec the record
 * @param max_minor highest tag minor seen so far (raised by tag records)
 * @param tags_replayed count of tag records applied
 * @param blobs_replayed count of blob records applied
 */
void Runtime::ApplyWalRecord(const WalRecord &rec, clio::run::u32 &max_minor,
                             clio::run::u32 &tags_replayed,
                             clio::run::u32 &blobs_replayed) {
  switch (rec.type_) {
    case TxnType::kCreateTag:
      ApplyWalCreateTag(rec.payload_, max_minor, tags_replayed);
      break;
    case TxnType::kDelTag:
      ApplyWalDelTag(rec.payload_, tags_replayed);
      break;
    case TxnType::kSetTagIdentity:
      ApplyWalSetTagIdentity(rec.payload_, tags_replayed);
      break;
    case TxnType::kBindName:
    case TxnType::kUnbindName:
      ApplyWalBindName(rec.payload_, rec.type_ == TxnType::kUnbindName);
      ++tags_replayed;
      break;
    case TxnType::kNameVersion:
      ApplyWalNameVersion(rec.payload_);
      break;
    case TxnType::kSetTagXattr:
      ApplyWalTagXattr(rec.payload_, false);
      break;
    case TxnType::kDelTagXattr:
      ApplyWalTagXattr(rec.payload_, true);
      break;
    case TxnType::kCreateNewBlob:
      ApplyWalCreateNewBlob(rec.payload_, blobs_replayed);
      break;
    case TxnType::kExtendBlob:
      ApplyWalExtendBlob(rec.payload_, blobs_replayed);
      break;
    case TxnType::kExtendBlobTail:
      ApplyWalExtendBlobTail(rec.payload_, blobs_replayed);
      break;
    case TxnType::kExtendReplica:
      ApplyWalExtendReplica(rec.payload_, blobs_replayed);
      break;
    case TxnType::kClearBlob:
      ApplyWalClearBlob(rec.payload_, blobs_replayed);
      break;
    case TxnType::kSetBlobTransform:
      ApplyWalSetBlobTransform(rec.payload_, blobs_replayed);
      break;
    case TxnType::kSetBlobDroppable:
      ApplyWalSetBlobDroppable(rec.payload_, blobs_replayed);
      break;
    case TxnType::kDelBlob:
      ApplyWalDelBlob(rec.payload_, blobs_replayed);
      break;
    default:
      break;
  }
}

void Runtime::ReplayTransactionLogs() {
  restore_lost_blobs_ = 0;
  restore_lost_bytes_ = 0;
  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty()) return;

  // Merge every shard of BOTH the tag and blob WALs into one list ordered by
  // each record's GLOBAL seq (TransactionLog::SetSeqCounter), then apply in
  // that true write order -- not shard-file order.
  //
  // Shards are per-WORKER (blob_txn_logs_[wid % N] / tag_txn_logs_[wid % N]),
  // NOT per-blob or per-tag: two records for the SAME blob (its primary
  // kExtendBlob and a later kExtendReplica from an async replication sweep,
  // say) can be logged by two different workers and so land in two
  // different shard files. The old code replayed shard 0 in full, then
  // shard 1, etc. -- if the NEWER record happened to land in the
  // lower-indexed shard, replaying shard order applied the OLDER, shorter
  // full-block-replacement record last and silently regressed the blob to a
  // stale layout (observed as a handful of bytes going missing/zero at
  // restart, non-deterministically, depending on worker scheduling). Sorting
  // the merged list by seq recovers the actual order the records were
  // written in, independent of which shard each one landed in.
  std::vector<WalRecord> all;
  std::vector<std::string> shard_paths;  // index = WalRecord::shard_
  // Which shards are WAL4: only their records are cut after a reboot
  // (#1615).
  std::vector<bool> shard_wal4;
  std::unordered_map<uint32_t, clio::run::u64> shard_max;
  for (const char *kind : {".tag.", ".blob."}) {
    for (size_t i = 0;; ++i) {
      std::string p = log_path + kind + std::to_string(i);
      if (!std::filesystem::exists(p)) break;
      const bool wal4 =
          TransactionLog::FileMagic(p) == TransactionLog::kWalMagic;
      TransactionLog loader;
      loader.Open(p, 0);
      std::vector<WalRecord> recs = loader.Load();
      loader.Close();
      for (auto &rec : recs) rec.shard_ = static_cast<int>(shard_paths.size());
      // The commit file names shards as blob i: 2i, tag i: 2i + 1.
      const uint32_t id = static_cast<uint32_t>(2 * i) +
                          (std::strcmp(kind, ".tag.") == 0 ? 1u : 0u);
      for (const auto &rec : recs) {
        shard_max[id] = std::max(shard_max[id], rec.seq_);
      }
      shard_wal4.push_back(wal4);
      for (auto &rec : recs) all.push_back(std::move(rec));
      shard_paths.push_back(p);
    }
  }
  // The commit point: the last commit record whose shards still hold the
  // seqs it names (#1615).
  std::vector<CommitRecord> commits;
  CommitLog::ReadAll(CommitFilePath(), commits);
  const clio::run::u64 committed =
      CommitLog::Committed(commits, [&shard_max](uint32_t id) {
        auto it = shard_max.find(id);
        return it == shard_max.end() ? clio::run::u64(0) : it->second;
      });
  // The newest commit may be of a round a power loss interrupted. The one
  // before it was complete: if a record it names is gone, and not because
  // the snapshot holds it, that shard was damaged. A snapshot of a build
  // that did not note what it holds (before #1646) cannot tell.
  std::error_code snap_ec;
  const bool can_tell = snapshot_covered_seq_ != 0 ||
                        !std::filesystem::exists(log_path, snap_ec);
  if (can_tell && commits.size() >= 2) {
    for (const auto &s : commits[commits.size() - 2].shards_) {
      auto it = shard_max.find(s.shard_);
      const clio::run::u64 have = it == shard_max.end() ? 0 : it->second;
      // A truncation drops the seq it covers itself, too.
      if (s.seq_ > snapshot_covered_seq_ && have < s.seq_) {
        NoteStoreIncomplete("the metadata log");
        break;
      }
    }
  }
  CutUncommittedAfterReboot(all, shard_wal4, shard_paths, committed);
  // The commit file is rewritten to this point naming no shard
  // (CommitLog::Open): make the shards it relies on durable first. A
  // killed run's records may be in the page cache only.
  for (size_t i = 0; i < shard_paths.size(); ++i) {
    if (shard_wal4[i] && !TransactionLog::FsyncPath(shard_paths[i])) {
      HLOG(kError, "WAL: cannot sync {} at restart", shard_paths[i]);
    }
  }
  open_commit_cut_ = committed;
  std::stable_sort(all.begin(), all.end(),
                   [](const WalRecord &a, const WalRecord &b) {
                     return a.seq_ < b.seq_;
                   });

  clio::run::u32 tags_replayed = 0;
  clio::run::u32 blobs_replayed = 0;
  clio::run::u32 max_minor = next_tag_id_minor_.load();
  clio::run::u64 max_seq = 0;

  // Load ends each shard at its first record that does not decode. A record
  // that decodes but fails to apply ends its shard the same way: applying the
  // shard's later records without it could build a state that never existed
  // (a delete without its create). Other shards replay on (#1616).
  std::vector<clio::run::u64> skipped(shard_paths.size(), 0);
  std::vector<bool> stopped(shard_paths.size(), false);
  // Records the snapshot already holds are skipped on every shard, open or
  // not (#1646): one a later run never truncated must not undo it. Test
  // hook, the control: CLIO_TEST_NO_COVERED_SEQ applies them, as before.
  if (!ctp::SystemInfo::Getenv("CLIO_TEST_NO_COVERED_SEQ").empty()) {
    snapshot_covered_seq_ = 0;
  }
  size_t covered = 0;
  for (const WalRecord &rec : all) {
    if (rec.seq_ > max_seq) max_seq = rec.seq_;
    if (rec.seq_ < snapshot_covered_seq_) {
      ++covered;
      continue;
    }
    const bool has_shard =
        rec.shard_ >= 0 && static_cast<size_t>(rec.shard_) < stopped.size();
    if (has_shard && stopped[rec.shard_]) {
      ++skipped[rec.shard_];
      continue;
    }
    try {
      ApplyWalRecord(rec, max_minor, tags_replayed, blobs_replayed);
    } catch (const std::exception &e) {
      HLOG(kError,
           "CTE WAL replay: {}: record seq {} type {} failed to apply ({}); "
           "this shard ends here",
           has_shard ? shard_paths[rec.shard_] : std::string("?"), rec.seq_,
           static_cast<int>(rec.type_), e.what());
      if (has_shard) {
        stopped[rec.shard_] = true;
        ++skipped[rec.shard_];
      }
    }
  }
  for (size_t i = 0; i < shard_paths.size(); ++i) {
    if (stopped[i]) {
      HLOG(kError, "CTE WAL replay: {}: {} records from the failed one on "
           "not applied", shard_paths[i], skipped[i]);
      // WAL3 and older have no checksums: there, one such record at the end
      // may be what a crash tore, as after any kill.
      if (shard_wal4[i] || skipped[i] > 1) {
        NoteStoreIncomplete("the metadata log");
      }
    }
  }

  // Phase 3: Recompute tag total_size_ from surviving blob bytes.
  //
  // A blob's PRIMARY blocks_ can be entirely gone at this point: clio-fs
  // (and any other write-through-to-RAM caller) puts every blob to the
  // volatile RAM tier first, and RestoreMetadataFromLog / the kExtendBlob
  // replay above already dropped every volatile block from blocks_ (that
  // data really did not survive the restart). blob_info.GetTotalSize()
  // therefore reports 0 for such a blob even when the replication chimod's
  // write-through gave it a fully durable REPLICA on a non-volatile target
  // -- replicas_ went through the SAME volatile filter (kExtendReplica /
  // the type-4 snapshot entries) and kept their blocks precisely because
  // they are not volatile. Summing GetTotalSize() alone zeroed every such
  // file's reported size on every restart (graceful or crash), even though
  // GetBlob's replica fallback (replication::Runtime::GetBlob) could still
  // serve the bytes. Fall back to the best surviving replica's size,
  // mirroring the same rule replication::Runtime::GetBlobSize already
  // applies at read time: only when the primary itself reports empty, not
  // when it merely differs from a replica (a genuinely partial primary
  // still wins as the freshest copy).
  //
  // ONE pass over the blobs. This used to scan every blob once per tag -- a
  // prefix compare for each (tag, blob) pair -- which is quadratic: clio-fs
  // makes every file and directory a tag, so a node holding tens of
  // thousands of files spent minutes here, inside Create, on one worker that
  // never yielded, and a whole-cluster restart could not come back.
  std::unordered_map<TagId, clio::run::u64> tag_totals;
  tag_blob_name_to_info_.for_each(
      [&tag_totals](const std::string &key,
                    const std::shared_ptr<BlobInfo> &blob_info_sp) {
        TagId tag;
        std::string name;
        if (!SplitBlobKey(key, &tag, &name)) return;
        const BlobInfo &blob_info = *blob_info_sp;
        clio::run::u64 blob_total = blob_info.GetTotalSize();
        if (blob_total == 0) {
          for (const auto &rep : blob_info.replicas_) {
            if (rep.total_size_cache_ > blob_total) {
              blob_total = rep.total_size_cache_;
            }
          }
        }
        tag_totals[tag] += blob_total;
      });
  tag_id_to_info_.for_each(
      [&tag_totals](const TagId &tag_id, std::shared_ptr<TagInfo> &tag_info_sp) {
        auto it = tag_totals.find(tag_id);
        tag_info_sp->total_size_ = it == tag_totals.end() ? 0 : it->second;
      });

  // Phase 4: Update next_tag_id_minor_
  clio::run::u32 current_minor = next_tag_id_minor_.load();
  if (max_minor > current_minor) {
    next_tag_id_minor_.store(max_minor);
  }

  // Phase 5: Reseed the global WAL sequence counter past everything just
  // replayed. The persistent blob_txn_logs_/tag_txn_logs_ shards are opened
  // (and wired to next_wal_seq_ via SetSeqCounter) right after this
  // function returns, so every record logged after this restart must sort
  // AFTER the highest seq seen here -- otherwise a fresh record could reuse
  // a seq an old, not-yet-compacted WAL record still holds, and the merge
  // sort in a FUTURE replay would no longer reflect true write order.
  clio::run::u64 next_seq = next_wal_seq_.load();
  if (max_seq + 1 > next_seq) {
    next_wal_seq_.store(max_seq + 1);
  }
  // Nor below what the snapshot covers: a new record under it would be
  // skipped by the next replay.
  if (snapshot_covered_seq_ > next_wal_seq_.load()) {
    next_wal_seq_.store(snapshot_covered_seq_);
  }
  if (covered > 0) {
    HLOG(kDebug, "ReplayTransactionLogs: skipped {} record(s) the snapshot "
         "already holds (seq < {})", covered, snapshot_covered_seq_);
  }


  HLOG(kInfo, "ReplayTransactionLogs: Replayed {} tag ops and {} blob ops",
       tags_replayed, blobs_replayed);
  LoseBlobsForTest();
  LogRestoreLoss("WAL replay");
}

void Runtime::LoseBlobsForTest() {
  const char *prefix = std::getenv("CLIO_TEST_RESTORE_LOSES");
  if (prefix == nullptr || prefix[0] == '\0') return;
  const std::string name = std::string(".") + prefix;
  tag_blob_name_to_info_.for_each(
      [&](const std::string &key, const std::shared_ptr<BlobInfo> &info) {
        if (key.find(name) == std::string::npos) return;
        const clio::run::u64 lost = info->GetTotalSize();
        info->blocks_.clear();
        info->RecomputeTotalSize();
        info->SetRestoreLoss(lost);
        NoteRestoreLoss(lost);
      });
}

void Runtime::DiscardPersistentMetadata() {
  const std::string &path = config_.performance_.metadata_log_path_;
  if (path.empty()) return;
  // A fresh start (`clio_run start --fresh`) begins empty. The WAL shards are
  // opened in append mode and the snapshot is only rewritten when needed, so
  // left alone the previous run's metadata would survive and be replayed --
  // interleaved with this run's records, whose seqs restart at 1 -- by the
  // next (recovering) start.
  namespace fs = std::filesystem;
  const fs::path p(path);
  const std::string base = p.filename().string();
  const fs::path dir = p.has_parent_path() ? p.parent_path() : fs::path(".");
  std::error_code ec;
  size_t removed = 0;
  for (const auto &ent : fs::directory_iterator(dir, ec)) {
    const std::string name = ent.path().filename().string();
    const bool snapshot = name == base || name == base + ".tmp" ||
                          name == base + ".commit" ||
                          name == base + ".damaged" ||
                          name == base + ".damaged.tmp" ||
                          name == base + ".commit.tmp";
    const bool shard = name.rfind(base + ".blob.", 0) == 0 ||
                       name.rfind(base + ".tag.", 0) == 0;
    if ((snapshot || shard) && fs::remove(ent.path(), ec)) ++removed;
  }
  if (removed > 0) {
    HLOG(kInfo, "cte_core: fresh start discarded {} metadata log file(s) at {}",
         removed, path);
  }
}

void Runtime::ApplyWalCreateTag(const std::vector<char> &payload,
                                clio::run::u32 &max_minor,
                                clio::run::u32 &tags_replayed) {
  auto txn = TransactionLog::DeserializeCreateTag(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  tag_name_to_id_.insert_or_assign(txn.tag_name_, tag_id);
  TagInfo tag_info(txn.tag_name_, tag_id);
  tag_id_to_info_.insert_or_assign(tag_id, std::make_shared<TagInfo>(tag_info));
  if (tag_id.minor_ >= max_minor) max_minor = tag_id.minor_ + 1;
  tags_replayed++;
}

void Runtime::ApplyWalDelTag(const std::vector<char> &payload,
                             clio::run::u32 &tags_replayed) {
  auto txn = TransactionLog::DeserializeDelTag(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  // Records from before names had their own records carry the tag's names:
  // drop the ones still bound to it.
  std::vector<std::string> names = txn.aliases_;
  names.push_back(txn.tag_name_);
  for (const auto &name : names) {
    TagId *bound = tag_name_to_id_.find(name);
    if (bound != nullptr && *bound == tag_id) tag_name_to_id_.erase(name);
  }
  // Erase all blobs belonging to this tag, found through the per-tag index
  // (replay maintains it): scanning every blob per deleted tag made a log
  // with many deletes quadratic to replay.
  const std::string tag_prefix = std::to_string(tag_id.major_) + "." +
                                 std::to_string(tag_id.minor_) + ".";
  std::vector<std::string> keys_to_erase;
  for (const std::string &name : BlobIndexNames(tag_id)) {
    keys_to_erase.push_back(tag_prefix + name);
  }
  for (const auto &key : keys_to_erase) {
    tag_blob_name_to_info_.erase(key);
    BlobIndexErase(key);
  }
  tag_id_to_info_.erase(tag_id);
  EraseTagXattrs(tag_id);
  tags_replayed++;
}

void Runtime::ApplyWalSetTagIdentity(const std::vector<char> &payload,
                                     clio::run::u32 &tags_replayed) {
  // A tag's name list, on its home. The bindings are the name owners' own
  // records (kCreateTag / kBindName / kUnbindName).
  auto txn = TransactionLog::DeserializeSetTagIdentity(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  EditTagInfo(tag_id, [&txn](TagInfo &t) {
    t.tag_name_ = clio::run::priv::string(CLIO_PRIV_ALLOC, txn.canonical_name_);
    t.aliases_.clear();
    for (const auto &alias : txn.aliases_) {
      t.aliases_.push_back(clio::run::priv::string(CLIO_PRIV_ALLOC, alias));
    }
  });
  tags_replayed++;
}

void Runtime::ApplyWalNameVersion(const std::vector<char> &payload) {
  auto txn = TransactionLog::DeserializeNameVersion(payload);
  RestoreNameVersion(txn.name_, txn.ver_);
}

void Runtime::ApplyWalBindName(const std::vector<char> &payload, bool unbind) {
  auto txn = TransactionLog::DeserializeCreateTag(payload);
  const TagId tag_id{txn.tag_major_, txn.tag_minor_};
  if (!unbind) {
    tag_name_to_id_.insert_or_assign(txn.tag_name_, tag_id);
    return;
  }
  TagId *bound = tag_name_to_id_.find(txn.tag_name_);
  if (bound != nullptr && *bound == tag_id) tag_name_to_id_.erase(txn.tag_name_);
}

void Runtime::ApplyWalCreateNewBlob(const std::vector<char> &payload,
                                    clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeCreateNewBlob(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  BlobInfo blob_info;
  blob_info.blob_name_ = txn.blob_name_;
  blob_info.score_ = txn.score_;
  // Issue #796: a recovered blob keeps its write time. Left at 0 it read as
  // "never written", so TemporalSearch skipped every pre-restart blob.
  blob_info.last_modified_ = WallToSteadyNs(txn.wall_ns_);
  blob_info.last_read_ = blob_info.last_modified_;
  // Carry over any transform mark already restored for this key (issue
  // #818). The WAL is only truncated once it exceeds a size threshold, so a
  // kCreateNewBlob record can outlive the metadata flush that recorded the
  // blob's transform state -- and this insert_or_assign would otherwise
  // reset that state to "untransformed", i.e. fail open into direct reads
  // of codec bytes. A later kSetBlobTransform record, when present, ORs in
  // on top of this. With merge-by-seq replay this record is now applied in
  // true write order, so "existing" here really does mean "everything
  // written before this create" rather than "whatever a prior, possibly
  // out-of-order shard happened to leave behind".
  {
    std::shared_ptr<BlobInfo> existing =
        tag_blob_name_to_info_.get(composite_key);
    if (existing) {
      blob_info.transform_flags_ = existing->transform_flags_;
      // Carry DROPPABILITY too -- same outlives-the-flush hazard.
      // Replaying the create record would reset it, and the field is
      // write-once so nothing could mark it again.
      blob_info.droppable_ = existing->droppable_;
      // Carry the REPLICAS too (issue #886) — same outlives-the-flush
      // hazard as the transform mark.
      blob_info.replicas_ = existing->replicas_;
      // Carry the BLOCKS too (issue #905) — third instance of the same
      // hazard. A later kExtendBlob record, when present, still replaces
      // the layout wholesale; a replayed kDelBlob removed the entry, so a
      // genuine delete+recreate never reaches this carry-over.
      blob_info.blocks_ = existing->blocks_;
      blob_info.RecomputeTotalSize();
      // And the TIMES (#796): a snapshot restored before this record can
      // hold a later write than the create.
      blob_info.last_modified_ =
          std::max(blob_info.last_modified_, existing->last_modified_);
      blob_info.last_read_ =
          std::max(blob_info.last_read_, existing->last_read_);
      blob_info.access_count_ = existing->access_count_;
    }
  }
  tag_blob_name_to_info_.insert_or_assign(composite_key, std::make_shared<BlobInfo>(blob_info));
      BlobIndexAdd(composite_key);
  blobs_replayed++;
}

void Runtime::ApplyWalExtendBlob(const std::vector<char> &payload,
                                 clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeExtendBlob(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  // A blob's kCreateNewBlob and its kExtendBlob records are logged by
  // whichever worker served each PutBlob, which can differ call to call --
  // create the blob here too so replay never depends on which record a
  // merge-by-seq sort (or, for a still-unreplayed old WAL, a lucky shard
  // order) happened to apply first.
  if (!blob_info_ptr) {
    BlobInfo fresh;
    fresh.blob_name_ = txn.blob_name_;
    tag_blob_name_to_info_.insert_or_assign(
        composite_key, std::make_shared<BlobInfo>(fresh));
    BlobIndexAdd(composite_key);
    blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  }
  if (blob_info_ptr) {
    // Replace blocks with replayed blocks (full replacement semantics)
    blob_info_ptr->blocks_.clear();
    size_t volatile_dropped = 0;
    clio::run::u64 lost_bytes = 0;
    for (const auto &tb : txn.new_blocks_) {
      clio::run::PoolId bdev_pool_id(tb.bdev_major_, tb.bdev_minor_);
      // A block on a volatile target did not survive the restart -- and
      // neither did the blob's layout past it: a later block cannot keep
      // its logical offset with an earlier one missing (#1163). Keep the
      // prefix, count the rest as lost.
      bool is_volatile = false;
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
        if (tinfo && tinfo->persistence_level_ ==
                         clio::run::bdev::PersistenceLevel::kVolatile) {
          is_volatile = true;
        }
      }
      if (is_volatile) ++volatile_dropped;
      if (is_volatile || lost_bytes != 0) {
        lost_bytes += tb.size_;
        continue;
      }
      clio::run::bdev::Client bdev_client(bdev_pool_id);
      BlobBlock block(bdev_client, tb.target_query_, tb.target_offset_,
                      tb.size_);
      blob_info_ptr->blocks_.push_back(block);
    }
    blob_info_ptr->RecomputeTotalSize();  // blocks_ rebuilt: resync cache
    blob_info_ptr->SetRestoreLoss(lost_bytes);
    // A content change carries its write time (#796); a layout-only record
    // (reorganize, rollback) leaves the time alone.
    blob_info_ptr->last_modified_ = std::max(blob_info_ptr->last_modified_,
                                             WallToSteadyNs(txn.wall_ns_));
    if (lost_bytes != 0) {
      // Part (or all) of the blob lived on a volatile tier: it comes back
      // SHORT or EMPTY, and reads into the lost range fail rather than
      // zero-fill (#1124, #1147, #1163). One line per replay says how much;
      // the per-blob detail is debug.
      NoteRestoreLoss(lost_bytes);
      HLOG(kDebug, "WAL replay: blob {} lost {} volatile block(s), {} byte(s) "
           "after offset {}", composite_key, volatile_dropped, lost_bytes,
           blob_info_ptr->GetTotalSize());
    }
  }
  blobs_replayed++;
}

void Runtime::ApplyWalExtendBlobTail(const std::vector<char> &payload,
                                     clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeExtendBlobTail(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr =
      tag_blob_name_to_info_.get(composite_key);
  if (!blob_info_ptr) {
    // Same as kExtendBlob: replay never depends on which record of a blob
    // the merge applied first.
    BlobInfo fresh;
    fresh.blob_name_ = txn.blob_name_;
    tag_blob_name_to_info_.insert_or_assign(
        composite_key, std::make_shared<BlobInfo>(fresh));
    BlobIndexAdd(composite_key);
    blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  }
  if (!blob_info_ptr) {
    blobs_replayed++;
    return;
  }
  auto &blocks = blob_info_ptr->blocks_;
  clio::run::u64 lost_bytes = 0;
  if (blocks.size() < txn.first_) {
    // The prefix this record keeps is not all here: a volatile block before
    // it was dropped (kExtendBlob kept the prefix up to it), so nothing past
    // what survived can keep its offset (#1163). A later full or tail record
    // that starts at or before blocks.size() recomputes this.
    clio::run::u64 kept = 0;
    for (const auto &b : blocks) kept += b.size_;
    lost_bytes = txn.prefix_bytes_ > kept ? txn.prefix_bytes_ - kept : 0;
    for (const auto &tb : txn.blocks_) lost_bytes += tb.size_;
  } else {
    // Positional: keep [0, first_), replace the rest. Idempotent, so a
    // snapshot that already holds this layout replays it unchanged.
    while (blocks.size() > txn.first_) blocks.pop_back();
    for (const auto &tb : txn.blocks_) {
      clio::run::PoolId bdev_pool_id(tb.bdev_major_, tb.bdev_minor_);
      bool is_volatile = false;
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
        is_volatile = tinfo != nullptr &&
                      tinfo->persistence_level_ ==
                          clio::run::bdev::PersistenceLevel::kVolatile;
      }
      if (is_volatile || lost_bytes != 0) {
        lost_bytes += tb.size_;
        continue;
      }
      clio::run::bdev::Client bdev_client(bdev_pool_id);
      blocks.push_back(BlobBlock(bdev_client, tb.target_query_,
                                 tb.target_offset_, tb.size_));
    }
  }
  blob_info_ptr->RecomputeTotalSize();
  blob_info_ptr->SetRestoreLoss(lost_bytes);
  blob_info_ptr->last_modified_ = std::max(blob_info_ptr->last_modified_,
                                           WallToSteadyNs(txn.wall_ns_));
  if (lost_bytes != 0) {
    NoteRestoreLoss(lost_bytes);
    HLOG(kDebug, "WAL replay: blob {} lost {} byte(s) after offset {} "
         "(tail record from block {})", composite_key, lost_bytes,
         blob_info_ptr->GetTotalSize(), txn.first_);
  }
  blobs_replayed++;
}

void Runtime::ApplyWalExtendReplica(const std::vector<char> &payload,
                                    clio::run::u32 &blobs_replayed) {
  // issue #886: full replacement of ONE replica's layout, same
  // volatile-target filtering as kExtendBlob.
  auto txn = TransactionLog::DeserializeExtendReplica(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr =
      tag_blob_name_to_info_.get(composite_key);
  // Create the blob if this record's own worker beat the create record's
  // worker into the (now merge-by-seq-ordered) replay stream -- true write
  // order still does not guarantee kCreateNewBlob precedes every record
  // that references the same blob, since a replica write-through can be
  // logged concurrently with the primary's own create on a different
  // worker. Creating here keeps replay order-independent regardless.
  if (!blob_info_ptr) {
    BlobInfo fresh;
    fresh.blob_name_ = txn.blob_name_;
    tag_blob_name_to_info_.insert_or_assign(
        composite_key, std::make_shared<BlobInfo>(fresh));
    BlobIndexAdd(composite_key);
    blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  }
  if (blob_info_ptr && txn.replica_ > 0) {
    Replica *rep = blob_info_ptr->GetReplica(
        static_cast<int>(txn.replica_), /*create=*/true);
    rep->name_ = txn.replica_name_;
    rep->score_ = txn.score_;
    rep->flags_ = txn.flags_;
    rep->transform_flags_ = txn.transform_flags_;
    rep->min_score_ = txn.min_score_;
    rep->blocks_.clear();
    rep->total_size_cache_ = 0;
    for (const auto &tb : txn.new_blocks_) {
      clio::run::PoolId bdev_pool_id(tb.bdev_major_, tb.bdev_minor_);
      bool is_volatile = false;
      {
        clio::run::ScopedCoRwReadLock read_lock(target_lock_);
        TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
        if (tinfo && tinfo->persistence_level_ ==
                         clio::run::bdev::PersistenceLevel::kVolatile) {
          is_volatile = true;
        }
      }
      if (is_volatile) {
        continue;
      }
      clio::run::bdev::Client bdev_client(bdev_pool_id);
      BlobBlock block(bdev_client, tb.target_query_, tb.target_offset_,
                      tb.size_);
      rep->blocks_.push_back(block);
      rep->total_size_cache_ += tb.size_;
    }
  }
  blobs_replayed++;
}

void Runtime::ApplyWalClearBlob(const std::vector<char> &payload,
                                clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeClearBlob(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  if (blob_info_ptr) {
    blob_info_ptr->blocks_.clear();
    blob_info_ptr->total_size_cache_ = 0;  // blocks_ cleared
  }
  blobs_replayed++;
}

void Runtime::ApplyWalSetBlobTransform(const std::vector<char> &payload,
                                       clio::run::u32 &blobs_replayed) {
  // issue #818. This reinstates the transform bit on top of the
  // default-constructed BlobInfo that kCreateNewBlob inserts. The mark is
  // logged later in the put than the create, but merge-by-seq replay now
  // applies both in the order they were actually written, so this simply
  // reflects true write order rather than needing an order-independent
  // create-if-absent as a fallback... except a replica-write-through and its
  // blob's own create can still race across workers, so keep the guard.
  auto txn = TransactionLog::DeserializeSetBlobTransform(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr =
      tag_blob_name_to_info_.get(composite_key);
  if (!blob_info_ptr) {
    BlobInfo fresh;
    fresh.blob_name_ = txn.blob_name_;
    tag_blob_name_to_info_.insert_or_assign(
        composite_key, std::make_shared<BlobInfo>(fresh));
    BlobIndexAdd(composite_key);
    blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  }
  if (blob_info_ptr) {
    blob_info_ptr->transform_flags_ |= txn.transform_flags_;
    blobs_replayed++;
  }
}

void Runtime::ApplyWalSetBlobDroppable(const std::vector<char> &payload,
                                       clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeSetBlobDroppable(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  std::shared_ptr<BlobInfo> blob_info_ptr =
      tag_blob_name_to_info_.get(composite_key);
  if (!blob_info_ptr) {
    BlobInfo fresh;
    fresh.blob_name_ = txn.blob_name_;
    tag_blob_name_to_info_.insert_or_assign(
        composite_key, std::make_shared<BlobInfo>(fresh));
    BlobIndexAdd(composite_key);
    blob_info_ptr = tag_blob_name_to_info_.get(composite_key);
  }
  if (blob_info_ptr) {
    blob_info_ptr->droppable_ = txn.droppable_;
    if (txn.droppable_ != 0) {
      droppable_gen_.fetch_add(1, std::memory_order_relaxed);
    }
    blobs_replayed++;
  }
}

void Runtime::ApplyWalDelBlob(const std::vector<char> &payload,
                              clio::run::u32 &blobs_replayed) {
  auto txn = TransactionLog::DeserializeDelBlob(payload);
  TagId tag_id{txn.tag_major_, txn.tag_minor_};
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." +
                              txn.blob_name_;
  tag_blob_name_to_info_.erase(composite_key);
  BlobIndexErase(composite_key);
  blobs_replayed++;
}

size_t Runtime::DropRestoredCacheReplicas() {
  size_t dropped = 0;
  tag_blob_name_to_info_.for_each(
      [&](const std::string &, const std::shared_ptr<BlobInfo> &blob_info_sp) {
        for (auto &rep : blob_info_sp->replicas_) {
          if (!(rep.flags_ & REPLICA_CACHE) || rep.total_size_cache_ == 0) {
            continue;
          }
          rep.blocks_.clear();
          rep.total_size_cache_ = 0;
          ++dropped;
        }
      });
  return dropped;
}

void Runtime::ReserveRestoredBlockSpace() {
  // Highest (offset + size) any surviving block references, per bdev
  // target. Only non-volatile targets can appear here at all: the restore
  // path (RestoreMetadataFromLog / ApplyWalExtendBlob / ApplyWalExtendReplica)
  // already dropped every volatile (RAM-tier) block, so this is exactly the
  // set of targets whose ON-DISK bytes are still live and must not be
  // reallocated.
  std::unordered_map<clio::run::PoolId, clio::run::u64> reserve_end;
  auto scan_blocks = [&](const clio::run::priv::vector<BlobBlock> &blocks) {
    for (const auto &block : blocks) {
      clio::run::u64 end = block.target_offset_ + block.size_;
      clio::run::u64 &cur = reserve_end[block.bdev_client_.pool_id_];
      if (end > cur) cur = end;
    }
  };
  tag_blob_name_to_info_.for_each(
      [&](const std::string &, const std::shared_ptr<BlobInfo> &blob_info_sp) {
        const BlobInfo &blob_info = *blob_info_sp;
        scan_blocks(blob_info.blocks_);
        for (const auto &rep : blob_info.replicas_) {
          scan_blocks(rep.blocks_);
        }
      });
  if (reserve_end.empty()) return;

  for (const auto &kv : reserve_end) {
    const clio::run::PoolId &bdev_pool_id = kv.first;
    clio::run::u64 reserve_bytes = kv.second;
    if (reserve_bytes == 0) continue;
    // A file bdev rebuilds its own allocator from its allocator log on
    // restart -- covering blocks every client placed there, not just ours --
    // so reserving the prefix again would only burn capacity past its
    // recovered cursor.
    bool self_recovering = false;
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      TargetInfo *tinfo = registered_targets_.find(bdev_pool_id);
      self_recovering = tinfo != nullptr &&
                        tinfo->bdev_type_ == clio::run::bdev::BdevType::kFile;
    }
    if (self_recovering) continue;
    // Same INLINE path AllocateFromTarget uses for a local bdev container:
    // a direct, synchronous call into the live block allocator (no task
    // round trip, no co_await -- this runs inside Create(), before the pool
    // is reachable, and must not yield here).
    auto dc = CLIO_POOL_MANAGER->GetRealOrStaticContainer(bdev_pool_id);
    clio::run::ContainerHold c = dc.get();
    if (!c) {
      HLOG(kWarning,
           "ReserveRestoredBlockSpace: bdev target {}.{} not found locally; "
           "{} restored bytes there are NOT protected from reallocation",
           bdev_pool_id.major_, bdev_pool_id.minor_, reserve_bytes);
      continue;
    }
    clio::run::bdev::AllocateRequest alloc_req{reserve_bytes, 0};
    std::vector<clio::run::bdev::Block> out_blocks;
    // One-shot allocation covering [0, reserve_bytes). Deliberately never
    // freed: this permanently reserves the prefix so no later PutBlob can
    // land on a restored blob's bytes. It costs capacity (freed gaps inside
    // the prefix are not reclaimed), never correctness.
    bool ok = c->InlineOp(clio::run::bdev::Method::kAllocateBlocks,
                         &alloc_req, &out_blocks);
    HLOG(kInfo,
         "ReserveRestoredBlockSpace: bdev target {}.{} reserved {} bytes "
         "for restored blobs (ok={})",
         bdev_pool_id.major_, bdev_pool_id.minor_, reserve_bytes, ok);
    if (!ok) {
      HLOG(kError,
           "ReserveRestoredBlockSpace: FAILED to reserve {} bytes on bdev "
           "target {}.{} -- new writes there may overwrite restored data",
           reserve_bytes, bdev_pool_id.major_, bdev_pool_id.minor_);
    }
  }
}

// GetWorkRemaining implementation (required pure virtual method)
clio::run::u64 Runtime::GetWorkRemaining() const {
  // Tier moves in flight (#1137). The stop drain waits on this: a move torn
  // off between writing its new copy and publishing it wastes the copy, and
  // on a safe_bdev tier its interrupted stripe writes cannot be rebuilt
  // while a member is down. (Client puts stop with the mount; the stop hook
  // awaits its own flush.)
  return moves_in_flight_.load(std::memory_order_acquire);
}

clio::run::TaskStat Runtime::GetTaskStats(const clio::run::Task *task) const {
  // Every core method is estimated in core_task_stats.h, which CoreInterposer
  // shares so a task costs the same through an interposer chain.
  return CoreTaskStats(task);
}

// ---- issue #820: worker-local batching policy ---------------------------
//
// Group PutBlob/GetBlob tasks by the blob they target, then collapse each group
// into ONE vectored task (see PutBlobTask::segments_). The filesystem stores
// each 1 MiB page as one blob, so a sequential 4 KiB workload aims 256 tasks at
// a single page-blob and each has to take that blob's #680 write token across
// its whole body -- they drain single-file, which is the measured ~1 s tail.
// Merged, they cost one token acquire and one bdev pass.

namespace {
/** Group identity: one group per (tag, blob). */
clio::run::u64 BlobBatchKey(const TagId &tag_id, const std::string &blob_name) {
  clio::run::u64 h = std::hash<std::string>()(blob_name);
  h ^= std::hash<clio::run::u64>()(tag_id.major_) + 0x9e3779b97f4a7c15ULL +
       (h << 6) + (h >> 2);
  h ^= std::hash<clio::run::u64>()(tag_id.minor_) + 0x9e3779b97f4a7c15ULL +
       (h << 6) + (h >> 2);
  return h;
}
}  // namespace

bool Runtime::BuildBatch(clio::run::u32 method,
                         const clio::run::shared_ptr<clio::run::Task> &task,
                         clio::run::BatchGroups &groups) {
  // Only the two data-path methods, and only the plain positioned form. A task
  // carrying anything the merge would have to reason about -- an existing
  // segment list, a GPU page suffix, a wholesale-replace flag, or emulation --
  // is declined and runs as it always did. Declining is always safe; merging
  // the wrong thing is not.
  if (method != Method::kPutBlob && method != Method::kGetBlob) {
    return false;
  }
  // Opt-in via CLIO_CTE_BATCHING=1 (issue #820). The merge itself is proven by
  // test_vectored_blob_io. The concurrent-writer hang that previously kept this
  // off ("parks CTE tasks, hangs test_concurrent_same_blob at >=8 writers") was
  // ROOT-CAUSED and FIXED in a84449e1 (the batch parent-registry was per-worker
  // + keyed by a thread-local uid, so a merged task that resumed on a different
  // worker never completed its parents -- a lost wakeup, not a deadlock). With
  // that fix test_concurrent_same_blob passes 20+ consecutive runs at 8/16/32
  // concurrent writers with both this policy and CLIO_BATCH_LANE on. It stays
  // opt-in only because CLIO_BATCH_LANE -- the lane phase that actually converges
  // same-blob work -- is still being validated for tasks another in-flight task
  // synchronously awaits; enabling this alone (shard-ingress batching) is safe.
  static const bool policy_on = [] {
    if (const char *e = std::getenv("CLIO_CTE_BATCHING")) {
      return !(std::string(e) == "0" || std::string(e) == "false");
    }
    return false;
  }();
  if (!policy_on) {
    return false;
  }
  TagId tag_id;
  std::string blob_name;
  if (method == Method::kPutBlob) {
    auto *t = reinterpret_cast<PutBlobTask *>(task.get());
    if (!t->segments_.empty() || t->gpu_page_idx_ != PutBlobTask::kNoPageIdx ||
        (t->flags_ & kCtePutReplace) || t->context_.emulate_ ||
        t->size_ == 0 || t->blob_data_.IsNull()) {
      return false;
    }
    tag_id = t->tag_id_;
    blob_name = t->blob_name_.str();
  } else {
    auto *t = reinterpret_cast<GetBlobTask *>(task.get());
    if (!t->segments_.empty() || t->gpu_page_idx_ != GetBlobTask::kNoPageIdx ||
        t->context_.emulate_ || t->size_ == 0 || t->blob_data_.IsNull()) {
      return false;
    }
    tag_id = t->tag_id_;
    blob_name = t->blob_name_.str();
  }

  clio::run::BatchKey key{task->pool_id_, method,
                          BlobBatchKey(tag_id, blob_name)};
  clio::run::BatchMember member;
  member.task = task;
  groups[key].push_back(member);
  return true;
}

void Runtime::SmashBatch(clio::run::BatchGroups &groups,
                         clio::run::BatchSink &sink) {
  for (auto it = groups.begin(); it != groups.end();) {
    // BY VALUE, not by reference: the erase below destroys the map node, and
    // every use of the key after that point (the method checks, the sort
    // comparator, the merged-task construction) would be reading freed memory.
    const clio::run::BatchKey key = it->first;
    if (key.method != Method::kPutBlob && key.method != Method::kGetBlob) {
      ++it;  // not ours (another container's group)
      continue;
    }
    std::vector<clio::run::BatchMember> members = std::move(it->second);
    it = groups.erase(it);
    if (members.empty()) {
      continue;
    }
    // A group of one has nothing to amortize: hand it back untouched rather
    // than paying to wrap it in a vectored task. This is the no-backlog case,
    // and it must cost nothing.
    if (members.size() == 1) {
      sink.Passthrough(members[0].task);
      continue;
    }

    // Offset order, ties by ARRIVAL order. The runtime applies segments in list
    // order, so this is what makes two writes to the same bytes resolve
    // last-writer-wins -- the guarantee racing single-region tasks do not give.
    std::sort(members.begin(), members.end(),
              [&](const clio::run::BatchMember &a,
                  const clio::run::BatchMember &b) {
                clio::run::u64 ao, bo;
                if (key.method == Method::kPutBlob) {
                  ao = reinterpret_cast<PutBlobTask *>(a.task.get())->offset_;
                  bo = reinterpret_cast<PutBlobTask *>(b.task.get())->offset_;
                } else {
                  ao = reinterpret_cast<GetBlobTask *>(a.task.get())->offset_;
                  bo = reinterpret_cast<GetBlobTask *>(b.task.get())->offset_;
                }
                if (ao != bo) return ao < bo;
                return a.seq < b.seq;
              });

    // Build the merged task as a copy of the first member, then replace its
    // single region with every member's region as a segment. Each member keeps
    // its OWN buffer -- no gather for writes, and for reads the runtime fills
    // each member's destination directly, so completion needs no scatter.
    clio::run::shared_ptr<clio::run::Task> merged =
        NewCopyTask(key.method, members[0].task, /*deep=*/true);
    if (merged.IsNull()) {
      // Could not merge: run them individually rather than dropping them.
      for (auto &m : members) {
        sink.Passthrough(m.task);
      }
      continue;
    }
    std::vector<clio::run::shared_ptr<clio::run::Task>> parents;
    parents.reserve(members.size());
    if (key.method == Method::kPutBlob) {
      auto *mt = reinterpret_cast<PutBlobTask *>(merged.get());
      mt->segments_.clear();
      for (auto &m : members) {
        auto *s = reinterpret_cast<PutBlobTask *>(m.task.get());
        mt->segments_.push_back(BlobSegment(s->offset_, s->size_, s->blob_data_));
        parents.push_back(m.task);
      }
      mt->offset_ = 0;
      mt->size_ = 0;
      mt->blob_data_ = ctp::ipc::ShmPtr<>::GetNull();
    } else {
      auto *mt = reinterpret_cast<GetBlobTask *>(merged.get());
      mt->segments_.clear();
      for (auto &m : members) {
        auto *s = reinterpret_cast<GetBlobTask *>(m.task.get());
        mt->segments_.push_back(BlobSegment(s->offset_, s->size_, s->blob_data_));
        parents.push_back(m.task);
      }
      mt->offset_ = 0;
      mt->size_ = 0;
      mt->blob_data_ = ctp::ipc::ShmPtr<>::GetNull();
    }
    sink.Emit(merged, std::move(parents));
  }
}


// Helper methods for lock index calculation
size_t Runtime::GetTargetLockIndex(const clio::run::PoolId &target_id) const {
  // Use hash of target_id to distribute locks evenly
  std::hash<clio::run::PoolId> hasher;
  return hasher(target_id) % target_locks_.size();
}

size_t Runtime::GetTagLockIndex(const std::string &tag_name) const {
  // Use same hash function as ctp::priv::unordered_map_ll to ensure lock maps
  // to same bucket
  std::hash<std::string> hasher;
  return hasher(tag_name) % tag_locks_.size();
}

size_t Runtime::GetTagLockIndex(const TagId &tag_id) const {
  // Use same hash function as ctp::priv::unordered_map_ll for TagId keys
  // std::hash<clio::run::UniqueId> is defined in types.h
  std::hash<TagId> hasher;
  return hasher(tag_id) % tag_locks_.size();
}

TagId Runtime::GenerateNewTagId() {
  // major = this node; minor from an atomic counter. The TOP BIT of the minor
  // space is RESERVED for client-minted ids (batched sieve-flushed creation
  // proposes ids via GetOrCreateTag's preferred_id so create(2) can return a
  // stable inode without waiting); masking keeps the server out of it.
  //
  // The minor is the next one whose home (TagHomeHash) is this container:
  // the tag's name list then starts where its first name is bound, with no
  // message. Each container takes its own residue class, so none is wasted.
  const clio::run::u32 node_id = CLIO_IPC->GetNodeId();
  const clio::run::PoolInfo *pi = CLIO_POOL_MANAGER->GetPoolInfo(pool_id_);
  const clio::run::u32 n =
      (pi != nullptr && pi->num_containers_ > 0) ? pi->num_containers_ : 1;
  clio::run::u32 cur = next_tag_id_minor_.load();
  for (;;) {
    clio::run::u32 minor = cur & 0x7FFFFFFFu;
    for (clio::run::u32 k = 0; k < n && !OwnsHash(TagHomeHash(TagId{node_id, minor})); ++k) {
      minor = (minor + 1) & 0x7FFFFFFFu;
    }
    if (next_tag_id_minor_.compare_exchange_weak(cur, minor + 1)) {
      return TagId{node_id, minor};
    }
  }
}

// Explicit template instantiations for required template methods
template clio::run::TaskResume Runtime::GetOrCreateTag<CreateParams>(
    clio::run::shared_ptr<GetOrCreateTagTask<CreateParams>> &task);

// Blob management helper functions
std::shared_ptr<BlobInfo> Runtime::CheckBlobExists(
    const std::string &blob_name, const TagId &tag_id) {
  // Validate that blob name is provided
  if (blob_name.empty()) {
    return nullptr;
  }

  // Construct composite key for lookup
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." + blob_name;

  // get() copies the shared_ptr under the map's read lock, so the returned
  // handle survives a concurrent erase (delete drops the map's reference; the
  // pointee lives until the last handle does). nullptr if absent.
  return tag_blob_name_to_info_.get(composite_key);
}

std::shared_ptr<BlobInfo> Runtime::CreateNewBlob(const std::string &blob_name,
                                 const TagId &tag_id, float blob_score) {
  // Validate that blob name is provided
  if (blob_name.empty()) {
    return nullptr;
  }

  // Prepare blob info structure BEFORE acquiring lock
  // Use default constructor (allocator not used in struct)
  auto new_blob_info = std::make_shared<BlobInfo>();
  new_blob_info->blob_name_ = blob_name;
  new_blob_info->score_ = blob_score;
  // Generation 0 == "nothing has been published here yet", so a generational
  // get for any generation >= 1 waits rather than reading an empty blob.
  new_blob_info->generation_ = 0;

  // Construct composite key for blob storage
  std::string composite_key = std::to_string(tag_id.major_) + "." +
                              std::to_string(tag_id.minor_) + "." + blob_name;

  // Insert IF ABSENT and adopt whoever won. insert_or_assign here was a
  // silent data-loss bug: two puts to a not-yet-existing blob can run in
  // TRUE parallel on different workers (the elastic scheduler moves lanes;
  // the "no intervening co_await" argument only serializes tasks sharing a
  // worker), and the second create REPLACED the first put's BlobInfo — its
  // just-written blocks orphaned, every later read seeing hole-zeros where
  // its bytes were, and each racer holding a token on a DIFFERENT BlobInfo
  // so the per-blob write lock excluded nothing. Measured on a FUSE kernel
  // checkout as ~1-6 zeroed leading blocks per 245 MB of fresh pages.
  // Adopting the existing entry sends both racers through ONE BlobInfo,
  // whose write token then serializes them as designed.
  const bool won =
      tag_blob_name_to_info_.insert(composite_key, new_blob_info).inserted;
  if (won) BlobIndexAdd(composite_key);
  // Re-fetch through get(): it copies the shared_ptr UNDER the map's read
  // lock (the InsertResult's value pointer is only stable while the bucket
  // lock is held, and a concurrent DelBlob may erase the node).
  std::shared_ptr<BlobInfo> blob_info_ptr =
      tag_blob_name_to_info_.get(composite_key);
  if (blob_info_ptr == nullptr) {
    return nullptr;  // created-then-deleted race; caller reports failure
  }
  if (!won) {
    return blob_info_ptr;  // lost the create race; the winner's blob IS the
  }                        //   blob (skip the duplicate WAL create record)
  // WAL: log blob creation
  if (!blob_txn_logs_.empty()) {
    clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    TxnCreateNewBlob txn;
    txn.tag_major_ = tag_id.major_;
    txn.tag_minor_ = tag_id.minor_;
    txn.blob_name_ = blob_name;
    txn.score_ = blob_score;
    txn.wall_ns_ = GetWallTimeNs();  // restored on replay (#796)
    blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kCreateNewBlob,
                                                     txn);
  }

  return blob_info_ptr;
}

clio::run::TaskResume Runtime::PlaceBlobBytesOnce(
    BlobInfo &blob_info, clio::run::u32 put_flags, clio::run::u64 offset,
    clio::run::u64 size, float blob_score, int min_persistence_level,
    clio::run::u64 preallocate, clio::run::u32 &error_code,
    clio::run::u64 &shortfall, const BlobWalKey *wal_key) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (put_flags & kCtePutReplace) {
    CLIO_CO_AWAIT(ResizeBlob(blob_info, offset + size, blob_score, error_code,
                             min_persistence_level, &shortfall, wal_key));
  } else if (offset + size > blob_info.GetTotalSize()) {
    // LEVEL COLLAPSE. ExtendBlob's first statement is exactly this comparison,
    // returning untouched when the write fits inside the current size -- but
    // reaching that early-out through CLIO_CO_AWAIT costs ~140us of
    // nested-coroutine overhead per put. An in-place overwrite (every
    // page-cache flush after the first) skips the call outright.
    //
    // This lived at the call site before PlaceBlobBytes existed; it belongs
    // here now, so every caller gets it rather than whichever one remembered.
    CLIO_CO_AWAIT(ExtendBlob(blob_info, offset, size, blob_score, error_code,
                             min_persistence_level, preallocate, &shortfall));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

bool Runtime::MakeRoomWorthScanning(clio::run::u64 gen) {
  if (no_droppable_gen_.load(std::memory_order_relaxed) == gen) {
    const clio::run::u64 since =
        SteadyNowNs() - no_droppable_ns_.load(std::memory_order_relaxed);
    if (since < kMakeRoomRecheckNs) {
      return false;  // nothing new is droppable; the scan would free nothing
    }
  }
  bool idle = false;
  return make_room_busy_.compare_exchange_strong(idle, true);
}

void Runtime::NoteMakeRoomResult(clio::run::u64 gen, clio::run::u64 reclaimed) {
  if (reclaimed == 0) {
    no_droppable_ns_.store(SteadyNowNs(), std::memory_order_relaxed);
    no_droppable_gen_.store(gen, std::memory_order_relaxed);
  } else {
    no_droppable_gen_.store(0, std::memory_order_relaxed);
  }
  make_room_busy_.store(false, std::memory_order_release);
}

clio::run::TaskResume Runtime::PlaceBlobBytes(
    BlobInfo &blob_info, clio::run::u32 put_flags, clio::run::u64 offset,
    clio::run::u64 size, float blob_score, int min_persistence_level,
    clio::run::u64 preallocate, clio::run::u32 &error_code,
    const BlobWalKey *wal_key) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  clio::run::u64 shortfall = 0;
  error_code = 0;
  CLIO_CO_AWAIT(PlaceBlobBytesOnce(blob_info, put_flags, offset, size,
                                   blob_score, min_persistence_level,
                                   preallocate, error_code, shortfall,
                                   wal_key));

  // Placement failed. Make room and try once more, by reclaiming EXPENDABLE
  // bytes and only those: CTE core also stores blobs that ARE the data, and
  // evicting those to admit a write would destroy bytes their owner still
  // expects. `droppable_only` below is what enforces that, and it is enforced
  // against the blobs being reclaimed -- which is the only side of the
  // question that can lose anything.
  //
  // THE GATE USED TO ASK THE WRONG SIDE. It required kCtePutDroppable on the
  // INCOMING put, so a write whose bytes are precious could not reclaim space
  // from blobs whose bytes are not, which is backwards: the incoming write's
  // expendability says nothing about what is safe to free. It also made the
  // whole path dead for the one caller that needs it most. A gpu_vector page
  // flush never sets flags_ at all, so every GPU page cache in the system ran
  // with no make-room path whatsoever: once its tiers filled, every later
  // flush failed with rc 13 and nothing in the CTE would ever reclaim a byte,
  // because there is no other capacity-driven eviction trigger anywhere --
  // FlushData is periodic and a reorganization does not reduce footprint.
  //
  // One retry. Either eviction freed enough or it did not, and looping turns a
  // full tier into a treadmill.
  if (!CteAllocIsCapacityFailure(error_code) || shortfall == 0) {
    CLIO_CO_RETURN;
  }

  // LOCAL, NOT BROADCAST. The capacity that just ran out is this container's:
  // ExtendBlob walks registered_targets_, which are the targets registered on
  // this node, so asking every other node in the job to free bytes neither
  // helps this put nor is free to ask. It mattered little while the path was
  // gated to droppable puts and fired rarely; now that any capacity failure
  // can reach it, a full tier would otherwise turn every subsequent put into
  // an all-to-all.
  //
  // GATED (#1459): skip the scan while nothing has become droppable since the
  // last one freed nothing, and never stack scans -- one runs per container.
  const clio::run::u64 gen = droppable_gen_.load(std::memory_order_relaxed);
  if (!MakeRoomWorthScanning(gen)) {
    CLIO_CO_RETURN;  // keep the original error_code
  }
  auto evict = client_.AsyncEvict(kCteEvictAnyTier, shortfall,
                                  clio::run::PoolQuery::Local(),
                                  /*droppable_only=*/1);
  CLIO_CO_AWAIT(evict);
  const clio::run::u64 reclaimed = evict->bytes_evicted_;
  NoteMakeRoomResult(gen, reclaimed);
  if (reclaimed == 0) {
    CLIO_CO_RETURN;  // nothing expendable; keep the original error_code
  }

  HLOG(kInfo,
       "PutBlob: tier could not place {} byte(s) (rc={}); evicted {} byte(s) "
       "across {} blob(s), retrying",
       shortfall, error_code, reclaimed, evict->blobs_evicted_);

  // Re-issue the same call. Both paths are resumable: a partial extend keeps
  // the blocks it placed and resyncs the size cache, so the retry asks only
  // for the remainder.
  error_code = 0;
  shortfall = 0;
  CLIO_CO_AWAIT(PlaceBlobBytesOnce(blob_info, put_flags, offset, size,
                                   blob_score, min_persistence_level,
                                   preallocate, error_code, shortfall,
                                   wal_key));
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ExtendBlob(BlobInfo &blob_info, clio::run::u64 offset,
                                    clio::run::u64 size, float blob_score,
                                    clio::run::u32 &error_code,
                                    int min_persistence_level,
                                    clio::run::u64 preallocate,
                                    clio::run::u64 *shortfall,
                                    int max_persistence_level) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // Every exit below is either a success (nothing outstanding) or sets this to
  // the bytes it could not place; default it once here so no path leaks a
  // stale value from the caller.
  if (shortfall != nullptr) {
    *shortfall = 0;
  }
  // Calculate required additional space
  clio::run::u64 current_blob_size = blob_info.GetTotalSize();
  clio::run::u64 required_size = offset + size;

  if (required_size <= current_blob_size) {
    // No additional allocation needed
    error_code = 0;
    CLIO_CO_RETURN;
  }

  // CLIO_PUT_PROF: split ExtendBlob into its lock sections and the allocator
  // call ([pext] snap/copy/alloc/debit/fin, us, wait+hold each), printed at
  // scope exit. The put-level [pimp] ext_us showed 0.6-1.3 ms per new 4 KB
  // blob under 4-node 16x16 load; this says which section owns it.
  struct PextProf {
    bool on;
    long long snap = 0, copy = 0, alloc = 0, debit = 0, fin = 0;
    ~PextProf() {
      if (on) {
        fprintf(stderr, "[pext] snap=%lld copy=%lld alloc=%lld debit=%lld fin=%lld\n",
                snap, copy, alloc, debit, fin);
      }
    }
  } pext{getenv("CLIO_PUT_PROF") != nullptr};
  const auto pext_now = [] { return std::chrono::steady_clock::now(); };
  const auto pext_us = [](std::chrono::steady_clock::time_point a,
                          std::chrono::steady_clock::time_point b) {
    return (long long)std::chrono::duration_cast<std::chrono::microseconds>(b - a)
        .count();
  };
  clio::run::u64 additional_size = required_size - current_blob_size;
  // A failed extension must leave the blob exactly as it found it: blocks
  // placed but never written, or spare capacity counted into the size, would
  // be READ as the blob's bytes -- whatever a recycled extent held (another
  // blob's data, garbage, zeros) -- by any reader before the caller cleans
  // up. A cache-copy population that failed on a nearly full tier served
  // exactly that (#1107).
  const size_t entry_nblocks = blob_info.blocks_.size();
  const clio::run::u64 entry_last_size =
      entry_nblocks != 0 ? blob_info.blocks_.back().size_ : 0;
  const clio::run::u64 needed_size = additional_size;
  const auto undo_fill = [&blob_info, entry_nblocks, entry_last_size,
                          current_blob_size]() {
    if (entry_nblocks != 0 && blob_info.blocks_.size() >= entry_nblocks) {
      blob_info.blocks_[entry_nblocks - 1].size_ = entry_last_size;
    }
    blob_info.total_size_cache_ = current_blob_size;
  };

  // Spare-capacity fast path: fill the unused physical slack of the LAST block
  // before allocating anything new. The bdev rounds each allocation up to a 4 KB
  // slab, and new blocks below deliberately claim a whole slab, so back-to-back
  // appends grow this one block's size_ into its capacity_ instead of pushing a
  // fresh block+slab per write. This is what collapses generic/069's million
  // tiny appends from a million blocks (O(N^2) read/write scans + slab-per-write
  // ENOSPC) to ~one block per slab. No bdev call and no remaining_space_ debit:
  // the slab was already charged when the block was created.
  // The fill and every block placed below are applied to the blob only once
  // the WHOLE extension is placed, in one co_await-free step with the size.
  // Published per target, the size was readable mid-extension (an unaligned
  // partial size, e.g. 1046240 of a 1 MiB page) by GetBlobSize, which a
  // hand-back or replica copy then took as the blob's size and truncated a
  // fsynced page to (#1154, #1157).
  clio::run::u64 spare_fill = 0;
  if (!blob_info.blocks_.empty()) {
    const BlobBlock &last = blob_info.blocks_.back();
    if (last.capacity_ > last.size_) {
      spare_fill = std::min(last.capacity_ - last.size_, additional_size);
      additional_size -= spare_fill;
    }
  }
  if (additional_size == 0) {
    // Entirely satisfied from spare capacity; no allocation needed.
    blob_info.blocks_.back().size_ += spare_fill;
    blob_info.total_size_cache_ = required_size;
    error_code = 0;
    CLIO_CO_RETURN;
  }
  std::vector<BlobBlock> staged;  // placed, not yet part of the blob

  // Snapshot available targets for the DPE. target_list_ is the contiguous
  // mirror of registered_targets_ — copying it under the read lock is O(N_live)
  // with no map iteration over empty slots.
  //
  // remaining_space_ is the one field the data path mutates: PutBlob debits and
  // Free credits the CANONICAL map entry only, lock-free, while the mirror is
  // refreshed lazily by the periodic StatTargets sweep
  // (performance.stat_targets_period_ms, 5 s by default). Feeding the DPE the
  // mirror's copy therefore places against free space that can be a full tick
  // out of date — and the failure is not symmetric: a tick that lands while a
  // tier is full pins the mirror at ~0, so every subsequent put is rejected for
  // "no target has space" even after the blobs holding that space are deleted.
  // Re-read the canonical value here so placement always sees real free space
  // (same reason GetCapacity iterates registered_targets_ directly).
  std::vector<TargetInfo> available_targets;
  const auto snapshot_targets = [&]() {
    clio::run::ScopedCoRwReadLock read_lock(target_lock_);
    available_targets = target_list_;
    for (auto &t : available_targets) {
      TargetInfo *canonical = registered_targets_.find(t.bdev_client_.pool_id_);
      if (canonical != nullptr) {
        t.remaining_space_ =
            ctp::ipc::atomic_ref<clio::run::u64>(canonical->remaining_space_)
                .load(std::memory_order_relaxed);
      }
      t.remaining_space_ = UsableSpace(t);
    }
  };
  { const auto t0 = pext_now(); snapshot_targets(); pext.snap += pext_us(t0, pext_now()); }
  // STARTUP RACE. This container is reachable before its Create has run
  // (PoolManager registers it first), and Create then awaits one broadcast
  // bdev create per target, which takes longer the more nodes there are.
  // A peer that finished its own startup earlier can send a put here in
  // that window; at 64 nodes a subset of nodes refused every seeding put
  // this way (rc 11), which the GPU flush path can only treat as fatal.
  // Wait for Create to finish, bounded, instead of refusing.
  if (available_targets.empty() &&
      !targets_ready_.load(std::memory_order_acquire)) {
    // CLIO_CTE_TARGETS_READY_WAIT_MS overrides the bound; 0 restores the old
    // behaviour (refuse at once), which the startup-race test relies on.
    static const clio::run::u64 kTargetsReadyWaitNs = [] {
      const char *e = std::getenv("CLIO_CTE_TARGETS_READY_WAIT_MS");
      const clio::run::u64 ms =
          (e != nullptr && *e) ? std::strtoull(e, nullptr, 10) : 120000ull;
      return ms * 1000ull * 1000ull;
    }();
    constexpr double kTargetsReadyPollUs = 1000.0;
    const clio::run::u64 wait_t0 = GetCurrentTimeNs();
    HLOG(kWarning,
         "ExtendBlob: a put arrived before this container registered any "
         "storage target; waiting for Create to finish");
    while (!targets_ready_.load(std::memory_order_acquire) &&
           GetCurrentTimeNs() - wait_t0 < kTargetsReadyWaitNs) {
      CLIO_CO_AWAIT(clio::run::yield(kTargetsReadyPollUs));
    }
    snapshot_targets();
    HLOG(kInfo, "ExtendBlob: targets {} after {} ms",
         available_targets.empty() ? "still absent" : "registered",
         (GetCurrentTimeNs() - wait_t0) / 1000000.0);
  }
  if (available_targets.empty()) {
    HLOG(kError,
         "ExtendBlob: no storage target registered on this container; the "
         "put of {} byte(s) is refused (clients see rc 11)",
         additional_size);
    undo_fill();
    if (shortfall != nullptr) {
      *shortfall = needed_size;
    }
    error_code = 1;
    CLIO_CO_RETURN;
  }

  // Use cached Data Placement Engine (built once in Create() from config)
  std::vector<TargetInfo> ordered_targets =
      dpe_->SelectTargets(available_targets, blob_score, additional_size);

  // A neighbor's target whose node is down cannot take the blocks: placing
  // there only fails the put (or, with neighborhood > 1, strands the blob on
  // a dead disk) (#1114).
  ordered_targets.erase(
      std::remove_if(ordered_targets.begin(), ordered_targets.end(),
                     [](const TargetInfo &t) { return !TargetNodeAlive(t); }),
      ordered_targets.end());

  // Capped placement (#1140): a node-local CACHE copy is derivable and
  // evictable, so it must not take durable capacity -- spilled onto a
  // long_term tier once the fast tiers filled, cache copies used up the
  // safe arrays fsynced data needed, and the cluster hit ENOSPC early.
  if (max_persistence_level >= 0) {
    ordered_targets.erase(
        std::remove_if(ordered_targets.begin(), ordered_targets.end(),
                       [max_persistence_level](const TargetInfo &t) {
                         return static_cast<int>(t.persistence_level_) >
                                max_persistence_level;
                       }),
        ordered_targets.end());
  }

  // Filter AFTER DPE by persistence level
  if (min_persistence_level > 0) {
    ordered_targets.erase(
        std::remove_if(ordered_targets.begin(), ordered_targets.end(),
                       [min_persistence_level](const TargetInfo &t) {
                         return static_cast<int>(t.persistence_level_) <
                                min_persistence_level;
                       }),
        ordered_targets.end());
  }

  // Filter by device health (TTL) using predictive failure model.
  //
  // Policy (per Luke Logan):
  //   TTL > 7 days  → always accept the device regardless of data type.
  //   TTL 1–7 days  → only accept if the data is volatile or nonvolatile
  //                   (i.e., NOT long-term persistent). Short-lived data
  //                   can still safely land on a degrading drive.
  //   TTL < 1 day   → reject the device entirely; imminent failure.
  ordered_targets.erase(
      std::remove_if(
          ordered_targets.begin(), ordered_targets.end(),
          [min_persistence_level](const TargetInfo &t) {
            const clio::run::u32 ttl = t.expected_ttl_days_;
            if (ttl > 7) {
              // Healthy device – always usable.
              return false;
            }
            if (ttl >= 1) {
              // Degrading device – only allow volatile / temporary data.
              // Reject if caller requires long-term persistence.
              return static_cast<int>(t.persistence_level_) >=
                     static_cast<int>(
                         clio::run::bdev::PersistenceLevel::kLongTerm);
            }
            // TTL < 1 day – device is effectively dead, always reject.
            return true;
          }),
      ordered_targets.end());

  if (ordered_targets.empty()) {
    // Say WHY nothing qualified (rate-limited): every registered target with
    // the inputs each filter above looks at. A refusal here reaches clio-fs
    // as a failed mkdir/create (rc 12), seen at 64+ nodes with all three
    // tiers registered and the Flare tier nearly empty.
    static std::atomic<clio::run::u64> no_candidate_logs{0};
    if (no_candidate_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
      std::string desc;
      for (const TargetInfo &t : available_targets) {
        desc += " [pool " + std::to_string(t.bdev_client_.pool_id_.major_) +
                " remaining " + std::to_string(t.remaining_space_) +
                " score " + std::to_string(t.target_score_) +
                " persistence " +
                std::to_string(static_cast<int>(t.persistence_level_)) +
                " ttl_days " + std::to_string(t.expected_ttl_days_) +
                " alive " + std::to_string(TargetNodeAlive(t) ? 1 : 0) + "]";
      }
      HLOG(kWarning,
           "ExtendBlob: no candidate target for {} byte(s) (blob score {}, "
           "min persistence {}, max persistence {}); {} registered:{}",
           additional_size, blob_score, min_persistence_level,
           max_persistence_level, available_targets.size(), desc);
    }
    undo_fill();
    if (shortfall != nullptr) {
      *shortfall = needed_size;
    }
    error_code = 2;
    CLIO_CO_RETURN;
  }

  // Allocate from pre-selected targets in order
  clio::run::u64 remaining_to_allocate = additional_size;
  for (const auto &selected_target_info : ordered_targets) {
    if (remaining_to_allocate == 0) {
      break;
    }

    clio::run::PoolId selected_target_id = selected_target_info.bdev_client_.pool_id_;

    // Copy target info under lock (can't hold lock across co_await)
    TargetInfo target_info_copy;
    bool found = false;
    const auto pext_c0 = pext_now();
    {
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      TargetInfo *target_info = registered_targets_.find(selected_target_id);
      if (target_info != nullptr) {
        target_info_copy = *target_info;
        target_info_copy.remaining_space_ = UsableSpace(*target_info);
        found = true;
      }
    }
    if (!found) {
      continue;
    }

    // Ask the bdev for the whole extent this target can cover, in ONE request.
    // Fragmentation across reused free blocks is the allocator's job now
    // (issue #820): it returns however many physical blocks it took, and the
    // blob's blocks_ vector carries those multi-block extents transparently to
    // read/write. This is what used to be worked around here by capping every
    // block at 64 KB so the bdev could always answer with one contiguous block
    // -- an anti-fragmentation policy that did not belong in the CTE.
    constexpr clio::run::u64 kAppendSlab = 4096;  // bdev slab granularity
    // Bytes the blob's SIZE must grow by from this target.
    clio::run::u64 logical_need =
        std::min(remaining_to_allocate, target_info_copy.remaining_space_);
    if (logical_need == 0) {
      continue;
    }
    // PHYSICAL to request: at least the logical need, but PREALLOCATE up to the
    // caller's hint (clio-fs asks for 64 KiB per PutBlob) so subsequent small
    // appends fill the last block's spare capacity_ in place instead of each
    // triggering a fresh allocation (and its bdev sub-task) under the write
    // token. The extra physical becomes spare capacity on the last block; only
    // `logical_need` bytes are published as size_. Capped by remaining_space_.
    clio::run::u64 req = std::min(std::max(logical_need, preallocate),
                                  target_info_copy.remaining_space_);
    std::vector<clio::run::bdev::Block> out_blocks;
    bool alloc_success = false;
    const auto pext_a0 = pext_now();
    pext.copy += pext_us(pext_c0, pext_a0);
    while (SpaceHeld()) {
      CLIO_CO_AWAIT(clio::run::yield(kSpaceHoldPollUs));
    }
    SpaceOp space_op(this, selected_target_id);
    CLIO_CO_AWAIT(AllocateFromTarget(target_info_copy, req,
                                     ReserveOf(target_info_copy), out_blocks,
                                     alloc_success));
    pext.alloc += pext_us(pext_a0, pext_now());
    if (!alloc_success || out_blocks.empty()) {
      // NAMED, NOT SWALLOWED. This `continue` used to be the only trace a
      // tier going out of space left anywhere: no log, no counter, nothing
      // to distinguish "device full" from "the bdev returned rc=1" from "the
      // call threw". A whole tier could fill and the CTE logs said nothing
      // at all, which is how a capacity failure reached a GPU page cache as
      // an unexplained stall. Debug level because the walk is ALLOWED to
      // fail here -- falling to the next target is the design -- and the
      // aggregate failure below is the line that matters.
      HLOG(kDebug,
           "ExtendBlob: target {} declined {} byte(s) (remaining {}); trying "
           "the next target",
           selected_target_id, req, target_info_copy.remaining_space_);
      continue;  // this target can't satisfy req; outer loop tries the next
    }

    // Distribute only `logical_need` logical bytes across the physical blocks
    // the bdev returned. Each block's size_ is its logical coverage and its
    // capacity_ is the PHYSICAL footprint (what it occupies and what free()
    // credits); when req > logical_need (preallocation) the trailing physical
    // is left as spare capacity_ on the last block(s) that received data — the
    // spare-capacity fast path above then consumes it on later appends with no
    // new allocation. No co_await in this loop, so total_size_cache_ advances
    // atomically with blocks_ wrt other tasks on this worker.
    clio::run::u64 need = logical_need;
    for (const auto &b : out_blocks) {
      const clio::run::u64 physical = b.size_;  // footprint
      const clio::run::u64 logical = std::min(physical, need);
      BlobBlock new_block(target_info_copy.bdev_client_,
                          target_info_copy.target_query_, b.offset_, logical,
                          physical);
      staged.push_back(new_block);
      need -= logical;
    }
    remaining_to_allocate -= (logical_need - need);  // logical actually placed
    (void)kAppendSlab;

    // Debit the CANONICAL target's remaining_space_ by the physical bytes taken
    // (mirror of FreeAllBlobBlocks' capacity_ credit).
    const auto pext_d0 = pext_now();
    if (const double pause_us = TestSpacePauseUs(); pause_us > 0) {
      CLIO_CO_AWAIT(clio::run::yield(pause_us));
    }
    space_op.Debit(out_blocks);
    pext.debit += pext_us(pext_d0, pext_now());
  }

  // Error condition: if we've exhausted all targets but still have remaining
  // space
  if (remaining_to_allocate > 0) {
    // Roll the partial allocation back (see undo_fill): free the blocks this
    // call placed and restore the size, so no reader ever sees bytes that
    // were never written. A retry (after eviction) asks for the whole
    // extension again.
    {
      BlobInfo placed;
      for (const auto &b : staged) placed.blocks_.push_back(b);
      undo_fill();
      if (!placed.blocks_.empty()) {
        clio::run::u32 free_rc = 0;
        CLIO_CO_AWAIT(FreeAllBlobBlocks(placed, free_rc));
      }
    }
    if (shortfall != nullptr) {
      *shortfall = needed_size;
    }
    // THE LINE THAT MATTERS, and it is a warning. Every candidate target was
    // walked and the blob still needs bytes, so the put is about to fail with
    // rc 13 and the caller's data has nowhere to go. Printing the per-tier
    // remainders here is what turns "the job wedged" into "DAOS is at zero",
    // which is the difference between reading a stack trace and reading a
    // capacity number.
    {
      std::string tiers;
      clio::run::ScopedCoRwReadLock read_lock(target_lock_);
      for (const auto &t : ordered_targets) {
        TargetInfo *ti = registered_targets_.find(t.bdev_client_.pool_id_);
        if (ti == nullptr) continue;
        tiers += " " + std::to_string(ti->remaining_space_);
      }
      HLOG(kWarning,
           "ExtendBlob: out of space for blob '{}' -- {} of {} byte(s) "
           "unplaced across {} target(s); remaining per target:{}",
           blob_info.blob_name_.str(), remaining_to_allocate, additional_size,
           ordered_targets.size(), tiers);
    }
    error_code = 3;
    CLIO_CO_RETURN;
  }

  // Success: we allocated exactly `additional_size`, so the blob now spans
  // required_size (== offset + size). Publish the fill, the new blocks and
  // the size together (no co_await between them).
  if (spare_fill != 0) blob_info.blocks_.back().size_ += spare_fill;
  for (const auto &b : staged) blob_info.blocks_.push_back(b);
  blob_info.BumpPlacementGen();  // #817: block layout changed
  blob_info.total_size_cache_ = required_size;
  error_code = 0;  // Success
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InvalidateCachedCopies(
    const TagId &tag_id, const std::string &blob_name, BlobInfo &blob_info,
    clio::run::u64 keep_node) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // A shadow copy (the owner's remote copy, which also serves this node's
  // cached reads) never invalidates: coherence is the owner's job, and the
  // owner does it for every change it makes. A shadow invalidating while it
  // holds the blob's write token deadlocked with the owner doing the same:
  // each side's cache-copy DelBlob waited in ReclaimCacheReplica for the
  // token the other held (#1282). A stand-in serving for a dead owner still
  // invalidates -- it is the primary until the owner returns.
  if (blob_info.shadow_ && !ServesBlob(blob_info, tag_id, blob_name)) {
    CLIO_CO_RETURN;
  }
  if (is_restart_) {
    // Registrations are not persisted, so a restarted container knows none,
    // yet other nodes' copies outlived its restart (a stale copy kept being
    // served after the blob was rewritten). The first change to each blob
    // after a restart drops its copy everywhere.
    bool first = false;
    {
      std::lock_guard<std::mutex> g(regs_reset_mu_);
      first = regs_reset_
                  .insert(std::to_string(tag_id.major_) + "." +
                          std::to_string(tag_id.minor_) + "." + blob_name)
                  .second;
    }
    if (first) {
      CLIO_CO_AWAIT(InvalidateEveryCachedCopy(tag_id, blob_name, keep_node));
    }
  }
  if (blob_info.replica_nodes_.empty()) CLIO_CO_RETURN;
  // Snapshot and clear: a re-registration during the awaits below must not
  // dangle this iteration; caches re-register when they re-populate.
  std::vector<clio::run::u64> inval_nodes;
  for (size_t ni = 0; ni < blob_info.replica_nodes_.size(); ++ni) {
    inval_nodes.push_back(blob_info.replica_nodes_[ni]);
  }
  blob_info.replica_nodes_.clear();
  const clio::run::u64 self_node = CLIO_IPC->GetNodeId();
  HLOG(kInfo, "[COH] blob={} inval {} node(s) (keep={} ver={})", blob_name,
       inval_nodes.size(), keep_node, blob_info.last_modified_);
  // All at once, so one slow node costs one wait, not one per node; a node
  // already known dead is parked for a resend instead of being waited on
  // while the caller holds the blob's write token.
  std::vector<std::pair<clio::run::u64, clio::run::Future<DelBlobTask>>> sent;
  for (clio::run::u64 node : inval_nodes) {
    // This container IS the owner (nothing cached here); a put's writer
    // holds these very bytes and is re-registered by the put.
    if (node == self_node || node == keep_node) continue;
    if (!ContainerNodeAlive(pool_id_, static_cast<clio::run::u32>(node))) {
      NotePendingInval(node, tag_id, blob_name);
      continue;
    }
    // Cache copy only: a registered node may also hold a durable replica.
    sent.emplace_back(node, client_.AsyncDelBlob(
        tag_id, blob_name,
        clio::run::PoolQuery::Physical(static_cast<clio::run::u32>(node)),
        kDelCacheCopyOnly));
  }
  for (auto &s : sent) {
    CLIO_CO_AWAIT(s.second);
    const clio::run::u32 rc = s.second->GetReturnCode();
    if (rc == 0) continue;
    // "Not found" means the copy was already gone. An unreachable node may
    // be alive behind a partition with its cache intact: keep the
    // invalidation and resend it when the node answers again.
    HLOG(kDebug, "cache invalidation of {} on node {} returned rc={}",
         blob_name, s.first, rc);
    if (IsNodeLostRc(rc) ||
        !ContainerNodeAlive(pool_id_, static_cast<clio::run::u32>(s.first))) {
      NotePendingInval(s.first, tag_id, blob_name);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::RollbackFailedPut(BlobInfo &blob_info,
                                           clio::run::u64 old_size,
                                           float blob_score,
                                           const TagId &tag_id,
                                           const std::string &blob_name) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // A failed copy-on-write replace (#1619): drop the fresh extents (nothing
  // logged names them) and put the old layout back, bytes untouched.
  if (!blob_info.cow_old_blocks_.empty()) {
    clio::run::u32 free_rc = 0;
    CLIO_CO_AWAIT(FreeAllBlobBlocks(blob_info, free_rc));
    blob_info.blocks_ = std::move(blob_info.cow_old_blocks_);
    blob_info.cow_old_blocks_.clear();
    blob_info.RecomputeTotalSize();
    blob_info.BumpPlacementGen();
    CLIO_CO_RETURN;
  }
  // Only a put that GREW the blob can be undone: the bytes past old_size were
  // never acknowledged, so dropping them restores exactly the last committed
  // state. A failed overwrite of [0, old_size) cannot be rolled back -- those
  // bytes are gone either way -- and the blob keeps its size so the rest of
  // it stays readable.
  clio::run::u64 cur_size = blob_info.GetTotalSize();
  if (cur_size <= old_size) {
    CLIO_CO_RETURN;
  }
  clio::run::u32 shrink_rc = 0;
  const BlobWalKey wal_key{tag_id, &blob_name};
  CLIO_CO_AWAIT(ResizeBlob(blob_info, old_size, blob_score, shrink_rc, 0,
                           nullptr, &wal_key));
  if (shrink_rc != 0) {
    HLOG(kError,
         "PutBlob rollback: could not shrink blob '{}' from {} to {} bytes "
         "(rc={}); its tail may read back unwritten",
         blob_name, cur_size, old_size, shrink_rc);
    CLIO_CO_RETURN;
  }
  HLOG(kWarning,
       "PutBlob failed; rolled blob '{}' back from {} to its committed {} "
       "bytes",
       blob_name, cur_size, old_size);
  // The grow was already logged as a kExtendBlob layout. Log the rolled-back
  // layout after it, on the same shard, so replay lands on the committed
  // state instead of resurrecting the unwritten blocks.
  if (!blob_txn_logs_.empty()) {
    clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
    TxnExtendBlob txn;
    txn.tag_major_ = tag_id.major_;
    txn.tag_minor_ = tag_id.minor_;
    txn.blob_name_ = blob_name;
    for (const auto &blk : blob_info.blocks_) {
      TxnExtendBlobBlock tb;
      tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
      tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
      tb.target_query_ = blk.target_query_;
      tb.target_offset_ = blk.target_offset_;
      tb.size_ = blk.size_;
      txn.new_blocks_.push_back(tb);
    }
    blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendBlob,
                                                     txn);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::NotePendingInval(clio::run::u64 node, const TagId &tag_id,
                               const std::string &blob_name) {
  std::lock_guard<std::mutex> g(pending_inval_mu_);
  pending_inval_[node][std::to_string(tag_id.major_) + "." +
                       std::to_string(tag_id.minor_) + "." + blob_name] =
      std::make_pair(tag_id, blob_name);
}

clio::run::TaskResume Runtime::RetryPendingInvals() {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    std::vector<std::pair<clio::run::u64,
                          std::vector<std::pair<TagId, std::string>>>>
        todo;
    {
      std::lock_guard<std::mutex> g(pending_inval_mu_);
      for (auto it = pending_inval_.begin(); it != pending_inval_.end();) {
        if (!ContainerNodeAlive(pool_id_,
                                static_cast<clio::run::u32>(it->first))) {
          ++it;
          continue;
        }
        std::vector<std::pair<TagId, std::string>> blobs;
        for (auto &kv : it->second) blobs.push_back(kv.second);
        todo.emplace_back(it->first, std::move(blobs));
        it = pending_inval_.erase(it);
      }
    }
    for (auto &nb : todo) {
      clio::run::u32 sent = 0;
      for (auto &b : nb.second) {
        auto inval = client_.AsyncDelBlob(
            b.first, b.second,
            clio::run::PoolQuery::Physical(
                static_cast<clio::run::u32>(nb.first)),
            kDelCacheCopyOnly);
        CLIO_CO_AWAIT(inval);
        if (inval->GetReturnCode() != 0 &&
            IsNodeLostRc(inval->GetReturnCode())) {
          NotePendingInval(nb.first, b.first, b.second);
        } else {
          ++sent;
        }
      }
      HLOG(kInfo, "[COH] node {} is reachable again: delivered {} of {} "
           "cache invalidation(s) it missed", nb.first, sent,
           nb.second.size());
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::InvalidateEveryCachedCopy(
    const TagId &tag_id, const std::string &blob_name,
    clio::run::u64 keep_node) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  const clio::run::u32 n = PoolContainers(pool_id_);
  const clio::run::u64 self_node = CLIO_IPC->GetNodeId();
  for (clio::run::u32 c = 0; c < n; ++c) {
    // Container ids are node ids. A dead node's cache died with it.
    if (c == self_node || c == keep_node) continue;
    if (!ContainerNodeAlive(pool_id_, c)) {
      // Dead or cut off: if it is only cut off its cache survives.
      NotePendingInval(c, tag_id, blob_name);
      continue;
    }
    auto inval = client_.AsyncDelBlob(tag_id, blob_name,
                                      clio::run::PoolQuery::Physical(c),
                                      kDelCacheCopyOnly);
    CLIO_CO_AWAIT(inval);
    if (inval->GetReturnCode() != 0 &&
        IsNodeLostRc(inval->GetReturnCode())) {
      NotePendingInval(c, tag_id, blob_name);
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ShrinkReplica(const TagId &tag_id,
                                             const std::string &blob_name,
                                             BlobInfo &blob_info, size_t idx,
                                             clio::run::u64 new_size) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  if (idx >= blob_info.replicas_.size()) CLIO_CO_RETURN;
  BlobInfo dropped;
  {
    Replica &rep = blob_info.replicas_[idx];
    if (!CutBlocks(&rep.blocks_, new_size, &dropped)) CLIO_CO_RETURN;
    rep.total_size_cache_ = new_size;
    blob_info.BumpPlacementGen();
    // Before the free, which is durable at once (#1513).
    LogReplicaLayout(tag_id, blob_name, static_cast<clio::run::u32>(idx + 1),
                     rep);
  }
  clio::run::u32 err = 0;
  CLIO_CO_AWAIT(FreeAllBlobBlocks(dropped, err));
  if (err != 0) {
    HLOG(kWarning, "ShrinkReplica: freeing the end of replica {} of {}: rc={}",
         idx + 1, blob_name, err);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::LogReplicaLayout(const TagId &tag_id,
                               const std::string &blob_name,
                               clio::run::u32 replica_idx,
                               const Replica &rep) {
  if (blob_txn_logs_.empty()) return;
  clio::run::u32 wid = CLIO_CUR_WORKER->GetWorkerStats().worker_id_;
  TxnExtendReplica txn;
  txn.tag_major_ = tag_id.major_;
  txn.tag_minor_ = tag_id.minor_;
  txn.blob_name_ = blob_name;
  txn.replica_ = replica_idx;
  txn.replica_name_ = rep.name_.str();
  txn.score_ = rep.score_;
  txn.flags_ = rep.flags_;
  txn.transform_flags_ = rep.transform_flags_;
  txn.min_score_ = rep.min_score_;
  for (const auto &blk : rep.blocks_) {
    TxnExtendBlobBlock tb;
    tb.bdev_major_ = blk.bdev_client_.pool_id_.major_;
    tb.bdev_minor_ = blk.bdev_client_.pool_id_.minor_;
    tb.target_query_ = blk.target_query_;
    tb.target_offset_ = blk.target_offset_;
    tb.size_ = blk.size_;
    txn.new_blocks_.push_back(tb);
  }
  blob_txn_logs_[wid % blob_txn_logs_.size()]->Log(TxnType::kExtendReplica,
                                                   txn);
}

bool Runtime::IsDurablePool(const clio::run::PoolId &pool_id) {
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  TargetInfo *tinfo = registered_targets_.find(pool_id);
  return tinfo != nullptr && tinfo->persistence_level_ !=
                                 clio::run::bdev::PersistenceLevel::kVolatile;
}

clio::run::TaskResume Runtime::ResizeBlob(BlobInfo &blob_info, clio::run::u64 new_size,
                                    float blob_score, clio::run::u32 &error_code,
                                    int min_persistence_level,
                                    clio::run::u64 *shortfall,
                                    const BlobWalKey *wal_key) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  error_code = 0;
  if (shortfall != nullptr) {
    *shortfall = 0;
  }
  clio::run::u64 current_size = blob_info.GetTotalSize();
  if (new_size == current_size) {
    CLIO_CO_RETURN;
  }
  if (new_size > current_size) {
    // Grow: allocate appended blocks up to new_size (shared with ExtendBlob)...
    CLIO_CO_AWAIT(ExtendBlob(blob_info, 0, new_size, blob_score, error_code,
                             min_persistence_level, /*preallocate=*/0,
                             shortfall));
    if (error_code != 0) {
      CLIO_CO_RETURN;
    }
    // ...then zero the grown region. Newly allocated blocks are not zeroed
    // (the bdev recycles freed blocks), and a resize-grow (e.g. ftruncate up,
    // or a truncate-down whose target exceeds the blob's physical extent after
    // sparse writes) must read back as zeros. Unlike PutBlob, no caller data
    // overwrites this region, so zero all of [current_size, new_size).
    clio::run::u64 grow = new_size - current_size;
    auto *ipc_mgr = CLIO_IPC;
    ctp::ipc::FullPtr<char> zbuf = ipc_mgr->AllocateBuffer(grow);
    if (zbuf.IsNull()) {
      error_code = 4;
      CLIO_CO_RETURN;
    }
    std::memset(zbuf.ptr_, 0, grow);
    clio::run::u32 zero_result = 0;
    CLIO_CO_AWAIT(ModifyExistingData(blob_info.blocks_,
                                zbuf.shm_.template Cast<void>(), grow,
                                current_size, zero_result));
    ipc_mgr->FreeBuffer(zbuf);
    error_code = zero_result;
    CLIO_CO_RETURN;
  }

  // Shrink: keep the blocks covering [0, new_size); free the rest. The block
  // straddling new_size is trimmed logically (its physical tail stays
  // allocated within that block and is reclaimed when the block is freed).
  //
  // issue #753 (reader half): the dropped extents are about to go back to the
  // bdev free pool, but an in-flight GetBlob's snapshot may still reference
  // them mid-ReadData (readers hold no lock during I/O). Drain pinned readers
  // first. This is the chokepoint shared by BOTH shrink callers (Truncate and
  // PutBlob's replace path), each of which holds the per-blob write token —
  // which is what guarantees at most one drainer per blob.
  blob_info.BeginDrainReaders();
  BlobReaderDrainGuard reader_drain_guard(&blob_info);
  while (blob_info.HasReadPins()) {
    CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
  }

  std::vector<BlobBlock> keep;
  std::vector<BlobBlock> drop;
  bool trimmed = false;  // the last kept block was cut short
  clio::run::u64 block_start = 0;
  for (size_t i = 0; i < blob_info.blocks_.size(); ++i) {
    BlobBlock blk = blob_info.blocks_[i];
    clio::run::u64 block_end = block_start + blk.size_;
    if (block_start >= new_size) {
      drop.push_back(blk);  // entirely beyond the new end
    } else if (block_end > new_size) {
      blk.size_ = new_size - block_start;  // boundary block: trim
      trimmed = true;
      keep.push_back(blk);
    } else {
      keep.push_back(blk);
    }
    block_start = block_end;
  }

  // Rebuild blocks_ with only the kept blocks.
  blob_info.blocks_.clear();
  for (auto &b : keep) {
    blob_info.blocks_.push_back(b);
  }
  // #817: the dropped blocks go back to the bdev free pool and can be handed
  // to another blob, so a client copying from them must be told to discard.
  blob_info.BumpPlacementGen();
  // The kept blocks span exactly [0, new_size) (the boundary block was trimmed),
  // so the O(1) size cache is precisely new_size.
  blob_info.total_size_cache_ = new_size;
  blob_info.NoteTruncated(new_size);  // lost bytes past the cut are discarded
  // #1513: the kept layout reaches the WAL before the dropped blocks are
  // freed. A free is durable at once in the bdev's allocator log; were the
  // caller's record (logged after this returns) lost to a kill, replay would
  // restore the old layout over extents another blob has since been given.
  // Only the tail changed (#1488): the blocks before the cut are as logged.
  if (wal_key != nullptr && !drop.empty()) {
    LogPutLayout(wal_key->tag_id_, *wal_key->blob_name_, blob_info,
                 trimmed ? keep.size() - 1 : keep.size(), GetWallTimeNs());
  }
  const bool kill_hook = !drop.empty() &&
                         KillAfterFreeArmed(blob_info.blob_name_.str()) &&
                         HasDurableBlock(drop);

  // Free the dropped blocks, grouped by pool, and credit remaining_space_
  // (mirrors FreeAllBlobBlocks).
  std::unordered_map<clio::run::PoolId, std::pair<clio::run::PoolQuery,
                                            std::vector<clio::run::bdev::Block>>>
      blocks_by_pool;
  for (const auto &blob_block : drop) {
    clio::run::PoolId pool_id = blob_block.bdev_client_.pool_id_;
    clio::run::bdev::Block block;
    block.offset_ = blob_block.target_offset_;
    block.size_ = blob_block.capacity_;  // free the PHYSICAL slab, not size_
    block.block_type_ = 0;
    if (blocks_by_pool.find(pool_id) == blocks_by_pool.end()) {
      blocks_by_pool[pool_id] = std::make_pair(
          blob_block.target_query_, std::vector<clio::run::bdev::Block>());
    }
    blocks_by_pool[pool_id].second.push_back(block);
  }
  for (const auto &pool_entry : blocks_by_pool) {
    const clio::run::PoolId &pool_id = pool_entry.first;
    const clio::run::PoolQuery &target_query = pool_entry.second.first;
    const std::vector<clio::run::bdev::Block> &blocks = pool_entry.second.second;
    if (TraceCopyReadsEnv() >= 3) {
      std::string layout;
      for (const auto &b : blocks) {
        layout += std::to_string(pool_id.major_) + ":" +
                  std::to_string(b.offset_) + "+" + std::to_string(b.size_) +
                  " ";
      }
      HLOG(kWarning, "[extent-free] resize blob={} to={} blocks=[{}]",
           blob_info.blob_name_.str(), new_size, layout);
    }
    clio::run::u32 free_result = 0;
    while (SpaceHeld()) {
      CLIO_CO_AWAIT(clio::run::yield(kSpaceHoldPollUs));
    }
    SpaceOp space_op(this, pool_id);
    CLIO_CO_AWAIT(DropBlocks(pool_id, target_query, blocks, free_result));
    if (const double pause_us = TestSpacePauseUs(); pause_us > 0) {
      CLIO_CO_AWAIT(clio::run::yield(pause_us));
    }
    if (free_result == 0) space_op.Credit(blocks);
  }
  if (kill_hook) KillAfterFree(blob_info.blob_name_.str());
  error_code = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

namespace {
/**
 * Whether two pool queries name the same place: the same routing mode, and
 * for DirectId / DirectHash the same container id / hash.
 * @param a a query
 * @param b another
 * @return true if a write to either lands on the same container
 */
bool SameRoute(const clio::run::PoolQuery &a, const clio::run::PoolQuery &b) {
  if (a.GetRoutingMode() != b.GetRoutingMode()) return false;
  if (a.IsDirectIdMode()) return a.GetContainerId() == b.GetContainerId();
  if (a.IsDirectHashMode()) return a.GetHash() == b.GetHash();
  return true;
}
}  // namespace

void Runtime::FlushWriteRun(
    WriteRun &run, ctp::ipc::ShmPtr<> data,
    std::vector<clio::run::Future<clio::run::bdev::WriteTask>> &write_tasks,
    std::vector<size_t> &expected_write_sizes,
    std::vector<std::pair<clio::run::u64, clio::run::u64>> &write_targets) {
  if (!run.open) return;
  clio::run::bdev::Client client = run.client;
  write_tasks.push_back(client.AsyncWrite(run.query, run.blocks,
                                          data + run.data_off, run.size));
  expected_write_sizes.push_back(run.size);
  write_targets.emplace_back(run.pool.ToU64(), run.first_off);
  run.open = false;
}

clio::run::TaskResume Runtime::ModifyExistingData(
    const clio::run::priv::vector<BlobBlock> &blocks, ctp::ipc::ShmPtr<> data, size_t data_size,
    size_t data_offset_in_blob, clio::run::u32 &error_code,
    size_t start_block_idx, size_t start_block_offset_in_blob) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN

  static thread_local size_t mod_count = 0;
  static thread_local double t_setup_ms = 0, t_vec_alloc_ms = 0;
  static thread_local double t_async_send_ms = 0, t_co_await_ms = 0;
  ctp::Timer timer;

  // Step 1: Initially store the remaining_size equal to data_size
  size_t remaining_size = data_size;

  // Vector to store async write tasks for later waiting
  std::vector<clio::run::Future<clio::run::bdev::WriteTask>> write_tasks;
  std::vector<size_t> expected_write_sizes;
  std::vector<std::pair<clio::run::u64, clio::run::u64>> write_targets;
  WriteRun run;

  // Step 2: Store the offset of the block in the blob. Normally the first block
  // is at offset 0; a tail-write hint lets the caller start mid-list (the block
  // at start_block_idx begins at start_block_offset_in_blob), skipping an
  // O(blocks) rescan for appends.
  size_t block_offset_in_blob = start_block_offset_in_blob;

  // Iterate over every block in the blob (from the hinted start).
  for (size_t block_idx = start_block_idx; block_idx < blocks.size(); ++block_idx) {
    const BlobBlock &block = blocks[block_idx];

    // Step 7: If remaining size is 0, quit the for loop
    if (remaining_size == 0) {
      break;
    }

    // Step 3: Check if the data we are writing is within the range
    // [block_offset_in_blob, block_offset_in_blob + block.size)
    size_t block_end_in_blob = block_offset_in_blob + block.size_;
    size_t data_end_in_blob = data_offset_in_blob + data_size;

    if (data_offset_in_blob < block_end_in_blob &&
        data_end_in_blob > block_offset_in_blob) {
      // Logged only for blocks this write touches. Logging every block the
      // scan passes made a Debug build emit O(blocks) lines per put -- on a
      // blob grown by appends, quadratic output that throttled the whole
      // write path on stderr (cte_concurrent_same_blob_*: ~75k lines/run).
      HLOG(kDebug,
           "ModifyExistingData: block[{}] - target_offset={}, size={}, "
           "pool_id={}",
           block_idx, block.target_offset_, block.size_,
           block.bdev_client_.pool_id_.ToU64());
      // Step 4: Clamp the range
      timer.Resume();
      size_t write_start_in_blob =
          std::max(data_offset_in_blob, block_offset_in_blob);
      size_t write_end_in_blob = std::min(data_end_in_blob, block_end_in_blob);
      size_t write_size = write_end_in_blob - write_start_in_blob;
      size_t write_start_in_block = write_start_in_blob - block_offset_in_blob;
      size_t data_buffer_offset = write_start_in_blob - data_offset_in_blob;

      clio::run::bdev::Block bdev_block(
          block.target_offset_ + write_start_in_block, write_size, 0);
      ctp::ipc::ShmPtr<> data_ptr = data + data_buffer_offset;
      if (TracePutEnv()) {
        HLOG(kInfo, "[TRACE-PUT] write blob_off={} size={} blk={} blk_start={} blk_size={} pool={} toff={}",
             write_start_in_blob, write_size, block_idx, block_offset_in_blob,
             block.size_, block.bdev_client_.pool_id_, bdev_block.offset_);
      }
      timer.Pause();
      t_setup_ms += timer.GetMsec();
      timer.Reset();

      // Level collapse, mirroring ReadData's direct-read: a node-local mem
      // transport services the write RIGHT HERE on this fiber. No dispatched
      // task, no await, none of the per-level await-resume latency that made
      // a page flush cost ~1 ms against the ~150 us the copy itself takes.
      // Any failure falls through to the task path unchanged.
      static const bool direct_write_enabled = [] {
        const char *e = getenv("CLIO_DIRECT_WRITE");
        return e == nullptr || e[0] != '0';
      }();
      if (direct_write_enabled &&
          TargetIsNodeLocal(block.target_query_, block.bdev_client_.pool_id_)) {
        auto *ipc_mgr = CLIO_IPC;
        const char *src = ipc_mgr->ToFullPtr(data_ptr).Cast<char>().ptr_;
        void *pending = nullptr;
        if (src != nullptr &&
            clio_direct_write(block.bdev_client_.pool_id_.ToU64(),
                              bdev_block.offset_, write_size, src,
                              &pending) == 0) {
          if (pending != nullptr) {
            // The DMA is still in flight on a borrowed stream. Yield-poll
            // rather than blocking: the ~90us a 1MB copy takes is exactly
            // the window in which this worker can run its OTHER puts, and
            // busy-spinning it was what pinned flush throughput to worker
            // CPU instead of the copy engine.
            while (!ctp::GpuApi::StreamQuery(pending)) {
              CLIO_CO_AWAIT(clio::run::yield(10.0));
            }
            ctp::GpuApi::ReturnStream(pending);
          }
          remaining_size -= write_size;
          block_offset_in_blob += block.size_;
          continue;
        }
      }

      // One write per run of consecutive blocks on the same target (#1160):
      // a 1 MiB page used to reach safe_bdev as 16 single-chunk writes that
      // each paid an intent-log, stripe-lock and parity cycle and contended
      // on the stripes they shared. As one write it is a whole stripe,
      // encoded from its own bytes. The transports write a block list from
      // one contiguous buffer, which consecutive blocks of a put are.
      timer.Resume();
      if (run.open && run.pool == block.bdev_client_.pool_id_ &&
          SameRoute(run.query, block.target_query_) &&
          run.data_off + run.size == data_buffer_offset) {
        run.blocks.push_back(bdev_block);
        run.size += write_size;
      } else {
        FlushWriteRun(run, data, write_tasks, expected_write_sizes,
                      write_targets);
        run.open = true;
        run.pool = block.bdev_client_.pool_id_;
        run.query = block.target_query_;
        run.client = block.bdev_client_;
        run.blocks.clear();
        run.blocks.push_back(bdev_block);
        run.data_off = data_buffer_offset;
        run.size = write_size;
        run.first_off = bdev_block.offset_;
      }
      timer.Pause();
      t_async_send_ms += timer.GetMsec();
      timer.Reset();

      remaining_size -= write_size;
    }

    // Update block offset for next iteration
    block_offset_in_blob += block.size_;
  }
  FlushWriteRun(run, data, write_tasks, expected_write_sizes, write_targets);

  // Step 7: Wait for all Async write operations to complete
  timer.Resume();
  for (size_t task_idx = 0; task_idx < write_tasks.size(); ++task_idx) {
    auto &task = write_tasks[task_idx];
    size_t expected_size = expected_write_sizes[task_idx];
    CLIO_CO_AWAIT(task);
    // Premature-resume settle (issue #705): mirror of the ReadData settle —
    // a bdev write handler that suspends in its POSIX-AIO poll loop can
    // signal this awaiter before its final `bytes_written_` store, which is
    // how reorganize-to-file-tier "put failed" flakes (3/96) presented in
    // the docker CI job. Give the handler a bounded window to finish.
    if (task->bytes_written_ != expected_size) {
      // LCOV_EXCL_START only reachable under the issue-#705 race, which needs
      // a yielding bdev backend (containerized POSIX-AIO fallback).
      for (int settle = 0;
           settle < 2000 && task->bytes_written_ != expected_size; ++settle) {
        CLIO_CO_AWAIT(clio::run::yield(50.0));
      }
      // LCOV_EXCL_STOP
    }
    if (task->bytes_written_ != expected_size) {
      // The device failed the write (or the issue-#705 race outlived the
      // settle). A device out of space (a full disk, a DAOS pool with no
      // room: io_error_ kNoSpace) is reported as such, so a filesystem
      // returns ENOSPC instead of EIO; anything else is an I/O error.
      const bool no_space =
          task->io_error_ ==
          static_cast<clio::run::u32>(ctp::IoError::kNoSpace);
      HLOG(kError,
           "ModifyExistingData: WRITE FAILED - task[{}] wrote {} bytes, "
           "expected {} (bdev pool {} offset {} rc={} io_error={})",
           task_idx, task->bytes_written_, expected_size,
           write_targets[task_idx].first, write_targets[task_idx].second,
           task->GetReturnCode(),
           ctp::IoErrorName(static_cast<ctp::IoError>(task->io_error_)));
      error_code = no_space ? kPutWriteNoSpaceErr : kPutWriteIoErr;
      CLIO_CO_RETURN;
    }
  }
  for (size_t written : expected_write_sizes) {
    bytes_since_commit_.fetch_add(written, std::memory_order_relaxed);
  }
  timer.Pause();
  t_co_await_ms += timer.GetMsec();
  timer.Reset();

  ++mod_count;
  if (mod_count % 100 == 0) {
    HLOG(kDebug,
         "[ModifyExistingData] ops={} setup={:.3f} ms vec_alloc={:.3f} ms "
         "async_send={:.3f} ms co_await={:.3f} ms",
         mod_count, t_setup_ms, t_vec_alloc_ms, t_async_send_ms, t_co_await_ms);
    t_setup_ms = t_vec_alloc_ms = t_async_send_ms = t_co_await_ms = 0;
  }

  error_code = 0;  // Success
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReadData(const clio::run::priv::vector<BlobBlock> &blocks,
                                  ctp::ipc::ShmPtr<> data, size_t data_size,
                                  size_t data_offset_in_blob,
                                  clio::run::u32 &error_code,
                                  size_t *bytes_covered) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "ReadData: blocks={}, data_size={}, data_offset_in_blob={}",
       blocks.size(), data_size, data_offset_in_blob);

  // Step 1: Initially store the remaining_size equal to data_size
  size_t remaining_size = data_size;

  // Vector to store async read tasks for later waiting
  std::vector<clio::run::Future<clio::run::bdev::ReadTask>> read_tasks;
  std::vector<size_t> expected_read_sizes;

  // Step 2: Store the offset of the block in the blob. The first block is
  // offset 0
  size_t block_offset_in_blob = 0;

  // Iterate over every block in the blob
  for (size_t block_idx = 0; block_idx < blocks.size(); ++block_idx) {
    const BlobBlock &block = blocks[block_idx];

    // Step 7: If remaining size is 0, quit the for loop
    if (remaining_size == 0) {
      break;
    }

    // Step 3: Check if the data we are reading is within the range
    // [block_offset_in_blob, block_offset_in_blob + block.size)
    size_t block_end_in_blob = block_offset_in_blob + block.size_;
    size_t data_end_in_blob = data_offset_in_blob + data_size;

    if (data_offset_in_blob < block_end_in_blob &&
        data_end_in_blob > block_offset_in_blob) {
      // Only blocks the read touches are logged (see ModifyExistingData).
      HLOG(kDebug,
           "ReadData: block[{}] - target_offset={}, size={}, pool_id={}",
           block_idx, block.target_offset_, block.size_,
           block.bdev_client_.pool_id_.ToU64());
      // Step 4: Clamp the range [data_offset_in_blob, data_offset_in_blob +
      // data_size) to the range [block_offset_in_blob, block_offset_in_blob +
      // block.size)
      size_t read_start_in_blob =
          std::max(data_offset_in_blob, block_offset_in_blob);
      size_t read_end_in_blob = std::min(data_end_in_blob, block_end_in_blob);
      size_t read_size = read_end_in_blob - read_start_in_blob;

      // Calculate offset within the block
      size_t read_start_in_block = read_start_in_blob - block_offset_in_blob;

      // Calculate offset into the data buffer
      size_t data_buffer_offset = read_start_in_blob - data_offset_in_blob;

      HLOG(kDebug,
           "ReadData: block[{}] - reading read_size={}, "
           "read_start_in_block={}, data_buffer_offset={}",
           block_idx, read_size, read_start_in_block, data_buffer_offset);

      // Step 5: Perform async read on the range
      clio::run::bdev::Block bdev_block(
          block.target_offset_ + read_start_in_block, read_size, 0);
      ctp::ipc::ShmPtr<> data_ptr = data + data_buffer_offset;

      // Level collapse (fault-chain): if the target bdev is node-local and
      // registered a direct-read entry (mem transport, unthrottled), read it
      // RIGHT HERE on this fiber. No dispatched task, no await, and — the
      // measured point — no per-level await-RESUME latency (~240 µs each,
      // stacked 2-3 deep on the task path). Any failure falls through to the
      // task path unchanged.
      static const bool direct_read_enabled = [] {
        const char *e = getenv("CLIO_DIRECT_READ");
        return e == nullptr || e[0] != '0';
      }();
      if (direct_read_enabled &&
          TargetIsNodeLocal(block.target_query_, block.bdev_client_.pool_id_)) {
        auto *ipc_mgr = CLIO_IPC;
        char *dst = ipc_mgr->ToFullPtr(data_ptr).Cast<char>().ptr_;
        if (dst != nullptr) {
          unsigned long long ev_d0 = clio::run::CycleNow();
          if (clio_direct_read(block.bdev_client_.pool_id_.ToU64(),
                               bdev_block.offset_, read_size, dst) == 0) {
            clio_evlat_add(7, clio::run::CycleNow() - ev_d0);  // ch7: direct_read
            remaining_size -= read_size;
            block_offset_in_blob += block.size_;
            continue;
          }
        }
      }

      // Wrap single block in clio::run::priv::vector for AsyncRead
      clio::run::priv::vector<clio::run::bdev::Block> blocks(CTP_MALLOC);
      blocks.push_back(bdev_block);

      clio::run::bdev::Client cte_clientcopy = block.bdev_client_;
      auto read_task = cte_clientcopy.AsyncRead(block.target_query_, blocks,
                                                data_ptr, read_size);

      read_tasks.push_back(std::move(read_task));
      expected_read_sizes.push_back(read_size);

      // Step 6: Subtract the amount of data we have read from the
      // remaining_size
      remaining_size -= read_size;
    }

    // Update block offset for next iteration
    block_offset_in_blob += block.size_;
  }

  // Step 7: Wait for all Async read operations to complete
  HLOG(kDebug, "ReadData: Waiting for {} async read tasks to complete",
       read_tasks.size());
  for (size_t task_idx = 0; task_idx < read_tasks.size(); ++task_idx) {
    auto &task = read_tasks[task_idx];
    size_t expected_size = expected_read_sizes[task_idx];

    CLIO_CO_AWAIT(task);

    HLOG(kDebug,
         "ReadData: task[{}] completed - bytes_read={}, expected={}, status={}",
         task_idx, task->bytes_read_, expected_size,
         (task->bytes_read_ == expected_size ? "SUCCESS" : "FAILED"));

    // Premature-resume settle (issue #705): when the bdev handler suspends
    // mid-read (the fs transport's POSIX-AIO poll loop yields; the mem
    // transport never does), this awaiter can resume BEFORE the handler's
    // final `bytes_read_` store — CI logs show the same task reporting
    // "read 0" in this check and "read 65536" one statement later. Give the
    // handler a bounded window to finish before declaring a short read.
    if (task->bytes_read_ != expected_size) {
      // LCOV_EXCL_START only reachable under the issue-#705 race, which needs
      // a yielding bdev backend (containerized POSIX-AIO fallback).
      for (int settle = 0;
           settle < 2000 && task->bytes_read_ != expected_size; ++settle) {
        CLIO_CO_AWAIT(clio::run::yield(50.0));
      }
      // LCOV_EXCL_STOP
    }

    if (task->bytes_read_ != expected_size) {
      HLOG(kError,
           "ReadData: READ FAILED - task[{}] read {} bytes, expected {}",
           task_idx, task->bytes_read_, expected_size);
      // Wait for all remaining in-flight tasks before returning to avoid
      // use-after-free when buffers are freed by the caller.
      for (size_t j = task_idx + 1; j < read_tasks.size(); ++j) {
        CLIO_CO_AWAIT(read_tasks[j]);
      }
      // Not 1 ("no such blob"): a reader would serve that as zeros.
      error_code = kGetBlobIoErrorRc;
      CLIO_CO_RETURN;
    }
  }

  HLOG(kDebug, "ReadData: All read tasks completed successfully");
  // HOW MUCH THE BLOCKS ACTUALLY COVERED. `remaining_size` was tracked all
  // along and never checked, so a range no block covers fell straight
  // through to success having written nothing -- the caller then read its
  // own untouched buffer and could not tell. Report it; the caller knows
  // the blob's declared size and so can tell a legitimate short read past
  // EOF from a layout that failed to cover live bytes.
  if (bytes_covered != nullptr) {
    *bytes_covered = data_size - remaining_size;
  }
  if (remaining_size != 0) {
    static const bool trace = getenv("CLIO_SHORT_READ_TRACE") != nullptr;
    if (trace) {
      fprintf(stderr, "[shortread] blocks=%zu want=%zu off=%zu UNCOVERED=%zu\n",
              blocks.size(), data_size, data_offset_in_blob, remaining_size);
    }
  }
  error_code = 0;  // Success
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Block management helper functions

clio::run::TaskResume Runtime::TryAllocateFromTarget(
    TargetInfo &target_info, clio::run::u64 size, clio::run::u64 leave_free,
    std::vector<clio::run::bdev::Block> &out_blocks, bool &success) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN

  // Check if target has sufficient space
  if (target_info.remaining_space_ < size) {
    HLOG(kDebug,
         "AllocateFromTarget: Insufficient space - remaining={} < size={}",
         target_info.remaining_space_, size);
    success = false;
    CLIO_CO_RETURN;
  }

  // INLINE fast path: bdev AllocateBlocks is a pure in-memory allocator call
  // (no I/O, no co_await), yet going through AsyncAllocateBlocks costs a full
  // intra-runtime task round trip PER ALLOCATION (self-sends force_enqueue, so
  // it is enqueue -> another worker -> event-queue completion -> resume). On
  // fresh-blob small writes that round trip was the DOMINANT cost: 4 KiB Put
  // d64 runs 39k IOPS with per-op allocation vs 91k with none. For a LOCAL
  // target whose bdev container lives in this process, call the allocator
  // directly via Container::InlineOp — same per-worker-id sharding contract
  // the task path already exercises. Remote/non-local targets and containers
  // that decline (or ENOSPC) fall through to the task path unchanged.
  //
  // Multi-node runtimes register every storage target as
  // DirectHash(target_node), never Local, so this fast path used to be skipped
  // on every multi-node put: each new blob's allocation became a task round
  // trip that cost 0.3-2 ms under a 4-node 16x16 4 KB load (CLIO_PUT_PROF
  // [pext] alloc). A DirectHash target that names THIS node, whose real bdev
  // container lives here, is just as local. CLIO_INLINE_ALLOC_DIRECT=0
  // restores the Local-only rule.
  static const bool kInlineDirect = [] {
    const char *e = std::getenv("CLIO_INLINE_ALLOC_DIRECT");
    return !(e != nullptr && e[0] == '0');
  }();
  const bool target_is_here =
      target_info.target_query_.IsLocalMode() ||
      (kInlineDirect &&
       TargetIsNodeLocal(target_info.target_query_,
                         target_info.bdev_client_.pool_id_));
  if (target_is_here) {
    // The REAL bdev container: InlineOp reaches into the live block allocator,
    // which only the container that ran Create owns. The pool's static
    // container carries the task-stat model and nothing else (issue #956).
    // A DirectHash target must not fall back to the static container.
    auto inline_dc =
        target_info.target_query_.IsLocalMode()
            ? CLIO_POOL_MANAGER->GetRealOrStaticContainer(
                  target_info.bdev_client_.pool_id_)
            : CLIO_POOL_MANAGER->GetLocalContainer(
                  target_info.bdev_client_.pool_id_);
    auto inline_c = inline_dc.get();  // ContainerHold keeps the container pinned
    if (inline_c) {
      clio::run::bdev::AllocateRequest req{size, leave_free};
      if (inline_c->InlineOp(clio::run::bdev::Method::kAllocateBlocks, &req,
                             &out_blocks)) {
        success = true;
        CLIO_CO_RETURN;
      }
    }
  }

  try {
    HLOG(
        kDebug,
        "AllocateFromTarget: Calling AsyncAllocateBlocks with pool_id_=({},{})",
        target_info.bdev_client_.pool_id_.major_,
        target_info.bdev_client_.pool_id_.minor_);

    // Use bdev client AsyncAllocateBlocks method to get actual offset
    auto alloc_task = target_info.bdev_client_.AsyncAllocateBlocks(
        target_info.target_query_, size, leave_free);

    HLOG(kDebug,
         "AllocateFromTarget: AsyncAllocateBlocks returned, IsComplete()={}, "
         "co_awaiting...",
         alloc_task.IsComplete() ? "true" : "false");

    CLIO_CO_AWAIT(alloc_task);

    HLOG(kDebug,
         "AllocateFromTarget: co_await complete, "
         "alloc_task->blocks_.size()={}, return_code={}",
         alloc_task->blocks_.size(), alloc_task->return_code_.load());

    // Return EVERY block the bdev handed back, not just the first. The
    // allocator may fragment one logical request across several reused physical
    // blocks (issue #820) -- taking only blocks_[0] silently dropped the rest,
    // which is why ExtendBlob had to cap requests at 64 KB so the bdev could
    // always answer with a single block.
    out_blocks.clear();
    if (alloc_task->blocks_.empty()) {
      HLOG(kDebug, "AllocateFromTarget: FAILED - no blocks");
      success = false;
      CLIO_CO_RETURN;
    }
    for (size_t i = 0; i < alloc_task->blocks_.size(); ++i) {
      out_blocks.push_back(alloc_task->blocks_[i]);
    }
    // Canonical remaining_space_ accounting is the caller's (ExtendBlob debits
    // it by the physical bytes taken); this only fills out_blocks.
    success = true;
    CLIO_CO_RETURN;
  } catch (const std::exception &e) {
    // Allocation failed
    success = false;
    CLIO_CO_RETURN;
  }
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ClearBlob(BlobInfo &blob_info, float blob_score,
                                   clio::run::u64 offset, clio::run::u64 size,
                                   bool &cleared) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  cleared = false;
  // Score must be in [0, 1]
  if (blob_score < 0.0f || blob_score > 1.0f) {
    CLIO_CO_RETURN;
  }
  // Must be full-blob replacement (offset == 0 with non-empty blob)
  clio::run::u64 current_size = blob_info.GetTotalSize();
  if (offset != 0 || current_size == 0) {
    CLIO_CO_RETURN;
  }
  // Free all existing blocks
  clio::run::u32 free_result = 0;
  CLIO_CO_AWAIT(FreeAllBlobBlocks(blob_info, free_result));
  if (free_result == 0) {
    cleared = true;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

void Runtime::CollectBlobBlocks(const BlobInfo &blob_info, PoolBlocks *plan) {
  // Group blocks by PoolId
  for (const auto &blob_block : blob_info.blocks_) {
    clio::run::PoolId pool_id = blob_block.bdev_client_.pool_id_;
    clio::run::bdev::Block block;
    block.offset_ = blob_block.target_offset_;
    block.size_ = blob_block.capacity_;  // free the PHYSICAL slab, not size_
    // BlobBlock does not track the allocator's size class; bdev
    // Runtime::FreeBlocks re-derives block_type_ from size_ so the block
    // returns to the same partition AllocateBlock draws from. Leave 0.
    block.block_type_ = 0;

    // Store target_query with blocks for this pool
    if (plan->find(pool_id) == plan->end()) {
      (*plan)[pool_id] = std::make_pair(
          blob_block.target_query_, std::vector<clio::run::bdev::Block>());
    }
    (*plan)[pool_id].second.push_back(block);
  }
}

clio::run::TaskResume Runtime::FreeBlocksByPool(const PoolBlocks &plan) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // Call FreeBlocks once per PoolId and update target capacities
  for (const auto &pool_entry : plan) {
    const clio::run::PoolId &pool_id = pool_entry.first;
    const clio::run::PoolQuery &target_query = pool_entry.second.first;
    const std::vector<clio::run::bdev::Block> &blocks = pool_entry.second.second;

    if (TraceCopyReadsEnv() >= 3) {
      std::string layout;
      for (const auto &b : blocks) {
        layout += std::to_string(pool_id.major_) + ":" +
                  std::to_string(b.offset_) + "+" + std::to_string(b.size_) +
                  " ";
      }
      HLOG(kWarning, "[extent-free] all blob={} blocks=[{}]",
           "(plan)", layout);
    }
    clio::run::u32 free_result = 0;
    while (SpaceHeld()) {
      CLIO_CO_AWAIT(clio::run::yield(kSpaceHoldPollUs));
    }
    SpaceOp space_op(this, pool_id);
    CLIO_CO_AWAIT(DropBlocks(pool_id, target_query, blocks, free_result));
    if (const double pause_us = TestSpacePauseUs(); pause_us > 0) {
      CLIO_CO_AWAIT(clio::run::yield(pause_us));
    }
    if (free_result != 0) {
      HLOG(kWarning, "Failed to free blocks from pool {}", pool_id.major_);
    } else {
      space_op.Credit(blocks);
    }
  }

  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::string Runtime::CurrentBootId() {
  return clio::cte::core::CurrentBootId();
}

std::string Runtime::BootFilePath() const {
  return config_.performance_.metadata_log_path_ + ".boot";
}

std::string Runtime::CommitFilePath() const {
  return config_.performance_.metadata_log_path_ + ".commit";
}

std::string Runtime::DamagedFilePath() const {
  return config_.performance_.metadata_log_path_ + ".damaged";
}

void Runtime::NoteStoreIncomplete(const std::string &why) {
  if (store_incomplete_) return;
  store_incomplete_ = true;
  const std::string path = DamagedFilePath();
  const std::string tmp = path + ".tmp";
  std::ofstream note(tmp, std::ios::trunc);
  note << why << "\n";
  note.close();
  // On disk before a new snapshot no longer shows the damage.
  if (note.fail() || !TransactionLog::DurableReplace(tmp, path)) {
    HLOG(kError, "CTE restart: could not write {}: the next restart of this "
         "node will not know that metadata of pool {} was lost", path,
         pool_name_);
  }
  HLOG(kError, "CTE restart: {} of pool {} could not be read completely. What "
       "is not found on this node may have existed, so it is no longer taken "
       "as proof that something never did. Once all nodes are up and the data "
       "has been checked, remove {} and restart this node", why, pool_name_,
       path);
}

void Runtime::LoadStoreIncomplete() {
  if (store_incomplete_ || config_.performance_.metadata_log_path_.empty()) {
    return;
  }
  const std::string path = DamagedFilePath();
  std::error_code ec;
  store_incomplete_ = std::filesystem::exists(path, ec) || ec;
  if (store_incomplete_) {
    HLOG(kWarning, "CTE restart: pool {} lost metadata at an earlier restart "
         "({}); see the message of that start", pool_name_, path);
  }
}

void Runtime::AnswerOwnCopy(clio::run::shared_ptr<GetBlobSizeTask> &task) {
  const std::string name = task->blob_name_.str();
  std::shared_ptr<BlobInfo> info = CheckBlobExists(name, task->tag_id_);
  task->size_ = info == nullptr ? 0 : info->LogicalSize();
  // The primary may have been dropped while a replica still has the bytes.
  for (size_t i = 0; info != nullptr && i < info->replicas_.size(); ++i) {
    task->size_ = std::max<clio::run::u64>(
        task->size_, info->replicas_[i].total_size_cache_);
  }
  if (task->size_ != 0) {
    task->SetReturnCode(0);
    return;
  }
  // An empty blob has no bytes to lose.
  const clio::run::u32 rc = NotFoundRc(task->tag_id_, name);
  task->SetReturnCode(store_incomplete_ ? kGetBlobIoErrorRc : rc);
  if (rc == 1 && !store_incomplete_) task->size_ = kSurelyNoCopy;
}

void Runtime::RecordBootId() {
  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty()) return;
  const std::string cur = CurrentBootId();
  std::string prev;
  {
    std::ifstream in(BootFilePath());
    std::getline(in, prev);
  }
  if (prev == cur) return;
  const std::string tmp = BootFilePath() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    out << cur << "\n";
  }
  if (!TransactionLog::DurableReplace(tmp, BootFilePath())) {
    HLOG(kError, "WAL: could not record the boot id in {}; a restart after "
         "a reboot would replay records no commit covers", BootFilePath());
  }
}

void Runtime::CutUncommittedAfterReboot(
    std::vector<WalRecord> &all, const std::vector<bool> &shard_wal4,
    const std::vector<std::string> &shard_paths, clio::run::u64 committed) {
  // Same boot (a process kill): the page cache survived, every record is
  // as good as its data, and all of them replay.
  std::string prev;
  {
    std::ifstream in(BootFilePath());
    std::getline(in, prev);
  }
  // CLIO_TEST_NO_COMMIT_CUT=1 replays everything after a reboot too: the
  // power-loss tests' control, which shows what the cut prevents.
  const char *no_cut = std::getenv("CLIO_TEST_NO_COMMIT_CUT");
  const bool any_wal4 =
      std::find(shard_wal4.begin(), shard_wal4.end(), true) != shard_wal4.end();
  const bool rebooted = any_wal4 && prev != CurrentBootId() &&
                        !(no_cut != nullptr && no_cut[0] == '1');
  if (!rebooted) return;
  size_t dropped = 0;
  all.erase(std::remove_if(all.begin(), all.end(),
                           [&](const WalRecord &rec) {
                             const size_t sh = static_cast<size_t>(rec.shard_);
                             if (sh >= shard_wal4.size() || !shard_wal4[sh]) {
                               return false;
                             }
                             if (rec.seq_ < committed) return false;
                             ++dropped;
                             return true;
                           }),
            all.end());
  HLOG(kWarning, "CTE restart after a reboot: kept the WAL records below seq "
       "{} that the commit file covers, dropped {} that it does not",
       committed, dropped);
  if (dropped == 0) return;
  // Drop them from the files too: a later restart on this boot replays
  // every record, and must not bring them back.
  for (size_t i = 0; i < shard_paths.size(); ++i) {
    if (i >= shard_wal4.size() || !shard_wal4[i]) continue;
    TransactionLog shard;
    shard.Configure(shard_paths[i], 0);
    shard.KeepBelow(committed);
  }
}

std::string Runtime::FindWalShard(
    const std::function<bool(uint32_t)> &match) const {
  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty()) return std::string();
  for (const char *kind : {".tag.", ".blob."}) {
    for (size_t i = 0;; ++i) {
      const std::string p = log_path + kind + std::to_string(i);
      if (!std::filesystem::exists(p)) break;
      if (match(TransactionLog::FileMagic(p))) return p;
    }
  }
  return std::string();
}

std::string Runtime::WalShardOfNewerBuild() const {
  return FindWalShard(
      [](uint32_t magic) { return TransactionLog::IsNewerMagic(magic); });
}

std::string Runtime::SnapshotOfNewerBuild() const {
  const std::string &log_path = config_.performance_.metadata_log_path_;
  if (log_path.empty()) return std::string();
  char head[1 + 2 * sizeof(clio::run::u32)] = {0};
  std::ifstream ifs(log_path, std::ios::binary);
  ifs.read(head, sizeof(head));
  CTP_MSAN_UNPOISON_OBJ(ifs);
  CTP_MSAN_UNPOISON(head, sizeof(head));
  if (ifs.gcount() != static_cast<std::streamsize>(sizeof(head)) ||
      static_cast<uint8_t>(head[0]) != kSnapVersionEntry) {
    return std::string();
  }
  clio::run::u32 version = 0, check = 0;
  std::memcpy(&version, head + 1, sizeof(version));
  std::memcpy(&check, head + 1 + sizeof(version), sizeof(check));
  return check == ~version && version > kSnapVersion ? log_path
                                                     : std::string();
}

bool Runtime::HasOpenWal3Shard() {
  for (auto &log : blob_txn_logs_) {
    if (log && !log->IsWal4()) return true;
  }
  for (auto &log : tag_txn_logs_) {
    if (log && !log->IsWal4()) return true;
  }
  return false;
}

bool Runtime::WalStoreHasWal3Shard() const {
  return !FindWalShard([](uint32_t magic) {
            return magic == TransactionLog::kWalMagicV3 ||
                   magic == TransactionLog::kWalMagicV2;
          }).empty();
}

bool Runtime::CowReplaceApplies(const BlobInfo &blob_info) {
  // Test hook, the control of the crash tests: CLIO_TEST_NO_COW_REPLACE
  // replaces in place, as before #1619.
  static const bool cow_on =
      ctp::SystemInfo::Getenv("CLIO_TEST_NO_COW_REPLACE").empty();
  if (!cow_on) return false;
  // Nothing durable describes this blob's bytes: in place is safe.
  if (blob_info.blocks_.empty() || blob_txn_logs_.empty() || IsVolatileCore()) {
    return false;
  }
  // Any block that survives a restart takes the copy-on-write path, even in
  // a blob that also has blocks on a volatile tier: those are freed at once
  // by DropBlocks, the durable ones through the hold.
  clio::run::ScopedCoRwReadLock read_lock(target_lock_);
  for (const auto &blk : blob_info.blocks_) {
    const TargetInfo *target =
        registered_targets_.find(blk.bdev_client_.pool_id_);
    if (target == nullptr || target->persistence_level_ !=
                                 clio::run::bdev::PersistenceLevel::kVolatile) {
      return true;
    }
  }
  return false;
}

clio::run::TaskResume Runtime::BeginCowReplace(BlobInfo &blob_info) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    // Readers snapshot blocks_ under a pin: none may hold one while the
    // layout is swapped out from under it.
    blob_info.BeginDrainReaders();
    BlobReaderDrainGuard reader_drain_guard(&blob_info);
    while (blob_info.HasReadPins()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    blob_info.cow_old_blocks_ = std::move(blob_info.blocks_);
    blob_info.blocks_.clear();
    blob_info.total_size_cache_ = 0;
    blob_info.BumpPlacementGen();  // #817: copies of the old layout are stale
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ReleaseCowOld(BlobInfo &blob_info) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    BlobInfo old;
    old.blocks_ = std::move(blob_info.cow_old_blocks_);
    blob_info.cow_old_blocks_.clear();
    PoolBlocks plan;
    CollectBlobBlocks(old, &plan);
    CLIO_CO_AWAIT(FreeBlocksByPool(plan));
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::FreeAllBlobBlocks(BlobInfo &blob_info,
                                           clio::run::u32 &error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  {
    PoolBlocks plan;
    CollectBlobBlocks(blob_info, &plan);
    CLIO_CO_AWAIT(FreeBlocksByPool(plan));
  }
  // Clear all blocks
  blob_info.blocks_.clear();
  blob_info.total_size_cache_ = 0;  // blocks_ emptied: size cache is now 0
  blob_info.BumpPlacementGen();     // #817: every block just became reusable
  error_code = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetBlobScore(clio::run::shared_ptr<GetBlobScoreTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();

    // Validate that blob_name is provided
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    // Step 1: Check if blob exists
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);

    if (blob_info_ptr == nullptr) {
      task->return_code_ = 1;  // Blob not found
      CLIO_CO_RETURN;
    }

    // Step 2: Return the blob score
    task->score_ = blob_info_ptr->score_;

    auto now = GetCurrentTimeNs();
    blob_info_ptr->last_read_ = now;

    // match

    // Success
    task->return_code_ = 0;
    HLOG(kDebug, "GetBlobScore successful: name={}, score={}", blob_name,
         blob_info_ptr->score_);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetResidency(
    clio::run::shared_ptr<GetResidencyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }

    // Only the blob's OWNER may answer "absent". Routing sends a probe for a
    // dead owner's blob to a stand-in, which may hold no BlobInfo for a page
    // that exists (GetBlob carries kStandInRead for exactly this). Reporting
    // exists_ = 0 from there licensed the client's zero-fill: fsynced pages
    // read back as zeros on one node while every copy held the data
    // (stress_hot_rewrite, during a false death of the owner). Answer
    // "unknown" instead; the client then takes the full read path.
    const clio::run::u32 ncont = clio::cte::core::PoolContainers(pool_id_);
    const bool owner_here =
        ncont <= 1 ||
        clio::cte::core::BlobHash(tag_id, blob_name) % ncont == container_id_;

    std::shared_ptr<BlobInfo> info = CheckBlobExists(blob_name, tag_id);
    if (info == nullptr && !owner_here) {
      task->return_code_ = 2;  // inconclusive: not this node's to deny
      CLIO_CO_RETURN;
    }
    if (info == nullptr) {
      // Absence is the ANSWER here, not a failure, so rc stays 0. This is the
      // whole point of the op: a caller that cannot tell "no such bytes" from
      // "cannot reach these bytes" has to assume the worst and take the slow
      // path. exists_ = 0 says zeros are correct for this range.
      task->exists_ = 0;
      task->present_bytes_ = 0;
      task->direct_readable_ = 0;
      CLIO_CO_RETURN;
    }
    // Pin the extents before touching blocks_ (issue #753). This handler walks
    // the block list twice -- once to total it, once inside
    // BuildShmBlobRecord -- and an extent-freeing mutator on another worker
    // (DelBlob, truncate, reorganize) may run concurrently: DelBlob documents
    // the resulting use-after-free on exactly this list. Reading it unpinned
    // was a torn read at best.
    //
    // Never wait while pinned: TryPinRead fails rather than blocks when a
    // drainer is active, and yielding with a pin held would deadlock the
    // drainer's poll for pins == 0.
    while (!info->TryPinRead()) {
      CLIO_CO_AWAIT(clio::run::yield(BlobWriteLockPollUs()));
    }
    BlobReadPinGuard residency_pin(info.get());

    // Liveness re-check, and it MUST be after the pin (issue #753). The lookup
    // above resolved a shared_ptr that keeps this BlobInfo alive even after a
    // DelBlob has released the token, freed every extent and erased the name
    // binding. Deciding existence before the pin leaves the whole delete free
    // to complete in that window, and this op would then report exists_ = 1
    // with an empty block list -- "the blob is real, your range just is not
    // backed", when the truth is that it is gone.
    //
    // A deleted blob must read as ABSENT, which is the answer that actually
    // helps a caller: it is the verdict that licenses zeros.
    if (info->GetTotalSize() == 0 && !owner_here) {
      task->return_code_ = 2;  // an empty stand-in entry proves nothing
      CLIO_CO_RETURN;
    }
    if (info->GetTotalSize() == 0) {
      task->exists_ = 0;
      task->present_bytes_ = 0;
      task->direct_readable_ = 0;
      CLIO_CO_RETURN;
    }
    task->exists_ = 1;

    // Present bytes = the sum of the block sizes, i.e. what is physically
    // stored. Deliberately NOT the blob's logical size: after a sparse write
    // or an ftruncate-grow the logical span covers bytes that were never
    // written, and reporting those as present is exactly the confusion this
    // op exists to remove.
    clio::run::u64 stored = 0;
    for (size_t i = 0; i < info->blocks_.size(); ++i) {
      stored += info->blocks_[i].size_;
    }
    const clio::run::u64 off = task->offset_;
    if (off >= stored) {
      task->present_bytes_ = 0;
    } else {
      const clio::run::u64 avail = stored - off;
      clio::run::u64 want = task->size_;
      if (want == 0 || want > avail) {
        want = avail;  // 0 means "to the end"; a longer ask is clamped
      }
      task->present_bytes_ = want;
    }

    // Direct-readability is answered by BUILDING the mirror record and asking
    // it, rather than re-deriving the rule. The rule is subtle (node-local RAM
    // only, transformed bytes never qualify, unknown target refuses) and a
    // second copy of it that drifts would make this op confidently wrong about
    // the very path it exists to steer.
    // direct_readable_ must be bounded by what the SHM record actually
    // describes, not merely by the blob qualifying. A record is truncated at
    // kMaxInlineBlocks, so IsDirectReadable() can be true while the cached
    // blocks cover only a prefix -- and a caller told "a shared-memory read
    // can serve this range" would then read past CoveredBytes(). The two
    // fields are derived from different block sets (present_bytes_ from the
    // blob, this from the record), so the narrower one has to win.
    ShmBlobRecord rec;
    task->direct_readable_ = 0;
    if (BuildShmBlobRecord(*info, &rec) && rec.IsDirectReadable()) {
      const clio::run::u64 covered = rec.CoveredBytes();
      const clio::run::u64 end = task->offset_ + task->present_bytes_;
      task->direct_readable_ = (task->present_bytes_ > 0 && end <= covered)
                                   ? 1
                                   : 0;
    }
  } catch (const std::exception &e) {
    HLOG(kError, "GetResidency failed: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetBlobSize(clio::run::shared_ptr<GetBlobSizeTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();

    // Validate that blob_name is provided
    if (blob_name.empty()) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    }
    if (task->replica_ == kAnyNodeCopy) {
      AnswerOwnCopy(task);
      CLIO_CO_RETURN;
    }

    // Step 1: Check if blob exists
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
    if (blob_info_ptr == nullptr) {
      // Not found -- or unknowable, while this container stands in for the
      // blob's dead owner without its copies (#1166).
      task->return_code_ = NotFoundRc(tag_id, blob_name);
      CLIO_CO_RETURN;
    }

    // Step 2: Calculate and return the blob size. replica_ > 0 reports the
    // REPLICA's size (issue #886) — the caching layer keys "is the DRAM copy
    // usable / how many bytes must a re-cache copy" off this.
    int size_sel = task->replica_;
    if (size_sel == kCacheReplica || size_sel > 0) {
      size_sel = blob_info_ptr->ResolveReplicaSel(size_sel, /*create=*/false);
      if (size_sel == 0) {
        task->return_code_ = 1;  // selected replica absent
        CLIO_CO_RETURN;
      }
    }
    if (size_sel > 0) {
      Replica *rep =
          blob_info_ptr->GetReplica(size_sel, /*create=*/false);
      if (rep == nullptr) {
        task->return_code_ = 1;  // Replica not found
        CLIO_CO_RETURN;
      }
      task->size_ = rep->total_size_cache_;
    } else if (size_sel < 0) {
      task->return_code_ = 1;
      CLIO_CO_RETURN;
    } else {
      // The LOGICAL size: what is stored plus what a restart lost (#1163).
      // A caller that copies the blob must size its copy from this and read
      // through the lost range -- which fails and is served from a replica
      // -- rather than build a shorter copy that it then believes complete
      // (#1164). The split is reported so a heal can see what is stored.
      task->size_ = blob_info_ptr->LogicalSize();
      task->lost_bytes_ =
          blob_info_ptr->LogicalSize() - blob_info_ptr->GetTotalSize();
    }

    auto now = GetCurrentTimeNs();
    blob_info_ptr->last_read_ = now;

    // match

    // Success
    task->return_code_ = 0;
    HLOG(kDebug, "GetBlobSize successful: name={}, size={}", blob_name,
         task->size_);

  } catch (const std::exception &e) {
    HLOG(kError, "GetBlobSize failed: {}", e.what());
    task->return_code_ = kGetBlobIoErrorRc;  // not 1: it may well exist
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetBlobInfo(clio::run::shared_ptr<GetBlobInfoTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;
    std::string blob_name = task->blob_name_.str();

    // Validate that blob_name is provided
    if (blob_name.empty()) {
      task->return_code_ = 1;  // Error: empty blob name
      CLIO_CO_RETURN;
    }

    // Step 1: Check if blob exists
    std::shared_ptr<BlobInfo> blob_info_ptr = CheckBlobExists(blob_name, tag_id);
    if (blob_info_ptr == nullptr) {
      task->return_code_ = 2;  // Blob not found
      CLIO_CO_RETURN;
    }

    // Step 2: Populate output fields
    task->score_ = blob_info_ptr->score_;
    task->total_size_ = blob_info_ptr->GetTotalSize();

    // Step 3: Populate block information
    // NOTE: Temporarily disabled to debug serialization issue
    task->blocks_.clear();
    // task->blocks_.reserve(blob_info_ptr->blocks_.size());
    // for (const auto &block : blob_info_ptr->blocks_) {
    //   task->blocks_.emplace_back(
    //       block.bdev_client_.pool_id_,
    //       block.size_,
    //       block.target_offset_);
    // }

    // Step 4: Update timestamps
    auto now = GetCurrentTimeNs();
    blob_info_ptr->last_read_ = now;

    // Success
    task->return_code_ = 0;
    HLOG(kDebug,
         "GetBlobInfo successful: name={}, score={}, size={}, blocks={}",
         blob_name, task->score_, task->total_size_, task->blocks_.size());

  } catch (const std::exception &e) {
    HLOG(kError, "GetBlobInfo failed: {}", e.what());
    task->return_code_ = 1;
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GetContainedBlobs(
    clio::run::shared_ptr<GetContainedBlobsTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    // Extract input parameters
    TagId tag_id = task->tag_id_;

    // A container can hold blobs of a tag it has no record of: the tag may
    // have been made on another one only (#1800). What is left of a deleted
    // tag, or came late, is never listed.
    if (IsTagGone(tag_id) || (tag_id_to_info_.get(tag_id) == nullptr &&
                              !BlobIndexHas(tag_id))) {
      task->return_code_ = 1;  // Tag not found
      CLIO_CO_RETURN;
    }

    // Clear output vector
    task->blob_names_.clear();

    // Construct prefix for this tag's blobs
    std::string prefix = std::to_string(tag_id.major_) + "." +
                         std::to_string(tag_id.minor_) + ".";

    // Per-tag blob index (#1336): visit only this tag's blobs, not every
    // blob in the container. The index is maintained at every insert/erase
    // of tag_blob_name_to_info_ (and on WAL replay).
    for (std::string &blob_name : BlobIndexNames(tag_id)) {
      std::shared_ptr<BlobInfo> blob_info_sp =
          tag_blob_name_to_info_.get(prefix + blob_name);
      if (blob_info_sp && ServesBlob(*blob_info_sp, tag_id, blob_name)) {
        task->blob_names_.push_back(std::move(blob_name));
      }
    }

    // Success
    task->return_code_ = 0;


    HLOG(kDebug, "GetContainedBlobs successful: tag_id={},{}, found {} blobs",
         tag_id.major_, tag_id.minor_, task->blob_names_.size());

  } catch (const std::exception &e) {
    task->return_code_ = 1;  // Error during operation
    HLOG(kError, "GetContainedBlobs failed: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::vector<std::pair<std::string, TagId>> Runtime::MatchTags(
    const std::string &tag_regex) {
  // One tag matcher for TagQuery and BlobQuery (#1336), over the flat names
  // this container binds. An anchored literal resolves through the O(1)
  // name hash instead of compiling a std::regex over the index (#680);
  // anything else goes through the trigram search index (#598).
  std::vector<std::pair<std::string, TagId>> out;
  std::string exact;
  if (TryParseAnchoredLiteral(tag_regex, &exact)) {
    TagId *p = tag_name_to_id_.find(exact);
    if (p != nullptr) {
      out.emplace_back(exact, *p);
    }
    return out;
  }
  auto result = tag_search_.Search(tag_regex);
  out.reserve(result.size());
  for (const auto &kv : result) {
    out.emplace_back(kv.first, kv.second);
  }
  return out;
}

clio::run::TaskResume Runtime::TagQuery(clio::run::shared_ptr<TagQueryTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string tag_regex = task->tag_regex_.str();

    // Query the secondary search index (#598): its keys are the tag names.
    // The index derives the trigrams every match must contain and only verifies
    // a small candidate set against the full regex (falling back to a scan of
    // its own entries when the pattern has no usable trigram). Held under the
    // tag map read lock since the index is mutated under the write lock.
    task->results_.clear();
    task->result_ids_.clear();
    size_t total = 0;
    std::vector<std::pair<std::string, TagId>> matched = MatchTags(tag_regex);
    total = matched.size();
    // Each result carries a packed id, used by the filesystem readdir to
    // assign a stable inode without a second lookup.
    for (const auto &kv : matched) {
      if (task->max_tags_ != 0 && task->results_.size() >= task->max_tags_) {
        break;
      }
      task->results_.push_back(kv.first);
      const TagId &id = kv.second;
      task->result_ids_.push_back(
          (static_cast<clio::run::u64>(id.major_) << 32) |
          static_cast<clio::run::u64>(id.minor_));
    }

    // Total matched tags (summed across replicas during AggregateOut)
    task->total_tags_matched_ = total;

    // Success
    task->return_code_ = 0;
    HLOG(kDebug, "TagQuery successful: pattern={}, found {} tags", tag_regex,
         total);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
    HLOG(kError, "TagQuery failed: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::BlobQuery(clio::run::shared_ptr<BlobQueryTask> &task) {
  CLIO_TASK_BODY_BEGIN
  try {
    std::string tag_regex = task->tag_regex_.str();
    std::string blob_regex = task->blob_regex_.str();

    // Create regex patterns
    std::regex tag_pattern(tag_regex);
    std::regex blob_pattern(blob_regex);

    // Find matching tag IDs and resolved names.
    // Same matcher as TagQuery (#1336): the search index, not a regex over
    // every tag name.
    std::vector<std::pair<std::string, TagId>> matching_tags =
        MatchTags(tag_regex);

    // Build results: pairs of (tag_name, blob_name) for matching blobs.
    // Also compute total_blobs_matched_.
    task->tag_names_.clear();
    task->blob_names_.clear();
    task->total_blobs_matched_ = 0;

    for (const auto &tn : matching_tags) {
      const std::string &tag_name = tn.first;
      const TagId &tag_id = tn.second;

      // Construct prefix for this tag's blobs
      std::string prefix = std::to_string(tag_id.major_) + "." +
                           std::to_string(tag_id.minor_) + ".";

      // Collect matching blobs through the per-tag index (#1336): the old
      // loop walked EVERY blob in the container once per matching tag, so a
      // query over a few small tags cost O(tags x all blobs).
      for (const std::string &blob_name : BlobIndexNames(tag_id)) {
        if (!std::regex_match(blob_name, blob_pattern)) continue;
        std::shared_ptr<BlobInfo> blob_info_sp =
            tag_blob_name_to_info_.get(prefix + blob_name);
        if (!blob_info_sp || !ServesBlob(*blob_info_sp, tag_id, blob_name)) {
          continue;
        }
        // Increase total matched counter (counts all matches)
        task->total_blobs_matched_++;
        // Respect max_blobs_ if set
        if (task->max_blobs_ == 0 ||
            task->tag_names_.size() < static_cast<size_t>(task->max_blobs_)) {
          task->tag_names_.push_back(tag_name);
          task->blob_names_.push_back(blob_name);
        }
      }
    }

    // Success
    task->return_code_ = 0;
    HLOG(kDebug,
         "BlobQuery successful: tag_pattern={}, blob_pattern={}, found {} "
         "blobs total",
         tag_regex, blob_regex, task->total_blobs_matched_);

  } catch (const std::exception &e) {
    task->return_code_ = 1;
    HLOG(kError, "BlobQuery failed: {}", e.what());
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ==============================================================================
// SemanticSearch moved to the indexer chimod (issue #905): the core no
// longer reads blob bytes at query time — the indexer maintains the term
// index incrementally and serves Method::kSemanticSearch itself.
// ==============================================================================

// ==============================================================================
// TemporalSearch — timestamp-window scan over blob metadata
// ==============================================================================

clio::run::TaskResume Runtime::TemporalSearch(
    clio::run::shared_ptr<TemporalSearchTask> &task) {
  CLIO_TASK_BODY_BEGIN
  task->results_.clear();
  task->return_code_ = 0;

  std::string tag_regex_str = task->tag_regex_.str();
  std::string blob_regex_str = task->blob_regex_.str();
  Timestamp time_begin = task->time_begin_;
  Timestamp time_end = task->time_end_;
  clio::run::u32 max_entries = task->max_entries_;

  std::regex tag_pattern;
  std::regex blob_pattern;
  try {
    tag_pattern = std::regex(tag_regex_str);
    blob_pattern = std::regex(blob_regex_str);
  } catch (const std::regex_error &e) {
    HLOG(kError, "TemporalSearch: bad regex (tag='{}' blob='{}'): {}",
         tag_regex_str, blob_regex_str, e.what());
    task->return_code_ = 1;
    CLIO_CO_RETURN;
  }

  // Step 1: collect matching tags (same as BlobQuery / SemanticSearch).
  std::vector<std::pair<std::string, TagId>> matching_tags;
  tag_name_to_id_.for_each(
      [&](const std::string &name, const TagId &tag_id) {
        if (std::regex_match(name, tag_pattern)) {
          matching_tags.emplace_back(name, tag_id);
        }
      });

  // Step 2: scan blob metadata; filter by blob regex and time window.
  // last_modified_ == 0 means the blob has never been written and is
  // excluded from all time-range queries.
  std::vector<TemporalSearchResult> hits;
  for (const auto &tn : matching_tags) {
    const std::string &tag_name = tn.first;
    const TagId &tag_id = tn.second;
    std::string prefix = std::to_string(tag_id.major_) + "." +
                         std::to_string(tag_id.minor_) + ".";
    tag_blob_name_to_info_.for_each(
        [&](const std::string &composite_key, const std::shared_ptr<BlobInfo> &blob_info_sp) { const BlobInfo &blob_info = *blob_info_sp; (void)blob_info;
          if (composite_key.rfind(prefix, 0) != 0) return;
          std::string blob_name = composite_key.substr(prefix.length());
          if (!std::regex_match(blob_name, blob_pattern)) return;
          // Blob timestamps are steady-clock (relative bookkeeping); the
          // query bounds and the reported times are wall-clock epoch ns, so
          // convert before comparing (#1241). Order is preserved.
          Timestamp ts = SteadyToWallNs(blob_info.last_modified_);
          if (ts == 0) return;
          if (time_begin != 0 && ts < time_begin) return;
          if (time_end != 0 && ts > time_end) return;
          hits.emplace_back(tag_id, tag_name, blob_name, ts);
        });
  }

  std::sort(hits.begin(), hits.end(),
            [](const TemporalSearchResult &a, const TemporalSearchResult &b) {
              return a.last_modified_ < b.last_modified_;
            });
  if (max_entries > 0 && hits.size() > max_entries)
    hits.resize(max_entries);
  task->results_ = std::move(hits);
  HLOG(kDebug,
       "TemporalSearch: tag='{}' blob='{}' [{}, {}] max={} -> {} results",
       tag_regex_str, blob_regex_str, time_begin, time_end, max_entries,
       task->results_.size());
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// ==============================================================================
// Helper Functions for Dynamic Scheduling
// ==============================================================================

clio::run::u32 Runtime::NotFoundRc(const TagId &tag_id,
                                   const std::string &blob_name,
                                   bool stand_in_read) {
  // The mark says what became of a blob that is not there, not whether it is.
  const clio::run::u32 absent = IsTagGone(tag_id) ? kBlobGoneRc : 1;
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::PoolInfo *info = pm->GetPoolInfo(pool_id_);
  const clio::run::u32 n = info != nullptr ? info->num_containers_ : 0;
  if (n <= 1) return absent;
  const clio::run::u32 owner = BlobHash(tag_id, blob_name) % n;
  // The router sent it here as the dead owner's stand-in: unknowable here,
  // whatever this node's (possibly lagging) liveness view says.
  if (stand_in_read && owner != container_id_) return kBlobOwnerDownRc;
  if (owner == container_id_ || ContainerNodeAlive(pool_id_, owner)) {
    return absent;
  }
  // The owner is dead and this container is not it: whether the blob
  // exists is unknowable here, stand-in or not. Answering "no blob" when
  // this node did not see itself as the stand-in -- its view still had the
  // owner's successor alive while the router had already moved on -- read
  // a dead pair's pages as holes of zeros with success
  // (safe_two_nodes_down_never_lies, 6 nodes: rc 1 at container 0 for
  // owner 4 with 4 and 5 down). Owner-down is retried by readers and turns
  // into EIO at worst, never into zeros.
  return kBlobOwnerDownRc;
}

bool Runtime::ServesBlob(const BlobInfo &blob_info, const TagId &tag_id,
                         const std::string &blob_name) {
  if (!blob_info.shadow_) return true;
  // A shadow copy counts only while this container stands in for its dead
  // owner; otherwise the owner lists it.
  auto *pm = CLIO_POOL_MANAGER;
  const clio::run::PoolInfo *info = pm->GetPoolInfo(pool_id_);
  const clio::run::u32 n = info != nullptr ? info->num_containers_ : 0;
  if (n <= 1) return true;
  const clio::run::u32 owner = BlobHash(tag_id, blob_name) % n;
  return FailoverContainer(pool_id_, owner) == container_id_;
}

clio::run::PoolQuery Runtime::HashBlobToContainer(const TagId &tag_id,
                                            const std::string &blob_name) {
  // A CAE ingest-on-fault tag's source is readable from every node, so each
  // node ingests and serves its own blobs: no owner hop. Covers every Pod*/Multi* path
  // that routes by owner directly (they bypass ScheduleTask).
  if (IsNodeLocalRefTag(tag_id)) return clio::run::PoolQuery::Local();
  const clio::run::u32 hash_value = BlobHash(tag_id, blob_name);
  if (config_.targets_.failover_to_successor_) {
    // The owner's node is dead: its successor holds the replication
    // chimod's shadow copy and serves the blob until the owner returns.
    auto *pm = CLIO_POOL_MANAGER;
    const clio::run::PoolInfo *info = pm->GetPoolInfo(pool_id_);
    const clio::run::u32 n = info != nullptr ? info->num_containers_ : 0;
    if (n > 1) {
      const clio::run::u32 owner = hash_value % n;
      const clio::run::u32 target = FailoverContainer(pool_id_, owner);
      if (target != owner) {
        return clio::run::PoolQuery::DirectId(
            static_cast<clio::run::ContainerId>(target));
      }
    }
  }
  return clio::run::PoolQuery::DirectHash(hash_value);
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  if (task->query_ == "stats") {
    // The pool-level shape every ChiMod's dashboard card summarizes (#990):
    // what this CTE instance is holding. The map size() calls are atomic
    // loads, so no locks are taken here.
    msgpack::sbuffer sbuf;
    msgpack::packer<msgpack::sbuffer> pk(sbuf);
    pk.pack_map(4);
    pk.pack("pool_name");   pk.pack(pool_name_);
    pk.pack("num_targets");
    pk.pack(static_cast<clio::run::u64>(registered_targets_.size()));
    pk.pack("num_tags");
    pk.pack(static_cast<clio::run::u64>(tag_id_to_info_.size()));
    pk.pack("num_blobs");
    pk.pack(static_cast<clio::run::u64>(tag_blob_name_to_info_.size()));
    task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  } else if (task->query_ == "metadata_log_path") {
    // Lets a pool above keep its own lists next to the metadata they are
    // about (the replication pool). Empty: this pool keeps none.
    task->results_[container_id_] = config_.performance_.metadata_log_path_;
  }
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::core

// Define ChiMod entry points using CLIO_TASK_CC macro
CLIO_TASK_CC(clio::cte::core::Runtime)
