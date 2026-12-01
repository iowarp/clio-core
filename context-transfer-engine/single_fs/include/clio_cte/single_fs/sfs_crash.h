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
 * Named crash points of single_fs (fault injection for the crash tests; see
 * single_fs/DESIGN.md, 2.5). Every step of every operation that changes
 * durable or shared state has a point. A process arms at most one point:
 *
 *   CLIO_SFS_CRASH_AT=<name>[:<n>]
 *
 * and SIGKILLs itself the n-th time (default 1) it passes that point. The
 * runtime reads the variable when it recovers its pool; a client reads it
 * when it first maps a namespace segment. Unarmed, a point costs one branch.
 */
#ifndef CLIO_CTE_SINGLE_FS_SFS_CRASH_H_
#define CLIO_CTE_SINGLE_FS_SFS_CRASH_H_

#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>

namespace clio::cte::single_fs::ns::detail {

/** Crash points. kNsCpNone is never hit. */
enum NsCrashPoint : int {
  kNsCpNone = 0,
  // ---- namespace mutations (every Mutate; client or runtime) ----
  kNsCpBeforePush,   ///< validated and reserved, record unwritten
  kNsCpPushed,       ///< record written, change not applied
  kNsCpApplied,      ///< record written and applied, lock still held
  // ---- client data path ----
  kNsCpSizeLocked,     ///< the size lock is held, nothing done under it
  kNsCpWriteReserveBefore,  ///< extending write: gap cleaned, size not reserved
  kNsCpWriteReserved,  ///< extending write: size reserved, no byte put
  kNsCpWritePutBefore, ///< before one page put
  kNsCpWritePutAfter,  ///< after one page put
  kNsCpWriteMtimeBefore,  ///< in-size write: every byte put, mtime unlogged
  kNsCpWriteLowered,   ///< failed write: size lowered, past-size not cleaned
  kNsCpGrowCleanBefore,  ///< growth past a stale extent: nothing cleaned yet
  kNsCpGrowCleaned,    ///< stale extent deleted or zeroed, not synced
  kNsCpGrowSynced,     ///< stale-extent cleanup synced, trim unlogged
  kNsCpTruncPages,     ///< shrink logged, its pages not yet dropped
  kNsCpTruncDeleted,   ///< shrink: whole pages dropped, tail not zeroed
  kNsCpTruncZeroed,    ///< shrink: tail zeroed, not synced
  kNsCpTruncSynced,    ///< shrink: cleanup synced, trim unlogged
  kNsCpFsyncDataSynced,  ///< fsync: data synced, journal not yet
  // ---- runtime ----
  kNsCpFlushChunkBefore,  ///< drain: chunk built, not put
  kNsCpFlushChunkPut,  ///< drain: chunk put, ring not consumed
  kNsCpFlushPut,       ///< drain: a chunk that frees files was put, not synced
  kNsCpFlushConsumed,  ///< drain: ring consumed, chunk not synced
  kNsCpSyncBefore,     ///< journal sync about to run
  kNsCpSyncDone,       ///< journal synced, durable seq not advanced
  kNsCpCkptPartsPut,   ///< checkpoint parts put, not synced
  kNsCpCkptSynced,     ///< checkpoint parts synced, superblock not written
  kNsCpCkptSuperPut,   ///< superblock put, not synced
  kNsCpCkptSuperSynced,  ///< superblock synced, old checkpoint not deleted
  kNsCpCkptOldDeleted, ///< old checkpoint parts deleted, chunks not
  kNsCpCkptChunksDeleted,  ///< covered journal chunks deleted
  kNsCpFreePending,    ///< a free is durable, its data tag not yet deleted
  kNsCpFreeOne,        ///< one freed data tag deleted, others not
  kNsCpGcOne,          ///< recovery GC: one leaked data tag deleted
  kNsCpRecoverFetched,   ///< recovery: durable image read, nothing rebuilt
  kNsCpRecoverRebuilt,   ///< recovery: tables rebuilt, frees not run
  kNsCpRecoverFreed,     ///< recovery: durable frees deleted, trims not run
  kNsCpRtTrimCleaned,    ///< runtime trim: stale extent cleaned, not synced
  kNsCpRtTrimSynced,     ///< runtime trim: cleanup synced, trim unlogged
  kNsCpRecoverDone,      ///< recovery finished, segment not published
  kNsCpRepairFetched,    ///< dead-writer repair: image read, not rebuilt
  kNsCpRepairDone,       ///< dead-writer repair: rebuilt, trims not run
  kNsCpCount,
};

/** Who passes a crash point: the client, the runtime, or either. */
enum NsCrashOwner : int { kNsOwnClient = 1, kNsOwnRuntime = 2, kNsOwnAny = 3 };

/** One crash point's name and owner. */
struct NsCrashInfo {
  int point_;
  const char *name_;
  int owner_;
};

/**
 * The table of every crash point (index = point).
 * @return the table, kNsCpCount entries
 */
inline const NsCrashInfo *NsCrashTable() {
  static const NsCrashInfo kTable[kNsCpCount] = {
      {kNsCpNone, "none", 0},
      {kNsCpBeforePush, "ns_before_push", kNsOwnAny},
      {kNsCpPushed, "ns_pushed", kNsOwnAny},
      {kNsCpApplied, "ns_applied", kNsOwnAny},
      {kNsCpSizeLocked, "size_locked", kNsOwnClient},
      {kNsCpWriteReserveBefore, "write_reserve_before", kNsOwnClient},
      {kNsCpWriteReserved, "write_reserved", kNsOwnClient},
      {kNsCpWritePutBefore, "write_put_before", kNsOwnClient},
      {kNsCpWritePutAfter, "write_put_after", kNsOwnClient},
      {kNsCpWriteMtimeBefore, "write_mtime_before", kNsOwnClient},
      {kNsCpWriteLowered, "write_lowered", kNsOwnClient},
      {kNsCpGrowCleanBefore, "grow_clean_before", kNsOwnClient},
      {kNsCpGrowCleaned, "grow_cleaned", kNsOwnClient},
      {kNsCpGrowSynced, "grow_synced", kNsOwnClient},
      {kNsCpTruncPages, "trunc_logged", kNsOwnClient},
      {kNsCpTruncDeleted, "trunc_deleted", kNsOwnClient},
      {kNsCpTruncZeroed, "trunc_zeroed", kNsOwnClient},
      {kNsCpTruncSynced, "trunc_synced", kNsOwnClient},
      {kNsCpFsyncDataSynced, "fsync_data_synced", kNsOwnClient},
      {kNsCpFlushChunkBefore, "flush_chunk_before", kNsOwnRuntime},
      {kNsCpFlushChunkPut, "flush_chunk_put", kNsOwnRuntime},
      {kNsCpFlushPut, "flush_put", kNsOwnRuntime},
      {kNsCpFlushConsumed, "flush_consumed", kNsOwnRuntime},
      {kNsCpSyncBefore, "sync_before", kNsOwnRuntime},
      {kNsCpSyncDone, "sync_done", kNsOwnRuntime},
      {kNsCpCkptPartsPut, "ckpt_parts_put", kNsOwnRuntime},
      {kNsCpCkptSynced, "ckpt_synced", kNsOwnRuntime},
      {kNsCpCkptSuperPut, "ckpt_super_put", kNsOwnRuntime},
      {kNsCpCkptSuperSynced, "ckpt_super_synced", kNsOwnRuntime},
      {kNsCpCkptOldDeleted, "ckpt_old_deleted", kNsOwnRuntime},
      {kNsCpCkptChunksDeleted, "ckpt_chunks_deleted", kNsOwnRuntime},
      {kNsCpFreePending, "free_pending", kNsOwnRuntime},
      {kNsCpFreeOne, "free_one", kNsOwnRuntime},
      {kNsCpGcOne, "gc_one", kNsOwnRuntime},
      {kNsCpRecoverFetched, "recover_fetched", kNsOwnRuntime},
      {kNsCpRecoverRebuilt, "recover_rebuilt", kNsOwnRuntime},
      {kNsCpRecoverFreed, "recover_freed", kNsOwnRuntime},
      {kNsCpRtTrimCleaned, "rt_trim_cleaned", kNsOwnRuntime},
      {kNsCpRtTrimSynced, "rt_trim_synced", kNsOwnRuntime},
      {kNsCpRecoverDone, "recover_done", kNsOwnRuntime},
      {kNsCpRepairFetched, "repair_fetched", kNsOwnRuntime},
      {kNsCpRepairDone, "repair_done", kNsOwnRuntime},
  };
  return kTable;
}

/**
 * Look a crash point up by name.
 * @param name the point's name
 * @return the point, or kNsCpNone when no point has that name
 */
inline int NsCrashPointByName(const std::string &name) {
  const NsCrashInfo *t = NsCrashTable();
  for (int i = 1; i < kNsCpCount; ++i) {
    if (name == t[i].name_) return i;
  }
  return kNsCpNone;
}

/** The armed point and how many more passes it takes to fire. */
struct NsCrashCfg {
  int point_ = kNsCpNone;
  std::uint64_t left_ = 0;
  /** Tests: a point whose next pass runs hook_ once instead of dying. */
  int hook_point_ = kNsCpNone;
  std::function<void()> hook_;
};

/**
 * The process-wide crash-injection configuration.
 * @return the configuration
 */
inline NsCrashCfg &NsCrash() {
  static NsCrashCfg cfg;
  return cfg;
}

/**
 * Serializes the countdown of the armed point (threads pass points
 * concurrently; the n-th pass must fire exactly once).
 * @return the mutex
 */
inline std::mutex &NsCrashMu() {
  static std::mutex mu;
  return mu;
}

/**
 * Die with no cleanup, as a crashed process does, when the armed point is
 * passed for the n-th time.
 * @param point the point being passed
 */
inline void NsCrashHit(int point) {
  NsCrashCfg &c = NsCrash();
  if (c.hook_point_ == point && point != kNsCpNone) {
    std::function<void()> hook;
    {
      std::lock_guard<std::mutex> g(NsCrashMu());
      if (c.hook_point_ == point) {
        hook.swap(c.hook_);
        c.hook_point_ = kNsCpNone;
      }
    }
    if (hook) hook();  // outside the mutex: the hook may pass points too
  }
  if (c.point_ != point || point == kNsCpNone) return;  // unarmed: one branch
  std::lock_guard<std::mutex> g(NsCrashMu());
  if (c.left_ != 0 && --c.left_ == 0) {
#if defined(SIGKILL)
    ::raise(SIGKILL);
#else
    std::_Exit(137);  // no SIGKILL (Windows)
#endif
  }
}

/**
 * Tests: run `hook` once, in the passing thread, the next time `point` is
 * passed (a deterministic interleaving: e.g. a truncate between a write's
 * size check and its put).
 * @param point the point
 * @param hook what to run there
 */
inline void NsTestHookOnce(int point, std::function<void()> hook) {
  NsCrashCfg &c = NsCrash();
  std::lock_guard<std::mutex> g(NsCrashMu());
  c.hook_ = std::move(hook);
  c.hook_point_ = point;
}

/**
 * Arm a crash point from a spec "name[:n]".
 * @param spec the spec (empty disarms)
 * @return false when the spec names no point (nothing is armed then)
 */
inline bool NsCrashArm(const std::string &spec) {
  NsCrashCfg &c = NsCrash();
  if (spec.empty()) {
    c.point_ = kNsCpNone;
    c.left_ = 0;
    return true;
  }
  const size_t colon = spec.find(':');
  const int point = NsCrashPointByName(spec.substr(0, colon));
  if (point == kNsCpNone) return false;
  std::uint64_t n = 1;
  if (colon != std::string::npos) {
    n = std::strtoull(spec.c_str() + colon + 1, nullptr, 10);
  }
  c.left_ = n == 0 ? 1 : n;
  c.point_ = point;
  return true;
}

/** Env var that arms a crash point in the process that reads it. */
inline constexpr const char *kNsCrashEnv = "CLIO_SFS_CRASH_AT";

/**
 * Arm the point CLIO_SFS_CRASH_AT names, once per process (later calls do
 * nothing, so a point that already counted down is not re-armed). A point
 * the calling side never passes (a runtime point in a client) is ignored,
 * so one variable can be inherited by both kinds of process.
 * @param owner kNsOwnClient or kNsOwnRuntime: the calling side
 */
inline void NsCrashArmFromEnv(int owner) {
  static std::once_flag once;
  std::call_once(once, [owner] {
    const char *e = std::getenv(kNsCrashEnv);
    if (e == nullptr || *e == '\0') return;
    const std::string spec(e);
    const int point = NsCrashPointByName(spec.substr(0, spec.find(':')));
    if (point != kNsCpNone && (NsCrashTable()[point].owner_ & owner) != 0) {
      (void)NsCrashArm(spec);
    }
  });
}

}  // namespace clio::cte::single_fs::ns::detail

#endif  // CLIO_CTE_SINGLE_FS_SFS_CRASH_H_
