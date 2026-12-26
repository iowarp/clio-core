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
 * Main CLIO Runtime initialization and global functions
 */

#include "clio_runtime/clio_runtime.h"
#include "clio_runtime/container.h"
#include "clio_runtime/work_orchestrator.h"
#include <cstdlib>
#include <cstring>
#include <yaml-cpp/yaml.h>

namespace clio::run {

bool ClioInitImpl(RuntimeMode mode, bool default_with_runtime,
                  bool is_restart) {
  // Static guard to prevent double initialization
  static bool s_initialized = false;
  if (s_initialized) {
    return true;  // Already initialized, return success
  }

  auto* runtime_manager = CLIO_RUNTIME_MANAGER;
  runtime_manager->is_restart_ = is_restart;

  // Check environment variable CLIO_WITH_RUNTIME
  bool with_runtime = default_with_runtime;
  const char* env_val = clio::run::env::GetCompat("WITH_RUNTIME");
  if (env_val != nullptr) {
    with_runtime = (std::strcmp(env_val, "1") == 0 ||
                   std::strcmp(env_val, "true") == 0 ||
                   std::strcmp(env_val, "TRUE") == 0);
  }

  // Determine what to initialize based on mode and with_runtime flag
  bool init_runtime = false;
  bool init_client = false;

  if (mode == RuntimeMode::kServer || mode == RuntimeMode::kRuntime) {
    // Server/Runtime mode: always start runtime
    init_runtime = true;
    init_client = true;  // Runtime also needs client components
  } else {
    // Client mode
    init_client = true;
    init_runtime = with_runtime;
  }

  // "Clio as a cache" (issue #1015): asking for a runtime means asking for one
  // to EXIST, not to be the process running it. Try to become the runtime; if
  // something already owns the port, fall back to being its client.
  //
  // ZMQ is the arbiter here, not a lock of our own: binding the local server
  // port is a kernel-level atomic claim, so of N processes racing to start
  // (mpirun -np 4) exactly one can win it. The losers see ServerInit fail and
  // continue to ClientInit, which attaches them to the winner.
  //
  // The foreign-program case falls out of the same path: if the port is held by
  // something that is not a clio runtime, ServerInit fails to bind AND ClientInit
  // finds nobody answering, so initialization fails — which is what we want, and
  // is why this must not swallow a ClientInit failure.
  if (init_runtime) {
    if (!runtime_manager->ServerInit()) {
      if (mode != RuntimeMode::kClient) {
        // `clio_run runtime start` is an explicit "be the runtime" and must
        // still fail loudly rather than silently become a client with no daemon.
        return false;
      }
      // Nobody on this node will serve: do not wait for that.
      if (CLIO_IPC->ProtocolRefused()) return false;
      HLOG(kInfo,
           "CLIO_WITH_RUNTIME=1: could not start a runtime (the port is "
           "already bound, or its startup failed - see the errors above); "
           "attaching as a client");
    }
  }

  // Initialize client components. In the fall-back case above this is also the
  // check that something real is listening: a foreign program on the port
  // leaves nothing to attach to, and this fails.
  if (init_client) {
    if (!runtime_manager->ClientInit()) {
      return false;
    }
  }

  // FORCE yaml-cpp's lazy statics into existence BEFORE the atexit below.
  //
  // The registration below only orders CLIO_RUNTIME_FINALIZE ahead of statics
  // that ALREADY EXIST: __cxa_atexit is LIFO, so anything constructed later is
  // destroyed EARLIER. yaml-cpp builds its Exp:: regex singletons as
  // function-local statics on first use, and the emitter reaches them through
  // YAML::Utils::IsValidPlainScalar (it has to decide whether a scalar can be
  // written unquoted). In this process the first such emit is the learned-model
  // flush -- which happens DURING the run, after this point -- so those
  // regexes get destroyed before CLIO_RUNTIME_FINALIZE, and the shutdown flush
  // it drives (ServerFinalize -> DestroyAllContainers -> PoolManager::
  // FlushModels -> TaskStatModelSnapshot::Save) then emits YAML through freed
  // RegEx objects.
  //
  // Measured: RegEx::MatchUnchecked switches on m_op, whose 4 bytes had been
  // overwritten with an allocator freelist pointer (0x2b97e5554928), and GCC
  // compiles that switch to a .rodata jump table -- so control transferred
  // into non-executable data. The fault is an instruction fetch (si_addr ==
  // rip) at a .rodata address in libclio_run_cxx, with no call stack, strictly
  // AFTER "Success rate: 100%". That is the cr_task_archive_task_base_tests
  // SIGSEGV on CDash build 4248705. Same corner that already produced a
  // yaml-cpp bad_alloc escaping into atexit (see task_stat_model.cc).
  //
  // Touching both the emitter and the parser here registers their statics
  // first, so LIFO destroys them AFTER our handler has finished using them.
  // CLIO_YAML_WARMUP=0 disables it, which is how the fix was A/B'd.
  {
    const char *warm = std::getenv("CLIO_YAML_WARMUP");
    const bool do_warm = (warm == nullptr) || std::strcmp(warm, "0") != 0;
    if (do_warm) {
      try {
        YAML::Emitter probe;
        probe << YAML::BeginMap << YAML::Key << "w" << YAML::Value << "w"
              << YAML::EndMap;
        (void)probe.c_str();
        YAML::Node parsed = YAML::Load("w: w");
        (void)parsed.IsMap();
      } catch (const std::exception &) {
        // A warm-up that cannot run is not a reason to fail init.
      }
    }
  }

  // Register atexit handler so CLIO_RUNTIME_FINALIZE runs before static
  // destructors.  The CLIO Runtime singleton is heap-allocated (GetGlobalPtrVar)
  // so its destructor is never called automatically.  Without this the ZMQ
  // DEALER socket stays open and zmq_ctx_destroy blocks forever at exit.
  std::atexit(CLIO_RUNTIME_FINALIZE);

  // Mark as initialized on success
  s_initialized = true;
  return true;
}

void CLIO_RUNTIME_FINALIZE() {
  static bool s_finalized = false;
  if (s_finalized) {
    return;
  }
  s_finalized = true;
  auto *mgr = CLIO_RUNTIME_MANAGER;
  if (mgr) {
    // Server first: stop worker threads that may still be sending IPC
    mgr->ServerFinalize();
    // Client second: close DEALER socket and join recv thread
    mgr->ClientFinalize();
  }
}

}  // namespace clio::run
