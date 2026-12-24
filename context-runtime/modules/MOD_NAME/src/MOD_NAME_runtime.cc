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
 * Runtime implementation for MOD_NAME
 *
 * Contains the server-side task processing logic.
 */

#include "../include/clio_runtime/MOD_NAME/MOD_NAME_runtime.h"

#include <chrono>
#include <thread>
#include <clio_ctp/serialize/msgpack_wrapper.h>

namespace clio::run::MOD_NAME {

// Method implementations for Runtime class

// Virtual method implementations (Init, Run, Del, SaveTask, LoadTask, NewCopy, AggregateOut) now in autogen/MOD_NAME_lib_exec.cc

//===========================================================================
// Method implementations
//===========================================================================

clio::run::TaskResume Runtime::Create(clio::run::shared_ptr<CreateTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing Create task for pool {}", task->pool_id_);

  // Container is already initialized via Init() before Create is called

  create_count_++;

  HLOG(kDebug,
        "MOD_NAME: Container created and initialized for pool: {} (ID: {}, "
        "count: {})",
        pool_name_, task->pool_id_, create_count_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

/**
 * Hand the event queue `task` gets its completions through to another worker,
 * as the stall rescue does to the worker that runs a task (#785).
 * @param task the task that calls this, from its own body
 */
static void HandQueueOver(const clio::run::shared_ptr<CustomTask> &task) {
  auto *orch = CLIO_WORK_ORCHESTRATOR;
  Worker *self = CLIO_CUR_WORKER;
  const auto n = static_cast<u32>(orch->GetWorkerCount());
  Worker *other = orch->GetWorker((self->GetId() + 1) % n);
  if (other == nullptr || other == self) return;
  if (static_cast<void *>(self->GetEventQueue()) == task->EventQueue()) {
    other->AdoptEventQueue(self->ReplaceEventQueue());
  }
  self->TransferAdoptedEventQueuesTo(other);
}

#ifndef CLIO_ENABLE_BOOST_COROUTINES
/**
 * An await that holds open the gap between "the subtask is not done" and "I
 * wait for it" until another worker has handled the completion, or 5 ms.
 */
struct GapAwait {
  clio::run::Future<CustomTask> &future_; /**< the awaited subtask */
  clio::run::u32 &hits_; /**< counts completions handled in the gap */

  /** @return true when the subtask is done and there is no need to suspend */
  bool await_ready() {
    if (future_.await_ready()) return true;
    const auto end =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    while (!future_.IsComplete() && std::chrono::steady_clock::now() < end) {
      std::this_thread::yield();
    }
    if (future_.IsComplete()) {
      ++hits_;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return false;
  }
  /** @param handle the coroutine that awaits
   *  @return whether it suspends */
  template <typename PromiseT>
  bool await_suspend(std::coroutine_handle<PromiseT> handle) {
    return future_.await_suspend(handle);
  }
  /** Ends the await as the plain one does. */
  void await_resume() { future_.await_resume(); }
};
#endif

clio::run::TaskResume Runtime::Custom(clio::run::shared_ptr<CustomTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing Custom task with data: {}",
        task->data_.c_str());

  custom_count_++;

  // Awaits right after a stall rescue took this worker's event queue: the
  // completion is then handled by one thread while another still runs the
  // task. operation_id_ = rounds; data_ returns how many hit the gap.
  if (task->data_.str() == "handover") {
    clio::run::u32 hits = 0;
    for (clio::run::u32 i = 0; i < task->operation_id_; ++i) {
      HandQueueOver(task);
      auto subtask = client_.AsyncCustom(task->pool_query_, "child", 0, 0);
#ifndef CLIO_ENABLE_BOOST_COROUTINES
      GapAwait gap{subtask, hits};
      CLIO_CO_AWAIT(gap);
#else
      CLIO_CO_AWAIT(subtask);  // a fiber's await has no seam to hold open
      ++hits;
#endif
    }
    task->data_ = std::to_string(hits);
    CLIO_CO_RETURN;
  }

  // issue #785: dependency chain. Self-send a child and co_await it BEFORE
  // spinning, so this task parks on a subtask for as long as the child spins.
  // A parent parked this way is the category the lane rescue does NOT cover:
  // it sits in no queue at all, and its wakeup is routed to the event queue of
  // whichever worker it first ran on. Wedge that worker while the parent is
  // parked and the completion has nowhere to land.
  if (task->chain_depth_ > 0) {
    auto subtask = client_.AsyncCustom(task->pool_query_, "chain", 0,
                                       task->spin_us_, task->chain_depth_ - 1);
    CLIO_CO_AWAIT(subtask);
  }

  // issue #781 scheduler-variety benchmark: busy-spin for the requested compute
  // time. This is a NON-YIELDING spin on purpose — it models the mislabeled /
  // long-running task class the anti-deadlock scheduler must tolerate, and lets
  // the benchmark sweep 1us..1s to measure quick-task p99 / starvation.
  // issue #785: blocking-syscall stall. sleep_for deschedules the thread, so
  // unlike the spin above the worker consumes no CPU — but from the runtime's
  // side it is the same failure: ExecTask does not return and the worker is
  // gone. Uses the same non-yielding shape a real blocking read() would.
  if (task->block_us_ > 0 && task->chain_depth_ == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(task->block_us_));
  }

  // A chaining parent does not spin itself — its cost is the time spent parked
  // awaiting the child. Only the leaf (chain_depth_ == 0) burns CPU.
  if (task->spin_us_ > 0 && task->chain_depth_ == 0) {
    auto deadline = std::chrono::steady_clock::now() +
                    std::chrono::microseconds(task->spin_us_);
    while (std::chrono::steady_clock::now() < deadline) {
      // spin (no yield)
    }
  }

  HLOG(kDebug, "MOD_NAME: Custom completed (count: {})", custom_count_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ManyToOneSum(clio::run::shared_ptr<ManyToOneSumTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // On the neighborhood leader the batch was folded into this aggregate task by
  // AggregateIn, so value_ already holds the sum of every member's input. Echo
  // it into the OUT field; the engine broadcasts sum_ back to all submitters.
  task->sum_ = task->value_;
  HLOG(kDebug, "MOD_NAME: ManyToOneSum total={}", task->sum_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::AllReduce(clio::run::shared_ptr<AllReduceTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // The AllToOne barrier has already released, so AggregateIn has folded every
  // container's contribution into this aggregate's value_. Echo it into the OUT
  // field; the engine broadcasts sum_ back to all participants.
  task->sum_ = task->value_;
  HLOG(kDebug, "MOD_NAME: AllReduce total={}", task->sum_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Barrier(clio::run::shared_ptr<BarrierTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Intentionally no work: reaching here means tasks from every container have
  // arrived, and completing broadcasts that fact back to all of them. That is
  // the entire barrier.
  HLOG(kDebug, "MOD_NAME: Barrier released");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Destroy(clio::run::shared_ptr<DestroyTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing Destroy task - Pool ID: {}",
        task->target_pool_id_);

  // Initialize output values
  task->return_code_ = 0;
  task->error_message_ = "";

  // In a real implementation, this would clean up MOD_NAME-specific resources
  // For now, just mark as successful
  HLOG(kDebug, "MOD_NAME: Container destroyed successfully");
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::u64 Runtime::GetWorkRemaining() const {
  // Template container implementation returns 0 (no work tracking)
  return 0;
}

//===========================================================================
// Task Serialization Method Implementations now in autogen/MOD_NAME_lib_exec.cc
//===========================================================================

clio::run::TaskResume Runtime::CoMutexTest(clio::run::shared_ptr<CoMutexTestTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing CoMutexTest task {} (hold: {}ms)",
        task->test_id_, task->hold_duration_ms_);

  // Use actual CoMutex synchronization primitive
  clio::run::ScopedCoMutex lock(test_comutex_);

  // Hold the mutex for the specified duration
  if (task->hold_duration_ms_ > 0) {
    auto start = std::chrono::high_resolution_clock::now();
    while (true) {
      auto now = std::chrono::high_resolution_clock::now();
      auto duration =
          std::chrono::duration_cast<std::chrono::milliseconds>(now - start)
              .count();
      if (duration >= task->hold_duration_ms_) {
        break;
      }
    }
  }

  task->return_code_ = 0; // Success (0 means success in most conventions)
  HLOG(kDebug, "MOD_NAME: CoMutexTest {} completed", task->test_id_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::CoRwLockTest(clio::run::shared_ptr<CoRwLockTestTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing CoRwLockTest task {} ({}, hold: {}ms)",
        task->test_id_, (task->is_writer_ ? "writer" : "reader"),
        task->hold_duration_ms_);

  // Use actual CoRwLock synchronization primitive with appropriate lock type
  if (task->is_writer_) {
    clio::run::ScopedCoRwWriteLock lock(test_corwlock_);

    // Hold the write lock for the specified duration
    if (task->hold_duration_ms_ > 0) {
      auto start = std::chrono::high_resolution_clock::now();
      while (true) {
        auto now = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start)
                .count();
        if (duration >= task->hold_duration_ms_) {
          break;
        }
      }
    }
  } else {
    clio::run::ScopedCoRwReadLock lock(test_corwlock_);

    // Hold the read lock for the specified duration
    if (task->hold_duration_ms_ > 0) {
      auto start = std::chrono::high_resolution_clock::now();
      while (true) {
        auto now = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - start)
                .count();
        if (duration >= task->hold_duration_ms_) {
          break;
        }
      }
    }
  }

  task->return_code_ = 0; // Success (0 means success in most conventions)
  HLOG(kDebug, "MOD_NAME: CoRwLockTest {} completed", task->test_id_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::WaitTest(clio::run::shared_ptr<WaitTestTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug,
        "MOD_NAME: Executing WaitTest task {} (depth: {}, current_depth: {})",
        task->test_id_, task->depth_, task->current_depth_);

  // Increment current depth
  task->current_depth_++;

  // If we haven't reached the target depth, create a subtask and wait for it
  if (task->current_depth_ < task->depth_) {
    HLOG(kDebug,
          "MOD_NAME: WaitTest {} creating recursive subtask at depth {}",
          task->test_id_, task->current_depth_);

    // Use the client API for recursive calls - this tests the co_await
    // functionality properly. Create a subtask with remaining depth
    clio::run::u32 remaining_depth = task->depth_ - task->current_depth_;
    auto subtask = client_.AsyncWaitTest(
        task->pool_query_, remaining_depth, task->test_id_);
    CLIO_CO_AWAIT(subtask);
    clio::run::u32 origin_task_final_depth = subtask->current_depth_;
    (void)origin_task_final_depth;

    // The subtask returns the final depth it reached, so we set our depth to
    // that
    task->current_depth_ = task->depth_;

    HLOG(kDebug,
          "MOD_NAME: WaitTest {} subtask completed via client API, final "
          "depth: {}",
          task->test_id_, task->current_depth_);
  }

  HLOG(kDebug, "MOD_NAME: WaitTest {} completed at depth {}", task->test_id_,
        task->current_depth_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::TestLargeOutput(clio::run::shared_ptr<TestLargeOutputTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing TestLargeOutput task");

  // Allocate 1MB vector (1024 * 1024 bytes)
  constexpr size_t kOutputSize = 1024 * 1024;
  task->data_.resize(kOutputSize);

  // Fill with pattern: data[i] = i % 256
  for (size_t i = 0; i < kOutputSize; ++i) {
    task->data_[i] = static_cast<uint8_t>(i % 256);
  }

  HLOG(kDebug, "MOD_NAME: TestLargeOutput completed with {}KB output",
       kOutputSize / 1024);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::GpuSubmit(clio::run::shared_ptr<GpuSubmitTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing GpuSubmit task from GPU {}, test_value={}",
       task->gpu_id_, task->test_value_);

  // Simple computation to verify task executed correctly
  // Result = test_value * 2 + gpu_id
  task->result_value_ = (task->test_value_ * 2) + task->gpu_id_;

  HLOG(kDebug, "MOD_NAME: GpuSubmit completed, result_value={}",
       task->result_value_);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::SubtaskTest(clio::run::shared_ptr<SubtaskTestTask> &task) {
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "MOD_NAME: Executing SubtaskTest task with test_value={}",
       task->test_value_);
  task->result_value_ = task->test_value_ + 1;
  task->return_code_ = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::Monitor(clio::run::shared_ptr<MonitorTask> &task) {
  CLIO_TASK_BODY_BEGIN
  // Generate test data: a vector of MonitorData structs
  msgpack::sbuffer sbuf;
  msgpack::packer<msgpack::sbuffer> pk(sbuf);

  int num_items = 10;
  pk.pack_array(num_items);
  for (int i = 0; i < num_items; ++i) {
    pk.pack_map(3);
    pk.pack("id"); pk.pack(static_cast<int32_t>(i));
    pk.pack("value"); pk.pack(static_cast<double>(i * 1.5));
    pk.pack("name"); pk.pack(std::string("item_") + std::to_string(i));
  }

  task->results_[container_id_] = std::string(sbuf.data(), sbuf.size());
  task->SetReturnCode(0);
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

// Static member definitions
clio::run::CoMutex Runtime::test_comutex_;
clio::run::CoRwLock Runtime::test_corwlock_;

} // namespace clio::run::MOD_NAME

// Define ChiMod entry points using CLIO_TASK_CC macro
CLIO_TASK_CC(clio::run::MOD_NAME::Runtime)