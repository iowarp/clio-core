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

#ifndef CLIO_FED_TEST_TASKS_H_
#define CLIO_FED_TEST_TASKS_H_

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/admin/admin_tasks.h>

#include "autogen/fed_test_methods.h"

/**
 * Tasks of the federation test ChiMod (issue #270).
 */

namespace clio::run::fed_test {

using MonitorTask = clio::run::admin::MonitorTask;
using DestroyTask = clio::run::admin::DestroyTask;

/** CreateParams for fed_test (no parameters). */
struct CreateParams {
  /** Required: chimod library name for the module manager */
  static constexpr const char *chimod_lib_name = "clio_fed_test";

  CreateParams() = default;

  template <class Archive>
  void serialize(Archive &ar) {}
};

/** CreateTask: GetOrCreatePoolTask with fed_test's CreateParams. */
using CreateTask = clio::run::admin::GetOrCreatePoolTask<CreateParams>;

/**
 * EchoTask - send a message, get it back with the identity of the runtime
 * that executed the task (its peer port and node id).
 */
struct EchoTask : public clio::run::Task {
  IN clio::run::priv::string msg_;
  IN clio::run::u32 delay_ms_;  /**< sleep this long before replying */
  OUT clio::run::priv::string reply_;
  OUT clio::run::u32 exec_port_;
  OUT clio::run::u64 exec_node_;

  /** SHM default constructor */
  EchoTask()
      : clio::run::Task(),
        msg_(CLIO_PRIV_ALLOC),
        delay_ms_(0),
        reply_(CLIO_PRIV_ALLOC),
        exec_port_(0),
        exec_node_(0) {}

  /** Emplace constructor */
  explicit EchoTask(const clio::run::TaskId &task_node,
                    const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query,
                    const std::string &msg, clio::run::u32 delay_ms = 0)
      : clio::run::Task(task_node, pool_id, pool_query, Method::kEcho),
        msg_(CLIO_PRIV_ALLOC, msg),
        delay_ms_(delay_ms),
        reply_(CLIO_PRIV_ALLOC),
        exec_port_(0),
        exec_node_(0) {
    task_id_ = task_node;
    pool_id_ = pool_id;
    method_ = Method::kEcho;
    task_flags_.Clear();
    pool_query_ = pool_query;
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeIn(Archive &ar) {
    Task::SerializeIn(ar);
    ar(msg_, delay_ms_);
  }

  template <typename Archive>
  CTP_CROSS_FUN void SerializeOut(Archive &ar) {
    Task::SerializeOut(ar);
    ar(reply_, exec_port_, exec_node_);
  }

  void Copy(const ctp::ipc::FullPtr<EchoTask> &other) {
    Task::Copy(other.template Cast<Task>());
    msg_ = other->msg_;
    delay_ms_ = other->delay_ms_;
    reply_ = other->reply_;
    exec_port_ = other->exec_port_;
    exec_node_ = other->exec_node_;
  }

  void AggregateOut(const ctp::ipc::FullPtr<clio::run::Task> &other_base) {
    // OUT fields only (issue #915).
    Task::AggregateOut(other_base);
    auto other = other_base.template Cast<EchoTask>();
    reply_ = other->reply_;
    exec_port_ = other->exec_port_;
    exec_node_ = other->exec_node_;
  }
};

}  // namespace clio::run::fed_test

#endif  // CLIO_FED_TEST_TASKS_H_
