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
#ifndef CLIO_CTE_SINGLE_FS_CHANGE_LOG_H_
#define CLIO_CTE_SINGLE_FS_CHANGE_LOG_H_

#include <clio_cte/generic_fs/data_mark.h>
#include <clio_runtime/types.h>

#include <deque>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

namespace clio::cte::single_fs {

/**
 * Which client changed the data of which file, for the kernel mounts: each is
 * told of the changes the others made (SingleFsOp::kWatch) and drops the
 * pages it caches of those files. Nothing is kept while one client alone
 * changes files, which is the usual case. In memory only: a restarted
 * container's stamps are later than any earlier one's, which reads as "every
 * file was changed by others".
 */
class ChangeLog {
 public:
  ChangeLog();
  /**
   * A client changed a file's data, and its new bytes can be read.
   * @param ino the file
   * @param client clio::cte::fs::ClientOf
   */
  void Note(clio::run::u64 ino, clio::run::u64 client);
  /**
   * @param ino a file
   * @param client a client
   * @return a stamp that moves whenever another client changes the file
   */
  clio::run::u64 ForeignTo(clio::run::u64 ino, clio::run::u64 client);
  /**
   * Collect what others changed.
   * @param client the mount asking
   * @param after the stamp of its last call; 0: this is its first
   * @param out receives the files, each once; 0 stands for any file
   * @return the stamp to pass next time
   */
  clio::run::u64 Collect(clio::run::u64 client, clio::run::u64 after,
                         std::vector<clio::run::u64> *out);

 private:
  /** One change of a file by a client. */
  struct Change {
    clio::run::u64 stamp_ = 0;
    clio::run::u64 ino_ = 0;
    clio::run::u64 client_ = 0;
  };
  static constexpr size_t kMaxChanges = 1u << 16;
  static constexpr size_t kMaxMarks = 1u << 18;

  /** Note that a client exists; the second one starts the marks (mu_). */
  void SeenLocked(clio::run::u64 client);
  /** A new stamp, later than all others (mu_). */
  clio::run::u64 StampLocked();

  std::mutex mu_;                     ///< guards everything below
  std::set<clio::run::u64> clients_;  ///< who changed or watches files
  std::unordered_map<clio::run::u64, clio::cte::fs::DataMark> marks_;
  clio::run::u64 floor_ = 0;          ///< what a file without a mark has
  clio::run::u64 stamp_ = 0;          ///< the last one given out
  std::deque<Change> changes_;        ///< by stamp
  clio::run::u64 forgotten_ = 0;      ///< changes up to it are not listed
};

}  // namespace clio::cte::single_fs

#endif  // CLIO_CTE_SINGLE_FS_CHANGE_LOG_H_
