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
#ifndef CLIO_CTE_GENERIC_FS_DATA_MARK_H_
#define CLIO_CTE_GENERIC_FS_DATA_MARK_H_

/**
 * @file data_mark.h
 * Who changed a file's data last. A kernel mount caches file pages and must
 * drop them when somebody else changed the file, but not for its own writes:
 * the kernel hands a written page back to readers before the write reaches
 * the filesystem, so a page dropped in between is read again with its old
 * bytes (#1814). A file's mtime cannot tell the two apart; a DataMark can.
 */

#include <algorithm>
#include <cstdint>

namespace clio::cte::fs {

/**
 * The last changes of one file's data, by client. Stamps are wall-clock ns,
 * raised where needed so that each change gets a later one.
 */
struct DataMark {
  uint64_t writer_ = 0;  ///< the client that changed it last (0: unknown)
  uint64_t last_ = 0;    ///< stamp of the last change (0: mark not set up)
  uint64_t other_ = 0;   ///< stamp of the last change by anyone but writer_

  /**
   * Set up the mark of a file whose history is not known.
   * @param floor a stamp no earlier than any change that may be missing
   */
  void Init(uint64_t floor) {
    if (last_ == 0) last_ = other_ = floor;
  }
  /**
   * Count a change.
   * @param writer the client that made it (ClientOf); 0: not known, which is
   *        foreign to every client
   * @param now_ns the wall clock
   */
  void Note(uint64_t writer, uint64_t now_ns) {
    if (writer != writer_ || writer == 0) other_ = last_;
    writer_ = writer;
    last_ = std::max(last_ + 1, now_ns);
    if (writer == 0) other_ = last_;
  }
  /**
   * @param client a client
   * @return the stamp of the last change that client did not make. Pages it
   *         read since a moment are good while this has not moved.
   */
  uint64_t ForeignTo(uint64_t client) const {
    return writer_ == client && client != 0 ? other_ : last_;
  }
  bool operator==(const DataMark &o) const {
    return writer_ == o.writer_ && last_ == o.last_ && other_ == o.other_;
  }
};

/**
 * A client process as DataMark names it. Subtasks keep the TaskId of the
 * request they serve, so the filesystem sees it wherever a change lands.
 * @param pid TaskId::pid_
 * @param node TaskId::node_id_
 * @return a non-zero name, or 0 when the process is not known
 */
inline uint64_t ClientOf(uint32_t pid, uint32_t node) {
  return pid == 0 ? 0 : (static_cast<uint64_t>(node) + 1) << 32 | pid;
}

}  // namespace clio::cte::fs

#endif  // CLIO_CTE_GENERIC_FS_DATA_MARK_H_
