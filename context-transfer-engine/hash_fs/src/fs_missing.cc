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
 * Making something because it was not found (#1745).
 *
 * "/" has no table and no record on a new volume, and a crash inside rmdir can
 * leave a name whose table is gone. Both are made again, empty. A node that
 * lost its store finds nothing either, though, and while the node with its
 * copies is down the empty one would be written over the good copy as soon as
 * that node returns. A node cannot always tell that it lost its store, so
 * nothing here relies on that: every other node must be up and say that it
 * has no copy.
 */
#include <cerrno>
#include <string>

#include <clio_cte/core/blob_placement.h>
#include <clio_cte/hash_fs/hash_fs_runtime.h>

#include "clio_ctp/util/logging.h"

namespace clio::cte::hash_fs {

namespace {
/** Refusals are logged at most this often (ms). */
constexpr clio::run::u64 kUnsureLogMs = 5000;
}  // namespace

bool Runtime::AllNodesUp() {
  const clio::run::u32 n = NumContainers();
  for (clio::run::u32 c = 0; c < n; ++c) {
    if (c != container_id_ &&
        !clio::cte::core::ContainerNodeAlive(pool_id_, c)) {
      return false;
    }
  }
  return true;
}

void Runtime::NoteUnsure(const std::string &what, bool found) {
  const clio::run::u64 now = SteadyMs();
  clio::run::u64 last = unsure_logged_ms_.load();
  if (last != 0 && now - last < kUnsureLogMs) return;
  if (!unsure_logged_ms_.compare_exchange_strong(last, now)) return;
  if (found) {
    HLOG(kError, "filesystem: container {} does not have {}, but another node "
         "has a copy: it is not made anew", container_id_, what);
    return;
  }
  HLOG(kError, "filesystem: container {} does not have {}, and not every node "
       "could be asked for a copy: it is not made anew, and using it fails "
       "(Host is down). Nodes that are down: {}. Start them, it then goes on "
       "by itself", container_id_, what, DownNodes());
}

clio::run::TaskResume Runtime::ConfirmNoTable(clio::run::u64 dir, int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  if (NumContainers() <= 1) CLIO_CO_RETURN;
  const std::string what = "the table of directory " + std::to_string(dir);
  if (!AllNodesUp()) {
    NoteUnsure(what, false);
    rc = EHOSTDOWN;
    CLIO_CO_RETURN;
  }
  {
    auto sz = meta_.AsyncGetBlobSize(FsUnpack(dir), TableBlockName(0),
                                     clio::run::PoolQuery::Dynamic(),
                                     clio::cte::core::kAnyNodeCopy);
    CLIO_CO_AWAIT(sz);
    const clio::run::u32 src = sz->GetReturnCode();
    if (src == 0) {
      NoteUnsure(what, true);
      rc = EIO;
    } else if (src != kCteBlobNotFoundRc || !AllNodesUp()) {
      NoteUnsure(what, false);
      rc = EHOSTDOWN;
    }
  }
  if (rc == 0 && came_back_empty_.load()) {
    HLOG(kError, "filesystem: container {} lost its store, and no node has a "
         "copy of the table of directory {}: the names in it are lost and it "
         "is now empty", container_id_, dir);
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Runtime::ConfirmNoRootRecord(int &rc) {
  CLIO_TASK_BODY_BEGIN
  rc = 0;
  const std::string what = "the record of \"/\"";
  {
    // One after the other: this happens once in a volume's life.
    const clio::run::u32 n = NumContainers();
    bool sure = AllNodesUp(), found = false;
    for (clio::run::u32 c = 0; c < n && sure && !found; ++c) {
      if (c == container_id_) continue;
      std::string rec;
      int lrc = 0;
      CLIO_CO_AWAIT(RecLoadAt(FsPack(FsRootId()),
                              clio::run::PoolQuery::DirectId(
                                  static_cast<clio::run::ContainerId>(c)),
                              &rec, &found, lrc));
      sure = lrc == 0;
    }
    if (found || !sure || !AllNodesUp()) {
      NoteUnsure(what, found);
      rc = EHOSTDOWN;
    }
  }
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

}  // namespace clio::cte::hash_fs
