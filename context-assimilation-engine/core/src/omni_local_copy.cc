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

#include <clio_cae/core/omni_local_copy.h>
#include <clio_cae/core/omni_run.h>
#include <clio_cae/core/sha256.h>

#include <clio_ctp/util/logging.h>

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace clio::cae::core {

std::string ApplyLocalCopies(const std::vector<LocalCopy>& copies,
                             std::vector<AssimilationCtx>* contexts) {
  std::string problems;
  auto add = [&problems](const std::string& line) {
    problems += (problems.empty() ? "" : "\n") + line;
  };
  for (const LocalCopy& c : copies) {
    const std::string where = "transfer " + std::to_string(c.transfer + 1);
    if (c.transfer >= contexts->size()) {
      add(where + ": local_copy has no matching transfer");
      continue;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(c.path, ec)) {
      add(where + ": download " + (*contexts)[c.transfer].src +
          " in a browser and save it as " + c.path);
      continue;
    }
    if (c.sha256.empty()) continue;
    std::string got;
    if (!Sha256File(c.path, &got)) {
      add(where + ": cannot read local_copy " + c.path);
    } else if (got != c.sha256) {
      add(where + ": " + c.path + " has SHA-256 " + got + ", expected " +
          c.sha256 + " (an incomplete download, or another version?)");
    }
  }
  if (!problems.empty()) return problems;

  for (const LocalCopy& c : copies) {
    AssimilationCtx& ctx = (*contexts)[c.transfer];
    const std::string old_src = ctx.src;
    ctx.src = RunOutputSrc(ctx.format, c.path);
    for (size_t j = c.transfer + 1; j < contexts->size(); ++j) {
      if ((*contexts)[j].depends_on == old_src) {
        (*contexts)[j].depends_on = ctx.src;
      }
    }
    HLOG(kInfo, "  transfer {} ingests {}, the local copy of {}{}",
         c.transfer + 1, ctx.src, old_src,
         c.sha256.empty() ? " (no sha256 given, not verified)"
                          : " (SHA-256 verified)");
  }
  return "";
}

}  // namespace clio::cae::core
