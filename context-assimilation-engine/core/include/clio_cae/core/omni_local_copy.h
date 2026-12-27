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
 * OMNI `local_copy:`: ingest a web file that a person downloaded.
 *
 *   transfers:
 *     - src: https://repository.example.edu/files/data.h5
 *       dst: iowarp::data
 *       format: hdf5
 *       local_copy: downloads/data.h5   # where the browser download was saved
 *       sha256: 9f86d081...             # optional, checked before the ingest
 *
 * For sites that let only browsers download. `src` stays in the OMNI file as
 * the data's origin and is never contacted; the transfer runs as if src were
 * hdf5::, csv:: or file::<local_copy>, chosen by `format` as for `run_out`.
 * Resolved in the clio_cae client, before `run:` steps and before any transfer
 * is submitted.
 */

#ifndef CLIO_CAE_CORE_OMNI_LOCAL_COPY_H_
#define CLIO_CAE_CORE_OMNI_LOCAL_COPY_H_

#include <clio_cae/core/factory/assimilation_ctx.h>

#include <cstddef>
#include <string>
#include <vector>

namespace clio::cae::core {

/** One `local_copy:`, as parsed from an OMNI transfer. */
struct LocalCopy {
  size_t transfer = 0;  // 0-based index into the transfers / contexts
  std::string path;     // env-expanded, absolute
  std::string sha256;   // 64 lowercase hex digits, or "" when not given
};

/**
 * Point each transfer at its local copy, and rewrite later depends_on entries
 * that named the old src. Nothing is changed unless every copy checks out.
 *
 * @return empty on success; otherwise one line per problem: a file that is
 *         not there yet (with the URL to download and where to save it), or
 *         one whose SHA-256 differs
 */
std::string ApplyLocalCopies(const std::vector<LocalCopy>& copies,
                             std::vector<AssimilationCtx>* contexts);

}  // namespace clio::cae::core

#endif  // CLIO_CAE_CORE_OMNI_LOCAL_COPY_H_
