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

// DataOrganizerFactory: name -> organizer instance. Each organization POLICY
// implementation lives in its own source file in this directory; register
// new policies here.

#include <clio_cte/data_reorganizer/policies/data_organizer.h>
#include <clio_cte/data_reorganizer/policies/frecency_organizer.h>
#include <clio_cte/data_reorganizer/policies/cyclic_organizer.h>
#include <clio_cte/data_reorganizer/policies/grayscott_organizer.h>
#include <clio_cte/data_reorganizer/policies/hotset_organizer.h>
#include <clio_cte/data_reorganizer/policies/scatter_organizer.h>

namespace clio::cte::data_reorganizer {

std::unique_ptr<DataOrganizer> DataOrganizerFactory::Get(
    const std::string &name) {
  if (name.empty() || name == "none") {
    return nullptr;
  }
  if (name == "frecency") {
    return std::make_unique<FrecencyDataOrganizer>();
  }
  if (name == "grayscott") {
    return std::make_unique<GrayScottDataOrganizer>();
  }
  if (name == "cyclic") {
    return std::make_unique<CyclicDataOrganizer>();
  }
  if (name == "scatter") {
    return std::make_unique<ScatterDataOrganizer>();
  }
  if (name == "hotset") {
    return std::make_unique<HotSetDataOrganizer>();
  }
  HLOG(kError, "DataOrganizerFactory: unknown organizer '{}'", name);
  return nullptr;
}

}  // namespace clio::cte::data_reorganizer
