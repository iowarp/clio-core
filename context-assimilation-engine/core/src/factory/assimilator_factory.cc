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

#include <clio_cae/core/factory/assimilator_factory.h>
#include <clio_cae/core/factory/binary_file_assimilator.h>
#include <clio_cae/core/factory/csv_file_assimilator.h>
#include <clio_cae/core/factory/path_policy.h>
#ifdef CAE_ENABLE_HTTP
#include <clio_cae/core/factory/http_file_assimilator.h>
#endif
#ifdef CAE_ENABLE_DATAVERSE
#include <clio_cae/core/factory/dataverse_file_assimilator.h>
#endif
#include <clio_cae/core/factory/string_data_assimilator.h>
#ifdef CLIO_CAE_ENABLE_HDF5
#include <clio_cae/core/factory/hdf5_file_assimilator.h>
#endif
#ifdef CAE_ENABLE_GLOBUS
#include <clio_cae/core/factory/globus_file_assimilator.h>
#endif
#ifdef CAE_ENABLE_S3
#include <clio_cae/core/factory/s3_file_assimilator.h>
#endif
#ifdef CAE_ENABLE_GCS
#include <clio_cae/core/factory/gcs_file_assimilator.h>
#endif
#include <clio_runtime/clio_runtime.h>

#include <memory>

namespace clio::cae::core {

AssimilatorFactory::AssimilatorFactory(
    std::shared_ptr<clio::cte::core::Client> cte_client,
    S3ConnectionPool* s3_pool)
    : cte_client_(cte_client), s3_pool_(s3_pool) {}

std::unique_ptr<BaseAssimilator> AssimilatorFactory::Get(
    const std::string& src) {
  HLOG(kDebug, "AssimilatorFactory::Get ENTRY: src='{}'", src);

  // Check if this is a Globus web URL first
  if (src.find("https://app.globus.org") == 0) {
#ifdef CAE_ENABLE_GLOBUS
    HLOG(kDebug,
         "AssimilatorFactory: Detected Globus web URL, creating "
         "GlobusFileAssimilator");
    return std::make_unique<GlobusFileAssimilator>(cte_client_);
#else
    HLOG(kError,
         "AssimilatorFactory: Globus web URL detected but Globus support not "
         "compiled in. "
         "Rebuild with -DCAE_ENABLE_GLOBUS=ON to enable Globus support.");
    return nullptr;
#endif
  }

  std::string protocol = GetUrlProtocol(src);
  HLOG(kDebug, "AssimilatorFactory: Extracted protocol='{}'", protocol);

  // Local-file sources name a path on the runtime's host, chosen by whoever
  // sent the task. Check it against the runtime's path policy before any
  // assimilator opens it (the assimilators read the same "<proto>::<path>").
  if (protocol == "file" || protocol == "hdf5" || protocol == "csv") {
    size_t sep = src.find("::");
    std::string path = sep == std::string::npos ? "" : src.substr(sep + 2);
    std::string reason;
    if (!PathPolicy::Get().Allows(path, /*write=*/false, reason)) {
      HLOG(kError, "AssimilatorFactory: refusing source '{}': {}", src,
           reason);
      return nullptr;
    }
  }

  if (protocol == "file") {
    HLOG(kDebug,
         "AssimilatorFactory: Creating BinaryFileAssimilator for 'file' "
         "protocol");
    // For file protocol, return a BinaryFileAssimilator
    return std::make_unique<BinaryFileAssimilator>(cte_client_);
  } else if (protocol == "http" || protocol == "https") {
    HLOG(kDebug,
         "AssimilatorFactory: Creating HttpFileAssimilator for '{}' protocol",
         protocol);
#ifdef CAE_ENABLE_HTTP
    // Plain web downloads (curl children; credentials from
    // ~/.clio/cae_http_auth.ini). Globus web URLs were caught above.
    return std::make_unique<HttpFileAssimilator>(cte_client_);
#else
    HLOG(kError,
         "AssimilatorFactory: http(s) sources are not enabled in this build "
         "(CAE_ENABLE_HTTP)");
    return nullptr;
#endif
  } else if (protocol == "csv") {
    HLOG(kDebug,
         "AssimilatorFactory: Creating CsvFileAssimilator for 'csv' protocol");
    // One CTE tag per (filtered) column, laid out like an HDF5 dataset
    return std::make_unique<CsvFileAssimilator>(cte_client_);
  } else if (protocol == "dataverse") {
#ifdef CAE_ENABLE_DATAVERSE
    HLOG(kDebug,
         "AssimilatorFactory: Creating DataverseFileAssimilator for '{}'", src);
    // Files and zip members of a Dataverse dataset (dataverse.h), fetched by
    // the http engine; file:: or iowarp:: destinations.
    return std::make_unique<DataverseFileAssimilator>(cte_client_);
#else
    HLOG(kError,
         "AssimilatorFactory: dataverse sources need a build with zlib "
         "(CAE_ENABLE_DATAVERSE)");
    return nullptr;
#endif
  } else if (protocol == "string") {
    HLOG(kDebug,
         "AssimilatorFactory: Creating StringDataAssimilator for 'string' "
         "protocol");
    // For string protocol, the payload travels in AssimilationCtx::src_data
    return std::make_unique<StringDataAssimilator>(cte_client_);
  } else if (protocol == "hdf5") {
#ifdef CLIO_CAE_ENABLE_HDF5
    HLOG(
        kInfo,
        "AssimilatorFactory: Creating Hdf5FileAssimilator for 'hdf5' protocol");
    // For hdf5 protocol, return an Hdf5FileAssimilator
    return std::make_unique<Hdf5FileAssimilator>(cte_client_);
#else
    // HDF5 support not compiled in
    HLOG(kError,
         "AssimilatorFactory: HDF5 protocol requested but HDF5 support not "
         "compiled in. "
         "Rebuild with -DCLIO_CORE_ENABLE_HDF5=ON to enable HDF5 support.");
    return nullptr;
#endif
  } else if (protocol == "globus") {
#ifdef CAE_ENABLE_GLOBUS
    HLOG(kDebug,
         "AssimilatorFactory: Creating GlobusFileAssimilator for 'globus' "
         "protocol");
    // For globus protocol, return a GlobusFileAssimilator
    return std::make_unique<GlobusFileAssimilator>(cte_client_);
#else
    // Globus support not compiled in
    HLOG(kError,
         "AssimilatorFactory: Globus protocol requested but Globus support not "
         "compiled in. "
         "Rebuild with -DCAE_ENABLE_GLOBUS=ON to enable Globus support.");
    return nullptr;
#endif
  } else if (protocol == "s3") {
#ifdef CAE_ENABLE_S3
    HLOG(kDebug,
         "AssimilatorFactory: Creating S3FileAssimilator for 's3' protocol");
    // For s3 protocol, return an S3FileAssimilator wired to the shared
    // keep-alive connection pool (may be null -> it connects per object).
    return std::make_unique<S3FileAssimilator>(cte_client_, s3_pool_);
#else
    // S3 support not compiled in
    HLOG(kError,
         "AssimilatorFactory: S3 protocol requested but S3 support not compiled "
         "in. "
         "Rebuild with -DCAE_ENABLE_S3=ON to enable S3 support.");
    return nullptr;
#endif
  } else if (protocol == "gs" || protocol == "gcs") {
#ifdef CAE_ENABLE_GCS
    HLOG(kDebug,
         "AssimilatorFactory: Creating GcsFileAssimilator for 'gs'/'gcs' "
         "protocol");
    // For gs/gcs protocol, return a GcsFileAssimilator
    return std::make_unique<GcsFileAssimilator>(cte_client_);
#else
    // GCS support not compiled in
    HLOG(kError,
         "AssimilatorFactory: GCS protocol requested but GCS support not "
         "compiled in. "
         "Rebuild with -DCAE_ENABLE_GCS=ON to enable GCS support.");
    return nullptr;
#endif
  }

  // Unsupported protocol
  HLOG(kError, "AssimilatorFactory: Unsupported protocol '{}'", protocol);
  return nullptr;
}

std::string AssimilatorFactory::GetUrlProtocol(const std::string& url) {
  // Standard URI format (e.g., "globus://") or custom format (e.g.,
  // "file::"), whichever separator comes first: "dataverse::https://host/pid"
  // is the dataverse protocol wrapping a URL, not protocol "dataverse::https".
  const size_t pos_standard = url.find("://");
  const size_t pos_custom = url.find("::");
  if (pos_custom != std::string::npos &&
      (pos_standard == std::string::npos || pos_custom < pos_standard)) {
    return url.substr(0, pos_custom);
  }
  if (pos_standard != std::string::npos) {
    return url.substr(0, pos_standard);
  }

  return "";
}

}  // namespace clio::cae::core
