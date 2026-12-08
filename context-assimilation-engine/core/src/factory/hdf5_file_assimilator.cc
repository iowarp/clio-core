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

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/ipc_manager.h>
#ifndef _WIN32
#include <fnmatch.h>
#endif
#include <clio_cae/core/constants.h>  // For kCaePoolId
#include <clio_cae/core/core_client.h>
#include <clio_cae/core/core_tasks.h>
#include <clio_cae/core/factory/hdf5_file_assimilator.h>

#include "adapter/hdf5_vol/clio_vol_layout.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <vector>

// Include clio_cte headers after closing any clio_cae namespace to avoid Method
// namespace collision
#include <clio_cte/core/core_client.h>
#include <clio_cte/core/core_tasks.h>

namespace clio::cae::core {

Hdf5FileAssimilator::Hdf5FileAssimilator(
    std::shared_ptr<clio::cte::core::Client> cte_client)
    : cte_client_(cte_client) {}


// ---------------------------------------------------------------------------
// CAE telemetry
//
// Set CLIO_CAE_TELEMETRY=<path> to append one JSON object per assimilation to
// that file. Each record carries the phase timings needed to locate a
// bottleneck (open / discover / filter / assimilate) and enough of the request
// to replay it (src, dst, include/exclude patterns).
//
// Off by default: with the variable unset this writes nothing and costs one
// getenv per transfer.
// ---------------------------------------------------------------------------
namespace {

double CaeNowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::string CaeJsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') { out += "\\n"; }
    else if (c == '\t') { out += "\\t"; }
    else if (c == '\r') { out += "\\r"; }
    else if (static_cast<unsigned char>(c) < 0x20) {
      char u[8];
      std::snprintf(u, sizeof u, "\\u%04x", static_cast<unsigned>(c));
      out += u;
    }
    else { out += c; }
  }
  return out;
}

std::string CaeJsonArray(const std::vector<std::string>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) out += ",";
    out += "\"" + CaeJsonEscape(v[i]) + "\"";
  }
  return out + "]";
}

/** Append one telemetry record. Silently does nothing unless
 *  CLIO_CAE_TELEMETRY names a writable path. */
void CaeEmitTelemetry(const std::string& src, const std::string& dst,
                      const std::vector<std::string>& include_patterns,
                      const std::vector<std::string>& exclude_patterns,
                      size_t discovered, size_t filtered, int errors,
                      const char* mode, size_t num_nodes,
                      double t_open_ms, double t_discover_ms,
                      double t_filter_ms, double t_assimilate_ms,
                      int error_code) {
  const char* path = std::getenv("CLIO_CAE_TELEMETRY");
  if (path == nullptr || *path == '\0') {
    return;
  }
  std::ofstream f(path, std::ios::app);
  if (!f.is_open()) {
    return;
  }
  const double total = t_open_ms + t_discover_ms + t_filter_ms + t_assimilate_ms;
  f << "{"
    << "\"wall_ms\":" << CaeNowMs()
    << ",\"src\":\"" << CaeJsonEscape(src) << "\""
    << ",\"dst\":\"" << CaeJsonEscape(dst) << "\""
    << ",\"include_patterns\":" << CaeJsonArray(include_patterns)
    << ",\"exclude_patterns\":" << CaeJsonArray(exclude_patterns)
    << ",\"datasets_discovered\":" << discovered
    << ",\"datasets_filtered\":" << filtered
    << ",\"dataset_errors\":" << errors
    << ",\"mode\":\"" << mode << "\""
    << ",\"num_nodes\":" << num_nodes
    << ",\"open_ms\":" << t_open_ms
    << ",\"discover_ms\":" << t_discover_ms
    << ",\"filter_ms\":" << t_filter_ms
    << ",\"assimilate_ms\":" << t_assimilate_ms
    << ",\"total_ms\":" << total
    << ",\"error_code\":" << error_code
    << "}\n";
}

/** One attribute value as JSON: numbers (%.17g; non-finite as strings),
 *  strings, or a flat list of them for an array attribute; null for types
 *  this does not convert. */
std::string Hdf5AttrValueJson(hid_t attr) {
  hid_t ftype = H5Aget_type(attr);
  hid_t space = H5Aget_space(attr);
  const hssize_t n = space >= 0 ? H5Sget_simple_extent_npoints(space) : -1;
  const bool scalar = space >= 0 && H5Sget_simple_extent_ndims(space) == 0;
  const H5T_class_t cls = ftype >= 0 ? H5Tget_class(ftype) : H5T_NO_CLASS;
  std::vector<std::string> vals;
  bool ok = n >= 0 && n <= (1 << 20);
  auto num = [](double v) {
    if (!std::isfinite(v)) return std::string(std::isnan(v) ? "\"NaN\"" : (v > 0 ? "\"Infinity\"" : "\"-Infinity\""));
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", v);
    return std::string(b);
  };
  if (ok && cls == H5T_FLOAT) {
    std::vector<double> v(static_cast<size_t>(n));
    ok = n == 0 || H5Aread(attr, H5T_NATIVE_DOUBLE, v.data()) >= 0;
    for (double x : v) vals.push_back(num(x));
  } else if (ok && cls == H5T_INTEGER) {
    const bool sign = H5Tget_sign(ftype) != H5T_SGN_NONE;
    std::vector<int64_t> v(static_cast<size_t>(n));
    ok = n == 0 || H5Aread(attr, sign ? H5T_NATIVE_INT64 : H5T_NATIVE_UINT64,
                           v.data()) >= 0;
    for (int64_t x : v)
      vals.push_back(sign ? std::to_string(x)
                          : std::to_string(static_cast<uint64_t>(x)));
  } else if (ok && cls == H5T_ENUM) {
    // An enum (h5py stores numpy bools as one: FALSE=0, TRUE=1) is written
    // as its member name; h5py's bool enum as JSON true/false.
    const size_t sz = H5Tget_size(ftype);
    std::vector<unsigned char> raw(static_cast<size_t>(n) * sz);
    hid_t mt = H5Tget_native_type(ftype, H5T_DIR_DEFAULT);
    ok = mt >= 0 && (n == 0 || H5Aread(attr, mt, raw.data()) >= 0);
    for (hssize_t i = 0; ok && i < n; ++i) {
      char name[256] = {0};
      if (H5Tenum_nameof(mt, raw.data() + i * sz, name, sizeof name) < 0) {
        vals.push_back("null");
      } else if (!std::strcmp(name, "TRUE") || !std::strcmp(name, "FALSE")) {
        vals.push_back(name[0] == 'T' ? "true" : "false");
      } else {
        vals.push_back("\"" + CaeJsonEscape(name) + "\"");
      }
    }
    if (mt >= 0) H5Tclose(mt);
  } else if (ok && cls == H5T_STRING) {
    // The memory type must carry the file type's character set: HDF5 has no
    // conversion between ASCII and UTF-8 strings (h5py writes str as UTF-8),
    // so an ASCII memory type fails every UTF-8 attribute.
    const H5T_cset_t cset = H5Tget_cset(ftype);
    if (H5Tis_variable_str(ftype) > 0) {
      std::vector<char*> v(static_cast<size_t>(n), nullptr);
      hid_t mt = H5Tcopy(H5T_C_S1);
      H5Tset_size(mt, H5T_VARIABLE);
      H5Tset_cset(mt, cset);
      ok = n == 0 || H5Aread(attr, mt, v.data()) >= 0;
      for (char* x : v) vals.push_back("\"" + CaeJsonEscape(x ? x : "") + "\"");
      if (ok && n > 0) H5Dvlen_reclaim(mt, space, H5P_DEFAULT, v.data());
      H5Tclose(mt);
    } else {
      const size_t len = H5Tget_size(ftype);
      std::vector<char> buf(static_cast<size_t>(n) * len + 1, '\0');
      hid_t mt = H5Tcopy(H5T_C_S1);
      H5Tset_size(mt, len);
      H5Tset_cset(mt, cset);
      ok = n == 0 || H5Aread(attr, mt, buf.data()) >= 0;
      H5Tclose(mt);
      for (hssize_t i = 0; i < n; ++i) {
        std::string x(buf.data() + i * len, len);
        x.resize(std::strlen(x.c_str()));  // drop NUL padding
        vals.push_back("\"" + CaeJsonEscape(x) + "\"");
      }
    }
  } else {
    ok = false;
  }
  if (space >= 0) H5Sclose(space);
  if (ftype >= 0) H5Tclose(ftype);
  if (!ok) return "null";
  if (scalar && vals.size() == 1) return vals[0];
  std::string out = "[";
  for (size_t i = 0; i < vals.size(); ++i) out += (i ? "," : "") + vals[i];
  return out + "]";
}

/** The attributes of an object (group or dataset) as one JSON object, or ""
 *  when it has none. */
std::string Hdf5AttributesJson(hid_t obj) {
  struct Acc {
    std::string json;
  } acc;
  H5Aiterate2(
      obj, H5_INDEX_NAME, H5_ITER_INC, nullptr,
      [](hid_t loc, const char* name, const H5A_info_t*, void* op) -> herr_t {
        auto* a = static_cast<Acc*>(op);
        hid_t attr = H5Aopen(loc, name, H5P_DEFAULT);
        if (attr < 0) return 0;
        a->json += (a->json.empty() ? "{" : ",");
        a->json += "\"" + CaeJsonEscape(name) + "\":" + Hdf5AttrValueJson(attr);
        H5Aclose(attr);
        return 0;
      },
      &acc);
  return acc.json.empty() ? "" : acc.json + "}";
}

/** (path, attributes JSON) of every group below the root that has
 *  attributes; paths carry a leading slash like the dataset paths. A group
 *  that holds only attributes (h5py's metadata groups) has no dataset, so
 *  without this its attributes never reach the CTE. */
std::vector<std::pair<std::string, std::string>> Hdf5GroupAttributes(
    hid_t file_id) {
  std::vector<std::pair<std::string, std::string>> out;
  H5Lvisit(
      file_id, H5_INDEX_NAME, H5_ITER_NATIVE,
      [](hid_t loc, const char* name, const H5L_info_t*, void* op) -> herr_t {
        H5O_info_t info;
#if H5_VERSION_GE(1, 12, 0)
        if (H5Oget_info_by_name(loc, name, &info, H5O_INFO_BASIC,
                                H5P_DEFAULT) < 0)
#else
        if (H5Oget_info_by_name(loc, name, &info, H5P_DEFAULT) < 0)
#endif
          return 0;
        if (info.type != H5O_TYPE_GROUP) return 0;
        hid_t g = H5Gopen2(loc, name, H5P_DEFAULT);
        if (g < 0) return 0;
        std::string json = Hdf5AttributesJson(g);
        H5Gclose(g);
        if (!json.empty()) {
          static_cast<std::vector<std::pair<std::string, std::string>>*>(op)
              ->emplace_back("/" + std::string(name), std::move(json));
        }
        return 0;
      },
      &out);
  return out;
}

}  // namespace

clio::run::TaskResume Hdf5FileAssimilator::Schedule(const AssimilationCtx& ctx,
                                              int& error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  // Telemetry phase timers (see CaeEmitTelemetry above; inert unless
  // CLIO_CAE_TELEMETRY is set).
  double t_phase0 = CaeNowMs();
  double t_open_ms = 0, t_discover_ms = 0, t_filter_ms = 0, t_assimilate_ms = 0;
  size_t tele_discovered = 0, tele_filtered = 0;
  const char* tele_mode = "single";
  size_t tele_nodes = 1;
  HLOG(kDebug, "Hdf5FileAssimilator::Schedule() - ENTRY");
  HLOG(kDebug, "  ctx.src: '{}'", ctx.src);
  HLOG(kDebug, "  ctx.dst: '{}'", ctx.dst);
  HLOG(kDebug, "  ctx.format: '{}'", ctx.format);

  // Validate destination protocol
  std::string dst_protocol = GetUrlProtocol(ctx.dst);
  HLOG(kDebug, "Hdf5FileAssimilator: Extracted destination protocol: '{}'",
       dst_protocol);
  if (dst_protocol != "iowarp") {
    HLOG(kError,
         "Hdf5FileAssimilator: Destination protocol must be 'iowarp', got '{}'",
         dst_protocol);
    error_code = -1;
    CLIO_CO_RETURN;
  }

  // format: hdf5_vol stages the file in the HDF5 VOL connector's own cache
  // layout instead of one tag per dataset, so an application reading the file
  // through that connector is served from the tier on its first read.
  if (ctx.format == "hdf5_vol") {
    int vol_rc = 0;
    CLIO_CO_AWAIT(StageForVol(ctx, vol_rc));
    error_code = vol_rc;
    CLIO_CO_RETURN;
  }

  // Extract tag prefix from destination URL (remove iowarp:: prefix)
  std::string tag_prefix = GetUrlPath(ctx.dst);
  HLOG(kDebug, "Hdf5FileAssimilator: Extracted tag prefix: '{}'", tag_prefix);
  if (tag_prefix.empty()) {
    HLOG(kError,
         "Hdf5FileAssimilator: Invalid destination URL, no tag name found");
    error_code = -2;
    CLIO_CO_RETURN;
  }

  // Extract source file path
  std::string src_path = GetUrlPath(ctx.src);
  HLOG(kDebug, "Hdf5FileAssimilator: Extracted source file path: '{}'",
       src_path);
  if (src_path.empty()) {
    HLOG(kError, "Hdf5FileAssimilator: Invalid source URL, no file path found");
    error_code = -3;
    CLIO_CO_RETURN;
  }

  // Open HDF5 file
  HLOG(kDebug, "Hdf5FileAssimilator: Opening HDF5 file...");
  hid_t file_id = OpenHdf5File(src_path);
  if (file_id < 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to open HDF5 file '{}'",
         src_path);
    error_code = -4;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug,
       "Hdf5FileAssimilator: HDF5 file opened successfully (file_id: {})",
       file_id);
  t_open_ms = CaeNowMs() - t_phase0;
  t_phase0 = CaeNowMs();

  // Discover all datasets in the file
  HLOG(kDebug, "Hdf5FileAssimilator: Discovering datasets...");
  std::vector<std::string> dataset_paths;
  int discover_result = DiscoverDatasets(file_id, dataset_paths);
  if (discover_result != 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to discover datasets in '{}'",
         src_path);
    CloseHdf5File(file_id);
    error_code = -5;
    CLIO_CO_RETURN;
  }

  t_discover_ms = CaeNowMs() - t_phase0;
  t_phase0 = CaeNowMs();
  tele_discovered = dataset_paths.size();
  HLOG(kInfo, "Hdf5FileAssimilator: Discovered {} dataset(s) in '{}' ({:.1f} ms)",
       dataset_paths.size(), src_path, t_discover_ms);

  // Apply dataset filtering if patterns are specified
  std::vector<std::string> filtered_paths;
  if (!ctx.include_patterns.empty() || !ctx.exclude_patterns.empty()) {
    HLOG(kDebug, "Hdf5FileAssimilator: Applying dataset filters...");
    HLOG(kDebug, "  Include patterns: {}", ctx.include_patterns.size());
    for (const auto& pattern : ctx.include_patterns) {
      HLOG(kDebug, "    - '{}'", pattern);
    }
    HLOG(kDebug, "  Exclude patterns: {}", ctx.exclude_patterns.size());
    for (const auto& pattern : ctx.exclude_patterns) {
      HLOG(kDebug, "    - '{}'", pattern);
    }

    HLOG(kDebug,
         "Hdf5FileAssimilator: Checking {} discovered datasets against filters",
         dataset_paths.size());
    // Print first 5 dataset paths for debugging
    for (size_t i = 0; i < std::min(size_t(5), dataset_paths.size()); ++i) {
      HLOG(kDebug, "  Sample dataset {}: '{}'", i + 1, dataset_paths[i]);
    }

    for (const auto& dataset_path : dataset_paths) {
      if (MatchesFilter(dataset_path, ctx.include_patterns,
                        ctx.exclude_patterns)) {
        filtered_paths.push_back(dataset_path);
      }
    }
    HLOG(kInfo, "Hdf5FileAssimilator: Filtered to {} dataset(s) (from {})",
         filtered_paths.size(), dataset_paths.size());
    if (filtered_paths.empty() && !ctx.include_patterns.empty()) {
      // The caller asked for specific datasets and got none. Returning success
      // here is what made a mistyped pattern indistinguishable from a working
      // ingest: the transfer still counts as "scheduled", so the client prints
      // "ParseOmni completed successfully! Tasks scheduled: 1" over an empty
      // run. Treat it as an error (-9) so it reaches the exit status.
      HLOG(kError,
           "Hdf5FileAssimilator: NO datasets matched the {} include pattern(s) "
           "out of {} discovered -- nothing would be assimilated. Check pattern "
           "syntax against the discovered dataset paths (CTP_LOG_LEVEL=debug "
           "lists them); note '*' DOES cross '/' here (fnmatch flags=0).",
           ctx.include_patterns.size(), dataset_paths.size());
      CaeEmitTelemetry(src_path, ctx.dst, ctx.include_patterns,
                       ctx.exclude_patterns, dataset_paths.size(), 0, 0,
                       "single", 1, t_open_ms, t_discover_ms,
                       CaeNowMs() - t_phase0, 0.0, -9);
      CloseHdf5File(file_id);
      error_code = -9;
      CLIO_CO_RETURN;
    }
  } else {
    HLOG(kDebug,
         "Hdf5FileAssimilator: No dataset filters specified, processing all "
         "datasets");
    filtered_paths = dataset_paths;
  }

  t_filter_ms = CaeNowMs() - t_phase0;
  t_phase0 = CaeNowMs();
  tele_filtered = filtered_paths.size();

  // Get distributed processing info from CTE/IPC manager
  size_t num_nodes = 1;
  auto* ipc_manager = CLIO_IPC;
  std::vector<clio::run::Host> all_hosts;
  if (ipc_manager) {
    all_hosts = ipc_manager->GetAllHosts();
    num_nodes = all_hosts.size();
    if (num_nodes > 1) {
      HLOG(kDebug,
           "Hdf5FileAssimilator: CTE distributed mode - {} nodes available",
           num_nodes);
    } else {
      HLOG(kDebug, "Hdf5FileAssimilator: Single node mode");
    }
  }

  // The root group's attributes go to the file's own tag (tag_prefix).
  const std::string root_attrs = Hdf5AttributesJson(file_id);
  // Other groups' attributes go to "<tag_prefix>/<group path>", the prefix of
  // their datasets' tags, when the group passes the dataset filter or holds a
  // selected dataset.
  std::vector<std::pair<std::string, std::string>> group_attrs;
  for (auto& ga : Hdf5GroupAttributes(file_id)) {
    bool keep = MatchesFilter(ga.first, ctx.include_patterns,
                              ctx.exclude_patterns);
    for (size_t i = 0; !keep && i < filtered_paths.size(); ++i) {
      keep = filtered_paths[i].compare(0, ga.first.size() + 1,
                                       ga.first + "/") == 0;
    }
    if (keep) group_attrs.push_back(std::move(ga));
  }

  // Close file before distributing tasks (each task will open it independently)
  HLOG(kDebug,
       "Hdf5FileAssimilator: Closing HDF5 file before distributed "
       "processing...");
  CloseHdf5File(file_id);
  if (!root_attrs.empty()) {
    auto rtag = cte_client_->AsyncGetOrCreateTag(tag_prefix);
    CLIO_CO_AWAIT(rtag);
    const clio::cte::core::TagId rtag_id = rtag->tag_id_;
    int rput_rc = -1;
    if (!rtag_id.IsNull()) {
      auto rbuf = CLIO_IPC->AllocateBuffer(root_attrs.size());
      std::memcpy(rbuf.ptr_, root_attrs.data(), root_attrs.size());
      auto rput = cte_client_->AsyncPutBlob(
          rtag_id, "attributes", 0, root_attrs.size(),
          rbuf.shm_.template Cast<void>(), 1.0f, clio::cte::core::Context(),
          0);
      CLIO_CO_AWAIT(rput);
      rput_rc = static_cast<int>(rput->return_code_);
    }
    if (rput_rc != 0) {
      HLOG(kError,
           "Hdf5FileAssimilator: Failed to store the root attributes of '{}' "
           "under '{}' ({})",
           src_path, tag_prefix, rput_rc);
      error_code = -7;
      CLIO_CO_RETURN;
    }
  }
  for (const auto& ga : group_attrs) {
    const std::string gtag_name = tag_prefix + ga.first;
    auto gtag = cte_client_->AsyncGetOrCreateTag(gtag_name);
    CLIO_CO_AWAIT(gtag);
    const clio::cte::core::TagId gtag_id = gtag->tag_id_;
    int gput_rc = -1;
    if (!gtag_id.IsNull()) {
      auto gbuf = CLIO_IPC->AllocateBuffer(ga.second.size());
      std::memcpy(gbuf.ptr_, ga.second.data(), ga.second.size());
      auto gput = cte_client_->AsyncPutBlob(
          gtag_id, "attributes", 0, ga.second.size(),
          gbuf.shm_.template Cast<void>(), 1.0f, clio::cte::core::Context(),
          0);
      CLIO_CO_AWAIT(gput);
      gput_rc = static_cast<int>(gput->return_code_);
      CLIO_IPC->FreeBuffer(gput->blob_data_.template Cast<char>());
    }
    if (gput_rc != 0) {
      HLOG(kError,
           "Hdf5FileAssimilator: Failed to store the attributes of group '{}' "
           "of '{}' under '{}' ({})",
           ga.first, src_path, gtag_name, gput_rc);
      error_code = -7;
      CLIO_CO_RETURN;
    }
  }

  // Distribute datasets across nodes using CTE task routing
  int total_errors = 0;
  if (num_nodes > 1 && !all_hosts.empty()) {
    // Distributed mode: create per-dataset tasks routed to specific nodes
    HLOG(kDebug,
         "Hdf5FileAssimilator: Creating {} distributed tasks across {} nodes",
         filtered_paths.size(), num_nodes);

    // Create a local CAE client with the correct pool_id for distributed tasks
    // Do NOT use CLIO_CAE_CLIENT global singleton as it may not be properly initialized
    // with the correct pool_id from the runtime's compose configuration
    tele_mode = "distributed";
    tele_nodes = num_nodes;
    clio::cae::core::Client cae_client(kCaePoolId);
    HLOG(kInfo, "Hdf5FileAssimilator: Created CAE client with pool_id {} for distributed tasks",
          kCaePoolId);

    // Create futures for all dataset tasks
    std::vector<clio::run::Future<ProcessHdf5DatasetTask>> futures;
    futures.reserve(filtered_paths.size());

    for (size_t i = 0; i < filtered_paths.size(); ++i) {
      const auto& dataset_path = filtered_paths[i];
      // Round-robin distribution to nodes using direct hash
      clio::run::u32 target_node = static_cast<clio::run::u32>(i % num_nodes);
      auto pool_query = clio::run::PoolQuery::DirectHash(target_node);

      HLOG(kDebug, "Hdf5FileAssimilator: Routing dataset {}/{} '{}' to node {}",
           i + 1, filtered_paths.size(), dataset_path, target_node);

      HLOG(kInfo, "Hdf5FileAssimilator: Calling AsyncProcessHdf5Dataset for pool_id={}",
            kCaePoolId);

      auto future = cae_client.AsyncProcessHdf5Dataset(
          pool_query, src_path, dataset_path, tag_prefix);

      HLOG(kInfo, "Hdf5FileAssimilator: AsyncProcessHdf5Dataset returned, task_ptr IsNull={}",
            future.GetTaskPtr().IsNull());

      futures.push_back(std::move(future));
    }

    // Wait for all tasks to complete using co_await (not blocking Wait!)
    // Using co_await allows the coroutine to yield, letting other tasks run
    HLOG(kDebug,
         "Hdf5FileAssimilator: Waiting for {} distributed tasks to complete...",
         futures.size());
    for (size_t i = 0; i < futures.size(); ++i) {
      CLIO_CO_AWAIT(futures[i]);  // Yield coroutine, allow other tasks to run
      if (futures[i]->result_code_ != 0) {
        HLOG(kError, "Hdf5FileAssimilator: Dataset {} failed (error: {})",
             filtered_paths[i], futures[i]->result_code_);
        total_errors++;
      } else {
        HLOG(kDebug, "Hdf5FileAssimilator: Dataset {} completed successfully",
             filtered_paths[i]);
      }
    }
  } else {
    // Single node mode: process locally
    // Re-open the file for local processing
    file_id = OpenHdf5File(src_path);
    if (file_id < 0) {
      HLOG(kError,
           "Hdf5FileAssimilator: Failed to re-open HDF5 file for local "
           "processing");
      error_code = -8;
      CLIO_CO_RETURN;
    }

    for (size_t i = 0; i < filtered_paths.size(); ++i) {
      const auto& dataset_path = filtered_paths[i];
      HLOG(kDebug, "Hdf5FileAssimilator: Processing dataset {}/{}: '{}'", i + 1,
           filtered_paths.size(), dataset_path);
      int result = 0;
      CLIO_CO_AWAIT(ProcessDataset(file_id, dataset_path, tag_prefix, result));
      if (result != 0) {
        HLOG(kError,
             "Hdf5FileAssimilator: Failed to process dataset '{}' (error code: "
             "{})",
             dataset_path, result);
        total_errors++;
      } else {
        HLOG(kDebug, "Hdf5FileAssimilator: Successfully processed dataset '{}'",
             dataset_path);
      }
    }

    HLOG(kDebug, "Hdf5FileAssimilator: Closing HDF5 file...");
    CloseHdf5File(file_id);
  }

  HLOG(kDebug, "Hdf5FileAssimilator: HDF5 file closed");

  t_assimilate_ms = CaeNowMs() - t_phase0;

  if (total_errors > 0) {
    HLOG(kError,
         "Hdf5FileAssimilator: Completed with {} error(s) out of {} dataset(s)",
         total_errors, filtered_paths.size());
    CaeEmitTelemetry(src_path, ctx.dst, ctx.include_patterns,
                     ctx.exclude_patterns, tele_discovered, tele_filtered,
                     total_errors, tele_mode, tele_nodes, t_open_ms,
                     t_discover_ms, t_filter_ms, t_assimilate_ms, -6);
    error_code = -6;
    CLIO_CO_RETURN;
  }

  HLOG(
      kDebug,
      "Hdf5FileAssimilator: Successfully processed all {} dataset(s) from '{}'",
      filtered_paths.size(), src_path);
  HLOG(kInfo,
       "Hdf5FileAssimilator: assimilated {} dataset(s) "
       "[open {:.1f} ms, discover {:.1f} ms, filter {:.1f} ms, "
       "assimilate {:.1f} ms]",
       filtered_paths.size(), t_open_ms, t_discover_ms, t_filter_ms,
       t_assimilate_ms);
  CaeEmitTelemetry(src_path, ctx.dst, ctx.include_patterns,
                   ctx.exclude_patterns, tele_discovered, tele_filtered, 0,
                   tele_mode, tele_nodes, t_open_ms, t_discover_ms,
                   t_filter_ms, t_assimilate_ms, 0);
  HLOG(kDebug, "Hdf5FileAssimilator::Schedule() - EXIT (success)");

  error_code = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

clio::run::TaskResume Hdf5FileAssimilator::StageForVol(
    const AssimilationCtx& ctx, int& error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  namespace layout = clio::adapter::vol_layout;
  namespace fstamp = clio::adapter::stamp;

  // The connector derives the tag from the file, so a destination path here
  // would name a tag nothing reads. Refuse it rather than ignore it.
  if (!GetUrlPath(ctx.dst).empty()) {
    HLOG(kError,
         "Hdf5FileAssimilator: format hdf5_vol stages into the VOL "
         "connector's tag for the source file; dst must be 'iowarp::' with no "
         "tag name, got '{}'",
         ctx.dst);
    error_code = -2;
    CLIO_CO_RETURN;
  }
  const std::string src_path = GetUrlPath(ctx.src);
  if (src_path.empty()) {
    HLOG(kError, "Hdf5FileAssimilator: Invalid source URL, no file path found");
    error_code = -3;
    CLIO_CO_RETURN;
  }
  const std::string path = layout::CanonicalPath(src_path);
  // The chunk size of the runtime's environment. A reader configured with a
  // different one misses on the stamp instead of misreading the blobs.
  const size_t chunk_size = layout::ChunkSizeFromEnv();

  // The stamp vouches for the file as it is now, so the file must be quiet
  // now: an mtime younger than the timestamp granule cannot rule out a write
  // landing right after it. Waiting out one granule is cheap here.
  if (!fstamp::SettleForStamp(path.c_str(), 2 * fstamp::GranularityNs())) {
    HLOG(kError,
         "Hdf5FileAssimilator: cannot stamp '{}' for the VOL cache (missing, "
         "or still being modified)",
         path);
    error_code = -11;
    CLIO_CO_RETURN;
  }
  const std::string stamp_before = layout::Stamp(path.c_str(), chunk_size);

  // Native VOL explicitly: the runtime may have inherited
  // HDF5_VOL_CONNECTOR=clio, and this read must come from the file itself.
  hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
  H5Pset_vol(fapl, H5VL_NATIVE, nullptr);
  hid_t file_id = H5Fopen(path.c_str(), H5F_ACC_RDONLY, fapl);
  H5Pclose(fapl);
  if (file_id < 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to open HDF5 file '{}'", path);
    error_code = -4;
    CLIO_CO_RETURN;
  }
  std::vector<std::string> dataset_paths;
  if (DiscoverDatasets(file_id, dataset_paths) != 0) {
    H5Fclose(file_id);
    error_code = -5;
    CLIO_CO_RETURN;
  }

  // Start from an empty tag: blobs left from an older version of the file,
  // or from datasets the filters now exclude, must not survive under a fresh
  // stamp.
  const std::string tag_name = layout::TagName(path);
  auto del_task = cte_client_->AsyncDelTag(tag_name);
  CLIO_CO_AWAIT(del_task);
  auto tag_task = cte_client_->AsyncGetOrCreateTag(tag_name);
  CLIO_CO_AWAIT(tag_task);
  const clio::cte::core::TagId tag_id = tag_task->tag_id_;
  if (tag_id.IsNull()) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to get or create tag '{}'",
         tag_name);
    H5Fclose(file_id);
    error_code = -5;
    CLIO_CO_RETURN;
  }

  static constexpr size_t kMaxParallelTasks = 32;
  size_t staged = 0, skipped = 0, staged_bytes = 0;
  bool put_failed = false;
  for (size_t d = 0; d < dataset_paths.size() && !put_failed; ++d) {
    const std::string& ds_path = dataset_paths[d];
    if (!MatchesFilter(ds_path, ctx.include_patterns, ctx.exclude_patterns)) {
      continue;
    }
    hid_t dset = H5Dopen2(file_id, ds_path.c_str(), H5P_DEFAULT);
    if (dset < 0) {
      ++skipped;
      continue;
    }
    // Only what the connector caches in the native representation of the
    // stored type: atomic, fixed-size types whose native form is the stored
    // size. Anything else the connector stages itself on a whole read.
    hid_t ftype = H5Dget_type(dset);
    hid_t ntype = H5I_INVALID_HID;
    bool stageable = false;
    switch (ftype >= 0 ? H5Tget_class(ftype) : H5T_NO_CLASS) {
      case H5T_INTEGER:
      case H5T_FLOAT:
      case H5T_ENUM:
      case H5T_BITFIELD:
      case H5T_STRING:
        if (H5Tis_variable_str(ftype) > 0) break;
        ntype = H5Tget_native_type(ftype, H5T_DIR_DEFAULT);
        stageable = ntype >= 0 && H5Tget_size(ntype) == H5Tget_size(ftype);
        break;
      default:
        break;
    }
    hid_t space = H5Dget_space(dset);
    const hssize_t nelem = space >= 0 ? H5Sget_simple_extent_npoints(space) : 0;
    if (space >= 0) H5Sclose(space);
    const size_t total =
        stageable && nelem > 0 ? static_cast<size_t>(nelem) * H5Tget_size(ntype)
                               : 0;
    char* image = total > 0 ? static_cast<char*>(malloc(total)) : nullptr;
    const bool read_ok =
        image && H5Dread(dset, ntype, H5S_ALL, H5S_ALL, H5P_DEFAULT, image) >= 0;
    if (ntype >= 0) H5Tclose(ntype);
    if (ftype >= 0) H5Tclose(ftype);
    H5Dclose(dset);
    if (!read_ok) {
      free(image);
      ++skipped;
      continue;
    }

    // Same blobs the connector's whole-read staging writes: chunk_i holds
    // bytes [i*chunk, (i+1)*chunk) of the image at blob offset 0.
    const size_t num_chunks = (total + chunk_size - 1) / chunk_size;
    std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> active;
    for (size_t i = 0; i < num_chunks || !active.empty();) {
      while (i < num_chunks && active.size() < kMaxParallelTasks) {
        const size_t off = i * chunk_size;
        const size_t len = std::min(chunk_size, total - off);
        auto buffer = CLIO_IPC->AllocateBuffer(len);
        std::memcpy(buffer.ptr_, image + off, len);
        active.push_back(cte_client_->AsyncPutBlob(
            tag_id, layout::ChunkBlobName(ds_path, i), 0, len,
            buffer.shm_.template Cast<void>(), -1.0f,
            clio::cte::core::Context(), clio::cte::core::kCtePutDroppable));
        ++i;
      }
      auto& first = active.front();
      CLIO_CO_AWAIT(first);
      if (first->return_code_ != 0) {
        HLOG(kError,
             "Hdf5FileAssimilator: PutBlob for '{}' failed with code {}",
             ds_path, first->return_code_);
        put_failed = true;
      }
      CLIO_IPC->FreeBuffer(first->blob_data_.template Cast<char>());
      active.erase(active.begin());
    }
    free(image);
    ++staged;
    staged_bytes += total;
  }
  H5Fclose(file_id);

  // A partial image must not be vouched for, and neither may a file that
  // changed while it was being read.
  const std::string stamp_after = layout::Stamp(path.c_str(), chunk_size);
  if (put_failed || stamp_after != stamp_before) {
    HLOG(kError,
         "Hdf5FileAssimilator: {} while staging '{}' for the VOL cache; "
         "dropping the partial image",
         put_failed ? "a put failed" : "the file changed", path);
    auto drop = cte_client_->AsyncDelTag(tag_name);
    CLIO_CO_AWAIT(drop);
    error_code = put_failed ? -9 : -12;
    CLIO_CO_RETURN;
  }

  auto stamp_buf = CLIO_IPC->AllocateBuffer(stamp_after.size());
  std::memcpy(stamp_buf.ptr_, stamp_after.data(), stamp_after.size());
  auto stamp_task = cte_client_->AsyncPutBlob(
      tag_id, layout::kStampBlobName, 0, stamp_after.size(),
      stamp_buf.shm_.template Cast<void>(), -1.0f, clio::cte::core::Context(),
      clio::cte::core::kCtePutDroppable);
  CLIO_CO_AWAIT(stamp_task);
  CLIO_IPC->FreeBuffer(stamp_task->blob_data_.template Cast<char>());
  if (stamp_task->return_code_ != 0) {
    HLOG(kError,
         "Hdf5FileAssimilator: coherence stamp for '{}' failed to store "
         "(code {}); the VOL connector will not trust the image",
         path, stamp_task->return_code_);
    error_code = -10;
    CLIO_CO_RETURN;
  }

  HLOG(kInfo,
       "Hdf5FileAssimilator: staged {} dataset(s), {} bytes of '{}' for the "
       "HDF5 VOL connector (tag '{}', chunk {} B); {} left to the connector",
       staged, staged_bytes, path, tag_name, chunk_size, skipped);
  error_code = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

hid_t Hdf5FileAssimilator::OpenHdf5File(const std::string& file_path) {
  HLOG(kDebug, "OpenHdf5File: Checking if file exists: '{}'", file_path);
  // Check if file exists (std::filesystem: portable across POSIX and Windows)
  std::error_code ec;
  const auto file_size = std::filesystem::file_size(file_path, ec);
  if (ec) {
    HLOG(kError, "Hdf5FileAssimilator: File does not exist: '{}'", file_path);
    return -1;
  }
  HLOG(kDebug, "OpenHdf5File: File exists, size: {} bytes", file_size);

  // Open HDF5 file for reading (serial, read-only)
  HLOG(kDebug, "OpenHdf5File: Calling H5Fopen...");
  hid_t file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file_id < 0) {
    HLOG(kError, "Hdf5FileAssimilator: H5Fopen failed for file '{}'",
         file_path);
    return -1;
  }
  HLOG(kDebug, "OpenHdf5File: H5Fopen succeeded, file_id: {}", file_id);

  return file_id;
}

void Hdf5FileAssimilator::CloseHdf5File(hid_t file_id) {
  HLOG(kDebug, "CloseHdf5File: Closing file_id: {}", file_id);
  if (file_id >= 0) {
    H5Fclose(file_id);
    HLOG(kDebug, "CloseHdf5File: H5Fclose completed");
  }
}

herr_t Hdf5FileAssimilator::VisitCallback(hid_t loc_id, const char* name,
                                          const H5L_info_t* info,
                                          void* operator_data) {
  // Cast operator data to vector of dataset paths
  auto* dataset_paths = static_cast<std::vector<std::string>*>(operator_data);

  // Check if this is a dataset
  H5O_info_t obj_info;
  // Handle HDF5 API version differences for H5Oget_info_by_name
#if H5_VERSION_GE(1, 12, 0)
  // HDF5 1.12+ API: includes fields parameter for selective info retrieval
  herr_t status =
      H5Oget_info_by_name(loc_id, name, &obj_info, H5O_INFO_BASIC, H5P_DEFAULT);
#else
  // HDF5 1.10 API: no fields parameter
  herr_t status = H5Oget_info_by_name(loc_id, name, &obj_info, H5P_DEFAULT);
#endif
  if (status < 0) {
    return 0;  // Continue iteration even on error
  }

  // If it's a dataset, add it to the list with leading slash
  // (to match h5dump/h5ls output and user expectations)
  if (obj_info.type == H5O_TYPE_DATASET) {
    dataset_paths->push_back("/" + std::string(name));
  }

  return 0;  // Continue iteration
}

int Hdf5FileAssimilator::DiscoverDatasets(
    hid_t file_id, std::vector<std::string>& dataset_paths) {
  HLOG(kDebug, "DiscoverDatasets: Starting dataset discovery for file_id: {}",
       file_id);
  dataset_paths.clear();

  // Use H5Lvisit to visit all links in the file recursively (including nested
  // groups) H5Lvisit traverses the entire HDF5 hierarchy, unlike H5Literate
  // which only visits root level
  HLOG(kDebug, "DiscoverDatasets: Calling H5Lvisit...");
  herr_t status = H5Lvisit(file_id, H5_INDEX_NAME, H5_ITER_NATIVE,
                           VisitCallback, &dataset_paths);

  if (status < 0) {
    HLOG(kError, "Hdf5FileAssimilator: H5Literate failed");
    return -1;
  }
  HLOG(kDebug, "DiscoverDatasets: H5Literate completed, found {} datasets",
       dataset_paths.size());

  return 0;
}

clio::run::TaskResume Hdf5FileAssimilator::ProcessDataset(
    hid_t file_id, const std::string& dataset_path,
    const std::string& tag_prefix, int& error_code) {
#ifdef CLIO_ENABLE_BOOST_COROUTINES
  clio::run::shared_ptr<clio::run::Task> cur_task = clio::run::GetCurrentTask();
#endif
  CLIO_TASK_BODY_BEGIN
  HLOG(kDebug, "ProcessDataset: ENTRY - dataset: '{}', tag_prefix: '{}'",
       dataset_path, tag_prefix);

  // Open dataset
  HLOG(kDebug, "ProcessDataset: Opening dataset '{}'...", dataset_path);
  hid_t dataset_id = H5Dopen2(file_id, dataset_path.c_str(), H5P_DEFAULT);
  if (dataset_id < 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to open dataset '{}'",
         dataset_path);
    error_code = -1;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Dataset opened, dataset_id: {}", dataset_id);

  // Get dataspace and datatype
  HLOG(kDebug, "ProcessDataset: Getting dataspace...");
  hid_t dataspace_id = H5Dget_space(dataset_id);
  if (dataspace_id < 0) {
    HLOG(kError,
         "Hdf5FileAssimilator: Failed to get dataspace for dataset '{}'",
         dataset_path);
    H5Dclose(dataset_id);
    error_code = -2;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Got dataspace, dataspace_id: {}", dataspace_id);

  HLOG(kDebug, "ProcessDataset: Getting datatype...");
  hid_t datatype_id = H5Dget_type(dataset_id);
  if (datatype_id < 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to get datatype for dataset '{}'",
         dataset_path);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -3;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Got datatype, datatype_id: {}", datatype_id);

  // Get dimensions
  HLOG(kDebug, "ProcessDataset: Getting dimensions...");
  int rank = H5Sget_simple_extent_ndims(dataspace_id);
  if (rank < 0) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to get rank for dataset '{}'",
         dataset_path);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -4;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Rank: {}", rank);

  std::vector<hsize_t> dims(rank);
  H5Sget_simple_extent_dims(dataspace_id, dims.data(), nullptr);

  // Calculate total dataset size in bytes
  size_t type_size = H5Tget_size(datatype_id);
  size_t total_elements = 1;
  for (hsize_t dim : dims) {
    total_elements *= dim;
  }
  size_t total_bytes = total_elements * type_size;
  // A variable-length string dataset holds pointers in memory: copying the
  // H5Dread buffer stored heap addresses. Read the strings and keep their
  // bytes instead, each followed by a NUL.
  const bool vstring = H5Tget_class(datatype_id) == H5T_STRING &&
                       H5Tis_variable_str(datatype_id) > 0;
  std::string vstring_data;
  if (vstring) {
    std::vector<char*> v(total_elements, nullptr);
    hid_t mt = H5Tcopy(H5T_C_S1);
    H5Tset_size(mt, H5T_VARIABLE);
    H5Tset_cset(mt, H5Tget_cset(datatype_id));
    const bool rd = total_elements == 0 ||
                    H5Dread(dataset_id, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                            v.data()) >= 0;
    if (rd) {
      for (char* s : v) {
        if (s) vstring_data += s;
        vstring_data.push_back('\0');
      }
      if (total_elements > 0) {
        H5Dvlen_reclaim(mt, dataspace_id, H5P_DEFAULT, v.data());
      }
    }
    H5Tclose(mt);
    if (!rd) {
      HLOG(kError, "Hdf5FileAssimilator: H5Dread failed for strings '{}'",
           dataset_path);
      H5Tclose(datatype_id);
      H5Sclose(dataspace_id);
      H5Dclose(dataset_id);
      error_code = -8;
      CLIO_CO_RETURN;
    }
    total_bytes = vstring_data.size();
  }
  HLOG(kDebug,
       "ProcessDataset: Dataset info - rank: {}, total_elements: {}, "
       "type_size: {}, total_bytes: {}",
       rank, total_elements, type_size, total_bytes);

  // Create globally unique tag name: tag_prefix/dataset_path
  // Remove leading slash from dataset_path if present
  std::string dataset_path_clean = dataset_path;
  if (!dataset_path_clean.empty() && dataset_path_clean[0] == '/') {
    dataset_path_clean = dataset_path_clean.substr(1);
  }
  std::string tag_name = tag_prefix + "/" + dataset_path_clean;
  HLOG(kDebug, "ProcessDataset: Creating tag: '{}'", tag_name);

  // Get or create the tag in CTE
  HLOG(kDebug, "ProcessDataset: Calling GetOrCreateTag for '{}'...", tag_name);
  auto tag_task = cte_client_->AsyncGetOrCreateTag(tag_name);
  CLIO_CO_AWAIT(tag_task);
  clio::cte::core::TagId tag_id = tag_task->tag_id_;
  if (tag_id.IsNull()) {
    HLOG(kError, "Hdf5FileAssimilator: Failed to get or create tag '{}'",
         tag_name);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -5;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Tag created/retrieved, tag_id: {}", tag_id);

  // Create and store tensor description as "description" blob
  std::string description = FormatTensorDescription(datatype_id, dims);
  HLOG(kDebug, "ProcessDataset: Tensor description: '{}'", description);
  size_t desc_size = description.size();
  auto desc_buffer = CLIO_IPC->AllocateBuffer(desc_size);
  std::memcpy(desc_buffer.ptr_, description.c_str(), desc_size);

  HLOG(kDebug,
       "ProcessDataset: Submitting description blob (size: {} bytes)...",
       desc_size);
  auto desc_task =
      cte_client_->AsyncPutBlob(tag_id, "description", 0, desc_size,
                                desc_buffer.shm_.template Cast<void>(), 1.0f,
                                clio::cte::core::Context(), 0);
  HLOG(kDebug, "ProcessDataset: Waiting for description blob task...");
  CLIO_CO_AWAIT(desc_task);

  if (desc_task->return_code_ != 0) {
    HLOG(kError,
         "Hdf5FileAssimilator: Failed to store description for dataset '{}', "
         "return_code: {}",
         dataset_path, desc_task->return_code_);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -6;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Description blob stored successfully");

  HLOG(kDebug, "Hdf5FileAssimilator: Stored description for '{}': {}", tag_name,
       description);

  // The dataset's attributes, as JSON in an "attributes" blob.
  {
    const std::string attrs = Hdf5AttributesJson(dataset_id);
    if (!attrs.empty()) {
      auto abuf = CLIO_IPC->AllocateBuffer(attrs.size());
      std::memcpy(abuf.ptr_, attrs.data(), attrs.size());
      auto atask = cte_client_->AsyncPutBlob(
          tag_id, "attributes", 0, attrs.size(),
          abuf.shm_.template Cast<void>(), 1.0f, clio::cte::core::Context(), 0);
      CLIO_CO_AWAIT(atask);
      if (atask->return_code_ != 0) {
        HLOG(kError,
             "Hdf5FileAssimilator: Failed to store attributes for dataset "
             "'{}', return_code: {}",
             dataset_path, atask->return_code_);
        H5Tclose(datatype_id);
        H5Sclose(dataspace_id);
        H5Dclose(dataset_id);
        error_code = -6;
        CLIO_CO_RETURN;
      }
    }
  }

  // Define chunking parameters
  // Note: kMaxChunkSize must be < 2MB due to MultiProcessAllocator
  // thread_unit_ limit (2MB). Using 1.5MB to leave room for allocator overhead.
  static constexpr size_t kMaxChunkSize = 1536 * 1024;  // 1.5 MB
  static constexpr size_t kMaxParallelTasks = 32;

  // Calculate number of chunks
  size_t num_chunks = (total_bytes + kMaxChunkSize - 1) / kMaxChunkSize;
  HLOG(kDebug,
       "ProcessDataset: Starting data transfer - total_bytes: {}, num_chunks: "
       "{}, kMaxChunkSize: {}",
       total_bytes, num_chunks, kMaxChunkSize);

  // Allocate buffer for reading entire dataset using malloc (not IPC allocator)
  // This avoids the 2MB allocator limit for HDF5 read operations
  HLOG(kDebug,
       "ProcessDataset: Allocating read buffer of size: {} bytes (malloc)",
       total_bytes);
  char* dataset_buffer = static_cast<char*>(malloc(total_bytes));
  if (!dataset_buffer) {
    HLOG(kError,
         "Hdf5FileAssimilator: Failed to allocate {} bytes for dataset '{}'",
         total_bytes, dataset_path);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -7;
    CLIO_CO_RETURN;
  }

  // Read the entire dataset in one H5Dread call
  HLOG(kDebug, "ProcessDataset: Reading entire dataset with H5Dread...");
  herr_t read_status = 0;
  if (vstring) {
    std::memcpy(dataset_buffer, vstring_data.data(), total_bytes);
  } else {
    read_status = H5Dread(dataset_id, datatype_id, H5S_ALL, H5S_ALL,
                          H5P_DEFAULT, dataset_buffer);
  }
  if (read_status < 0) {
    HLOG(kError, "Hdf5FileAssimilator: H5Dread failed for dataset '{}'",
         dataset_path);
    free(dataset_buffer);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    error_code = -8;
    CLIO_CO_RETURN;
  }
  HLOG(kDebug, "ProcessDataset: Dataset read successfully ({} bytes)",
       total_bytes);

  // Process data in chunks and send to CTE
  size_t chunk_idx = 0;
  size_t bytes_processed = 0;
  std::vector<clio::run::Future<clio::cte::core::PutBlobTask>> active_tasks;

  HLOG(kDebug, "ProcessDataset: Starting chunk transfer loop...");
  while (bytes_processed < total_bytes) {
    HLOG(kDebug,
         "ProcessDataset: Loop iteration - bytes_processed: {}/{}, "
         "active_tasks: {}",
         bytes_processed, total_bytes, active_tasks.size());

    // Submit tasks up to the parallel limit
    while (active_tasks.size() < kMaxParallelTasks &&
           bytes_processed < total_bytes) {
      size_t current_chunk_size =
          std::min(kMaxChunkSize, total_bytes - bytes_processed);

      // Create blob name with chunk index
      std::string blob_name = "chunk_" + std::to_string(chunk_idx);
      HLOG(kDebug,
           "ProcessDataset: Creating blob '{}' with size: {} bytes (chunk "
           "{}/{})",
           blob_name, current_chunk_size, chunk_idx + 1, num_chunks);

      // Allocate IPC buffer for this chunk and copy data
      auto chunk_buffer = CLIO_IPC->AllocateBuffer(current_chunk_size);
      std::memcpy(chunk_buffer.ptr_, dataset_buffer + bytes_processed,
                  current_chunk_size);

      // Submit PutBlob task asynchronously
      auto task =
          cte_client_->AsyncPutBlob(tag_id, blob_name, 0, current_chunk_size,
                                    chunk_buffer.shm_.template Cast<void>(),
                                    1.0f, clio::cte::core::Context(), 0);

      active_tasks.push_back(task);

      bytes_processed += current_chunk_size;
      chunk_idx++;
    }

    // Wait for at least one task to complete before continuing
    if (!active_tasks.empty()) {
      auto& first_task = active_tasks.front();
      CLIO_CO_AWAIT(first_task);

      if (first_task->return_code_ != 0) {
        HLOG(kError, "Hdf5FileAssimilator: PutBlob task failed with code {}",
             first_task->return_code_);
        CLIO_IPC->FreeBuffer(first_task->blob_data_.template Cast<char>());
        free(dataset_buffer);
        H5Tclose(datatype_id);
        H5Sclose(dataspace_id);
        H5Dclose(dataset_id);
        error_code = -9;
        CLIO_CO_RETURN;
      }

      CLIO_IPC->FreeBuffer(first_task->blob_data_.template Cast<char>());
      active_tasks.erase(active_tasks.begin());
    }
  }

  // Wait for all remaining tasks to complete
  HLOG(kDebug, "ProcessDataset: Waiting for {} remaining tasks to complete...",
       active_tasks.size());
  for (auto& task : active_tasks) {
    CLIO_CO_AWAIT(task);
    if (task->return_code_ != 0) {
      HLOG(kError, "Hdf5FileAssimilator: PutBlob task failed with code {}",
           task->return_code_);
      CLIO_IPC->FreeBuffer(task->blob_data_.template Cast<char>());
      free(dataset_buffer);
      H5Tclose(datatype_id);
      H5Sclose(dataspace_id);
      H5Dclose(dataset_id);
      error_code = -10;
      CLIO_CO_RETURN;
    }
    CLIO_IPC->FreeBuffer(task->blob_data_.template Cast<char>());
  }

  HLOG(kDebug, "ProcessDataset: All tasks completed, cleaning up resources...");
  free(dataset_buffer);
  HLOG(kDebug, "ProcessDataset: Buffer freed");
  H5Tclose(datatype_id);
  HLOG(kDebug, "ProcessDataset: Datatype closed");
  H5Sclose(dataspace_id);
  HLOG(kDebug, "ProcessDataset: Dataspace closed");
  H5Dclose(dataset_id);
  HLOG(kDebug, "ProcessDataset: Dataset closed");

  HLOG(kDebug,
       "Hdf5FileAssimilator: Successfully transferred {} chunk(s) ({} bytes) "
       "for dataset '{}'",
       num_chunks, total_bytes, tag_name);
  HLOG(kDebug, "ProcessDataset: EXIT - success");

  error_code = 0;
  CLIO_CO_RETURN;
  CLIO_TASK_BODY_END
}

std::string Hdf5FileAssimilator::GetTypeName(hid_t datatype) {
  H5T_class_t type_class = H5Tget_class(datatype);
  size_t type_size = H5Tget_size(datatype);

  switch (type_class) {
    case H5T_INTEGER: {
      const bool sign = H5Tget_sign(datatype) != H5T_SGN_NONE;
      if (type_size == 1 || type_size == 2 || type_size == 4 ||
          type_size == 8) {
        return (sign ? "int" : "uint") + std::to_string(8 * type_size);
      }
      return "unknown";
    }

    case H5T_FLOAT:
      if (type_size == 4) {
        return "float32";
      } else if (type_size == 8) {
        return "float64";
      }
      return "unknown";

    case H5T_STRING:
      // Variable-length strings are stored NUL-terminated, one after the
      // other (see ProcessDataset); fixed-length ones as their raw
      // NUL-padded records, numpy's "S<n>".
      if (H5Tis_variable_str(datatype) > 0) return "vstring";
      return "S" + std::to_string(type_size);

    default:
      return "unknown";
  }
}

std::string Hdf5FileAssimilator::FormatTensorDescription(
    hid_t datatype, const std::vector<hsize_t>& dims) {
  // A table (compound type, e.g. a PyTables Table) is stored as its packed
  // records: "compound<record bytes, dims...>{field:type@offset, ...}".
  if (H5Tget_class(datatype) == H5T_COMPOUND) {
    std::string d = "compound<" + std::to_string(H5Tget_size(datatype));
    for (hsize_t dim : dims) d += ", " + std::to_string(dim);
    d += ">{";
    const int nm = H5Tget_nmembers(datatype);
    for (int i = 0; i < nm; ++i) {
      char* name = H5Tget_member_name(datatype, static_cast<unsigned>(i));
      hid_t mt = H5Tget_member_type(datatype, static_cast<unsigned>(i));
      d += (i ? ", " : "") + std::string(name ? name : "") + ":" +
           GetTypeName(mt) + "@" +
           std::to_string(
               H5Tget_member_offset(datatype, static_cast<unsigned>(i)));
      H5Tclose(mt);
      H5free_memory(name);
    }
    return d + "}";
  }
  std::string type_name = GetTypeName(datatype);
  std::string description = "tensor<" + type_name;

  for (hsize_t dim : dims) {
    description += ", " + std::to_string(dim);
  }

  description += ">";
  return description;
}

std::string Hdf5FileAssimilator::GetUrlProtocol(const std::string& url) {
  size_t pos = url.find("::");
  if (pos == std::string::npos) {
    return "";
  }
  return url.substr(0, pos);
}

std::string Hdf5FileAssimilator::GetUrlPath(const std::string& url) {
  size_t pos = url.find("::");
  if (pos == std::string::npos) {
    return "";
  }
  return url.substr(pos + 2);
}

#ifdef _WIN32
namespace {

/**
 * Match one character against a bracket expression in a glob pattern.
 *
 * Supports "[abc]", ranges "[a-z]" and negation "[!abc]" / "[^abc]", with a
 * leading ']' taken literally, mirroring fnmatch(3). An unterminated bracket
 * is treated as a literal '[' character, as fnmatch does.
 *
 * @param pattern The full glob pattern.
 * @param pos In: index of the opening '['. Out: index just past the
 *            expression (or past the literal '[' when unterminated).
 * @param c The character to test.
 * @return true if c matches the bracket expression.
 */
bool MatchBracket(const std::string& pattern, size_t& pos, char c) {
  size_t i = pos + 1;
  bool negate = false;
  if (i < pattern.size() && (pattern[i] == '!' || pattern[i] == '^')) {
    negate = true;
    ++i;
  }
  bool matched = false;
  bool first = true;
  while (i < pattern.size() && (first || pattern[i] != ']')) {
    first = false;
    char lo = pattern[i];
    char hi = lo;
    if (i + 2 < pattern.size() && pattern[i + 1] == '-' &&
        pattern[i + 2] != ']') {
      hi = pattern[i + 2];
      i += 2;
    }
    if (lo <= c && c <= hi) {
      matched = true;
    }
    ++i;
  }
  if (i >= pattern.size()) {  // no closing ']': literal '['
    pos = pos + 1;
    return c == '[';
  }
  pos = i + 1;
  return matched != negate;
}

/**
 * Portable glob matcher equivalent to fnmatch(pattern, str, 0).
 *
 * '*' matches any sequence (including '/'), '?' any single character,
 * "[...]" a bracket expression, and '\\' escapes the next pattern character.
 * Uses the classic single-backtrack-point algorithm for '*'.
 *
 * @param pattern Glob pattern.
 * @param str String to test.
 * @return true if the whole string matches the whole pattern.
 */
bool GlobMatch(const std::string& pattern, const std::string& str) {
  const size_t npos = std::string::npos;
  size_t p = 0, s = 0, star_p = npos, star_s = 0;
  while (s < str.size()) {
    if (p < pattern.size()) {
      size_t next_p = p + 1;
      bool matched = false;
      char pc = pattern[p];
      if (pc == '*') {
        star_p = p;
        star_s = s;
        ++p;
        continue;
      } else if (pc == '?') {
        matched = true;
      } else if (pc == '[') {
        next_p = p;
        matched = MatchBracket(pattern, next_p, str[s]);
      } else {
        if (pc == '\\' && p + 1 < pattern.size()) {
          pc = pattern[p + 1];
          next_p = p + 2;
        }
        matched = (pc == str[s]);
      }
      if (matched) {
        p = next_p;
        ++s;
        continue;
      }
    }
    if (star_p == npos) {
      return false;
    }
    p = star_p + 1;  // backtrack: let the last '*' absorb one more char
    s = ++star_s;
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

}  // namespace
#endif

bool Hdf5FileAssimilator::MatchGlobPattern(const std::string& str,
                                           const std::string& pattern) {
#ifdef _WIN32
  // MSVC/icx-cl have no fnmatch(3); use the portable matcher above.
  return GlobMatch(pattern, str);
#else
  // Use fnmatch for glob pattern matching (supports *, ?, [])
  // No FNM_PATHNAME: '*' also matches '/', so "*/RawData" spans groups.
  int result = fnmatch(pattern.c_str(), str.c_str(), 0);
  return result == 0;
#endif
}

bool Hdf5FileAssimilator::MatchesFilter(
    const std::string& dataset_path,
    const std::vector<std::string>& include_patterns,
    const std::vector<std::string>& exclude_patterns) {
  // First check exclude patterns - if any match, exclude the dataset
  for (const auto& exclude_pattern : exclude_patterns) {
    if (MatchGlobPattern(dataset_path, exclude_pattern)) {
      HLOG(kDebug, "Dataset '{}' excluded by pattern '{}'", dataset_path,
           exclude_pattern);
      return false;
    }
  }

  // If no include patterns specified, include all (that weren't excluded)
  if (include_patterns.empty()) {
    return true;
  }

  // Check if dataset matches any include pattern
  for (const auto& include_pattern : include_patterns) {
    bool matches = MatchGlobPattern(dataset_path, include_pattern);
    HLOG(kDebug, "Checking dataset '{}' against pattern '{}': {}", dataset_path,
         include_pattern, matches ? "MATCH" : "NO MATCH");
    if (matches) {
      HLOG(kDebug, "Dataset '{}' included by pattern '{}'", dataset_path,
           include_pattern);
      return true;
    }
  }

  // No include pattern matched, so exclude the dataset
  HLOG(kDebug, "Dataset '{}' does not match any include pattern", dataset_path);
  return false;
}

}  // namespace clio::cae::core
