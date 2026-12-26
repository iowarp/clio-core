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
 * Configuration manager implementation
 */

#include "clio_runtime/config_manager.h"
#include "clio_runtime/task.h"
#include "clio_runtime/ipc_manager.h"
#include <clio_ctp/introspect/system_info.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>

// Global pointer variable definition for Configuration manager singleton
CLIO_RUN_DEFINE_GLOBAL_PTR_VAR_CC(clio::run::ConfigManager, g_config_manager);

namespace clio::run {

namespace {

/**
 * Parse a shared-memory segment size from YAML.
 *
 * Accepts either a bare byte count (`metadata_segment_size: 1073741824`) or a
 * size string with a unit suffix (`metadata_segment_size: "1g"`), matching how
 * the CTE spells storage capacities. A value of 0 means "use the built-in
 * default" — the same sentinel LoadDefault() installs.
 *
 * Returns false and leaves `out` untouched when the value cannot be parsed, so
 * the caller keeps its default. Deliberately does NOT delegate an unknown
 * suffix to ctp::ConfigParse::ParseSize, which calls exit(1) on one: a typo in
 * a config file should not take the runtime down, and the recognised suffixes
 * are checked here first.
 */
bool ParseSegmentSizeText(const std::string &text, const char *key,
                          size_t &out) {
  if (text.empty()) {
    HLOG(kError, "Config: {} is empty; ignoring", key);
    return false;
  }

  // Locate the unit suffix (first character that is not part of the number).
  size_t i = 0;
  if (text[i] == '+' || text[i] == '-') ++i;
  size_t digits_begin = i;
  while (i < text.size() && ((text[i] >= '0' && text[i] <= '9') ||
                             text[i] == '.')) {
    ++i;
  }
  if (i == digits_begin) {
    HLOG(kError, "Config: {} = '{}' has no numeric part; ignoring", key, text);
    return false;
  }
  if (text[0] == '-') {
    HLOG(kError, "Config: {} = '{}' is negative; ignoring", key, text);
    return false;
  }

  std::string suffix;
  for (size_t j = i; j < text.size(); ++j) {
    if (!std::isspace(static_cast<unsigned char>(text[j]))) {
      suffix += static_cast<char>(std::tolower(
          static_cast<unsigned char>(text[j])));
    }
  }
  // Bare number, or a unit ParseSize understands (it keys off the first
  // character, so "gb"/"gigabytes" resolve the same as "g").
  const bool suffix_ok =
      suffix.empty() || suffix[0] == 'b' || suffix[0] == 'k' ||
      suffix[0] == 'm' || suffix[0] == 'g' || suffix[0] == 't' ||
      suffix[0] == 'p';
  if (!suffix_ok) {
    HLOG(kError, "Config: {} = '{}' has an unrecognised unit '{}'; ignoring "
         "(expected one of b, k, m, g, t, p)", key, text, suffix);
    return false;
  }

  // "b"/"bytes" is a bare byte count; ParseSize treats an unrecognised
  // leading 'b' as a fatal unit, so strip it and let the empty-suffix path
  // handle it.
  const std::string for_parse =
      (!suffix.empty() && suffix[0] == 'b') ? text.substr(0, i) : text;
  out = static_cast<size_t>(ctp::ConfigParse::ParseSize(for_parse));
  return true;
}

/** YAML wrapper over ParseSegmentSizeText — same semantics for config keys. */
bool ParseSegmentSizeNode(const YAML::Node &node, const char *key,
                          size_t &out) {
  std::string text;
  try {
    text = node.as<std::string>();
  } catch (const std::exception &) {
    HLOG(kError, "Config: {} is not a scalar value; ignoring", key);
    return false;
  }
  return ParseSegmentSizeText(text, key, out);
}

}  // namespace

// Constructor and destructor removed - handled by CTP singleton pattern

bool ConfigManager::ClientInit() {
  if (is_initialized_) {
    return true;
  }

  // Get configuration file path from environment
  config_file_path_ = GetServerConfigPath();
  HLOG(kInfo, "Config at: {}", config_file_path_);

  // Load YAML configuration if path is provided. LoadYaml re-applies the env
  // overrides itself; do them explicitly here too so a missing/empty config
  // path still honors CLIO_PORT et al.
  if (!config_file_path_.empty()) {
    if (!LoadYaml(config_file_path_)) {
      if (compose_invalid_) {
        // Composing it anyway would put two containers behind one id.
        HLOG(kError, "Refusing to start with an invalid compose in {}",
             config_file_path_);
        return false;
      }
      HLOG(kError,
            "Warning: Failed to load configuration from {}, using defaults",
            config_file_path_);
    }
  } else {
    // No config file: still per-user (see LoadDefault). The member default
    // /tmp/clio is shared by every user of the host, so whoever created it
    // first owned it and every other user's runtime could not write its pool
    // log there -- durable pools silently failed to come back on a start.
    conf_dir_ = ctp::SystemInfo::GetMemfdDir();
  }
  ApplyEnvOverrides();
  ResolveIdleSpin();

  is_initialized_ = true;
  return true;
}

void ConfigManager::ResolveIdleSpin() {
  std::string mode = idle_spin_mode_;
  if (const char *env = clio::run::env::GetCompat("IDLE_SPIN")) {
    if (*env != '\0') mode = env;
  }
  if (mode == "on" || mode == "1") {
    idle_spin_ = IdleSpinMode::kOn;
  } else if (mode == "off" || mode == "0") {
    idle_spin_ = IdleSpinMode::kOff;
  } else {
    idle_spin_ = IdleSpinMode::kAuto;
  }
  usable_cpus_ = static_cast<u32>(ctp::SystemInfo::GetUsableCpuCount());
  if (!IdleSpin(num_threads_)) {
    HLOG(kInfo, "Idle workers park instead of spinning ({} workers, {} "
         "usable CPUs, idle_spin {})", num_threads_, usable_cpus_, mode);
  }
}

bool ConfigManager::IdleSpin(size_t workers) const {
  switch (idle_spin_) {
    case IdleSpinMode::kOn:
      return true;
    case IdleSpinMode::kOff:
      return false;
    case IdleSpinMode::kAuto:
    default:
      // A polling worker yields its core, but a yield does not hand the core
      // to a thread that is about to wake (a client's reply, a worker whose
      // task just completed), so workers that outnumber the cores make every
      // round trip wait out the scheduler's slices: 3.5x slower on 2 CPUs,
      // 80x on one (#1652). Spin only when each worker has a core and one is
      // left for clients.
      return usable_cpus_ > workers;
  }
}

void ConfigManager::ApplyEnvOverrides() {
  // Check CLIO_PORT env var (overrides YAML and default).
  if (const char *env = clio::run::env::GetCompat("PORT")) {
    std::string port_env(env);
    if (!port_env.empty()) {
      port_ = std::stoul(port_env);
    }
  }

  // Check CLIO_EPHEMERAL env var (set by `clio_run start --ephemeral`). An
  // ephemeral runtime skips the default compose section — it starts bare (just
  // admin) and is composed explicitly.
  if (const char *env = clio::run::env::GetCompat("EPHEMERAL")) {
    std::string e(env);
    ephemeral_ = !e.empty() && e != "0";
  }

  // Check CLIO_SERVER_ADDR env var (overrides default 127.0.0.1).
  if (const char *env = clio::run::env::GetCompat("SERVER_ADDR")) {
    std::string addr_env(env);
    if (!addr_env.empty()) {
      server_addr_ = addr_env;
    }
  }

  // Check CLIO_IPC_NAMESPACE env var (overrides YAML config, issue #877).
  // Appended to all shared memory segment names to allow multiple independent
  // runtimes to coexist with the same ${USER}.
  if (const char *env = clio::run::env::GetCompat("IPC_NAMESPACE")) {
    std::string ns_env(env);
    if (!ns_env.empty()) {
      ipc_namespace_ = ns_env;
    }
  }

  // CLIO_NUM_THREADS overrides the configured worker-thread count (last word,
  // after any config file). Useful for forcing a single worker, e.g. to test
  // whether a failure depends on cross-thread task migration.
  if (const char *env = clio::run::env::GetCompat("NUM_THREADS")) {
    char *end = nullptr;
    unsigned long n = std::strtoul(env, &end, 10);
    if (end != env && n >= 1) {
      num_threads_ = static_cast<u32>(n);
    }
  }

  // issue #807: number of parallel inbound SHM rings (each with its own drain
  // thread). CLIO_SHM_IN_SHARDS overrides. Default 4 spreads the MPSC tail
  // contention and the deserialize+route work across cores without oversubscribing
  // a small box; 1 restores the single-ring behaviour.
  if (const char *env = clio::run::env::GetCompat("SHM_IN_SHARDS")) {
    char *end = nullptr;
    unsigned long n = std::strtoul(env, &end, 10);
    if (end != env && n >= 1) {
      shm_in_shards_ = static_cast<u32>(n);
    }
  }

  // issue #807: CLIO_SHM_ASYNC_SEND=1 defers SHM response send to a background
  // thread. Off by default (see GetShmAsyncSend — 3x latency regression on
  // latency-bound workloads).
  if (const char *env = clio::run::env::GetCompat("SHM_ASYNC_SEND")) {
    shm_async_send_ = (env[0] == '1' || env[0] == 't' || env[0] == 'T');
  }

  // issue #807/#784: CLIO_SHM_CLIENT_SPIN_US — waiter spin-before-park budget.
  if (const char *env = clio::run::env::GetCompat("SHM_CLIENT_SPIN_US")) {
    char *end = nullptr;
    unsigned long n = std::strtoul(env, &end, 10);
    if (end != env) {
      shm_client_spin_us_ = static_cast<u32>(n);
    }
  }

  // issue #727: CLIO_MAIN_SEGMENT_SIZE bounds the main task-data segment
  // (byte count or size string, e.g. "512m"). Last word after any config
  // file, so a deployment can cap the daemon's footprint without editing
  // yaml; 0 restores the auto default.
  if (const char *env = clio::run::env::GetCompat("MAIN_SEGMENT_SIZE")) {
    size_t parsed = 0;
    if (ParseSegmentSizeText(env, "CLIO_MAIN_SEGMENT_SIZE", parsed)) {
      main_segment_size_ = parsed;
    }
  }

  // issue #1359: CLIO_CLIENT_DATA_SEGMENT_SIZE sizes each client's first data
  // segment (runtime.client_data_segment_size in yaml); 0 restores 512 MB.
  if (const char *env =
          clio::run::env::GetCompat("CLIENT_DATA_SEGMENT_SIZE")) {
    size_t parsed = 0;
    if (ParseSegmentSizeText(env, "CLIO_CLIENT_DATA_SEGMENT_SIZE", parsed)) {
      client_data_segment_size_ =
          parsed ? parsed : kDefaultClientDataSegmentSize;
    }
  }

  // issue #990: web dashboard. CLIO_VIZ_ENABLE=1/0 counts as an explicit
  // choice, so `clio_run runtime start` will not override it. CLIO_VIZ_PORT=0
  // asks for an ephemeral port (VizServer::GetPort() reports what was bound),
  // which is how tests avoid colliding with a real daemon.
  if (const char *env = clio::run::env::GetCompat("VIZ_ENABLE")) {
    viz_enabled_ = (env[0] == '1' || env[0] == 't' || env[0] == 'T' ||
                    env[0] == 'y' || env[0] == 'Y');
    viz_enabled_explicit_ = true;
  }
  if (const char *env = clio::run::env::GetCompat("VIZ_PORT")) {
    char *end = nullptr;
    unsigned long n = std::strtoul(env, &end, 10);
    if (end != env && n <= 65535) {
      viz_port_ = static_cast<u32>(n);
    }
  }
  if (const char *env = clio::run::env::GetCompat("VIZ_BIND")) {
    if (env[0] != '\0') {
      viz_bind_addr_ = configured_viz_bind_addr_ = env;
    }
  }
  if (const char *env = clio::run::env::GetCompat("VIZ_MAX_THREADS")) {
    char *end = nullptr;
    unsigned long n = std::strtoul(env, &end, 10);
    if (end != env && n >= 1) {
      viz_max_threads_ = static_cast<u32>(n);
    }
  }
}

bool ConfigManager::ServerInit() {
  // Configuration is needed by both client and server, so same implementation
  return ClientInit();
}

bool ConfigManager::LoadYaml(const std::string &config_path) {
  try {
    // An empty file yields a YAML null node: every section lookup in
    // ParseYAML misses and the runtime silently comes up with the default
    // config (default port, default workers, empty compose — so no storage
    // tiers). A caller that explicitly pointed CLIO_SERVER_CONF at a file
    // almost certainly did not mean that, and the resulting failures surface
    // far downstream (e.g. PutBlob out-of-space on the very first write).
    // Report it as a load failure so ClientInit warns loudly.
    std::error_code ec;
    const std::string real_path = ctp::ConfigParse::ExpandPath(config_path);
    const auto size = std::filesystem::file_size(real_path, ec);
    if (!ec && size == 0) {
      HLOG(kError, "Config file {} exists but is empty", real_path);
      return false;
    }

    // Parse the YAML as-is (yaml port/settings win). Env overrides (CLIO_PORT
    // et al.) are applied by ClientInit/ServerInit via ApplyEnvOverrides(), not
    // here — a bare LoadYaml must reflect the file so callers parsing arbitrary
    // configs (e.g. a compose file into a local ConfigManager) get the file's
    // values, and the runtime's operational config is never silently retargeted
    // by a config reload.
    LoadFromFile(config_path, true);
    return !compose_invalid_;
  } catch (const std::exception &e) {
    HLOG(kError, "Config: failed to parse {}: {}", config_path, e.what());
    return false;
  }
}

std::string ConfigManager::GetServerConfigPath() const {
  // Check env var first: CLIO_SERVER_CONF preferred, CLIO_SERVER_CONF legacy.
  const char *env_path = clio::run::env::GetCompat("SERVER_CONF");
  if (env_path) {
    return ctp::SystemInfo::NormalizePath(env_path);
  }

  // Unit tests are hermetic: never fall back to the developer's per-user
  // config. Whatever happens to be in ~/.clio/clio.yaml would otherwise leak
  // into every test -- a real cluster hostfile makes each test come up as a
  // peer of that cluster and block on nodes that aren't running, and a
  // `capacity: 0g` RAM bdev sizes itself at 80% of DRAM, fails to map, and
  // falls back to the slow private-heap path. Both show up as tests that time
  // out on a developer machine while passing in CI, which has no such file.
  // A test that wants a specific config sets CLIO_SERVER_CONF, handled above.
  if (const char *tm = clio::run::env::GetCompat("TEST_MODE")) {
    if (*tm && std::string(tm) != "0") {
      return std::string();
    }
  }

  // Fall back to a per-user config file. Lookup order, first hit wins:
  //   1. ~/.clio/clio.yaml      (new canonical name)
  //   2. ~/.clio/clio.yaml  (legacy filename in the new dir)
  //   3. ~/.clio/clio.yaml  (new filename in the legacy dir)
  //   4. ~/.clio/clio.yaml  (legacy)
  // All four are supported; installers seed both ~/.clio/ AND ~/.clio/
  // with identical content so either layout works in the wild.
  const char *kCandidates[] = {
      "${HOME}/.clio/clio.yaml",
      "${HOME}/.clio/clio.yaml",
      "${HOME}/.clio/clio.yaml",
      "${HOME}/.clio/clio.yaml",
  };
  for (const char *tmpl : kCandidates) {
    std::string path = ctp::ConfigParse::ExpandPath(tmpl);
    if (std::filesystem::exists(path)) {
      return path;
    }
  }

  return std::string();
}

size_t ConfigManager::GetMemorySegmentSize(MemorySegment segment) const {
  switch (segment) {
  case kMainSegment:
    return CalculateMainSegmentSize();
  case kClientDataSegment:
    return client_data_segment_size_;
  case kQueueSegment:
    return CalculateQueueSegmentSize();
  default:
    return 0;
  }
}

u32 ConfigManager::GetPort() const { return port_; }

bool ConfigManager::IsEphemeral() const { return ephemeral_; }

std::string ConfigManager::GetServerAddr() const { return server_addr_; }

u32 ConfigManager::GetNeighborhoodSize() const { return neighborhood_size_; }

std::string
ConfigManager::GetSharedMemorySegmentName(MemorySegment segment,
                                          u32 port) const {
  std::string segment_name;

  switch (segment) {
  case kMainSegment:
    segment_name = main_segment_name_;
    break;
  case kClientDataSegment:
    segment_name = client_data_segment_name_;
    break;
  case kQueueSegment:
    segment_name = queue_segment_name_;
    break;
  case kMetadataSegment:
    segment_name = metadata_segment_name_;
    break;
  default:
    return "";
  }

  // Suffix with the port so multiple runtimes on one node + ${USER} (the
  // fallback-runtime topology) own distinct segments rather than colliding.
  // port == 0 means "this runtime"; a non-zero port names another runtime's
  // segment (the fallback client attaching the main runtime's segments).
  u32 name_port = (port != 0) ? port : port_;
  // Use CTP's ExpandPath to resolve environment variables
  std::string result = ctp::ConfigParse::ExpandPath(segment_name) + "_" +
                       std::to_string(name_port);
  // Append optional IPC namespace suffix (issue #877) to allow multiple
  // independent runtimes with the same ${USER}.
  if (!ipc_namespace_.empty()) {
    result += "_" + ipc_namespace_;
  }
  return result;
}

std::string ConfigManager::GetHostfilePath() const {
  if (hostfile_path_.empty()) {
    return "";
  }

  // Use CTP's ExpandPath to resolve environment variables in hostfile path
  return ctp::ConfigParse::ExpandPath(hostfile_path_);
}

bool ConfigManager::IsValid() const { return is_initialized_; }

void ConfigManager::LoadDefault() {
  // Set default configuration values
  num_threads_ = 4;
  queue_depth_ = 1024;
  // Per-user by default (/tmp/clio_$USER, the same directory as the memfd
  // links): the learned task-stat models live under <conf_dir>/models, and a
  // shared /tmp/clio on a multi-user node meant one user's runtimes could not
  // write the models (an ERROR per container at every start) and would
  // RESTORE another user's. runtime.conf_dir in the yaml overrides.
  conf_dir_ = ctp::SystemInfo::GetMemfdDir();

  main_segment_size_ = 0;                         // 0 means auto-calculate
  client_data_segment_size_ = kDefaultClientDataSegmentSize;

  port_ = 9413;
  neighborhood_size_ = 32;

  // Set default shared memory segment names with environment variables
  main_segment_name_ = "chi_main_segment_${USER}";
  client_data_segment_name_ = "chi_client_data_segment_${USER}";
  metadata_segment_name_ = "chi_metadata_segment_${USER}";
  metadata_segment_size_ = 0;  // 0 means auto-calculate
  ipc_namespace_.clear();      // no per-instance segment suffix

  // Set default hostfile path (empty means no networking/distributed mode)
  hostfile_path_ = "";

  // Set default network retry configuration
  wait_for_restart_timeout_ = 30;      // 30 seconds
  wait_for_restart_poll_period_ = 1;   // 1 second

  // Set default worker sleep configuration (in microseconds)
  // 50 ms: a worker parked after a short idle spell is woken by the next
  // request or reply, and that wake sat in every cross-node hop (clio-fs
  // 4 nodes, 10k small files: 1 ms -> 151 creates/s, 10 ms -> 190-197,
  // 50 ms -> 226; the wait for a worker fell from 119 us to 29 us). An
  // idle daemon still parks 50 ms after its last task.
  first_busy_wait_ = 50000;            // 50000us busy wait
  idle_spin_mode_ = "auto";            // spin only with spare cores (#1652)
  max_sleep_ = 50000;                  // 50000us (50ms) maximum sleep

  // Set default task load prediction model learning rate
  learning_rate_ = 0.2f;

  // Web dashboard defaults (issue #990): off unless something asks for it, so
  // an embedded runtime never opens a listening socket by surprise. Cleared on
  // every (re)load; the YAML section, ApplyEnvOverrides and the daemon CLI all
  // run afterwards and restate whatever was configured.
  viz_enabled_ = false;
  viz_enabled_explicit_ = false;
  viz_port_ = 8080;
  viz_bind_addr_ = configured_viz_bind_addr_ = "127.0.0.1";
  viz_max_threads_ = 16;
}

void ConfigManager::ParseYAML(YAML::Node &yaml_conf) {
  // Parse runtime configuration (consolidated worker threads and runtime parameters)
  // This section now includes worker thread configuration previously in 'workers' section
  if (yaml_conf["runtime"]) {
    auto runtime = yaml_conf["runtime"];

    // New unified worker thread configuration
    if (runtime["num_threads"]) {
      num_threads_ = runtime["num_threads"].as<u32>();
    }

    // Queue depth configuration
    if (runtime["queue_depth"]) {
      queue_depth_ = runtime["queue_depth"].as<u32>();
    }

    // Local task scheduler
    if (runtime["local_sched"]) {
      local_sched_ = runtime["local_sched"].as<std::string>();
    }

    // Worker sleep configuration
    if (runtime["client_reap_grace_s"]) {
      client_reap_grace_s_ = runtime["client_reap_grace_s"].as<u32>();
    }
    if (runtime["missing_pool_wait_ms"]) {
      missing_pool_wait_ms_ = runtime["missing_pool_wait_ms"].as<u32>();
    }
    if (runtime["held_request_wait_ms"]) {
      held_request_wait_ms_ = runtime["held_request_wait_ms"].as<u32>();
    }
    if (runtime["first_busy_wait"]) {
      first_busy_wait_ = runtime["first_busy_wait"].as<u32>();
    }
    if (runtime["idle_spin"]) {
      idle_spin_mode_ = runtime["idle_spin"].as<std::string>();
    }
    // Longest a parked worker sleeps before re-polling its lanes (us): the
    // bound on a missed wakeup (see Worker::SuspendMe).
    if (runtime["max_sleep"]) {
      max_sleep_ = std::max<u32>(1, runtime["max_sleep"].as<u32>());
    }

    // Periodic cross-node task-validity check interval (issue #628)
    if (runtime["task_progress_interval_ms"]) {
      task_progress_interval_ms_ =
          runtime["task_progress_interval_ms"].as<u32>();
    }

    // Configuration directory for persistent runtime config; the default is
    // the per-user directory set in LoadDefault (see there).
    if (runtime["conf_dir"]) {
      conf_dir_ =
          ctp::ConfigParse::ExpandPath(runtime["conf_dir"].as<std::string>());
    }

    // Task load prediction model learning rate
    if (runtime["learning_rate"]) {
      learning_rate_ = runtime["learning_rate"].as<float>();
    }

    // Size of the runtime-wide metadata segment (issue #783), which backs the
    // CTE's shared-memory tag/blob maps. Accepts a byte count or a size string
    // ("8g", "512MB"); 0 restores the built-in default.
    //
    // This needs to be tunable because the 8 GB default is more than some
    // hosts can back. On Windows CI, CreateFileMapping cannot reserve it and
    // the runtime falls back to the no-cache path, silently disabling the
    // feature — with no way to ask for a smaller segment instead.
    // Optional per-instance suffix for the shared-memory segment names
    // (issue #877). Segment names already carry the user and the port; this
    // separates two runtimes that must share both. CLIO_IPC_NAMESPACE wins.
    if (runtime["ipc_namespace"]) {
      ipc_namespace_ = runtime["ipc_namespace"].as<std::string>();
    }
    if (runtime["metadata_segment_size"]) {
      size_t parsed = 0;
      if (ParseSegmentSizeNode(runtime["metadata_segment_size"],
                               "metadata_segment_size", parsed)) {
        metadata_segment_size_ = parsed;
      }
    }

    // Size of the main task-data segment (issue #727): FutureShm + task
    // payload allocations (BuddyAllocator). Accepts a byte count or a size
    // string ("512m", "1g"); 0 restores the auto default. Tunable because
    // this segment dominates the daemon's commit charge on Windows and the
    // shmem live-set exposure in memory-limited containers regardless of
    // actual data volume — the previous flat 1 GiB could be several times
    // an embedded deployment's whole budget.
    if (runtime["main_segment_size"]) {
      size_t parsed = 0;
      if (ParseSegmentSizeNode(runtime["main_segment_size"],
                               "main_segment_size", parsed)) {
        main_segment_size_ = parsed;
      }
    }

    // Size of each client's first data segment, clio_<pid>_0 (issue #1359).
    // Every client process maps one; it grows by adding segments when full,
    // so a desktop embedding can start small. Byte count or size string;
    // 0 restores the 512 MB default.
    if (runtime["client_data_segment_size"]) {
      size_t parsed = 0;
      if (ParseSegmentSizeNode(runtime["client_data_segment_size"],
                               "client_data_segment_size", parsed)) {
        client_data_segment_size_ =
            parsed ? parsed : kDefaultClientDataSegmentSize;
      }
    }

    // Note: stack_size parameter removed (was never used)
    // Note: heartbeat_interval parsing removed (not used by runtime)
  }

  // CLIO_FIRST_BUSY_WAIT_US: how long an idle worker polls before parking
  // (overrides runtime.first_busy_wait; for latency experiments).
  if (const char *env = std::getenv("CLIO_FIRST_BUSY_WAIT_US")) {
    if (*env != '\0') {
      first_busy_wait_ = static_cast<u32>(std::strtoul(env, nullptr, 10));
    }
  }
  // Env override for the task-progress validity-check interval (issue #628):
  // env wins over yaml so it can be tuned per-run without editing a config.
  if (const char *env = std::getenv("CLIO_TASK_PROGRESS_INTERVAL_MS")) {
    task_progress_interval_ms_ = static_cast<u32>(std::atoi(env));
  }

  // Parse GPU orchestrator configuration
  if (yaml_conf["gpu"]) {
    auto gpu = yaml_conf["gpu"];
    if (gpu["blocks"]) {
      gpu_blocks_ = gpu["blocks"].as<u32>();
    }
    if (gpu["threads_per_block"]) {
      gpu_threads_per_block_ = gpu["threads_per_block"].as<u32>();
    }
    if (gpu["queue_depth"]) {
      gpu_queue_depth_ = gpu["queue_depth"].as<u32>();
    }
  }
  // Environment variable overrides for GPU config (higher priority than YAML).
  // Allows benchmarks to set the partition count dynamically from their
  // thread parameters before CLIO_INIT().
  if (const char *env = clio::run::env::GetCompat("GPU_BLOCKS")) {
    gpu_blocks_ = static_cast<u32>(std::stoul(env));
  }
  if (const char *env = clio::run::env::GetCompat("GPU_THREADS")) {
    gpu_threads_per_block_ = static_cast<u32>(std::stoul(env));
  }

  // Parse networking
  if (yaml_conf["networking"]) {
    auto networking = yaml_conf["networking"];
    if (networking["port"]) {
      port_ = networking["port"].as<u32>();
    }
    if (networking["neighborhood_size"]) {
      neighborhood_size_ = networking["neighborhood_size"].as<u32>();
    }
    if (networking["hostfile"]) {
      hostfile_path_ = networking["hostfile"].as<std::string>();
    }
    if (networking["wait_for_restart"]) {
      wait_for_restart_timeout_ = networking["wait_for_restart"].as<u32>();
    }
    if (networking["wait_for_restart_poll_period"]) {
      wait_for_restart_poll_period_ = networking["wait_for_restart_poll_period"].as<u32>();
    }
  }

  // Parse SWIM membership-detection configuration. All fields optional;
  // unspecified fields keep their compile-time defaults (matches the
  // prior hard-coded constants in admin_runtime.cc).
  if (yaml_conf["swim"]) {
    auto swim = yaml_conf["swim"];
    if (swim["enabled"]) {
      swim_enabled_ = swim["enabled"].as<bool>();
    }
    if (swim["direct_probe_timeout_sec"]) {
      swim_direct_probe_timeout_sec_ =
          swim["direct_probe_timeout_sec"].as<float>();
    }
    if (swim["indirect_probe_timeout_sec"]) {
      swim_indirect_probe_timeout_sec_ =
          swim["indirect_probe_timeout_sec"].as<float>();
    }
    if (swim["suspicion_timeout_sec"]) {
      swim_suspicion_timeout_sec_ =
          swim["suspicion_timeout_sec"].as<float>();
    }
  }

  // Parse the web-dashboard section (issue #990). All fields optional. Naming
  // an `enabled` value here counts as an explicit choice, so the daemon CLI's
  // default (SetVizEnabledDefault) will not override it.
  if (yaml_conf["viz"]) {
    auto viz = yaml_conf["viz"];
    if (viz["enabled"]) {
      viz_enabled_ = viz["enabled"].as<bool>();
      viz_enabled_explicit_ = true;
    }
    if (viz["port"]) {
      viz_port_ = viz["port"].as<u32>();
    }
    if (viz["bind"]) {
      viz_bind_addr_ = configured_viz_bind_addr_ =
          viz["bind"].as<std::string>();
    }
    if (viz["max_threads"]) {
      viz_max_threads_ = viz["max_threads"].as<u32>();
    }
  }

  // Segment names are hardcoded and expanded in ipc_manager.cc
  // No configuration needed here

  // Note: Runtime section parsing is done at the beginning of ParseYAML
  // to consolidate worker thread configuration with other runtime parameters

  // Parse compose section
  compose_invalid_ = false;
  if (yaml_conf["compose"]) {
    const size_t first_new_pool = compose_config_.pools_.size();
    auto compose_list = yaml_conf["compose"];
    if (compose_list.IsSequence()) {
      for (const auto& pool_node : compose_list) {
        PoolConfig pool_config;

        // Extract required fields
        if (pool_node["mod_name"]) {
          pool_config.mod_name_ = pool_node["mod_name"].as<std::string>();
        }
        if (pool_node["pool_name"]) {
          pool_config.pool_name_ = pool_node["pool_name"].as<std::string>();
        }
        if (pool_node["pool_id"]) {
          std::string pool_id_str = pool_node["pool_id"].as<std::string>();
          pool_config.pool_id_ = PoolId::FromString(pool_id_str);
        }
        if (pool_node["pool_query"]) {
          std::string query_str = pool_node["pool_query"].as<std::string>();
          pool_config.pool_query_ = PoolQuery::FromString(query_str);
        }

        // Store entire YAML node as config string for module-specific parsing
        YAML::Emitter emitter;
        emitter << pool_node;
        pool_config.config_ = emitter.c_str();

        // Parse restart field if present
        if (pool_node["restart"]) {
          pool_config.restart_ = pool_node["restart"].as<bool>();
        }

        // Optional RPC access control. container_visibility sets the default
        // visibility for every RPC (public|private, default public); a private
        // container rejects RPCs from external user clients (runtime-internal
        // callers are always allowed).
        if (pool_node["container_visibility"]) {
          std::string vis = pool_node["container_visibility"].as<std::string>();
          pool_config.container_visibility_ = (vis == "private") ? 1u : 0u;
        }
        // container_rpc_acl is a map of RPC method NAME -> public|private that
        // overrides container_visibility per method.
        if (pool_node["container_rpc_acl"] &&
            pool_node["container_rpc_acl"].IsMap()) {
          for (const auto& kv : pool_node["container_rpc_acl"]) {
            std::string name = kv.first.as<std::string>();
            std::string v = kv.second.as<std::string>();
            pool_config.rpc_acl_[name] = (v == "private") ? 1u : 0u;
          }
        }

        // Add to compose config
        compose_config_.pools_.push_back(pool_config);
      }
    }
    ValidateComposePoolIds(first_new_pool);
  }

  // Parse federations section (issue #270). A malformed entry invalidates
  // the compose, like a duplicate pool id: registering half of it would
  // leave the runtime routing to the wrong place.
  if (yaml_conf["federations"]) {
    auto fed_list = yaml_conf["federations"];
    if (!fed_list.IsSequence()) {
      HLOG(kError, "Config: 'federations' must be a list");
      compose_invalid_ = true;
    } else {
      std::vector<FederationInfo> feds;
      for (const auto &node : fed_list) {
        FederationInfo f;
        try {
          if (node["fed_name"]) f.name = node["fed_name"].as<std::string>();
          if (node["fed_id"]) f.id = node["fed_id"].as<u32>();
          if (node["fed_addr"]) f.addr = node["fed_addr"].as<std::string>();
          if (node["fed_port"]) f.port = node["fed_port"].as<u32>();
        } catch (const YAML::Exception &e) {
          HLOG(kError, "Config: bad federations entry: {}", e.what());
          compose_invalid_ = true;
          break;
        }
        if (f.name.empty()) {
          HLOG(kError, "Config: every federations entry needs a fed_name");
          compose_invalid_ = true;
          break;
        }
        for (const auto &g : feds) {
          if (g.name == f.name ||
              (f.id != kNullFederationId && g.id == f.id)) {
            HLOG(kError,
                 "Config: federations '{}' and '{}' share a name or fed_id",
                 g.name, f.name);
            compose_invalid_ = true;
          }
        }
        if (compose_invalid_) break;
        feds.push_back(f);
      }
      if (!compose_invalid_) {
        compose_config_.federations_.insert(
            compose_config_.federations_.end(), feds.begin(), feds.end());
      }
    }
  }
}

bool ConfigManager::ValidateComposePoolIds(size_t first) {
  const auto &pools = compose_config_.pools_;
  for (size_t i = first; i < pools.size(); ++i) {
    if (pools[i].pool_id_.IsNull()) continue;
    for (size_t j = i + 1; j < pools.size(); ++j) {
      if (pools[j].pool_id_ == pools[i].pool_id_) {
        HLOG(kError,
             "Config: compose pools '{}' ({}) and '{}' ({}) both use pool_id "
             "{}.{}; every pool needs its own id",
             pools[i].pool_name_, pools[i].mod_name_, pools[j].pool_name_,
             pools[j].mod_name_, pools[i].pool_id_.major_,
             pools[i].pool_id_.minor_);
        compose_invalid_ = true;
        compose_config_.pools_.erase(compose_config_.pools_.begin() + first,
                                     compose_config_.pools_.end());
        return false;
      }
    }
  }
  return true;
}

size_t ConfigManager::CalculateMainSegmentSize() const {
  // Explicit (yaml main_segment_size / CLIO_MAIN_SEGMENT_SIZE) wins verbatim.
  if (main_segment_size_ > 0) {
    return main_segment_size_;
  }

  // 0 = auto: the machine's RAM capacity, mirroring the metadata segment. The
  // main segment holds task data (FutureShm, BuddyAllocator metadata) and is
  // an address-space RESERVATION, not an allocation — on Linux it is a sparse
  // memfd that is never pre-faulted, so only pages actually written consume
  // memory, and growing the segment later would invalidate every client's
  // mapping. Reserve big up front so task-data capacity scales with the host
  // instead of hitting the old flat 1 GiB ceiling (issue #727). Safety is
  // enforced downstream at creation time (ipc_manager.cc): clamped to half
  // the cgroup-aware process memory budget, and capped at 1 GiB off Linux,
  // where the segment is a real file (macOS/BSD) or up-front commit charge
  // (Windows) rather than sparse memory.
  //
  // Resolved here rather than at the creation site so that no reader of this
  // value — GetMemorySegmentSize(kMainSegment) included — ever sees a bare
  // 0 sentinel.
  size_t ram = ctp::SystemInfo::GetRamCapacity();
  if (ram == 0) {
    return ctp::Unit<size_t>::Gigabytes(1);  // introspection failed; old default
  }
  return ram;
}

size_t ConfigManager::CalculateMetadataSegmentSize() const {
  // If metadata_segment_size is explicitly set (non-zero), use it
  if (metadata_segment_size_ > 0) {
    return metadata_segment_size_;
  }

  // Default: the machine's RAM capacity. This is an address-space RESERVATION,
  // not an allocation: the segment is sparse and never pre-faulted, so only
  // pages the runtime actually writes consume memory. Sizing the reservation
  // like RAM means metadata capacity scales with the machine instead of hitting
  // an arbitrary fixed ceiling (the old 8 GB default), and growing the segment
  // later is impossible without invalidating every client's mapping — so
  // reserve big up front. Safety is enforced downstream at creation time
  // (ipc_manager.cc): on Linux the request is clamped to half the
  // cgroup-aware process memory budget (containers!), and on non-Linux — where
  // the segment is a real file, not memfd — it is capped at 1 GB.
  size_t ram = ctp::SystemInfo::GetRamCapacity();
  if (ram == 0) {
    return ctp::Unit<size_t>::Gigabytes(8);  // introspection failed; old default
  }
  return ram;
}

size_t ConfigManager::CalculateQueueSegmentSize() const {
  // Queue segment holds TaskQueue and NetQueue ring buffers (ArenaAllocator)
  constexpr size_t BASE_OVERHEAD = 4 * 1024 * 1024;  // 4MB for allocator metadata
  constexpr u32 NUM_PRIORITIES = 2;                   // normal + resumed

  // issue #785: size for the elastic replacements too. Lanes are indexed by
  // worker id (RouteTask resolves GetLane(dest_worker_id, 0)), so a worker
  // spawned later has no lane at all unless one was reserved up front — and a
  // worker with no lane can neither be routed to nor receive redistributed
  // work, which is the constraint that made head-of-line blocking
  // unrecoverable under saturation.
  u32 total_workers = num_threads_ + 1 + GetElasticLaneHeadroom();

  // issue #822: worker lanes are growable (ext_spsc_queue) — queue_depth_ is
  // only their INITIAL capacity. Budget arena space for growth: doubling from
  // queue_depth_ up to GROWTH_CAP consumes < 2*GROWTH_CAP entries per ring
  // total, because the arena is a bump allocator that never reuses the freed
  // smaller generations. This is an address-space reservation, not RAM — the
  // memfd segment only faults pages that are actually written — so we can be
  // generous. A lane that outgrows GROWTH_CAP fails its allocation LOUDLY
  // (allocator throw) instead of silently wedging, which is the intended
  // trade: by then ~128Ki tasks are backed up on one worker and the system
  // is already sick.
  constexpr size_t GROWTH_CAP = 128 * 1024;  // entries per ring
  const size_t depth_budget =
      2 * std::max<size_t>(queue_depth_, GROWTH_CAP);

  // Calculate worker task queues size: TaskQueue with total_workers lanes
  size_t worker_queues_size = TaskQueue::CalculateSize(
      total_workers,      // num_lanes
      NUM_PRIORITIES,     // num_priorities
      depth_budget);      // growth budget per queue (initial depth is queue_depth_)

  // Calculate network queue size: NetQueue with 1 lane, 4 priorities
  size_t net_queue_size = NetQueue::CalculateSize(
      1,                  // num_lanes
      4,                  // num_priorities: SendIn, SendOut, ClientSendTcp, ClientSendIpc
      queue_depth_);      // depth per queue

  return BASE_OVERHEAD + worker_queues_size + net_queue_size;
}

}  // namespace clio::run