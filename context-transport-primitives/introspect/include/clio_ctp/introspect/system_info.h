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

#ifndef CTP_SYSINFO_INFO_H_
#define CTP_SYSINFO_INFO_H_

#include "clio_ctp/constants/macros.h"
#if CTP_ENABLE_PROCFS_SYSINFO
#ifdef __linux__
#include <sys/sysinfo.h>
#endif
#include <unistd.h>
#endif

#include <fstream>
#include <iostream>

#include "clio_ctp/thread/thread_model/thread_model.h"
#include "clio_ctp/util/formatter.h"
#include "clio_ctp/util/singleton.h"

#define CTP_SYSTEM_INFO \
  ctp::LockfreeCrossSingleton<ctp::SystemInfo>::GetInstance()
#define CTP_SYSTEM_INFO_T ctp::SystemInfo *

namespace ctp {

/** Dynamically load shared libraries */
struct SharedLibrary {
  void *handle_ = nullptr;
  // Windows: captured from FormatMessageA on the most recent Load() failure.
  // POSIX: unused (we route GetError() through dlerror() which has its own
  // thread-local string slot).
  std::string error_string_;

  SharedLibrary() = default;
  CTP_DLL SharedLibrary(const std::string &name);
  CTP_DLL ~SharedLibrary();

  // Delete copy operations
  SharedLibrary(const SharedLibrary &) = delete;
  SharedLibrary &operator=(const SharedLibrary &) = delete;

  // Move operations
  CTP_DLL SharedLibrary(SharedLibrary &&other) noexcept;
  CTP_DLL SharedLibrary &operator=(SharedLibrary &&other) noexcept;

  CTP_DLL void Load(const std::string &name);
  CTP_DLL void *GetSymbol(const std::string &name);
  CTP_DLL std::string GetError() const;

  bool IsNull() { return handle_ == nullptr; }
};

/** File wrapper.
 *  windows_fd_ is a Windows HANDLE, but HANDLE is just `void*` — store it as
 *  void* so this header never needs <windows.h> (which would leak Yield/min/max
 *  macros). system_info.cc casts to/from HANDLE where it calls the Win32 API. */
union File {
  int posix_fd_;
  void* windows_fd_;
};

/** Aggregate CPU tick counts from /proc/stat */
struct CpuTimes {
  uint64_t user;
  uint64_t nice;
  uint64_t system;
  uint64_t idle;
  uint64_t iowait;
  uint64_t irq;
  uint64_t softirq;
  uint64_t steal;

  uint64_t TotalActive() const {
    return user + nice + system + irq + softirq + steal;
  }
  uint64_t Total() const { return TotalActive() + idle + iowait; }
};

/** Handle to a child process spawned by SystemInfo::SpawnProcess. Deliberately
 *  platform-opaque so this header pulls in NO OS headers (the project keeps
 *  <windows.h> / <winsock2.h> out of shared headers to avoid macro pollution and
 *  the Winsock1/Winsock2 clash — see issue #476): on Windows win_process /
 *  win_thread hold the process/thread HANDLEs as integers; on POSIX `pid` is the
 *  child pid. Hold one and pass it by reference to IsChildRunning/TerminateChild. */
struct SpawnedProcess {
  int pid = -1;
  uint64_t win_process = 0;
  uint64_t win_thread = 0;
  bool valid = false;
};

/** A unification of certain OS system calls */
class SystemInfo {
 public:
  int pid_;
  int ncpu_;
  int page_size_;
  int uid_;
  int gid_;
  size_t ram_size_;
#if CTP_IS_HOST
  std::vector<size_t> cur_cpu_freq_;
#endif

 public:
  CTP_CROSS_FUN
  SystemInfo() { RefreshInfo(); }

  CTP_CROSS_FUN
  void RefreshInfo() {
#if CTP_IS_HOST
    pid_ = GetPid();
    ncpu_ = GetCpuCount();
    page_size_ = GetPageSize();
    uid_ = GetUid();
    gid_ = GetGid();
    ram_size_ = GetRamCapacity();
    cur_cpu_freq_.resize(ncpu_);
    RefreshCpuFreqKhz();
#endif
  }

  CTP_DLL void RefreshCpuFreqKhz();

  CTP_DLL size_t GetCpuFreqKhz(int cpu);

  CTP_DLL size_t GetCpuMaxFreqKhz(int cpu);

  CTP_DLL size_t GetCpuMinFreqKhz(int cpu);

  CTP_DLL size_t GetCpuMinFreqMhz(int cpu);

  CTP_DLL size_t GetCpuMaxFreqMhz(int cpu);

  CTP_DLL void SetCpuFreqMhz(int cpu, size_t cpu_freq_mhz);

  CTP_DLL void SetCpuFreqKhz(int cpu, size_t cpu_freq_khz);

  CTP_DLL void SetCpuMinFreqKhz(int cpu, size_t cpu_freq_khz);

  CTP_DLL void SetCpuMaxFreqKhz(int cpu, size_t cpu_freq_khz);

  CTP_DLL static int GetCpuCount();

  /**
   * CPUs this process may run on: the affinity mask on Linux (so taskset,
   * cpusets and container cpu pins count), the active logical CPUs on macOS,
   * and GetCpuCount() elsewhere.
   * @return the usable CPU count, at least 1
   */
  CTP_DLL static int GetUsableCpuCount();

  CTP_DLL static int GetPageSize();

  CTP_DLL static int GetTid();

  CTP_DLL static int GetPid();

  CTP_DLL static int GetUid();

  CTP_DLL static int GetGid();

  /**
   * Whether open(2) flags ask for synchronous writes (O_SYNC / O_DSYNC).
   * Always false where the platform has no such flags.
   */
  CTP_DLL static bool IsSyncOpenFlags(int flags);

  CTP_DLL static size_t GetRamCapacity();

  CTP_DLL static size_t GetRamAvailable();

  /**
   * The memory this process may actually use: the cgroup limit when running
   * in a container, physical RAM otherwise; 0 when neither is known.
   *
   * GetRamCapacity() reports the HOST's physical memory even inside a
   * container, so sizing a shared-memory reservation off that number
   * over-commits badly in CI images and constrained deployments. This is the
   * shared basis for sizing/clamping the runtime's shm segments (issues #783,
   * #727).
   */
  CTP_DLL static size_t GetProcessMemoryBudget();

  /**
   * Parse one cgroup memory-limit file (cgroup v2 memory.max or cgroup v1
   * memory.limit_in_bytes).
   *
   * @param path file to read
   * @return the limit in bytes; 0 when the file is missing, unreadable, not a
   *         number, "max", or the cgroup v1 "unlimited" sentinel
   */
  CTP_DLL static size_t ReadMemoryLimitFile(const std::string &path);

  CTP_DLL static CpuTimes GetCpuTimes();

  static float ComputeCpuUtilization(const CpuTimes &prev,
                                     const CpuTimes &curr) {
    uint64_t total_d = curr.Total() - prev.Total();
    if (total_d == 0) return 0.0f;
    uint64_t active_d = curr.TotalActive() - prev.TotalActive();
    return static_cast<float>(active_d) / static_cast<float>(total_d) * 100.0f;
  }

  CTP_DLL static void YieldThread();

  CTP_DLL static bool CreateTls(ThreadLocalKey &key, void *data);

  CTP_DLL static bool SetTls(const ThreadLocalKey &key, void *data);

  CTP_DLL static void *GetTls(const ThreadLocalKey &key);

  CTP_DLL static bool CreateNewSharedMemory(File &fd, const std::string &name,
                                             size_t size);

  CTP_DLL static bool OpenSharedMemory(File &fd, const std::string &name);

  CTP_DLL static void CloseSharedMemory(File &file);

  /** True if a shared-memory segment named `name` currently exists.
   *  A cheap open-then-close probe (no mapping); used to detect whether a
   *  same-host runtime is present without fully attaching. */
  CTP_DLL static bool SharedMemoryExists(const std::string &name);

  CTP_DLL static void DestroySharedMemory(const std::string &name);

  /** Why the last CreateNewSharedMemory/OpenSharedMemory call failed.
   *
   *  Callers used to report this as strerror(errno), which is right on POSIX
   *  and meaningless on Windows: the Win32 shared-memory calls do not set
   *  errno, so a commit-limit failure (ERROR_COMMITMENT_LIMIT) was reported as
   *  whatever errno happened to hold -- in practice "Resource temporarily
   *  unavailable", which points at the wrong problem entirely. */
  CTP_DLL static std::string GetLastSharedMemoryError();

  CTP_DLL static void *MapPrivateMemory(size_t size);

  CTP_DLL static void *MapSharedMemory(const File &fd, size_t size, i64 off);

  CTP_DLL static void UnmapMemory(void *ptr, size_t size);

  /**
   * Bulk-fault the pages of [addr, addr+size) for WRITING, so a subsequent
   * memcpy into the range takes no per-4KB page-fault round trips (measured
   * ~7.6us/fault under WSL2 — first-touch faulting turned 10.6 GB/s of RAM
   * bdev placement into 0.5 GB/s).
   *
   * ADVISORY: correctness never depends on this call — untouched pages
   * demand-fault exactly as before, so any failure path may simply return.
   * Platform behavior:
   *  - Linux:   madvise(MADV_POPULATE_WRITE) (kernel >= 5.14), which
   *             populates in-kernel at a fraction of the per-#PF cost;
   *             older kernels fall back to the write-touch loop.
   *  - Windows: PrefetchVirtualMemory to bring the range resident in bulk.
   *  - macOS:   write-touch loop (no populate API); still batches the
   *             faults at a controlled point instead of inside the copy.
   * The fallback is TouchPages (an atomic same-value compare-exchange per
   * page), which preserves contents even while other threads write the range.
   *
   * @param addr Start of the range (any alignment; internally page-aligned).
   * @param size Bytes to populate.
   * @return True if a bulk populate mechanism (or the touch loop) ran;
   *         false only for a null/empty range.
   */
  CTP_DLL static bool BulkFault(void *addr, size_t size);

  /**
   * BulkFault for a large range that is needed at once, by several threads of
   * its own. Mapping new pages mostly clears them: one thread takes about
   * 0.6 s per GiB, four a third of that, and more than four gain nothing.
   * Returns when every page is mapped.
   * @param addr Start of the range (any alignment; internally page-aligned).
   * @param size Bytes to populate.
   * @return As BulkFault.
   */
  CTP_DLL static bool BulkFaultParallel(void *addr, size_t size);

  /**
   * Fault every page of [addr, addr+size) for writing by an atomic
   * compare-exchange of one byte per page with its own value: BulkFault's
   * portable fallback (the macOS path). Safe on a range other threads are writing concurrently -- unlike
   * a plain `p[i] = p[i]`, whose load and store a concurrent write can fall
   * between, losing that write.
   * @param addr Start of the range (any alignment; internally page-aligned).
   * @param size Bytes to fault.
   */
  CTP_DLL static void TouchPages(void *addr, size_t size);

  CTP_DLL static void *AlignedAlloc(size_t alignment, size_t size);

  /** Free memory returned by AlignedAlloc. POSIX accepts plain free()
   *  for aligned_alloc() pointers, but Windows _aligned_malloc() requires
   *  the matching _aligned_free() — using free() corrupts the CRT heap. */
  CTP_DLL static void AlignedFree(void *ptr);

  CTP_DLL static std::string Getenv(
      const char *name, size_t max_size = ctp::Unit<size_t>::Megabytes(1));

  static std::string Getenv(
      const std::string &name,
      size_t max_size = ctp::Unit<size_t>::Megabytes(1)) {
    return Getenv(name.c_str(), max_size);
  }

  CTP_DLL static void Setenv(const char *name, const std::string &value,
                              int overwrite);

  CTP_DLL static void Unsetenv(const char *name);

  /**
   * Convert a Win32 verbatim path to its ordinary form.
   *
   * A verbatim path ("\\?\C:\dir", "\\?\UNC\server\share") reaches the kernel
   * unparsed, so a '/' that the runtime appends when it builds a file name
   * becomes an invalid character and every open on it fails (#1356). Such a
   * path is rewritten as "C:\dir" or "\\server\share". Other paths, and every
   * path on non-Windows platforms, are returned unchanged.
   *
   * @param path path as given by a user, an environment variable or a config
   * @return the path without a verbatim prefix
   */
  CTP_DLL static std::string NormalizePath(const std::string &path);

  /** Get the per-user clio tmp directory path (/tmp/clio_$USER) */
  CTP_DLL static std::string GetMemfdDir();

  /** Get the full path for a named file in the memfd directory */
  CTP_DLL static std::string GetMemfdPath(const std::string &name);

  /** State of the per-user memfd directory, see CheckMemfdDir(). */
  enum class MemfdDirState {
    kPrivate,  ///< a real directory owned by this user, writable by no one else
    kMissing,  ///< does not exist yet
    kUnsafe,   ///< exists, but is a link, another user's, or writable by others
  };

  /**
   * Whether the per-user memfd directory can be used.
   *
   * The directory holds the segment links, the IPC socket and the runtime pid
   * record. Under /tmp its name is predictable, so another account can create
   * it first. A directory that is a symbolic link, belongs to another user, or
   * that a group or other users can write is reported as kUnsafe; another
   * account could replace the entries in it.
   */
  CTP_DLL static MemfdDirState CheckMemfdDir();

  /**
   * Create the per-user memfd directory if needed (mode 0700) and check it.
   * @return true when the directory is kPrivate; false otherwise, after
   * logging which directory and why to stderr
   */
  CTP_DLL static bool EnsureMemfdDir();

  CTP_DLL static bool IsProcessAlive(int pid);

  /**
   * Will process `pid` never run again? Unlike !IsProcessAlive, true also for a
   * zombie (ended, but its parent has not waited for it) and, given
   * `seen_ticks`, for a pid that now names a later process. False while any
   * thread is left, even if the main one has ended.
   * @param pid the process
   * @param seen_ticks a GetBootTicks() value from when the process was known to
   * have existed; 0 = no such check
   * @return true when it is gone. Off Linux, only what IsProcessAlive can tell.
   */
  CTP_DLL static bool IsProcessGone(int pid, unsigned long long seen_ticks = 0);

  /**
   * Time since boot in the clock ticks /proc uses for process start times.
   * @return the ticks; 0 off Linux
   */
  CTP_DLL static unsigned long long GetBootTicks();

  /** Local hostname (best-effort, empty on failure). */
  CTP_DLL static std::string GetHostname();

  /** User's home directory (HOME on POSIX, USERPROFILE on Windows).
   *  Returns empty string if neither is set. */
  CTP_DLL static std::string GetHomeDir();

  /** Set the calling thread's name (best-effort; truncated to OS limits). */
  CTP_DLL static void SetCurrentThreadName(const std::string &name);

  /** Total CPU time (user + kernel) consumed by the calling thread, in
   *  nanoseconds. POSIX uses clock_gettime(CLOCK_THREAD_CPUTIME_ID),
   *  Windows uses GetThreadTimes. Returns 0 on platforms without thread
   *  CPU-time support. */
  CTP_DLL static uint64_t ThreadCpuTimeNs();

  /** Terminate the calling process immediately on platforms that need it,
   *  skipping C++ static destructors, atexit handlers, and CRT cleanup.
   *  Windows: TerminateProcess(exit_code) — used to dodge the libzmq
   *  teardown abort that fires during ZMQ destructor unwind on Windows.
   *  POSIX: no-op (returns) so static destructors, leak sanitizers, and
   *  coverage instrumentation can finish normally.
   *
   *  Call sites should follow with `return exit_code;` so the Linux path
   *  has a normal-return out of main(). This API is deliberately NOT
   *  marked [[noreturn]] — its no-op behaviour on Linux means it can
   *  fall through. */
  CTP_DLL static void TerminateProcessNow(int exit_code);

  /** Spawn `exe` as a child process with arguments `args` (which do NOT include
   *  argv[0] — `exe` is prepended). The child's stdout AND stderr are redirected
   *  (truncated) to `log_path`. When `detached` is true the child is spawned with
   *  NO controlling console/terminal (Windows: DETACHED_PROCESS |
   *  CREATE_NEW_PROCESS_GROUP; POSIX: POSIX_SPAWN_SETSID) — the console-less spawn
   *  from issue #721. Returns a handle whose `valid` is false on failure.
   *  Cross-platform so callers (e.g. the test RuntimeServer) need no OS headers. */
  CTP_DLL static SpawnedProcess SpawnProcess(const std::string &exe,
                                             const std::vector<std::string> &args,
                                             const std::string &log_path,
                                             bool detached = false);

  /** True while a child spawned by SpawnProcess is still running. On POSIX this
   *  reaps the child if it has exited (so the caller sees it stop); TerminateChild
   *  tolerates an already-reaped child. */
  CTP_DLL static bool IsChildRunning(const SpawnedProcess &proc);

  /** Stop and reap a child spawned by SpawnProcess. POSIX: SIGTERM, wait up to
   *  `grace_ms`, then SIGKILL — so the child runs its graceful shutdown / atexit
   *  handlers (e.g. the daemon's ServerFinalize leak report) before being forced.
   *  Windows: TerminateProcess. Idempotent; marks `proc` invalid. */
  CTP_DLL static void TerminateChild(SpawnedProcess &proc, int grace_ms = 5000);

  /** Wait for a child spawned by SpawnProcess to exit and collect its exit
   *  code. A child still running at the deadline is killed and reported as a
   *  failure, so a hung child cannot hang its caller. Marks `proc` invalid.
   *  @param proc the child
   *  @param timeout_ms how long to wait before killing it
   *  @param exit_code out: the exit code (unchanged if the child did not
   *         exit normally)
   *  @return true if the child exited on its own (not killed, not signalled) */
  CTP_DLL static bool WaitForChild(SpawnedProcess &proc, int timeout_ms,
                                   int *exit_code);

  /** Absolute path of the running executable ("" if unknown). Lets a test
   *  re-launch itself to run a phase in a fresh process. */
  CTP_DLL static std::string GetExecutablePath();

  /** Which file a path names: device + file number (POSIX st_dev/st_ino,
   *  Windows volume serial + file index). Equal identities mean the same
   *  file even across renames; a deleted-and-recreated file differs. */
  struct FileIdentity {
    uint64_t device = 0;  ///< filesystem / volume
    uint64_t file = 0;    ///< inode / file index on it
    bool operator==(const FileIdentity &o) const {
      return device == o.device && file == o.file;
    }
    bool operator!=(const FileIdentity &o) const { return !(*this == o); }
  };

  /** Identity of the file `path` names now.
   *  @param path the file
   *  @param id out: its identity
   *  @return false when the path does not exist or cannot be queried */
  CTP_DLL static bool GetFileIdentity(const std::string &path,
                                      FileIdentity *id);

  /** Ignore the file-size-limit signal (POSIX SIGXFSZ), so a write past the
   *  limit fails with EFBIG instead of killing the process. The disposition
   *  is inherited by children spawned afterwards. No-op on Windows. */
  CTP_DLL static void IgnoreFileSizeSignal();

  /** Set another process's soft file-size limit (RLIMIT_FSIZE), keeping its
   *  hard limit. Linux only (prlimit); returns false elsewhere.
   *  @param pid the process
   *  @param soft_bytes the new soft limit in bytes
   *  @param prev_soft out (optional): the soft limit it replaced
   *  @return true on success */
  CTP_DLL static bool SetProcessFileSizeLimit(int pid, uint64_t soft_bytes,
                                              uint64_t *prev_soft = nullptr);

  /** Sleep for `us` microseconds at the platform's best available precision.
   *  Windows uses a one-shot high-resolution waitable timer
   *  (CREATE_WAITABLE_TIMER_HIGH_RESOLUTION) for sub-millisecond accuracy
   *  instead of std::this_thread::sleep_for, which rounds up to the ~1-15.6ms
   *  system tick; POSIX uses nanosleep. The Win32 timer API is confined to
   *  system_info.cc so <windows.h> never leaks into headers. us == 0 returns
   *  immediately. */
  CTP_DLL static void SleepForUs(size_t us);

  /** Windows: raise this process's timer-interrupt resolution when the env
   *  var CLIO_WIN_TIMER_MS is set (e.g. 1 -> timeBeginPeriod(1)). No-op
   *  elsewhere or when unset. Diagnostic/workaround for tick-quantized
   *  timeout waits (issue #768); per-process since Windows 10 2004. */
  CTP_DLL static void RequestTimerResolutionFromEnv();

  /** IPv4/IPv6 addresses bound to local interfaces (loopback included). */
  CTP_DLL static std::vector<std::string> GetLocalInterfaceIps();

  /** Resolve a hostname/IP literal to a list of IP strings (best-effort). */
  CTP_DLL static std::vector<std::string> ResolveHostname(
      const std::string &host);

  /** List non-special entries of a directory ("." and ".." filtered out). */
  CTP_DLL static std::vector<std::string> ListDirectory(
      const std::string &path);

  /** Remove a file (returns true on success). */
  CTP_DLL static bool RemoveFile(const std::string &path);

  CTP_DLL static std::string GetModuleDirectory();

  /** Directory of the shared library containing the given symbol. */
  CTP_DLL static std::string GetModuleDirectoryFor(void *symbol);

  /**
   * Resolved path of the shared library (or executable) that contains the
   * given symbol.
   * @param symbol Address of a function or object
   * @return The canonical file path, or "" if it cannot be determined
   */
  CTP_DLL static std::string GetModulePathFor(void *symbol);

  /// @brief Retrieves storage device hardware health statistics.
  CTP_DLL static std::string GetDeviceHealthStats(const std::string &path);

  /// @brief Derive the drive type ("hdd" or "ssd") from a pool/drive name.
  /// A name containing the substring "hdd" (case-insensitive) is treated as
  /// spinning disk; everything else defaults to "ssd". Extracted as a pure,
  /// side-effect-free helper so the routing decision is unit-testable without
  /// standing up the runtime.
  CTP_DLL static std::string DeriveDriveType(const std::string &pool_name);

  /// @brief Predicts drive failure by POSTing health metrics to a local
  /// prediction server (Poco::Net HTTP). The endpoint is overridable via the
  /// CLIO_PREDICT_URL environment variable (default: the Docker-host address
  /// http://host.docker.internal:8000/predict/auto). Degrades gracefully: any
  /// transport failure — or a build without Poco — returns a JSON object
  /// ("{}" or {"error": ...}), never throws, and is bounded by a short timeout.
  CTP_DLL static std::string PredictDriveFailure(const std::string &drive_type, const std::string &health_json, const std::string &drive_id);

  CTP_DLL static std::string GetLibrarySearchPathVar();

  CTP_DLL static char GetPathListSeparator();

  CTP_DLL static std::string GetSharedLibExtension();

  /** Name of a shared library that's universally available on this OS
   *  and exports the standard libm math symbols (sin/cos/tan/...). Used
   *  by the cross-platform SharedLibrary smoke tests so they don't have
   *  to compile-switch on the library name. POSIX: "libm.so.6";
   *  Windows: "ucrtbase.dll" (UCRT exports the C math entry points). */
  CTP_DLL static std::string GetMathLibraryName();

};

}  // namespace ctp

#undef WIN32_LEAN_AND_MEAN

#endif  // CTP_SYSINFO_INFO_H_
