/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 */

#include <clio_cae/core/factory/http_fetch.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <process.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>

namespace clio::cae::core {

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

long EnvLong(const char *name, long dflt, long lo, long hi) {
  const char *v = std::getenv(name);
  if (v == nullptr || *v == '\0') return dflt;
  char *end = nullptr;
  long x = std::strtol(v, &end, 10);
  if (end == v) return dflt;
  return std::max(lo, std::min(hi, x));
}

// --------------------------------------------------------------------------
// Child processes (curl, wget) and the output file: the only platform-specific
// code of the engine. Both halves offer the same functions:
//
//   SpawnChild       start an executable with `args`, `config` on its stdin
//   ReadOut          read its stdout (0 at end of stream, -1 on error)
//   KillChild        stop it early
//   ReapChild        wait for it and return its exit code
//   OutFile          a file written at explicit offsets from several threads
//   PrivateTempFile  a file only this user can read, removed on destruction
// --------------------------------------------------------------------------

#ifdef _WIN32

/** A running child: its process handle and the read end of its stdout. */
struct ChildProc {
  HANDLE proc = nullptr;
  HANDLE out = nullptr;
};

/** The text of a Win32 error code, without the trailing line break. */
std::string WinErrorText(DWORD e) {
  char *msg = nullptr;
  DWORD n = FormatMessageA(
      FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
          FORMAT_MESSAGE_IGNORE_INSERTS,
      nullptr, e, 0, reinterpret_cast<char *>(&msg), 0, nullptr);
  std::string s = n > 0 && msg ? std::string(msg, n) : std::string();
  if (msg) LocalFree(msg);
  while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' '))
    s.pop_back();
  return s.empty() ? "error " + std::to_string(e) : s;
}

/** UTF-8 to UTF-16, for the wide Win32 APIs. */
std::wstring Widen(const std::string &s) {
  if (s.empty()) return std::wstring();
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()),
                              nullptr, 0);
  std::wstring w(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()),
                      w.data(), n);
  return w;
}

/** UTF-16 to UTF-8. */
std::string Narrow(const std::wstring &w) {
  if (w.empty()) return std::string();
  int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                              nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                      s.data(), n, nullptr, nullptr);
  return s;
}

/**
 * Quote one argument so that the child's CommandLineToArgvW yields it back
 * unchanged (backslashes before a quote are doubled, quotes escaped).
 */
std::wstring QuoteArg(const std::wstring &a) {
  if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos)
    return a;
  std::wstring out = L"\"";
  size_t backslashes = 0;
  for (wchar_t c : a) {
    if (c == L'\\') {
      ++backslashes;
      continue;
    }
    if (c == L'"') {
      out.append(backslashes * 2 + 1, L'\\');
    } else {
      out.append(backslashes, L'\\');
    }
    out += c;
    backslashes = 0;
  }
  out.append(backslashes * 2, L'\\');
  return out + L"\"";
}

/**
 * An anonymous pipe. `child_end` (the read or the write end) stays
 * inheritable for the child; the other end is this process's alone.
 */
bool MakePipe(HANDLE *rd, HANDLE *wr, bool child_reads, std::string *err) {
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  if (!CreatePipe(rd, wr, &sa, 0)) {
    *err = "pipe: " + WinErrorText(GetLastError());
    return false;
  }
  SetHandleInformation(child_reads ? *wr : *rd, HANDLE_FLAG_INHERIT, 0);
  return true;
}

/**
 * Start `exe` with `args`; the child's stdin is `in`, its stdout `out`, its
 * stderr this process's. Only those handles are inherited: several threads
 * spawn children at once, and a stray copy of another child's stdin pipe
 * would keep that child waiting for end of file on `-K -`.
 */
bool StartProcess(const std::string &exe, const std::vector<std::string> &args,
                  HANDLE in, HANDLE out, HANDLE *proc, std::string *err) {
  std::wstring cmd = QuoteArg(Widen(exe));
  for (const auto &a : args) cmd += L" " + QuoteArg(Widen(a));
  std::vector<wchar_t> line(cmd.begin(), cmd.end());
  line.push_back(L'\0');

  HANDLE inherit[3] = {in, out, nullptr};
  DWORD count = 2;
  HANDLE herr = GetStdHandle(STD_ERROR_HANDLE);
  DWORD flags = 0;
  if (herr != nullptr && herr != INVALID_HANDLE_VALUE &&
      GetHandleInformation(herr, &flags) && (flags & HANDLE_FLAG_INHERIT)) {
    inherit[count++] = herr;
  } else {
    herr = nullptr;
  }
  SIZE_T size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
  std::vector<char> attr(size);
  auto *list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr.data());
  if (!InitializeProcThreadAttributeList(list, 1, 0, &size) ||
      !UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                 inherit, count * sizeof(HANDLE), nullptr,
                                 nullptr)) {
    *err = "process attributes: " + WinErrorText(GetLastError());
    return false;
  }
  STARTUPINFOEXW si{};
  si.StartupInfo.cb = sizeof si;
  si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  si.StartupInfo.hStdInput = in;
  si.StartupInfo.hStdOutput = out;
  si.StartupInfo.hStdError = herr;
  si.lpAttributeList = list;
  PROCESS_INFORMATION pi{};
  BOOL ok = CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE,
                           CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                           nullptr, nullptr, &si.StartupInfo, &pi);
  DWORD e = ok ? 0 : GetLastError();
  DeleteProcThreadAttributeList(list);
  if (!ok) {
    *err = "cannot run " + exe + ": " + WinErrorText(e);
    return false;
  }
  CloseHandle(pi.hThread);
  *proc = pi.hProcess;
  return true;
}

/**
 * Start `exe` with `args`, feed `config` to its stdin (curl reads -K -), and
 * keep its stdout. stderr is inherited, so the child's own error messages
 * land in the caller's log.
 */
bool SpawnChild(const std::string &exe, const std::vector<std::string> &args,
                const std::string &config, ChildProc *p, std::string *err) {
  HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
  if (!MakePipe(&in_r, &in_w, true, err)) return false;
  if (!MakePipe(&out_r, &out_w, false, err)) {
    CloseHandle(in_r);
    CloseHandle(in_w);
    return false;
  }
  HANDLE proc = nullptr;
  bool ok = StartProcess(exe, args, in_r, out_w, &proc, err);
  CloseHandle(in_r);
  CloseHandle(out_w);
  if (!ok) {
    CloseHandle(in_w);
    CloseHandle(out_r);
    return false;
  }
  // The config is a few hundred bytes, well under a pipe's buffer, so this
  // write does not wait for the child. A broken pipe (child already gone)
  // shows up as its failure when the caller reaps it.
  size_t off = 0;
  while (off < config.size()) {
    DWORD n = 0;
    if (!WriteFile(in_w, config.data() + off,
                   static_cast<DWORD>(config.size() - off), &n, nullptr))
      break;
    off += n;
  }
  CloseHandle(in_w);
  p->proc = proc;
  p->out = out_r;
  return true;
}

/** Bytes read from the child's stdout; 0 at end of stream, -1 on error. */
int64_t ReadOut(ChildProc *p, char *buf, size_t n) {
  DWORD got = 0;
  DWORD want = static_cast<DWORD>(std::min<size_t>(n, 1u << 30));
  if (!ReadFile(p->out, buf, want, &got, nullptr)) {
    return GetLastError() == ERROR_BROKEN_PIPE ? 0 : -1;
  }
  return static_cast<int64_t>(got);
}

void KillChild(ChildProc *p) {
  if (p->proc) TerminateProcess(p->proc, 1);
}

/** Wait for the child; returns its exit code (-1 when it cannot be read). */
int ReapChild(ChildProc *p) {
  if (p->out) {
    CloseHandle(p->out);
    p->out = nullptr;
  }
  if (!p->proc) return -1;
  WaitForSingleObject(p->proc, INFINITE);
  DWORD code = 0;
  int rc = GetExitCodeProcess(p->proc, &code) ? static_cast<int>(code) : -1;
  CloseHandle(p->proc);
  p->proc = nullptr;
  return rc;
}

/** The download's output file, written at explicit offsets by the streams. */
class OutFile {
 public:
  ~OutFile() {
    if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
  }

  /** Create or truncate `path` for writing. */
  bool Open(const std::string &path, std::string *err) {
    h_ = CreateFileW(Widen(path).c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                     nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_ == INVALID_HANDLE_VALUE) {
      *err = "open " + path + ": " + WinErrorText(GetLastError());
      return false;
    }
    return true;
  }

  /** Set the file's length to `size` bytes. */
  bool Truncate(uint64_t size, std::string *err) {
    LARGE_INTEGER li;
    li.QuadPart = static_cast<LONGLONG>(size);
    if (!SetFilePointerEx(h_, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h_)) {
      *err = "truncate: " + WinErrorText(GetLastError());
      return false;
    }
    return true;
  }

  /** Write all `n` bytes at offset `off`. */
  bool PWrite(uint64_t off, const char *data, size_t n, std::string *why) {
    size_t w = 0;
    while (w < n) {
      OVERLAPPED ov{};
      const uint64_t pos = off + w;
      ov.Offset = static_cast<DWORD>(pos);
      ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
      DWORD k = 0;
      DWORD want = static_cast<DWORD>(std::min<size_t>(n - w, 1u << 30));
      if (!WriteFile(h_, data + w, want, &k, &ov)) {
        *why = "write: " + WinErrorText(GetLastError());
        return false;
      }
      w += k;
    }
    return true;
  }

  /** Close the file; false when the close itself fails. */
  bool Close(std::string *err) {
    HANDLE h = h_;
    h_ = INVALID_HANDLE_VALUE;
    if (!CloseHandle(h)) {
      *err = "close: " + WinErrorText(GetLastError());
      return false;
    }
    return true;
  }

 private:
  HANDLE h_ = INVALID_HANDLE_VALUE;
};

/**
 * A temporary file holding `text`, removed when this object goes out of
 * scope. It lives in the user's temporary directory, which Windows keeps
 * private to the user, and is created exclusively (CREATE_NEW).
 */
class PrivateTempFile {
 public:
  /**
   * @param text bytes to write
   * @param err  set on failure; path() is then ""
   */
  PrivateTempFile(const std::string &text, std::string *err) {
    wchar_t dir[MAX_PATH + 1];
    DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH) {
      *err = "temporary directory: " + WinErrorText(GetLastError());
      return;
    }
    static std::atomic<unsigned> seq{0};
    HANDLE h = INVALID_HANDLE_VALUE;
    std::string path;
    for (int attempt = 0; attempt < 100 && h == INVALID_HANDLE_VALUE; ++attempt) {
      path = Narrow(dir) + "cae_http_" + std::to_string(_getpid()) + "_" +
             std::to_string(GetCurrentThreadId()) + "_" +
             std::to_string(seq.fetch_add(1)) + ".tmp";
      h = CreateFileW(Widen(path).c_str(), GENERIC_WRITE, 0, nullptr,
                      CREATE_NEW, FILE_ATTRIBUTE_TEMPORARY, nullptr);
      if (h == INVALID_HANDLE_VALUE && GetLastError() != ERROR_FILE_EXISTS) {
        *err = "create " + path + ": " + WinErrorText(GetLastError());
        return;
      }
    }
    if (h == INVALID_HANDLE_VALUE) {
      *err = "cannot create a temporary file in " + Narrow(dir);
      return;
    }
    path_ = path;
    size_t off = 0;
    while (off < text.size()) {
      DWORD k = 0;
      if (!WriteFile(h, text.data() + off,
                     static_cast<DWORD>(text.size() - off), &k, nullptr)) {
        *err = "write " + path_ + ": " + WinErrorText(GetLastError());
        break;
      }
      off += k;
    }
    CloseHandle(h);
    if (off < text.size()) {
      DeleteFileW(Widen(path_).c_str());
      path_.clear();
    }
  }
  ~PrivateTempFile() {
    if (!path_.empty()) DeleteFileW(Widen(path_).c_str());
  }
  PrivateTempFile(const PrivateTempFile &) = delete;
  PrivateTempFile &operator=(const PrivateTempFile &) = delete;

  /** Path of the file, or "" if it could not be created. */
  const std::string &path() const { return path_; }

 private:
  std::string path_;
};

#else  // POSIX

/** A running child: its pid and the read end of its stdout. */
struct ChildProc {
  pid_t pid = -1;
  int out = -1;
};

/** pipe() with both ends close-on-exec, atomically where the OS allows. */
int PipeCloexec(int fds[2]) {
#ifdef __linux__
  return ::pipe2(fds, O_CLOEXEC);
#else
  if (::pipe(fds) != 0) return -1;
  ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
  ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);
  return 0;
#endif
}

/**
 * Start `exe` with `args`, feed `config` to its stdin (curl reads -K -), and
 * keep its stdout. stderr is inherited, so the child's own error messages
 * land in the caller's log. posix_spawn, not fork: the runtime process is
 * large and multithreaded.
 */
bool SpawnChild(const std::string &exe, const std::vector<std::string> &args,
                const std::string &config, ChildProc *p, std::string *err) {
  int in[2], out[2];
  if (PipeCloexec(in) != 0) {
    *err = std::string("pipe: ") + std::strerror(errno);
    return false;
  }
  if (PipeCloexec(out) != 0) {
    *err = std::string("pipe: ") + std::strerror(errno);
    ::close(in[0]);
    ::close(in[1]);
    return false;
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_adddup2(&fa, in[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&fa, out[1], STDOUT_FILENO);

  std::vector<char *> argv;
  argv.push_back(const_cast<char *>(exe.c_str()));
  for (const auto &a : args) argv.push_back(const_cast<char *>(a.c_str()));
  argv.push_back(nullptr);

  pid_t pid = -1;
  int rc = posix_spawnp(&pid, exe.c_str(), &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  ::close(in[0]);
  ::close(out[1]);
  if (rc != 0) {
    *err = "cannot run " + exe + ": " + std::strerror(rc);
    ::close(in[1]);
    ::close(out[0]);
    return false;
  }
  // The config is a few hundred bytes, well under a pipe's buffer, so this
  // write does not wait for the child. EPIPE (child already gone) shows up as
  // its failure when the caller reaps it.
  size_t off = 0;
  while (off < config.size()) {
    ssize_t n = ::write(in[1], config.data() + off, config.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    off += static_cast<size_t>(n);
  }
  ::close(in[1]);
  p->pid = pid;
  p->out = out[0];
  return true;
}

/** Bytes read from the child's stdout; 0 at end of stream, -1 on error. */
int64_t ReadOut(ChildProc *p, char *buf, size_t n) {
  ssize_t k;
  do {
    k = ::read(p->out, buf, n);
  } while (k < 0 && errno == EINTR);
  return static_cast<int64_t>(k);
}

void KillChild(ChildProc *p) {
  if (p->pid > 0) ::kill(p->pid, SIGTERM);
}

/** Reap the child; returns its exit code (or 128 + signal, -1 on error). */
int ReapChild(ChildProc *p) {
  if (p->out >= 0) {
    ::close(p->out);
    p->out = -1;
  }
  int status = 0;
  pid_t r;
  do {
    r = ::waitpid(p->pid, &status, 0);
  } while (r < 0 && errno == EINTR);
  p->pid = -1;
  if (r < 0) return -1;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return -1;
}

/** The download's output file, written at explicit offsets by the streams. */
class OutFile {
 public:
  ~OutFile() {
    if (fd_ >= 0) ::close(fd_);
  }

  /** Create or truncate `path` for writing. */
  bool Open(const std::string &path, std::string *err) {
    fd_ = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
    if (fd_ < 0) {
      *err = "open " + path + ": " + std::strerror(errno);
      return false;
    }
    return true;
  }

  /** Set the file's length to `size` bytes. */
  bool Truncate(uint64_t size, std::string *err) {
    if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
      *err = std::string("ftruncate: ") + std::strerror(errno);
      return false;
    }
    return true;
  }

  /** Write all `n` bytes at offset `off`. */
  bool PWrite(uint64_t off, const char *data, size_t n, std::string *why) {
    size_t w = 0;
    while (w < n) {
      ssize_t k = ::pwrite(fd_, data + w, n - w, static_cast<off_t>(off + w));
      if (k < 0) {
        if (errno == EINTR) continue;
        *why = std::string("write: ") + std::strerror(errno);
        return false;
      }
      w += static_cast<size_t>(k);
    }
    return true;
  }

  /** Close the file; false when the close itself fails. */
  bool Close(std::string *err) {
    int fd = fd_;
    fd_ = -1;
    if (::close(fd) != 0) {
      // LCOV_EXCL_START: close() of a regular file only fails on a deferred
      // write-back error (NFS, a full quota) that a unit test cannot provoke.
      *err = std::string("close: ") + std::strerror(errno);
      return false;
      // LCOV_EXCL_STOP
    }
    return true;
  }

 private:
  int fd_ = -1;
};

/**
 * A private temporary file holding `text`, removed when this object goes out
 * of scope. mkstemp creates it 0600, so other users cannot read the secrets a
 * wgetrc holds.
 */
class PrivateTempFile {
 public:
  /**
   * @param text bytes to write
   * @param err  set on failure; path() is then ""
   */
  PrivateTempFile(const std::string &text, std::string *err) {
    const char *tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                       "/cae_http_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    if (fd < 0) {
      *err = "mkstemp " + tmpl + ": " + std::strerror(errno);
      return;
    }
    path_ = buf.data();
    size_t off = 0;
    while (off < text.size()) {
      ssize_t n = ::write(fd, text.data() + off, text.size() - off);
      if (n < 0 && errno == EINTR) continue;
      if (n < 0) {
        *err = "write " + path_ + ": " + std::strerror(errno);
        break;
      }
      off += static_cast<size_t>(n);
    }
    ::close(fd);
    if (off < text.size()) {
      ::unlink(path_.c_str());
      path_.clear();
    }
  }
  ~PrivateTempFile() {
    if (!path_.empty()) ::unlink(path_.c_str());
  }
  PrivateTempFile(const PrivateTempFile &) = delete;
  PrivateTempFile &operator=(const PrivateTempFile &) = delete;

  /** Path of the file, or "" if it could not be created. */
  const std::string &path() const { return path_; }

 private:
  std::string path_;
};

#endif  // _WIN32

// --------------------------------------------------------------------------
// Portable helpers
// --------------------------------------------------------------------------

/** Remove a file if it exists; errors are ignored (cleanup paths). */
void RemoveFile(const std::string &path) {
  std::error_code ec;
  fs::remove(fs::path(path), ec);
}

/** Replace `to` with `from`; "" on success, else why not. */
std::string RenameFile(const std::string &from, const std::string &to) {
  std::error_code ec;
  fs::rename(fs::path(from), fs::path(to), ec);
  return ec ? "rename to " + to + ": " + ec.message() : std::string();
}

/** The directory part of a path, "" when there is none. */
std::string ParentDir(const std::string &path) {
  return fs::path(path).parent_path().string();
}

std::string CurlExitText(int code) {
  switch (code) {
    case 0: return "ok";
    case 6: return "curl 6: could not resolve host (proxy settings?)";
    case 7: return "curl 7: could not connect";
    case 18: return "curl 18: transfer ended short";
    case 22: return "curl 22: HTTP error (>= 400)";
    case 28: return "curl 28: timed out or too slow";
    case 35: return "curl 35: TLS handshake failed";
    case 52: return "curl 52: empty reply";
    case 56: return "curl 56: connection reset while receiving";
    case 63: return "curl 63: larger than --max-filesize";
    default: return "curl exit " + std::to_string(code);
  }
}

/** Escape a value for a double-quoted curl config string. */
std::string Quote(const std::string &v) {
  std::string out = "\"";
  for (char c : v) {
    if (c == '\\' || c == '"') out += '\\';
    out += c;
  }
  return out + "\"";
}

std::string Mb(uint64_t b) {
  std::ostringstream s;
  s.setf(std::ios::fixed);
  s.precision(1);
  s << static_cast<double>(b) / 1e6 << " MB";
  return s.str();
}

/** One ranged GET's worth of the file. */
struct Part {
  uint64_t src_off;  ///< offset in the source
  uint64_t dst_off;  ///< offset in the output file
  uint64_t len;
};

/**
 * Fetch `len` bytes (or, when len == 0 and !ranged, the whole body) into
 * `out` at dst_off. Returns bytes written; *code gets curl's exit code and
 * *why a reason when fewer bytes arrived than asked for.
 */
uint64_t FetchInto(const HttpFetchConfig &cfg, const std::string &curl_cfg,
                   bool ranged, uint64_t src_off, uint64_t dst_off,
                   uint64_t len, OutFile *out, std::atomic<uint64_t> *done,
                   int *code, std::string *why) {
  std::vector<std::string> args = {
      "-sS", "-L", "--fail", "--connect-timeout", "30",
      // Abort a stream that moves under 10 KB/s for two minutes, so a dead
      // proxy connection is retried instead of hanging the transfer.
      "--speed-limit", "10240", "--speed-time", "120",
      "-o", "-", "-K", "-"};
  if (ranged) {
    args.push_back("-r");
    args.push_back(std::to_string(src_off) + "-" +
                   std::to_string(src_off + len - 1));
  }
  ChildProc p;
  std::string err;
  if (!SpawnChild(cfg.curl, args, curl_cfg, &p, &err)) {
    *code = -1;
    *why = err;
    return 0;
  }
  std::vector<char> buf(4 << 20);
  uint64_t got = 0;
  bool over = false, werr = false;
  for (;;) {
    int64_t n = ReadOut(&p, buf.data(), buf.size());
    if (n <= 0) break;
    size_t take = static_cast<size_t>(n);
    if (ranged && got + take > len) {  // server ignored Range
      take = static_cast<size_t>(len - got);
      over = true;
    }
    if (!out->PWrite(dst_off + got, buf.data(), take, why)) {
      werr = true;
      take = 0;
    }
    got += take;
    if (done) done->fetch_add(take, std::memory_order_relaxed);
    if (over || werr) {
      KillChild(&p);
      break;
    }
  }
  *code = ReapChild(&p);
  if (over) {
    *why = "server sent more than the requested range";
    *code = -2;
  } else if (!werr && *code != 0) {
    *why = CurlExitText(*code);
  }
  if (werr) *code = -3;
  return got;
}

/** What wget's exit status means (wget(1), EXIT STATUS). */
std::string WgetExitText(int code) {
  switch (code) {
    case 0: return "ok";
    case 3: return "wget 3: file I/O error";
    case 4: return "wget 4: network failure";
    case 5: return "wget 5: TLS verification failed";
    case 6: return "wget 6: username/password authentication failed";
    case 8: return "wget 8: the server answered with an error";
    default: return "wget exit " + std::to_string(code);
  }
}

/** The private wgetrc and URL list one wget run reads. */
struct WgetFiles {
  std::unique_ptr<PrivateTempFile> rc;
  std::unique_ptr<PrivateTempFile> urls;
};

/**
 * Write the wgetrc and the one-line URL list for `auth`.
 *
 * @return true when both files exist; otherwise false with *err set
 */
bool MakeWgetFiles(const HttpAuth &auth, WgetFiles *f, std::string *err) {
  std::string rc = http_detail::WgetConfig(auth, err);
  if (rc.empty()) return false;
  f->rc = std::make_unique<PrivateTempFile>(rc, err);
  if (f->rc->path().empty()) return false;
  f->urls = std::make_unique<PrivateTempFile>(auth.url + "\n", err);
  return !f->urls->path().empty();
}

/** Run wget with `args` and the private files; returns stdout and exit code. */
int RunWget(const HttpFetchConfig &cfg, const WgetFiles &f,
            std::vector<std::string> args, std::string *out,
            std::string *err) {
  // --config replaces ~/.wgetrc; -i reads the URL from the private file.
  args.insert(args.begin(), "--config=" + f.rc->path());
  args.push_back("-i");
  args.push_back(f.urls->path());
  ChildProc p;
  if (!SpawnChild(cfg.wget, args, "", &p, err)) return -1;
  char buf[8192];
  for (;;) {
    int64_t n = ReadOut(&p, buf, sizeof(buf));
    if (n <= 0) break;
    if (out) out->append(buf, static_cast<size_t>(n));
  }
  return ReapChild(&p);
}

/** HttpProbeUrl for client = wget: a HEAD request (--spider) with -S. */
HttpProbe WgetProbe(const HttpAuth &auth, const HttpFetchConfig &cfg) {
  HttpProbe p;
  WgetFiles f;
  std::string err, dump;
  if (!MakeWgetFiles(auth, &f, &err)) {
    p.error = err;
    return p;
  }
  // -o <log>: wget writes its log (with -S, the response headers) there.
#ifdef _WIN32
  // No /dev/stdout: the log goes to a private file, read back below.
  PrivateTempFile logf("", &err);
  if (logf.path().empty()) {
    p.error = err;
    return p;
  }
  const std::string log_path = logf.path();
#else
  const std::string log_path = "/dev/stdout";
#endif
  int code = RunWget(cfg, f,
                     {"--spider", "-S", "-o", log_path, "--tries=1",
                      "--timeout=30"},
                     &dump, &err);
  if (code < 0) {
    p.error = err;
    return p;
  }
#ifdef _WIN32
  dump = detail::SlurpFile(log_path);
#endif
  p = http_detail::ParseProbeHeaders(dump);
  p.ranges = false;  // fetched in one stream
  if (code != 0 && p.status == 0) p.error = WgetExitText(code);
  return p;
}

/**
 * Download the whole body with wget into `part_path`.
 *
 * @return "" on success, else why it failed
 */
std::string WgetFetchInto(const HttpAuth &auth, const HttpFetchConfig &cfg,
                          const std::string &part_path) {
  WgetFiles f;
  std::string err;
  if (!MakeWgetFiles(auth, &f, &err)) return err;
  int code = RunWget(cfg, f,
                     {"-q", "-O", part_path,
                      "--tries=" + std::to_string(cfg.part_retries + 1),
                      "--waitretry=" + std::to_string(std::max(1, cfg.backoff_ms / 1000)),
                      "--retry-connrefused", "--timeout=30",
                      "--read-timeout=120"},
                     nullptr, &err);
  if (code < 0) return err;
  return code == 0 ? "" : WgetExitText(code);
}

}  // namespace

HttpFetchConfig HttpFetchConfig::FromEnv() {
  HttpFetchConfig c;
  c.streams = static_cast<size_t>(EnvLong("CAE_HTTP_STREAMS", 8, 1, 64));
  c.part_bytes =
      static_cast<uint64_t>(EnvLong("CAE_HTTP_PART_MB", 64, 1, 4096)) << 20;
  c.part_retries = static_cast<int>(EnvLong("CAE_HTTP_PART_RETRIES", 5, 0, 100));
  c.backoff_ms = static_cast<int>(EnvLong("CAE_HTTP_BACKOFF_MS", 1000, 0, 60000));
  c.overwrite = EnvLong("CAE_HTTP_OVERWRITE", 0, 0, 1) == 1;
  c.progress_s = static_cast<int>(EnvLong("CAE_HTTP_PROGRESS_S", 30, 0, 3600));
  const char *curl = std::getenv("CAE_HTTP_CURL");
  if (curl != nullptr && *curl != '\0') c.curl = curl;
  const char *wget = std::getenv("CAE_HTTP_WGET");
  if (wget != nullptr && *wget != '\0') c.wget = wget;
  return c;
}

namespace http_detail {

int RunCurl(const HttpFetchConfig &cfg, const std::vector<std::string> &args,
            const std::string &config, std::string *out, std::string *err) {
  ChildProc p;
  if (!SpawnChild(cfg.curl, args, config, &p, err)) return -1;
  char buf[8192];
  for (;;) {
    int64_t n = ReadOut(&p, buf, sizeof(buf));
    if (n <= 0) break;
    if (out) out->append(buf, static_cast<size_t>(n));
  }
  return ReapChild(&p);
}

const char *DevNull() {
#ifdef _WIN32
  return "NUL";
#else
  return "/dev/null";
#endif
}

bool MkdirP(const std::string &dir, std::string *err) {
  if (dir.empty()) return true;
  std::error_code ec;
  const fs::path p(dir);
  fs::create_directories(p, ec);
  if (fs::is_directory(p)) return true;
  *err = "mkdir " + dir + ": " + (ec ? ec.message() : "not a directory");
  return false;
}

int64_t RegularFileSize(const std::string &path) {
  std::error_code ec;
  const fs::path p(path);
  if (!fs::is_regular_file(p, ec)) return -1;
  const auto size = fs::file_size(p, ec);
  return ec ? -1 : static_cast<int64_t>(size);
}


std::string CurlConfig(const HttpAuth &auth, std::string *err) {
  auto bad = [](const std::string &v) {
    return v.find_first_of("\r\n") != std::string::npos;
  };
  if (bad(auth.url) || bad(auth.userpwd)) {
    *err = "URL or user contains a line break";
    return "";
  }
  std::string c = "url = " + Quote(auth.url) + "\n";
  for (const auto &h : auth.headers) {
    if (bad(h)) {
      *err = "a header contains a line break";
      return "";
    }
    c += "header = " + Quote(h) + "\n";
  }
  if (!auth.userpwd.empty()) c += "user = " + Quote(auth.userpwd) + "\n";
  return c;
}

std::string WgetConfig(const HttpAuth &auth, std::string *err) {
  // A wgetrc value runs to the end of its line and loses surrounding blanks.
  auto bad = [](const std::string &v) {
    return v.find_first_of("\r\n") != std::string::npos ||
           (!v.empty() && (std::isspace(static_cast<unsigned char>(v.front())) ||
                           std::isspace(static_cast<unsigned char>(v.back()))));
  };
  std::string c = "# cae http request\n";
  for (const auto &h : auth.headers) {
    if (bad(h)) {
      *err = "a header cannot be passed to wget (line break or outer blank)";
      return "";
    }
    c += "header = " + h + "\n";
  }
  if (!auth.userpwd.empty()) {
    size_t colon = auth.userpwd.find(':');
    std::string user = auth.userpwd.substr(0, colon);
    std::string pass = colon == std::string::npos ? "" : auth.userpwd.substr(colon + 1);
    if (bad(user) || bad(pass)) {
      *err = "user or password cannot be passed to wget (line break or outer "
             "blank)";
      return "";
    }
    c += "http_user = " + user + "\n";
    if (!pass.empty()) c += "http_password = " + pass + "\n";
    c += "auth_no_challenge = off\n";
  }
  return c;
}

HttpProbe ParseProbeHeaders(const std::string &dump) {
  HttpProbe p;
  int64_t clen = -1;
  std::string crange;
  // No std::istringstream here: see detail::SplitLines (MSan).
  for (const std::string &raw : detail::SplitLines(dump)) {
    // wget -S indents; Trim also drops the '\r'
    const std::string line = detail::Trim(raw);
    if (line.compare(0, 5, "HTTP/") == 0) {  // a new response (redirects)
      // "HTTP/1.1 206 Partial Content": the status follows the first space.
      size_t sp = line.find(' ');
      p.status = sp == std::string::npos
                     ? 0
                     : static_cast<int>(
                           std::strtol(line.c_str() + sp + 1, nullptr, 10));
      p.content_type.clear();
      p.browser_check = false;
      clen = -1;
      crange.clear();
      continue;
    }
    size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string name = http_detail::Lower(line.substr(0, colon));
    std::string val = detail::Trim(line.substr(colon + 1));
    if (name == "content-type") {
      p.content_type = val;
    } else if (name == "content-length") {
      clen = std::strtoll(val.c_str(), nullptr, 10);
    } else if (name == "content-range") {
      crange = val;
    } else if (name == "cf-mitigated") {
      p.browser_check = http_detail::Lower(val) == "challenge";
    }
  }
  size_t slash = crange.rfind('/');
  if (slash != std::string::npos && crange.compare(slash + 1, 1, "*") != 0) {
    p.total = std::strtoll(crange.c_str() + slash + 1, nullptr, 10);
  }
  if (p.status == 206 && p.total >= 0) {
    p.ranges = true;
  } else if (p.status == 416 && p.total >= 0) {  // "bytes */0": empty resource
    p.ranges = true;
  } else if (p.status == 200) {
    p.ranges = false;  // the server ignored Range
    p.total = clen;
  }
  return p;
}

}  // namespace http_detail

HttpProbe HttpProbeUrl(const HttpAuth &auth, const HttpFetchConfig &cfg) {
  if (auth.client == "wget") return WgetProbe(auth, cfg);
  HttpProbe p;
  std::string err;
  std::string conf = http_detail::CurlConfig(auth, &err);
  if (conf.empty()) {
    p.error = err;
    return p;
  }
  // -D - puts every response's headers on stdout. --max-filesize stops a
  // server that ignores Range from sending the whole body to the null device;
  // the headers have arrived by then (curl exits 63, which is fine here).
  std::string dump;
  int code = http_detail::RunCurl(
      cfg,
      {"-sS", "-L", "-r", "0-0", "-o", http_detail::DevNull(), "-D", "-",
       "--max-filesize", "1048576", "--connect-timeout", "30", "--max-time",
       "120", "-K", "-"},
      conf, &dump, &err);
  if (code < 0) {
    p.error = err;
    return p;
  }
  p = http_detail::ParseProbeHeaders(dump);
  if (code != 0 && code != 63 && p.status == 0) p.error = CurlExitText(code);
  return p;
}

namespace {

/**
 * The client = wget path of HttpFetch, after the probe and the skip check:
 * one wget run into "<dst>.cae-part", renamed to dst once complete.
 *
 * @param req  the download
 * @param cfg  tuning (wget executable, retries)
 * @param want bytes expected (meaningful when r->probe.total >= 0)
 * @param r    result to fill: ok, bytes, error
 */
void FetchWithWget(const HttpFetchRequest &req, const HttpFetchConfig &cfg,
                   uint64_t want, HttpFetchResult *r) {
  std::string err;
  if (!http_detail::MkdirP(ParentDir(req.dst_path), &err)) {
    r->error = err;
    return;
  }
  const std::string part_path = req.dst_path + ".cae-part";
  r->parts = 1;
  std::string why = WgetFetchInto(req.auth, cfg, part_path);
  const int64_t size = http_detail::RegularFileSize(part_path);
  r->bytes = size >= 0 ? static_cast<uint64_t>(size) : 0;
  if (why.empty() && size < 0) why = "wget wrote no file";
  if (why.empty() && r->probe.total >= 0 && r->bytes != want) {
    why = "got " + std::to_string(r->bytes) + " bytes, expected " +
          std::to_string(want);
  }
  if (why.empty()) why = RenameFile(part_path, req.dst_path);
  if (!why.empty()) {
    RemoveFile(part_path);
    r->error = why;
    return;
  }
  r->ok = true;
}

/**
 * Check the probe and work out how many bytes to fetch.
 *
 * @param req  the download
 * @param pr   the probe's answer
 * @param want receives the bytes to fetch (0 with total unknown: whole body)
 * @param log  the caller's log, for the text/html warning
 * @return "" when the download can go ahead, else the error
 */
std::string CheckProbe(const HttpFetchRequest &req, const HttpProbe &pr,
                       uint64_t *want, const HttpLog &log) {
  if (pr.browser_check) {
    return "HTTP " + std::to_string(pr.status) + ": " + kBrowserCheckText;
  }
  // 416 to "bytes=0-0" with "bytes */0" is an empty resource, not an error.
  const bool empty_resource = pr.status == 416 && pr.ranges && pr.total == 0;
  if ((pr.status >= 400 && !empty_resource) || pr.status == 0) {
    return "HTTP " + std::to_string(pr.status) +
           (pr.status == 401 || pr.status == 403 || pr.status == 400
                ? " (the server wants credentials or request parameters; "
                  "see " + HttpAuthFilePath() + ")"
                : "");
  }
  if (pr.content_type.compare(0, 9, "text/html") == 0 && log) {
    // Download URLs that answer with a web page are usually a login or
    // licence page, not the data. Allowed, but worth a line in the log.
    log("warning: the server answered with text/html; check that this is the "
        "data, not a login or licence page");
  }
  if ((req.range_off > 0 || req.range_size > 0) && !pr.ranges) {
    return "range_off/range_size given, but the server does not support "
           "ranged requests";
  }
  *want = 0;
  if (pr.total >= 0) {
    const uint64_t total = static_cast<uint64_t>(pr.total);
    if (req.range_off > total) {
      return "range_off " + std::to_string(req.range_off) +
             " is past the end (" + std::to_string(total) + " bytes)";
    }
    *want = total - req.range_off;
    if (req.range_size > 0) *want = std::min(*want, req.range_size);
  }
  return "";
}

/** Shared state of the parallel part fetch. */
struct PartRun {
  const HttpFetchConfig &cfg;
  const std::string &curl_cfg;
  bool ranged;
  OutFile *out;
  const std::vector<Part> &parts;
  const HttpLog &say;
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> done{0};
  std::atomic<int> retries{0};
  std::atomic<bool> failed{false};
  std::mutex mu;
  std::string first_error;
};

/** Fetch one part with retries; false (and the run's first_error) when it fails. */
bool FetchPart(PartRun &run, const Part &pt) {
  uint64_t have = 0;  // bytes of this part already written
  for (int attempt = 0;; ++attempt) {
    int code = 0;
    std::string why;
    if (!run.ranged) {  // no ranges: a retry starts over
      run.done.fetch_sub(have);
      have = 0;
    }
    uint64_t got = FetchInto(run.cfg, run.curl_cfg, run.ranged,
                             pt.src_off + have, pt.dst_off + have,
                             pt.len - have, run.out, &run.done, &code, &why);
    have += got;
    // A ranged part is done once all its bytes are written; a whole-body GET
    // once curl exits cleanly with the advertised length (if any). -2 (the
    // server ignored Range) wrote bytes from the wrong offset, so the part is
    // never complete then, and a retry would get the same.
    const bool complete = run.ranged
                              ? have == pt.len && code != -2
                              : code == 0 && (pt.len == 0 || have == pt.len);
    if (complete) return true;
    // -3: local write error, -2: server ignored Range. Neither is retried.
    if (code == -3 || code == -2 || attempt >= run.cfg.part_retries) {
      std::lock_guard<std::mutex> g(run.mu);
      if (run.first_error.empty()) {
        run.first_error = "bytes " + std::to_string(pt.src_off) + "+" +
                          std::to_string(pt.len) + " failed after " +
                          std::to_string(attempt + 1) + " tries: " +
                          (why.empty() ? "short read" : why);
      }
      return false;
    }
    run.retries.fetch_add(1);
    {
      std::lock_guard<std::mutex> g(run.mu);
      if (run.say) {
        run.say("retry " + std::to_string(attempt + 1) + "/" +
                std::to_string(run.cfg.part_retries) + " of bytes " +
                std::to_string(pt.src_off + have) + "+" +
                std::to_string(pt.len - have) + ": " +
                (why.empty() ? "short read" : why));
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(
        static_cast<int64_t>(run.cfg.backoff_ms) << std::min(attempt, 5)));
  }
}

/** Run the part fetches on `nthreads` streams, logging progress meanwhile. */
void FetchParts(PartRun &run, size_t nthreads, uint64_t want,
                Clock::time_point t0) {
  auto worker = [&]() {
    for (;;) {
      if (run.failed.load()) return;
      size_t i = run.next.fetch_add(1);
      if (i >= run.parts.size()) return;
      if (!FetchPart(run, run.parts[i])) {
        run.failed.store(true);
        return;
      }
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 0; t < nthreads; ++t) pool.emplace_back(worker);

  // Progress, from this thread, while the workers run.
  std::atomic<bool> finished{false};
  auto watch = [&]() {
    auto last = Clock::now();
    while (!finished.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (run.cfg.progress_s <= 0 || !run.say) continue;
      auto now = Clock::now();
      if (now - last < std::chrono::seconds(run.cfg.progress_s)) continue;
      last = now;
      double s = std::chrono::duration<double>(now - t0).count();
      uint64_t d = run.done.load();
      std::ostringstream m;
      m.setf(std::ios::fixed);
      m.precision(1);
      m << Mb(d);
      if (want > 0) m << " of " << Mb(want) << " (" << 100.0 * d / want << "%)";
      m << ", " << d / 1e6 / std::max(s, 1e-3) << " MB/s";
      std::lock_guard<std::mutex> g(run.mu);
      run.say(m.str());
    }
  };
  std::thread watcher(watch);
  for (auto &t : pool) t.join();
  finished.store(true);
  watcher.join();
}

}  // namespace

HttpFetchResult HttpFetch(const HttpFetchRequest &req,
                          const HttpFetchConfig &cfg, const HttpLog &log) {
  HttpFetchResult r;
  const auto t0 = Clock::now();
  auto say = [&](const std::string &s) {
    if (log) log(s);
  };
#ifndef _WIN32
  // curl writes to a pipe we may close early; that must not kill this process.
  ::signal(SIGPIPE, SIG_IGN);
#endif

  std::string err;
  const std::string curl_cfg = http_detail::CurlConfig(req.auth, &err);
  if (curl_cfg.empty()) {
    r.error = err;
    return r;
  }

  if (req.auth.client == "wget" && (req.range_off > 0 || req.range_size > 0)) {
    r.error = "range_off/range_size are not supported with client = wget";
    return r;
  }

  // 1. Size and range support.
  r.probe = HttpProbeUrl(req.auth, cfg);
  const HttpProbe &pr = r.probe;
  if (!pr.error.empty()) {
    r.error = "probe failed: " + pr.error;
    return r;
  }
  uint64_t want = 0;  // bytes to fetch; 0 with total unknown = whole body
  r.error = CheckProbe(req, pr, &want, log);
  if (!r.error.empty()) return r;
  const bool ranged = pr.ranges && cfg.streams > 0;

  // 2. Already there?
  if (!cfg.overwrite && pr.total >= 0 &&
      http_detail::RegularFileSize(req.dst_path) == static_cast<int64_t>(want)) {
    r.ok = true;
    r.skipped = true;
    r.bytes = want;
    return r;
  }

  if (req.auth.client == "wget") {
    say("GET " + Mb(want) + " in one stream with wget");
    FetchWithWget(req, cfg, want, &r);
    r.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
    return r;
  }

  // 3. Output file.
  if (!http_detail::MkdirP(ParentDir(req.dst_path), &err)) {
    r.error = err;
    return r;
  }
  const std::string part_path = req.dst_path + ".cae-part";
  OutFile out;
  if (!out.Open(part_path, &r.error)) return r;
  if (pr.total >= 0 && !out.Truncate(want, &err)) {
    r.error = err + " (" + part_path + ")";
    out.Close(&err);
    RemoveFile(part_path);
    return r;
  }

  // 4. Parts.
  std::vector<Part> parts;
  if (ranged && want > 0) {
    for (uint64_t o = 0; o < want; o += cfg.part_bytes) {
      parts.push_back({req.range_off + o, o, std::min(cfg.part_bytes, want - o)});
    }
  } else if (!ranged) {
    parts.push_back({0, 0, want});  // one GET of the whole body
  }
  r.parts = static_cast<int>(parts.size());
  const size_t nthreads = std::max<size_t>(1, std::min(cfg.streams, parts.size()));
  say("GET " + Mb(want) + (ranged ? " in " + std::to_string(parts.size()) +
                                        " ranged parts over " +
                                        std::to_string(nthreads) + " streams"
                                  : " in one stream (no range support)"));
  PartRun run{cfg, curl_cfg, ranged, &out, parts, log};
  FetchParts(run, nthreads, want, t0);

  r.retries = run.retries.load();
  r.bytes = run.done.load();
  r.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
  if (run.failed.load()) {
    out.Close(&err);
    RemoveFile(part_path);
    r.error = run.first_error;
    return r;
  }
  if (!out.Close(&err)) {
    // LCOV_EXCL_START: see OutFile::Close.
    r.error = err + " (" + part_path + ")";
    RemoveFile(part_path);
    return r;
    // LCOV_EXCL_STOP
  }
  if (pr.total >= 0 && r.bytes != want) {
    r.error = "got " + std::to_string(r.bytes) + " bytes, expected " +
              std::to_string(want);
    RemoveFile(part_path);
    return r;
  }
  r.error = RenameFile(part_path, req.dst_path);
  if (!r.error.empty()) {
    RemoveFile(part_path);
    return r;
  }
  r.ok = true;
  return r;
}

}  // namespace clio::cae::core
