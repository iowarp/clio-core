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

#ifndef CLIO_CTE_ADAPTER_LIBFUSE_FUSE_GUARD_H_
#define CLIO_CTE_ADAPTER_LIBFUSE_FUSE_GUARD_H_

/**
 * A small process that frees the users of a mount whose process was killed
 * and cannot finish dying (#1621).
 *
 * The mount asks the kernel to drop a file's cached pages. That call waits
 * for pages locked by a read, and such a read waits for this mount's answer.
 * A SIGKILL in that moment stops the threads that would answer, while the
 * call goes on waiting: the process stays a zombie with one live thread,
 * /dev/fuse stays open, and every program with a request on the mount hangs
 * where not even SIGKILL reaches it. Only aborting the FUSE connection ends
 * that, and only another process can do it.
 *
 * The guard is forked before the mount exists and holds none of its files.
 * Linux only.
 */

#ifdef __linux__

#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace clio::cte::fuse_guard {

/** How a watched process ended. */
enum class End {
  kGone,    ///< it is gone; its connection went with it
  kAborted  ///< it was dead but not gone, and its connection was aborted
};

/** What /proc says of a process. */
enum class State { kAlive, kStuck, kGone };

/**
 * State of a process from its open /proc/<pid>/stat.
 * kStuck: its main thread is dead while another thread is not, so it still
 * holds its files. A zombie nobody has reaped yet holds none: that counts as
 * alive here, and turns to kGone once reaped.
 * @param fd the open file; it stays bound to this process, not to its number
 * @return the state
 */
inline State ReadState(int fd) {
  char buf[1024];
  const ssize_t n = pread(fd, buf, sizeof(buf) - 1, 0);
  if (n <= 0) return State::kGone;
  buf[n] = '\0';
  const char *p = std::strrchr(buf, ')');  // the name may hold anything
  if (p == nullptr) return State::kGone;
  std::istringstream rest(p + 1);
  std::string state, skip;
  long threads = 0;
  rest >> state;
  for (int field = 4; field < 20; ++field) rest >> skip;
  rest >> threads;  // field 20
  if (state == "X" || state == "x") return State::kGone;
  return state == "Z" && threads > 1 ? State::kStuck : State::kAlive;
}

/**
 * Wait for a process to end, and abort its FUSE connection if it is dead but
 * does not go away.
 * @param pid the process that serves the mount
 * @param abort_path the connection's abort file; empty: only wait
 * @param poll time between two looks
 * @param grace how long it may take to go away once dead
 * @return how it ended
 */
inline End Watch(pid_t pid, const std::string &abort_path,
                 std::chrono::milliseconds poll,
                 std::chrono::milliseconds grace) {
  const std::string stat = "/proc/" + std::to_string(pid) + "/stat";
  const int fd = open(stat.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return End::kGone;
  std::chrono::milliseconds stuck{0};
  End end = End::kGone;
  for (State s; (s = ReadState(fd)) != State::kGone;) {
    stuck = s == State::kStuck ? stuck + poll : std::chrono::milliseconds{0};
    if (stuck > grace) {
      // Still open by that process, so the number is still its connection's.
      const int a = open(abort_path.c_str(), O_WRONLY | O_CLOEXEC);
      if (a >= 0) {
        if (write(a, "1", 1) == 1) end = End::kAborted;
        close(a);
      }
      break;
    }
    std::this_thread::sleep_for(poll);
  }
  close(fd);
  return end;
}

/**
 * The FUSE connection number of a mount point.
 * @param mountinfo contents of /proc/<pid>/mountinfo
 * @param mnt the mount point, absolute
 * @return the number, or -1 if no FUSE mount is there
 */
inline long ConnectionOf(std::istream &mountinfo, const std::string &mnt) {
  std::string want;  // the kernel writes these four as octal escapes
  for (const char c : mnt) {
    char esc[8];
    std::snprintf(esc, sizeof(esc), "\\%03o", static_cast<unsigned char>(c));
    want += std::strchr(" \t\n\\", c) != nullptr ? std::string(esc)
                                                 : std::string(1, c);
  }
  long found = -1;  // the last one is on top
  for (std::string line; std::getline(mountinfo, line);) {
    std::istringstream in(line);
    std::string id, parent, dev, root, where;
    in >> id >> parent >> dev >> root >> where;
    const size_t type = line.find(" - fuse");
    const size_t colon = dev.find(':');
    if (where != want || type == std::string::npos ||
        colon == std::string::npos) {
      continue;
    }
    found = std::strtol(dev.c_str() + colon + 1, nullptr, 10);
  }
  return found;
}

/**
 * The mount point among a FUSE program's arguments: the first one that is
 * neither an option nor the value of "-o".
 * @param argc argument count
 * @param argv arguments; argv[0] is the program
 * @return its absolute path, empty if there is none
 */
inline std::string MountPointOf(int argc, char *const argv[]) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-o") == 0) {
      ++i;
    } else if (argv[i][0] != '-') {
      char full[PATH_MAX];
      return realpath(argv[i], full) != nullptr ? full : argv[i];
    }
  }
  return "";
}

/** Close every file but `keep`, and put /dev/null on 0, 1 and 2. */
inline void KeepOnly(int keep) {
  std::vector<int> open_fds;
  if (DIR *d = opendir("/proc/self/fd")) {
    while (const dirent *e = readdir(d)) {
      const int fd = std::atoi(e->d_name);
      if (e->d_name[0] != '.' && fd != keep && fd != dirfd(d)) {
        open_fds.push_back(fd);
      }
    }
    closedir(d);
  }
  for (const int fd : open_fds) close(fd);
  const int null = open("/dev/null", O_RDWR);
  for (int fd = 0; fd < 3 && null >= 0; ++fd) {
    if (fd != null && fd != keep) dup2(null, fd);
  }
}

/**
 * Give this process a name of its own, for ps and for whoever looks for the
 * mount's process by name.
 */
inline void Rename(int argc, char *argv[]) {
  static constexpr char kName[] = "clio_fuse_guard";
  prctl(PR_SET_NAME, kName);
  char *const end = argv[argc - 1] + std::strlen(argv[argc - 1]);
  const size_t room = static_cast<size_t>(end - argv[0]);
  std::memset(argv[0], 0, room);
  std::memcpy(argv[0], kName, std::min(room, sizeof(kName) - 1));
}

/** The guard's life: learn who serves the mount, then watch that process. */
[[noreturn]] inline void Run(int from_mount, const std::string &mnt) {
  pid_t pid = 0;
  ssize_t n;
  do {
    n = read(from_mount, &pid, sizeof(pid));
  } while (n < 0 && errno == EINTR);
  if (n != static_cast<ssize_t>(sizeof(pid))) _exit(0);  // never mounted
  close(from_mount);
  long conn;
  {
    std::ifstream info("/proc/" + std::to_string(pid) + "/mountinfo");
    conn = ConnectionOf(info, mnt);
  }
  if (conn >= 0) {
    Watch(pid, "/sys/fs/fuse/connections/" + std::to_string(conn) + "/abort",
          std::chrono::milliseconds(500), std::chrono::milliseconds(2000));
  }
  _exit(0);
}

/** Write end of the pipe to the guard; -1: no guard. */
inline int &ToGuard() {
  static int fd = -1;
  return fd;
}

/**
 * Start the guard. Call before the mount is made and before any thread is.
 * CLIO_FUSE_GUARD=0 turns it off.
 * @param argc main's argc
 * @param argv main's argv
 * @param mnt the mount point; empty: no guard
 */
inline void Start(int argc, char *argv[], const std::string &mnt) {
  const char *on = std::getenv("CLIO_FUSE_GUARD");
  if (mnt.empty() || (on != nullptr && std::strcmp(on, "0") == 0)) return;
  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) return;
  const pid_t child = fork();
  if (child == 0) {
    // Of its own session, and nobody's child: what ends the mount's process
    // group must not end the guard, and nobody has to reap it.
    setsid();
    if (fork() != 0) _exit(0);
    KeepOnly(fds[0]);
    Rename(argc, argv);
    if (chdir("/") != 0) _exit(0);
    Run(fds[0], mnt);
  }
  close(fds[0]);
  if (child < 0) {
    close(fds[1]);
    return;
  }
  while (waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
  }
  ToGuard() = fds[1];
}

/** Tell the guard that this process serves the mount, which now exists. */
inline void Mounted() {
  const int fd = ToGuard();
  if (fd < 0) return;
  ToGuard() = -1;
  const pid_t self = getpid();
  // A guard that is gone must not take the mount with it.
  struct sigaction ignore = {}, before = {};
  ignore.sa_handler = SIG_IGN;
  sigaction(SIGPIPE, &ignore, &before);
  if (write(fd, &self, sizeof(self)) != static_cast<ssize_t>(sizeof(self))) {
    std::fprintf(stderr, "clio_cte_fuse: the mount has no guard process\n");
  }
  sigaction(SIGPIPE, &before, nullptr);
  close(fd);
}

}  // namespace clio::cte::fuse_guard

#endif  // __linux__

#endif  // CLIO_CTE_ADAPTER_LIBFUSE_FUSE_GUARD_H_
