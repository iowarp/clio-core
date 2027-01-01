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
 * The mount's guard process (fuse_guard.h, #1621): it aborts the connection
 * of a process that is dead but not gone, and touches nothing otherwise.
 */

#include "fuse_guard.h"

#include <pthread.h>
#include <sys/syscall.h>

#include "simple_test.h"

namespace guard = clio::cte::fuse_guard;
using std::chrono::milliseconds;

namespace {

/** A file that stands in for a connection's abort file. */
class AbortFile {
 public:
  AbortFile() {
    const char *dir = std::getenv("CLIO_TEST_DATA_DIR");
    path_ = std::string(dir != nullptr ? dir : ".") + "/fuse_guard_abort." +
            std::to_string(getpid());
    std::ofstream(path_).flush();
  }
  ~AbortFile() { unlink(path_.c_str()); }
  const std::string &path() const { return path_; }
  /** @return what was written to it */
  std::string Text() const {
    std::ifstream f(path_);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
  }

 private:
  std::string path_;
};

/** Body of a thread that never ends. */
void *SleepForever(void *) {
  for (;;) pause();
}

}  // namespace

TEST_CASE("FuseGuard - a dead process that keeps a thread is aborted",
          "[fuse_guard]") {
  AbortFile file;
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    pthread_t t;
    if (pthread_create(&t, nullptr, SleepForever, nullptr) != 0) _exit(1);
    syscall(SYS_exit, 0);  // this thread only
  }
  const guard::End end =
      guard::Watch(pid, file.path(), milliseconds(20), milliseconds(200));
  kill(pid, SIGKILL);
  waitpid(pid, nullptr, 0);
  REQUIRE(end == guard::End::kAborted);
  REQUIRE(file.Text() == "1");
}

TEST_CASE("FuseGuard - a process killed and reaped late is left alone",
          "[fuse_guard]") {
  AbortFile file;
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    for (;;) pause();
  }
  // Alive for a while, then a zombie for longer than the grace period.
  std::thread end_it([pid] {
    std::this_thread::sleep_for(milliseconds(300));
    kill(pid, SIGKILL);
    std::this_thread::sleep_for(milliseconds(600));
    waitpid(pid, nullptr, 0);
  });
  const guard::End end =
      guard::Watch(pid, file.path(), milliseconds(20), milliseconds(200));
  end_it.join();
  REQUIRE(end == guard::End::kGone);
  REQUIRE(file.Text().empty());
}

TEST_CASE("FuseGuard - the connection is the top FUSE mount's",
          "[fuse_guard]") {
  const std::string info =
      "20 1 259:1 / / rw - ext4 /dev/nvme0n1p1 rw\n"
      "31 20 0:47 / /mnt/a rw - fuse.clio_cte_fuse clio_cte_fuse rw\n"
      "32 20 0:48 / /mnt/a\\040b rw shared:3 - fuse.clio_cte_fuse x rw\n"
      "33 20 0:49 / /mnt/a rw - fuse.clio_cte_fuse clio_cte_fuse rw\n"
      "34 20 0:50 / /mnt/t rw - tmpfs tmpfs rw\n";
  const auto find = [&](const std::string &mnt) {
    std::istringstream in(info);
    return guard::ConnectionOf(in, mnt);
  };
  REQUIRE(find("/mnt/a") == 49);
  REQUIRE(find("/mnt/a b") == 48);
  REQUIRE(find("/mnt/t") == -1);
  REQUIRE(find("/mnt/none") == -1);
}

TEST_CASE("FuseGuard - the mount point is found among the arguments",
          "[fuse_guard]") {
  char prog[] = "clio_cte_fuse", f[] = "-f", o[] = "-o", opt[] = "ro",
       mnt[] = "/", oo[] = "-oallow_other";
  char *args[] = {prog, f, o, opt, oo, mnt};
  REQUIRE(guard::MountPointOf(6, args) == "/");
  REQUIRE(guard::MountPointOf(5, args).empty());
}

SIMPLE_TEST_MAIN()
