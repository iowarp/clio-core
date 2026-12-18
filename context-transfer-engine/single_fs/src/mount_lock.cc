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

/** @file mount_lock.cc */

#include <clio_cte/single_fs/mount_lock.h>

#include <cerrno>

#ifdef __linux__
#include <netdb.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <functional>
#include <thread>
#endif

namespace clio::cte::single_fs {

#ifdef __linux__

namespace {

/**
 * Whether an address belongs to this node: only then can a socket bind it.
 * @param host a name or a numeric address
 * @return true when one of its addresses is local, or it does not resolve
 *         (then no client could have connected through it)
 */
bool IsLocalAddress(const std::string &host) {
  struct addrinfo hints = {};
  hints.ai_socktype = SOCK_STREAM;
  struct addrinfo *list = nullptr;
  if (getaddrinfo(host.c_str(), nullptr, &hints, &list) != 0) return true;
  bool local = false;
  for (auto *a = list; a != nullptr && !local; a = a->ai_next) {
    const int fd = socket(a->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) continue;
    local = bind(fd, a->ai_addr, a->ai_addrlen) == 0;
    close(fd);
  }
  freeaddrinfo(list);
  return local;
}

}  // namespace

int MountLock::Acquire(const std::string &name, const std::string &server,
                       int wait_ms) {
  if (Held()) return 0;
  if (!server.empty() && !IsLocalAddress(server)) return EREMOTE;
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  // sun_path[0] == 0: the abstract namespace. A long name is hashed to fit.
  std::string key = "clio_single_fs." + name;
  if (key.size() > sizeof(addr.sun_path) - 1) {
    key = "clio_single_fs#" + std::to_string(std::hash<std::string>()(name));
  }
  std::memcpy(addr.sun_path + 1, key.data(), key.size());
  const auto len = static_cast<socklen_t>(
      offsetof(struct sockaddr_un, sun_path) + 1 + key.size());
  const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return errno;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
  while (bind(fd, reinterpret_cast<struct sockaddr *>(&addr), len) != 0) {
    const int err = errno;
    if (err != EADDRINUSE || std::chrono::steady_clock::now() >= deadline) {
      close(fd);
      return err == EADDRINUSE ? EBUSY : err;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  fd_ = fd;
  return 0;
}

void MountLock::Release() {
  if (fd_ >= 0) close(fd_);
  fd_ = -1;
}

#else

int MountLock::Acquire(const std::string &, const std::string &, int) {
  return ENOTSUP;
}

void MountLock::Release() {}

#endif

}  // namespace clio::cte::single_fs
