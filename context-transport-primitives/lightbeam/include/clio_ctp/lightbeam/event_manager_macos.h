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

#pragma once

#include <fcntl.h>
#include <pthread.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

#include "clio_ctp/introspect/system_info.h"
#include "clio_ctp/util/logging.h"

namespace ctp::lbm {

namespace detail {

/** Per-EventManager signal socketpair registry.
 *
 *  Signal(pid, tid) finds the write-end of the socketpair registered by
 *  AddSignalEvent() for that (pid, tid) pair and writes a wakeup byte.
 *  This mirrors the Windows named-event scheme and avoids the Linux-only
 *  tgkill + signalfd mechanism.
 *
 *  The registry is per process, so it only resolves (pid, tid) pairs of the
 *  CALLING process. A wakeup aimed at another process (an SHM client waking
 *  the runtime's parked ring drainer or worker, or the runtime waking a
 *  client's response thread) goes through that thread's wake socket instead
 *  -- see EventManager::SignalRemote.
 */
struct MacSignalRegistry {
  std::mutex mtx_;
  std::unordered_map<uint64_t, int> map_;  // key=(pid<<32|lo32(tid)), val=write_fd

  static MacSignalRegistry& Get() {
    // Deliberately leaked, and that is the point: this registry must outlive
    // every atexit handler in the process.
    //
    // The runtime tears itself down from atexit handlers
    // (std::atexit(CLIO_RUNTIME_FINALIZE) in clio_runtime.cc, plus
    // RuntimeManagerCleanupAtExit), and that teardown still pushes tasks and
    // wakes workers: RuntimeManager::ServerFinalize -> DrainPendingTasks runs
    // with the workers live, so a coroutine can reach IpcManager::AwakenWorker
    // -> EventManager::Signal -> Find() -> lock(mtx_) at any point during it.
    // WorkOrchestrator::StopWorkers signals every worker too, and
    // ~EventManager() calls Unregister().
    //
    // Held by value, this object's destructor is registered with __cxa_atexit
    // the first time Get() runs -- on a worker thread, racing the main thread's
    // std::atexit calls. Lose that race and the registry is destroyed FIRST,
    // so the teardown wake path locks a pthread_mutex_destroy'd mutex. libc++
    // then fails the lock with EINVAL and std::mutex::lock() throws inside a
    // coroutine, whose promise unhandled_exception() std::terminate()s the
    // process ("mutex lock failed: Invalid argument"; daemon exit code 134).
    //
    // There is no Linux twin of this bug to compare against, which is why it
    // reads as macOS-only: event_manager_linux.h has no registry and no mutex
    // at all (Signal() is a bare tgkill syscall).
    //
    // A never-destroyed heap instance removes the ordering dependency
    // entirely, and matches how the runtime's own singletons already work
    // (GetGlobalPtrVar heap-allocates and never destroys them). The pointer
    // itself is trivially destructible, so nothing is registered with
    // __cxa_atexit; the one-time init keeps its guard. Cost is one small
    // leaked object per process, at exit.
    static MacSignalRegistry* r = new MacSignalRegistry();
    return *r;
  }

  static uint64_t Key(int pid, int tid) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(pid)) << 32) |
           static_cast<uint32_t>(tid);
  }

  void Register(int pid, int tid, int wfd) {
    std::lock_guard<std::mutex> lk(mtx_);
    map_[Key(pid, tid)] = wfd;
  }

  void Unregister(int pid, int tid) {
    std::lock_guard<std::mutex> lk(mtx_);
    map_.erase(Key(pid, tid));
  }

  int Find(int pid, int tid) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = map_.find(Key(pid, tid));
    return it != map_.end() ? it->second : -1;
  }
};

}  // namespace detail

class EventManager {
 public:
  EventManager()
      : kqueue_fd_(::kqueue()),
        signal_rfd_(-1),
        signal_wfd_(-1),
        wake_fd_(-1),
        next_event_id_(0),
        reg_pid_(-1),
        reg_tid_(-1) {}

  ~EventManager() {
    if (wake_fd_ >= 0) {
      ::close(wake_fd_);
      wake_fd_ = -1;
      // Only the process that bound the path removes it: a forked child
      // destroying its copy of the parent's TLS must not unlink the
      // parent's live endpoint.
      if (reg_pid_ == static_cast<int>(::getpid())) {
        ::unlink(wake_path_.c_str());
      }
    }
    if (signal_rfd_ >= 0) {
      detail::MacSignalRegistry::Get().Unregister(reg_pid_, reg_tid_);
      ::close(signal_rfd_);
      signal_rfd_ = -1;
    }
    if (signal_wfd_ >= 0) {
      ::close(signal_wfd_);
      signal_wfd_ = -1;
    }
    if (kqueue_fd_ >= 0) {
      ::close(kqueue_fd_);
      kqueue_fd_ = -1;
    }
  }

  EventManager(const EventManager&) = delete;
  EventManager& operator=(const EventManager&) = delete;

  int AddEvent(int fd, uint32_t /*events*/ = 0, EventAction* action = nullptr) {
    struct kevent ev;
    EV_SET(&ev, static_cast<uintptr_t>(fd), EVFILT_READ, EV_ADD | EV_ENABLE,
           0, 0, nullptr);
    if (::kevent(kqueue_fd_, &ev, 1, nullptr, 0, nullptr) == -1) {
      if (errno != EEXIST) {
        HLOG(kError, "EventManager::AddEvent: kevent ADD failed for fd={}: {}",
             fd, strerror(errno));
        return -1;
      }
    }
    auto it = fd_to_reg_.find(fd);
    if (it != fd_to_reg_.end()) {
      it->second.action_ = action;
      return it->second.event_id_;
    }
    int event_id = next_event_id_++;
    fd_to_reg_[fd] = {fd, event_id, action};
    return event_id;
  }

  void RemoveEvent(int fd) {
    auto it = fd_to_reg_.find(fd);
    if (it == fd_to_reg_.end()) return;
    struct kevent ev;
    EV_SET(&ev, static_cast<uintptr_t>(fd), EVFILT_READ, EV_DELETE, 0, 0,
           nullptr);
    if (::kevent(kqueue_fd_, &ev, 1, nullptr, 0, nullptr) == -1 &&
        errno != ENOENT && errno != EBADF) {
      HLOG(kError, "EventManager::RemoveEvent: kevent DEL fd={}: {}", fd,
           strerror(errno));
    }
    fd_to_reg_.erase(it);
  }

  int AddSignalEvent(EventAction* action = nullptr) {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == -1) {
      HLOG(kError, "EventManager::AddSignalEvent: socketpair failed: {}",
           strerror(errno));
      return -1;
    }
    for (int i = 0; i < 2; ++i) {
      int fl = ::fcntl(sv[i], F_GETFL, 0);
      ::fcntl(sv[i], F_SETFL, fl | O_NONBLOCK);
      ::fcntl(sv[i], F_SETFD, FD_CLOEXEC);
    }
    signal_rfd_ = sv[0];
    signal_wfd_ = sv[1];

    // Use the same (pid, tid) derivation as callers of Signal().
    // pthread_threadid_np matches SystemInfo::GetTid() on macOS.
    reg_pid_ = static_cast<int>(::getpid());
    uint64_t mac_tid = 0;
    ::pthread_threadid_np(nullptr, &mac_tid);
    reg_tid_ = static_cast<int>(mac_tid);

    detail::MacSignalRegistry::Get().Register(reg_pid_, reg_tid_, signal_wfd_);
    (void)BindWakeSocket(action);
    return AddEvent(signal_rfd_, 0, action);
  }

  /**
   * Path of the cross-process wake socket of thread @p tid of process @p pid:
   * "clio-<pid>-<tid>.wake" in the per-user memfd dir. The "clio-<pid>-"
   * prefix is the one the runtime's own-artifact and leftover sweeps already
   * reap (UnlinkOwnPidEntries / ClearUserIpcs).
   * @param pid process id, as passed to Signal()
   * @param tid thread id (low 32 bits of pthread_threadid_np)
   * @return the socket path
   */
  static std::string WakePath(int pid, int tid) {
    return ctp::SystemInfo::GetMemfdPath(
        "clio-" + std::to_string(static_cast<uint32_t>(pid)) + "-" +
        std::to_string(static_cast<uint32_t>(tid)) + ".wake");
  }

  /** Wake the EventManager registered for (runtime_pid, tid).
   *
   *  On macOS, tid comes from SystemInfo::GetTid() which calls
   *  pthread_threadid_np — consistent with AddSignalEvent(). */
  static int Signal(pid_t runtime_pid, pid_t tid) {
    int wfd = detail::MacSignalRegistry::Get().Find(runtime_pid, tid);
    if (wfd == -1) return SignalRemote(runtime_pid, tid);
    char b = 1;
    ssize_t n = ::write(wfd, &b, 1);
    return (n == 1) ? 0 : -1;
  }

  /**
   * Wake a thread of ANOTHER process: send one datagram to its wake socket
   * (BindWakeSocket). This is what Linux gets from tgkill + signalfd; without
   * it every cross-process wakeup on macOS was dropped and the receiver only
   * noticed new work at its park timeout (50 ms per round trip).
   * @param pid the target process
   * @param tid the target thread (as registered by AddSignalEvent)
   * @return 0 when a wakeup was sent or one is already pending, -1 when the
   *         target has no wake socket (not running, or not bound)
   */
  static int SignalRemote(pid_t pid, pid_t tid) {
    struct sockaddr_un addr;
    if (!FillAddr(WakePath(pid, tid), &addr)) return -1;
    // One unbound sender per process, never closed (Signal may run from
    // atexit teardown, like the registry above).
    static const int send_fd = [] {
      int fd = ::socket(AF_UNIX, SOCK_DGRAM, 0);
      if (fd >= 0) SetNonBlockCloexec(fd);
      return fd;
    }();
    if (send_fd < 0) return -1;
    char b = 1;
    ssize_t n = ::sendto(send_fd, &b, 1, 0,
                         reinterpret_cast<struct sockaddr *>(&addr),
                         sizeof(addr));
    if (n == 1) return 0;
    // A full receive queue means wakeups are already pending: still woken.
    return (errno == ENOBUFS || errno == EAGAIN) ? 0 : -1;
  }

  int Wait(int timeout_us = -1) {
    struct timespec ts, *pts = nullptr;
    if (timeout_us >= 0) {
      ts.tv_sec = timeout_us / 1000000;
      ts.tv_nsec = static_cast<long>(timeout_us % 1000000) * 1000L;
      pts = &ts;
    }
    struct kevent kev[kMaxEvents];
    int nfds = ::kevent(kqueue_fd_, nullptr, 0, kev, kMaxEvents, pts);
    if (nfds < 0) {
      if (errno == EINTR) return 0;
      return nfds;
    }
    for (int i = 0; i < nfds; ++i) {
      int fd = static_cast<int>(kev[i].ident);
      auto it = fd_to_reg_.find(fd);
      if (it == fd_to_reg_.end()) continue;
      const EventRegistration& reg = it->second;
      if (fd == signal_rfd_ || fd == wake_fd_) {
        DrainWakeups(fd);
      }
      if (reg.action_) {
        EventInfo info;
        info.trigger_ = {reg.fd_, reg.event_id_};
        info.events_ = kDefaultReadEvent;
        info.action_ = reg.action_;
        reg.action_->Run(info);
      }
    }
    return nfds;
  }

  /** Returns the kqueue fd (analogous to the Linux epoll fd). */
  int GetEpollFd() const { return kqueue_fd_; }

  /** Returns the read-end of the signal socketpair, or -1 if not registered. */
  int GetSignalFd() const { return signal_rfd_; }

 private:
  static constexpr int kMaxEvents = 256;

  /**
   * Consume every pending wakeup on @p fd: the bytes Signal() wrote to the
   * in-process socketpair, or the datagrams SignalRemote() sent to the
   * cross-process wake socket (one read per datagram).
   *
   * It must read the descriptor that fired. kqueue's EVFILT_READ is
   * level-triggered, so a wakeup left unread keeps the descriptor ready and
   * every later Wait() returns at once: the thread never parks again and
   * spins. Draining signal_rfd_ when wake_fd_ fired did exactly that to
   * every thread that ever got a cross-process wakeup (issue #1490).
   * @param fd signal_rfd_ or wake_fd_ (both non-blocking)
   */
  static void DrainWakeups(int fd) {
    char buf[64];
    while (::read(fd, buf, sizeof(buf)) > 0) {
    }
  }

  /**
   * Make @p fd non-blocking and close-on-exec.
   * @param fd the descriptor
   */
  static void SetNonBlockCloexec(int fd) {
    int fl = ::fcntl(fd, F_GETFL, 0);
    ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    ::fcntl(fd, F_SETFD, FD_CLOEXEC);
  }

  /**
   * Fill an AF_UNIX address for @p path.
   * @param path the socket path
   * @param addr receives the address
   * @return false when the path does not fit in sun_path
   */
  static bool FillAddr(const std::string &path, struct sockaddr_un *addr) {
    std::memset(addr, 0, sizeof(*addr));
    if (path.size() >= sizeof(addr->sun_path)) return false;
    addr->sun_family = AF_UNIX;
    std::memcpy(addr->sun_path, path.c_str(), path.size() + 1);
    return true;
  }

  /**
   * Bind this thread's cross-process wake socket (an AF_UNIX datagram socket
   * at WakePath) and watch it with the kqueue, so SignalRemote from another
   * process wakes Wait() just as the in-process socketpair does. On failure
   * (memfd dir missing, path too long) only in-process wakeups reach this
   * thread and cross-process waiters fall back to their park timeouts.
   * @param action the action to run when a wakeup arrives
   * @return true when the socket is bound and watched
   */
  bool BindWakeSocket(EventAction *action) {
    const std::string path = WakePath(reg_pid_, reg_tid_);
    struct sockaddr_un addr;
    if (!FillAddr(path, &addr)) return false;
    int fd = ::socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0) return false;
    SetNonBlockCloexec(fd);
    ::unlink(path.c_str());  // left by a dead thread that had our ids
    if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr),
               sizeof(addr)) != 0) {
      HLOG(kDebug, "EventManager: no cross-process wake socket at {}: {}",
           path, strerror(errno));
      ::close(fd);
      return false;
    }
    wake_fd_ = fd;
    wake_path_ = path;
    return AddEvent(wake_fd_, 0, action) >= 0;
  }

  int kqueue_fd_;
  int signal_rfd_;
  int signal_wfd_;
  int wake_fd_;            ///< cross-process wake socket (-1: none)
  std::string wake_path_;  ///< its path (unlinked on destruction)
  int next_event_id_;
  int reg_pid_;
  int reg_tid_;

  struct EventRegistration {
    int fd_;
    int event_id_;
    EventAction* action_;
  };
  std::unordered_map<int, EventRegistration> fd_to_reg_;
};

}  // namespace ctp::lbm
