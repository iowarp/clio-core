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

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "clio_ctp/util/logging.h"
#include "lightbeam.h"
#include "posix_socket.h"

namespace ctp::lbm {

/** Action that records a fired event into a SocketTransport's vector */
class SocketFiredAction : public EventAction {
 public:
  std::vector<EventInfo> *events_;
  explicit SocketFiredAction(std::vector<EventInfo> *events)
      : events_(events) {}
  void Run(const EventInfo &event) override {
    events_->push_back(event);
  }
};

class SocketTransport : public Transport {
 public:
  explicit SocketTransport(TransportMode mode, const std::string& addr,
                           const std::string& protocol = "tcp", int port = 8193)
      : Transport(mode),
        addr_(addr), protocol_(protocol), port_(port),
        fd_(sock::kInvalidSocket),
        listen_fd_(sock::kInvalidSocket),
        em_(nullptr),
        fired_action_(&fired_events_) {
    type_ = TransportType::kSocket;
    sock::InitSocketLib();

    if (mode == TransportMode::kClient) {
      // Client mode: connect. All socket-API use lives in
      // socket_{win,posix}.cc so this header pulls no platform socket headers.
      sock::ConnectError err;
      if (!EnsureConnected(&err)) {
        throw std::runtime_error(
            "SocketTransport: failed to connect to " + addr_ + ":" +
            std::to_string(port_) + ": " + err.ToString());
      }
      HLOG(kDebug, "SocketTransport(client) connected to {}:{}", addr_, port_);
    } else {
      // Server mode: bind + listen (socket-API use lives in the .cc).
      listen_fd_ = sock::Listen(addr_, port_, protocol_);
      if (listen_fd_ == sock::kInvalidSocket) {
        throw std::runtime_error(
            "SocketTransport: failed to listen on " + addr_ + ":" +
            std::to_string(port_));
      }
      sock::SetNonBlocking(listen_fd_, true);
      HLOG(kDebug, "SocketTransport(server) listening on {}:{}", addr_, port_);
    }
  }

  ~SocketTransport() {
    if (IsClient()) {
      if (em_) em_->RemoveEvent(fd_);
      sock::Close(fd_);
    } else {
      if (em_) {
        for (const auto &conn : conns_) em_->RemoveEvent(conn->fd_);
      }
      conns_.clear();
      if (em_) em_->RemoveEvent(listen_fd_);
      sock::Close(listen_fd_);
      if (protocol_ == "ipc") {
        sock::UnlinkPath(addr_.c_str());
      }
    }
  }

  Bulk Expose(const ctp::ipc::FullPtr<char>& ptr, size_t data_size,
              u32 flags) {
    Bulk bulk;
    bulk.data = ptr;
    bulk.size = data_size;
    bulk.flags = ctp::bitfield32_t(flags);
    return bulk;
  }

  void ClearRecvHandles(LbmMeta<>& meta) {
    for (auto& bulk : meta.recv) {
      // Only std::free buffers RecvBulks allocated itself (tagged with
      // the (UINT32_MAX-1, UINT32_MAX-1) sentinel). LoadTaskArchive::bulk
      // may have swapped in a CTP MallocAllocator FullPtr (whose user
      // pointer is offset 16 bytes inside the real malloc region) for the
      // BULK_EXPOSE / ZMQ-copy paths — passing that to std::free triggers
      // glibc "free(): invalid pointer" (ASan: bad-free). Those CTP
      // buffers are reclaimed by the task destructor via
      // daemon_allocated_bulk_count_ / TASK_DATA_OWNER instead.
      if (bulk.data.ptr_ &&
          bulk.data.shm_.alloc_id_ ==
              ctp::ipc::AllocatorId(UINT32_MAX - 1, UINT32_MAX - 1)) {
        std::free(bulk.data.ptr_);
        bulk.data.ptr_ = nullptr;
      }
    }
  }

  std::string GetAddress() const { return addr_; }

  /** Check if the server is still alive via a connect probe. The socket API
   *  lives in socket_{win,posix}.cc (no platform socket headers in this file). */
  bool IsServerAlive(const LbmContext& ctx = LbmContext()) const {
    (void)ctx;
    return sock::IsServerAlive(addr_, port_, protocol_);
  }

  void RegisterEventManager(EventManager &em) {
    em_ = &em;
    if (IsClient()) {
      em.AddEvent(fd_, kDefaultReadEvent, &fired_action_);
    } else {
      // listen_fd_: no action — just wakes epoll for new connections
      em.AddEvent(listen_fd_, kDefaultReadEvent, nullptr);
      // client fds: action populates fired_events_ for recv
      for (const auto &conn : conns_) {
        em.AddEvent(conn->fd_, kDefaultReadEvent, &fired_action_);
      }
    }
  }

  void UnregisterEventManager() {
    // Detach without RemoveEvent — caller (e.g. RecvZmqClientThread) is
    // about to destroy the EventManager itself; touching em_ here would
    // be UAF. ~SocketTransport will see em_ == nullptr and skip the
    // (now-stale) RemoveEvent calls.
    em_ = nullptr;
  }

  template <typename MetaT>
  int Send(MetaT& meta, const LbmContext& ctx = LbmContext()) {
    // Determine which fd to send on. A client sends under send_mu_: one
    // message's writes must not interleave with another thread's, and a
    // redial replaces fd_.
    std::unique_lock<std::mutex> send_lock;
    sock::socket_t send_fd;
    std::shared_ptr<Conn> conn;  // keeps send_fd open during the send
    if (IsClient()) {
      send_lock = std::unique_lock<std::mutex>(send_mu_);
      if (!EnsureConnected()) return ECONNREFUSED;
      send_fd = fd_;
    } else {
      // Server mode: use client_info_.fd_ set by Recv
      send_fd = meta.client_info_.fd_;
      if (send_fd == sock::kInvalidSocket) {
        HLOG(kError, "SocketTransport::Send(server) - no client_info_.fd_ set");
        return -1;
      }
      conn = FindConn(send_fd);
      if (conn == nullptr) return ENOTCONN;  // that client is gone
    }

    // 1. Serialize metadata via GlobalSerialize directly into the buffer
    //    we will hand to writev — no intermediate std::string copy.
    std::vector<char> meta_buf;
    {
      ctp::ipc::GlobalSerialize<std::vector<char>> ar(meta_buf);
      ar(meta);
      ar.Finalize();
    }

    // 2. Build iovec: [4-byte BE length prefix][metadata][bulk0][bulk1]...
    uint32_t meta_len = sock::HostToNet32(static_cast<uint32_t>(meta_buf.size()));

    int iov_count = 2;
    for (size_t i = 0; i < meta.send.size(); ++i) {
      if (meta.send[i].flags.Any(BULK_XFER)) {
        iov_count++;
      }
    }

    std::vector<sock::IoBuffer> iov(iov_count);
    int idx = 0;
    iov[idx].base = &meta_len;
    iov[idx].len = sizeof(meta_len);
    idx++;
    iov[idx].base = meta_buf.data();
    iov[idx].len = meta_buf.size();
    idx++;

    for (size_t i = 0; i < meta.send.size(); ++i) {
      if (!meta.send[i].flags.Any(BULK_XFER)) continue;
      iov[idx].base = meta.send[i].data.ptr_;
      iov[idx].len = meta.send[i].size;
      idx++;
    }

    // 3. Single writev syscall
    ssize_t sent = sock::SendV(send_fd, iov.data(), idx);
    if (sent < 0) {
      int err = sock::GetError();
      HLOG(kError, "SocketTransport::Send - writev failed: {}", sock::GetErrorString());
      if (err == 0) err = EIO;
      // The stream may now hold part of this message, so the connection
      // cannot carry another one. A client drops it and redials on its next
      // Send (ZeroMQ reconnects a DEALER the same way); without this a peer
      // that restarted stayed unreachable for the life of the connection.
      if (IsClient()) DropConnection();
      return err;
    }
    return 0;
  }

  /**
   * Block up to timeout_ms until there is something to receive: data, EOF or
   * an error, or, in server mode, a new connection. The receiving thread's:
   * a loop around Recv without this never sleeps, and the kernel then takes
   * its core away for milliseconds, also halfway through a message.
   * @param timeout_ms longest wait
   * @return >0 if there may be something, else 0 or -1
   */
  int PollRecv(int timeout_ms) {
    if (IsClient()) {
      if (fd_ == sock::kInvalidSocket) return 0;
      return sock::PollRead(fd_, timeout_ms);
    }
    std::vector<sock::socket_t> fds;
    fds.reserve(conns_.size() + 1);
    fds.push_back(listen_fd_);
    for (const auto &conn : conns_) fds.push_back(conn->fd_);
    return sock::PollReadMulti(fds.data(), static_cast<int>(fds.size()),
                               timeout_ms) >= 0
               ? 1
               : 0;
  }

  /** Unified Recv: accept, iterate events, recv metadata + bulks */
  template <typename MetaT>
  ClientInfo Recv(MetaT& meta, const LbmContext& ctx = LbmContext()) {
    ClientInfo info;
    if (IsClient()) {
      if (fd_ == sock::kInvalidSocket) {
        // Dropped after a failed send; the next Send redials.
        info.rc = EAGAIN;
        return info;
      }
      if (em_) {
        auto it = std::find_if(fired_events_.begin(), fired_events_.end(),
            [this](const EventInfo &e) { return e.trigger_.fd_ == fd_; });
        if (it != fired_events_.end()) {
          fired_events_.erase(it);
        }
      }
      info.fd_ = fd_;
      if (cut_) {
        info.rc = -1;  // what comes next is the rest of that message
        return info;
      }
      info.rc = RecvAll(fd_, meta, ctx);
      cut_ = meta.client_info_.cut_;
      return info;
    }

    // Server mode: accept new clients (non-blocking)
    AcceptNewClient();

    if (em_) {
      // Iterate fired_events_ (only client fds — listen_fd_ has no action)
      for (auto it = fired_events_.begin(); it != fired_events_.end();) {
        sock::socket_t fd = it->trigger_.fd_;
        info.rc = RecvAll(fd, meta, ctx);
        info.fd_ = fd;
        if (info.rc == EAGAIN) {
          it = fired_events_.erase(it);
          continue;
        }
        if (info.rc != 0 || meta.client_info_.cut_) {
          DropConn(fd);
        } else {
          // To the back: the other connections' messages come first.
          std::rotate(it, it + 1, fired_events_.end());
        }
        return info;
      }
      // Fall through to poll all client fds directly when fired_events_
      // is exhausted (data may be on sockets that epoll hasn't re-armed yet)
    }

    // Poll all client fds directly, one message from each in turn: starting
    // at the first every time, a busy peer would starve those after it.
    const size_t n = conns_.size();
    const size_t start = n == 0 ? 0 : next_conn_ % n;
    for (size_t k = 0; k < n; ++k) {
      const size_t i = (start + k) % n;
      sock::socket_t fd = conns_[i]->fd_;
      info.rc = RecvAll(fd, meta, ctx);
      info.fd_ = fd;
      if (info.rc == EAGAIN) continue;
      next_conn_ = i + 1;
      if (info.rc != 0 || meta.client_info_.cut_) DropConn(fd);
      return info;
    }
    info.rc = EAGAIN;
    return info;
  }

 private:
  /** Longest a client dial may block the calling thread (ms). A dead or
   *  partitioned host never answers the handshake; an unbounded connect()
   *  there stalled the dialing net worker for minutes. */
  static constexpr int kDialTimeoutMs = 2000;

  /**
   * Client mode: make sure fd_ holds a live connection, dialing if it was
   * dropped or the peer closed it.
   * @param err receives why a TCP dial failed (may be null)
   * @return true if fd_ is connected.
   */
  bool EnsureConnected(sock::ConnectError *err = nullptr) {
    // A peer that restarted reset this connection; the kernel would still
    // accept the next write and lose it, so check before sending.
    if (fd_ != sock::kInvalidSocket && sock::PeerClosed(fd_)) DropConnection();
    if (fd_ != sock::kInvalidSocket) return true;
    if (protocol_ == "ipc") {
      fd_ = sock::Connect(addr_, port_, protocol_);
    } else {
      fd_ = sock::ConnectTimed(addr_, port_, kDialTimeoutMs, err);
      if (fd_ != sock::kInvalidSocket) sock::SetSendBuf(fd_, 4 * 1024 * 1024);
    }
    if (fd_ == sock::kInvalidSocket) return false;
    sock::SetNonBlocking(fd_, true);
    if (em_) em_->AddEvent(fd_, kDefaultReadEvent, &fired_action_);
    return true;
  }

  /** Client mode: close the connection after a failed send; the next Send
   *  dials a new one. */
  void DropConnection() {
    if (fd_ == sock::kInvalidSocket) return;
    if (em_) em_->RemoveEvent(fd_);
    RemoveFiredEvent(fd_);
    sock::Close(fd_);
    fd_ = sock::kInvalidSocket;
    cut_ = false;  // the next connection starts at a message boundary
  }

  /** Recv metadata + bulks on a specific fd */
  template <typename MetaT>
  int RecvAll(sock::socket_t fd, MetaT& meta, const LbmContext& ctx) {
    int rc = RecvMetadata(fd, meta, ctx);
    if (rc != 0) return rc;
    meta.client_info_.fd_ = fd;
    if (meta.client_info_.cut_) return 0;  // Recv() gives up the connection
    // Set up recv entries from send descriptors
    for (const auto& send_bulk : meta.send) {
      Bulk recv_bulk;
      recv_bulk.size = send_bulk.size;
      recv_bulk.flags = send_bulk.flags;
      recv_bulk.data = ctp::ipc::FullPtr<char>::GetNull();
      meta.recv.push_back(recv_bulk);
    }
    return RecvBulks(fd, meta, ctx);
  }

  /** Pure recv metadata on a specific fd */
  template <typename MetaT>
  int RecvMetadata(sock::socket_t fd, MetaT& meta, const LbmContext& ctx) {
    (void)ctx;
    uint32_t net_len = 0;
    int rc = sock::RecvExact(fd, reinterpret_cast<char*>(&net_len),
                             sizeof(net_len));
    if (rc == EAGAIN) return EAGAIN;
    if (rc != 0) return -1;

    uint32_t meta_len = sock::NetToHost32(net_len);
    // Recv straight into the deserialize buffer — no string intermediate.
    std::vector<char> meta_buf(meta_len);
    do {
      rc = sock::RecvExact(fd, meta_buf.data(), meta_len);
      // The length came alone: the rest of the frame is on its way.
    } while (rc == EAGAIN && sock::AwaitRest(fd));
    if (rc != 0) return -1;

    try {
      ctp::ipc::GlobalDeserialize<std::vector<char>> ar(meta_buf);
      ar(meta);
      // A short or foreign frame does not throw; it fails the archive. Drop
      // it like a dead link rather than handing on a half-decoded message
      // (#1353).
      if (ar.Failed()) {
        HLOG(kError, "Socket RecvMetadata: malformed frame dropped (len={})",
             meta_len);
        return -1;
      }
    } catch (const std::exception& e) {
      HLOG(kFatal, "Socket RecvMetadata: Deserialization failed - {} (len={})",
           e.what(), meta_len);
      return -1;
    }
    return 0;
  }

  /** Pure recv bulks on a specific fd */
  template <typename MetaT>
  int RecvBulks(sock::socket_t fd, MetaT& meta, const LbmContext& ctx) {
    (void)ctx;
    for (size_t i = 0; i < meta.recv.size(); ++i) {
      if (!meta.recv[i].flags.Any(BULK_XFER)) continue;

      char* buf = meta.recv[i].data.ptr_;
      bool allocated = false;
      if (!buf) {
        buf = static_cast<char*>(std::malloc(meta.recv[i].size));
        allocated = true;
        // The size is the sender's declaration; a huge one fails here.
        if (!buf && meta.recv[i].size != 0) {
          HLOG(kError, "SocketTransport RecvBulks: cannot allocate {} bytes",
               meta.recv[i].size);
          return ENOMEM;
        }
      }

      int rc;
      while (true) {
        rc = sock::RecvExact(fd, buf, meta.recv[i].size);
        if (rc != EAGAIN) break;
        if (!sock::AwaitRest(fd)) {
          rc = -1;
          break;
        }
      }

      if (rc != 0) {
        if (allocated) std::free(buf);
        return sock::GetError();
      }

      if (allocated) {
        meta.recv[i].data.ptr_ = buf;
        // Use a distinct sentinel (UINT32_MAX-1, UINT32_MAX-1) — not
        // AllocatorId::GetNull() (UINT32_MAX, UINT32_MAX) — so
        // LoadTaskArchive::bulk and ClearRecvHandles can distinguish a
        // SocketTransport-owned raw std::malloc'd buffer from a CTP
        // MallocAllocator buffer (whose backend id is also Null but whose
        // ptr_ is offset 16 bytes inside the real malloc region).
        meta.recv[i].data.shm_.alloc_id_ =
            ctp::ipc::AllocatorId(UINT32_MAX - 1, UINT32_MAX - 1);
        meta.recv[i].data.shm_.off_ = reinterpret_cast<size_t>(buf);
      }
    }
    return 0;
  }

  /** Server mode: an accepted connection. Its socket closes with the last
   *  owner, so the descriptor's number can't go to another socket while an
   *  answer is being written to it. */
  struct Conn {
    explicit Conn(sock::socket_t fd) : fd_(fd) {}
    ~Conn() { sock::Close(fd_); }
    Conn(const Conn &) = delete;
    Conn &operator=(const Conn &) = delete;
    const sock::socket_t fd_;
  };

  /**
   * Server mode: look up an accepted connection. Any thread.
   * @param fd its descriptor
   * @return the connection, null when it was dropped
   */
  std::shared_ptr<Conn> FindConn(sock::socket_t fd) {
    std::lock_guard<std::mutex> lock(conns_mu_);
    for (const auto &conn : conns_) {
      if (conn->fd_ == fd) return conn;
    }
    return nullptr;
  }

  /**
   * Server mode: drop a connection and every trace of its descriptor. The
   * number goes to the next socket this process opens, often one of ZeroMQ's:
   * an event left behind would read from that one, and close it (#1706).
   * @param fd its descriptor
   */
  void DropConn(sock::socket_t fd) {
    if (em_) em_->RemoveEvent(fd);  // before the close
    RemoveFiredEvent(fd);
    std::shared_ptr<Conn> last;  // closes outside the lock
    std::lock_guard<std::mutex> lock(conns_mu_);
    for (auto it = conns_.begin(); it != conns_.end(); ++it) {
      if ((*it)->fd_ != fd) continue;
      last = std::move(*it);
      conns_.erase(it);
      break;
    }
  }

  /** Accept a single pending connection (non-blocking, no loop) */
  void AcceptNewClient() {
    if (IsClient()) return;
    sock::socket_t fd = sock::Accept(listen_fd_);
    if (fd == sock::kInvalidSocket) return;
    if (protocol_ != "ipc") {
      sock::SetTcpNoDelay(fd);
    }
    sock::SetRecvBuf(fd, 4 * 1024 * 1024);
    sock::SetNonBlocking(fd, true);
    {
      std::lock_guard<std::mutex> lock(conns_mu_);
      conns_.push_back(std::make_shared<Conn>(fd));
    }
    if (em_) {
      em_->AddEvent(fd, kDefaultReadEvent, &fired_action_);
    }
  }

  /** Remove all fired events for a given fd */
  void RemoveFiredEvent(sock::socket_t fd) {
    fired_events_.erase(
        std::remove_if(fired_events_.begin(), fired_events_.end(),
            [fd](const EventInfo &e) { return e.trigger_.fd_ == fd; }),
        fired_events_.end());
  }

  std::string addr_;
  std::string protocol_;
  int port_;
  bool cut_ = false;  ///< client: a message was left unread halfway
  sock::socket_t fd_;           // Client mode: connected socket (or invalid
                                // after a failed send, until the redial)
  std::mutex send_mu_;          // Client mode: serializes Send and redial
  sock::socket_t listen_fd_;    // Server mode: listening socket
  std::vector<std::shared_ptr<Conn>> conns_;  // Server mode: accepted clients.
  size_t next_conn_ = 0;  ///< Server mode: the connection Recv tries first.
                                              // The receiving thread's; others
                                              // read it under conns_mu_
  std::mutex conns_mu_;
  EventManager *em_;
  std::vector<EventInfo> fired_events_;  // Events fired by EventManager
  SocketFiredAction fired_action_;       // Action that populates fired_events_
};

}  // namespace ctp::lbm
