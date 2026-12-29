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
 * Task archive implementations for bulk transfer support
 * Contains SaveTaskArchive and LoadTaskArchive bulk() method implementations
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>

#include "clio_runtime/task_archives.h"
#include "clio_runtime/ipc_manager.h"
#include "clio_ctp/util/logging.h"
#include <clio_ctp/util/gpu_api.h>

namespace clio::run {

SaveTaskArchive::SaveTaskArchive(MsgType msg_type,
                                 ctp::lbm::Transport *lbm_transport)
    : NetTaskArchive(msg_type),
      serializer_(buffer_),
      lbm_transport_(lbm_transport) {
  buffer_.reserve(256);
}

SaveTaskArchive::SaveTaskArchive(SaveTaskArchive &&other) noexcept
    : NetTaskArchive(std::move(other)),
      buffer_(std::move(other.buffer_)),
      serializer_(buffer_, true),
      lbm_transport_(other.lbm_transport_),
      staged_(std::move(other.staged_)) {
  other.lbm_transport_ = nullptr;
}

SaveTaskArchive::~SaveTaskArchive() = default;

/**
 * SaveTaskArchive bulk transfer implementation
 * Adds bulk descriptor to send vector with proper Expose handling
 * @param ptr Shared memory pointer to the data
 * @param size Size of the data in bytes
 * @param flags Transfer flags (BULK_XFER or BULK_EXPOSE)
 */
void SaveTaskArchive::bulk(ctp::ipc::ShmPtr<> ptr, size_t size, uint32_t flags) {
  ctp::ipc::FullPtr<char> full_ptr = CLIO_IPC->ToFullPtr(ptr).template Cast<char>();
  // DEVICE MEMORY IS STAGED THROUGH THE HOST. A task bound for another node
  // can carry a bulk buffer that lives in GPU memory -- a paged vector's
  // frame being written back to the node that owns its blob -- and the
  // transport copies bulk bytes with a host memcpy inside Send. On Aurora
  // that was zmq_send(0xff000000112e0000, 65536) dying in memmove, on the
  // first cross-node page flush of a two-node kmeans. Managed memory is
  // host-readable and needs nothing; device-only memory is copied once into
  // a buffer this archive owns for as long as the send needs it.
  if (size != 0 && full_ptr.ptr_ != nullptr &&
      ctp::IsDevicePointer(full_ptr.ptr_)) {
    staged_.emplace_back(new char[size]);
    char *host = staged_.back().get();
    ctp::DeviceAwareMemcpy(host, full_ptr.ptr_, size);
    full_ptr.ptr_ = host;
    full_ptr.shm_ = ctp::ipc::ShmPtr<char>::GetNull();
  }
  ctp::lbm::Bulk bulk;
  bulk.data = full_ptr;
  bulk.size = size;
  bulk.flags.bits_ = flags;

  // If lbm_client is provided, automatically call Expose for RDMA registration
  if (lbm_transport_) {
    bulk = lbm_transport_->Expose(bulk.data, bulk.size, bulk.flags.bits_);
  }

  send.push_back(bulk);

  // Track count of BULK_XFER entries for proper ZMQ_SNDMORE handling
  if (flags & BULK_XFER) {
    send_bulks++;
  }
}

/**
 * Copy one received bulk into a buffer the task owns, bounded by what the
 * message actually carried.
 *
 * `size` comes from the deserialized task and `bulk.size` from the transport
 * (the bytes it received). They can disagree, and copying `size` bytes from a
 * `bulk.size` buffer would read past its end. The task still gets the
 * `size`-byte buffer it expects; any bytes the message did not carry are zero.
 * @param bulk The received bulk (data and the size actually received)
 * @param size The size the task declares for this bulk
 * @return The owned buffer (null if allocation failed)
 */
ctp::ipc::FullPtr<char> LoadTaskArchive::CopyInBulk(const ctp::lbm::Bulk &bulk,
                                                    size_t size) {
  ctp::ipc::FullPtr<char> buf = CLIO_IPC->AllocateBuffer(size);
  if (buf.ptr_) {
    size_t carried = bulk.data.ptr_ ? bulk.size : 0;
    size_t n = carried < size ? carried : size;
    if (n) memcpy(buf.ptr_, bulk.data.ptr_, n);
    if (n < size) memset(buf.ptr_ + n, 0, size - n);
    if (size > carried) {
      HLOG(kError,
           "[LoadTaskArchive::bulk] task declares {} bytes but the message "
           "carried {}; the rest is zero-filled",
           size, carried);
    }
  }
  ++daemon_allocated_bulk_count_;
  return buf;
}

/**
 * LoadTaskArchive bulk transfer implementation
 * Handles both SerializeIn and SerializeOut modes
 * @param ptr Reference to shared memory pointer (output parameter for SerializeIn)
 * @param size Size of the data in bytes
 * @param flags Transfer flags (BULK_XFER or BULK_EXPOSE)
 */
void LoadTaskArchive::bulk(ctp::ipc::ShmPtr<> &ptr, size_t size, uint32_t flags) {
  if (msg_type_ == MsgType::kSerializeIn) {
    // SerializeIn mode (input) - Get pointer from recv vector at current index
    // The task itself doesn't have a valid pointer during deserialization,
    // so we look into the recv vector and use the FullPtr at the current index
    if (current_bulk_index_ < recv.size()) {
      if (!recv[current_bulk_index_].data.shm_.IsNull()) {
        if (recv[current_bulk_index_].desc != nullptr) {
          // ZMQ zero-copy recv: the data currently lives in a
          // libzmq-owned zmq_msg_t buffer (RecvBulks stored its handle
          // in Bulk::desc). Pointing the task directly at it leaks that
          // zmq_msg_t on every inbound BULK_XFER: FreeBuffer cannot free
          // libzmq memory (so the TASK_DATA_OWNER destructor path can't
          // reclaim it — see admin_runtime.cc RecvIn), and the only
          // ClearRecvHandles call sites are the client *response* path,
          // never this server inbound path. Instead, copy into an owned
          // CHI buffer so the existing daemon_allocated_bulk_count_ /
          // TASK_DATA_OWNER machinery frees it safely; the caller then
          // frees the now-unreferenced zmq_msg_t via ClearRecvHandles
          // immediately after AllocLoadTask. One extra 1 MiB memcpy on
          // the TCP path (which already memcpys); SHM path (desc==null)
          // stays zero-copy and untouched.
          ctp::ipc::FullPtr<char> buf =
              CopyInBulk(recv[current_bulk_index_], size);
          ptr = buf.shm_.template Cast<void>();
          recv[current_bulk_index_].data = buf;
        } else if (recv[current_bulk_index_].data.shm_.alloc_id_ ==
                       ctp::ipc::AllocatorId(UINT32_MAX - 1,
                                              UINT32_MAX - 1)) {
          // SocketTransport (IPC/TCP-socket) recv: the buffer was
          // std::malloc'd in SocketTransport::RecvBulks and tagged with
          // the (UINT32_MAX-1, UINT32_MAX-1) sentinel. ClearRecvHandles
          // will std::free it immediately after AllocLoadTask returns —
          // pointing the task straight at recv[i].data leaves a dangling
          // ptr that the worker later memcpy()s in e.g.
          // bdev::Runtime::WriteToRam (ASan: heap-use-after-free). Mirror
          // the ZMQ path: copy into a CTP buffer the task owns via
          // TASK_DATA_OWNER, leaving recv[i].data alone so
          // ClearRecvHandles still frees the malloc'd buffer.
          ptr = CopyInBulk(recv[current_bulk_index_], size)
                    .shm_.template Cast<void>();
        } else {
          // Valid ShmPtr, no zmq handle: SHM transport (data already in
          // shared memory) — keep zero-copy, unless the task claims more
          // bytes than the message carried: then readers of `size` bytes
          // would run past the segment, so give the task an owned,
          // zero-padded copy instead (recv[i].data is left for its owner).
          if (size > recv[current_bulk_index_].size) {
            ptr = CopyInBulk(recv[current_bulk_index_], size)
                      .shm_.template Cast<void>();
          } else {
            ptr = recv[current_bulk_index_].data.shm_.template Cast<void>();
          }
        }
      } else {
        // Null ShmPtr: BULK_EXPOSE via ZMQ/socket where no data was sent.
        // Allocate a buffer for the receiver to fill (e.g., ReadTask).
        // This buffer is owned by the daemon and must be freed when the
        // task is deleted (see daemon_allocated_bulk_count_ usage in
        // admin_runtime.cc RecvIn / SendOut).
        ctp::ipc::FullPtr<char> buf = CLIO_IPC->AllocateBuffer(size);
        ptr = buf.shm_.template Cast<void>();
        recv[current_bulk_index_].data = buf;
        ++daemon_allocated_bulk_count_;
      }
      current_bulk_index_++;
    } else {
      // Error: not enough bulk transfers in recv vector
      ptr = ctp::ipc::ShmPtr<>::GetNull();
      HLOG(kError, "[LoadTaskArchive::bulk] SerializeIn - recv vector empty or exhausted");
    }
  } else if (msg_type_ == MsgType::kSerializeOut) {
    if (current_bulk_index_ < recv.size()) {
      // Post-receive (TCP/IPC path): data arrived in recv buffer
      if (recv[current_bulk_index_].flags.Any(BULK_XFER)) {
        // If the task already has a valid buffer (caller-provided),
        // copy received data into it so the caller's pointer stays valid.
        // This handles the TCP case where the caller allocated a read buffer
        // and expects data to appear there (matching SHM behavior).
        // Note: MallocAllocator uses null alloc_id_, so check IsNull() on
        // the ShmPtr (which checks offset) rather than alloc_id_.
        if (!ptr.IsNull()) {
          ctp::ipc::FullPtr<char> dst = CLIO_IPC->ToFullPtr(ptr).template Cast<char>();
          char *src = recv[current_bulk_index_].data.ptr_;
          // `size` is the caller's own buffer size (the task's field as the
          // caller set it); `recv[i].size` is what the response carried.
          // Never copy more than the caller's buffer holds.
          size_t copy_size = recv[current_bulk_index_].size;
          if (copy_size > size) {
            HLOG(kError,
                 "[LoadTaskArchive::bulk] response carries {} bytes for a "
                 "{}-byte buffer; truncating",
                 copy_size, size);
            copy_size = size;
          }
          if (dst.ptr_ && src) {
            // THE CALLER'S BUFFER MAY BE DEVICE MEMORY. A paged vector's
            // page fault on a blob another node owns is a bdev ReadTask
            // whose destination is the GPU frame; the reply's bytes arrive
            // in host memory and a plain memcpy into the frame is the
            // mirror image of the send-side crash above (kmeans two-node
            // rank 0, __memmove into 0xff00... from RecvOut). Host
            // destinations take the same memcpy as before.
            ctp::DeviceAwareMemcpy(dst.ptr_, src, copy_size);
          }
        } else if (size > recv[current_bulk_index_].size) {
          // No original buffer, and the response carried fewer bytes than
          // the task says it holds: pointing the task at the recv buffer
          // would let readers of `size` bytes run past it. Give it an
          // owned, zero-padded copy instead.
          ptr = CopyInBulk(recv[current_bulk_index_], size)
                    .shm_.template Cast<void>();
        } else {
          // No original buffer — zero-copy, point directly at recv buffer
          ptr = recv[current_bulk_index_].data.shm_.template Cast<void>();
        }
      }
      current_bulk_index_++;
    } else if (lbm_transport_) {
      // Pre-receive: expose task's buffer for RecvBulks (existing RecvOut pattern)
      ctp::ipc::FullPtr<char> buffer = CLIO_IPC->ToFullPtr(ptr).template Cast<char>();
      ctp::lbm::Bulk bulk = lbm_transport_->Expose(buffer, size, flags);
      recv.push_back(bulk);
      if (flags & BULK_XFER) {
        recv_bulks++;
      }
    }
  }
  // kHeartbeat has no bulk transfers
}

/**
 * @param who a sender of messages that are dropped
 * @return whether nothing was logged about it for a minute
 */
static bool LogsAgain(const std::string &who) {
  using Clock = std::chrono::steady_clock;
  static std::mutex mutex;
  static std::unordered_map<std::string, Clock::time_point> last;
  std::lock_guard<std::mutex> lock(mutex);
  if (last.size() >= 1024) last.clear();
  const auto now = Clock::now();
  const auto [at, is_new] = last.try_emplace(who, now);
  if (!is_new && now - at->second < std::chrono::minutes(1)) return false;
  at->second = now;
  return true;
}

void LogForeignMessage(const NetTaskArchive &archive, const char *sender) {
  const u32 theirs = ProtocolOf(archive.protocol_mark_);
  const ctp::lbm::ClientInfo &from = archive.client_info_;
  std::string who = sender;
  // A client names itself "host:pid"; ZeroMQ makes up binary names for others.
  const bool named = !from.identity_.empty() &&
                     std::all_of(from.identity_.begin(), from.identity_.end(),
                                 [](unsigned char c) { return std::isprint(c); });
  if (named) who += " '" + from.identity_ + "'";
  if (!from.peer_.empty()) who += " at " + from.peer_;
  if (!LogsAgain(who + std::to_string(theirs))) return;
  HLOG(kError, "dropped a message from {} that runs another build: its "
       "protocol number is {}, this process's is {}{}. Use the same build "
       "everywhere", who, theirs, OwnProtocol(),
       theirs == 0 ? " (0: a build from before the number)" : "");
}

}  // namespace clio::run
