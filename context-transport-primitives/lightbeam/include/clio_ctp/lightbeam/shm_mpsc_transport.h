/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 * This file is part of IOWarp Core.
 * BSD 3-Clause License. See LICENSE file.
 */

#ifndef CTP_INCLUDE_LIGHTBEAM_SHM_MPSC_TRANSPORT_H
#define CTP_INCLUDE_LIGHTBEAM_SHM_MPSC_TRANSPORT_H

// =============================================================================
// Named multi-producer / single-consumer (MPSC) shared-memory transport.
// Issue #642.
//
// Unlike the legacy ShmTransport (where every caller supplied its own pair of
// SPSC rings inside a per-task FutureShm), this transport owns ONE named SHM
// segment created at server init. Many producers SendBytes into it
// concurrently; a single consumer RecvBytes. Data moves in <=32KB chunks
// through a ring carved out of the segment, coordinated by the
// ShmTransportHeader below. Each chunk self-describes its producing connection,
// its offset within the producer's message, and the total message size, so the
// single consumer can de-multiplex interleaved messages by connection id.
// =============================================================================

#include <cstdint>
#include <string>

#include "clio_ctp/constants/macros.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_ctp/types/atomic.h"

namespace ctp::lbm {

// --- Tunables ---------------------------------------------------------------
// Default transfer space when the caller does not specify one (minus the
// header, this is the ring capacity).
//
// Sizing note (issue #768 deadlock): the ring holds
// (segment / kShmMpscChunkSize) fixed slots, which bounds the number of
// in-flight messages per direction. SendBytes()/ClaimSlot() BLOCK when the
// ring is full (they only bail if the peer process dies). A client that issues
// N async ops before waiting (e.g. cr_cli_cfs fires 16 AsyncAppend, cr_cli_cfs
// rename fires 12 renames + 12 readdirs) needs the ring to hold ~N messages in
// EACH direction: with too few slots the client blocks in SendIn (request ring
// full) while the worker blocks in SendOut (response ring full) and neither
// drains the other -> a bidirectional deadlock (reproduced under boost
// coroutines in the deps-cpu container). 128KB gave only 4 slots. 1MB gives 32
// slots, comfortably above the runtime's realistic per-thread async fan-out
// (>=16-24 outstanding), which restores forward progress. (A fully
// deadlock-proof design would make SendOut non-blocking/deferred; tracked
// separately.)
static constexpr size_t kShmMpscDefaultSegmentSize = 1024 * 1024;
// Per-chunk cap: SendBytes/RecvBytes move at most this many bytes per xfer slot.
static constexpr size_t kShmMpscChunkSize = 32 * 1024;
// Number of in-flight transfer slots the ring tracks (bounds concurrency).
//
// This is the fixed descriptor-array size in ShmTransportHeader and the upper
// bound on max_inflight_ (= min(kShmMpscMaxXfers, num_slots_)). It MUST be >=
// the ring's slot count for the segment to be fully usable: the runtime's
// inbound ring is now a single 128MB segment (128MB / 32KB = 4096 slots), so a
// smaller cap here would pin in-flight capacity far below the ring size (256
// slots = only 8MB) and waste the rest. 4096 covers the 128MB inbound ring;
// smaller rings (e.g. the 1MB client response ring, 32 slots) just leave the
// tail of the descriptor array unused. The array costs ~40 bytes/slot, so the
// header is ~160KB — carved out of the segment ahead of the ring (see
// ServerInit), negligible against a 128MB segment and acceptable against 1MB.
static constexpr size_t kShmMpscMaxXfers = 4096;

// --- Per-chunk transfer descriptor (lives in the SHM header) ----------------
// One producer fills this in, sets ready_, and the consumer drains it. conn_id_
// identifies which client connection produced the chunk (for de-mux / dead-
// connection skipping on the consumer side).
struct ShmXferHeader {
  ctp::u64 conn_id_;     // Producing connection's id
  // Who claimed this slot, and for which transfer: pid in the low 32 bits, low
  // 32 bits of (xfer id + 1) in the high ones; 0 = never claimed. Setting it IS
  // the claim (ClaimSlot), so a claimed slot always has an owner whose death
  // the consumer can see, and an owner left by the slot's previous use can't be
  // taken for the current one (#1574).
  ctp::ipc::atomic<ctp::u64> owner_;
  ctp::u32 xfer_off_;    // Absolute ring byte offset of this chunk's slot
  ctp::u32 xfer_size_;   // Number of bytes in this chunk
  ctp::u32 rem_off_;     // Offset of this chunk within the producer's message
  ctp::u32 rem_size_;    // Total size of the producer's message
  ctp::ipc::atomic<bool> ready_;  // Producer sets after memcpy; consumer clears

  CTP_CROSS_FUN ShmXferHeader()
      : conn_id_(0), xfer_off_(0), xfer_size_(0), rem_off_(0), rem_size_(0) {
    owner_.store(0);
    ready_.store(false);
  }
};

// --- Segment header (placement-new'd at the start of the SHM data region) ---
// Created once by the server; clients attach and read/CAS it. The ring buffer
// is the segment bytes immediately following this header.
struct ShmTransportHeader {
  // MUST STAY FIRST. This header is a cross-process ABI: producer and consumer
  // are separate binaries that both compute the ring base as
  // `data_ + sizeof(ShmTransportHeader)`. If they were built from different
  // versions of this file, every other field — and the ring itself — lands at a
  // different offset, and the mismatch shows up as the consumer spinning
  // forever on a message it can never reassemble rather than as any kind of
  // error. Keeping the tag at offset 0 means a client can always read it
  // correctly no matter how badly the rest of the layout disagrees, so
  // ClientInit can reject the segment outright. (Cost me a 300s "hang" that was
  // really just a stale test binary.)
  ctp::u64 abi_tag_;

  // Drawn at random by ServerInit. A process that creates its ring again does
  // so under the same name; the id tells a producer that is attached to the
  // earlier one, which nobody reads any more (#1706).
  ctp::u64 ring_id_;

  ctp::ipc::atomic<ctp::u64> connection_id_; // Next client connection id
  // The consumer writes the head and the producers the tail, so each has a
  // cache line of its own.
  alignas(64) ctp::ipc::atomic<ctp::u64> xfer_id_head_;  // Next to consume
  alignas(64) ctp::ipc::atomic<ctp::u64> xfer_id_tail_;  // Next to reserve
  alignas(64) int pid_;                      // Server pid (liveness probe)
  int tid_;                                  // Server tid (ServerInit caller)
  size_t max_capacity_;                      // Ring capacity (segment - header)

  // --- Park/signal rendezvous (avoids polling an unpollable ring) -----------
  // The ring has no fd, so a drainer would otherwise have to sleep-poll. These
  // two fields let it block on its EventManager instead and be woken by a
  // producer, futex-style:
  //   consumer_tid_    the OS tid of the thread draining this ring, published
  //                    by RegisterConsumer(). 0 = nobody is draining (producers
  //                    then skip the wake entirely).
  //   consumer_parked_ 1 while that thread is blocked in EventManager::Wait.
  //                    Producers signal ONLY when this is set, so a drainer
  //                    that is awake and working through a burst costs the
  //                    producers no syscalls at all — the wake is paid for once
  //                    per idle->busy transition, not once per message.
  // Both are in the SHM header because the ring is already the cross-process
  // rendezvous; no side-channel RPC is needed to learn who to wake.
  ctp::ipc::atomic<int> consumer_tid_;
  ctp::ipc::atomic<ctp::u32> consumer_parked_;

  ShmXferHeader xfers_[kShmMpscMaxXfers];    // In-flight chunk descriptors

  // The ring is divided into fixed kShmMpscChunkSize slots; slot id `xfer_id`
  // owns ring position (xfer_id % num_slots) * kShmMpscChunkSize. Because the
  // single xfer_id_tail_ counter assigns both the descriptor slot AND the ring
  // position, slot-id order and ring-offset order can never diverge — which is
  // what lets the consumer free a slot simply by advancing xfer_id_head_.
  CTP_CROSS_FUN ShmTransportHeader()
      : abi_tag_(0), ring_id_(0), pid_(0), tid_(0), max_capacity_(0) {
    connection_id_.store(0);
    xfer_id_head_.store(0);
    xfer_id_tail_.store(0);
    consumer_tid_.store(0);
    consumer_parked_.store(0);
    // xfers_[] are default-constructed (ready_ = false).
  }
};

/**
 * Layout fingerprint stamped into ShmTransportHeader::abi_tag_ at ServerInit
 * and verified by ClientInit. Folds in every constant that moves the ring base
 * or reinterprets a slot, so a producer and consumer built from different
 * revisions of this file refuse to talk instead of silently corrupting.
 */
CTP_CROSS_FUN inline ctp::u64 ShmMpscAbiTag() {
  constexpr ctp::u64 kMagic = 0x53484D5053433032ull;  // "SHMPSC02"
  return kMagic ^ (static_cast<ctp::u64>(sizeof(ShmTransportHeader)) * 1000003ull) ^
         (static_cast<ctp::u64>(sizeof(ShmXferHeader)) * 31ull) ^
         (static_cast<ctp::u64>(kShmMpscChunkSize) << 7) ^
         static_cast<ctp::u64>(kShmMpscMaxXfers);
}

}  // namespace ctp::lbm

// The transport class itself is host-only: it drives named OS shared memory and
// uses std:: containers for consumer-side reassembly. The structs above stay
// cross-platform so they can describe the layout from any context.
#if CTP_IS_HOST

#include <cerrno>
#include <random>
#include <cstring>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <vector>

// allocator.h must be entered before memory_backend.h/posix_shm_mmap.h: the two
// form a circular include and only the allocator-first order defines
// MemoryBackendId (== AllocatorId) before allocator.h references it.
#include "clio_ctp/memory/allocator/allocator.h"
// lightbeam.h gives the LbmMeta/Bulk/ClientInfo/BULK_* surface used by the
// high-level Send/Recv below; local_serialize.h serializes the metadata.
#include "clio_ctp/data_structures/serialization/local_serialize.h"
// EventManager supplies the cross-process wake (Signal -> signalfd) that lets a
// drainer block on this fd-less ring instead of sleep-polling it.
#include "clio_ctp/lightbeam/event_manager.h"
#include "clio_ctp/lightbeam/lightbeam.h"
#include "clio_ctp/memory/backend/posix_shm_mmap.h"
#include "clio_ctp/thread/thread_model_manager.h"
#include "clio_ctp/util/timer.h"

namespace ctp::lbm {

// DONTWAIT: RecvBytes returns -EAGAIN instead of blocking, both when nothing is
// in flight and when what is in flight has not been published within
// kShmMpscSpinUs. A worker drains the runtime's rings, so one slow or dead
// client must not hold it (#1574).
static constexpr ctp::u32 SHM_MPSC_DONTWAIT = 0x1;

// How long a receive waits for a transfer already under way before it looks at
// whether the sender still exists and, with DONTWAIT, returns (microseconds).
// The copy of a chunk normally ends well within it.
static constexpr double kShmMpscSpinUs = 20.0;
// How often a waiting side checks that the process it waits for still exists
// (microseconds).
static constexpr double kShmMpscLivenessUs = 50'000.0;  // 50 ms
// The first such check of a producer that finds the ring full comes sooner: it
// may be a runtime worker answering a client that is gone.
static constexpr double kShmMpscFirstLivenessUs = 1'000.0;  // 1 ms

// A transfer that a live process has held for this long is reported, once.
static constexpr double kShmMpscReportUs = 5'000'000.0;  // 5 s

class ShmMpscTransport {
 public:
  ctp::ipc::PosixShmMmap backend_;
  ShmTransportHeader *hdr_ = nullptr;  // at backend_.data_
  char *ring_ = nullptr;               // backend_.data_ + sizeof(header)
  size_t cap_ = 0;                     // == hdr_->max_capacity_
  size_t num_slots_ = 0;               // ring capacity in kShmMpscChunkSize slots
  size_t max_inflight_ = 0;            // min(kShmMpscMaxXfers, num_slots_)
  bool is_server_ = false;
  bool inited_ = false;
  ctp::u64 conn_id_ = 0;  // this client's connection id (server: 0)
  std::string name_;

  // Serializes this connection's producers. A conn_id is one ordered stream at
  // the consumer (which reassembles a single message per conn_id at a time), so
  // when one client object is shared by multiple sender threads — as
  // IpcManager::GetOrCreateShmConn caches and shares one conn per destination —
  // their messages must not interleave chunks under the shared conn_id. Held
  // across the whole message; a blocking std::mutex (not a spinlock) because
  // SendBytes yields waiting for ring capacity. Uncontended when each thread
  // owns its own client.
  std::mutex send_mu_;

  // Consumer-side per-connection reassembly state (single-threaded: the one
  // Recv consumer owns this map). TODO(#642): swap for mcsp_unordered_map once
  // look-ahead lets multiple drain helpers touch it.
  struct RecvConn {
    std::vector<char> buf;
    int pid = 0;               // the producing process
    ctp::u64 seen_ticks = 0;   // when its first chunk was received
    ctp::u32 total = 0;
    ctp::u32 received = 0;
  };
  std::unordered_map<ctp::u64, RecvConn> recv_conns_;

  // The transfer the consumer is waiting on, if any: when it was first seen
  // unpublished, and when its owner was last found alive.
  struct Stall {
    bool active = false;
    ctp::u64 xfer_id = 0;
    ctp::u64 seen_ticks = 0;
    ctp::Timepoint checked;
    ctp::Timepoint since;   // first seen unpublished
    bool reported = false;  // ReportStall has logged it
  };
  Stall stall_;
  ctp::Timepoint conns_checked_;  // last DropDeadConns pass
  std::atomic<bool> stopped_{false};  // StopConsumer was called
  ctp::u64 attach_ticks_ = 0;     // when this client attached

  ShmMpscTransport() = default;
  ~ShmMpscTransport() { Shutdown(); }

  ShmMpscTransport(const ShmMpscTransport &) = delete;
  ShmMpscTransport &operator=(const ShmMpscTransport &) = delete;

  /**
   * Server init: create the named segment and place the header at its start.
   * Nothing of an earlier ring of this object is kept: connection ids start
   * over, so a half-received message would swallow the next one of its id.
   * @param name      unique SHM name (e.g. "clio-<tid>")
   * @param xfer_space total transfer space (header + ring); default 128KB.
   */
  bool ServerInit(const std::string &name,
                  size_t xfer_space = kShmMpscDefaultSegmentSize) {
    name_ = name;
    recv_conns_.clear();
    stall_ = Stall();
    stopped_.store(false);
    // The backend enforces a >=1MB minimum and reserves a 64KB header page; the
    // ring only uses the first sizeof(header)+max_capacity bytes of the data
    // region, so request enough and ignore the slack.
    size_t backend_size = xfer_space + kBackendHeaderSizeApprox();
    if (!backend_.shm_init(
            ctp::ipc::MemoryBackendId::Get(
                static_cast<ctp::u32>(ctp::SystemInfo::GetPid()), 0),
            backend_size, name)) {
      return false;
    }
    hdr_ = new (backend_.data_) ShmTransportHeader();
    hdr_->abi_tag_ = ShmMpscAbiTag();
    std::random_device rng;
    hdr_->ring_id_ = (static_cast<ctp::u64>(rng()) << 32 | rng()) | 1;
    hdr_->pid_ = ctp::SystemInfo::GetPid();
    hdr_->tid_ = ctp::SystemInfo::GetTid();
    if (xfer_space <= sizeof(ShmTransportHeader)) {
      xfer_space = sizeof(ShmTransportHeader) + kShmMpscChunkSize;
    }
    cap_ = xfer_space - sizeof(ShmTransportHeader);
    // Clamp to what the data region actually holds.
    size_t avail = backend_.data_capacity_ > sizeof(ShmTransportHeader)
                       ? backend_.data_capacity_ - sizeof(ShmTransportHeader)
                       : 0;
    if (cap_ > avail) cap_ = avail;
    // The ring is sliced into fixed kShmMpscChunkSize slots, so it must hold at
    // least one whole chunk (the backend's >=1MB minimum guarantees the room).
    if (cap_ < kShmMpscChunkSize && avail >= kShmMpscChunkSize) {
      cap_ = kShmMpscChunkSize;
    }
    hdr_->max_capacity_ = cap_;
    ComputeSlots();
    ring_ = backend_.data_ + sizeof(ShmTransportHeader);
    is_server_ = true;
    inited_ = true;
    return true;
  }

  /** Client init: attach to the named segment and take a connection id. */
  bool ClientInit(const std::string &name) {
    name_ = name;
    if (!backend_.shm_attach(name)) {
      return false;
    }
    hdr_ = reinterpret_cast<ShmTransportHeader *>(backend_.data_);
    // Reject a segment laid out by a differently-built peer BEFORE touching any
    // other field — everything below this point (ring base, slot count, the
    // descriptor array) assumes a layout the tag is what proves we share.
    if (hdr_->abi_tag_ != ShmMpscAbiTag()) {
      HLOG(kError,
           "ShmMpscTransport::ClientInit: ABI mismatch on '{}' — segment tag "
           "{:#x} != ours {:#x}. Producer and consumer were built from "
           "different revisions of shm_mpsc_transport.h; rebuild both.",
           name, hdr_->abi_tag_, ShmMpscAbiTag());
      hdr_ = nullptr;
      backend_.shm_detach();
      return false;
    }
    cap_ = hdr_->max_capacity_;
    ComputeSlots();
    ring_ = backend_.data_ + sizeof(ShmTransportHeader);
    conn_id_ = hdr_->connection_id_.fetch_add(1) + 1;  // 0 is reserved
    attach_ticks_ = ctp::SystemInfo::GetBootTicks();
    is_server_ = false;
    inited_ = true;
    return true;
  }

  /** @return the id of the ring this end is attached to, 0 when none */
  ctp::u64 GetRingId() const { return hdr_ == nullptr ? 0 : hdr_->ring_id_; }

  void Shutdown() {
    if (!inited_) return;
    inited_ = false;
    if (is_server_) {
      backend_.shm_destroy();  // unmap + unlink the named segment
    } else {
      backend_.shm_detach();
    }
    hdr_ = nullptr;
    ring_ = nullptr;
  }

  // --- Producer ------------------------------------------------------------
  /**
   * Send `size` bytes as one logical message from this connection. Returns 0 on
   * success, -EPIPE if the server (consumer) process died mid-transfer.
   */
  int SendBytes(const char *data, size_t size) {
    // One message at a time per connection (see send_mu_): keeps a shared
    // client's threads from interleaving chunks under the same conn_id.
    std::lock_guard<std::mutex> lk(send_mu_);
    ctp::u32 rem_off = 0;
    ctp::u32 rem_size = static_cast<ctp::u32>(size);
    while (rem_off < size) {
      // 1. Claim the next xfer slot; the SAME id picks both the descriptor and
      //    the fixed ring slot, so slot-id order == ring-offset order by
      //    construction.
      ctp::u64 xfer_id = 0;
      if (!ClaimSlot(xfer_id)) return -EPIPE;
      // 2. Chunk size (each chunk fits wholly inside one kShmMpscChunkSize slot,
      //    so no ring wraparound is possible within a chunk).
      ctp::u32 xfer_size = static_cast<ctp::u32>(
          (size - rem_off) < kShmMpscChunkSize ? (size - rem_off)
                                               : kShmMpscChunkSize);
      // 3. Ring position derived from the slot id — no second counter to drift.
      size_t ring_pos =
          static_cast<size_t>(xfer_id % num_slots_) * kShmMpscChunkSize;
      std::memcpy(ring_ + ring_pos, data + rem_off, xfer_size);
      // 4. Publish the descriptor, then mark ready (release).
      ShmXferHeader &slot = hdr_->xfers_[xfer_id % kShmMpscMaxXfers];
      slot.conn_id_ = conn_id_;
      slot.xfer_off_ = static_cast<ctp::u32>(ring_pos);
      slot.xfer_size_ = xfer_size;
      slot.rem_off_ = rem_off;
      slot.rem_size_ = rem_size;
      slot.ready_.store(true);
      // 5. Advance.
      rem_off += xfer_size;
    }
    // The whole message is published: wake the drainer if it parked. Done once
    // per message rather than per chunk, and skipped entirely when the drainer
    // is already awake.
    SignalConsumerIfParked();
    return 0;
  }

  /**
   * Claim the next transfer slot for the calling process. Waits while the ring
   * is full.
   *
   * The claim is one compare-and-swap of the slot's owner word, which holds the
   * pid and the transfer id. Only then does xfer_id_tail_ move, and any
   * producer that finds a claimed slot at the tail moves it, so a process killed
   * at any point here leaves either nothing or a slot whose owner is known.
   *
   * Public so a test can stop a process right after its claim.
   *
   * @param xfer_id out: the claimed transfer id
   * @return false when the consumer process is gone
   */
  bool ClaimSlot(ctp::u64 &xfer_id) {
    const ctp::u64 pid = static_cast<ctp::u32>(ctp::SystemInfo::GetPid());
    ctp::Timepoint start;
    double wait_us = kShmMpscFirstLivenessUs;
    bool waiting = false;
    while (true) {
      const ctp::u64 tail = hdr_->xfer_id_tail_.load();
      if (tail - hdr_->xfer_id_head_.load() >= max_inflight_) {
        // Full (or `tail` is already stale). Having room also means the slot's
        // previous use was consumed, since max_inflight_ <= num_slots_.
        if (!waiting) {
          start.Now();
          waiting = true;
        } else if (Elapsed(start) >= wait_us) {
          if (!ConsumerAlive()) return false;
          start.Now();
          wait_us = kShmMpscLivenessUs;
        }
        CTP_THREAD_MODEL->Yield();
        continue;
      }
      ShmXferHeader &slot = hdr_->xfers_[tail % kShmMpscMaxXfers];
      ctp::u64 owner = slot.owner_.load();
      const ctp::u32 use = static_cast<ctp::u32>(tail + 1);
      const ctp::i32 ahead =
          static_cast<ctp::i32>(static_cast<ctp::u32>(owner >> 32) - use);
      if (ahead == 0) {
        AdvanceTail(tail);  // claimed by another producer: help it along
        continue;
      }
      if (ahead > 0) continue;  // `tail` is stale: the slot is in a later use
      // `owner` is from an earlier use. If someone claims this one first, the
      // swap fails, since no owner value ever comes back.
      if (slot.owner_.compare_exchange_strong(
              owner, (static_cast<ctp::u64>(use) << 32) | pid)) {
        AdvanceTail(tail);
        xfer_id = tail;
        return true;
      }
    }
  }

  // --- Park / signal rendezvous --------------------------------------------
  /**
   * Consumer: publish the calling thread as this ring's drainer, so producers
   * know whom to wake. Call once from the drain thread before its first Recv.
   *
   * The caller MUST have SIGUSR1 blocked and a signalfd registered with an
   * EventManager (EventManager::AddSignalEvent, which IpcManagerTls does in its
   * constructor) — otherwise a producer's wake signal takes SIGUSR1's default
   * disposition and kills the process.
   */
  void RegisterConsumer() {
    if (!inited_ || hdr_ == nullptr) return;
    hdr_->consumer_tid_.store(static_cast<int>(ctp::SystemInfo::GetTid()));
  }

  /** Consumer: withdraw as drainer (shutdown). Producers stop signalling —
   *  important because the tid can be recycled by an unrelated thread that does
   *  NOT have SIGUSR1 blocked. */
  void UnregisterConsumer() {
    if (!inited_ || hdr_ == nullptr) return;
    hdr_->consumer_parked_.store(0);
    hdr_->consumer_tid_.store(0);
  }

  /**
   * End every receive that waits for a producer, now and from here on, even in
   * the middle of a message: it returns -EAGAIN. For taking the ring down when
   * the producers may be gone or stuck. Any thread may call it; ServerInit
   * undoes it.
   */
  void StopConsumer() {
    stopped_.store(true);
    SignalConsumerIfParked();
  }

  /** Consumer: true iff nothing is reserved and no message is half-received.
   *  Conservative in the safe direction — a producer reserves its slot
   *  (ClaimSlot) BEFORE copying the payload, so this reports "not empty"
   *  from the instant a send begins, never after it. */
  bool IsEmpty() const {
    if (hdr_ == nullptr) return true;
    return hdr_->xfer_id_head_.load() == hdr_->xfer_id_tail_.load() &&
           recv_conns_.empty();
  }

  /** Consumer: announce that this thread is about to block (or has woken).
   *  Publish BEFORE the final IsEmpty() re-check — see ParkProtocol below. */
  void SetConsumerParked(bool parked) {
    if (hdr_ == nullptr) return;
    hdr_->consumer_parked_.store(parked ? 1u : 0u);
  }

  /**
   * Producer: wake the drainer if it is parked. Called at the end of a
   * completed message (SendBytes), not per chunk.
   *
   * Correctness rests on a Dekker-style handshake against the consumer's park
   * sequence, with both sides using seq_cst:
   *
   *   producer                         consumer
   *   --------                         --------
   *   reserve slot (xfer_id_tail_++)   SetConsumerParked(true)
   *   ...publish payload...            if (IsEmpty()) Wait()
   *   if (consumer_parked_) Signal()   SetConsumerParked(false)
   *
   * Either the producer observes parked_ (and signals), or the consumer
   * observes the reserved slot in its post-park re-check (and does not block).
   * Both stores precede both loads in the total order, so the case where the
   * producer misses the park AND the consumer misses the message cannot occur.
   */
  void SignalConsumerIfParked() {
    if (hdr_ == nullptr) return;
    if (hdr_->consumer_parked_.load() == 0) return;  // awake: no syscall
    int tid = hdr_->consumer_tid_.load();
    if (tid == 0) return;                            // nobody draining
    EventManager::Signal(hdr_->pid_, tid);
  }

  // --- Consumer ------------------------------------------------------------
  /**
   * Receive one complete message into `out` (resized to the message size), and
   * report the producing connection id via *conn_out (if non-null). Transfers
   * and half-received messages of processes that are gone are dropped.
   * @return 0 on success; -EAGAIN if DONTWAIT or after StopConsumer and no
   *         message is complete.
   */
  int RecvBytes(std::vector<char> &out, ctp::u64 *conn_out, ctp::u32 flags = 0) {
    ctp::Timepoint spin;
    bool spinning = false;
    while (true) {
      ctp::u64 id_head = hdr_->xfer_id_head_.load();
      const bool none = id_head == hdr_->xfer_id_tail_.load();
      if (none && recv_conns_.empty() && (flags & SHM_MPSC_DONTWAIT)) {
        return -EAGAIN;
      }
      ShmXferHeader &slot = hdr_->xfers_[id_head % kShmMpscMaxXfers];
      if (none || !slot.ready_.load()) {
        if (stopped_.load()) return -EAGAIN;
        if (!spinning) {
          spin.Now();
          spinning = true;
        } else if (Elapsed(spin) >= kShmMpscSpinUs) {
          spinning = false;
          if (none) {
            DropDeadConns();
          } else if (OwnerGone(slot, id_head)) {
            // Its size and connection can't be trusted; its process can.
            DropConnsOf(OwnerPid(slot));
            hdr_->xfer_id_head_.fetch_add(1);
            continue;
          }
          if (flags & SHM_MPSC_DONTWAIT) return -EAGAIN;
        }
        CTP_THREAD_MODEL->Yield();
        continue;
      }
      spinning = false;
      ctp::u64 conn = slot.conn_id_;
      ctp::u32 total = slot.rem_size_;
      ctp::u32 off = slot.rem_off_;
      ctp::u32 xsize = slot.xfer_size_;
      ctp::u32 xoff = slot.xfer_off_;
      // De-mux into the per-connection buffer.
      RecvConn &st = recv_conns_[conn];
      if (st.total == 0) {
        st.total = total;
        st.pid = OwnerPid(slot);
        st.seen_ticks = total > xsize ? ctp::SystemInfo::GetBootTicks() : 0;
        st.buf.resize(total);
        st.received = 0;
      }
      if (static_cast<size_t>(off) + xsize <= st.buf.size()) {
        // Chunk lives wholly within one fixed slot, so a flat copy suffices.
        std::memcpy(st.buf.data() + off, ring_ + xoff, xsize);
      }
      st.received += xsize;
      slot.ready_.store(false);
      // Advancing the cursor frees the ring slot: the next producer to reuse
      // this slot id (id + num_slots) waits on xfer_id_head_ in ClaimSlot.
      hdr_->xfer_id_head_.fetch_add(1);
      if (st.received >= st.total) {
        out = std::move(st.buf);
        if (conn_out) *conn_out = conn;
        recv_conns_.erase(conn);
        return 0;
      }
    }
  }

  // --- High-level metadata + bulk API (mirrors Transport::Send/Recv) --------
  // Build a bulk descriptor referencing `ptr` (Transport::Expose parity).
  Bulk Expose(const ctp::ipc::FullPtr<char> &ptr, size_t data_size,
              ctp::u32 flags) {
    Bulk bulk;
    bulk.data = ptr;
    bulk.size = data_size;
    bulk.flags = ctp::bitfield32_t(flags);
    return bulk;
  }

  // Serialize metadata + bulk data into ONE message and SendBytes it, so a
  // producer's framing can't interleave with another's at the consumer.
  template <typename MetaT>
  int Send(MetaT &meta) {
    using AllocT = typename MetaT::allocator_type;
    using CharVec = ctp::priv::vector<char, AllocT>;
    CharVec meta_buf(meta.alloc_);
    ctp::ipc::LocalSerialize<CharVec> ar(meta_buf);
    ar(meta);
    ar.Finalize();
    std::vector<char> msg;
    uint32_t meta_len = static_cast<uint32_t>(meta_buf.size());
    AppendRaw(msg, &meta_len, sizeof(meta_len));
    AppendRaw(msg, meta_buf.data(), meta_buf.size());
    for (size_t i = 0; i < meta.send.size(); ++i) {
      if (meta.send[i].flags.Any(BULK_EXPOSE)) {
        AppendRaw(msg, &meta.send[i].data.shm_, sizeof(meta.send[i].data.shm_));
      } else if (meta.send[i].flags.Any(BULK_XFER)) {
        AppendRaw(msg, &meta.send[i].data.shm_, sizeof(meta.send[i].data.shm_));
        if (meta.send[i].data.shm_.alloc_id_.IsNull()) {
          AppendRaw(msg, meta.send[i].data.ptr_, meta.send[i].size);
        }
      }
    }
    return SendBytes(msg.data(), msg.size());
  }

  // Receive one complete message and rebuild metadata + bulks. rc=0 on success;
  // rc=EAGAIN when DONTWAIT and nothing is in flight.
  template <typename MetaT>
  ClientInfo Recv(MetaT &meta, ctp::u32 flags = 0) {
    using AllocT = typename MetaT::allocator_type;
    using CharVec = ctp::priv::vector<char, AllocT>;
    ClientInfo info;
    std::vector<char> msg;
    ctp::u64 conn = 0;
    int rc = RecvBytes(msg, &conn, flags);
    if (rc != 0) {
      info.rc = (rc < 0) ? -rc : rc;  // surface EAGAIN as a positive errno
      return info;
    }
    size_t pos = 0;
    uint32_t meta_len = 0;
    if (!ReadRaw(msg, pos, &meta_len, sizeof(meta_len))) {
      info.rc = EIO;
      return info;
    }
    CharVec meta_buf(meta_len, meta.alloc_);
    if (meta_len > 0 && !ReadRaw(msg, pos, meta_buf.data(), meta_len)) {
      info.rc = EIO;
      return info;
    }
    ctp::ipc::LocalDeserialize<CharVec> dar(meta_buf);
    dar(meta);
    for (size_t i = 0; i < meta.send.size(); ++i) {
      Bulk recv_bulk;
      recv_bulk.size = meta.send[i].size;
      recv_bulk.flags = meta.send[i].flags;
      recv_bulk.data = ctp::ipc::FullPtr<char>::GetNull();
      ctp::ipc::ShmPtr<char> shm;
      if (recv_bulk.flags.Any(BULK_EXPOSE)) {
        ReadRaw(msg, pos, &shm, sizeof(shm));
        recv_bulk.data.shm_ = shm;
        recv_bulk.data.ptr_ = nullptr;
      } else if (recv_bulk.flags.Any(BULK_XFER)) {
        ReadRaw(msg, pos, &shm, sizeof(shm));
        if (!shm.alloc_id_.IsNull()) {
          recv_bulk.data.shm_ = shm;
          recv_bulk.data.ptr_ = nullptr;
        } else {
          char *buf = static_cast<char *>(std::malloc(recv_bulk.size));
          ReadRaw(msg, pos, buf, recv_bulk.size);
          recv_bulk.data.ptr_ = buf;
          recv_bulk.data.shm_.alloc_id_ = ctp::ipc::AllocatorId::GetNull();
          recv_bulk.data.shm_.off_ = reinterpret_cast<size_t>(buf);
        }
      }
      meta.recv.push_back(recv_bulk);
    }
    info.rc = 0;
    return info;
  }

 private:
  static void AppendRaw(std::vector<char> &v, const void *p, size_t n) {
    const char *c = static_cast<const char *>(p);
    v.insert(v.end(), c, c + n);
  }
  static bool ReadRaw(const std::vector<char> &v, size_t &pos, void *p,
                      size_t n) {
    if (pos + n > v.size()) return false;
    std::memcpy(p, v.data() + pos, n);
    pos += n;
    return true;
  }

  // The PosixShmMmap reserves a fixed 64KB header page (kBackendHeaderSize)
  // ahead of the data region; pad the request so the data region comfortably
  // holds header + ring.
  static size_t kBackendHeaderSizeApprox() { return 64 * 1024; }

  /** Microseconds since `start`. */
  static double Elapsed(const ctp::Timepoint &start) {
    return start.GetUsecFromStart();
  }

  /** The process that claimed `slot`. */
  static int OwnerPid(ShmXferHeader &slot) {
    return static_cast<int>(slot.owner_.load() & 0xFFFFFFFFull);
  }

  /** Producer: does the process that drains this ring still exist? */
  bool ConsumerAlive() const {
    return hdr_->pid_ <= 0 ||
           !ctp::SystemInfo::IsProcessGone(hdr_->pid_, attach_ticks_);
  }

  /** Producer: move the tail past transfer `id` unless someone already did. */
  void AdvanceTail(ctp::u64 id) {
    hdr_->xfer_id_tail_.compare_exchange_strong(id, id + 1);
  }

  /**
   * Consumer: is the claimed but unpublished transfer `id` one that will never
   * be published, because its owner is gone? Only a process that is really gone
   * counts. A live one may be descheduled for arbitrarily long on a loaded
   * host, and skipping its chunk would lose the message and poison the
   * connection's reassembly (issue #774).
   *
   * A live process that is stopped (SIGSTOP, a debugger) after its claim holds
   * up the messages behind it until it goes on; the consumer does not block.
   *
   * Limit: a pid that was already reused when this first looked at the transfer
   * reads as alive, and the transfer is then waited for until that other
   * process ends.
   * @param slot the transfer's descriptor
   * @param id the transfer's id
   * @return true when the transfer must be skipped
   */
  bool OwnerGone(ShmXferHeader &slot, ctp::u64 id) {
    if (!stall_.active || stall_.xfer_id != id) {
      stall_.active = true;
      stall_.xfer_id = id;
      stall_.seen_ticks = 0;
      stall_.checked.Now();
      stall_.since = stall_.checked;
      stall_.reported = false;
      return false;
    }
    if (stall_.seen_ticks == 0) {
      stall_.seen_ticks = ctp::SystemInfo::GetBootTicks();
    }
    if (Elapsed(stall_.checked) < kShmMpscLivenessUs) return false;
    stall_.checked.Now();
    if (!ctp::SystemInfo::IsProcessGone(OwnerPid(slot), stall_.seen_ticks)) {
      ReportStall(OwnerPid(slot));
      return false;
    }
    // It may have published just before it ended, so look once more.
    return !slot.ready_.load();
  }

  /**
   * Consumer: name the live process that holds up the ring, once per transfer,
   * so that it can be found and continued.
   * @param pid the owner of the transfer at the head of the ring
   */
  void ReportStall(int pid) {
    if (stall_.reported || Elapsed(stall_.since) < kShmMpscReportUs) return;
    stall_.reported = true;
    HLOG(kWarning,
         "[ShmMpsc] process {} began a transfer in '{}' {} ms ago and has not "
         "finished it. Is it stopped (SIGSTOP, a debugger)? Messages behind "
         "it wait until it continues or ends.",
         pid, name_, Elapsed(stall_.since) / 1000.0);
  }

  /** Consumer: forget the half-received messages of process `pid`. */
  void DropConnsOf(int pid) {
    for (auto it = recv_conns_.begin(); it != recv_conns_.end();) {
      it = it->second.pid == pid ? recv_conns_.erase(it) : std::next(it);
    }
  }

  /**
   * Consumer, with the ring empty: forget half-received messages whose process
   * is gone, since the rest will never come. Checks at most once per
   * kShmMpscLivenessUs.
   */
  void DropDeadConns() {
    if (recv_conns_.empty() ||
        Elapsed(conns_checked_) < kShmMpscLivenessUs) {
      return;
    }
    conns_checked_.Now();
    for (auto it = recv_conns_.begin(); it != recv_conns_.end();) {
      const bool gone = ctp::SystemInfo::IsProcessGone(it->second.pid,
                                                       it->second.seen_ticks);
      // Its last chunks may have arrived since the ring was seen empty.
      if (gone && hdr_->xfer_id_head_.load() != hdr_->xfer_id_tail_.load()) {
        return;
      }
      it = gone ? recv_conns_.erase(it) : std::next(it);
    }
  }

  // Derive the ring's fixed-slot geometry from cap_. The in-flight window is
  // capped by BOTH the descriptor array size and the ring slot count so that a
  // reserved id never aliases a still-busy descriptor or a still-busy ring slot.
  void ComputeSlots() {
    num_slots_ = cap_ / kShmMpscChunkSize;
    if (num_slots_ == 0) num_slots_ = 1;
    max_inflight_ =
        num_slots_ < kShmMpscMaxXfers ? num_slots_ : kShmMpscMaxXfers;
  }

};

}  // namespace ctp::lbm

#endif  // CTP_IS_HOST

#endif  // CTP_INCLUDE_LIGHTBEAM_SHM_MPSC_TRANSPORT_H
