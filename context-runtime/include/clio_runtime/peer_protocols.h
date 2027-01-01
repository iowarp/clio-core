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

#ifndef CLIO_RUNTIME_PEER_PROTOCOLS_H_
#define CLIO_RUNTIME_PEER_PROTOCOLS_H_

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "clio_runtime/protocol.h"
#include "clio_runtime/types.h"

namespace clio::run {

/**
 * Which protocol number every other node is on, and whether it serves yet.
 * The nodes tell each other in the control channel's pings and pongs. Those
 * are plain text, which every build can read, also one from before the
 * number: it sends none.
 *
 * The control thread writes; any thread may ask.
 */
class PeerProtocols {
 public:
  /** What is known about one node. */
  struct Peer {
    bool known = false;    ///< it has answered or asked
    bool serving = false;  ///< it has opened its stores
    u32 number = 0;        ///< its protocol number, 0: a build before that
  };

  /** @param nodes node ids are below this */
  explicit PeerProtocols(size_t nodes)
      : nodes_(nodes), peers_(new std::atomic<u64>[nodes]()) {}

  /**
   * What this node says about itself at the end of a ping or before the '|'
   * of a pong. The two have different tags, because older builds send a
   * ping's text back as part of their pong.
   * @param tag 'p' in a ping, 'q' in a pong
   * @param number its protocol number
   * @param serving whether it has opened its stores
   */
  static std::string Encode(char tag, u32 number, bool serving) {
    return std::string(" ") + tag + std::to_string(number) +
           (serving ? ",1" : ",0");
  }

  /**
   * Read what Encode() wrote.
   * @param text a ping or pong; only what is before the first '|' counts
   * @param tag as given to Encode()
   * @return the sender; number 0 and serving if the text does not say
   */
  static Peer Decode(const char *text, char tag) {
    Peer peer{true, true, 0};
    const char *end = std::strchr(text, '|');
    const char mark[] = {' ', tag, '\0'};
    const char *at = std::strstr(text, mark);
    if (at == nullptr || (end != nullptr && at > end)) return peer;
    char *rest = nullptr;
    peer.number = static_cast<u32>(std::strtoul(at + 2, &rest, 10));
    peer.serving = std::strncmp(rest, ",0", 2) != 0;
    return peer;
  }

  /**
   * Take in what a node said.
   * @param node its id
   * @param peer what it said
   * @return whether that is news about a node on another number
   */
  bool Note(u64 node, const Peer &peer) {
    if (node >= nodes_) return false;
    const u64 word = kKnown | (peer.serving ? kServing : 0) | peer.number;
    const u64 had = peers_[node].exchange(word, std::memory_order_acq_rel);
    if (had != word) FindForeignServing();
    return had != word && peer.number != OwnProtocol();
  }

  /** @return what is known about `node` */
  Peer Get(u64 node) const {
    const u64 w =
        node < nodes_ ? peers_[node].load(std::memory_order_acquire) : 0;
    return {(w & kKnown) != 0, (w & kServing) != 0, static_cast<u32>(w)};
  }

  /** @return whether `node` is known to be on another number */
  bool Foreign(u64 node) const {
    const Peer peer = Get(node);
    return peer.known && peer.number != OwnProtocol();
  }

  /**
   * @return whether `node` is on another number and has opened its stores.
   *         One that found out in time stops before that.
   */
  bool ServesForeign(u64 node) const {
    return Foreign(node) && Get(node).serving;
  }

  /**
   * Whether a node may open its stores, by what the others have said.
   * @param nodes all node ids
   * @param self the node that asks
   * @param other out: the node that forbids it, plus one, or 0. One on another
   *        number that serves does. One that only starts does too, unless a
   *        node on this number serves: then the volume is known to be this
   *        build's, and the other one stops by itself.
   * @return whether that is final; otherwise more answers may change it
   */
  bool MayServe(const std::vector<u64> &nodes, u64 self, u64 *other) const {
    u64 serves = 0, starts = 0;
    bool own_serves = false, silent = false;
    for (u64 n : nodes) {
      if (n == self || n >= nodes_) continue;
      const Peer peer = Get(n);
      if (!peer.known) {
        silent = true;
      } else if (peer.number == OwnProtocol()) {
        own_serves |= peer.serving;
      } else {
        (peer.serving ? serves : starts) = n + 1;
      }
    }
    *other = serves != 0 ? serves : own_serves ? 0 : starts;
    return serves != 0 || (!silent && *other == 0);
  }

  /**
   * Whether a node on another number has opened its stores. It stays that way
   * until that node answers with this one's number; whether a silent one is
   * down is for the caller to find out (IpcManager::ForeignServing).
   * @return the lowest such node + 1, or 0
   */
  u64 ForeignServing() const {
    return foreign_serving_.load(std::memory_order_acquire);
  }

 private:
  /** Update what ForeignServing() returns (the writing thread only). */
  void FindForeignServing() {
    u64 found = 0;
    for (u64 n = 0; n < nodes_ && found == 0; ++n) {
      if (ServesForeign(n)) found = n + 1;
    }
    foreign_serving_.store(found, std::memory_order_release);
  }

  static constexpr u64 kKnown = 1ull << 63, kServing = 1ull << 62;
  std::atomic<u64> foreign_serving_{0};  ///< see ForeignServing()
  size_t nodes_;
  std::unique_ptr<std::atomic<u64>[]> peers_;
};

}  // namespace clio::run

#endif  // CLIO_RUNTIME_PEER_PROTOCOLS_H_
