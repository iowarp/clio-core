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
 * Pool query implementation
 */

#include "clio_runtime/pool_query.h"
#include <algorithm>
#include <stdexcept>

namespace clio::run {

// Constructor, copy constructor, assignment operator, and destructor
// are now inline in pool_query.h for GPU compatibility

// Static factory methods
// Note: PoolQuery::Local() is now inline in pool_query.h for GPU compatibility

PoolQuery PoolQuery::DirectId(ContainerId container_id, float net_timeout) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::DirectId;
  query.hash_value_ = 0;
  query.container_id_ = container_id;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = 0;
  query.net_timeout_ = net_timeout;
  return query;
}

PoolQuery PoolQuery::DirectHash(u32 hash, float net_timeout) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::DirectHash;
  query.hash_value_ = hash;
  query.container_id_ = 0;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = 0;
  query.net_timeout_ = net_timeout;
  return query;
}

PoolQuery PoolQuery::Range(u32 offset, u32 count, float net_timeout) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::Range;
  query.hash_value_ = 0;
  query.container_id_ = 0;
  query.range_offset_ = offset;
  query.range_count_ = count;
  query.node_id_ = 0;
  query.net_timeout_ = net_timeout;
  return query;
}

PoolQuery PoolQuery::Broadcast(float net_timeout) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::Broadcast;
  query.hash_value_ = 0;
  query.container_id_ = 0;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = 0;
  query.net_timeout_ = net_timeout;
  return query;
}

PoolQuery PoolQuery::Physical(u32 node_id, float net_timeout) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::Physical;
  query.hash_value_ = 0;
  query.container_id_ = 0;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = node_id;
  query.net_timeout_ = net_timeout;
  return query;
}

PoolQuery PoolQuery::ManyToOne(u32 container_hash, u64 batch_key,
                               u64 batch_for_ns) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::ManyToOne;
  query.hash_value_ = container_hash;
  query.container_id_ = 0;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = 0;
  query.batch_key_ = batch_key;
  query.batch_for_ns_ = batch_for_ns;
  return query;
}

PoolQuery PoolQuery::AllToOne(u32 container_hash, u64 batch_key) {
  PoolQuery query;
  query.routing_mode_ = RoutingMode::AllToOne;
  query.hash_value_ = container_hash;
  query.container_id_ = 0;
  query.range_offset_ = 0;
  query.range_count_ = 0;
  query.node_id_ = 0;
  query.batch_key_ = batch_key;
  // batch_for_ns_ is unused for AllToOne (count-based barrier, not time-based),
  // but keep it deterministic for the raw-byte serialized/memcmp roundtrip.
  query.batch_for_ns_ = 0;
  return query;
}

PoolQuery PoolQuery::FromString(const std::string& str) {
  // Convert to lowercase for case-insensitive comparison
  std::string lower_str = str;
  std::transform(lower_str.begin(), lower_str.end(), lower_str.begin(),
                 [](unsigned char c) { return std::tolower(c); });

  // Federated form (issue #270): "fed:<federation_id>[:<inner query>]".
  if (lower_str.rfind("fed:", 0) == 0) {
    std::string rest = str.substr(4);
    size_t colon = rest.find(':');
    FederationId fed_id =
        static_cast<FederationId>(std::stoul(rest.substr(0, colon)));
    if (fed_id == kNullFederationId) {
      throw std::invalid_argument("Invalid PoolQuery string: '" + str +
                                  "' (federation id 0 is the null id)");
    }
    PoolQuery inner = (colon == std::string::npos)
                          ? PoolQuery::Local()
                          : PoolQuery::FromString(rest.substr(colon + 1));
    return PoolQuery::Federated(fed_id, inner);
  }

  if (lower_str == "local") {
    return PoolQuery::Local();
  } else if (lower_str == "broadcast") {
    return PoolQuery::Broadcast();
  } else if (lower_str == "dynamic") {
    return PoolQuery::Dynamic();
  } else if (lower_str.rfind("direct_id:", 0) == 0) {
    u32 id = std::stoul(lower_str.substr(10));
    return PoolQuery::DirectId(id);
  } else if (lower_str.rfind("direct_hash:", 0) == 0) {
    u32 hash = std::stoul(lower_str.substr(12));
    return PoolQuery::DirectHash(hash);
  } else if (lower_str.rfind("range:", 0) == 0) {
    // Format: range:<offset>:<count>
    size_t first_colon = 5;  // after "range"
    size_t second_colon = lower_str.find(':', first_colon + 1);
    if (second_colon == std::string::npos) {
      throw std::invalid_argument("Invalid range format, expected 'range:<offset>:<count>'");
    }
    u32 offset = std::stoul(lower_str.substr(first_colon + 1, second_colon - first_colon - 1));
    u32 count = std::stoul(lower_str.substr(second_colon + 1));
    return PoolQuery::Range(offset, count);
  } else if (lower_str.rfind("physical:", 0) == 0) {
    u32 node_id = std::stoul(lower_str.substr(9));
    return PoolQuery::Physical(node_id);
  } else if (lower_str.rfind("many_to_one:", 0) == 0) {
    // Format: many_to_one:<container_hash>[:<batch_key>[:<batch_for_ns>]]
    std::string rest = lower_str.substr(12);
    size_t c1 = rest.find(':');
    u32 container_hash = std::stoul(rest.substr(0, c1));
    u64 batch_key = 0, batch_for_ns = 10000;
    if (c1 != std::string::npos) {
      std::string rest2 = rest.substr(c1 + 1);
      size_t c2 = rest2.find(':');
      batch_key = std::stoull(rest2.substr(0, c2));
      if (c2 != std::string::npos) {
        batch_for_ns = std::stoull(rest2.substr(c2 + 1));
      }
    }
    return PoolQuery::ManyToOne(container_hash, batch_key, batch_for_ns);
  } else if (lower_str.rfind("all_to_one:", 0) == 0) {
    // Format: all_to_one:<container_hash>[:<batch_key>]
    std::string rest = lower_str.substr(11);
    size_t c1 = rest.find(':');
    u32 container_hash = std::stoul(rest.substr(0, c1));
    u64 batch_key = 0;
    if (c1 != std::string::npos) {
      batch_key = std::stoull(rest.substr(c1 + 1));
    }
    return PoolQuery::AllToOne(container_hash, batch_key);
  } else {
    throw std::invalid_argument(
        "Invalid PoolQuery string: '" + str + "'");
  }
}

std::string PoolQuery::ToString() const {
  if (IsFederated()) {
    PoolQuery inner = *this;
    inner.federation_id_ = kNullFederationId;
    return "fed:" + std::to_string(federation_id_) + ":" + inner.ToString();
  }
  switch (routing_mode_) {
    case RoutingMode::Local:
      return "local";
    case RoutingMode::Broadcast:
      return "broadcast";
    case RoutingMode::Dynamic:
      return "dynamic";
    case RoutingMode::DirectId:
      return "direct_id:" + std::to_string(container_id_);
    case RoutingMode::DirectHash:
      return "direct_hash:" + std::to_string(hash_value_);
    case RoutingMode::Range:
      return "range:" + std::to_string(range_offset_) + ":" + std::to_string(range_count_);
    case RoutingMode::Physical:
      return "physical:" + std::to_string(node_id_);
    case RoutingMode::ManyToOne:
      return "many_to_one:" + std::to_string(hash_value_) + ":" +
             std::to_string(batch_key_) + ":" + std::to_string(batch_for_ns_);
    case RoutingMode::AllToOne:
      return "all_to_one:" + std::to_string(hash_value_) + ":" +
             std::to_string(batch_key_);
    default:
      return "unknown";
  }
}

// Getter methods are now inline in pool_query.h for GPU compatibility

}  // namespace clio::run