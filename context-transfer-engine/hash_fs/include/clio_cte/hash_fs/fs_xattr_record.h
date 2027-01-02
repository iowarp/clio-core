/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 *
 * Filesystem chimod method handlers. Paths name entries of a hash-sharded
 * namespace (fs_shard.h, fs_namespace.cc); file data lives in the CTE core as
 * 1 MiB page-blobs ("0","1",...) under the file's id, driven through a core
 * client (`cte_`, bound to next_pool_id_ at Create).
 *
 * Every handler runs on the container its client routed it to -- the owner
 * of the path's parent directory, of a directory, or of an inode -- and
 * reaches any other piece of state through CallShard on that state's owner.
 */

#ifndef CLIO_CTE_HASH_FS_FS_XATTR_RECORD_H_
#define CLIO_CTE_HASH_FS_FS_XATTR_RECORD_H_

#include <clio_runtime/types.h>

#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace clio::cte::hash_fs {

/**
 * The xattrs of one file as they are stored: one blob, records of
 * [u32 name_len][name][u32 val_len][val], in host order. Values may hold NULs.
 */
using XattrList = std::vector<std::pair<std::string, std::string>>;

/** The record of an inode without xattrs any more: the start of an empty name,
 *  which every build reads as none. */
inline const std::string kNoXattrs(4, '\0');

/**
 * @param xa the xattrs
 * @return the record; kNoXattrs if there are none
 */
inline std::string SerializeXattrs(const XattrList &xa) {
  std::string out;
  const auto put = [&out](const std::string &s) {
    const auto n = static_cast<clio::run::u32>(s.size());
    out.append(reinterpret_cast<const char *>(&n), sizeof(n));
    out.append(s);
  };
  for (const auto &kv : xa) {
    put(kv.first);
    put(kv.second);
  }
  return out.empty() ? kNoXattrs : out;
}

/**
 * Read a record. One that does not decode to its last byte is damaged, e.g.
 * cut short or zeros: what does decode may not be all (#1604).
 * @param data the record
 * @param len its size
 * @param xa receives the xattrs; empty if the record is damaged
 * @return false if it is damaged
 */
inline bool DeserializeXattrs(const char *data, size_t len, XattrList *xa) {
  xa->clear();
  if (std::string(data, len) == kNoXattrs) return true;
  size_t pos = 0;
  const auto take = [&](std::string *s) {
    clio::run::u32 n = 0;
    if (len - pos < sizeof(n)) return false;
    std::memcpy(&n, data + pos, sizeof(n));
    pos += sizeof(n);
    if (len - pos < n) return false;
    s->assign(data + pos, n);
    pos += n;
    return true;
  };
  while (pos < len) {
    std::pair<std::string, std::string> kv;
    if (!take(&kv.first) || kv.first.empty() || !take(&kv.second)) {
      xa->clear();
      return false;
    }
    xa->push_back(std::move(kv));
  }
  return true;
}

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FS_XATTR_RECORD_H_
