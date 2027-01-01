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

/**
 * A file's xattr record that is damaged must not read as fewer xattrs: the
 * next setxattr would store the file without the others (#1604).
 */

#include <clio_cte/hash_fs/fs_xattr_record.h>

#include <string>

#include "simple_test.h"

using clio::cte::hash_fs::DeserializeXattrs;
using clio::cte::hash_fs::kNoXattrs;
using clio::cte::hash_fs::SerializeXattrs;
using clio::cte::hash_fs::XattrList;

namespace {
const XattrList kTwo = {{"user.a", "one"},
                        {"user.b", std::string("x\0y", 3)}};

/** @return whether `rec` decodes; `out` receives the xattrs */
bool Read(const std::string &rec, XattrList *out) {
  return DeserializeXattrs(rec.data(), rec.size(), out);
}
}  // namespace

TEST_CASE("xattrs come back as they were stored", "[xattr]") {
  XattrList got;
  REQUIRE(Read(SerializeXattrs(kTwo), &got));
  REQUIRE(got == kTwo);
  const XattrList empty_value = {{"user.e", ""}};
  REQUIRE(Read(SerializeXattrs(empty_value), &got));
  REQUIRE(got == empty_value);
}

TEST_CASE("a file without xattrs any more has a valid record", "[xattr]") {
  XattrList got = kTwo;
  REQUIRE(SerializeXattrs({}) == kNoXattrs);
  REQUIRE(Read(kNoXattrs, &got));
  REQUIRE(got.empty());
}

TEST_CASE("a record cut short is damaged, not shorter", "[xattr]") {
  const std::string rec = SerializeXattrs(kTwo);
  const size_t first = SerializeXattrs({kTwo[0]}).size();
  for (size_t n = 1; n < rec.size(); ++n) {
    if (n == first) continue;  // a whole record by itself
    XattrList got = kTwo;
    REQUIRE_FALSE(Read(rec.substr(0, n), &got));
    REQUIRE(got.empty());
  }
}

TEST_CASE("zeros and trailing bytes are damage", "[xattr]") {
  XattrList got;
  REQUIRE_FALSE(Read(std::string(64, '\0'), &got));
  REQUIRE_FALSE(Read(SerializeXattrs(kTwo) + std::string(8, '\0'), &got));
  REQUIRE_FALSE(Read(std::string(16, '\xff'), &got));
  REQUIRE(got.empty());
}

SIMPLE_TEST_MAIN()
