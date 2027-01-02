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
 * The list of copies that missed a change (#1697): what puts a blob on it,
 * what takes it off, and what a restarted owner still knows. No runtime.
 */

#include <clio_cte/replication/missed_list.h>

#include <filesystem>
#include <string>
#include <vector>

#include "simple_test.h"

using clio::cte::core::TagId;
using clio::cte::replication::MissedList;
using u32 = clio::run::u32;

namespace {
const TagId kTag(3, 7);
/** The owner's store. */
constexpr clio::run::u64 kStoreId = 77;

/** @return a path for a log that does not exist yet */
std::string FreshLog(const std::string &name) {
  const auto dir = std::filesystem::current_path() / "missed_list_test";
  std::filesystem::create_directories(dir);
  std::filesystem::remove(dir / name);
  return (dir / name).string();
}

/** @return every holder is alive */
bool Any(u32) { return true; }

/** Copies `log`, as a crash would leave it, and opens the copy. */
void Reopen(const std::string &log, MissedList *list, bool keep = true,
            clio::run::u64 store = kStoreId) {
  const std::string copy = log + ".crashed";
  std::filesystem::copy_file(
      log, copy, std::filesystem::copy_options::overwrite_existing);
  REQUIRE(list->Open(copy, keep, store));
}
}  // namespace

TEST_CASE("a missed change is listed per holder", "[missed]") {
  MissedList l;
  REQUIRE_FALSE(l.Has(1, kTag, "0"));
  l.Note(1, kTag, "0");
  l.Note(1, kTag, "0");
  REQUIRE(l.Has(1, kTag, "0"));
  REQUIRE_FALSE(l.Has(2, kTag, "0"));
  REQUIRE_FALSE(l.Has(1, kTag, "1"));
  REQUIRE(l.Size() == 1);
  REQUIRE(l.Sync());  // in memory only: nothing that could fail
}

TEST_CASE("a copy is not used until its holder has stored it", "[missed]") {
  MissedList l;
  l.Note(1, kTag, "a");
  l.Note(1, kTag, "b");
  l.Note(2, kTag, "a");
  auto work = l.Take([](u32 holder) { return holder == 1; });
  REQUIRE(work.size() == 1);
  REQUIRE(work[0].holder_ == 1);
  REQUIRE(work[0].blobs_.size() == 2);
  REQUIRE(l.Has(1, kTag, "a"));  // being copied
  REQUIRE(l.Size() == 3);
  l.End(1, {{kTag, "a"}}, true);
  l.End(1, {{kTag, "b"}}, false);
  REQUIRE_FALSE(l.Has(1, kTag, "a"));
  REQUIRE(l.Has(1, kTag, "b"));
  REQUIRE(l.Has(2, kTag, "a"));
  work = l.Take([](u32 holder) { return holder == 1; });
  REQUIRE(work.size() == 1);
  REQUIRE(work[0].blobs_.size() == 1);
  REQUIRE(work[0].blobs_[0].name_ == "b");
}

TEST_CASE("a holder counts as old until nothing is listed for it",
          "[missed]") {
  MissedList l;
  REQUIRE_FALSE(l.HasHolder(1));
  l.Note(1, kTag, "a");
  l.Note(2, kTag, "k", true);
  REQUIRE(l.HasHolder(1));
  REQUIRE((l.Holders() == std::set<u32>{1, 2}));
  auto work = l.Take([](u32 holder) { return holder == 1; });
  REQUIRE(work.size() == 1);
  REQUIRE(l.HasHolder(1));  // being copied
  l.End(1, work[0].blobs_, true);
  REQUIRE_FALSE(l.HasHolder(1));
  REQUIRE(l.Holders() == std::set<u32>{2});
}

TEST_CASE("a change missed during the copy keeps the blob listed",
          "[missed]") {
  const std::string log = FreshLog("again");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  l.Note(1, kTag, "a");
  auto work = l.Take(Any);
  l.Note(1, kTag, "a");
  l.End(1, work[0].blobs_, true);
  REQUIRE(l.Has(1, kTag, "a"));
  MissedList after;
  Reopen(log, &after);
  REQUIRE(after.Has(1, kTag, "a"));
}

TEST_CASE("a restarted owner still knows the list", "[missed]") {
  const std::string log = FreshLog("restart");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  l.Note(1, kTag, "a");
  l.Note(1, kTag, std::string("odd\0name", 8));
  l.Note(2, kTag, "b");
  l.Note(2, kTag, "c");
  auto work = l.Take(Any);
  l.End(2, {{kTag, "b"}}, true);
  REQUIRE(l.Sync());
  MissedList after;
  Reopen(log, &after);
  REQUIRE(after.Has(1, kTag, "a"));  // the copying was cut off
  REQUIRE(after.Has(1, kTag, std::string("odd\0name", 8)));
  REQUIRE_FALSE(after.Has(2, kTag, "b"));
  REQUIRE(after.Has(2, kTag, "c"));
  REQUIRE(after.Size() == 3);
  MissedList fresh;
  // Not the file `after` has open: Windows can't replace that one.
  Reopen(log + ".crashed", &fresh, false);
  REQUIRE(fresh.Size() == 0);
}

TEST_CASE("a blob and a tag xattr of one name are two entries", "[missed]") {
  const std::string log = FreshLog("xattr");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  l.Note(1, kTag, "a");
  l.Note(1, kTag, "a", true);
  l.Note(1, kTag, "z", true);
  l.Note(1, kTag, "", true);  // all were removed
  MissedList after;
  Reopen(log, &after);
  REQUIRE(after.Size() == 4);
  auto work = after.Take(Any);
  REQUIRE(work.size() == 1);
  REQUIRE(work[0].blobs_.size() == 4);
  REQUIRE(work[0].blobs_[0].xattr_);  // before what was set since
  REQUIRE(work[0].blobs_[0].name_.empty());
  after.End(1, {{kTag, "a", true}}, true);
  REQUIRE(after.Has(1, kTag, "a"));  // the blob still is
  after.End(1, {{kTag, "a"}}, true);
  REQUIRE_FALSE(after.Has(1, kTag, "a"));
  MissedList again;
  Reopen(log + ".crashed", &again);
  REQUIRE(again.Size() == 2);
}

TEST_CASE("the log is empty once every copy is up to date", "[missed]") {
  const std::string log = FreshLog("settled");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  for (int i = 0; i < 100; ++i) l.Note(1, kTag, std::to_string(i));
  REQUIRE(std::filesystem::file_size(log) > 0);
  for (auto &w : l.Take(Any)) l.End(w.holder_, w.blobs_, true);
  REQUIRE(l.Size() == 0);
  // Only the store's id is left.
  REQUIRE(std::filesystem::file_size(log) < 64);
}

TEST_CASE("a list of another store is not worked on", "[missed]") {
  const std::string log = FreshLog("store");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  l.Note(1, kTag, "a");
  l.Note(1, kTag, "b");
  l.Note(2, kTag, "b");
  l.Note(1, kTag, "x", true);
  REQUIRE(l.NumUnknown() == 0);
  REQUIRE_FALSE(l.Unknown(kTag, "a"));
  MissedList other;
  Reopen(log, &other, true, kStoreId + 1);
  REQUIRE(other.Take(Any).empty());
  REQUIRE(other.NumUnknown() == 4);
  REQUIRE(other.Size() == 4);
  REQUIRE(other.Unknown(kTag, "a"));
  REQUIRE_FALSE(other.Unknown(kTag, "c"));
  REQUIRE(other.Has(1, kTag, "a"));  // still nothing to fetch from
  other.Note(1, kTag, "a");          // a change alone tells nothing
  REQUIRE(other.Take(Any).empty());
  other.Note(1, kTag, "c");
  // Replaced or deleted here: every copy is to be brought up to date.
  other.Settle(kTag, "b");
  REQUIRE_FALSE(other.Unknown(kTag, "b"));
  REQUIRE(other.NumUnknown() == 2);
  REQUIRE(other.Has(2, kTag, "b"));
  // All of that survives a restart on the new store.
  MissedList again;
  Reopen(log + ".crashed", &again, true, kStoreId + 1);
  REQUIRE(again.NumUnknown() == 2);
  REQUIRE(again.Unknown(kTag, "a"));
  REQUIRE_FALSE(again.Unknown(kTag, "b"));
  size_t blobs = 0;
  for (const auto &w : again.Take(Any)) blobs += w.blobs_.size();
  REQUIRE(blobs == 3);  // b on two holders, c on one
}

TEST_CASE("a tag xattr of a lost store is settled by its next change",
          "[missed]") {
  const std::string log = FreshLog("lost_xattr");
  MissedList l;
  REQUIRE(l.Open(log, true, kStoreId));
  l.Note(1, kTag, "a");
  l.Note(1, kTag, "a", true);
  MissedList other;
  Reopen(log, &other, true, kStoreId + 1);
  // Sending "this owner has none" would delete the last copy there is.
  REQUIRE(other.Take(Any).empty());
  REQUIRE(other.NumUnknown() == 2);
  other.Settle(kTag, "a", true);
  REQUIRE(other.NumUnknown() == 1);
  REQUIRE(other.Unknown(kTag, "a"));  // the blob of that name is not
  // After a restart as well.
  MissedList again;
  Reopen(log + ".crashed", &again, true, kStoreId + 1);
  REQUIRE(again.NumUnknown() == 1);
  const auto work = again.Take(Any);
  REQUIRE(work.size() == 1);
  REQUIRE(work[0].blobs_.size() == 1);
  REQUIRE(work[0].blobs_[0].xattr_);
}

SIMPLE_TEST_MAIN()
