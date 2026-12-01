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
 * Unit tests of the single_fs shared-memory namespace, exercised directly on
 * a freshly formatted segment (no runtime). Each test formats its own
 * segment, named with this process's pid, and destroys it when it ends.
 */

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "../../../../context-runtime/test/simple_test.h"
#include <clio_cte/single_fs/sfs_ns.h>

namespace ns = clio::cte::single_fs::ns;
using ns::u32;
using ns::u64;

namespace {

/**
 * A process-unique segment name (the pid is part of it).
 * @return the name
 */
std::string UniqueName() {
  static std::atomic<int> counter{0};
  return "clio_sfsns_ut_" + std::to_string(getpid()) + "_" +
         std::to_string(counter++);
}

/** A formatted segment owned by one test; destroyed when it goes out of
 *  scope. */
struct Seg {
  ns::View v;
  std::string name;
  bool ok = false;
  explicit Seg(u32 instance = 0, bool big = false) : name(UniqueName()) {
    ns::Limits lim;
    lim.max_inodes_ = big ? 32768 : 4096;
    lim.max_dentries_ = big ? 32768 : 4096;
    lim.max_targets_ = 256;
    lim.max_append_files_ = 256;
    lim.max_xattrs_ = 512;
    lim.log_bytes_ = big ? (64u << 20) : (1u << 20);
    ok = v.Format(name, lim, instance);
  }
  ~Seg() { v.Detach(); }
};

/**
 * Every op record in the ring, back to back (a copy: the ring is not
 * consumed, so the same records can be replayed elsewhere).
 * @param v the segment
 * @return the record images
 */
std::string RingPayload(ns::View &v) {
  std::string bytes;
  u64 first = 0;
  u64 last = 0;
  u64 next = 0;
  (void)v.PeekRing(~0ull, &bytes, &first, &last, &next);
  return bytes;
}

/**
 * The records of a payload whose seq is past `seq`.
 * @param payload record images back to back
 * @param seq the seq to pass
 * @return the records after it
 */
std::string RecordsAfter(const std::string &payload, u64 seq) {
  std::string out;
  size_t off = 0;
  while (off + sizeof(ns::OpRec) <= payload.size()) {
    ns::OpRec r;
    std::memcpy(&r, payload.data() + off, sizeof(ns::OpRec));
    if (r.seq_ > seq) out.append(payload.data() + off, r.len_);
    off += r.len_;
  }
  return out;
}

/**
 * A canonical dump of a directory tree: every name, with the attributes,
 * link text and xattrs of each node, in name order. Two namespaces with the
 * same dump are the same namespace.
 * @param v the segment
 * @param dir the directory to start from
 * @return the dump
 */
std::string Dump(ns::View &v, const std::string &dir) {
  std::vector<ns::DirEnt> ents;
  if (v.Readdir(dir, &ents) != 0) return "!readdir " + dir + "\n";
  std::sort(ents.begin(), ents.end(),
            [](const ns::DirEnt &a, const ns::DirEnt &b) {
              return a.name < b.name;
            });
  std::string out;
  for (const ns::DirEnt &e : ents) {
    const std::string path = (dir == "/" ? "" : dir) + "/" + e.name;
    ns::Attr a;
    out += path + " ";
    if (v.Lookup(path, &a) != 0) {
      out += "!lookup\n";
      continue;
    }
    out += std::to_string(a.id) + " t" + std::to_string(a.type) + " m" +
           std::to_string(a.mode) + " u" + std::to_string(a.uid) + " g" +
           std::to_string(a.gid) + " n" + std::to_string(a.nlink) + " s" +
           std::to_string(a.size) + " a" + std::to_string(a.atime) + " m" +
           std::to_string(a.mtime) + " c" + std::to_string(a.ctime) + "\n";
    if (a.type == ns::kSfsTypeSymlink) {
      std::string target;
      (void)v.Readlink(path, &target);
      out += "  -> " + target + "\n";
    }
    std::string names;
    if (v.Listxattr(path, &names) == 0) {
      for (size_t p = 0; p < names.size();) {
        const std::string n(names.c_str() + p);
        std::string val;
        (void)v.Getxattr(path, n, &val);
        out += "  x " + n + "=" + val + "\n";
        p += n.size() + 1;
      }
    }
    if (a.type == ns::kSfsTypeDir) out += Dump(v, path);
  }
  return out;
}

/**
 * Truncate(path) with the old-size and seq outputs ignored.
 * @param v the segment
 * @param path the file
 * @param size the new size
 * @param now change time
 * @return 0 or an errno
 */
int TruncateAt(ns::View &v, const std::string &path, u64 size, u64 now) {
  u64 id = 0;
  u64 old = 0;
  u64 seq = 0;
  return v.Truncate(path, size, now, &id, &old, &seq);
}

/**
 * Lookup returning only the errno-style code.
 * @param v the segment view
 * @param path the path
 * @return the Lookup code
 */
int Rc(ns::View &v, const std::string &path) {
  ns::Attr a;
  return v.Lookup(path, &a);
}

/**
 * Create a plain file (exclusive) and return its code.
 * @param v the segment view
 * @param path the new file
 * @return the Create code
 */
int MakeFile(ns::View &v, const std::string &path) {
  ns::Attr a;
  bool created = false;
  return v.Create(path, 0644, 1000, 1000, true, 1, &a, &created);
}

/**
 * Lookup that must succeed.
 * @param v the segment view
 * @param path the path
 * @return its attributes
 */
ns::Attr Get(ns::View &v, const std::string &path) {
  ns::Attr a;
  REQUIRE(v.Lookup(path, &a) == 0);
  return a;
}

}  // namespace

TEST_CASE("Format and attach", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(s.v.Ready());
  REQUIRE(s.v.GetRoot()->magic_ == ns::Root::kMagic);
  REQUIRE(s.v.GetRoot()->version_ == ns::Root::kVersion);
  ns::View client;
  REQUIRE(client.Attach(s.name));
  REQUIRE(Rc(client, "/") == 0);
  client.Detach();
}

TEST_CASE("Create, lookup and stat", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  ns::Attr a;
  bool created = false;
  REQUIRE(s.v.Create("/a", 0640, 7, 8, true, 42, &a, &created) == 0);
  REQUIRE(created);
  REQUIRE(a.type == ns::kSfsTypeFile);
  REQUIRE(a.mode == 0640);
  REQUIRE(a.uid == 7);
  REQUIRE(a.gid == 8);
  REQUIRE(a.nlink == 1);
  REQUIRE(a.size == 0);
  REQUIRE(a.mtime == 42);
  const ns::Attr l = Get(s.v, "/a");
  REQUIRE(l.id == a.id);
  ns::Attr byid;
  REQUIRE(s.v.StatId(a.id, &byid));
  REQUIRE(byid.id == a.id);
  REQUIRE(Rc(s.v, "/missing") == ENOENT);
  const ns::Attr root = Get(s.v, "/");
  REQUIRE(root.type == ns::kSfsTypeDir);
}

TEST_CASE("Create and path errors", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/a") == 0);
  ns::Attr a;
  bool created = true;
  // O_EXCL on an existing name is EEXIST; without it, the same file opens.
  REQUIRE(s.v.Create("/a", 0644, 0, 0, true, 1, &a, &created) == EEXIST);
  REQUIRE(s.v.Create("/a", 0644, 0, 0, false, 1, &a, &created) == 0);
  REQUIRE_FALSE(created);
  REQUIRE(s.v.Mkdir("/a", 0755, 0, 0, 1) == EEXIST);
  REQUIRE(MakeFile(s.v, "/nodir/x") == ENOENT);
  REQUIRE(MakeFile(s.v, "/a/x") == ENOTDIR);
  REQUIRE(s.v.Mkdir("/d", 0755, 0, 0, 1) == 0);
  // O_EXCL on a directory is EEXIST (open(2)); a plain open is EISDIR.
  REQUIRE(MakeFile(s.v, "/d") == EEXIST);
  REQUIRE(s.v.Create("/d", 0644, 0, 0, false, 1, &a, &created) == EISDIR);
  std::vector<ns::DirEnt> out;
  REQUIRE(s.v.Readdir("/a", &out) == ENOTDIR);
  REQUIRE(s.v.Unlink("/d", 1) == EISDIR);
  REQUIRE(s.v.Rmdir("/a", 1) == ENOTDIR);
  REQUIRE(Rc(s.v, "/a/x") == ENOTDIR);
  REQUIRE(MakeFile(s.v, "/" + std::string(300, 'n')) == ENAMETOOLONG);
}

TEST_CASE("mkdir and rmdir", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(s.v.Mkdir("/d", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Mkdir("/d/e", 0755, 0, 0, 1) == 0);
  REQUIRE(Get(s.v, "/d").nlink == 2);
  REQUIRE(s.v.Rmdir("/d", 2) == ENOTEMPTY);
  REQUIRE(s.v.Rmdir("/d/e", 3) == 0);
  REQUIRE(s.v.Rmdir("/d", 4) == 0);
  REQUIRE(Rc(s.v, "/d") == ENOENT);
  REQUIRE(s.v.Rmdir("/nope", 5) == ENOENT);
}

TEST_CASE("unlink and nlink", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/f") == 0);
  REQUIRE(s.v.Link("/f", "/g", 2) == 0);
  REQUIRE(Get(s.v, "/f").nlink == 2);
  REQUIRE(Get(s.v, "/g").id == Get(s.v, "/f").id);
  REQUIRE(s.v.Unlink("/f", 3) == 0);
  REQUIRE(Rc(s.v, "/f") == ENOENT);
  REQUIRE(Get(s.v, "/g").nlink == 1);
  REQUIRE(s.v.Unlink("/g", 4) == 0);
  REQUIRE(Rc(s.v, "/g") == ENOENT);
  REQUIRE(s.v.Unlink("/g", 5) == ENOENT);
}

TEST_CASE("hard link errors", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(s.v.Mkdir("/d", 0755, 0, 0, 1) == 0);
  REQUIRE(MakeFile(s.v, "/f") == 0);
  REQUIRE(MakeFile(s.v, "/h") == 0);
  REQUIRE(s.v.Link("/d", "/dl", 2) == EPERM);
  REQUIRE(s.v.Link("/f", "/h", 2) == EEXIST);
  REQUIRE(s.v.Link("/nope", "/x", 2) == ENOENT);
}

TEST_CASE("symlink and readlink", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(s.v.Symlink("/target/path", "/s", 0, 0, 1) == 0);
  REQUIRE(Get(s.v, "/s").type == ns::kSfsTypeSymlink);
  std::string t;
  REQUIRE(s.v.Readlink("/s", &t) == 0);
  REQUIRE(t == "/target/path");
  REQUIRE(MakeFile(s.v, "/f") == 0);
  REQUIRE(s.v.Readlink("/f", &t) == EINVAL);
  REQUIRE(s.v.Readlink("/nope", &t) == ENOENT);
  REQUIRE(s.v.Symlink("/x", "/s", 0, 0, 1) == EEXIST);
}

TEST_CASE("rename", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  // File over file: the destination takes the source's inode.
  REQUIRE(MakeFile(s.v, "/x") == 0);
  REQUIRE(MakeFile(s.v, "/y") == 0);
  const u64 xid = Get(s.v, "/x").id;
  REQUIRE(s.v.Rename("/x", "/y", false, 2) == 0);
  REQUIRE(Rc(s.v, "/x") == ENOENT);
  REQUIRE(Get(s.v, "/y").id == xid);
  // Directory over an empty directory.
  REQUIRE(s.v.Mkdir("/d1", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Mkdir("/d2", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Rename("/d1", "/d2", false, 3) == 0);
  REQUIRE(Rc(s.v, "/d1") == ENOENT);
  // Directory over a non-empty directory.
  REQUIRE(s.v.Mkdir("/d3", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Mkdir("/d3/k", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Mkdir("/d4", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Rename("/d4", "/d3", false, 4) == ENOTEMPTY);
  // RENAME_NOREPLACE refuses an existing target.
  REQUIRE(MakeFile(s.v, "/p") == 0);
  REQUIRE(MakeFile(s.v, "/q") == 0);
  REQUIRE(s.v.Rename("/p", "/q", true, 5) == EEXIST);
  // A directory may not move under itself.
  REQUIRE(s.v.Mkdir("/t", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Mkdir("/t/u", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Rename("/t", "/t/u/v", false, 6) == EINVAL);
  // A plain move into a subdirectory works.
  REQUIRE(s.v.Rename("/q", "/t/q2", false, 7) == 0);
  REQUIRE(Get(s.v, "/t/q2").type == ns::kSfsTypeFile);
  REQUIRE(s.v.Rename("/nope", "/z", false, 8) == ENOENT);
}

TEST_CASE("chmod, chown and utimens", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/f") == 0);
  REQUIRE(s.v.Chmod("/f", 0600, 9) == 0);
  REQUIRE(Get(s.v, "/f").mode == 0600);
  REQUIRE(s.v.Chown("/f", 5, ns::kNoChange, 10) == 0);
  ns::Attr a = Get(s.v, "/f");
  REQUIRE(a.uid == 5);
  REQUIRE(a.gid == 1000);
  REQUIRE(s.v.Utimens("/f", 111, 222, 11) == 0);
  a = Get(s.v, "/f");
  REQUIRE(a.atime == 111);
  REQUIRE(a.mtime == 222);
  REQUIRE(s.v.Chmod("/nope", 0600, 1) == ENOENT);
}

TEST_CASE("truncate and size", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/t") == 0);
  u64 id = 0;
  u64 old_size = 99;
  u64 seq = 0;
  REQUIRE(s.v.Truncate("/t", 100, 1, &id, &old_size, &seq) == 0);
  REQUIRE(old_size == 0);
  REQUIRE(seq != 0);
  ns::Attr a;
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.size == 100);
  s.v.RaiseSize(id, 500, 7);
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.size == 500);
  s.v.RaiseSize(id, 200, 8);  // never shrinks
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.size == 500);
  REQUIRE(s.v.TruncateId(id, 10, 9, &old_size, &seq) == 0);
  REQUIRE(old_size == 500);
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.size == 10);
  REQUIRE(s.v.Mkdir("/dd", 0755, 0, 0, 1) == 0);
  REQUIRE(s.v.Truncate("/dd", 1, 1, &id, &old_size, &seq) == EISDIR);
  REQUIRE(s.v.Truncate("/nope", 1, 1, &id, &old_size, &seq) == ENOENT);
  REQUIRE(s.v.TruncateId(0xDEADBEEFull, 1, 1, &old_size, &seq) == ENOENT);
}

TEST_CASE("readdir contents", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(s.v.Mkdir("/rd", 0755, 0, 0, 1) == 0);
  REQUIRE(MakeFile(s.v, "/rd/a") == 0);
  REQUIRE(MakeFile(s.v, "/rd/b") == 0);
  REQUIRE(s.v.Mkdir("/rd/c", 0755, 0, 0, 1) == 0);
  std::vector<ns::DirEnt> out;
  REQUIRE(s.v.Readdir("/rd", &out) == 0);
  REQUIRE(out.size() == 3);
  std::set<std::string> names;
  for (const auto &e : out) {
    names.insert(e.name);
    if (e.name == "c") REQUIRE(e.type == ns::kSfsTypeDir);
    if (e.name == "a") REQUIRE(e.type == ns::kSfsTypeFile);
  }
  REQUIRE(names == (std::set<std::string>{"a", "b", "c"}));
  REQUIRE(s.v.Unlink("/rd/a", 2) == 0);
  out.clear();
  REQUIRE(s.v.Readdir("/rd", &out) == 0);
  REQUIRE(out.size() == 2);
}

TEST_CASE("extended attributes", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/xf") == 0);
  REQUIRE(s.v.Setxattr("/xf", "user.k", "v", 0, 1) == 0);
  std::string val;
  REQUIRE(s.v.Getxattr("/xf", "user.k", &val) == 0);
  REQUIRE(val == "v");
  REQUIRE(s.v.Setxattr("/xf", "user.k", "w", 1, 2) == EEXIST);  // CREATE
  REQUIRE(s.v.Setxattr("/xf", "user.none", "w", 2, 2) == ENODATA);  // REPLACE
  REQUIRE(s.v.Getxattr("/xf", "user.nope", &val) == ENODATA);
  std::string names;
  REQUIRE(s.v.Listxattr("/xf", &names) == 0);
  REQUIRE(names == std::string("user.k\0", 7));
  REQUIRE(s.v.Removexattr("/xf", "user.k", 3) == 0);
  REQUIRE(s.v.Getxattr("/xf", "user.k", &val) == ENODATA);
  REQUIRE(s.v.Removexattr("/xf", "user.k", 4) == ENODATA);
  // Over Linux's XATTR_SIZE_MAX (64 KiB; 3000 bytes is fine since values
  // spill into the record table).
  REQUIRE(s.v.Setxattr("/xf", "user.big",
                       std::string(ns::kMaxXattrValue + 1, 'x'), 0, 5) ==
          E2BIG);
  REQUIRE(s.v.Getxattr("/nope", "user.k", &val) == ENOENT);
}

/**
 * The namespace of one mixed workload: every kind of op, including a
 * displaced file, a displaced empty directory and a symlink.
 * @param v the segment
 */
void MixedOps(ns::View &v) {
  REQUIRE(MakeFile(v, "/a") == 0);
  REQUIRE(MakeFile(v, "/b") == 0);
  REQUIRE(v.Mkdir("/d", 0755, 10, 10, 2) == 0);
  REQUIRE(v.Mkdir("/d/e", 0700, 10, 10, 3) == 0);
  REQUIRE(MakeFile(v, "/d/e/f") == 0);
  REQUIRE(v.Symlink("/a", "/d/s", 0, 0, 4) == 0);
  REQUIRE(v.Link("/a", "/d/hard", 5) == 0);
  REQUIRE(v.Rename("/b", "/d/bb", false, 6) == 0);
  REQUIRE(v.Rename("/d/e/f", "/g", false, 7) == 0);
  REQUIRE(v.Chmod("/a", 0600, 8) == 0);
  REQUIRE(v.Chown("/g", 5, 6, 9) == 0);
  REQUIRE(v.Utimens("/a", 1000, 2000, 10) == 0);
  REQUIRE(v.Setxattr("/a", "user.k", "value", 0, 11) == 0);
  REQUIRE(v.Setxattr("/a", "user.gone", "x", 0, 12) == 0);
  REQUIRE(v.Removexattr("/a", "user.gone", 13) == 0);
  REQUIRE(TruncateAt(v, "/g", 77, 14) == 0);
  v.RaiseSize(Get(v, "/g").id, 5000, 15);
  REQUIRE(v.Unlink("/d/hard", 16) == 0);
  REQUIRE(v.Rmdir("/d/e", 17) == 0);
  REQUIRE(MakeFile(v, "/x") == 0);
  REQUIRE(v.Rename("/x", "/g", false, 18) == 0);  // displaces the file /g
  REQUIRE(v.Mkdir("/m", 0755, 0, 0, 19) == 0);
  REQUIRE(v.Mkdir("/n", 0755, 0, 0, 20) == 0);
  REQUIRE(v.Rename("/m", "/n", false, 21) == 0);  // displaces an empty dir
}

TEST_CASE("op log order and seq", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/o1") == 0);
  REQUIRE(s.v.Mkdir("/o2", 0755, 0, 0, 2) == 0);
  REQUIRE(s.v.Rename("/o1", "/o3", false, 3) == 0);
  REQUIRE(s.v.Unlink("/o3", 4) == 0);
  REQUIRE(s.v.Symlink("/o2", "/o4", 0, 0, 5) == 0);
  // Records are complete: the ids and the parents are in them.
  const std::string payload = RingPayload(s.v);
  std::vector<u32> types;
  std::vector<std::string> paths;
  std::vector<u64> seqs;
  std::string p2_of_rename;
  REQUIRE(ns::ForEachOpRecord(
      payload.data(), payload.size(),
      [&](const ns::OpRec &r, const std::string &p, const std::string &p2) {
        types.push_back(r.type_);
        paths.push_back(p);
        seqs.push_back(r.seq_);
        if (r.type_ == ns::kOpRename) p2_of_rename = p2;
        return true;
      }));
  REQUIRE(types == (std::vector<u32>{ns::kOpCreate, ns::kOpMkdir,
                                     ns::kOpRename, ns::kOpUnlink,
                                     ns::kOpSymlink}));
  REQUIRE(p2_of_rename == "/o3");
  REQUIRE(paths[0] == "/o1");
  REQUIRE(paths[1] == "/o2");
  for (size_t i = 1; i < seqs.size(); ++i) {
    REQUIRE(seqs[i] == seqs[i - 1] + 1);  // one record per op, in order
  }
  REQUIRE(seqs.back() == s.v.PushedSeq());
  // Consuming the ring empties it; the applied seq follows the drain.
  std::string bytes;
  u64 first = 0, last = 0, next = 0;
  REQUIRE(s.v.PeekRing(~0ull, &bytes, &first, &last, &next) == types.size());
  REQUIRE(first == seqs.front());
  REQUIRE(last == seqs.back());
  s.v.ConsumeRingTo(next);
  REQUIRE(s.v.LogEmpty());
  s.v.MarkApplied(s.v.PushedSeq());
  REQUIRE(s.v.WaitApplied(s.v.PushedSeq(), 1000.0));
}

TEST_CASE("inode ids carry the instance", "[single_fs][ns]") {
  Seg s(/*instance=*/7);
  REQUIRE(s.ok);
  REQUIRE(Get(s.v, "/").id == ((u64(7) << 48) | 1));
  REQUIRE(MakeFile(s.v, "/a") == 0);
  REQUIRE(MakeFile(s.v, "/b") == 0);
  const u64 a = Get(s.v, "/a").id;
  const u64 b = Get(s.v, "/b").id;
  REQUIRE((a >> 48) == 7);
  REQUIRE((b >> 48) == 7);
  REQUIRE(b == a + 1);  // the counter advances
  Seg zero;
  REQUIRE(zero.ok);
  REQUIRE(MakeFile(zero.v, "/c") == 0);
  REQUIRE((Get(zero.v, "/c").id >> 48) == 0);
}

TEST_CASE("size lock excludes", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/ap") == 0);
  const u64 id = Get(s.v, "/ap").id;
  std::atomic<int> inside{0};
  std::atomic<int> max_inside{0};
  std::atomic<bool> lock_failed{false};
  auto worker = [&]() {
    for (int i = 0; i < 100; ++i) {
      if (s.v.SizeLock(id) != 0) {
        lock_failed = true;
        return;
      }
      const int now = ++inside;
      int m = max_inside.load();
      while (now > m && !max_inside.compare_exchange_weak(m, now)) {
      }
      std::this_thread::sleep_for(std::chrono::microseconds(20));
      --inside;
      s.v.SizeUnlock(id);
    }
  };
  std::thread t1(worker);
  std::thread t2(worker);
  t1.join();
  t2.join();
  REQUIRE_FALSE(lock_failed.load());
  REQUIRE(max_inside.load() == 1);
}

TEST_CASE("redo of every op kind reproduces the namespace",
          "[single_fs][ns][redo]") {
  Seg src;
  REQUIRE(src.ok);
  MixedOps(src.v);
  const std::string payload = RingPayload(src.v);
  REQUIRE_FALSE(payload.empty());
  Seg dst;
  REQUIRE(dst.ok);
  REQUIRE(dst.v.RedoRecords(payload) == 0);
  const std::string want = Dump(src.v, "/");
  REQUIRE_FALSE(want.empty());
  REQUIRE(Dump(dst.v, "/") == want);
}

TEST_CASE("redo is idempotent: replaying the same records changes nothing",
          "[single_fs][ns][redo]") {
  Seg src;
  REQUIRE(src.ok);
  MixedOps(src.v);
  const std::string payload = RingPayload(src.v);
  const std::string want = Dump(src.v, "/");
  // Applied on a namespace that already has every effect ...
  REQUIRE(src.v.RedoRecords(payload) == 0);
  REQUIRE(Dump(src.v, "/") == want);
  // ... and twice on an empty one, which is the same as once.
  Seg dst;
  REQUIRE(dst.ok);
  REQUIRE(dst.v.RedoRecords(payload) == 0);
  REQUIRE(dst.v.RedoRecords(payload) == 0);
  REQUIRE(Dump(dst.v, "/") == want);
}

TEST_CASE("recovery from checkpoint plus journal reproduces the namespace",
          "[single_fs][ns][redo]") {
  Seg src;
  REQUIRE(src.ok);
  MixedOps(src.v);
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(src.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
  REQUIRE(cseq == src.v.PushedSeq());
  // Work after the checkpoint: it is the journal.
  REQUIRE(MakeFile(src.v, "/after") == 0);
  REQUIRE(src.v.Mkdir("/after/dir", 0755, 0, 0, 30) == ENOTDIR);
  REQUIRE(src.v.Mkdir("/post", 0755, 0, 0, 31) == 0);
  REQUIRE(TruncateAt(src.v, "/after", 0, 32) == 0);
  const std::string payload = RingPayload(src.v);
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  img.chunks_.push_back(RecordsAfter(payload, cseq));
  Seg dst;
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE(cursor == src.v.PushedSeq());
  REQUIRE(Dump(dst.v, "/") == Dump(src.v, "/"));
  // The id counter resumes where the source's does.
  REQUIRE(MakeFile(src.v, "/next") == 0);
  REQUIRE(MakeFile(dst.v, "/next") == 0);
  REQUIRE(Get(dst.v, "/next").id == Get(src.v, "/next").id);
}

TEST_CASE("checkpoint with an overlapping journal skips what it holds",
          "[single_fs][ns][redo]") {
  Seg src;
  REQUIRE(src.ok);
  MixedOps(src.v);
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(src.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
  // The whole ring is also the journal: every record is at or before the
  // checkpoint, so none may be applied twice.
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  img.chunks_.push_back(RingPayload(src.v));
  Seg dst;
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE(cursor == cseq);
  REQUIRE(Dump(dst.v, "/") == Dump(src.v, "/"));
}

TEST_CASE("10k-entry namespace: checkpoint pause and recovery",
          "[single_fs][ns][redo][scale]") {
  Seg src(/*instance=*/0, /*big=*/true);
  REQUIRE(src.ok);
  REQUIRE(src.v.Mkdir("/big", 0755, 0, 0, 1) == 0);
  for (int i = 0; i < 10000; ++i) {
    REQUIRE(MakeFile(src.v, "/big/f" + std::to_string(i)) == 0);
  }
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(src.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 5000.0));
  INFO("checkpoint of 10k entries: " << ckpt.size() << " bytes, read lock "
                                     << "held " << pause_ms << " ms");
  REQUIRE(pause_ms >= 0.0);
  // Some work after it, then recover from checkpoint + journal.
  for (int i = 0; i < 100; ++i) {
    REQUIRE(src.v.Unlink("/big/f" + std::to_string(i * 7), 2) == 0);
  }
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  img.chunks_.push_back(RecordsAfter(RingPayload(src.v), cseq));
  Seg dst(/*instance=*/0, /*big=*/true);
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE(cursor == src.v.PushedSeq());
  REQUIRE(Dump(dst.v, "/") == Dump(src.v, "/"));
  ns::Attr a;
  REQUIRE(dst.v.Lookup("/big/f0", &a) == ENOENT);
  REQUIRE(dst.v.Lookup("/big/f1", &a) == 0);
}

TEST_CASE("dead writer is repaired", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/keep") == 0);
  // The child takes the write lock and exits without releasing it.
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    s.v.GetRoot()->lock_.WriteLock();
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  REQUIRE(s.v.GetRoot()->lock_.writer_.load() != 0);
  REQUIRE(s.v.DeadWriterPending());
  ns::DurableImage img;
  img.valid_ = true;  // the ring is the whole history of this segment
  REQUIRE(s.v.RepairDead(&img) == 0);  // the child registered no thread
  REQUIRE(s.v.GetRoot()->lock_.writer_.load() == 0);
  REQUIRE_FALSE(s.v.Frozen());
  // The namespace stays usable, and what it held is still there.
  REQUIRE(Rc(s.v, "/keep") == 0);
  REQUIRE(MakeFile(s.v, "/after") == 0);
  REQUIRE(Rc(s.v, "/after") == 0);
}

TEST_CASE("writer killed after its record is written: the change is redone",
          "[single_fs][ns][redo]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/before") == 0);
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    // Die inside Create, after its record is written and before its change
    // is applied (the writer still holds the lock).
    ns::detail::NsCrash().point_ = ns::detail::kNsCpPushed;
    ns::detail::NsCrash().left_ = 1;
    MakeFile(s.v, "/torn");
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFSIGNALED(status));
  ns::DurableImage img;
  img.valid_ = true;
  REQUIRE(s.v.RepairDead(&img) == 0);  // the child registered no thread
  REQUIRE(s.v.GetRoot()->lock_.writer_.load() == 0);
  REQUIRE(Rc(s.v, "/before") == 0);
  REQUIRE(Rc(s.v, "/torn") == 0);  // its record existed: the change is redone
  REQUIRE(MakeFile(s.v, "/after") == 0);
  REQUIRE(Rc(s.v, "/after") == 0);
  REQUIRE(s.v.Mkdir("/after/dir", 0755, 0, 0, 1) == ENOTDIR);
}

TEST_CASE("writer killed before its record is written: the change is gone",
          "[single_fs][ns][redo]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/before") == 0);
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    ns::detail::NsCrash().point_ = ns::detail::kNsCpBeforePush;
    ns::detail::NsCrash().left_ = 1;
    MakeFile(s.v, "/torn");
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFSIGNALED(status));
  ns::DurableImage img;
  img.valid_ = true;
  REQUIRE(s.v.RepairDead(&img) == 0);
  REQUIRE(s.v.GetRoot()->lock_.writer_.load() == 0);
  REQUIRE(Rc(s.v, "/before") == 0);
  REQUIRE(Rc(s.v, "/torn") == ENOENT);  // no record: it never happened
  REQUIRE(MakeFile(s.v, "/after") == 0);
}

namespace {

/**
 * This process's pid, as the holder of an open handle.
 * @return the pid
 */
u32 Me() { return static_cast<u32>(getpid()); }

/**
 * Whether an inode is still held by the segment.
 * @param v the segment
 * @param id the inode id
 * @return true when held
 */
bool Held(ns::View &v, u64 id) {
  ns::Attr a;
  return v.StatId(id, &a);
}

/**
 * Whether a payload holds a record of a type with a flag set.
 * @param payload record images back to back
 * @param type the kOp* type wanted
 * @param flag the kOpFlag* bit wanted
 * @return true when such a record is present
 */
bool HasRecord(const std::string &payload, u32 type, u32 flag) {
  bool found = false;
  (void)ns::ForEachOpRecord(
      payload.data(), payload.size(),
      [&](const ns::OpRec &r, const std::string &, const std::string &) {
        if (r.type_ == type && (r.flags_ & flag) != 0) found = true;
        return true;
      });
  return found;
}

}  // namespace

TEST_CASE("unlink while open: the inode stays until the last close",
          "[single_fs][ns][open]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/u") == 0);
  const u64 id = Get(s.v, "/u").id;
  REQUIRE(s.v.OpenId(id, Me()) == 0);
  REQUIRE(s.v.OpenId(id, Me()) == 0);  // a second handle from this pid
  REQUIRE(s.v.Unlink("/u", 2) == 0);
  REQUIRE(Rc(s.v, "/u") == ENOENT);
  ns::Attr a;
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.nlink == 0);
  // The handle still writes, and its change has a seq fsync can wait for.
  u64 old_size = 0;
  u64 trunc_seq = 0;
  REQUIRE(s.v.TruncateId(id, 4096, 3, &old_size, &trunc_seq) == 0);
  u64 seq = 0;
  REQUIRE(s.v.InodeSeq(id, &seq));
  REQUIRE(seq != 0);
  REQUIRE(s.v.StatId(id, &a));
  REQUIRE(a.size == 4096);
  REQUIRE(HasRecord(RingPayload(s.v), ns::kOpUnlink, ns::kOpFlagFreed) ==
          false);
  REQUIRE(s.v.CloseId(id, Me(), 4) == 0);
  REQUIRE(Held(s.v, id));  // one handle left
  REQUIRE(s.v.CloseId(id, Me(), 5) == 0);
  REQUIRE_FALSE(Held(s.v, id));  // the last close freed it ...
  REQUIRE(HasRecord(RingPayload(s.v), ns::kOpRelease, ns::kOpFlagFreed));
  REQUIRE(s.v.CloseId(id, Me(), 6) == ENOENT);  // ... and no handle is left
}

TEST_CASE("rename over an open file keeps the displaced inode",
          "[single_fs][ns][open]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/ra") == 0);
  REQUIRE(MakeFile(s.v, "/rb") == 0);
  const u64 displaced = Get(s.v, "/rb").id;
  REQUIRE(s.v.OpenId(displaced, Me()) == 0);
  REQUIRE(s.v.Rename("/ra", "/rb", false, 2) == 0);
  REQUIRE(Get(s.v, "/rb").id != displaced);
  ns::Attr a;
  REQUIRE(s.v.StatId(displaced, &a));
  REQUIRE(a.nlink == 0);
  REQUIRE(s.v.CloseId(displaced, Me(), 3) == 0);
  REQUIRE_FALSE(Held(s.v, displaced));
}

TEST_CASE("a dead client's open unlinked file is freed by repair",
          "[single_fs][ns][open]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/d") == 0);
  const u64 id = Get(s.v, "/d").id;
  // The child opens the file and exits without closing it.
  const pid_t pid = fork();
  REQUIRE(pid >= 0);
  if (pid == 0) {
    _exit(s.v.OpenId(id, Me()) == 0 ? 0 : 1);
  }
  int status = 0;
  REQUIRE(waitpid(pid, &status, 0) == pid);
  REQUIRE(WIFEXITED(status));
  REQUIRE(WEXITSTATUS(status) == 0);
  REQUIRE(s.v.Unlink("/d", 2) == 0);
  REQUIRE(Held(s.v, id));  // the dead child's handle keeps it
  ns::DurableImage img;
  img.valid_ = true;
  REQUIRE(s.v.RepairDead(&img) == 0);  // the child registered no thread
  REQUIRE_FALSE(Held(s.v, id));  // its handle was released: freed
  REQUIRE(s.v.TakeOrphans().empty());  // freed by the release, not reaped
}

TEST_CASE("rebuild keeps the handles of live clients",
          "[single_fs][ns][open]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/k") == 0);
  const u64 id = Get(s.v, "/k").id;
  REQUIRE(s.v.OpenId(id, Me()) == 0);
  REQUIRE(s.v.Unlink("/k", 2) == 0);
  ns::DurableImage img;
  img.valid_ = true;
  img.chunks_.push_back(RingPayload(s.v));
  u64 cursor = 0;
  REQUIRE(s.v.RecoverFrom(img, &cursor));
  REQUIRE(Held(s.v, id));  // the open slot survived the wipe
  REQUIRE(s.v.TakeOrphans().empty());
  REQUIRE(s.v.CloseId(id, Me(), 3) == 0);
  REQUIRE_FALSE(Held(s.v, id));
}

TEST_CASE("recovery frees an unlinked file no handle keeps",
          "[single_fs][ns][open]") {
  Seg src;
  REQUIRE(src.ok);
  REQUIRE(MakeFile(src.v, "/x") == 0);
  const u64 id = Get(src.v, "/x").id;
  REQUIRE(src.v.OpenId(id, Me()) == 0);
  REQUIRE(src.v.Unlink("/x", 2) == 0);  // kept: the handle is open
  ns::DurableImage img;
  img.valid_ = true;
  img.chunks_.push_back(RingPayload(src.v));
  // A restart has no handles: the rebuilt namespace frees the orphan and
  // lists it, so the runtime deletes its data.
  Seg dst;
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE_FALSE(Held(dst.v, id));
  const std::vector<u64> orphans = dst.v.TakeOrphans();
  REQUIRE(orphans.size() == 1);
  REQUIRE(orphans[0] == id);
  REQUIRE(dst.v.TakeOrphans().empty());
}

// ---------------------------------------------------------------------------
// Instance primitives (hash_fs): keyed by id and (parent, name)
// ---------------------------------------------------------------------------

namespace {

/** Sorted "name:id:type" of one instance's entries under a directory. */
std::string Frag(ns::View &v, u64 parent) {
  std::vector<ns::DirEnt> ents;
  if (v.EntryList(parent, &ents) != 0) return "!list";
  std::vector<std::string> rows;
  for (const ns::DirEnt &e : ents) {
    rows.push_back(e.name + ":" + std::to_string(e.id) + ":" +
                   std::to_string(e.type));
  }
  std::sort(rows.begin(), rows.end());
  std::string out;
  for (const std::string &r : rows) out += r + ";";
  return out;
}

/** CreateAt with the test's usual owner and a fixed time. */
int CreateAtT(ns::View &v, u64 parent, const std::string &name, u32 type,
              bool excl, ns::Attr *a) {
  bool created = false;
  return v.CreateAt(parent, name, type, 0640, 7, 8, excl, 5, a, &created);
}

}  // namespace

TEST_CASE("primitives: create, get, list and unlink under a local parent",
          "[single_fs][ns][prim]") {
  Seg s;
  REQUIRE(s.ok);
  const u64 root = ns::RootInodeId(0);
  REQUIRE(s.v.Instance() == 0);
  ns::Attr f;
  REQUIRE(CreateAtT(s.v, root, "f", ns::kSfsTypeFile, true, &f) == 0);
  REQUIRE(s.v.IsLocalId(f.id));
  ns::Attr d;
  REQUIRE(CreateAtT(s.v, root, "d", ns::kSfsTypeDir, true, &d) == 0);
  ns::Attr g;
  REQUIRE(CreateAtT(s.v, d.id, "g", ns::kSfsTypeFile, true, &g) == 0);
  // The path view sees the same namespace.
  REQUIRE(Get(s.v, "/f").id == f.id);
  REQUIRE(Get(s.v, "/d/g").id == g.id);
  REQUIRE(Get(s.v, "/d/g").mode == 0640);
  u64 child = 0;
  u32 type = 0;
  REQUIRE(s.v.EntryGet(root, "d", &child, &type) == 0);
  REQUIRE(child == d.id);
  REQUIRE(type == ns::kSfsTypeDir);
  REQUIRE(s.v.EntryGet(root, "nope", &child, &type) == ENOENT);
  REQUIRE(Frag(s.v, root) == "d:" + std::to_string(d.id) + ":2;f:" +
                                 std::to_string(f.id) + ":1;");
  // Errors.
  ns::Attr x;
  REQUIRE(CreateAtT(s.v, root, "f", ns::kSfsTypeFile, true, &x) == EEXIST);
  REQUIRE(CreateAtT(s.v, root, "f", ns::kSfsTypeFile, false, &x) == 0);
  REQUIRE(x.id == f.id);
  REQUIRE(CreateAtT(s.v, root, "d", ns::kSfsTypeDir, false, &x) == EEXIST);
  REQUIRE(CreateAtT(s.v, f.id, "y", ns::kSfsTypeFile, true, &x) == ENOTDIR);
  REQUIRE(CreateAtT(s.v, ns::MakeInodeId(0, 999), "y", ns::kSfsTypeFile, true,
                    &x) == ENOENT);
  REQUIRE(CreateAtT(s.v, root, "a/b", ns::kSfsTypeFile, true, &x) == EINVAL);
  REQUIRE(CreateAtT(s.v, root, "..", ns::kSfsTypeFile, true, &x) == EINVAL);
  REQUIRE(CreateAtT(s.v, root, "s", ns::kSfsTypeSymlink, true, &x) == EINVAL);
  std::vector<ns::DirEnt> none;
  REQUIRE(s.v.EntryList(f.id, &none) == ENOTDIR);
  // Unlink.
  REQUIRE(s.v.UnlinkAt(root, "d", 6, &child) == EISDIR);
  REQUIRE(s.v.UnlinkAt(root, "f", 6, &child) == 0);
  REQUIRE(child == f.id);
  REQUIRE(s.v.UnlinkAt(root, "f", 6, &child) == ENOENT);
  REQUIRE(Rc(s.v, "/f") == ENOENT);
  REQUIRE_FALSE(s.v.StatId(f.id, &x));
  ns::FsckReport rep;
  REQUIRE(s.v.Fsck(&rep));
}

TEST_CASE("primitives: attributes by id", "[single_fs][ns][prim]") {
  Seg s;
  REQUIRE(s.ok);
  ns::Attr f;
  REQUIRE(CreateAtT(s.v, ns::RootInodeId(0), "f", ns::kSfsTypeFile, true,
                    &f) == 0);
  REQUIRE(s.v.ChmodId(f.id, 0600, 10) == 0);
  REQUIRE(s.v.ChownId(f.id, 11, ns::kNoChange, 11) == 0);
  REQUIRE(s.v.UtimensId(f.id, 100, 0, 12) == 0);
  ns::Attr a;
  REQUIRE(s.v.StatId(f.id, &a));
  REQUIRE(a.mode == 0600);
  REQUIRE(a.uid == 11);
  REQUIRE(a.gid == 8);
  REQUIRE(a.atime == 100);
  REQUIRE(a.mtime == f.mtime);
  REQUIRE(s.v.ChmodId(ns::MakeInodeId(0, 999), 0600, 13) == ENOENT);
  // The records redo to the same attributes.
  Seg dst;
  REQUIRE(dst.ok);
  REQUIRE(dst.v.RedoRecords(RingPayload(s.v)) == 0);
  REQUIRE(Dump(dst.v, "/") == Dump(s.v, "/"));
}

TEST_CASE("fragment anchor: entries under a directory another instance holds",
          "[single_fs][ns][prim]") {
  Seg s(/*instance=*/1);
  REQUIRE(s.ok);
  REQUIRE(s.v.Instance() == 1);
  const u64 groot = ns::RootInodeId(0);  // the global root, on instance 0
  REQUIRE_FALSE(s.v.IsLocalId(groot));
  REQUIRE(Frag(s.v, groot) == "");  // no anchor yet: an empty fragment
  ns::Attr f;
  REQUIRE(CreateAtT(s.v, groot, "f", ns::kSfsTypeFile, true, &f) == 0);
  REQUIRE(s.v.IsLocalId(f.id));
  ns::Attr d;
  REQUIRE(CreateAtT(s.v, groot, "d", ns::kSfsTypeDir, true, &d) == 0);
  ns::Attr g;
  REQUIRE(CreateAtT(s.v, d.id, "g", ns::kSfsTypeFile, true, &g) == 0);
  // An entry naming an inode of a third instance is stored as given.
  const u64 foreign_dir = ns::MakeInodeId(2, 40);
  ns::Attr h;
  REQUIRE(CreateAtT(s.v, foreign_dir, "h", ns::kSfsTypeFile, true, &h) == 0);
  // The anchor is never visible as an inode.
  ns::Attr a;
  REQUIRE_FALSE(s.v.StatId(groot, &a));
  REQUIRE_FALSE(s.v.StatId(foreign_dir, &a));
  REQUIRE(s.v.ChmodId(groot, 0700, 1) == ENOENT);
  REQUIRE(Frag(s.v, groot) == "d:" + std::to_string(d.id) + ":2;f:" +
                                  std::to_string(f.id) + ":1;");
  REQUIRE(Frag(s.v, foreign_dir) == "h:" + std::to_string(h.id) + ":1;");
  REQUIRE(Frag(s.v, ns::MakeInodeId(2, 41)) == "");
  ns::FsckReport rep;
  REQUIRE(s.v.Fsck(&rep));
  // Unlinking the anchor's last entry empties the fragment (the anchor
  // itself goes when the negative entry is reaped).
  u64 child = 0;
  REQUIRE(s.v.UnlinkAt(foreign_dir, "h", 7, &child) == 0);
  REQUIRE(Frag(s.v, foreign_dir) == "");
  ns::FsckReport rep2;
  REQUIRE(s.v.Fsck(&rep2));
}

TEST_CASE("fragment entries survive checkpoint recovery and redo",
          "[single_fs][ns][prim][redo]") {
  Seg src(/*instance=*/3);
  REQUIRE(src.ok);
  const u64 groot = ns::RootInodeId(0);
  ns::Attr d;
  REQUIRE(CreateAtT(src.v, groot, "d", ns::kSfsTypeDir, true, &d) == 0);
  for (int i = 0; i < 20; ++i) {
    ns::Attr a;
    REQUIRE(CreateAtT(src.v, groot, "f" + std::to_string(i),
                      ns::kSfsTypeFile, true, &a) == 0);
  }
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(src.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
  // After the checkpoint: the journal.
  ns::Attr a;
  REQUIRE(CreateAtT(src.v, groot, "late", ns::kSfsTypeFile, true, &a) == 0);
  REQUIRE(CreateAtT(src.v, d.id, "in_d", ns::kSfsTypeFile, true, &a) == 0);
  u64 child = 0;
  REQUIRE(src.v.UnlinkAt(groot, "f3", 9, &child) == 0);
  REQUIRE(src.v.ChmodId(d.id, 0711, 9) == 0);
  const std::string payload = RingPayload(src.v);
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  img.chunks_.push_back(RecordsAfter(payload, cseq));
  Seg dst(/*instance=*/3);
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE(Frag(dst.v, groot) == Frag(src.v, groot));
  REQUIRE(Frag(dst.v, d.id) == Frag(src.v, d.id));
  ns::Attr sa;
  ns::Attr da;
  REQUIRE(src.v.StatId(d.id, &sa));
  REQUIRE(dst.v.StatId(d.id, &da));
  REQUIRE(da.mode == 0711);
  REQUIRE(da.mode == sa.mode);
  ns::FsckReport rep;
  REQUIRE(dst.v.Fsck(&rep));
  // Redo of the whole ring on an empty instance, twice, is the same.
  Seg red(/*instance=*/3);
  REQUIRE(red.ok);
  REQUIRE(red.v.RedoRecords(payload) == 0);
  REQUIRE(red.v.RedoRecords(payload) == 0);
  REQUIRE(Frag(red.v, groot) == Frag(src.v, groot));
  REQUIRE(Frag(red.v, d.id) == Frag(src.v, d.id));
}

// ---------------------------------------------------------------------------
// Opaque records (hash_fs keeps its inode records here)
// ---------------------------------------------------------------------------

namespace {

/** A record of n bytes, binary (NULs included), varying with seed. */
std::string RecBytes(size_t n, int seed) {
  std::string s(n, '\0');
  for (size_t i = 0; i < n; ++i) {
    s[i] = static_cast<char>((i * 31 + seed * 7) % 256);
  }
  return s;
}

}  // namespace

TEST_CASE("records: put, get, overwrite, delete", "[single_fs][ns][rec]") {
  Seg s;
  REQUIRE(s.ok);
  const u64 a = 0x4000000100000007ull;  // ids this instance did not mint
  const u64 b = 0x4000000200000009ull;
  std::string out;
  REQUIRE(s.v.RecGet(a, &out) == ENOENT);
  REQUIRE(s.v.RecPut(a, RecBytes(120, 1)) == 0);
  REQUIRE(s.v.RecGet(a, &out) == 0);
  REQUIRE(out == RecBytes(120, 1));
  // Grow to many chunks, shrink back to one, and an empty record.
  REQUIRE(s.v.RecPut(a, RecBytes(ns::kMaxRecord, 2)) == 0);
  REQUIRE(s.v.RecGet(a, &out) == 0);
  REQUIRE(out == RecBytes(ns::kMaxRecord, 2));
  REQUIRE(s.v.RecPut(a, RecBytes(7, 3)) == 0);
  REQUIRE(s.v.RecGet(a, &out) == 0);
  REQUIRE(out == RecBytes(7, 3));
  REQUIRE(s.v.RecPut(b, std::string()) == 0);
  REQUIRE(s.v.RecGet(b, &out) == 0);
  REQUIRE(out.empty());
  REQUIRE(s.v.RecCount() == 2);
  // Errors.
  REQUIRE(s.v.RecPut(0, "x") == EINVAL);
  REQUIRE(s.v.RecPut(a, RecBytes(ns::kMaxRecord + 1, 4)) == E2BIG);
  // Delete, twice.
  REQUIRE(s.v.RecDel(a) == 0);
  REQUIRE(s.v.RecDel(a) == 0);
  REQUIRE(s.v.RecGet(a, &out) == ENOENT);
  REQUIRE(s.v.RecCount() == 1);
  ns::FsckReport rep;
  REQUIRE(s.v.Fsck(&rep));
}

TEST_CASE("records: a full table fails with ENOSPC and changes nothing",
          "[single_fs][ns][rec]") {
  ns::View v;
  ns::Limits lim;
  lim.max_inodes_ = 256;
  lim.max_dentries_ = 256;
  lim.max_targets_ = 16;
  lim.max_append_files_ = 16;
  lim.max_xattrs_ = 16;
  lim.max_records_ = 64;  // 56 usable chunks
  REQUIRE(v.Format(UniqueName(), lim, 0));
  int stored = 0;
  int rc = 0;
  for (u64 id = 1; rc == 0; ++id) {
    rc = v.RecPut(id, RecBytes(1000, static_cast<int>(id)));  // 3 chunks
    if (rc == 0) ++stored;
  }
  REQUIRE(rc == ENOSPC);
  REQUIRE(stored == 18);
  std::string out;
  REQUIRE(v.RecGet(1, &out) == 0);
  REQUIRE(out == RecBytes(1000, 1));
  // Shrinking a record frees room for another.
  REQUIRE(v.RecPut(1, "small") == 0);
  REQUIRE(v.RecPut(1000, RecBytes(900, 5)) == 0);
  ns::FsckReport rep;
  REQUIRE(v.Fsck(&rep));
  v.Detach();
}

TEST_CASE("records survive checkpoint recovery and redo",
          "[single_fs][ns][rec][redo]") {
  Seg src(/*instance=*/2);
  REQUIRE(src.ok);
  for (u64 i = 1; i <= 40; ++i) {
    REQUIRE(src.v.RecPut(i << 8, RecBytes(i * 200, static_cast<int>(i))) == 0);
  }
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(src.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
  // After the checkpoint: the journal.
  REQUIRE(src.v.RecPut(1 << 8, "rewritten") == 0);
  REQUIRE(src.v.RecDel(2 << 8) == 0);
  REQUIRE(src.v.RecPut(99 << 8, RecBytes(5000, 9)) == 0);
  const std::string payload = RingPayload(src.v);
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  img.chunks_.push_back(RecordsAfter(payload, cseq));
  Seg dst(/*instance=*/2);
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  Seg red(/*instance=*/2);
  REQUIRE(red.ok);
  REQUIRE(red.v.RedoRecords(payload) == 0);
  REQUIRE(red.v.RedoRecords(payload) == 0);
  for (ns::View *v : {&dst.v, &red.v}) {
    REQUIRE(v->RecCount() == src.v.RecCount());
    for (u64 i = 1; i <= 99; ++i) {
      std::string want;
      std::string got;
      const int wrc = src.v.RecGet(i << 8, &want);
      REQUIRE(v->RecGet(i << 8, &got) == wrc);
      REQUIRE(got == want);
    }
    ns::FsckReport rep;
    REQUIRE(v->Fsck(&rep));
  }
}

TEST_CASE("symlink targets up to 4095 bytes", "[single_fs][ns]") {
  Seg s;
  REQUIRE(s.ok);
  const std::string longest(4095, 't');
  REQUIRE(s.v.Symlink(longest, "/l", 1, 1, 2) == 0);
  std::string got;
  REQUIRE(s.v.Readlink("/l", &got) == 0);
  REQUIRE(got == longest);
  REQUIRE(Get(s.v, "/l").size == longest.size());
  REQUIRE(s.v.Symlink(std::string(4096, 't'), "/m", 1, 1, 2) == ENAMETOOLONG);
  // Redo and checkpoint recovery keep it whole.
  Seg red;
  REQUIRE(red.ok);
  REQUIRE(red.v.RedoRecords(RingPayload(s.v)) == 0);
  REQUIRE(red.v.Readlink("/l", &got) == 0);
  REQUIRE(got == longest);
  std::string ckpt;
  u64 cseq = 0;
  double pause_ms = 0.0;
  REQUIRE(s.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
  ns::DurableImage img;
  img.valid_ = true;
  img.checkpoint_ = ckpt;
  Seg dst;
  REQUIRE(dst.ok);
  u64 cursor = 0;
  REQUIRE(dst.v.RecoverFrom(img, &cursor));
  REQUIRE(dst.v.Readlink("/l", &got) == 0);
  REQUIRE(got == longest);
}

TEST_CASE("xattr values up to 64 KiB, inline and spilled",
          "[single_fs][ns][xattr]") {
  Seg s;
  REQUIRE(s.ok);
  REQUIRE(MakeFile(s.v, "/x") == 0);
  const std::string small(100, 's');
  std::string big(ns::kMaxXattrValue, '\0');
  for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<char>(i * 7);
  REQUIRE(s.v.Setxattr("/x", "user.small", small, 0, 3) == 0);
  REQUIRE(s.v.Setxattr("/x", "user.big", big, 0, 3) == 0);
  REQUIRE(s.v.Setxattr("/x", "user.huge", big + "x", 0, 3) == E2BIG);
  std::string got;
  REQUIRE(s.v.Getxattr("/x", "user.big", &got) == 0);
  REQUIRE(got == big);
  // Spilled -> inline -> spilled again, then removed.
  REQUIRE(s.v.Setxattr("/x", "user.big", "tiny", 0, 4) == 0);
  REQUIRE(s.v.Getxattr("/x", "user.big", &got) == 0);
  REQUIRE(got == "tiny");
  REQUIRE(s.v.Setxattr("/x", "user.big", big, 0, 5) == 0);
  REQUIRE(s.v.RecCount() == 0);  // spilled values are not user records
  ns::FsckReport rep;
  REQUIRE(s.v.Fsck(&rep));
  // Redo and checkpoint recovery keep both values.
  for (int pass = 0; pass < 2; ++pass) {
    Seg dst;
    REQUIRE(dst.ok);
    if (pass == 0) {
      REQUIRE(dst.v.RedoRecords(RingPayload(s.v)) == 0);
    } else {
      std::string ckpt;
      u64 cseq = 0;
      double pause_ms = 0.0;
      REQUIRE(s.v.SerializeCheckpoint(&ckpt, &cseq, &pause_ms, 1000.0));
      ns::DurableImage img;
      img.valid_ = true;
      img.checkpoint_ = ckpt;
      u64 cursor = 0;
      REQUIRE(dst.v.RecoverFrom(img, &cursor));
    }
    REQUIRE(dst.v.Getxattr("/x", "user.big", &got) == 0);
    REQUIRE(got == big);
    REQUIRE(dst.v.Getxattr("/x", "user.small", &got) == 0);
    REQUIRE(got == small);
    ns::FsckReport r2;
    REQUIRE(dst.v.Fsck(&r2));
  }
  // Removing the attribute and unlinking the file free the spilled chunks.
  REQUIRE(s.v.Removexattr("/x", "user.big", 6) == 0);
  REQUIRE(s.v.Getxattr("/x", "user.big", &got) == ENODATA);
  REQUIRE(s.v.Setxattr("/x", "user.big2", big, 0, 7) == 0);
  REQUIRE(s.v.Unlink("/x", 8) == 0);
  ns::FsckReport r3;
  REQUIRE(s.v.Fsck(&r3));
}

SIMPLE_TEST_MAIN()
