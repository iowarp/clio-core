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
 * single_fs crash driver and model checker (single_fs/DESIGN.md, 2.5).
 *
 * Each case runs rounds against a live runtime (a persistent core pool and a
 * single_fs pool over it). In a round, kWorkers client processes each run a
 * seeded random workload in their own subtree /w<K>: create, write, append,
 * overwrite, truncate up and down, rename (over an existing file and across
 * directories), unlink (also of open files), link, mkdir, rmdir, fsync,
 * fsyncdir, open and close. Every op is logged as begun ("B i") before it is
 * issued and acknowledged ("A i") after it returns, with write(2), so the log
 * survives a SIGKILL. Then something dies:
 *
 *   a  one client dies (a crash point, or SIGKILL at a random time); the
 *      runtime repairs it live and the check runs against the same runtime;
 *   b  the runtime dies (a crash point, or SIGKILL); every client is killed;
 *      the runtime restarts with recovery;
 *   c  the runtime and every client die at once; restart with recovery.
 *
 * The check (a child process) regenerates each worker's ops from the seed,
 * replays them on a model, and requires the observed namespace and data to
 * equal the model after SOME prefix L of the worker's ops, with
 *   lo <= L <= begun   (lo = acknowledged ops in mode a; in modes b and c,
 *                       lo = the ops an acknowledged fsync/fsyncdir made
 *                       durable),
 * names, link structure, nlink and sizes exactly; each data byte equal to
 * the model's, or zero, or a byte an op after the prefix wrote there (its
 * put may be durable while its size record is not); and every byte of a
 * file fsynced with no later data change exactly the model's. Then fsck:
 * namespace consistency, data pages past the size that no pending trim
 * covers, data tags no inode holds, journal seq gaps, and the durable image
 * rebuilt in a private segment and checked again. Finally a fresh workload
 * must run. Every failure prints its seed, case and round.
 *
 * Environment: SFS_TEST_STORAGE_DIR (node-local scratch), SFS_CRASH_SEED,
 * SFS_CRASH_CASES (comma list of case names, default all), SFS_CRASH_OPS
 * (ops per worker per round), SFS_CRASH_RANDOM (extra random-kill cases).
 */

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "clio_cte/core/core_client.h"
#include "clio_cte/single_fs/single_fs_client.h"
#include "clio_ctp/introspect/system_info.h"
#include "clio_runtime/clio_runtime.h"
#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;
namespace sfs = clio::cte::single_fs;
namespace ns = clio::cte::single_fs::ns;
namespace fmt = clio::cte::single_fs::format;
using clio::run::u32;
using clio::run::u64;

namespace {

// ---------------------------------------------------------------------------
// Constants and environment
// ---------------------------------------------------------------------------

constexpr const char *kRoleEnv = "SFS_CRASH_ROLE";
constexpr const char *kSeedEnv = "SFS_CRASH_SEED";
constexpr const char *kWorkerEnv = "SFS_CRASH_WORKER";
constexpr const char *kRoundEnv = "SFS_CRASH_ROUND_DIR";
constexpr const char *kModeEnv = "SFS_CRASH_CHECK_MODE";
constexpr const char *kKilledEnv = "SFS_CRASH_KILLED";
constexpr const char *kOpsEnv = "SFS_CRASH_OPS";
constexpr const char *kCasesEnv = "SFS_CRASH_CASES";
constexpr const char *kRandomEnv = "SFS_CRASH_RANDOM";
constexpr const char *kStorageEnv = "SFS_TEST_STORAGE_DIR";
constexpr const char *kCorePoolId = "512.0";
constexpr const char *kSfsPoolId = "580.0";
/** Worker processes per round. */
constexpr int kWorkers = 3;
/** Default ops per worker per round. */
constexpr int kDefaultOps = 90;
/** Largest file a workload makes. */
constexpr u64 kMaxFile = 3ull << 20;
/** Page size (the client's). */
constexpr u64 kPage = sfs::kSfsPageSize;

/**
 * An environment variable as a string.
 * @param name the variable
 * @return its value ("" when unset)
 */
std::string Env(const char *name) { return ctp::SystemInfo::Getenv(name); }

/**
 * An environment variable as a number.
 * @param name the variable
 * @param dflt the value when unset
 * @return the value
 */
u64 EnvU64(const char *name, u64 dflt) {
  const std::string v = Env(name);
  return v.empty() ? dflt : std::stoull(v);
}

/**
 * Wall-clock ns.
 * @return now
 */
u64 NowNs() {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count());
}

/**
 * The byte op `idx` writes at file position `pos` (never zero, so a byte
 * that reads zero was never written by any op).
 * @param tag the round's content tag (seed, worker, round)
 * @param idx the op index
 * @param pos the file position
 * @return the byte
 */
uint8_t Byte(u64 tag, u64 idx, u64 pos) {
  const u64 h = tag * 0x9E3779B97F4A7C15ull + idx * 7919 + pos * 13;
  return static_cast<uint8_t>(1 + (h % 251));
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

enum OpKind : int {
  kCreate, kWrite, kAppend, kTrunc, kRename, kUnlink, kLink, kMkdir, kRmdir,
  kFsync, kFsyncDir, kOpen, kClose, kHWrite, kNumKinds
};
const char *const kKindNames[kNumKinds] = {
    "create", "write", "append", "trunc", "rename", "unlink", "link",
    "mkdir", "rmdir", "fsync", "fsyncdir", "open", "close", "hwrite"};

/** One op of a workload. Paths are relative to the worker's root. */
struct Op {
  int k = kCreate;
  std::string a;  ///< subject path (file or dir)
  std::string b;  ///< second path (rename/link destination)
  int ino = 0;    ///< hwrite/close: the model inode of the handle
  u64 off = 0;
  u64 len = 0;
};

/** A worker's model of its subtree. */
struct Model {
  std::set<std::string> dirs{""};       ///< "" is the worker root
  std::map<std::string, int> names;     ///< file path -> model inode
  std::map<int, std::vector<uint8_t>> data;  ///< live inodes' bytes
  std::map<int, int> opens;             ///< inode -> open handles
  std::map<int, int> lastmod;           ///< inode -> last op touching it
  std::map<std::string, int> dirmod;    ///< dir -> last op changing entries
  int next_ino = 1;
};

/**
 * The directory part of a relative path.
 * @param p the path
 * @return its parent ("" for a top-level name)
 */
std::string DirOf(const std::string &p) {
  const size_t s = p.rfind('/');
  return s == std::string::npos ? std::string() : p.substr(0, s);
}

/**
 * Join a relative directory and a name.
 * @param d the directory ("" = root)
 * @param n the name
 * @return the relative path
 */
std::string Join(const std::string &d, const std::string &n) {
  return d.empty() ? n : d + "/" + n;
}

/**
 * The names of an inode in the model.
 * @param m the model
 * @param ino the inode
 * @return how many names it has
 */
int NamesOf(const Model &m, int ino) {
  int n = 0;
  for (const auto &kv : m.names) n += kv.second == ino ? 1 : 0;
  return n;
}

/**
 * Drop an inode that has no name and no open handle.
 * @param m the model
 * @param ino the inode
 */
void MaybeFree(Model *m, int ino) {
  if (NamesOf(*m, ino) == 0 && m->opens[ino] == 0) {
    m->data.erase(ino);
    m->opens.erase(ino);
  }
}

/**
 * Apply one op's data change to an inode's bytes.
 * @param d the bytes
 * @param op the op
 * @param tag the content tag
 * @param idx the op index
 */
void ApplyData(std::vector<uint8_t> *d, const Op &op, u64 tag, int idx) {
  if (op.k == kTrunc) {
    d->resize(op.len, 0);
    return;
  }
  const u64 off = op.k == kAppend ? d->size() : op.off;
  if (d->size() < off + op.len) d->resize(off + op.len, 0);
  for (u64 i = 0; i < op.len; ++i) (*d)[off + i] = Byte(tag, idx, off + i);
}

/**
 * Apply op `idx` to the model (the same function for the worker and the
 * checker, so both see the same states).
 * @param m the model
 * @param op the op
 * @param tag the content tag
 * @param idx the op index
 */
void Apply(Model *m, const Op &op, u64 tag, int idx) {
  switch (op.k) {
    case kCreate: {
      const int ino = m->next_ino++;
      m->names[op.a] = ino;
      m->data[ino];
      m->lastmod[ino] = idx;
      m->dirmod[DirOf(op.a)] = idx;
      break;
    }
    case kWrite: case kAppend: case kTrunc: case kHWrite: {
      const int ino = op.k == kHWrite ? op.ino : m->names[op.a];
      ApplyData(&m->data[ino], op, tag, idx);
      m->lastmod[ino] = idx;
      break;
    }
    case kRename: {
      const int ino = m->names[op.a];
      auto it = m->names.find(op.b);
      const int old = it == m->names.end() ? 0 : it->second;
      if (old == ino) break;  // two names of one file: rename(2) does nothing
      m->names.erase(op.a);
      m->names[op.b] = ino;
      m->lastmod[ino] = idx;
      if (old != 0) {
        m->lastmod[old] = idx;
        MaybeFree(m, old);
      }
      m->dirmod[DirOf(op.a)] = idx;
      m->dirmod[DirOf(op.b)] = idx;
      break;
    }
    case kUnlink: {
      const int ino = m->names[op.a];
      m->names.erase(op.a);
      m->lastmod[ino] = idx;
      m->dirmod[DirOf(op.a)] = idx;
      MaybeFree(m, ino);
      break;
    }
    case kLink:
      m->names[op.b] = m->names[op.a];
      m->lastmod[m->names[op.a]] = idx;
      m->dirmod[DirOf(op.b)] = idx;
      break;
    case kMkdir:
      m->dirs.insert(op.a);
      m->dirmod[DirOf(op.a)] = idx;
      m->dirmod[op.a] = idx;
      break;
    case kRmdir:
      m->dirs.erase(op.a);
      m->dirmod[DirOf(op.a)] = idx;
      break;
    case kOpen:
      m->opens[m->names[op.a]] += 1;
      break;
    case kClose:
      m->opens[op.ino] -= 1;
      MaybeFree(m, op.ino);
      break;
    default:  // fsync, fsyncdir: no change
      break;
  }
}

/**
 * Pick a random element of a set-like container.
 * @param c the container (non-empty)
 * @param rng the generator
 * @return an iterator to the element
 */
template <typename C>
typename C::const_iterator Pick(const C &c, std::mt19937_64 *rng) {
  auto it = c.begin();
  std::advance(it, static_cast<long>((*rng)() % c.size()));
  return it;
}

/**
 * A fresh name in a random directory.
 * @param m the model
 * @param rng the generator
 * @param idx the op index (makes the name unique)
 * @param prefix "f" or "d"
 * @return the relative path
 */
std::string FreshName(const Model &m, std::mt19937_64 *rng, int idx,
                      const char *prefix) {
  // The round is part of the name: a later round's op idx must not collide
  // with a name an earlier round made.
  const std::string round = Env("SFS_CRASH_ROUND");
  return Join(*Pick(m.dirs, rng),
              prefix + (round.empty() ? "1" : round) + "_" + std::to_string(idx));
}

/**
 * Generate a data op (write, append, truncate) on a named file.
 * @param m the model
 * @param rng the generator
 * @param op receives the op (op->a is set)
 */
void GenData(const Model &m, std::mt19937_64 *rng, Op *op) {
  const u64 size = m.data.at(m.names.at(op->a)).size();
  const int r = static_cast<int>((*rng)() % 10);
  if (r < 5) {
    op->k = kWrite;
    op->off = (*rng)() % (size + 300 * 1024);
    op->len = 1 + (*rng)() % (200 * 1024);
  } else if (r < 7) {
    op->k = kAppend;
    op->len = 1 + (*rng)() % (150 * 1024);
  } else {
    op->k = kTrunc;
    op->len = (*rng)() % 3 == 0 ? (*rng)() % (size + 1)
                                : (*rng)() % (size + 1500 * 1024);
  }
  if (op->k != kTrunc && (op->k == kAppend ? size : op->off) + op->len > kMaxFile) {
    op->k = kTrunc;
    op->len = (*rng)() % (size / 2 + 1);
  }
  if (op->k == kTrunc && op->len > kMaxFile) op->len = kMaxFile;
}

/**
 * Generate a namespace op on a named file, or a fallback create.
 * @param m the model
 * @param rng the generator
 * @param idx the op index
 * @param r a random selector in [0, 100)
 * @param op receives the op
 */
void GenName(const Model &m, std::mt19937_64 *rng, int idx, int r, Op *op) {
  op->a = Pick(m.names, rng)->first;
  if (r < 55) {
    op->k = kRename;
    op->b = (*rng)() % 2 == 0 ? Pick(m.names, rng)->first
                              : FreshName(m, rng, idx, "f");
    if (op->b == op->a) op->b = FreshName(m, rng, idx, "f");
  } else if (r < 80) {
    op->k = kUnlink;
  } else {
    op->k = kLink;
    op->b = FreshName(m, rng, idx, "f");
  }
}

/**
 * Generate op `idx` from the model's current state (deterministic in rng).
 * @param m the model
 * @param rng the generator
 * @param idx the op index
 * @return the op
 */
Op Gen(const Model &m, std::mt19937_64 *rng, int idx) {
  Op op;
  const int r = static_cast<int>((*rng)() % 100);
  std::vector<int> open_inos;
  for (const auto &kv : m.opens) {
    if (kv.second > 0) open_inos.push_back(kv.first);
  }
  if (m.names.empty() || r < 12) {
    op.k = kCreate;
    op.a = FreshName(m, rng, idx, "f");
  } else if (r < 48) {
    op.a = Pick(m.names, rng)->first;
    GenData(m, rng, &op);
  } else if (r < 64) {
    GenName(m, rng, idx, static_cast<int>((*rng)() % 100), &op);
  } else if (r < 70) {
    op.k = kMkdir;
    op.a = FreshName(m, rng, idx, "d");
    if (std::count(op.a.begin(), op.a.end(), '/') > 1) {
      op.k = kCreate;
      op.a = FreshName(m, rng, idx, "f");
    }
  } else if (r < 74) {
    op.k = kRmdir;  // only an empty non-root directory
    for (const std::string &d : m.dirs) {
      bool empty = !d.empty();
      for (const auto &kv : m.names) empty = empty && DirOf(kv.first) != d;
      for (const std::string &e : m.dirs) empty = empty && DirOf(e) != d;
      if (empty) op.a = d;
    }
    if (op.a.empty()) op.k = kFsyncDir;
  } else if (r < 84) {
    op.k = kFsync;
    op.a = Pick(m.names, rng)->first;
  } else if (r < 89) {
    op.k = kFsyncDir;
    op.a = *Pick(m.dirs, rng);
  } else if (r < 93 || open_inos.empty()) {
    op.k = kOpen;
    op.a = Pick(m.names, rng)->first;
  } else if (r < 96) {
    op.k = kClose;
    op.ino = open_inos[(*rng)() % open_inos.size()];
  } else {
    op.k = kHWrite;
    op.ino = open_inos[(*rng)() % open_inos.size()];
    const u64 size = m.data.at(op.ino).size();
    op.off = (*rng)() % (size + 1);
    op.len = std::min<u64>(1 + (*rng)() % (100 * 1024), kMaxFile - op.off);
    if (op.off >= kMaxFile || op.len == 0) op.k = kClose;
  }
  return op;
}


// ---------------------------------------------------------------------------
// Round state: the initial model of a worker's subtree, and op logs
// ---------------------------------------------------------------------------

/** A worker's starting point in a round: its model and real inode ids. */
struct Start {
  Model m;
  std::map<int, u64> real;  ///< model inode -> real inode id
};

/**
 * The content tag of a worker's round.
 * @param seed the case seed
 * @param worker the worker index
 * @param round the round number
 * @return the tag
 */
u64 ContentTag(u64 seed, int worker, int round) {
  return seed * 1000003ull + static_cast<u64>(worker) * 101 +
         static_cast<u64>(round) * 7;
}

/**
 * Save the state a worker starts a round from: dirs, then files (path,
 * model inode, real id, content file).
 * @param path the state file
 * @param st the state
 */
void SaveStart(const fs::path &path, const Start &st) {
  std::ofstream f(path);
  for (const std::string &d : st.m.dirs) f << "D " << (d.empty() ? "." : d) << "\n";
  for (const auto &kv : st.m.data) {
    const fs::path bin = path.string() + ".ino" + std::to_string(kv.first);
    std::ofstream b(bin, std::ios::binary);
    b.write(reinterpret_cast<const char *>(kv.second.data()),
            static_cast<std::streamsize>(kv.second.size()));
    f << "I " << kv.first << " " << st.real.at(kv.first) << " " << bin.string()
      << "\n";
  }
  for (const auto &kv : st.m.names) f << "N " << kv.first << " " << kv.second << "\n";
  f << "X " << st.m.next_ino << "\n";
}

/**
 * Load a saved start state (an absent file is the empty subtree).
 * @param path the state file
 * @return the state
 */
Start LoadStart(const fs::path &path) {
  Start st;
  std::ifstream f(path);
  std::string kind;
  while (f >> kind) {
    if (kind == "D") {
      std::string d;
      f >> d;
      st.m.dirs.insert(d == "." ? std::string() : d);
    } else if (kind == "I") {
      int ino = 0;
      u64 real = 0;
      std::string bin;
      f >> ino >> real >> bin;
      std::ifstream b(bin, std::ios::binary);
      st.m.data[ino].assign(std::istreambuf_iterator<char>(b), {});
      st.real[ino] = real;
    } else if (kind == "N") {
      std::string n;
      int ino = 0;
      f >> n >> ino;
      st.m.names[n] = ino;
    } else if (kind == "X") {
      f >> st.m.next_ino;
    }
  }
  return st;
}

/** What a worker's op log says. */
struct LogInfo {
  int begun = 0;  ///< ops issued (B lines)
  int acked = 0;  ///< ops acknowledged (A lines, a prefix)
  std::string error;  ///< an op returned an unexpected code
};

/**
 * Read a worker's op log.
 * @param path the log
 * @return its counts
 */
LogInfo ReadLog(const fs::path &path) {
  LogInfo li;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.size() > 2 && line[0] == 'B') li.begun = std::stoi(line.substr(2)) + 1;
    if (line.size() > 2 && line[0] == 'A') li.acked = std::stoi(line.substr(2)) + 1;
    if (line.size() > 2 && line[0] == 'X') li.error = line;
  }
  return li;
}

/**
 * Append one line to an op log with write(2): it survives a SIGKILL.
 * @param fd the log
 * @param line the line (newline added)
 */
void LogLine(int fd, const std::string &line) {
  const std::string l = line + "\n";
  (void)!::write(fd, l.data(), l.size());
}

// ---------------------------------------------------------------------------
// Worker: run the ops on the real filesystem
// ---------------------------------------------------------------------------

/** A worker's handles on the filesystem. */
struct Fs {
  sfs::Client *c;
  ns::View *v;
  std::string root;           ///< "/w<K>"
  std::map<int, u64> real;    ///< model inode -> real id
  u32 pid;
  /** @return the absolute path of a relative one */
  std::string P(const std::string &rel) const {
    return rel.empty() ? root : root + "/" + rel;
  }
};

/**
 * The bytes op `idx` writes (its whole range).
 * @param op the op
 * @param off the file offset it writes at
 * @param tag the content tag
 * @param idx the op index
 * @return the bytes
 */
std::vector<char> OpBytes(const Op &op, u64 off, u64 tag, int idx) {
  std::vector<char> b(op.len);
  for (u64 i = 0; i < op.len; ++i) b[i] = static_cast<char>(Byte(tag, idx, off + i));
  return b;
}

/**
 * Run a data op on the real filesystem.
 * @param fs the worker's handles
 * @param m the model before the op
 * @param op the op
 * @param tag the content tag
 * @param idx the op index
 * @return 0, or an error code
 */
int ExecData(Fs *fs, const Model &m, const Op &op, u64 tag, int idx) {
  const int ino = op.k == kHWrite ? op.ino : m.names.at(op.a);
  const u64 id = fs->real.at(ino);
  if (op.k == kTrunc) return fs->c->Truncate(id, op.len);
  if (op.k == kAppend) {
    const std::vector<char> b = OpBytes(op, m.data.at(ino).size(), tag, idx);
    return fs->c->Append(id, b.data(), b.size()) == static_cast<int64_t>(b.size())
               ? 0 : EIO;
  }
  const std::vector<char> b = OpBytes(op, op.off, tag, idx);
  return fs->c->Write(id, op.off, b.data(), b.size()) ==
                 static_cast<int64_t>(b.size()) ? 0 : EIO;
}

/**
 * Run one op on the real filesystem.
 * @param fs the worker's handles
 * @param m the model before the op
 * @param op the op
 * @param tag the content tag
 * @param idx the op index
 * @return 0, or an error code (any nonzero is a failure: ops are valid)
 */
int Exec(Fs *fs, const Model &m, const Op &op, u64 tag, int idx) {
  ns::Attr a;
  bool created = false;
  switch (op.k) {
    case kCreate: {
      const int rc = fs->v->Create(fs->P(op.a), 0644, 1000, 1000, true, NowNs(),
                                   &a, &created);
      if (rc == 0) fs->real[m.next_ino] = a.id;
      return rc;
    }
    case kWrite: case kAppend: case kTrunc: case kHWrite:
      return ExecData(fs, m, op, tag, idx);
    case kRename:
      return fs->v->Rename(fs->P(op.a), fs->P(op.b), false, NowNs());
    case kUnlink:
      return fs->v->Unlink(fs->P(op.a), NowNs());
    case kLink:
      return fs->v->Link(fs->P(op.a), fs->P(op.b), NowNs());
    case kMkdir:
      return fs->v->Mkdir(fs->P(op.a), 0755, 1000, 1000, NowNs());
    case kRmdir:
      return fs->v->Rmdir(fs->P(op.a), NowNs());
    case kFsync:
      return fs->c->Fsync(fs->real.at(m.names.at(op.a)));
    case kFsyncDir: {
      const int rc = fs->v->Lookup(fs->P(op.a), &a);
      return rc != 0 ? rc : fs->c->FsyncDir(a.id);
    }
    case kOpen:
      return fs->v->OpenId(fs->real.at(m.names.at(op.a)), fs->pid);
    case kClose:
      return fs->v->CloseId(fs->real.at(op.ino), fs->pid, NowNs());
    default:
      return EINVAL;
  }
}

/**
 * Worker role: run this worker's ops of the round, logging each.
 * @param c the client (attached)
 * @param v the namespace view
 * @return 0 when every op returned its expected code
 */
int WorkerMain(sfs::Client *c, ns::View *v) {
  const u64 seed = EnvU64(kSeedEnv, 1);
  const int w = static_cast<int>(EnvU64(kWorkerEnv, 0));
  const fs::path rd = Env(kRoundEnv);
  const int round = static_cast<int>(EnvU64("SFS_CRASH_ROUND", 1));
  const int nops = static_cast<int>(EnvU64(kOpsEnv, kDefaultOps));
  Start st = LoadStart(rd / ("start_w" + std::to_string(w) + ".txt"));
  Fs f{c, v, "/w" + std::to_string(w), st.real,
       static_cast<u32>(ctp::SystemInfo::GetPid())};
  ns::Attr a;
  if (v->Lookup(f.root, &a) == ENOENT) {
    if (v->Mkdir(f.root, 0755, 1000, 1000, NowNs()) != 0) return 3;
    if (c->FsyncDir(v->GetRoot()->root_id_) != 0) return 3;
  }
  const int fd = ::open((rd / ("log_w" + std::to_string(w) + ".txt")).c_str(),
                        O_WRONLY | O_CREAT | O_APPEND, 0644);
  std::mt19937_64 rng(ContentTag(seed, w, round));
  const u64 tag = ContentTag(seed, w, round);
  Model m = st.m;
  for (int i = 0; i < nops; ++i) {
    const Op op = Gen(m, &rng, i);
    LogLine(fd, "B " + std::to_string(i) + " " + kKindNames[op.k] + " " + op.a +
                    " " + op.b + " " + std::to_string(op.off) + " " +
                    std::to_string(op.len));
    const int rc = Exec(&f, m, op, tag, i);
    if (rc != 0) {
      LogLine(fd, "X " + std::to_string(i) + " rc " + std::to_string(rc));
      return 4;
    }
    LogLine(fd, "A " + std::to_string(i));
    Apply(&m, op, tag, i);
  }
  // Close every handle this worker still holds (a finished worker leaves
  // no open file behind).
  for (const auto &kv : m.opens) {
    for (int k = 0; k < kv.second; ++k) (void)v->CloseId(f.real.at(kv.first), f.pid, NowNs());
  }
  LogLine(fd, "E");
  ::close(fd);
  return 0;
}


// ---------------------------------------------------------------------------
// Check: observe a subtree, find a prefix of the worker's ops that explains it
// ---------------------------------------------------------------------------

/** One observed file. */
struct ObsFile {
  u64 id = 0;
  u32 nlink = 0;
  std::vector<uint8_t> data;
};

/** One worker's observed subtree. */
struct Obs {
  std::set<std::string> dirs;
  std::map<std::string, ObsFile> files;  ///< relative path -> file
  std::string error;                     ///< unreadable state
};

/**
 * Walk a subtree and read every file.
 * @param c the client
 * @param v the namespace view
 * @param root the subtree's absolute path
 * @param rel the directory being walked, relative
 * @param out receives the files and dirs
 */
void Observe(sfs::Client *c, ns::View *v, const std::string &root,
             const std::string &rel, Obs *out) {
  out->dirs.insert(rel);
  std::vector<ns::DirEnt> ents;
  const std::string abs = rel.empty() ? root : root + "/" + rel;
  if (v->Readdir(abs, &ents) != 0) {
    out->error = "readdir " + abs;
    return;
  }
  for (const ns::DirEnt &e : ents) {
    const std::string r = Join(rel, e.name);
    if (e.type == ns::kSfsTypeDir) {
      Observe(c, v, root, r, out);
      continue;
    }
    ns::Attr a;
    if (!v->StatId(e.id, &a)) {
      out->error = "entry " + r + " names a missing inode";
      return;
    }
    ObsFile f;
    f.id = a.id;
    f.nlink = a.nlink;
    f.data.resize(a.size);
    if (a.size > 0 && c->Read(a.id, 0, reinterpret_cast<char *>(f.data.data()),
                              a.size) != static_cast<int64_t>(a.size)) {
      out->error = "read " + r;
      return;
    }
    out->files[r] = std::move(f);
  }
}

/** Per-op facts the comparison needs, from one replay of every begun op. */
struct Replay {
  std::vector<Op> ops;
  std::vector<int> ino_of;  ///< data ops: the model inode written
  std::vector<u64> off_of;  ///< data ops: the offset written at
  int floor = 0;            ///< ops an acked fsync/fsyncdir made durable
  std::set<int> strict;     ///< inodes fsynced with no later data change
};

/**
 * Regenerate a worker's ops and compute what fsyncs guarantee.
 * @param st the worker's start state
 * @param tag the content tag
 * @param li the worker's log
 * @return the replay facts
 */
Replay Regenerate(const Start &st, u64 tag, const LogInfo &li) {
  Replay rp;
  Model m = st.m;
  std::mt19937_64 rng(tag);
  std::map<int, int> last_fsync;  // ino -> op index of its last acked fsync
  for (int i = 0; i < li.begun; ++i) {
    const Op op = Gen(m, &rng, i);
    rp.ops.push_back(op);
    int ino = 0;
    u64 off = op.off;
    if (op.k == kWrite || op.k == kAppend || op.k == kTrunc) ino = m.names.at(op.a);
    if (op.k == kHWrite) ino = op.ino;
    if (op.k == kAppend) off = m.data.at(ino).size();
    rp.ino_of.push_back(ino);
    rp.off_of.push_back(off);
    if (i < li.acked && op.k == kFsync) {
      rp.floor = std::max(rp.floor, m.lastmod[m.names.at(op.a)] + 1);
      last_fsync[m.names.at(op.a)] = i;
    }
    if (i < li.acked && op.k == kFsyncDir) {
      rp.floor = std::max(rp.floor, m.dirmod.count(op.a) ? m.dirmod[op.a] + 1 : 0);
    }
    Apply(&m, op, tag, i);
  }
  for (const auto &kv : last_fsync) {
    bool later = false;
    for (int i = kv.second + 1; i < li.begun; ++i) later = later || rp.ino_of[i] == kv.first;
    if (!later) rp.strict.insert(kv.first);
  }
  return rp;
}

/**
 * Whether byte `got` at `pos` of inode `ino` was written there by an op in
 * [from, to).
 * @param rp the replay
 * @param tag the content tag
 * @param ino the model inode
 * @param pos the position
 * @param got the observed byte
 * @param from first op index
 * @param to one past the last
 * @return true when some op wrote it
 */
bool WrittenAfter(const Replay &rp, u64 tag, int ino, u64 pos, uint8_t got,
                  int from, int to) {
  for (int i = from; i < to; ++i) {
    const Op &op = rp.ops[i];
    if (rp.ino_of[i] != ino || op.k == kTrunc) continue;
    if (pos >= rp.off_of[i] && pos < rp.off_of[i] + op.len &&
        Byte(tag, i, pos) == got) {
      return true;
    }
  }
  return false;
}

/**
 * Compare an observed subtree with the model after L ops.
 * @param m the model after L ops
 * @param o the observation
 * @param rp the replay
 * @param tag the content tag
 * @param L the prefix length
 * @param hi the ops begun
 * @return "" when they match, else the first difference
 */
std::string Compare(const Model &m, const Obs &o, const Replay &rp, u64 tag,
                    int L, int hi, const std::vector<const Model *> &partial) {
  if (m.dirs != o.dirs) return "directory set differs";
  std::map<int, u64> ino_id;
  std::map<u64, int> id_ino;
  for (const auto &kv : m.names) {
    auto it = o.files.find(kv.first);
    if (it == o.files.end()) return "missing file " + kv.first;
    const ObsFile &f = it->second;
    if ((ino_id.count(kv.second) && ino_id[kv.second] != f.id) ||
        (id_ino.count(f.id) && id_ino[f.id] != kv.second)) {
      return "link structure differs at " + kv.first;
    }
    ino_id[kv.second] = f.id;
    id_ino[f.id] = kv.second;
    if (static_cast<int>(f.nlink) != NamesOf(m, kv.second)) {
      return "nlink of " + kv.first + " is " + std::to_string(f.nlink) +
             ", model " + std::to_string(NamesOf(m, kv.second));
    }
    const std::vector<uint8_t> &want = m.data.at(kv.second);
    if (f.data.size() != want.size()) {
      return "size of " + kv.first + " is " + std::to_string(f.data.size()) +
             ", model " + std::to_string(want.size());
    }
    const bool strict = rp.strict.count(kv.second) != 0;
    for (u64 p = 0; p < want.size(); ++p) {
      const uint8_t g = f.data[p];
      if (g == want[p]) continue;
      if (!strict && (g == 0 || WrittenAfter(rp, tag, kv.second, p, g, L, hi))) {
        continue;
      }
      // An unacknowledged op may be partly applied: its range can still
      // hold the bytes from before it.
      bool old = false;
      for (const Model *pm : partial) {
        auto it2 = pm->data.find(kv.second);
        old = old || (it2 != pm->data.end() && p < it2->second.size() &&
                      it2->second[p] == g);
      }
      if (old) continue;
      return "byte " + std::to_string(p) + " of " + kv.first + " is " +
             std::to_string(g) + ", model " + std::to_string(want[p]) +
             (strict ? " (fsynced)" : "");
    }
  }
  for (const auto &kv : o.files) {
    if (!m.names.count(kv.first)) return "extra file " + kv.first;
  }
  return "";
}

/**
 * Check one worker's subtree: some prefix in [lo, begun] must explain it.
 * @param c the client
 * @param v the view
 * @param w the worker
 * @param live true in mode a (no restart: every acked op must be present)
 * @param killed true when this worker was killed (else it finished)
 * @param next receives the observed state as the next round's start
 * @return "" when explained, else why not
 */
std::string CheckWorker(sfs::Client *c, ns::View *v, int w, bool live,
                        Start *next) {
  const fs::path rd = Env(kRoundEnv);
  const u64 tag = ContentTag(EnvU64(kSeedEnv, 1), w,
                             static_cast<int>(EnvU64("SFS_CRASH_ROUND", 1)));
  const Start st = LoadStart(rd / ("start_w" + std::to_string(w) + ".txt"));
  const LogInfo li = ReadLog(rd / ("log_w" + std::to_string(w) + ".txt"));
  // With the runtime alive (mode a) every op must succeed. After the
  // runtime died, an op fails with EIO: it is begun, not acknowledged.
  if (live && !li.error.empty()) return "worker op failed: " + li.error;
  const Replay rp = Regenerate(st, tag, li);
  Obs o;
  ns::Attr a;
  if (v->Lookup("/w" + std::to_string(w), &a) == 0) {
    Observe(c, v, "/w" + std::to_string(w), "", &o);
  } else {
    o.dirs.insert("");  // the root of a worker that never ran: empty
  }
  if (!o.error.empty()) return o.error;
  const int lo = live ? li.acked : std::min(rp.floor, li.begun);
  Model m = st.m;
  std::string first_err;
  std::vector<std::unique_ptr<Model>> partial;  // states after acked ops
  for (int L = 0; L <= li.begun; ++L) {
    if (L >= li.acked && L < li.begun) partial.push_back(std::make_unique<Model>(m));
    if (L >= lo) {
      std::vector<const Model *> alts;
      for (const auto &pm : partial) alts.push_back(pm.get());
      const std::string e = Compare(m, o, rp, tag, L, li.begun, alts);
      if (e.empty()) {
        // The next round starts from what is there.
        next->m = Model();
        next->m.dirs = o.dirs;
        for (const auto &kv : o.files) {
          int ino = 0;
          for (const auto &r : next->real) ino = r.second == kv.second.id ? r.first : ino;
          if (ino == 0) {
            ino = next->m.next_ino++;
            next->real[ino] = kv.second.id;
            next->m.data[ino] = kv.second.data;
          }
          next->m.names[kv.first] = ino;
        }
        return "";
      }
      if (first_err.empty() || L == li.begun) {
        first_err = "L=" + std::to_string(L) + ": " + e;
      }
    }
    if (L < li.begun) Apply(&m, rp.ops[L], tag, L);
  }
  return "no prefix in [" + std::to_string(lo) + "," + std::to_string(li.begun) +
         "] (acked " + std::to_string(li.acked) + ") explains the state; " +
         first_err;
}


// ---------------------------------------------------------------------------
// fsck: the live namespace, its data tags, and the durable image
// ---------------------------------------------------------------------------

/**
 * The data tag of a file (created if absent: harmless for a held file).
 * @param core the core client
 * @param id the file's inode id
 * @return the tag, or null
 */
clio::cte::core::TagId FileTag(clio::cte::core::Client *core, u64 id) {
  auto f = core->AsyncGetOrCreateTag(
      fmt::DataTagName(clio::run::PoolId::FromString(kSfsPoolId).ToU64(), id),
      clio::cte::core::TagId::GetNull(), clio::run::PoolQuery::Local());
  f.Wait();
  return f->GetReturnCode() == 0 ? f->tag_id_ : clio::cte::core::TagId::GetNull();
}

/**
 * fsck of the data pages: a stored page wholly past a file's size, or
 * nonzero stored bytes past the size in its last page, must be covered by a
 * pending trim (hw_ > size) or an unknown extent; otherwise a growth would
 * expose them.
 * @param core the core client
 * @param v the view
 * @param errs receives the findings
 */
void FsckPages(clio::cte::core::Client *core, ns::View *v,
               std::vector<std::string> *errs) {
  for (const auto &t : v->Files()) {
    const u64 id = std::get<0>(t), size = std::get<1>(t), hw = std::get<2>(t);
    if (hw == ns::kHwUnknown || hw > size) continue;  // garbage-safe
    const clio::cte::core::TagId tag = FileTag(core, id);
    auto f = core->AsyncGetContainedBlobs(tag, clio::run::PoolQuery::Local());
    f.Wait();
    for (const std::string &name : f->blob_names_) {
      const u64 p = std::stoull(name);
      if (p * kPage >= size && !(p == size / kPage && size % kPage != 0)) {
        errs->push_back("file " + std::to_string(id) + ": page " + name +
                        " past size " + std::to_string(size) + " (hw " +
                        std::to_string(hw) + ")");
      }
    }
    if (size % kPage == 0) continue;
    u64 bsize = 0;
    const std::string last = std::to_string(size / kPage);
    if (core->GetBlobSize(tag, last, &bsize, clio::run::PoolQuery::Local()) != 0 ||
        bsize <= size % kPage) {
      continue;
    }
    std::vector<char> tail(bsize - size % kPage);
    (void)core->GetBlob(tag, last, size % kPage, tail.size(), tail.data(), 0,
                        nullptr, clio::run::PoolQuery::Local());
    if (std::any_of(tail.begin(), tail.end(), [](char ch) { return ch != 0; })) {
      errs->push_back("file " + std::to_string(id) + ": nonzero bytes past size " +
                      std::to_string(size));
    }
  }
}

/**
 * fsck of leaked data tags: a tag `sfs/<pool>/<id>` whose inode is not held
 * (after the frees became durable and ran). Retries while frees drain.
 * @param core the core client
 * @param c the sfs client (to sync the journal)
 * @param v the view
 * @param errs receives the findings
 */
void FsckLeaks(clio::cte::core::Client *core, sfs::Client *c, ns::View *v,
               std::vector<std::string> *errs) {
  const u64 pool = clio::run::PoolId::FromString(kSfsPoolId).ToU64();
  std::string prefix = fmt::DataTagName(pool, 0);
  prefix.pop_back();  // "sfs/<pool>/"
  std::vector<std::string> leaked;
  for (int attempt = 0; attempt < 20; ++attempt) {
    (void)c->FsyncDir(v->GetRoot()->root_id_);  // frees wait for durability
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto q = core->AsyncTagQuery("^" + prefix + "[0-9]+$", 0,
                                 clio::run::PoolQuery::Local());
    q.Wait();
    leaked.clear();
    for (const std::string &name : q->results_) {
      if (name.compare(0, prefix.size(), prefix) != 0) continue;
      const u64 id = std::stoull(name.substr(prefix.size()));
      ns::Attr a;
      if (!v->StatId(id, &a)) leaked.push_back(name);
    }
    if (leaked.empty()) return;
  }
  for (const std::string &n : leaked) errs->push_back("leaked data tag " + n);
}

/**
 * Read one blob whole through the core.
 * @param core the core client
 * @param tag the tag
 * @param name the blob
 * @param out receives the bytes
 * @return 0, 1 when absent, or another core code
 */
u32 ReadBlob(clio::cte::core::Client *core, const clio::cte::core::TagId &tag,
             const std::string &name, std::string *out) {
  u64 size = 0;
  const u32 rc = core->GetBlobSize(tag, name, &size, clio::run::PoolQuery::Local());
  if (rc != 0) return rc;
  out->assign(size, '\0');
  return size == 0 ? 0 : core->GetBlob(tag, name, 0, size, out->data(), 0,
                                       nullptr, clio::run::PoolQuery::Local());
}

/**
 * Read the durable image (superblock, checkpoint, journal chunks) as
 * recovery does, and check it: the chunks are consecutive, and their seqs
 * continue the checkpoint's without a gap.
 * @param core the core client
 * @param img receives the image
 * @param errs receives the findings
 */
void ReadImage(clio::cte::core::Client *core, ns::DurableImage *img,
               std::vector<std::string> *errs) {
  const u64 pool = clio::run::PoolId::FromString(kSfsPoolId).ToU64();
  auto tagof = [&](const std::string &n) {
    auto f = core->AsyncGetOrCreateTag(n, clio::cte::core::TagId::GetNull(),
                                       clio::run::PoolQuery::Local());
    f.Wait();
    return f->tag_id_;
  };
  const auto ct = tagof(fmt::CkptTagName(pool));
  const auto jt = tagof(fmt::JournalTagName(pool));
  fmt::SuperBlock best;
  bool have = false;
  for (u32 slot = 0; slot < 2; ++slot) {
    std::string b;
    fmt::SuperBlock sb;
    if (ReadBlob(core, ct, fmt::SuperName(slot), &b) == 0 &&
        fmt::DecodeSuper(b, &sb) && (!have || sb.gen_ > best.gen_)) {
      best = sb;
      have = true;
    }
  }
  for (u32 part = 0; have && best.ckpt_seq_ != 0 && part < best.ckpt_parts_; ++part) {
    std::string b;
    if (ReadBlob(core, ct, fmt::CkptPartName(best.ckpt_seq_, part), &b) != 0) {
      errs->push_back("image: checkpoint part " + std::to_string(part) + " missing");
    }
    img->checkpoint_.append(b);
  }
  u64 expect = have ? best.ckpt_seq_ + 1 : 1;
  for (u64 k = have ? best.first_chunk_ : 0;; ++k) {
    std::string b;
    if (ReadBlob(core, jt, fmt::ChunkName(k), &b) != 0) break;
    fmt::ChunkHeader h;
    const char *payload = nullptr;
    if (!fmt::DecodeChunk(b, &h, &payload) || h.chunk_no_ != k) break;
    if (h.first_seq_ > expect) {
      errs->push_back("image: journal gap: chunk " + std::to_string(k) +
                      " starts at seq " + std::to_string(h.first_seq_) +
                      ", expected " + std::to_string(expect));
    }
    expect = std::max(expect, h.last_seq_ + 1);
    img->chunks_.emplace_back(payload, static_cast<size_t>(h.nbytes_));
  }
  img->valid_ = true;
}

/**
 * Print the durable image's blobs (superblocks, checkpoint parts, journal
 * chunks) with their sizes and decode results (the "image" role, for
 * debugging a recovery that fails).
 * @param core the core client
 */
void DumpImage(clio::cte::core::Client *core) {
  const u64 pool = clio::run::PoolId::FromString(kSfsPoolId).ToU64();
  auto tagof = [&](const std::string &n) {
    auto f = core->AsyncGetOrCreateTag(n, clio::cte::core::TagId::GetNull(),
                                       clio::run::PoolQuery::Local());
    f.Wait();
    return f->tag_id_;
  };
  const auto ct = tagof(fmt::CkptTagName(pool));
  const auto jt = tagof(fmt::JournalTagName(pool));
  for (const auto *t : {&ct, &jt}) {
    auto f = core->AsyncGetContainedBlobs(*t, clio::run::PoolQuery::Local());
    f.Wait();
    for (const std::string &n : f->blob_names_) {
      u64 size = 0;
      const u32 rc = core->GetBlobSize(*t, n, &size, clio::run::PoolQuery::Local());
      std::string b;
      const u32 grc = ReadBlob(core, *t, n, &b);
      std::printf("%s %s size=%llu rc=%u get=%u", t == &ct ? "ckpt" : "jrnl",
                  n.c_str(), static_cast<unsigned long long>(size), rc, grc);
      fmt::SuperBlock sb;
      fmt::ChunkHeader h;
      fmt::CkptHeader ch;
      const char *p = nullptr;
      if (n.rfind("super", 0) == 0 && fmt::DecodeSuper(b, &sb)) {
        std::printf(" gen=%llu ckpt=%llu parts=%u bytes=%llu first_chunk=%llu",
                    (unsigned long long)sb.gen_, (unsigned long long)sb.ckpt_seq_,
                    sb.ckpt_parts_, (unsigned long long)sb.ckpt_bytes_,
                    (unsigned long long)sb.first_chunk_);
      } else if (fmt::DecodeChunk(b, &h, &p)) {
        std::printf(" chunk=%llu seqs=%llu..%llu", (unsigned long long)h.chunk_no_,
                    (unsigned long long)h.first_seq_, (unsigned long long)h.last_seq_);
      } else if (fmt::DecodeCkpt(b, &ch, &p)) {
        std::printf(" ckpt seq=%llu body=%llu", (unsigned long long)ch.seq_,
                    (unsigned long long)ch.body_bytes_);
      } else {
        std::printf(" (does not decode whole)");
      }
      std::printf("\n");
    }
  }
}

/**
 * fsck of the durable image: rebuild it in a private segment and check that
 * namespace's consistency.
 * @param core the core client
 * @param live the live view (its sizes size the private segment)
 * @param errs receives the findings
 */
void FsckImage(clio::cte::core::Client *core, ns::View *live,
               std::vector<std::string> *errs) {
  // The runtime may replace the checkpoint while it is read: read until
  // one snapshot decodes (a persistent failure is reported).
  ns::DurableImage img;
  std::vector<std::string> img_errs;
  for (int attempt = 0; attempt < 5; ++attempt) {
    img = ns::DurableImage();
    img_errs.clear();
    ReadImage(core, &img, &img_errs);
    fmt::CkptHeader h;
    const char *body = nullptr;
    if (img_errs.empty() &&
        (img.checkpoint_.empty() || fmt::DecodeCkpt(img.checkpoint_, &h, &body))) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  errs->insert(errs->end(), img_errs.begin(), img_errs.end());
  ns::Limits lim;
  lim.max_inodes_ = live->GetRoot()->n_inodes_;
  lim.max_dentries_ = live->GetRoot()->n_dentries_;
  lim.log_bytes_ = 1u << 20;
  ns::View priv;
  const std::string name = "sfsfsck_" + std::to_string(getpid());
  if (!priv.Format(name, lim)) {
    errs->push_back("image: could not format a private segment");
    return;
  }
  u64 cursor = 0;
  if (!priv.RecoverFrom(img, &cursor)) errs->push_back("image: checkpoint malformed");
  ns::FsckReport rep;
  if (!priv.Fsck(&rep)) {
    for (const auto *l : {&rep.dangling_, &rep.bad_nlink_, &rep.unreachable_,
                          &rep.bad_hw_, &rep.other_}) {
      for (const std::string &e : *l) errs->push_back("image: " + e);
    }
  }
}

/**
 * Every fsck check on a quiet filesystem (no worker running).
 * @param c the sfs client
 * @param v the view
 * @return the findings (empty: clean)
 */
std::vector<std::string> Fsck(sfs::Client *c, ns::View *v) {
  std::vector<std::string> errs;
  ns::FsckReport rep;
  if (!v->Fsck(&rep)) {
    for (const auto *l : {&rep.dangling_, &rep.bad_nlink_, &rep.unreachable_,
                          &rep.bad_hw_, &rep.other_}) {
      for (const std::string &e : *l) errs.push_back("namespace: " + e);
    }
  }
  clio::cte::core::Client core(clio::run::PoolId::FromString(kCorePoolId));
  FsckPages(&core, v, &errs);
  FsckLeaks(&core, c, v, &errs);
  FsckImage(&core, v, &errs);
  return errs;
}

/**
 * The filesystem stays usable: a short fresh workload in its own directory.
 * @param c the sfs client
 * @param v the view
 * @param tag distinguishes runs
 * @return "" when every step worked
 */
std::string FreshWorkload(sfs::Client *c, ns::View *v, const std::string &tag) {
  const std::string d = "/fresh_" + tag;
  if (v->Mkdir(d, 0755, 1000, 1000, NowNs()) != 0) return "mkdir " + d;
  ns::Attr a;
  bool created = false;
  if (v->Create(d + "/x", 0644, 1000, 1000, true, NowNs(), &a, &created) != 0) {
    return "create";
  }
  std::vector<char> b(1536 * 1024 + 77);
  for (size_t i = 0; i < b.size(); ++i) b[i] = static_cast<char>(1 + i % 199);
  if (c->Write(a.id, 5000, b.data(), b.size()) != static_cast<int64_t>(b.size())) {
    return "write";
  }
  if (c->Fsync(a.id) != 0) return "fsync";
  std::vector<char> got(5000 + b.size());
  if (c->Read(a.id, 0, got.data(), got.size()) != static_cast<int64_t>(got.size()) ||
      std::any_of(got.begin(), got.begin() + 5000, [](char ch) { return ch != 0; }) ||
      std::memcmp(got.data() + 5000, b.data(), b.size()) != 0) {
    return "read back";
  }
  if (v->Rename(d + "/x", d + "/y", false, NowNs()) != 0) return "rename";
  if (v->Unlink(d + "/y", NowNs()) != 0) return "unlink";
  if (v->Rmdir(d, NowNs()) != 0) return "rmdir";
  return "";
}

/**
 * Check role: every worker's subtree, fsck, and a fresh workload. Prints
 * "CHECK-FAIL <what>" per failure; saves each worker's next start state.
 * @param c the client (attached)
 * @param v the view
 * @return 0 when everything passed
 */
int CheckMain(sfs::Client *c, ns::View *v) {
  const fs::path rd = Env(kRoundEnv);
  const bool live = Env(kModeEnv) == "a";
  int fails = 0;
  for (int w = 0; w < kWorkers; ++w) {
    Start next;
    const std::string e = CheckWorker(c, v, w, live, &next);
    if (!e.empty()) {
      std::printf("CHECK-FAIL worker %d: %s\n", w, e.c_str());
      ++fails;
      continue;
    }
    SaveStart(rd / ("next_w" + std::to_string(w) + ".txt"), next);
  }
  for (const std::string &e : Fsck(c, v)) {
    std::printf("CHECK-FAIL fsck: %s\n", e.c_str());
    ++fails;
  }
  const std::string fe = FreshWorkload(c, v, std::to_string(getpid()));
  if (!fe.empty()) {
    std::printf("CHECK-FAIL fresh workload: %s\n", fe.c_str());
    ++fails;
  }
  std::printf("CHECK-DONE fails=%d\n", fails);
  std::fflush(stdout);
  return fails == 0 ? 0 : 1;
}


// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

/** How a case's armed round is driven (see the file comment). */
enum CaseKind : int {
  kKindClient,   ///< worker 0 armed with a client point
  kKindRuntime,  ///< the runtime armed with a runtime point
  kKindRecover,  ///< the restarting runtime armed (dies inside recovery)
  kKindRepair,   ///< worker 0 dies holding the lock; runtime armed in repair
  kKindTrim,     ///< worker 0 dies mid-shrink; runtime armed in its trim
  kKindRandom,   ///< no point: SIGKILL at a random time
};

/** One driver case. */
struct Case {
  std::string point;  ///< crash point name ("" for random)
  char mode;          ///< 'a', 'b' or 'c'
  int kind;
  /** @return the printable case name */
  std::string Name() const {
    return (point.empty() ? std::string("random") : point) + "/" + mode;
  }
};

/** A running round: the runtime and the workers. */
struct Rig {
  fs::path work;
  unsigned port = 0;
  std::unique_ptr<clio::run::test::RuntimeServer> server;
  std::vector<ctp::SpawnedProcess> workers;
  int restarts = 0;
};

/**
 * Write the runtime config: a persistent core pool and a single_fs pool over
 * it, with small checkpoint intervals so rounds cross checkpoints.
 * @param work the case directory
 * @return the config path
 */
std::string WriteConfig(const fs::path &work) {
  const std::string yaml = (work / "sfs_crash.yaml").string();
  std::ofstream f(yaml);
  f << "compose:\n"
       "  - mod_name: clio_cte_core\n    pool_name: sfs_core\n"
       "    pool_query: local\n    pool_id: \"" << kCorePoolId << "\"\n"
       "    durability: persistent\n    storage:\n"
       "      - path: \"" << (work / "core_tier.dat").string() << "\"\n"
       "        bdev_type: file\n        capacity_limit: 1gb\n"
       "        score: 1.0\n        persistence_level: long_term\n"
       "    performance:\n      metadata_log_path: \""
    << (work / "core_meta").string() << "\"\n"
       "  - mod_name: clio_cte_single_fs\n    pool_name: sfs_ns\n"
       "    pool_query: local\n    pool_id: \"" << kSfsPoolId << "\"\n"
       "    core_pool_id: \"" << kCorePoolId << "\"\n"
       "    max_inodes: 16384\n    max_dentries: 16384\n"
       "    log_bytes: 4194304\n    checkpoint_records: 120\n"
       "    checkpoint_ms: 250\n    journal_sync_ms: 30\n";
  return yaml;
}

/**
 * Start (or restart, with recovery) the runtime.
 * @param rig the round
 * @param crash_at CLIO_SFS_CRASH_AT for it ("" for none)
 * @return true when it became ready
 */
bool StartRuntime(Rig *rig, const std::string &crash_at) {
  const bool recover = rig->restarts++ > 0;
  ctp::SystemInfo::Setenv("CLIO_TEST_SERVER_LOG",
                          (rig->work / ("runtime_" + std::to_string(rig->restarts) +
                                        ".log")).string(), 1);
  if (crash_at.empty()) {
    ctp::SystemInfo::Unsetenv(ns::detail::kNsCrashEnv);
  } else {
    ctp::SystemInfo::Setenv(ns::detail::kNsCrashEnv, crash_at, 1);
  }
  rig->server = std::make_unique<clio::run::test::RuntimeServer>();
  const bool ok = rig->server->Start(rig->port, "127.0.0.1", false, false, recover) &&
                  rig->server->WaitForReady();
  ctp::SystemInfo::Unsetenv(ns::detail::kNsCrashEnv);
  return ok;
}

/**
 * SIGKILL the runtime (if alive) and reap it.
 * @param rig the round
 */
void KillRuntime(Rig *rig) {
  if (!rig->server) return;
  const pid_t pid = rig->server->Pid();
  if (pid > 0 && rig->server->IsRunning()) ::kill(pid, SIGKILL);
  rig->server->Stop();
  rig->server.reset();
}

/**
 * Spawn this binary as a child in a role.
 * @param rig the round
 * @param role "worker" or "check"
 * @param log its log file name
 * @param extra env assignments for it alone
 * @return the child
 */
ctp::SpawnedProcess SpawnChild(Rig *rig, const std::string &role,
                               const std::string &log,
                               const std::map<std::string, std::string> &extra) {
  ctp::SystemInfo::Setenv(kRoleEnv, role, 1);
  for (const auto &kv : extra) ctp::SystemInfo::Setenv(kv.first.c_str(), kv.second, 1);
  auto p = ctp::SystemInfo::SpawnProcess(SFS_CRASH_TEST_EXE, {"[crash_child]"},
                                         (rig->work / log).string());
  for (const auto &kv : extra) ctp::SystemInfo::Unsetenv(kv.first.c_str());
  ctp::SystemInfo::Unsetenv(kRoleEnv);
  return p;
}

/**
 * Start the round's workers.
 * @param rig the round
 * @param round the round number
 * @param client_point crash spec for worker 0 ("" for none)
 */
void StartWorkers(Rig *rig, int round, const std::string &client_point) {
  ctp::SystemInfo::Setenv("SFS_CRASH_ROUND", std::to_string(round), 1);
  for (int w = 0; w < kWorkers; ++w) {
    std::map<std::string, std::string> env{{kWorkerEnv, std::to_string(w)}};
    if (w == 0 && !client_point.empty()) env[ns::detail::kNsCrashEnv] = client_point;
    rig->workers.push_back(SpawnChild(rig, "worker", "worker_r" +
                                      std::to_string(round) + "_w" +
                                      std::to_string(w) + ".log", env));
  }
}

/**
 * Whether a worker finished its ops (its log ends with "E").
 * @param rd the round directory
 * @param w the worker
 * @return true when it finished
 */
bool WorkerFinished(const fs::path &rd, int w) {
  std::ifstream f(rd / ("log_w" + std::to_string(w) + ".txt"));
  std::string line, last;
  while (std::getline(f, line)) last = line;
  return last == "E";
}

/**
 * Wait until a condition holds or a bound passes.
 * @param ms the bound
 * @param cond the condition
 * @return true when it held
 */
bool WaitFor(int ms, const std::function<bool()> &cond) {
  for (int t = 0; t < ms; t += 50) {
    if (cond()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return cond();
}

/**
 * SIGKILL every worker still running and reap them all.
 * @param rig the round
 */
void KillWorkers(Rig *rig) {
  for (auto &p : rig->workers) {
    if (ctp::SystemInfo::IsChildRunning(p)) ::kill(p.pid, SIGKILL);
    int rc = 0;
    (void)ctp::SystemInfo::WaitForChild(p, 10000, &rc);
  }
  rig->workers.clear();
}

/**
 * Whether any worker is still running.
 * @param rig the round
 * @return true while one runs
 */
bool AnyWorker(Rig *rig) {
  bool any = false;
  for (auto &p : rig->workers) any = ctp::SystemInfo::IsChildRunning(p) || any;
  return any;
}

/**
 * Run the check child for a round, and promote the observed state to the
 * next round's start.
 * @param rig the round
 * @param rd the round directory
 * @param mode 'a' (live) or 'b'/'c' (after a restart)
 * @param round the round number
 * @param fails receives the failure lines
 * @return true when the check passed
 */
bool RunCheck(Rig *rig, const fs::path &rd, char mode, int round,
              std::vector<std::string> *fails) {
  ctp::SystemInfo::Setenv("SFS_CRASH_ROUND", std::to_string(round), 1);
  const std::string log = "check_r" + std::to_string(round) + ".log";
  auto p = SpawnChild(rig, "check", log, {{kModeEnv, std::string(1, mode)}});
  int rc = -1;
  const bool done = ctp::SystemInfo::WaitForChild(p, 600000, &rc);
  std::ifstream f(rig->work / log);
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("CHECK-FAIL", 0) == 0) fails->push_back(line);
  }
  if (!done || rc != 0) {
    if (fails->empty()) fails->push_back("check child exit " + std::to_string(rc));
    return false;
  }
  return true;
}


/**
 * Make a round's directory and give it its workers' start states (the
 * previous round's observed states).
 * @param rig the case
 * @param round the round number
 * @return the round directory
 */
fs::path PrepRound(Rig *rig, int round) {
  const fs::path rd = rig->work / ("r" + std::to_string(round));
  fs::create_directories(rd);
  if (round > 1) {
    const fs::path prev = rig->work / ("r" + std::to_string(round - 1));
    for (int w = 0; w < kWorkers; ++w) {
      const fs::path from = prev / ("next_w" + std::to_string(w) + ".txt");
      if (fs::exists(from)) {
        fs::copy_file(from, rd / ("start_w" + std::to_string(w) + ".txt"),
                      fs::copy_options::overwrite_existing);
      }
    }
  }
  ctp::SystemInfo::Setenv(kRoundEnv, rd.string(), 1);
  return rd;
}

/**
 * Restart the runtime unarmed after a crash and check the round.
 * @param rig the case
 * @param rd the round directory
 * @param mode the case's kill mode
 * @param round the round number
 * @param fails receives failures
 */
void RestartAndCheck(Rig *rig, const fs::path &rd, char mode, int round,
                     std::vector<std::string> *fails) {
  KillWorkers(rig);
  KillRuntime(rig);
  if (!StartRuntime(rig, "")) {
    fails->push_back("runtime did not recover (round " + std::to_string(round) + ")");
    return;
  }
  (void)RunCheck(rig, rd, mode, round, fails);
}

/**
 * Round 2 of a client-point case.
 * @param rig the case
 * @param cs the case
 * @param spec the crash spec
 * @param fails receives failures
 * @return true when the point fired
 */
bool ClientRound(Rig *rig, const Case &cs, const std::string &spec,
                 std::vector<std::string> *fails) {
  const fs::path rd = PrepRound(rig, 2);
  StartWorkers(rig, 2, spec);
  if (cs.mode == 'a') {
    (void)WaitFor(180000, [&] { return !AnyWorker(rig); });
    const bool reached = !WorkerFinished(rd, 0);
    KillWorkers(rig);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // repair
    (void)RunCheck(rig, rd, 'a', 2, fails);
    return reached;
  }
  (void)WaitFor(180000, [&] {
    return !ctp::SystemInfo::IsChildRunning(rig->workers[0]);
  });
  const bool reached = !WorkerFinished(rd, 0);
  RestartAndCheck(rig, rd, 'c', 2, fails);
  return reached;
}

/**
 * Round 2 of a runtime-point case (runtime, repair and trim kinds).
 * @param rig the case
 * @param cs the case
 * @param spec the crash spec
 * @param fails receives failures
 * @return true when the point fired
 */
bool RuntimeRound(Rig *rig, const Case &cs, const std::string &spec,
                  std::vector<std::string> *fails) {
  const fs::path rd = PrepRound(rig, 2);
  KillRuntime(rig);  // quiet (the last check synced): restart it armed
  if (!StartRuntime(rig, spec) ||
      WaitFor(3000, [&] { return !rig->server->IsRunning(); })) {
    RestartAndCheck(rig, rd, 'c', 2, fails);  // the point fired in recovery
    return true;
  }
  std::string client;
  if (cs.kind == kKindRepair) client = "ns_pushed:3";
  if (cs.kind == kKindTrim) client = "trunc_logged:1";
  StartWorkers(rig, 2, client);
  auto dead = [&] { return !rig->server->IsRunning(); };
  (void)WaitFor(180000, [&] { return dead() || !AnyWorker(rig); });
  (void)WaitFor(8000, dead);  // drain, checkpoint and free points run after
  const bool reached = dead();
  RestartAndCheck(rig, rd, cs.mode, 2, fails);
  return reached;
}

/**
 * Round 2 of a recovery-point case: crash, then the restart dies inside
 * recovery, then recovery runs again.
 * @param rig the case
 * @param spec the crash spec
 * @param rng the case's generator
 * @param fails receives failures
 * @return true when the point fired
 */
bool RecoverRound(Rig *rig, const std::string &spec, std::mt19937_64 *rng,
                  std::vector<std::string> *fails) {
  const fs::path rd = PrepRound(rig, 2);
  StartWorkers(rig, 2, "");
  std::this_thread::sleep_for(std::chrono::milliseconds(400 + (*rng)() % 2000));
  KillWorkers(rig);
  KillRuntime(rig);
  const bool ready = StartRuntime(rig, spec);
  // The pool recovers while the daemon composes: give it time to die.
  const bool reached =
      !ready || WaitFor(8000, [&] { return !rig->server->IsRunning(); });
  RestartAndCheck(rig, rd, 'c', 2, fails);
  return reached;
}

/**
 * Round 2 of a random-kill case, or round 1 of every case.
 * @param rig the case
 * @param round the round number
 * @param mode 'a', 'b' or 'c'
 * @param rng the case's generator
 * @param fails receives failures
 */
void RandomRound(Rig *rig, int round, char mode, std::mt19937_64 *rng,
                 std::vector<std::string> *fails) {
  const fs::path rd = PrepRound(rig, round);
  StartWorkers(rig, round, "");
  std::this_thread::sleep_for(std::chrono::milliseconds(300 + (*rng)() % 2500));
  if (mode == 'a') {
    if (ctp::SystemInfo::IsChildRunning(rig->workers[0])) {
      ::kill(rig->workers[0].pid, SIGKILL);
    }
    (void)WaitFor(180000, [&] { return !AnyWorker(rig); });
    KillWorkers(rig);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));  // repair
    (void)RunCheck(rig, rd, 'a', round, fails);
    return;
  }
  if (mode == 'b') KillRuntime(rig);  // the runtime first; clients after
  RestartAndCheck(rig, rd, mode, round, fails);
}

/**
 * Run one case: round 1 is a random crash (mode c) and its check; round 2
 * is the case's crash and its check.
 * @param cs the case
 * @param seed the case seed
 * @param reached receives whether the armed point fired
 * @return the failures (empty: pass)
 */
std::vector<std::string> RunCase(const Case &cs, u64 seed, bool *reached) {
  Rig rig;
  std::string n = cs.Name();
  std::replace(n.begin(), n.end(), '/', '_');
  const std::string base = Env(kStorageEnv);
  rig.work = fs::path(base.empty() ? "." : base) /
             ("sfscrash_" + n + "_" + std::to_string(seed));
  fs::remove_all(rig.work);
  fs::create_directories(rig.work);
  rig.port = 13000u + static_cast<unsigned>(getpid() % 2000);
  ctp::SystemInfo::Setenv("CLIO_SERVER_CONF", WriteConfig(rig.work), 1);
  ctp::SystemInfo::Setenv("CLIO_STORAGE_ROOT", rig.work.string(), 1);
  ctp::SystemInfo::Setenv("CLIO_WAIT_SERVER", "30", 1);
  ctp::SystemInfo::Setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  ctp::SystemInfo::Setenv(kSeedEnv, std::to_string(seed), 1);
  std::vector<std::string> fails;
  std::mt19937_64 rng(seed * 31 + std::hash<std::string>{}(cs.Name()));
  *reached = cs.point.empty();
  if (!StartRuntime(&rig, "")) return {"runtime did not start"};
  RandomRound(&rig, 1, 'c', &rng, &fails);
  if (fails.empty()) {
    // Client points recur: vary which pass fires. A runtime point may be
    // passed once only (recovery, repair, one trim): the first pass.
    u64 hit = 1;
    if (cs.kind == kKindClient) {
      hit = cs.point.rfind("ns_", 0) == 0 ? 1 + rng() % 12 : 1 + rng() % 3;
    }
    const std::string spec = cs.point + ":" + std::to_string(hit);
    if (cs.kind == kKindClient) *reached = ClientRound(&rig, cs, spec, &fails);
    if (cs.kind == kKindRuntime || cs.kind == kKindRepair || cs.kind == kKindTrim) {
      *reached = RuntimeRound(&rig, cs, spec, &fails);
    }
    if (cs.kind == kKindRecover) *reached = RecoverRound(&rig, spec, &rng, &fails);
    if (cs.kind == kKindRandom) RandomRound(&rig, 2, cs.mode, &rng, &fails);
  }
  KillWorkers(&rig);
  KillRuntime(&rig);
  if (fails.empty() && Env("SFS_TEST_KEEP").empty()) fs::remove_all(rig.work);
  return fails;
}

/**
 * Every case: each crash point in each mode it applies to, then random
 * kills in each mode.
 * @return the cases
 */
std::vector<Case> AllCases() {
  std::vector<Case> out;
  const ns::detail::NsCrashInfo *t = ns::detail::NsCrashTable();
  for (int i = 1; i < ns::detail::kNsCpCount; ++i) {
    const std::string n = t[i].name_;
    const int own = t[i].owner_;
    if (own & ns::detail::kNsOwnClient) {
      out.push_back({n, 'a', kKindClient});
      out.push_back({n, 'c', kKindClient});
    }
    if (!(own & ns::detail::kNsOwnRuntime)) continue;
    if (n.rfind("recover_", 0) == 0 || n == "gc_one") {
      out.push_back({n, 'c', kKindRecover});
    } else if (n.rfind("repair_", 0) == 0) {
      out.push_back({n, 'c', kKindRepair});
    } else if (n.rfind("rt_trim_", 0) == 0) {
      out.push_back({n, 'c', kKindTrim});
    } else {
      // The runtime's own mutations (ns_*) run when it finishes the trim
      // of a client that died mid-shrink.
      out.push_back({n, 'b', own == ns::detail::kNsOwnAny ? kKindTrim
                                                          : kKindRuntime});
    }
  }
  const u64 nrandom = EnvU64(kRandomEnv, 2);
  for (u64 r = 0; r < nrandom; ++r) {
    for (char m : {'a', 'b', 'c'}) out.push_back({"", m, kKindRandom});
  }
  return out;
}

/**
 * Whether a case is selected by SFS_CRASH_CASES (comma list of names or
 * name prefixes; empty selects all).
 * @param cs the case
 * @return true when selected
 */
bool Selected(const Case &cs) {
  const std::string sel = Env(kCasesEnv);
  if (sel.empty()) return true;
  std::stringstream ss(sel);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty() && cs.Name().rfind(item, 0) == 0) return true;
  }
  return false;
}

}  // namespace

TEST_CASE("single_fs crash child (runs in a child process)", "[crash_child]") {
  const std::string role = Env(kRoleEnv);
  if (role.empty()) return;
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) std::_Exit(6);
  if (role == "image") {  // debugging: dump the durable image via the core
    clio::cte::core::Client core(clio::run::PoolId::FromString(kCorePoolId));
    DumpImage(&core);
    std::fflush(stdout);
    std::_Exit(0);
  }
  sfs::Client c(clio::run::PoolId::FromString(kSfsPoolId));
  std::shared_ptr<ns::View> v;
  for (int i = 0; i < 300 && (v = c.Attach()) == nullptr; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  if (v == nullptr) std::_Exit(5);
  const int rc = role == "worker" ? WorkerMain(&c, v.get()) : CheckMain(&c, v.get());
  std::fflush(stdout);
  std::_Exit(rc);
}

TEST_CASE("single_fs crash driver: every crash point, every kill mode",
          "[crash]") {
  const u64 seed = EnvU64(kSeedEnv, 1);
  int failed = 0, run = 0;
  std::vector<std::string> not_reached;
  const std::vector<Case> cases = AllCases();
  for (size_t i = 0; i < cases.size(); ++i) {
    if (!Selected(cases[i])) continue;
    const u64 cseed = seed * 1000 + i;
    bool reached = false;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<std::string> fails = RunCase(cases[i], cseed, &reached);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    ++run;
    if (!reached) not_reached.push_back(cases[i].Name());
    std::printf("CASE %s seed=%llu %s reached=%s (%.0f ms)\n",
                cases[i].Name().c_str(), static_cast<unsigned long long>(cseed),
                fails.empty() ? "PASS" : "FAIL", reached ? "yes" : "NO", ms);
    for (const std::string &f : fails) std::printf("    %s\n", f.c_str());
    std::fflush(stdout);
    failed += fails.empty() ? 0 : 1;
  }
  std::printf("SUMMARY cases=%d failed=%d not_reached=%zu\n", run, failed,
              not_reached.size());
  for (const std::string &n : not_reached) std::printf("  NOT-REACHED %s\n", n.c_str());
  REQUIRE(failed == 0);
}

SIMPLE_TEST_MAIN()
