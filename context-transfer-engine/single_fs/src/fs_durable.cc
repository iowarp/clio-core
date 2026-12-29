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
 * @file fs_durable.cc
 * Durability of single_fs (single.md 9.3-9.5):
 *   - FlushJournal: the buffered records become one journal chunk, synced;
 *     the background thread's only leave the daemon, without a drive flush
 *     (records are applied in memory first, but no item reaches its blob
 *     before its records are durable);
 *   - WriteBack: at one instant under mu_, the buffered records are taken
 *     for a chunk and the dirty items snapshotted, so every snapshot holds
 *     exactly the records up to the chunk's last seq S. Chunk synced, items
 *     written to their other slot (on a full store in place of the current
 *     one, copy on write: see ItemWriter) and synced, then the superblock's
 *     W = S synced; only then are chunks <= S deleted. Journal flushes go on
 *     while the items are written: their records are after S, in later chunks.
 *     The background thread's rounds overlap: the sync of a chunk is also the
 *     one of the items before it, so each round flushes the drives once;
 *   - Mount: the newest valid superblock, then the journal's records after
 *     W, in sequence order, applied to the items (an item's seq makes the
 *     apply skip records its blob already has).
 */

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <unordered_set>

#include <clio_ctp/introspect/system_info.h>

#include <clio_ctp/util/logging.h>

#include "fs_internal.h"

namespace clio::cte::single_fs {

Fs::Fs(Options opt) : opt_(std::move(opt)), store_(opt_.core, opt_.name) {}

Fs::~Fs() { Unmount(); }

template <typename F>
int Fs::CommitSuper(F change, bool flush) {
  std::lock_guard<std::mutex> g(smu_);
  // The slot written next holds the superblock before the current one: a
  // power loss may still need it until the current one is on the drives.
  if (!store_.AllFlushed()) {
    const int frc = store_.SyncMeta();
    if (frc != 0) return frc;
  }
  Super s = committed_;
  change(&s);
  s.gen = committed_.gen + 1;
  const u64 generation = Store::Generation();
  int rc = store_.WriteSuper(s);
  KillPoint("sfs_super_put");
  if (rc == 0) rc = store_.SyncMeta(flush);
  if (rc == 0 && Store::Generation() != generation) rc = EIO;  // may be lost
  if (rc == 0) committed_ = s;
  return rc;
}

int Fs::CommitLayout(u32 layout) {
  return CommitSuper([&](Super *s) { s->layout = layout; });
}

int Fs::MintInoLocked(u64 *ino) {
  if (next_ino_ >= ino_ceiling_) {
    // Reserve the next block of ids durably before using any of it, so an
    // id is never handed out twice across crashes (single.md I6). The
    // background loop normally reserves ahead (ReserveInosAhead), so this
    // superblock sync under mu_ runs only when creates outpace it.
    const u64 ceiling = next_ino_ + kIdBlock;
    u64 durable = 0;
    const int rc = CommitSuper([&](Super *s) {
      s->next_ino = std::max(s->next_ino, ceiling);
      durable = s->next_ino;
    });
    if (rc != 0) return rc;
    ino_ceiling_ = std::max(ino_ceiling_, durable);
  }
  *ino = next_ino_++;
  return 0;
}

void Fs::ReserveInosAhead() {
  u64 want = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    // Less than half a block left: reserve the next block now, outside the
    // namespace lock, so no create waits for a superblock sync.
    if (ino_ceiling_ - std::min(next_ino_, ino_ceiling_) >= kIdBlock / 2) {
      return;
    }
    want = std::max(ino_ceiling_, next_ino_) + kIdBlock;
  }
  u64 durable = 0;
  // A ceiling only rises: a concurrent MintInoLocked commit may have raised
  // it further, and committing a lower value would un-reserve ids in use.
  const int rc = CommitSuper([&](Super *s) {
    s->next_ino = std::max(s->next_ino, want);
    durable = s->next_ino;
  });
  if (rc != 0) return;  // MintInoLocked reserves synchronously instead
  std::lock_guard<NsMutex> g(mu_);
  ino_ceiling_ = std::max(ino_ceiling_, durable);
}

int Fs::Format() {
  InodeRec root;
  root.attr.ino = kRootIno;
  root.attr.type = kTypeDir;
  root.attr.mode = 0755;
  // The root belongs to whoever formats the filesystem (the daemon's user).
  root.attr.uid = static_cast<u32>(CTP_SYSTEM_INFO->uid_);
  root.attr.gid = static_cast<u32>(CTP_SYSTEM_INFO->gid_);
  root.attr.nlink = 2;
  root.attr.atime = root.attr.mtime = root.attr.ctime = NowNs();
  int rc = store_.WriteInode(root, 0);
  if (rc == 0) rc = store_.WriteDirBlock(kRootIno, 0, DirBlockRec(), 0);
  if (rc == 0) rc = store_.SyncMeta();
  if (rc != 0) return rc;
  committed_ = Super();
  return CommitSuper([](Super *s) {
    s->written_back = 0;
    s->next_ino = 2;
    s->first_chunk = 0;
    s->clean = 1;  // nothing was ever put: no stray bytes anywhere
    s->layout = OldFormatForced() ? kLayoutSharedData : kLayoutSharedDataWal4;
  });
}

bool Fs::OldFormatForced() {
  const char *v = std::getenv("CLIO_TEST_OLD_FORMAT");
  return v != nullptr && v[0] == '1';
}

void Fs::KillPoint(const char *point) {
  const char *at = std::getenv("CLIO_TEST_KILL_AT");
  if (at == nullptr) return;
  const size_t n = std::strlen(point);
  if (std::strncmp(at, point, n) != 0) return;
  if (at[n] == ':') {
    static std::atomic<int> seen{0};
    if (seen.fetch_add(1) + 1 != std::atoi(at + n + 1)) return;
  } else if (at[n] != '\0') {
    return;
  }
  std::fprintf(stderr, "CLIO_TEST_KILL_AT: exiting at %s\n", point);
  std::fflush(stderr);
  std::_Exit(137);
}

int Fs::LoadSuper() {
  std::vector<Super> supers;
  Store::BadSupers bad;
  int rc = store_.ReadSupers(&supers, &bad);
  if (rc != 0) {
    HLOG(kError, "single_fs {}: superblock read failed: {}", opt_.name, rc);
    return rc;
  }
  if (bad.newer > 0 &&
      (supers.empty() || bad.newer_gen > supers.front().gen)) {
    HLOG(kError, "single_fs {}: not mounting: the superblock was written by a "
         "newer version of clio. Mount it with that version. Nothing was "
         "changed", opt_.name);
    return EPROTO;
  }
  if (supers.empty()) {
    bool blank = false;
    if (bad.damaged == 0) rc = store_.IsBlank(&blank);
    if (rc == 0 && blank) return Format();
    HLOG(kError, "single_fs {}: not mounting: {}. Formatting would destroy "
         "the files in this store. Nothing was changed", opt_.name,
         rc != 0 ? "the store could not be listed"
         : bad.damaged > 0
             ? "no superblock copy is intact (" + std::to_string(bad.damaged) +
                   " damaged)"
             : std::string("the store holds data but no superblock"));
    return EIO;
  }
  if (bad.damaged > 0) {
    HLOG(kWarning, "single_fs {}: one superblock copy is damaged; using the "
         "other (generation {})", opt_.name, supers.front().gen);
  }
  committed_ = supers.front();
  return CheckLayout();
}

int Fs::CheckLayout() {
  if (committed_.layout == kLayoutConverting) {
    if (opt_.convert_old) return 0;
    HLOG(kError, "single_fs {}: not mounting: converting this store to the "
         "current layout was begun and not finished. Set "
         "convert_old: true to finish it. Nothing was changed",
         opt_.name);
    return EPROTO;
  }
  if (committed_.layout > kLayoutSharedDataWal4) {
    HLOG(kError, "single_fs {}: not mounting: this store has layout {}, newer "
         "than this version knows ({}). Mount it with the version that wrote "
         "it. Nothing was changed", opt_.name, committed_.layout,
         kLayoutSharedDataWal4);
    return EPROTO;
  }
  if (committed_.layout < kLayoutSharedData && !opt_.convert_old) {
    HLOG(kError, "single_fs {}: not mounting: formatted by an older version "
         "with one data tag per file (layout {}); this version keeps file data "
         "in one shared tag. Either set convert_old: true to convert "
         "the store at the next mount: there is no way back, the older version "
         "can never use it again. Or copy the files out with the older "
         "version. Nothing was changed", opt_.name, committed_.layout);
    return EPROTO;
  }
  return 0;
}

int Fs::TakeMountLock() {
  // Not the pool: a cache pool and the core under it are one filesystem.
  const std::string key =
      std::to_string(CLIO_CONFIG_MANAGER->GetPort()) + "." + opt_.name;
  const int rc = mount_lock_.Acquire(key, kMountLockWaitMs);
  if (rc == ENOTSUP) return 0;  // reads of holes then go to the store
  if (rc != 0) {
    HLOG(kError, "single_fs {}: not mounted: {}", opt_.name,
         rc == EBUSY ? "another pool or runtime on this node has this name "
                       "mounted (the compose key fs_name picks another)"
                     : std::strerror(rc));
  }
  return rc;
}

int Fs::Mount() {
  if (mounted_) return 0;
  int rc = TakeMountLock();
  if (rc != 0) return rc;
  rc = MountHeld();
  if (rc != 0) mount_lock_.Release();
  return rc;
}

int Fs::MountHeld() {
  int rc = store_.Open();
  if (rc != 0) {
    HLOG(kError, "single_fs {}: store open failed: {}", opt_.name, rc);
    return rc;
  }
  rc = LoadSuper();
  if (rc != 0) return rc;
  if (committed_.layout == kLayoutTagPerFile ||
      committed_.layout == kLayoutConverting) {
    rc = ConvertOldData();
    if (rc != 0) return rc;
  }
  data_generation_ = Store::Generation();
  unclean_ = committed_.clean == 0;
  crash_gen_ = committed_.crash_gen + (unclean_ ? 1 : 0);
  written_back_ = committed_.written_back;
  next_ino_ = ino_ceiling_ = committed_.next_ino;
  next_seq_ = written_back_ + 1;
  // Unclean from here until Unmount says otherwise. The layout says the
  // core's WAL may be WAL4 from now on, so builds before it refuse the store.
  const bool old_format = OldFormatForced();
  rc = CommitSuper([&](Super *s) {
    s->clean = 0;
    s->crash_gen = crash_gen_;
    s->layout = old_format ? kLayoutSharedData : kLayoutSharedDataWal4;
  });
  if (rc != 0) {
    HLOG(kError, "single_fs {}: superblock commit failed at mount: {}", opt_.name,
         rc);
    return rc;
  }
  KillPoint("sfs_layout_written");
  // Put that superblock in a core snapshot before anything else of this
  // mount reaches the WAL (#1615). The core restored and replayed its WAL --
  // an older build's WAL3 shards included -- when it was created, before
  // this mount, so the snapshot holds every record they held; the core
  // rewrites them as WAL4 only after it. A build that cannot read WAL4 reads
  // the snapshot, finds this layout and refuses the store. On every mount,
  // not only the first: a mount killed before its snapshot leaves layout 2
  // behind with no snapshot naming it.
  if (!old_format) {
    rc = store_.SnapshotCore();
    if (rc != 0) {
      HLOG(kError, "single_fs {}: core snapshot failed at mount: {}",
           opt_.name, rc);
      return rc;
    }
  }
  rc = Recover();
  if (rc == 0) rc = RecordSyncMode();
  if (rc != 0) {
    HLOG(kError, "single_fs {}: recovery failed: {}", opt_.name, rc);
    return rc;
  }
  {
    std::lock_guard<NsMutex> g(mu_);
    written_.Reset(next_ino_);  // every id from here on is this mount's
  }
  (void)store_.CheckRoom(store_.Admitted());  // for the first creates
  stop_ = false;
  reaper_stop_ = false;
  journal_thread_ = std::thread([this] { JournalLoop(); });
  writeback_thread_ = std::thread([this] { WriteBackLoop(); });
  reaper_ = std::thread([this] { ReapLoop(); });
  mounted_ = true;
  return 0;
}

int Fs::Recover() {
  {
    std::lock_guard<NsMutex> g(mu_);
    for (const u64 o : committed_.orphans) orphans_.insert(o);
    // Frees whose deletion a crash may have cut short: delete them again
    // (and never load them meanwhile).
    for (const u64 f : committed_.frees) {
      freeing_.insert(f);
      PendingFree pf{0, f, {}};
      pf.walk = true;
      reap_queue_.push_back(std::move(pf));
    }
  }
  const int rc = ReplayJournal(committed_.first_chunk, written_back_);
  if (rc != 0) return rc;
  // No kernel reference survives a remount: every orphan goes now.
  FreeOrphans();
  // Data a previous daemon put and never synced (it may still be buffered
  // in the runtime) becomes durable now, so "no unsynced write since the
  // last data sync" holds for every file this mount has not written.
  const int src = store_.SyncData();
  if (src != 0) {
    HLOG(kWarning, "single_fs {}: syncing the data a previous mount left "
         "failed: {} (writes of a dead mount, nobody left to report to)",
         opt_.name, src);
  }
  std::lock_guard<std::mutex> jg(jmu_);
  return FlushJournal(true);  // the replayed chunks may be in memory only
}

int Fs::ReplayJournal(u64 from_chunk, u64 after_seq) {
  std::vector<u64> nos;
  int rc = store_.ListChunks(&nos);
  if (rc != 0) return rc;
  std::lock_guard<NsMutex> g(mu_);
  replaying_ = true;
  u64 expect = after_seq + 1;
  next_chunk_ = from_chunk;
  for (const u64 no : nos) {
    if (no < from_chunk) {
      store_.DeleteChunk(no);  // covered by W
      continue;
    }
    Chunk c;
    rc = store_.ReadChunk(no, &c);
    if (rc == 0 && c.last_seq < expect) {
      store_.DeleteChunk(no);  // covered by W, its delete was cut short
      continue;
    }
    const bool torn = rc == ENOENT || rc == EBADMSG;
    if (torn && no == nos.back()) {
      // The daemon died before this chunk was synced: no one was told that
      // its records are durable. Only the last chunk can be torn, since a
      // chunk is synced before the next is put. Logged all the same: a synced
      // chunk damaged later looks like this too.
      HLOG(kWarning, "single_fs {}: dropping the last journal chunk {} (tag "
           "{}/journal): it is incomplete, normal after a kill; records from "
           "{} on were in it", opt_.name, no, opt_.name, expect);
      rc = 0;  // not an error of the mount
      store_.DeleteChunk(no);
      break;
    }
    // The first chunk after W may begin at or before W: versions before
    // #1589 took records logged after the snapshot into the same chunk.
    const bool spans_w = rc == 0 && expect == after_seq + 1 &&
                         c.first_seq <= expect;
    if (torn || (rc == 0 && c.first_seq != expect && !spans_w)) {
      rc = JournalGap(nos, no, expect,
                      torn ? "is damaged"
                           : "starts at record " + std::to_string(c.first_seq));
      break;
    }
    if (rc != 0) {
      HLOG(kError, "single_fs {}: journal chunk {} unreadable: {}", opt_.name, no,
           rc);
      break;
    }
    Reader rd(c.payload.data(), c.payload.size());
    while (rc == 0 && rd.Left() > 0) {
      Rec r;
      if (!DecodeRec(&rd, &r)) {
        rc = EIO;  // checksummed: a bad record is a format bug
        break;
      }
      if (r.seq <= after_seq) continue;
      rc = ApplyLocked(r);
      if (GoneLocked(rc)) rc = 0;
      if (rc != 0) {
        HLOG(kError, "single_fs {}: replay of record {} (type {}, ino {}) failed: {}",
             opt_.name, r.seq, r.type, r.ino, rc);
      }
    }
    if (rc != 0) break;
    chunks_.emplace_back(no, c.last_seq);
    expect = c.last_seq + 1;
    next_chunk_ = no + 1;
  }
  replaying_ = false;
  next_seq_ = expect;
  durable_seq_ = expect - 1;
  return rc;
}

int Fs::JournalGap(const std::vector<u64> &nos, u64 no, u64 expect,
                   const std::string &what) {
  if (committed_.deferred == 0) {
    // Going on would bring up a namespace that silently lost files: keep the
    // chunks and refuse the mount.
    HLOG(kError, "single_fs {}: the journal (tag {}/journal) has a gap: "
         "record {} is next but chunk {} (last is {}) {}. Its syncs are not recorded "
         "as deferred, so these records were durable: not mounting, the "
         "journal is kept", opt_.name, opt_.name, expect, no, nos.back(), what);
    return EIO;
  }
  HLOG(kError, "single_fs {}: the journal (tag {}/journal) has a gap: record "
       "{} is next but chunk {} (last is {}) {}. It was written with fsync_mode "
       "deferred: mounting without the records from {} on; their chunks are "
       "kept as lost.{}.*", opt_.name, opt_.name, expect, no, nos.back(), what,
       expect, crash_gen_);
  for (const u64 n : nos) {
    if (n < no) continue;
    const int rc = store_.SetAsideChunk(n, crash_gen_);
    if (rc != 0) return rc;
  }
  return 0;
}

int Fs::RecordSyncMode() {
  u32 deferred = 0;
  int rc = store_.SyncIsDeferred(&deferred);
  if (rc != 0 || deferred == committed_.deferred) return rc;
  if (deferred == 0) {
    // Durable from now on: first let no chunk of the deferred time be needed.
    std::lock_guard<std::mutex> dg(dmu_);
    rc = WriteBack(true);
    if (rc != 0) return rc;
  }
  return CommitSuper([&](Super *s) { s->deferred = deferred; });
}

void Fs::FreeOrphans() {
  std::lock_guard<NsMutex> g(mu_);
  const std::vector<u64> all(orphans_.begin(), orphans_.end());
  for (const u64 ino : all) {
    Rec r;
    r.type = kRecRelease;
    r.ino = ino;
    (void)LogApplyLocked(&r);
  }
}

bool Fs::TakeJournalLocked(Chunk *c) {
  if (jbuf_.empty()) return false;
  c->payload.swap(jbuf_);
  c->first_seq = jbuf_first_;
  c->last_seq = jbuf_last_;
  jbuf_first_ = jbuf_last_ = 0;
  jbuf_other_ = false;
  c->no = next_chunk_++;
  return true;
}

int Fs::FlushJournal(bool flush) {
  Chunk c;
  bool have = false;
  {
    std::lock_guard<NsMutex> g(mu_);
    have = TakeJournalLocked(&c);
  }
  if (!have) return flush ? FlushHandedOver() : 0;
  AtStep(Step::kJournalTaken);
  return CommitChunk(c, flush);
}

int Fs::FlushHandedOver() {
  const u64 seq = durable_seq_.load();
  if (flushed_seq_.load() >= seq) return 0;
  const int rc = store_.SyncJournal(true);
  if (rc == 0) NoteFlushed(seq);
  return rc;
}

namespace {
/** Payload of a journal chunk on a full store. */
constexpr size_t kFullPiece = 256 * 1024;

/** A chunk cut out of a longer one. */
struct Piece {
  Chunk c;
  bool frees = false;  ///< a record in it frees an inode, or cuts one
};

/** @return whether writing this record down lets space go */
bool RecFrees(const Rec &r) {
  return r.type == kRecUnlink || r.type == kRecRelease ||
         r.type == kRecRmXattr || r.type == kRecTrim ||
         (r.type == kRecRename && (r.flags & kRecFlagFreed) != 0);
}

/**
 * Cut a chunk into pieces of whole records, numbered from its number on.
 * @param c the chunk
 * @param limit payload bytes per piece (a longer record gets its own)
 * @param out receives at least one piece
 * @return false if the payload does not decode
 */
bool CutChunk(const Chunk &c, size_t limit, std::vector<Piece> *out) {
  Reader rd(c.payload.data(), c.payload.size());
  size_t begin = 0;
  u64 first = c.first_seq;
  Piece p;
  while (rd.Left() > 0) {
    const size_t at = c.payload.size() - rd.Left();
    Rec r;
    if (!DecodeRec(&rd, &r)) return false;
    const size_t end = c.payload.size() - rd.Left();
    if (at > begin && end - begin > limit) {
      p.c.payload = c.payload.substr(begin, at - begin);
      out->push_back(std::move(p));
      p = Piece{};
      begin = at;
      first = r.seq;
    }
    p.c.no = c.no + out->size();
    p.c.first_seq = first;
    p.c.last_seq = r.seq;
    p.frees = p.frees || RecFrees(r);
  }
  p.c.last_seq = c.last_seq;
  p.c.payload = c.payload.substr(begin);
  out->push_back(std::move(p));
  return true;
}
}  // namespace

int Fs::CommitChunk(const Chunk &c, bool flush) {
  std::vector<Piece> pieces;
  int rc = 0;
  size_t done = 0;
  if (!store_.Full()) {
    // The plain put; it tells the store full when it finds no space.
    rc = CommitPiece(c, false, flush);
    if (rc == 0) return 0;
  }
  if (!CutChunk(c, kFullPiece, &pieces)) return EIO;  // our own encoding
  if (rc == 0 || rc == ENOSPC) {
    for (rc = 0; done < pieces.size(); ++done) {
      rc = CommitPiece(pieces[done].c, pieces[done].frees, true);
      if (rc != 0) break;
    }
  }
  std::lock_guard<NsMutex> g(mu_);
  if (rc == 0) {
    next_chunk_ = c.no + pieces.size();
    return 0;
  }
  // Not durable: these records go back in front, and the next try rewrites
  // the same chunk number (a torn copy there must not end the journal before
  // a later chunk). No other take came between: jmu_ is held.
  std::string rest;
  for (size_t i = done; i < pieces.size(); ++i) rest += pieces[i].c.payload;
  jbuf_.insert(0, rest);
  jbuf_other_ = true;  // not known: retry soon
  jbuf_first_ = pieces[done].c.first_seq;
  if (jbuf_last_ == 0) jbuf_last_ = c.last_seq;
  next_chunk_ = pieces[done].c.no;
  return rc;
}

int Fs::CommitPiece(const Chunk &c, bool frees, bool flush) {
  int rc = 0;
  for (int tries = 0; tries < 2; ++tries) {
    const u64 generation = Store::Generation();
    rc = store_.PutChunk(c, frees);
    if (rc == 0) rc = store_.SyncJournal(flush);
    if (Store::Generation() == generation) break;
    rc = rc != 0 ? rc : EIO;  // replaced in between: the put may be lost
  }
  if (rc != 0) return rc;
  {
    std::lock_guard<NsMutex> g(mu_);
    chunks_.emplace_back(c.no, c.last_seq);
    durable_seq_ = c.last_seq;
  }
  if (flush) NoteFlushed(c.last_seq);
  return 0;
}

void Fs::NoteFlushed(u64 seq) {
  std::lock_guard<NsMutex> g(mu_);
  flushed_seq_ = seq;
  bool queued = false;
  for (auto &pf : pending_frees_) {
    if (pf.seq <= seq && !pf.data_queued) {
      PendingFree job{pf.seq, pf.ino, {}};
      job.data_only = true;
      job.pages = pf.pages;
      job.pages_unknown = pf.pages_unknown;
      reap_queue_.push_back(std::move(job));
      pf.data_queued = true;
      queued = true;
    }
  }
  if (queued) rcv_.notify_one();
}

void Fs::WalkFreedBlocks(u64 ino, std::vector<u64> *blocks) {
  InodeRec in;
  u32 slot = 0;
  if (store_.ReadInode(ino, &in, &slot) != 0 || in.attr.type != kTypeDir) {
    return;
  }
  std::vector<std::pair<u64, u32>> todo = {{0, 0}};
  while (!todo.empty()) {
    const auto [k, c] = todo.back();
    todo.pop_back();
    DirBlockRec b;
    if (store_.ReadDirBlock(ino, k, &b, &slot) != 0) continue;
    blocks->push_back(k);
    BlockChildren(k, c, b.depth, &todo);
  }
}

void Fs::ReapPages(const PendingFree &pf, std::vector<PageRange> *out) {
  u64 pages = pf.pages;
  bool unknown = pf.pages_unknown;
  if (pf.walk) {
    // Recovered from the superblock: its blob says what it held (a crash
    // since it was written leaves the extent to the scan).
    InodeRec in;
    u32 slot = 0;
    unknown = true;
    if (store_.ReadInode(pf.ino, &in, &slot) == 0) {
      unknown = in.attr.type == kTypeFile &&
                (in.hw == kHwUnknown || in.crash_gen < crash_gen_);
      if (!unknown && in.attr.type == kTypeFile) {
        pages = (std::max(in.hw, in.attr.size) + kPageSize - 1) / kPageSize;
      }
    }
  }
  if (unknown && StoredPagesEnd(pf.ino, &pages) != 0) {
    reap_errors_++;  // the scan failed: its pages leak, as a refused delete
    return;
  }
  if (pages > 0) out->push_back(PageRange{pf.ino, 0, pages});
}

void Fs::ReapBatch(std::vector<PendingFree> *batch) {
  std::vector<PageRange> ranges;
  for (const PendingFree &pf : *batch) {
    if (pf.data_only || !pf.data_queued) ReapPages(pf, &ranges);
  }
  if (!ranges.empty()) {
    const int drc = store_.DeletePageRanges(ranges);
    if (drc != 0) {
      reap_errors_++;
      HLOG(kWarning, "single_fs {}: deleting the data of {} freed inode(s) "
           "failed: {}", opt_.name, ranges.size(), drc);
    }
  }
  std::vector<u64> done;
  for (const PendingFree &pf : *batch) {
    if (pf.data_only) continue;  // the items wait for write-back to pass W
    std::vector<u64> blocks = pf.blocks;
    if (pf.walk) WalkFreedBlocks(pf.ino, &blocks);
    store_.DeleteItems(pf.ino, blocks);
    reaped_++;
    done.push_back(pf.ino);
  }
  std::lock_guard<NsMutex> g(mu_);
  for (const u64 ino : done) freeing_.erase(ino);
}

void Fs::ReapLoop() {
  // Frees taken per round: their pages and item slots go in few tasks.
  constexpr size_t kReapBatch = 256;
  std::unique_lock<NsMutex> lk(mu_);
  for (;;) {
    rcv_.wait(lk, [this] { return reaper_stop_ || !reap_queue_.empty(); });
    if (reap_queue_.empty()) return;  // stopping, nothing left
    std::vector<PendingFree> batch;
    while (!reap_queue_.empty() && batch.size() < kReapBatch) {
      batch.push_back(std::move(reap_queue_.front()));
      reap_queue_.pop_front();
    }
    reaping_ = true;
    lk.unlock();
    ReapBatch(&batch);
    lk.lock();
    reaping_ = false;
    if (reap_queue_.empty()) reap_idle_cv_.notify_all();
  }
}

int Fs::AdmitData(u64 bytes) {
  constexpr int kTries = 3;  // others may take the room just made
  for (int i = 0; bytes != 0 && !store_.Admit(bytes); ++i) {
    if (i == kTries || !MakeRoom(bytes)) return ENOSPC;
  }
  if (store_.RoomLow()) {
    std::lock_guard<NsMutex> g(mu_);
    sync_asked_ = true;
    stop_cv_.notify_all();
  }
  return 0;
}

bool Fs::CountRoom() {
  if (!store_.Roomy()) return false;
  // Admitted() first: what is done after it only makes the core's count
  // larger, and what is admitted after it is not taken as written.
  const u64 admitted = store_.Admitted();
  const u64 pending =
      data_putting_.load() + names_admitted_.load() - names_written_.load();
  if (pending > store_.Granted() / 4) return false;
  return store_.CheckRoom(admitted - std::min(admitted, pending)) &&
         store_.Roomy();
}

bool Fs::MakeRoom(u64 need) {
  // With nothing deleted since a try that found no room, another one can only
  // help if somebody else uses the core: ask now and then, not for every call.
  constexpr auto kRetry = std::chrono::seconds(1);
  constexpr auto kReapWait = std::chrono::seconds(10);
  constexpr auto kPoll = std::chrono::milliseconds(1);
  std::lock_guard<std::mutex> rg(room_mu_);
  // A write-back under way renews the budget as it goes: no need to wait for
  // the end of a long one.
  while (writing_back_.load() && !store_.Full()) {
    if (store_.HasRoom(need)) return true;
    std::this_thread::sleep_for(kPoll);
  }
  if (store_.HasRoom(need)) return true;  // another caller made room
  const u64 frees = frees_seen_.load();
  const auto now = std::chrono::steady_clock::now();
  if (store_.Full() && frees == room_frees_ && now - room_time_ < kRetry) {
    return false;
  }
  // Everything admitted so far must be written before the free space counts.
  // The first round's journal commit queues the data of deleted files for the
  // reaper even if the items after it do not fit; the second finds that room.
  int rc = ENOSPC;
  for (int round = 0; round < 2 && rc == ENOSPC; ++round) {
    {
      std::lock_guard<std::mutex> dg(dmu_);
      rc = WriteBack(true);
    }
    std::unique_lock<NsMutex> lk(mu_);
    (void)reap_idle_cv_.wait_for(lk, kReapWait, [this] {
      return reap_queue_.empty() && !reaping_;
    });
  }
  room_frees_ = frees;
  room_time_ = std::chrono::steady_clock::now();
  if (rc == 0 && store_.CheckRoom(admitted_written_.load())) return true;
  store_.SetFull();
  std::lock_guard<NsMutex> g(mu_);
  HLOG(kWarning, "single_fs {}: the store is full and nothing could be freed "
       "(write-back: {}); {} dirty inodes, {} dirty blocks, frees {} waiting "
       "for a commit and {} queued, journal {} bytes in {} chunks",
       opt_.name, rc, dirty_inodes_.size(), dirty_blocks_.size(),
       pending_frees_.size(), reap_queue_.size(), jbuf_.size(),
       chunks_.size());
  return false;
}

int Fs::WaitDurable(u64 seq) {
  if (flushed_seq_.load() >= seq) return 0;
  std::lock_guard<std::mutex> jg(jmu_);
  if (flushed_seq_.load() >= seq) return 0;  // a concurrent flush covered it
  return FlushJournal(true);
}

namespace {

/** A dirty item captured for write-back. */
template <typename K, typename R>
struct Snap {
  K key;
  R rec;
  u32 slot;     ///< the slot to write (the other one, see PickTarget)
  u64 gen;      ///< its dirty_gen when captured
  bool stored;  ///< the slot not to write holds a version of it
};

/**
 * Writes the items of one write-back. Each goes to its other slot. On a full
 * store that slot may not exist yet and there is no space for it, so an item
 * that has a stored version replaces that one, copy on write. A sync every few
 * replaces gives their old space back, so any number of items gets by with a
 * small part of the core's reserve (#1686).
 */
class ItemWriter {
 public:
  explicit ItemWriter(Store *store) : store_(store) {}

  /** Write an inode. @param s the item; its slot is changed if need be
   *  @return 0 or an errno */
  int Put(Snap<u64, InodeRec> *s) {
    const bool current = PickTarget(s->stored, &s->slot);
    const int rc = store_->WriteInode(s->rec, s->slot, current);
    return rc != 0 ? rc : Done(current);
  }

  /** Write a directory block. @param s the item, as above
   *  @return 0 or an errno */
  template <typename K>
  int Put(Snap<K, DirBlockRec> *s) {
    const bool current = PickTarget(s->stored, &s->slot);
    const int rc = store_->WriteDirBlock(s->key.dir, s->key.block, s->rec,
                                         s->slot, current);
    return rc != 0 ? rc : Done(current);
  }

 private:
  /** Choose the slot. @return whether it is the one with the current version */
  bool PickTarget(bool stored, u32 *slot) const {
    if (!stored || !store_->Full()) return false;
    *slot = 1u - *slot;
    return true;
  }

  /** Count a replace. @return 0 or the errno of the sync that was due */
  int Done(bool current) {
    constexpr u32 kBatch = 256;  // 1 MiB of inodes
    if (!current || ++replaced_ % kBatch != 0) return 0;
    return store_->SyncMeta();
  }

  Store *store_;
  u32 replaced_ = 0;
};

}  // namespace

void Fs::ReleaseFreesLocked(u64 s_seq) {
  auto keep = pending_frees_.begin();
  for (auto &pf : pending_frees_) {
    if (pf.seq <= s_seq) {
      reap_queue_.push_back(std::move(pf));
    } else {
      *keep++ = std::move(pf);
    }
  }
  pending_frees_.erase(keep, pending_frees_.end());
}

int Fs::WriteBack(bool finish) {
  writing_back_ = true;
  const int rc = WriteBackHeld(finish);
  writing_back_ = false;
  return rc;
}

/** What one write-back stores: the changed items at one instant, and the
 *  superblock that makes the journal before it unnecessary. */
struct Fs::Round {
  std::vector<Snap<u64, InodeRec>> inodes;
  std::vector<Snap<BlockKey, DirBlockRec>> blocks;
  std::vector<u64> orphans;
  std::vector<u64> frees;
  u64 s_seq = 0;        ///< S: every record up to it is in the items
  u64 first_chunk = 0;  ///< where replay after W = S starts
  u64 admitted = 0;     ///< Store::Admitted() it covers
  u64 names = 0;        ///< names_admitted_ it covers
  u64 generation = 0;   ///< the runtime that took the items
};

void Fs::CaptureLocked(Round *r, bool have_chunk, const Chunk &chunk) {
  r->admitted = store_.Admitted();  // under mu_, so all of it is applied
  r->names = names_admitted_.load();
  r->s_seq = have_chunk ? chunk.last_seq : durable_seq_.load();
  // Frees at or before S not deleted yet: the superblock carries them,
  // since W passing S lets their records leave the journal.
  std::unordered_set<u64> later;
  for (const auto &pf : pending_frees_) {
    if (pf.seq > r->s_seq) later.insert(pf.ino);
  }
  for (const u64 ino : freeing_) {
    if (later.count(ino) == 0) r->frees.push_back(ino);
  }
  // An item the last round stored, and did not finish yet, is current there:
  // the next version goes to the other slot, and none if nothing changed.
  std::unordered_map<u64, const Snap<u64, InodeRec> *> stored;
  std::unordered_map<BlockKey, const Snap<BlockKey, DirBlockRec> *,
                     BlockKeyHash> stored_blocks;
  if (stored_ != nullptr) {
    for (const auto &sn : stored_->inodes) stored[sn.key] = &sn;
    for (const auto &sn : stored_->blocks) stored_blocks[sn.key] = &sn;
  }
  for (const u64 ino : dirty_inodes_) {
    InodeEnt *e = inodes_.at(ino).get();
    const auto it = stored.find(ino);
    const bool there = it != stored.end();
    if (there && it->second->gen == e->dirty_gen) continue;
    r->inodes.push_back({ino, e->rec, 1u - (there ? it->second->slot : e->slot),
                         e->dirty_gen, there || e->stored_seq != 0});
    r->inodes.back().rec.crash_gen = crash_gen_;
  }
  for (const BlockKey &k : dirty_blocks_) {
    BlockEnt *b = blocks_.at(k).get();
    const auto it = stored_blocks.find(k);
    const bool there = it != stored_blocks.end();
    if (there && it->second->gen == b->dirty_gen) continue;
    r->blocks.push_back({k, b->rec, 1u - (there ? it->second->slot : b->slot),
                         b->dirty_gen, there || b->stored_seq != 0});
  }
  r->orphans.assign(orphans_.begin(), orphans_.end());
}

int Fs::StoreItems(Round *r) {
  constexpr size_t kRecount = 16384;  // inodes between two CheckRoom calls
  r->generation = Store::Generation();
  ItemWriter writer(&store_);
  int rc = 0;
  for (size_t i = 0; i < r->inodes.size() && rc == 0; ++i) {
    rc = writer.Put(&r->inodes[i]);
    // Creates can outrun this loop: renew their budget on the way. The rest
    // of the items still counts as not written.
    if (rc == 0 && (i + 1) % kRecount == 0) {
      const u64 left = (r->inodes.size() - i - 1) * kCreateRoom;
      (void)store_.CheckRoom(r->admitted - std::min(r->admitted, left));
    }
  }
  for (auto &sn : r->blocks) {
    if (rc == 0) rc = writer.Put(&sn);
  }
  return rc;
}

int Fs::FinishRound(const Round &r, bool flush) {
  // A runtime replaced in between may have lost these puts.
  if (Store::Generation() != r.generation) return EIO;
  AtStep(Step::kWriteBackStored);
  const int rc = CommitSuper(
      [&](Super *s) {
        s->written_back = r.s_seq;
        s->first_chunk = r.first_chunk;
        s->orphans = r.orphans;
        s->frees = r.frees;
      },
      flush);
  if (rc != 0) return rc;
  std::vector<u64> covered;
  {
    std::lock_guard<NsMutex> g(mu_);
    written_back_ = r.s_seq;
    for (const auto &sn : r.inodes) {
      auto it = inodes_.find(sn.key);
      if (it == inodes_.end()) continue;
      it->second->slot = sn.slot;
      it->second->stored_seq = sn.rec.seq;
      if (it->second->dirty_gen == sn.gen) dirty_inodes_.erase(sn.key);
    }
    for (const auto &sn : r.blocks) {
      auto it = blocks_.find(sn.key);
      if (it == blocks_.end()) continue;
      it->second->slot = sn.slot;
      it->second->stored_seq = sn.rec.seq;
      if (it->second->dirty_gen == sn.gen) dirty_blocks_.erase(sn.key);
    }
    while (!chunks_.empty() && chunks_.front().second <= r.s_seq) {
      covered.push_back(chunks_.front().first);
      chunks_.erase(chunks_.begin());
    }
    ReleaseFreesLocked(r.s_seq);
  }
  rcv_.notify_one();
  // Not before the superblock: the core's commit round flushes what was
  // written before a delete's record along with it, so no power loss keeps
  // the delete and takes the superblock.
  for (const u64 no : covered) store_.DeleteChunk(no);
  return 0;
}

int Fs::WriteBackHeld(bool finish) {
  // Caller holds dmu_. Capture the chunk and the dirty items atomically. With
  // jmu_ held no other flush is under way, so S covers every record the items
  // hold, and every later record goes to chunk first_chunk or after it.
  const auto start = std::chrono::steady_clock::now();
  auto round = std::make_shared<Round>();
  // Taken over, so that a failure on the way forgets it: its items are still
  // marked changed.
  std::shared_ptr<Round> last;
  {
    std::unique_lock<std::mutex> jg(jmu_);
    Chunk chunk;
    bool have_chunk = false;
    {
      std::lock_guard<NsMutex> g(mu_);
      have_chunk = TakeJournalLocked(&chunk);
      CaptureLocked(round.get(), have_chunk, chunk);
    }
    last = std::move(stored_);
    // The one flush of a background round: the records the items will hold,
    // and the items and superblock of the round before.
    const int rc = have_chunk ? CommitChunk(chunk, true) : FlushHandedOver();
    if (rc != 0) return rc;
    // A full store takes the chunk in pieces, so only now is the number of
    // the next one known.
    std::lock_guard<NsMutex> g(mu_);
    round->first_chunk = next_chunk_;
  }
  // S is durable: from here the journal goes on (ticks and fsyncs) while the
  // items are stored, which can take seconds.
  AtStep(Step::kWriteBackTaken);
  int rc = store_.AllFlushed() ? 0 : store_.SyncMeta();
  if (rc == 0 && last != nullptr) rc = FinishRound(*last, false);
  if (rc == 0) rc = StoreItems(round.get());
  if (rc == 0) rc = store_.SyncMeta(finish);
  if (rc != 0) return rc;  // items stay dirty; W does not move
  admitted_written_.store(round->admitted);  // the core's count has them
  names_written_.store(round->names);
  const size_t items = round->inodes.size() + round->blocks.size();
  if (finish) {
    rc = FinishRound(*round, true);
    if (rc != 0) return rc;
  } else {
    stored_ = std::move(round);
  }
  wb_items_ = items;
  wb_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start).count();
  return 0;
}

void Fs::LogStats() {
  size_t inodes = 0, blocks = 0, dirty = 0, orphans = 0, pending = 0,
         queued = 0, freeing = 0, tracked = 0;
  u64 written_back = 0;
  {
    std::lock_guard<NsMutex> g(mu_);
    inodes = inodes_.size();
    blocks = blocks_.size();
    dirty = dirty_inodes_.size() + dirty_blocks_.size();
    orphans = orphans_.size();
    pending = pending_frees_.size();
    queued = reap_queue_.size();
    freeing = freeing_.size();
    written_back = written_back_;
    tracked = written_.Pages();
  }
  HLOG(kWarning,
       "single_fs {} stats: cached {} B, {} inodes, {} blocks, {} dirty; "
       "orphans {}; frees pending {} queued {} freeing {}; reaped {} "
       "(errors {}); W {} durable {} flushed {}; last write-back {} items in {} ms; "
       "unwritten reads {} pages tracked {}",
       opt_.name, cached_bytes_.load(), inodes, blocks, dirty, orphans,
       pending, queued, freeing, reaped_.load(), reap_errors_.load(),
       written_back, durable_seq_.load(), flushed_seq_.load(), wb_items_.load(), wb_ms_.load(),
       unwritten_reads_.load(), tracked);
}

bool Fs::WaitPeriod(const std::atomic<bool> *asked) {
  std::unique_lock<std::mutex> lk(stop_mu_);
  stop_cv_.wait_for(lk, std::chrono::milliseconds(opt_.flush_ms), [&] {
    return stop_.load() || (asked != nullptr && asked->load());
  });
  return !stop_.load();
}

namespace {
/** Write-back rests this many times as long as it took: one of a few seconds
 *  halves what a busy drive writes meanwhile. */
constexpr int kRestPerWork = 60;

/**
 * When write-back may run again. Its syncs flush the drives' caches, which on
 * a busy drive takes long and slows all writes. On an idle drive they are
 * short, and the rest with them. An fsync never waits for this.
 * @param start when the write-back that just ended began
 * @param most_ms the longest rest
 * @return the time the next one may start
 */
std::chrono::steady_clock::time_point RestAfter(
    std::chrono::steady_clock::time_point start, u32 most_ms) {
  const auto now = std::chrono::steady_clock::now();
  return now + std::min<std::chrono::steady_clock::duration>(
                   kRestPerWork * (now - start),
                   std::chrono::milliseconds(most_ms));
}
}  // namespace

void Fs::JournalLoop() {
  auto last_stats = std::chrono::steady_clock::now();
  auto last = last_stats;
  while (WaitPeriod()) {
    ReserveInosAhead();
    const auto start = std::chrono::steady_clock::now();
    bool other = false;
    {
      std::lock_guard<NsMutex> g(mu_);
      other = jbuf_other_;
    }
    // Only sizes of files being written: ten small writes a second between
    // the large ones cost a busy drive a tenth of its throughput.
    if (other || start - last >= std::chrono::milliseconds(opt_.growth_ms)) {
      last = start;
      // No drive is flushed for this: every flush costs a busy drive a tenth
      // of a second's writes. A power loss may take the records, in order (the
      // core brings back a prefix of its log); no fsync covered them.
      std::lock_guard<std::mutex> jg(jmu_);
      (void)FlushJournal(false);
    }
    const auto now = std::chrono::steady_clock::now();
    if (opt_.stats_s > 0 &&
        now - last_stats >= std::chrono::seconds(opt_.stats_s)) {
      last_stats = now;
      LogStats();
    }
  }
}

void Fs::WriteBackLoop() {
  auto last_wb = std::chrono::steady_clock::now();
  auto due = last_wb;
  u64 seen = data_written_.load();
  while (WaitPeriod(&sync_asked_)) {
    const auto now = std::chrono::steady_clock::now();
    const u64 written = data_written_.load();
    const auto since = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - last_wb).count();
    const bool waits =
        WriteBackWaits(written - seen, static_cast<u64>(since), opt_);
    seen = written;
    if (sync_asked_.load() && cached_bytes_.load() <= opt_.cache_bytes) {
      // Asked for each time a quarter of the space was used: with plenty left
      // a new count will do, and a large write is spared a flush.
      std::lock_guard<std::mutex> dg(dmu_);
      if (CountRoom()) sync_asked_ = false;
    }
    if (cached_bytes_.load() > opt_.cache_bytes || sync_asked_.load() ||
        (now >= due && since >= static_cast<std::int64_t>(opt_.writeback_ms) &&
         !waits)) {
      // Space or memory is wanted now: do not leave the end to the next one.
      // With plenty of space left, a new count is all that is wanted, and
      // that takes stored items only: two flushes fewer, and a large write
      // gets here for every quarter of the space it fills.
      const bool finish = cached_bytes_.load() > opt_.cache_bytes ||
                          (sync_asked_.load() && !store_.Roomy());
      sync_asked_ = false;
      last_wb = now;
      std::lock_guard<std::mutex> dg(dmu_);
      // A new count while creates go on: MakeRoom would make them wait.
      if (WriteBack(finish) == 0) (void)store_.CheckRoom(admitted_written_.load());
      due = RestAfter(now, opt_.writeback_rest_ms);
    }
    if (cached_bytes_.load() > opt_.cache_bytes) {
      // Files with unsynced data cannot leave (EvictableLocked): sync them
      // so the budget holds even when nobody calls fsync.
      const u64 ops = data_ops_.load();
      if (ops > data_synced_.load()) (void)SyncAllData(ops, false);
      std::lock_guard<NsMutex> g(mu_);
      EvictLocked();
    }
  }
}

int Fs::Checkpoint() {
  int rc = 0;
  {
    std::lock_guard<std::mutex> dg(dmu_);
    rc = WriteBack(true);
  }
  std::lock_guard<NsMutex> g(mu_);
  EvictLocked();
  return rc;
}

void Fs::Unmount() {
  if (!mounted_) return;
  {
    std::lock_guard<std::mutex> lk(stop_mu_);
    stop_ = true;
  }
  stop_cv_.notify_all();
  if (journal_thread_.joinable()) journal_thread_.join();
  if (writeback_thread_.joinable()) writeback_thread_.join();
  FreeOrphans();  // the kernel holds no reference after unmount
  std::lock_guard<std::mutex> dg(dmu_);
  int rc = WriteBack(true);  // queues every free for the reaper
  {
    std::lock_guard<NsMutex> g(mu_);
    reaper_stop_ = true;  // drains the queue, then exits
  }
  rcv_.notify_all();
  if (reaper_.joinable()) reaper_.join();
  if (rc == 0) rc = WriteBack(true);  // the superblock without them
  if (rc == 0) {
    bool all_clean = false;
    {
      std::lock_guard<NsMutex> g(mu_);
      all_clean = dirty_inodes_.empty() && dirty_blocks_.empty() &&
                  jbuf_.empty();
    }
    // Clean only if nothing is left for recovery to replay (or trim).
    if (all_clean) {
      (void)CommitSuper([](Super *s) { s->clean = 1; });
    }
  }
  mounted_ = false;
  mount_lock_.Release();
}

}  // namespace clio::cte::single_fs
