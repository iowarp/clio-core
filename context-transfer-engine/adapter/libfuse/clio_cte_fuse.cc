/**
 * clio_cte_fuse: mount whichever CLIO filesystem is composed (#1518).
 *
 * A thin FUSE front end over a portable filesystem. The mount names no
 * filesystem: GenericFs connects to the pool named by CLIO_FS_POOL (or its
 * default), asking the runtime for the client library of the chimod that
 * runs that pool, loading it and casting it to clio::cte::fs::Filesystem.
 * Every FUSE operation below is one call on that interface, so hash_fs,
 * single_fs, shm_hashfs, shm_singlefs, or any future filesystem chimod, is
 * mounted by the same code.
 *
 * This front end keeps no policy of its own: no cache, no chunking, no
 * layout. How much the kernel may cache in front of the filesystem
 * (attribute and name timeouts, pages across opens, the writeback cache) is
 * the filesystem's answer to Filesystem::CacheHints(): it knows who else can
 * change its files. CLIO_FUSE_{ATTR,ENTRY,NEGATIVE}_TIMEOUT,
 * CLIO_FUSE_KEEP_PAGES and CLIO_FUSE_WRITEBACK override it. When cached
 * pages are dropped is decided here, on what the filesystem reports of other
 * clients' changes (OpenPaths). A file written
 * through the mount is the same file the POSIX/STDIO/MPI-IO adapters and the
 * HDF5 VFD see.
 *
 * Platforms: Linux (libfuse 3), macOS (macFUSE's libfuse 3, whose getattr,
 * readdir, statfs and xattr callbacks take Darwin types) and Windows (WinFsp's
 * FUSE 3 compatibility layer). The platform differences are confined to the
 * "Platform" section; the operations are written once.
 */

#ifndef FUSE_USE_VERSION
#define FUSE_USE_VERSION 35
#endif

#include <fuse3/fuse.h>

#include <errno.h>
#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <set>
#include <source_location>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "clio_cte/generic_fs/generic_fs.h"
#include "fuse_guard.h"

// ===========================================================================
// Platform
// ===========================================================================
#if defined(_WIN32)
// WinFsp: its FUSE 3 layer declares its own fuse_* spellings of the POSIX
// types and has no sys/stat.h S_IF* or UTIME_* values.
using FuseStat = struct fuse_stat;
using FuseOff = fuse_off_t;
using FuseMode = fuse_mode_t;
using FuseUid = fuse_uid_t;
using FuseGid = fuse_gid_t;
using FuseTimespec = struct fuse_timespec;
using FuseStatvfs = struct fuse_statvfs;
#ifndef S_IFMT
#define S_IFMT 0170000
#endif
#ifndef S_IFDIR
#define S_IFDIR 0040000
#endif
#ifndef S_IFREG
#define S_IFREG 0100000
#endif
#ifndef S_IFLNK
#define S_IFLNK 0120000
#endif
#ifndef UTIME_NOW
#define UTIME_NOW ((1l << 30) - 1l)
#endif
#ifndef UTIME_OMIT
#define UTIME_OMIT ((1l << 30) - 2l)
#endif
#ifndef O_ACCMODE
#define O_ACCMODE (O_RDONLY | O_WRONLY | O_RDWR)
#endif
#else  // POSIX
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/mount.h>  // struct statfs: macFUSE's statfs callback type
#include <sys/param.h>
#endif
using FuseStat = struct stat;
using FuseOff = off_t;
using FuseMode = mode_t;
using FuseUid = uid_t;
using FuseGid = gid_t;
using FuseTimespec = struct timespec;
#ifdef __APPLE__
using FuseStatvfs = struct statfs;
#else
using FuseStatvfs = struct statvfs;
#endif
#endif  // _WIN32

// Linux spells these in <linux/fs.h>; elsewhere the kernel never asks.
#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif
#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1 << 1)
#endif
// "No such attribute": ENODATA on Linux, ENOATTR on Darwin.
#if defined(__APPLE__) && defined(ENOATTR)
#define CLIO_ENOATTR ENOATTR
#elif defined(ENODATA)
#define CLIO_ENOATTR ENODATA
#else
#define CLIO_ENOATTR ENOENT
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <fuse3/fuse_lowlevel.h>
#include <sys/mount.h>
#include <sys/uio.h>
#endif

namespace {

using clio::cte::fs::Filesystem;
using clio::cte::fs::FsStat;
using clio::cte::fs::kFsTimeOmit;

/** The connected filesystem; set once in Init. */
Filesystem *g_fs = nullptr;

/**
 * -errno of the last failed call (the interface returns -1 + errno). An I/O
 * error is also logged with the call it ends: the program sees only EIO.
 * @param where the FUSE operation (the caller)
 */
int Err(const std::source_location where = std::source_location::current()) {
  const int e = errno != 0 ? errno : EIO;
  if (e == EIO) {
    std::fprintf(stderr, "clio_cte_fuse: %s fails with EIO (time %lld)\n",
                 where.function_name(),
                 static_cast<long long>(std::time(nullptr)));
  }
#ifdef __APPLE__
  if (e == ENODATA) return -CLIO_ENOATTR;
#endif
  return -e;
}

/** Whether this mount alone decides when the kernel drops cached pages (see
 *  OpenPaths); set once in Init. */
bool g_own_pages = false;

/** Per-open state kept in fuse_file_info::fh. */
struct Handle {
  int fd = -1;
  bool append = false;
  bool direct = false;  ///< past the page cache, by FsOpenHints
  /** Writes of it under way that hold pages locked in the kernel. */
  std::atomic<int> writes{0};
  /** When the kernel was last told to drop its pages (SteadyMs), 0: never. */
  std::atomic<int64_t> dropped_ms{0};
};

/** @return a clock that never goes back, in ms */
int64_t SteadyMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

/** The kernel's number of the file whose request this thread read last; 0 when
 *  requests are not read through CustomRead. */
thread_local uint64_t t_nodeid = 0;

/** Note on a path's open handles that its pages are being dropped. */
void NoteDropped(const std::string &path);

Handle *H(const fuse_file_info *fi) {
  return reinterpret_cast<Handle *>(static_cast<uintptr_t>(fi->fh));
}

int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

template <typename TsT>
void SetTs(TsT *ts, int64_t ns) {
  ts->tv_sec = static_cast<decltype(ts->tv_sec)>(ns / 1000000000);
  ts->tv_nsec = static_cast<decltype(ts->tv_nsec)>(ns % 1000000000);
}

void ToStat(const FsStat &in, FuseStat *st) {
  std::memset(st, 0, sizeof(*st));
  st->st_dev = static_cast<decltype(st->st_dev)>(in.st_dev);
  st->st_ino = static_cast<decltype(st->st_ino)>(in.st_ino);
  st->st_mode = static_cast<decltype(st->st_mode)>(in.st_mode);
  st->st_nlink = static_cast<decltype(st->st_nlink)>(in.st_nlink);
#if defined(_WIN32)
  // Windows has no POSIX owner: WinFsp maps the calling user to a uid/gid
  // per request and checks access against the owner reported here, so a
  // file the filesystem attributes to any other id is "access denied".
  // Report the caller as the owner.
  struct fuse_context *cx = fuse_get_context();
  st->st_uid = static_cast<decltype(st->st_uid)>(cx ? cx->uid : 0);
  st->st_gid = static_cast<decltype(st->st_gid)>(cx ? cx->gid : 0);
#else
  st->st_uid = static_cast<decltype(st->st_uid)>(in.st_uid);
  st->st_gid = static_cast<decltype(st->st_gid)>(in.st_gid);
#endif
  st->st_size = static_cast<decltype(st->st_size)>(in.st_size);
  st->st_blksize = static_cast<decltype(st->st_blksize)>(in.st_blksize);
  st->st_blocks = static_cast<decltype(st->st_blocks)>(in.st_blocks);
#if defined(__APPLE__)
  SetTs(&st->st_atimespec, in.st_atime_ns);
  SetTs(&st->st_mtimespec, in.st_mtime_ns);
  SetTs(&st->st_ctimespec, in.st_ctime_ns);
#else
  SetTs(&st->st_atim, in.st_atime_ns);
  SetTs(&st->st_mtim, in.st_mtime_ns);
  SetTs(&st->st_ctim, in.st_ctime_ns);
#endif
}

int64_t TsNs(const FuseTimespec &ts) {
  if (ts.tv_nsec == UTIME_OMIT) return kFsTimeOmit;
  if (ts.tv_nsec == UTIME_NOW) return NowNs();
  return static_cast<int64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

/**
 * Drops the kernel's cached pages of paths off the caller's thread, with a
 * bounded wait for a caller that wants one (see DropDirectWritePages).
 */
class PageDropper {
 public:
  /** Queue a drop of `path`'s pages; wait for it at most `ms`
   *  (0: not at all). */
  void DropAndWait(struct fuse *f, std::string path, int ms) {
    WaitFor(Queue(f, std::move(path)), ms);
  }
  /** Queue a drop of `path`'s pages. @return its number, for WaitFor */
  uint64_t Queue(struct fuse *f, std::string path) {
    return Push(Drop{f, std::move(path), 0, 0, 0});
  }
  /**
   * Queue a drop of the pages of a byte range only.
   * @param f the mount
   * @param node the kernel's number of the file (t_nodeid)
   * @param off first byte
   * @param len bytes, above 0
   * @return its number, for WaitFor
   */
  uint64_t QueueRange(struct fuse *f, uint64_t node, int64_t off,
                      int64_t len) {
    return Push(Drop{f, std::string(), node, off, len});
  }
  /** Wait at most `ms` for a queued drop. @return whether it is done */
  bool WaitFor(uint64_t seq, int ms) {
    std::unique_lock<std::mutex> l(mu_);
    return done_cv_.wait_for(l, std::chrono::milliseconds(ms),
                             [&] { return done_ >= seq; });
  }

 private:
  /** Pages to drop: a path's, or a range of a file's (node != 0). */
  struct Drop {
    struct fuse *f;
    std::string path;
    uint64_t node;
    int64_t off, len;
  };
  uint64_t Push(Drop d) {
    std::lock_guard<std::mutex> l(mu_);
    if (!started_) {
      started_ = true;
      std::thread([this] { Loop(); }).detach();
    }
    q_.push_back(std::move(d));
    cv_.notify_all();
    return ++queued_;
  }
  static void Run(const Drop &d) {
#ifdef __linux__  // elsewhere the kernel offers no such call
    if (d.node != 0) {
      fuse_lowlevel_notify_inval_inode(fuse_get_session(d.f), d.node, d.off,
                                       d.len);
      return;
    }
    // Before, for a write that ends while the pages go; after, for one the
    // kernel sent off just before they went.
    NoteDropped(d.path);
    fuse_invalidate_path(d.f, d.path.c_str());
    NoteDropped(d.path);
#else
    (void)d;
#endif
  }
  void Loop() {
    std::unique_lock<std::mutex> l(mu_);
    for (;;) {
      cv_.wait(l, [this] { return !q_.empty(); });
      auto item = std::move(q_.front());
      q_.pop_front();
      l.unlock();
      Run(item);
      l.lock();
      ++done_;
      done_cv_.notify_all();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::deque<Drop> q_;
  uint64_t queued_ = 0, done_ = 0;
  bool started_ = false;
};

/** The process's dropper; never destroyed: its thread outlives main. */
PageDropper *Dropper() {
  static PageDropper *d = new PageDropper();
  return d;
}

/** The dropper of finished writes' ranges (DropAgain). One of its own: a
 *  whole file's drop waits for every page of it that a write holds locked. */
PageDropper *RangeDropper() {
  static PageDropper *d = new PageDropper();
  return d;
}

/**
 * The files open on this mount, and which cached pages of closed ones are
 * still good.
 *
 * The kernel is told to drop a file's pages by nobody but this mount, and
 * only when another client changed the file (DropFile) or a first open finds
 * that one may have (Opened). Left to itself it drops them whenever it sees
 * a new mtime, or at every open, and that can hit a page whose write has not
 * reached this process yet: Linux unlocks such a page before it sends the
 * write. The next reader then brings the old bytes back into the cache, and
 * a store through a shared mapping writes them over the new ones (#1814).
 */
class OpenPaths {
 public:
  /**
   * Note an open, before it is answered, and settle its cached pages.
   * @param f the mount
   * @param h the handle (h->direct is set)
   * @param path the path it was opened by
   * @param hints what the filesystem said of the file
   * @param keep_closed pages may be kept from one open to the next
   * @return whether the kernel must keep the pages it has; false: it must
   *         drop them itself
   */
  bool Opened(struct fuse *f, Handle *h, const char *path,
              const clio::cte::fs::FsOpenHints &hints, bool keep_closed) {
    // One at a time: a second open must not be answered, and its writes not
    // begin, before the first one's drop is done.
    std::lock_guard<std::mutex> turn(open_mu_);
    bool drop = false;
    {
      std::lock_guard<std::mutex> g(mu_);
      Entry e{path, hints.file_id, hints.foreign};
      if (h->direct) {
        closed_.erase(e.path);  // its writes pass the pages by
      } else if (const Entry *open = FindCached(e.path, e.id)) {
        e.foreign = open->foreign;
      } else {
        const auto it = closed_.find(e.path);
        drop = !keep_closed || e.id == 0 || it == closed_.end() ||
               it->second.id != e.id || it->second.foreign != e.foreign;
      }
      paths_[h] = e;
    }
    if (!g_own_pages || h->direct || hints.file_id == 0) return false;
#ifdef __linux__
    // Nobody has the file open here, so no page of it is locked for a
    // request this process has yet to answer.
    if (drop) fuse_invalidate_path(f, path);
#else
    (void)f;
    (void)drop;
#endif
    return true;
  }
  void Remove(Handle *h) {
    std::lock_guard<std::mutex> g(mu_);
    const auto it = paths_.find(h);
    if (it == paths_.end()) return;
    const Entry e = it->second;
    paths_.erase(it);
    if (h->direct || e.id == 0 || FindCached(e.path, e.id) != nullptr) return;
    constexpr size_t kMaxClosed = 1u << 16;
    if (closed_.size() >= kMaxClosed) closed_.clear();
    closed_[e.path] = e;
  }
  /** Note on a path's handles that its pages are being dropped. */
  void NoteDropped(const std::string &path) {
    const int64_t now = SteadyMs();
    std::lock_guard<std::mutex> g(mu_);
    for (const auto &kv : paths_) {
      if (kv.second.path == path) kv.first->dropped_ms.store(now);
    }
  }
  /** Whether a path is open through the page cache. */
  bool IsCached(const std::string &path) {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto &kv : paths_) {
      if (!kv.first->direct && kv.second.path == path) return true;
    }
    return false;
  }
  /**
   * Whether the file of a handle is also open through the page cache.
   * @param h an open handle
   * @param path receives the path to drop its pages by
   */
  bool CachedElsewhere(Handle *h, std::string *path) {
    std::lock_guard<std::mutex> g(mu_);
    const auto me = paths_.find(h);
    if (me == paths_.end()) return false;
    for (const auto &kv : paths_) {
      if (kv.first->direct || kv.second.path != me->second.path) continue;
      *path = me->second.path;
      return true;
    }
    return false;
  }
  /** Follow a rename, of the file itself or of a directory above it (an
   *  unlink of an open file reaches the mount as one). */
  void Renamed(const std::string &from, const std::string &to) {
    std::lock_guard<std::mutex> g(mu_);
    for (auto &kv : paths_) {
      std::string &p = kv.second.path;
      if (Under(p, from)) p = to + p.substr(from.size());
    }
    for (auto it = closed_.begin(); it != closed_.end();) {
      const bool moved = Under(it->first, from) || Under(it->first, to);
      it = moved ? closed_.erase(it) : std::next(it);
    }
  }
  /**
   * Somebody else changed a file: have the kernel drop its cached pages, and
   * wait (bounded) until it did.
   * @param f the mount
   * @param id FsOpenHints::file_id; 0: every file
   */
  void DropFile(struct fuse *f, uint64_t id) {
    std::set<std::string> all;
    {
      std::lock_guard<std::mutex> g(mu_);
      for (const auto &kv : paths_) {
        if (kv.first->direct || (id != 0 && kv.second.id != id)) continue;
        all.insert(kv.second.path);
      }
      for (auto it = closed_.begin(); it != closed_.end();) {
        it = id == 0 || it->second.id == id ? closed_.erase(it)
                                            : std::next(it);
      }
    }
    if (all.empty()) return;
    uint64_t seq = 0;
    for (const std::string &p : all) seq = Dropper()->Queue(f, p);
    // Bounded: the kernel holds a page locked while a write of part of it
    // waits for this process. A write under way here may itself wait for
    // another node to drop its pages, which waits for its own write, which
    // waits for this drop (appends from every node): do not wait then. The
    // drop goes through as soon as the write is answered.
    constexpr int kDropWaitMs = 50;
    for (int ms = 0; ms < kDropWaitMs && !Writing(id); ++ms) {
      if (Dropper()->WaitFor(seq, 1)) return;
    }
  }

 private:
  /** A file's name, and what its cached pages reflect. */
  struct Entry {
    std::string path;
    uint64_t id = 0;       ///< FsOpenHints::file_id
    uint64_t foreign = 0;  ///< FsOpenHints::foreign when its pages were new
  };
  /** Whether a write through the page cache is under way to a file (0: to
   *  any). */
  bool Writing(uint64_t id) {
    std::lock_guard<std::mutex> g(mu_);
    for (const auto &kv : paths_) {
      if ((id == 0 || kv.second.id == id) && kv.first->writes.load() != 0) {
        return true;
      }
    }
    return false;
  }
  /** Whether `p` is `dir` or lies below it. */
  static bool Under(const std::string &p, const std::string &dir) {
    return p.compare(0, dir.size(), dir) == 0 &&
           (p.size() == dir.size() || p[dir.size()] == '/');
  }
  /** An open of file `id` at `path` through the page cache (mu_ held). */
  const Entry *FindCached(const std::string &path, uint64_t id) const {
    if (id == 0) return nullptr;
    for (const auto &kv : paths_) {
      if (!kv.first->direct && kv.second.id == id && kv.second.path == path) {
        return &kv.second;
      }
    }
    return nullptr;
  }
  std::mutex open_mu_;  ///< taken before mu_, by opens only
  std::mutex mu_;       ///< guards the maps
  std::unordered_map<Handle *, Entry> paths_;
  /** By path: files closed since, whose pages the kernel may still hold. */
  std::unordered_map<std::string, Entry> closed_;
};
OpenPaths g_open_paths;

void NoteDropped(const std::string &path) { g_open_paths.NoteDropped(path); }

/** Whether the mount can have the kernel forget what it caches of a path. */
#ifdef __linux__
constexpr bool kCanDropPaths = true;
#else
constexpr bool kCanDropPaths = false;
#endif

/**
 * The names of hard-linked files this mount has shown the kernel. Each name
 * is an inode of its own to the kernel, so a change made through one leaves
 * the attributes and pages it caches under the others; Changed() has it drop
 * those. A name enters when it is reported with a link count above one.
 */
class LinkedNames {
 public:
  /** The number of changes so far, to pass to Seen (see there). */
  uint64_t Epoch() const { return epoch_.load(); }
  /**
   * Note what a stat of a path is about to tell the kernel.
   * @param epoch Epoch() from before the stat
   * @return false if a linked file changed since: stat again, the answer may
   *         be older than a drop that did not know this name yet
   */
  bool Seen(const char *path, const FsStat &st, uint64_t epoch) {
    const bool linked = st.st_nlink > 1 && (st.st_mode & S_IFMT) != S_IFDIR;
    if (!linked && count_.load() == 0) return true;
    std::lock_guard<std::mutex> g(mu_);
    if (!linked) {
      Forget(path);
      return true;
    }
    Put(path, st.st_ino, true);
    return epoch_.load() == epoch;
  }
  /** A file got a second name: know both before either is changed. */
  void Linked(const char *old_name, const char *new_name, uint64_t ino) {
    std::lock_guard<std::mutex> g(mu_);
    Put(old_name, ino, true);
    Put(new_name, ino, false);
  }
  /**
   * A file was changed through `path`: drop what the kernel holds under its
   * other names, and wait (bounded) until it did.
   */
  void Changed(struct fuse *f, const char *path) {
    if (count_.load() == 0) return;
    std::vector<std::string> others;
    {
      std::lock_guard<std::mutex> g(mu_);
      const auto me = ino_of_.find(path);
      if (me == ino_of_.end()) return;
      epoch_.fetch_add(1);
      for (auto &n : names_[me->second]) {
        if (!n.second || n.first == path) continue;
        // An open file is read again without being looked up.
        n.second = g_open_paths.IsCached(n.first);
        others.push_back(n.first);
      }
    }
    constexpr int kDropWaitMs = 50;
    for (size_t i = 0; i < others.size(); ++i) {
      Dropper()->DropAndWait(f, others[i],
                             i + 1 == others.size() ? kDropWaitMs : 0);
    }
  }
  /** A name is being opened: the kernel may cache pages under it. */
  void Opened(const char *path) {
    if (count_.load() == 0) return;
    std::lock_guard<std::mutex> g(mu_);
    const auto it = ino_of_.find(path);
    if (it != ino_of_.end()) names_[it->second][path] = true;
  }
  /** A name is gone (after Changed). */
  void Removed(const char *path) {
    if (count_.load() == 0) return;
    std::lock_guard<std::mutex> g(mu_);
    Forget(path);
  }
  /** Follow a rename of a name or of a directory above names. */
  void Renamed(const std::string &from, const std::string &to) {
    if (count_.load() == 0) return;
    std::lock_guard<std::mutex> g(mu_);
    Forget(to);
    std::vector<std::pair<std::string, uint64_t>> moved;
    for (const auto &kv : ino_of_) {
      const std::string &p = kv.first;
      if (p.compare(0, from.size(), from) == 0 &&
          (p.size() == from.size() || p[from.size()] == '/')) {
        moved.emplace_back(p, kv.second);
      }
    }
    for (const auto &m : moved) {
      Forget(m.first);
      Put(to + m.first.substr(from.size()), m.second, true);
    }
  }

 private:
  /** Enter or update a name (mu_ held). @param cached the kernel holds it */
  void Put(const std::string &path, uint64_t ino, bool cached) {
    const auto it = ino_of_.find(path);
    if (it != ino_of_.end() && it->second != ino) Forget(path);
    ino_of_[path] = ino;
    names_[ino][path] = cached;
    count_.store(ino_of_.size());
  }
  /** Drop a name (mu_ held). */
  void Forget(const std::string &path) {
    const auto it = ino_of_.find(path);
    if (it == ino_of_.end()) return;
    const auto n = names_.find(it->second);
    n->second.erase(path);
    if (n->second.empty()) names_.erase(n);
    ino_of_.erase(it);
    count_.store(ino_of_.size());
  }
  std::mutex mu_;
  std::unordered_map<std::string, uint64_t> ino_of_;
  /** By inode number: its names, and whether the kernel may hold each. */
  std::unordered_map<uint64_t, std::unordered_map<std::string, bool>> names_;
  std::atomic<uint64_t> count_{0}, epoch_{0};
};
LinkedNames g_linked;

/**
 * End an operation that changed the file at `path`.
 * @param rc the filesystem's answer, 0 for done
 * @return the operation's reply
 */
int Changed(const char *path, int rc,
            const std::source_location where =
                std::source_location::current()) {
  if (rc != 0) return Err(where);
  g_linked.Changed(fuse_get_context()->fuse, path);
  return 0;
}

// ---- operations (written once for every platform) ------------------------

/** Whether the kernel writeback cache is on (set once in Init). */
bool g_writeback = false;

/** Whether a file's pages are kept from its close to its next open, while
 *  nobody else changed it (set once in Init). */
bool g_keep_pages = false;

/** Env override of a hint: a number of seconds, or the hint when unset. */
double EnvSeconds(const char *name, double hint) {
  const char *v = std::getenv(name);
  return (v != nullptr && *v != '\0') ? std::atof(v) : hint;
}

/** Env override of a boolean hint: "0" or "1", or the hint when unset. */
bool EnvFlag(const char *name, bool hint) {
  const char *v = std::getenv(name);
  return (v != nullptr && *v != '\0') ? std::strcmp(v, "0") != 0 : hint;
}

#if defined(__linux__) && FUSE_VERSION >= FUSE_MAKE_VERSION(3, 14)
/** The kernel's number for a GETATTR request (<linux/fuse.h>). */
constexpr uint32_t kOpGetattr = 3;

/** Kind of the request this thread read last, which is the one it is
 *  answering; 0 when requests are not read through CustomRead. */
thread_local uint32_t t_opcode = 0;

ssize_t CustomWritev(int fd, struct iovec *iov, int count, void *) {
  return writev(fd, iov, count);
}

/** Read a request and note its kind and file (every request starts with its
 *  length and its kind, 32 bits each, its own number and the file's, 64). */
ssize_t CustomRead(int fd, void *buf, size_t len, void *) {
  const ssize_t n = read(fd, buf, len);
  t_opcode = 0;
  t_nodeid = 0;
  constexpr size_t kNodeAt = 2 * sizeof(uint32_t) + sizeof(uint64_t);
  if (n >= static_cast<ssize_t>(kNodeAt + sizeof(t_nodeid))) {
    const char *p = static_cast<const char *>(buf);
    std::memcpy(&t_opcode, p + sizeof(uint32_t), sizeof(t_opcode));
    std::memcpy(&t_nodeid, p + kNodeAt, sizeof(t_nodeid));
  }
  return n;
}

ssize_t CustomSpliceSend(int fdin, off_t *offin, int fdout, off_t *offout,
                         size_t len, unsigned int flags, void *) {
  return splice(fdin, offin, fdout, offout, len, flags);
}

/**
 * Read a session's requests through CustomRead.
 * @param se the session
 * @param fd its /dev/fuse descriptor
 * @return false when libfuse is older than 3.14
 */
bool UseCustomIo(fuse_session *se, int fd) {
  static const fuse_custom_io io = {CustomWritev, CustomRead, nullptr,
                                    CustomSpliceSend};
  // Resolved at run time: the build headers may be newer than the libfuse
  // the binary runs against.
  using CustomIoFn = int (*)(fuse_session *, const fuse_custom_io *, int);
  static const auto custom_io = reinterpret_cast<CustomIoFn>(
      dlsym(RTLD_DEFAULT, "fuse_session_custom_io"));
  static fuse_session *done = nullptr;
  if (done == se) return true;
  if (custom_io == nullptr || custom_io(se, &io, fd) != 0) return false;
  done = se;
  return true;
}

/** Have the requests of this mount read through CustomRead, so that GetAttr
 *  can tell a GETATTR from a LOOKUP. */
void TrackRequests(fuse_conn_info *conn) {
  fuse_session *se = fuse_get_session(fuse_get_context()->fuse);
  if (UseCustomIo(se, fuse_session_fd(se))) {
    // A spliced request does not pass through CustomRead. Write() takes its
    // data from memory, so nothing is copied more often without it.
    conn->want &= ~FUSE_CAP_SPLICE_READ;
  }
}

/** Whether the request being answered is a GETATTR. */
bool AnsweringGetattr() { return t_opcode == kOpGetattr; }
#else
void TrackRequests(fuse_conn_info *) {}
bool AnsweringGetattr() { return false; }
#endif

/**
 * Stop the kernel from dropping cached pages by itself (see OpenPaths), if it
 * can be told to (Linux 5.2). CLIO_FUSE_AUTO_INVAL=1 leaves it as it was.
 * @param conn the connection being set up
 * @return whether it was done
 */
bool OwnPages(fuse_conn_info *conn) {
#if defined(__linux__) && defined(FUSE_CAP_EXPLICIT_INVAL_DATA)
  if (EnvFlag("CLIO_FUSE_AUTO_INVAL", false) ||
      (conn->capable & FUSE_CAP_EXPLICIT_INVAL_DATA) == 0) {
    return false;
  }
  conn->want &= ~FUSE_CAP_AUTO_INVAL_DATA;
  conn->want |= FUSE_CAP_EXPLICIT_INVAL_DATA;
  return true;
#else
  (void)conn;
  return false;
#endif
}

void *Init(fuse_conn_info *conn, fuse_config *cfg) {
#ifdef __linux__
  clio::cte::fuse_guard::Mounted();
#endif
  TrackRequests(conn);
  // Connect after daemonizing: the runtime client's threads must live in
  // the process that serves the mount. The pool may not exist yet when the
  // mount starts with the runtime (its compose still running): retry for
  // CLIO_FUSE_CONNECT_TIMEOUT seconds. EPROTO: the runtime is another build's,
  // and waiting does not change that.
  const char *tv = std::getenv("CLIO_FUSE_CONNECT_TIMEOUT");
  const int timeout_s = (tv != nullptr && *tv != '\0') ? std::atoi(tv) : 60;
  for (int waited = 0;; ++waited) {
    g_fs = CLIO_GENERIC_FS->Connected();
    if (g_fs != nullptr || errno == EPROTO || waited >= timeout_s) break;
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  if (g_fs == nullptr) {
    std::fprintf(stderr,
                 "clio_cte_fuse: cannot connect to filesystem pool '%s'\n",
                 clio::cte::fs::GenericFs::PoolName().c_str());
    fuse_exit(fuse_get_context()->fuse);
    return nullptr;
  }
  // What the kernel may cache is the filesystem's call: it knows who else
  // changes its files. CLIO_FUSE_* variables override it (benchmarks, or a
  // user who knows the workload).
  struct fuse *const mount = fuse_get_context()->fuse;
  g_fs->MountStarted(
      [mount](uint64_t id) { g_open_paths.DropFile(mount, id); });
  const clio::cte::fs::FsCacheHints h = g_fs->CacheHints();
  cfg->use_ino = 1;
  // Attributes only where a change through one hard link can expire those
  // under the others (LinkedNames).
  cfg->attr_timeout = EnvSeconds("CLIO_FUSE_ATTR_TIMEOUT",
                                 kCanDropPaths ? h.attr_timeout_s : 0.0);
  cfg->entry_timeout =
      EnvSeconds("CLIO_FUSE_ENTRY_TIMEOUT", h.entry_timeout_s);
  cfg->negative_timeout =
      EnvSeconds("CLIO_FUSE_NEGATIVE_TIMEOUT", h.negative_timeout_s);
  cfg->kernel_cache = 0;
  g_keep_pages = EnvFlag("CLIO_FUSE_KEEP_PAGES", h.keep_pages);
  g_own_pages = OwnPages(conn);
  // Without that, pages survive an open while size and mtime are unchanged.
  cfg->auto_cache = g_keep_pages && !g_own_pages ? 1 : 0;
  conn->max_write = 1u << 20;
  conn->max_readahead = 1u << 20;
#ifdef FUSE_CAP_WRITEBACK_CACHE
  if (EnvFlag("CLIO_FUSE_WRITEBACK", h.writeback) &&
      (conn->capable & FUSE_CAP_WRITEBACK_CACHE)) {
    conn->want |= FUSE_CAP_WRITEBACK_CACHE;
    g_writeback = true;
  }
#endif
  std::fprintf(stderr,
               "clio_cte_fuse: pool '%s': attr %.1fs, entry %.1fs, "
               "negative %.1fs, keep pages %s, writeback %s, pages dropped by "
               "%s\n",
               clio::cte::fs::GenericFs::PoolName().c_str(),
               cfg->attr_timeout, cfg->entry_timeout, cfg->negative_timeout,
               g_keep_pages ? "on" : "off", g_writeback ? "on" : "off",
               g_own_pages ? "the mount" : "the kernel");
  return nullptr;
}

void Destroy(void *) {
  if (g_fs != nullptr) g_fs->MountStopped();
}

int GetAttrStat(const char *path, FuseStat *st, fuse_file_info *fi) {
  FsStat s;
  // Again when a hard-linked file changed meanwhile; bounded, as the kernel
  // keeps the answer for a second at most.
  for (int tries = 0; tries < 3; ++tries) {
    const uint64_t epoch = g_linked.Epoch();
    errno = 0;
    const int rc = (fi != nullptr && fi->fh != 0)
                       ? g_fs->StatFdInfo(H(fi)->fd, &s)
                       : g_fs->StatPathInfo(path, &s);
    if (rc != 0) return Err();
    if (path == nullptr || g_linked.Seen(path, s, epoch)) break;
  }
  ToStat(s, st);
  return 0;
}

int Mkdir(const char *path, FuseMode mode) {
  errno = 0;
  return g_fs->MkdirPath(path, static_cast<uint32_t>(mode)) == 0 ? 0 : Err();
}

int Rmdir(const char *path) {
  errno = 0;
  return g_fs->RmdirPath(path) == 0 ? 0 : Err();
}

int Unlink(const char *path) {
  errno = 0;
  const int rc = Changed(path, g_fs->RemovePath(path));
  if (rc == 0) g_linked.Removed(path);
  return rc;
}

int Rename(const char *from, const char *to, unsigned int flags) {
  if (flags & RENAME_EXCHANGE) return -EINVAL;
  if (flags & RENAME_NOREPLACE) {
    FsStat s;
    if (g_fs->StatPathInfo(to, &s) == 0) return -EEXIST;
  }
  errno = 0;
  if (g_fs->RenamePath(from, to) != 0) return Err();
  g_linked.Changed(fuse_get_context()->fuse, from);
  g_linked.Changed(fuse_get_context()->fuse, to);  // the file it replaced
  g_linked.Renamed(from, to);
  g_open_paths.Renamed(from, to);
  return 0;
}

int Symlink(const char *target, const char *path) {
  errno = 0;
  return g_fs->SymlinkPath(target, path) == 0 ? 0 : Err();
}

int Link(const char *target, const char *path) {
  errno = 0;
  if (g_fs->LinkPath(target, path) != 0) return Err();
  FsStat s;
  if (g_fs->StatPathInfo(path, &s) == 0) {
    g_linked.Linked(target, path, s.st_ino);
    g_linked.Changed(fuse_get_context()->fuse, target);
  }
  return 0;
}

int Readlink(const char *path, char *buf, size_t size) {
  if (size == 0) return -EINVAL;
  std::string target;
  errno = 0;
  if (g_fs->ReadlinkPath(path, &target) != 0) return Err();
  const size_t n = std::min(target.size(), size - 1);
  std::memcpy(buf, target.data(), n);
  buf[n] = '\0';
  return 0;
}

int Chmod(const char *path, FuseMode mode, fuse_file_info *fi) {
  (void)fi;
  errno = 0;
  return Changed(path, g_fs->ChmodPath(path, static_cast<uint32_t>(mode)));
}

int Chown(const char *path, FuseUid uid, FuseGid gid, fuse_file_info *fi) {
  (void)fi;
#if defined(_WIN32)
  // WinFsp sets the owner after a create when the caller's token names another
  // one (an elevated user's files belong to Administrators). No owner is kept
  // here: every caller is shown as the owner (ToStat).
  (void)path;
  (void)uid;
  (void)gid;
  return 0;
#else
  // The interface has no chown: allow a no-op to the owner getattr reports
  // (cp -p, tar), refuse a real change.
  FsStat s;
  errno = 0;
  if (g_fs->StatPathInfo(path, &s) != 0) return Err();
  FuseStat st;
  ToStat(s, &st);
  if ((uid != static_cast<FuseUid>(-1) && uid != st.st_uid) ||
      (gid != static_cast<FuseGid>(-1) && gid != st.st_gid)) {
    return -EPERM;
  }
  return 0;
#endif
}

#ifdef __linux__
int Fallocate(const char *path, int mode, FuseOff off, FuseOff len,
              fuse_file_info *fi) {
  if (fi == nullptr || fi->fh == 0) return -EBADF;
  errno = 0;
  return Changed(path, g_fs->FallocateFd(H(fi)->fd, mode, off, len));
}
#endif

int Truncate(const char *path, FuseOff size, fuse_file_info *fi) {
  errno = 0;
  const int rc = (fi != nullptr && fi->fh != 0)
                     ? g_fs->FtruncateFd(H(fi)->fd, size)
                     : g_fs->TruncatePath(path, size);
  return Changed(path, rc);
}

int Utimens(const char *path, const FuseTimespec tv[2], fuse_file_info *fi) {
  (void)fi;
  const int64_t a = tv != nullptr ? TsNs(tv[0]) : NowNs();
  const int64_t m = tv != nullptr ? TsNs(tv[1]) : NowNs();
  errno = 0;
  return Changed(path, g_fs->UtimensPath(path, a, m));
}

int OpenWith(const char *path, int flags, FuseMode mode, fuse_file_info *fi) {
  if (g_writeback) {
    // The kernel now owns the end of file and may read pages back to fill
    // a partial write: appends arrive as writes at its offset, and a
    // write-only open must be readable.
    flags &= ~O_APPEND;
    if ((flags & O_ACCMODE) == O_WRONLY) flags = (flags & ~O_ACCMODE) | O_RDWR;
  }
  errno = 0;
  const int fd = g_fs->OpenFd(path, flags, static_cast<int>(mode));
  if (fd < 0) return Err();
  auto *h = new Handle();
  h->fd = fd;
  h->append = (flags & O_APPEND) != 0;
  fi->fh = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
  const fuse_context *cx = fuse_get_context();
  const int pid = cx != nullptr ? static_cast<int>(cx->pid) : 0;
  const clio::cte::fs::FsOpenHints hints = g_fs->OpenHints(fd, pid);
  h->direct = EnvFlag("CLIO_FUSE_DIRECT_IO", hints.direct_io);
  fi->direct_io = h->direct ? 1 : 0;
  g_linked.Opened(path);
  if (g_open_paths.Opened(cx != nullptr ? cx->fuse : nullptr, h, path, hints,
                          g_keep_pages)) {
    fi->keep_cache = 1;
  }
  return 0;
}

int Open(const char *path, fuse_file_info *fi) {
  const int rc = OpenWith(path, fi->flags, 0, fi);
#ifdef ESTALE
  // The kernel opens only a name it holds a dentry for; the file being gone
  // means another writer removed it while the dentry was cached. ESTALE
  // makes the VFS look the path up again (LOOKUP_REVAL), so open(O_CREAT)
  // creates the file instead of failing with ENOENT (#1323).
  if (rc == -ENOENT) return -ESTALE;
#endif
  return rc;
}

int CreateFile(const char *path, FuseMode mode, fuse_file_info *fi) {
  return OpenWith(path, fi->flags | O_CREAT, mode, fi);
}

/**
 * When pages were last read into the kernel's page cache through this mount.
 * Pages share entries, so one may look read when another was, never the other
 * way round.
 */
class RecentReads {
 public:
  /**
   * Note a read, before its bytes are fetched.
   * @param node the kernel's number of the file (t_nodeid)
   * @param off first byte
   * @param len bytes
   */
  void Note(uint64_t node, int64_t off, int64_t len) {
    const int64_t now = SteadyMs();
    ForPages(node, off, len, [now](std::atomic<int64_t> &at) {
      at.store(now);
      return false;
    });
  }
  /** Whether a page of a range was read at `ms` (SteadyMs) or later. */
  bool Since(uint64_t node, int64_t off, int64_t len, int64_t ms) {
    return ForPages(node, off, len, [ms](std::atomic<int64_t> &at) {
      return at.load() >= ms;
    });
  }

 private:
  static constexpr uint64_t kEntries = 1u << 14;
  static constexpr int kPageBits = 12;
  /** Call fn on each page's entry until it returns true. @return whether it
   *  did */
  template <typename Fn>
  bool ForPages(uint64_t node, int64_t off, int64_t len, Fn fn) {
    if (len <= 0) return false;
    const uint64_t first = static_cast<uint64_t>(off) >> kPageBits;
    const uint64_t last = static_cast<uint64_t>(off + len - 1) >> kPageBits;
    const uint64_t file = node * 0x9E3779B97F4A7C15ull >> 32;
    for (uint64_t p = first; p <= last; ++p) {
      if (fn(at_[(file + p) % kEntries])) return true;
    }
    return false;
  }
  std::atomic<int64_t> at_[kEntries] = {};
};
RecentReads g_recent_reads;

int Read(const char *path, char *buf, size_t size, FuseOff off,
         fuse_file_info *fi) {
  (void)path;
  if (!H(fi)->direct) {
    g_recent_reads.Note(t_nodeid, off, static_cast<int64_t>(size));
  }
  errno = 0;
  const auto n = g_fs->PreadFd(H(fi)->fd, buf, size, off);
  return n < 0 ? Err() : static_cast<int>(n);
}

#if defined(__linux__) && defined(O_DIRECT)

/**
 * After an O_DIRECT write, drop the kernel's pages of the file before the
 * write is acknowledged. The kernel does so itself after a synchronous
 * direct write but not after an asynchronous one (io_submit), so pages a
 * buffered reader brought in meanwhile would keep the old bytes (xfstests
 * generic/451, #1028). Bounded: when the kernel fell back to a buffered
 * write it holds those pages locked until this reply.
 */
void DropDirectWritePages(const char *path, const fuse_file_info *fi) {
  std::string name(path);
  if (H(fi)->direct) {
    // Our own choice, not the program's (FsOpenHints): before Linux 6.6 the
    // kernel leaves the file's pages alone then, and a program that mapped
    // the file would go on seeing the old bytes. Looked up after the write:
    // an open that comes later reads the new ones.
    if (!g_open_paths.CachedElsewhere(H(fi), &name)) return;
  } else if (fi->writepage || (fi->flags & O_DIRECT) == 0) {
    return;
  }
  struct fuse_context *cx = fuse_get_context();
  if (cx == nullptr || cx->fuse == nullptr) return;
  constexpr int kDropWaitMs = 50;
  Dropper()->DropAndWait(cx->fuse, name, kDropWaitMs);
}
#else
void DropDirectWritePages(const char *, const fuse_file_info *) {}
#endif

/**
 * Drop the pages of a finished write once more, before it is acknowledged, if
 * the file's pages were dropped while it was on its way. The kernel unlocks a
 * page before it sends the write, so a reader may have brought the old bytes
 * back since, and nobody would drop them again (#1814). Only the write's own
 * range, or the writes of several programs would keep causing each other's.
 *
 * Without such a read there is nothing to drop, and waiting would only cost
 * time: a page written in part that was not cached stays locked until the
 * answer, so its drop cannot finish before it.
 * @param h the handle, open through the page cache
 * @param start_ms when Write() began (SteadyMs)
 * @param off where the kernel has the write's pages
 * @param n bytes written
 */
void DropAgain(const Handle *h, int64_t start_ms, FuseOff off, int64_t n) {
#ifdef __linux__
  // How long before Write() the kernel may have unlocked the page.
  constexpr int64_t kOnItsWayMs = 100;
  // Bounded, for the same locked page: another page of its entry was read.
  constexpr int kWaitMs = 1;
  const int64_t dropped = h->dropped_ms.load();
  if (dropped == 0 || t_nodeid == 0 || start_ms - dropped > kOnItsWayMs ||
      !g_recent_reads.Since(t_nodeid, off, n, start_ms - kOnItsWayMs)) {
    return;
  }
  PageDropper *dropper = RangeDropper();
  dropper->WaitFor(dropper->QueueRange(fuse_get_context()->fuse, t_nodeid,
                                       off, n),
                   kWaitMs);
#else
  (void)h;
  (void)start_ms;
  (void)off;
  (void)n;
#endif
}

int Write(const char *path, const char *buf, size_t size, FuseOff off,
          fuse_file_info *fi) {
  Handle *h = H(fi);
  errno = 0;
  // O_APPEND: the filesystem places the bytes at its own end of file.
  const int64_t start_ms = h->direct ? 0 : SteadyMs();
  if (!h->direct) h->writes.fetch_add(1);
  const auto n = h->append ? g_fs->WriteFd(h->fd, buf, size)
                           : g_fs->PwriteFd(h->fd, buf, size, off);
  if (!h->direct) {
    if (n > 0) DropAgain(h, start_ms, off, n);
    h->writes.fetch_sub(1);
  }
  if (n < 0) return Err();
  if (n > 0) {
    DropDirectWritePages(path, fi);
    g_linked.Changed(fuse_get_context()->fuse, path);
  }
  return static_cast<int>(n);
}

int Flush(const char *path, fuse_file_info *fi) {
  (void)path;
  // close(2): what this open wrote becomes visible to the next open
  // anywhere (close-to-open), and a write error is reported here.
  errno = 0;
  return g_fs->FlushFd(H(fi)->fd) == 0 ? 0 : Err();
}

int Fsync(const char *path, int datasync, fuse_file_info *fi) {
  (void)path;
  (void)datasync;
  errno = 0;
  return g_fs->SyncFd(H(fi)->fd) == 0 ? 0 : Err();
}

int Release(const char *path, fuse_file_info *fi) {
  (void)path;
  Handle *h = H(fi);
  g_fs->CloseFd(h->fd);
  g_open_paths.Remove(h);
  delete h;
  fi->fh = 0;
  return 0;
}

int SetXattr(const char *path, const char *name, const char *value,
             size_t size, int flags) {
  errno = 0;
  return Changed(path, g_fs->SetxattrPath(path, name,
                                          std::string(value, size), flags));
}

int GetXattr(const char *path, const char *name, char *value, size_t size) {
  std::string v;
  errno = 0;
  if (g_fs->GetxattrPath(path, name, &v) != 0) return Err();
  if (size == 0) return static_cast<int>(v.size());
  if (v.size() > size) return -ERANGE;
  std::memcpy(value, v.data(), v.size());
  return static_cast<int>(v.size());
}

int ListXattr(const char *path, char *list, size_t size) {
  std::vector<std::string> names;
  errno = 0;
  if (g_fs->ListxattrPath(path, &names) != 0) return Err();
  size_t total = 0;
  for (const auto &n : names) total += n.size() + 1;
  if (size == 0) return static_cast<int>(total);
  if (total > size) return -ERANGE;
  char *p = list;
  for (const auto &n : names) {
    std::memcpy(p, n.c_str(), n.size() + 1);
    p += n.size() + 1;
  }
  return static_cast<int>(total);
}

int RemoveXattr(const char *path, const char *name) {
  errno = 0;
  return Changed(path, g_fs->RemovexattrPath(path, name));
}

int Statfs(const char *path, FuseStatvfs *sv) {
  (void)path;
  constexpr uint64_t kBlock = 4096;
  clio::cte::fs::FsSpace space;
  errno = 0;
  if (g_fs->SpaceInfo(&space) != 0) return Err();
  std::memset(sv, 0, sizeof(*sv));
  sv->f_bsize = kBlock;
  sv->f_blocks = space.total_bytes / kBlock;
  sv->f_bfree = space.free_bytes / kBlock;
  sv->f_bavail = space.free_bytes / kBlock;
  sv->f_files = 1ull << 32;
  sv->f_ffree = 1ull << 32;
#ifdef __APPLE__
  sv->f_iosize = 1 << 20;  // Darwin's statfs: no f_frsize / f_namemax
#else
  sv->f_frsize = kBlock;
  sv->f_namemax = 255;
#endif
  return 0;
}

/**
 * A directory's entries, "." and ".." first; emit(name, ino, type) each,
 * with the inode number a stat of the entry reports (0 when unknown).
 */
template <typename EmitFn>
int ListDir(const char *path, EmitFn emit) {
  std::vector<clio::cte::fs::FsDirEntry> ents;
  errno = 0;
  if (g_fs->ReaddirPlusPath(path, &ents) != 0) return Err();
  clio::cte::fs::FsStat self;
  const uint64_t self_ino =
      g_fs->StatPathInfo(path, &self) == 0 ? self.st_ino : 0;
  if (emit(".", self_ino, clio::cte::fs::kFsModeDir) != 0 ||
      emit("..", 0, clio::cte::fs::kFsModeDir) != 0) {
    return 0;
  }
  for (const auto &e : ents) {
    if (emit(e.name.c_str(), e.ino, e.mode) != 0) break;
  }
  return 0;
}

// ---- callback shapes that differ by platform ------------------------------
#ifdef __APPLE__
// macFUSE: getattr and readdir carry a fuse_darwin_attr, and the xattr
// callbacks a resource-fork position (only 0 is meaningful here).
void ToDarwinAttr(const FuseStat &st, struct fuse_darwin_attr *a) {
  std::memset(a, 0, sizeof(*a));
  a->ino = st.st_ino;
  a->mode = st.st_mode;
  a->nlink = st.st_nlink;
  a->uid = st.st_uid;
  a->gid = st.st_gid;
  a->size = st.st_size;
  a->blocks = st.st_blocks;
  a->blksize = st.st_blksize;
  a->atimespec = st.st_atimespec;
  a->mtimespec = st.st_mtimespec;
  a->ctimespec = st.st_ctimespec;
}

int GetAttr(const char *path, struct fuse_darwin_attr *attr,
            fuse_file_info *fi) {
  FuseStat st;
  const int rc = GetAttrStat(path, &st, fi);
  if (rc == 0) ToDarwinAttr(st, attr);
  return rc;
}

int ReadDir(const char *path, void *buf, fuse_darwin_fill_dir_t filler,
            FuseOff off, fuse_file_info *fi, fuse_readdir_flags flags) {
  (void)off;
  (void)fi;
  (void)flags;
  return ListDir(path, [&](const char *n, uint64_t ino, uint32_t type) {
    struct fuse_darwin_attr a;
    std::memset(&a, 0, sizeof(a));
    a.ino = ino;
    a.mode = type;
    return filler(buf, n, ino != 0 ? &a : nullptr, 0,
                  static_cast<fuse_fill_dir_flags>(0));
  });
}

int SetXattrDarwin(const char *path, const char *name, const char *value,
                   size_t size, int flags, uint32_t position) {
  if (position != 0) return -EINVAL;
  return SetXattr(path, name, value, size, flags);
}

int GetXattrDarwin(const char *path, const char *name, char *value,
                   size_t size, uint32_t position) {
  if (position != 0) return -EINVAL;
  return GetXattr(path, name, value, size);
}
#else
int GetAttr(const char *path, FuseStat *st, fuse_file_info *fi) {
  const int rc = GetAttrStat(path, st, fi);
#ifdef ESTALE
  // libfuse calls this for LOOKUP and for GETATTR. The kernel sends GETATTR
  // only for a name it has just found: the file being gone means another
  // node removed it in between. As in Open, ESTALE has the VFS look the path
  // up again, so open(O_CREAT) creates the file (#1811) and stat() still
  // reports ENOENT.
  if (rc == -ENOENT && AnsweringGetattr()) return -ESTALE;
#endif
  return rc;
}

int ReadDir(const char *path, void *buf, fuse_fill_dir_t filler, FuseOff off,
            fuse_file_info *fi, fuse_readdir_flags flags) {
  (void)off;
  (void)fi;
  (void)flags;
  return ListDir(path, [&](const char *n, uint64_t ino, uint32_t type) {
    FuseStat st;
    std::memset(&st, 0, sizeof(st));
    st.st_ino = static_cast<decltype(st.st_ino)>(ino);
    st.st_mode = static_cast<decltype(st.st_mode)>(type);
    return filler(buf, n, ino != 0 ? &st : nullptr, 0,
                  static_cast<fuse_fill_dir_flags>(0));
  });
}
#endif

fuse_operations MakeOps() {
  fuse_operations ops;
  std::memset(&ops, 0, sizeof(ops));
  ops.init = Init;
  ops.destroy = Destroy;
  ops.getattr = GetAttr;
  ops.readdir = ReadDir;
  ops.mkdir = Mkdir;
  ops.rmdir = Rmdir;
  ops.unlink = Unlink;
  ops.rename = Rename;
  ops.symlink = Symlink;
  ops.readlink = Readlink;
  ops.link = Link;
#ifdef __linux__
  ops.fallocate = Fallocate;
#endif
  ops.chmod = Chmod;
  ops.chown = Chown;
  ops.truncate = Truncate;
  ops.utimens = Utimens;
  ops.open = Open;
  ops.create = CreateFile;
  ops.read = Read;
  ops.write = Write;
  ops.flush = Flush;
  ops.fsync = Fsync;
  ops.release = Release;
  ops.statfs = Statfs;
#ifdef __APPLE__
  ops.setxattr = SetXattrDarwin;
  ops.getxattr = GetXattrDarwin;
#else
  ops.setxattr = SetXattr;
  ops.getxattr = GetXattr;
#endif
  ops.listxattr = ListXattr;
  ops.removexattr = RemoveXattr;
  return ops;
}

// ---- mounting ---------------------------------------------------------------

/** FUSE worker threads when CLIO_FUSE_MAX_THREADS is unset. */
constexpr unsigned kDefaultMaxThreads = 64;

/**
 * argv for fuse_main plus the mount options every platform takes:
 * default_permissions (the kernel checks mode bits; CLIO_FUSE_PERMISSIONS=0
 * turns it off) and, on libfuse >= 3.12, the worker cap (libfuse's default
 * of 10 serializes many-rank jobs; CLIO_FUSE_MAX_THREADS overrides 64).
 */
std::vector<std::string> MountArgs(int argc, char *argv[]) {
  std::vector<std::string> args(argv, argv + argc);
  const char *perm = std::getenv("CLIO_FUSE_PERMISSIONS");
  if (perm == nullptr || std::strcmp(perm, "0") != 0) {
    args.emplace_back("-odefault_permissions");
  }
#if !defined(_WIN32) && !defined(__APPLE__) && \
    FUSE_VERSION >= FUSE_MAKE_VERSION(3, 12)
  const char *mt = std::getenv("CLIO_FUSE_MAX_THREADS");
  const unsigned n = (mt != nullptr && *mt != '\0')
                         ? static_cast<unsigned>(std::atoi(mt))
                         : kDefaultMaxThreads;
  if (n > 0) args.emplace_back("-omax_threads=" + std::to_string(n));
#endif
  return args;
}

#if defined(__linux__) && FUSE_VERSION >= FUSE_MAKE_VERSION(3, 14)

/**
 * Apptainer --fusemount hands the binary an opened /dev/fuse as its last
 * argument ("/dev/fd/N") and mounts nothing itself: bind the fd at
 * CLIO_CTE_FUSE_MOUNTPOINT and drive the protocol on it.
 */
int MainOnFd(int argc, char *argv[], int fd, const fuse_operations *ops) {
  const char *mnt = std::getenv("CLIO_CTE_FUSE_MOUNTPOINT");
  if (mnt == nullptr) {
    std::fprintf(stderr,
                 "clio_cte_fuse: got fd %d but CLIO_CTE_FUSE_MOUNTPOINT is "
                 "not set\n", fd);
    return 1;
  }
  char opts[256];
  std::snprintf(opts, sizeof(opts),
                "fd=%d,rootmode=040000,user_id=%u,group_id=%u", fd,
                static_cast<unsigned>(getuid()),
                static_cast<unsigned>(getgid()));
  if (mount("nodev", mnt, "fuse", MS_NODEV | MS_NOSUID, opts) != 0) {
    std::fprintf(stderr, "clio_cte_fuse: mount(%s) failed: %s\n", mnt,
                 std::strerror(errno));
    return 1;
  }
  fuse_args args = FUSE_ARGS_INIT(argc, argv);
  fuse *f = fuse_new(&args, ops, sizeof(*ops), nullptr);
  if (f == nullptr) {
    fuse_opt_free_args(&args);
    return 1;
  }
  using LoopMtFn = int (*)(struct fuse *, struct fuse_loop_config *);
  auto loop_mt =
      reinterpret_cast<LoopMtFn>(dlsym(RTLD_DEFAULT, "fuse_loop_mt"));
  int rc = 1;
  if (!UseCustomIo(fuse_get_session(f), fd)) {
    std::fprintf(stderr,
                 "clio_cte_fuse: fuse_session_custom_io unavailable (needs "
                 "libfuse 3.14+)\n");
  } else if (loop_mt != nullptr) {
    fuse_loop_config cfg = {};
    cfg.clone_fd = 0;
    cfg.max_idle_threads = 32;
    rc = loop_mt(f, &cfg);
  } else {
    rc = fuse_loop(f);
  }
  fuse_destroy(f);
  fuse_opt_free_args(&args);
  return rc;
}
#endif

}  // namespace

int main(int argc, char *argv[]) {
  static const fuse_operations ops = MakeOps();
#if defined(__linux__) && FUSE_VERSION >= FUSE_MAKE_VERSION(3, 14)
  if (argc >= 2 && std::strncmp(argv[argc - 1], "/dev/fd/", 8) == 0) {
    const int fd = std::atoi(argv[argc - 1] + 8);
    if (fd >= 0) {
      const char *mnt = std::getenv("CLIO_CTE_FUSE_MOUNTPOINT");
      clio::cte::fuse_guard::Start(argc, argv, mnt != nullptr ? mnt : "");
      return MainOnFd(argc - 1, argv, fd, &ops);
    }
  }
#endif
#ifdef __linux__
  clio::cte::fuse_guard::Start(
      argc, argv, clio::cte::fuse_guard::MountPointOf(argc, argv));
#endif
  std::vector<std::string> args = MountArgs(argc, argv);
  std::vector<char *> cargv;
  for (auto &a : args) cargv.push_back(a.data());
  cargv.push_back(nullptr);
  return fuse_main(static_cast<int>(args.size()), cargv.data(), &ops, nullptr);
}
