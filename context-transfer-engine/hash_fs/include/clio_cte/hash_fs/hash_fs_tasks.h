/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 *
 * Task definitions for the filesystem chimod — the on-the-wire contract for
 * every filesystem operation the interceptors delegate to.
 *
 * Serialization convention (mirrors the CTE core tasks, which is what the
 * runtime archives actually dispatch to): SerializeIn carries IN/INOUT fields
 * (plus any bulk-in payload) and MUST call Task::SerializeIn(ar) first;
 * SerializeOut carries OUT/INOUT fields (plus any bulk-out payload) and MUST
 * call Task::SerializeOut(ar) first. The archive operators only ever call
 * SerializeIn/SerializeOut — naming them anything else silently falls back to
 * the base Task serializer and OUT fields never travel back to the client.
 *
 * Handle model: a file handle is an opaque u64 the runtime assigns at Open;
 * it indexes a server-side table of {CTE tag, logical size}. Paths are mapped
 * to CTE tags exactly like the libfuse adapter; offsets map to 1 MiB
 * page-blobs ("0","1",...). The logical size kept per file makes getattr
 * exact and lets truncate/append work (CTE blobs alone can't express them).
 */
#ifndef CLIO_CTE_HASH_FS_FILESYSTEM_TASKS_H_
#define CLIO_CTE_HASH_FS_FILESYSTEM_TASKS_H_

#include <cstdlib>
#include <cstring>
#include <string>
#include <clio_ctp/util/msan.h>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/task.h>
#include <clio_runtime/admin/admin_tasks.h>
#include <clio_ctp/util/config_parse.h>
#include <clio_cte/core/core_tasks.h>
#include <clio_cte/hash_fs/autogen/hash_fs_methods.h>

namespace clio::cte::hash_fs {

/** Monitor reuses the admin task type (same as core/compressor chimods). */
using MonitorTask = clio::run::admin::MonitorTask;

/** 1 MiB page size, matching the libfuse adapter's blob paging. */
GLOBAL_CROSS_CONST clio::run::u64 kFsPageSize = 1024 * 1024;

/**
 * Page-blob name for a byte offset (stringified page index).
 *
 * Lives in the shared header, not in the runtime's .cc, because since issue
 * #817 a CLIENT resolves page blobs itself on the fast path. Two copies of
 * this rule would let the reader and the writer disagree about which blob a
 * byte range lives in.
 */
inline std::string PageName(clio::run::u64 off) {
  return std::to_string(off / kFsPageSize);
}

/**
 * Text form of a page-score rule, as the Monitor query "data_score" returns
 * it: "<bit pattern of data_score as a decimal u32> <head pages>". The bit
 * pattern keeps the float exact and independent of the process locale.
 * @param policy rule to encode
 * @return the encoded rule (inverse of DecodePageScore)
 */
inline std::string EncodePageScore(
    const clio::cte::core::PageScorePolicy &policy) {
  clio::run::u32 bits = 0;
  std::memcpy(&bits, &policy.data_score_, sizeof(bits));
  return std::to_string(bits) + " " + std::to_string(policy.head_pages_);
}

/**
 * Parse EncodePageScore's text form.
 * @param text encoded rule
 * @param out receives the rule on success (untouched otherwise)
 * @return true when both fields were present
 */
inline bool DecodePageScore(const std::string &text,
                            clio::cte::core::PageScorePolicy *out) {
  const size_t sp = text.find(' ');
  if (sp == std::string::npos || sp == 0 || sp + 1 >= text.size()) {
    return false;
  }
  const clio::run::u32 bits =
      static_cast<clio::run::u32>(std::strtoul(text.c_str(), nullptr, 10));
  std::memcpy(&out->data_score_, &bits, sizeof(bits));
  out->head_pages_ = static_cast<clio::run::u32>(
      std::strtoul(text.c_str() + sp + 1, nullptr, 10));
  return true;
}

/**
 * Default NAME of the filesystem pool. clio-fs assumes no pool id: clients
 * find the composed filesystem pool by name (CLIO_HFS_POOL overrides it),
 * and the filesystem learns every other pool it uses from its config.
 */
static constexpr const char *kCfsPoolName = "clio_cte_hash_fs";

/**
 * Container creation params. next_pool_id_ is the CTE core pool this
 * filesystem sits over (where its tags/blobs actually live).
 */
struct FilesystemConfig {
  static constexpr const char* chimod_lib_name = "clio_cte_hash_fs";

  clio::run::PoolId next_pool_id_;  ///< data chain pool (required)
  /**
   * Pool the directory-block blobs (the namespace) are stored through (YAML
   * `meta_pool_id`). Unset: next_pool_id_. Point it below the caches -- at
   * the persistent core, or the replication chimod over it -- so every
   * directory commit is one durable put that no cache layer copies first.
   */
  clio::run::PoolId meta_pool_id_;
  /**
   * Node-local file persisting this container's slice of the namespace
   * (its inode-table blocks and the inodes it is home for). Empty =
   * the namespace is volatile (lost on restart). "~" and $VARS expand; the
   * container id is appended so co-located containers never share a file.
   */
  std::string metadata_log_path_;
  /**
   * Stream pool that owns every file's logical size and merges deferred
   * appends (clio::cte::stream). Unset: the filesystem creates its own,
   * named "<filesystem pool name>_stream", at the id one minor above its own
   * pool id, over next_pool_id_ and logging next to metadata_log_path_.
   */
  clio::run::PoolId stream_pool_id_;
  /**
   * Entries a directory block holds before it splits in two (YAML
   * `dir_split_entries`). Small directories stay one block on one node; a
   * large one spreads over the cluster in blocks of about this many entries.
   */
  clio::run::u32 dir_split_entries_;
  /**
   * Bytes of delta frames a directory block's CTE blob may hold past its
   * image frame before the next commit rewrites it whole (YAML
   * `dir_log_compact_bytes`, a size, default 256KB; 0 rewrites the whole
   * block on every commit, the earlier behaviour).
   */
  clio::run::u64 dir_log_compact_bytes_;
  /**
   * Compare names case-insensitively, as NTFS does (YAML `case_insensitive`,
   * default false). Names keep the spelling they were created with. Fixed
   * when the volume is created: a volume opened with the other setting is
   * refused.
   */
  bool case_insensitive_;
  /**
   * Placement score file DATA pages are written with (YAML `data_score`,
   * default -1 = off: every page is put with the core's default score, as
   * metadata is). A value in (0, 1] steers bulk file data to the tier of
   * that score, leaving the highest-scored tier to directory blocks and to
   * the first `data_score_head_pages` pages of each file. Any other value
   * is treated as off.
   */
  float data_score_;
  /**
   * Leading 1 MiB pages of every file that keep the default score when
   * `data_score` is set (YAML `data_score_head_pages`, default 1; 0 = every
   * page uses `data_score`). Ignored while `data_score` is off.
   */
  clio::run::u32 data_score_head_pages_;
  /**
   * How many 1 MiB pages to load ahead of many small reads that move through
   * one file together (YAML `read_ahead_pages`). The pages' owners load them
   * into the cache below (the shm write-through cache, or the volatile core
   * of a write-back or write-through cache), so this does nothing useful
   * without one. 0 is off; -1 (the default) is 32.
   */
  int read_ahead_pages_;

  FilesystemConfig()
      : next_pool_id_(clio::run::PoolId::GetNull()),
        meta_pool_id_(clio::run::PoolId::GetNull()),
        stream_pool_id_(clio::run::PoolId::GetNull()),
        dir_split_entries_(1024),
        dir_log_compact_bytes_(256ull << 10),
        case_insensitive_(false),
        data_score_(-1.0f),
        data_score_head_pages_(1),
        read_ahead_pages_(-1) {}
  FilesystemConfig(const clio::run::PoolId &pool_id, const FilesystemConfig &other)
      : next_pool_id_(other.next_pool_id_),
        meta_pool_id_(other.meta_pool_id_),
        metadata_log_path_(other.metadata_log_path_),
        stream_pool_id_(other.stream_pool_id_),
        dir_split_entries_(other.dir_split_entries_),
        dir_log_compact_bytes_(other.dir_log_compact_bytes_),
        case_insensitive_(other.case_insensitive_),
        data_score_(other.data_score_),
        data_score_head_pages_(other.data_score_head_pages_),
        read_ahead_pages_(other.read_ahead_pages_) {
    (void)pool_id;
  }

  template <class Archive>
  void serialize(Archive &ar) {
    ar(next_pool_id_, metadata_log_path_, stream_pool_id_, dir_split_entries_,
       case_insensitive_, dir_log_compact_bytes_, data_score_,
       data_score_head_pages_, meta_pool_id_, read_ahead_pages_);
  }

  /**
   * The page-score rule these settings describe.
   * @return policy whose ScoreOf(page index) is the score to put a page with
   */
  clio::cte::core::PageScorePolicy PageScore() const {
    clio::cte::core::PageScorePolicy policy;
    policy.data_score_ = data_score_;
    policy.head_pages_ = data_score_head_pages_;
    return policy;
  }

  void LoadConfig(const clio::run::PoolConfig &pool_config) {
    if (pool_config.config_.empty()) {
      return;
    }
    try {
      YAML::Node node = YAML::Load(pool_config.config_);
      // yaml-cpp is a prebuilt .so: the scalars its scanner just
      // produced carry no MSan shadow, so every key lookup and
      // .as<>() below reads memory it has no record of. One walk
      // here covers the whole tree.
      ctp::MsanUnpoisonYaml(node);
      if (node["next_pool_id"]) {
        next_pool_id_ = clio::run::PoolId::FromString(
            node["next_pool_id"].as<std::string>());
      }
      if (node["meta_pool_id"]) {
        meta_pool_id_ = clio::run::PoolId::FromString(
            node["meta_pool_id"].as<std::string>());
      }
      if (node["metadata_log_path"]) {
        metadata_log_path_ = node["metadata_log_path"].as<std::string>();
      }
      if (node["stream_pool_id"]) {
        stream_pool_id_ = clio::run::PoolId::FromString(
            node["stream_pool_id"].as<std::string>());
      }
      if (node["dir_split_entries"]) {
        dir_split_entries_ = node["dir_split_entries"].as<clio::run::u32>();
      }
      if (node["dir_log_compact_bytes"]) {
        dir_log_compact_bytes_ = ctp::ConfigParse::ParseSize(
            node["dir_log_compact_bytes"].as<std::string>());
      }
      if (node["case_insensitive"]) {
        case_insensitive_ = node["case_insensitive"].as<bool>();
      }
      if (node["data_score"]) {
        data_score_ = node["data_score"].as<float>();
      }
      if (node["data_score_head_pages"]) {
        data_score_head_pages_ =
            node["data_score_head_pages"].as<clio::run::u32>();
      }
      if (node["read_ahead_pages"]) {
        read_ahead_pages_ = node["read_ahead_pages"].as<int>();
      }
    } catch (...) {
      // best-effort
    }
  }
};

using CreateTask = clio::run::admin::GetOrCreatePoolTask<FilesystemConfig>;

/** DestroyTask — teardown (mirrors compressor). */
struct DestroyTask : public clio::run::Task {
  DestroyTask() : clio::run::Task() {}
  explicit DestroyTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kDestroy) {}
  void Copy(const ctp::ipc::FullPtr<DestroyTask>& other) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(other.template Cast<clio::run::Task>()); (void)other; }
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/** Open: resolve/create a file's tag; returns a handle + current size. */
struct OpenTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  IN clio::run::u32 flags_;
  IN clio::run::u32 mode_;
  OUT clio::run::u64 handle_;
  OUT clio::run::u64 size_;
  OUT clio::run::u32 created_;  // 1 if the file was newly created
  // Packed TagId (major<<32|minor) of the file's tag, so adapters can drive
  // page-blob I/O (sieve writes, RYW reads) through the CTE client directly.
  OUT clio::run::u64 tag_packed_;
  // The file's attributes as its inode's home held them when it opened the
  // file (after an O_TRUNC truncation), i.e. what a Getattr at that instant
  // reports: has_attr_ = 1 and the fields below are GetattrTask's of the
  // same names (attr_mode_ is its mode_; the size is size_). Only for a
  // regular file. A caller can answer the stat that follows a create from
  // them instead of asking again.
  OUT clio::run::u32 has_attr_;
  OUT clio::run::u64 ino_;
  OUT clio::run::u64 ctime_;
  OUT clio::run::u64 mtime_;
  OUT clio::run::u64 atime_;
  OUT clio::run::u32 uid_;
  OUT clio::run::u32 gid_;
  OUT clio::run::u32 attr_mode_;
  OUT clio::run::u32 nlink_;
  // A write open: 1 when another node already holds the file open for
  // writing (its home counts write handles per node); the caller may switch
  // this open to direct I/O, so concurrent writers on several nodes avoid
  // the buffered path's per-page request split. A read-only open: 1 when
  // the file's last write session had writers on several nodes at once (a
  // shared-file output); the caller may read it direct.
  OUT clio::run::u32 multi_writer_;
  // A create made for a daemon holding leases (fs_lease.h): its id. The
  // container grants it the name's, the file's and the parent's leases after
  // the change, and grants_ carries them (EncodeLeaseGrants). 0: none.
  IN clio::run::u64 lease_daemon_;
  IN clio::run::u32 lease_ms_;            ///< lease length asked for
  OUT clio::run::priv::string grants_;    ///< EncodeLeaseGrants; empty: none
  /** The daemon of a mount, which gets a kLeasePages on the file; 0: none. */
  IN clio::run::u64 watch_daemon_;
  /** DataMark::ForeignTo the caller, with the attributes (has_attr_). */
  OUT clio::run::u64 foreign_;

  OpenTask()
      : clio::run::Task(), path_(CTP_MALLOC), flags_(0), mode_(0644),
        handle_(0), size_(0), created_(0), tag_packed_(0), has_attr_(0),
        ino_(0), ctime_(0), mtime_(0), atime_(0), uid_(0xFFFFFFFFu),
        gid_(0xFFFFFFFFu), attr_mode_(0xFFFFFFFFu), nlink_(1),
        multi_writer_(0), lease_daemon_(0), lease_ms_(0),
        grants_(CTP_MALLOC), watch_daemon_(0), foreign_(0) {}
  explicit OpenTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query, const std::string &path,
                    clio::run::u32 flags, clio::run::u32 mode)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kOpen),
        path_(CTP_MALLOC, path), flags_(flags), mode_(mode), handle_(0),
        size_(0), created_(0), tag_packed_(0), has_attr_(0), ino_(0),
        ctime_(0), mtime_(0), atime_(0), uid_(0xFFFFFFFFu),
        gid_(0xFFFFFFFFu), attr_mode_(0xFFFFFFFFu), nlink_(1),
        multi_writer_(0), lease_daemon_(0), lease_ms_(0),
        grants_(CTP_MALLOC), watch_daemon_(0), foreign_(0) {}
  void Copy(const ctp::ipc::FullPtr<OpenTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; flags_ = o->flags_; mode_ = o->mode_;
    handle_ = o->handle_; size_ = o->size_; created_ = o->created_;
    tag_packed_ = o->tag_packed_;
    has_attr_ = o->has_attr_; ino_ = o->ino_; ctime_ = o->ctime_;
    mtime_ = o->mtime_; atime_ = o->atime_; uid_ = o->uid_; gid_ = o->gid_;
    attr_mode_ = o->attr_mode_; nlink_ = o->nlink_;
    multi_writer_ = o->multi_writer_;
    lease_daemon_ = o->lease_daemon_; lease_ms_ = o->lease_ms_;
    grants_ = o->grants_;
    watch_daemon_ = o->watch_daemon_; foreign_ = o->foreign_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, flags_, mode_, lease_daemon_, lease_ms_,
                             watch_daemon_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(handle_, size_, created_, tag_packed_, has_attr_, ino_, ctime_, mtime_,
       atime_, uid_, gid_, attr_mode_, nlink_, multi_writer_, grants_,
       foreign_);
  }
};

/** Close: release a handle (drains pending writes server-side). */
struct CloseTask : public clio::run::Task {
  IN clio::run::u64 handle_;
  // Advance the file's logical size to at least this before releasing the
  // handle (0 = no advance). Carried on CLOSE — not a path-keyed truncate —
  // because it must survive a rename racing a detached close: the handle's
  // server-side FileInfo tracks the file identity across renames.
  IN clio::run::u64 advance_size_;
  CloseTask() : clio::run::Task(), handle_(0), advance_size_(0) {}
  explicit CloseTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query, clio::run::u64 handle,
                     clio::run::u64 advance_size = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kClose),
        handle_(handle), advance_size_(advance_size) {}
  void Copy(const ctp::ipc::FullPtr<CloseTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    handle_ = o->handle_; advance_size_ = o->advance_size_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(handle_, advance_size_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * MultiCreate (batched, sieve-flushed file creation): create N files in ONE
 * task. Each entry carries the path, the client-MINTED packed TagId (top-bit
 * minor partition; the tag chain adopts it via preferred_id), and the create
 * mode. create(2) itself returns without any task — the adapter's flusher
 * ships these every tick, exactly like the write sieve ships pages.
 */
struct MultiCreateEnt {
  std::string path_;
  clio::run::u64 tag_packed_ = 0;
  clio::run::u32 mode_ = 0644;
  /** Wall time (ns) the client created the file, its initial times; 0 = when
   *  the batch lands. The batch lands after the client already reported
   *  this time (and the file's writes) to stat callers. */
  clio::run::u64 ctime_ns_ = 0;
};

inline std::string EncodeMultiCreate(const std::vector<MultiCreateEnt> &ents) {
  std::string out;
  auto put32 = [&](clio::run::u32 v) {
    out.append(reinterpret_cast<const char *>(&v), sizeof(v));
  };
  auto put64 = [&](clio::run::u64 v) {
    out.append(reinterpret_cast<const char *>(&v), sizeof(v));
  };
  put32(static_cast<clio::run::u32>(ents.size()));
  for (const auto &e : ents) {
    put32(static_cast<clio::run::u32>(e.path_.size()));
    out.append(e.path_);
    put64(e.tag_packed_);
    put32(e.mode_);
    put64(e.ctime_ns_);
  }
  return out;
}

inline bool DecodeMultiCreate(const char *data, size_t len,
                              std::vector<MultiCreateEnt> *out) {
  size_t off = 0;
  auto get32 = [&](clio::run::u32 *v) {
    if (off + sizeof(*v) > len) return false;
    std::memcpy(v, data + off, sizeof(*v));
    off += sizeof(*v);
    return true;
  };
  auto get64 = [&](clio::run::u64 *v) {
    if (off + sizeof(*v) > len) return false;
    std::memcpy(v, data + off, sizeof(*v));
    off += sizeof(*v);
    return true;
  };
  clio::run::u32 n = 0;
  if (!get32(&n)) return false;
  out->clear();
  out->reserve(n);
  for (clio::run::u32 i = 0; i < n; ++i) {
    MultiCreateEnt e;
    clio::run::u32 plen = 0;
    if (!get32(&plen) || off + plen > len) return false;
    e.path_.assign(data + off, plen);
    off += plen;
    if (!get64(&e.tag_packed_) || !get32(&e.mode_) ||
        !get64(&e.ctime_ns_)) {
      return false;
    }
    out->push_back(std::move(e));
  }
  return true;
}

struct MultiCreateTask : public clio::run::Task {
  IN clio::run::priv::string packed_;  // EncodeMultiCreate payload
  OUT clio::run::u32 num_ok_;
  OUT clio::run::u32 first_rc_;
  /** Every entry that failed: (u32 index into the batch, u32 errno) pairs,
   *  little-endian. The client owes each failure to that file's fsync or
   *  close. */
  OUT clio::run::priv::string failed_;
  MultiCreateTask()
      : clio::run::Task(), packed_(CTP_MALLOC), num_ok_(0), first_rc_(0),
        failed_(CTP_MALLOC) {}
  explicit MultiCreateTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           const std::string &packed)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kMultiCreate),
        packed_(CTP_MALLOC, packed), num_ok_(0), first_rc_(0),
        failed_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<MultiCreateTask> &o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    packed_ = o->packed_; num_ok_ = o->num_ok_; first_rc_ = o->first_rc_;
    failed_ = o->failed_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(packed_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(num_ok_, first_rc_, failed_);
  }
};

/** AdvanceSizeTask::fence_gen_ of a writer whose size raise follows its
 *  writes at once (no truncate can fall between them): never fenced. */
GLOBAL_CROSS_CONST clio::run::u64 kNoSizeFence = ~0ull;

/**
 * AdvanceSize: raise a file's logical size, keyed by TAG rather than path or
 * handle. This is the rename-proof size push for sieve-minted files: a
 * path-keyed truncate delivered after the app renamed the file RESURRECTED
 * the old name (cfs Truncate materializes missing paths by design), and the
 * ghost then hijacked later renames. The tag names the file's identity; the
 * handler publishes under whatever path the file currently has.
 */
struct AdvanceSizeTask : public clio::run::Task {
  /** reserve_ value of an fsync: change nothing, but store the inode record
   *  (and its copies) if a size or time in it was deferred (#1690). */
  static constexpr clio::run::u32 kSync = 2;
  IN clio::run::u64 tag_packed_;
  /** Raise mode: the new size (never lowers it). Reserve mode: a length. */
  IN clio::run::u64 size_;
  /**
   * Nonzero = RESERVE: atomically grow the file by size_ bytes and return the
   * previous size in old_size_. This is the O_APPEND offset for a writer on a
   * node whose kernel cannot know the file's current end (another node may
   * have appended since); the reservation is linearized at the home.
   * kSync is no reservation: see there.
   */
  IN clio::run::u32 reserve_;
  /**
   * Raise mode: wall time (ns) of the last write the size covers, which
   * becomes the file's mtime; 0 = the time this lands. The push trails the
   * write (it is sent at or after close), so stamping its arrival moved the
   * mtime a client had already reported, and git re-hashed every file.
   */
  IN clio::run::u64 mtime_ns_;
  /**
   * The container that forwarded it (~0u: none). When that container holds
   * a copy of the inode, the home does not push the new size to it: the
   * push comes back in self_push_ and the forwarder applies it before it
   * replies (one round trip instead of two).
   */
  IN clio::run::u32 from_;
  /**
   * Truncate fence (#1662) for a raise published after its writes (shm_hash
   * publishes at close/fsync): the inode's shrink generation as the writer
   * last saw it (shrink_gen_ of its previous raise; 0: none seen), or
   * kNoSizeFence. When a truncate came between, the home raises the size
   * only as far as the file's pages that survived the truncate reach.
   */
  IN clio::run::u64 fence_gen_;
  OUT clio::run::u64 old_size_;
  /** The inode's shrink generation at its home after this was applied. */
  OUT clio::run::u64 shrink_gen_;
  /** The inode push for from_'s own copy (EncInodePush), or empty. */
  OUT clio::run::priv::string self_push_;
  AdvanceSizeTask()
      : clio::run::Task(), tag_packed_(0), size_(0), reserve_(0),
        mtime_ns_(0), from_(~0u), fence_gen_(kNoSizeFence), old_size_(0),
        shrink_gen_(0), self_push_(CTP_MALLOC) {}
  explicit AdvanceSizeTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           clio::run::u64 tag_packed, clio::run::u64 size,
                           clio::run::u32 reserve = 0,
                           clio::run::u64 mtime_ns = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kAdvanceSize),
        tag_packed_(tag_packed), size_(size), reserve_(reserve),
        mtime_ns_(mtime_ns), from_(~0u), fence_gen_(kNoSizeFence),
        old_size_(0), shrink_gen_(0), self_push_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<AdvanceSizeTask> &o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    tag_packed_ = o->tag_packed_; size_ = o->size_; reserve_ = o->reserve_;
    mtime_ns_ = o->mtime_ns_; from_ = o->from_; fence_gen_ = o->fence_gen_;
    old_size_ = o->old_size_; shrink_gen_ = o->shrink_gen_;
    self_push_ = o->self_push_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(tag_packed_, size_, reserve_, mtime_ns_, from_, fence_gen_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(old_size_, shrink_gen_, self_push_);
  }
};

/**
 * One (a, b, c) record of an IdentifyRange member list or offset map:
 * (node, generation, length) on the way in, (node, generation, offset) on
 * the way out. Fixed 16-byte records in a string.
 */
inline void PutRangeRec(std::string *s, clio::run::u32 a, clio::run::u32 b,
                        clio::run::u64 c) {
  char rec[16];
  std::memcpy(rec, &a, 4);
  std::memcpy(rec + 4, &b, 4);
  std::memcpy(rec + 8, &c, 8);
  s->append(rec, sizeof(rec));
}

/**
 * Read record i of a PutRangeRec string.
 * @return false past the end
 */
inline bool GetRangeRec(const std::string &s, size_t i, clio::run::u32 *a,
                        clio::run::u32 *b, clio::run::u64 *c) {
  if ((i + 1) * 16 > s.size()) return false;
  std::memcpy(a, s.data() + i * 16, 4);
  std::memcpy(b, s.data() + i * 16 + 4, 4);
  std::memcpy(c, s.data() + i * 16 + 8, 8);
  return true;
}

/**
 * IdentifyRange: reserve where a node's sealed append generation goes in a
 * file. Sent with
 * PoolQuery::ManyToOne(owner, batch_key = file id): every node's request
 * for the file in a window is folded into one aggregate (AggregateIn appends
 * the member to members_) on the neighborhood leader -- ManyToOne runs
 * there, not on the container it names -- and the leader's handler sends
 * the aggregate to the file's owner (DirectId). The owner
 * reserves the batch's total at the file's end WITHOUT publishing a size and
 * returns every member's offset in offsets_ (broadcast to all members; each
 * takes its own (node, gen) entry).
 */
struct IdentifyRangeTask : public clio::run::Task {
  IN clio::run::u64 tag_packed_;
  IN clio::run::u32 node_;
  IN clio::run::u32 gen_;
  IN clio::run::u64 len_;
  /** Aggregate: (node, gen, len) of every member, in arrival order. */
  IN clio::run::priv::string members_;
  /** (node, gen, offset) of every member. */
  OUT clio::run::priv::string offsets_;
  OUT clio::run::u64 base_;
  IdentifyRangeTask()
      : clio::run::Task(), tag_packed_(0), node_(0), gen_(0), len_(0),
        members_(CTP_MALLOC), offsets_(CTP_MALLOC), base_(0) {}
  explicit IdentifyRangeTask(const clio::run::TaskId &task_id,
                             const clio::run::PoolId &pool_id,
                             const clio::run::PoolQuery &pool_query,
                             clio::run::u64 tag_packed, clio::run::u32 node,
                             clio::run::u32 gen, clio::run::u64 len)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kIdentifyRange),
        tag_packed_(tag_packed), node_(node), gen_(gen), len_(len),
        members_(CTP_MALLOC), offsets_(CTP_MALLOC), base_(0) {}
  void Copy(const ctp::ipc::FullPtr<IdentifyRangeTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    tag_packed_ = o->tag_packed_; node_ = o->node_; gen_ = o->gen_;
    len_ = o->len_; members_ = o->members_; offsets_ = o->offsets_;
    base_ = o->base_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(tag_packed_, node_, gen_, len_, members_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(offsets_, base_);
  }
  /**
   * Fold a batched member into this aggregate (ManyToOne, on the
   * neighborhood leader): the aggregate starts as a copy of the first
   * member, so its own request is listed first.
   * @param member_base the member
   */
  void AggregateIn(const ctp::ipc::FullPtr<clio::run::Task> &member_base) {
    auto m = member_base.template Cast<IdentifyRangeTask>();
    std::string s = members_.str();
    if (s.empty()) PutRangeRec(&s, node_, gen_, len_);
    PutRangeRec(&s, m->node_, m->gen_, m->len_);
    members_ = clio::run::priv::string(CTP_MALLOC, s);
  }
};

/**
 * CommitRange: an origin wrote its reserved range [offset, offset + len)
 * of a file. Runs on the file's owner, which publishes the file's size as
 * the end of the committed prefix of its reservations.
 */
struct CommitRangeTask : public clio::run::Task {
  IN clio::run::u64 tag_packed_;
  IN clio::run::u64 offset_;
  IN clio::run::u64 len_;
  IN clio::run::u64 mtime_ns_;
  CommitRangeTask()
      : clio::run::Task(), tag_packed_(0), offset_(0), len_(0),
        mtime_ns_(0) {}
  explicit CommitRangeTask(const clio::run::TaskId &task_id,
                           const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           clio::run::u64 tag_packed, clio::run::u64 offset,
                           clio::run::u64 len, clio::run::u64 mtime_ns)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kCommitRange),
        tag_packed_(tag_packed), offset_(offset), len_(len),
        mtime_ns_(mtime_ns) {}
  void Copy(const ctp::ipc::FullPtr<CommitRangeTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    tag_packed_ = o->tag_packed_; offset_ = o->offset_; len_ = o->len_;
    mtime_ns_ = o->mtime_ns_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(tag_packed_, offset_, len_, mtime_ns_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * SyncMeta: fsync the namespace log (inode-table blocks,
 * orphan inodes) so creates, renames and unlinks survive power loss.
 * Broadcast: every container fsyncs the log of the namespace shard it owns.
 */
struct SyncMetaTask : public clio::run::Task {
  SyncMetaTask() : clio::run::Task() {}
  explicit SyncMetaTask(const clio::run::TaskId &task_id,
                        const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSyncMeta) {}
  void Copy(const ctp::ipc::FullPtr<SyncMetaTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
  }
  template <typename Ar> void SerializeIn(Ar &ar) { Task::SerializeIn(ar); }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/** Read: page-loop GetBlob over [offset, offset+size). */
struct ReadTask : public clio::run::Task {
  IN clio::run::u64 handle_;
  IN clio::run::u64 offset_;
  IN clio::run::u64 size_;
  INOUT ctp::ipc::ShmPtr<> data_;
  /** Packed inode id. Nonzero: the read runs on the caller's own container,
   *  pages straight from their owners (no hop through the inode's home). */
  IN clio::run::u64 tag_;
  OUT clio::run::u64 bytes_read_;
  ReadTask()
      : clio::run::Task(), handle_(0), offset_(0), size_(0),
        data_(ctp::ipc::ShmPtr<>::GetNull()), tag_(0), bytes_read_(0) {}
  /**
   * A copy the runtime received over the network owns its data buffer
   * (TASK_DATA_OWNER: LoadTaskArchive allocated it); free it with the task.
   * Without this every remote read leaked its size_-byte buffer in the
   * receiving runtime's shared memory, which grows without bound (#1453).
   * Client and SHM zero-copy tasks leave the flag clear: their owner frees.
   */
  ~ReadTask() {
    if (task_flags_.Any(TASK_DATA_OWNER) && !data_.IsNull()) {
      auto *ipc = CLIO_CPU_IPC;
      if (ipc != nullptr) ipc->FreeBuffer(data_.template Cast<char>());
    }
  }
  explicit ReadTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query, clio::run::u64 handle,
                    clio::run::u64 offset, clio::run::u64 size, ctp::ipc::ShmPtr<> data,
                    clio::run::u64 tag = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kRead),
        handle_(handle), offset_(offset), size_(size), data_(data),
        tag_(tag), bytes_read_(0) {}
  void Copy(const ctp::ipc::FullPtr<ReadTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    handle_ = o->handle_; offset_ = o->offset_; size_ = o->size_;
    data_ = o->data_; tag_ = o->tag_; bytes_read_ = o->bytes_read_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(handle_, offset_, size_, data_, tag_);
    ar.bulk(data_, size_, BULK_EXPOSE);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(bytes_read_);
    ar.bulk(data_, size_, BULK_XFER);
  }
};

/** Write: page-loop PutBlob; advances the file's logical size. */
struct WriteTask : public clio::run::Task {
  IN clio::run::u64 handle_;
  IN clio::run::u64 offset_;
  IN clio::run::u64 size_;
  IN ctp::ipc::ShmPtr<> data_;
  /** Packed inode id. Nonzero: the write runs on the caller's own container,
   *  pages straight to their owners and the size to the inode's home. */
  IN clio::run::u64 tag_;
  OUT clio::run::u64 bytes_written_;
  OUT clio::run::u64 new_size_;  // logical size after the write
  WriteTask()
      : clio::run::Task(), handle_(0), offset_(0), size_(0),
        data_(ctp::ipc::ShmPtr<>::GetNull()), tag_(0), bytes_written_(0),
        new_size_(0) {}
  /**
   * A copy the runtime received over the network owns its data buffer
   * (TASK_DATA_OWNER: LoadTaskArchive allocated it); free it with the task.
   * Without this every remote write leaked its size_-byte buffer in the
   * receiving runtime's shared memory, which grows without bound (#1453).
   * Client and SHM zero-copy tasks leave the flag clear: their owner frees.
   */
  ~WriteTask() {
    if (task_flags_.Any(TASK_DATA_OWNER) && !data_.IsNull()) {
      auto *ipc = CLIO_CPU_IPC;
      if (ipc != nullptr) ipc->FreeBuffer(data_.template Cast<char>());
    }
  }
  explicit WriteTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query, clio::run::u64 handle,
                     clio::run::u64 offset, clio::run::u64 size, ctp::ipc::ShmPtr<> data,
                     clio::run::u64 tag = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kWrite),
        handle_(handle), offset_(offset), size_(size), data_(data), tag_(tag),
        bytes_written_(0), new_size_(0) {}
  void Copy(const ctp::ipc::FullPtr<WriteTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    handle_ = o->handle_; offset_ = o->offset_; size_ = o->size_;
    data_ = o->data_; tag_ = o->tag_; bytes_written_ = o->bytes_written_;
    new_size_ = o->new_size_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(handle_, offset_, size_, data_, tag_);
    ar.bulk(data_, size_, BULK_XFER);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(bytes_written_, new_size_);
  }
};


/** GetattrTask::lease_flags_: take an attribute lease on the inode found. */
GLOBAL_CROSS_CONST clio::run::u32 kGetattrLeaseAttr = 2u;
/** GetattrTask::lease_flags_: take the name lease on (lease_dir_,
 *  lease_name_) before the name is read (a lookup's lease and stat in one
 *  round trip). */
GLOBAL_CROSS_CONST clio::run::u32 kGetattrLeaseName = 4u;

/** Getattr: exists / is-dir / logical size for a path. */
struct GetattrTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  OUT clio::run::u32 exists_;
  OUT clio::run::u32 is_dir_;
  OUT clio::run::u64 size_;
  OUT clio::run::u64 ino_;     // stable inode = packed TagId (0 when nonexistent)
  OUT clio::run::u64 ctime_;   // tag change-time (ns); 0 if unknown
  OUT clio::run::u64 mtime_;   // tag modify-time (ns); 0 if unknown
  OUT clio::run::u64 atime_;   // tag access-time (ns); 0 if unknown
  OUT clio::run::u32 is_symlink_;  // 1 if the entry is a symlink (S_IFLNK)
  OUT clio::run::u32 uid_;  // chown'd owner uid; 0xFFFFFFFF = defer to default
  OUT clio::run::u32 gid_;  // chown'd owner gid; 0xFFFFFFFF = defer to default
  OUT clio::run::u32 mode_;  // chmod'd/created mode bits; 0xFFFFFFFF = default
  // POSIX link count (the inode's rows; 2 for a directory), computed
  // server-side so getattr costs ONE round trip.
  OUT clio::run::u32 nlink_;
  // The volume's flags (kVolume* in fs_inode.h); reported for "/" only, so a
  // client learns the volume's case policy from the volume itself.
  OUT clio::run::u32 volume_flags_;
  // 0: the inode has no extended attributes (a daemon holding its attribute
  // lease may then answer a getxattr itself).
  OUT clio::run::u32 has_xattr_;
  // A daemon's attribute lease taken in the same task (one round trip): 0 =
  // none. Taken here, at the daemon's own container, before the inode's
  // attributes are read, so a change after the read revokes it.
  IN clio::run::u64 lease_daemon_;
  IN clio::run::u32 lease_flags_;  ///< kGetattrLease* bits
  IN clio::run::u32 lease_ms_;     ///< requested length
  OUT clio::run::u32 attr_ms_;     ///< granted attribute lease (0: none)
  // kGetattrLeaseName: the directory (packed id) and name to lease.
  IN clio::run::u64 lease_dir_;
  IN clio::run::priv::string lease_name_;
  OUT clio::run::u32 name_ms_;     ///< granted name lease (0: none)
  /** The container's revoke sequence when the leases were granted
   *  (fs_lease.h LeaseGrants): only a later revoke ends them. */
  OUT clio::run::u64 grant_seq_;
  GetattrTask()
      : clio::run::Task(), path_(CTP_MALLOC), exists_(0), is_dir_(0), size_(0),
        ino_(0), ctime_(0), mtime_(0), atime_(0), is_symlink_(0),
        uid_(0xFFFFFFFFu), gid_(0xFFFFFFFFu), mode_(0xFFFFFFFFu), nlink_(1),
        volume_flags_(0), has_xattr_(1), lease_daemon_(0), lease_flags_(0),
        lease_ms_(0), attr_ms_(0), lease_dir_(0), lease_name_(CTP_MALLOC),
        name_ms_(0), grant_seq_(0) {}
  explicit GetattrTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query, const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetattr),
        path_(CTP_MALLOC, path), exists_(0), is_dir_(0), size_(0), ino_(0),
        ctime_(0), mtime_(0), atime_(0), is_symlink_(0),
        uid_(0xFFFFFFFFu), gid_(0xFFFFFFFFu), mode_(0xFFFFFFFFu), nlink_(1),
        volume_flags_(0), has_xattr_(1), lease_daemon_(0), lease_flags_(0),
        lease_ms_(0), attr_ms_(0), lease_dir_(0), lease_name_(CTP_MALLOC),
        name_ms_(0), grant_seq_(0) {}
  void Copy(const ctp::ipc::FullPtr<GetattrTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; exists_ = o->exists_; is_dir_ = o->is_dir_;
    size_ = o->size_; ino_ = o->ino_; ctime_ = o->ctime_;
    mtime_ = o->mtime_; atime_ = o->atime_; is_symlink_ = o->is_symlink_;
    uid_ = o->uid_; gid_ = o->gid_; mode_ = o->mode_; nlink_ = o->nlink_;
    volume_flags_ = o->volume_flags_; has_xattr_ = o->has_xattr_;
    lease_daemon_ = o->lease_daemon_; lease_flags_ = o->lease_flags_;
    lease_ms_ = o->lease_ms_; attr_ms_ = o->attr_ms_;
    lease_dir_ = o->lease_dir_; lease_name_ = o->lease_name_;
    name_ms_ = o->name_ms_; grant_seq_ = o->grant_seq_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar);
    ar(path_, lease_daemon_, lease_flags_, lease_ms_, lease_dir_, lease_name_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar);
    ar(exists_, is_dir_, size_, ino_, ctime_, mtime_, atime_, is_symlink_,
       uid_, gid_, mode_, nlink_, volume_flags_, has_xattr_, attr_ms_,
       name_ms_, grant_seq_);
  }
};

/** Truncate: set logical size; free trailing page-blobs. */
struct TruncateTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  IN clio::run::u64 new_size_;
  /** Nonzero = ftruncate through an OPEN handle: resolve by this TAG and
   *  never materialize the path. A path-keyed truncate deliberately creates
   *  missing files (POSIX truncate(2)), but an fd-truncate of a file
   *  unlinked-while-open RESURRECTED the deleted name through that same
   *  materialization (generic/070's undeletable ghosts). */
  IN clio::run::u64 tag_packed_;
  /** The caller-known FULL extent of prior writes (the FUSE adapter's
   *  hiwater). The chimod-tracked size lags sieve-direct writes (they bypass
   *  the Write handler), so trimming by it left REAL page-blobs beyond a
   *  shrink alive — holes then read the old bytes back (fsx). The trim
   *  covers up to max(tracked, old_extent_). */
  IN clio::run::u64 old_extent_;
  TruncateTask()
      : clio::run::Task(), path_(CTP_MALLOC), new_size_(0), tag_packed_(0),
        old_extent_(0) {}
  explicit TruncateTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query,
                        const std::string &path, clio::run::u64 new_size,
                        clio::run::u64 tag_packed = 0,
                        clio::run::u64 old_extent = 0)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kTruncate),
        path_(CTP_MALLOC, path), new_size_(new_size),
        tag_packed_(tag_packed), old_extent_(old_extent) {}
  void Copy(const ctp::ipc::FullPtr<TruncateTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; new_size_ = o->new_size_; tag_packed_ = o->tag_packed_;
    old_extent_ = o->old_extent_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, new_size_, tag_packed_, old_extent_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/** UtimensTask flag: a read of the file. The owner advances atime by the
 *  relatime rule and leaves mtime and ctime alone; other bits are ignored. */
GLOBAL_CROSS_CONST clio::run::u32 kUtimensAccess = 16u;
/** With kUtimensAccess: strictatime -- every read moves atime. */
GLOBAL_CROSS_CONST clio::run::u32 kUtimensAccessStrict = 32u;

/** Utimens: set a file's atime/mtime (ns). flags bit0=set atime, bit1=set
 *  mtime; a cleared bit means UTIME_OMIT (leave that stamp). ctime always
 *  bumps (except for kUtimensAccess). UTIME_NOW is resolved to a concrete
 *  ns value by the adapter. */
struct UtimensTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  IN clio::run::u64 atime_ns_;
  IN clio::run::u64 mtime_ns_;
  IN clio::run::u32 flags_;  // bit0: set atime, bit1: set mtime
  UtimensTask()
      : clio::run::Task(), path_(CTP_MALLOC), atime_ns_(0), mtime_ns_(0),
        flags_(0) {}
  explicit UtimensTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query, const std::string &path,
                       clio::run::u64 atime_ns, clio::run::u64 mtime_ns,
                       clio::run::u32 flags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kUtimens),
        path_(CTP_MALLOC, path), atime_ns_(atime_ns), mtime_ns_(mtime_ns),
        flags_(flags) {}
  void Copy(const ctp::ipc::FullPtr<UtimensTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; atime_ns_ = o->atime_ns_; mtime_ns_ = o->mtime_ns_;
    flags_ = o->flags_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, atime_ns_, mtime_ns_, flags_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Chown: set the owner uid/gid of the file at `path_`. A field equal to
 * 0xFFFFFFFF (the POSIX uid_t/gid_t == (uid_t)-1 convention) means "leave this
 * field unchanged". The override is stored per-file and surfaced by getattr.
 */
struct ChownTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  IN clio::run::u32 uid_;  // new uid, or 0xFFFFFFFF to leave unchanged
  IN clio::run::u32 gid_;  // new gid, or 0xFFFFFFFF to leave unchanged
  IN clio::run::u32 mode_;  // new mode bits, or 0xFFFFFFFF to leave unchanged
  ChownTask()
      : clio::run::Task(), path_(CTP_MALLOC), uid_(0xFFFFFFFFu),
        gid_(0xFFFFFFFFu), mode_(0xFFFFFFFFu) {}
  explicit ChownTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query, const std::string &path,
                     clio::run::u32 uid, clio::run::u32 gid,
                     clio::run::u32 mode = 0xFFFFFFFFu)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kChown),
        path_(CTP_MALLOC, path), uid_(uid), gid_(gid), mode_(mode) {}
  void Copy(const ctp::ipc::FullPtr<ChownTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; uid_ = o->uid_; gid_ = o->gid_; mode_ = o->mode_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, uid_, gid_, mode_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/** A single-path task body shared by unlink/mkdir/rmdir. */
#define CLIO_HFS_PATH_TASK(NAME, METHOD)                                        \
  struct NAME : public clio::run::Task {                                             \
    IN clio::run::priv::string path_;                                                \
    NAME() : clio::run::Task(), path_(CTP_MALLOC) {}                                 \
    explicit NAME(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,      \
                  const clio::run::PoolQuery &pool_query, const std::string &path)   \
        : clio::run::Task(task_id, pool_id, pool_query, METHOD),                     \
          path_(CTP_MALLOC, path) {}                                           \
    void Copy(const ctp::ipc::FullPtr<NAME>& o) {                              \
      clio::run::Task::Copy(o.template Cast<clio::run::Task>());               \
      path_ = o->path_;                                                        \
    }                                                                          \
    template <typename Ar> void SerializeIn(Ar &ar) {                          \
      Task::SerializeIn(ar); ar(path_);                                        \
    }                                                                          \
    template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); } \
  }

CLIO_HFS_PATH_TASK(MkdirTask, Method::kMkdir);
CLIO_HFS_PATH_TASK(RmdirTask, Method::kRmdir);
#undef CLIO_HFS_PATH_TASK

/** Unlink: remove a non-directory name (its inode goes at nlink 0). */
struct UnlinkTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  // An unlink made for a daemon holding leases (fs_lease.h): its id. The
  // container grants it the (now absent) name's and the parent's leases
  // after the change, and grants_ carries them. 0: none.
  IN clio::run::u64 lease_daemon_;
  IN clio::run::u32 lease_ms_;            ///< lease length asked for
  OUT clio::run::priv::string grants_;    ///< EncodeLeaseGrants; empty: none
  UnlinkTask()
      : clio::run::Task(), path_(CTP_MALLOC), lease_daemon_(0), lease_ms_(0),
        grants_(CTP_MALLOC) {}
  explicit UnlinkTask(const clio::run::TaskId &task_id,
                      const clio::run::PoolId &pool_id,
                      const clio::run::PoolQuery &pool_query,
                      const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kUnlink),
        path_(CTP_MALLOC, path), lease_daemon_(0), lease_ms_(0),
        grants_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<UnlinkTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_;
    lease_daemon_ = o->lease_daemon_;
    lease_ms_ = o->lease_ms_;
    grants_ = o->grants_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, lease_daemon_, lease_ms_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(grants_);
  }
};

/** Rename: move src -> dst (re-tags / re-keys blobs). */
struct RenameTask : public clio::run::Task {
  IN clio::run::priv::string src_;
  IN clio::run::priv::string dst_;
  RenameTask() : clio::run::Task(), src_(CTP_MALLOC), dst_(CTP_MALLOC) {}
  explicit RenameTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                      const clio::run::PoolQuery &pool_query, const std::string &src,
                      const std::string &dst)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kRename),
        src_(CTP_MALLOC, src), dst_(CTP_MALLOC, dst) {}
  void Copy(const ctp::ipc::FullPtr<RenameTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    src_ = o->src_; dst_ = o->dst_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(src_, dst_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Link: create a hard link `link_` to the existing file `target_`. Both names
 * end up bound to the same CTE tag id (a tag-level alias), so they share all
 * data. Returns errno-style codes in return_code_ (0 / ENOENT / EIO).
 */
struct LinkTask : public clio::run::Task {
  IN clio::run::priv::string target_;  // existing file path
  IN clio::run::priv::string link_;    // new link path
  LinkTask() : clio::run::Task(), target_(CTP_MALLOC), link_(CTP_MALLOC) {}
  explicit LinkTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                    const clio::run::PoolQuery &pool_query, const std::string &target,
                    const std::string &link)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kLink),
        target_(CTP_MALLOC, target), link_(CTP_MALLOC, link) {}
  void Copy(const ctp::ipc::FullPtr<LinkTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    target_ = o->target_; link_ = o->link_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(target_, link_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Symlink: create a symbolic link at `path_` whose target string is `target_`.
 * The symlink is a CTE tag at `path_` carrying a reserved marker blob that
 * stores the target bytes. Returns errno-style codes (0 / EEXIST / EIO).
 */
struct SymlinkTask : public clio::run::Task {
  IN clio::run::priv::string target_;  // link target string (contents)
  IN clio::run::priv::string path_;    // path of the new symlink
  SymlinkTask() : clio::run::Task(), target_(CTP_MALLOC), path_(CTP_MALLOC) {}
  explicit SymlinkTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query,
                       const std::string &target, const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSymlink),
        target_(CTP_MALLOC, target), path_(CTP_MALLOC, path) {}
  void Copy(const ctp::ipc::FullPtr<SymlinkTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    target_ = o->target_; path_ = o->path_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(target_, path_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Readlink: read the target string of the symlink at `path_`. Returns the
 * bytes in `target_`; errno-style codes (0 / ENOENT / EINVAL) in return_code_.
 */
struct ReadlinkTask : public clio::run::Task {
  IN clio::run::priv::string path_;    // path of the symlink
  OUT clio::run::priv::string target_;  // resolved target string
  ReadlinkTask() : clio::run::Task(), path_(CTP_MALLOC), target_(CTP_MALLOC) {}
  explicit ReadlinkTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query, const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReadlink),
        path_(CTP_MALLOC, path), target_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<ReadlinkTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; target_ = o->target_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(target_);
  }
};

/**
 * Setxattr: set extended attribute `name_` to `value_` on the file at `path_`.
 * `value_` may contain NUL bytes (raw byte string). `flags_` carries
 * XATTR_CREATE (1) / XATTR_REPLACE (2) semantics. Returns errno-style codes
 * (0 / EEXIST / ENODATA / ENOENT / EIO) in return_code_.
 */
struct SetxattrTask : public clio::run::Task {
  IN clio::run::priv::string path_;   // file path
  IN clio::run::priv::string name_;   // attribute name
  IN clio::run::priv::string value_;  // attribute value bytes (may hold NULs)
  IN clio::run::u32 flags_;           // XATTR_CREATE=1 / XATTR_REPLACE=2
  SetxattrTask()
      : clio::run::Task(), path_(CTP_MALLOC), name_(CTP_MALLOC),
        value_(CTP_MALLOC), flags_(0) {}
  explicit SetxattrTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query,
                        const std::string &path, const std::string &name,
                        const std::string &value, clio::run::u32 flags)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kSetxattr),
        path_(CTP_MALLOC, path), name_(CTP_MALLOC, name),
        value_(CTP_MALLOC, value), flags_(flags) {}
  void Copy(const ctp::ipc::FullPtr<SetxattrTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; name_ = o->name_; value_ = o->value_; flags_ = o->flags_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, name_, value_, flags_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/**
 * Getxattr: read extended attribute `name_` of the file at `path_`. On success
 * `found_`=1 and `value_` holds the raw bytes; `found_`=0 means the attribute
 * is absent (adapter maps to -ENODATA). return_code_ is errno-style (0 /
 * ENOENT).
 */
struct GetxattrTask : public clio::run::Task {
  IN clio::run::priv::string path_;   // file path
  IN clio::run::priv::string name_;   // attribute name
  OUT clio::run::priv::string value_;  // attribute value bytes (may hold NULs)
  OUT clio::run::u32 found_;           // 1 if the attribute exists
  GetxattrTask()
      : clio::run::Task(), path_(CTP_MALLOC), name_(CTP_MALLOC),
        value_(CTP_MALLOC), found_(0) {}
  explicit GetxattrTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query,
                        const std::string &path, const std::string &name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kGetxattr),
        path_(CTP_MALLOC, path), name_(CTP_MALLOC, name), value_(CTP_MALLOC),
        found_(0) {}
  void Copy(const ctp::ipc::FullPtr<GetxattrTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; name_ = o->name_; value_ = o->value_; found_ = o->found_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, name_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(value_, found_);
  }
};

/**
 * Listxattr: list all extended attribute names of the file at `path_`. `names_`
 * is the NUL-separated concatenation of names, each NUL-terminated (the POSIX
 * listxattr wire format). return_code_ is errno-style (0 / ENOENT).
 */
struct ListxattrTask : public clio::run::Task {
  IN clio::run::priv::string path_;   // file path
  OUT clio::run::priv::string names_;  // NUL-terminated name list
  ListxattrTask() : clio::run::Task(), path_(CTP_MALLOC), names_(CTP_MALLOC) {}
  explicit ListxattrTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                         const clio::run::PoolQuery &pool_query,
                         const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kListxattr),
        path_(CTP_MALLOC, path), names_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<ListxattrTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; names_ = o->names_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(names_);
  }
};

/**
 * Removexattr: remove extended attribute `name_` from the file at `path_`.
 * Returns errno-style codes (0 / ENODATA / ENOENT / EIO) in return_code_.
 */
struct RemovexattrTask : public clio::run::Task {
  IN clio::run::priv::string path_;   // file path
  IN clio::run::priv::string name_;   // attribute name
  RemovexattrTask()
      : clio::run::Task(), path_(CTP_MALLOC), name_(CTP_MALLOC) {}
  explicit RemovexattrTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                           const clio::run::PoolQuery &pool_query,
                           const std::string &path, const std::string &name)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kRemovexattr),
        path_(CTP_MALLOC, path), name_(CTP_MALLOC, name) {}
  void Copy(const ctp::ipc::FullPtr<RemovexattrTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; name_ = o->name_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, name_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) { Task::SerializeOut(ar); }
};

/** Readdir: list direct children of a directory. */
struct ReaddirTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  OUT clio::run::priv::vector<clio::run::priv::string> entries_;
  OUT clio::run::priv::vector<clio::run::u64> inos_;  // packed TagId per entry (parallel)
  /** kFsType* of each entry (parallel to entries_): the type stored in the
   *  directory row, so a lister gets d_type without a stat per entry. */
  OUT clio::run::priv::vector<clio::run::u32> types_;
  ReaddirTask()
      : clio::run::Task(), path_(CTP_MALLOC), entries_(CTP_MALLOC),
        inos_(CTP_MALLOC), types_(CTP_MALLOC) {}
  explicit ReaddirTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query, const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReaddir),
        path_(CTP_MALLOC, path), entries_(CTP_MALLOC), inos_(CTP_MALLOC),
        types_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<ReaddirTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; entries_ = o->entries_; inos_ = o->inos_;
    types_ = o->types_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(entries_, inos_, types_);
  }
};

/**
 * ReaddirRange: list one chunk of a directory in offset order.
 *
 * Every entry has a stable offset derived from its name (DirEntryOff, see
 * fs_inode_table.h), the same in every process and across opens. The chunk
 * holds the entries at or after `start_off_`, in ascending (offset, name)
 * order, and `next_off_` is the exact offset of the first entry after it --
 * pass it as the next `start_off_` -- or kDirOffEnd when the chunk reaches
 * the end of the directory. A chunk holds at least `max_entries_` entries
 * unless the directory ends first, and may hold somewhat more (it is never
 * cut inside a table block; a directory small enough for one reply comes
 * back whole). return_code_ is errno-style (0 / ENOENT / ENOTDIR / EIO /
 * EAGAIN).
 */
struct ReaddirRangeTask : public clio::run::Task {
  IN clio::run::priv::string path_;   ///< directory path
  IN clio::run::u64 start_off_;       ///< first offset wanted (0: the start)
  IN clio::run::u32 max_entries_;     ///< entries after which the chunk ends
  OUT clio::run::priv::vector<clio::run::priv::string> entries_;  ///< full paths
  OUT clio::run::priv::vector<clio::run::u64> inos_;   ///< inode per entry
  OUT clio::run::priv::vector<clio::run::u32> types_;  ///< kFsType* per entry
  OUT clio::run::priv::vector<clio::run::u64> offs_;   ///< offset per entry
  OUT clio::run::u64 next_off_;       ///< where the next chunk starts
  ReaddirRangeTask()
      : clio::run::Task(), path_(CTP_MALLOC), start_off_(0),
        max_entries_(8192), entries_(CTP_MALLOC), inos_(CTP_MALLOC),
        types_(CTP_MALLOC), offs_(CTP_MALLOC), next_off_(0) {}
  explicit ReaddirRangeTask(const clio::run::TaskId &task_id,
                            const clio::run::PoolId &pool_id,
                            const clio::run::PoolQuery &pool_query,
                            const std::string &path, clio::run::u64 start_off,
                            clio::run::u32 max_entries = 8192)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kReaddirRange),
        path_(CTP_MALLOC, path), start_off_(start_off),
        max_entries_(max_entries), entries_(CTP_MALLOC), inos_(CTP_MALLOC),
        types_(CTP_MALLOC), offs_(CTP_MALLOC), next_off_(0) {}
  void Copy(const ctp::ipc::FullPtr<ReaddirRangeTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; start_off_ = o->start_off_;
    max_entries_ = o->max_entries_; entries_ = o->entries_;
    inos_ = o->inos_; types_ = o->types_; offs_ = o->offs_;
    next_off_ = o->next_off_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_, start_off_, max_entries_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(entries_, inos_, types_, offs_, next_off_);
  }
};

/** StatSize: lightweight logical-size lookup. */
struct StatSizeTask : public clio::run::Task {
  IN clio::run::priv::string path_;
  OUT clio::run::u32 exists_;
  OUT clio::run::u64 size_;
  StatSizeTask() : clio::run::Task(), path_(CTP_MALLOC), exists_(0), size_(0) {}
  explicit StatSizeTask(const clio::run::TaskId &task_id, const clio::run::PoolId &pool_id,
                        const clio::run::PoolQuery &pool_query, const std::string &path)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kStatSize),
        path_(CTP_MALLOC, path), exists_(0), size_(0) {}
  void Copy(const ctp::ipc::FullPtr<StatSizeTask>& o) {
    // Base fields first (pool id, method, query, flags): a forwarded copy
    // without them reached SendIn with a null pool and crashed the node.
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    path_ = o->path_; exists_ = o->exists_; size_ = o->size_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(path_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(exists_, size_);
  }
};

/**
 * ShardOp (internal): one operation on namespace state owned by the target
 * container -- a directory's entries/attributes (routed by hash of the
 * directory path) or an inode (routed to its home). A public filesystem task
 * runs where its first piece of state lives and sends a ShardOp for any
 * other piece, so no container ever holds state it does not own. The
 * request and response are FsEnc-encoded (see hash_fs_runtime.cc); the
 * task itself is just two byte strings.
 */
struct ShardOpTask : public clio::run::Task {
  IN clio::run::u32 op_;               ///< FsShardOp code
  IN clio::run::priv::string req_;     ///< encoded request
  OUT clio::run::priv::string resp_;   ///< encoded response
  ShardOpTask() : clio::run::Task(), op_(0), req_(CTP_MALLOC), resp_(CTP_MALLOC) {}
  explicit ShardOpTask(const clio::run::TaskId &task_id,
                       const clio::run::PoolId &pool_id,
                       const clio::run::PoolQuery &pool_query,
                       clio::run::u32 op, const std::string &req)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kShardOp),
        op_(op), req_(CTP_MALLOC, req), resp_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<ShardOpTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    op_ = o->op_; req_ = o->req_; resp_ = o->resp_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(op_, req_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(resp_);
  }
};







/**
 * Lease: a daemon takes, extends or gives up leases at its node's container
 * (fs_lease.h). Sent Local.
 */
struct LeaseTask : public clio::run::Task {
  IN clio::run::u64 daemon_;         ///< the daemon's id
  IN clio::run::u32 op_;             ///< LeaseOp
  IN clio::run::u32 kind_;           ///< LeaseKind
  IN clio::run::u32 ms_;             ///< lease length asked for
  IN clio::run::priv::string ids_;   ///< EncodeLeaseIds
  OUT clio::run::u32 granted_ms_;    ///< lease length granted (0: none)
  LeaseTask()
      : clio::run::Task(), daemon_(0), op_(0), kind_(0), ms_(0),
        ids_(CTP_MALLOC), granted_ms_(0) {}
  explicit LeaseTask(const clio::run::TaskId &task_id,
                     const clio::run::PoolId &pool_id,
                     const clio::run::PoolQuery &pool_query,
                     clio::run::u64 daemon, clio::run::u32 op,
                     clio::run::u32 kind, clio::run::u32 ms,
                     const std::string &ids)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kLease),
        daemon_(daemon), op_(op), kind_(kind), ms_(ms),
        ids_(CTP_MALLOC, ids), granted_ms_(0) {}
  void Copy(const ctp::ipc::FullPtr<LeaseTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    daemon_ = o->daemon_; op_ = o->op_; kind_ = o->kind_; ms_ = o->ms_;
    ids_ = o->ids_; granted_ms_ = o->granted_ms_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(daemon_, op_, kind_, ms_, ids_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(granted_ms_);
  }
};

/**
 * LeasePoll: a daemon's long poll for revokes (fs_lease.h). Acks every
 * revoke up to ack_seq_, then completes with the revokes queued for the
 * daemon, or empty after wait_ms_. Sent Local.
 */
struct LeasePollTask : public clio::run::Task {
  IN clio::run::u64 daemon_;          ///< the daemon's id
  IN clio::run::u64 ack_seq_;         ///< every revoke up to it is applied
  IN clio::run::u32 wait_ms_;         ///< how long to wait for a revoke
  OUT clio::run::priv::string batch_; ///< EncodeRevokes
  LeasePollTask()
      : clio::run::Task(), daemon_(0), ack_seq_(0), wait_ms_(0),
        batch_(CTP_MALLOC) {}
  explicit LeasePollTask(const clio::run::TaskId &task_id,
                         const clio::run::PoolId &pool_id,
                         const clio::run::PoolQuery &pool_query,
                         clio::run::u64 daemon, clio::run::u64 ack_seq,
                         clio::run::u32 wait_ms)
      : clio::run::Task(task_id, pool_id, pool_query, Method::kLeasePoll),
        daemon_(daemon), ack_seq_(ack_seq), wait_ms_(wait_ms),
        batch_(CTP_MALLOC) {}
  void Copy(const ctp::ipc::FullPtr<LeasePollTask> &o) {
    clio::run::Task::Copy(o.template Cast<clio::run::Task>());
    daemon_ = o->daemon_; ack_seq_ = o->ack_seq_; wait_ms_ = o->wait_ms_;
    batch_ = o->batch_;
  }
  template <typename Ar> void SerializeIn(Ar &ar) {
    Task::SerializeIn(ar); ar(daemon_, ack_seq_, wait_ms_);
  }
  template <typename Ar> void SerializeOut(Ar &ar) {
    Task::SerializeOut(ar); ar(batch_);
  }
};

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_FILESYSTEM_TASKS_H_
