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
#ifndef CLIO_CTE_REPLICATION_MISSED_LIST_H_
#define CLIO_CTE_REPLICATION_MISSED_LIST_H_

#include <clio_cte/core/core_tasks.h>
#include <clio_cte/core/record_log.h>
#include <clio_runtime/types.h>

#include <atomic>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clio::cte::replication {

/**
 * Which copies missed a change of a blob or tag xattr of this container, by the
 * container that holds the copy. An entry says only that the copy differs:
 * what it should be is what the owner has now, and nothing means deleted.
 *
 * The list is on disk, so an owner that restarts still knows which copies
 * not to trust (#1697). An entry is logged once per outage, however often
 * the blob changes, and leaves the list when the holder has the owner's
 * state on its disk. Thread-safe; sends nothing.
 *
 * The file can outlive the store it describes (a replaced disk). It names
 * the store; found with another one, "the owner has nothing" no longer means
 * deleted. Its entries are then *unknown*: the copy is still known to be
 * older, but nobody has the current bytes. They are never worked on, and
 * stay until the owner replaces or deletes the blob (Settle()).
 */
class MissedList {
 public:
  /** One blob, or one tag xattr. */
  struct Blob {
    clio::cte::core::TagId tag_;
    /** Of the blob, or the xattr's key (empty: every xattr of the tag was
     *  removed). */
    std::string name_;
    bool xattr_ = false;
  };
  /** The blobs one holder is to be brought up to date with. */
  struct Work {
    clio::run::u32 holder_ = 0;
    std::vector<Blob> blobs_;
  };

  /**
   * Keep the list in a file from now on.
   * @param path log file path
   * @param keep take over what the file lists; false discards it
   * @param store id of the store the owner has now; what the file lists for
   *        another one becomes unknown
   * @return false when the file can't be used: the list is in memory only
   */
  bool Open(const std::string &path, bool keep, clio::run::u64 store);
  /** @return whether Open() refused a file a newer build wrote */
  bool Newer() const { return log_.Newer(); }
  /**
   * `holder` missed a change of a blob or tag xattr.
   * @param holder the container
   * @param tag the blob's tag
   * @param name the blob's name, or the xattr's key
   * @param xattr it is a tag xattr
   */
  void Note(clio::run::u32 holder, const clio::cte::core::TagId &tag,
            const std::string &name, bool xattr = false);
  /**
   * @param holder the container that holds the copy
   * @param tag the blob's tag
   * @param name the blob's name
   * @return whether that copy missed a change and may still lack it
   */
  bool Has(clio::run::u32 holder, const clio::cte::core::TagId &tag,
           const std::string &name) const;
  /**
   * @param tag the blob's tag
   * @param name the blob's name
   * @return whether the owner lost what it had of the blob, and some copy of
   *         it is known to be older
   */
  bool Unknown(const clio::cte::core::TagId &tag,
               const std::string &name) const;
  /** @return the number of unknown entries (cheap) */
  size_t NumUnknown() const {
    return num_unknown_.load(std::memory_order_acquire);
  }
  /**
   * The owner has the current state of a blob or tag xattr again: replaced,
   * deleted, or read from a copy that missed nothing. Its older copies are now to be
   * brought up to date like any other.
   * @param tag the blob's tag
   * @param name the blob's name, or the xattr's key
   * @param xattr it is a tag xattr
   */
  void Settle(const clio::cte::core::TagId &tag, const std::string &name,
              bool xattr = false);
  /**
   * Take the entries to work on, unknown ones excepted. They stay listed
   * until End().
   * @param due says whether a holder can be worked on now (called with the
   *        list locked)
   * @return one Work per such holder
   */
  std::vector<Work> Take(const std::function<bool(clio::run::u32)> &due);
  /**
   * End the work on some entries of Take().
   * @param holder the container
   * @param blobs the entries
   * @param ok the holder has them on its disk; false lists them again. One
   *        noted again since Take() stays listed either way.
   */
  void End(clio::run::u32 holder, const std::vector<Blob> &blobs, bool ok);
  /**
   * Make the list survive a power loss.
   * @return false when it can't: a change must not be called durable
   */
  bool Sync();
  /** @return whether `holder` has an entry, unknown and taken ones included */
  bool HasHolder(clio::run::u32 holder) const;
  /** @return every container HasHolder() is true for */
  std::set<clio::run::u32> Holders() const;
  /** @return the number of entries, unknown and taken ones included */
  size_t Size() const;

 private:
  /** By holder, by Key(). */
  using ByHolder =
      std::unordered_map<clio::run::u32, std::unordered_map<std::string, Blob>>;
  /** @return the key of a blob or tag xattr within a holder's entries */
  static std::string Key(const clio::cte::core::TagId &tag,
                         const std::string &name, bool xattr);
  /** @return whether `list` has the entry */
  static bool In(const ByHolder &list, clio::run::u32 holder,
                 const std::string &key);
  /** Remove an entry from `list`, if it is there. */
  static void Erase(ByHolder *list, clio::run::u32 holder,
                    const std::string &key);
  /** Append one record (mu_ held). A failure makes Sync() fail until the
   *  whole list has been written anew. */
  void LogLocked(clio::run::u32 type, clio::run::u32 holder, const Blob &b);
  /** Apply one record of the log (mu_ held). */
  void ReplayLocked(clio::run::u32 type, const std::string &p);
  /** Write the log anew if it is broken, has only settled entries, or grew
   *  to more than twice its size after the last time (mu_ held). */
  void CompactLocked();
  /** The file is of another store: nothing it lists can be worked on (mu_
   *  held). */
  void ForgetStoreLocked();

  mutable std::mutex mu_;
  ByHolder due_;   ///< to be worked on
  ByHolder busy_;  ///< taken; may be in due_ again as well
  ByHolder unknown_;  ///< the owner lost its state; never in due_ as well
  std::atomic<size_t> num_unknown_{0};  ///< entries of unknown_
  clio::run::u64 store_ = 0;       ///< the owner's store
  clio::run::u64 file_store_ = 0;  ///< the one the file names
  clio::cte::core::RecordLog log_;
  bool broken_ = false;  ///< an append failed: the file lacks an entry
  clio::run::u64 compact_at_ = 0;  ///< bytes appended that trigger a rewrite
};

}  // namespace clio::cte::replication

#endif  // CLIO_CTE_REPLICATION_MISSED_LIST_H_
