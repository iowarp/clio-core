#ifndef CLIO_CTE_HASH_FS_AUTOGEN_METHODS_H_
#define CLIO_CTE_HASH_FS_AUTOGEN_METHODS_H_

#include <clio_runtime/clio_runtime.h>
#include <string>
#include <vector>

/**
 * Method ids for the filesystem chimod. Hand-maintained (same as the CTE core
 * and compressor chimods). Keep in sync with clio_mod.yaml and the switch
 * cases in autogen/hash_fs_lib_exec.cc.
 */
namespace clio::cte::hash_fs {

namespace Method {
GLOBAL_CROSS_CONST clio::run::u32 kCreate = 0;
GLOBAL_CROSS_CONST clio::run::u32 kDestroy = 1;
GLOBAL_CROSS_CONST clio::run::u32 kMonitor = 9;

GLOBAL_CROSS_CONST clio::run::u32 kOpen = 10;
GLOBAL_CROSS_CONST clio::run::u32 kClose = 11;
GLOBAL_CROSS_CONST clio::run::u32 kRead = 12;
GLOBAL_CROSS_CONST clio::run::u32 kWrite = 13;
GLOBAL_CROSS_CONST clio::run::u32 kGetattr = 14;
GLOBAL_CROSS_CONST clio::run::u32 kTruncate = 15;
// 16 (Append) is retired: deferred appends are the stream module's.
GLOBAL_CROSS_CONST clio::run::u32 kReaddir = 17;
GLOBAL_CROSS_CONST clio::run::u32 kMkdir = 18;
GLOBAL_CROSS_CONST clio::run::u32 kRmdir = 19;
GLOBAL_CROSS_CONST clio::run::u32 kUnlink = 20;
GLOBAL_CROSS_CONST clio::run::u32 kRename = 21;
GLOBAL_CROSS_CONST clio::run::u32 kStatSize = 22;
GLOBAL_CROSS_CONST clio::run::u32 kLink = 23;
// Deferred-append pipeline (collective, log-structured appends):
// 24-27 (the append pipeline) are retired with it.
GLOBAL_CROSS_CONST clio::run::u32 kUtimens = 28;          // set file atime/mtime
GLOBAL_CROSS_CONST clio::run::u32 kSymlink = 29;          // create a symlink
GLOBAL_CROSS_CONST clio::run::u32 kReadlink = 30;         // read a symlink target
GLOBAL_CROSS_CONST clio::run::u32 kSetxattr = 31;         // set an extended attr
GLOBAL_CROSS_CONST clio::run::u32 kGetxattr = 32;         // get an extended attr
GLOBAL_CROSS_CONST clio::run::u32 kListxattr = 33;        // list extended attrs
GLOBAL_CROSS_CONST clio::run::u32 kRemovexattr = 34;      // remove an extended attr
GLOBAL_CROSS_CONST clio::run::u32 kChown = 35;            // set file owner uid/gid
GLOBAL_CROSS_CONST clio::run::u32 kMultiCreate = 36;      // batched file creation (sieve flush)
GLOBAL_CROSS_CONST clio::run::u32 kAdvanceSize = 37;      // tag-keyed logical-size advance
GLOBAL_CROSS_CONST clio::run::u32 kShardOp = 38;          // internal: op on hash-owned ns state
GLOBAL_CROSS_CONST clio::run::u32 kSyncMeta = 39;         // fsync the namespace log (broadcast)
GLOBAL_CROSS_CONST clio::run::u32 kReaddirRange = 40;     // one chunk of a listing, by offset
GLOBAL_CROSS_CONST clio::run::u32 kIdentifyRange = 41;    // reserve an append range (ManyToOne)
GLOBAL_CROSS_CONST clio::run::u32 kCommitRange = 42;      // an append range is written
GLOBAL_CROSS_CONST clio::run::u32 kLease = 43;            // a daemon takes / drops leases
GLOBAL_CROSS_CONST clio::run::u32 kLeasePoll = 44;        // a daemon's long poll for revokes

GLOBAL_CROSS_CONST clio::run::u32 kMaxMethodId = 45;

inline const std::vector<std::string>& GetMethodNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v(kMaxMethodId);
    v[0] = "Create";
    v[1] = "Destroy";
    v[9] = "Monitor";
    v[10] = "Open";
    v[11] = "Close";
    v[12] = "Read";
    v[13] = "Write";
    v[14] = "Getattr";
    v[15] = "Truncate";
    v[17] = "Readdir";
    v[18] = "Mkdir";
    v[19] = "Rmdir";
    v[20] = "Unlink";
    v[21] = "Rename";
    v[22] = "StatSize";
    v[23] = "Link";
    v[28] = "Utimens";
    v[29] = "Symlink";
    v[30] = "Readlink";
    v[31] = "Setxattr";
    v[32] = "Getxattr";
    v[33] = "Listxattr";
    v[34] = "Removexattr";
    v[35] = "Chown";
    v[36] = "MultiCreate";
    v[37] = "AdvanceSize";
    v[38] = "ShardOp";
    v[39] = "SyncMeta";
    v[40] = "ReaddirRange";
    v[41] = "IdentifyRange";
    v[42] = "CommitRange";
    v[43] = "Lease";
    v[44] = "LeasePoll";
    return v;
  }();
  return names;
}
}  // namespace Method

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_AUTOGEN_METHODS_H_
