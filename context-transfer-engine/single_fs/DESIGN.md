# single_fs and hash_fs

Two new modules beside the existing `filesystem` module, which stays as it
is. Neither module changes or depends on `filesystem`.

- **single_fs** is a complete filesystem for one node. Its namespace lives in a
  shared-memory segment that client processes read and change directly, and
  its file data is CTE blobs on the node's core pool. It knows nothing about
  other nodes.
- **hash_fs** is an orchestration policy over one single_fs instance per
  node. It decides which instance holds each directory entry and inode, and
  it runs the few operations that touch more than one instance. Each
  instance never knows the others exist.

## 1. Data model (shared by both)

single_fs is keyed by inode, not by path:

| table | key | value |
|---|---|---|
| inodes | inode id | type, mode, uid, gid, nlink, size, times, symlink target, xattrs |
| entries | (parent inode id, name) | child inode id, child type |

An instance accepts entries under a parent inode it does not hold. Under
hash_fs a directory's entries are spread over every instance: each instance
holds the entries that hash to it, as a directory *fragment*. On one node the
parent is always local, so this costs nothing.

Inode ids carry the instance that created them:
`id = instance (16 bits) << 48 | local counter (48 bits)`. On one node the
instance is 0. The root directory is id 1 on instance 0.

File data: one CTE tag per regular file, named `sfs/<inode id>`, holding
1 MiB page blobs named by page index. The size is the inode's `size`.

## 2. single_fs

### 2.1 Shared-memory segment

One segment per node, formatted by the single_fs runtime and mapped by every
client process on the node (the layout follows `filesystem/fs_ns_shm.h`):

- inode table and entry table (open-addressed hash tables),
- symlink targets and small xattr values,
- an op log ring: every change appends one record,
- a writer lock. Every change and its log record happen under it, so log
  order is change order. A client that dies holding the lock is repaired
  the same way as today's client-shared segments (the runtime repairs it
  after an owner pid check).

Clients do every namespace operation (lookup, stat, readdir, create, mkdir,
unlink, rmdir, rename, link, symlink, readlink, chmod, chown, utimens,
truncate, xattrs) directly against the segment. No task is submitted. The
segment is authoritative: a missing name is ENOENT, so there is no fill or
miss path.

The segment size bounds the namespace (configurable; v1 does not spill).
Direction after v1: hold the inode and entry tables as paged vectors backed
by CTE blobs, in the style of `adapter/cpu_vector` (frames cached in memory,
pages flushed to and fetched from the core), so the namespace can outgrow
the segment. cpu_vector's frames are private process memory today, so this
needs a frame pool inside the shared segment.

### 2.2 Durability

Every change is logged as a complete redo record before it is applied (see
2.2.2). The runtime moves the records through the core pool:

- **Ring to journal.** The drain copies the ring's next records into one
  journal chunk, a blob `j<no>` in tag `sfs/<pool>/journal`. Only after that
  write succeeds are the records consumed from the ring. Chunk numbers are
  consecutive; a torn last chunk fails its checksum and ends the journal.
- **Durable.** A Sync (or the periodic `journal_sync_ms`) runs `SyncTag` on
  the journal tag. Journal durable through seq S means every record through S
  is in a chunk the core has made durable, or in a checkpoint.
- **Checkpoint.** Every `checkpoint_records` records or `checkpoint_ms`, the
  whole live namespace is encoded under the read lock (writers wait for the
  copy only), at seq S = the last pushed seq. The encoding is written as parts
  `c<S>.<i>` (1 MiB each) in tag `sfs/<pool>/ckpt`, synced, then the
  superblock, synced. Then the parts of the previous checkpoint and every
  journal chunk whose last seq is at most S are deleted.
- **Superblock.** `super.0` and `super.1`, written alternately, 52 bytes each
  with a checksum: generation, checkpoint seq, part count and byte size, and
  the first journal chunk recovery reads. The valid copy with the larger
  generation is current, so a torn superblock write leaves the previous one.

Formats (`include/clio_cte/single_fs/sfs_format.h`, little-endian): a chunk
is a 48-byte header (magic, version, chunk no, first seq, last seq, payload
bytes, FNV-1a 64 of the payload) then the raw op records. A checkpoint is a
44-byte header (magic, version, seq, id counter, instance, body bytes, body
checksum) then the body: inodes (every live field, including the seq of its
last change), live entries only (negative entries name nothing a lookup can
return), symlink targets, and xattrs.

- `fsync(file)`: `SyncTag` on the file's data tag (its pages were put
  synchronously), then Sync(seq) where seq is the file's last change.
- `fsync(dir)`: Sync(seq) of the directory's last change.
- Changes not yet journaled may be lost in a crash, as POSIX allows.
- A file's data tag is deleted only once the free is durable. The drain
  queues each freed file as (seq of its freeing record, inode id); after
  SyncJournal and the checkpoint advance the durable seq, FreeDurableData
  deletes the queued data whose seq is durable. A crash between the chunk put
  and its sync therefore never leaves a durable-looking unlink whose data is
  already gone. A file unlinked (or renamed over) while open is not freed by
  its unlink: the record says so, and the inode stays until its last handle
  closes (kOpRelease, below), so its data is deleted only then.
- A crash after a free became durable but before its delete ran leaves the
  data tag behind. Recovery garbage-collects it (GcLeakedData): every minted
  inode id (ids are never reused, so the counter bounds them) that the
  recovered namespace does not hold has its data tag deleted. The core has no
  tag enumeration, so the walk is over ids. Its cost is one delete per id
  ever minted in the pool, paid at each start; a durable high-water mark would
  bound it, which is not done yet.

### 2.2.1 Repair after a client dies holding the writer lock, and recovery

The namespace is never repaired piecemeal. Recovery and repair are one path:

1. wipe the tables in place (the root is re-created);
2. restore the checkpoint (inodes, entries, targets, xattrs, the id counter);
3. replay each journal chunk's records whose seq is past the cursor;
4. replay the ring's records whose seq is past the cursor;
5. the cursor is the seq the tables now reflect; the segment continues from it.

Repair runs when the writer word names a dead process: the runtime fetches
the durable image (superblock, checkpoint parts, journal chunks) before it
freezes the lock, so the frozen section has no waits. It then freezes the
lock out of the dead writer, waits for live readers, runs steps 1-5, and
unfreezes. A dead writer whose record was written is redone (its change is
present afterwards); one whose record was not written never happened.

Startup runs the same steps with an image read from the core. The segment is
formatted, recovered, then published to clients (the locator names the core
pool). The id counter is restored as the maximum of the checkpoint's counter
and every id in the replayed records, plus one.

The sweep of milestone 1 (SweepDentriesLocked, SweepInodesLocked,
SweepSidecarsLocked, SettleApplied) is gone: nothing recounts link counts
from local entries, so the same code is correct under hash_fs (nlink stays
the authority, changed only by the records that change it).

### 2.2.2 Op records

A record (`OpRec`, 120 bytes plus its paths) names everything needed to redo
its change on a table that does not have it: the subject inode and the ids
minted for it, the parents (`pid`, `pid2`), the displaced inode and its
resulting link count (rename), the resulting size, mode, uid and gid, the
resulting atime and mtime, the change time, the resulting link counts, the
entry types, and the flags (noreplace, freed). Its paths are the entry's
full path (its leaf names the entry), the second path, or the payload
(symlink target; xattr name NUL value).

Every mutation validates, reserves its slots, pushes its record under the
writer lock, then applies it through `ApplyLocked`. Live ops and replay call
the same `ApplyLocked`; it is idempotent (an entry already live under the
same child is left alone; an inode already present is not re-inserted; a
removal already applied finds nothing to remove; attribute and size records
set absolute values). Replaying a record twice is therefore harmless, and
the tests check it directly (`RedoRecords`).

A dead writer that died after its push but before apply has a record, so the
rebuild applies it. One that died before its push has none, so the rebuild
leaves no trace of it.

### 2.2.3 Checkpoint pause

The read lock is held for the encoding of the live tables only. Measured by
test_sfs_ns (debug build, 10k entries, one directory): about 6 ms for a 1.0
MB checkpoint. On ares-comp-10 with the persistence test's 3000-entry
namespace, the lock was held 3-8 ms per checkpoint.

### 2.3 Data path

Reads and writes go straight to the node's core pool (`PutBlob`/`GetBlob` on
the file's tag `sfs/<pool>/<inode>`, pages named by decimal index, 1 MiB
each). Write puts the pages, then `RaiseSize` logs the new size (so a size
never names bytes that are not stored). Read clamps to the size: a page
that is absent (rc 1) reads as zeros.

Invariant: bytes at or beyond the logical size are garbage and never visible.
A shrink logs the size first, then drops whole pages past it and zeroes the
tail of the last page; a crash before that cleanup leaves garbage behind the
size. Every growth (a write past the end, a truncate up, a fallocate that
extends) first calls `PrepareGrow`: the bytes past the old size are zeroed,
the pages wholly inside the gap are deleted, and the gap bytes of the page
that holds the new end are zeroed. Only then is the growth logged, so the
gap reads as zeros whether or not the shrink's cleanup ran. Truncate logs
the shrink and then cleans up; a crash point (kNsCpTruncPages) sits between
the two. `O_APPEND` on one node:
take the inode's append lock in the segment, read the size, write, raise the
size. A handle on an unlinked file reads, writes, truncates and fsyncs by
inode id, which stays valid until the last close.

### 2.3.1 Open handles and unlinked files

Each open handle is an `OpenSlot` row in the segment: (inode id, holder pid).
`OpenId` adds one (ENOENT when the inode is not held), `CloseId` removes one.
An inode's open count (`Inode::opens_`) is its number of slots.

- Opening logs nothing: the open count is runtime state, so it is not
  journaled.
- Unlink and rename-over check the count. With no handle open, the record
  carries kOpFlagFreed and the inode is freed as before. With handles open,
  the inode keeps nlink 0 and is not freed.
- The last close of an unlinked inode logs `kOpRelease` (flagged freed). Its
  drain deletes the data through the same CollectFreedFiles path as an unlink.
- Replay never reads the open count. Records say what to free, so an unlink
  kept by a live handle replays as kept.
- Every rebuild (startup recovery and dead-writer repair) recounts each
  inode's opens from the slots, which clients own and a rebuild does not
  touch. It then frees the unlinked inodes that no handle keeps and lists the
  files among them (TakeOrphans). The runtime deletes their data. After a
  restart no handle survives, so an orphan from before a crash is always
  freed.
- Repair releases the handles of dead pids (`ReleaseDeadOpens`, after the
  writer is repaired). Each release goes through CloseId, so a last close that
  frees an inode is logged like any other change. Liveness is the pid check
  of the append locks; pid reuse is open item 3 below.

### 2.4 Instance primitives

Everything single_fs does is built from these local operations, which hash_fs
also calls on remote instances (as tasks):

| primitive | effect |
|---|---|
| `EntryGet(parent, name)` | child id and type, or ENOENT |
| `EntryInsert(parent, name, child, type)` | insert if absent, else EEXIST |
| `EntryRemove(parent, name, expect_child)` | remove if it still names `expect_child` |
| `EntryList(parent, cookie, max)` | this instance's fragment of a directory |
| `InodeCreate(attrs) -> id` | new inode from this instance's id space |
| `InodeGet(id)` / `InodeSet(id, attrs, mask)` | attributes |
| `InodeLink(id, delta)` | change nlink; frees the inode and its data at 0 |
| `DirSeal(id, on)` | refuse new entries under `id` here (rmdir protocol) |
| `FragmentEmpty(parent)` | whether this instance holds any entry under it |
| `SizeMax(id, size)` / `SizeSet(id, size)` | the file's size |
| `Sync(seq)` | journal durable through `seq` |

Each primitive is atomic on its instance and journaled like any change.

## 3. hash_fs

### 3.1 Placement

- entry `(parent, name)` → instance `hash(parent, name) % N`
- new inode → the instance of its entry, so create touches one instance
- existing inode → the instance in its id

### 3.2 Operations

| operation | instances | how |
|---|---|---|
| lookup, stat | 1, plus the inode's if different | `EntryGet`, `InodeGet` |
| create, mkdir, symlink | 1 | `InodeCreate` + `EntryInsert` on the entry's instance |
| unlink | 1-2 | `EntryRemove`, then `InodeLink(-1)` at the inode |
| link | 1-2 | `InodeLink(+1)`, then `EntryInsert`; undo on EEXIST |
| readdir | all N in parallel | merge `EntryList`; cookie = (instance, local cookie) |
| rmdir | all N | seal protocol (3.3) |
| rename | 2 | intent protocol (3.4) |
| read, write | data path | file tag at the core; unchanged |
| append | inode's instance | it owns the size: `SizeMax` there orders appends |

A directory's nlink is not kept exactly: stat reports nlink 1 for
directories, as btrfs does (tools such as find treat 1 as "unknown"), so no
counter is shared across instances.

### 3.3 rmdir

1. `DirSeal(d, on)` on every instance. After this no instance accepts a new
   entry under `d`.
2. `FragmentEmpty(d)` on every instance.
3. All empty: `EntryRemove` of `d`'s own entry, `InodeLink(d, -1)`, then
   unseal. Otherwise unseal everywhere and return ENOTEMPTY.

A crash between 1 and 3 leaves seals behind; the intent record (3.4) clears
them on restart.

### 3.4 rename (and the intent log)

The source entry is on instance A, the destination on B.

1. Write an intent record `{op, src, dst, child}` to A's journal (as an
   ordinary object in A's single_fs, so single_fs needs no special support).
2. `EntryInsert`/replace at B; if `dst` held a file, `InodeLink(old, -1)`.
3. `EntryRemove(src, expect child)` at A.
4. Delete the intent.

On restart, an instance re-runs its open intents from the step they reached.
Every step is idempotent (insert-if-absent, remove-if-matches).

### 3.5 Replication and failover

hash_fs sends every change to two instances: the primary (by placement) and
its successor on the hash ring. Neither instance knows about the other.
Replicas are kept in RAM ("replicated in RAM"); durability to the core
follows each instance's own journal.

When a node dies, hash_fs routes its placement slots to the successor until
it returns; the returning instance catches up from the successor's copy
before taking its slots back.

### 3.6 Caching across nodes

Ported from the `filesystem` module, not redesigned. Each instance is the
home of the entries and inodes it holds, and pushes every change to the
nodes caching them before acknowledging it:

- `fs_attr_table.h`: a node's coherent, leased copies of other nodes'
  inodes, readable by the FUSE mount without a task;
- `fs_dir_gen.h`: per-directory generations, so a client reuses a
  directory's attributes and listing while nothing changed;
- directory-fragment caching with lease renewal (the directory-block caches
  of `fs_inode_table`), one cache per (directory, instance) fragment;
- `shm_fs_cache.h` and the coherence stamp for the per-path fast path.

These live in hash_fs: the cache is a node caching another instance, which
single_fs never sees. With them, a stat whose entry and inode live on two
other nodes is served locally after the first access.

## 4. Mounting

The existing libfuse adapter picks a backend at mount time from config
(`fs_backend: filesystem | single_fs | hash_fs`, default `filesystem`). The
two new backends register their own `fuse_operations` table, so the current
callbacks are untouched.

## 5. Milestones

1. single_fs module skeleton (clio_mod.yaml, tasks, client, runtime), segment
   format, local namespace ops, unit tests.
2. single_fs journal, checkpoint and crash recovery; data path; fsync.
3. FUSE backend switch; run the one-node clio_fs_suite groups and the clone
   benchmark against single_fs.
4. hash_fs placement, primitives as remote tasks, create/lookup/readdir;
   port the caches of 3.6.
5. rmdir seal and rename intent protocols; crash tests.
6. Replication, failover and the fault/safe suites.

## 6. Open items (after milestone 2)

- **Unlinked-but-open files: done in milestone 3** (section 2.3.1).
- **Crash points** (test hooks, `CLIO_SFS_CRASH_AT=name[:N]` for the runtime,
  `NsCrash()` for clients): `flush_put` (a chunk that frees files was put,
  not yet synced), `free_pending` (a free is durable, its delete not run),
  and the client's `kNsCpTruncPages`. Each is one branch when unarmed.
- **Destroy vs. a suspended drain:** Destroy can run while a drain is
  suspended mid-flush.
- **pid reuse:** liveness checks of lock holders compare pids only; the
  existing module also checks the process start time.
- **Superblock fallback:** a missing checkpoint part fails recovery instead
  of falling back to the other superblock copy.
- **Runtime crash:** ring records never journaled are lost (allowed: not
  fsynced).
