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

**Torn and reused blobs.** A runtime killed inside the core's PutBlob can
leave the blob empty (the core created it, its data never landed). Recovery
treats an empty or unreadable superblock as absent, and an empty, unreadable
or undecodable chunk as the torn end of the journal. The next runtime then
rewrites that chunk number, and a checkpoint seq whose superblock never
landed can be rewritten too; when the new blob is shorter the core keeps the
old blob's tail. The decoders therefore ignore bytes past the payload: the
header (with its length) and the checksum decide validity. Before this, a
rewritten shorter chunk failed its length check and silently ended the
journal there (losing fsynced records after it), and an empty chunk made
recovery fail outright.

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
  data tag behind. Recovery garbage-collects it (GcLeakedData): the pool's
  data tags are enumerated from the core (`TagQuery` on `^sfs/<pool>/[0-9]+$`)
  and every tag whose inode the recovered namespace does not hold is
  deleted. The same pass keeps the id counter past every enumerated id
  (`RaiseIdNext`): after a runtime crash, a create whose record never reached
  the journal may already have put data under its id, and a reused id would
  inherit those pages.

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

`kOpTrim` (16) records that a file's stale extent was cleaned and synced
(`hw_ = size`, section 2.3).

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
each). Read clamps to the size; a page that is absent (rc 1) reads as zeros.

**Size lock.** Each file has a size lock in the segment (the `AppendSlot`
table, named by holder pid, so the runtime's repair releases a dead
holder's lock exactly as before). Every change of a file's size and every
cleanup of bytes past it runs under it.

**Stale extent (`Inode::hw_`).** Every stored data byte at or past `size_`
lies below `hw_`, so `hw_ >= size_`. `hw_ > size_` is a *pending trim*;
`kHwUnknown` means "anywhere". `hw_` is journaled: a size record raises it
to `max(hw_, size)`, a shrink leaves it, and `kOpTrim` (logged only after the
cleanup is synced) sets it to the size. The checkpoint stores it.

**Write** (`Client::Write`):
- wholly inside the size: no lock. Put the pages, then log the mtime
  (`RaiseSize(id, 0, now)`, which never moves the size).
- extending: take the size lock, re-read the size S and `hw_`, clean the
  stale extent past S if there is one (below), then log a size reservation
  `size = off+n` (kOpSize), release the lock, and only then put the pages.
  A concurrent extending writer re-reads the reserved size under the lock
  and only ever cleans past it, so it never zeroes bytes another writer is
  putting (#1441). A short or failed write lowers the size back
  (`LowerSize`, only if it still equals the reservation) and trims the
  bytes past it like a shrink.
- O_APPEND (`Client::Append`): the size lock is held across the read of
  the size and the whole write.

**Truncate** (`Client::Truncate`, under the size lock): a growth first
cleans the stale extent; a shrink logs the new size (a pending trim), drops
the whole pages past it, zeroes the tail of its last page, syncs the data
tag, and logs `kOpTrim`. fallocate (`Client::Allocate`) is a reservation
with no data.

**Cleaning a stale extent** before a growth (`GrowPrepLocked`): when
`hw_ > S` or `hw_` is unknown, delete the pages wholly past S (those below
`hw_`, or every stored page the core enumerates when unknown), zero the
tail of S's page, `SyncTag` the data tag, then log `kOpTrim`. Only then is
the growth logged. With `hw_ == S` (every sequential append) it costs
nothing.

**Durability ordering rules** (the rule each crash window relies on):
1. A record that makes bytes past a size visible (a growth) is pushed only
   after the cleanup of those bytes is synced at the core; the journal is a
   prefix of the ring, so a durable growth implies a durable cleanup.
2. `kOpTrim` is pushed only after its cleanup is synced, so a durable trim
   never hides stale bytes that a later growth would then expose.
3. A shrink is logged before its cleanup. Losing the shrink after the
   cleanup leaves zeros where the old bytes were (allowed: the shrink was
   not fsynced); losing the cleanup leaves a pending trim (`hw_ > size`).
4. A file's data tag is deleted only once its free is durable (2.2).
5. `fsync(file)` syncs the data tag before the journal, so the size it makes
   durable never names bytes the core lost.
6. Data puts are not journaled: a put can be durable while the size record
   that covers it is lost. Such bytes lie past the recovered size; recovery
   marks every file's `hw_` unknown (`MarkAllHwUnknown`), so the first
   growth of each file enumerates and cleans its pages first. A lost write
   is never exposed later in a gap.

**Recovery and repair finish pending trims** (`Runtime::FinishTrims`): at
startup, after the rebuild and the frees, every file with a known
`hw_ > size_` is trimmed (pages dropped, tail zeroed, synced, `kOpTrim`
logged) before the segment is published; the live repair does the same
after it releases a dead holder's size lock. A crash in the middle simply
leaves the trim pending for the next pass.

A handle on an unlinked file reads, writes, truncates and fsyncs by inode
id, which stays valid until the last close.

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

Implemented (milestone 4, `sfs_ns_prim_impl.h`): `EntryGet`, `CreateAt`
(InodeCreate + EntryInsert in one record, kOpCreate/kOpMkdir with the
parent id and the bare name), `UnlinkAt` (EntryRemove + InodeLink(-1), one
kOpUnlink record), `EntryList`, `StatId` (InodeGet), `ChmodId`, `ChownId`,
`UtimensId`. They reuse the existing record types, so replay, checkpoints,
the crash driver and fsck cover them with no format change.

**Fragment anchors.** An entry's parent may be a directory another instance
holds. Its entries here hang off a *fragment anchor*: an inode slot keyed
by the foreign directory's id, of type `kSfsTypeFrag`, holding only the
sibling list. `FindInodeLocked` never returns an anchor (so no stat, size
or attribute op sees one); the entry-list paths use `FindDirOrAnchorLocked`.
Anchors are derived state: never logged or checkpointed, made when an entry
under a foreign parent is inserted (also by replay and checkpoint load) and
freed when the reaping of negative entries empties their list. fsck checks
an anchor's list and skips children another instance holds.

**Remote calls.** `NsOpTask` (method kNsOp) runs one primitive on the
instance's runtime; the primitive's errno travels in `err_`. The runtime
runs it in no-wait mode: a mutation that finds the op log full runs nothing
and the task yields and retries, because the log is drained by this same
runtime and must never be waited for on a worker.

**Instance numbers.** `hash_member: true` makes the instance (the top 16
bits of every minted id) the node id; `instance: k` sets it explicitly
(several instances on one node, as the tests do).

### 2.5 Crash points, crash driver and fsck

**Named crash points** (`include/clio_cte/single_fs/sfs_crash.h`). A
process arms one with `CLIO_SFS_CRASH_AT=<name>[:<n>]` and SIGKILLs itself
the n-th time it passes it. The runtime reads the variable when it
recovers its pool; a client when it first maps a segment; each side only
arms its own points, so one variable may be inherited by both. Unarmed, a
point is one branch.

| side | points |
|---|---|
| every mutation (client or runtime) | `ns_before_push`, `ns_pushed`, `ns_applied` |
| client data path | `size_locked`, `write_reserve_before`, `write_reserved`, `write_put_before`, `write_put_after`, `write_mtime_before`, `write_lowered`, `grow_clean_before`, `grow_cleaned`, `grow_synced`, `trunc_logged`, `trunc_deleted`, `trunc_zeroed`, `trunc_synced`, `fsync_data_synced` |
| runtime drain | `flush_chunk_before`, `flush_chunk_put`, `flush_put` (a chunk that frees files), `flush_consumed`, `sync_before`, `sync_done` |
| runtime checkpoint | `ckpt_parts_put`, `ckpt_synced`, `ckpt_super_put`, `ckpt_super_synced`, `ckpt_old_deleted`, `ckpt_chunks_deleted` |
| runtime frees and GC | `free_pending`, `free_one`, `gc_one` |
| runtime recovery | `recover_fetched`, `recover_rebuilt`, `recover_freed`, `rt_trim_cleaned`, `rt_trim_synced`, `recover_done` |
| runtime repair | `repair_fetched`, `repair_done` (and `rt_trim_*` after a dead shrinker) |

**Crash driver** (`test/unit/single_fs/test_sfs_crash.cc`, ctest is not
run by default). Every case is two rounds. Round 1 is a random SIGKILL of
the runtime and every client, then recovery and a check. Round 2 continues
each worker's subtree from what round 1 observed and dies at the case's
point (or at a random time), in mode a (one client dies; the runtime
repairs it live), b (the runtime dies; clients are then killed) or c (both
die). `recover_*` cases die inside recovery and recover again; `repair_*`
and `rt_trim_*` cases pair a client point (`ns_pushed`, `trunc_logged`)
with the runtime point. Three client processes each run a seeded workload
(create, write, append, overwrite, truncate up and down, rename over files
and across directories, unlink of open files, link, mkdir, rmdir, fsync,
fsyncdir, open, close, write through a handle) and log every op as begun
and acknowledged with write(2). The checker regenerates the ops from the
seed and requires the observed subtree to equal the model after some
prefix L with lo <= L <= begun (lo = acknowledged ops in mode a; the ops
an acknowledged fsync/fsyncdir made durable otherwise): names, link
structure, nlink and sizes exactly; every byte equal to the model's, zero,
or a byte an op after the prefix wrote at that offset; and every byte of a
file fsynced with no later data change exactly. A short fresh workload
must then run. Each case prints its seed; `SFS_CRASH_SEED`,
`SFS_CRASH_CASES` and `SFS_CRASH_OPS` reproduce it exactly.

**fsck** (run by the checker after every recovery):
- `View::Fsck`: live entries naming a missing inode or one of another type,
  file nlink against the live entries naming it, inodes no entry reaches
  and no handle holds, broken directory lists, `hw_ < size_`;
- data pages: a stored page wholly past a file's size, or nonzero stored
  bytes past the size in its last page, that no pending trim or unknown
  extent covers;
- leaked data tags: an enumerated `sfs/<pool>/<id>` tag whose inode is not
  held, once the frees are durable and ran;
- the durable image: superblock, checkpoint parts and journal chunks read
  through the core as recovery reads them, with journal seq gaps reported,
  then rebuilt in a private segment and checked with `View::Fsck`.
The image and the data live in the core's own formats, so fsck needs a
running core pool; it does not need the single_fs pool to be healthy.

### 2.6 Power loss

SIGKILL loses process memory only: an acknowledged `PutBlob`, `DelBlob` or
`DelTag` is in the core's WAL (written with write(2)) and survives. Power
loss also loses every storage write not yet fsynced. single_fs relies on
exactly one primitive for that: `SyncTag` returns only after the tag's data
and the core's metadata are durable. The rules of 2.3 are stated in terms of
it. The core does not currently provide it in every case (core issues
found in milestone 4, to be filed: SyncTag ignores a failed WAL fsync, the WAL has no
record checksums and keeps appending after a torn tail, the allocator log
can make a free durable ahead of the blob's delete record, and a DelBlob
racing a PutBlob is resurrected at replay). Until those are fixed in the
core, single_fs's power-loss guarantees are only as strong as SyncTag's.

To run the core under a syscall recorder, the bdev's I/O path must be
interposable: `CLIO_BDEV_AIO=posix` selects glibc POSIX AIO (whose helper
threads call pwrite inside libc, invisible to LD_PRELOAD) and
`CTP_POSIX_AIO_DIRECT=0` drops the O_DIRECT descriptors. A synchronous
pread/pwrite backend does not exist yet; the place to add one is a new
`AsyncIoBackend` value chosen in `OpenBackingFile`.

## 3. hash_fs

### 3.1 Placement

- entry `(parent, name)` → instance `hash(parent, name) % N`
- new inode → the instance of its entry, so create touches one instance
- existing inode → the instance in its id

The hash is FNV-1a over the parent id's 8 bytes and the name, modulo N:
fixed so every node and process places alike. Instance k is node k on a
cluster; the global root is instance 0's root directory (`RootInodeId(0)`),
and every other instance holds its fragment of it under an anchor.
`hash_fs::Client` (context-transfer-engine/hash_fs) composes the primitives:
the instance on this node through shared memory, the others through
`NsOpTask`; readdir asks every instance in parallel and merges.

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
   port the caches of 3.6. *In progress:* primitives, anchors, NsOpTask,
   instance numbers and the hash_fs client (lookup, create, mkdir, unlink,
   readdir, chmod/chown/utimens) are done; remaining are the data path
   (a file's data and size at its inode's instance), the FUSE backend, a
   multi-node run of the suite, and the caches.
5. rmdir seal and rename intent protocols; crash tests.
6. Replication, failover and the fault/safe suites.

## 6. Open items

- **Unlinked-but-open files: done in milestone 3** (section 2.3.1).
- **Crash points: done in milestone 4** (section 2.5).
- **Concurrent writers: done in milestone 4** (#1441, section 2.3).
- **A write racing a truncate of the same file: done.** Writes inside the
  size still take no lock. Each inode counts its applied shrinks
  (`Inode::shrinks_`, unlogged). A write reads the count with the size and
  again after its puts; if a shrink ran in between, its cleanup may have
  come before a put landed, so the write widens `hw_` to cover its range
  under the size lock (`View::CoverWrite`) and the next growth cleans it.
  The widening is not logged: a restart marks every bound unknown, a live
  rebuild marks the bound of every open file unknown, and releasing a dead
  client's open handles marks those files unknown (it may have died between
  a put and its widening). Test: `test_sfs_persist` "a write racing a
  truncate leaves no stale bytes" (a hook runs the truncate between the
  write's size check and its put).
- **Destroy vs. a suspended drain: done.** Destroy stops new drains and
  namespace ops, waits for the ones inside the segment, journals and syncs
  what the ring holds, then unmaps.
- **pid reuse:** liveness checks of lock holders compare pids only; the
  existing module also checks the process start time.
- **Superblock fallback: done.** The checkpoint before the current one, and
  the journal after it, are kept until the next checkpoint; recovery falls
  back to the older superblock copy when the newer one's checkpoint is
  missing or fails its check. The journal is read by listing its chunks and
  requiring the record SEQUENCE to be contiguous from the checkpoint on
  (chunk numbers may have gaps: a chunk every record of which a checkpoint
  covers is deleted). Recovery deletes checkpoint parts and chunks a crash
  mid-cleanup left behind.
- **Table capacity:** every table (inodes, entries, targets, xattrs, size
  locks, opens, records) is a fixed open-addressing array sized at format
  time; a full table is ENOSPC. Moving them onto a growable shared-memory
  map with per-bucket timed locks is planned.
- **Runtime crash:** ring records never journaled are lost (allowed: not
  fsynced).
- **Power loss:** bounded by the core's SyncTag (section 2.6).
