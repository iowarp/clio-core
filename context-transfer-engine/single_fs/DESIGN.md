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

The runtime drains the op log in the background into a journal kept as CTE
blobs on the local core pool (`sfs/journal`, append-only chunks), and
periodically writes a checkpoint of both tables (`sfs/ckpt`). After a crash
it rebuilds the segment from the last checkpoint plus the journal after it.

- `fsync(file)`: data pages durable at the core, then the journal up to the
  file's last change.
- `fsync(dir)`: the journal up to the directory's last change.
- Changes not yet journaled may be lost in a crash, as POSIX allows.

### 2.2.1 Repair after a client dies holding the writer lock

The runtime freezes the lock and sweeps the tables: entries whose parent or
child inode is gone are dropped, inodes no entry names are freed, file link
counts are recounted from the entries, and orphaned symlink-target and xattr
slots are cleared, repeated until nothing changes.

This derives link counts from local entries, which is only true on one
node. Under hash_fs an inode's entries can live on other instances, so
before milestone 4 the sweep must keep `nlink` as the authority (changed only
by `InodeLink`) and free nothing on that basis. Open gap for milestone 2: a
writer that dies after its change is consistent but before its op record is
written leaves a change the journal never sees.

### 2.3 Data path

Reads and writes go straight to the core (`AsyncPutBlob`/`AsyncGetBlob` on
the file's tag), as the current module does. `O_APPEND` on one node: take
the inode's append lock in the segment, read the size, write, raise the size.
Truncate shrinks the size and drops whole pages past it.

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
