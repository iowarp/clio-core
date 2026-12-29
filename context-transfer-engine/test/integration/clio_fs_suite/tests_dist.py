"""Cross-node namespace / data coherence and concurrency at N nodes.

Every node mounts the same clio-fs namespace.  The contract tested is the
one NFS-class filesystems give: close-to-open data consistency, and
namespace changes visible on every other node within the attribute-cache
TTL (CLIO_FUSE_ATTR_CACHE_S, default 1 s).  Staleness beyond
VIS_TIMEOUT is a failure; staleness inside it is reported as a metric.
"""

import os
import random
import re
import shlex
import threading
import time

from cluster import parallel, sh
from suite import TestUnsupported, test

MiB = 1 << 20
VIS_TIMEOUT = 5.0


def _vis(ctx, i, fn, what):
  """Wait for fn() to hold on node i; fail after VIS_TIMEOUT."""
  done, info, dt = ctx.eventually(fn, timeout=VIS_TIMEOUT)
  ctx.check(done, f'node{i}: {what} not visible after {VIS_TIMEOUT}s: {info}')
  key = f'max_stale_s_{what.split()[0]}'
  ctx.metrics[key] = round(max(ctx.metrics.get(key, 0), dt), 2)


def tag_index_names(ctx, i, rx):
  """CTE tag names matching rx, as node i's cte_search --tag-query sees them
  (the cluster-wide search).  Returns (set, err)."""
  cmd = (f'{ctx.cl.env_prefix()} {ctx.cl.bin_dir}/cte_search '
         f'{shlex.quote(rx)} --tag-query')
  rc, out = sh(ctx.hosts[i], cmd, timeout=60)
  if rc != 0:
    return None, out[-500:]
  pat = re.compile(rx)  # the output also carries the client's log lines
  return {l.strip() for l in out.splitlines() if pat.match(l.strip())}, None


def _tags_match(ctx, i, rx, want, what, timeout=5):
  """Require node i's tag search for rx to equal want.  A namespace
  operation changes its CTE tag names before it returns, so there is no
  grace period beyond a few seconds of slack (unless a node was down)."""
  last = {}

  def f():
    got, err = tag_index_names(ctx, i, rx)
    last['got'], last['err'] = got, err
    return got == want, None
  done, _, dt = ctx.eventually(f, timeout=timeout, period=0.5)
  got = last['got'] or set()
  ctx.check(done, f'node{i} tag names {what}: '
                  f'{len(want - got)}/{len(want)} missing, '
                  f'{len(got - want)} extra; missing '
                  f'{sorted(want - got)[:8]} extra {sorted(got - want)[:8]}'
                  f'{" err " + last["err"] if last["err"] else ""}')
  key = 'max_tag_lag_s'
  ctx.metrics[key] = round(max(ctx.metrics.get(key, 0), dt), 2)


@test('xnode_create_visible', 'dist', min_nodes=2)
def t_create_vis(ctx):
  """File written+closed on node k is readable, byte-exact, on every node."""
  n = len(ctx.hosts)
  for k in range(n):
    ctx.ok(k, 'write_file', path=ctx.p(f'from{k}'), size=3 * MiB + k,
           seed=k + 1)
  for i in range(n):
    for k in range(n):
      p = ctx.p(f'from{k}')

      def f(i=i, p=p, k=k):
        r = ctx.call(i, 'verify_file', path=p, size=3 * MiB + k, seed=k + 1)
        return (r['ok'] and r['ret']['ok']), r.get('ret') or r.get('err')
      _vis(ctx, i, f, f'create from{k}')


@test('xnode_overwrite_close_to_open', 'dist', min_nodes=2)
def t_c2o(ctx):
  """Writer rewrites a file 30x; after each close, readers see that version."""
  n = len(ctx.hosts)
  p = ctx.p('ver')
  for v in range(30):
    w = v % n
    size = random.Random(v).randrange(1, 3 * MiB)
    ctx.ok(w, 'write_file', path=p, size=size, seed=1000 + v)
    for i in range(n):
      if i == w:
        continue
      r = ctx.call(i, 'verify_file', path=p, size=size, seed=1000 + v)
      if not (r['ok'] and r['ret']['ok']):
        # Allow attr-cache staleness on size, then require exactness.
        def f(i=i, size=size, v=v):
          rr = ctx.call(i, 'verify_file', path=p, size=size, seed=1000 + v)
          return rr['ok'] and rr['ret']['ok'], rr.get('ret') or rr.get('err')
        done, info, dt = ctx.eventually(f, timeout=VIS_TIMEOUT)
        ctx.check(done, f'v{v}: node{i} reads stale/corrupt data after '
                        f'writer node{w} closed: {info}')
        ctx.note(f'v{v} node{i} needed {dt:.2f}s (first read: '
                 f'{r.get("ret") or r.get("err")})')


@test('xnode_open_reader_sees_changes', 'dist', min_nodes=2)
def t_open_reader(ctx):
  """A file that stays open on one node, with its pages in the kernel's
  cache, is overwritten in place, grown, cut and regrown on another. After
  each close there the open descriptor reads the new bytes: the kernel no
  longer notices by itself (#1814), the filesystem has to say so. The second
  round's reader has the file open for writing as well and wrote to it."""
  size = 2 * MiB
  bad = []
  for writes in (False, True):
    p = ctx.p(f'held{int(writes)}')
    ctx.ok(0, 'write_file', path=p, size=size, seed=1)
    h = ctx.ok(1, 'open', path=p, flags='rw' if writes else 'r')

    def look(step, off, length, seed):
      for _ in range(2):  # from the filesystem, then from the cache
        m = ctx.ok(1, 'fpread_verify', h=h, off=off, length=length, seed=seed)
        if m:
          bad.append((step, 'own writes' if writes else 'read only', m))

    look('first', 0, size, 1)
    if writes:
      ctx.ok(1, 'fpwrite', h=h, off=MiB, length=5000, seed=7)
      ctx.ok(1, 'fsync', h=h)
      look('own', MiB, 5000, 7)
    for v in range(2, 12):
      w = ctx.ok(0, 'open', path=p, flags='rw')
      ctx.ok(0, 'fpwrite', h=w, off=100, length=MiB // 2, seed=v)
      ctx.ok(0, 'close', h=w)
      look(f'overwrite {v}', 100, MiB // 2, v)
    if writes:
      look('own after others', MiB, 5000, 7)
    w = ctx.ok(0, 'open', path=p, flags='rw')
    ctx.ok(0, 'fpwrite', h=w, off=size, length=10000, seed=20)
    ctx.ok(0, 'close', h=w)
    look('grown', size, 10000, 20)
    ctx.ok(0, 'truncate', path=p, size=1000)
    st = ctx.ok(1, 'fstat', h=h)['size']
    if st != 1000:
      bad.append(('cut', st))
    ctx.ok(0, 'truncate', path=p, size=size)
    got = ctx.ok(1, 'fpread_hex', h=h, off=4096, length=8192)
    if got.strip('0') or len(got) != 2 * 8192:
      bad.append(('regrown', got[:32], len(got)))
    ctx.ok(1, 'close', h=h)
  ctx.check(not bad, f'an open file showed old bytes: {bad[:4]}')


@test('xnode_read_after_write_shared', 'dist', min_nodes=2)
def t_read_after_write_shared(ctx):
  """Two nodes have a file open for writing, and one of them holds writes of
  it that it has not synced. A write the other one makes and gets back is
  what the first one reads right after, though no node has synced it: the
  page's owner may still hold it in its cache (#1815)."""
  pages, rounds = 200, 8  # one round alone missed the bug 1 time in 4
  bad = []
  for rnd in range(rounds):
    p = ctx.p(f'raw{rnd}')
    ctx.ok(1, 'write_file', path=p, size=0, seed=1)
    ctx.ok(1, 'truncate', path=p, size=(pages + 1) * MiB)
    mine = ctx.ok(1, 'open', path=p, flags='rw')
    ctx.ok(1, 'fpwrite', h=mine, off=pages * MiB, length=5000, seed=3)
    w = ctx.ok(0, 'open', path=p, flags='rw')
    rd = ctx.ok(1, 'open', path=p, flags='rw')
    for i in range(pages):
      off = i * MiB + 8192
      ctx.ok(0, 'fpwrite', h=w, off=off, length=49152, seed=100 + i)
      m = ctx.ok(1, 'fpread_verify', h=rd, off=off, length=49152, seed=100 + i)
      if m:
        bad.append((rnd, i, m))
      ctx.ok(1, 'fpwrite', h=mine, off=pages * MiB, length=5000, seed=4 + i)
    for h, node in ((w, 0), (rd, 1), (mine, 1)):
      ctx.ok(node, 'close', h=h)
  ctx.check(not bad, f'{len(bad)} of {rounds * pages} completed writes were '
                     f'not seen by the other node: {bad[:3]}')


@test('xnode_own_writes_survive_page_drops', 'dist', min_nodes=2)
def t_own_writes_survive_page_drops(ctx):
  """Another node keeps writing other pages of a file, so this node's mount
  keeps dropping the file's cached pages. A drop that hits a page whose write
  is still on its way must not leave the old bytes in the cache (#1814)."""
  p = ctx.p('own')
  pages, secs = 16, 40
  ctx.ok(0, 'write_file', path=p, size=4 * pages * 4096, seed=1)
  out = {}

  def spin():
    time.sleep(2)  # the first opens come first: they go through the cache
    out['others'] = ctx.ok(1, 'spin_pages', path=p, first=2 * pages,
                           count=pages, secs=secs - 4, timeout=secs + 60)

  t = threading.Thread(target=spin)
  t.start()
  r = ctx.ok(0, 'reread_own', path=p, secs=secs, pages=pages,
             timeout=secs + 60)
  t.join()
  ctx.note(f'{r["writes"]} own writes, {out.get("others")} by the other node, '
           f'{r["n_old"]} read back old for a moment')
  ctx.check(out.get('others', 0) > 0, 'the other node wrote nothing')
  ctx.check(not r['reader_errors'], f'readers failed: {r}')
  ctx.check(not r['stuck'], f'completed writes stayed invisible to their own '
                            f'node: {r}')


@test('xnode_writers_share_a_page', 'dist', min_nodes=2)
def t_writers_share_a_page(ctx):
  """Every node keeps overwriting its own 64-byte records of the same two
  pages. No completed write may be undone by a neighbour's, and each node
  sees its own at once; at the end every node reads everybody's last ones."""
  n, secs = len(ctx.hosts), 30
  for rnd in range(3):
    p = ctx.p(f'page{rnd}')
    ctx.ok(0, 'write_file', path=p, size=2 * 4096, seed=1)
    out = {}

    def write(i):
      out[i] = ctx.ok(i, 'share_page', path=p, who=i, n=n, secs=secs,
                      seed=rnd, timeout=secs + 60)
    ctx.each(write)
    last = [[i, rec, gen] for i in out for rec, gen in out[i]['last']]
    ctx.note(f'writes {[out[i]["writes"] for i in sorted(out)]}, read back '
             f'old for a moment {[out[i]["n_old"] for i in sorted(out)]}')
    for i in range(n):
      ctx.check(not out[i]['reader_errors'], f'readers failed on node{i}')
      ctx.check(not out[i]['stuck'], f'completed writes stayed invisible to '
                                     f'their own node{i}: {out[i]["stuck"]}')
      bad = ctx.ok(i, 'check_shared_page', path=p, last=last)
      ctx.check(not bad, f'node{i} misses {len(bad)} of {len(last)} last '
                         f'writes [writer, record, write, found]: {bad[:6]}')


@test('xnode_mapped_writers', 'dist', min_nodes=2)
def t_mapped_writers(ctx):
  """Every node stores into its own pages of one file through a shared mapping
  and msyncs, while the others' stores keep dropping its cached pages. No
  synced store may be lost.

  Stores of two nodes into the same page are only noted: the kernel writes
  whole pages back, so the later one takes the page, as on any filesystem
  without a page lock across nodes."""
  n, secs = len(ctx.hosts), 30
  for by_page in (True, False):
    p, pages = ctx.p(f'map{int(by_page)}'), 4 * n if by_page else 2
    ctx.ok(0, 'write_file', path=p, size=pages * 4096, seed=1)
    out = {}

    def store(i):
      out[i] = ctx.ok(i, 'share_mapped', path=p, who=i, n=n, secs=secs,
                      pages=pages, by_page=by_page, timeout=secs + 60)
    ctx.each(store)
    last = [[i, rec, gen] for i in out for rec, gen in out[i]['last']]
    bad = {i: ctx.ok(i, 'check_shared_page', path=p, last=last)
           for i in range(n)}
    ctx.note(f'{"own pages" if by_page else "same pages"}: stores '
             f'{[out[i]["writes"] for i in range(n)]}, read back old for a '
             f'moment {[out[i]["n_old"] for i in range(n)]}, last stores '
             f'missing {[len(bad[i]) for i in range(n)]} of {len(last)}')
    if not by_page:
      continue
    for i in range(n):
      ctx.check(not out[i]['reader_errors'], f'readers failed on node{i}')
      ctx.check(not out[i]['stuck'], f'synced stores stayed invisible to '
                                     f'their own node{i}: {out[i]["stuck"]}')
      ctx.check(not bad[i], f'node{i} misses {len(bad[i])} of {len(last)} last '
                            f'stores [writer, record, store, found]: '
                            f'{bad[i][:6]}')


@test('xnode_unlink_rename_visible', 'dist', min_nodes=2)
def t_unlink_rename(ctx):
  """unlink / rename / mkdir / rmdir on node A are seen on node B."""
  n = len(ctx.hosts)
  for a in range(n):
    b = (a + 1) % n
    f1, f2 = ctx.p(f'u{a}'), ctx.p(f'r{a}')
    ctx.ok(a, 'write_file', path=f1, size=100, seed=a)
    _vis(ctx, b, lambda: (ctx.call(b, 'exists', path=f1).get('ret') is True,
                          None), 'create')
    ctx.ok(a, 'rename', src=f1, dst=f2)
    _vis(ctx, b, lambda: (ctx.call(b, 'exists', path=f1).get('ret') is False
                          and ctx.call(b, 'exists', path=f2).get('ret')
                          is True, ctx.call(b, 'listdir', path=ctx.dir)
                          .get('ret')), 'rename')
    r = ctx.call(b, 'verify_file', path=f2, size=100, seed=a)
    ctx.check(r['ok'] and r['ret']['ok'], f'renamed data on node{b}: {r}')
    ctx.ok(a, 'unlink', path=f2)
    _vis(ctx, b, lambda: (ctx.call(b, 'exists', path=f2).get('ret') is False,
                          None), 'unlink')
    d = ctx.p(f'd{a}')
    ctx.ok(a, 'mkdir', path=d)
    _vis(ctx, b, lambda: (ctx.call(b, 'exists', path=d).get('ret') is True,
                          None), 'mkdir')
    ctx.ok(b, 'write_file', path=f'{d}/child', size=5, seed=1)
    ctx.err(a, 'rmdir', 'ENOTEMPTY', path=d)
    ctx.ok(b, 'unlink', path=f'{d}/child')
    # node A must be able to rmdir as soon as B's unlink returned.
    r = ctx.call(a, 'rmdir', path=d)
    if not r['ok']:
      done, info, dt = ctx.eventually(
          lambda: (ctx.call(a, 'rmdir', path=d)['ok'], None),
          timeout=VIS_TIMEOUT)
      ctx.check(done, f'node{a} rmdir after node{b} emptied dir: {r["err"]}')
      ctx.note(f'rmdir after remote unlink needed {dt:.2f}s ({r["err"]})')


@test('xnode_listing_exact', 'dist', min_nodes=2)
def t_listing_exact(ctx):
  """A name created, renamed or removed on one node is in (or gone from) a
  listing on every other node as soon as the change returns -- no retry --
  while those nodes keep the directory's attributes cached. (Only the
  directory's own mtime and size may lag, by at most one lease: a change to
  its entries does not wait for other daemons to drop those.)"""
  n = len(ctx.hosts)
  d = ctx.p('lx')
  ctx.ok(0, 'mkdir', path=d)
  for r in range(24):
    w = r % n
    for i in range(n):  # every node caches the directory's attributes
      ctx.ok(i, 'stat', path=d)
      ctx.ok(i, 'listdir', path=d)
    a, b = f'{d}/n{r}', f'{d}/m{r}'
    ctx.ok(w, 'write_file', path=a, size=10, seed=r)
    for i in range(n):
      got = ctx.ok(i, 'listdir', path=d)
      ctx.check(f'n{r}' in got, f'round {r}: node{i} lists {sorted(got)} '
                                f'right after node{w} created n{r}')
    ctx.ok(w, 'rename', src=a, dst=b)
    for i in range(n):
      got = ctx.ok(i, 'listdir', path=d)
      ctx.check(f'm{r}' in got and f'n{r}' not in got,
                f'round {r}: node{i} lists {sorted(got)} right after node{w} '
                f'renamed n{r} to m{r}')
    if r % 2 == 0:
      ctx.ok(w, 'unlink', path=b)
      for i in range(n):
        got = ctx.ok(i, 'listdir', path=d)
        ctx.check(f'm{r}' not in got, f'round {r}: node{i} still lists m{r} '
                                      f'after node{w} removed it')


@test('xnode_readdir_union', 'dist', min_nodes=2, timeout=1800)
def t_readdir_union(ctx):
  """All nodes create 1000 files each in ONE dir; every node lists all."""
  n = len(ctx.hosts)
  per = 1000
  d = ctx.p('shared')
  ctx.ok(0, 'mkdir', path=d)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=d).get('ret'),
                            None), 'mkdir')
  t0 = time.time()
  rs = ctx.all_nodes('create_many', dirpath=d, prefix='', count=per,
                     size=0, timeout=1500)
  dt = time.time() - t0
  # prefix must differ per node: redo with node-specific prefixes.
  ctx.check(all(r['ok'] for r in rs), f'create_many: {rs}')
  ctx.each(lambda i: ctx.ok(i, 'create_many', dirpath=d, prefix=f'n{i}_',
                            count=per, timeout=1500))
  dt = time.time() - t0
  ctx.metrics['creates_per_s_aggregate'] = round(2 * n * per / dt)
  want = n * per + per  # node-specific + the shared-name set (0..per-1)
  for i in range(n):
    def f(i=i):
      c = ctx.call(i, 'scandir_count', path=d, timeout=300)
      return c.get('ret') == want, c.get('ret')
    _vis(ctx, i, f, 'readdir')
  ctx.ok(n - 1, 'rmtree', path=d, timeout=1500)
  for i in range(n):
    _vis(ctx, i, lambda i=i: (ctx.call(i, 'exists', path=d).get('ret')
                              is False, None), 'rmtree')


@test('xnode_fstat_after_write', 'dist', min_nodes=2, timeout=900)
def t_fstat_after_write(ctx):
  """A file written in chunks reports every byte to fstat before close and
  to stat after it, under concurrent writers, while its inode's home is
  usually another node (#1452: git's index recorded a stale size)."""
  for rnd in range(3):
    d = ctx.p(f'fw{rnd}')
    r = ctx.ok(0, 'fstat_after_write', dirpath=d, procs=8, count=300,
               seed=rnd, timeout=600)
    ctx.check(r['nbad'] == 0,
              f'{r["nbad"]} of {r["files"]} sizes stale, e.g. {r["bad"][:5]}')
    ctx.ok(0, 'rmtree', path=d, timeout=600)


@test('xnode_attr_ack_third_store', 'dist', min_nodes=3, timeout=900)
def t_attr_ack_third_store(ctx):
  """A change is on every node caching the inode when it is acknowledged,
  even when a third task ends up storing it (#1514). Each round three
  changes of one file reach its home close together: chmods from two other
  nodes around a utime from the writer. The first chmod's store is slow
  (test hook), so the utime and the second chmod both wait on it; when it
  ends, whichever looks first stores the utime's change. Right after the
  utime returns, a fourth node -- one caching the inode -- must report its
  mtime. Before the fix the utime could be acked while the other chmod was
  still storing it, and that node then reported the old mtime."""
  from suite import TestUnsupported
  import threading
  if ctx.cl.fs_backend not in ('hash', 'shm_hash'):
    raise TestUnsupported('hook in hash_fs only')
  n = len(ctx.hosts)
  d = ctx.p('ats')
  ctx.ok(0, 'mkdir', path=d)
  path = f'{d}/f'
  ctx.ok(0, 'write_file', path=path, size=10, seed=1)
  ino = ctx.ok(0, 'stat', path=path)['ino']
  if not (ino >> 32) & 0xC0000000:
    raise TestUnsupported(f'inode number {ino} carries no home')
  home = (ino >> 32) & 0xFFFF
  # The writer and the observer are both away from the home, so both get
  # the change by push; the chmods come from the other nodes.
  away = [i for i in range(n) if i != home]
  writer, observer = away[0], away[1]
  noise = [i for i in range(n) if i not in (writer, observer)]
  noise = [noise[0], noise[-1]]  # the same node twice on 3 nodes
  ctx.note(f'file homed on node{home}: writer node{writer}, observer '
           f'node{observer}, chmods from nodes {noise}')
  delay_us = 600000
  for h in ctx.hosts:
    ctx.cl.arm_inode_flush_delay(h, ino, delay_us)
  time.sleep(1.5)  # the hook reads its file every 0.5 s
  stale, rounds = [], 30
  try:
    for r in range(rounds):
      ctx.ok(observer, 'stat', path=path)  # caches the inode there
      want = (1700000000 + r) * 10 ** 9
      res = {}

      def chmod(i, after_s, key):
        time.sleep(after_s)
        res[key] = ctx.a(i).call('chmod', timeout=60, path=path, mode=0o644)

      ts = [threading.Thread(target=chmod, args=(noise[0], 0.0, 'c1')),
            threading.Thread(target=chmod, args=(noise[1], 0.25, 'c2'))]
      for t in ts:
        t.start()
      time.sleep(0.12)
      ctx.ok(writer, 'utime', path=path, atime_ns=want, mtime_ns=want)
      got = ctx.ok(observer, 'stat', path=path)['mtime_ns']
      if got != want:
        stale.append([r, got, want])
      for t in ts:
        t.join()
      for key, v in res.items():
        ctx.check(v.get('ok'), f'round {r}: chmod {key}: {v.get("err")}')
  finally:
    for h in ctx.hosts:
      ctx.cl.disarm_inode_flush_delay(h)
  ctx.metrics['stale_rounds'] = len(stale)
  ctx.check(not stale, f'{len(stale)} of {rounds} utimes acked before node'
                       f'{observer} (caching the inode) had them, e.g. '
                       f'[round, mtime seen, mtime set] {stale[:4]}')


def _dir_block_left(ctx, inos):
  """Directory-block blobs ('d.0') still stored for removed directories.

  A directory's tag id is its packed inode number (st_ino): major in the high
  32 bits, minor in the low. cte_search --blob-info reports the blob's
  primary ('primary rc=0 total_size=N' when it exists).

  @param ctx the test context
  @param inos st_ino of every removed directory
  @return (list of 'major.minor' tags whose d.0 still exists, error text)
  """
  tags = ','.join(f'{i >> 32}.{i & 0xffffffff}' for i in inos) + ','
  cmd = (f'{ctx.cl.env_prefix()} {ctx.cl.bin_dir}/cte_search {tags} d.0 '
         '--blob-info')
  rc, out = sh(ctx.hosts[0], cmd, timeout=900)
  if rc != 0:
    return None, out[-500:]
  if out.count('\nT ') + out.startswith('T ') < len(inos):
    return None, f'probe answered fewer than {len(inos)} tags: {out[-300:]}'
  left = []
  for line in out.splitlines():
    m = re.match(r'T (\S+) primary rc=(\d+) total_size=(\d+)', line.strip())
    if m and m.group(2) == '0' and int(m.group(3)) > 0:
      left.append(m.group(1))
  return left, None


@test('xnode_rmdir_leaves_no_block', 'dist', min_nodes=2, timeout=2400)
def t_rmdir_leaves_no_block(ctx):
  """Directories removed right after being filled leave no block blob behind
  (#1451: the background image writer wrote a removed directory's image
  after its tag was purged, and read it mid-deletion)."""
  n = len(ctx.hosts)
  inos = []
  for rnd in range(3):
    rs = ctx.each(lambda i: ctx.call(i, 'dir_churn',
                                     dirpath=ctx.p(f'c{rnd}_{i}'), ndirs=150,
                                     nfiles=6, timeout=900))
    ctx.check(all(r['ok'] for r in rs),
              f'round {rnd}: churn errors {[r for r in rs if not r["ok"]]}')
    for r in rs:
      inos += r['ret']['inos']
  time.sleep(10)  # several background image sweeps
  left, err = _dir_block_left(ctx, inos)
  ctx.check(err is None, f'blob probe failed: {err}')
  ctx.metrics['dirs_removed'] = len(inos)
  ctx.check(not left, f'{len(left)} of {len(inos)} removed directories '
                      f'({n} nodes) still store a block blob, e.g. {left[:6]}')


@test('xnode_excl_create_race', 'dist', min_nodes=2)
def t_excl_race(ctx):
  """O_CREAT|O_EXCL on the same name from every node: exactly one wins."""
  n = len(ctx.hosts)
  for rnd in range(20):
    p = ctx.p(f'lock{rnd}')
    rs = ctx.all_nodes('write_file', path=p, size=64, seed=rnd * 10,
                       flags='wcx')
    winners = [i for i, r in enumerate(rs) if r['ok']]
    losers = [r.get('err') for r in rs if not r['ok']]
    ctx.check(len(winners) == 1, f'round {rnd}: {len(winners)} winners '
                                 f'{winners}; losers {losers}')
    ctx.check(all('EEXIST' in (e or '') for e in losers),
              f'round {rnd}: loser errors {losers}')


@test('xnode_shared_ocreat_race', 'dist', min_nodes=2, timeout=1800)
def t_shared_ocreat(ctx):
  """IO500 ior-hard's open (#1461): 16 processes on every node
  open(O_RDWR|O_CREAT) one new name at once, 40 rounds. Every open must
  succeed and every process on every node must get the same inode.
  CLIO_SUITE_OCREAT_ROUNDS raises the count: the race that failed one run in
  93 of the benchmark needs thousands of opens to show.
  CLIO_SUITE_OCREAT_LOAD: processes per node writing at the same time."""
  d = ctx.p('oc')
  ctx.ok(0, 'mkdir', path=d)
  n = len(ctx.hosts)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=d).get('ret'),
                            None), 'mkdir')
  rounds, procs = int(os.environ.get('CLIO_SUITE_OCREAT_ROUNDS', '40')), 16
  load = int(os.environ.get('CLIO_SUITE_OCREAT_LOAD', '0'))
  gap = 0.4 if rounds <= 40 or load else 0.15
  start = time.time() + 5.0
  rs = ctx.all_nodes('shared_ocreat', dirpath=d, rounds=rounds, procs=procs,
                     start_at=start, gap_s=gap, load=load,
                     timeout=600 + rounds * gap)
  bad = [(i, r.get('err')) for i, r in enumerate(rs) if not r.get('ok')]
  ctx.check(not bad, f'shared_ocreat failed: {bad}')
  rets = [r['ret'] for r in rs]
  fails = [(i, f) for i, r in enumerate(rets) for f in r['fails']]
  ctx.check(not fails, f'{len(fails)} O_CREAT opens failed, e.g. {fails[:6]}')
  ctx.check(all(len(r['inos']) == procs for r in rets),
            f'missing process results: {[len(r["inos"]) for r in rets]}')
  split = []
  for rnd in range(rounds):
    seen = {m.get(str(rnd)) for r in rets for m in r['inos']}
    if len(seen) != 1:
      split.append((rnd, sorted(str(s) for s in seen)))
  ctx.check(not split, f'rounds where processes saw different inodes: '
                       f'{split[:5]}')


@test('xnode_ocreat_sees_the_name', 'dist', min_nodes=2, timeout=600)
def t_ocreat_sees_the_name(ctx):
  """A file is being created by one node: its name is stored, but the other
  nodes have not been told. open(O_CREAT) of that name on another node opens
  the file; from then on that node must find the name. It did not, for as
  long as the news took to reach it (12 s once, on a node that was stalled):
  one of 64 processes of IO500's ior-hard then failed with ENOENT."""
  d = ctx.p('seen')
  ctx.ok(0, 'mkdir', path=d)
  n = len(ctx.hosts)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=d).get('ret'),
                            None), 'mkdir')
  tmp = f'{ctx.cl.local_root}/ocreat_seen'
  py = ('import os, sys, time; p = sys.argv[1]; t = time.time(); '
        'os.close(os.open(p, os.O_RDWR | os.O_CREAT, 0o644)); '
        'took = time.time() - t; os.stat(p); print("ok %.1f" % took)')
  bad, held = [], 0
  for o in range(n):  # the directory's home is one of them, and sees it anyway
    c, p = (o + 1) % n, f'{d}/f{o}'
    ctx.ok(c, 'sh', cmd=f'rm -f {tmp}')
    ctx.check(not ctx.ok(o, 'exists', path=p), f'{p} exists already')
    parallel(lambda h: ctx.cl.hold_creates(h, 'untold'), ctx.hosts)
    try:
      ctx.ok(c, 'sh', cmd=f"setsid nohup bash -c 'touch {p}; echo $? > {tmp}' "
                          f"> /dev/null 2>&1 < /dev/null &")
      time.sleep(1)
      early = ctx.ok(c, 'sh', cmd=f'cat {tmp}')
      # Well within the lease of the other node's copy (10 s).
      free = threading.Timer(3, lambda: parallel(
          lambda h: ctx.cl.hold_creates(h, None), ctx.hosts))
      free.start()
      r = ctx.ok(o, 'sh', cmd=f"python3 -c '{py}' {p}")
      free.join()
    finally:
      parallel(lambda h: ctx.cl.hold_creates(h, None), ctx.hosts)
    held += early['rc'] != 0
    ctx.note(f'node{o} opens what node{c} creates: rc {r["rc"]} '
             f'{(r.get("out") or "").strip()[-160:]}')
    if r['rc'] != 0:
      bad.append(f'node{o}: {(r.get("err") or r.get("out") or "")[-300:]}')
  ctx.check(held, 'no create was held: the test itself')
  ctx.check(not bad, f'opened with O_CREAT, then not found: {bad}')


def _unlink_then_ocreat(ctx, sub, busy, overlap=False):
  """#1323: every node holds a positive dentry for 16 names, one node
  unlinks them, the next node then opens each name with
  O_WRONLY|O_CREAT|O_TRUNC inside the kernel's entry TTL (it creates them),
  and the node after it does the same once that is done (its dentries name
  the unlinked files), 50 rounds with the roles rotating. O_CREAT must
  create or open, never fail ENOENT. The opens never overlap: concurrent
  O_CREAT of one name is xnode_shared_ocreat_race's case (#1506). busy:
  every node also creates and unlinks other names in the directory.
  overlap: the first opener starts while the unlinks are still going on."""
  d = ctx.p(sub)
  ctx.ok(0, 'mkdir', path=d)
  n = len(ctx.hosts)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=d).get('ret'),
                            None), 'mkdir')
  names, rounds = 16, 50
  for k in range(names):
    ctx.ok(0, 'write_file', path=f'{d}/n{k}', size=8, seed=k)
  start = time.time() + 5.0
  rs = parallel(lambda i: ctx.a(i).call(
      'unlink_ocreat_race', timeout=300, dirpath=d, names=names,
      rounds=rounds, node=i, nodes=n, start_at=start, busy=busy,
      overlap=overlap),
      list(range(n)))
  bad = [(i, r) for i, r in enumerate(rs)
         if isinstance(r, Exception) or r.get('hang') or not r.get('ok')]
  ctx.check(not bad, f'unlink_ocreat_race failed: {bad}')
  rets = [r['ret'] for r in rs]
  ctx.metrics['opens'] = sum(r['opens'] for r in rets)
  ctx.metrics['unlinks_in_time'] = sum(r['unlinked_in_time'] for r in rets)
  fails = [(i, f) for i, r in enumerate(rets) for f in r['fails']]
  nfails = sum(r['nfails'] for r in rets)
  ctx.metrics['ocreat_fails'] = nfails
  # Failures by the name's position in each process's run of opens.
  ctx.metrics['fails_by_name'] = [sum(r.get('by_k', [0] * names)[k]
                                      for r in rets) for k in range(names)]
  ctx.check(not nfails, f'{nfails} of {ctx.metrics["opens"]} '
                        f'open(O_CREAT|O_TRUNC) failed after a remote '
                        f'unlink, e.g. {fails[:6]}')


@test('xnode_unlink_then_ocreat', 'dist', min_nodes=2, timeout=900)
def t_unlink_then_ocreat(ctx):
  """#1323: O_CREAT|O_TRUNC right after another node unlinked the name
  never fails ENOENT (see _unlink_then_ocreat)."""
  _unlink_then_ocreat(ctx, 'uoc', busy=False)


@test('xnode_unlink_then_ocreat_busy', 'dist', min_nodes=2, timeout=900)
def t_unlink_then_ocreat_busy(ctx):
  """#1323 with every node changing other names of the directory
  throughout: an unlink announced while this node's own change holds the
  directory must still not fail a later O_CREAT here."""
  _unlink_then_ocreat(ctx, 'uocb', busy=True)


@test('xnode_unlink_ocreat_overlap', 'dist', min_nodes=2, timeout=900)
def t_unlink_ocreat_overlap(ctx):
  """#1323 at its sharpest: one node unlinks names while another node,
  holding positive dentries for them, opens each with O_CREAT|O_TRUNC at
  the same time (with the busy directory churn). Either order is legal;
  ENOENT never is."""
  _unlink_then_ocreat(ctx, 'uoco', busy=True, overlap=True)


@test('xnode_shared_fsync', 'dist', min_nodes=2, timeout=1800)
def t_shared_fsync(ctx):
  """IO500 ior-hard's write phase: 16 processes on every node write
  interleaved 47008-byte records into one shared file and all fsync at once.
  Every fsync must succeed (a large backlog still draining is not a
  failure), and every record must then read back exact on another node."""
  n = len(ctx.hosts)
  p = ctx.p('hard.bin')
  procs, segs = 16, 300
  for mode in ('write', 'verify'):
    out = [None] * n

    def run(i, mode=mode, out=out):
      out[i] = ctx.ok(i, 'shared_fsync', path=p, node=i, nodes=n,
                      procs=procs, segs=segs, mode=mode, timeout=1200)
    ctx.each(run)
    if mode == 'write':
      errs = [(i, r['fsync_errs']) for i, r in enumerate(out) if r['nerr']]
      ctx.check(not errs, f'fsync failed on a shared file: {errs}')
    else:
      wrong = [(i, r['nbad'], r['bad']) for i, r in enumerate(out)
               if r['nbad']]
      ctx.check(not wrong, f'records read back wrong: {wrong}')


@test('xnode_two_writer_shared_read', 'dist', min_nodes=3, timeout=1800)
def t_two_writer_shared_read(ctx):
  """Two nodes write one shared file at once with unaligned 47008-byte
  records (on shm_hash the second node's opens can go direct I/O while the
  first node's stay buffered); a third node, which never wrote, then opens
  it buffered and must read every record of both writers exact, and so must
  each writer for the other's records."""
  p = ctx.p('two_writers.bin')
  procs, segs = 4, 200

  def write(i):
    r = ctx.ok(i, 'shared_fsync', path=p, node=i, nodes=2, procs=procs,
               segs=segs, mode='write', timeout=1200)
    ctx.check(not r['nerr'], f'node {i}: fsync failed: {r["fsync_errs"]}')
  for r in parallel(write, [0, 1]):
    if isinstance(r, Exception):
      raise r
  wrong = []
  # Node 2 reads as "node 0" (the second writer's records) and as "node 1"
  # (the first writer's); each writer reads the other's.
  for reader, as_node in ((2, 0), (2, 1), (0, 0), (1, 1)):
    r = ctx.ok(reader, 'shared_fsync', path=p, node=as_node, nodes=2,
               procs=procs, segs=segs, mode='verify', timeout=1200)
    if r['nbad']:
      wrong.append((reader, as_node, r['nbad'], r['bad']))
  ctx.check(not wrong, f'records read back wrong: {wrong}')


@test('xnode_mkdir_race', 'dist', min_nodes=2)
def t_mkdir_race(ctx):
  """mkdir of the same name from every node: exactly one succeeds."""
  for rnd in range(20):
    p = ctx.p(f'd{rnd}')
    rs = ctx.all_nodes('mkdir', path=p)
    winners = [i for i, r in enumerate(rs) if r['ok']]
    ctx.check(len(winners) == 1, f'round {rnd}: {len(winners)} mkdir winners; '
                                 f'{[r.get("err") for r in rs]}')


@test('xnode_rename_race', 'dist', min_nodes=2)
def t_rename_race(ctx):
  """Every node renames its own file onto one target: the target ends up as
  exactly one intact source file and every source is gone."""
  n = len(ctx.hosts)
  for rnd in range(10):
    tgt = ctx.p(f'tgt{rnd}')
    for i in range(n):
      ctx.ok(i, 'write_file', path=ctx.p(f's{rnd}_{i}'), size=4096 + i,
             seed=rnd * 100 + i)
    rs = ctx.each(lambda i: ctx.call(i, 'rename', src=ctx.p(f's{rnd}_{i}'),
                                     dst=tgt))
    ctx.check(all(r['ok'] for r in rs), f'rename errors {rs}')
    st = ctx.ok(0, 'stat', path=tgt)
    i = st['size'] - 4096
    ctx.check(0 <= i < n, f'target size {st["size"]} matches no source')
    v = ctx.ok(0, 'verify_file', path=tgt, size=4096 + i, seed=rnd * 100 + i)
    ctx.check(v['ok'], f'target content is torn/mixed: {v}')
    left = [x for x in ctx.ok(0, 'listdir', path=ctx.dir)
            if x.startswith(f's{rnd}_')]
    ctx.check(not left, f'sources survived rename: {left}')


@test('xnode_shared_file_disjoint', 'dist', min_nodes=2, timeout=1800)
def t_shared_disjoint(ctx):
  """N-1 shared file: node i writes stripes i, i+N, ... (1 MiB + odd sizes);
  after all close, every node reads the whole file byte-exact."""
  n = len(ctx.hosts)
  p = ctx.p('shared.bin')
  ctx.ok(0, 'write_file', path=p, size=0, seed=0)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=p).get('ret'),
                            None), 'create')
  for stripe in (MiB, 777 * 1024 + 3, 4096):
    count = 16 * n
    seed = stripe

    def writer(i):
      h = ctx.ok(i, 'open', path=p, flags='rw')
      for s in range(i, count, n):
        ctx.ok(i, 'fpwrite', h=h, off=s * stripe, length=stripe, seed=seed)
      ctx.ok(i, 'fsync', h=h)
      ctx.ok(i, 'close', h=h)
    ctx.each(writer)
    total = count * stripe

    def reader(i):
      def f():
        r = ctx.call(i, 'verify_file', path=p, size=total, seed=seed)
        return r['ok'] and r['ret']['ok'], r.get('ret') or r.get('err')
      _vis(ctx, i, f, f'shared stripe={stripe}')
    ctx.each(reader)
    ctx.ok(0, 'truncate', path=p, size=0)


@test('xnode_append_many_writers', 'dist', min_nodes=2)
def t_xappend(ctx):
  """O_APPEND from every node concurrently: every record lands exactly once,
  each writer's records in its own order, and every node reads the same
  file."""
  n = len(ctx.hosts)
  p = ctx.p('journal')
  ctx.ok(0, 'write_file', path=p, size=0, seed=0)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=p).get('ret'),
                            None), 'create')
  per = 2000
  res = {}

  def app(i):
    res[i] = ctx.ok(i, 'append_records', timeout=600, path=p, writer=i,
                    count=per)
  t0 = time.time()
  ctx.each(app)
  ctx.metrics['appends_per_s'] = round(n * per / (time.time() - t0))
  acked = {i: runs_to_set(res[i]['acked']) for i in range(n)}
  for i in range(n):
    ctx.check(res[i]['nfail'] == 0 and res[i]['close_err'] is None,
              f'node{i} append failures: {res[i]["fails"][:3]} '
              f'close: {res[i]["close_err"]}')
  for i in range(n):
    check_records(ctx, i, p, acked, {})


def runs_to_set(runs):
  """[[first, last], ...] -> set of ints."""
  out = set()
  for a, b in runs:
    out.update(range(a, b + 1))
  return out


def check_records(ctx, i, path, acked, maybe, reclen=64, zeros_ok=False):
  """Node i reads an append_records file: whole records only, each writer's
  records in its own order and at most once, every `acked` record present,
  and nothing but acked or 'maybe' writes. zeros_ok tolerates zero-filled
  records (writes lost in a crash before they were fsync'd)."""
  r = ctx.ok(i, 'scan_records', timeout=600, path=path, reclen=reclen)
  zero = sum(b - a for a, b in r.get('zero_runs', [])) // reclen
  if zeros_ok and zero:
    ctx.metrics[f'node{i}_zero_records'] = zero
    ctx.check(r['tail'] == 0 and r['nonzero_bad'] == 0,
              f'node{i}: garbage (non-zero) records at {r["bad"][:5]}')
  else:
    ctx.check(r['tail'] == 0 and not r['bad'],
            f'node{i}: torn/garbage records at {r["bad"][:5]} '
            f'(tail {r["tail"]} bytes, size {r["size"]}, zero runs '
            f'{r.get("zero_runs")}, first bad '
            f'{bytes.fromhex(r["bad_sample"])[:40]!r})')
  for w, want in acked.items():
    got = r['by_writer'].get(str(w), [])
    viol = [j for j in range(len(got) - 1) if got[j] >= got[j + 1]]
    ctx.check(not viol,
              f'node{i}: writer {w} records out of order or duplicated '
              f'({len(viol)} times; first at #{viol[0] if viol else 0}: '
              f'{got[max(0, viol[0] - 3):viol[0] + 4] if viol else []}; '
              f'{len(got)} records, {len(got) - len(set(got))} duplicates)')
    missing = want - set(got)
    ctx.check(not missing, f'node{i}: writer {w} lost {len(missing)} '
                           f'acknowledged appends, e.g. {sorted(missing)[:5]}')
    extra = set(got) - want - maybe.get(w, set())
    ctx.check(not extra, f'node{i}: writer {w} has {len(extra)} records it '
                         f'never wrote, e.g. {sorted(extra)[:5]}')
  return r


@test('xnode_append_burst', 'dist', min_nodes=2, timeout=1800)
def t_xappend_burst(ctx):
  """Several writers per node O_APPEND small records to one file at full
  speed (deferred appends batch at the file's home)."""
  n = len(ctx.hosts)
  p = ctx.p('burst')
  ctx.ok(0, 'write_file', path=p, size=0, seed=0)
  _vis(ctx, n - 1, lambda: (ctx.call(n - 1, 'exists', path=p).get('ret'),
                            None), 'create')
  per = 5000
  res = {}

  def app(i):
    res[i] = ctx.ok(i, 'append_records', timeout=900, path=p, writer=i,
                    count=per, reclen=128)
  t0 = time.time()
  ctx.each(app)
  dt = time.time() - t0
  ctx.metrics['appends_per_s'] = round(n * per / dt)
  ctx.metrics['append_MiB_per_s'] = round(n * per * 128 / dt / (1 << 20), 2)
  acked = {i: runs_to_set(res[i]['acked']) for i in range(n)}
  for i in range(n):
    ctx.check(res[i]['nfail'] == 0, f'node{i}: {res[i]["fails"][:3]}')
  check_records(ctx, n - 1, p, acked, {}, reclen=128)


@test('append_then_truncate', 'dist', min_nodes=2)
def t_append_then_truncate(ctx):
  """Appends whose write(2) returned come before a later truncate, as on
  ext4: an O_APPEND file written and then truncated (by path, and through
  the same descriptor) before it is closed keeps none of the truncated
  appends -- merged after the truncate they would reappear past the cut."""
  n = len(ctx.hosts)
  for i in range(n):
    p = ctx.p(f'at{i}')
    ctx.ok(i, 'write_file', path=p, size=0, seed=0)
    # By path from the same node, then ftruncate on the appending fd; then
    # one more append, which lands at the new end.
    code = (f"import os; fd=os.open({p!r}, os.O_WRONLY|os.O_APPEND); "
            f"[os.write(fd, b'A'*1000) for _ in range(50)]; "
            f"os.truncate({p!r}, 100); "
            f"[os.write(fd, b'B'*1000) for _ in range(20)]; "
            f"os.ftruncate(fd, 0); os.write(fd, b'C'*10); os.close(fd); "
            f"d=open({p!r},'rb').read(); print(len(d), d[:10].decode())")
    r = ctx.ok(i, 'sh', cmd=f'python3 -c "{code}"', timeout=120)
    ctx.check(r['rc'] == 0, f'node{i}: {r["err"][-300:]}')
    ctx.check(r['out'].strip() == '10 CCCCCCCCCC',
              f'node{i}: after append/truncate/append the file reads '
              f'{r["out"].strip()!r}, want 10 x "C"')
    for j in range(n):
      st = ctx.ok(j, 'stat', path=p)
      ctx.check(st['size'] == 10, f'node{j} sees size {st["size"]} of at{i}, '
                                  f'want 10')


@test('xnode_metadata_attrs', 'dist', min_nodes=2)
def t_xattrs(ctx):
  """chmod / utimens / xattr / truncate set on node A are seen on node B."""
  n = len(ctx.hosts)
  p = ctx.p('meta')
  ctx.ok(0, 'write_file', path=p, size=5000, seed=1)
  for a in range(n):
    b = (a + 1) % n
    mode = [0o600, 0o640, 0o755, 0o700][a % 4]
    ctx.ok(a, 'chmod', path=p, mode=mode)
    _vis(ctx, b, lambda: (ctx.call(b, 'stat', path=p)['ret']['perm'] == mode,
                          oct(ctx.call(b, 'stat', path=p)['ret']['perm'])),
         'chmod')
    t = 1_600_000_000_000_000_000 + a * 10**9
    ctx.ok(a, 'utime', path=p, atime_ns=t, mtime_ns=t)
    _vis(ctx, b, lambda: (abs(ctx.call(b, 'stat', path=p)['ret']['mtime_ns']
                              - t) < 10**6, ctx.call(b, 'stat', path=p)
                          ['ret']['mtime_ns']), 'utime')
    val = f'node{a}'.encode().hex()
    ctx.ok(a, 'setxattr', path=p, name='user.who', value_hex=val)
    _vis(ctx, b, lambda: (ctx.call(b, 'getxattr', path=p, name='user.who')
                          .get('ret') == val, ctx.call(
                              b, 'getxattr', path=p, name='user.who')),
         'xattr')
    sz = 1000 + a
    ctx.ok(a, 'truncate', path=p, size=sz)
    _vis(ctx, b, lambda: (ctx.call(b, 'stat', path=p)['ret']['size'] == sz,
                          ctx.call(b, 'stat', path=p)['ret']['size']),
         'truncate')


@test('xnode_hardlink_symlink', 'dist', min_nodes=2)
def t_xlinks(ctx):
  """Links made on node A resolve on node B; nlink agrees."""
  n = len(ctx.hosts)
  ctx.ok(0, 'write_file', path=ctx.p('t'), size=MiB, seed=3)
  ctx.ok(0, 'link', src=ctx.p('t'), dst=ctx.p('hl'))
  ctx.ok(0, 'symlink', target='t', path=ctx.p('sl'))
  for i in range(1, n):
    def f(i=i):
      r1 = ctx.call(i, 'verify_file', path=ctx.p('hl'), size=MiB, seed=3)
      r2 = ctx.call(i, 'verify_file', path=ctx.p('sl'), size=MiB, seed=3)
      return (r1['ok'] and r1['ret']['ok'] and r2['ok'] and r2['ret']['ok'],
              [r1.get('err'), r2.get('err')])
    _vis(ctx, i, f, 'links')
    def g(i=i):
      s = ctx.call(i, 'stat', path=ctx.p('hl'))
      return s['ok'] and s['ret']['nlink'] == 2, s.get('ret', {}).get('nlink')
    _vis(ctx, i, g, 'nlink')
  # Write through the hard link on the last node; original sees it.
  ctx.ok(n - 1, 'write_file', path=ctx.p('hl'), size=2 * MiB, seed=4,
         flags='w')
  def h():
    r = ctx.call(0, 'verify_file', path=ctx.p('t'), size=2 * MiB, seed=4)
    return r['ok'] and r['ret']['ok'], r.get('ret') or r.get('err')
  _vis(ctx, 0, h, 'link-write')


@test('xnode_tag_names', 'dist', min_nodes=2, timeout=1800)
def t_tag_names(ctx):
  """Every link of a clio-fs inode is a flat CTE tag name "<leaf>/<inode>".
  Create, rename (a directory with a subtree), cross-directory move, rename
  over an existing file, unlink, rmdir and hard link, issued back to back
  from different nodes, are all reflected in every node's tag search by the
  time each operation returns."""
  n = len(ctx.hosts)
  r = ctx.dir
  px = f'xtn{os.getpid() % 100000}_'   # this run's leaves
  rx = '^' + re.escape(px) + '[^/]*/[0-9]+$'
  links = {}  # path relative to r -> inode

  def ino(i, rel):
    return ctx.ok(i, 'stat', path=r + rel)['ino']

  def mk(i, rel):
    ctx.ok(i, 'mkdir', path=r + rel)
    links[rel] = ino(i, rel)

  def wr(i, rel):
    ctx.ok(i, 'write_file', path=r + rel, size=64, seed=len(rel))
    links[rel] = ino(i, rel)

  def mv(i, a, b):
    ctx.ok(i, 'rename', src=r + a, dst=r + b)
    for w in [w for w in links if w == a or w.startswith(a + '/')]:
      links[b + w[len(a):]] = links.pop(w)

  def want():
    return {os.path.basename(k) + '/' + str(v) for k, v in links.items()}

  d1, d2, sub, deep = px + 'd1', px + 'd2', px + 'sub', px + 'deep'
  x, f1 = px + 'x', px + 'f1'
  mk(0, f'/{d1}'); mk(0, f'/{d1}/{sub}'); mk(0, f'/{d1}/{sub}/{deep}')
  wr(0, f'/{d1}/{f1}'); wr(0, f'/{d1}/{sub}/{px}f2')
  wr(0, f'/{d1}/{sub}/{deep}/{px}f3')
  mv(1 % n, f'/{d1}', f'/{d2}')
  mk(1 % n, f'/{x}')
  mv(0, f'/{d2}/{sub}', f'/{x}/{px}moved')
  wr(0, f'/{x}/{px}victim'); wr(1 % n, f'/{x}/{px}src')
  mv(0, f'/{x}/{px}src', f'/{x}/{px}victim')   # rename over an existing file
  wr(1 % n, f'/{x}/{px}gone'); ctx.ok(0, 'unlink', path=f'{r}/{x}/{px}gone')
  links.pop(f'/{x}/{px}gone')
  mk(0, f'/{x}/{px}rmd'); ctx.ok(1 % n, 'rmdir', path=f'{r}/{x}/{px}rmd')
  links.pop(f'/{x}/{px}rmd')
  ctx.ok(0, 'link', src=f'{r}/{d2}/{f1}', dst=f'{r}/{x}/{px}f1link')
  links[f'/{x}/{px}f1link'] = links[f'/{d2}/{f1}']
  # A directory per node with many entries, owners spread by hashing.
  for i in range(n):
    mk(i, f'/{px}many{i}')
    res = ctx.ok(i, 'create_many', dirpath=f'{r}/{px}many{i}', prefix=px + 'e',
                 count=200)
    ctx.check(not res['fails'], f'create_many node{i}: {res["fails"][:3]}')
    for k in range(200):
      rel = f'/{px}many{i}/{px}e{k}'
      links[rel] = ino(i, rel)
  mv(0, f'/{px}many0', f'/{x}/{px}many0moved')
  for i in range(n):
    _tags_match(ctx, i, rx, want(), 'after namespace churn')
  # Unlinking the original name leaves the hard link's name.
  ctx.ok(0, 'unlink', path=f'{r}/{d2}/{f1}')
  links.pop(f'/{d2}/{f1}')
  for i in range(n):
    _tags_match(ctx, i, rx, want(), 'after unlinking a hard-linked name')


@test('xnode_tag_name_order', 'dist', min_nodes=2, timeout=1800)
def t_tag_name_order(ctx):
  """A name's CTE tag-name changes land in namespace order even when they
  come from different containers (#1519). A create's name add is sent by
  the container holding the new row; a rename's or unlink's change can be
  sent by another one. With every create's add held 600 ms (test hook), a
  rename to a fresh name, a rename over an existing file, an unlink, a
  cross-directory move that keeps the leaf, a directory rename and a rename
  back to the original name are issued right after each create, from
  another node. Once the hook is off and the senders drain, every node's
  tag search must equal the namespace: no name a later change removed (the
  late add brought back), none missing."""
  from suite import TestUnsupported
  if ctx.cl.fs_backend not in ('hash', 'shm_hash'):
    raise TestUnsupported('hook in hash_fs only')
  n = len(ctx.hosts)
  r = ctx.dir
  px = f'xto{os.getpid() % 100000}_'
  rx = '^' + re.escape(px) + '[^/]*/[0-9]+$'
  links = {}

  def ino(i, rel):
    return ctx.ok(i, 'stat', path=r + rel)['ino']

  def mk(i, rel):
    ctx.ok(i, 'mkdir', path=r + rel)
    links[rel] = ino(i, rel)

  def wr(i, rel):
    ctx.ok(i, 'write_file', path=r + rel, size=64, seed=len(rel))
    links[rel] = ino(i, rel)

  def mv(i, a, b):
    ctx.ok(i, 'rename', src=r + a, dst=r + b)
    for w in [w for w in links if w == a or w.startswith(a + '/')]:
      links[b + w[len(a):]] = links.pop(w)

  def want():
    return {os.path.basename(k) + '/' + str(v) for k, v in links.items()}

  d1, d2 = f'/{px}d1', f'/{px}d2'
  mk(0, d1)
  mk(0, d2)
  for h in ctx.hosts:
    ctx.cl.arm_name_add_delay(h, px, 600)
  time.sleep(1.5)  # the hook reads its file every 0.5 s
  rounds = 6
  try:
    for k in range(rounds):
      a, b = k % n, (k + 1) % n
      wr(a, f'{d1}/{px}s{k}')                     # rename to a fresh name
      mv(b, f'{d1}/{px}s{k}', f'{d1}/{px}t{k}')
      wr(a, f'{d1}/{px}v{k}')                     # rename over a file
      wr(b, f'{d1}/{px}w{k}')
      mv(a, f'{d1}/{px}w{k}', f'{d1}/{px}v{k}')
      wr(a, f'{d1}/{px}u{k}')                     # unlink
      ctx.ok(b, 'unlink', path=f'{r}{d1}/{px}u{k}')
      links.pop(f'{d1}/{px}u{k}')
      wr(a, f'{d1}/{px}m{k}')                     # move, same leaf
      mv(b, f'{d1}/{px}m{k}', f'{d2}/{px}m{k}')
      mk(a, f'{d1}/{px}dd{k}')                    # directory rename
      mv(b, f'{d1}/{px}dd{k}', f'{d1}/{px}de{k}')
      wr(a, f'{d1}/{px}b{k}')                     # rename there and back
      mv(b, f'{d1}/{px}b{k}', f'{d1}/{px}c{k}')
      mv(a, f'{d1}/{px}c{k}', f'{d1}/{px}b{k}')
  finally:
    for h in ctx.hosts:
      ctx.cl.disarm_name_add_delay(h)
  for i in range(n):
    _tags_match(ctx, i, rx, want(), 'after renames/unlinks raced the adds',
                timeout=30)


@test('xnode_tag_name_recreate', 'dist', min_nodes=2, timeout=1800)
def t_tag_name_recreate(ctx):
  """Recreating a removed name is not mistaken for a late add (#1519). An
  unlink, or a rename over the name, leaves the old link's name version
  behind for 600 s; a new file created under the same name right after must
  still be indexed. Tag names are "<leaf>/<inode>" and inode ids are never
  reused, so the new file's name is a different key from the tombstone.
  With every create's add held 600 ms (test hook), each round unlinks a
  name and recreates it, and renames a file over another and recreates
  the source's name -- once on the node that removed it, once on another
  node. Every node's tag search must then hold exactly the live names: the
  recreated ones present, the removed and renamed-away ones gone."""
  from suite import TestUnsupported
  if ctx.cl.fs_backend not in ('hash', 'shm_hash'):
    raise TestUnsupported('hook in hash_fs only')
  n = len(ctx.hosts)
  r = ctx.dir
  px = f'xtr{os.getpid() % 100000}_'
  rx = '^' + re.escape(px) + '[^/]*/[0-9]+$'
  links = {}

  def wr(i, rel):
    ctx.ok(i, 'write_file', path=r + rel, size=64, seed=len(rel))
    links[rel] = ctx.ok(i, 'stat', path=r + rel)['ino']

  def want():
    return {os.path.basename(k) + '/' + str(v) for k, v in links.items()}

  d = f'/{px}d'
  ctx.ok(0, 'mkdir', path=r + d)
  links[d] = ctx.ok(0, 'stat', path=r + d)['ino']
  for h in ctx.hosts:
    ctx.cl.arm_name_add_delay(h, px, 600)
  time.sleep(1.5)  # the hook reads its file every 0.5 s
  old = set()
  try:
    for k in range(6):
      a = k % n
      for tag, c in (('same', a), ('other', (k + 1) % n)):
        u = f'{d}/{px}u{tag}{k}'                  # unlink, then recreate
        wr(a, u)
        old.add(os.path.basename(u) + '/' + str(links[u]))
        ctx.ok(a, 'unlink', path=r + u)
        links.pop(u)
        wr(c, u)
        s, t = f'{d}/{px}s{tag}{k}', f'{d}/{px}t{tag}{k}'
        wr(a, s)                                  # rename over, recreate src
        wr(c, t)
        old.add(os.path.basename(s) + '/' + str(links[s]))
        old.add(os.path.basename(t) + '/' + str(links[t]))
        ctx.ok(a, 'rename', src=r + s, dst=r + t)
        links[t] = links.pop(s)
        wr(c, s)
  finally:
    for h in ctx.hosts:
      ctx.cl.disarm_name_add_delay(h)
  w = want()
  # A recreated name is a new key: same leaf, a new inode id.
  ctx.check(not (old & w), f'a recreated name reused a removed one: '
                           f'{sorted(old & w)[:4]}')
  for i in range(n):
    _tags_match(ctx, i, rx, w, 'after names were removed and recreated',
                timeout=30)


@test('xnode_truncate_cache_coherence', 'dist', min_nodes=2)
def t_trunc_coherence(ctx):
  """Node B caches a file's pages; node A truncates it and writes past the
  old end. B must read zeros in the hole and the new bytes after it -- never
  the old bytes from its cached copies of the truncated pages."""
  from agent import pattern
  a, b = 0, 1
  p = ctx.p('tc')
  size = 2 * MiB
  ctx.ok(a, 'write_file', path=p, size=size, seed=1)
  r = ctx.call(b, 'verify_file', path=p, size=size, seed=1)  # B caches
  ctx.check(r['ok'] and r['ret']['ok'], f'initial read on node{b}: {r}')
  model = bytearray(pattern(1, 0, size))  # what the file must contain
  for rnd in range(3):
    keep = 100 + rnd * 4096
    tail_off = MiB + MiB // 2 + rnd * 777
    ctx.ok(a, 'truncate', path=p, size=keep)
    del model[keep:]
    h = ctx.ok(a, 'open', path=p, flags='w')
    ctx.ok(a, 'fpwrite', h=h, off=tail_off, length=1000, seed=2 + rnd)
    ctx.ok(a, 'close', h=h)
    model.extend(bytes(tail_off - len(model)))
    model.extend(pattern(2 + rnd, tail_off, 1000))
    want = bytes(model)

    def f(want=want):
      got = bytes.fromhex(ctx.ok(b, 'read_hex', path=p))
      if got == want:
        return True, None
      bad = next((k for k in range(min(len(got), len(want)))
                  if got[k] != want[k]), min(len(got), len(want)))
      return False, f'len {len(got)} vs {len(want)}, first diff at {bad}'
    done, info, dt = ctx.eventually(f, timeout=VIS_TIMEOUT)
    ctx.check(done, f'round {rnd}: node{b} read stale bytes after node{a} '
                    f'truncated and re-extended: {info}')
    # B re-caches the new content for the next round.
    r = ctx.call(b, 'read_hex', path=p, off=0, length=4096)


@test('xnode_fsx', 'dist', min_nodes=2, timeout=2400)
def t_xfsx(ctx):
  """fsx model check with every op on a different node (close-to-open)."""
  from fsx_model import run_fsx
  if ctx.cl.attr_cache_s not in ('0', 0, '0.0'):
    # Size/attr checks rely on stat right after another node's close; with
    # an attribute cache that is allowed to be stale, so re-stat through a
    # fresh open (the agent's verify path opens the file).
    ctx.note(f'attr cache {ctx.cl.attr_cache_s}s: size checks may observe '
             f'TTL staleness')
  run_fsx(ctx, nodes=list(range(len(ctx.hosts))), ops=1500, seed=77,
          maxlen=4 * MiB, full_every=100)


@test('xnode_fpp_throughput', 'dist', min_nodes=1, timeout=1800)
def t_fpp_bw(ctx):
  """File-per-node streaming write+verify (4 files/node, 512 MiB each)."""
  n = len(ctx.hosts)
  size = 512 * MiB
  files = 4
  t0 = time.time()

  def wr(i):
    for f in range(files):
      ctx.ok(i, 'write_file', path=ctx.p(f'n{i}_{f}'), size=size,
             seed=i * 10 + f, chunk=4 * MiB, timeout=900)
  ctx.each(wr)
  t1 = time.time()

  def rd(i):
    j = (i + 1) % n  # read the NEXT node's files: cross-node reads
    for f in range(files):
      v = ctx.ok(i, 'verify_file', path=ctx.p(f'n{j}_{f}'), size=size,
                 seed=j * 10 + f, chunk=4 * MiB, timeout=900)
      ctx.check(v['ok'], f'node{i} reading node{j} file {f}: {v}')
  ctx.each(rd)
  t2 = time.time()
  tot = n * files * size / MiB
  ctx.metrics['write_MiBps'] = round(tot / (t1 - t0))
  ctx.metrics['xnode_read_verify_MiBps'] = round(tot / (t2 - t1))


@test('xnode_storm_mixed', 'dist', min_nodes=2, timeout=2400)
def t_storm(ctx):
  """Random mixed namespace+data ops from all nodes in private dirs, then a
  cross-node audit that every node sees the identical tree."""
  n = len(ctx.hosts)

  def worker(i):
    rng = random.Random(i)
    base = ctx.p(f'w{i}')
    ctx.ok(i, 'mkdir', path=base)
    live = {}
    for k in range(400):
      r = rng.random()
      name = f'{base}/f{rng.randrange(60)}'
      if r < 0.4:
        size = rng.choice([0, 1, 4096, 100000, MiB + 3])
        ctx.ok(i, 'write_file', path=name, size=size, seed=i * 1000 + k)
        live[name] = (size, i * 1000 + k)
      elif r < 0.55 and live:
        victim = rng.choice(sorted(live))
        ctx.ok(i, 'unlink', path=victim)
        del live[victim]
      elif r < 0.7 and live:
        src = rng.choice(sorted(live))
        dst = f'{base}/f{rng.randrange(60)}'
        ctx.ok(i, 'rename', src=src, dst=dst)
        if src != dst:
          live[dst] = live.pop(src)
      elif r < 0.8:
        d = f'{base}/sub{rng.randrange(5)}'
        rr = ctx.call(i, 'mkdir', path=d)
        if not rr['ok'] and 'EEXIST' not in rr['err']:
          ctx.check(False, f'mkdir {d}: {rr["err"]}')
      elif live:
        name = rng.choice(sorted(live))
        size, sd = live[name]
        v = ctx.ok(i, 'verify_file', path=name, size=size, seed=sd)
        ctx.check(v['ok'], f'node{i} own file {name}: {v}')
    return live
  lives = ctx.each(worker)
  time.sleep(2)  # past the attr-cache TTL
  manifests = ctx.all_nodes('tree_manifest', root=ctx.dir, timeout=900)
  m0 = manifests[0]['ret']
  for i, m in enumerate(manifests[1:], 1):
    mi = m['ret']
    ctx.check(mi == m0, f'node{i} tree differs from node0: '
                        f'only0={sorted(set(m0) - set(mi))[:5]} '
                        f'only{i}={sorted(set(mi) - set(m0))[:5]} '
                        f'diff={[k for k in m0 if k in mi and m0[k] != mi[k]][:5]}')
  for i, live in enumerate(lives):
    for name, (size, _) in live.items():
      rel = name[len(ctx.dir) + 1:]
      ctx.check(rel in m0 and m0[rel][1] == size,
                f'{rel}: expected size {size}, manifest {m0.get(rel)}')


def _posix_prodcons_cmd(ctx, args, nproc):
  """Shell command running nproc copies of posix_prodcons.py on one node
  under the POSIX interceptor; copy k gets --rank k."""
  cl = ctx.cl
  script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'posix_prodcons.py')
  env = (f'{cl.env_prefix()} CLIO_CFS_WRITE_WINDOW=16 '
         f'LD_PRELOAD={cl.bin_dir}/libclio_cte_posix.so')
  one = f'{env} {cl.python} -B {script} {args} --rank $k'
  return (f'for k in $(seq 0 {nproc - 1}); do {one} & done; '
          f'fail=0; for j in $(jobs -p); do wait $j || fail=1; done; '
          f'exit $fail')


@test('posix_prodcons_xnode', 'dist', min_nodes=2, timeout=2400)
def t_posix_prodcons(ctx):
  """#1226: producer ranks on node 0 write one file per step through the
  POSIX interceptor and close it, then publish a marker. Consumer ranks on
  node 1 read each file as soon as its marker shows. Every file must read
  back byte-exact (the bug read 0 bytes from about half of them)."""
  import json
  from suite import TestUnsupported
  lib = os.path.join(ctx.cl.bin_dir, 'libclio_cte_posix.so')
  if not os.path.exists(lib):
    raise TestUnsupported('build has no POSIX interceptor '
                          '(configure with -DCLIO_CORE_ENABLE_ELF=ON)')
  # CLIO_SUITE_PRODCONS=ranks,consumers,steps,MiB scales it up (the
  # pipeline that found the bug ran 40,20,20,32).
  cfg = os.environ.get('CLIO_SUITE_PRODCONS', '16,8,6,8').split(',')
  ranks, consumers, steps = (int(x) for x in cfg[:3])
  size = int(cfg[3]) * MiB + 4097  # not a whole number of pages
  d = '/clio::' + ctx.dir[len(ctx.cl.mnt) + 1:]
  common = f'--dir {d} --steps {steps} --size {size}'
  prod = _posix_prodcons_cmd(ctx, f'write {common}', ranks)
  cons = _posix_prodcons_cmd(
      ctx, f'read {common} --ranks {ranks} --consumers {consumers} '
           f'--timeout 1200', consumers)
  t0 = time.time()
  (prc, pout), (crc, cout) = parallel(
      lambda job: sh(ctx.hosts[job[0]], job[1], timeout=1800),
      [(0, prod), (1, cons)])
  ctx.metrics['secs'] = round(time.time() - t0, 1)
  ctx.check(prc == 0, f'producers rc={prc}: {pout[-1500:]}')
  bad, files = [], 0
  for line in cout.splitlines():
    if line.startswith('{"rank"'):
      rec = json.loads(line)
      files += rec['files']
      bad += rec['bad']
  ctx.metrics['files'] = files
  ctx.metrics['bad'] = len(bad)
  ctx.check(crc == 0 and files == ranks * steps,
            f'consumers rc={crc}, reported {files} of {ranks * steps} '
            f'files: {cout[-1500:]}')
  # How the bad files look through the FUSE mount on both nodes separates
  # a reader-side defect from lost data.
  if bad:
    for i in (0, 1):
      for s, r, _ in bad[:3]:
        p = ctx.p(f'step{s}_rank{r}.dat')
        ctx.note(f'node{i} stat {p}: {ctx.call(i, "stat", path=p)}')
  ctx.check(not bad, f'{len(bad)} of {files} files read wrong on node1: '
                     f'{bad[:10]}')
  # The interceptor and the FUSE mount serve one namespace: the files the
  # producers wrote have their full size on every node's mount.
  for i in (0, 1):
    for s, r in ((0, 0), (steps - 1, ranks - 1)):
      st = ctx.ok(i, 'stat', path=ctx.p(f'step{s}_rank{r}.dat'))
      ctx.check(st['size'] == size, f'node{i} FUSE size of step{s}_rank{r}: '
                                    f'{st} (want {size})')


@test('xnode_tier_fill_verify', 'dist', min_nodes=2, timeout=3600)
def t_tier_fill_verify(ctx):
  """Every node writes enough tagged data from many processes to overflow
  the RAM tier (and churn it), fsyncs, then reads another node's files:
  every acknowledged byte must come back as written. #1462: under tier
  pressure the runtime's stall rescue resumed a coroutine on a second
  worker while the first still drove it, and a put's source buffer was
  reused under it -- pages came back holding another file's bytes."""
  n = len(ctx.hosts)
  procs = int(os.environ.get('CLIO_SUITE_FILL_PROCS', '16'))
  mib = int(os.environ.get('CLIO_SUITE_FILL_MIB', '400'))
  d = ctx.p('fill')
  ctx.ok(0, 'mkdir', path=d)
  rs = ctx.each(lambda i: ctx.ok(i, 'tagged_files', dirpath=d, node=i,
                                 procs=procs, mib=mib, mode='write',
                                 timeout=3000))
  ctx.check(all(r['nbad'] == 0 for r in rs), f'write errors: {rs}')
  rs = ctx.each(lambda i: ctx.ok(i, 'tagged_files', dirpath=d,
                                 node=(i + 1) % n, procs=procs, mib=mib,
                                 mode='verify', timeout=3000))
  bad = [b for r in rs for b in r['bad']]
  ctx.check(not bad, f'acknowledged bytes came back wrong: {bad[:5]}')


@test('xnode_job_shared_write', 'dist', min_nodes=3, timeout=1800)
def t_job_shared_write(ctx):
  """IOR-hard as a multi-node MPI job: the writers on both nodes carry Open
  MPI's world / local sizes, so on shm_hash the ranks that open the shared
  file while another rank of their node holds it go direct I/O even before
  the other node's writers arrive (the creator's own open stays buffered).
  Every fsync must succeed and every record must read back exact from a
  third node and from each writer."""
  p = ctx.p('job_shared.bin')
  procs, segs = 4, 200

  def write(i):
    r = ctx.ok(i, 'shared_fsync', path=p, node=i, nodes=2, procs=procs,
               segs=segs, mode='write', job_env=True, timeout=1200)
    ctx.check(not r['nerr'], f'node {i}: fsync failed: {r["fsync_errs"]}')
  for r in parallel(write, [0, 1]):
    if isinstance(r, Exception):
      raise r
  wrong = []
  for reader, as_node in ((2, 0), (2, 1), (0, 0), (1, 1)):
    r = ctx.ok(reader, 'shared_fsync', path=p, node=as_node, nodes=2,
               procs=procs, segs=segs, mode='verify', timeout=1200)
    if r['nbad']:
      wrong.append((reader, as_node, r['nbad'], r['bad']))
  ctx.check(not wrong, f'records read back wrong: {wrong}')


@test('xnode_truncate_fences_unpublished_end', 'dist', min_nodes=2)
def t_trunc_fences_unpublished_end(ctx):
  """Issue #1662. Node B writes a file and keeps it open (its end not yet
  published at the home); node A truncates it; then B closes. A write whose
  pwrite(2) returned before the truncate is ordered before it: the file must
  keep the truncated size, with nothing past the cut (and a later extension
  must read zeros there, not B's old bytes). A write B makes AFTER the
  truncate -- sparse, past a hole -- must keep its growth and its data."""
  import hashlib
  from agent import pattern
  a, b = 0, 1
  big = 8 * MiB

  def expect(i, p, want, what):
    wsha = hashlib.sha256(want).hexdigest()

    def f():
      r = ctx.ok(i, 'sha256', path=p, timeout=300)
      if r['sha256'] == wsha:
        return True, None
      return False, f'size {r["size"]} (want {len(want)})'
    done, info, _ = ctx.eventually(f, timeout=VIS_TIMEOUT)
    ctx.check(done, f'{what}: node{i} reads {info} or wrong bytes')

  # Rounds 0/1: every byte of B's write predates the truncate (round 0
  # lets B's pages land first; round 1 truncates while they may still be
  # buffered on B). The cut is inside a page.
  for rnd, settle in enumerate((2.0, 0.0)):
    p = ctx.p(f'tf{rnd}')
    keep = MiB + MiB // 2 + 123
    h = ctx.ok(b, 'open', path=p, flags='wc')
    ctx.ok(b, 'fpwrite', h=h, off=0, length=big, seed=3 + rnd, timeout=300)
    time.sleep(settle)
    ctx.ok(a, 'truncate', path=p, size=keep)
    ctx.ok(b, 'close', h=h)
    want = pattern(3 + rnd, 0, keep)
    for i in (a, b):
      st = ctx.ok(i, 'stat', path=p)
      ctx.check(st['size'] == keep,
                f'round {rnd}: node{i} sees size {st["size"]} after the '
                f'truncate to {keep} and node{b}\'s close (regrown)')
      expect(i, p, want, f'round {rnd} after close')
    # Extend from A: the cut must read as zeros, not B's old bytes.
    ext = 3 * MiB
    h2 = ctx.ok(a, 'open', path=p, flags='w')
    ctx.ok(a, 'fpwrite', h=h2, off=ext, length=1000, seed=9)
    ctx.ok(a, 'close', h=h2)
    want2 = want + bytes(ext - keep) + pattern(9, ext, 1000)
    for i in (a, b):
      expect(i, p, want2, f'round {rnd} after extending past the cut')

  # Rounds 3/4: A cuts inside a page; then B writes a few bytes past the
  # cut in that same page, and publishes them with fsync (3) or close (4).
  # They were written after the truncate: they and the size stay.
  for rnd, sync in ((3, True), (4, False)):
    p = ctx.p(f'tf{rnd}')
    keep = MiB + MiB // 2 + 123
    off = keep + 77
    h = ctx.ok(b, 'open', path=p, flags='wc')
    ctx.ok(b, 'fpwrite', h=h, off=0, length=4 * MiB, seed=7, timeout=300)
    ctx.ok(a, 'truncate', path=p, size=keep)
    ctx.ok(b, 'fpwrite', h=h, off=off, length=100, seed=8)
    if sync:
      ctx.ok(b, 'fsync', h=h)
    else:
      ctx.ok(b, 'close', h=h)
    want = pattern(7, 0, keep) + bytes(off - keep) + pattern(8, off, 100)
    for i in (a, b):
      st = ctx.ok(i, 'stat', path=p)
      ctx.check(st['size'] == off + 100,
                f'round {rnd}: node{i} sees size {st["size"]}, want '
                f'{off + 100} (bytes written after the truncate, inside its '
                f'page, were dropped)')
      expect(i, p, want, f'round {rnd}')
    if sync:
      ctx.ok(b, 'close', h=h)

  # Round 2: B writes after the truncate, sparse (a hole, then data at
  # 10 MiB): its growth and bytes stay.
  p = ctx.p('tf2')
  h = ctx.ok(b, 'open', path=p, flags='wc')
  ctx.ok(b, 'fpwrite', h=h, off=0, length=4 * MiB, seed=5, timeout=300)
  ctx.ok(a, 'truncate', path=p, size=1000)
  far = 10 * MiB
  ctx.ok(b, 'fpwrite', h=h, off=far, length=1000, seed=6)
  ctx.ok(b, 'close', h=h)
  want = pattern(5, 0, 1000) + bytes(far - 1000) + pattern(6, far, 1000)
  for i in (a, b):
    st = ctx.ok(i, 'stat', path=p)
    ctx.check(st['size'] == far + 1000,
              f'round 2: node{i} sees size {st["size"]}, want {far + 1000} '
              f'(a write after the truncate lost its growth)')
    expect(i, p, want, 'round 2')


@test('truncate_fails_when_writer_cannot_land', 'dist', min_nodes=2)
def t_trunc_fails_when_writer_cannot_land(ctx):
  """Issue #1662: before it cuts, a truncate has each node with a write
  handle open on the file land the writes it buffered. A live node that
  cannot (here held by a test hook) fails the truncate with EIO and leaves
  the file as it was, since a page it lands later would survive the cut.
  Once it can, the truncate succeeds."""
  if os.environ.get('CLIO_FS_SUITE_SHM_CACHE', '1') == '0':
    raise TestUnsupported('without the shm cache no node buffers writes')
  a, b = 0, 1
  p = ctx.p('tfl')
  size = 4 * MiB
  ctx.ok(a, 'write_file', path=p, size=size, seed=11, fsync=True)
  h = ctx.ok(b, 'open', path=p, flags='w')
  ctx.ok(b, 'fpwrite', h=h, off=0, length=MiB, seed=12)
  bh = ctx.hosts[b]
  ctx.cl.hold_land(bh, True)
  try:
    t0 = time.time()
    r = ctx.call(a, 'truncate', path=p, size=1000, timeout=180)
    dt = time.time() - t0
    ctx.metrics['failed_truncate_s'] = round(dt, 1)
    ctx.check(not r['ok'] and 'Errno 5' in str(r),
              f'truncate while node{b} could not land its writes: want '
              f'EIO, got {r}')
    st = ctx.ok(a, 'stat', path=p)
    ctx.check(st['size'] == size,
              f'the failed truncate changed the size to {st["size"]}')
  finally:
    ctx.cl.hold_land(bh, False)
  r = ctx.call(a, 'truncate', path=p, size=1000, timeout=180)
  ctx.check(r['ok'], f'truncate after the hold was released: {r}')
  ctx.ok(b, 'close', h=h)
  for i in (a, b):
    st = ctx.ok(i, 'stat', path=p)
    ctx.check(st['size'] == 1000, f'node{i} sees size {st["size"]}, want 1000')


@test('truncate_fence_probe_failure', 'dist', min_nodes=2)
def t_trunc_fence_probe_failure(ctx):
  """Issue #1662: a size raise published after another node's truncate is
  checked against the pages that survived it. When those pages cannot be
  probed (here a test hook), the raise must fail with EIO and leave the
  size alone -- not report success with the written bytes cut off. While it
  fails, every fsync reports it; once it can work, the next fsync succeeds.
  A close that fails reports it too, and the writer's node then publishes
  the size by itself: the other node sees the bytes with no further call."""
  import hashlib
  from agent import pattern
  from suite import TestUnsupported
  if ctx.cl.fs_backend != 'shm_hash':
    raise TestUnsupported('only shm_hash publishes sizes after the write')
  a, b = 0, 1
  keep = MiB + MiB // 2 + 123
  off = 5 * MiB
  want = pattern(21, 0, keep) + bytes(off - keep) + pattern(22, off, 1000)
  wsha = hashlib.sha256(want).hexdigest()

  def arm(on):
    for host in ctx.hosts:
      ctx.cl.fail_probe(host, on)

  def expect_eio(op, h, p, what):
    r = ctx.call(b, op, h=h, timeout=180)
    ctx.check(not r['ok'] and 'Errno 5' in str(r),
              f'{what} while no page could be probed: want EIO, got {r}')
    st = ctx.ok(a, 'stat', path=p)
    ctx.check(st['size'] == keep, f'{what} failed but changed the size to '
              f'{st["size"]}, want {keep}')

  def expect_bytes(i, p, what):
    def f():
      r = ctx.ok(i, 'sha256', path=p, timeout=300)
      return r['sha256'] == wsha, r['size']
    done, size, _ = ctx.eventually(f, timeout=2 * VIS_TIMEOUT)
    ctx.check(done, f'{what}: node{i} reads size {size} (want {len(want)}) '
              f'or wrong bytes')

  for closing in (False, True):
    p = ctx.p(f'tpf{int(closing)}')
    h = ctx.ok(b, 'open', path=p, flags='wc')
    ctx.ok(b, 'fpwrite', h=h, off=0, length=4 * MiB, seed=21, timeout=300)
    ctx.ok(a, 'truncate', path=p, size=keep)
    arm(True)
    try:
      ctx.ok(b, 'fpwrite', h=h, off=off, length=1000, seed=22)
      if closing:
        expect_eio('close', h, p, 'close')
      else:
        expect_eio('fsync', h, p, 'the first fsync')
        expect_eio('fsync', h, p, 'the second fsync')
    finally:
      arm(False)
    if not closing:
      ctx.ok(b, 'fsync', h=h, timeout=180)
      st = ctx.ok(a, 'stat', path=p)
      ctx.check(st['size'] == len(want), f'fsync succeeded but node{a} sees '
                f'size {st["size"]}, want {len(want)}')
    # After the failed close: node a first, with nothing done on node b.
    for i in (a, b):
      expect_bytes(i, p, 'after the failed close' if closing
                   else 'after the retried fsync')
    if not closing:
      ctx.ok(b, 'close', h=h)
