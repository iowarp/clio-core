"""Aimed node faults for the replication and shm cache chimods (group 'repl').

The node-fault tests in tests_fault.py kill whichever node is clear of a
dataset's directories; whether that node owned a page, held its remote copy
or cached it is luck. These tests use placement.py (the Python twin of the
CTE's BlobHash) to aim each fault at a chosen role:

  owner   the node whose container owns a page (primary copy)
  holder  the next node after the owner, which keeps the page's remote copy
          (replication remote_copies: 1) and serves it while the owner is down
  reader  a node that has read the file, so its shm cache holds copies

The rule every test checks: an fsync-acknowledged write is never lost to a
single node failure at a time, and no read ever returns bytes older than the
newest acknowledged write. EIO past the tolerance is allowed; old bytes never
are.
"""

import re
import threading
import time

from agent import pattern
from cluster import parallel, sh
from placement import MiB, copy_holders, page_owner
from suite import TestUnsupported, redeploy, test
from tests_fault import OP_DEADLINE, fs_dir_owner

SIZE = 16 * MiB


def _path_owners(ctx, path):
  """Nodes that must stay up for `path` to be usable: the owners of every
  ancestor directory, and the file's inode home (FsInodeHomeFor hashes the
  file's mount-relative path the same way)."""
  n = len(ctx.hosts)
  rel = path[len(ctx.cl.mnt):]
  parts = [p for p in rel.split('/') if p]
  dirs = ['/'] + ['/' + '/'.join(parts[:k]) for k in range(1, len(parts))]
  return {fs_dir_owner(d, n) for d in dirs} | {fs_dir_owner(rel, n)}


def _clear_paths(ctx, tag, stem, files):
  """File paths under the test's directory that leave some node other than
  node0 clear (_path_owners). A directory's name may itself hash to the last
  such node -- with 3 nodes it often does -- so several names are tried.
  Yields (k, path, [clear nodes, highest first]), one path per directory."""
  for d in range(16):
    root = ctx.p(f'{tag}{d or ""}')
    for k in range(files):
      path = f'{root}/{stem}{k}'
      busy = _path_owners(ctx, path) | {0}
      free = [i for i in range(len(ctx.hosts) - 1, 0, -1) if i not in busy]
      if free:
        yield k, path, free
        break


def _ino(ctx, i, path):
  return ctx.ok(i, 'stat', path=path)['ino']


def _stop_node(ctx, i, crash=True):
  """SIGKILL (or stop) node i's daemon and FUSE client."""
  cl = ctx.cl
  h = ctx.hosts[i]
  ag = cl.agents.pop(h, None)
  if ag is not None:
    ag.close()
  if crash:
    cl.kill_fuse(h)
    cl.kill_runtime(h)
  else:
    cl.unmount(h)
    cl.stop_runtime(h)
  time.sleep(3)


def _start_node(ctx, i):
  """Start node i's daemon again and remount; the agent reopens on use."""
  cl = ctx.cl
  h = ctx.hosts[i]
  cl.start_runtime(h)
  ctx.check(cl.runtime_up(h) is True, f'node{i} {h}: runtime did not restart')
  time.sleep(3)
  ctx.check(cl.mount(h) is True, f'node{i} {h}: remount failed')
  cl.agents.pop(h, None)


def _verify(ctx, i, path, size, seed, deadline=OP_DEADLINE):
  """'ok', 'eio' (or another error: the read failed), 'hang', or
  'WRONG ...' (the read succeeded with bytes that are not the newest)."""
  r = ctx.a(i).call('verify_file', timeout=deadline, path=path, size=size,
                    seed=seed)
  if r.get('hang') or r.get('agent_dead'):
    ctx.hang_hosts.add(ctx.hosts[i])
    return 'hang'
  if not r.get('ok'):
    return f'err {r.get("errno")}'
  if r['ret'].get('ok'):
    return 'ok'
  if '_first_wrong' not in ctx.metrics:
    ctx.metrics['_first_wrong'] = (i, path, r['ret'])
    _layers_at_first_wrong(ctx, i, path, r['ret'], seed)
  return f'WRONG {r["ret"]}'


def _layers_at_first_wrong(ctx, i, path, verdict, seed):
  """Note which layer held which bytes at the first wrong read, at once: a
  stale read after a partition heals is usually gone seconds later (#1564).

  It must not change what it looks at. Only the raw stores are read -- 512,
  under the replication layer, and 540, the write-back cache's copies --
  never a cache pool, whose read fills or touches the copy; and only on the
  page's owner and stand-in, and only where a lookup (no data, no
  forwarding) shows a copy on that node.
  @param i the node that read wrong bytes
  @param path the file
  @param verdict verify_file's result
  @param seed the newest contents' seed
  """
  off = (verdict.get('mismatch') or {}).get('offset', 0)
  page, n, cl = off // MiB, len(ctx.hosts), ctx.cl
  ino = _ino(ctx, i, path)
  tag = f'{ino >> 32}.{ino & 0xffffffff}'
  o, hd = page_owner(ino, page, n), copy_holders(ino, page, n)[0]
  new = pattern(seed, page * MiB, 8)
  new = f'{int.from_bytes(new, "little"):x}'
  ctx.note(f'first wrong read by node{i}: page {page}, owner node{o}, '
           f'stand-in node{hd}; NEW bytes start {new}')
  t0 = time.time()

  def look(role):
    out = []
    for pool in ('512.0', '540.0'):
      cmd = (f'{cl.env_prefix()} {cl.bin_dir}/cte_search {{}} {page} '
             f'--blob-info --local --pool {pool} 2>&1 | grep -v INFO')
      _, has = sh(ctx.hosts[role], cmd.format(f'{tag},{tag}') + ' | tail -1',
                  timeout=30)
      got = 'not looked at'
      if re.search(r'\brc=0\b', has):
        _, got = sh(ctx.hosts[role], cmd.format(tag) +
                    ' | grep -oE "^replica 0.*" | grep -oE "words=.*"',
                    timeout=30)
      m = re.search(r'words=([0-9a-f]+)', got)
      if m:
        got = f'{"NEW" if m.group(1) == new else "NOT NEW"} {m.group(1)}'
      out.append(f'node{role} {pool}: [{has.strip()[-45:]}] {got.strip()}')
    return out
  for lines in parallel(look, [o, hd]):
    for ln in lines if isinstance(lines, list) else [repr(lines)]:
      ctx.note(ln)
  ctx.note(f'layers read in {time.time() - t0:.1f} s')


def _diagnose_first_wrong(ctx):
  """Record every node's view of the page the first wrong read hit (owner
  vs remote copy vs local cache), and which nodes own / hold it."""
  fw = ctx.metrics.pop('_first_wrong', None)
  if fw is None:
    return
  i, path, verdict = fw
  from tests_fault import blob_info_notes
  try:
    ino = ctx.ok(0, 'stat', path=path)['ino']
    page = ((verdict.get('mismatch') or {}).get('offset', 0)) // MiB
    n = len(ctx.hosts)
    ctx.note(f'first wrong read: node{i} {path.rsplit("/", 1)[-1]} page '
             f'{page}: owner node{page_owner(ino, page, n)}, copy on '
             f'node{copy_holders(ino, page, n)[0]}')
    blob_info_notes(ctx, path, verdict)
  except Exception as e:  # pylint: disable=broad-except
    ctx.note(f'diagnosis failed: {e!r}')


def _pick_file(ctx, root, writer, tag, avoid, want):
  """Create files under root from `writer` until one has a page whose roles
  satisfy want(owner, holder) and stay clear of `avoid` and the file's path
  owners. Returns (path, ino, page, owner, holder)."""
  n = len(ctx.hosts)
  for k in range(24):
    p = f'{root}/{tag}{k}'
    ctx.ok(writer, 'write_file', path=p, size=SIZE, seed=1000 + k, fsync=True,
           timeout=600)
    ino = _ino(ctx, writer, p)
    busy = _path_owners(ctx, p) | set(avoid)
    for page in range(SIZE // MiB):
      o = page_owner(ino, page, n)
      hd = copy_holders(ino, page, n)[0]
      if o not in busy and hd not in busy and want(o, hd):
        return p, ino, page, o, hd, 1000 + k
  raise TestUnsupported(f'no file in 24 tries had a page with the wanted '
                        f'owner/holder roles clear of the path ({n} nodes)')


@test('repl_holder_outage_then_owner_loss', 'repl', min_nodes=4,
      redeploy_after=True, timeout=2400)
def t_holder_outage_then_owner_loss(ctx):
  """One node failure at a time, never two at once. A page's remote-copy
  holder goes down; while it is down the page is overwritten (fsynced) and a
  new file is written whose page has the same owner/holder pair. The holder
  comes back and the cluster gets time to repair. Then the OWNER goes down,
  so every read is served from the holder. The overwritten page must read
  the NEW bytes (the holder's copy is from before its outage; serving it is
  returning stale data as current), and the new file must be readable.

  MirrorRange skips a dead holder ("one copy fewer for now"); this checks
  whether anything brings the copy back up to date when it returns."""
  n = len(ctx.hosts)
  root = ctx.p('ho')
  ctx.ok(0, 'mkdir', path=root)
  path, ino, page, owner, holder, seed0 = _pick_file(
      ctx, root, 0, 'f', avoid={0}, want=lambda o, h: True)
  ctx.note(f'{path.rsplit("/", 1)[-1]} ino {ino}: page {page} owner '
           f'node{owner} holder node{holder}')
  ctx.metrics['owner'] = owner
  ctx.metrics['holder'] = holder

  _stop_node(ctx, holder)
  # Overwrite: the holder's copy of this file is now the old version.
  seed1 = seed0 + 500
  ctx.ok(0, 'write_file', path=path, size=SIZE, seed=seed1, fsync=True,
         timeout=600)
  # A new file whose pages are written with no live holder at all.
  new = None
  for k in range(24):
    p = f'{root}/new{k}'
    if owner in _path_owners(ctx, p) or holder in _path_owners(ctx, p):
      continue
    ctx.ok(0, 'write_file', path=p, size=SIZE, seed=3000 + k, fsync=True,
           timeout=600)
    ino2 = _ino(ctx, 0, p)
    if any(page_owner(ino2, q, n) == owner for q in range(SIZE // MiB)):
      new = (p, 3000 + k)
      break
  _start_node(ctx, holder)
  settle = max(30, 3 * ctx.cl.replicate_period_ms // 1000)
  time.sleep(settle)  # the repair window a real outage would give
  ctx.metrics['settle_s'] = settle
  ctx.check(_verify(ctx, 0, path, SIZE, seed1) == 'ok',
            'the overwrite does not read back before any owner fault')

  _stop_node(ctx, owner)
  readers = [i for i in range(n) if i not in (owner,)]
  res = {}
  for i in readers:
    res[f'node{i}'] = _verify(ctx, i, path, SIZE, seed1)
    if new is not None:
      res[f'node{i}_new'] = _verify(ctx, i, new[0], SIZE, new[1])
  wrong = {k: v for k, v in res.items() if v.startswith('WRONG')}
  lost = {k: v for k, v in res.items() if v not in ('ok',) and k not in wrong}
  ctx.metrics['stale_reads'] = len(wrong)
  ctx.metrics['failed_reads'] = len(lost)
  ctx.check(not wrong, f'reads served the holder\'s pre-outage copy as '
                       f'current after the owner went down: '
                       f'{list(wrong.items())[:3]}')
  ctx.check(not lost, f'fsynced data written while the holder was down is '
                      f'gone after a later, separate owner failure: '
                      f'{list(lost.items())[:3]}')
  _start_node(ctx, owner)
  time.sleep(5)
  bad = {f'node{i}': v for i in range(n)
         for v in [_verify(ctx, i, path, SIZE, seed1)] if v != 'ok'}
  ctx.check(not bad, f'after the owner returned: {bad}')


@test('repl_rolling_single_failures', 'repl', min_nodes=4,
      redeploy_after=True, timeout=5400)
def t_rolling_single_failures(ctx):
  """Every node in turn goes down and comes back while node0 (never killed)
  keeps rewriting a set of files with fsync. Only one node is ever down, so
  replication must keep every file readable throughout and every file must
  hold its last acknowledged version at the end, read from every node.
  This is the sequence a rolling upgrade produces."""
  n = len(ctx.hosts)
  root = ctx.p('rr')
  ctx.ok(0, 'mkdir', path=root)
  files = []
  for k in range(12):
    p = f'{root}/f{k}'
    files.append(p)
  # Every node but the writer goes down in turn, including the homes of the
  # files' directories and inodes: with one failure at a time the successor
  # serves all of it (directory blocks through their replicated CTE mirror,
  # inode records through the copy each home keeps on its successor).
  victims = list(range(1, n))
  ctx.note(f'victims (in order): {victims}')
  latest = {}
  ver = 0
  for p in files:
    ver += 1
    ctx.ok(0, 'write_file', path=p, size=4 * MiB, seed=ver, fsync=True,
           timeout=600)
    latest[p] = ver
  problems = []
  for v in victims:
    _stop_node(ctx, v)
    for p in files:  # rewrite every file while v is down
      ver += 1
      r = ctx.call(0, 'write_file', path=p, size=4 * MiB, seed=ver,
                   fsync=True, timeout=600)
      if r.get('ok'):
        latest[p] = ver
      else:
        problems.append((f'node{v} down', 'write', p, r.get('err')))
    for i in [x for x in range(n) if x != v]:
      for p in files:
        st = _verify(ctx, i, p, 4 * MiB, latest[p])
        if st != 'ok':
          problems.append((f'node{v} down', f'read node{i}', p, st))
    if problems and '_first_wrong' in ctx.metrics:
      # While the fault that produced it is still in place.
      _diagnose_first_wrong(ctx)
    _start_node(ctx, v)
    time.sleep(10)
  for i in range(n):
    for p in files:
      st = _verify(ctx, i, p, 4 * MiB, latest[p])
      if st != 'ok':
        problems.append(('end', f'read node{i}', p, st))
  ctx.metrics['problems'] = len(problems)
  ctx.metrics['victims'] = len(victims)
  _diagnose_first_wrong(ctx)
  wrong = [x for x in problems if str(x[-1]).startswith('WRONG')]
  ctx.check(not wrong, f'{len(wrong)} reads returned old bytes: {wrong[:3]}')
  ctx.check(not problems, f'{len(problems)} failures with only one node '
                          f'down at a time: {problems[:4]}')


def _cache_setup(ctx, tag):
  """A file written by node0 and read in full by a reader node that owns
  none of its path, so the reader's cache holds copies of remote pages.
  Returns (path, reader, seed)."""
  n = len(ctx.hosts)
  for k, p, readers in _clear_paths(ctx, tag, 'c', 24):
    ctx.ok(0, 'mkdir', path=p.rsplit('/', 1)[0])
    ctx.ok(0, 'write_file', path=p, size=SIZE, seed=50 + k, fsync=True,
           timeout=600)
    r = readers[0]
    ino = _ino(ctx, 0, p)
    remote = sum(1 for q in range(SIZE // MiB)
                 if page_owner(ino, q, n) != r)
    ctx.note(f'reader node{r} caches {remote}/{SIZE // MiB} remote pages')
    for _ in range(2):  # twice: the second read is the one served cached
      ctx.check(_verify(ctx, r, p, SIZE, 50 + k) == 'ok',
                f'node{r} cannot read the fresh file')
    return p, r, 50 + k
  raise TestUnsupported('no file path left a reader node clear of it')


@test('cache_holder_crash_misses_overwrite', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_cache_holder_crash(ctx):
  """A node with cached copies of a file crashes; while it is down the file
  is overwritten (fsynced) from node0, so the invalidation cannot reach it.
  When it comes back it must read the new bytes, not whatever its cache tier
  kept across the crash."""
  path, reader, seed = _cache_setup(ctx, 'cc')
  _stop_node(ctx, reader)
  ctx.ok(0, 'write_file', path=path, size=SIZE, seed=seed + 7, fsync=True,
         timeout=600)
  _start_node(ctx, reader)
  st = _verify(ctx, reader, path, SIZE, seed + 7)
  ctx.metrics['reader_after_restart'] = st
  ctx.check(st == 'ok', f'node{reader} after restarting: {st} (wanted the '
                        f'overwrite)')


@test('cache_home_restart_invalidates', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_cache_home_restart(ctx):
  """A reader caches copies of a file's pages; every OTHER node but the
  writer (the homes of most of those pages) crashes and restarts, then node0
  overwrites the file with fsync. A blob's home invalidates the nodes that
  registered a copy with it; a restarted home must still know them (its
  sharer directory is logged), or the reader keeps serving the old bytes."""
  n = len(ctx.hosts)
  path, reader, seed = _cache_setup(ctx, 'hr')
  homes = [i for i in range(n) if i not in (0, reader)]
  if not homes:
    raise TestUnsupported('no node besides the writer and the reader')
  for i in homes:
    _stop_node(ctx, i)
  for i in homes:
    _start_node(ctx, i)
  ctx.ok(0, 'write_file', path=path, size=SIZE, seed=seed + 11, fsync=True,
         timeout=600)
  st = _verify(ctx, reader, path, SIZE, seed + 11)
  ctx.metrics['reader_after_home_restart'] = st
  if st != 'ok':
    _diagnose_first_wrong(ctx)
  ctx.check(st == 'ok', f'node{reader} after its homes {homes} restarted: '
                        f'{st} (wanted the overwrite)')


@test('cache_holder_partitioned_misses_overwrite', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_cache_holder_partitioned(ctx):
  """A node with cached copies is cut off from every peer (alive, so it
  keeps its cache, but no invalidation can reach it) while node0 overwrites
  the file with fsync. During the split the reader may fail or block within
  the deadline, but it must never return the old bytes once the split heals
  and must converge to the new bytes."""
  n = len(ctx.hosts)
  cl = ctx.cl
  path, reader, seed = _cache_setup(ctx, 'cp')
  rh = ctx.hosts[reader]
  others = [i for i in range(n) if i != reader]
  cl.partition(rh, others)
  for i in others:
    cl.partition(ctx.hosts[i], [reader])
  # The cut-off node owns some of the file's pages; until the others have
  # declared it dead (3 missed liveness probes, ~10 s) writes to those pages
  # have nowhere to go and fail EIO. Wait for failover, then retry briefly.
  time.sleep(15)
  try:
    t0 = time.time()
    w = ctx.call(0, 'write_file', path=path, size=SIZE, seed=seed + 9,
                 fsync=True, timeout=600)
    while not w.get('ok') and time.time() - t0 < 60:
      time.sleep(5)
      w = ctx.call(0, 'write_file', path=path, size=SIZE, seed=seed + 9,
                   fsync=True, timeout=600)
    ctx.metrics['overwrite_after_split_s'] = round(time.time() - t0, 1)
    ctx.check(w.get('ok'), f'node0 overwrite during the split failed 75 s '
                           f'after it began: {w.get("err")}')
    during = _verify(ctx, reader, path, SIZE, seed + 9)
    ctx.metrics['reader_during_split'] = during
    if during == 'ok':
      ctx.note('reader read the new bytes during the split')
    elif during.startswith('WRONG'):
      ctx.note(f'reader during the split: {during} (cut off; checked again '
               f'after heal)')
  finally:
    parallel(cl.heal, cl.hosts)
  t0 = time.time()
  st = _verify(ctx, reader, path, SIZE, seed + 9)
  while st != 'ok' and time.time() - t0 < 30:
    time.sleep(2)
    st = _verify(ctx, reader, path, SIZE, seed + 9)
  ctx.metrics['converge_s'] = round(time.time() - t0, 1)
  if st != 'ok':
    _diagnose_first_wrong(ctx)
  ctx.check(st == 'ok', f'node{reader} 30 s after the split healed: {st}')


def _split(ctx, victim, peers=None):
  """Cut `victim` off from `peers` (default: every other node), both ways."""
  peers = [i for i in range(len(ctx.hosts)) if i != victim] \
      if peers is None else peers
  ctx.cl.partition(ctx.hosts[victim], peers)
  for i in peers:
    ctx.cl.partition(ctx.hosts[i], [victim])


def _overwrite_during_split(ctx, path, size, seed):
  """node0 overwrites `path` with fsync once the others have taken over for
  the node that was cut off (writes to its pages fail until then)."""
  time.sleep(15)
  t0 = time.time()
  w = ctx.call(0, 'write_file', path=path, size=size, seed=seed, fsync=True,
               timeout=600)
  while not w.get('ok') and time.time() - t0 < 60:
    time.sleep(5)
    w = ctx.call(0, 'write_file', path=path, size=size, seed=seed,
                 fsync=True, timeout=600)
  ctx.metrics['overwrite_after_split_s'] = round(time.time() - t0, 1)
  ctx.check(w.get('ok'), f'node0 overwrite during the split failed 75 s '
                         f'after it began: {w.get("err")}')


def _converge(ctx, nodes, path, size, seed, limit):
  """Read the file on `nodes` until all have the newest bytes. EIO may come
  first; old or foreign bytes never may. Returns the seconds it took."""
  t0, left = time.time(), list(nodes)
  while left:
    st = parallel(lambda i: _verify(ctx, i, path, size, seed), left)
    wrong = [f'node{i}: {s}' for i, s in zip(left, st)
             if str(s).startswith('WRONG')]
    ctx.check(not wrong, f'{round(time.time() - t0, 1)} s after the split '
                         f'healed: {"; ".join(wrong)}')
    left = [i for i, s in zip(left, st) if s != 'ok']
    ctx.check(not left or time.time() - t0 < limit,
              f'{limit} s after the split healed: {list(zip(left, st))}')
    if left:
      time.sleep(2)
  return round(time.time() - t0, 1)


@test('owed_blob_survives_failed_overwrite', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_owed_survives_failed_overwrite(ctx):
  """A node is cut off while node0 overwrites a file with fsync; pages the
  node owns are then newest on its stand-in. The split heals, and before the
  hand-back arrives the owner is given a write of the whole page (its disk
  fails it), a truncate to 0 and a delete (both made to fail), each held so
  that the hand-back arrives while it runs. None of them happened, so the
  stand-in's bytes must come back: reads may fail meanwhile, and must never
  return the bytes from before the split. Run with
  CLIO_TEST_HANDOFF_PUSH_DELAY_MS=8000: much less and the hand-back is over
  before the operations start, much more and it comes after they ended
  (metric pushes_put_off is then 0)."""
  cl, n, size = ctx.cl, len(ctx.hosts), 2 * SIZE
  _, path, free = next(_clear_paths(ctx, 'of', 'o', 48), (0, None, None))
  if not free:
    raise TestUnsupported('no file path left an owner clear of it')
  ctx.ok(0, 'mkdir', path=path.rsplit('/', 1)[0])
  v = free[0]
  vh = ctx.hosts[v]
  ctx.ok(0, 'write_file', path=path, size=size, seed=70, fsync=True,
         timeout=600)
  ino = _ino(ctx, 0, path)
  mine = [p for p in range(size // MiB) if page_owner(ino, p, n) == v]
  if len(mine) < 3:
    raise TestUnsupported(f'node{v} owns only {len(mine)} pages')
  ops = [(mine[0], f'put {MiB} 90'), (mine[1], 'truncate 0'),
         (mine[2], 'delete')]
  tag = f'{ino >> 32}.{ino & 0xffffffff}'
  log = f'{cl.run_dir}/logs/{vh}.runtime.log'

  def logged(pat):
    return int(sh(vh, f'grep -c "{pat}" {log}')[1].strip() or 0)
  rejoins = logged('REJOINED, marking alive')
  _split(ctx, v)
  try:
    _overwrite_during_split(ctx, path, size, 79)
    cl.arm_replace_hold(vh, 20000, ['truncate', 'delete'])
    cl.fail_tier(vh)
  finally:
    parallel(cl.heal, cl.hosts)
  t0 = time.time()
  # Until it knows it was cut off, the owner takes these for new operations.
  while logged('REJOINED, marking alive') == rejoins:
    if time.time() - t0 > 60:
      cl.revive_tier(vh)
      ctx.check(False, f'node{v} did not rejoin within 60 s')
    time.sleep(0.5)
  ctx.metrics['rejoin_s'] = round(time.time() - t0, 1)
  try:
    out = parallel(lambda o: sh(
        vh, f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 561.0 {tag} {o[0]} '
            f'{o[1]}', timeout=120)[1], ops)
  finally:
    cl.revive_tier(vh)
    cl.disarm_replace_hold(vh)
  for k, o in enumerate(out):
    rc = re.search(r'^rc=.*$', o, re.M)
    ctx.check(rc, f'cte_blob_op {ops[k][1]} printed no result: {o[-500:]}')
    out[k] = rc.group(0)
  ctx.metrics['op_rcs'] = dict(zip([o[1].split()[0] for o in ops], out))
  ctx.metrics['ops_s'] = round(time.time() - t0, 1)
  ctx.metrics['held'] = logged('test hook holds a')
  ctx.metrics['pushes_put_off'] = logged('put off a hand-back of')  # at info
  bad = [o for o in out if not re.fullmatch(r'rc=[1-9]\d*', str(o))]
  ctx.check(not bad, f'the operations were meant to fail: {out}')
  ctx.metrics['converge_s'] = _converge(ctx, range(n), path, size, 79, 120)
  # The caches may have hidden it: ask the owner's store itself.
  for p, _ in ops:
    want = f'{int.from_bytes(pattern(79, p * MiB, 8), "little"):x}'
    _, got = sh(vh, f'{cl.env_prefix()} {cl.bin_dir}/cte_search {tag} {p} '
                    f'--blob-info --local --pool 512.0 2>&1 | '
                    f'grep -oE "^replica 0.*"', timeout=60)
    ctx.check(f'size={MiB}' in got and f'words={want}' in got,
              f'page {p} at its owner node{v}: {got.strip()} (wanted '
              f'size={MiB} words={want})')


def _owned_pages(ctx, name, size, seed, first_page=True):
  """A fsynced file with at least two pages owned by a node that holds
  neither its names nor its inode; with `first_page` False, page 0 is not one
  of them. Returns (path, tag, node, pages)."""
  n, why = len(ctx.hosts), 'no file path left an owner clear of it'
  for _, path, free in _clear_paths(ctx, name, 'o', 48):
    ctx.ok(0, 'mkdir', path=path.rsplit('/', 1)[0])
    ctx.ok(0, 'write_file', path=path, size=size, seed=seed, fsync=True,
           timeout=600)
    ino = _ino(ctx, 0, path)
    mine = [p for p in range(size // MiB) if page_owner(ino, p, n) == free[0]]
    if len(mine) >= 2 and (first_page or 0 not in mine):
      return path, f'{ino >> 32}.{ino & 0xffffffff}', free[0], mine
    why = f'node{free[0]} owns pages {mine}'
  raise TestUnsupported(why)


def _logged(ctx, host, pat):
  """Count the lines of `host`'s runtime log that match `pat`."""
  log = f'{ctx.cl.run_dir}/logs/{host}.runtime.log'
  return int(sh(host, f'grep -cE "{pat}" {log}')[1].strip() or 0)


def _rejoins(ctx):
  """How often each node marked another one alive again, by host."""
  return {h: _logged(ctx, h, 'REJOINED, marking alive') for h in ctx.hosts}


def _await_rejoin(ctx, v, before):
  """Wait until every node took node v, cut off since `before` (_rejoins()),
  back, and v one of them. A node that still holds v dead sends its writes to
  the stand-in, and those are newer than what v has."""
  t0 = time.time()
  while any(k == before[h] for h, k in _rejoins(ctx).items()):
    ctx.check(time.time() - t0 < 60, f'node{v} did not rejoin within 60 s')
    time.sleep(0.5)


def _restart(ctx, i, started=None):
  """SIGKILL node i's runtime, start it again and mount. `started` is called
  between the two."""
  h = ctx.hosts[i]
  ctx.cl.kill_fuse(h)
  ctx.cl.kill_runtime(h)
  ctx.cl.start_runtime(h)
  ctx.check(ctx.cl.runtime_up(h), f'{h}: the runtime did not restart')
  if started is not None:
    started()
  ctx.check(ctx.cl.mount(h), f'{h}: remount failed')
  ctx.cl.agents.pop(h, None)


def _late_handback(ctx, name, restart=None, marks=None):
  """Hand-backs overtaken by a newer write of their owner (#1592). A node is
  cut off; node0 rewrites a file, cuts another short inside a page and
  empties a third, so a write, a truncate and a delete of pages the node
  owns wait on its stand-in. The split heals, but those hand-backs are held
  on their way. Meanwhile node0 truncates and rewrites all three files with
  fsync. Then the old hand-backs arrive, looking younger than they are by
  the time they were held: none may land. Page 0 is never among them: a
  truncate reads its size, so it waits for that hand-back. `restart` names
  the node to kill before they arrive: 'owner' or 'standin'. `marks` makes
  the owner forget its own changes as early as it may, and fills that
  memory."""
  cl, n, size = ctx.cl, len(ctx.hosts), 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, name, size, 70, False)
  vh, page = ctx.hosts[v], mine[-1]
  files = [path, path + '_cut', path + '_gone']
  if marks is not None:
    cl.extra_env['CLIO_TEST_OWNER_MARKS'] = str(marks)
    try:
      _restart(ctx, v)
    finally:
      del cl.extra_env['CLIO_TEST_OWNER_MARKS']
    _converge(ctx, range(n), path, size, 70, 60)
  pages = [mine]
  for k in (1, 2):
    for a in range(48):
      f = f'{files[k]}{a}'
      if v in _path_owners(ctx, f):
        continue
      ctx.ok(0, 'write_file', path=f, size=size, seed=70, fsync=True,
             timeout=600)
      ino = _ino(ctx, 0, f)
      own = [p for p in range(size // MiB) if page_owner(ino, p, n) == v]
      if own and 0 not in own:
        files[k] = f
        pages.append(own)
        break
      ctx.ok(0, 'unlink', path=f)
    ctx.check(len(pages) == k + 1, f'no file with a page on node{v}')
  rejoins = _rejoins(ctx)
  _split(ctx, v)
  try:
    _overwrite_during_split(ctx, files[0], size, 79)
    ctx.ok(0, 'truncate', path=files[1], size=pages[1][-1] * MiB + 1000,
           timeout=600)
    ctx.ok(0, 'truncate', path=files[2], size=0, timeout=600)
    cl.hold_pushes(vh, ['write', 'truncate', 'delete'])
  finally:
    parallel(cl.heal, cl.hosts)
  t0 = time.time()
  try:
    _await_rejoin(ctx, v, rejoins)
    # Grown first, the emptied file's pages are deleted again by the rewrite.
    # Written to as they are, its parts of a page would wait for the delete.
    ctx.ok(0, 'truncate', path=files[2], size=size, timeout=600)
    for f in files:
      ctx.ok(0, 'write_file', path=f, size=size, seed=88, fsync=True,
             timeout=600)
    if marks is not None:
      ctx.ok(0, 'write_file', path=ctx.p('fill'), size=64 * MiB, seed=5,
             fsync=True, timeout=600)
    time.sleep(10)  # the longer, the younger the old changes look
    ctx.metrics['held'] = _logged(ctx, vh, 'test hook holds back')
    ctx.check(ctx.metrics['held'] > 0, 'no hand-back was held')
    if restart is not None:
      # The filesystem may itself need a hand-back to come up: let them go.
      _restart(ctx, v if restart == 'owner' else (v + 1) % n,
               lambda: cl.hold_pushes(vh, []))
  finally:
    cl.hold_pushes(vh, [])
  time.sleep(5)
  ctx.metrics['refused'] = _logged(ctx, vh, 'REFUSED hand-back')
  ctx.metrics['voided'] = _logged(ctx, vh, 'and will not land')
  for k, f in enumerate(files):
    ctx.metrics[f'converge{k}_s'] = _converge(ctx, range(n), f, size, 88, 120)
  want = f'{int.from_bytes(pattern(88, page * MiB, 8), "little"):x}'
  _, got = sh(vh, f'{cl.env_prefix()} {cl.bin_dir}/cte_search {tag} {page} '
                  f'--blob-info --local --pool 512.0 2>&1 | '
                  f'grep -oE "^replica 0.*"', timeout=60)
  ctx.check(f'size={MiB}' in got and f'words={want}' in got,
            f'page {page} at its owner node{v}: {got.strip()} (wanted '
            f'size={MiB} words={want})')


def _put_page(ctx, i, tag, page, seed, size=MiB):
  """Write the first `size` bytes of page `page` into node i's write-back
  cache, as a put that was sent to that node as the one serving the page."""
  cl, h = ctx.cl, ctx.hosts[i]
  out = sh(h, f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 567.0 {tag} '
              f'{page} put {size} {seed}', timeout=120)[1]
  ctx.check(re.search(r'^rc=0', out, re.M),
            f'node{i} did not take the write of page {page}: {out[-300:]}')


def _append_page(ctx, i, path):
  """Append 1 MiB to the file on node i, without an fsync. Returns the open
  handle: under the write-back profile a close fsyncs, and that would wait
  for the flush the test holds."""
  h = ctx.ok(i, 'open', path=path, flags='wa')
  ctx.ok(i, 'fwrite', h=h, length=MiB, seed=90, timeout=600)
  return h


def _held_flush(ctx, name, holder, append=False):
  """A write-back cache flushes an old write of a page late (#1592), after
  newer ones were fsynced. `holder` is the node whose flushes are held:
  'standin' took the old write for the page's owner, which was cut off, and
  the newer one is made once the owner is back; 'owner' took it just before
  it was cut off, and the newer one is made on its stand-in. With `append`
  the old write is an append that makes the page, through the mount."""
  cl, n, size = ctx.cl, len(ctx.hosts), 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, name, size, 70, False)
  late = (v + 1) % n if holder == 'standin' else v
  lh, page = ctx.hosts[late], mine[-1]
  writer = next(i for i in range(n) if i not in (v, late))
  if append:
    ctx.ok(0, 'truncate', path=path, size=page * MiB, timeout=600)
    # Durable before the outage: else the rewrite's fsync rightly says EIO.
    h = ctx.ok(0, 'open', path=path, flags='rw')
    ctx.ok(0, 'fsync', h=h, timeout=600)
    ctx.ok(0, 'close', h=h, timeout=600)
    size = (page + 1) * MiB

  opened = []

  def old_write():
    if append:
      opened.append(_append_page(ctx, late, path))
    else:
      _put_page(ctx, late, tag, page, 90)

  def rewrite():
    ctx.ok(writer, 'write_file', path=path, size=size, seed=88, fsync=True,
           timeout=600)

  if holder == 'owner':
    cl.hold_flushes(lh, True)
    old_write()
  rejoins = _rejoins(ctx)
  _split(ctx, v)
  try:
    try:
      time.sleep(15)
      if holder == 'standin':
        cl.hold_flushes(lh, True)
        old_write()
      else:
        rewrite()
    finally:
      parallel(cl.heal, cl.hosts)
    if holder == 'standin':
      _await_rejoin(ctx, v, rejoins)
      w = threading.Thread(target=rewrite)
      w.start()
      time.sleep(8)  # its pages land; its fsync waits for the held flush
      ctx.metrics['held'] = _logged(ctx, lh, 'test hook holds a flush')
      cl.hold_flushes(lh, False)
      w.join()
    else:
      time.sleep(15)  # the hand-back lands
      ctx.metrics['held'] = _logged(ctx, lh, 'test hook holds a flush')
  finally:
    cl.hold_flushes(lh, False)
  time.sleep(10)
  for h in opened:  # its own fsync may report the dropped append
    ctx.metrics['append_close'] = \
        str(ctx.call(late, 'close', h=h, timeout=600).get('err'))
  for i in range(n):
    ctx.call(i, 'drop_caches')
  ctx.metrics['converge_s'] = _converge(ctx, range(n), path, size, 88, 60)
  ctx.metrics['dropped'] = _logged(ctx, lh, 'the older write is dropped')


@test('late_flush_of_standin', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_late_flush_of_standin(ctx):
  """A stand-in's buffered write never lands over the owner's newer one."""
  _held_flush(ctx, 'lfs', 'standin')


@test('late_append_of_standin', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_late_append_of_standin(ctx):
  """The same for an append a stand-in took."""
  _held_flush(ctx, 'las', 'standin', append=True)


@test('late_flush_of_owner', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_late_flush_of_owner(ctx):
  """An owner's buffered write from before a split never lands over what its
  stand-in took during it."""
  _held_flush(ctx, 'lfo', 'owner')


@test('late_append_of_owner', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_late_append_of_owner(ctx):
  """The same for an append the owner took."""
  _held_flush(ctx, 'lao', 'owner', append=True)


@test('fsync_after_dropped_write', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_fsync_after_dropped_write(ctx):
  """An owner buffers a write to the first half of a page and is cut off. Its
  stand-in takes and fsyncs the second half. Until changes carry ranges
  (#1603) the owner drops its half when it is back, so the next fsync of every
  handle that was open must fail, and only that one: the file stays usable."""
  cl, n, size, half = ctx.cl, len(ctx.hosts), 2 * SIZE, MiB // 2
  path, tag, v, mine = _owned_pages(ctx, 'fdw', size, 70, False)
  vh, page = ctx.hosts[v], mine[-1]
  writer = next(i for i in range(n) if i != v)
  hs = [ctx.ok(v, 'open', path=path, flags='rw') for _ in range(2)]
  w = ctx.ok(writer, 'open', path=path, flags='rw')
  cl.hold_flushes(vh, True)
  rejoins = _rejoins(ctx)
  try:
    _put_page(ctx, v, tag, page, 90, half)
    _split(ctx, v)
    try:
      time.sleep(15)
      ctx.ok(writer, 'fpwrite', h=w, off=page * MiB + half, length=half,
             seed=88, timeout=600)
      ctx.ok(writer, 'fsync', h=w, timeout=600)
    finally:
      parallel(cl.heal, cl.hosts)
    _await_rejoin(ctx, v, rejoins)
  finally:
    cl.hold_flushes(vh, False)
  got = []
  for h in hs:
    got.append([str(ctx.call(v, 'fsync', h=h, timeout=600).get('err'))
                for _ in range(2)])
  dropped = _logged(ctx, vh, 'the older write is dropped')
  ctx.metrics.update(fsyncs=got, dropped=dropped)
  ctx.check(dropped > 0, 'the buffered write was not dropped')
  ctx.check(all('EIO' in g[0] for g in got),
            f'a buffered write was dropped and an fsync returned 0: {got}')
  ctx.check(all(g[1] == 'None' for g in got),
            f'the loss was reported twice to one handle: {got}')
  ctx.ok(v, 'fpwrite', h=hs[0], off=page * MiB, length=half, seed=88)
  ctx.ok(v, 'fsync', h=hs[0], timeout=600)
  for i in range(n):
    ctx.call(i, 'drop_caches')
    bad = ctx.ok(i, 'fpread_verify', h=ctx.ok(i, 'open', path=path),
                 off=page * MiB, length=MiB, seed=88, timeout=600)
    ctx.check(not bad, f'node{i}: page {page} after the rewrite: {bad}')


@test('late_handback', 'repl', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_late_handback(ctx):
  """See _late_handback."""
  _late_handback(ctx, 'lh')


@test('late_handback_owner_restarts', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_late_handback_owner(ctx):
  """The owner must still know what it changed after a restart."""
  _late_handback(ctx, 'lo', restart='owner')


@test('late_handback_standin_restarts', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_late_handback_standin(ctx):
  """The stand-in must still know how old its changes are."""
  _late_handback(ctx, 'ls', restart='standin')


@test('late_handback_after_pruning', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_late_handback_pruned(ctx):
  """An owner short of memory for its own changes keeps those that matter."""
  _late_handback(ctx, 'lp', marks=4)


def _owner_write_unnoticed(ctx, name, one_way):
  """The start of a split isn't symmetric (#1592): the others declare a node
  dead and its stand-in takes writes, while the node itself is 120 s slower
  to declare anyone dead (test hook). It replaces its pages then, the newest
  write of them, and is killed before it noticed. After its restart the
  stand-in's older copies must not land over them. `one_way`: nothing the
  node sends arrives, its pongs included, except its pings; everything sent
  to it does, the answers to its pings included."""
  cl, n, size = ctx.cl, len(ctx.hosts), 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, name, size, 70)
  vh = ctx.hosts[v]
  cl.extra_env['CLIO_TEST_DEATH_VERDICT_DELAY_MS'] = '120000'
  if one_way:
    cl.extra_env['CLIO_TEST_PARTITION_KEEP_PINGS'] = '1'
  try:
    _restart(ctx, v)
  finally:
    del cl.extra_env['CLIO_TEST_DEATH_VERDICT_DELAY_MS']
    cl.extra_env.pop('CLIO_TEST_PARTITION_KEEP_PINGS', None)
  _converge(ctx, range(n), path, size, 70, 60)
  time.sleep(10)  # what the restart left open is settled
  dead = _logged(ctx, vh, 'marked as DEAD')
  if one_way:
    cl.partition(vh, [i for i in range(n) if i != v])
  else:
    _split(ctx, v)
  try:
    _overwrite_during_split(ctx, path, size, 79)
    time.sleep(1)
    for p in mine:
      out = sh(vh, f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 561.0 {tag} '
                   f'{p} put {MiB} 90', timeout=120)[1]
      ctx.check(re.search(r'^rc=0', out, re.M),
                f'the owner did not take the write of page {p}: {out[-300:]}')
    ctx.check(_logged(ctx, vh, 'marked as DEAD') == dead,
              f'node{v} noticed the split before it was killed')
    cl.kill_fuse(vh)
    cl.kill_runtime(vh)
  finally:
    parallel(cl.heal, cl.hosts)
  cl.start_runtime(vh)
  ctx.check(cl.runtime_up(vh), f'{vh}: the runtime did not restart')
  ctx.check(cl.mount(vh), f'{vh}: remount failed')
  cl.agents.pop(vh, None)
  others = [p for p in range(size // MiB) if p not in mine]
  time.sleep(20)  # the hand-backs come within a few seconds
  bad = []
  for p in range(size // MiB):
    want = pattern(79, p * MiB, 4096) if p in others else b'\x5a' * 4096
    got = ctx.ok(v, 'read_hex', path=path, off=p * MiB, length=4096)
    if bytes.fromhex(got) != want:
      bad.append(p)
  ctx.metrics['refused'] = _logged(ctx, vh, 'REFUSED hand-back|will not land')
  ctx.check(not bad, f'node{v} reads other bytes than the newest in pages '
                     f'{bad} (it replaced {mine})')


@test('owner_write_before_it_notices_split', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_owner_write_unnoticed(ctx):
  """Nothing passes in either direction."""
  _owner_write_unnoticed(ctx, 'ow', False)


@test('owner_write_while_its_pongs_are_lost', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_owner_write_pongs_lost(ctx):
  """Its peers answer every ping of the owner and still declare it dead."""
  _owner_write_unnoticed(ctx, 'op', True)


@test('owner_logs_only_when_needed', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_owner_logs_when_needed(ctx):
  """A node logs its own changes (#1592) while its peers may have given it
  up: not in a healthy cluster, always when its time limit differs from
  theirs."""
  cl, size = ctx.cl, 2 * SIZE
  path, _, v, _ = _owned_pages(ctx, 'ln', size, 70)
  vh = ctx.hosts[v]

  def log_size(seed):
    time.sleep(10)
    ctx.ok(0, 'write_file', path=path, size=size, seed=seed, fsync=True,
           timeout=600)
    _, out = sh(vh, f'cat {cl.local_root}/data/cte_handoff_log.*.owner '
                    f'| wc -c')
    return int(out.strip())
  ctx.metrics['healthy_bytes'] = log_size(71)
  cl.extra_env['CLIO_PROBE_SILENCE_S'] = '15'
  try:
    _restart(ctx, v)
  finally:
    del cl.extra_env['CLIO_PROBE_SILENCE_S']
  ctx.metrics['other_limit_bytes'] = log_size(72)
  ctx.check(ctx.metrics['healthy_bytes'] == 0, 'logged without need')
  ctx.check(ctx.metrics['other_limit_bytes'] > 0,
            'did not log although its peers may give it up sooner')


def _puts(ctx, i, tag, page, ms, out):
  """Overlapping 1000-byte writes (0x5a) to the start of a page, below the
  caches of node i, for `ms`; what the tool printed goes to out['puts']."""
  cl = ctx.cl
  out['puts'] = sh(ctx.hosts[i], f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op '
                   f'561.0 {tag} {page} puts 1000 90 {ms}',
                   timeout=ms / 1000 + 120)[1]
  out['done'] = time.time()


def _page_head(ctx, i, tag, page):
  """The first 4096 bytes of a page as its owner's store has them."""
  cl = ctx.cl
  out = sh(ctx.hosts[i], f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 512.0 '
                         f'{tag} {page} get 4096 0', timeout=60)[1]
  m = re.search(r'^data=([0-9a-f]+)$', out, re.M)
  ctx.check(m, f'page {page} at its owner: {out[-300:]}')
  return bytes.fromhex(m.group(1))


@test('handback_under_constant_writes', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_handback_constant_writes(ctx):
  """A running write of a blob holds back hand-backs of it (#1592). The owner
  writes a part of one page all the time, four writes at once, from before
  its stand-in changes the file until long after the split: what it is owed
  must be settled while they go on, for that page as for the others. The
  runtime says so in a line of level "info", which the suite's level hides, so
  the volume is started anew with that level."""
  cl = ctx.cl
  cl.extra_env['CTP_LOG_LEVEL'] = 'info'
  try:
    ctx.check(redeploy(cl, ctx.note), 'the cluster with log level info')
    ctx.ok(0, 'makedirs', path=ctx.dir)
    _settled_during_writes(ctx)
  finally:
    cl.extra_env.pop('CTP_LOG_LEVEL', None)


def _settled_during_writes(ctx):
  """The rest of t_handback_constant_writes, at log level info."""
  cl, n, size = ctx.cl, len(ctx.hosts), 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, 'hc', size, 70)
  vh, out = ctx.hosts[v], {}
  settled = 'nothing is owed to this node any more'
  _split(ctx, v)
  try:
    t = threading.Thread(target=_puts,
                         args=(ctx, v, tag, mine[0], 150000, out))
    t.start()
    _overwrite_during_split(ctx, path, size, 79)
    before = _logged(ctx, vh, settled)
  finally:
    parallel(cl.heal, cl.hosts)
  t0 = time.time()
  while _logged(ctx, vh, settled) == before and time.time() - t0 < 60:
    time.sleep(0.5)
  ctx.metrics['settled_s'] = round(time.time() - t0, 1)
  ctx.check('done' not in out, 'the writes ended too early')
  ctx.check(_logged(ctx, vh, settled) > before,
            f'node{v} is still owed blobs 60 s after the split healed')
  t.join()
  ctx.metrics['puts'] = out['puts'].strip().split('\n')[-2:]
  ctx.check(re.search(r'^rc=0', out['puts'], re.M), f'{out["puts"][-300:]}')
  for p in mine[1:]:
    ctx.check(_page_head(ctx, v, tag, p) == pattern(79, p * MiB, 4096),
              f'page {p} at its owner is not what the stand-in took')
  ctx.check(_page_head(ctx, v, tag, mine[0])[:1000] == b'\x5a' * 1000,
            f'page {mine[0]} at its owner lost its own last write')


@test('partial_write_waits_for_handback', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_partial_write_waits(ctx):
  """A write of a part of an owed page needs the rest of it first, and a
  hand-back waits for the writes that run (#1592): neither may wait for the
  other. The hand-backs are held on their way until the writes are there;
  once released, all must be done soon, and the page has both."""
  cl, size = ctx.cl, 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, 'pw', size, 70)
  vh, out = ctx.hosts[v], {}
  rejoins = _rejoins(ctx)
  _split(ctx, v)
  try:
    _overwrite_during_split(ctx, path, size, 79)
    cl.hold_pushes(vh, ['write'])
  finally:
    parallel(cl.heal, cl.hosts)
  _await_rejoin(ctx, v, rejoins)
  t = threading.Thread(target=_puts, args=(ctx, v, tag, mine[0], 2000, out))
  t.start()
  time.sleep(6)
  waited = 'done' not in out
  cl.hold_pushes(vh, [])
  t1 = time.time()
  t.join(60)
  ctx.check('done' in out, 'the writes still wait 60 s after the hand-backs '
                           'were let go')
  ctx.metrics['done_after_s'] = round(out['done'] - t1, 1)
  ctx.metrics['puts'] = out['puts'].strip().split('\n')[-2:]
  ctx.check(waited, 'the writes did not wait for the rest of the page')
  ctx.check(re.search(r'^rc=0', out['puts'], re.M), f'{out["puts"][-300:]}')
  want = b'\x5a' * 1000 + pattern(79, mine[0] * MiB, 4096)[1000:]
  ctx.check(_page_head(ctx, v, tag, mine[0]) == want,
            f'page {mine[0]} at its owner is not the write over what the '
            f'stand-in took')


@test('standin_write_after_owners', 'repl', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_standin_write_after_owners(ctx):
  """Both sides of a split change a page (#1592): the owner replaces it, and
  later node0 overwrites the file with fsync through the stand-in, which
  still holds the owner dead. The later write was acknowledged: after the
  split heals every node must read it."""
  cl, size = ctx.cl, 2 * SIZE
  path, tag, v, mine = _owned_pages(ctx, 'sw', size, 70)
  vh = ctx.hosts[v]
  _split(ctx, v)
  try:
    time.sleep(15)
    for p in mine:
      out = sh(vh, f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 561.0 {tag} '
                   f'{p} put {MiB} 90', timeout=120)[1]
      ctx.check(re.search(r'^rc=0', out, re.M),
                f'the owner did not take the write of page {p}: {out[-300:]}')
    _overwrite_during_split(ctx, path, size, 79)
  finally:
    parallel(cl.heal, cl.hosts)
  ctx.metrics['converge_s'] = _converge(ctx, range(len(ctx.hosts)), path,
                                        size, 79, 120)


@test('partition_with_another_node_down', 'repl', min_nodes=4,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_partition_with_another_down(ctx):
  """One node is down before another is cut off, and stays down while the
  split heals: the returning node must not wait for a list from it (it can
  have changed nothing), and must never serve the bytes from before the
  split. The node that was down then comes back and reads the same. Four
  nodes: the side that goes on must see half of them, or it is a minority
  and refuses the overwrite."""
  path, reader, seed = _cache_setup(ctx, 'pd')
  n = len(ctx.hosts)
  # The path may need the node that goes down: its directories and inode then
  # fail over to one that is up.
  down = next(i for i in range(1, n) if i != reader)
  _stop_node(ctx, down)
  time.sleep(15)
  _split(ctx, reader, [i for i in range(n) if i not in (reader, down)])
  try:
    _overwrite_during_split(ctx, path, SIZE, seed + 9)
  finally:
    parallel(ctx.cl.heal, [h for i, h in enumerate(ctx.hosts) if i != down])
  up = [i for i in range(n) if i != down]
  ctx.metrics['converge_s'] = _converge(ctx, up, path, SIZE, seed + 9, 60)
  ctx.cl.heal(ctx.hosts[down])
  _start_node(ctx, down)
  ctx.metrics['down_converge_s'] = _converge(ctx, range(n), path, SIZE,
                                             seed + 9, 120)
