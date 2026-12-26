"""What a node that reaches everyone gets from an owner that most of the others
hold dead: errors, in bounded time, and nothing half done."""

import itertools
import os
import time

from agent import pattern
from placement import page_owner
from suite import redeploy, test
from tests_drop import (_SIZE, _all_same, _count, _directory, _read_after, _roles)
from tests_owner import (_files_of, _knows_it_is_cut_off)
from tests_fault import _cut_off_and_heal, _log_size, inode_home

_PAGE = 1 << 20
_WHOLE = 3 * _PAGE


def _file_with(ctx, d, names, owner, page, writer, reader):
  """@return (path, seed) of a new file of three pages in directory `d`, of
  which only number `page` is `owner`'s"""
  n = len(ctx.hosts)
  for k in names:
    p = f'{d}/c{k}'
    ctx.ok(writer, 'write_file', path=p, size=4096, seed=k, fsync=True)
    ino = ctx.ok(writer, 'stat', path=p)['ino']
    if [page_owner(ino, q, n) == owner for q in range(3)] == \
        [q == page for q in range(3)] and inode_home(ctx, writer, p) != owner:
      ctx.ok(writer, 'write_file', path=p, size=_WHOLE, seed=k, fsync=True)
      ctx.ok(reader, 'read_hex', path=p)
      return p, k
  ctx.check(False, 'no file with that page at the node')


def _directory_with_home(ctx, owner, writer, want):
  """@return a directory (see _directory) whose files have their home at a node
  for which want(node) is true"""
  for _ in range(40):
    d = _directory(ctx, owner, writer)
    ctx.ok(writer, 'write_file', path=f'{d}/probe', size=1, seed=0)
    if want(inode_home(ctx, writer, f'{d}/probe')):
      return d
  ctx.check(False, 'no directory with such a home')


def _cut(ctx, i, path, size, handle):
  """Node i cuts the file. @return (None or the error, seconds)"""
  t0 = time.time()
  r = ctx.call(i, 'truncate', path=path, size=size, timeout=180) \
      if handle is None else \
      ctx.call(i, 'ftruncate', h=handle, size=size, timeout=180)
  return None if r.get('ok') else r.get('err'), round(time.time() - t0, 1)


def _what_is_wrong(ctx, i, path, seed, size, err):
  """Whether node i sees the file as it must be after a cut to `size` that was
  answered with `err`, once the file has been made longer again: its old bytes
  up to where it was cut, then zeros. @return None or what is wrong"""
  r = ctx.call(i, 'read_hex', path=path, timeout=120)
  if not r.get('ok'):
    return f'read: {r.get("err")}'
  got, was = bytes.fromhex(r['ret']), pattern(seed, 0, _WHOLE)
  if len(got) != _WHOLE:
    return f'{len(got)} bytes'
  same = next((q for q in range(0, _WHOLE, 4096)
               if got[q:q + 4096] != was[q:q + 4096]), _WHOLE)
  while same < _WHOLE and got[same] == was[same]:
    same += 1
  if any(got[same:]):
    return f'old bytes after a gap at {same}'
  # A block of the pattern may begin with a zero of its own.
  if not err and not size <= same <= size + 8:
    return f'cut at {same}, not {size}'
  return f'only {same} bytes left' if same < size else None


@test('cuts_past_a_cut_off_owner', 'fault', min_nodes=5, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_cuts_past_a_cut_off_owner(ctx):
  """While an owner is cut off from most nodes, one that still reaches it (and
  the owner itself) cuts and deletes files. The file's home cuts the pages: if
  that is one of the others, it cuts them at the owner's stand-in. If it is the
  node that still reaches the owner, a cut of the owner's page must fail.
  After an answered cut the old bytes must not come back when the file grows
  after the link is back."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  cuts = [(owner + 1 + i) % n for i in range(n // 2 + 1)]
  writer = cuts[-1]
  names = itertools.count(1)
  own = _directory_with_home(ctx, owner, writer, lambda h: h == reader)
  other = _directory_with_home(ctx, owner, writer, lambda h: h in cuts)
  cases, own_log = [], _log_size(ctx, ctx.hosts[owner])
  sizes = (0, 6000, 2 * _PAGE, _PAGE + 6000)
  for j, (d, page, size) in enumerate(
      itertools.product((own, other), range(3), sizes)):
    p, k = _file_with(ctx, d, names, owner, page, writer, reader)
    # Every size both by name and through a file that was open before.
    h = ctx.ok(reader, 'open', path=p, flags='rw') if (j + page) % 2 else None
    cases.append((reader, p, k, size, h, d == own and
                  size < (page + 1) * _PAGE))
  for page in range(3):
    p, k = _file_with(ctx, other, names, owner, page, writer, reader)
    h = ctx.ok(owner, 'open', path=p, flags='rw')
    cases.append((owner, p, k, 6000, h, True))
  dead = [_file_with(ctx, d, names, owner, q, writer, reader)
          for d in (own, other) for q in range(3)]
  res = {}

  def meanwhile():
    _knows_it_is_cut_off(ctx, owner, cuts, own_log)
    for i, p, _, size, h, _ in cases:
      res[p] = _cut(ctx, i, p, size, h)
    for p, _ in dead:
      r = ctx.call(reader, 'unlink', path=p, timeout=180)
      res[p] = (None if r.get('ok') else r.get('err'), 0)

  _cut_off_and_heal(ctx, owner, cuts=cuts, meanwhile=meanwhile)
  time.sleep(30)
  ctx.note('cuts: ' + str([('owner' if i == owner else 'node', size, needs,
                            res[p]) for i, p, _, size, _, needs in cases]))
  ctx.note(f'deletes: {[res[p][0] for p, _ in dead]}')
  bad = []
  for i, p, k, size, h, needs in cases:
    if h is not None:
      ctx.call(i, 'close', h=h)
    if i == reader and bool(res[p][0]) != needs:
      bad.append((p, 'answered' if needs else 'refused', size, res[p]))
    ctx.ok(writer, 'truncate', path=p, size=_WHOLE)
    for j in range(n):
      w = _what_is_wrong(ctx, j, p, k, size, res[p][0])
      if w:
        bad.append((p, f'node{j}', size, res[p], w))
  for p, k in dead:
    seen = [ctx.call(i, 'exists', path=p).get('ret') for i in range(n)]
    if res[p][0] is None:
      if any(s is not False for s in seen):
        bad.append((p, 'deleted, but there', seen))
      ctx.ok(writer, 'write_file', path=p, size=100, seed=k + 1, fsync=True)
      ctx.ok(writer, 'truncate', path=p, size=_WHOLE)
      for i in range(n):
        got = bytes.fromhex(ctx.ok(i, 'read_hex', path=p))
        if got != pattern(k + 1, 0, 100) + bytes(_WHOLE - 100):
          bad.append((p, f'node{i}: wrong after it was made again'))
  slow = max(t for _, t in res.values())
  ctx.metrics['slowest_cut_s'] = slow
  ctx.check(not bad, f'{len(bad)} wrong: {bad[:8]}')
  ctx.check(slow < 60, f'a cut took {slow} s')


def _timed(ctx, i, op, **args):
  """@return (the reply, seconds)"""
  t0 = time.time()
  r = ctx.call(i, op, timeout=400, **args)
  return r, round(time.time() - t0, 2)


def _with_a_cache_of(ctx, gib):
  """Start the cluster again with this much shared cache on each node"""
  name = 'CLIO_FS_SUITE_SHM_CACHE_GB'
  was = os.environ.get(name)
  os.environ[name] = str(gib)
  try:
    ctx.check(redeploy(ctx.cl, ctx.note), 'the cluster did not start again')
    ctx.ok(0, 'makedirs', path=ctx.dir)
  finally:
    if was is None:
      del os.environ[name]
    else:
      os.environ[name] = was


def _write_and_sync(ctx, i, path, size, seed):
  """Node i overwrites a file in place and syncs it.
  @return (None or the first error, seconds of the write, of the fsync)"""
  h, t0 = ctx.call(i, 'open', path=path, flags='rw', timeout=120), 0
  if not h.get('ok'):
    return f'open: {h.get("err")}', t0, t0
  w, tw = _timed(ctx, i, 'fpwrite', h=h['ret'], off=0, length=size, seed=seed)
  y, ty = _timed(ctx, i, 'fsync', h=h['ret'])
  c = ctx.call(i, 'close', h=h['ret'], timeout=120)
  err = next((f'{s}: {r.get("err")}' for s, r in
              (('write', w), ('fsync', y), ('close', c)) if not r.get('ok')),
             None)
  return err, tw, ty


@test('waits_for_a_cut_off_owner_end', 'fault', min_nodes=5,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_waits_for_a_cut_off_owner_end(ctx):
  """While an owner is cut off from most nodes, one that still reaches it reads
  many of its pages: at most the first read may wait for a stand-in. Then it
  overwrites and syncs files: each fsync ends, with an error if the data isn't
  at the stand-in. Last it writes more than its shared cache holds."""
  n, big = len(ctx.hosts), 3 << 30
  owner, reader = _roles(ctx)
  cuts = [(owner + 1 + i) % n for i in range(n // 2 + 1)]
  writer = cuts[-1]
  _with_a_cache_of(ctx, 2)
  files = _files_of(ctx, owner, reader, writer, 30)
  large = f'{files[0][1]}.large'
  ctx.ok(writer, 'write_file', path=large, size=big, seed=1, fsync=True,
         timeout=300)
  own_log = _log_size(ctx, ctx.hosts[owner])
  reads, writes, whole = [], {}, []

  def meanwhile():
    _knows_it_is_cut_off(ctx, owner, cuts, own_log)
    for k, p in files:
      r, t = _timed(ctx, reader, 'read_hex', path=p)
      reads.append(('ok' if r.get('ok') else r.get('err'), t))
    for k, p in files[:10]:
      writes[p] = _write_and_sync(ctx, reader, p, _SIZE, k + 5000)
    whole.append(_write_and_sync(ctx, reader, large, big, 2))
    r, t = _timed(ctx, reader, 'write_file', path=f'{large}.2', size=_PAGE,
                  seed=3, fsync=True)
    whole.append((None if r.get('ok') else r.get('err'), t))

  _cut_off_and_heal(ctx, owner, cuts=cuts, meanwhile=meanwhile)
  time.sleep(30)
  slow = [t for _, t in reads if t > 1]
  ctx.note(f'reads: {_count(e for e, _ in reads)}; over 1 s: {slow}')
  ctx.note(f'writes (error, write s, fsync s): {list(writes.values())}')
  ctx.note(f'{big >> 20} MiB, then 1 MiB in a new file: {whole}')
  new = {p: k + 5000 for k, p in files}
  same = _all_same(ctx, range(n), files[:10], new)
  ctx.note(f'afterwards, on all nodes: {same}')
  lost = [p for p, (err, _, _) in writes.items() if not err and any(
      _read_after(ctx, i, p, new[p]) != 'right' for i in range(n))]
  sums = {ctx.ok(i, 'sha256', path=large, timeout=300)['sha256']
          for i in range(n)}
  # From empty: a file keeps the error of a failed fsync until then.
  r = ctx.call(reader, 'write_file', path=large, size=big, seed=4, fsync=True,
               timeout=400)
  err = None if r.get('ok') else r.get('err')
  good = [ctx.call(i, 'verify_file', path=large, size=big, seed=4,
                   timeout=300).get('ok') for i in range(n)]
  last = max([t for w in writes.values() for t in w[1:]] +
             [t for w in whole for t in w[1:]])
  ctx.metrics.update(slowest_read_s=max(t for _, t in reads),
                     slowest_write_or_sync_s=last)
  ctx.check(len(slow) <= 2, f'{len(slow)} of {len(reads)} reads waited: {slow}')
  ctx.check(all(e != 'ok' for e, _ in reads), f'reads answered: {reads}')
  ctx.check(last < 120, f'a write or fsync took {last} s')
  ctx.check(not lost, f'written without an error, but not there: {lost}')
  ctx.check(len(sums) == 1, 'the nodes read different contents')
  ctx.check(not err and all(good), f'a new write afterwards: {err}, {good}')
