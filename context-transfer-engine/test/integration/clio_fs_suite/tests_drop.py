"""Pages a node caches while others can't reach their owner: every change made
meanwhile must reach that node too, also if it misses nobody itself."""

import time

from agent import pattern
from placement import (blob_hash, page_owner, root_inode_home, root_tag,
                       tag_of_ino)
from suite import test
from tests_fault import (_await_log, _bring_back, _cut_off_and_heal,
                         _down_and_dead, _log_size, inode_home)

_SIZE = 16384


def _directory(ctx, owner, i):
  """@return a new directory in "/" of which node `owner` keeps nothing"""
  n = len(ctx.hosts)
  for k in range(60):
    d = f'{ctx.cl.mnt}/drop_{ctx.dir.rsplit("/", 1)[-1]}_{k}'
    ctx.ok(i, 'mkdir', path=d)
    tag = tag_of_ino(ctx.ok(i, 'stat', path=d)['ino'])
    if inode_home(ctx, i, d) != owner and \
        blob_hash(*tag, 'd.0') % n != owner:
      return d
  ctx.check(False, 'no directory that the node has nothing of')


def _files_of(ctx, owner, reader, writer, want):
  """@return [(k, path)] of `want` files whose only page is `owner`'s, with
  everything else about them kept elsewhere, and which `reader` has read"""
  d = _directory(ctx, owner, writer)
  n, out = len(ctx.hosts), []
  for k in range(60 * n):
    p = f'{d}/f{k}'
    ctx.ok(writer, 'write_file', path=p, size=_SIZE, seed=k, fsync=True)
    ino = ctx.ok(writer, 'stat', path=p)['ino']
    if page_owner(ino, 0, n) == owner and inode_home(ctx, writer, p) != owner:
      out.append((k, p))
    if len(out) == want:
      break
  ctx.check(len(out) == want, f'only {len(out)} files with a page of the node')
  for k, p in out:
    for _ in range(3):
      got = bytes.fromhex(ctx.ok(reader, 'read_hex', path=p))
      ctx.check(got == pattern(k, 0, _SIZE), f'{p} is wrong before the outage')
  return out


def _overwrite(ctx, i, path, seed):
  """Node i overwrites the file in place, without cutting it, and syncs it.
  @return None, or the first error"""
  h = ctx.call(i, 'open', path=path, flags='rw', timeout=120)
  if not h.get('ok'):
    return str(h.get('err'))
  w = ctx.call(i, 'fpwrite', h=h['ret'], off=0, length=_SIZE, seed=seed,
               timeout=120)
  y = ctx.call(i, 'fsync', h=h['ret'], timeout=120)
  c = ctx.call(i, 'close', h=h['ret'], timeout=120)
  return next((str(r.get('err')) for r in (w, y, c) if not r.get('ok')), None)


def _read_after(ctx, i, path, seed):
  """@return 'right', 'error', or 'old' for any other contents"""
  r = ctx.call(i, 'read_hex', path=path, timeout=60)
  if not r.get('ok'):
    return 'error'
  return 'right' if bytes.fromhex(r['ret']) == pattern(seed, 0, _SIZE) \
      else 'old'


def _count(kinds):
  """@return {kind: how often}, as text"""
  kinds = list(kinds)
  return str({k: kinds.count(k) for k in sorted(set(kinds))})


def _roles(ctx):
  """@return (owner, reader): a node whose pages can be lost without the root
  directory, and one that isn't its stand-in (the node after it)"""
  n = len(ctx.hosts)
  root = {root_inode_home(n), blob_hash(*root_tag(), 'd.0') % n}
  owner = min(set(range(n)) - root)
  return owner, (owner - 1) % n


@test('writes_past_a_cut_off_owner', 'fault', min_nodes=5, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_writes_past_a_cut_off_owner(ctx):
  """The owner of some pages and most of its peers can't reach each other. They
  hold it dead, and one of them overwrites the pages at its stand-in. Another
  node still reaches everyone, holds nobody dead, and has the pages cached.
  After each answered write it must read the new contents or get an error."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  cuts = [(owner + 1 + i) % n for i in range(n // 2 + 1)]  # most of all nodes
  writer = cuts[-1]
  files = _files_of(ctx, owner, reader, writer, 20)
  log = _log_size(ctx, ctx.hosts[reader])
  wanted, kinds = {}, []

  def meanwhile():
    for k, p in files:
      err = _overwrite(ctx, writer, p, k + 5000)
      if err:
        kinds.append(f'not written: {err[:30]}')
        continue
      wanted[p] = k + 5000
      kinds.append(_read_after(ctx, reader, p, k + 5000))
    knew = _await_log(ctx, ctx.hosts[reader], r'marked as DEAD', log, 1)
    ctx.note(f'the reader {"held a node" if knew else "held nobody"} dead')
    time.sleep(10)
    late = [_read_after(ctx, reader, p, s) for p, s in wanted.items()]
    ctx.note(f'10 s after the last write: {_count(late)}')

  _cut_off_and_heal(ctx, owner, cuts=cuts, meanwhile=meanwhile)
  ctx.note(f'right after each answer: {_count(kinds)}')
  time.sleep(30)
  end = {i: _count(_read_after(ctx, i, p, s) for p, s in wanted.items())
         for i in range(n)}
  ctx.note(f'30 s after the link was back, by node: {end}')
  ctx.check(len(wanted) > len(files) // 2, f'too few writes: {len(wanted)}')
  ctx.check('old' not in kinds, f'old contents after the answer: '
            f'{_count(kinds)}')
  ctx.check(all(e == _count(['right'] * len(wanted)) for e in end.values()),
            f'wrong once the link was back: {end}')


def _all_same(ctx, nodes, files, new):
  """@return {'new' or 'old' or 'differ' or 'error': files}: what all `nodes`
  read, for files that held seed k (then maybe k + 5000) and may hold new[p]"""
  kinds = []
  for k, p in files:
    seen = set()
    for i in nodes:
      r = ctx.call(i, 'read_hex', path=p, timeout=60)
      got = bytes.fromhex(r['ret']) if r.get('ok') else None
      seen.add('error' if got is None else
               'new' if got == pattern(new[p], 0, _SIZE) else
               'old' if got in (pattern(k, 0, _SIZE),
                                pattern(k + 5000, 0, _SIZE)) else 'mixed')
    kinds.append(seen.pop() if len(seen) == 1 else f'differ: {sorted(seen)}')
  return _count(kinds)


@test('writes_go_on_without_owner', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_writes_go_on_without_owner(ctx):
  """An ordinary outage: the owner of some pages is killed, or can't reach any
  other node. Once it is held dead every write to them must succeed, and the
  others must read it. A cut-off owner's own programs may read old contents or
  get errors; how long is noted."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  writer = (owner + 1) % n
  others = [i for i in range(n) if i != owner]
  files = _files_of(ctx, owner, reader, writer, 20)
  for k, p in files:
    ctx.ok(owner, 'read_hex', path=p)
  t0, own = time.time(), []

  def write_all(what, add):
    errs = [_overwrite(ctx, writer, p, k + add) for k, p in files]
    kinds = [_read_after(ctx, i, p, k + add) for k, p in files for i in others]
    ctx.note(f'{what}: writes {_count(e or "ok" for e in errs)}, reads by '
             f'the others {_count(kinds)}')
    return not any(errs) and set(kinds) == {'right'}

  def cut_off():
    ctx.metrics['cut_ok'] = write_all('cut off', 5000)
    while time.time() - t0 < 90:
      own.append((int(time.time() - t0),
                  _count(_read_after(ctx, owner, p, k + 5000)
                         for k, p in files)))
      time.sleep(10)
    ctx.note(f'the cut-off owner itself, by seconds since the cut: {own}')

  _cut_off_and_heal(ctx, owner, cuts=others, meanwhile=cut_off)
  time.sleep(30)
  back = _count(_read_after(ctx, i, p, k + 5000)
                for k, p in files for i in range(n))
  ctx.note(f'30 s after the link was back, all nodes: {back}')
  _down_and_dead(ctx, owner, seen_by=writer)
  time.sleep(10)
  killed_ok = write_all('killed', 6000)
  _bring_back(ctx, owner)
  time.sleep(30)
  end = _count(_read_after(ctx, i, p, k + 6000)
               for k, p in files for i in range(n))
  ctx.note(f'30 s after its return, all nodes: {end}')
  right = _count(['right'] * (n * len(files)))
  ctx.check(ctx.metrics['cut_ok'], 'a write past the cut-off owner failed, or '
            'another node read something else')
  ctx.check(killed_ok, 'a write past the killed owner failed, or another node '
            'read something else')
  ctx.check(back == right and end == right, f'afterwards: {back}, {end}')


@test('refused_drop_is_an_error', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_refused_drop_is_an_error(ctx):
  """A node doesn't confirm that it dropped its copies of pages another one
  overwrites. The writer must get an error, or everyone reads the new contents.
  Afterwards all nodes must read the same, old or new, and the next write
  works."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  writer = (owner + 1) % n
  files = _files_of(ctx, owner, reader, writer, 12)
  new = {p: k + 5000 for k, p in files}
  ctx.cl.refuse_drops(ctx.hosts[reader], True)
  silent, errs = [], []
  try:
    time.sleep(1)
    for k, p in files:
      errs.append(_overwrite(ctx, writer, p, new[p]))
      if not errs[-1] and _read_after(ctx, reader, p, new[p]) == 'old':
        silent.append(p)
    # The same pages once more: the node still has its old copies.
    for k, p in files[:4]:
      new[p] = k + 5500
      errs.append(_overwrite(ctx, writer, p, new[p]))
      if not errs[-1] and _read_after(ctx, reader, p, new[p]) == 'old':
        silent.append(p)
  finally:
    ctx.cl.refuse_drops(ctx.hosts[reader], False)
  ctx.note(f'writes: {_count(e or "ok" for e in errs)}')
  time.sleep(30)
  same = _all_same(ctx, range(n), files, new)
  ctx.note(f'30 s after it drops them again, on all nodes: {same}')
  again = [_overwrite(ctx, writer, p, k + 6000) for k, p in files]
  kinds = _count(_read_after(ctx, i, p, k + 6000)
                 for k, p in files for i in range(n))
  ctx.check(not silent, f'answered as done, but old at the other node: '
            f'{silent[:3]}')
  ctx.check(any(errs), 'no write got an error: the hook did nothing')
  ctx.check(all(w not in same for w in ('differ', 'mixed', 'error')),
            f'the nodes do not agree: {same}')
  ctx.check(not any(again), f'the next write fails too: {again[:3]}')
  ctx.check(kinds == _count(['right'] * (n * len(files))),
            f'after the next write: {kinds}')
