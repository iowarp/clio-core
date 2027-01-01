"""Pages whose owner is cut off from most nodes, which go on without it: nobody
may read their old contents from it."""

import itertools
import threading
import time

from agent import pattern
from placement import (blob_hash, page_owner, root_inode_home, root_tag,
                       tag_of_ino)
from suite import TestUnsupported, redeploy, test
from tests_drop import (_SIZE, _count, _directory, _overwrite, _read_after, _roles)
from tests_fault import (_await_log, _bring_back, _cut_off_and_heal,
                         _down_and_dead, _log_size, inode_home)

_UNSYNCED = 64 << 20


def _files_of(ctx, owner, reader, writer, want):
  """@return [(k, path)] of `want` files whose only page is `owner`'s, with
  everything else about them kept elsewhere. `writer` wrote them, so that
  `reader` has no copy in its shared cache (a node keeps what it wrote; what it
  only reads, it asks the owner for each time)"""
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


def _knows_it_is_cut_off(ctx, i, others, log):
  """Wait until node i holds the nodes `others` dead: most of all nodes, so it
  must refuse what it owns from now on. `log`: its log's size before the cut"""
  for c in others:
    ctx.check(_await_log(ctx, ctx.hosts[i], rf'Node {c} \(.*marked as DEAD',
                         log, 150), f'node{i} never held node{c} dead')
  time.sleep(1)


def _old_for(ctx, writer, readers, path, seed):
  """The owner notices a little later than the others that it is cut off.
  @return for how many seconds after an answered write one of `readers` still
  read old contents, or None if that didn't end within 150 s"""
  err = _overwrite(ctx, writer, path, seed)
  ctx.check(not err, f'the first write past the owner failed: {err}')
  t0 = last = time.time()
  while time.time() - t0 < 150:
    if 'old' in [_read_after(ctx, i, path, seed) for i in readers]:
      last = time.time()
    elif time.time() - last > 10:
      return round(last - t0, 1)
    time.sleep(0.2)
  return None


def _opened(ctx, i, files):
  """Node i opens the files and reads them twice: its kernel has the pages.
  @return [(k, path, handle)]"""
  out = []
  for k, p in files:
    h = ctx.ok(i, 'open', path=p, flags='r')
    for _ in range(2):
      got = bytes.fromhex(ctx.ok(i, 'fpread_hex', h=h, off=0, length=_SIZE))
      ctx.check(got == pattern(k, 0, _SIZE), f'{p} is wrong before the outage')
    out.append((k, p, h))
  return out


def _read_opened(ctx, i, handles, add):
  """As _read_after, for all handles of _opened. @return the list"""
  kinds = []
  for k, _, h in handles:
    r = ctx.call(i, 'fpread_hex', h=h, off=0, length=_SIZE, timeout=60)
    kinds.append('error' if not r.get('ok') else
                 'right' if bytes.fromhex(r['ret']) ==
                 pattern(k + add, 0, _SIZE) else 'old')
  return kinds


@test('owner_refuses_when_cut_off', 'fault', min_nodes=5, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_owner_refuses_when_cut_off(ctx):
  """The owner of some pages and most of its peers can't reach each other. They
  hold it dead, and one of them overwrites the pages at its stand-in. Another
  node still reaches everyone, and holds nobody dead.
  After each answered write it and the owner must read the new contents or get
  an error, also through files that were open before."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  cuts = [(owner + 1 + i) % n for i in range(n // 2 + 1)]  # most of all nodes
  writer = cuts[-1]
  files = _files_of(ctx, owner, reader, writer, 20)
  opened = _opened(ctx, owner, files)
  log = _log_size(ctx, ctx.hosts[reader])
  own_log = _log_size(ctx, ctx.hosts[owner])
  wanted, kinds, own, held = {}, [], [], []

  def meanwhile():
    k0, p0 = files[0]
    gap = _old_for(ctx, writer, (owner, reader), p0, k0 + 5000)
    ctx.note(f'old contents were read for {gap} s after the first write')
    ctx.metrics['old_s'] = gap
    _knows_it_is_cut_off(ctx, owner, cuts, own_log)
    for k, p in files:
      err = _overwrite(ctx, writer, p, k + 5000)
      if err:
        kinds.append(f'not written: {err[:30]}')
        continue
      wanted[p] = k + 5000
      kinds.append(_read_after(ctx, reader, p, k + 5000))
      own.append(_read_after(ctx, owner, p, k + 5000))
    if len(wanted) == len(files):
      held.extend(_read_opened(ctx, owner, opened, 5000))
      ctx.note(f'the owner, files open before: {_count(held)}')
    knew = _await_log(ctx, ctx.hosts[reader], r'marked as DEAD', log, 1)
    ctx.note(f'the reader {"held a node" if knew else "held nobody"} dead')
    time.sleep(10)
    late = [_read_after(ctx, reader, p, s) for p, s in wanted.items()]
    ctx.note(f'10 s after the last write: {_count(late)}')

  _cut_off_and_heal(ctx, owner, cuts=cuts, meanwhile=meanwhile)
  ctx.note(f'right after each answer: {_count(kinds)}; the owner itself: '
           f'{_count(own)}')
  time.sleep(30)
  end = {i: _count(_read_after(ctx, i, p, s) for p, s in wanted.items())
         for i in range(n)}
  ctx.note(f'30 s after the link was back, by node: {end}')
  ctx.check(len(wanted) > len(files) // 2, f'too few writes: {len(wanted)}')
  ctx.check('old' not in kinds, f'old contents after the answer: '
            f'{_count(kinds)}')
  ctx.check('old' not in own + held, 'old contents at the owner itself: '
            f'{_count(own)}, files open before: {_count(held)}')
  ctx.check(all(e == _count(['right'] * len(wanted)) for e in end.values()),
            f'wrong once the link was back: {end}')


@test('cut_off_owner_among_few', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_cut_off_owner_among_few(ctx):
  """An ordinary outage: the owner of some pages is killed, or can't reach any
  other node. Once it is held dead every write to them must succeed, and the
  others must read it. A cut-off owner's own programs get errors from when it
  misses most nodes. What they wrote before without fsync isn't lost."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  writer = (owner + 1) % n
  others = [i for i in range(n) if i != owner]
  files = _files_of(ctx, owner, reader, writer, 20)
  opened = _opened(ctx, owner, files)
  mine = _directory(ctx, owner, owner) + '/unsynced'
  keep = ctx.ok(owner, 'open', path=mine, flags='wct')
  for off in range(0, _UNSYNCED, 1 << 22):
    ctx.ok(owner, 'fpwrite', h=keep, off=off, length=1 << 22, seed=77)
  log = _log_size(ctx, ctx.hosts[owner])
  t0, own = time.time(), []

  def write_all(what, add):
    errs = [_overwrite(ctx, writer, p, k + add) for k, p in files]
    kinds = [_read_after(ctx, i, p, k + add) for k, p in files for i in others]
    ctx.note(f'{what}: writes {_count(e or "ok" for e in errs)}, reads by '
             f'the others {_count(kinds)}')
    return not any(errs) and set(kinds) == {'right'}

  def cut_off():
    ctx.metrics['cut_ok'] = write_all('cut off', 5000)
    _knows_it_is_cut_off(ctx, owner, others, log)
    while time.time() - t0 < 90:
      own.append((int(time.time() - t0),
                  _count(_read_after(ctx, owner, p, k + 5000)
                         for k, p in files),
                  _count(_read_opened(ctx, owner, opened, 5000))))
      time.sleep(10)
    ctx.note('the cut-off owner itself, by seconds since the cut, files '
             f'opened now and before: {own}')

  _cut_off_and_heal(ctx, owner, cuts=others, meanwhile=cut_off)
  time.sleep(30)
  back = _count(_read_after(ctx, i, p, k + 5000)
                for k, p in files for i in range(n))
  held = _count(_read_opened(ctx, owner, opened, 5000))
  ctx.note(f'30 s after the link was back, all nodes: {back}; files open since'
           f' before, at the owner: {held}')
  if ctx.cl.fs_backend == 'shm_hash':
    # Other nodes see what a program wrote once it closes the file, not before.
    ctx.ok(owner, 'close', h=keep)
  lost = [f'node{i}: {v}' for i, v in
          ((i, ctx.call(i, 'verify_file', path=mine, size=_UNSYNCED, seed=77))
           for i in range(n)) if not v.get('ok')]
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
  ctx.check(not any('old' in a + b for _, a, b in own),
            f'old contents at the cut-off owner: {own}')
  ctx.check(held == _count(['right'] * len(files)),
            f'files open since before: {held}')
  ctx.check(not lost, f'what the owner wrote before is wrong: {lost}')
  ctx.check(back == right and end == right, f'afterwards: {back}, {end}')


@test('cut_off_owner_restarts', 'fault', min_nodes=5, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_cut_off_owner_restarts(ctx):
  """As owner_refuses_when_cut_off, but the owner is killed after the writes
  and started again, three times, while it still can't reach most nodes. A new
  process has never heard from them, and on its disk are the contents from
  before. Neither its own programs nor a node that still reaches it may get
  those."""
  n = len(ctx.hosts)
  owner, reader = _roles(ctx)
  cuts = [(owner + 1 + i) % n for i in range(n // 2 + 1)]
  writer, oh = cuts[-1], ctx.hosts[owner]
  files = _files_of(ctx, owner, reader, writer, 6)
  seen = {'reader': [], 'owner': []}

  def watch(who, i, t0, until):
    while time.time() < until:
      at = round(time.time() - t0, 1)
      seen[who].append((at, _count(_read_after(ctx, i, p, k + 5000)
                                   for k, p in files)))
      time.sleep(0.1)

  def restart():
    t0 = time.time()
    ctx.cl.start_runtime(oh)
    t = threading.Thread(target=watch, args=('reader', reader, t0, t0 + 45))
    t.start()
    up = ctx.cl.runtime_up(oh, 40)
    mounted = up and ctx.cl.mount(oh, 30)
    ctx.note(f'the owner, still cut off: runtime {"up" if up else "not up"}, '
             f'{"mounted" if mounted else "not mounted"} after '
             f'{time.time() - t0:.1f} s')
    ctx.cl.agents.pop(oh, None)
    if mounted:
      watch('owner', owner, t0, t0 + 45)
    t.join()

  def meanwhile():
    errs = [_overwrite(ctx, writer, p, k + 5000) for k, p in files]
    ctx.check(not any(errs), f'a write past the owner failed: {errs}')
    for _ in range(3):
      ctx.cl.kill_fuse(oh)
      ctx.cl.kill_runtime(oh)
      restart()

  _cut_off_and_heal(ctx, owner, cuts=cuts, meanwhile=meanwhile)
  for who, rounds in seen.items():
    first = rounds[:1] + [b for a, b in zip(rounds, rounds[1:])
                          if a[1] != b[1]]
    ctx.note(f'{who}: {len(rounds)} rounds; changes, by seconds since the '
             f'restart: {first}')
  ctx.cl.kill_fuse(oh)
  ctx.check(ctx.cl.mount(oh), f'{oh} remount failed')
  ctx.cl.agents.pop(oh, None)
  time.sleep(30)
  end = _count(_read_after(ctx, i, p, k + 5000)
               for k, p in files for i in range(n))
  ctx.note(f'30 s after the link was back, all nodes: {end}')
  for who, rounds in seen.items():
    ctx.check(not any('old' in kinds for _, kinds in rounds),
              f'old contents at the {who} after the restart: {rounds}')
  ctx.check(end == _count(['right'] * (n * len(files))), f'afterwards: {end}')
