"""Broken links between live nodes: no second home, and how long a real
takeover takes."""
import os
import threading
import time

from cluster import sh
from suite import test
from tests_fault import (OP_DEADLINE, _create_until_ok, _log_size, _take_down,
                         inode_home)
from tests_replcache import _start_node, _stop_node

_KB64 = 64 * 1024


def _homed_files(ctx, home, want):
  """Synced 64 KiB files homed on node `home`, one per directory (an inode is
  homed where its directory is), written by the home and opened nowhere else.
  @return [path]"""
  files = []
  for k in range(16 * want):
    d = ctx.p(f'ln_{k}')
    ctx.ok(home, 'mkdir', path=d)
    ctx.ok(home, 'write_file', path=f'{d}/f', size=_KB64, seed=k, fsync=True)
    if inode_home(ctx, home, f'{d}/f') == home:
      files.append(f'{d}/f')
      if len(files) == want:
        return files
  ctx.check(False, f'only {len(files)} files homed on node{home}')


def _grown(ctx, i, path, seed, timeout=110):
  """What node `i` says about a file grown to 128 KiB with `seed`:
  'current', 'old' (a wrong size or content), or 'error'."""
  r = ctx.call(i, 'verify_file', path=path, size=2 * _KB64, seed=seed,
               timeout=timeout)
  if not r.get('ok'):
    return 'error'
  return 'current' if r['ret']['ok'] else 'old'


def _break_links(ctx, links):
  """Cut every pair of nodes in `links`, both ways."""
  for i, h in enumerate(ctx.hosts):
    lost = [b if a == i else a for a, b in links if i in (a, b)]
    if lost:
      ctx.cl.partition(h, lost)


def _restart_at_once(ctx, i):
  """Kill node i's daemon and start it again before the others can have given
  it up. @return seconds without it"""
  cl, h = ctx.cl, ctx.hosts[i]
  cl.kill_fuse(h)
  t = time.time()
  cl.kill_runtime(h)
  _start_node(ctx, i)
  return round(time.time() - t, 1)


def _one_link_broken(ctx, home, cut, one_way=False, also=(), restart=False):
  """Node `cut` cannot reach `home` for about a minute. Another node, which
  reaches both, grows files of that home, one by one, with an fsync. Node `cut`
  opens them for the first time meanwhile: it may fail, but must not answer
  with the old file. After the link is back, every node must have every
  acknowledged change.

  @param one_way only what `cut` sends to `home` is lost
  @param also further links that are down, as pairs of nodes
  @param restart restart the writer's daemon right after the break"""
  cl, n = ctx.cl, len(ctx.hosts)
  busy = {home, cut}.union(*also)
  writer = next(i for i in range(n) if i not in busy)
  files = _homed_files(ctx, home, 20)
  log = _log_size(ctx, ctx.hosts[cut])
  seen, acked, tried = {'current': 0, 'old': 0, 'error': 0}, [], 0
  slow = {'write': 0.0, 'read_cut_off': 0.0}
  t0, over = time.time(), threading.Event()

  def read_cut_off():
    """Node `cut` opens the newest change it has not looked at yet."""
    done = 0
    while not over.is_set():
      if len(acked) == done:
        time.sleep(0.1)
        continue
      done = len(acked)
      k, p = acked[done - 1]
      t = time.time()
      what = _grown(ctx, cut, p, 900 + k)
      if not over.is_set():  # else the link was back before it answered
        seen[what] += 1
        slow['read_cut_off'] = max(slow['read_cut_off'],
                                   round(time.time() - t, 1))

  if one_way:
    sh(ctx.hosts[cut], f'echo o{home} > {cl.local_root}/test_partition')
  else:
    _break_links(ctx, [(home, cut), *also])
  reader = threading.Thread(target=read_cut_off)
  reader.start()
  try:
    if restart:
      ctx.metrics['writer_restart_s'] = _restart_at_once(ctx, writer)
      t0 = time.time()
    for k, p in enumerate(files):
      t1 = time.time()
      tried += 1
      if ctx.call(writer, 'write_file', path=p, size=2 * _KB64, seed=900 + k,
                  fsync=True, timeout=90).get('ok'):
        acked.append((k, p))
      slow['write'] = max(slow['write'], round(time.time() - t1, 1))
      time.sleep(max(0.0, t0 + 3 * (k + 1) - time.time()))
      if time.time() - t0 > 90:
        break
    ctx.metrics['cut_s'] = round(time.time() - t0, 1)
  finally:
    over.set()
    for h in ctx.hosts:
      cl.heal(h)
    reader.join()
  with open(cl.log_path(ctx.hosts[cut], 'runtime'), errors='replace') as f:
    f.seek(log)
    said = 'too few to take over' in f.read()
  ctx.metrics.update({'tried': tried, 'acked': len(acked),
                      'slowest_s': slow, 'cut_off_node_saw': seen,
                      'log_names_the_link': said})
  time.sleep(30)
  bad = [(i, k) for i in range(n) for k, p in acked
         if _grown(ctx, i, p, 900 + k) != 'current']
  ctx.metrics['wrong_after_the_cut'] = len(bad)
  ctx.check(len(acked) * 2 >= tried,
            f'only {len(acked)} of {tried} writes were acknowledged by a '
            'node that reaches everyone')
  ctx.check(sum(seen.values()) > 0, f'node{cut} never answered during the cut')
  ctx.check(seen['old'] == 0 and not bad,
            f'node{cut}, cut off from node{home} alone, saw {seen}; wrong '
            f'after the cut: {bad[:5]}')
  ctx.check(said, 'the log of the cut-off node does not name the link')


@test('one_link_home_to_successor', 'fault', min_nodes=4, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_link_successor(ctx):
  """The link between a home and the node next in line to stand in for it."""
  _one_link_broken(ctx, home=1, cut=2)


@test('one_link_home_to_other', 'fault', min_nodes=4, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_link_other(ctx):
  """The link between a home and a node that is not next in line."""
  _one_link_broken(ctx, home=1, cut=3)


@test('one_way_link_to_home', 'fault', min_nodes=4, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_link_one_way(ctx):
  """The successor can open nothing to the home, which still reaches it."""
  _one_link_broken(ctx, home=1, cut=2, one_way=True)


@test('home_hears_one_node', 'fault', min_nodes=4, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_link_half(ctx):
  """Half of the nodes miss the home, its successor among them; one node still
  hears it."""
  _one_link_broken(ctx, home=1, cut=2, also=[(1, 3)])


@test('successor_cut_off_both_ways', 'fault', min_nodes=4, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_link_chain(ctx):
  """The successor reaches neither the home nor its own successor."""
  _one_link_broken(ctx, home=1, cut=2, also=[(2, 3)])


@test('home_hears_one_restarted_node', 'fault', min_nodes=4,
      redeploy_after=True, timeout=900, needs_replication=True)
def t_link_half_restart(ctx):
  """Half of the nodes miss the home and the only one that hears it has just
  restarted, so for a while it cannot say whether it does."""
  _one_link_broken(ctx, home=1, cut=2, also=[(1, 3)], restart=True)


@test('takeover_time', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_takeover_time(ctx):
  """How long a killed home's files stay unreachable: each other node stats
  one until it gets an answer. Three kills."""
  n, victim = len(ctx.hosts), len(ctx.hosts) - 1
  files = _homed_files(ctx, victim, 3 * n)
  vh = ctx.hosts[victim]
  for rnd in range(3):
    ctx.cl.kill_fuse(vh)
    ctx.cl.kill_runtime(vh)
    t0, took = time.time(), {}

    def poll(i, path):
      while time.time() - t0 < 180:
        if ctx.call(i, 'stat', path=path, timeout=120).get('ok'):
          took[i] = round(time.time() - t0, 1)
          return
        time.sleep(0.2)

    ts = [threading.Thread(target=poll, args=(i, files[rnd * n + i]))
          for i in range(victim)]
    for t in ts:
      t.start()
    for t in ts:
      t.join()
    ctx.note(f'round {rnd}: first answer after {took} s')
    ctx.metrics[f'takeover_s_{rnd}'] = took
    ctx.check(len(took) == victim, f'no answer within 180 s: {took}')
    ctx.cl.start_runtime(vh)
    ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
    time.sleep(3)
    ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
    ctx.cl.agents.pop(vh, None)
    time.sleep(20)


@test('graceful_stop_under_load', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_graceful_stop(ctx):
  """A planned departure: one node is stopped with `clio_run stop` while the
  others write. Every file is readable with its bytes on the others while it
  is away and on all of them once it is back; from 30 s after the stop no
  write fails."""
  n, victim = len(ctx.hosts), len(ctx.hosts) - 1
  for k in range(4 * n):
    ctx.ok(0, 'mkdir', path=ctx.p(f'gs_{k}'))
  synced, failed, stop = [], [], threading.Event()

  def load(i):
    k = 0
    while not stop.is_set():
      path, seed = ctx.p(f'gs_{k % (4 * n)}/n{i}_{k}'), 1000 * i + k
      t = time.time()
      r = ctx.call(i, 'write_file', path=path, size=_KB64, seed=seed,
                   fsync=True, timeout=110)
      if r.get('ok'):
        synced.append((path, seed))
      else:
        failed.append((t, path, r.get('errno') or 'no answer'))
      k += 1

  def unreadable(nodes):
    return [(i, path, r) for i in nodes for path, seed in list(synced)
            for r in [ctx.call(i, 'verify_file', path=path, size=_KB64,
                               seed=seed, timeout=110)]
            if not (r.get('ok') and r['ret']['ok'])]

  ts = [threading.Thread(target=load, args=(i,)) for i in range(victim)]
  for t in ts:
    t.start()
  time.sleep(10)
  before, t0 = len(synced), time.time()
  _stop_node(ctx, victim, crash=False)
  took = time.time() - t0
  time.sleep(60)
  stop.set()
  for t in ts:
    t.join()
  late = [x for x in failed if x[0] > t0 + took + 30]
  ctx.metrics.update({'stop_s': round(took, 1), 'synced_before': before,
                      'synced': len(synced), 'failed_writes': len(failed),
                      'failed_late': len(late)})
  ctx.check(before > 0 and len(synced) > before, 'no load before or after')
  bad = unreadable(range(victim))
  ctx.check(not bad, f'{len(bad)} reads fail while node{victim} is away: '
            f'{bad[:3]}')
  ctx.check(not late, f'{len(late)} writes failed long after the stop: '
            f'{late[:3]}')
  _start_node(ctx, victim)
  time.sleep(20)
  bad = unreadable(range(n))
  ctx.check(not bad, f'{len(bad)} reads fail with node{victim} back: '
            f'{bad[:3]}')


_KB16 = 16 * 1024
_BIG = 4 * 1024 * 1024
# What healthy nodes do to one directory each while a link is down.
_OPS = ('create', 'mkdir', 'grow', 'overwrite', 'truncate', 'chmod', 'setxattr',
        'rename', 'move', 'unlink', 'read')


def _write_at(ctx, i, path, off, seed):
  """Write 64 KiB at `off` and fsync, on node i. @return the failing step's
  reply, or the last one."""
  r = ctx.call(i, 'open', path=path, flags='rw', timeout=110)
  if not r.get('ok'):
    return r
  h = r['ret']
  r = ctx.call(i, 'fpwrite', h=h, off=off, length=_KB64, seed=seed, timeout=110)
  if r.get('ok'):
    r = ctx.call(i, 'fsync', h=h, timeout=110)
  c = ctx.call(i, 'close', h=h, timeout=110)
  return r if not r.get('ok') else c


def _do(ctx, i, op, dirs, k):
  """One operation of _OPS on directory k, on node i. @return its reply."""
  d, seed = dirs[k], 100 * k
  if op == 'create':
    return ctx.call(i, 'write_file', path=f'{d}/create', size=_KB64,
                    seed=seed + 50, fsync=True, timeout=110)
  if op == 'mkdir':
    return ctx.call(i, 'mkdir', path=f'{d}/mkdir', timeout=110)
  if op == 'grow':
    return _write_at(ctx, i, f'{d}/grow', _KB64, seed + _OPS.index(op))
  if op == 'overwrite':
    return _write_at(ctx, i, f'{d}/overwrite', 0, seed + 51)
  if op == 'move':
    to = dirs[(k + 1) % len(dirs)]
    return ctx.call(i, 'rename', src=f'{d}/move', dst=f'{to}/moved',
                    timeout=110)
  kw = {'truncate': dict(size=_KB16), 'chmod': dict(mode=0o600),
        'setxattr': dict(name='user.k', value_hex='76'), 'unlink': {}}
  if op == 'rename':
    return ctx.call(i, 'rename', src=f'{d}/rename', dst=f'{d}/renamed',
                    timeout=110)
  if op == 'read':
    r = ctx.call(i, 'verify_file', path=f'{d}/read', size=_BIG,
                 seed=seed + _OPS.index(op), timeout=110)
    return r
  return ctx.call(i, op, path=f'{d}/{op}', timeout=110, **kw[op])


def _content(ctx, i, path, seeds):
  """What node i reads from `path`: 'absent', 'empty', '<size> of <seeds>' (the
  seeds its 4 KiB blocks came from), or what is wrong."""
  from agent import pattern
  r = ctx.call(i, 'read_hex', path=path, timeout=60)
  if not r.get('ok'):
    return 'absent' if 'ENOENT' in str(r.get('err')) else f'error {r["err"]}'
  data, used = bytes.fromhex(r['ret']), set()
  if not data:
    return 'empty'
  for off in range(0, len(data), 4096):
    blk = data[off:off + 4096]
    s = [s for s in seeds if blk == pattern(s, off, len(blk))]
    if not s:
      return f'damaged at {off} of {len(data)}'
    used.add(seeds.index(s[0]))
  return f'{len(data)} of {sorted(used)}'


def _state(ctx, i, op, dirs, k):
  """The outcome of an operation of _do as node i sees it.
  @return (state, the states allowed after an error, the one after success)"""
  d, own = dirs[k], 100 * k + _OPS.index(op)
  whole, new = f'{_KB64} of [0]', f'{_KB64} of [1]'
  if op == 'create':
    s = _content(ctx, i, f'{d}/create', [100 * k + 50])
    return s, ('absent', 'empty', whole), whole
  if op == 'mkdir':
    r = ctx.call(i, 'listdir', path=f'{d}/mkdir', timeout=60)
    s = ('there' if r.get('ok') else
         'absent' if 'ENOENT' in str(r.get('err')) else f'error {r["err"]}')
    return s, ('absent', 'there'), 'there'
  if op in ('grow', 'truncate', 'unlink', 'read'):
    s = _content(ctx, i, f'{d}/{op}', [own])
    done = {'grow': f'{2 * _KB64} of [0]', 'truncate': f'{_KB16} of [0]',
            'unlink': 'absent', 'read': f'{_BIG} of [0]'}[op]
    return s, ((done,) if op == 'read' else (whole, done)), done
  if op == 'overwrite':
    s = _content(ctx, i, f'{d}/{op}', [own, 100 * k + 51])
    return s, (whole, new, f'{_KB64} of [0, 1]'), new
  if op in ('rename', 'move'):
    dst = (f'{d}/renamed' if op == 'rename' else
           f'{dirs[(k + 1) % len(dirs)]}/moved')
    s = (_content(ctx, i, f'{d}/{op}', [own]) + ' -> ' +
         _content(ctx, i, dst, [own]))
    done = f'absent -> {whole}'
    return s, (f'{whole} -> absent', done), done
  if op == 'chmod':
    r = ctx.call(i, 'stat', path=f'{d}/{op}', timeout=60)
    s = oct(r['ret']['mode'] & 0o777) if r.get('ok') else f'error {r["err"]}'
    return s, ('0o644', '0o600'), '0o600'
  r = ctx.call(i, 'listxattr', path=f'{d}/{op}', timeout=60)
  s = str('user.k' in r['ret']) if r.get('ok') else f'error {r["err"]}'
  return s, ('True', 'False'), 'True'


def _listed_names_open(ctx, i, d):
  """Names node i lists in `d` but cannot stat."""
  r = ctx.call(i, 'listdir', path=d, timeout=60)
  if not r.get('ok'):
    return [f'listdir: {r.get("err")}']
  return [x for x in r['ret']
          if not ctx.call(i, 'stat', path=f'{d}/{x}', timeout=60).get('ok')]


def _until_no_error(ctx, i, dirs, t0, limit=90):
  """Create, read back and tag a new file in every directory from node i until
  a whole round has no error. @return seconds since t0, or None"""
  rnd = 0
  while time.time() - t0 < limit:
    rnd += 1
    good = True
    for d in dirs:
      p = f'{d}/probe_{i}_{rnd}'
      good = (ctx.call(i, 'write_file', path=p, size=4096, seed=rnd, fsync=True,
                       timeout=110).get('ok') and
              ctx.call(i, 'setxattr', path=p, name='user.p', value_hex='70',
                       timeout=110).get('ok') and good)
    if good:
      return round(time.time() - t0, 1)
    time.sleep(0.2)
  return None


def _write_until(ctx, i, dirs, end):
  """Node i creates, writes and fsyncs new files, one directory after another,
  until time `end`. @return (files, errors, slowest in s)"""
  k = errors = 0
  slowest = 0.0
  while time.time() < end:
    t = time.time()
    r = ctx.call(i, 'write_file', path=f'{dirs[k % len(dirs)]}/early_{i}_{k}',
                 size=_KB64, seed=k, fsync=True, timeout=110)
    errors += not r.get('ok')
    slowest = max(slowest, round(time.time() - t, 1))
    k += 1
    time.sleep(0.05)
  return k, errors, slowest


def _healthy_nodes(ctx, ends):
  """The link between the two nodes `ends` is down; the others reach everyone.
  What fails on two of those meanwhile, how soon the errors end once the link
  is back, and whether an operation that failed left anything half done."""
  cl, n = ctx.cl, len(ctx.hosts)
  healthy = [i for i in range(n) if i not in ends][:2]
  dirs = [ctx.p(f'hn_{k}') for k in range(24)]
  homes = []
  for k, d in enumerate(dirs):
    ctx.ok(k % n, 'mkdir', path=d)
    for o, op in enumerate(_OPS):
      if op not in ('create', 'mkdir'):
        ctx.ok(k % n, 'write_file', path=f'{d}/{op}', fsync=True,
               size=_BIG if op == 'read' else _KB64, seed=100 * k + o)
    homes.append(inode_home(ctx, 0, f'{d}/chmod'))
  for i in range(n):
    ctx.ok(i, 'drop_caches')
  cl.partition(ctx.hosts[ends[0]], [ends[1]])
  cl.partition(ctx.hosts[ends[1]], [ends[0]])
  done, slow, t0 = {}, {}, time.time()

  def work(i, mine):
    for op in _OPS:
      for k in mine:
        if time.time() - t0 > 400:
          return
        t = time.time()
        r = _do(ctx, i, op, dirs, k)
        good = r.get('ok') and (op != 'read' or r['ret']['ok'])
        done[op, k] = 'ok' if good else str(r.get('err', 'wrong bytes'))
        slow[op] = max(slow.get(op, 0), round(time.time() - t, 1))

  try:
    # Both ends give each other up meanwhile.
    ctx.metrics['first_20_s_files_errors_slowest_s'] = _write_until(
        ctx, healthy[0], dirs, t0 + 20)
    ts = [threading.Thread(target=work, args=(i, range(x, len(dirs), 2)))
          for x, i in enumerate(healthy)]
    for t in ts:
      t.start()
    for t in ts:
      t.join()
  finally:
    for h in ctx.hosts:
      cl.heal(h)
  t1 = time.time()
  ctx.metrics['link_down_s'] = round(t1 - t0, 1)
  ctx.metrics['errors_end_s'] = {
      f'node{i}': _until_no_error(ctx, i, dirs, t1) for i in (0, ends[1])}
  failed = {}
  for (op, k), r in done.items():
    f = failed.setdefault(op, [0, 0, {}])
    f[1] += 1
    if r != 'ok':
      f[0] += 1
      f[2][f'home{homes[k]}'] = f[2].get(f'home{homes[k]}', 0) + 1
  ctx.metrics['failed_of'] = {op: f'{f[0]}/{f[1]} {f[2] or ""}'.strip()
                              for op, f in failed.items()}
  ctx.metrics['errors'] = sorted({r for r in done.values() if r != 'ok'})[:4]
  ctx.metrics['slowest_s'] = slow
  ctx.metrics['dirs_per_home'] = {h: homes.count(h) for h in sorted(set(homes))}
  time.sleep(20)
  bad = []
  for (op, k), r in sorted(done.items()):
    seen = [_state(ctx, i, op, dirs, k) for i in range(n)]
    s = {x[0] for x in seen}
    if len(s) > 1 or not s <= (set(seen[0][1]) if r != 'ok' else {seen[0][2]}):
      bad.append((op, k, r, sorted(s)))
  for k, d in enumerate(dirs):
    for i in range(n):
      lost = _listed_names_open(ctx, i, d)
      if lost:
        bad.append(('listing', k, f'node{i}', lost[:3]))
  ctx.metrics['bad'] = len(bad)
  ctx.check(not bad, f'{len(bad)} operations left a wrong or half done state: '
                     f'{bad[:6]}')
  ends_s = ctx.metrics['errors_end_s']
  ctx.check(all(v is not None and v <= 15 for v in ends_s.values()),
            f'errors went on after the link was back: {ends_s}')


@test('one_link_healthy_nodes', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_link_healthy_nodes(ctx):
  """One of the two nodes keeps the copies of the other's data."""
  _healthy_nodes(ctx, (1, 2))


@test('one_link_healthy_nodes_apart', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_link_healthy_nodes_apart(ctx):
  """Neither of the two nodes keeps copies of the other's data."""
  _healthy_nodes(ctx, (1, 3))


def _existing_called_missing(ctx, nodes, files):
  """Ask `nodes` for every file. @return (reads that failed, answers "no such
  file")"""
  said = [str(r.get('err')) for r in (
      ctx.call(i, 'stat', path=p, timeout=OP_DEADLINE)
      for i in nodes for p in files) if not r.get('ok')]
  return len(said), sum('ENOENT' in e for e in said)


@test('emptied_home_with_link_cut', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_emptied_home_with_link_cut(ctx):
  """A node comes back with an empty store, and only the link to the node with
  its copies is broken. Both are up and heard by the others, so nobody stands
  in for either. The emptied node cannot know what it lost: for a file that
  existed it may give an error, but not "no such file". Once the link is back,
  every node must have every file (#1602, #1704)."""
  cl, n, home, holder = ctx.cl, len(ctx.hosts), 1, 2
  h, others = ctx.hosts[home], [i for i in range(n) if i not in (home, holder)]
  files = [f'{ctx.dir}/c{k}/f' for k in range(24)]
  for k, p in enumerate(files):
    ctx.ok(k % n, 'makedirs', path=os.path.dirname(p))
    ctx.ok(k % n, 'write_file', path=p, size=64, seed=k, fsync=True)
  homed = sum(inode_home(ctx, 0, p) == home for p in files)
  ctx.check(homed > 0, f'no file is homed on node{home}: nothing to check')
  made = []
  try:
    _break_links(ctx, [(home, holder)])
    _take_down(ctx, home)
    cl.wipe(h)
    cl.partition(h, [holder])  # wipe() removed it
    cl.start_runtime(h)
    ctx.check(cl.runtime_up(h) is True, 'runtime did not start')
    t0, missing = time.time(), {}
    for when, wait in (('at once', 0), ('30 s later', 30)):
      time.sleep(wait)
      failed, gone = _existing_called_missing(ctx, others, files)
      missing[when] = gone
      ctx.note(f'{when}: {failed} of {len(files) * len(others)} reads failed, '
               f'{gone} with "no such file"')
    for k, p in enumerate(files):
      new = f'{os.path.dirname(p)}/new'
      if ctx.call(others[k % len(others)], 'write_file', path=new, size=64,
                  seed=100 + k, fsync=True, timeout=OP_DEADLINE).get('ok'):
        made.append((new, 100 + k))
    ctx.metrics.update(homed=homed, no_such_file=str(missing),
                       made_meanwhile=len(made),
                       cut_s=round(time.time() - t0, 1))
  finally:
    for x in ctx.hosts:
      cl.heal(x)
  time.sleep(30)
  ctx.check(cl.mount(h) is True, 'mount failed')
  cl.agents.pop(h, None)
  bad = []
  for i in range(n):
    for p, seed in [(p, k) for k, p in enumerate(files)] + made:
      r = ctx.call(i, 'verify_file', path=p, size=64, seed=seed,
                   timeout=OP_DEADLINE)
      if not r.get('ok') or not r['ret']['ok']:
        bad.append(f'node{i} {p}: {r.get("err") or "wrong content"}')
  ctx.check(not any(missing.values()),
            f'existing files called missing: {missing}')
  ctx.check(not bad, f'{len(bad)} reads failed after the link was back: '
                     f'{bad[:3]}')
  for i in range(n):
    _create_until_ok(ctx, i, f'{os.path.dirname(files[i])}/after{i}', 60)
