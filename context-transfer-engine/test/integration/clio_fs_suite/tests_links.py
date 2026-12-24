"""Broken links between live nodes: no second home, and how long a real
takeover takes."""
import threading
import time

from cluster import sh
from suite import test
from tests_fault import _log_size, inode_home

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


def _one_link_broken(ctx, home, cut, one_way=False):
  """Node `cut` alone cannot reach `home` for about a minute. Another node
  grows files of that home, one by one, with an fsync. Node `cut` opens them
  for the first time meanwhile: it may fail, but must not answer with the old
  file. After the link is back, every node must have every acknowledged
  change."""
  cl, n = ctx.cl, len(ctx.hosts)
  writer = next(i for i in range(n) if i not in (home, cut))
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
    cl.partition(ctx.hosts[cut], [home])
    cl.partition(ctx.hosts[home], [cut])
  reader = threading.Thread(target=read_cut_off)
  reader.start()
  try:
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
