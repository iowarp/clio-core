"""File ids must never be handed out twice: a second file under the id of a
living one shows the other's bytes."""
import json
import shlex
import threading
import time

from cluster import sh
from suite import test
from tests_replcache import _logged, _start_node, _stop_node

# argv: make|check, directory, count, kind, sync. Every file's bytes derive
# from its path. Kinds: full (64 KiB), small (4 KiB), sparse (128 KiB, nothing
# written) and part (4 KiB written at 32 KiB). make prints the inode numbers of
# the directory and the files, and what failed as [path, step, errno]; it goes
# on after a failure. check prints {verdict: count} and the first wrong files.
_FILES = r"""
import hashlib, json, os, sys
op, d, count, kind, sync = sys.argv[1:6]
KB = 1024
def data(path, n):
  return (hashlib.sha256(path.encode()).digest() * (n // 32 + 1))[:n]
def want(path):
  if kind == 'full': return data(path, 64 * KB)
  if kind == 'small': return data(path, 4 * KB)
  if kind == 'sparse': return bytes(128 * KB)
  return bytes(32 * KB) + data(path, 4 * KB)
if op == 'make':
  out, failed = [], []
  try:
    # Without a second copy the test's directory may have gone with the disk.
    os.makedirs(os.path.dirname(d), exist_ok=True)
    os.mkdir(d)
    out.append(os.stat(d).st_ino)
  except OSError as e: failed.append([d[-16:], 'mkdir', e.errno])
  for i in range(int(count) if out else 0):
    p = '%s/f%d' % (d, i)
    fd, step = -1, 'create'
    try:
      fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
      step = 'stat'
      out.append(os.fstat(fd).st_ino)
      step, w = 'write', want(p)
      if kind == 'sparse': os.ftruncate(fd, len(w))
      elif kind == 'part': os.pwrite(fd, w[32 * KB:], 32 * KB)
      else: os.pwrite(fd, w, 0)
      step = 'fsync'
      if sync == '1': os.fsync(fd)
    except OSError as e:
      failed.append(['%s/f%d' % (d[-12:], i), step, e.errno])
    if fd >= 0:
      try: os.close(fd)
      except OSError as e: failed.append([p[-16:], 'close', e.errno])
  print(json.dumps([out, len(failed), failed[:20]]))
else:
  n, first = {}, []
  for i in range(int(count)):
    p = '%s/f%d' % (d, i)
    try:
      got, w = open(p, 'rb').read(), want(p)
      v = 'ok' if got == w else 'WRONG'
      # Nothing but zeros where data is missing: lost, not another file's.
      if v == 'WRONG' and len(got) <= len(w) and all(
          got[k:k + KB] in (w[k:k + KB], bytes(len(got[k:k + KB])))
          for k in range(0, len(got), KB)): v = 'lost'
    except FileNotFoundError: v = 'absent'
    except OSError as e: v = 'errno %d' % e.errno
    if v == 'WRONG' and len(first) < 2:
      at = next((k for k in range(min(len(got), len(w))) if got[k] != w[k]), -1)
      first.append([p, os.stat(p).st_ino, len(got), len(w), at,
                    got[max(at, 0):][:16].hex()])
    n[v] = n.get(v, 0) + 1
  print(json.dumps([n, first]))
"""


def _files(ctx, node, op, d, count, kind, sync=True):
  """Run _FILES on a node. @return what it printed"""
  r = ctx.ok(node, 'sh', timeout=590, cmd=(
      f'python3 -c {shlex.quote(_FILES)} {op} {ctx.p(d)} {count} {kind} '
      f'{int(sync)}'))
  ctx.check(r['rc'] == 0, f'{op} {d} on node{node}: {r["err"][-400:]}')
  return json.loads(r['out'])


def _make(ctx, node, d, count, kind, sync=True):
  """Create the files of `d` on a node. @return the inode numbers, the
  directory's first; failures are added to the metric 'failed_ops'"""
  inos, n, failed = _files(ctx, node, 'make', d, count, kind, sync)
  if n:
    ctx.metrics['failed_ops'] = ctx.metrics.get('failed_ops', 0) + n
    ctx.metrics.setdefault('failed_first', []).append(failed[:5])
  return inos


def _check_all(ctx, node, sets):
  """Read every file of `sets` [(dir, count, kind)] on one node.
  @return ({verdict: count}, examples of wrong ones)"""
  total, first = {}, []
  for d, count, kind in sets:
    n, bad = _files(ctx, node, 'check', d, count, kind)
    for v, k in n.items():
      if v == 'lost' and d.startswith('unsynced'):
        v = 'lost, not synced'
      total[v] = total.get(v, 0) + k
    first += bad
  return total, first[:4]


def _no_id_twice(ctx, before, lose):
  """Node 1 creates synced files and what `before` adds, dies in the way of
  `lose`, comes back and creates more. No inode number may repeat, and nobody
  may read bytes of another file.
  @param before callback, returns [(dir, count, kind, inodes)] made last
  @param lose callback that takes the dead node's state away"""
  n, home, per = len(ctx.hosts), 1, 40
  old, ids = [], {}
  for k in range(8):
    for ino in _make(ctx, home, f'old{k}', per, 'full'):
      ids[ino] = f'old{k}'
    old.append((f'old{k}', per, 'full'))
  for d, count, kind, inos in before():
    ids.update({ino: d for ino in inos})
    old.append((d, count, kind))
  _stop_node(ctx, home)
  lose(ctx.hosts[home])
  time.sleep(30)
  _start_node(ctx, home)
  time.sleep(30)
  ctx.check('failed_ops' not in ctx.metrics,
            f'before the loss: {ctx.metrics.get("failed_first")}')
  ctx.metrics['old_after_restart'], _ = _check_all(ctx, 0, old)
  # Without a second copy, or an fsync, some are gone: their ids do no harm.
  there = {d for d, _, _ in old if ctx.ok(0, 'sh', cmd=(
      f'test -d {ctx.p(d)}'))['rc'] == 0}
  gone = 0
  new, twice, seen = [], [], set()
  for k in range(12):
    kind = ('small', 'sparse', 'part')[k % 3]
    for ino in _make(ctx, home, f'new{k}', per, kind):
      if ino in seen or ids.get(ino) in there:
        twice.append((ino, ids.get(ino, 'new')))
      elif ino in ids:
        gone += 1
      seen.add(ino)
    new.append((f'new{k}', per, kind))
  wrong = []
  for i in range(n):
    for what, sets in (('old', old), ('new', new)):
      verdicts, first = _check_all(ctx, i, sets)
      ctx.metrics[f'{what}_on_node{i}'] = verdicts
      if 'WRONG' in verdicts:
        wrong.append((what, i, verdicts['WRONG'], first))
      if 'lost' in verdicts:
        wrong.append((what, i, verdicts['lost'], 'lost'))
  ctx.metrics.update({'old_ids': len(ids), 'new_ids': len(seen),
                      'ids_of_lost_files': gone, 'ids_twice': len(twice)})
  failed = ctx.metrics.get('failed_ops', 0)
  ctx.check(not twice and not wrong and not failed,
            f'{failed} operations failed on new files '
            f'{ctx.metrics.get("failed_first", [])[:2]}; '
            f'{len(twice)} of {len(seen)} new files got the id of another '
            f'file {twice[:3]}; wrong bytes read: {wrong[:3]}')


@test('no_id_twice_after_disk_loss', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1800)
def t_ids_disk_loss(ctx):
  """The node that created the files comes back with an empty disk."""
  _no_id_twice(ctx, lambda: [], ctx.cl.wipe)


@test('no_id_twice_after_power_loss', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_ids_power_loss(ctx):
  """The node loses power right after it began a new range of ids: what no
  fsync covered is gone there, but the files are known to other nodes. The
  loss is simulated: with another boot id on the disk, a restart keeps only
  what was committed."""
  def new_range():
    # More files than one reservation has ids; an agent's reply is short.
    return [(d, 200, 'small',
             _make(ctx, 1, d, 200, 'small', sync=False))
            for d in (f'unsynced{k}' for k in range(30))]

  def lose_power(h):
    boot = f'{ctx.cl.local_root}/data/cte_metadata_log.boot'
    rc, out = sh(h, f'test -s {boot} && echo lost > {boot}')
    ctx.check(rc == 0, f'no boot id at {h}:{boot}: {out}')

  _no_id_twice(ctx, new_range, lose_power)


_CLASH = 'a new file was given id'
_SAME = 'was sent again: its'


def _count(ctx, pat):
  """Lines with `pat` in all runtime logs, which go on from test to test."""
  return sum(_logged(ctx, h, pat) for h in ctx.hosts)


def _resent_creates(ctx, kill_creator, declared_dead, at='stored'):
  """Creates are held at their home, node 1, with the inode stored but no name
  and no answer (or also named: `at`), half of them exclusive; then node 1 (or
  the creator, node 2) is killed. A create sent again must be taken for the
  same one: every file exists once, with its own bytes and inode."""
  cl, home, creator, dirs, per = ctx.cl, 1, 2, 160, 2
  victim = creator if kill_creator else home
  same, clash = _count(ctx, _SAME), _count(ctx, _CLASH)
  ctx.ok(0, 'sh', cmd=(f'cd {ctx.p("")} && '
                       f'mkdir $(seq -f d%g 0 {dirs - 1})'))
  made = {}

  def make(excl='-C'):
    # One process per file: the first create in each of node 1's directories
    # is held (the kernel sends a directory's creates one at a time).
    made['reply'] = ctx.a(creator).call('sh', timeout=500, cmd=(
        f'cd {ctx.p("")} && for k in $(seq 0 {dirs - 1}); do '
        f'[ $((k % 2)) = 0 ] && set +C || set {excl}; '
        f'for i in $(seq {per}); do '
        f'(echo $k.$i > d$k/f$i || echo FAILED d$k/f$i) & done; done; wait'))

  cl.hold_creates(ctx.hosts[home], at)
  t = threading.Thread(target=make)
  t.start()
  time.sleep(8)
  _stop_node(ctx, victim)
  cl.hold_creates(ctx.hosts[home], None)
  if declared_dead:
    time.sleep(30)
  _start_node(ctx, victim)
  t.join()
  time.sleep(20)
  if kill_creator:
    # Its programs died with it: start over, some files exist by now.
    make('+C')
  r = made['reply']
  failed = ([x for x in (r['ret']['out'] + r['ret']['err']).split('\n') if x]
            if r.get('ok') else [str(r)[:300]])
  inos, wrong = {}, []
  for i in range(len(ctx.hosts)):
    lines = []
    for lo in range(0, dirs, 20):  # an agent's reply is short
      r = ctx.ok(i, 'sh', timeout=300, cmd=(
          f'cd {ctx.p("")} && for k in $(seq {lo} {lo + 19}); do '
          'for f in d$k/*; do echo $f $(stat -c %i $f) $(cat $f); done; done'))
      lines += r['out'].split('\n')
    if i == 0:
      ctx.metrics['files'] = len([x for x in lines if x])
    for x in filter(None, lines):
      name, ino, *got = x.split()
      if got != [name.replace('d', '').replace('/f', '.')]:
        wrong.append((i, x))
      if inos.setdefault(name, ino) != ino:
        wrong.append((i, x, inos[name]))
  same, clash = _count(ctx, _SAME) - same, _count(ctx, _CLASH) - clash
  ctx.metrics.update({'failed': len(failed), 'taken_for_same': same,
                      'taken_for_clash': clash})
  ctx.check(not failed and not wrong and not clash and
            len(set(inos.values())) == len(inos) == dirs * per,
            f'failed {failed[:5]}, wrong {wrong[:5]}, {len(inos)} names, '
            f'{len(set(inos.values()))} inodes, {clash} taken for clashes')
  ctx.check(kill_creator or same >= 20,
            f'only {same} creates were caught half done and sent again')


@test('resent_create_home_restarts', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900)
def t_resent_home_restarts(ctx):
  """The home is back before the others hold it dead: the creates come back
  to it, and their mark is known from its log only."""
  _resent_creates(ctx, kill_creator=False, declared_dead=False)


@test('resent_create_home_dead', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900)
def t_resent_home_dead(ctx):
  """The home stays away: the creates go to its stand-in."""
  _resent_creates(ctx, kill_creator=False, declared_dead=True)


@test('resent_create_named_home_restarts', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900)
def t_resent_named_home_restarts(ctx):
  """The home had named the files already: they are found by name, and must
  keep their inodes."""
  _resent_creates(ctx, kill_creator=False, declared_dead=False, at='named')


@test('resent_create_named_home_dead', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900)
def t_resent_named_home_dead(ctx):
  """The same at the home's stand-in."""
  _resent_creates(ctx, kill_creator=False, declared_dead=True, at='named')


@test('resent_create_creator_restarts', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900)
def t_resent_creator_restarts(ctx):
  """The creator dies and creates the same files again."""
  _resent_creates(ctx, kill_creator=True, declared_dead=False)
