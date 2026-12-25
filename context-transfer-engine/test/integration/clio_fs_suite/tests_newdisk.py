"""A node that never created a file loses its disk (#1745).

The other nodes keep a record of the inode ids a node gave out, and #1602
recognises a node that lost its store by it. A node that only stores has no
such record. These tests replace the disk of one: it starts with all nodes
up, then the node with its copies goes down, and the tree is used. When all
nodes are back no name may be missing.
"""
import os
import time

from cluster import sh
from suite import test
from tests_fault import (OP_DEADLINE, _await_log, _bring_back, _down_and_dead,
                         _log_size, _take_down, inode_home, wrong_file)

HOME, HOLDER, VIA = 1, 2, 0  # the emptied node, its copies' node, a third
DIRS = 48
USE_S = 240  # the tree is used at most this long while a node is down
BIG = 3000   # entries of one directory, so that its table has several blocks


def _build(ctx):
  """Make a tree without the help of node HOME. Returns {path: what lstat
  must say}, {path: (size, seed)}, {path: xattr value in hex} and the names in
  the big directory."""
  names, data, xattrs = {}, {}, {}
  makers = (VIA, HOLDER)
  for k in range(DIRS):
    i, d = makers[k % 2], f'{ctx.dir}/n{k}'
    ctx.ok(i, 'mkdir', path=d, mode=0o755)
    data[f'{d}/f'] = (3 << 20 if k % 8 == 0 else 5000, k)
    ctx.ok(i, 'write_file', path=f'{d}/f', size=data[f'{d}/f'][0], seed=k,
           fsync=True)
    ctx.ok(i, 'chmod', path=f'{d}/f', mode=0o640)
    xattrs[f'{d}/f'] = f'{k:04x}'
    ctx.ok(i, 'setxattr', path=f'{d}/f', name='user.k',
           value_hex=xattrs[f'{d}/f'])
    ctx.ok(i, 'symlink', target=f'to{k}', path=f'{d}/l')
    ctx.ok(i, 'mkdir', path=f'{d}/sub', mode=0o755)
    names.update({d: 'd', f'{d}/f': 'f', f'{d}/l': 'l', f'{d}/sub': 'd'})
  for k in range(4):
    p = f'{ctx.cl.mnt}/{ctx.name}_top{k}'
    data[p] = (5000, 1000 + k)
    ctx.ok(makers[k % 2], 'write_file', path=p, size=5000, seed=1000 + k,
           fsync=True)
    names[p] = 'f'
  big = f'{ctx.dir}/big'
  ctx.ok(VIA, 'mkdir', path=big)
  made = ctx.ok(VIA, 'create_many', dirpath=big, prefix='b', count=BIG,
                timeout=600)
  ctx.check(not made['fails'], f'creates failed: {made["fails"][:3]}')
  homed = sum(inode_home(ctx, VIA, p) == HOME for p in names)
  ctx.metrics['inodes_homed_there'] = f'{homed} of {len(names)}'
  ctx.check(homed > 0, 'nothing is homed on the node: checks nothing')
  return names, data, xattrs, sorted(ctx.ok(VIA, 'listdir', path=big))


def _replace_disk(ctx):
  """Node HOME loses its disk and starts with an empty one, all others up."""
  h = ctx.hosts[HOME]
  _take_down(ctx, HOME)
  time.sleep(20)  # as when somebody replaces it: the others hold it dead
  ctx.cl.wipe(h)
  size = _log_size(ctx, h)
  _bring_back(ctx, HOME)
  ctx.note('says it lost its store: ' + str(_await_log(
      ctx, h, r'came back with an empty store', size, 5)))


def _run_on_home(ctx, what, cmd):
  """Run a shell command on the mount of node HOME; it must end cleanly."""
  t0 = time.time()
  rc, out = sh(ctx.hosts[HOME], cmd, timeout=900)
  ctx.metrics[f'{what}_ms'] = round((time.time() - t0) * 1000)
  ctx.check(rc == 0, f'{what} failed (rc {rc}): {out[-300:]}')


def _use(ctx, names):
  """Look at the whole tree and make names in it while node HOLDER is down;
  every operation may fail. Returns the files that were made."""
  made, errs, t0 = [], {}, time.time()
  for i in (HOME, VIA):
    for d in [ctx.cl.mnt, ctx.dir, f'{ctx.dir}/big'] + sorted(names):
      if time.time() - t0 > USE_S * (1 if i == HOME else 2):
        ctx.note(f'node{i} did not get through the whole tree in time')
        break
      r = ctx.call(i, 'lstat', path=d, timeout=OP_DEADLINE)
      if r.get('ok') and names.get(d, 'd') == 'd':
        ctx.call(i, 'listdir', path=d, timeout=OP_DEADLINE)
      if not r.get('ok'):
        e = str(r.get('err'))[:30]
        errs[e] = errs.get(e, 0) + 1
    for d in [d for d in sorted(names) if names[d] == 'd'][::4]:
      ctx.call(i, 'mkdir', path=d, timeout=OP_DEADLINE)
      p = f'{d}/new{i}'
      if ctx.call(i, 'write_file', path=p, size=64, seed=7, fsync=True,
                  timeout=OP_DEADLINE).get('ok'):
        made.append(p)
  ctx.metrics['made_meanwhile'] = len(made)
  ctx.metrics['lstat_errors_meanwhile'] = str(errs)
  return made


def _compare(ctx, names, data, xattrs, big, made):
  """What is missing or different now, by kind."""
  bad = {'names': [], 'contents': [], 'xattrs': []}
  kinds = {'d': 0o040000, 'f': 0o100000, 'l': 0o120000}
  for i in range(len(ctx.hosts)):
    if sum(len(v) for v in bad.values()) > 200:
      ctx.note(f'enough found: node{i} and later ones were not asked')
      break
    for p, kind in list(names.items()) + [(p, 'f') for p in made]:
      r = ctx.call(i, 'lstat', path=p, timeout=OP_DEADLINE)
      mode = r['ret']['mode'] if r.get('ok') else 0
      if not r.get('ok') or mode & 0o170000 != kinds[kind] or (
          p in xattrs and mode & 0o777 != 0o640):
        bad['names'].append(f'node{i} {p}: {r.get("err") or oct(mode)}')
      up = os.path.dirname(p)
      ls = ctx.call(i, 'listdir', path=up, timeout=OP_DEADLINE)
      if not ls.get('ok') or os.path.basename(p) not in ls['ret']:
        bad['names'].append(f'node{i} {p}: not listed')
    ls = ctx.call(i, 'listdir', path=f'{ctx.dir}/big', timeout=OP_DEADLINE)
    gone = len(set(big) - set(ls.get('ret') or []))
    if gone:
      bad['names'].append(f'node{i} big: {gone} of {len(big)} not listed')
    for p, (size, seed) in data.items():
      wrong = wrong_file(ctx, i, p, size, seed)
      if wrong is not None:
        bad['contents'].append(wrong)
    for p, want in xattrs.items():
      r = ctx.call(i, 'getxattr', path=p, name='user.k', timeout=OP_DEADLINE)
      if not r.get('ok') or r['ret'] != want:
        bad['xattrs'].append(f'node{i} {p}: {r.get("err") or r.get("ret")}')
  return bad


def _new_disk(ctx, steps=(), restart=False):
  """Body of the tests below. `steps`: what is done on the node with the new
  disk while all nodes are up. `restart`: it is restarted while the node with
  the copies is down."""
  mnt = ctx.cl.mnt
  names, data, xattrs, big = _build(ctx)
  _replace_disk(ctx)
  if 'tree' in steps:
    _run_on_home(ctx, 'tree', f'find {mnt} -ls > /dev/null')
  if 'contents' in steps:
    _run_on_home(ctx, 'contents',
                 f'find {mnt} -type f -exec cat {{}} + > /dev/null')
  if 'xattrs' in steps:
    got = sum(ctx.call(HOME, 'getxattr', path=p, name='user.k').get('ret') == v
              for p, v in xattrs.items())
    ctx.metrics['xattrs_read'] = f'{got} of {len(xattrs)}'
  _down_and_dead(ctx, HOLDER, seen_by=HOME)
  if restart:
    _take_down(ctx, HOME)
    ctx.cl.start_runtime(ctx.hosts[HOME])
    ctx.check(ctx.cl.runtime_up(ctx.hosts[HOME]) is True,
              'runtime did not start')
    ctx.check(ctx.cl.mount(ctx.hosts[HOME]) is True, 'mount failed')
    ctx.cl.agents.pop(ctx.hosts[HOME], None)
    time.sleep(20)
  made = _use(ctx, names)
  _bring_back(ctx, HOLDER)
  time.sleep(20)  # the missed changes are sent to it
  bad = _compare(ctx, names, data, xattrs, big, made)
  for what, which in bad.items():
    ctx.metrics[f'{what}_bad'] = len(which)
    if which:
      ctx.note(f'{what}: {which[:3]}')
  ctx.check(not bad['names'], f'{len(bad["names"])} checks of names failed: '
                              f'{bad["names"][:3]}')


@test('new_disk_names_stay', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_new_disk_names_stay(ctx):
  """A node that never created a file gets a new disk, then the node with its
  copies goes down and the tree is used. No name may be lost (#1745)."""
  _new_disk(ctx)


@test('new_disk_names_stay_after_restart', 'fault', min_nodes=3,
      redeploy_after=True, timeout=3600, needs_replication=True)
def t_new_disk_names_stay_after_restart(ctx):
  """The same, and the node with the new disk is restarted while the one with
  its copies is down: it must still know that it lost its store (#1745)."""
  _new_disk(ctx, restart=True)


@test('new_disk_tree_listed', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_new_disk_tree_listed(ctx):
  """The same, but the whole tree is listed on the node with the new disk
  before the other one goes down. That alone must keep every name: it is what
  the release notes advise for builds without the fix (#1745)."""
  _new_disk(ctx, steps=('tree',))


@test('new_disk_tree_read', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_new_disk_tree_read(ctx):
  """The same, and every file and extended attribute is read as well. The
  metrics say how much of their contents came back (#1745)."""
  _new_disk(ctx, steps=('tree', 'contents', 'xattrs'))
