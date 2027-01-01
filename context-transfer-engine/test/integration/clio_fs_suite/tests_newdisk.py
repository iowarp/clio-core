"""A node that never created a file loses its disk (#1745).

The other nodes keep a record of the inode ids a node gave out, and #1602
recognises a node that lost its store by it. A node that only stores has no
such record. These tests replace the disk of one: it starts with all nodes
up, then the node with its copies goes down, and the tree is used. When all
nodes are back no name may be missing.
"""
import os
import re
import time

from cluster import sh
from placement import root_inode_home
from suite import test
from tests_fault import (OP_DEADLINE, _await_log, _bring_back,
                         _create_until_ok, _down_and_dead, _log_size,
                         _take_down, inode_home, wrong_file)
from tests_replace import _blob_op, blob_hash, tag_of_ino

HOME, HOLDER, VIA = 1, 2, 0  # the emptied node, its copies' node, a third
DIRS = 48
USE_S = 240  # the tree is used at most this long while a node is down
BIG = 3000   # entries of one directory, so that its table has several blocks


def _big(ctx):
  """The directory with many files."""
  return f'{ctx.cl.mnt}/{ctx.name}_big'


def _build(ctx):
  """Make a tree without the help of node HOME. Returns {path: what lstat
  must say}, {path: (size, seed)}, {path: xattr value in hex} and the names in
  the big directory. The directories are in "/", so that each can be reached
  by itself: where the one above cannot be, nothing below it is made anew."""
  names, data, xattrs = {}, {}, {}
  makers = (VIA, HOLDER)
  for k in range(DIRS):
    i, d = makers[k % 2], f'{ctx.cl.mnt}/{ctx.name}_n{k}'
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
  big = _big(ctx)
  ctx.ok(VIA, 'mkdir', path=big)
  made = ctx.ok(VIA, 'create_many', dirpath=big, prefix='b', count=BIG,
                timeout=600)
  ctx.check(not made['fails'], f'creates failed: {made["fails"][:3]}')
  asked = [p for p, kind in names.items() if kind != 'l']  # links dangle
  homed = sum(inode_home(ctx, VIA, p) == HOME for p in asked)
  ctx.metrics['inodes_homed_there'] = f'{homed} of {len(asked)}'
  ctx.check(homed > 0, 'nothing is homed on the node: checks nothing')
  return names, data, xattrs, sorted(ctx.ok(VIA, 'listdir', path=big))


def _replace_disk(ctx, i=HOME):
  """Node i loses its disk and starts with an empty one, all others up."""
  h = ctx.hosts[i]
  _take_down(ctx, i)
  time.sleep(20)  # as when somebody replaces it: the others hold it dead
  ctx.cl.wipe(h)
  size = _log_size(ctx, h)
  _bring_back(ctx, i)
  ctx.note('says it lost its store: ' + str(_await_log(
      ctx, h, r'came back with an empty store', size, 30)))


def _run_on_home(ctx, what, cmd):
  """Run a shell command on the mount of node HOME; it must end cleanly."""
  t0 = time.time()
  rc, out = sh(ctx.hosts[HOME], cmd, timeout=900)
  ctx.metrics[f'{what}_ms'] = round((time.time() - t0) * 1000)
  ctx.check(rc == 0, f'{what} failed (rc {rc}): {out[-300:]}')


def _use(ctx, names):
  """Look at the whole tree and make names in it while node HOLDER is down;
  every operation may fail. Directories are made as by `mkdir -p`, from "/"
  down: a table that was made empty is only stored over the good copy once it
  is changed. Returns the files that were made."""
  made, errs, t0 = [], {}, time.time()
  for i in (HOME, VIA):
    for d in [ctx.cl.mnt, _big(ctx)] + sorted(names):
      if time.time() - t0 > USE_S * (1 if i == HOME else 2):
        ctx.note(f'node{i} did not get through the whole tree in time')
        break
      r = ctx.call(i, 'lstat', path=d, timeout=OP_DEADLINE)
      if r.get('ok') and names.get(d, 'd') == 'd':
        ctx.call(i, 'listdir', path=d, timeout=OP_DEADLINE)
      if not r.get('ok'):
        e = str(r.get('err'))[:30]
        errs[e] = errs.get(e, 0) + 1
    for d in [d for d in sorted(names) if names[d] == 'd'][::2]:
      ctx.call(i, 'makedirs', path=d, timeout=OP_DEADLINE)
      p = f'{d}/new{i}'
      if ctx.call(i, 'write_file', path=p, size=64, seed=7, fsync=True,
                  timeout=OP_DEADLINE).get('ok'):
        made.append(p)
    p = f'{ctx.cl.mnt}/{ctx.name}_new{i}'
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
    ls = ctx.call(i, 'listdir', path=_big(ctx), timeout=OP_DEADLINE)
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


def _new_disk(ctx, steps=(), restart=False, env=None):
  """Body of the tests below. `steps`: what is done on the node with the new
  disk while all nodes are up. `restart`: it is restarted while the node with
  the copies is down. `env`: set for the daemons from the new disk on."""
  mnt = ctx.cl.mnt
  names, data, xattrs, big = _build(ctx)
  ctx.cl.extra_env.update(env or {})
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


@test('new_disk_not_noticed', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_new_disk_not_noticed(ctx):
  """As new_disk_names_stay, but the node does not notice that it lost its
  store (test hook). It must not make empty tables over the good copies even
  then (#1745)."""
  env = {'CLIO_TEST_IGNORE_EMPTIED': '1'}
  size = _log_size(ctx, ctx.hosts[HOME])
  try:
    _new_disk(ctx, env=env)
  finally:
    for k in env:
      ctx.cl.extra_env.pop(k, None)
  ctx.check(not _await_log(ctx, ctx.hosts[HOME],
                           r'came back with an empty store', size, 1),
            'the test hook did not work: checks nothing')


def _dirs_homed_there(ctx, files):
  """Directories with `files` files each whose table is homed on HOME.
  Returns [(path, tag)]."""
  mine = []
  for k in range(64):
    d = f'{ctx.dir}/r{k}'
    ctx.ok(VIA, 'mkdir', path=d)
    tag = tag_of_ino(ctx.ok(VIA, 'stat', path=d)['ino'])
    if blob_hash(tag[0], tag[1], 'd.0') % len(ctx.hosts) == HOME:
      mine.append((d, tag))
      for f in range(files):
        ctx.ok(VIA, 'write_file', path=f'{d}/f{f}', size=64, seed=f,
               fsync=True)
  ctx.check(len(mine) >= 2, 'no table is homed on the node: checks nothing')
  return mine


def _lose_tables(ctx, dirs):
  """Delete the tables of `dirs` and their copies behind the filesystem."""
  for _, tag in dirs:
    _blob_op(ctx, HOME, tag, 'd.0', 'delete')
  # Only then: right after its start it may read tables on its own.
  _take_down(ctx, HOME)
  _bring_back(ctx, HOME)
  time.sleep(20)  # no other node still answers for it
  for _, tag in dirs:
    _blob_op(ctx, HOME, tag, 'd.0', 'size', fails=1)


def _log_count(ctx, i, text, after):
  """Lines of node i's runtime log with `text`, past byte `after`. Counted on
  that node: elsewhere the newest lines may not be visible yet (NFS)."""
  h = ctx.hosts[i]
  out = sh(h, f"tail -c +{after + 1} {ctx.cl.log_path(h, 'runtime')} | "
              f"grep -c '{text}'")[1]
  return int(out.split()[0])


@test('table_gone_everywhere', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_table_gone_everywhere(ctx):
  """All nodes are up and none has the table of a directory that had files.
  It becomes an empty directory that can be used, however many look at it at
  once. The log says once per directory that names are lost, and a counter
  that outlives a restart says how many there were (#1745)."""
  dirs = _dirs_homed_there(ctx, 3)
  _lose_tables(ctx, dirs)
  size = _log_size(ctx, ctx.hosts[HOME])
  for d, _ in dirs:
    for _ in range(3):
      for i in range(len(ctx.hosts)):
        ls = ctx.ok(i, 'listdir', path=d)
        ctx.check(ls == [], f'node{i} {d}: {ls}')
    ctx.ok(VIA, 'write_file', path=f'{d}/new', size=64, seed=9, fsync=True)
    ctx.check(ctx.ok(HOLDER, 'listdir', path=d) == ['new'],
              f'{d}: the new file is not listed')
  said = _log_count(ctx, HOME, 'and no node has a copy', size)
  ctx.check(said == len(dirs), f'{said} log lines for {len(dirs)} directories')
  got = ctx.cl.tables_made_empty(ctx.hosts[VIA])
  ctx.check(got.get(HOME) == len(dirs), f'counted {got}, not {len(dirs)}')
  _take_down(ctx, HOME)
  _bring_back(ctx, HOME)
  got = ctx.cl.tables_made_empty(ctx.hosts[VIA])
  ctx.check(got.get(HOME) == len(dirs), f'after a restart it counts {got}')
  for d, _ in dirs:
    ctx.check(ctx.ok(HOLDER, 'listdir', path=d) == ['new'],
              f'{d}: the new file is gone')


@test('table_gone_and_holder_emptied', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_table_gone_and_holder_emptied(ctx):
  """The node with the copies lost its disk, then the table of a directory is
  missing at its home. That the first one has no copy proves nothing: using
  the directory fails, nothing is made, and the log says which node it is and
  what helps, also after that node was restarted (#1745)."""
  dirs = _dirs_homed_there(ctx, 3)
  _replace_disk(ctx, HOLDER)
  _lose_tables(ctx, dirs)
  for again in (False, True):
    if again:
      _take_down(ctx, HOLDER)
      _bring_back(ctx, HOLDER)
      time.sleep(20)
    size, seen = _log_size(ctx, ctx.hosts[HOME]), {}
    for d, _ in dirs:
      for i in range(len(ctx.hosts)):
        for op in ('stat', 'listdir'):
          r = ctx.call(i, op, path=d, timeout=OP_DEADLINE)
          e = 'ok' if r.get('ok') else str(r.get('err')).split(':')[0]
          seen[e] = seen.get(e, 0) + 1
    ctx.metrics['answers_after_restart' if again else 'answers'] = str(seen)
    ctx.check(set(seen) == {'EIO'}, f'expected only EIO: {seen}')
    ctx.check(_await_log(ctx, ctx.hosts[HOME],
                         rf'container {HOLDER} lost its own store once.*'
                         r'old disk', 0 if again else size, 5),
              'the log does not say which node and what helps')
  # The next node has the copy of the emptied one's note (#1602). After a
  # restart, too, it must still say of itself that it lost nothing.
  _take_down(ctx, VIA)
  _bring_back(ctx, VIA)
  time.sleep(20)
  size = _log_size(ctx, ctx.hosts[HOME])
  ctx.err(HOME, 'stat', 'EIO', path=dirs[0][0], timeout=OP_DEADLINE)
  time.sleep(6)  # the message comes at most every 5 s
  ctx.err(HOME, 'stat', 'EIO', path=dirs[0][0], timeout=OP_DEADLINE)
  ctx.check(_await_log(ctx, ctx.hosts[HOME],
                       rf'container {HOLDER} lost its own store', size, 5),
            'the log no longer names the emptied node')
  ctx.check(not _await_log(ctx, ctx.hosts[HOME],
                           rf'container {VIA} lost its own store', size, 1),
            'the next node took the note for its own')
  got = ctx.cl.tables_made_empty(ctx.hosts[VIA])
  ctx.check(got.get(HOME) == 0, f'tables were made: {got}')
  _remove_around(ctx, [d for d, _ in dirs])


def _remove_around(ctx, broken):
  """rmdir and rename onto a directory without a table give a clear error,
  and `rm -r` of the tree removes all the rest, without a hang."""
  ctx.err(VIA, 'rmdir', 'EIO', path=broken[0], timeout=OP_DEADLINE)
  t0 = time.time()
  rc, out = sh(ctx.hosts[VIA], f'timeout 300 rm -r {ctx.dir}', timeout=330)
  ctx.metrics['rm_r_ms'] = round((time.time() - t0) * 1000)
  ctx.check(rc == 1, f'rm -r ended with {rc}: {out[-300:]}')
  for d in broken:
    ctx.check(re.search(rf"{re.escape(d)}'?: Input/output error", out),
              f'rm -r does not say what is wrong with {d}: {out[-300:]}')
  left = ctx.ok(HOLDER, 'listdir', path=ctx.dir)
  want = sorted(os.path.basename(d) for d in broken)
  ctx.check(sorted(left) == want, f'left after rm -r: {left}, not {want}')


@test('directory_without_table', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_directory_without_table(ctx):
  """A crash inside rmdir leaves a name whose table is gone. While a node is
  down nobody can know that there is no copy, so using the directory fails.
  Once all nodes are up it is an empty directory again and can be removed
  (#1745)."""
  n, mine = len(ctx.hosts), _dirs_homed_there(ctx, 0)
  _lose_tables(ctx, mine)
  _down_and_dead(ctx, VIA, seen_by=HOME)
  with_node_down = {}
  for d, _ in mine:
    r = ctx.call(HOLDER, 'stat', path=d, timeout=OP_DEADLINE)
    e = 'ok' if r.get('ok') else str(r.get('err'))[:20]
    with_node_down[e] = with_node_down.get(e, 0) + 1
  ctx.metrics['with_node_down'] = str(with_node_down)
  _bring_back(ctx, VIA)
  time.sleep(20)
  for k, (d, _) in enumerate(mine):
    if k % 2 == 0:  # the others are removed without a look at them before
      ls = ctx.ok(HOLDER, 'listdir', path=d)
      ctx.check(ls == [], f'{d} is not empty: {ls}')
    ctx.ok(HOLDER, 'rmdir', path=d)
    for i in range(n):
      ctx.err(i, 'stat', 'ENOENT', path=d)
  ctx.check(set(with_node_down) == {'EHOSTDOWN: [Errno 11'},
            f'with a node down: {with_node_down}')


@test('new_node_is_not_emptied', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_new_node_is_not_emptied(ctx):
  """A node starts for the first time half a minute after the others of a new
  volume. It must not take itself for one that lost its store, and files can
  be made on it, also when another node goes down right after (#1745)."""
  cl, h = ctx.cl, ctx.hosts[HOME]
  for x in ctx.hosts:
    cl.kill_fuse(x)
    cl.kill_runtime(x)
  for x in ctx.hosts:
    cl.wipe(x)
    cl.agents.pop(x, None)
  size = _log_size(ctx, h)
  for x in ctx.hosts:
    if x != h:
      cl.start_runtime(x, fresh=True)
  time.sleep(30)
  cl.start_runtime(h, fresh=True)
  for x in ctx.hosts:
    ctx.check(cl.runtime_up(x) is True, f'{x} did not start')
  for x in ctx.hosts:
    ctx.check(cl.mount(x) is True, f'{x}: mount failed')
  _create_until_ok(ctx, HOME, f'{cl.mnt}/{ctx.name}_f', 60)
  ctx.check(not _await_log(ctx, h, r'came back with an empty store', size, 1),
            'a new node takes itself for one that lost its store')
  _down_and_dead(ctx, HOLDER, seen_by=HOME)
  for k in range(16):
    d = f'{cl.mnt}/{ctx.name}_d{k}'
    ctx.ok(HOME, 'mkdir', path=d, timeout=OP_DEADLINE)
    ctx.ok(HOME, 'write_file', path=f'{d}/f', size=64, seed=k, fsync=True,
           timeout=OP_DEADLINE)
  _bring_back(ctx, HOLDER)


@test('neighbour_answers_for_itself', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_neighbour_answers_for_itself(ctx):
  """Node HOME lost its store once. The next node has the copy of that note,
  but lost nothing: with a third node down it must decide by its own store. It
  is asked for directories whose table is gone (an interrupted rmdir). It may
  not make them again while a node is down (#1745), so the answer is "Host is
  down" either way; but only a node that takes the note for its own logs that
  it lost its store (#1602).

  The directories are in "/", were made after HOME lost its store, and have
  both table and inode on the next node: nothing they need was only on the
  node that is down. Others like them keep their tables; they must be found,
  so a refusal is about the missing table. The logs say which node refused.
  With all nodes up the reason is the node that did lose its store."""
  n, next_node, down = len(ctx.hosts), HOLDER, VIA
  for k in range(8 * n):  # so that the others know node HOME's ids
    ctx.ok(k % n, 'write_file', path=f'{ctx.dir}/b{k}', size=64, seed=k,
           fsync=True)
  h, via = ctx.hosts[HOME], ctx.hosts[next_node]
  size = _log_size(ctx, h)
  _take_down(ctx, HOME)
  ctx.cl.wipe(h)
  _bring_back(ctx, HOME)
  ctx.check(_await_log(ctx, h, r'came back with an empty store', size, 60),
            'the node does not say that it lost its store')
  mine = []
  for k in range(120):
    d = f'{ctx.cl.mnt}/{ctx.name}_r{k}'
    ctx.ok(HOME, 'mkdir', path=d)
    tag = tag_of_ino(ctx.ok(HOME, 'stat', path=d)['ino'])
    if blob_hash(tag[0], tag[1], 'd.0') % n == next_node and (
        inode_home(ctx, HOME, d) == next_node):
      mine.append((d, tag))
  broken, sound = mine[::2], mine[1::2]
  ctx.check(len(sound) >= 2, f'only {len(mine)} directories are homed there')
  for _, tag in broken:
    _blob_op(ctx, next_node, tag, 'd.0', 'delete')
  # At its start it reads the note, and has no table in its memory.
  _take_down(ctx, next_node)
  _bring_back(ctx, next_node)
  time.sleep(20)  # no other node still answers for it
  ctx.metrics['notes_in_its_store'] = ' '.join(sh(via, (
      f'cat {ctx.cl.local_root}/data/cte_metadata_log* | '
      "grep -aoE '~emptied[.0-9]*' | sort | uniq -c"))[1].split())
  sizes = {i: _log_size(ctx, ctx.hosts[i]) for i in (HOME, next_node)}
  _down_and_dead(ctx, down, seen_by=next_node)
  seen = {}
  for what, dirs in (('sound', sound), ('broken', broken)):
    for d, _ in dirs:
      r = ctx.call(next_node, 'stat', path=d, timeout=OP_DEADLINE)
      e = what + ' ' + ('ok' if r.get('ok') else
                        str(r.get('err')).split(':')[0])
      seen[e] = seen.get(e, 0) + 1
  refused = [i for i in sizes if _await_log(
      ctx, ctx.hosts[i], rf'container {i} lost its store and does not have',
      sizes[i], 3)]
  ctx.metrics['answers'] = str(seen)
  ctx.metrics['refused_by_containers'] = str(refused)
  _bring_back(ctx, down)
  time.sleep(20)
  size = _log_size(ctx, via)
  ctx.err(next_node, 'stat', 'EIO', path=broken[0][0], timeout=OP_DEADLINE)
  named = _await_log(ctx, via, rf'container {HOME} lost its own store', size,
                     5)
  ctx.check(HOME not in refused and seen.get('sound ok') == len(sound),
            f'the test is wrong: the emptied node was asked, or a sound '
            f'directory was not found: {seen}, refused by {refused}')
  ctx.check(next_node not in refused, f'node{next_node} took the note for its '
                                      f'own: {seen}')
  ctx.check(set(seen) == {'sound ok', 'broken EHOSTDOWN'}, f'answers: {seen}')
  ctx.check(named, f'the log does not name node{HOME} as the reason')


def _root_record(ctx, node, new=None):
  """The record of "/" in node's own store in hex ('' if it has none), below
  the module that keeps copies. With `new` it is replaced by that."""
  cl = ctx.cl
  op = f'setxattr {new}' if new else 'getxattr'
  out = sh(ctx.hosts[node], f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op '
                            f'512.0 {0x3FFFFFFF}.1 "~i" {op}', timeout=120)[1]
  ctx.check(re.search(r'^rc=[01]$', out, re.M) is not None,
            f'cte_blob_op {op[:8]} on node{node}: {out[-300:]}')
  got = re.search(r'^data=(\w+)', out, re.M)
  return got.group(1) if got else ''


def _change_root(ctx, home, mode):
  """Give "/" another mode.
  @return the record its home then stores"""
  before, t0 = _root_record(ctx, home), time.time()
  # Of a new mount the kernel takes root for the owner of "/", and refuses the
  # chmod itself, until the attributes were asked for once.
  ctx.ok(home, 'stat', path=ctx.cl.mnt)
  ctx.ok(home, 'chmod', path=ctx.cl.mnt, mode=mode)
  while time.time() - t0 < 90:
    now = _root_record(ctx, home)
    if now != before:
      return now
    time.sleep(1)
  ctx.check(False, f'the home of "/" did not store mode {mode:o}')


@test('root_copy_while_node_bounces', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_root_copy_while_node_bounces(ctx):
  """The home of "/" lost its store and does not know. While it looks for the
  record of "/", the node with the current copy goes down, does not answer,
  and is back before the answers are used. A third node has an older record,
  put there by the test. It must not be taken for the newest (#1745)."""
  cl, n = ctx.cl, len(ctx.hosts)
  home = root_inode_home(n)
  holder, third = (home + 1) % n, (home + 2) % n
  h = ctx.hosts[home]
  time.sleep(5)  # changes under way before
  old = _change_root(ctx, home, 0o751)
  new = _change_root(ctx, home, 0o711)
  _root_record(ctx, third, old)
  t0 = time.time()
  while _root_record(ctx, holder) != new and time.time() - t0 < 60:
    time.sleep(1)
  got = {i: _root_record(ctx, i) for i in (home, holder, third)}
  ctx.check(old != new and got == {home: new, holder: new, third: old},
            f'the records are not as the test needs them: {got}')
  _take_down(ctx, home)
  cl.wipe(h)
  cl.hold_root(h, 'ask')
  size = _log_size(ctx, h)
  cl.extra_env['CLIO_TEST_IGNORE_EMPTIED'] = '1'
  try:
    cl.start_runtime(h)
  finally:
    cl.extra_env.pop('CLIO_TEST_IGNORE_EMPTIED', None)
  try:
    ctx.check(cl.runtime_up(h) is True, 'runtime did not start')
    ctx.check(_await_log(ctx, h, r"is held at 'ask'", size, 90),
              'it does not look for "/"')
    _down_and_dead(ctx, holder, seen_by=home)
    cl.hold_root(h, 'answer')
    ctx.check(_await_log(ctx, h, r"is held at 'answer'", size, 90),
              'the others did not answer')
    cl.start_runtime(ctx.hosts[holder])
    ctx.check(cl.runtime_up(ctx.hosts[holder]) is True,
              'the node with the copy did not start')
    time.sleep(30)  # until the home holds it alive again
  finally:
    cl.hold_root(h, None)
  time.sleep(20)
  ctx.metrics['took_from'] = sh(h, (
      f'tail -c +{size + 1} {cl.log_path(h, "runtime")} | '
      "grep -o 'took the newer record that container [0-9]*' | "
      "tail -1"))[1].strip()
  for i in (home, holder):
    ctx.check(cl.mount(ctx.hosts[i]) is True, f'node{i} does not mount')
    cl.agents.pop(ctx.hosts[i], None)
  modes = {i: oct(ctx.ok(i, 'stat', path=cl.mnt)['mode'] & 0o777)
           for i in (home, holder, third)}
  ctx.check(set(modes.values()) == {'0o711'},
            f'"/" has mode 0o711, an older record said 0o751: {modes}')
  for i in range(n):
    _create_until_ok(ctx, i, f'{cl.mnt}/{ctx.name}_f{i}', 60)
