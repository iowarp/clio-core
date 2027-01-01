"""What replaces a blob replaces its remote copy too (#1736).

A write that replaces a whole blob by something shorter must leave nothing of
the old end on the node with the copy: that node serves the blob while its
owner is down. An extended attribute that was removed is back otherwise.
"""

import json
import os
import re
import shlex
import time

import cluster
from cluster import sh
from placement import blob_hash, tag_of_ino
from suite import redeploy, test
from tests_fault import _refuse_start
from tests_replcache import _start_node, _stop_node

# Files with attributes of which one is removed, shortened or replaced, or
# all are removed: by the file's number modulo 4. The last 16 never had any.
_XATTRS = r"""
import errno, json, os, sys
root, op = sys.argv[1:3]
N, HAD, wrong = 80, 64, []
def want(i, late):
  w = {'user.a': b'a' * 300, 'user.b': b'b' * 300, 'user.c': b'c' * 300}
  if i % 4 == 0: del w['user.c']
  if i % 4 == 1: w['user.b'] = b'short'
  if i % 4 == 2: w['user.c'] = b'C' * 300
  if i % 4 == 3 or i >= HAD: w = {}
  if late and i % 8 < 4: w['user.late'] = b'late'
  return w
for i in range(N):
  p = f'{root}/x{i}'
  if op == 'make':
    fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o644)
    if i >= HAD: os.fsync(fd); os.close(fd); continue
    for k in 'abc': os.setxattr(p, 'user.' + k, (k * 300).encode())
    os.fsync(fd)
    if i % 4 == 0: os.removexattr(p, 'user.c')
    if i % 4 == 1: os.setxattr(p, 'user.b', b'short')
    if i % 4 == 2: os.setxattr(p, 'user.c', b'C' * 300)
    if i % 4 == 3:
      for k in 'cba': os.removexattr(p, 'user.' + k)
    os.fsync(fd); os.close(fd)
  elif op == 'late':
    if i % 8 < 4: os.setxattr(p, 'user.late', b'late')
  else:
    try:
      got = {k: os.getxattr(p, k) for k in os.listxattr(p)}
      if got != want(i, op == 'check_late'):
        wrong.append([f'x{i}', {k: len(v) for k, v in got.items()}])
    except OSError as e: wrong.append([f'x{i}', errno.errorcode.get(e.errno)])
print(json.dumps(wrong))
"""


def _xattrs(ctx, node, root, op):
  """Run _XATTRS on a node. @return the files that are not as they should"""
  r = ctx.ok(node, 'sh', timeout=600, cmd=(
      f'python3 -c {shlex.quote(_XATTRS)} {root} {op}'))
  ctx.check(r['rc'] == 0, f'{op} on node{node}: {r["err"][-400:]}')
  return json.loads(r['out'])


@test('replaced_xattrs_owner_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200)
def t_replaced_xattrs(ctx):
  """Attributes are removed, shortened and replaced. Each node goes down in
  turn; the others must see what was set last. Some files get one more
  attribute meanwhile: that must not bring old ones to the owner either."""
  wrong = {}
  for i in range(len(ctx.hosts)):
    root, others = ctx.p(f'xattrs{i}'), [n for n in range(len(ctx.hosts))
                                         if n != i]
    ctx.ok(0, 'mkdir', path=root)
    _xattrs(ctx, 0, root, 'make')
    _stop_node(ctx, i)
    time.sleep(30)
    for node in others:
      wrong[f'node {i} down, on node {node}'] = _xattrs(ctx, node, root,
                                                        'check')
    _xattrs(ctx, others[0], root, 'late')
    _start_node(ctx, i)
    time.sleep(20)
    for node in range(len(ctx.hosts)):
      wrong[f'node {i} back, on node {node}'] = _xattrs(ctx, node, root,
                                                        'check_late')
  ctx.metrics['wrong'] = {k: len(v) for k, v in wrong.items()}
  short = {k: [len(v), v[:2]] for k, v in wrong.items() if v}
  ctx.check(not short, json.dumps(short)[:900])


def _blob_op(ctx, node, tag, *args, fails=None):
  """cte_blob_op at a node's replication pool.
  @param fails the return code expected instead of 0
  @return what it printed"""
  out = _blob_op_any(ctx, node, tag, *args)
  ctx.check(re.search(rf'^rc={fails or 0}$', out, re.M),
            f'cte_blob_op {args} on node{node}, rc {fails or 0} expected: '
            f'{out[-300:]}')
  return out


@test('replaced_blob_owner_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900)
def t_replaced_blob(ctx):
  """The same for blobs of the core's own interface: 9000 bytes are replaced
  by 100, and the node with the copy serves the 100 while the owner is down."""
  n, path = len(ctx.hosts), ctx.p('f')
  ctx.ok(0, 'write_file', path=path, size=4096, seed=1)
  tag, v, wrong = tag_of_ino(ctx.ok(0, 'stat', path=path)['ino']), 1, {}
  mine = [b for b in (f'blob{k}' for k in range(60))
          if blob_hash(tag[0], tag[1], b) % n == v][:8]

  def look(node, when):
    for b in mine:
      size = re.search(r'^size=(\d+)', _blob_op(ctx, node, tag, b, 'size'),
                       re.M).group(1)
      data = re.search(r'^data=(\w+)', _blob_op(ctx, node, tag, b, 'get', 100,
                                                0), re.M).group(1)
      if size != '100' or data != '02' * 100:
        wrong.setdefault(when, []).append([b, size, data[:8]])

  for b in mine:
    _blob_op(ctx, v, tag, b, 'put', 9000, 1)
    _blob_op(ctx, v, tag, b, 'replace', 100, 2)
  look(v, 'at the owner')
  _stop_node(ctx, v)
  time.sleep(30)
  look((v + 1) % n, 'owner down, at the copy')
  _start_node(ctx, v)
  time.sleep(20)
  look(v, 'owner back')
  ctx.metrics['blobs'], ctx.metrics['wrong'] = len(mine), wrong
  ctx.check(not wrong, json.dumps(wrong)[:900])


# Files cut short, links set to a shorter target, a directory that loses most
# of its entries. Each was longer, and synced, before.
_SHORTER = r"""
import json, os, sys
root, op = sys.argv[1:3]
wrong = []
def sync(p):
  fd = os.open(p, os.O_RDONLY); os.fsync(fd); os.close(fd)
if op == 'make':
  os.mkdir(f'{root}/dir')
  for i in range(400): open(f'{root}/dir/long-name-{i:050}', 'w').close()
  sync(f'{root}/dir')
  for i in range(400):
    if i % 100: os.unlink(f'{root}/dir/long-name-{i:050}')
  sync(f'{root}/dir')
for i in range(16):
  f, l = f'{root}/cut{i}', f'{root}/link{i}'
  size = 100 + i * 70000
  if op == 'make':
    fd = os.open(f, os.O_CREAT | os.O_RDWR, 0o644)
    os.write(fd, b'o' * 3000000); os.fsync(fd)
    os.ftruncate(fd, size); os.fsync(fd); os.close(fd)
    os.symlink('o' * 900, l); sync(root)
    os.symlink('n' * 9, l + 'x'); os.rename(l + 'x', l); sync(root)
  else:
    data = open(f, 'rb').read()
    if data != b'o' * size: wrong.append([f'cut{i}', len(data), size])
    to = os.readlink(l)
    if to != 'n' * 9: wrong.append([f'link{i}', len(to), to[:20]])
if op == 'check':
  left = sorted(os.listdir(f'{root}/dir'))
  if left != sorted(f'long-name-{i:050}' for i in range(0, 400, 100)):
    wrong.append(['dir', len(left)])
print(json.dumps(wrong))
"""


@test('replaced_data_after_restart', 'fault', min_nodes=1,
      redeploy_after=True, timeout=1200)
def t_replaced_after_restart(ctx):
  """What became shorter stays so after a clean restart and after a kill, once
  the periodic copy has run. With --replication local that copy is on the
  node itself; without one nothing is copied at all."""
  root, wrong = ctx.p('shorter'), {}
  ctx.ok(0, 'mkdir', path=root)

  def run(op):
    r = ctx.ok(0, 'sh', timeout=600, cmd=(
        f'python3 -c {shlex.quote(_SHORTER)} {root} {op}'))
    ctx.check(r['rc'] == 0, f'{op}: {r["err"][-400:]}')
    return json.loads(r['out'])

  def look(when):
    bad = [['xattrs'] + w for w in _xattrs(ctx, 0, root, 'check')]
    wrong[when] = bad + run('check')

  _xattrs(ctx, 0, root, 'make')
  run('make')
  time.sleep(10)
  look('before')
  for crash in (False, True):
    _stop_node(ctx, 0, crash=crash)
    _start_node(ctx, 0)
    time.sleep(10)
    look('after a kill' if crash else 'after a clean restart')
  ctx.metrics['wrong'] = {k: len(v) for k, v in wrong.items()}
  short = {k: [len(v), v[:3]] for k, v in wrong.items() if v}
  ctx.check(not short, json.dumps(short)[:900])


# Return code of a read that fails instead of returning older bytes.
_IO_ERROR = 62


def _blob_op_any(ctx, node, tag, *args):
  """cte_blob_op at a node's replication pool, whatever it returns.
  @return what it printed"""
  cl = ctx.cl
  return sh(ctx.hosts[node], f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op '
                             f'561.0 {tag[0]}.{tag[1]} '
                             f'{" ".join(map(str, args))}', timeout=120)[1]


def _blobs_with_older_copy(ctx, count, change):
  """Blobs owned by node 1, all with 9000 bytes of 1 there and on node 2.
  Node 2 is then stopped and change(tag, blobs) runs.
  @return (tag, blobs)"""
  n, path = len(ctx.hosts), ctx.p('f')
  ctx.ok(0, 'write_file', path=path, size=4096, seed=1)
  tag = tag_of_ino(ctx.ok(0, 'stat', path=path)['ino'])
  blobs = [b for b in (f'blob{k}' for k in range(60))
           if blob_hash(tag[0], tag[1], b) % n == 1][:count]
  for b in blobs:
    _blob_op(ctx, 1, tag, b, 'put', 9000, 1)
  time.sleep(15)  # until the periodic flush has the copies on node 2's disk
  _stop_node(ctx, 2)
  time.sleep(30)
  change(tag, blobs)
  return tag, blobs


def _copy_size(ctx, tag, blob):
  """@return bytes of node 2's own copy, 0 if it has none; -1 if its last ones
  can't be read"""
  def at_copy(*args):
    cl = ctx.cl
    return sh(ctx.hosts[2],
              f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 512.0 '
              f'{tag[0]}.{tag[1]} {blob} {" ".join(map(str, args))}',
              timeout=60)[1]
  out = at_copy('size')
  if re.search(r'^rc=1$', out, re.M):
    return 0
  ctx.check(re.search(r'^rc=0$', out, re.M), f'size at the copy: {out[-300:]}')
  size = int(re.search(r'^size=(\d+)', out, re.M).group(1))
  whole = re.search(r'^rc=0$', at_copy('get', 10, max(0, size - 10)), re.M)
  return size if whole else -1


@test('store_lost_missed_list_kept', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_store_lost_list_kept(ctx):
  """A node changes blobs while the one with their copies is down, then gets
  an empty disk, but its list of what the copies missed is still there: "not
  here" no longer means deleted. The copies, all that is left, must stay, and
  reading must fail instead of returning them as current (#1602)."""
  cl, h = ctx.cl, ctx.hosts[1]

  def change(tag, blobs):
    for b in blobs[:4]:
      _blob_op(ctx, 1, tag, b, 'replace', 100, 2)
    _blob_op(ctx, 1, tag, blobs[4], 'delete')

  tag, blobs = _blobs_with_older_copy(ctx, 6, change)
  lists = cl.copy_lists(h).get(1, {})
  ctx.check(lists.get('missed', 0) >= 5, f'the list lacks changes: {lists}')
  _stop_node(ctx, 1)
  keep = f'{cl.local_root}/kept_missed'
  log = f'{cl.handoff_log()}.1.missed'
  ctx.check(sh(h, f'cp {log} {keep}', timeout=30)[0] == 0, 'no list to keep')
  cl.wipe(h)
  ctx.check(sh(h, f'mv {keep} {log}', timeout=30)[0] == 0, 'list not restored')
  # Its copies are old, and it knows: no mount there before node 1 is back.
  _refuse_start(ctx, 2, mount=False)
  _start_node(ctx, 1)
  ctx.check(cl.mount(ctx.hosts[2], timeout=300) is True, 'node2: no mount')
  time.sleep(20)  # many sweeps
  for b in blobs[:5]:
    ctx.check(_copy_size(ctx, tag, b) == 9000, f'the copy of {b} is gone')
    _blob_op(ctx, 1, tag, b, 'size', fails=_IO_ERROR)
    _blob_op(ctx, 1, tag, b, 'get', 100, 0, fails=_IO_ERROR)
    _blob_op(ctx, 1, tag, b, 'put', 10, 3, fails=_IO_ERROR)
  ctx.check('size=9000' in _blob_op(ctx, 1, tag, blobs[5], 'size'),
            'an unchanged blob was not fetched from its copy')
  before = cl.copy_lists(h).get(1, {})
  # Replaced or deleted, a blob is known again, and so is what the copy lacks.
  _blob_op(ctx, 1, tag, blobs[0], 'replace', 200, 4)
  # Nothing is here to delete, but the copy must go.
  _blob_op(ctx, 1, tag, blobs[1], 'delete', fails=1)
  time.sleep(5)
  ctx.check('data=' + '04' * 100 in _blob_op(ctx, 1, tag, blobs[0], 'get', 100,
                                             0), 'the new bytes are not there')
  sizes = [_copy_size(ctx, tag, b) for b in blobs[:3]]
  after = cl.copy_lists(h).get(1, {})
  ctx.metrics['lists'] = f'{before} -> {after}'
  ctx.check(sizes == [200, 0, 9000], f'sizes of the copies: {sizes}')
  ctx.check(after['unknown'] == before['unknown'] - 2,
            f'still unknown: {before} -> {after}')


@test('missed_list_after_power_loss', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_missed_list_power_loss(ctx):
  """A node changes blobs while the one with their copies is down. A commit
  round of its core, without any fsync, makes the changes durable; then it
  loses power. It must still know what the copies lack: else they stay old and
  are served as current once it is down (#1776). The volume has a metadata log
  of 1 KB, so that the core writes a snapshot, with a commit round, every 5 s.
  The loss is simulated: the lists are cut back to what was synced last, and
  the boot id is another one."""
  cl, size = ctx.cl, cluster.WAL_CAPACITY
  cluster.WAL_CAPACITY = '1KB'
  cl.extra_env['CLIO_TEST_RECORD_LOG_SYNCED'] = '1'
  try:
    ctx.check(redeploy(cl, ctx.note), 'the cluster with a small log')
    ctx.ok(0, 'makedirs', path=ctx.dir)
    _lose_power_after_commit(ctx)
  finally:
    cluster.WAL_CAPACITY = size
    cl.extra_env.pop('CLIO_TEST_RECORD_LOG_SYNCED', None)


def _lose_power_after_commit(ctx):
  """The rest of t_missed_list_power_loss, on the volume with a small log."""
  cl, h, d = ctx.cl, ctx.hosts[1], f'{ctx.cl.local_root}/data'
  lists = [f'{ctx.cl.handoff_log()}.1{e}' for e in ('', '.owner', '.missed')]
  before = {}

  def stat(path):
    """@return [inode, size, mtime] of a file on node 1"""
    rc, out = sh(h, f"stat -c '%i %s %.9Y' {path}")
    ctx.check(rc == 0, f'{path}: {out}')
    ino, size, mtime = out.split()[-3:]
    return int(ino), int(size), float(mtime)

  def change(tag, blobs):
    before.update((p, stat(p)) for p in lists)
    for b in blobs[:4]:
      _blob_op(ctx, 1, tag, b, 'replace', 100, 2)
    for b in blobs[4:]:
      _blob_op(ctx, 1, tag, b, 'delete')
    done = float(sh(h, 'date +%s.%N')[1].split()[-1])
    # The core writes a snapshot once its log has more than 1 KB again.
    for i in range(900):
      b = f'more_log_{i}'
      if blob_hash(tag[0], tag[1], b) % len(ctx.hosts) == 1:
        _blob_op(ctx, 1, tag, b, 'put', 100, 1)
      # A second later: a round under way at `done` may lack the last change.
      elif stat(f'{d}/cte_metadata_log.commit')[2] > done + 1:
        return
    ctx.check(False, 'no commit round after the changes')

  tag, blobs = _blobs_with_older_copy(ctx, 6, change)
  listed = cl.copy_lists(h).get(1, {})
  ctx.check(listed.get('missed', 0) >= 6, f'the list lacks changes: {listed}')
  _stop_node(ctx, 1)
  now = {p: stat(p) for p in lists}
  cuts = {}
  for p in lists:
    rc, out = sh(h, f'cat {p}.synced')
    synced = int(out.split()[-1]) if rc == 0 else None
    if synced is None:  # never synced since it was opened
      ctx.check(now[p][0] == before[p][0] and now[p][1] >= before[p][1],
                f'{p} was written anew: {before[p]} -> {now[p]}')
      synced = before[p][1]
    cuts[os.path.basename(p)] = (now[p][1], synced)
    ctx.check(synced <= now[p][1], f'{p}: synced {synced}, now {now[p]}')
    if not os.environ.get('CLIO_SUITE_KEEP_LISTS'):
      ctx.check(sh(h, f'truncate -s {synced} {p}')[0] == 0, f'cut {p}')
  ctx.metrics['cuts'] = str(cuts)
  ctx.check(sh(h, f'echo lost > {d}/cte_metadata_log.boot')[0] == 0, 'boot id')
  _start_node(ctx, 1)
  _start_node(ctx, 2)
  time.sleep(40)  # many sweeps

  def look(node):
    """@return what a node reads of each blob: [rc, size, first bytes]"""
    got = []
    for b in blobs:
      out = [_blob_op_any(ctx, node, tag, b, *a)
             for a in (('size',), ('get', 100, 0))]
      got.append([re.findall(r'^rc=(\d+)', o, re.M) for o in out] +
                 [re.findall(r'^size=(\d+)', out[0], re.M),
                  [x[:4] for x in re.findall(r'^data=(\w+)', out[1], re.M)]])
    return got

  kept, copies = look(1), [_copy_size(ctx, tag, b) for b in blobs]
  _stop_node(ctx, 1)
  time.sleep(30)
  served = look(2)
  ctx.metrics['lists'] = f'{listed}'
  ctx.metrics['owner'], ctx.metrics['copies'] = str(kept), str(copies)
  ctx.metrics['owner_down'] = str(served)
  # The changes were durable, so the owner has them; the copies follow.
  ctx.check(all(k[2] == ['100'] for k in kept[:4]), f'at the owner: {kept}')
  old = [b for b, s in zip(blobs, served)
         if s[2] == ['9000'] or s[3] == ['0101']]
  ctx.check(not old, f'old copies served as current: {old}: {served}')


@test('lost_bytes_not_mirrored', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_lost_bytes_not_mirrored(ctx):
  """A node writes blobs while the one with their copies is down, and its
  restart then loses their bytes. The copies are older and must stay on the
  list: not served as current, not cut, not deleted (#1602)."""
  cl = ctx.cl

  def change(tag, blobs):
    for b in blobs:
      _blob_op(ctx, 1, tag, b, 'replace', 9000, 2)

  tag, blobs = _blobs_with_older_copy(ctx, 3, change)
  _stop_node(ctx, 1)
  cl.extra_env['CLIO_TEST_RESTORE_LOSES'] = 'blob'
  try:
    _start_node(ctx, 1)
  finally:
    cl.extra_env.pop('CLIO_TEST_RESTORE_LOSES')
  _start_node(ctx, 2)
  time.sleep(20)  # many sweeps
  for b in blobs:
    _blob_op(ctx, 1, tag, b, 'get', 100, 0, fails=_IO_ERROR)
  sizes = [_copy_size(ctx, tag, b) for b in blobs]
  ctx.check(sizes == [9000] * len(blobs), f'sizes of the copies: {sizes}')
  lists = cl.copy_lists(ctx.hosts[1]).get(1, {})
  ctx.metrics['lists'] = str(lists)
  ctx.check(lists['missed'] >= len(blobs), f'lost blobs left the list: {lists}')
  # Written again they are whole, and so are their copies.
  for b in blobs:
    _blob_op(ctx, 1, tag, b, 'replace', 9500, 5)
  time.sleep(5)
  sizes = [_copy_size(ctx, tag, b) for b in blobs]
  ctx.check(sizes == [9500] * len(blobs), f'sizes of the copies: {sizes}')
