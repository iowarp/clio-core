"""What replaces a blob replaces its remote copy too (#1736).

A write that replaces a whole blob by something shorter must leave nothing of
the old end on the node with the copy: that node serves the blob while its
owner is down. An extended attribute that was removed is back otherwise.
"""

import json
import re
import shlex
import time

from cluster import sh
from placement import blob_hash, tag_of_ino
from suite import test
from tests_replcache import _start_node, _stop_node

# Files with attributes of which one is removed, shortened or replaced, or
# all are removed: by the file's number modulo 4.
_XATTRS = r"""
import errno, json, os, sys
root, op = sys.argv[1:3]
N, wrong = 64, []
def want(i, late):
  w = {'user.a': b'a' * 300, 'user.b': b'b' * 300, 'user.c': b'c' * 300}
  if i % 4 == 0: del w['user.c']
  if i % 4 == 1: w['user.b'] = b'short'
  if i % 4 == 2: w['user.c'] = b'C' * 300
  if i % 4 == 3: w = {}
  if late and i % 8 < 4: w['user.late'] = b'late'
  return w
for i in range(N):
  p = f'{root}/x{i}'
  if op == 'make':
    fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o644)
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


def _blob_op(ctx, node, tag, *args):
  """cte_blob_op at a node's replication pool. @return what it printed"""
  cl, h = ctx.cl, ctx.hosts[node]
  out = sh(h, f'{cl.env_prefix()} {cl.bin_dir}/cte_blob_op 561.0 '
              f'{tag[0]}.{tag[1]} {" ".join(map(str, args))}', timeout=120)[1]
  ctx.check(re.search(r'^rc=0', out, re.M),
            f'cte_blob_op {args} on node{node}: {out[-300:]}')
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


@test('replaced_data_after_restart', 'restart', min_nodes=1,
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
