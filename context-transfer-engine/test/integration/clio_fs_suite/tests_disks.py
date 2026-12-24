"""Nodes whose disks are replaced: what a second copy is there for."""

import json
import os
import shlex
import time

from suite import test
from tests_replcache import _start_node, _stop_node

# Everything it makes follows from the arguments, so any node can check it.
_TREE = r"""
import hashlib, json, os, sys
op, root, dirs, small, big = sys.argv[1], *map(str, sys.argv[2:])
dirs, small, big = int(dirs), int(small), int(big)
MB = 1 << 20
def data(name, n):
  return (hashlib.sha256(name.encode()).digest() * (n // 32 + 1))[:n]
def files():
  for k in range(dirs):
    d = 'd%d/sub' % k
    for i in range(small): yield '%s/f%d' % (d, i), 4096 + 517 * i
    for i in range(big): yield '%s/big%d' % (d, i), 3 * MB + 4321 * i
bad, first = {}, []
def note(kind, name, what=''):
  bad[kind] = bad.get(kind, 0) + 1
  if len(first) < 6: first.append([kind, name, str(what)[:80]])
n = 0
if op == 'make':
  for name, size in files():
    p = os.path.join(root, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
    os.write(fd, data(name, size)) == size or note('short write', name)
    os.setxattr(p, 'user.who', name.encode())
    os.link(p, p + '.link')
    os.symlink(os.path.basename(p), p + '.sym')
    os.fsync(fd)
    os.close(fd)
    n += 1
else:
  for name, size in files():
    p = os.path.join(root, name)
    n += 1
    try:
      got, w = open(p, 'rb').read(), data(name, size)
      if got != w:
        note('zeros' if len(got) == size and all(
            got[k:k + 4096] in (w[k:k + 4096], bytes(len(got[k:k + 4096])))
            for k in range(0, size, 4096)) else 'wrong bytes', name, len(got))
    except OSError as e:
      note('file: errno %d' % e.errno, name)
      continue
    try:
      if os.getxattr(p, 'user.who') != name.encode(): note('xattr', name)
    except OSError as e: note('xattr: errno %d' % e.errno, name)
    try:
      st = os.stat(p)
      if (st.st_nlink, st.st_mode & 0o777) != (2, 0o640):
        note('attributes', name, (st.st_nlink, oct(st.st_mode)))
      if os.stat(p + '.link').st_ino != st.st_ino: note('link', name)
      if os.readlink(p + '.sym') != os.path.basename(p): note('symlink', name)
    except OSError as e: note('links: errno %d' % e.errno, name)
print(json.dumps([n, bad, first]))
"""


def _tree(ctx, node, op, size):
  """Make or check the tree of the test on a node.
  @param op 'make' or 'check'
  @param size (directories, small files in each, 3 MiB files in each)
  @return [files, {what is wrong: how often}, examples]"""
  r = ctx.ok(node, 'sh', timeout=900, cmd=(
      f'python3 -c {shlex.quote(_TREE)} {op} {ctx.p("tree")} '
      f'{" ".join(map(str, size))}'))
  ctx.check(r['rc'] == 0, f'{op} on node{node}: {r["err"][-400:]}')
  return json.loads(r['out'])


@test('replace_all_disks_in_turn', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_replace_all_disks(ctx):
  """Every node's disk is replaced, one node at a time, each back and running
  for a while before the next: nothing fsynced may be lost (#1606). Nothing is
  read before the last one is back (reading a file may repair it), unless
  CLIO_SUITE_REPLACE_READ is set. Before the next disk the test waits for
  `clio_run monitor` to say that all copies are complete; with
  CLIO_SUITE_REPLACE_WAIT_S just that long, and files may be lost."""
  size, wait = (24, 10, 1), os.environ.get('CLIO_SUITE_REPLACE_WAIT_S')
  _, bad, first = _tree(ctx, 0, 'make', size)
  ctx.check(not bad, f'making the files: {bad} {first}')
  lost = {}
  for i, h in enumerate(ctx.hosts):
    _stop_node(ctx, i)
    ctx.cl.wipe(h)
    time.sleep(30)
    _start_node(ctx, i)
    if wait is not None:
      time.sleep(float(wait))
      ctx.metrics[f'status_after_disk{i}'] = ctx.cl.copies_status(h)
    else:
      took, st = ctx.cl.wait_copies(h, 600)
      ctx.check(took is not None, f'copies not complete after disk {i}: {st}')
      ctx.metrics[f'copies_complete_after_disk{i}_s'] = took
    if i + 1 < len(ctx.hosts) and not os.environ.get('CLIO_SUITE_REPLACE_READ'):
      continue
    for node in range(len(ctx.hosts)):
      n, bad, first = _tree(ctx, node, 'check', size)
      ctx.metrics[f'after_disk{i}_on_node{node}'] = bad or 'all ok'
      if bad:
        lost.setdefault(f'disk {i}, read on node {node}', first[:3])
  ctx.metrics['files'] = n
  ctx.check(not lost, f'after replacing {json.dumps(lost)[:900]}')


# Change a part of files that were written before a disk was lost.
_PARTS = r"""
import errno, json, os, sys
op, root, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
SZ, AT, LEN, CUT = 2 << 20, 700000, 5000, 1500000
def old(i): return bytes([1 + i % 120]) * SZ
def want(i):
  b = bytearray(old(i))
  if i % 3 != 1: b[AT:AT + LEN] = b'\xee' * LEN
  if i % 3 != 0: del b[CUT:]
  return bytes(b)
bad, first = {}, []
def note(k, i):
  bad[k] = bad.get(k, 0) + 1
  if len(first) < 5: first.append([k, i])
if op == 'make': os.makedirs(root)
for i in range(n):
  p = f'{root}/f{i}'
  try:
    if op == 'make':
      with open(p, 'wb') as f: f.write(old(i)); os.fsync(f.fileno())
      os.setxattr(p, 'user.k', b'old')
    elif op == 'change':
      try:
        os.setxattr(p, 'user.k', b'new', os.XATTR_CREATE)
        note('xattr made anew', i)
      except OSError as e:
        if e.errno != errno.EEXIST: raise
      fd = os.open(p, os.O_WRONLY)
      if i % 3 != 1: os.pwrite(fd, b'\xee' * LEN, AT)
      if i % 3 != 0: os.ftruncate(fd, CUT)
      os.fsync(fd); os.close(fd)
    else:
      with open(p, 'rb') as f: b = f.read()
      w = want(i)
      if len(b) != len(w): note('size', i)
      elif b != w: note('zeros' if all(x in (0, y) for x, y in zip(b, w))
                        else 'other bytes', i)
      if os.getxattr(p, 'user.k') != b'old': note('xattr', i)
  except OSError as e: note(f'{op}: errno {e.errno}', i)
if op == 'make': os.sync()
print(json.dumps([bad, first]))
"""


@test('change_parts_after_disk_loss', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800)
def t_change_parts(ctx):
  """A node's disk is replaced. As soon as it is back, parts of the files that
  were on it are overwritten and cut: the rest of each file must still be what
  it was, not zeros (#1606)."""
  def run(node, op):
    r = ctx.ok(node, 'sh', timeout=600, cmd=(
        f'python3 -c {shlex.quote(_PARTS)} {op} {ctx.p("parts")} 150'))
    ctx.check(r['rc'] == 0, f'{op} on node{node}: {r["err"][-400:]}')
    return json.loads(r['out'])
  bad, first = run(0, 'make')
  ctx.check(not bad, f'making the files: {bad} {first}')
  _stop_node(ctx, 1)
  ctx.cl.wipe(ctx.hosts[1])
  time.sleep(30)
  _start_node(ctx, 1)
  wrong = {'change': run(2, 'change')}
  for node in range(len(ctx.hosts)):
    wrong[f'read on node {node}'] = run(node, 'check')
  wrong = {k: v for k, v in wrong.items() if v[0]}
  ctx.metrics['wrong'] = wrong or 'nothing'
  ctx.check(not wrong, json.dumps(wrong)[:900])
