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


_OWN_TAGS = str(0x5FFFFFFF) + '.'  # each store's own notes, never copied


def _kind(item):
  """What an item of list_stores is: data, directory, or the key's kind."""
  kind, _, name = item
  if kind == 'blob':
    return 'directory' if name.startswith('d.') else 'data'
  return name.split('.')[0] if name.startswith('~') else 'xattr'


def _compare_stores(ctx, before=None):
  """Compare what the nodes hold, from outside: with one remote copy each blob
  and record is on two nodes, with the same bytes.
  @param before a result of this function: all it lists must still be there
  @return ({item: bytes and checksum}, {what is wrong: examples})"""
  held = {}
  for store in ctx.cl.list_stores():
    for item, what in store.items():
      if not item[1].startswith(_OWN_TAGS):
        held.setdefault(item, []).append(what)
  wrong = {}
  for item, got in held.items():
    if len(got) < 2:
      wrong.setdefault(f'{_kind(item)} on one node only', []).append(item)
    elif len(set(got)) != 1:
      wrong.setdefault(f'{_kind(item)} not the same', []).append(item + (got,))
  for item in before or {}:
    if item not in held:
      wrong.setdefault(f'{_kind(item)} gone', []).append(item)
  return {k: v[0] for k, v in held.items()}, wrong


def _stores_equal(ctx, name, before=None, wait_s=20):
  """Check _compare_stores; changes still on their way get some seconds.
  @param name of the metric with the numbers per kind
  @return the items"""
  t0 = time.time()
  while True:
    held, wrong = _compare_stores(ctx, before)
    if not wrong or time.time() - t0 > wait_s:
      break
    time.sleep(2)
  count = {}
  for item in held:
    count[_kind(item)] = count.get(_kind(item), 0) + 1
  ctx.metrics[name] = count
  short = {k: [len(v), v[:3]] for k, v in wrong.items()}
  ctx.check(not wrong, f'{name}: {json.dumps(short)[:900]}')
  return held


@test('replace_all_disks_in_turn', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_replace_all_disks(ctx):
  """Every node's disk is replaced, one node at a time, each back and running
  for a while before the next: nothing fsynced may be lost (#1606). Nothing is
  read before the last one is back (reading a file may repair it), unless
  CLIO_SUITE_REPLACE_READ is set. Before the next disk the test waits for
  `clio_run monitor` to say that all copies are complete, and compares what
  the nodes hold from outside; with
  CLIO_SUITE_REPLACE_WAIT_S just that long, and files may be lost."""
  size, wait = (24, 10, 1), os.environ.get('CLIO_SUITE_REPLACE_WAIT_S')
  _, bad, first = _tree(ctx, 0, 'make', size)
  ctx.check(not bad, f'making the files: {bad} {first}')
  lost = {}
  before = None if wait is not None else _stores_equal(ctx, 'stores_before')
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
      # It says "complete": so it must be, seen from outside, right now.
      _stores_equal(ctx, f'stores_after_disk{i}', before, wait_s=0)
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
import errno, json, mmap, os, sys
op, root, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
SZ, AT, LEN, CUT = 2 << 20, 700416, 8192, 1500000
new = mmap.mmap(-1, LEN)  # aligned, for O_DIRECT
new.write(b'\xee' * LEN)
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
      fd = os.open(p, os.O_WRONLY | (os.O_DIRECT if i % 2 else 0))
      if i % 3 != 1: os.pwrite(fd, new, AT)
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
  it was, not zeros (#1733). Every other file is written with O_DIRECT."""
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


def _slow_refill(ctx, mb):
  """Set how fast disks are refilled; counts from a daemon's next start."""
  ctx.cl.refill_mb_per_s = mb
  ctx.cl.write_config()


def _replace_disk(ctx, i):
  """Take node i down, empty its storage and start it again."""
  _stop_node(ctx, i)
  ctx.cl.wipe(ctx.hosts[i])
  time.sleep(30)
  _start_node(ctx, i)


def _wait_state(ctx, ask, want, what, timeout=120):
  """Wait for a state of the copies.
  @param ask the node asked
  @param want says whether a status ({container: answer}) is it"""
  t0, st = time.time(), {}
  while time.time() - t0 < timeout:
    st = ctx.cl.copies_status(ctx.hosts[ask])
    if want(st):
      return st
    time.sleep(0.5)
  ctx.check(False, f'{what}: not within {timeout} s: {st}')


def _all_complete(ctx, st):
  return len(st) == len(ctx.hosts) and all(s['complete'] for s in st.values())


def _refill_cut_short(ctx, mode):
  """Node 1's disk is replaced and refilled slowly; in the middle of a pass a
  daemon is killed and started again.
  @param mode 'pull': node 1 dies while it fetches what it owns; 'source':
         node 2 dies, which it fetches from; 'push': node 1 dies while node 0
         sends it its copies"""
  size = (24, 10, 4)
  ctx.cl.wait_copies(ctx.hosts[0], 120)
  _, bad, first = _tree(ctx, 0, 'make', size)
  ctx.check(not bad, f'making the files: {bad} {first}')
  _slow_refill(ctx, 5)
  if mode == 'push':  # node 0 is the one that reads: it needs the limit
    _stop_node(ctx, 0)
    _start_node(ctx, 0)
  _replace_disk(ctx, 1)
  if mode == 'push':
    at = lambda st: 0 in st and st[0]['copies'][0]['state'] == 'copying' \
        and st[0]['copies'][0]['left'] > 0
  else:
    at = lambda st: 1 in st and st[1]['originals'] == 'copying' \
        and st[1]['originals_left'] > 0
  st = _wait_state(ctx, 0, at, f'middle of the pass ({mode})')
  ctx.metrics['killed_at'] = st
  ctx.check(not any(st[c]['complete'] for c in (0, 1) if c in st)
            if mode == 'push' else not st[1]['complete'],
            f'complete in the middle of a pass: {st}')
  victim = 2 if mode == 'source' else 1
  _stop_node(ctx, victim)
  st = ctx.cl.copies_status(ctx.hosts[0])
  ctx.check(not _all_complete(ctx, st), f'complete with a node down: {st}')
  _slow_refill(ctx, None)
  _start_node(ctx, victim)
  st = ctx.cl.copies_status(ctx.hosts[0])
  ctx.metrics['right_after'] = st
  took, st = ctx.cl.wait_copies(ctx.hosts[0], 600)
  ctx.check(took is not None, f'never complete again: {st}')
  ctx.metrics['complete_after_s'] = took
  # "Complete" has to be true: now every other disk goes too.
  for i in (2, 0):
    _replace_disk(ctx, i)
    took, st = ctx.cl.wait_copies(ctx.hosts[i], 600)
    ctx.check(took is not None, f'not complete after disk {i}: {st}')
  for node in range(len(ctx.hosts)):
    n, bad, first = _tree(ctx, node, 'check', size)
    ctx.check(not bad, f'read on node {node}: {bad} of {n}: {first}')


@test('refill_node_killed', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_refill_node_killed(ctx):
  """The node with the new disk is killed while it fetches its own data."""
  _refill_cut_short(ctx, 'pull')


@test('refill_source_killed', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_refill_source_killed(ctx):
  """The node it fetches its data from is killed meanwhile."""
  _refill_cut_short(ctx, 'source')


@test('refill_holder_killed', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_refill_holder_killed(ctx):
  """The node with the new disk is killed while it gets others' copies."""
  _refill_cut_short(ctx, 'push')


@test('refill_second_disk_lost', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_refill_second_disk(ctx):
  """Node 1's disk is replaced, and node 2's too before node 1 has its data
  back from there: some of it is gone. The status must say so, and must never
  say complete."""
  size = (24, 10, 4)
  ctx.cl.wait_copies(ctx.hosts[0], 120)
  _, bad, first = _tree(ctx, 0, 'make', size)
  ctx.check(not bad, f'making the files: {bad} {first}')
  _slow_refill(ctx, 5)
  _replace_disk(ctx, 1)
  _wait_state(ctx, 0, lambda st: 1 in st and st[1]['originals'] == 'copying'
              and st[1]['originals_left'] > 0, 'middle of the pass')
  _slow_refill(ctx, None)
  _replace_disk(ctx, 2)
  t0, seen = time.time(), []
  while time.time() - t0 < 90:
    st = ctx.cl.copies_status(ctx.hosts[0])
    ctx.check(not _all_complete(ctx, st), f'complete, but data is gone: {st}')
    if 1 in st and st[1]['originals'] not in seen:
      seen.append(st[1]['originals'])
    time.sleep(1)
  ctx.metrics['node1_said'] = seen
  ctx.metrics['at_the_end'] = st
  ctx.check(seen and seen[-1] == 'data lost', f'node 1 says {seen}')
  n, bad, first = _tree(ctx, 0, 'check', size)
  ctx.metrics['gone'] = bad


_REFUSE = r"""
import errno, json, os, sys, time
root, op = sys.argv[1:3]
res = {}
def do(what, f):
  t0 = time.time()
  try: f(); r = 'ok'
  except OSError as e: r = errno.errorcode[e.errno]
  res.setdefault(what, {}).setdefault(r, []).append(round(time.time() - t0, 1))
def change(p, new):
  fd = os.open(p, os.O_WRONLY | (os.O_CREAT | os.O_EXCL if new else 0), 0o644)
  try: os.pwrite(fd, b'\xee' * 4096, 8192); os.fsync(fd)
  finally: os.close(fd)
for i in range(12):
  p = f'{root}/f{i}'
  if op == 'make':
    def make():
      with open(p, 'wb') as f: f.write(b'\x11' * 65536); os.fsync(f.fileno())
    do('make', make)
  elif op == 'change':
    do('change', lambda: change(p, False))
    do('create', lambda: change(f'{root}/{sys.argv[3]}{i}', True))
  else:
    want = b'\x11' * 8192 + b'\xee' * 4096 + b'\x11' * 53248
    def check():
      b = open(p, 'rb').read()
      if b != want: res.setdefault('wrong', []).append([i, len(b)])
    do('read', check)
print(json.dumps(res))
"""


@test('new_disk_and_no_copy_node', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600)
def t_new_disk_no_copy_node(ctx):
  """Node 1's disk is replaced while node 2, which has the copies, is down:
  changes and creates that may need them fail with EIO after a bounded wait
  instead of taking "not here" for "there is none", and work again by
  themselves once node 2 is back (#1606)."""
  root = ctx.p('refuse')
  ctx.ok(0, 'mkdir', path=root)
  def run(op, name=''):
    r = ctx.ok(0, 'sh', timeout=1800, cmd=(
        f'python3 -c {shlex.quote(_REFUSE)} {root} {op} {name}'))
    ctx.check(r['rc'] == 0, f'{op}: {r["err"][-400:]}')
    return json.loads(r['out'])
  ctx.metrics['make'] = made = run('make')
  ctx.check(list(made['make']) == ['ok'], f'making the files: {made}')
  took, st = ctx.cl.wait_copies(ctx.hosts[0], 120)
  ctx.check(took is not None, f'copies not complete: {st}')
  _stop_node(ctx, 1)
  ctx.cl.wipe(ctx.hosts[1])
  _stop_node(ctx, 2)
  time.sleep(30)
  _start_node(ctx, 1)
  ctx.metrics['no_copy_node'] = res = run('change', 'a')
  st = ctx.cl.copies_status(ctx.hosts[0])
  ctx.check(not _all_complete(ctx, st), f'complete without node 2: {st}')
  for what, how in res.items():
    ctx.check(set(how) <= {'ok', 'EIO'}, f'{what} ended with {how}')
  ctx.check('EIO' in res['change'] or 'EIO' in res['create'],
            f'nothing was refused: {res}')
  _start_node(ctx, 2)
  took, st = ctx.cl.wait_copies(ctx.hosts[0], 600)
  ctx.check(took is not None, f'never complete again: {st}')
  ctx.metrics['back'] = res = run('change', 'b')
  ctx.check(all(list(how) == ['ok'] for how in res.values()),
            f'with node 2 back: {res}')
  ctx.metrics['read'] = res = run('check')
  ctx.check('wrong' not in res and list(res['read']) == ['ok'],
            f'not what was written: {res}')
  _stores_equal(ctx, 'stores_at_the_end')
