"""What a node leaves behind that came back with an empty disk while the node
with its copies was down (#1606): do files that read as zeros then stay so,
what clears them, and does a partial write make it permanent? And what works
meanwhile."""

import hashlib
import os
import time

from agent import pattern
from cluster import parallel, sh
from placement import (blob_hash, page_owner, root_inode_home, root_tag,
                       tag_of_ino)
from suite import TestUnsupported, test
from tests_fault import _bring_back, _take_down, inode_home

_SIZE, _AT, _LEN = 16384, 5000, 100


def _kind(got, want):
  """@return what was read instead of `want`; 'right' if nothing"""
  if got == want:
    return 'right'
  if len(got) != len(want):
    return f'{len(got)} bytes'
  if not any(got):
    return 'zeros'
  zero = sum(1 for a, b in zip(got, want) if a != b and a == 0)
  bad = sum(1 for a, b in zip(got, want) if a != b)
  return f'{bad} bytes wrong, {zero} of them zero'


def _want(k, written=False):
  """@return the contents of file k, with the later partial write or not"""
  data = pattern(k, 0, _SIZE)
  if written:
    data = data[:_AT] + pattern(k + 1000, _AT, _LEN) + data[_AT + _LEN:]
  return data


def _count(kinds):
  """@return {kind: how often}, as text"""
  kinds = list(kinds)
  return str({k: kinds.count(k) for k in sorted(set(kinds))})


@test('zeros_after_emptied_node', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_zeros_after_emptied_node(ctx):
  """Node 1 comes back empty while node 2, with its copies, is down. Node 0
  has files open whose only page is node 1's and reads them. Then node 2 is
  back: every read by any node must be right, also after a partial write, a
  remount and a restart of all nodes."""
  cl, n, home, down, via = ctx.cl, len(ctx.hosts), 1, 2, 0
  seen, path = {}, {k: ctx.p(f'z{k}') for k in range(90)}

  def hread(h, k, written=False):
    r = ctx.call(via, 'fpread_hex', h=h, off=0, length=_SIZE, timeout=60)
    return _kind(bytes.fromhex(r['ret']), _want(k, written)) \
        if r.get('ok') else str(r.get('err'))[:40]

  def pread(i, k, written=False):
    r = ctx.call(i, 'read_hex', path=path[k], timeout=60)
    return _kind(bytes.fromhex(r['ret']), _want(k, written)) \
        if r.get('ok') else str(r.get('err'))[:40]

  def direct(k):
    out = sh(ctx.hosts[via], f'dd if={path[k]} iflag=direct bs={_SIZE} '
                             f'count=1 status=none | sha256sum')[1].split()
    sums = {hashlib.sha256(_want(k)).hexdigest(): 'right',
            hashlib.sha256(bytes(_SIZE)).hexdigest(): 'zeros'}
    return sums.get(out[0], 'neither') if out else 'no output'

  def note(what, kinds):
    ctx.metrics[what] = seen[what] = _count(kinds)
    ctx.note(f'{what}: {seen[what]}')

  for k, p in path.items():  # node 0 must not have their data
    ctx.ok(down, 'write_file', path=p, size=_SIZE, seed=k, fsync=True)
  hs = {k: ctx.ok(via, 'open', path=p, flags='rw') for k, p in path.items()}
  mine = [k for k, h in hs.items()
          if page_owner(ctx.ok(via, 'fstat', h=h)['ino'], 0, n) == home]
  time.sleep(15)
  for i in (home, down):
    _take_down(ctx, i)
  cl.wipe(ctx.hosts[home])
  cl.start_runtime(ctx.hosts[home])
  ctx.check(cl.runtime_up(ctx.hosts[home]) is True, 'runtime did not start')
  time.sleep(30)
  unread, asked = mine[:5], mine[5:]
  got = {k: hread(hs[k], k) for k in asked}
  note('01_outage_open_files', got.values())
  zeros = [k for k in asked if got[k] != 'right']

  cl.start_runtime(ctx.hosts[down])
  ctx.check(cl.runtime_up(ctx.hosts[down]) is True, 'runtime did not start')
  time.sleep(10)
  ctx.check(all(m is True for m in parallel(
      cl.mount, [ctx.hosts[home], ctx.hosts[down]])), 'mount failed')
  for i in (home, down):
    cl.agents.pop(ctx.hosts[i], None)
  w_old, w_new, w_map, look = zeros[:4], zeros[4:8], zeros[8:12], zeros[12:]
  note('02_back_same_handle', (hread(hs[k], k) for k in look))
  note('03_back_not_read_before', (hread(hs[k], k) for k in unread))
  for i in (home, down):
    note(f'04_back_node{i}', (pread(i, k) for k in look))
  note('05_back_new_open', (pread(via, k) for k in look))
  note('06_back_o_direct', (direct(k) for k in look))
  note('07_after_o_direct_same_handle', (hread(hs[k], k) for k in look))

  # The partial write: through the old handle, and through a new one.
  for k in w_new:
    ctx.ok(via, 'close', h=hs[k])
    hs[k] = ctx.ok(via, 'open', path=path[k], flags='rw')
  for what, ks in (('old', w_old), ('new', w_new), ('mapped', w_map)):
    note(f'08_{what}_handle_before_write', [hread(hs[k], k) for k in ks])
    for k in ks:
      ctx.ok(via, 'mmap_rw' if ks is w_map else 'fpwrite', h=hs[k], off=_AT,
             length=_LEN, seed=k + 1000)
      ctx.ok(via, 'fsync', h=hs[k])
    note(f'09_{what}_written_same_handle',
         [hread(hs[k], k, True) for k in ks])
    note(f'10_{what}_written_node{down}', [pread(down, k, True) for k in ks])

  for k in look:
    sh(ctx.hosts[via], f"python3 -c 'import os; f = os.open(\"{path[k]}\", 0);"
                       f" os.posix_fadvise(f, 0, 0, 4)'")
  note('11_kernel_pages_dropped', (hread(hs[k], k) for k in look))
  for h in hs.values():
    ctx.call(via, 'close', h=h, timeout=60)
  note('12_closed_new_open', (pread(via, k) for k in look))
  cl.agents.pop(ctx.hosts[via], None)
  cl.kill_fuse(ctx.hosts[via])
  ctx.check(cl.mount(ctx.hosts[via]) is True, 'remount failed')
  note('13_remounted', (pread(via, k) for k in look))
  _take_down(ctx, via)
  _bring_back(ctx, via)
  time.sleep(20)
  note('14_node0_restarted', (pread(via, k) for k in look))

  for i in range(n):
    _take_down(ctx, i)
  parallel(cl.start_runtime, ctx.hosts)
  ctx.check(all(parallel(cl.runtime_up, ctx.hosts)), 'a runtime did not start')
  time.sleep(5)
  ctx.check(all(m is True for m in parallel(cl.mount, ctx.hosts)),
            'mount failed')
  cl.agents.clear()
  time.sleep(20)
  for i in range(n):
    note(f'15_all_restarted_node{i}', (pread(i, k) for k in look))
    note(f'16_all_restarted_node{i}_written',
         (pread(i, k, True) for k in w_old + w_new))
    note(f'16_all_restarted_node{i}_mapped',
         (pread(i, k, True) for k in w_map))
    note(f'17_all_restarted_node{i}_other_files',
         (pread(i, k) for k in path if k not in zeros))
  ctx.check(len(zeros) > 12, 'too few files needed node 2: nothing was checked')
  bad = {w: s for w, s in seen.items()
         if w[:2] > '01' and s != str({'right': sum(eval(s).values())})}
  ctx.check(not bad, f'not right after both nodes were back: {bad}')
  bad = {w: s for w, s in seen.items() if 'zero' in s}
  ctx.check(not bad, f'zeros instead of data: {bad}')


_PAGE = 1 << 20
_HOLD = 'test_hold_store_ids'


class _Away:
  """Files whose first page is node `e`'s, and what may be done with them while
  `e` has lost it and node `h`, with the copy, is down. Node `v` does it.
  `e` has only that page: without a file's record or a directory above it,
  nobody could open it then."""

  def __init__(self, ctx):
    self.ctx, self.n, self.want = ctx, len(ctx.hosts), {}
    root = {root_inode_home(self.n), blob_hash(*root_tag(), 'd.0') % self.n}
    self.e = min(set(range(self.n)) - root)
    self.h, self.v = (self.e + 1) % self.n, (self.e + 2) % self.n
    ctx.note(f'emptied: node{self.e}, down: node{self.h}, used: node{self.v}')
    self.late = {}  # contents once a write lands whose fsync failed
    self.seen = {}  # what such a file was found to hold
    for k in range(60):  # in "/", of which node `e` has nothing
      self.dir = f'{ctx.cl.mnt}/away_{ctx.dir.rsplit("/", 1)[-1]}_{k}'
      ctx.ok(self.v, 'mkdir', path=self.dir)
      tag = tag_of_ino(ctx.ok(self.v, 'stat', path=self.dir)['ino'])
      if inode_home(ctx, self.v, self.dir) != self.e and \
          blob_hash(*tag, 'd.0') % self.n != self.e:
        return
    ctx.check(False, 'no directory that node e has nothing of')

  def make(self, i, name, size, seed, page=0, tries=60):
    """Write a new file on node i whose page `page` is node `e`'s.
    @return its path, or None if no such file could be made"""
    for t in range(tries):
      p = f'{self.dir}/{name}_{t}'
      if not self.ctx.call(i, 'write_hex', path=p, data_hex='',
                           timeout=60).get('ok'):
        continue
      if page_owner(self.ctx.ok(i, 'stat', path=p)['ino'], page,
                    self.n) != self.e or \
          inode_home(self.ctx, i, p) == self.e:
        continue
      if size:
        data = pattern(seed, 0, size)
        r = self.ctx.call(i, 'write_hex', path=p, data_hex=data.hex(),
                          timeout=120)
        self.ctx.check(r.get('ok'), f'writing the new file {p}: {r}')
        self.want[p] = data
      return p
    return None

  def write(self, p, off, size, seed):
    """@return None if node `v` wrote and fsynced it, or the error. Bytes that
    were taken but not fsynced may land later."""
    o = self.ctx.call(self.v, 'open', path=p, flags='rw', timeout=120)
    if not o.get('ok'):
      return 'open: ' + str(o.get('err'))
    h = o['ret']
    w = self.ctx.call(self.v, 'fpwrite', h=h, off=off, length=size, seed=seed,
                      timeout=120)
    r = self.ctx.call(self.v, 'fsync', h=h, timeout=120) if w.get('ok') else w
    self.ctx.call(self.v, 'close', h=h, timeout=60)
    old = self.late.get(p, self.want.get(p, b'')).ljust(off, b'\0')
    new = old[:off] + pattern(seed, off, size) + old[off + size:]
    if r.get('ok'):
      self.want[p] = new
      self.late.pop(p, None)
      return None
    if w.get('ok'):
      self.late[p] = new
    return ('fsync: ' if w.get('ok') else '') + str(r.get('err'))

  def read(self, i, p):
    """@return 'right', 'no open', 'error' (of the read), or what is wrong"""
    o = self.ctx.call(i, 'open', path=p, flags='r', timeout=120)
    if not o.get('ok'):
      return 'no open'
    r = self.ctx.call(i, 'fpread_hex', h=o['ret'], off=0, length=4 * _SIZE
                      if len(self.want[p]) <= 4 * _SIZE else 2 * _PAGE,
                      timeout=120)
    self.ctx.call(i, 'close', h=o['ret'], timeout=60)
    if not r.get('ok'):
      return 'error'
    got = bytes.fromhex(r['ret'])
    if p in self.late:
      # Reported as failed: the bytes are there, or they are not and the file
      # may be as long as if they were.
      end = len(self.late[p])
      if got == self.late[p] or (len(got) <= end and
                                 got == self.want[p].ljust(len(got), b'\0')):
        self.seen[p] = got
        return 'right'
    return _kind(got, self.want[p])

  def all_right(self, when, nodes=None):
    """Every node (or those in `nodes`) reads every file right."""
    bad = [(i, p, k) for i in nodes or range(self.n) for p in self.want
           for k in [self.read(i, p)] if k != 'right']
    self.ctx.check(not bad, f'{when}: {bad[:6]}')
    for p in list(self.late):  # from now on it must stay what it is
      self.want[p] = self.seen[p]
      del self.late[p]


def _empty(ctx, a):
  """Nodes `e` and `h` go down, and `e` loses its disk."""
  for i in (a.e, a.h):
    _take_down(ctx, i)
  ctx.cl.wipe(ctx.hosts[a.e])


def _log_count(ctx, i, text):
  """How often the text is in node i's runtime log, which the whole suite run
  appends to."""
  _, out = sh(ctx.hosts[i], f'grep -cF "{text}" '
                            f'{ctx.cl.log_path(ctx.hosts[i], "runtime")}')
  return int(out.strip() or 0)


def _start(ctx, i, wait=0):
  """Start node i's runtime, without a mount."""
  ctx.cl.start_runtime(ctx.hosts[i])
  ctx.check(ctx.cl.runtime_up(ctx.hosts[i]) is True,
            f'the runtime of node {i} did not start')
  time.sleep(wait)


def _mount(ctx, *nodes):
  """Mount the filesystem on `nodes`."""
  for i in nodes:
    ctx.check(ctx.cl.mount(ctx.hosts[i]) is True, f'mount of node {i} failed')
    ctx.cl.agents.pop(ctx.hosts[i], None)


def _restart_all(ctx):
  """Kill all nodes and start them again on their own disks."""
  for i in range(len(ctx.hosts)):
    _take_down(ctx, i)
  parallel(ctx.cl.start_runtime, ctx.hosts)
  ctx.check(all(parallel(ctx.cl.runtime_up, ctx.hosts)),
            'a runtime did not start')
  time.sleep(5)
  _mount(ctx, *range(len(ctx.hosts)))
  time.sleep(20)


def _refused(ctx, what, err):
  """`what` had to fail: the bytes it needs are on a node that is down."""
  ctx.check(err is not None, f'{what} worked without the page it needs')
  ctx.note(f'{what}: {err[:60]}')
  ctx.check(not err.startswith('open'), f'{what}: {err}')
  ctx.check('EHOSTDOWN' in err, f'{what} fails without saying why: {err}')


@test('writes_while_copies_away', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_writes_while_copies_away(ctx):
  """Node e is back with an empty disk, node h with its copies is down. What
  needs a lost page fails; replacing a page, new files, cutting a file to
  nothing and deleting it work. With node h back everything is right without a
  restart, holes too, and stays so after one."""
  a, size = _Away(ctx), _SIZE
  part, whole, stale, cut, empty, zero, gone = (
      a.make(a.h, name, sz, k) for k, (name, sz) in enumerate(
          (('part', size), ('whole', size), ('stale', 2000), ('cut', size),
           ('empty', size), ('zero', size), ('gone', size)), 1))
  tail = a.make(a.h, 'tail', _PAGE, 8, page=1)
  hole = a.make(a.h, 'hole', 0, 0)
  ctx.check(all((part, whole, stale, cut, empty, zero, gone, tail,
                 hole)),
            'no file with a page of node e')
  ctx.ok(a.h, 'truncate', path=hole, size=size)
  a.want[hole] = bytes(size)
  for p in a.want:
    ctx.ok(a.h, 'fsync', h=ctx.ok(a.h, 'open', path=p, flags='rw'))
  a.all_right('before', nodes=(a.e, a.h))  # v must not have their data
  time.sleep(15)
  _empty(ctx, a)
  _start(ctx, a.e, wait=30)

  for p in (part, stale, cut, hole):
    ctx.check(a.read(a.v, p) in ('error', 'right'),
              f'{p} reads as {a.read(a.v, p)} during the outage')
  _refused(ctx, 'a write of a part', a.write(part, _AT, _LEN, 11))
  _refused(ctx, 'a write up to an old size', a.write(stale, 0, 1000, 12))
  _refused(ctx, 'an append inside a page', a.write(part, size, 500, 13))
  r = ctx.call(a.v, 'truncate', path=cut, size=_AT, timeout=120)
  _refused(ctx, 'a cut inside a page', None if r.get('ok') else r.get('err'))
  ctx.check(ctx.ok(a.v, 'stat', path=cut)['size'] == size,
            'a refused truncate changed the size')
  for what, p, off, length in (('a whole page', whole, 0, size),
                               ('an append of a new page', tail, _PAGE, 900)):
    err = a.write(p, off, length, 14)
    ctx.check(err is None, f'{what}: {err}')
  for p in (empty, zero):
    ctx.ok(a.v, 'truncate', path=p, size=0)
    a.want[p] = b''
  err = a.write(empty, 0, 700, 15)
  ctx.check(err is None, f'writing to an emptied file: {err}')
  ctx.ok(a.v, 'unlink', path=gone)
  del a.want[gone]
  new = a.make(a.v, 'new', 0, 0)
  ctx.check(new, 'no new file could be made')
  a.want[new] = b''
  err = a.write(new, 0, 5000, 16)
  ctx.check(err is None, f'writing a new file: {err}')
  for p in (whole, tail, empty, new):
    kind = a.read(a.v, p)
    ctx.check(kind == 'right', f'{p}, written during the outage: {kind}')
  _refused(ctx, 'a partial write next to a hole', a.write(hole, 100, 100, 17))

  _start(ctx, a.h, wait=15)
  _mount(ctx, a.e, a.h)
  a.all_right('node h is back')
  time.sleep(30)  # comparisons with the older copies are done
  a.all_right('a while after node h came back')
  for i in range(a.n):
    ctx.check(not ctx.ok(i, 'exists', path=gone),
              f'node {i} sees a deleted file again')
  # Its pages would show again if one of them had been fetched.
  ctx.ok(a.v, 'truncate', path=zero, size=size)
  a.want[zero] = bytes(size)
  a.all_right('a file cut to nothing during the outage, made longer')
  for k, p in enumerate((part, hole, cut)):
    err = a.write(p, _AT, _LEN, 20 + k)
    ctx.check(err is None, f'a partial write to {p} after the outage: {err}')
  a.all_right('partial writes after the outage')
  _restart_all(ctx)
  a.all_right('all nodes restarted')
  ctx.check(not ctx.ok(a.e, 'exists', path=gone), 'a deleted file is back')


@test('undecided_store', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_undecided_store(ctx):
  """Node e starts with an empty disk and has not asked anyone yet whether it
  had another one (held back by a test hook): no zeros in that time either,
  nor after another restart in that state. Then it asks, and finds out."""
  cl, a = ctx.cl, _Away(ctx)
  files = [a.make(a.h, f'u{k}', _SIZE, k) for k in range(6)]
  ctx.check(all(files), 'no file with a page of node e')
  for p in files:
    ctx.ok(a.h, 'fsync', h=ctx.ok(a.h, 'open', path=p, flags='rw'))
  time.sleep(15)
  _empty(ctx, a)
  hold = f'{cl.local_root}/{_HOLD}'
  sh(ctx.hosts[a.e], f'touch {hold}')
  cl.extra_env['CLIO_TEST_HOLD_STORE_IDS_FILE'] = hold

  def outage(when, secs=0):
    end, seen = time.time() + secs, set()
    while True:
      seen |= {a.read(a.v, p) for p in files}
      if time.time() >= end:
        break
    ctx.note(f'{when}: {sorted(seen)}')
    ctx.check(seen <= {'error', 'right', 'no open'},
              f'{when}: {sorted(seen)}')
    ctx.check('error' in seen, f'{when}: no file needed node h')

  try:
    cl.start_runtime(ctx.hosts[a.e])
    outage('right after the start', secs=40)
    ctx.check(cl.runtime_up(ctx.hosts[a.e]) is True, 'node e did not start')
    _take_down(ctx, a.e)
    _start(ctx, a.e)
    outage('restarted while undecided', secs=20)
    _take_down(ctx, a.e)
  finally:
    cl.extra_env.pop('CLIO_TEST_HOLD_STORE_IDS_FILE', None)
    sh(ctx.hosts[a.e], f'rm -f {hold}')
  lost = 'this node lost its store (container'
  before = _log_count(ctx, a.e, lost)
  _start(ctx, a.e, wait=20)
  end = time.time() + 60  # a slow node needs longer
  while _log_count(ctx, a.e, lost) == before and time.time() < end:
    time.sleep(2)
  found = _log_count(ctx, a.e, lost) - before
  ctx.check(found == 1, f'node e did not find out once: {found}')
  outage('known to be replaced')
  _start(ctx, a.h, wait=15)
  _mount(ctx, a.e, a.h)
  a.all_right('node h is back')


@test('holes_of_whole_stores', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_holes_of_whole_stores(ctx):
  """Nobody lost a disk: holes are zeros and partial writes work while the
  node with the copies is down, on a new volume and after a restart."""
  a = _Away(ctx)
  ctx.note(f'node e found that it is new: {_log_count(ctx, a.e, "it is new")} '
           'time(s) in this suite run')

  def round_of(when, k):
    p = a.make(a.v, f'h{k}', 0, 0)
    ctx.check(p, 'no file with a page of node e')
    ctx.ok(a.v, 'truncate', path=p, size=_SIZE)
    a.want[p] = bytes(_SIZE)
    kind = a.read(a.v, p)
    ctx.check(kind == 'right', f'{when}: a hole reads as {kind}')
    err = a.write(p, _AT, _LEN, 30 + k)
    ctx.check(err is None, f'{when}: a partial write: {err}')
    ctx.check(a.read(a.v, p) == 'right', f'{when}: wrong after the write')

  round_of('all nodes up', 0)
  _take_down(ctx, a.h)
  time.sleep(30)
  round_of('new volume, node h down', 1)
  _take_down(ctx, a.e)
  _bring_back(ctx, a.e)
  time.sleep(15)
  round_of('node e restarted, node h down', 2)
  _bring_back(ctx, a.h)
  time.sleep(15)
  a.all_right('all nodes back')


def _old_disk_back(ctx, held=0):
  """Node e ran with a new disk for a while and gets its old one back while
  node h is down: what was made in between must not read as zeros.
  @param held for how many seconds node e then gets no answers about its store
  (a test hook); they come after that"""
  cl, a = ctx.cl, _Away(ctx)
  h = ctx.hosts[a.e]
  ctx.check(a.make(a.h, 'before', _SIZE, 1), 'no file with a page of node e')
  _restart_all(ctx)
  a.all_right('before')
  _take_down(ctx, a.e)
  data, old = f'{cl.local_root}/data', f'{cl.local_root}/data_old'
  rc, out = sh(h, f'rm -rf {old} && mv {data} {old}', timeout=60)
  ctx.check(rc == 0, f'could not set the old disk aside: {out}')
  cl.wipe(h)
  _start(ctx, a.e, wait=20)
  _mount(ctx, a.e)
  files = [a.make(a.h, f'between{k}', _SIZE, 10 + k) for k in range(6)]
  ctx.check(all(files), 'no file with a page of node e')
  for p in files:
    ctx.ok(a.h, 'fsync', h=ctx.ok(a.h, 'open', path=p, flags='rw'))
  time.sleep(15)
  for i in (a.e, a.h):
    _take_down(ctx, i)
  rc, out = sh(h, f'rm -rf {data} && mv {old} {data}', timeout=60)
  ctx.check(rc == 0, f'could not put the old disk back: {out}')
  hold = f'{cl.local_root}/{_HOLD}'
  seen = set()
  try:
    if held:
      sh(h, f'touch {hold}')
      cl.extra_env['CLIO_TEST_HOLD_STORE_IDS_FILE'] = hold
    cl.start_runtime(h)
    for secs in ([held] if held else []) + [40]:
      end = time.time() + secs
      while time.time() < end:
        seen |= {a.read(a.v, p) for p in files}
      sh(h, f'rm -f {hold}')
  finally:
    cl.extra_env.pop('CLIO_TEST_HOLD_STORE_IDS_FILE', None)
    sh(h, f'rm -f {hold}')
  ctx.note(f'with the old disk: {sorted(seen)}')
  ctx.check(seen <= {'error', 'right', 'no open'},
            f'with the old disk: {sorted(seen)}')
  ctx.check('error' in seen, 'no file needed node h')
  _start(ctx, a.h, wait=15)
  _mount(ctx, a.e, a.h)
  a.all_right('node h is back')


@test('old_disk_put_back', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_old_disk_put_back(ctx):
  """An old disk is put back: no zeros, from the first moment on."""
  _old_disk_back(ctx)


@test('old_disk_late_answers', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_old_disk_late_answers(ctx):
  """The same, but the other nodes take long to say that it is an old one."""
  _old_disk_back(ctx, held=40)


@test('cut_to_nothing_before_fetch', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_cut_to_nothing_before_fetch(ctx):
  """Node e is back with an empty disk. Files whose page it has not fetched
  yet are cut to nothing. After its next restart they are made longer: zeros,
  not what the copy had."""
  if ctx.cl.fs_backend == 'shm_hash':
    raise TestUnsupported('node h goes on reading its cached pages (#1787)')
  a = _Away(ctx)
  files = [a.make(a.h, f'c{k}', _SIZE, k) for k in range(8)]
  ctx.check(all(files), 'no file with a page of node e')
  time.sleep(15)
  _take_down(ctx, a.e)
  ctx.cl.wipe(ctx.hosts[a.e])
  _start(ctx, a.e, wait=20)
  _mount(ctx, a.e)
  for p in files:
    ctx.ok(a.v, 'truncate', path=p, size=0)
  _take_down(ctx, a.e)
  _bring_back(ctx, a.e)
  time.sleep(15)
  for p in files:
    ctx.ok(a.v, 'truncate', path=p, size=_SIZE)
    a.want[p] = bytes(_SIZE)
  a.all_right('longer again')
  _restart_all(ctx)
  a.all_right('all nodes restarted')


# How a program ends a write: what it does after it, and how long it waits
# before (the landing has failed by then, or it has not been tried yet).
_ENDINGS = (('fsync at once', 0, 'fsync'), ('fsync later', 10, 'fsync'),
            ('close at once', 0, 'close'), ('close later', 10, 'close'))
# With this set to a file name, the landing of a write waits while the file
# exists: the program is done before it is refused.
_HOLD_LAND = 'CLIO_SUITE_PASS_CLIO_TEST_HOLD_SHM_LAND_FILE'


@test('failed_writes_are_reported', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_failed_writes_are_reported(ctx):
  """Node e has lost its disk, node h with the copies is down: writes to pages
  of node e can be refused after write() returned. The program must learn of it
  from its fsync, or from close if it does no fsync. If neither fails, the
  bytes must be there, then and after a restart."""
  a, jobs = _Away(ctx), []
  hold = os.environ.get(_HOLD_LAND)
  endings = _ENDINGS + ((('close before the landing', 0, 'close'),)
                        if hold else ())
  for k, (what, wait, end) in enumerate(endings):
    for new in (False, True):
      p = a.make(a.h, f'r{k}{int(new)}', 0 if new else _SIZE, k)
      ctx.check(p, 'no file with a page of node e')
      if new:
        a.want[p] = b''
      ctx.ok(a.h, 'fsync', h=ctx.ok(a.h, 'open', path=p, flags='rw'))
      jobs.append((f'{what}, {"empty" if new else "old"} file', wait, end, p))
  time.sleep(15)
  _empty(ctx, a)
  _start(ctx, a.e, wait=30)
  silent = []
  for k, (what, wait, end, p) in enumerate(jobs):
    h = ctx.ok(a.v, 'open', path=p, flags='rw')
    before = 'before the landing' in what
    if before:
      sh(ctx.hosts[a.v], f'touch {hold}')
    w = ctx.call(a.v, 'fpwrite', h=h, off=0, length=_SIZE, seed=50 + k,
                 timeout=120)
    time.sleep(wait)
    args = {} if end == 'fsync' else {'plain': True}
    r = ctx.call(a.v, end, h=h, timeout=20 if before else 120, **args)
    if before:
      sh(ctx.hosts[a.v], f'rm -f {hold}')
      time.sleep(5)
    if end == 'fsync':
      ctx.call(a.v, 'close', h=h, timeout=60)
    data = pattern(50 + k, 0, _SIZE)
    if w.get('ok') and r.get('ok'):
      silent.append((what, p))
      a.want[p] = data
    else:
      a.late[p] = data
    ctx.note(f'{what}: {"no error" if r.get("ok") else str(r.get("err"))[:60]}')
  time.sleep(15)
  lost = [(what, a.read(a.v, p)) for what, p in silent
          if a.read(a.v, p) != 'right']
  ctx.note(f'no error, but not there during the outage: {lost}')
  _start(ctx, a.h, wait=15)
  _mount(ctx, a.e, a.h)
  time.sleep(15)
  gone = [(what, a.read(a.v, p)) for what, p in silent
          if a.read(a.v, p) != 'right']
  ctx.check(not gone, f'lost without an error: {gone}')
  a.all_right('node h is back')
  _restart_all(ctx)
  a.all_right('all nodes restarted')


@test('unsynced_tail_is_reported', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200)
def t_unsynced_tail_is_reported(ctx):
  """Node v has written a tail behind a file's end, without an fsync, when node
  e, which has the page, loses its disk and node h goes down. Then the head is
  overwritten. The tail's writer must learn from its fsync that the tail is
  gone, or it must be there. Node e returns before the others notice that it
  was away (quick), or after."""
  half, a, jobs = _SIZE // 2, _Away(ctx), []
  for k in range(4):
    p = a.make(a.h, f't{k}', half, k)
    ctx.check(p, 'no file with a page of node e')
    ctx.ok(a.h, 'fsync', h=ctx.ok(a.h, 'open', path=p, flags='rw'))
    jobs.append((k, p))
  time.sleep(15)
  for quick in (True, False):
    mine = jobs[:2] if quick else jobs[2:]
    tails = []
    for k, p in mine:
      h = ctx.ok(a.v, 'open', path=p, flags='rw')
      ctx.ok(a.v, 'fpwrite', h=h, off=half, length=half, seed=20 + k)
      tails.append(h)
    _empty(ctx, a)
    time.sleep(0 if quick else 40)
    _start(ctx, a.e, wait=0 if quick else 30)
    for (k, p), h in zip(mine, tails):
      head = a.write(p, 0, half, 40 + k)
      r = ctx.call(a.v, 'fsync', h=h, timeout=120)
      ctx.call(a.v, 'close', h=h, timeout=60)
      o = ctx.call(a.v, 'open', path=p, flags='r', timeout=120)
      got = ctx.call(a.v, 'fpread_hex', h=o['ret'], off=0, length=2 * _SIZE,
                     timeout=120) if o.get('ok') else o
      there = got.get('ok') and bytes.fromhex(got['ret'])[half:] == \
          pattern(20 + k, half, half)
      ctx.note(f'{"quick" if quick else "slow"}: head: {head or "ok"}, fsync '
               f'of the tail: {"ok" if r.get("ok") else str(r["err"])[:40]}, '
               f'tail {"there" if there else "gone"}')
      ctx.check(there or not r.get('ok'), f'{p}: the tail is gone, and its '
                f"writer's fsync returned no error")
    _start(ctx, a.h, wait=15)
    _mount(ctx, a.e, a.h)
    time.sleep(15)
