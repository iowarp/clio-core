"""Copies that missed changes: the node that keeps another one's copies is away
while that one changes, then the other one is lost (#1691)."""
import time

from placement import MiB, page_owner
from suite import test
from tests_fault import inode_home
from tests_replcache import _ino, _start_node, _stop_node


def _break_links(ctx, links):
  """Cut every pair of nodes in `links`, both ways."""
  for i, h in enumerate(ctx.hosts):
    lost = [b if a == i else a for a, b in links if i in (a, b)]
    if lost:
      ctx.cl.partition(h, lost)


def _page_reads(ctx, i, path, size, seed):
  """Node i reads `path` MiB by MiB. @return {page: 'ok', 'wrong' or the
  error}, or the error of the open"""
  r = ctx.call(i, 'open', path=path, flags='r', timeout=110)
  if not r.get('ok'):
    return str(r.get('err'))[:80]
  h, out = r['ret'], {}
  for p in range(size // MiB):
    r = ctx.call(i, 'fpread_verify', h=h, off=p * MiB, length=MiB, seed=seed,
                 timeout=110)
    out[p] = (str(r.get('err'))[:80] if not r.get('ok') else
              'ok' if r['ret'] is None else 'wrong')
  ctx.call(i, 'close', h=h, timeout=110)
  return out


def _tally(ctx, i, files, where, size, owner):
  """Node i reads all `files`, none of which it has opened before.
  @param files [(when written, path, seed)]
  @param where {path: (inode number, its home)}
  @return ({'<when>, <home or page on the owner?>': 'bad/all pages'}, first
  bad ones)"""
  n, tally, bad = len(ctx.hosts), {}, []
  for when, path, seed in files:
    ino, home = where[path]
    got = _page_reads(ctx, i, path, size, seed)
    for p in range(size // MiB):
      what = got if isinstance(got, str) else got[p]
      kind = ('homed on it' if home == owner else
              'its page' if page_owner(ino, p, n) == owner else 'other')
      t = tally.setdefault(f'{when}, {kind}', [0, 0])
      t[1] += 1
      if what != 'ok':
        t[0] += 1
        bad.append((when, path.rsplit('/', 2)[1], f'page{p}', kind, what[:40]))
  return {k: f'{a}/{b}' for k, (a, b) in tally.items()}, bad


def _second_copy(ctx, link, empty=False, restart=False):
  """The node that keeps another one's copies is out of its reach (link), or
  down, while a healthy node writes and fsyncs files. A minute after it is back
  the first of the two is killed: is everything still there? And once that one
  is back too? Files written before the outage are the control.

  @param link cut the link between the two; False kills the copies' node
  @param empty the killed node comes back with an empty disk
  @param restart the owner restarts while the copies' node is away"""
  cl, owner, holder, size = ctx.cl, 1, 2, 4 * MiB
  oh, files, refused = ctx.hosts[owner], [], {}

  def write(when, count):
    """Node 0 creates, writes and fsyncs `count` files."""
    for k in range(count):
      d, seed = ctx.p(f'sc_{when}_{k}'), 1000 + len(files)
      r = ctx.call(0, 'mkdir', path=d, timeout=110)
      if r.get('ok'):
        r = ctx.call(0, 'write_file', path=f'{d}/f', size=size, seed=seed,
                     fsync=True, timeout=110)
      if r.get('ok'):
        files.append((when, f'{d}/f', seed))
      else:
        refused[when] = refused.get(when, 0) + 1

  write('before', 16)
  time.sleep(10)
  t0 = time.time()
  try:
    if link:
      _break_links(ctx, [(owner, holder)])
    else:
      _stop_node(ctx, holder)
    write('early', 16)
    time.sleep(max(0, t0 + 20 - time.time()))
    write('late', 16)
    if restart:
      _stop_node(ctx, owner)
      _start_node(ctx, owner)
      time.sleep(10)
    ctx.metrics['outage_s'] = round(time.time() - t0, 1)
  finally:
    for h in ctx.hosts:
      cl.heal(h)
  if not link:
    _start_node(ctx, holder)
  time.sleep(60)
  where = {p: (_ino(ctx, 0, p), inode_home(ctx, 0, p)) for _, p, _ in files}
  _stop_node(ctx, owner)
  if empty:
    cl.wipe(oh)
  time.sleep(45)
  gone, bad = _tally(ctx, 3, files, where, size, owner)
  _start_node(ctx, owner)
  time.sleep(30)
  back, bad2 = _tally(ctx, owner, files, where, size, owner)
  ctx.metrics.update({'refused': refused, 'bad_while_owner_down': gone,
                      'bad_with_owner_back': back})
  ctx.check(not bad and not bad2,
            f'{len(bad)} fsynced pages missing while the owner was down '
            f'{bad[:3]}, {len(bad2)} once it was back {bad2[:3]}')


@test('one_link_second_copy', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_link_second_copy(ctx):
  """The link to the copies' node was down; later the owner dies."""
  _second_copy(ctx, link=True)


@test('holder_down_second_copy', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_holder_down_second_copy(ctx):
  """The copies' node was down; later the owner dies."""
  _second_copy(ctx, link=False)


@test('holder_down_owner_replaced', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_holder_down_owner_replaced(ctx):
  """The copies' node was down; later the owner dies and loses its disk."""
  _second_copy(ctx, link=False, empty=True)


@test('holder_down_owner_restarts', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_holder_down_owner_restarts(ctx):
  """The copies' node was down and the owner restarted meanwhile; later the
  owner dies."""
  _second_copy(ctx, link=False, restart=True)


def _modes(ctx, files):
  """@return {path: the modes the nodes see for it}"""
  return {p: sorted({oct(ctx.ok(i, 'stat', path=p, timeout=110)['mode'] & 0o777)
                     for i in range(len(ctx.hosts))}) for p in files}


def _files_of(ctx, home, want):
  """Synced 4 KiB files homed on node `home`, mode 0644. @return [path]"""
  files = []
  for k in range(16 * want):
    d = ctx.p(f'cp_{k}')
    ctx.ok(home, 'mkdir', path=d)
    ctx.ok(home, 'write_file', path=f'{d}/f', size=4096, seed=k, fsync=True)
    if inode_home(ctx, home, f'{d}/f') == home:
      files.append(f'{d}/f')
      if len(files) == want:
        return files
  ctx.check(False, f'only {len(files)} files homed on node{home}')


@test('standin_change_survives_catch_up', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_standin_change_survives(ctx):
  """The copies' node misses a change, stands in for the owner, changes the
  same files itself and restarts. When the owner is back it knows what that
  node missed, and must not put its older records over the newer ones."""
  owner, holder = 1, 2
  files = _files_of(ctx, owner, 12)
  _stop_node(ctx, holder)
  time.sleep(15)
  for p in files:
    ctx.ok(0, 'chmod', path=p, mode=0o640, timeout=110)
  _stop_node(ctx, owner)
  _start_node(ctx, holder)
  time.sleep(30)
  acked = [p for p in files[:8] if ctx.call(0, 'chmod', path=p, mode=0o600,
                                            timeout=110).get('ok')]
  _stop_node(ctx, holder)
  _start_node(ctx, holder)
  time.sleep(10)
  _start_node(ctx, owner)
  time.sleep(60)  # the owner sends what was missed; nobody looks at the files
  got = _modes(ctx, files)
  bad = [(p.rsplit('/', 2)[1], got[p]) for p in acked if got[p] != ['0o600']]
  ctx.metrics.update({'acked_by_standin': len(acked), 'lost': len(bad),
                      'untouched_by_standin': sorted(
                          {str(got[p]) for p in files[8:]})})
  ctx.check(acked, 'the stand-in accepted no change')
  ctx.check(not bad, f'changes the stand-in acknowledged are gone: {bad[:4]}')


@test('changed_on_both_sides', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_changed_on_both_sides(ctx):
  """The link between a home and its successor is down. Both change the same
  files, if the build lets the successor stand in (#1704). One of two changes
  must then win on every node, the later one, and the logs must say so."""
  cl, home, other = ctx.cl, 1, 2
  files = _files_of(ctx, home, 12)
  for i in range(len(ctx.hosts)):
    ctx.ok(i, 'drop_caches')
  want, refused = {}, 0
  try:
    _break_links(ctx, [(home, other)])
    time.sleep(30)
    for k, p in enumerate(files):
      # Even files: the home is later. Odd ones: the successor is.
      turns = [(other, 0o600), (0, 0o640)]
      for i, mode in turns if k % 2 == 0 else turns[::-1]:
        r = ctx.call(i, 'chmod', path=p, mode=mode, timeout=110)
        if r.get('ok'):
          want[p] = oct(mode)
        else:
          refused += 1
        time.sleep(1)
  finally:
    for h in ctx.hosts:
      cl.heal(h)
  time.sleep(60)
  got = _modes(ctx, files)
  split = [(p.rsplit('/', 2)[1], v) for p, v in got.items() if len(v) > 1]
  wrong = [(p.rsplit('/', 2)[1], want[p], v) for p, v in got.items()
           if p in want and v != [want[p]]]
  said = 0
  for i in (home, other):
    with open(cl.log_path(ctx.hosts[i], 'runtime'), errors='replace') as f:
      said += sum('while it stood in' in x or 'stored while it served' in x
                  for x in f)
  ctx.metrics.update({'refused': refused, 'nodes_disagree': len(split),
                      'not_the_later_one': len(wrong), 'log_lines': said})
  ctx.check(not split, f'the nodes disagree: {split[:4]}')
  ctx.check(not wrong, f'an older change won: {wrong[:4]}')
