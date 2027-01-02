"""Copies that missed changes: the node that keeps another one's copies is away
while that one changes, then the other one is lost (#1691)."""
import shlex
import time

from cluster import sh
from placement import MiB, page_owner
from suite import test
from tests_fault import _refuse_start, inode_home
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
  ctx.note(f'copy lists before the owner dies: {cl.copy_lists(ctx.hosts[0])}')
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
  node missed, and must not put its older records over the newer ones. Since
  #1691 that node refuses such changes, as it knows that its copies are old, and
  may have no mount before the owner is back. Then nobody may see the files as
  they were before the change it missed."""
  owner, holder = 1, 2
  files = _files_of(ctx, owner, 12)
  _stop_node(ctx, holder)
  time.sleep(15)
  for p in files:
    ctx.ok(0, 'chmod', path=p, mode=0o640, timeout=110)
  _stop_node(ctx, owner)
  _refuse_start(ctx, holder, timeout=60)
  time.sleep(30)
  acked = [p for p in files[:8] if ctx.call(0, 'chmod', path=p, mode=0o600,
                                            timeout=110).get('ok')]
  _stop_node(ctx, holder)
  up = _refuse_start(ctx, holder, timeout=60)
  time.sleep(10)
  _start_node(ctx, owner)
  if not up:
    ctx.check(ctx.cl.mount(ctx.hosts[holder], timeout=300) is True,
              f'node{holder}: no mount with every node up')
    ctx.cl.agents.pop(ctx.hosts[holder], None)
  time.sleep(60)  # the owner sends what was missed; nobody looks at the files
  got = _modes(ctx, files)
  bad = [(p.rsplit('/', 2)[1], got[p]) for p in acked if got[p] != ['0o600']]
  ctx.metrics.update({'acked_by_standin': len(acked), 'lost': len(bad),
                      'untouched_by_standin': sorted(
                          {str(got[p]) for p in files[8:]})})
  ctx.check(not bad, f'changes the stand-in acknowledged are gone: {bad[:4]}')
  old = [(p.rsplit('/', 2)[1], got[p]) for p in files
         if p not in acked and '0o644' in got[p]]
  ctx.check(not old, f'the change before the stand-in is gone: {old[:4]}')


@test('changed_on_both_sides', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_changed_on_both_sides(ctx):
  """The link between a home and its successor is down. Both change the same
  files, if the build lets the successor stand in (#1704). The change of the
  one that stood in must then win on every node, whatever the clocks say, and
  the log must name each file where a change of the home was lost."""
  cl, home, other = ctx.cl, 1, 2
  files = _files_of(ctx, home, 12)
  for i in range(len(ctx.hosts)):
    ctx.ok(i, 'drop_caches')
  want, refused, both = {}, 0, 0
  try:
    _break_links(ctx, [(home, other)])
    time.sleep(30)
    for k, p in enumerate(files):
      # Even files: the home changes it last. Odd ones: the successor.
      turns = [(other, 0o600), (0, 0o640)]
      done = {}
      for i, mode in turns if k % 2 == 0 else turns[::-1]:
        if ctx.call(i, 'chmod', path=p, mode=mode, timeout=110).get('ok'):
          done[i] = oct(mode)
        else:
          refused += 1
        time.sleep(1)
      if done:
        want[p] = done.get(other) or done[0]
      both += len(done) == 2
  finally:
    for h in ctx.hosts:
      cl.heal(h)
  time.sleep(60)
  got = _modes(ctx, files)
  split = [(p.rsplit('/', 2)[1], v) for p, v in got.items() if len(v) > 1]
  wrong = [(p.rsplit('/', 2)[1], want[p], v) for p, v in got.items()
           if p in want and v != [want[p]]]
  said = 0
  for h in ctx.hosts:
    # On the node that writes it: over NFS its last lines show up late here.
    _, n = sh(h, "grep -ac 'was changed here as well.*is kept under' "
              f"{cl.log_path(h, 'runtime')}")
    said += int(n) if n.strip().isdigit() else 0
  ctx.metrics.update({'refused': refused, 'changed_on_both': both,
                      'nodes_disagree': len(split), 'wrong': len(wrong),
                      'log_lines': said})
  ctx.check(not split, f'the nodes disagree: {split[:4]}')
  ctx.check(not wrong, f'the wrong change won: {wrong[:4]}')
  ctx.check(said >= both, f'{both} files were changed on both sides, but only '
            f'{said} log lines say so')


@test('names_survive_home_loss', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1500, needs_replication=True)
def t_names_survive_home_loss(ctx):
  """The home of directories dies right after files in them were created and
  fsynced, and loses its disk: are the names there, on the stand-in and once
  the home is back, empty?"""
  home, dirs, names = 1, 24, 8
  for d in range(dirs):
    ctx.ok(home, 'mkdir', path=ctx.p(f'nm_{d}'))
  made = []
  for k in range(names):
    for d in range(dirs):
      p = ctx.p(f'nm_{d}/f{k}')
      ctx.ok(0, 'write_file', path=p, size=4096, seed=len(made), fsync=True)
      made.append(p)
  t0 = time.time()
  ctx.cl.kill_runtime(ctx.hosts[home])
  ctx.metrics['killed_ms_after_fsync'] = round((time.time() - t0) * 1000)
  _stop_node(ctx, home)
  ctx.cl.wipe(ctx.hosts[home])
  time.sleep(45)

  def missing(i):
    """@return the files node i can't read whole"""
    out = []
    for k, p in enumerate(made):
      r = ctx.call(i, 'verify_file', path=p, size=4096, seed=k, timeout=110)
      if not r.get('ok') or not (r.get('ret') or {}).get('ok', True):
        out.append((p.rsplit('/', 2)[1:], str(r.get('err') or r.get('ret'))))
    return out

  gone = missing(3)
  _start_node(ctx, home)
  time.sleep(30)
  back = missing(home)
  homed = sum(inode_home(ctx, 0, p) == home for p in made)
  ctx.metrics.update({'files': len(made), 'homed_there': homed,
                      'missing_with_standin': len(gone),
                      'missing_home_replaced': len(back)})
  ctx.check(not gone and not back, f'with the stand-in: {gone[:3]}; with the '
            f'replaced home: {back[:3]}')


@test('catch_up_cost', 'copycost', min_nodes=4, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_catch_up_cost(ctx):
  """Diagnostic: what the list of missed changes costs. A node is away while
  the others write 1 MiB pages and create small files, then returns: size of
  the lists on disk, and the time until everything is re-copied."""
  holder, mib, small = 2, 4096, 6000
  n = len(ctx.hosts)
  _stop_node(ctx, holder)
  time.sleep(15)
  t0 = time.time()
  for k in range(mib // 256):
    ctx.ok(0, 'write_file', path=ctx.p(f'big_{k}'), size=256 * MiB, seed=k,
           fsync=True, timeout=600)
  t1 = time.time()
  ctx.ok(0, 'mkdir', path=ctx.p('small'))
  for k in range(small // 1000):
    ctx.ok(0, 'create_many', dirpath=ctx.p('small'), prefix=f'{k}_',
           count=1000, size=4096, timeout=900)
  t2 = time.time()
  size = 0
  for i in range(n):
    if i != holder:
      r = ctx.ok(i, 'sh', cmd=f'cat {ctx.cl.local_root}/data/*.missed | wc -c')
      size += int(r['out'].split()[0])
  _start_node(ctx, holder)
  t3 = time.time()

  def left():
    """@return bytes the lists still have"""
    total = 0
    for i in range(n):
      if i != holder:
        r = ctx.ok(i, 'sh',
                   cmd=f'cat {ctx.cl.local_root}/data/*.missed | wc -c')
        total += int(r['out'].split()[0])
    return total

  while left() and time.time() - t3 < 1800:
    time.sleep(1)
  ctx.metrics.update({'pages_mib': mib, 'small_files': small,
                      'write_ms': round((t1 - t0) * 1000),
                      'create_ms': round((t2 - t1) * 1000),
                      'list_bytes': size,
                      'recopy_ms': round((time.time() - t3) * 1000),
                      'list_bytes_after': left()})


# Replays a disk tier's allocation log (bdev_alloc_log.h: 40-byte records of
# type, group, block type, owner, offset, size, row) and prints the bytes in
# use and, of those, the bytes freed but still held.
_LIVE_BYTES = """
import glob, struct, sys
live, held = {}, set()
for name in glob.glob(sys.argv[1] + '/*.alloc_log'):
  data = open(name, 'rb').read()
  for at in range(0, len(data) - 39, 40):
    kind, group, _, _, off, size, _ = struct.unpack_from('<4I3Q', data, at)
    key = (name, group, off)
    if kind == 1:
      live[key] = size
      held.discard(key)
    elif kind == 2:
      live.pop(key, None)
      held.discard(key)
    elif kind == 5:
      held.add(key)
print(sum(live.values()), sum(live.get(k, 0) for k in held))
"""


@test('space_of_deleted_small_files', 'copycost', min_nodes=4,
      redeploy_after=True, timeout=1500, needs_replication=True)
def t_space_of_deleted(ctx):
  """Diagnostic: disk space left per deleted 4 KiB file, all nodes up."""
  count = 4000

  def used():
    """@return (bytes in use, of those freed but held) on all nodes' disks"""
    total = [0, 0]
    for h in ctx.cl.hosts:
      rc, out = sh(h, f'python3 -c {shlex.quote(_LIVE_BYTES)} '
                      f'{ctx.cl.local_root}/data')
      ctx.check(rc == 0, f'no allocation log on {h}: {out}')
      total = [a + int(b) for a, b in zip(total, out.split()[-2:])]
    return total

  base = ctx.p('del')
  ctx.ok(0, 'mkdir', path=base)
  time.sleep(20)
  before = used()[0]
  there, left = [], []
  for _ in range(3):
    ctx.ok(0, 'create_many', dirpath=base, prefix='f', count=count, size=4096,
           timeout=900)
    # `sync FILE...` is an fsync of each file
    ctx.ok(0, 'sh', cmd=f"find {base} -name 'f*' | xargs -n 500 sync",
           timeout=900)
    time.sleep(20)
    there.append(used()[0])
    ctx.ok(0, 'unlink_many', dirpath=base, prefix='f', count=count,
           timeout=900)
    time.sleep(40)
    left.append(used())
  per_file = (there[0] - before) / count
  ctx.metrics.update({
      'bytes_per_file_while_there': round(per_file),
      'bytes_left_per_deleted_file':
          round((left[-1][0] - left[-1][1] - before) / 3 / count),
      'in_use_after_each_round_mib': [round(x[0] / MiB, 1) for x in left],
      'of_that_held_mib': [round(x[1] / MiB, 1) for x in left]})
  ctx.check(per_file >= 4096, 'the files never reached the disk tiers, so '
                              'this run says nothing')
