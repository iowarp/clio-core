"""Failure / restart tests: persistence and behaviour under node loss.

What a persistent, reliable deployment must guarantee (and what is checked):
  * Everything acknowledged by fsync()/close() before a graceful stop or a
    crash (SIGKILL of every daemon) is back, byte-exact, with its metadata
    (names, sizes, modes, links, xattrs) after a stop and `clio_run start`.
  * Losing one node never hangs the survivors: every operation on a
    survivor returns (success or an error) inside a bounded time.
  * A node that comes back rejoins and its data is readable cluster-wide.
  * A crashed FUSE client does not take the daemon down and can remount.
Each test leaves the cluster redeployed from scratch (redeploy_after).
"""

import os
import random
import re
import threading
import time

from cluster import parallel, sh
from placement import page_owner
from suite import TestUnsupported, test
from tests_dist import _tags_match, check_records, runs_to_set

MiB = 1 << 20
OP_DEADLINE = 60  # seconds any single op may take while a node is down


def fs_dir_owner(path, n):
  """Container (= node index) owning directory `path` (mount-relative) among
  n nodes; mirrors FsPathHash / FsDirContainer in fs_shard.h."""
  m = (1 << 64) - 1
  h = 0xCBF29CE484222325
  for c in path.encode():
    h = ((h ^ c) * 0x100000001B3) & m
  h = (h + 0x9E3779B97F4A7C15) & m
  h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & m
  h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & m
  h ^= h >> 31
  return ((h ^ (h >> 32)) & 0xffffffff) % n


def victim_off_path(ctx, root):
  """Highest node index owning none of root's ancestor directories, so the
  loss hits a shard of the dataset instead of the path every entry is under
  (that case is the known no-metadata-replica limit, not what is measured).
  Falls back to the last node."""
  n = len(ctx.hosts)
  rel = root[len(ctx.cl.mnt):]
  parts = [p for p in rel.split('/') if p]
  dirs = ['/'] + ['/' + '/'.join(parts[:k]) for k in range(1, len(parts) + 1)]
  owners = {fs_dir_owner(d, n) for d in dirs}
  for i in range(n - 1, 0, -1):
    if i not in owners:
      return i
  return n - 1


def build_dataset(ctx, tag, per_node=12):
  """Populate a mixed tree from every node; return the expected manifest.

  The manifest maps relpath -> (kind, size, perm, seed/target[, xattrs])
  (xattrs: name -> hex value, checked by audit) and is what
  every node must see after the fault + recovery.
  """
  n = len(ctx.hosts)
  root = ctx.p(tag)
  ctx.ok(0, 'mkdir', path=root)
  exp = {}

  def fill(i):
    rng = random.Random(hash((tag, i)) & 0xffffffff)
    d = f'{root}/node{i}'
    ctx.ok(i, 'makedirs', path=f'{d}/sub/deeper')
    local = {f'node{i}': ('d',), f'node{i}/sub': ('d',),
             f'node{i}/sub/deeper': ('d',)}
    for k in range(per_node):
      size = rng.choice([0, 1, 4095, 65536, MiB, 3 * MiB + 11, 9 * MiB])
      rel = f'node{i}/' + rng.choice(['', 'sub/', 'sub/deeper/']) + f'f{k}'
      seed = i * 10000 + k
      h = ctx.ok(i, 'open', path=f'{root}/{rel}', flags='wct', timeout=120)
      if size:
        ctx.ok(i, 'fpwrite', h=h, off=0, length=size, seed=seed, timeout=300)
      ctx.ok(i, 'fsync', h=h, timeout=120)
      ctx.ok(i, 'close', h=h)
      mode = rng.choice([0o644, 0o600, 0o755])
      ctx.ok(i, 'chmod', path=f'{root}/{rel}', mode=mode)
      local[rel] = ('f', size, mode, seed)
    ctx.ok(i, 'symlink', target='f0', path=f'{d}/link_to_f0')
    local[f'node{i}/link_to_f0'] = ('l', 'f0')
    xv = f'{tag}{i}'.encode().hex()
    ctx.ok(i, 'setxattr', path=f'{d}/sub', name='user.tag', value_hex=xv)
    local[f'node{i}/sub'] = ('d', {'user.tag': xv})
    # A file's xattr too (the manifest's optional last field: name -> hex).
    frel = next((k for k in sorted(local) if local[k][0] == 'f'), None)
    if frel is not None:
      fv = f'file-{tag}{i}'.encode().hex()
      ctx.ok(i, 'setxattr', path=f'{root}/{frel}', name='user.kind',
             value_hex=fv)
      local[frel] = local[frel] + ({'user.kind': fv},)
    return local
  for local in ctx.each(fill):
    exp.update(local)
  # Rename a file across node dirs so metadata of one node references
  # another node's data (exercises the cross-node rename path + recovery).
  cands = [k for k in sorted(exp) if k.startswith('node0/') and
           exp[k][0] == 'f']
  if n > 1 and cands:
    src = cands[0]
    dst = f'node{n - 1}/moved_from_node0'
    ctx.ok(n - 1, 'rename', src=f'{root}/{src}', dst=f'{root}/{dst}')
    exp[dst] = exp.pop(src)
  return root, exp


def audit(ctx, i, root, exp, deadline=OP_DEADLINE, subset=None):
  """Check node i sees exp under root.  Returns (bad list, hang count)."""
  bad = []
  hangs = 0
  keys = subset if subset is not None else sorted(exp)
  for rel in keys:
    e = exp[rel]
    p = f'{root}/{rel}'
    try:
      if e[0] == 'f':
        r = ctx.a(i).call('verify_file', timeout=deadline, path=p,
                          size=e[1], seed=e[3])
        if r.get('hang'):
          hangs += 1
          bad.append((rel, 'HANG'))
          if hangs >= 3:
            break
          continue
        if not r['ok']:
          bad.append((rel, r['err']))
        elif not r['ret']['ok']:
          bad.append((rel, r['ret']))
        else:
          s = ctx.a(i).call('stat', timeout=deadline, path=p)
          if s['ok'] and s['ret']['perm'] != e[2]:
            bad.append((rel, f'mode {oct(s["ret"]["perm"])} != {oct(e[2])}'))
      elif e[0] == 'd':
        r = ctx.a(i).call('stat', timeout=deadline, path=p)
        if r.get('hang'):
          hangs += 1
          bad.append((rel, 'HANG'))
        elif not r['ok'] or not r['ret']['isdir']:
          bad.append((rel, r.get('err') or 'not a dir'))
      elif e[0] == 'l':
        r = ctx.a(i).call('readlink', timeout=deadline, path=p)
        if r.get('hang'):
          hangs += 1
          bad.append((rel, 'HANG'))
        elif not r['ok'] or r['ret'] != e[1]:
          bad.append((rel, r.get('err') or r.get('ret')))
      want_x = e[-1] if isinstance(e[-1], dict) else {}
      for name, val in want_x.items():
        r = ctx.a(i).call('getxattr', timeout=deadline, path=p, name=name)
        if r.get('hang'):
          hangs += 1
          bad.append((rel, 'HANG'))
        elif not r['ok'] or r['ret'] != val:
          bad.append((rel, f'xattr {name}: {r.get("err") or r.get("ret")}, '
                           f'want {val}'))
    except Exception as ex:  # pylint: disable=broad-except
      bad.append((rel, repr(ex)))
  return bad, hangs


def audit_all(ctx, root, exp, what):
  """Every node must see the complete dataset."""
  res = ctx.each(lambda i: audit(ctx, i, root, exp))
  msgs = []
  for i, (bad, hangs) in enumerate(res):
    if bad:
      msgs.append(f'node{i}: {len(bad)}/{len(exp)} bad (hangs={hangs}) '
                  f'e.g. {bad[:4]}')
  ctx.check(not msgs, f'{what}: ' + ' | '.join(msgs))


def restart_cluster(ctx, crash):
  """Stop (gracefully or SIGKILL) every daemon and bring it back with
  `clio_run start` (which recovers), then remount."""
  cl = ctx.cl
  cl.close_agents()
  if crash:
    parallel(lambda h: cl.kill_fuse(h), cl.hosts)
    parallel(lambda h: cl.kill_runtime(h), cl.hosts)
  else:
    parallel(cl.unmount, cl.hosts)
    parallel(cl.stop_runtime, cl.hosts)
  time.sleep(2)
  t0 = time.time()
  parallel(lambda h: cl.start_runtime(h), cl.hosts)
  ups = parallel(cl.runtime_up, cl.hosts)
  ctx.check(all(u is True for u in ups), f'runtime restart failed: {ups}')
  time.sleep(3)
  ms = parallel(cl.mount, cl.hosts)
  ctx.check(all(m is True for m in ms), f'remount failed: {ms}')
  ctx.metrics['restart_s'] = round(time.time() - t0, 1)


@test('graceful_restart_all', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_graceful(ctx):
  """Graceful stop of every daemon + `clio_run start`: all data back."""
  root, exp = build_dataset(ctx, 'g')
  audit_all(ctx, root, exp, 'before restart')
  restart_cluster(ctx, crash=False)
  audit_all(ctx, root, exp, 'after graceful restart')
  # And the filesystem is writable again, in the same namespace.
  ctx.ok(0, 'write_file', path=f'{root}/after', size=MiB, seed=5)
  ctx.check(ctx.ok(len(ctx.hosts) - 1, 'verify_file', path=f'{root}/after',
                   size=MiB, seed=5)['ok'], 'write after restart')


@test('crash_restart_all', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_crash(ctx):
  """SIGKILL every daemon and FUSE client after fsync; restart; all data
  acknowledged by fsync must be back."""
  root, exp = build_dataset(ctx, 'c')
  restart_cluster(ctx, crash=True)
  audit_all(ctx, root, exp, 'after crash restart')


@test('double_crash_restart', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_double_crash(ctx):
  """Crash, restart, write more, crash again: both generations survive
  (the WAL must be appendable after a replay)."""
  root1, exp1 = build_dataset(ctx, 'd1', per_node=6)
  restart_cluster(ctx, crash=True)
  root2, exp2 = build_dataset(ctx, 'd2', per_node=6)
  restart_cluster(ctx, crash=True)
  audit_all(ctx, root1, exp1, 'generation 1 after 2 crashes')
  audit_all(ctx, root2, exp2, 'generation 2 after crash')


def _fill_for_crash(ctx, root, cycle):
  """One crash cycle's data from every node: a shared directory of empty
  files (a create storm), and per node fsynced files plus files written
  and closed but never fsynced (their RAM-tier pages are lost by the
  crash). Returns {relpath: (size, seed)} of the fsynced files."""
  big = f'{root}/big{cycle}'
  ctx.ok(0, 'mkdir', path=big)
  ctx.each(lambda i: ctx.ok(i, 'meta_storm', dirpath=big,
                            prefix=f'c{cycle}n{i}p', count=150, procs=4,
                            mode='create', timeout=900))

  def files(i):
    rng = random.Random(f'crash-read-{cycle}-{i}')
    d = f'{root}/c{cycle}n{i}'
    ctx.ok(i, 'mkdir', path=d)
    synced = {}
    for k in range(24):
      size = rng.choice([1, 4096, 65536 + 3, MiB, 3 * MiB + 11, 6 * MiB])
      seed = cycle * 100000 + i * 1000 + k
      ctx.ok(i, 'write_file', path=f'{d}/s{k}', size=size, seed=seed,
             fsync=True, timeout=300)
      synced[f'c{cycle}n{i}/s{k}'] = (size, seed)
    # Never fsynced: a separate interpreter, so the agent's write-back
    # fsync-on-close does not apply.
    sizes = [rng.choice([4096, MiB + 5, 4 * MiB, 8 * MiB]) for _ in range(24)]
    r = ctx.ok(i, 'sh', cmd=f'python3 -c "import os\n'
                        f'for k, n in enumerate({sizes!r}):\n'
                        f'  open(os.path.join({d!r}, \'u%d\' % k), \'wb\')'
                        f'.write(os.urandom(n))"', timeout=600)
    ctx.check(r['rc'] == 0, f'node{i} unsynced writes: {r["err"][-300:]}')
    return synced
  out = {}
  for s in ctx.each(files):
    out.update(s)
  for i in range(len(ctx.hosts)):
    ctx.ok(i, 'sh', cmd=f'python3 -c "import os; '
                        f'[os.fsync(os.open(d, os.O_RDONLY)) for d, _, _ in '
                        f'os.walk({root!r})]"', timeout=600)
  return out


@test('crash_restart_read_storm', 'fault', min_nodes=2, redeploy_after=True,
      timeout=5400)
def t_crash_restart_read_storm(ctx):
  """#1321: three whole-cluster SIGKILLs, each after a create storm into a
  shared directory and a mix of fsynced and never-fsynced files. After each
  restart every node reads every file under the root to its end at once:
  no read may hang (a lost never-fsynced page is an error or zeros, never
  a wait without end), and every fsynced file reads back byte-exact."""
  root = ctx.p('crs')
  ctx.ok(0, 'mkdir', path=root)
  synced = {}
  errs = 0
  for cycle in range(3):
    synced.update(_fill_for_crash(ctx, root, cycle))
    restart_cluster(ctx, crash=True)
    rs = ctx.all_nodes('read_tree', root=root, timeout=600)
    for i, r in enumerate(rs):
      ctx.check(r.get('ok'), f'cycle {cycle} node{i} read_tree: '
                             f'{r.get("err")}')
      errs += r['ret']['nerrs']
      if r['ret']['nerrs']:
        ctx.note(f'cycle {cycle} node{i}: {r["ret"]["nerrs"]} read errors, '
                 f'e.g. {r["ret"]["errs"][:3]}')
    bad = []
    for rel, (size, seed) in sorted(synced.items()):
      i = random.Random(rel).randrange(len(ctx.hosts))
      r = ctx.call(i, 'verify_file', path=f'{root}/{rel}', size=size,
                   seed=seed, timeout=OP_DEADLINE)
      if not r.get('ok') or not r['ret']['ok']:
        bad.append((rel, i, r.get('err') or r.get('ret')))
    ctx.check(not bad, f'cycle {cycle}: {len(bad)} fsynced files wrong '
                       f'after restart, e.g. {bad[:4]}')
  ctx.metrics['read_errors'] = errs


@test('plain_start_keeps_data', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_plain_start(ctx):
  """Operator stops the deployment and runs `clio_run start` again: a
  persistent deployment keeps all its data (start recovers by default;
  only --fresh discards)."""
  root, exp = build_dataset(ctx, 's', per_node=4)
  cl = ctx.cl
  cl.close_agents()
  parallel(cl.unmount, cl.hosts)
  parallel(cl.stop_runtime, cl.hosts)
  parallel(lambda h: cl.start_runtime(h), cl.hosts)
  parallel(cl.runtime_up, cl.hosts)
  time.sleep(3)
  parallel(cl.mount, cl.hosts)
  bad, _ = audit(ctx, 0, root, exp)
  ctx.check(not bad, f'`clio_run start` on an existing persistent '
                     f'deployment lost {len(bad)}/{len(exp)} entries '
                     f'(e.g. {bad[:3]})')


@test('fresh_start_discards', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_fresh_start(ctx):
  """`clio_run start --fresh` is the one way to discard state: after it the
  old dataset is gone -- and STAYS gone across a later (recovering) start,
  i.e. nothing of the previous run's logs is replayed -- while the
  filesystem works normally."""
  root, exp = build_dataset(ctx, 'f', per_node=3)
  cl = ctx.cl

  def cycle(fresh):
    cl.close_agents()
    parallel(cl.unmount, cl.hosts)
    parallel(cl.stop_runtime, cl.hosts)
    parallel(lambda h: cl.start_runtime(h, fresh=fresh), cl.hosts)
    ups = parallel(cl.runtime_up, cl.hosts)
    ctx.check(all(u is True for u in ups), f'start (fresh={fresh}) failed')
    time.sleep(3)
    ms = parallel(cl.mount, cl.hosts)
    ctx.check(all(m is True for m in ms), f'remount (fresh={fresh}) failed')

  cycle(fresh=True)
  ctx.check(ctx.ok(0, 'exists', path=root) is False,
            'the dataset survived `start --fresh`')
  # --fresh discarded this test's own directory too: make it again.
  ctx.ok(0, 'makedirs', path=ctx.dir)
  p = ctx.p('after_fresh')
  ctx.ok(0, 'write_file', path=p, size=1 << 20, seed=9, fsync=True)
  cycle(fresh=False)
  for i in range(len(ctx.hosts)):
    ctx.check(ctx.ok(i, 'exists', path=root) is False,
              f'node{i}: the pre-fresh dataset came back after a later start')
    v = ctx.ok(i, 'verify_file', path=p, size=1 << 20, seed=9)
    ctx.check(v['size_ok'] and not v['mismatch'],
              f'node{i}: the file written after --fresh was not recovered')


@test('node_loss_survivors_bounded', 'fault', min_nodes=2,
      redeploy_after=True, timeout=3600,
      needs_replication=True)
def t_node_loss(ctx):
  """SIGKILL one node's daemon.  Survivors: no op may hang (all return
  within OP_DEADLINE), their own new I/O keeps working; after the node
  restarts every node sees the whole dataset again."""
  n = len(ctx.hosts)
  root, exp = build_dataset(ctx, 'n', per_node=8)
  victim = n - 1
  vh = ctx.hosts[victim]
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  t_kill = time.time()
  time.sleep(2)
  survivors = list(range(n - 1))
  hang_total = 0
  unreadable = 0
  for i in survivors:
    bad, hangs = audit(ctx, i, root, exp, deadline=OP_DEADLINE)
    hang_total += hangs
    unreadable += len(bad)
    if bad:
      ctx.note(f'node{i} while node{victim} down: {len(bad)}/{len(exp)} '
               f'entries unavailable, e.g. {bad[:3]}')
  ctx.metrics['entries_unavailable_while_down'] = unreadable
  # New I/O on survivors, in a fresh directory.
  new_ok = 0
  new_fail = []
  for i in survivors:
    for k in range(5):
      p = ctx.p(f'during_{i}_{k}')
      r = ctx.a(i).call('write_file', timeout=OP_DEADLINE, path=p,
                        size=256 * 1024, seed=k)
      if r.get('hang'):
        hang_total += 1
        new_fail.append((p, 'HANG'))
        break
      if r['ok']:
        new_ok += 1
      else:
        new_fail.append((p, r['err']))
  ctx.metrics['new_writes_ok_while_down'] = new_ok
  ctx.metrics['new_writes_failed_while_down'] = len(new_fail)
  if new_fail:
    ctx.note(f'new writes failing while node down: {new_fail[:3]}')
  ctx.check(hang_total == 0, f'{hang_total} operations HUNG (> '
                             f'{OP_DEADLINE}s) on survivors after node '
                             f'{vh} died')
  # Bring the victim back.
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  ctx.metrics['down_s'] = round(time.time() - t_kill, 1)
  time.sleep(2)
  audit_all(ctx, root, exp, f'after {vh} rejoined')
  for i in survivors:
    for k in range(5):
      p = ctx.p(f'during_{i}_{k}')
      r = ctx.call(victim, 'verify_file', path=p, size=256 * 1024, seed=k)
      if (p, 'HANG') in new_fail or any(p == f[0] for f in new_fail):
        continue
      ctx.check(r['ok'] and r['ret']['ok'],
                f'write acknowledged while {vh} was down is not readable '
                f'from it after rejoin: {p}: {r.get("err") or r.get("ret")}')


@test('node_kill_during_io', 'fault', min_nodes=2, redeploy_after=True,
      timeout=3600,
      needs_replication=True)
def t_kill_during_io(ctx):
  """Every node streams fsync'd writes; one node is SIGKILLed mid-stream.
  Survivors' ops must return within OP_DEADLINE; after restart every write
  a survivor saw acknowledged must read back byte-exact."""
  n = len(ctx.hosts)
  victim = n - 1
  vh = ctx.hosts[victim]
  for i in range(n):
    ctx.ok(i, 'makedirs', path=ctx.p(f'w{i}'))
  acked = {}
  hangs = []
  stop_at = time.time() + 25

  def writer(i):
    k = 0
    mine = []
    while time.time() < stop_at:
      p = ctx.p(f'w{i}', f'f{k}')
      r = ctx.a(i).call('write_file', timeout=OP_DEADLINE, path=p,
                        size=512 * 1024 + k, seed=i * 100000 + k, fsync=True)
      if r.get('hang') or r.get('agent_dead'):
        hangs.append((i, p))
        return mine
      if r['ok']:
        mine.append((p, 512 * 1024 + k, i * 100000 + k))
      k += 1
    return mine

  def killer(_):
    time.sleep(8)
    ctx.cl.kill_fuse(vh)
    ctx.cl.kill_runtime(vh)
    return []
  outs = parallel(lambda f: f[0](f[1]),
                  [(writer, i) for i in range(n - 1)] + [(killer, 0)])
  for i, o in enumerate(outs[:-1]):
    if isinstance(o, Exception):
      raise o
    acked[i] = o
  ctx.metrics['acked_writes'] = sum(len(v) for v in acked.values())
  ctx.check(not hangs, f'survivor writes hung after {vh} died: {hangs}')
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), 'victim restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), 'victim remount')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  lost = []
  for i, files in acked.items():
    for p, size, seed in files:
      r = ctx.call((i + 1) % n, 'verify_file', path=p, size=size, seed=seed)
      if not (r['ok'] and r['ret']['ok']):
        lost.append((p, r.get('err') or r.get('ret')))
  ctx.check(not lost, f'{len(lost)} fsync-acknowledged writes lost/corrupt '
                      f'after node loss + rejoin, e.g. {lost[:3]}')


@test('fsync_after_page_owner_killed', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_fsync_after_owner_kill(ctx):
  """#1494: node0 writes a file whose pages hash over every node and does
  not fsync; the last node is SIGKILLed with its share of the pages only in
  its write-back cache. node0's fsync then reaches only the survivors: it
  must fail with EIO, and if it reports success instead, every byte must
  read back once the node is back. The loss is reported once per open
  handle (#1562): what is written through them after the rejoin, and a new
  file, must sync cleanly and read back."""
  import errno
  n = len(ctx.hosts)
  vh = ctx.hosts[n - 1]
  size = 32 * MiB  # 1 MiB pages: every node owns some
  path = ctx.p('unsynced')
  h = ctx.ok(0, 'open', path=path, flags='wct')
  h2 = ctx.ok(0, 'open', path=path, flags='w')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=11, timeout=600)
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  t0 = time.time()
  r = ctx.call(0, 'fsync', h=h, timeout=600)
  ctx.metrics['fsync_ms'] = round((time.time() - t0) * 1000)
  synced = bool(r.get('ok'))
  ctx.metrics['fsync'] = 'ok' if synced else r.get('err')
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  ctx.check(synced or r.get('errno') == errno.EIO,
            f'fsync after node{n - 1} died: {r.get("err")}; expected EIO')
  if synced:
    v = ctx.ok(n - 1, 'verify_file', path=path, size=size, seed=11,
               timeout=600)
    ctx.check(v['ok'], f'fsync succeeded after node{n - 1} died holding '
                       f'unsynced pages, and they are gone: {v}')
  else:
    # The durability checks above hold on every backend; the per-handle
    # report below only where it is implemented (UNSUP elsewhere).
    ctx.require_cap('per_handle_peer_loss')
    t0 = time.time()
    r2 = ctx.call(0, 'fsync', h=h2, timeout=600)
    ctx.metrics['fsync2_ms'] = round((time.time() - t0) * 1000)
    ctx.check(r2.get('errno') == errno.EIO, f'the other open handle was not '
              f'told of the loss: {r2}')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=13, timeout=600)
  for x in (h, h2):
    ctx.ok(0, 'fsync', h=x, timeout=600)
    ctx.ok(0, 'close', h=x)
  v = ctx.ok(n - 1, 'verify_file', path=path, size=size, seed=13,
             timeout=600)
  ctx.check(v['ok'], f'file rewritten and fsynced after the rejoin: {v}')
  after = ctx.p('after_rejoin')
  ctx.ok(0, 'write_file', path=after, size=size, seed=12, fsync=True,
         timeout=600)
  v = ctx.ok(n - 1, 'verify_file', path=after, size=size, seed=12,
             timeout=600)
  ctx.check(v['ok'], f'file fsynced after the rejoin: {v}')


@test('fsync_nospace_then_owner_lost', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_fsync_nospace_then_owner_lost(ctx):
  """#1661: a node dies with bytes node0 has not synced, and node0's next
  fsync fails with ENOSPC. That one does not say the bytes are gone, so the
  fsync after it, with room again, must fail too, or every byte reads back.
  (hash_fs's mount keeps the ENOSPC until the file is emptied; the others
  must find the dead node.)"""
  import errno
  n = len(ctx.hosts)
  vh = ctx.hosts[n - 1]
  size = 32 * MiB  # 1 MiB pages: every node owns some
  path = ctx.p('nospace')
  h = ctx.ok(0, 'open', path=path, flags='wct')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=21, timeout=600)
  ctx.ok(0, 'push_dirty', h=h, timeout=600)
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  ctx.cl.fail_syncs_nospace(ctx.hosts[0], True)
  full = ctx.call(0, 'fsync', h=h, timeout=600)
  ctx.cl.fail_syncs_nospace(ctx.hosts[0], False)
  r = ctx.call(0, 'fsync', h=h, timeout=600)
  synced = bool(r.get('ok'))
  ctx.metrics['fsync'] = 'ok' if synced else r.get('err')
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  ctx.check(full.get('errno') == errno.ENOSPC,
            f'fsync on a full store: {full}; expected ENOSPC')
  ctx.check(synced or r.get('errno') in (errno.EIO, errno.ENOSPC),
            f'fsync after node{n - 1} died: {r.get("err")}')
  if synced:
    v = ctx.ok(n - 1, 'verify_file', path=path, size=size, seed=21,
               timeout=600)
    ctx.check(v['ok'], f'fsync succeeded after node{n - 1} died holding '
                       f'unsynced pages, and they are gone: {v}')
  ctx.call(0, 'close', h=h)  # may report the loss once more
  h = ctx.ok(0, 'open', path=path, flags='wct')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=23, timeout=600)
  ctx.ok(0, 'fsync', h=h, timeout=600)
  ctx.ok(0, 'close', h=h)
  v = ctx.ok(n - 1, 'verify_file', path=path, size=size, seed=23,
             timeout=600)
  ctx.check(v['ok'], f'file rewritten and fsynced after the rejoin: {v}')


@test('fsync_size_not_stored', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_fsync_size_not_stored(ctx):
  """#1690: as long as a file's size can't be stored, every fsync of it
  fails, also after a rewrite and on a handle that was told already. Once it
  can be stored, another open handle is still told once, and a rewrite then
  syncs cleanly on both and reads back."""
  import errno
  ctx.require_cap('per_handle_peer_loss')
  size = 8 * MiB
  path = ctx.p('nosize')
  h = ctx.ok(0, 'open', path=path, flags='wct')
  h2 = ctx.ok(0, 'open', path=path, flags='w')

  def fails(x, what):
    r = ctx.call(0, 'fsync', h=x, timeout=600)
    ctx.check(r.get('errno') == errno.EIO, f'{what}: {r}; expected EIO')

  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=31, timeout=600)
  ctx.cl.fail_size_syncs(ctx.hosts[0], True)
  try:
    fails(h, 'fsync while the size cannot be stored')
    fails(h, 'the same fsync again')
    ctx.ok(0, 'fpwrite', h=h, off=0, length=2 * size, seed=32, timeout=600)
    fails(h, 'fsync after a rewrite, the size still not stored')
  finally:
    ctx.cl.fail_size_syncs(ctx.hosts[0], False)
  fails(h2, 'first fsync of the other handle, size storable again')
  ctx.ok(0, 'fsync', h=h2, timeout=600)
  ctx.ok(0, 'fpwrite', h=h, off=0, length=2 * size, seed=33, timeout=600)
  for x in (h, h2):
    ctx.ok(0, 'fsync', h=x, timeout=600)
    ctx.ok(0, 'close', h=x)
  v = ctx.ok(len(ctx.hosts) - 1, 'verify_file', path=path, size=2 * size,
             seed=33, timeout=600)
  ctx.check(v['ok'], f'file rewritten and fsynced: {v}')


@test('fsync_after_page_owner_restarted', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_fsync_after_owner_restart(ctx):
  """A page owner dies and is back before any peer declares it dead. node0
  hands a file's bytes (pages on every node) to the owners without fsync;
  the last node is SIGKILLed and restarted at once. node0's fsync must fail
  with EIO, or every byte must read back: peers saw only a new process
  answer, recorded no loss, and fsync reported the lost pages durable
  (#1561). The fsync is sent while the node is still starting, so that its
  own sync is what first meets the new process. A file with nothing
  unsynced is not told of a loss; each handle open at the loss is told
  once, and the next write and fsync succeed (#1562)."""
  import errno
  n = len(ctx.hosts)
  v = n - 1
  vh = ctx.hosts[v]
  size = 32 * MiB  # 1 MiB pages: every node owns some
  path = ctx.p('fastrestart')
  clean = ctx.p('clean')
  ctx.ok(0, 'write_file', path=clean, size=8 * MiB, seed=30, fsync=True,
         timeout=600)
  hc = ctx.ok(0, 'open', path=clean, flags='w')
  h = ctx.ok(0, 'open', path=path, flags='wct')
  h2 = ctx.ok(0, 'open', path=path, flags='w')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=31, timeout=600)
  ctx.ok(0, 'push_dirty', h=h, timeout=600)
  mark = _log_size(ctx, ctx.hosts[0])
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  ctx.cl.start_runtime(vh)
  r = ctx.call(0, 'fsync', h=h, timeout=600)
  rc = ctx.call(0, 'fsync', h=hc, timeout=600)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  synced = bool(r.get('ok'))
  ctx.metrics['fsync'] = 'ok' if synced else r.get('err')
  ctx.metrics['declared_dead'] = _await_log(
      ctx, ctx.hosts[0], rf'Node {v} \(.*marked as DEAD', mark, 1)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  ctx.check(synced or r.get('errno') == errno.EIO,
            f'fsync after node{v} restarted: {r.get("err")}; expected EIO')
  ctx.check(rc.get('ok'), f'fsync of a file with nothing unsynced failed: '
                          f'{rc.get("err")}')
  if synced:
    got = ctx.ok(0, 'verify_file', path=path, size=size, seed=31,
                 timeout=600)
    ctx.check(got['ok'], f'fsync succeeded though node{v} restarted holding '
                         f'unsynced pages, and they are gone: {got}')
  else:
    # The durability checks above hold on every backend; the per-handle
    # report below only where it is implemented (UNSUP elsewhere).
    ctx.require_cap('per_handle_peer_loss')
    r2 = ctx.call(0, 'fsync', h=h2, timeout=600)
    ctx.check(r2.get('errno') == errno.EIO, f'the other open handle was not '
              f'told of the loss: {r2}')
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=32, timeout=600)
  for x in (h, h2, hc):
    ctx.ok(0, 'fsync', h=x, timeout=600)
    ctx.ok(0, 'close', h=x)
  got = ctx.ok(v, 'verify_file', path=path, size=size, seed=32, timeout=600)
  ctx.check(got['ok'], f'file rewritten and fsynced after the restart: {got}')


def _create_storm(ctx, dirs, secs, tag, fsync_every=0, synced=None):
  """Survivor nodes create empty files round-robin over `dirs` for `secs`.
  With fsync_every > 0 every fsync_every-th create is fsynced, and the
  acknowledged fsynced paths go into synced (a set).
  Returns ({writer: [path, ...]} of acknowledged creates, [hangs])."""
  stop_at = time.time() + secs
  hangs = []

  def writer(i):
    mine, k = [], 0
    while time.time() < stop_at:
      p = ctx.p(dirs[k % len(dirs)], f'{tag}{i}_{k}')
      sync = fsync_every > 0 and k % fsync_every == fsync_every - 1
      r = ctx.a(i).call('write_file', timeout=OP_DEADLINE, path=p, size=0,
                        seed=0, fsync=sync)
      if r.get('hang') or r.get('agent_dead'):
        hangs.append((i, p))
        return mine
      if r['ok']:
        mine.append(p)
        if sync and synced is not None:
          synced.add(p)
      k += 1
    return mine
  return writer, hangs


def _prefix_violations(acked, missing, synced):
  """For a backend whose durability is the journal's (single_fs, single.md
  7.2/7.4): what a crash may NOT have lost. Each writer's creates are
  acknowledged in order, so the survivors must be a prefix of them (no
  create missing while a later one of the same writer survived), and no
  create at or before that writer's last fsynced one may be missing.
  @param acked [[path, ...] per writer] in acknowledgement order
  @param missing paths not listed after the crash
  @param synced acknowledged paths whose create was fsynced
  @return [(path, why), ...] the violations
  """
  miss = set(missing)
  bad = []
  for mine in acked:
    first_miss = next((j for j, p in enumerate(mine) if p in miss), None)
    if first_miss is None:
      continue
    bad += [(p, 'survived after a lost create')
            for p in mine[first_miss:] if p not in miss]
    last_sync = max((j for j, p in enumerate(mine) if p in synced),
                    default=-1)
    bad += [(p, 'lost at or before an fsynced create')
            for p in mine[:last_sync + 1] if p in miss]
  return bad


def _missing_creates(ctx, reader, dirs, acked):
  """Acknowledged creates a listing from node `reader` does not show."""
  have = set()
  unreadable = []
  for d in dirs:
    r = ctx.call(reader, 'listdir', path=ctx.p(d))
    if r['ok']:
      have.update(os.path.join(ctx.p(d), x) for x in r['ret'])
    else:
      unreadable.append((d, r.get('err')))
  if unreadable:
    # A listing that failed is not the same finding as names missing from
    # one that worked: record which, and why.
    ctx.note(f'node{reader}: {len(unreadable)} director(ies) unreadable, '
             f'e.g. {unreadable[:3]}')
  return [p for ps in acked for p in ps if p not in have]


@test('create_storm_home_loss', 'fault', min_nodes=3, redeploy_after=True,
      timeout=3600, needs_replication=True)
def t_create_storm_home_loss(ctx):
  """A create storm runs while (1) the last node is killed and restarted,
  then (2) the node it is successor of is killed: every acknowledged create
  must still be listed, by the stand-in during the outage (from the
  replicated copy of the block's blob) and after the restart."""
  n = len(ctx.hosts)
  first, second = n - 1, n - 2  # first is the successor of second
  dirs = [f'd{j}' for j in range(4 * n)]  # blocks on every home
  for d in dirs:
    ctx.ok(0, 'makedirs', path=ctx.p(d))
  acked = []
  for victim, tag in ((first, 'a'), (second, 'b')):
    vh = ctx.hosts[victim]
    writers = [i for i in range(n) if i != victim]
    w, hangs = _create_storm(ctx, dirs, 25, tag)

    def killer(_, vh=vh):
      time.sleep(8)
      ctx.cl.kill_fuse(vh)
      ctx.cl.kill_runtime(vh)
      return []
    outs = parallel(lambda f: f[0](f[1]),
                    [(w, i) for i in writers] + [(killer, 0)])
    for o in outs[:-1]:
      if isinstance(o, Exception):
        raise o
      acked.append(o)
    ctx.check(not hangs, f'creates hung after {vh} died: {hangs[:3]}')
    reader = writers[0]
    miss = _missing_creates(ctx, reader, dirs, acked)
    ctx.check(not miss, f'{len(miss)} acknowledged creates missing while '
                        f'{vh} is down, e.g. {miss[:3]}')
    ctx.cl.start_runtime(vh)
    ctx.check(ctx.cl.runtime_up(vh), f'{vh} restart')
    time.sleep(3)
    ctx.check(ctx.cl.mount(vh), f'{vh} remount')
    ctx.cl.agents.pop(vh, None)
    time.sleep(2)
  ctx.metrics['acked_creates'] = sum(len(a) for a in acked)
  for reader in range(n):
    miss = _missing_creates(ctx, reader, dirs, acked)
    ctx.check(not miss, f'{len(miss)} acknowledged creates missing on node '
                        f'{reader} after both restarts, e.g. {miss[:3]}')


@test('standin_restarted_then_home_dies', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_standin_restarted_then_home_dies(ctx):
  """#1642, without the storm's timing: the successor (stand-in) of a node
  is killed, held dead by the others, and restarted; that node is killed
  right after, before the restarted stand-in has heard from it. The other nodes fail its directory blocks
  over to the stand-in, which must notice the death and serve them: every
  directory lists, with every acknowledged create in it. A second listing,
  well after every node has declared the death, tells "unreadable" from
  "lost" if the first one fails."""
  n = len(ctx.hosts)
  standin, home = n - 1, n - 2  # standin is the successor of home
  dirs = [f'd{j}' for j in range(4 * n)]  # blocks on every home
  for d in dirs:
    ctx.ok(0, 'makedirs', path=ctx.p(d))
  acked = [[]]
  for k in range(8 * len(dirs)):  # 8 creates per directory, from node0
    p = ctx.p(dirs[k % len(dirs)], f'f{k}')
    ctx.ok(0, 'write_file', path=p, size=0, seed=0, fsync=False)
    acked[0].append(p)
  sh, hh = ctx.hosts[standin], ctx.hosts[home]
  ctx.cl.kill_fuse(sh)
  ctx.cl.kill_runtime(sh)
  # Long enough for every node to declare the stand-in dead: the home then
  # sends it nothing until a slow re-probe, so once restarted the stand-in
  # has not heard from the home (the window #1642 needs). Creates go on
  # meanwhile.
  t_dead = time.time() + 2 * float(ctx.cl.env_for_runtime_probe_silence()) + 5
  k = len(acked[0])
  while time.time() < t_dead:
    p = ctx.p(dirs[k % len(dirs)], f'f{k}')
    ctx.ok(0, 'write_file', path=p, size=0, seed=0, fsync=False)
    acked[0].append(p)
    k += 1
  ctx.cl.start_runtime(sh)
  ctx.check(ctx.cl.runtime_up(sh), f'{sh} restart')
  ctx.check(ctx.cl.mount(sh), f'{sh} remount')
  ctx.cl.agents.pop(sh, None)
  # At once: the restarted stand-in has not heard from the home yet.
  ctx.cl.kill_fuse(hh)
  ctx.cl.kill_runtime(hh)
  t0 = time.time()
  miss = _missing_creates(ctx, 0, dirs, acked)
  ctx.metrics['first_listing_s'] = round(time.time() - t0, 1)
  ctx.metrics['missing_first'] = len(miss)
  if miss:
    time.sleep(45)  # every node has long declared the home dead
    later = _missing_creates(ctx, 0, dirs, acked)
    ctx.metrics['missing_after_45s'] = len(later)
    ctx.check(not later, f'{len(later)} acknowledged creates gone while '
                         f'{hh} is down, even 45 s on, e.g. {later[:3]}')
  ctx.check(not miss, f'{len(miss)} acknowledged creates not listed while '
                      f'{hh} is down (they are after a wait: the stand-in '
                      f'{sh} did not serve the home\'s blocks in time), '
                      f'e.g. {miss[:3]}')


@test('create_storm_crash_all', 'fault', min_nodes=1, redeploy_after=True,
      timeout=3600)
def t_create_storm_crash_all(ctx):
  """Every node creates files in shared directories; every daemon and FUSE
  client is SIGKILLed mid-storm. After the restart every create that was
  acknowledged must be listed on every node (#1488: directory blocks are
  logged as layout tails, so replay rebuilds them from tail records).

  single_fs acknowledges a create before its journal record is durable
  (single.md 7.2, 7.4): a kill may lose the newest unsynced creates. There
  every 25th create is fsynced, and the check is the durable prefix: per
  writer, the survivors are a prefix of its acknowledged creates and reach
  at least its last fsynced one (#1549)."""
  n = len(ctx.hosts)
  dirs = [f'd{j}' for j in range(4 * n)]  # blocks on every home
  for d in dirs:
    ctx.ok(0, 'makedirs', path=ctx.p(d))
  prefix = ctx.cl.fs_backend in ('single_fs', 'shm_single')
  synced = set()
  w, _ = _create_storm(ctx, dirs, 20, 's', fsync_every=25 if prefix else 0,
                       synced=synced)

  def killer(_):
    time.sleep(10)
    parallel(lambda h: ctx.cl.kill_fuse(h), ctx.cl.hosts)
    parallel(lambda h: ctx.cl.kill_runtime(h), ctx.cl.hosts)
    return []
  outs = parallel(lambda f: f[0](f[1]),
                  [(w, i) for i in range(n)] + [(killer, 0)])
  acked = []
  for o in outs[:-1]:
    if isinstance(o, Exception):
      raise o
    acked.append(o)
  ctx.metrics['acked_creates'] = sum(len(a) for a in acked)
  ctx.check(ctx.metrics['acked_creates'] > 0, 'no create was acknowledged')
  if prefix:
    ctx.metrics['fsynced_creates'] = len(synced)
    ctx.check(synced, 'no fsynced create was acknowledged')
  restart_cluster(ctx, crash=True)
  for reader in range(n):
    miss = _missing_creates(ctx, reader, dirs, acked)
    if not prefix:
      ctx.check(not miss, f'{len(miss)} acknowledged creates missing on '
                          f'node {reader} after the crash, e.g. {miss[:3]}')
      continue
    ctx.metrics[f'lost_unsynced_node{reader}'] = len(miss)
    bad = _prefix_violations(acked, miss, synced)
    ctx.check(not bad, f'{len(bad)} creates outside the durable prefix on '
                       f'node {reader} after the crash ({len(miss)} lost), '
                       f'e.g. {bad[:3]}')


@test('fuse_client_crash', 'fault', min_nodes=1, redeploy_after=True,
      timeout=1800)
def t_fuse_crash(ctx):
  """SIGKILL the FUSE daemon mid-write: callers get an error (not a hang),
  the runtime stays up, remount works, fsync'd data is intact."""
  i = len(ctx.hosts) - 1
  h = ctx.hosts[i]
  ctx.ok(i, 'write_file', path=ctx.p('safe'), size=5 * MiB, seed=1,
         fsync=True)
  big = ctx.p('inflight')
  box = {}

  def w(_):
    box['r'] = ctx.a(i).call('write_file', timeout=120, path=big,
                             size=2048 * MiB, seed=2, chunk=4 * MiB)
  def k(_):
    time.sleep(3)
    ctx.cl.kill_fuse(h)
  parallel(lambda f: f(None), [w, k])
  r = box['r']
  ctx.check(not r.get('hang'), f'writer hung after FUSE daemon died: {r}')
  ctx.check(not r['ok'], 'write through a killed FUSE daemon succeeded?')
  ctx.check(bool(ctx.cl.runtime_pid(h)), 'runtime died with its FUSE client')
  ctx.cl.agents.pop(h, None)
  ctx.check(ctx.cl.mount(h), 'remount after FUSE crash failed')
  v = ctx.ok(i, 'verify_file', path=ctx.p('safe'), size=5 * MiB, seed=1)
  ctx.check(v['ok'], f'fsync\'d data after FUSE crash: {v}')
  st = ctx.call(i, 'stat', path=big)
  ctx.note(f'partial file after crash: {st.get("ret", {}).get("size")} '
           f'bytes ({st.get("err")})')
  ctx.ok(i, 'unlink', path=big)


@test('chaos_cycles', 'fault', min_nodes=2, redeploy_after=True,
      timeout=5400,
      needs_replication=True)
def t_chaos(ctx):
  """5 rounds: write a batch from every node, then crash a random node
  (daemon or FUSE) and recover it; all acknowledged data must survive
  every round."""
  n = len(ctx.hosts)
  rng = random.Random(42)
  exp_all = []
  for rnd in range(5):
    root, exp = build_dataset(ctx, f'x{rnd}', per_node=4)
    exp_all.append((root, exp))
    v = rng.randrange(n)
    vh = ctx.hosts[v]
    what = rng.choice(['runtime', 'fuse'])
    ctx.note(f'round {rnd}: kill {what} on node{v}')
    ctx.cl.kill_fuse(vh)
    if what == 'runtime':
      ctx.cl.kill_runtime(vh)
      time.sleep(1)
      ctx.cl.start_runtime(vh)
      ctx.check(ctx.cl.runtime_up(vh), f'round {rnd} restart')
      time.sleep(3)
    ctx.check(ctx.cl.mount(vh), f'round {rnd} remount')
    ctx.cl.agents.pop(vh, None)
    time.sleep(2)
    for r0, e0 in exp_all:
      audit_all(ctx, r0, e0, f'round {rnd} ({what} crash on node{v})')


@test('any_node_loss_bounded', 'fault', min_nodes=2, redeploy_after=True,
      timeout=3600,
      needs_replication=True)
def t_node_loss_partial(ctx):
  """SIGKILL one node (one owning no ancestor of the dataset root).  The
  namespace is hash-sharded, so only the entries and inodes that node owns
  become unavailable: every op on a
  survivor must finish inside OP_DEADLINE (fail fast on the dead shard,
  never hang), most of the namespace must stay reachable, and after the node
  restarts every node sees the whole dataset again."""
  n = len(ctx.hosts)
  root, exp = build_dataset(ctx, 'h', per_node=6)
  vi = victim_off_path(ctx, root)
  victim = ctx.hosts[vi]
  ctx.note(f'victim node{vi} (owns none of the dataset root\'s ancestors)')
  ctx.cl.kill_fuse(victim)
  ctx.cl.kill_runtime(victim)
  time.sleep(2)
  hangs, errs, oks = 0, 0, 0
  for i in [k for k in range(n) if k != vi]:
    for rel in sorted(exp):
      r = ctx.a(i).call('stat', timeout=OP_DEADLINE, path=f'{root}/{rel}')
      if r.get('hang'):
        hangs += 1
      elif r['ok']:
        oks += 1
      else:
        errs += 1
    r = ctx.a(i).call('write_file', timeout=OP_DEADLINE,
                      path=f'{root}/while_node_down_{i}', size=4096, seed=1)
    if r.get('hang'):
      hangs += 1
  total = max(1, oks + errs + hangs)
  ctx.metrics.update({'stat_ok_while_node_down': oks,
                      'stat_err_while_node_down': errs,
                      'ops_hung_while_node_down': hangs,
                      'reachable_fraction': round(oks / total, 2)})
  ctx.check(hangs == 0, f'{hangs} ops HUNG while one node was down')
  ctx.check(oks > 0, 'no part of the namespace stayed reachable')
  ctx.cl.start_runtime(victim)
  ctx.check(ctx.cl.runtime_up(victim), 'victim restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(victim), 'victim remount')
  ctx.cl.agents.pop(victim, None)
  time.sleep(2)
  audit_all(ctx, root, exp, 'after the lost node restarted')


@test('tag_names_after_restart', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_tag_names_restart(ctx):
  """The CTE tag names of clio-fs links ("<leaf>/<inode>") survive a node
  restart: the restarted node recovers the names it holds from its own
  metadata log, and names changed while it was down reach it once it is
  back, so tag search on every node again matches the namespace."""
  n = len(ctx.hosts)
  r = ctx.dir
  px = f'rtn{os.getpid() % 100000}_'
  rx = '^' + re.escape(px) + '[^/]*/[0-9]+$'
  links = {}

  def want():
    return {os.path.basename(k) + '/' + str(v) for k, v in links.items()}

  for i in range(n):
    d = f'/{px}n{i}'
    ctx.ok(i, 'mkdir', path=r + d)
    links[d] = ctx.ok(i, 'stat', path=r + d)['ino']
    res = ctx.ok(i, 'create_many', dirpath=r + d, prefix=px + 'f', count=100)
    ctx.check(not res['fails'], f'create_many node{i}: {res["fails"][:3]}')
    for k in range(100):
      rel = f'{d}/{px}f{k}'
      links[rel] = ctx.ok(i, 'stat', path=r + rel)['ino']
  ctx.ok(0, 'rename', src=f'{r}/{px}n0', dst=f'{r}/{px}n0moved')
  for k in [k for k in links if k == f'/{px}n0' or k.startswith(f'/{px}n0/')]:
    links[k.replace(f'/{px}n0', f'/{px}n0moved', 1)] = links.pop(k)
  for i in range(n):
    _tags_match(ctx, i, rx, want(), 'before restart')
  victim = n - 1
  vh = ctx.hosts[victim]
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  time.sleep(2)
  # Names created on survivors while the victim is down.  Directories owned
  # by the victim are unreachable, so create in fresh ones and keep those
  # that succeed.
  for k in range(8):
    p = f'/{px}during{k}'
    res = ctx.a(0).call('mkdir', timeout=OP_DEADLINE, path=r + p)
    if res.get('ok'):
      links[p] = ctx.ok(0, 'stat', path=r + p)['ino']
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  for i in range(n):
    _tags_match(ctx, i, rx, want(), f'after {vh} restarted', timeout=120)


def inode_home(ctx, i, path):
  """Container that homes `path`'s inode (encoded in its inode number), or
  None if the id carries no home."""
  ino = ctx.ok(i, 'stat', path=path)['ino']
  major = ino >> 32
  if major & (0x40000000 | 0x80000000):
    return major & 0xFFFF
  return None


def _fsync_covered(acked, synced, failed):
  """Appends an fsync promised durable: those whose first fsync after them
  (by sequence) succeeded.

  @param acked set of acknowledged append sequence numbers
  @param synced [[last seq covered, wall time], ...] of successful fsyncs
  @param failed [[last seq covered, error], ...] of failed fsyncs
  @return the subset of acked that must survive
  """
  events = sorted([(k, True) for k, _ in synced] +
                  [(k, False) for k, _ in failed])
  out, j = set(), 0
  for k in sorted(acked):
    while j < len(events) and events[j][0] < k:
      j += 1
    if j < len(events) and events[j][1]:
      out.add(k)
  return out


def _loss_report(ctx, path, victim, rets, durable, t_kill):
  """Record in the metrics which appends are gone and why they should not be:
  for each run of lost durable appends, when they were acknowledged and when
  the fsync that covered them returned (seconds from the kill); and for each
  zero-filled range, the page it is in and that page's owner.

  @param path the append_records file
  @param victim the node that was killed
  @param rets {writer: append_records result}
  @param durable {writer: set of seqs an fsync covered}
  @param t_kill wall time of the kill
  """
  n = len(ctx.hosts)
  ino = ctx.ok(0, 'stat', path=path)['ino']
  scan = ctx.ok(0, 'scan_records', timeout=600, path=path)
  ctx.metrics['victim'] = victim
  ctx.metrics['page_owners'] = [
      page_owner(ino, k, n)
      for k in range(min(8, (scan['size'] + MiB - 1) // MiB))]
  ctx.metrics['size'] = scan['size']
  ctx.metrics['zero_runs'] = [
      [a, b, a // MiB, page_owner(ino, a // MiB, n)]
      for a, b in scan['zero_runs']]
  for i, ret in rets.items():
    lost = sorted(durable[i] - set(scan['by_writer'].get(str(i), [])))
    runs = []
    for k in lost:
      if runs and runs[-1][1] == k - 1:
        runs[-1][1] = k
      else:
        runs.append([k, k])
    at = ret['done_at']
    ctx.metrics[f'node{i}_lost'] = [
        {'seqs': [a, b],
         'acked_at': [round(at[a] - t_kill, 2), round(at[b] - t_kill, 2)],
         'fsync_at': next((round(ts - t_kill, 2)
                           for k, ts in ret['synced'] if k >= b), None)}
        for a, b in runs[:5]]
    ctx.metrics[f'node{i}_fsyncs_near_kill'] = [
        [k, round(ts - t_kill, 2)] for k, ts in ret['synced']
        if -2 < ts - t_kill < 40][:12]
    ctx.metrics[f'node{i}_fsync_fails'] = ret['fsync_fails'][:5]


@test('append_home_restart', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_append_home_restart(ctx):
  """Writers keep O_APPENDing (fsync every 100 records) to a file while its
  home -- which owns its size and merges its appends -- is SIGKILLed and
  restarted. Every append an fsync reported durable -- before the crash or
  after it -- survives exactly once, in its writer's order; appends whose
  fsync failed or never came may be lost (as POSIX allows), never duplicated
  or garbled, and writers carry on after the restart: an fsync of appends
  made after the restart succeeds (#1440)."""
  import threading
  n = len(ctx.hosts)
  # A file whose first page is owned by its own home, so that the kill takes
  # unsynced bytes with it. The first file of a fresh deploy has that at 3
  # nodes for two homes of three and at 4 nodes for none, so the same loss
  # failed the test at 3 nodes and never at 4 (#1561).
  for k in range(32):
    p = ctx.p(f'journal{k}')
    ctx.ok(0, 'write_file', path=p, size=0, seed=0)
    home = inode_home(ctx, 0, p)
    if home is None or page_owner(ctx.ok(0, 'stat', path=p)['ino'], 0,
                                  n) == home:
      break
  ctx.metrics['file'] = os.path.basename(p)
  victim = home
  if home is None or home >= n:
    victim = n - 1
    ctx.note(f'inode number does not carry the home ({home}); killing '
             f'node{victim} instead')
  writers = [i for i in range(n) if i != victim]
  res = {}

  def app(i):
    # fsync every 100 records: a writer appends only ~600-700 records in the
    # 30 s, so with fsync_every=500 its one fsync (seq 499) often landed in
    # the outage and no later fsync existed to show recovery -- the check
    # below then failed by construction (4 of 6 runs without any fix,
    # ab_append). More fsyncs also bound more records as durable pre-kill.
    res[i] = ctx.a(i).call('append_records', timeout=600, path=p, writer=i,
                           count=10 ** 7, max_secs=60, fsync_every=100,
                           times=True)
  ts = [threading.Thread(target=app, args=(i,)) for i in writers]
  for t in ts:
    t.start()
  # Long enough for several fsyncs (every 100 records at ~20/s) to finish
  # before the kill: with 4 s, durable_before_kill was 0 in every run and
  # the test could not see an acknowledged append get lost.
  time.sleep(15)
  vh = ctx.hosts[victim]
  t_kill = time.time()
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  t_dead = time.time()
  time.sleep(5)
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  t_back = time.time()
  for t in ts:
    t.join()
  ctx.metrics['t_dead'] = round(t_dead - t_kill, 2)
  ctx.metrics['t_back'] = round(t_back - t_kill, 2)
  durable, maybe = {}, {}
  unrecovered = []
  for i in writers:
    r = res.get(i) or {}
    ctx.check(r.get('ok'), f'node{i} writer: {r.get("err") or r}')
    ret = r.get('ret') or {}
    acked = runs_to_set(ret.get('acked', []))
    # What must survive: every append whose first fsync after it succeeded
    # -- before the kill or after it. An fsync that returns 0 once the home
    # is gone claims the window it closes is durable (#1440: the restarted
    # home's lost appends must turn that fsync into EIO, and a window opened
    # after the restart must not). A failed fsync's window may be lost.
    durable[i] = _fsync_covered(acked, ret.get('synced', []),
                                ret.get('fsync_fails', []))
    top = max(acked) if acked else -1
    maybe[i] = set(range(0, top + 1)) - durable[i]
    ctx.metrics[f'node{i}_acked'] = len(acked)
    ctx.metrics[f'node{i}_durable'] = len(durable[i])
    ctx.metrics[f'node{i}_failed'] = ret.get('nfail', 0)
    # When each failed write started and how long it took, relative to the
    # kill, and the slowest write: tells a write that blocked through the
    # outage from one that failed after the home was back.
    ctx.metrics[f'node{i}_fails'] = [
        [f[0], f[1], round(f[2] - t_kill, 2), f[3]] if len(f) >= 4 else f
        for f in ret.get('fails', [])[:5]]
    mw = ret.get('max_write_s') or [-1, 0.0, t_kill]
    ctx.metrics[f'node{i}_slowest_write'] = [mw[0], round(mw[1], 2),
                                             round(mw[2] - t_kill, 2)]
    ctx.metrics[f'node{i}_writer_end'] = round(
        (ret.get('t_end') or t_kill) - t_kill, 2)
    # The writer recovers: after its last error (a write or fsync that hit
    # the outage) at least one fsync succeeds.
    last_err = max([f[0] for f in ret.get('fails', [])] +
                   [k for k, _ in ret.get('fsync_fails', [])], default=-1)
    ok_after = [k for k, _ in ret.get('synced', []) if k > last_err]
    ctx.metrics[f'node{i}_fsync_failed'] = len(ret.get('fsync_fails', []))
    if not ok_after:
      unrecovered.append(f'node{i}: no fsync succeeded after its last error '
                         f'(seq {last_err}); fsync errors '
                         f'{ret.get("fsync_fails", [])[:5]}')
    # And the writer is not wedged: with the home back (the window runs
    # ~30 s past the remount), its appends go on and an fsync succeeds --
    # a write held through the outage that then failed at the end of the
    # window was the #1464 failure.
    if not [k for k, ts_ in ret.get('synced', []) if ts_ > t_back + 5.0]:
      unrecovered.append(f'node{i}: no fsync succeeded in the '
                         f'{round(ret.get("t_end", t_back) - t_back, 1)} s '
                         f'after the home was back')
  _loss_report(ctx, p, victim, {i: res[i]['ret'] for i in writers}, durable,
               t_kill)
  # Every writer's metrics first, then the verdict.
  ctx.check(not unrecovered, '; '.join(unrecovered))
  for i in writers + [victim]:
    check_records(ctx, i, p, durable, maybe, zeros_ok=True)


def _await_log(ctx, host, pattern, after, timeout):
  """Wait until `host`'s runtime log has a line matching `pattern` past byte
  offset `after`. Returns True if it appeared within `timeout` seconds."""
  path = ctx.cl.log_path(host, 'runtime')
  rx = re.compile(pattern)
  t0 = time.time()
  while time.time() - t0 < timeout:
    try:
      with open(path, 'rb') as f:
        f.seek(after)
        if rx.search(f.read().decode(errors='replace')):
          return True
    except OSError:
      pass
    time.sleep(1)
  return False


def _log_size(ctx, host):
  """Current byte size of `host`'s runtime log (0 if absent)."""
  try:
    return os.path.getsize(ctx.cl.log_path(host, 'runtime'))
  except OSError:
    return 0


@test('fsync_after_false_death', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_fsync_after_false_death(ctx):
  """#1440: a node declared dead that was never down lost nothing. node w
  writes a file whose pages hash over every node and does not fsync; w
  then loses contact with the file's home v (the hook cuts both
  directions) until it declares v dead, and the cut heals so v answers w's
  probe and REJOINS under the same incarnation -- its process never died.
  w's fsync after that must succeed (no byte was lost), and every byte must
  read back from every node. A death verdict that outlives the rejoin made
  that fsync EIO: the window opened before v was last heard from."""
  n = len(ctx.hosts)
  path = ctx.p('falsedeath')
  size = 32 * MiB  # 1 MiB pages: every node owns some, so the sync meets c
  ctx.ok(0, 'write_file', path=path, size=0, seed=0)
  v = inode_home(ctx, 0, path)
  if v is None or v >= n:
    raise TestUnsupported(f'inode number does not carry the home ({v})')
  w = c = [i for i in range(n) if i != v][0]
  ctx.note(f'file homed on node{v}: writer node{w} cut off from it')
  h = ctx.ok(w, 'open', path=path, flags='w')
  ctx.ok(w, 'fpwrite', h=h, off=0, length=size, seed=21, timeout=600)
  # Hand the bytes to the daemon now (a writeback cache would hold them in
  # the kernel until the fsync, opening the window after the rejoin).
  ctx.ok(w, 'push_dirty', h=h, timeout=600)
  vh, ch = ctx.hosts[v], ctx.hosts[c]
  marks = {ch: _log_size(ctx, ch), vh: _log_size(ctx, vh)}
  t0 = time.time()
  ctx.cl.partition(ch, [v])
  ctx.cl.partition(vh, [c])
  try:
    dead = _await_log(ctx, ch, rf'Node {v} \(.*marked as DEAD', marks[ch],
                      120)
    ctx.metrics['declared_dead_s'] = round(time.time() - t0, 1)
  finally:
    ctx.cl.heal(ch)
    ctx.cl.heal(vh)
  ctx.check(dead, f'node{c} never declared node{v} dead in 120 s')
  # Both ends held the other dead (the cut is symmetric); wait until each
  # has seen the other answer again -- a verdict still pending at the fsync
  # is a death nobody has ruled out yet, and fails it.
  for host, peer in ((ch, v), (vh, c)):
    back = _await_log(ctx, host, rf'node {peer} answered an? (liveness |'
                                 rf'indirect )?probe .{{1,4}} REJOINED',
                      marks[host], 120)
    ctx.check(back, f'{host} did not see node{peer} rejoin within 120 s of '
                    f'the heal')
  ctx.metrics['rejoined_s'] = round(time.time() - t0, 1)
  # A rejoin alone settles nothing: each end withdraws its verdict only
  # once the other's own process has stamped a message after it (#1440).
  # Without the fix no such line is ever logged; go on after 60 s.
  for host, peer in ((ch, v), (vh, c)):
    _await_log(ctx, host, rf'node {peer} rejoined and its own process .* '
                          rf'withdrawn', marks[host], 60)
  ctx.metrics['settled_s'] = round(time.time() - t0, 1)
  r = ctx.call(w, 'fsync', h=h, timeout=600)
  ctx.metrics['fsync'] = 'ok' if r.get('ok') else r.get('err')
  ctx.call(w, 'close', h=h)
  ctx.check(r.get('ok'), f'fsync after node{v} was held dead by node{c} and '
                         f'rejoined under the same process: {r.get("err")}; '
                         f'no node died, so nothing was lost')
  for i in range(n):
    got = ctx.ok(i, 'verify_file', path=path, size=size, seed=21,
                 timeout=600)
    ctx.check(got['ok'], f'node{i} reading the file back: {got}')


@test('fsync_after_held_dead_home_restarts', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800)
def t_fsync_after_held_dead_home_restarts(ctx):
  """#1440, the other direction: a death verdict about a process that really
  died must never be withdrawn. node w writes a file whose pages hash over
  every node, hands the bytes to its daemon and does not fsync; w is cut
  off from the file's home v until it declares v dead; v is then SIGKILLed
  and restarted while still cut off, and only then does the cut heal -- so
  w meets the new process first through the rejoin. w's fsync must fail
  with EIO (v's share of the unsynced pages died with it); if it reports
  success instead, every byte must read back."""
  import errno
  n = len(ctx.hosts)
  path = ctx.p('heldrestart')
  size = 32 * MiB
  ctx.ok(0, 'write_file', path=path, size=0, seed=0)
  v = inode_home(ctx, 0, path)
  if v is None or v >= n:
    raise TestUnsupported(f'inode number does not carry the home ({v})')
  w = [i for i in range(n) if i != v][0]
  ctx.note(f'file homed on node{v}: writer node{w} cut off from it')
  h = ctx.ok(w, 'open', path=path, flags='w')
  ctx.ok(w, 'fpwrite', h=h, off=0, length=size, seed=23, timeout=600)
  ctx.ok(w, 'push_dirty', h=h, timeout=600)
  vh, wh = ctx.hosts[v], ctx.hosts[w]
  mark = _log_size(ctx, wh)
  ctx.cl.partition(wh, [v])
  ctx.cl.partition(vh, [w])
  try:
    dead = _await_log(ctx, wh, rf'Node {v} \(.*marked as DEAD', mark, 120)
    ctx.check(dead, f'node{w} never declared node{v} dead in 120 s')
    ctx.cl.kill_fuse(vh)
    ctx.cl.kill_runtime(vh)
    ctx.cl.start_runtime(vh)
    ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
    ctx.cl.partition(vh, [w])  # the restarted daemon re-reads the hook
    time.sleep(3)
  finally:
    ctx.cl.heal(wh)
    ctx.cl.heal(vh)
  back = _await_log(ctx, wh, rf'node {v} answered an? (liveness |indirect )?'
                             rf'probe .{{1,4}} REJOINED', mark, 120)
  ctx.check(back, f'node{v} did not rejoin node{w} within 120 s of the heal')
  time.sleep(2)
  r = ctx.call(w, 'fsync', h=h, timeout=600)
  synced = bool(r.get('ok'))
  ctx.metrics['fsync'] = 'ok' if synced else r.get('err')
  ctx.call(w, 'close', h=h)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  ctx.check(synced or r.get('errno') == errno.EIO,
            f'fsync after node{v} restarted while held dead: '
            f'{r.get("err")}; expected EIO')
  if synced:
    got = ctx.ok(w, 'verify_file', path=path, size=size, seed=23,
                 timeout=600)
    ctx.check(got['ok'], f'fsync succeeded though node{v} died holding '
                         f'unsynced pages, and they are gone: {got}')


@test('data_available_while_page_owner_down', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800,
      needs_replication=True)
def t_data_failover(ctx):
  """Files whose names and inodes live on survivors stay fully readable and
  writable while the node holding some of their pages is down (the
  replication chimod's remote copies + core failover), and every change
  made meanwhile is on the returning node afterwards (handoff)."""
  n = len(ctx.hosts)

  def victim_for(root):
    rel = root[len(ctx.cl.mnt):]
    owners = {fs_dir_owner(d, n) for d in ['/'] + [
        '/' + '/'.join(rel.strip('/').split('/')[:k])
        for k in range(1, len(rel.strip('/').split('/')) + 1)]}
    # The files' inode homes too (FsInodeHomeFor hashes the file's path):
    # an inode homed on the victim is unavailable while it is down by
    # design, and its EIO is not the page failover this test is about.
    owners |= {fs_dir_owner(f'{rel}/f{k}', n) for k in range(8)}
    owners |= {fs_dir_owner(f'{rel}/n{k}', n) for k in range(3)}
    return next((i for i in range(n - 1, 0, -1) if i not in owners), None)

  # Try directory names until one leaves a node clear of the path (a fixed
  # name could leave none, and the test then passed having tested nothing).
  root, victim = None, None
  for k in range(64):
    cand = ctx.p(f'fo{k}')
    victim = victim_for(cand)
    if victim is not None:
      root = cand
      break
  if victim is None:
    raise TestUnsupported('every node owns part of every candidate path')
  ctx.ok(0, 'mkdir', path=root)
  size = 8 * MiB
  files = [f'{root}/f{k}' for k in range(8)]
  for k, p in enumerate(files):
    ctx.ok(0, 'write_file', path=p, size=size, seed=100 + k, fsync=True)
  vh = ctx.hosts[victim]
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  t_kill = time.time()
  time.sleep(3)
  survivors = [i for i in range(n) if i != victim]
  bad = []
  slowest = (0.0, None)
  for i in survivors:
    for k, p in enumerate(files):
      t0 = time.time()
      r = ctx.a(i).call('verify_file', timeout=OP_DEADLINE, path=p, size=size,
                        seed=100 + k)
      dt = time.time() - t0
      if dt > slowest[0]:
        slowest = (dt, (i, p.rsplit('/', 1)[-1], round(t0 - t_kill, 1)))
      if not (r.get('ok') and r['ret']['ok']):
        bad.append((i, p, r.get('err') or r.get('ret')))
  ctx.metrics['unreadable_while_down'] = len(bad)
  ctx.metrics['slowest_read_while_down_s'] = [round(slowest[0], 1),
                                              slowest[1]]
  ctx.check(not bad, f'{len(bad)} reads failed while node{victim} was down, '
                     f'e.g. {bad[:2]}')
  # Failover is bounded: the first reads of the dead owner's pages wait for
  # the cluster to declare it dead (the probe silence), then go to the
  # stand-in -- not for the network retry window on top (#1467: ~22 s).
  bound = int(ctx.cl.env_for_runtime_probe_silence()) + 8
  ctx.check(slowest[0] <= bound,
            f'a read while node{victim} was down took {slowest[0]:.1f} s '
            f'(bound {bound} s): {slowest[1]}')
  # Changes while it is down: new files and an overwrite.
  w = survivors[0]
  ctx.ok(w, 'write_file', path=files[0], size=size, seed=900, fsync=True)
  new = [f'{root}/n{k}' for k in range(3)]
  for k, p in enumerate(new):
    ctx.ok(w, 'write_file', path=p, size=3 * MiB, seed=950 + k, fsync=True)
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  want = [(files[0], size, 900)] + [(p, size, 100 + k)
                                    for k, p in enumerate(files) if k > 0]
  want += [(p, 3 * MiB, 950 + k) for k, p in enumerate(new)]
  stale = []
  for i in range(n):
    for p, sz, seed in want:
      r = ctx.call(i, 'verify_file', path=p, size=sz, seed=seed)
      if not (r.get('ok') and r['ret']['ok']):
        stale.append((i, p, r.get('err') or r.get('ret')))
  ctx.check(not stale, f'{len(stale)} reads wrong after node{victim} '
                       f'returned, e.g. {stale[:2]}')


@test('handoff_survives_successor_restart', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1800,
      needs_replication=True)
def t_handoff_successor_restart(ctx):
  """A node covering for a dead owner restarts before the owner returns:
  the changes it made meanwhile must still be handed back (the replication
  chimod's handoff log), not forgotten with its memory."""
  n = len(ctx.hosts)

  def pick_for(root):
    rel = root[len(ctx.cl.mnt):]
    owners = {fs_dir_owner(d, n) for d in ['/'] + [
        '/' + '/'.join(rel.strip('/').split('/')[:k])
        for k in range(1, len(rel.strip('/').split('/')) + 1)]}
    # The owner that goes down must hold none of the path's directories (it
    # stays down while the files are used); its successor, which covers for
    # it, is only down while nothing touches the path. Node 0 writes, so it
    # is neither.
    # Nor may either home one of the files' inodes (FsInodeHomeFor hashes
    # the file's path): an inode homed on a down node is unavailable by
    # design, and the rewrites below would fail EIO for that, not for the
    # hand-back this test is about.
    homes = {fs_dir_owner(f'{rel}/f{k}', n) for k in range(8)}
    return next(((v, (v + 1) % n) for v in range(n - 1, 0, -1)
                 if v not in owners and v not in homes and
                 (v + 1) % n not in homes and (v + 1) % n != 0), None)

  # The directory's owner depends on its name: try names until one leaves an
  # owner/successor pair clear of the path. A fixed name could leave none
  # (5 nodes) and the test then passed having tested nothing.
  root, pick = None, None
  for k in range(4096):  # 4 nodes: about one name in 300 will do
    cand = ctx.p(f'hs{k}')
    pick = pick_for(cand)
    if pick is not None:
      root = cand
      break
  if pick is None:
    raise TestUnsupported('no directory name under the test dir leaves an '
                          'owner/successor pair clear of the path')
  ctx.ok(0, 'mkdir', path=root)
  ctx.note(f'directory {root.rsplit("/", 1)[-1]}: node{pick[0]} goes down, '
           f'node{pick[1]} covers and restarts')
  victim, succ = pick
  size = 8 * MiB
  files = [f'{root}/f{k}' for k in range(8)]
  for k, p in enumerate(files):
    ctx.ok(0, 'write_file', path=p, size=size, seed=300 + k, fsync=True)
  vh, sh_ = ctx.hosts[victim], ctx.hosts[succ]
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  time.sleep(3)
  # Overwrite every file while the owner is down (some pages are the
  # victim's, now written at its successor).
  for k, p in enumerate(files):
    ctx.ok(0, 'write_file', path=p, size=size, seed=700 + k, fsync=True)
  # The successor crashes and comes back while the owner is still down.
  ctx.cl.kill_fuse(sh_)
  ctx.cl.kill_runtime(sh_)
  time.sleep(2)
  ctx.cl.start_runtime(sh_)
  ctx.check(ctx.cl.runtime_up(sh_), f'{sh_} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(sh_), f'{sh_} remount failed')
  ctx.cl.agents.pop(sh_, None)
  # Now the owner returns and must get the successor's changes.
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  stale = []
  for i in range(n):
    for k, p in enumerate(files):
      r = ctx.call(i, 'verify_file', path=p, size=size, seed=700 + k)
      if not (r.get('ok') and r['ret']['ok']):
        stale.append((i, p, r.get('err') or r.get('ret')))
  ctx.metrics['stale_after_return'] = len(stale)
  if stale:
    blob_info_notes(ctx, stale[0][1], stale[0][2])
  ctx.check(not stale, f'{len(stale)} reads wrong after node{victim} '
                       f'returned (node{succ} restarted meanwhile), '
                       f'e.g. {stale[:2]}')


@test('restart_with_slow_handback_peers', 'fault', min_nodes=4,
      redeploy_after=True, timeout=1200,
      needs_replication=True)
def t_restart_slow_handback_peers(ctx):
  """A node returns while every peer answers its hand-back pull late (a
  test hook, CLIO_TEST_HANDOFF_PULL_DELAY_MS: alive, probed fine, slower
  than the owner's bound). Its restart must not wait on them (#1285): the
  remount finishes in bounded time, no read returns the owner's pre-outage
  bytes while the pulls are out, and every change reaches it after."""
  n = len(ctx.hosts)

  def pick_for(root):
    rel = root[len(ctx.cl.mnt):]
    owners = {fs_dir_owner(d, n) for d in ['/'] + [
        '/' + '/'.join(rel.strip('/').split('/')[:k])
        for k in range(1, len(rel.strip('/').split('/')) + 1)]}
    homes = {fs_dir_owner(f'{rel}/f{k}', n) for k in range(8)}
    return next(((v, (v + 1) % n) for v in range(n - 1, 0, -1)
                 if v not in owners and v not in homes and
                 (v + 1) % n not in owners and (v + 1) % n not in homes and
                 (v + 1) % n != 0), None)

  root, pick = None, None
  for k in range(4096):  # 4 nodes: about one name in 300 will do
    cand = ctx.p(f'fz{k}')
    pick = pick_for(cand)
    if pick is not None:
      root = cand
      break
  if pick is None:
    raise TestUnsupported('no directory name leaves an owner/successor pair '
                          'clear of the path and its inodes')
  victim, succ = pick
  vh, sh_ = ctx.hosts[victim], ctx.hosts[succ]
  ctx.ok(0, 'mkdir', path=root)
  ctx.note(f'node{victim} goes down; every peer answers its pull 12 s late')
  size = 8 * MiB
  files = [f'{root}/f{k}' for k in range(8)]
  for k, p in enumerate(files):
    ctx.ok(0, 'write_file', path=p, size=size, seed=400 + k, fsync=True)
  # Every peer answers a hand-back pull 12 s late (test hook): alive and
  # probed fine, but slower than the returning owner's 5 s bound. Peers
  # are restarted with it before the owner goes down (a restart of a
  # covering node keeps its handoff log, #1130).
  cl = ctx.cl
  saved = dict(cl.extra_env)
  cl.extra_env['CLIO_TEST_HANDOFF_PULL_DELAY_MS'] = '12000'
  try:
    for i, h in enumerate(ctx.hosts):
      if i == victim:
        continue
      cl.kill_fuse(h)
      cl.stop_runtime(h)
      cl.start_runtime(h)
      ctx.check(cl.runtime_up(h), f'{h} runtime did not restart')
      ctx.check(cl.mount(h), f'{h} remount failed')
      cl.agents.pop(h, None)
  finally:
    cl.extra_env.clear()
    cl.extra_env.update(saved)
  cl.kill_fuse(vh)
  cl.kill_runtime(vh)
  time.sleep(3)
  for k, p in enumerate(files):
    ctx.ok(0, 'write_file', path=p, size=size, seed=800 + k, fsync=True)
  # Bring the victim back (without the hook): its Create asks live peers
  # that answer late, so its bounded wait must run out.
  t0 = time.time()
  cl.start_runtime(vh)
  ctx.check(cl.runtime_up(vh), f'{vh} runtime did not restart')
  mounted = cl.mount(vh, timeout=90)
  ctx.metrics['remount_s'] = round(time.time() - t0, 1)
  ctx.check(mounted, f'{vh} remount failed with slow peers '
                     f'({ctx.metrics["remount_s"]} s)')
  cl.agents.pop(vh, None)
  # Read at once from the victim: its owned blobs must not come back as
  # the pre-outage bytes while the late pulls are still out.
  early = []
  for k, p in enumerate(files):
    r = ctx.call(victim, 'verify_file', path=p, size=size, seed=800 + k)
    if not (r.get('ok') and r['ret']['ok']):
      early.append((p, r.get('err') or r.get('ret')))
  ctx.metrics['wrong_while_pulls_out'] = len(early)
  ctx.check(not early, f'{len(early)} reads on node{victim} wrong while its '
                       f'hand-back pulls were still out, e.g. {early[:2]}')
  time.sleep(5)
  stale = []
  for i in range(n):
    for k, p in enumerate(files):
      r = ctx.call(i, 'verify_file', path=p, size=size, seed=800 + k)
      if not (r.get('ok') and r['ret']['ok']):
        stale.append((i, p, r.get('err') or r.get('ret')))
  ctx.metrics['stale_after_pulls'] = len(stale)
  ctx.check(not stale, f'{len(stale)} reads wrong after the late pulls '
                       f'answered, e.g. {stale[:2]}')


def blob_info_notes(ctx, path, verdict):
  """Note every node's view (cte_search --blob-info) of the page blob a
  failed verify mismatched in, to tell a stale copy from a lost one."""
  mm = verdict.get('mismatch') if isinstance(verdict, dict) else None
  page = (mm or {}).get('offset', 0) // MiB
  # Re-read at once from every node: a transient window (a stale liveness
  # view routing to a restart-emptied copy) reads right again seconds later.
  off = (mm or {}).get('offset', 0)
  for i in range(len(ctx.hosts)):
    rv = ctx.a(i).call('read_hex', timeout=30, path=path, off=off, length=16)
    st = ctx.a(i).call('stat', timeout=30, path=path)
    ino = (st.get('ret') or {}).get('ino') if st.get('ok') else st.get('err')
    ctx.note(f'node{i} ino {ino} re-read @{off}: '
             f'{str(rv.get("ret") if rv.get("ok") else rv.get("err"))[:60]}')
  ino = ctx.ok(0, 'stat', path=path)['ino']
  tag = f'{ino >> 32}.{ino & 0xffffffff}'
  cl = ctx.cl
  for h in ctx.hosts:
    for flag in ('', ' --local'):
      _, out = sh(h, f'{cl.env_prefix()} {cl.bin_dir}/cte_search {tag} {page} '
                     f'--blob-info{flag} 2>&1 | grep -v INFO | tail -4',
                  timeout=60)
      ctx.note(f'{h} page {page} of {tag}{flag or " (owner)"}: '
               f'{out.strip()}')


@test('truncate_during_failover', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800,
      needs_replication=True)
def t_truncate_during_failover(ctx):
  """A file's home (which owns its size) is SIGKILLed; while it is down a
  survivor truncates the file (after failover takes the inode over) and
  appends a tail. When the home comes back it must not resurrect the old,
  larger size: every node sees the truncated size, the kept prefix and the
  new tail, and nothing of the old bytes past the cut."""
  n = len(ctx.hosts)
  MiB = 1 << 20
  p = ctx.p('shrink')
  ctx.ok(0, 'write_file', path=p, size=8 * MiB, seed=5, fsync=True)
  home = inode_home(ctx, 0, p)
  victim = home if home is not None and home < n else n - 1
  a = (victim + 1) % n
  vh = ctx.hosts[victim]
  ctx.note(f'home node{victim}; truncating from node{a}')
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  t0 = time.time()
  done = False
  while time.time() - t0 < 90:
    if ctx.call(a, 'truncate', path=p, size=1 * MiB)['ok']:
      done = True
      break
    time.sleep(2)
  ctx.metrics['truncate_after_s'] = round(time.time() - t0, 1)
  ctx.check(done, 'truncate never succeeded while the home was down '
                  '(no failover within 90 s)')
  # Two timed steps, so a hang names its half: the append, then the fsync.
  # Only the home merges appends (decision stream-standin-merge), so while
  # it is down an O_APPEND may report EIO at close -- allowed -- but must
  # return promptly (it used to block for 120 s), and the tail it wrote
  # stays queued and lands once the home is back (checked below).
  t_app = time.time()
  r = ctx.ok(a, 'sh', cmd=f'timeout 60 python3 -c "import os; '
                          f'fd=os.open({p!r}, os.O_WRONLY|os.O_APPEND); '
                          f'os.write(fd, b\'T\'*4096); os.close(fd)"')
  ctx.metrics['append_during_outage_s'] = round(time.time() - t_app, 1)
  ctx.metrics['append_during_outage_rc'] = r['rc']
  ctx.check(r['rc'] != 124 and time.time() - t_app < 30,
            f'append while the home is down hung (rc {r["rc"]}, '
            f'{time.time() - t_app:.0f} s): {r["err"][-300:]}')
  r = ctx.ok(a, 'sh', cmd=f'timeout 60 python3 -c "import os; '
                          f'fd=os.open({p!r}, os.O_RDONLY); os.fsync(fd); '
                          f'os.close(fd)"')
  ctx.check(r['rc'] != 124, f'fsync while the home is down hung over 60 s '
                            f'(rc {r["rc"]}): {r["err"][-300:]}')
  want = 1 * MiB + 4096
  for i in range(n):
    if i != victim:
      sz = ctx.ok(i, 'stat', path=p)['size']
      # The truncate is visible at once; the queued tail may not be yet.
      ctx.check(sz in (1 * MiB, want), f'node{i} sees size {sz} during '
                                       f'the outage, want {1 * MiB} or {want}')
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  # The queued tail merges once the home is back (staged appends retry
  # every 100 ms); give it a moment before the after-checks.
  t_back = time.time()
  while time.time() - t_back < 60:
    if all(ctx.ok(i, 'stat', path=p)['size'] == want for i in range(n)):
      break
    time.sleep(2)
  ctx.metrics['tail_landed_after_s'] = round(time.time() - t_back, 1)
  time.sleep(2)
  def tails():
    out = {}
    for i in range(n):
      out[i] = ctx.ok(i, 'sh', cmd=f'python3 -c "f=open({p!r},\'rb\');'
                                   f' f.seek({1 * MiB}); d=f.read(); '
                                   f'print(len(d), set(d)==set(b\'T\'))"'
                      )['out'].strip()
    return {i: t for i, t in out.items() if not t.endswith(f'{4096} True')}
  for i in range(n):
    sz = ctx.ok(i, 'stat', path=p)['size']
    ctx.check(sz == want, f'node{i} sees size {sz} after the home returned, '
                          f'want {want} (old size resurrected?)')
  bad = tails()
  if bad:
    # Stale on every node, or only where a cached copy was made before the
    # outage? And does it heal once the hand-back has had time to run?
    time.sleep(20)
    later = tails()
    ctx.check(False, f'bytes past the cut are not the 4096 x "T" tail: '
                     f'{bad} (writer node0, page-1 owner = home node{victim}'
                     f'?); 20 s later: {later or "all healed"}')
  v = ctx.ok(n - 1 if victim != n - 1 else 0, 'verify_file', path=p,
             size=1 * MiB, seed=5)
  ctx.check(not v['mismatch'], f'kept prefix damaged: {v["mismatch"]}')



@test('open_handle_survives_home_loss', 'fault', min_nodes=2,
      redeploy_after=True, timeout=1800,
      needs_replication=True)
def t_open_handle_home_loss(ctx):
  """A process keeps a file open on one node while the file's home (which
  holds the open handle's state and the file's size) is SIGKILLed. Through
  the SAME descriptor it keeps writing, fsyncs, stats and reads after
  failover, and closes it; once the home is back every node reads exactly
  what was written, before and after the loss."""
  n = len(ctx.hosts)
  MiB = 1 << 20
  p = ctx.p('held')
  ctx.ok(0, 'write_file', path=p, size=4 * MiB, seed=0, fsync=True)
  home = inode_home(ctx, 0, p)
  victim = home if home is not None and home < n else n - 1
  a = (victim + 1) % n
  ctx.note(f'home node{victim}; descriptor on node{a}')
  h = ctx.ok(a, 'open', path=p, flags='rw')
  ctx.ok(a, 'fpwrite', h=h, off=0, length=MiB, seed=1)
  ctx.ok(a, 'fsync', h=h)
  vh = ctx.hosts[victim]
  ctx.cl.kill_fuse(vh)
  ctx.cl.kill_runtime(vh)
  # One write and ONE fsync, never retried: a write-back error is reported
  # to one fsync only (as on Linux), so a retried fsync would succeed on
  # bytes that were lost.
  t0 = time.time()
  r = ctx.call(a, 'fpwrite', timeout=300, h=h, off=MiB, length=MiB, seed=1)
  ctx.check(r['ok'], f'write through the open descriptor after the home '
                     f'died: {r.get("err")}')
  r = ctx.call(a, 'fsync', timeout=300, h=h)
  ctx.metrics['write_fsync_after_loss_s'] = round(time.time() - t0, 1)
  ctx.check(r['ok'], f'fsync through the open descriptor after the home '
                     f'died: {r.get("err")}')
  r = ctx.call(a, 'fstat', timeout=60, h=h)
  ctx.check(r['ok'] and r['ret']['size'] == 4 * MiB,
            f'fstat after the home died: {r.get("err") or r.get("ret")}')
  for off, seed in ((0, 1), (MiB, 1), (2 * MiB, 0)):
    r = ctx.call(a, 'fpread_verify', timeout=60, h=h, off=off, length=MiB,
                 seed=seed)
    ctx.check(r['ok'] and r['ret'] is None,
              f'read at {off} through the open descriptor: '
              f'{r.get("err") or r.get("ret")}')
  r = ctx.call(a, 'close', timeout=60, h=h)
  ctx.check(r['ok'], f'close after the home died: {r.get("err")}')
  ctx.cl.start_runtime(vh)
  ctx.check(ctx.cl.runtime_up(vh), f'{vh} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(vh), f'{vh} remount failed')
  ctx.cl.agents.pop(vh, None)
  time.sleep(2)
  for i in range(n):
    g = ctx.ok(i, 'open', path=p, flags='r')
    for off, seed in ((0, 1), (MiB, 1), (2 * MiB, 0), (3 * MiB, 0)):
      mm = ctx.ok(i, 'fpread_verify', h=g, off=off, length=MiB, seed=seed)
      ctx.check(mm is None, f'node{i} after the home returned, bytes at '
                            f'{off}: {mm}')
    st = ctx.ok(i, 'fstat', h=g)
    ctx.check(st['size'] == 4 * MiB, f'node{i} size {st["size"]}')
    ctx.ok(i, 'close', h=g)


@test('xattrs_survive_crash', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_xattrs_survive_crash(ctx):
  """#1144: xattrs are metadata like modes and names and must survive a
  crash once set. Every node sets xattrs on 40 files (their records hash
  over every node), then every runtime is SIGKILLed and restarted; each
  xattr must read back from every node."""
  n = len(ctx.hosts)
  base = ctx.p('xa')
  ctx.ok(0, 'mkdir', path=base)
  want = {}
  for i in range(n):
    for k in range(40):
      p = f'{base}/n{i}_f{k}'
      ctx.ok(i, 'write_file', path=p, size=4096, seed=i * 100 + k,
             fsync=True)
      v = f'xa-{i}-{k}'.encode().hex()
      ctx.ok(i, 'setxattr', path=p, name='user.kind', value_hex=v)
      want[p] = v
  restart_cluster(ctx, crash=True)
  ctx.cl.agents.clear()
  lost = []
  for i in range(n):
    for p, v in sorted(want.items()):
      r = ctx.call(i, 'getxattr', path=p, name='user.kind', timeout=120)
      got = (r.get('ret') if r.get('ok') else f'err {r.get("errno")}')
      if got != v:
        lost.append((f'node{i}', p.rsplit('/', 1)[1], got))
  ctx.metrics['xattrs_lost'] = len(lost)
  ctx.check(not lost, f'{len(lost)} xattr reads wrong after a crash '
                      f'restart: {lost[:6]}')


@test('kill_between_free_and_wal', 'fault', min_nodes=1, redeploy_after=True,
      timeout=1800)
def t_kill_between_free_and_wal(ctx):
  """A daemon SIGKILLed right after a page delete freed its blocks (#1513)
  must not replay the page onto them: files fsynced after the restart keep
  their bytes once the stale file is deleted and its space reused."""
  cl, r = ctx.cl, ctx.dir
  size = 3 * MiB + 5
  a, b, c = f'{r}/kbfw_a', f'{r}/kbfw_b', f'{r}/kbfw_c'
  ctx.ok(0, 'write_file', path=a, size=size, seed=11, fsync=True)
  # Data pages only: every backend names them "<page>" or "<ino>.<page>".
  # Every node is armed: a page's owner may be any of them.
  for h in cl.hosts:
    cl.arm_kill_after_free(h, r'^([0-9]+[.])?[0-9]+$')
  try:
    # Truncating A deletes its pages; an owner dies inside the first one.
    # Detached, not through the agent: the truncate cannot finish once its
    # daemon is gone, and the restart below ends it.
    sh(ctx.hosts[0], f'nohup timeout {OP_DEADLINE} truncate -s 0 {a} '
                     '>/dev/null 2>&1 </dev/null &')
    t0 = time.time()
    while time.time() - t0 < 60 and all(cl.runtime_pid(h) for h in cl.hosts):
      time.sleep(0.5)
    ctx.check(not all(cl.runtime_pid(h) for h in cl.hosts),
              'the kill-after-free hook never fired')
  finally:
    for h in cl.hosts:
      cl.disarm_kill_after_free(h)
  restart_cluster(ctx, crash=True)
  ctx.ok(0, 'write_file', path=b, size=size, seed=33, fsync=True)
  ctx.check(ctx.ok(0, 'verify_file', path=b, size=size, seed=33)['ok'],
            'B wrong right after its fsync')
  ctx.ok(0, 'unlink', path=a)
  ctx.ok(0, 'write_file', path=c, size=size, seed=44, fsync=True)
  # Read B and C back from storage, not from a RAM-tier copy: a clobbered
  # durable copy only shows once the daemons restart.
  restart_cluster(ctx, crash=True)
  for p, s in ((b, 33), (c, 44)):
    ctx.check(ctx.ok(0, 'verify_file', path=p, size=size, seed=s)['ok'],
              f'{os.path.basename(p)} wrong after A was unlinked, C written '
              'and the daemons restarted: a page of A was replayed onto '
              'blocks that were freed and given to another file')


def _create_until_ok(ctx, i, path, secs):
  """Create `path` (O_EXCL) through node i, retrying for `secs`.
  @return (its inode number, seconds it took)"""
  t0 = time.time()
  while True:
    r = ctx.call(i, 'write_file', path=path, size=64, seed=1, flags='wcx',
                 fsync=False, timeout=OP_DEADLINE)
    if r.get('ok'):
      return ctx.ok(i, 'stat', path=path)['ino'], round(time.time() - t0, 1)
    ctx.check(time.time() - t0 < secs,
              f'node{i} created no file in {secs} s: {r.get("err")}')
    time.sleep(1)


def _restart_one(ctx, i):
  """SIGKILL node i's daemon and FUSE client and start them again."""
  cl, h = ctx.cl, ctx.hosts[i]
  cl.kill_fuse(h)
  cl.kill_runtime(h)
  _start_one(ctx, i)


def _start_one(ctx, i):
  cl, h = ctx.cl, ctx.hosts[i]
  cl.start_runtime(h)
  ctx.check(cl.runtime_up(h) is True, f'node{i} {h}: runtime did not start')
  ctx.check(cl.mount(h) is True, f'node{i} {h}: mount failed')
  cl.agents.pop(h, None)


def _all_distinct(ctx, inos):
  """Check that no two files of {path: inode} share an inode."""
  seen = {}
  for p, ino in inos.items():
    ctx.check(ino not in seen, f'{p} and {seen.get(ino)} have the same inode '
                               f'id {ino}')
    seen[ino] = p


@test('creates_after_restart_with_node_down', 'fault', min_nodes=3,
      redeploy_after=True, timeout=3000, needs_replication=True)
def t_creates_after_restart_with_node_down(ctx):
  """A node is restarted while another one is down: every other node takes
  its turn, so the owners of the system tags' names are among them. The node
  must create files at once, not only when the other is back. It is then
  restarted several times with creates in between, and no inode id may be
  used twice (#1595)."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  inos = {}
  for k in range(3):
    inos[f'{ctx.dir}/first{k}'], _ = _create_until_ok(
        ctx, home, f'{ctx.dir}/first{k}', 10)
  for down in (i for i in range(n) if i != home):
    ctx.note(f'node{down} down while node{home} restarts')
    via = next(i for i in range(n) if i not in (home, down))
    cl.kill_fuse(ctx.hosts[home])
    cl.kill_runtime(ctx.hosts[home])
    cl.kill_fuse(ctx.hosts[down])
    cl.kill_runtime(ctx.hosts[down])
    _start_one(ctx, home)
    for k in range(3):
      p = f'{ctx.dir}/down{down}_{k}'
      inos[p], took = _create_until_ok(ctx, home, p, 60)
      ctx.metrics[f'node{down}_down_create{k}_s'] = took
    _start_one(ctx, down)
    p = f'{ctx.dir}/via{via}_{down}'
    inos[p], _ = _create_until_ok(ctx, via, p, 60)
  for r in range(4):
    _restart_one(ctx, home)
    for k in range(20):
      p = f'{ctx.dir}/again{r}_{k}'
      inos[p], _ = _create_until_ok(ctx, home, p, 60)
  _all_distinct(ctx, inos)
  for i in range(n):
    got = {p: ctx.ok(i, 'stat', path=p)['ino'] for p in inos}
    ctx.check(got == inos, f'node{i} sees other inodes than at creation')


def _missing_or_down(ctx, i, path):
  """What a stat of `path`, which does not exist, says through node i."""
  r = ctx.call(i, 'stat', path=path, timeout=OP_DEADLINE)
  ctx.check(not r.get('ok'), f'{path} exists')
  return 'down' if 'EHOSTDOWN' in str(r['err']) or \
      'Host is down' in str(r['err']) else str(r['err'])


def _reads_while_unchecked(ctx, home, dirs):
  """Node `home` does not know the volume's version yet: what exists is
  served, and what it does not have is "Host is down", not "no such file".
  @return how many directories said so"""
  down = 0
  for d in dirs:
    ctx.ok(home, 'verify_file', path=f'{d}/f', size=64, seed=1)
    says = _missing_or_down(ctx, home, f'{d}/none')
    ctx.check(says == 'down' or 'ENOENT' in says, f'{d}/none: {says}')
    down += says == 'down'
  return down


@test('creates_recover_when_lookup_failed', 'fault', min_nodes=3,
      redeploy_after=True, timeout=3000, needs_replication=True)
def t_creates_recover(ctx):
  """The restarted node's log says nothing about the volume (test hook), and
  another node is down. First as on the first start after an upgrade, when no
  node's log does: if the one that is down owns the system tag's name, the
  node can know neither the volume's version nor its earlier reservation. It
  must serve what it has, refuse changes, and take them again by itself once
  the other node is back. Then with the other nodes' logs: any of them can
  answer, and nothing may be refused (#1595, #1602)."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  inos, refused, says_down = {}, {'1': 0, '2': 0}, 0
  dirs = [f'{ctx.dir}/d{k}' for k in range(12)]
  for d in dirs:
    ctx.ok(home, 'makedirs', path=d)
    ctx.ok(home, 'write_file', path=f'{d}/f', size=64, seed=1, fsync=True)
    inos[f'{d}/f'] = ctx.ok(home, 'stat', path=f'{d}/f')['ino']
  for hook, down in [(k, i) for k in '12' for i in range(n) if i != home]:
    for i in (home, down):
      cl.kill_fuse(ctx.hosts[i])
      cl.kill_runtime(ctx.hosts[i])
    cl.extra_env['CLIO_TEST_IGNORE_LOCAL_SYS_TAGS'] = hook
    try:
      _start_one(ctx, home)
    finally:
      cl.extra_env.pop('CLIO_TEST_IGNORE_LOCAL_SYS_TAGS')
    time.sleep(20)  # until it knows that the other node is down
    p = f'{ctx.dir}/early{hook}{down}'
    r = ctx.call(home, 'write_file', path=p, size=64, seed=1, flags='wcx',
                 timeout=OP_DEADLINE)
    ctx.metrics[f'hook{hook}_node{down}_down'] = \
        'created' if r.get('ok') else r['err']
    if r.get('ok'):
      inos[p] = ctx.ok(home, 'stat', path=p)['ino']
    else:
      refused[hook] += 1
      says_down += _reads_while_unchecked(ctx, home, dirs)
    _start_one(ctx, down)
    p = f'{ctx.dir}/back{hook}{down}'
    inos[p], took = _create_until_ok(ctx, home, p, 60)
    ctx.metrics[f'hook{hook}_node{down}_back_create_s'] = took
    for d in dirs:
      ctx.check('ENOENT' in _missing_or_down(ctx, home, f'{d}/none'),
                f'{d}/none is still unknown')
  _all_distinct(ctx, inos)
  ctx.metrics.update(refused=str(refused), says_down=says_down)
  ctx.check(refused['1'] > 0, 'no node that was down owned the tag\'s name: '
                              'the test checked nothing')
  ctx.check(refused['2'] == 0, 'changes refused although a live node knows '
                               'the volume')


@test('newer_node_stops_the_others', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_newer_node_stops_the_others(ctx):
  """One node is restarted with a build of a newer volume format (test
  hook). The others could misread what it writes: they must stop serving,
  reads as well, and say why (#1602)."""
  cl, n, new = ctx.cl, len(ctx.hosts), 1
  ctx.ok(0, 'write_file', path=ctx.p('f'), size=4096, seed=1, fsync=True)
  sizes = _runtime_log_sizes(ctx)
  cl.extra_env['CLIO_TEST_VOLUME_VERSION'] = '99'
  try:
    _restart_one(ctx, new)
  finally:
    cl.extra_env.pop('CLIO_TEST_VOLUME_VERSION')
  t0 = time.time()
  for i in (i for i in range(n) if i != new):
    for op, kw in (('stat', {}), ('verify_file', dict(size=4096, seed=1)),
                   ('listdir', {}),
                   ('write_file', dict(size=64, seed=2, flags='wcx'))):
      p = {'listdir': ctx.dir, 'write_file': ctx.p(f'new{i}')}.get(
          op, ctx.p('f'))
      while ctx.call(i, op, path=p, timeout=OP_DEADLINE, **kw).get('ok'):
        ctx.check(op != 'write_file' and time.time() - t0 < 60,
                  f'node{i} still serves {op}')
        time.sleep(1)
    h = ctx.hosts[i]
    said = sh(h, f'tail -c +{sizes[h] + 1} {cl.run_dir}/logs/{h}.runtime.log '
                 f'| grep -c "written by a newer build"')[1].strip()
    ctx.check(said != '0', f'node{i} does not say why')
  ctx.metrics['stopped_after_s'] = round(time.time() - t0, 1)


@test('nodes_started_a_minute_apart', 'fault', min_nodes=3,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_nodes_started_a_minute_apart(ctx):
  """Every node is stopped, and they are started a minute apart: first with
  their stores, then as a new volume. Each must come up, find every file and
  create new ones, and no inode id may be used twice (#1602)."""
  cl, n = ctx.cl, len(ctx.hosts)
  for wipe in (False, True):
    inos = {}
    if not wipe:
      _create_everywhere(ctx, 'before', inos)
    parallel(cl.kill_fuse, ctx.hosts)
    parallel(cl.kill_runtime, ctx.hosts)
    if wipe:
      parallel(cl.wipe, ctx.hosts)
    for i, h in enumerate(ctx.hosts):
      time.sleep(60 if i else 0)
      cl.start_runtime(h)
    ctx.check(all(parallel(cl.runtime_up, ctx.hosts)), 'a runtime did not '
                                                       'start')
    ctx.check(all(m is True for m in parallel(cl.mount, ctx.hosts)),
              'mount failed')
    cl.agents.clear()
    t0 = time.time()
    if wipe:
      ctx.ok(0, 'makedirs', path=ctx.dir)
    for i in range(n):
      got = {p: ctx.ok(i, 'stat', path=p)['ino'] for p in inos}
      ctx.check(got == inos, f'node{i} sees other inodes than before')
    _create_everywhere(ctx, 'after', inos)
    _all_distinct(ctx, inos)
    ctx.metrics[f'{"new" if wipe else "old"}_volume_s'] = \
        round(time.time() - t0, 1)


@test('emptied_while_node_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_emptied_while_node_down(ctx):
  """A node comes back with an empty store while another one is down. For
  every file that existed it may say what is wrong, but not that there is no
  such file: a program would then create it again (#1602, #1606)."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  gone = {}
  for down in (i for i in range(n) if i != home):
    files = []
    for k in range(24):
      d = f'{ctx.dir}/e{down}_{k}'
      ctx.ok(k % n, 'makedirs', path=d)
      ctx.ok(k % n, 'write_file', path=f'{d}/f', size=64, seed=k, fsync=True)
      files.append(f'{d}/f')
    for i in (home, down):
      cl.kill_fuse(ctx.hosts[i])
      cl.kill_runtime(ctx.hosts[i])
    cl.wipe(ctx.hosts[home])
    cl.start_runtime(ctx.hosts[home])
    ctx.check(cl.runtime_up(ctx.hosts[home]) is True, 'runtime did not start')
    via = next(i for i in range(n) if i not in (home, down))
    for when in ('at once', '30 s later'):
      said = [str(r.get('err')) for r in (
          ctx.call(via, 'stat', path=p, timeout=OP_DEADLINE) for p in files)
              if not r.get('ok')]
      ctx.note(f'node{down} down, {when}: {len(said)} of {len(files)} not '
               f'readable, {sorted(set(said))}')
      gone[f'node{down} down, {when}'] = sum('ENOENT' in e for e in said)
      time.sleep(30 if when == 'at once' else 0)
    cl.start_runtime(ctx.hosts[down])
    ctx.check(cl.runtime_up(ctx.hosts[down]) is True, 'runtime did not start')
    time.sleep(5)
    ctx.check(all(m is True for m in parallel(
        cl.mount, [ctx.hosts[home], ctx.hosts[down]])), 'mount failed')
    for i in (home, down):
      cl.agents.pop(ctx.hosts[i], None)
  ctx.metrics['no_such_file'] = str(gone)
  ctx.check(not any(gone.values()),
            f'existing files called missing: {gone}')


@test('neighbour_of_emptied_node_creates', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_neighbour_of_emptied_node(ctx):
  """A node lost its store once. The next one, which has the copies of its
  records, did not: after a restart, and with a third node down, it must still
  create files in directories that have none yet (#1602)."""
  cl, n, lost = ctx.cl, len(ctx.hosts), 1
  neighbour, down = lost + 1, (lost + 2) % n
  h, size = ctx.hosts[lost], _log_size(ctx, ctx.hosts[lost])
  _take_down(ctx, lost)
  cl.wipe(h)
  _bring_back(ctx, lost)
  ctx.check(_await_log(ctx, h, r'came back with an empty store', size, 60),
            'the node does not say that it lost its store')
  # Made now, so that the emptied node has the copies of what the node that
  # goes down holds of them. Their homes have never looked for an entry.
  dirs = [f'{cl.mnt}/{ctx.name}_d{k}' for k in range(32)]
  for d in dirs:
    ctx.ok(lost, 'mkdir', path=d)
  mine = [d for d in dirs if inode_home(ctx, lost, d) == neighbour]
  ctx.check(mine, f'no directory is homed on node{neighbour}')
  _take_down(ctx, neighbour)
  _bring_back(ctx, neighbour)
  via = ctx.hosts[neighbour]
  size = _log_size(ctx, via)
  _take_down(ctx, down)
  ctx.check(_await_log(ctx, via, rf'Node {down} \(.*marked as DEAD', size, 120),
            f'node{down} was never held dead')
  errs = []
  for d in mine:
    r = ctx.call(neighbour, 'write_file', path=f'{d}/f', size=64, seed=1,
                 fsync=True, timeout=OP_DEADLINE)
    if not r.get('ok'):
      errs.append(str(r.get('err'))[:60])
  ctx.metrics['failed'] = f'{len(errs)} of {len(mine)}'
  _bring_back(ctx, down)
  ctx.check(not errs, f'{len(errs)} of {len(mine)} creates failed: '
                      f'{sorted(set(errs))[:3]}')
  for d in dirs:
    ctx.ok(0, 'rmtree', path=d)


@test('emptied_node_before_it_knows', 'fault', min_nodes=3,
      redeploy_after=True, timeout=2400, needs_replication=True)
def t_emptied_before_it_knows(ctx):
  """A node comes back with an empty store while another one is down, and
  cannot learn the volume's version (test hook: nobody's log has it, and the
  one that is down owns the system tag's name). Until it knows, it must not
  say "no such file" for a file that exists. It serves everything again once
  the other node is back (#1602)."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  h, unchecked = ctx.hosts[home], 0
  for down in (i for i in range(n) if i != home):
    via = next(i for i in range(n) if i not in (home, down))
    files = [f'{ctx.dir}/b{down}_{k}/f' for k in range(24)]
    for k, p in enumerate(files):
      ctx.ok(k % n, 'makedirs', path=os.path.dirname(p))
      ctx.ok(k % n, 'write_file', path=p, size=64, seed=k, fsync=True)
    sizes = _runtime_log_sizes(ctx)
    for i in (home, down):
      _take_down(ctx, i)
    cl.wipe(h)
    cl.extra_env['CLIO_TEST_IGNORE_LOCAL_SYS_TAGS'] = '1'
    try:
      cl.start_runtime(h)
    finally:
      cl.extra_env.pop('CLIO_TEST_IGNORE_LOCAL_SYS_TAGS')
    ctx.check(cl.runtime_up(h) is True, 'runtime did not start')
    # It says so only once the node that is down counts as dead.
    said, t0 = '0', time.time()
    while said == '0' and time.time() - t0 < 40:
      time.sleep(1)
      said = sh(h, f'tail -c +{sizes[h] + 1} {cl.run_dir}/logs/'
                   f'{h}.runtime.log '
                   f'| grep -c "has no record of the volume"')[1].strip()
    if said != '0':
      unchecked += 1
      errs = [str(r.get('err')) for r in (
          ctx.call(via, 'stat', path=p, timeout=OP_DEADLINE) for p in files)
              if not r.get('ok')]
      ctx.metrics[f'node{down}_down'] = f'{len(errs)} of {len(files)} failed'
      ctx.check(not any('ENOENT' in e for e in errs),
                f'existing files called missing: {errs[:3]}')
    cl.start_runtime(ctx.hosts[down])
    ctx.check(cl.runtime_up(ctx.hosts[down]) is True, 'runtime did not start')
    ctx.check(all(m is True for m in parallel(
        cl.mount, [h, ctx.hosts[down]])), 'mount failed')
    for i in (home, down):
      cl.agents.pop(ctx.hosts[i], None)
    for i in range(n):
      for k, p in enumerate(files):
        ctx.ok(i, 'verify_file', path=p, size=64, seed=k)
    _create_until_ok(ctx, home, f'{ctx.dir}/after{down}', 60)
  ctx.check(unchecked > 0, 'the node always knew the version: the test '
                           'checked nothing')


@test('emptied_home_keeps_names', 'fault', min_nodes=3, redeploy_after=True,
      timeout=2400, needs_replication=True)
def t_emptied_home_keeps_names(ctx):
  """The home of "/" comes back with an empty store while the node with its
  copies is down, and meanwhile names are made: in "/", in directories that
  existed, and those directories again. Each may fail. Once the copies are
  back, "/" and every directory must have all they had, and what was made
  (#1602)."""
  cl, n, home, holder, via = ctx.cl, len(ctx.hosts), 1, 2, 0
  dirs = [f'{ctx.dir}/k{k}' for k in range(24)]
  tops = [f'{cl.mnt}/{ctx.name}_top{k}' for k in range(4)]
  for k, d in enumerate(dirs):
    ctx.ok(k % n, 'makedirs', path=d)
    ctx.ok(k % n, 'write_file', path=f'{d}/f', size=64, seed=k, fsync=True)
  for k, p in enumerate(tops):
    ctx.ok(k % n, 'write_file', path=p, size=64, seed=k, fsync=True)
  for i in (home, holder):
    _take_down(ctx, i)
  cl.wipe(ctx.hosts[home])
  cl.start_runtime(ctx.hosts[home])
  ctx.check(cl.runtime_up(ctx.hosts[home]) is True, 'runtime did not start')
  time.sleep(20)  # until the holder counts as down
  made, errs = [], {}
  for d in [cl.mnt] + dirs:
    if d != cl.mnt:
      ctx.call(via, 'mkdir', path=d, timeout=OP_DEADLINE)
    p = f'{d}/{ctx.name}_new'
    r = ctx.call(via, 'write_file', path=p, size=64, seed=7, fsync=True,
                 timeout=OP_DEADLINE)
    if r.get('ok'):
      made.append(p)
    else:
      e = str(r.get('err'))[:40]
      errs[e] = errs.get(e, 0) + 1
  ctx.metrics['made_meanwhile'] = f'{len(made)} of {len(dirs) + 1}, {errs}'
  cl.start_runtime(ctx.hosts[holder])
  ctx.check(cl.runtime_up(ctx.hosts[holder]) is True, 'runtime did not start')
  time.sleep(10)
  back = [ctx.hosts[home], ctx.hosts[holder]]
  ctx.check(all(m is True for m in parallel(cl.mount, back)), 'mount failed')
  for h in back:
    cl.agents.pop(h, None)
  ctx.note(f'"/" now: {ctx.ok(via, "listdir", path=cl.mnt)}')
  lost = []
  for i in range(n):
    old = [(f'{d}/f', k) for k, d in enumerate(dirs)]
    for p, seed in old + list(zip(tops, range(4))) + [(p, 7) for p in made]:
      r = ctx.call(i, 'verify_file', path=p, size=64, seed=seed,
                   timeout=OP_DEADLINE)
      if not r.get('ok'):
        lost.append(f'node{i} {p}: {r.get("err")}')
  ctx.check(not lost, f'{len(lost)} reads of {n * (len(dirs) + 4)} old and '
                      f'{n * len(made)} new files failed: {lost[:3]}')
  for p in tops + [p for p in made if os.path.dirname(p) == cl.mnt]:
    ctx.call(via, 'unlink', path=p)


@test('emptied_home_without_copies', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200)
def t_emptied_home_without_copies(ctx):
  """Without second copies a node loses its disk: its share is gone. With all
  nodes up nothing may wait for copies that cannot exist: a lost name gives
  an error at once, can be removed and made again, and the log says so. What
  the other nodes hold stays (#1602)."""
  cl, n, home = ctx.cl, len(ctx.hosts), 1
  if cl.replication != 'none':
    raise TestUnsupported('needs --replication none')
  files = [f'{ctx.dir}/n{k}/f' for k in range(24)]
  for k, p in enumerate(files):
    ctx.ok(k % n, 'makedirs', path=os.path.dirname(p))
    ctx.ok(k % n, 'write_file', path=p, size=64, seed=k, fsync=True)
  h, size = ctx.hosts[home], _runtime_log_sizes(ctx)[ctx.hosts[home]]
  _take_down(ctx, home)
  cl.wipe(h)
  cl.start_runtime(h)
  ctx.check(cl.runtime_up(h) is True, 'runtime did not start')
  t0 = time.time()
  ctx.check(cl.mount(h) is True, 'mount failed')
  cl.agents.pop(h, None)
  ctx.metrics['mount_s'] = round(time.time() - t0, 1)
  time.sleep(15)  # until every node has answered
  seen, slowest = {}, 0.0
  for p in files:
    t0 = time.time()
    r = ctx.call(0, 'stat', path=p, timeout=OP_DEADLINE)
    slowest = max(slowest, time.time() - t0)
    e = 'ok' if r.get('ok') else str(r.get('err'))[:20]
    seen[e] = seen.get(e, 0) + 1
  ctx.metrics['old_files'], ctx.metrics['slowest_stat_s'] = (str(seen),
                                                             round(slowest, 1))
  ctx.note(f'"/" now: {ctx.ok(0, "listdir", path=cl.mnt)}')
  ctx.check('EHOSTDOWN' not in str(seen), f'waits for a node that is up: '
                                          f'{seen}')
  ctx.check(slowest < 20, f'a lost name took {slowest:.0f} s')
  said = sh(h, f'tail -c +{size + 1} {cl.run_dir}/logs/{h}.runtime.log '
               f'| grep -c "an empty store"')[1].strip()
  ctx.check(said != '0', 'the log does not say that the store was lost')
  for k, p in enumerate(files):  # the way out: remove and make again
    d = os.path.dirname(p)
    if ctx.call(0, 'stat', path=p, timeout=OP_DEADLINE).get('ok'):
      continue
    ctx.call(0, 'unlink', path=p, timeout=OP_DEADLINE)
    ctx.ok(0, 'makedirs', path=d)
    _create_until_ok(ctx, 0, f'{d}/again', 30)
    for i in range(n):
      ctx.ok(i, 'verify_file', path=f'{d}/again', size=64, seed=1)


@test('first_start_with_node_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200)
def t_first_start_with_node_down(ctx):
  """A new volume starts for the first time while one node is down. It must
  not take files before every node can be asked, say which node is missing,
  and go on by itself when that node starts (#1602)."""
  cl, n = ctx.cl, len(ctx.hosts)
  down, up = ctx.hosts[n - 1], ctx.hosts[:n - 1]
  for h in ctx.hosts:
    cl.kill_fuse(h)
  for h in ctx.hosts:
    cl.kill_runtime(h)
  for h in ctx.hosts:
    cl.wipe(h)
    cl.agents.pop(h, None)
  sizes = _runtime_log_sizes(ctx)
  parallel(lambda h: cl.start_runtime(h, fresh=True), up)
  ctx.check(all(u is True for u in parallel(cl.runtime_up, up)),
            'the nodes that are there did not start')
  t0 = time.time()
  mounted = cl.mount(up[0], timeout=60)
  ctx.metrics['mount_with_node_down'] = (f'{mounted is True} after '
                                         f'{time.time() - t0:.0f} s')
  said = sh(up[0], f'tail -c +{sizes[up[0]] + 1} '
                   f'{cl.run_dir}/logs/{up[0]}.runtime.log '
                   f'| grep "Nodes that are down: {n - 1} (" | tail -1')[1]
  ctx.note(f'the log says: {said.strip()[-300:]}')
  if mounted is True:
    r = ctx.call(0, 'write_file', path=f'{cl.mnt}/{ctx.name}_early', size=64,
                 seed=1, fsync=True, timeout=OP_DEADLINE)
    ctx.metrics['create_with_node_down'] = str(r.get('ok') or r.get('err'))
  else:
    ctx.check(said.strip() != '', 'no message names the missing node')
  cl.start_runtime(down, fresh=True)
  ctx.check(cl.runtime_up(down) is True, 'the last node did not start')
  for h in ctx.hosts:
    cl.kill_fuse(h)
  ctx.check(all(m is True for m in parallel(cl.mount, ctx.hosts)),
            'mount failed with all nodes there')
  for h in ctx.hosts:
    cl.agents.pop(h, None)
  p = f'{cl.mnt}/{ctx.name}_f'
  _create_until_ok(ctx, 0, p, 60)
  for i in range(n):
    ctx.ok(i, 'verify_file', path=p, size=64, seed=1)


@test('old_copy_stays_old', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1800, needs_replication=True)
def t_old_copy_stays_old(ctx):
  """A node restarts while the one with its copies is down, and files are
  deleted, cut and rewritten meanwhile. When the copies come back they are
  older: nothing deleted may return, and nothing may get its old size or
  bytes back (#1602). Half of the files are changed without a look at them
  before. What the node remembers about its copies must be gone once they are
  up to date."""
  _older_copies_come_back(ctx, restart_owner=False)


@test('missed_deletes_outlive_restart', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1800, needs_replication=True)
def t_missed_deletes_outlive_restart(ctx):
  """As old_copy_stays_old, but the node that made the changes restarts once
  more before the older copies come back: it must still know what they lack
  (#1602)."""
  _older_copies_come_back(ctx, restart_owner=True)


def _older_copies_come_back(ctx, restart_owner):
  """See old_copy_stays_old. restart_owner: kill and restart the node that
  made the changes while the node with the copies is still away."""
  n, home, holder, via, size = len(ctx.hosts), 1, 2, 0, 64 * 1024
  files = [f'{ctx.dir}/d{k}/f' for k in range(64)]
  for k, p in enumerate(files):
    ctx.ok(k % n, 'makedirs', path=os.path.dirname(p))
    ctx.ok(k % n, 'write_file', path=p, size=size, seed=k, fsync=True)
  for i in (home, holder):
    _take_down(ctx, i)
  _bring_back(ctx, home)
  want, done = {}, {'unlink': 0, 'truncate': 0, 'write_file': 0}
  for k, p in enumerate(files):
    want[p] = (size, k)
    op, args, after = [
        ('unlink', {}, None), ('truncate', {'size': 100}, (100, k)),
        ('write_file', {'size': 200, 'seed': k + 100}, (200, k + 100)),
        ('stat', {}, (size, k))][k % 4]
    if k < len(files) // 2:
      ctx.call(via, 'stat', path=p, timeout=OP_DEADLINE)
    r = ctx.call(via, op, path=p, timeout=OP_DEADLINE, **args)
    if op != 'stat' and not r.get('ok'):
      want.pop(p)  # it may or may not have happened
      continue
    want[p] = after
    if op != 'stat':
      done[op] += 1
    if k < len(files) // 2:
      ctx.call(via, 'stat', path=p, timeout=OP_DEADLINE)
  ctx.metrics['changed'] = str(done)
  ctx.check(all(done.values()), f'some kind of change never worked: {done}')
  before = ctx.cl.copy_lists(ctx.hosts[home]).get(home, {})
  ctx.check(before.get('missed', 0) > 0,
            f'the restarted node lists no change its copies missed: {before}')
  if restart_owner:
    # Only what was synced has to outlive a kill.
    paths = [d for p in files for d in (p, os.path.dirname(p))]
    ctx.ok(via, 'sh', cmd=f'for p in {" ".join(paths)}; do '
                          '[ ! -e $p ] || sync $p || exit 1; done')
    before = ctx.cl.copy_lists(ctx.hosts[home]).get(home, {})
    _take_down(ctx, home)
    _bring_back(ctx, home)
    kept = ctx.cl.copy_lists(ctx.hosts[home]).get(home, {})
    ctx.metrics['missed_after_restart'] = f'{before} -> {kept}'
    ctx.check(kept.get('missed', 0) >= before.get('missed', 0),
              f'the restart lost missed changes: {before} -> {kept}')
  _bring_back(ctx, holder)
  time.sleep(15)
  for i in range(n):
    for p, w in want.items():
      if w is None:
        r = ctx.call(i, 'stat', path=p, timeout=OP_DEADLINE)
        ctx.check('ENOENT' in str(r.get('err')),
                  f'node{i}: deleted {p} is back: {r}')
      else:
        ctx.ok(i, 'verify_file', path=p, size=w[0], seed=w[1])
  after = _await_no_missed(ctx, 150)
  # Files that come and go must leave nothing behind on the restarted node.
  for k in range(300):
    p = f'{ctx.dir}/d{k % 8}/churn{k}'
    ctx.ok(via, 'write_file', path=p, size=4096, seed=k, fsync=k % 10 == 0)
    ctx.ok(via, 'unlink', path=p)
  churned = _await_no_missed(ctx, 150)
  ctx.metrics['copy_lists'] = (f'{before} -> {after.get(home)} -> after 300 '
                               f'more files {churned.get(home)}')


def _await_no_missed(ctx, timeout):
  """Wait until no copy lacks a change its owner knows of.
  @return {container: its lists}"""
  t0, lists = time.time(), {}
  while time.time() - t0 < timeout:
    lists = ctx.cl.copy_lists(ctx.hosts[0])
    if len(lists) == len(ctx.hosts) and not any(
        s['missed'] for s in lists.values()):
      return lists
    time.sleep(2)
  ctx.check(False, f'copies still lack changes after {timeout} s: {lists}')
  return lists


# Size tests (#1690): files homed on one node grow in steps, an fsync after
# each, and every node must see all of it after that node was down.
_SZ_STEP = 64 * 1024
_SZ_STEPS = 5


def _take_down(ctx, i):
  """SIGKILL node i's daemons."""
  ctx.cl.kill_fuse(ctx.hosts[i])
  ctx.cl.kill_runtime(ctx.hosts[i])


def _bring_back(ctx, i, reboot=False):
  """Restart node i on its own state and mount it. `reboot`: as after a
  reboot, where the node keeps only what a commit covers."""
  h = ctx.hosts[i]
  if reboot:
    ctx.cl.extra_env['CLIO_TEST_BOOT_ID'] = f'reboot-{time.time()}'
  try:
    ctx.cl.start_runtime(h)
  finally:
    ctx.cl.extra_env.pop('CLIO_TEST_BOOT_ID', None)
def _cut_bytes_seen(ctx, nodes, files, hole, size):
  """Read the hole of every (seed, path) in `files` on each of `nodes`.
  Returns (wrong, refused), both {seed: {node: what}}: `wrong` has a size
  other than `size` or bytes that are not zeros, `refused` a failed call."""
  wrong, refused = {}, {}
  for i in nodes:
    for k, p in files:
      r = ctx.call(i, 'stat', path=p, timeout=120)
      if not r.get('ok'):
        refused.setdefault(k, {})[i] = f'stat: {r.get("err", "HANG")}'
        continue
      if r['ret']['size'] != size:
        wrong.setdefault(k, {})[i] = f'size {r["ret"]["size"]}'
      for o in range(hole[0], hole[1], 256 * 1024):
        r = ctx.call(i, 'read_hex', path=p, off=o, length=64, timeout=120)
        if not r.get('ok'):
          refused.setdefault(k, {})[i] = f'read at {o}: {r.get("err", "HANG")}'
          break
        if int(r['ret'] or '0', 16):
          wrong.setdefault(k, {})[i] = f'bytes at {o}'
          break
  return wrong, refused


def _check_hole_owner_down(ctx, owner, files, hole, size):
  """Kill node `owner`, read the holes of `files` on the others, bring it
  back and read them on every node. While it is down its stand-in cannot tell
  a hole from a page it was never sent, so EIO is a right answer then (rc 63);
  other bytes than zeros never are."""
  n = len(ctx.hosts)
  ctx.cl.kill_runtime(ctx.hosts[owner])
  wrong, refused = _cut_bytes_seen(ctx, [i for i in range(n) if i != owner],
                                   files, hole, size)
  ctx.metrics['files_refused_owner_down'] = len(refused)
  if refused:
    ctx.note(f'owner down, refused: {list(refused.items())[:2]}')
  ctx.check(not wrong, f'owner down, not a hole any more: {wrong}')
  odd = {k: v for k, v in refused.items()
         if any('EIO' not in w for w in v.values())}
  ctx.check(not odd, f'owner down, refused with something but EIO: {odd}')
  _restart_node(ctx, owner)
  wrong, refused = _cut_bytes_seen(ctx, range(n), files, hole, size)
  ctx.check(not wrong and not refused,
            f'owner back: wrong {wrong}, refused {refused}')


def _restart_node(ctx, i):
  """Restart node i's daemons on its own state and mount it."""
  h = ctx.hosts[i]
  ctx.cl.kill_fuse(h)
  ctx.cl.kill_runtime(h)
  ctx.cl.start_runtime(h)
  ctx.check(ctx.cl.runtime_up(h), f'{h} runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(h), f'{h} remount failed')
  ctx.cl.agents.pop(h, None)


def _down_and_dead(ctx, i, seen_by=0):
  """Kill node i's daemons and wait until node `seen_by` holds it dead."""
  log = _log_size(ctx, ctx.hosts[seen_by])
  _take_down(ctx, i)
  ctx.check(_await_log(ctx, ctx.hosts[seen_by],
                       rf'Node {i} \(.*marked as DEAD', log, 120),
            f'node {i} was never held dead')
  time.sleep(10)  # the other nodes notice by their own probes


def _files_homed_on(ctx, home, want=8, dirs=64):
  """Create synced files of one step, one per directory (an inode is homed
  where its directory is). Returns [(seed, path)] of those homed on `home`."""
  files = []
  for k in range(dirs):
    ctx.ok(home, 'sh', cmd=f"mkdir {ctx.p(f'sz_{k}')}")
    p = ctx.p(f'sz_{k}/f')
    ctx.ok(home, 'write_file', path=p, size=_SZ_STEP, seed=k, fsync=True)
    if inode_home(ctx, home, p) == home:
      files.append((k, p))
  ctx.check(len(files) >= want, f'only {len(files)} files homed on {home}')
  return files


def _grow_synced(ctx, i, path, seed, steps=range(1, _SZ_STEPS)):
  """Open `path` on node i and append the given steps, an fsync after each.
  Returns the open handle."""
  h = ctx.ok(i, 'open', path=path, flags='rw')
  for s in steps:
    ctx.ok(i, 'fpwrite', h=h, off=s * _SZ_STEP, length=_SZ_STEP, seed=seed)
    ctx.ok(i, 'fsync', h=h)
  return h


def _check_sizes(ctx, when, files, nodes, wrong, steps=_SZ_STEPS):
  """Check size and content of every (kind, seed, path) on `nodes`; add the
  seeds and sizes of the bad ones to wrong[(when, kind)]."""
  for i in nodes:
    for kind, k, p in files:
      r = ctx.ok(i, 'verify_file', path=p, size=steps * _SZ_STEP, seed=k)
      if not r['ok']:
        wrong.setdefault((when, kind), set()).add((k, r['size']))


def _check_sizes_or_eio(ctx, when, files, nodes, wrong, home, inos):
  """Like _check_sizes while both nodes that hold a file's older parts are
  down: EIO is then the honest answer and is counted; a wrong size, wrong
  bytes or any other error is not. A path needs its directory, which is
  homed on `home` like the file (_files_homed_on) and unchanged since, so its
  two copies are down; a read that fails needs a page whose owner is `home`
  (inos: path -> inode), or a live node had a copy and EIO is wrong too."""
  eio = {'stat': 0, 'verify_file': 0}
  for i in nodes:
    for kind, k, p in files:
      for op, kw in (('stat', {}),
                     ('verify_file', dict(size=_SZ_STEPS * _SZ_STEP, seed=k))):
        r = ctx.call(i, op, path=p, **kw)
        if not r.get('ok'):
          ctx.check('EIO' in str(r.get('err')), f'{when}: {op}({p}) on node '
                                                f'{i}: {r.get("err")}')
          eio[op] += 1
          owner = page_owner(inos[p], 0, len(ctx.hosts))
          ctx.check(op == 'stat' or owner == home,
                    f'{when}: EIO reading {p}, but its page is owned by node '
                    f'{owner} and has a live copy')
          break
        size = r['ret']['size']
        if size != _SZ_STEPS * _SZ_STEP or not r['ret'].get('ok', True):
          wrong.setdefault((when, kind), set()).add((k, size))
          break
  ctx.note(f'{when}: EIO, both copies down: {eio} of '
           f'{len(files) * len(nodes)} checks')


def _report_sizes(ctx, files, wrong):
  """Note, count and fail on what _check_sizes found."""
  for (when, kind), ks in sorted(wrong.items()):
    ctx.note(f'{when}, {kind}: {len(ks)} wrong, e.g. {sorted(ks)[:3]}')
  ctx.metrics.update({'files': len(files), 'wrong': len(
      {k for ks in wrong.values() for k, _ in ks})})
  ctx.check(not wrong, f'fsynced sizes or contents are wrong: '
                       f'{ {w: len(v) for w, v in wrong.items()} }')


def _return_and_check(ctx, victim, files, held, wrong):
  """Bring `victim` back; check `files` on every node at once, 45 s later,
  and after the handles in `held` [(node, handle)] are closed."""
  every = range(len(ctx.hosts))
  _bring_back(ctx, victim)
  _check_sizes(ctx, 'at once', files, every, wrong)
  time.sleep(45)
  _check_sizes(ctx, '45 s later', files, every, wrong)
  for i, h in held:
    ctx.ok(i, 'close', h=h)
  time.sleep(3)
  _check_sizes(ctx, 'after the last close', files, every, wrong)


@test('synced_size_at_return', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_synced_size_at_return(ctx):
  """Files grow, and are fsynced, while the node that homes them is down.
  When it is back their size and content must be complete on every node, for
  closed files and for files still open (#1690). Then the same home goes
  down a second time, the files grow again, and it returns again."""
  victim = len(ctx.hosts) - 1
  homed = _files_homed_on(ctx, victim)
  wrong, files = {}, []
  _down_and_dead(ctx, victim)
  held = []
  for x, (k, p) in enumerate(homed):
    h = _grow_synced(ctx, x % victim, p, k)
    if x % 4 < 2:
      ctx.ok(x % victim, 'close', h=h)
    else:
      held.append((x % victim, h))
    files.append(('closed' if x % 4 < 2 else 'open', k, p))
  _return_and_check(ctx, victim, files, held, wrong)
  _report_sizes(ctx, files, wrong)
  _down_and_dead(ctx, victim)
  held = [(x % victim, _grow_synced(ctx, x % victim, p, k,
                                    range(_SZ_STEPS, _SZ_STEPS + 3)))
          for x, (_, k, p) in enumerate(files)]
  _bring_back(ctx, victim)
  for when in ('second return', 'second return, 45 s later'):
    _check_sizes(ctx, when, files, range(len(ctx.hosts)), wrong,
                 _SZ_STEPS + 3)
    time.sleep(45 if when == 'second return' else 0)
  for i, h in held:
    ctx.ok(i, 'close', h=h)
  _report_sizes(ctx, files, wrong)


@test('synced_size_home_dies', 'fault', min_nodes=3, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_synced_size_home_dies(ctx):
  """Files grow, and are fsynced, while their home is UP, and stay open. The
  home is killed. The other nodes must see the synced sizes during the
  outage, and every node after it: for files nobody touched, and for files
  that were chmod'ed or overwritten in place meanwhile, which stores the
  stand-in's idea of the size (#1690)."""
  victim = len(ctx.hosts) - 1
  kinds = ('untouched', 'chmod', 'overwritten')
  files, held, wrong = [], [], {}
  for x, (k, p) in enumerate(_files_homed_on(ctx, victim, want=9)):
    i = x % victim
    held.append((i, _grow_synced(ctx, i, p, k)))
    files.append((kinds[x % 3], k, p))
  # Closed without an fsync: no promise, but worth knowing.
  loose = []
  for k in range(100, 116):
    ctx.ok(victim, 'sh', cmd=f"mkdir {ctx.p(f'sz_{k}')}")
    p = ctx.p(f'sz_{k}/f')
    ctx.ok(k % victim, 'write_file', path=p, size=_SZ_STEPS * _SZ_STEP,
           seed=k, fsync=False)
    if inode_home(ctx, victim, p) == victim:
      loose.append(('closed, no fsync', k, p))
  time.sleep(2)
  _down_and_dead(ctx, victim)
  live = range(victim)
  _check_sizes(ctx, 'during the outage', files, live, wrong)
  loose_wrong = {}
  _check_sizes(ctx, 'during the outage', loose, live, loose_wrong)
  ctx.note(f'closed without fsync, during the outage: {len(loose)} files, '
           f'wrong: {loose_wrong}')
  for (i, h), (kind, k, p) in zip(held, files):
    if kind == 'chmod':
      ctx.ok((i + 1) % victim, 'sh', cmd=f'chmod 600 {p}')
    elif kind == 'overwritten':
      ctx.ok(i, 'fpwrite', h=h, off=0, length=4096, seed=k)
      ctx.ok(i, 'fsync', h=h)
  _return_and_check(ctx, victim, files, held, wrong)
  _report_sizes(ctx, files, wrong)


@test('failed_flush_then_node_lost', 'fault', min_nodes=2, redeploy_after=True,
      timeout=1800)
def t_failed_flush_then_node_lost(ctx):
  """#1722: a buffered write failed when it was flushed, and the fsync that
  should say so also meets a node that has just died. The failed write must
  not be forgotten over the dead node: it is reported until the file is
  emptied, not once like a peer loss."""
  import errno
  ctx.require_cap('per_handle_peer_loss')
  victim = len(ctx.hosts) - 1
  size = 8 * MiB
  # Homed on node 0: the size step must not wait for the dead node.
  k, path = _files_homed_on(ctx, 0, want=1)[0]
  h = ctx.ok(0, 'open', path=path, flags='w')
  ctx.cl.fail_flushes(ctx.hosts[0], True)
  try:
    ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=41, timeout=600)
    ctx.ok(0, 'push_dirty', h=h, timeout=600)
    time.sleep(3)  # flushed, retried and given up
  finally:
    ctx.cl.fail_flushes(ctx.hosts[0], False)
  ctx.cl.kill_fuse(ctx.hosts[victim])
  ctx.cl.kill_runtime(ctx.hosts[victim])
  got = []
  for _ in range(3):
    t0 = time.time()
    r = ctx.call(0, 'fsync', h=h, timeout=600)
    got.append('ok' if r.get('ok') else errno.errorcode.get(r.get('errno')))
    ctx.note(f'fsync {len(got)}: {got[-1]}, '
             f'{(time.time() - t0) * 1000:.0f} ms')
  ctx.metrics['fsyncs'] = got
  ctx.check(got == ['EIO'] * 3, f'a write of the file failed for good; three '
            f'fsyncs of it returned {got}; expected EIO each time')
  ctx.cl.start_runtime(ctx.hosts[victim])
  ctx.check(ctx.cl.runtime_up(ctx.hosts[victim]), 'runtime did not restart')
  time.sleep(3)
  ctx.check(ctx.cl.mount(ctx.hosts[victim]), 'remount failed')
  ctx.cl.agents.pop(ctx.hosts[victim], None)
  time.sleep(2)
  # Emptied and written again, the file is clean.
  ctx.ok(0, 'ftruncate', h=h, size=0)
  ctx.call(0, 'fsync', h=h, timeout=600)  # may report the node once
  ctx.ok(0, 'fpwrite', h=h, off=0, length=size, seed=42, timeout=600)
  ctx.ok(0, 'fsync', h=h, timeout=600)
  ctx.ok(0, 'close', h=h)
  v = ctx.ok(0, 'verify_file', path=path, size=size, seed=42, timeout=600)
  ctx.check(v['ok'], f'file emptied, rewritten and fsynced: {v}')


@test('synced_size_standin_dies', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_synced_size_standin_dies(ctx):
  """Files grow, and are fsynced, while their home is down; then the stand-in
  that acknowledged the sizes is killed too, before the home returns. With
  one remote copy, what the files held before the outage is then on no live
  node: EIO is allowed, an old size is not. Once the home is back, with the
  stand-in still down, every size must be right: the copy that survived has
  it. The pages the home owns are read only when the stand-in is back, which
  alone has their newer data (#1566, #1695) (#1690)."""
  n = len(ctx.hosts)
  victim, standin = n - 2, n - 1  # the first live container after the home
  files, held, wrong = [], [], {}
  homed = _files_homed_on(ctx, victim)
  inos = {p: ctx.ok(0, 'stat', path=p)['ino'] for _, p in homed}
  _down_and_dead(ctx, victim)
  live = [i for i in range(n) if i not in (victim, standin)]
  for x, (k, p) in enumerate(homed):
    i = live[x % len(live)]
    held.append((i, _grow_synced(ctx, i, p, k)))
    files.append(('open', k, p))
  _down_and_dead(ctx, standin)
  _check_sizes_or_eio(ctx, 'both down', files, live, wrong,
                      victim, inos)
  _bring_back(ctx, victim)
  when = 'home back, stand-in down'
  for i in live + [victim]:
    for kind, k, p in files:
      size = ctx.ok(i, 'stat', path=p)['size']
      if size != _SZ_STEPS * _SZ_STEP:
        wrong.setdefault((when, kind), set()).add((k, size))
  _check_sizes(ctx, when, [f for f in files if page_owner(
      inos[f[2]], 0, n) != victim], live + [victim], wrong)
  _return_and_check(ctx, standin, files, held, wrong)
  _report_sizes(ctx, files, wrong)


@test('synced_size_copy_was_down', 'fault', min_nodes=4, redeploy_after=True,
      timeout=1200, needs_replication=True)
def t_synced_size_copy_was_down(ctx):
  """One node down at a time: the node that holds the copy of the home's
  records is down while files grow and are fsynced; it returns; then the home
  dies and that node stands in for it. It must know the sizes it missed
  (#1690)."""
  n = len(ctx.hosts)
  home, copy = n - 2, n - 1
  files, held, wrong = [], [], {}
  homed = _files_homed_on(ctx, home)
  _down_and_dead(ctx, copy)
  for x, (k, p) in enumerate(homed):
    i = x % home
    held.append((i, _grow_synced(ctx, i, p, k)))
    files.append(('open', k, p))
  _bring_back(ctx, copy)
  time.sleep(45)  # what it missed is handed back in the background
  every = range(n)
  _check_sizes(ctx, 'copy holder back', files, every, wrong)
  _down_and_dead(ctx, home)
  _check_sizes(ctx, 'home down', files, [i for i in every if i != home], wrong)
  _return_and_check(ctx, home, files, held, wrong)
  _report_sizes(ctx, files, wrong)


@test('rebooted_home_has_current_sizes', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_rebooted_home_has_current_sizes(ctx):
  """The home of some files reboots. Every fsynced size must be right after
  it: of files nobody touched meanwhile, of files a stand-in grew, and of
  files it cut below the size the home remembers (#1690, #1692)."""
  victim = len(ctx.hosts) - 1
  homed = _files_homed_on(ctx, victim, want=9)
  kinds = ('untouched', 'grown', 'cut')
  before = {'untouched': _SZ_STEPS, 'grown': 3, 'cut': _SZ_STEPS + 3}
  files, wrong = [], {}
  for x, (k, p) in enumerate(homed):
    kind = kinds[x % 3]
    h = _grow_synced(ctx, x % victim, p, k, range(1, before[kind]))
    ctx.ok(x % victim, 'close', h=h)
    files.append((kind, k, p))
  _down_and_dead(ctx, victim)
  for x, (kind, k, p) in enumerate(files):
    if kind == 'untouched':
      continue
    if kind == 'cut':
      ctx.ok(x % victim, 'truncate', path=p, size=_SZ_STEP)
    h = _grow_synced(ctx, x % victim, p, k,
                     range(1 if kind == 'cut' else 3, _SZ_STEPS))
    ctx.ok(x % victim, 'close', h=h)
  _bring_back(ctx, victim, reboot=True)
  every = range(len(ctx.hosts))
  _check_sizes(ctx, 'at once', files, every, wrong)
  time.sleep(45)
  _check_sizes(ctx, '45 s later', files, every, wrong)
  _report_sizes(ctx, files, wrong)


@test('failed_size_store_is_reported', 'fault', min_nodes=3,
      redeploy_after=True, timeout=900, needs_replication=True)
def t_failed_size_store_is_reported(ctx):
  """While the node that serves an inode cannot store its record, a write
  that grows the file or the fsync after it must fail, every time; once it
  can, both succeed and the size survives the loss of that node. With the
  home up, and with a stand-in (#1690)."""
  home = len(ctx.hosts) - 1
  homed = _files_homed_on(ctx, home)
  silent, wrong, files = [], {}, []

  def grow(server, k, p):
    """Grow p with failing stores at `server`, then with working ones."""
    ino = ctx.ok(0, 'stat', path=p)['ino']
    h = ctx.ok(0, 'open', path=p, flags='rw')
    ctx.cl.arm_inode_flush_delay(ctx.hosts[server], ino, -1)
    time.sleep(1)
    for attempt in range(2):  # the second fsync must not forget the first
      ok = True
      for op, kw in (('fpwrite', dict(off=_SZ_STEP, seed=k,
                                      length=_SZ_STEP * (_SZ_STEPS - 1))),
                     ('fsync', {})):
        ok = ctx.call(0, op, h=h, **kw).get('ok', False) and ok
      if ok:
        silent.append((server, p, attempt))
    ctx.cl.disarm_inode_flush_delay(ctx.hosts[server])
    time.sleep(1)
    ctx.call(0, 'close', h=h)  # may still report the failure
    h = _grow_synced(ctx, 0, p, k)
    files.append(('open', k, p))
    return h

  for k, p in homed[:3]:
    grow(home, k, p)
  _down_and_dead(ctx, home)
  _check_sizes(ctx, 'home down', files, range(home), wrong)
  for k, p in homed[3:6]:
    grow(0, k, p)  # node 0 is the first container after the last one
  _bring_back(ctx, home)
  _check_sizes(ctx, 'home back', files, range(len(ctx.hosts)), wrong)
  ctx.check(not silent, f'success reported for a size not stored: {silent}')
  _report_sizes(ctx, files, wrong)
def _cut_with_holder_down(ctx, restart_owner):
  """Cut files and grow them past a hole while the node that holds the copy
  of a cut page is down; restart the page's owner too, if asked; bring the
  holder back. Its stale copy must not restore the page: neither when the
  owner reads the hole, nor when that node stands in for the owner later."""
  n = len(ctx.hosts)
  holder, owner = n - 1, n - 2
  old, keep, tail = 3 * MiB, 64 * 1024, 2 * MiB + 512 * 1024
  files = []
  for k in range(1, 41):
    p = ctx.p(f'cut_{k}')
    ctx.ok(0, 'write_file', path=p, size=old, seed=k, fsync=True)
    files.append((k, p))
  mine = [(k, p) for k, p in files
          if page_owner(ctx.ok(0, 'stat', path=p)['ino'], 1, n) == owner]
  ctx.check(mine, 'no cut page is owned by the node before the last one')
  seen = _log_size(ctx, ctx.hosts[0])
  ctx.cl.kill_runtime(ctx.hosts[holder])
  ctx.check(_await_log(ctx, ctx.hosts[0],
                       rf'Node {holder} \(.*marked as DEAD', seen, 120),
            f'node {holder} was never held dead')
  for k, p in files:
    h = ctx.ok(0, 'open', path=p, flags='rw')
    ctx.ok(0, 'ftruncate', h=h, size=keep)
    ctx.ok(0, 'fpwrite', h=h, off=tail, length=keep, seed=k)
    ctx.ok(0, 'fsync', h=h)
    ctx.ok(0, 'close', h=h)
  if restart_owner:
    _restart_node(ctx, owner)
  _restart_node(ctx, holder)
  hole, size = (keep, tail), tail + keep
  wrong, refused = _cut_bytes_seen(ctx, range(n), files, hole, size)
  ctx.note(f'{len(mine)} of {len(files)} files have the page at node {owner}')
  ctx.check(not wrong and not refused,
            f'cut bytes are back: wrong {wrong}, refused {refused}')
  time.sleep(30)  # the owner brings the stale copies up to date meanwhile
  _check_hole_owner_down(ctx, owner, mine, hole, size)


@test('hole_owner_down', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_hole_owner_down(ctx):
  """A hole that never had bytes, read while its page's owner is down."""
  n, keep, tail = len(ctx.hosts), 64 * 1024, 2 * MiB + 512 * 1024
  files = []
  for k in range(1, 41):
    p = ctx.p(f'hole_{k}')
    h = ctx.ok(0, 'open', path=p, flags='wc')
    ctx.ok(0, 'fpwrite', h=h, off=0, length=keep, seed=k)
    ctx.ok(0, 'fpwrite', h=h, off=tail, length=keep, seed=k)
    ctx.ok(0, 'fsync', h=h)
    ctx.ok(0, 'close', h=h)
    if page_owner(ctx.ok(0, 'stat', path=p)['ino'], 1, n) == n - 2:
      files.append((k, p))
  ctx.check(files, 'no hole is owned by the node before the last one')
  time.sleep(10)
  _check_hole_owner_down(ctx, n - 2, files, (keep, tail), tail + keep)


@test('cut_page_stays_cut', 'fault', min_nodes=3, redeploy_after=True,
      timeout=900, needs_replication=True)
def t_cut_page_stays_cut(ctx):
  """A copy that missed a cut must not restore the page (#1697)."""
  _cut_with_holder_down(ctx, False)


@test('cut_page_stays_cut_owner_restarts', 'fault', min_nodes=3,
      redeploy_after=True, timeout=1200, needs_replication=True)
def t_cut_page_stays_cut_owner_restarts(ctx):
  """As cut_page_stays_cut, but the owner restarts before the holder is back:
  it must still know which copies missed the cut (#1697)."""
  _cut_with_holder_down(ctx, True)


def _check_xattrs(ctx, files, via, when):
  """Check every file's xattrs ({path: value}) through node `via`."""
  bad = []
  for p, v in files.items():
    r = ctx.call(via, 'getxattr', path=p, name='user.k', timeout=OP_DEADLINE)
    if not r.get('ok') or r['ret'] != v:
      bad.append((os.path.basename(p), r.get('ret', r.get('err'))))
  ctx.check(not bad, f'{when}: node{via} reads {len(bad)} of {len(files)} '
                     f'xattrs wrong, e.g. {bad[:3]}')


def _sys_tag_ids(ctx, start):
  """Wait until every node's log, from its size `start[host]` on, or an
  earlier call, says which ids it uses for the two system tags; all nodes
  must use the same two."""
  t0 = time.time()
  while True:
    for h in ctx.hosts:
      out = sh(h, f'tail -c +{start[h] + 1} {ctx.cl.run_dir}/logs/'
                  f'{h}.runtime.log | grep -oE "uses tag [0-9.]+ for [a-z_]+"'
               )[1]
      for tag, name in re.findall(r'uses tag ([0-9.]+) for (\w+)', out):
        ctx.sys_ids.setdefault(name, {})[h] = tag
    if len(ctx.sys_ids) == 2 and \
        all(len(v) == len(ctx.hosts) for v in ctx.sys_ids.values()):
      break
    ctx.check(time.time() - t0 < 90, f'some node found no id for a system '
                                     f'tag in 90 s: {ctx.sys_ids}')
    time.sleep(1)
  for name, ids in ctx.sys_ids.items():
    ctx.check(len(set(ids.values())) == 1, f'{name} has several ids: {ids}')


def _runtime_log_sizes(ctx):
  """Bytes in every node's runtime log now."""
  return {h: int(sh(h, f'stat -c %s {ctx.cl.run_dir}/logs/{h}.runtime.log')[1]
                 .strip() or 0) for h in ctx.hosts}


def _empty_start(ctx, lost, alone, discard=False):
  """Node `lost` (None: every node) is killed and starts with an emptied
  store. `alone`: the others are killed too, and stay down until it has run
  without them for 20 s; it must not have settled for an id by then.
  `discard`: the emptied nodes are started with --fresh."""
  cl = ctx.cl
  down = ctx.hosts if alone or lost is None else [ctx.hosts[lost]]
  fresh = ctx.hosts if lost is None else [ctx.hosts[lost]]
  for h in down:
    cl.kill_fuse(h)
  parallel(cl.kill_runtime, down)
  size = _runtime_log_sizes(ctx)
  for h in fresh:
    for ids in ctx.sys_ids.values():
      ids.pop(h, None)
  # As after a drive was replaced: a plain start, unless `discard`: --fresh
  # also keeps the node from fetching its blobs from their remote copies.
  parallel(cl.wipe, fresh)
  parallel(lambda h: cl.start_runtime(h, fresh=discard), fresh)
  ctx.check(all(parallel(cl.runtime_up, fresh)), 'a runtime did not start')
  late = [h for h in down if h not in fresh]
  if late:
    time.sleep(20)
    out = sh(fresh[0], f'tail -c +{size[fresh[0]] + 1} {cl.run_dir}/logs/'
                       f'{fresh[0]}.runtime.log | grep -c "uses tag"')[1]
    ctx.check(out.strip() == '0', f'{fresh[0]} chose the id of a system tag '
                                  'while it could ask no one')
    parallel(cl.start_runtime, late)
    ctx.check(all(parallel(cl.runtime_up, late)), 'a runtime did not start')
  time.sleep(5)
  ctx.check(all(m is True for m in parallel(cl.mount, down)), 'mount failed')
  for h in down:
    cl.agents.pop(h, None)
  _sys_tag_ids(ctx, size)
  said = 'came back with an empty store'
  if lost is not None:  # on a new volume every store is new
    said += '|this node.s store is new'
  warned = [h for h in ctx.hosts if int(sh(
      h, f'tail -c +{size[h] + 1} {cl.run_dir}/logs/{h}.runtime.log | '
         f'grep -cE "{said}"')[1].strip() or 0)]
  want = [] if lost is None else fresh
  ctx.check(warned == want, f'{warned} say they came back with an empty '
                            f'store, {want} did')


def _xattrs_survive_emptied_node(ctx):
  """Body of xattrs_survive_emptied_node."""
  n = len(ctx.hosts)
  for lost, alone in [(i, a) for a in (False, True) for i in range(n)]:
    # A new volume each time: the copies an emptied node held for the others
    # are only made again as their blobs are written, so a second node lost
    # on the same volume would take data with it.
    ctx.sys_ids.clear()
    _empty_start(ctx, None, False)
    ctx.ok(0, 'makedirs', path=ctx.dir)  # gone with the old store
    files = {}
    for k in range(24):
      p = f'{ctx.dir}/x{k}'
      ctx.ok(k % n, 'write_file', path=p, size=64, seed=k, fsync=True)
      files[p] = f'{k:04x}'
      ctx.ok(k % n, 'setxattr', path=p, name='user.k', value_hex=files[p])
    what = f'node{lost} emptied' + (', all restarted' if alone else '')
    _empty_start(ctx, lost, alone)
    for i in range(n):
      _check_xattrs(ctx, files, i, what)
    # A setxattr reads the file's other xattrs and writes them all.
    for p in files:
      ctx.ok(lost, 'setxattr', path=p, name='user.more', value_hex='01')
    for i in range(n):
      _check_xattrs(ctx, files, i, what + ', after a setxattr')


@test('xattrs_survive_emptied_node', 'fault', min_nodes=3,
      redeploy_after=True, timeout=3600, needs_replication=True)
def t_xattrs_survive_emptied_node(ctx):
  """First all nodes start empty at the same moment: exactly one id may come
  out for each system tag. Then each node in turn loses its whole store and
  starts again, with the others up and with the others down, so the node
  owning the tags' names is among them. The names must keep their ids: with
  a new one every file's xattrs are gone (#1595)."""
  ctx.sys_ids = {}
  ctx.cl.extra_env['CTP_LOG_LEVEL'] = 'info'  # _sys_tag_ids reads the logs
  try:
    _xattrs_survive_emptied_node(ctx)
  finally:
    ctx.cl.extra_env.pop('CTP_LOG_LEVEL')


def _create_everywhere(ctx, what, inos):
  """Create 40 files on every node, in a directory of its own, and add their
  inode numbers to `inos` ({path: number})."""
  for i in range(len(ctx.hosts)):
    d = f'{ctx.dir}/{what}{i}'
    ctx.ok(i, 'makedirs', path=d)
    made = ctx.ok(i, 'create_many', dirpath=d, prefix='f', count=40,
                  timeout=600)
    ctx.check(not made['fails'], f'{what}: node{i}: {made["fails"][:3]}')
    for k in range(40):
      inos[f'{d}/f{k}'] = ctx.ok(i, 'stat', path=f'{d}/f{k}')['ino']


@test('ids_not_repeated_after_emptied_node', 'fault', min_nodes=3,
      redeploy_after=True, timeout=3600, needs_replication=True)
def t_ids_not_repeated_after_emptied_node(ctx):
  """A node that comes back with an empty store has lost its own record of
  the inode numbers it gave out. It must take over its reservation from the
  others' copies: no file it creates may get the number of an earlier file,
  whether that still exists or was deleted. With a plain start and with
  --fresh, each on every node of a new volume (#1595)."""
  n, ctx.sys_ids = len(ctx.hosts), {}
  ctx.cl.extra_env['CTP_LOG_LEVEL'] = 'info'  # _sys_tag_ids reads the logs
  try:
    for lost, discard in [(i, d) for d in (False, True) for i in range(n)]:
      ctx.sys_ids.clear()
      _empty_start(ctx, None, False)
      ctx.ok(0, 'makedirs', path=ctx.dir)  # gone with the old store
      inos = {}
      _create_everywhere(ctx, 'before', inos)
      for p in list(inos)[::2]:
        ctx.ok(0, 'unlink', path=p)
      _empty_start(ctx, lost, False, discard)
      _create_everywhere(ctx, 'after', inos)
      _all_distinct(ctx, inos)
  finally:
    ctx.cl.extra_env.pop('CTP_LOG_LEVEL')
